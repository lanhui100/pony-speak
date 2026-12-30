import Foundation
import CoreGraphics

#if canImport(ScreenCaptureKit) && canImport(Vision) && canImport(ImageIO) && canImport(UniformTypeIdentifiers)
import ScreenCaptureKit
import Vision
import ImageIO
import UniformTypeIdentifiers
#endif

/// Free a C string returned by `ps_capture_window_ocr_v1`.
@_cdecl("ps_free_c_string")
public func psFreeCString(_ ptr: UnsafeMutablePointer<CChar>?) {
    if let ptr = ptr {
        free(ptr)
    }
}

/// Free a byte buffer returned by `ps_capture_window_jpeg_v1`.
@_cdecl("ps_free_bytes")
public func psFreeBytes(_ ptr: UnsafeMutablePointer<UInt8>?) {
    if let ptr = ptr {
        free(ptr)
    }
}

/// Read-only permission preflight (NEVER triggers the macOS Screen Recording prompt).
@_cdecl("ps_has_screen_capture_access")
public func psHasScreenCaptureAccess() -> Bool {
    return CGPreflightScreenCaptureAccess()
}

#if canImport(ScreenCaptureKit) && canImport(Vision) && canImport(ImageIO) && canImport(UniformTypeIdentifiers)

@available(macOS 14.0, *)
private final class SignalBox: @unchecked Sendable {
    private let semaphore = DispatchSemaphore(value: 0)
    func signal() { semaphore.signal() }
    func wait(timeout: DispatchTime) -> DispatchTimeoutResult { semaphore.wait(timeout: timeout) }
}

private final class ImageBox: @unchecked Sendable {
    private let lock = NSLock()
    private var image: CGImage?

    func set(_ img: CGImage?) {
        lock.lock()
        defer { lock.unlock() }
        image = img
    }

    func get() -> CGImage? {
        lock.lock()
        defer { lock.unlock() }
        return image
    }
}

@available(macOS 14.0, *)
private func computeDHash64(image: CGImage) -> UInt64 {
    let w = 9
    let h = 8
    var pixels = [UInt8](repeating: 0, count: w * h)
    let colorSpace = CGColorSpaceCreateDeviceGray()
    guard let ctx = CGContext(
        data: &pixels,
        width: w,
        height: h,
        bitsPerComponent: 8,
        bytesPerRow: w,
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.none.rawValue
    ) else {
        return 0
    }
    ctx.interpolationQuality = .low
    ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))

    var hash: UInt64 = 0
    var bit: UInt64 = 0
    for y in 0..<8 {
        for x in 0..<8 {
            let left = pixels[y * 9 + x]
            let right = pixels[y * 9 + x + 1]
            if left > right {
                hash |= (1 << bit)
            }
            bit += 1
        }
    }
    return hash
}

@available(macOS 14.0, *)
private func captureSingleWindowCGImage(windowID: UInt32, maxEdge: Int, timeoutSec: Double) -> CGImage? {
    // Strictly read-only preflight: never prompt the user during dictation.
    guard CGPreflightScreenCaptureAccess() else {
        return nil
    }

    let box = ImageBox()
    let signal = SignalBox()

    let task = Task.detached(priority: .userInitiated) {
        defer { signal.signal() }
        guard !Task.isCancelled else { return }
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(
                false,
                onScreenWindowsOnly: true
            )
            guard !Task.isCancelled else { return }
            guard let targetWindow = content.windows.first(where: { $0.windowID == CGWindowID(windowID) }) else {
                return
            }

            let filter = SCContentFilter(desktopIndependentWindow: targetWindow)
            let config = SCStreamConfiguration()
            config.showsCursor = false
            config.scalesToFit = true

            let frame = targetWindow.frame
            let srcW = max(Int(frame.width), 1)
            let srcH = max(Int(frame.height), 1)
            let longest = max(srcW, srcH)
            if longest > maxEdge {
                let scale = Double(maxEdge) / Double(longest)
                config.width = max(Int(Double(srcW) * scale), 1)
                config.height = max(Int(Double(srcH) * scale), 1)
            } else {
                config.width = srcW
                config.height = srcH
            }

            let img = try await SCScreenshotManager.captureImage(
                contentFilter: filter,
                configuration: config
            )
            guard !Task.isCancelled else { return }
            box.set(img)
        } catch {
            box.set(nil)
        }
    }

    if signal.wait(timeout: .now() + timeoutSec) == .timedOut {
        task.cancel()
        return nil
    }
    return box.get()
}

@available(macOS 14.0, *)
private func runFastVisionOCR(image: CGImage) -> String? {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .fast
    request.recognitionLanguages = ["zh-Hans", "en-US"]
    request.usesLanguageCorrection = false

    let handler = VNImageRequestHandler(cgImage: image, options: [:])
    do {
        try handler.perform([request])
    } catch {
        return nil
    }

    guard let observations = request.results, !observations.isEmpty else {
        return nil
    }
    let lines = observations.compactMap { $0.topCandidates(1).first?.string }
    if lines.isEmpty {
        return nil
    }
    return lines.joined(separator: "\n")
}

@available(macOS 14.0, *)
private func encodeImageToBoundedJPEG(image: CGImage, maxBytes: Int) -> Data? {
    let qualities: [CGFloat] = [0.75, 0.60, 0.45, 0.35]
    for q in qualities {
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(
            data,
            UTType.jpeg.identifier as CFString,
            1,
            nil
        ) else {
            return nil
        }
        let options: [CFString: Any] = [
            kCGImageDestinationLossyCompressionQuality: q
        ]
        CGImageDestinationAddImage(dest, image, options as CFDictionary)
        guard CGImageDestinationFinalize(dest) else {
            continue
        }
        if data.length > 0 && data.length <= maxBytes {
            return data as Data
        }
    }
    return nil
}

#endif

/// Capture a single window on macOS 14.0+, compute its 64-bit dHash, and run
/// on-device Vision OCR unless `phash != 0`, `has_cached_phash != 0`, and
/// Hamming distance <= 4.
///
/// Return codes:
/// - `0`: success (`*out_text` populated with newly recognized UTF-8 lines)
/// - `1`: unchanged screen (`*out_phash` matched `cached_phash` within threshold; OCR skipped)
/// - `-1`: unavailable / no permission / capture failed
@_cdecl("ps_capture_window_ocr_v1")
public func psCaptureWindowOcrV1(
    _ windowID: UInt32,
    _ maxEdge: Int32,
    _ hasCachedPhash: Int32,
    _ cachedPhash: UInt64,
    _ outPhash: UnsafeMutablePointer<UInt64>?,
    _ outText: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    #if canImport(ScreenCaptureKit) && canImport(Vision) && canImport(ImageIO) && canImport(UniformTypeIdentifiers)
    if #available(macOS 14.0, *) {
        let edge = max(Int(maxEdge), 64)
        guard let image = captureSingleWindowCGImage(windowID: windowID, maxEdge: edge, timeoutSec: 1.2) else {
            return -1
        }
        let phash = computeDHash64(image: image)
        outPhash?.pointee = phash

        if phash != 0 && hasCachedPhash != 0 && (phash ^ cachedPhash).nonzeroBitCount <= 4 {
            return 1
        }

        guard let text = runFastVisionOCR(image: image) else {
            return -1
        }
        if let cstr = strdup(text) {
            outText?.pointee = cstr
            return 0
        }
    }
    #endif
    return -1
}

/// Capture a single window on macOS 14.0+ as a bounded JPEG (`<= maxBytes`,
/// longest edge `<= maxEdge`) for optional L3 multimodal LLM polish.
///
/// Return codes:
/// - `0`: success (`*out_bytes` and `*out_len` populated; free via `ps_free_bytes`)
/// - `-1`: unavailable / no permission / capture failed / exceeded maxBytes
@_cdecl("ps_capture_window_jpeg_v1")
public func psCaptureWindowJpegV1(
    _ windowID: UInt32,
    _ maxEdge: Int32,
    _ maxBytes: Int32,
    _ outBytes: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>?,
    _ outLen: UnsafeMutablePointer<Int32>?
) -> Int32 {
    #if canImport(ScreenCaptureKit) && canImport(Vision) && canImport(ImageIO) && canImport(UniformTypeIdentifiers)
    if #available(macOS 14.0, *) {
        guard let outBytes, let outLen, maxBytes > 0 else {
            return -1
        }
        let edge = max(Int(maxEdge), 64)
        let cap = Int(maxBytes)
        guard let image = captureSingleWindowCGImage(windowID: windowID, maxEdge: edge, timeoutSec: 1.2) else {
            return -1
        }
        guard let jpegData = encodeImageToBoundedJPEG(image: image, maxBytes: cap) else {
            return -1
        }
        let len = jpegData.count
        guard len > 0, len <= cap, let buf = malloc(len)?.assumingMemoryBound(to: UInt8.self) else {
            return -1
        }
        jpegData.copyBytes(to: buf, count: len)
        outBytes.pointee = buf
        outLen.pointee = Int32(len)
        return 0
    }
    #endif
    return -1
}
