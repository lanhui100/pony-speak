//! Windows L1 editor context (`IUIAutomation`) and L2 single-window
//! incremental OCR (`PrintWindow` + `Windows.Media.Ocr`) running on the
//! resident MTA COM worker thread.

use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::Mutex;
use std::time::Instant;

use windows::core::{Interface, HSTRING};
use windows::Foundation::{PropertyType, PropertyValue};
use windows::Graphics::Imaging::{
    BitmapAlphaMode, BitmapEncoder, BitmapPixelFormat, BitmapPropertySet, BitmapTypedValue,
    SoftwareBitmap,
};
use windows::Media::Ocr::OcrEngine;
use windows::Storage::Streams::{DataReader, DataWriter, InMemoryRandomAccessStream};
use windows::Win32::Foundation::{HWND, RECT};
use windows::Win32::Graphics::Gdi::{
    CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDIBits, GetWindowDC,
    ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, HBITMAP, HDC,
    HGDIOBJ,
};
use windows::Win32::Storage::Xps::{PrintWindow, PRINT_WINDOW_FLAGS};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
};
use windows::Win32::UI::Accessibility::{
    CUIAutomation, CUIAutomation8, IUIAutomation, IUIAutomation2, IUIAutomationTextPattern,
    IUIAutomationValuePattern, TextPatternRangeEndpoint_End, TextPatternRangeEndpoint_Start,
    TextUnit_Character, UIA_TextPatternId, UIA_ValuePatternId,
};
use windows::Win32::UI::WindowsAndMessaging::{GetWindowRect, IsIconic, IsWindowVisible};

use super::budget::{
    MAX_SELECTED_TEXT_CHARS, MAX_TEXT_AFTER_CURSOR_CHARS, MAX_TEXT_BEFORE_CURSOR_CHARS,
};
use super::memory::WindowSessionMemory;
use super::ocr::{
    compute_dhash_64, downscale_4bpp_max_edge, encode_base64, extract_ocr_vocabulary_terms,
    hamming_distance_64, PHASH_SIMILARITY_THRESHOLD,
};
use super::sanitizer::{
    is_masked_password_value, sanitize_secret_text, truncate_chars_head, truncate_chars_tail,
    SanitizedText,
};
use super::worker::{lookup_resolved_ocr_cache, ContextRequest};
use super::{DesktopContextSnapshot, EditorContext, OcrSource, ScreenVocabulary};

const UIA_TIMEOUT_MS: u32 = 200;
const OCR_MAX_EDGE: usize = 1280;
const MULTIMODAL_MAX_EDGE: usize = 1280;
const MULTIMODAL_MAX_BYTES: usize = 350 * 1024;
const MAX_CAPTURE_DIM: i32 = 8192;
const MAX_CAPTURE_PIXELS: usize = 33_554_432; // 32M pixels (~128 MiB BGRA cap)
const PW_RENDERFULLCONTENT_FLAG: u32 = 0x0000_0002;

unsafe fn create_bounded_uia() -> Option<IUIAutomation> {
    if let Ok(uia2) =
        CoCreateInstance::<_, IUIAutomation2>(&CUIAutomation8, None, CLSCTX_INPROC_SERVER)
    {
        let _ = uia2.SetConnectionTimeout(UIA_TIMEOUT_MS);
        let _ = uia2.SetTransactionTimeout(UIA_TIMEOUT_MS);
        if let Ok(uia) = uia2.cast::<IUIAutomation>() {
            return Some(uia);
        }
    }
    CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok()
}

/// Per-thread COM & UIAutomation state owned exclusively by the resident
/// context worker thread.
pub struct WindowsWorkerState {
    com_initialized: bool,
    automation: Option<IUIAutomation>,
}

impl WindowsWorkerState {
    pub fn init() -> Self {
        unsafe {
            let hr = CoInitializeEx(None, COINIT_MULTITHREADED);
            let com_initialized = hr.is_ok();
            let automation = if com_initialized {
                create_bounded_uia()
            } else {
                None
            };
            Self {
                com_initialized,
                automation,
            }
        }
    }

    fn automation(&mut self) -> Option<&IUIAutomation> {
        if self.automation.is_none() && self.com_initialized {
            self.automation = unsafe { create_bounded_uia() };
        }
        self.automation.as_ref()
    }
}

impl Drop for WindowsWorkerState {
    fn drop(&mut self) {
        self.automation = None;
        if self.com_initialized {
            unsafe {
                CoUninitialize();
            }
        }
    }
}

enum EditorProbeOutcome {
    Context(EditorContext),
    Empty,
    /// Password control or secret `DropAll` detected — abort all context
    /// capture (including L2 OCR / L3 screenshot) for this window.
    SensitiveAbort,
}

/// Lightweight focused-element password/mask guard run BEFORE any L2/L3 pixel
/// capture when L1 editor collection is disabled. Fails closed if
/// `CurrentIsPassword()` returns true or errors on a focused element.
fn is_focused_element_sensitive(state: &mut WindowsWorkerState) -> bool {
    let Some(automation) = state.automation() else {
        return true;
    };
    unsafe {
        let Ok(element) = automation.GetFocusedElement() else {
            return true;
        };
        match element.CurrentIsPassword() {
            Ok(b) if !b.as_bool() => {}
            _ => return true,
        }
        if let Ok(vp) = element.GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
        {
            if let Ok(val) = vp.CurrentValue() {
                if is_masked_password_value(&val.to_string()) {
                    return true;
                }
            }
        }
        false
    }
}

/// Collect L1 editor context and optional L2 single-window OCR vocabulary on
/// the resident MTA worker thread.
pub fn collect_on_worker(
    state: &mut WindowsWorkerState,
    req: &ContextRequest,
    memory: &Mutex<WindowSessionMemory>,
    ocr_manager: Option<&super::ocr_manager::OcrModelManager>,
) -> Option<DesktopContextSnapshot> {
    if req.cancel.load(Ordering::Acquire) {
        return None;
    }

    if super::should_skip_context(&req.window, &req.excluded_apps) {
        return None;
    }

    let editor = if req.editor_enabled {
        match collect_editor_l1(state) {
            EditorProbeOutcome::Context(ctx) => Some(ctx),
            EditorProbeOutcome::Empty => None,
            EditorProbeOutcome::SensitiveAbort => return None,
        }
    } else {
        if (req.ocr_enabled || req.multimodal_enabled) && is_focused_element_sensitive(state) {
            return None;
        }
        None
    };

    if req.cancel.load(Ordering::Acquire) {
        return None;
    }

    let scaled_frame = if req.ocr_enabled || req.multimodal_enabled {
        req.window
            .window_handle
            .and_then(capture_window_bgra)
            .and_then(|(raw_bgra, width, height)| {
                downscale_4bpp_max_edge(
                    &raw_bgra,
                    width,
                    height,
                    OCR_MAX_EDGE.max(MULTIMODAL_MAX_EDGE),
                )
            })
    } else {
        None
    };

    if req.cancel.load(Ordering::Acquire) {
        return None;
    }

    // Strictly mutually exclusive: when L3 multimodal screenshot is active, skip
    // L2 OCR completely (avoiding WinRT OCR noise and local CPU overhead; window
    // exclusion, `.env`/credential title blocking, and focused-password checks
    // already guard L3).
    let run_multimodal = req.multimodal_enabled;
    let run_ocr = req.ocr_enabled && !run_multimodal;

    let screen_vocab = if run_ocr {
        if let Some((scaled_bgra, width, height)) = scaled_frame.as_ref() {
            match collect_window_ocr_l2_from_frame(
                scaled_bgra,
                *width,
                *height,
                req,
                memory,
                ocr_manager,
            ) {
                OcrProbeOutcome::Vocab(v) => Some(v),
                OcrProbeOutcome::Empty => None,
                OcrProbeOutcome::SensitiveAbort => return None,
            }
        } else {
            None
        }
    } else {
        None
    };

    if req.cancel.load(Ordering::Acquire) {
        return None;
    }

    let screenshot_jpeg_b64 = if run_multimodal {
        scaled_frame
            .as_ref()
            .and_then(|(scaled_bgra, width, height)| {
                collect_window_screenshot_l3_from_frame(scaled_bgra, *width, *height, req)
            })
    } else {
        None
    };

    if editor.is_none() && screen_vocab.is_none() && screenshot_jpeg_b64.is_none() {
        return None;
    }

    Some(DesktopContextSnapshot {
        captured_at: Instant::now(),
        window: req.window.clone(),
        conversation_hash: None,
        editor,
        screen_vocab,
        screenshot_jpeg_b64,
    })
}

fn collect_editor_l1(state: &mut WindowsWorkerState) -> EditorProbeOutcome {
    let Some(automation) = state.automation() else {
        return EditorProbeOutcome::Empty;
    };
    unsafe {
        let Ok(element) = automation.GetFocusedElement() else {
            return EditorProbeOutcome::Empty;
        };

        // Guard 1: explicit UIA password control flag (fail closed on COM error).
        match element.CurrentIsPassword() {
            Ok(b) if !b.as_bool() => {}
            _ => return EditorProbeOutcome::SensitiveAbort,
        }

        // Guard 2: read-only ValuePattern check (fail closed on COM error).
        let value_pattern = element
            .GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
            .ok();
        if let Some(ref vp) = value_pattern {
            match vp.CurrentIsReadOnly() {
                Ok(b) if !b.as_bool() => {}
                _ => return EditorProbeOutcome::Empty,
            }
        }

        // Preferred path: TextPattern gives exact caret/selection boundaries.
        if let Ok(text_pattern) =
            element.GetCurrentPatternAs::<IUIAutomationTextPattern>(UIA_TextPatternId)
        {
            match extract_from_text_pattern(&text_pattern) {
                EditorProbeOutcome::Context(ctx) => return sanitize_editor_context(ctx),
                EditorProbeOutcome::SensitiveAbort => return EditorProbeOutcome::SensitiveAbort,
                EditorProbeOutcome::Empty => {}
            }
        }

        // Fallback path: ValuePattern for single-line / simple edit controls.
        if let Some(vp) = value_pattern {
            if let Ok(val) = vp.CurrentValue() {
                let raw = val.to_string();
                if is_masked_password_value(&raw) {
                    return EditorProbeOutcome::SensitiveAbort;
                }
                let before = truncate_chars_tail(&raw, MAX_TEXT_BEFORE_CURSOR_CHARS);
                if !before.trim().is_empty() {
                    return sanitize_editor_context(EditorContext {
                        text_before_cursor: before,
                        text_after_cursor: String::new(),
                        selected_text: None,
                    });
                }
            }
        }

        EditorProbeOutcome::Empty
    }
}

unsafe fn extract_from_text_pattern(text_pattern: &IUIAutomationTextPattern) -> EditorProbeOutcome {
    let Ok(selections) = text_pattern.GetSelection() else {
        return EditorProbeOutcome::Empty;
    };
    let Ok(length) = selections.Length() else {
        return EditorProbeOutcome::Empty;
    };
    if length <= 0 {
        return EditorProbeOutcome::Empty;
    }
    let Ok(selection) = selections.GetElement(0) else {
        return EditorProbeOutcome::Empty;
    };

    let selected_raw = selection
        .GetText(MAX_SELECTED_TEXT_CHARS as i32)
        .ok()
        .map(|s| s.to_string())
        .unwrap_or_default();
    if is_masked_password_value(&selected_raw) {
        return EditorProbeOutcome::SensitiveAbort;
    }
    let selected_text = (!selected_raw.trim().is_empty())
        .then(|| truncate_chars_head(&selected_raw, MAX_SELECTED_TEXT_CHARS));

    // Before cursor: clone selection, collapse end to start, move start back 150 chars.
    let before_text = if let Ok(before_range) = selection.Clone() {
        let _ = before_range.MoveEndpointByRange(
            TextPatternRangeEndpoint_End,
            &selection,
            TextPatternRangeEndpoint_Start,
        );
        let _ = before_range.MoveEndpointByUnit(
            TextPatternRangeEndpoint_Start,
            TextUnit_Character,
            -(MAX_TEXT_BEFORE_CURSOR_CHARS as i32),
        );
        before_range
            .GetText(MAX_TEXT_BEFORE_CURSOR_CHARS as i32)
            .ok()
            .map(|s| s.to_string())
            .unwrap_or_default()
    } else {
        String::new()
    };

    if is_masked_password_value(&before_text) {
        return EditorProbeOutcome::SensitiveAbort;
    }

    // After cursor: clone selection, collapse start to end, move end forward 40 chars.
    let after_text = if let Ok(after_range) = selection.Clone() {
        let _ = after_range.MoveEndpointByRange(
            TextPatternRangeEndpoint_Start,
            &selection,
            TextPatternRangeEndpoint_End,
        );
        let _ = after_range.MoveEndpointByUnit(
            TextPatternRangeEndpoint_End,
            TextUnit_Character,
            MAX_TEXT_AFTER_CURSOR_CHARS as i32,
        );
        after_range
            .GetText(MAX_TEXT_AFTER_CURSOR_CHARS as i32)
            .ok()
            .map(|s| s.to_string())
            .unwrap_or_default()
    } else {
        String::new()
    };

    if is_masked_password_value(&after_text) {
        return EditorProbeOutcome::SensitiveAbort;
    }

    if before_text.trim().is_empty() && after_text.trim().is_empty() && selected_text.is_none() {
        return EditorProbeOutcome::Empty;
    }

    EditorProbeOutcome::Context(EditorContext {
        text_before_cursor: truncate_chars_tail(&before_text, MAX_TEXT_BEFORE_CURSOR_CHARS),
        text_after_cursor: truncate_chars_head(&after_text, MAX_TEXT_AFTER_CURSOR_CHARS),
        selected_text,
    })
}

fn sanitize_editor_context(ctx: EditorContext) -> EditorProbeOutcome {
    let before = match sanitize_secret_text(&ctx.text_before_cursor) {
        SanitizedText::DropAll => return EditorProbeOutcome::SensitiveAbort,
        SanitizedText::Clean(s) => s,
    };
    let after = match sanitize_secret_text(&ctx.text_after_cursor) {
        SanitizedText::DropAll => return EditorProbeOutcome::SensitiveAbort,
        SanitizedText::Clean(s) => s,
    };
    let selected = match ctx.selected_text {
        Some(sel) => match sanitize_secret_text(&sel) {
            SanitizedText::DropAll => return EditorProbeOutcome::SensitiveAbort,
            SanitizedText::Clean(s) => (!s.trim().is_empty()).then_some(s),
        },
        None => None,
    };

    if before.trim().is_empty() && after.trim().is_empty() && selected.is_none() {
        return EditorProbeOutcome::Empty;
    }

    EditorProbeOutcome::Context(EditorContext {
        text_before_cursor: before,
        text_after_cursor: after,
        selected_text: selected,
    })
}

// ---------------------------------------------------------------------------
// L2 Single-Window Incremental Capture + Windows.Media.Ocr
// ---------------------------------------------------------------------------

enum OcrProbeOutcome {
    Vocab(ScreenVocabulary),
    Empty,
    SensitiveAbort,
}

struct WindowDcGuard {
    hwnd: HWND,
    hdc: HDC,
}
impl Drop for WindowDcGuard {
    fn drop(&mut self) {
        if !self.hdc.is_invalid() {
            unsafe {
                let _ = ReleaseDC(Some(self.hwnd), self.hdc);
            }
        }
    }
}

struct MemDcGuard(HDC);
impl Drop for MemDcGuard {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            unsafe {
                let _ = DeleteDC(self.0);
            }
        }
    }
}

struct BitmapGuard {
    mem_dc: HDC,
    old_obj: HGDIOBJ,
    bmp: HBITMAP,
}
impl BitmapGuard {
    fn deselect(&mut self) {
        if !self.old_obj.is_invalid() {
            unsafe {
                let _ = SelectObject(self.mem_dc, self.old_obj);
            }
            self.old_obj = HGDIOBJ::default();
        }
    }
}
impl Drop for BitmapGuard {
    fn drop(&mut self) {
        self.deselect();
        if !self.bmp.is_invalid() {
            unsafe {
                let _ = DeleteObject(HGDIOBJ(self.bmp.0));
            }
        }
    }
}

/// Capture a single foreground window's top-down 32bpp BGRA pixel buffer using
/// `PrintWindow(PW_RENDERFULLCONTENT)`. All GDI handles are strictly released
/// via RAII guards, and the bitmap is deselected before `GetDIBits`.
pub(crate) fn capture_window_bgra(raw_hwnd: isize) -> Option<(Vec<u8>, usize, usize)> {
    if raw_hwnd == 0 {
        return None;
    }
    let hwnd = HWND(raw_hwnd as *mut c_void);
    unsafe {
        if !IsWindowVisible(hwnd).as_bool() || IsIconic(hwnd).as_bool() {
            return None;
        }
        let mut rect = RECT::default();
        GetWindowRect(hwnd, &mut rect).ok()?;
        let width = rect.right.saturating_sub(rect.left);
        let height = rect.bottom.saturating_sub(rect.top);
        if width <= 16 || height <= 16 || width > MAX_CAPTURE_DIM || height > MAX_CAPTURE_DIM {
            return None;
        }
        let w = width as usize;
        let h = height as usize;
        let pixels = w.checked_mul(h)?;
        if pixels > MAX_CAPTURE_PIXELS {
            return None;
        }
        let byte_len = pixels.checked_mul(4)?;

        let win_dc = GetWindowDC(Some(hwnd));
        if win_dc.is_invalid() {
            return None;
        }
        let _win_dc_guard = WindowDcGuard { hwnd, hdc: win_dc };

        let mem_dc = CreateCompatibleDC(Some(win_dc));
        if mem_dc.is_invalid() {
            return None;
        }
        let _mem_dc_guard = MemDcGuard(mem_dc);

        let bmp = CreateCompatibleBitmap(win_dc, width, height);
        if bmp.is_invalid() {
            return None;
        }
        let old_obj = SelectObject(mem_dc, HGDIOBJ(bmp.0));
        let mut bmp_guard = BitmapGuard {
            mem_dc,
            old_obj,
            bmp,
        };

        let printed = PrintWindow(hwnd, mem_dc, PRINT_WINDOW_FLAGS(PW_RENDERFULLCONTENT_FLAG))
            .as_bool()
            || PrintWindow(hwnd, mem_dc, PRINT_WINDOW_FLAGS(0)).as_bool();
        // Win32 requires the bitmap to be deselected from the DC before GetDIBits.
        bmp_guard.deselect();
        if !printed {
            return None;
        }

        let mut buf = vec![0u8; byte_len];

        let mut bmi = BITMAPINFO::default();
        bmi.bmiHeader = BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: width,
            // Negative height requests a top-down DIB matching standard row order.
            biHeight: -height,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        };

        let lines = GetDIBits(
            mem_dc,
            bmp,
            0,
            height as u32,
            Some(buf.as_mut_ptr() as *mut c_void),
            &mut bmi,
            DIB_RGB_COLORS,
        );
        if lines == 0 {
            return None;
        }

        Some((buf, w, h))
    }
}

fn collect_window_ocr_l2_from_frame(
    scaled: &[u8],
    sw: usize,
    sh: usize,
    req: &ContextRequest,
    memory: &Mutex<WindowSessionMemory>,
    ocr_manager: Option<&super::ocr_manager::OcrModelManager>,
) -> OcrProbeOutcome {
    if req.cancel.load(Ordering::Acquire) {
        return OcrProbeOutcome::Empty;
    }

    let phash = compute_dhash_64(scaled, sw, sh, true);
    if let Some((cached_phash, cached_terms)) = lookup_resolved_ocr_cache(memory, &req.window) {
        if phash != 0
            && hamming_distance_64(phash, cached_phash) <= PHASH_SIMILARITY_THRESHOLD
            && !cached_terms.is_empty()
        {
            return OcrProbeOutcome::Vocab(ScreenVocabulary {
                source: Some(OcrSource::Cached),
                phash: Some(phash),
                terms: cached_terms,
            });
        }
    }

    if req.cancel.load(Ordering::Acquire) {
        return OcrProbeOutcome::Empty;
    }

    // Prefer downloadable PP-OCRv4 mobile ONNX when downloaded & verified;
    // otherwise fall back seamlessly to Windows WinRT OCR.
    let paddle_lines =
        ocr_manager.and_then(|mgr| mgr.recognize_4bpp_if_ready(scaled, sw, sh, true, &req.cancel));

    if req.cancel.load(Ordering::Acquire) {
        return OcrProbeOutcome::Empty;
    }

    // Respect an explicit `Some(lines)` from PaddleOCR (including `Some(vec![])`
    // on blank/icon-only windows) to avoid double-OCR overhead; only fall back
    // to WinRT when PaddleOCR is unavailable or failed (`None`).
    let raw_lines = match paddle_lines {
        Some(lines) => lines,
        None => match run_winrt_ocr(scaled, sw, sh) {
            Some(lines) => lines,
            None => return OcrProbeOutcome::Empty,
        },
    };

    let Some(terms) = extract_ocr_vocabulary_terms(&raw_lines) else {
        return OcrProbeOutcome::SensitiveAbort;
    };
    if terms.is_empty() {
        return OcrProbeOutcome::Empty;
    }

    OcrProbeOutcome::Vocab(ScreenVocabulary {
        source: Some(OcrSource::Fresh),
        phash: Some(phash),
        terms,
    })
}

fn run_winrt_ocr(bgra: &[u8], width: usize, height: usize) -> Option<Vec<String>> {
    let writer = DataWriter::new().ok()?;
    writer.WriteBytes(bgra).ok()?;
    let buffer = writer.DetachBuffer().ok()?;

    let bitmap = SoftwareBitmap::CreateCopyFromBuffer(
        &buffer,
        BitmapPixelFormat::Bgra8,
        width as i32,
        height as i32,
    )
    .ok()?;

    let engine = OcrEngine::TryCreateFromUserProfileLanguages().ok()?;
    let result = engine.RecognizeAsync(&bitmap).ok()?.get().ok()?;
    let lines = result.Lines().ok()?;

    let mut out = Vec::new();
    for line in lines {
        if let Ok(text) = line.Text() {
            let s = text.to_string();
            if !s.trim().is_empty() {
                out.push(s);
            }
        }
    }
    Some(out)
}

fn collect_window_screenshot_l3_from_frame(
    scaled: &[u8],
    sw: usize,
    sh: usize,
    req: &ContextRequest,
) -> Option<String> {
    if req.cancel.load(Ordering::Acquire) {
        return None;
    }
    let jpeg = encode_bgra_to_jpeg_bounded(scaled, sw, sh, MULTIMODAL_MAX_BYTES)?;
    if req.cancel.load(Ordering::Acquire) {
        return None;
    }
    Some(encode_base64(&jpeg))
}

fn encode_bgra_to_jpeg_bounded(
    bgra: &[u8],
    width: usize,
    height: usize,
    max_bytes: usize,
) -> Option<Vec<u8>> {
    let writer = DataWriter::new().ok()?;
    writer.WriteBytes(bgra).ok()?;
    let buffer = writer.DetachBuffer().ok()?;

    // PrintWindow GDI 32bpp DIBs often leave the 4th byte as 0x00; pass
    // `BitmapAlphaMode::Ignore` so WIC treats the buffer as opaque BGRX.
    let bitmap = SoftwareBitmap::CreateCopyWithAlphaFromBuffer(
        &buffer,
        BitmapPixelFormat::Bgra8,
        width as i32,
        height as i32,
        BitmapAlphaMode::Ignore,
    )
    .ok()?;

    let encoder_id = BitmapEncoder::JpegEncoderId().ok()?;
    let quality_key = HSTRING::from("ImageQuality");

    for quality in [0.75_f32, 0.60_f32, 0.45_f32, 0.35_f32] {
        let stream = InMemoryRandomAccessStream::new().ok()?;
        let props = BitmapPropertySet::new().ok()?;
        let val = PropertyValue::CreateSingle(quality).ok()?;
        let typed = BitmapTypedValue::Create(&val, PropertyType::Single).ok()?;
        props.Insert(&quality_key, &typed).ok()?;

        let encoder = BitmapEncoder::CreateWithEncodingOptionsAsync(encoder_id, &stream, &props)
            .ok()?
            .get()
            .ok()?;
        encoder.SetSoftwareBitmap(&bitmap).ok()?;
        encoder.FlushAsync().ok()?.get().ok()?;

        let size = stream.Size().ok()?;
        if size == 0 || size as usize > max_bytes {
            continue;
        }
        let len = u32::try_from(size).ok()?;
        let input = stream.GetInputStreamAt(0).ok()?;
        let reader = DataReader::CreateDataReader(&input).ok()?;
        let loaded = reader.LoadAsync(len).ok()?.get().ok()?;
        if loaded == 0 || loaded as usize > max_bytes {
            continue;
        }
        let mut out = vec![0u8; loaded as usize];
        reader.ReadBytes(&mut out).ok()?;
        return Some(out);
    }

    None
}
