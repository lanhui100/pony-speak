//! Pure-Rust on-device PP-OCRv4 Mobile inference engine powered by `tract-onnx`.
//!
//! - Zero native DLLs or Python runtime dependencies (reuses `tract-onnx`).
//! - Uses `ch_PP-OCRv4_det_infer.onnx` (768x448) + `ch_PP-OCRv4_rec_infer.onnx`
//!   (dual width buckets: 48x320 and 48x640) with the 6,625-class CJK/ASCII
//!   character dictionary embedded directly inside the `rec` ONNX metadata.
//! - Designed for asynchronous background execution on the context worker with
//!   cooperative cancellation between text boxes and bounded box count.

use std::collections::VecDeque;
use std::io::Cursor;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{anyhow, Context, Result};
use tract_onnx::prelude::*;

/// Subdirectory under the app data directory where OCR ONNX models are stored.
pub const PADDLE_OCR_MODEL_SUBDIR: &str = "models/ocr";

/// Immutable HuggingFace `SWHL/RapidOCR` commit pinning verified PP-OCRv4 files.
pub const PADDLE_OCR_HF_COMMIT: &str = "1cfba2e90fc938db55889873735088de210cc173";

pub const PADDLE_OCR_DET_FILENAME: &str = "ch_PP-OCRv4_det_infer.onnx";
pub const PADDLE_OCR_DET_URL: &str = "https://huggingface.co/SWHL/RapidOCR/resolve/1cfba2e90fc938db55889873735088de210cc173/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx";
/// Ordered mirrors for `ch_PP-OCRv4_det_infer.onnx` (all verified against
/// `PADDLE_OCR_DET_SIZE_BYTES` and `PADDLE_OCR_DET_SHA256`). ModelScope is
/// tried first so downloads succeed reliably in China as well as globally,
/// with Hugging Face and hf-mirror as automatic fallbacks.
pub const PADDLE_OCR_DET_URLS: &[&str] = &[
    "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.4.0/onnx/PP-OCRv4/det/ch_PP-OCRv4_det_infer.onnx",
    PADDLE_OCR_DET_URL,
    "https://hf-mirror.com/SWHL/RapidOCR/resolve/1cfba2e90fc938db55889873735088de210cc173/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
];
pub const PADDLE_OCR_DET_SIZE_BYTES: u64 = 4_745_517;
pub const PADDLE_OCR_DET_SHA256: &str =
    "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9";

pub const PADDLE_OCR_REC_FILENAME: &str = "ch_PP-OCRv4_rec_infer.onnx";
pub const PADDLE_OCR_REC_URL: &str = "https://huggingface.co/SWHL/RapidOCR/resolve/1cfba2e90fc938db55889873735088de210cc173/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx";
/// Ordered mirrors for `ch_PP-OCRv4_rec_infer.onnx` (all verified against
/// `PADDLE_OCR_REC_SIZE_BYTES` and `PADDLE_OCR_REC_SHA256`).
pub const PADDLE_OCR_REC_URLS: &[&str] = &[
    "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.4.0/onnx/PP-OCRv4/rec/ch_PP-OCRv4_rec_infer.onnx",
    PADDLE_OCR_REC_URL,
    "https://hf-mirror.com/SWHL/RapidOCR/resolve/1cfba2e90fc938db55889873735088de210cc173/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx",
];
pub const PADDLE_OCR_REC_SIZE_BYTES: u64 = 10_857_958;
pub const PADDLE_OCR_REC_SHA256: &str =
    "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b";

pub const PADDLE_OCR_TOTAL_SIZE_BYTES: u64 = PADDLE_OCR_DET_SIZE_BYTES + PADDLE_OCR_REC_SIZE_BYTES;

const DET_WIDTH: usize = 768;
const DET_HEIGHT: usize = 448;
const DET_PROB_THRESHOLD: f32 = 0.30;

const REC_HEIGHT: usize = 48;
const REC_BUCKET_SHORT_W: usize = 320;
const REC_BUCKET_WIDE_W: usize = 640;

/// Cap recognized text boxes per frame so even dense screens finish promptly
/// without starving local ASR on CPU-only machines.
pub const MAX_PADDLE_OCR_BOXES: usize = 32;

/// Hard upper bound on input pixel count (~16 MP) to guard against OOM spikes
/// from malformed or extreme multi-monitor captures.
const MAX_OCR_INPUT_PIXELS: usize = 4096 * 4096;

/// Upper bound on raw BFS components collected before sorting/truncation.
const MAX_RAW_BOX_CANDIDATES: usize = 512;

/// Minimum connected-component dimensions in `det` space to suppress speckles.
const MIN_BOX_AREA: usize = 10;
const MIN_BOX_WIDTH: usize = 5;
const MIN_BOX_HEIGHT: usize = 4;

type RunnableModel = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

/// Loaded PP-OCRv4 Mobile ONNX inference engine (lazy-loaded & cached in RAM).
pub struct PaddleOcrEngine {
    det: RunnableModel,
    rec_short: RunnableModel,
    rec_wide: RunnableModel,
    chars: Vec<String>,
}

impl PaddleOcrEngine {
    /// Load and optimize `det` + dual-bucket `rec` models from disk and extract
    /// the embedded character dictionary from `rec_path` ONNX metadata.
    pub fn load(det_path: &Path, rec_path: &Path) -> Result<Self> {
        let det_bytes =
            std::fs::read(det_path).context("Failed to read PP-OCRv4 det model from disk")?;
        let rec_bytes =
            std::fs::read(rec_path).context("Failed to read PP-OCRv4 rec model from disk")?;
        Self::load_from_bytes(&det_bytes, &rec_bytes)
    }

    /// Load and optimize `det` + dual-bucket `rec` models directly from
    /// already-verified in-memory buffers (eliminating any TOCTOU gap between
    /// SHA-256 verification and model loading).
    pub fn load_from_bytes(det_bytes: &[u8], rec_bytes: &[u8]) -> Result<Self> {
        let proto_rec = tract_onnx::onnx()
            .proto_model_for_read(&mut Cursor::new(rec_bytes))
            .context("Failed to parse PP-OCRv4 rec ONNX metadata")?;

        let mut chars: Vec<String> = Vec::with_capacity(6700);
        chars.push(String::new()); // index 0 = CTC blank
        for prop in &proto_rec.metadata_props {
            if prop.key == "character" {
                for line in prop.value.lines() {
                    chars.push(line.to_string());
                }
            }
        }
        if chars.len() <= 1 {
            return Err(anyhow!(
                "PP-OCRv4 rec model is missing embedded 'character' dictionary metadata"
            ));
        }
        // PaddleOCR appends a trailing space class after the dictionary entries.
        chars.push(" ".to_string());

        let det = tract_onnx::onnx()
            .model_for_read(&mut Cursor::new(det_bytes))
            .context("Failed to parse PP-OCRv4 det model")?
            .with_input_fact(0, f32::fact([1, 3, DET_HEIGHT, DET_WIDTH]).into())
            .context("Failed to bind PP-OCRv4 det input shape")?
            .into_optimized()
            .context("Failed to optimize PP-OCRv4 det model")?
            .into_runnable()
            .context("Failed to build PP-OCRv4 det runnable plan")?;

        let rec_short = tract_onnx::onnx()
            .model_for_read(&mut Cursor::new(rec_bytes))
            .context("Failed to parse PP-OCRv4 short rec model")?
            .with_input_fact(0, f32::fact([1, 3, REC_HEIGHT, REC_BUCKET_SHORT_W]).into())
            .context("Failed to bind PP-OCRv4 short rec input shape")?
            .into_optimized()
            .context("Failed to optimize PP-OCRv4 short rec model")?
            .into_runnable()
            .context("Failed to build PP-OCRv4 short rec runnable plan")?;

        let rec_wide = tract_onnx::onnx()
            .model_for_read(&mut Cursor::new(rec_bytes))
            .context("Failed to parse PP-OCRv4 wide rec model")?
            .with_input_fact(0, f32::fact([1, 3, REC_HEIGHT, REC_BUCKET_WIDE_W]).into())
            .context("Failed to bind PP-OCRv4 wide rec input shape")?
            .into_optimized()
            .context("Failed to optimize PP-OCRv4 wide rec model")?
            .into_runnable()
            .context("Failed to build PP-OCRv4 wide rec runnable plan")?;

        Ok(Self {
            det,
            rec_short,
            rec_wide,
            chars,
        })
    }

    /// Run DBNet text detection and CTC recognition on a packed 4-byte-per-pixel
    /// frame (`BGRA` when `is_bgra == true`, `RGBA` otherwise).
    ///
    /// Cooperatively checks `cancel` before detection, right after detection,
    /// and before each cropped line; returns `Ok(Vec::new())` on cancellation.
    pub fn recognize_4bpp(
        &self,
        pixels: &[u8],
        width: usize,
        height: usize,
        is_bgra: bool,
        cancel: &AtomicBool,
    ) -> Result<Vec<String>> {
        if cancel.load(Ordering::Acquire) || width == 0 || height == 0 {
            return Ok(Vec::new());
        }
        let pixel_count = width
            .checked_mul(height)
            .ok_or_else(|| anyhow!("Image dimensions overflow pixel count"))?;
        if pixel_count > MAX_OCR_INPUT_PIXELS {
            return Err(anyhow!(
                "Image pixel count {} exceeds safety cap {}",
                pixel_count,
                MAX_OCR_INPUT_PIXELS
            ));
        }
        let expected_len = pixel_count
            .checked_mul(4)
            .ok_or_else(|| anyhow!("Image dimensions overflow buffer size"))?;
        if pixels.len() < expected_len {
            return Err(anyhow!(
                "Image buffer too small: got {} bytes, expected at least {}",
                pixels.len(),
                expected_len
            ));
        }

        let rgb = unpack_4bpp_to_rgb(&pixels[..expected_len], is_bgra);
        let det_rgb = resize_rgb_bilinear(&rgb, width, height, DET_WIDTH, DET_HEIGHT);

        if cancel.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }

        // PaddleOCR DBNet detector expects BGR channel order normalized with
        // ImageNet mean/std ([0.485, 0.456, 0.406] / [0.229, 0.224, 0.225]).
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const STD: [f32; 3] = [0.229, 0.224, 0.225];
        let plane = DET_HEIGHT * DET_WIDTH;
        let mut det_input = vec![0f32; 3 * plane];
        for y in 0..DET_HEIGHT {
            for x in 0..DET_WIDTH {
                let p = (y * DET_WIDTH + x) * 3;
                let dst_idx = y * DET_WIDTH + x;
                for c in 0..3 {
                    let bgr_c = 2 - c;
                    det_input[c * plane + dst_idx] =
                        (det_rgb[p + bgr_c] as f32 / 255.0 - MEAN[c]) / STD[c];
                }
            }
        }

        let det_tensor =
            tract_ndarray::Array4::from_shape_vec((1, 3, DET_HEIGHT, DET_WIDTH), det_input)
                .context("Failed to construct PP-OCRv4 det tensor")?
                .into_tensor();
        let det_out = self
            .det
            .run(tvec!(det_tensor.into()))
            .context("PP-OCRv4 det inference failed")?;

        if cancel.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }

        let det_first = det_out
            .first()
            .ok_or_else(|| anyhow!("PP-OCRv4 det model returned empty output"))?;
        let det_view = det_first
            .to_array_view::<f32>()
            .context("PP-OCRv4 det output is not f32")?;
        if det_view.shape() != [1, 1, DET_HEIGHT, DET_WIDTH] {
            return Err(anyhow!(
                "Unexpected PP-OCRv4 det output shape: {:?}",
                det_view.shape()
            ));
        }

        let owned_prob: Vec<f32>;
        let prob_slice: &[f32] = if let Some(slice) = det_view.as_slice() {
            slice
        } else {
            owned_prob = det_view.iter().copied().collect();
            &owned_prob
        };

        let mut boxes = extract_text_boxes(prob_slice, DET_WIDTH, DET_HEIGHT, DET_PROB_THRESHOLD);
        if boxes.len() > MAX_PADDLE_OCR_BOXES {
            boxes.truncate(MAX_PADDLE_OCR_BOXES);
        }

        let scale_x = width as f32 / DET_WIDTH as f32;
        let scale_y = height as f32 / DET_HEIGHT as f32;
        let mut lines = Vec::with_capacity(boxes.len());

        for (bx0, by0, bx1, by1) in boxes {
            if cancel.load(Ordering::Acquire) {
                return Ok(Vec::new());
            }
            let sx0 = ((bx0 as f32) * scale_x).floor().max(0.0) as usize;
            let sy0 = ((by0 as f32) * scale_y).floor().max(0.0) as usize;
            let sx1 = (((bx1 as f32) * scale_x).ceil() as usize).min(width - 1);
            let sy1 = (((by1 as f32) * scale_y).ceil() as usize).min(height - 1);
            if sx1 < sx0 || sy1 < sy0 {
                continue;
            }
            let cw = sx1 - sx0 + 1;
            let ch = sy1 - sy0 + 1;
            if cw < 4 || ch < 4 {
                continue;
            }

            let natural_w = ((cw as f32) * (REC_HEIGHT as f32 / ch as f32)).round() as usize;
            let (bucket_w, model) = if natural_w > REC_BUCKET_SHORT_W {
                (REC_BUCKET_WIDE_W, &self.rec_wide)
            } else {
                (REC_BUCKET_SHORT_W, &self.rec_short)
            };
            let target_w = natural_w.clamp(8, bucket_w);
            let resized = resize_rgb_subrect_bilinear(
                &rgb, width, height, sx0, sy0, cw, ch, target_w, REC_HEIGHT,
            );

            let rec_plane = REC_HEIGHT * bucket_w;
            let mut rec_input = vec![0f32; 3 * rec_plane];
            for y in 0..REC_HEIGHT {
                for x in 0..target_w {
                    let p = (y * target_w + x) * 3;
                    let dst_idx = y * bucket_w + x;
                    // PaddleOCR rec expects BGR normalized to [-1.0, 1.0].
                    for c in 0..3 {
                        let bgr_c = 2 - c;
                        rec_input[c * rec_plane + dst_idx] =
                            (resized[p + bgr_c] as f32 / 255.0 - 0.5) / 0.5;
                    }
                }
            }

            let rec_tensor =
                tract_ndarray::Array4::from_shape_vec((1, 3, REC_HEIGHT, bucket_w), rec_input)
                    .context("Failed to construct PP-OCRv4 rec tensor")?
                    .into_tensor();
            let rec_out = match model.run(tvec!(rec_tensor.into())) {
                Ok(out) => out,
                Err(_) => continue,
            };
            let Some(rec_first) = rec_out.first() else {
                continue;
            };
            let Ok(logits) = rec_first.to_array_view::<f32>() else {
                continue;
            };
            let shape = logits.shape();
            if shape.len() != 3 || shape[0] == 0 {
                continue;
            }
            let seq_len = shape[1];
            let num_classes = shape[2];
            let decoded =
                ctc_greedy_decode(seq_len, num_classes, |t, k| logits[[0, t, k]], &self.chars);
            let trimmed = decoded.trim();
            if !trimmed.is_empty() {
                lines.push(trimmed.to_string());
            }
        }

        Ok(lines)
    }
}

/// Convert packed 4bpp `BGRA` or `RGBA` pixels into packed 3bpp `RGB`.
fn unpack_4bpp_to_rgb(pixels: &[u8], is_bgra: bool) -> Vec<u8> {
    let pixel_count = pixels.len() / 4;
    let mut rgb = Vec::with_capacity(pixel_count * 3);
    if is_bgra {
        for chunk in pixels.chunks_exact(4) {
            rgb.push(chunk[2]);
            rgb.push(chunk[1]);
            rgb.push(chunk[0]);
        }
    } else {
        for chunk in pixels.chunks_exact(4) {
            rgb.push(chunk[0]);
            rgb.push(chunk[1]);
            rgb.push(chunk[2]);
        }
    }
    rgb
}

/// Bilinear resize for packed 3bpp `RGB` buffers.
fn resize_rgb_bilinear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    resize_rgb_subrect_bilinear(src, sw, sh, 0, 0, sw, sh, dw, dh)
}

/// Bilinear resize directly from a sub-rectangle `(sx0, sy0, cw, ch)` inside a
/// packed 3bpp `RGB` buffer of dimensions `(sw, sh)`, avoiding intermediate
/// crop allocations and precomputing per-column interpolation coordinates.
#[allow(clippy::too_many_arguments)]
fn resize_rgb_subrect_bilinear(
    src: &[u8],
    sw: usize,
    sh: usize,
    sx0: usize,
    sy0: usize,
    cw: usize,
    ch: usize,
    dw: usize,
    dh: usize,
) -> Vec<u8> {
    if sw == 0 || sh == 0 || cw == 0 || ch == 0 || dw == 0 || dh == 0 {
        return Vec::new();
    }
    let Some(src_expected) = sw.checked_mul(sh).and_then(|n| n.checked_mul(3)) else {
        return Vec::new();
    };
    if src.len() < src_expected {
        return Vec::new();
    }
    if sx0.saturating_add(cw) > sw || sy0.saturating_add(ch) > sh {
        return Vec::new();
    }
    let Some(dst_len) = dw.checked_mul(dh).and_then(|n| n.checked_mul(3)) else {
        return Vec::new();
    };

    // Precompute horizontal sampling coordinates and weights once per column.
    let mut x_map: Vec<(usize, usize, f32)> = Vec::with_capacity(dw);
    let max_cx = cw.saturating_sub(1);
    for x in 0..dw {
        let fx = (x as f32 + 0.5) * (cw as f32 / dw as f32) - 0.5;
        let lx0 = if fx <= 0.0 {
            0
        } else {
            (fx.floor() as usize).min(max_cx)
        };
        let lx1 = (lx0 + 1).min(max_cx);
        let wx = (fx - lx0 as f32).clamp(0.0, 1.0);
        x_map.push((sx0 + lx0, sx0 + lx1, wx));
    }

    let mut dst = vec![0u8; dst_len];
    let max_cy = ch.saturating_sub(1);
    for y in 0..dh {
        let fy = (y as f32 + 0.5) * (ch as f32 / dh as f32) - 0.5;
        let ly0 = if fy <= 0.0 {
            0
        } else {
            (fy.floor() as usize).min(max_cy)
        };
        let ly1 = (ly0 + 1).min(max_cy);
        let wy = (fy - ly0 as f32).clamp(0.0, 1.0);
        let wy0 = 1.0 - wy;
        let row0 = (sy0 + ly0) * sw;
        let row1 = (sy0 + ly1) * sw;

        for (x, &(x0, x1, wx)) in x_map.iter().enumerate() {
            let wx0 = 1.0 - wx;
            let w00 = wx0 * wy0;
            let w10 = wx * wy0;
            let w01 = wx0 * wy;
            let w11 = wx * wy;
            let i00 = (row0 + x0) * 3;
            let i10 = (row0 + x1) * 3;
            let i01 = (row1 + x0) * 3;
            let i11 = (row1 + x1) * 3;
            let out_off = (y * dw + x) * 3;
            for c in 0..3 {
                let v = src[i00 + c] as f32 * w00
                    + src[i10 + c] as f32 * w10
                    + src[i01 + c] as f32 * w01
                    + src[i11 + c] as f32 * w11;
                dst[out_off + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    dst
}

/// Extract axis-aligned text bounding boxes from a DBNet probability map via
/// 4-connected components with unclip padding, ordered top-to-bottom then
/// left-to-right.
fn extract_text_boxes(
    prob: &[f32],
    w: usize,
    h: usize,
    thresh: f32,
) -> Vec<(usize, usize, usize, usize)> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let Some(total) = w.checked_mul(h) else {
        return Vec::new();
    };
    if prob.len() < total {
        return Vec::new();
    }
    let mut visited = vec![false; total];
    let mut boxes = Vec::new();
    let mut q = VecDeque::new();

    'outer: for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            // Negated `>=` treats NaN consistently as below-threshold background.
            if visited[idx] || !(prob[idx] >= thresh) {
                continue;
            }
            visited[idx] = true;
            q.push_back((x, y));
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (x, x, y, y);
            let mut area = 0usize;
            while let Some((cx, cy)) = q.pop_front() {
                area += 1;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);
                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                        let nidx = ny as usize * w + nx as usize;
                        if !visited[nidx] && prob[nidx] >= thresh {
                            visited[nidx] = true;
                            q.push_back((nx as usize, ny as usize));
                        }
                    }
                }
            }
            let bw = max_x - min_x + 1;
            let bh = max_y - min_y + 1;
            if area >= MIN_BOX_AREA && bw >= MIN_BOX_WIDTH && bh >= MIN_BOX_HEIGHT {
                // DBNet predicts shrunk text cores; expand proportionally to line height.
                let pad_y = ((bh as f32) * 0.55).ceil() as usize + 2;
                let pad_x = ((bh as f32) * 0.45).ceil() as usize + 4;
                let x0 = min_x.saturating_sub(pad_x);
                let y0 = min_y.saturating_sub(pad_y);
                let x1 = max_x.saturating_add(pad_x).min(w - 1);
                let y1 = max_y.saturating_add(pad_y).min(h - 1);
                boxes.push((x0, y0, x1, y1));
                if boxes.len() >= MAX_RAW_BOX_CANDIDATES {
                    break 'outer;
                }
            }
        }
    }

    // Group roughly by horizontal band (12px buckets) then left-to-right.
    boxes.sort_by_key(|b| (b.1 / 12, b.0));
    boxes
}

/// Standard CTC greedy decoder collapsing consecutive duplicates and skipping
/// index 0 (CTC blank).
fn ctc_greedy_decode<F>(seq_len: usize, num_classes: usize, logit_at: F, chars: &[String]) -> String
where
    F: Fn(usize, usize) -> f32,
{
    let mut text = String::new();
    let mut prev_idx = 0usize;
    for t in 0..seq_len {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for k in 0..num_classes {
            let v = logit_at(t, k);
            if v > best_val {
                best_val = v;
                best_idx = k;
            }
        }
        if best_idx != 0 && best_idx != prev_idx {
            if let Some(ch_str) = chars.get(best_idx) {
                text.push_str(ch_str);
            }
        }
        prev_idx = best_idx;
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpack_4bpp_converts_bgra_and_rgba_accurately() {
        let bgra = [10u8, 20, 30, 255, 40, 50, 60, 128];
        assert_eq!(
            unpack_4bpp_to_rgb(&bgra, true),
            vec![30, 20, 10, 60, 50, 40]
        );
        assert_eq!(
            unpack_4bpp_to_rgb(&bgra, false),
            vec![10, 20, 30, 40, 50, 60]
        );
    }

    #[test]
    fn ctc_greedy_decode_collapses_repeats_and_skips_blanks() {
        let chars: Vec<String> = ["", "j", "o", "b", " ", "c"]
            .into_iter()
            .map(String::from)
            .collect();
        // Sequence: [0, 1, 1, 2, 0, 2, 3, 4, 5] -> "joob c"
        let winners = [0usize, 1, 1, 2, 0, 2, 3, 4, 5];
        let out = ctc_greedy_decode(
            winners.len(),
            chars.len(),
            |t, k| if k == winners[t] { 10.0 } else { -1.0 },
            &chars,
        );
        assert_eq!(out, "joob c");
    }

    #[test]
    fn extract_text_boxes_detects_orders_and_ignores_nan_and_overflow() {
        let (w, h) = (64, 48);
        let mut prob = vec![0.0f32; w * h];
        // Region 1 at (30..40, 4..10)
        for y in 4..10 {
            for x in 30..40 {
                prob[y * w + x] = 0.9;
            }
        }
        // Region 2 at (4..14, 4..10) — same band, left of Region 1
        for y in 4..10 {
            for x in 4..14 {
                prob[y * w + x] = 0.9;
            }
        }
        // NaN block must never seed foreground components
        for y in 20..28 {
            for x in 20..30 {
                prob[y * w + x] = f32::NAN;
            }
        }
        // Tiny noise dot (2x2) — must be ignored
        for y in 30..32 {
            for x in 10..12 {
                prob[y * w + x] = 0.95;
            }
        }

        let boxes = extract_text_boxes(&prob, w, h, 0.3);
        assert_eq!(boxes.len(), 2);
        // Left box comes before right box in the same horizontal band.
        assert!(boxes[0].0 < boxes[1].0);
        // Coordinates are clamped within image bounds.
        for &(x0, y0, x1, y1) in &boxes {
            assert!(x0 <= x1 && x1 < w);
            assert!(y0 <= y1 && y1 < h);
        }

        // Overflowing dimensions must return empty safely without panic.
        assert!(extract_text_boxes(&prob, usize::MAX, 2, 0.3).is_empty());
    }

    #[test]
    fn resize_rgb_bilinear_handles_zero_malformed_and_solid_color() {
        assert!(resize_rgb_bilinear(&[], 0, 0, 10, 10).is_empty());
        assert!(resize_rgb_bilinear(&[0u8; 3], 10, 10, 4, 4).is_empty());
        let solid = vec![100u8, 150, 200].repeat(4 * 4);
        let resized = resize_rgb_bilinear(&solid, 4, 4, 8, 6);
        assert_eq!(resized.len(), 8 * 6 * 3);
        assert_eq!(&resized[0..3], &[100, 150, 200]);
        assert_eq!(&resized[resized.len() - 3..], &[100, 150, 200]);
    }
}
