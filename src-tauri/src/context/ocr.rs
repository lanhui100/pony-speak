//! Cross-platform L2 screen-context helpers:
//! - 64-bit grayscale difference hash (dHash) & Hamming distance for incremental
//!   screen change detection.
//! - Noise-filtered OCR vocabulary extraction with mandatory secret sanitization.
//! - Fast BGRA downscaling and zero-dependency RFC 4648 base64 encoding.

use std::collections::HashSet;
use std::time::Duration;

use super::sanitizer::{sanitize_secret_text, sanitize_vocabulary_terms, SanitizedText};

/// Maximum Hamming distance (out of 64 bits) between two window frames to
/// consider the screen visually unchanged and reuse cached OCR terms.
pub const PHASH_SIMILARITY_THRESHOLD: u32 = 4;

/// Maximum lifetime of cached per-window OCR vocabulary before forcing a fresh
/// OCR pass even when pHash matches.
pub const OCR_CACHE_TTL: Duration = Duration::from_secs(60);

/// Maximum number of deduplicated OCR vocabulary terms emitted per snapshot.
pub const MAX_OCR_TERMS: usize = 80;

/// Compute a deterministic 64-bit grayscale difference hash (9x8 dHash) from a
/// packed 4-byte-per-pixel image buffer (`BGRA` when `is_bgra == true`, `RGBA`
/// otherwise).
///
/// Returns `0` for empty or malformed buffers.
pub fn compute_dhash_64(pixels: &[u8], width: usize, height: usize, is_bgra: bool) -> u64 {
    if width == 0 || height == 0 {
        return 0;
    }
    let Some(expected_len) = width.checked_mul(height).and_then(|n| n.checked_mul(4)) else {
        return 0;
    };
    if pixels.len() < expected_len {
        return 0;
    }

    // Sample a 9x8 grayscale grid using box-area averaging for noise resilience.
    let mut grid = [0u32; 9 * 8];
    for gy in 0..8usize {
        let y0 = gy * height / 8;
        let y1 = ((gy + 1) * height / 8).max(y0 + 1).min(height);
        for gx in 0..9usize {
            let x0 = gx * width / 9;
            let x1 = ((gx + 1) * width / 9).max(x0 + 1).min(width);
            let mut sum = 0u64;
            let mut count = 0u64;
            for y in y0..y1 {
                let row_off = y * width * 4;
                for x in x0..x1 {
                    let off = row_off + x * 4;
                    let (r, g, b) = if is_bgra {
                        (
                            pixels[off + 2] as u64,
                            pixels[off + 1] as u64,
                            pixels[off] as u64,
                        )
                    } else {
                        (
                            pixels[off] as u64,
                            pixels[off + 1] as u64,
                            pixels[off + 2] as u64,
                        )
                    };
                    // Standard Rec.601 integer luma approximation (0..255).
                    sum += (299 * r + 587 * g + 114 * b) / 1000;
                    count += 1;
                }
            }
            grid[gy * 9 + gx] = if count > 0 { (sum / count) as u32 } else { 0 };
        }
    }

    let mut hash = 0u64;
    let mut bit = 0u32;
    for gy in 0..8usize {
        for gx in 0..8usize {
            if grid[gy * 9 + gx] > grid[gy * 9 + gx + 1] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

/// Bitwise Hamming distance between two 64-bit perceptual hashes.
#[inline]
pub fn hamming_distance_64(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Downscale a packed 4-byte-per-pixel buffer so its longest edge is at most
/// `max_edge`, preserving aspect ratio. Returns the original dimensions and a
/// cloned slice when already within bounds.
pub fn downscale_4bpp_max_edge(
    pixels: &[u8],
    width: usize,
    height: usize,
    max_edge: usize,
) -> Option<(Vec<u8>, usize, usize)> {
    if width == 0 || height == 0 || max_edge == 0 {
        return None;
    }
    let expected_len = width.checked_mul(height)?.checked_mul(4)?;
    if pixels.len() < expected_len {
        return None;
    }

    let longest = width.max(height);
    if longest <= max_edge {
        return Some((pixels[..expected_len].to_vec(), width, height));
    }

    let dst_w = ((width as u64 * max_edge as u64) / longest as u64).max(1) as usize;
    let dst_h = ((height as u64 * max_edge as u64) / longest as u64).max(1) as usize;
    let mut out = vec![0u8; dst_w * dst_h * 4];

    // Box-area averaging preserves thin 1px UI/IDE typography strokes instead
    // of dropping them like nearest-neighbor point sampling.
    for dy in 0..dst_h {
        let sy0 = ((dy as u64 * height as u64) / dst_h as u64) as usize;
        let sy1 = ((((dy + 1) as u64 * height as u64) / dst_h as u64) as usize)
            .max(sy0 + 1)
            .min(height);
        let dst_row = dy * dst_w * 4;
        for dx in 0..dst_w {
            let sx0 = ((dx as u64 * width as u64) / dst_w as u64) as usize;
            let sx1 = ((((dx + 1) as u64 * width as u64) / dst_w as u64) as usize)
                .max(sx0 + 1)
                .min(width);
            let mut sum = [0u64; 4];
            let mut count = 0u64;
            for sy in sy0..sy1 {
                let src_row = sy * width * 4;
                for sx in sx0..sx1 {
                    let s_off = src_row + sx * 4;
                    sum[0] += pixels[s_off] as u64;
                    sum[1] += pixels[s_off + 1] as u64;
                    sum[2] += pixels[s_off + 2] as u64;
                    sum[3] += pixels[s_off + 3] as u64;
                    count += 1;
                }
            }
            let d_off = dst_row + dx * 4;
            let half = count / 2;
            out[d_off] = ((sum[0] + half) / count) as u8;
            out[d_off + 1] = ((sum[1] + half) / count) as u8;
            out[d_off + 2] = ((sum[2] + half) / count) as u8;
            out[d_off + 3] = ((sum[3] + half) / count) as u8;
        }
    }

    Some((out, dst_w, dst_h))
}

/// Standard UI chrome / menu / status-bar stopwords filtered out from OCR lines.
fn is_ui_noise_token(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "file"
            | "files"
            | "edit"
            | "editor"
            | "editors"
            | "view"
            | "selection"
            | "go"
            | "run"
            | "terminal"
            | "window"
            | "help"
            | "search"
            | "settings"
            | "preferences"
            | "back"
            | "forward"
            | "next"
            | "cancel"
            | "save"
            | "close"
            | "open"
            | "copy"
            | "paste"
            | "cut"
            | "undo"
            | "redo"
            | "delete"
            | "share"
            | "export"
            | "import"
            | "loading"
            | "wi-fi"
            | "wifi"
            | "am"
            | "pm"
            | "utf-8"
            | "crlf"
            | "lf"
            | "spaces"
            | "explorer"
            | "problems"
            | "ports"
            | "extensions"
            | "outline"
            | "timeline"
            | "notifications"
            | "split"
            | "tab"
            | "tabs"
            | "show"
            | "hide"
            | "refresh"
            | "reload"
            | "toggle"
            | "minimize"
            | "maximize"
            | "restore"
            | "menu"
            | "bookmark"
            | "bookmarks"
            | "downloads"
            | "inspect"
            | "elements"
            | "recorder"
            | "folders"
            | "panel"
            | "sidebar"
            | "find"
            | "replace"
            | "marketplace"
            | "文件"
            | "编辑"
            | "视图"
            | "窗口"
            | "帮助"
            | "设置"
            | "搜索"
            | "取消"
            | "确定"
            | "保存"
            | "关闭"
            | "发送"
            | "复制"
            | "粘贴"
            | "删除"
    )
}

fn is_numeric_or_timestamp(token: &str) -> bool {
    if token.is_empty() {
        return true;
    }
    token.chars().all(|c| {
        c.is_ascii_digit()
            || matches!(
                c,
                ':' | '-' | '/' | '.' | '%' | ',' | '+' | '(' | ')' | '年' | '月' | '日'
            )
    })
}

fn is_cjk(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c) || ('\u{3400}'..='\u{4DBF}').contains(&c)
}

fn is_common_english_stopword(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "to" | "of"
            | "in"
            | "is"
            | "on"
            | "at"
            | "by"
            | "or"
            | "as"
            | "if"
            | "an"
            | "be"
            | "do"
            | "it"
            | "we"
            | "my"
            | "up"
            | "no"
            | "so"
            | "fn"
            | "let"
            | "mut"
            | "pub"
            | "mod"
            | "impl"
            | "struct"
            | "enum"
            | "trait"
            | "const"
            | "static"
            | "async"
            | "await"
            | "return"
            | "match"
            | "else"
            | "self"
            | "super"
            | "crate"
            | "def"
            | "class"
            | "var"
            | "void"
            | "public"
            | "private"
            | "string"
            | "error"
            | "bool"
            | "the"
            | "and"
            | "for"
            | "with"
            | "from"
            | "this"
            | "that"
            | "your"
            | "have"
            | "will"
            | "are"
            | "not"
            | "but"
            | "can"
            | "was"
            | "were"
            | "has"
            | "had"
            | "you"
            | "our"
            | "its"
            | "out"
            | "use"
            | "get"
            | "set"
            | "add"
            | "into"
            | "onto"
            | "over"
            | "then"
            | "than"
            | "when"
            | "what"
            | "where"
            | "which"
            | "while"
            | "about"
            | "after"
            | "before"
            | "between"
            | "under"
            | "above"
            | "below"
            | "other"
            | "their"
            | "there"
            | "these"
            | "those"
            | "been"
            | "being"
            | "does"
            | "did"
            | "done"
            | "just"
            | "only"
            | "also"
            | "very"
            | "here"
            | "some"
            | "any"
            | "each"
            | "every"
            | "both"
            | "such"
            | "make"
            | "made"
            | "like"
            | "click"
            | "press"
            | "enter"
            | "type"
            | "line"
            | "lines"
            | "item"
            | "items"
            | "page"
            | "text"
            | "true"
            | "false"
            | "null"
            | "none"
    )
}

/// Extract clean, bounded, high-signal proper nouns and technical terms from
/// raw on-device OCR text lines.
///
/// Returns `None` if secret sanitization detects a private key or bulk `.env`
/// block anywhere on screen (fail closed).
pub fn extract_ocr_vocabulary_terms(raw_lines: &[String]) -> Option<Vec<String>> {
    if raw_lines.is_empty() {
        return Some(Vec::new());
    }

    let joined = raw_lines.join("\n");
    let cleaned_block = match sanitize_secret_text(&joined) {
        SanitizedText::DropAll => return None,
        SanitizedText::Clean(c) => c,
    };

    let mut high_signal_tech: Vec<String> = Vec::new();
    let mut phrase_ascii: Vec<String> = Vec::new();
    let mut generic_ascii: Vec<String> = Vec::new();
    let mut cjk_candidates: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for line in cleaned_block.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.len() > 400 {
            continue;
        }
        // Skip URLs and obvious file paths.
        if trimmed.starts_with("http://")
            || trimmed.starts_with("https://")
            || trimmed.starts_with("file://")
        {
            continue;
        }

        // Split by punctuation/delimiters first so adjacent space-separated
        // English product/project phrases (e.g. "job copilot", "Job Copilot")
        // can be captured alongside single technical identifiers.
        for clause in trimmed.split(|c: char| {
            matches!(
                c,
                ',' | ';'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | '"'
                    | '\''
                    | '`'
                    | '<'
                    | '>'
                    | '|'
                    | '，'
                    | '。'
                    | '、'
                    | '：'
                    | '；'
                    | '（'
                    | '）'
                    | '【'
                    | '】'
                    | '《'
                    | '》'
            )
        }) {
            let mut prev_phrase_word: Option<String> = None;

            for raw_word in clause.split_whitespace() {
                let token = raw_word.trim_matches(|c: char| {
                    matches!(c, '.' | ':' | '!' | '?' | '-' | '_' | '/' | '\\')
                });
                if token.is_empty()
                    || token == "[REDACTED]"
                    || token.contains("://")
                    || token.contains('\\')
                    || token.contains('/')
                    || is_numeric_or_timestamp(token)
                    || is_ui_noise_token(token)
                {
                    prev_phrase_word = None;
                    continue;
                }

                let char_count = token.chars().count();
                if !(2..=24).contains(&char_count) {
                    prev_phrase_word = None;
                    continue;
                }

                let is_pure_ascii_ident = token.is_ascii()
                    && token
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                    && token.chars().any(|c| c.is_ascii_alphabetic());

                // Capture adjacent 2-word ASCII phrases (e.g. "job copilot",
                // "Job Copilot") into the middle tier when neither word is a
                // stopword or code keyword, respecting MAX_VOCAB_TERM_CHARS (24).
                const MAX_PHRASE_CHARS: usize = 24;
                let ends_sentence = raw_word.ends_with(['.', ':', '!', '?']);
                if is_pure_ascii_ident
                    && token.bytes().all(|b| b.is_ascii_alphabetic())
                    && (2..=16).contains(&char_count)
                    && !is_common_english_stopword(token)
                {
                    if let Some(prev) = prev_phrase_word.as_deref() {
                        let phrase = format!("{prev} {token}");
                        if phrase.chars().count() <= MAX_PHRASE_CHARS {
                            let key = phrase.to_ascii_lowercase();
                            if seen.insert(key) {
                                phrase_ascii.push(phrase);
                            }
                        }
                    }
                    prev_phrase_word = if ends_sentence {
                        None
                    } else {
                        Some(token.to_string())
                    };
                } else {
                    prev_phrase_word = None;
                }

                let is_high_signal_tech = is_pure_ascii_ident
                    && (token.contains('_')
                        || token.contains('-')
                        || token.chars().filter(|c| c.is_ascii_uppercase()).count() >= 2
                        || (token.chars().any(|c| c.is_ascii_digit()) && char_count >= 3));

                let is_title_ascii = is_pure_ascii_ident
                    && !is_high_signal_tech
                    && token.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                    && char_count >= 3
                    && !is_common_english_stopword(token);

                let is_cjk_phrase = (2..=10).contains(&char_count)
                    && token
                        .chars()
                        .all(|c| is_cjk(c) || c.is_ascii_alphanumeric())
                    && token.chars().any(is_cjk);

                if is_high_signal_tech {
                    let key = token.to_ascii_lowercase();
                    if seen.insert(key) {
                        high_signal_tech.push(token.to_string());
                    }
                } else if is_title_ascii {
                    let key = token.to_ascii_lowercase();
                    if seen.insert(key) {
                        generic_ascii.push(token.to_string());
                    }
                } else if is_cjk_phrase {
                    let key = token.to_ascii_lowercase();
                    if seen.insert(key) {
                        cjk_candidates.push(token.to_string());
                    }
                }
            }
        }
    }

    // Prioritize high-signal technical identifiers and 2-word phrases over
    // generic Title-Case labels, while reserving up to 8 slots for CJK terms
    // so ASCII UI labels cannot starve Chinese domain terms under MAX_OCR_TERMS.
    const RESERVED_CJK_SLOTS: usize = 16;
    let cjk_reserve = cjk_candidates.len().min(RESERVED_CJK_SLOTS);
    let ascii_cap = MAX_OCR_TERMS.saturating_sub(cjk_reserve);
    let mut merged = Vec::with_capacity(MAX_OCR_TERMS);
    merged.extend(
        high_signal_tech
            .into_iter()
            .chain(phrase_ascii)
            .chain(generic_ascii)
            .take(ascii_cap),
    );
    merged.extend(cjk_candidates);
    Some(sanitize_vocabulary_terms(&merged, MAX_OCR_TERMS))
}

/// Zero-dependency RFC 4648 standard base64 encoder (used for optional L3
/// multimodal JPEG payloads).
pub fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut chunks = input.chunks_exact(3);
    for chunk in &mut chunks {
        let n = ((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | (chunk[2] as u32);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
    }
    let rem = chunks.remainder();
    match rem.len() {
        1 => {
            let n = (rem[0] as u32) << 16;
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = ((rem[0] as u32) << 16) | ((rem[1] as u32) << 8);
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dhash_is_deterministic_and_separates_distinct_images() {
        // Horizontal gradient (left bright -> right dark)
        let w = 36usize;
        let h = 32usize;
        let mut grad_lr = vec![0u8; w * h * 4];
        let mut grad_rl = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 4;
                let v_lr = (255 - (x * 255 / (w - 1))) as u8;
                let v_rl = (x * 255 / (w - 1)) as u8;
                grad_lr[off..off + 4].copy_from_slice(&[v_lr, v_lr, v_lr, 255]);
                grad_rl[off..off + 4].copy_from_slice(&[v_rl, v_rl, v_rl, 255]);
            }
        }
        let h1 = compute_dhash_64(&grad_lr, w, h, true);
        let h2 = compute_dhash_64(&grad_lr, w, h, true);
        let h_opp = compute_dhash_64(&grad_rl, w, h, true);

        assert_eq!(hamming_distance_64(h1, h2), 0);
        assert!(hamming_distance_64(h1, h_opp) >= 32);

        // Minor 1-pixel perturbation keeps Hamming distance <= threshold
        let mut tweaked = grad_lr.clone();
        tweaked[0] = 200;
        let h_tweaked = compute_dhash_64(&tweaked, w, h, true);
        assert!(hamming_distance_64(h1, h_tweaked) <= PHASH_SIMILARITY_THRESHOLD);
    }

    #[test]
    fn ocr_extractor_filters_noise_drops_secrets_and_keeps_terms() {
        let lines = vec![
            "File Edit View Window Help 12:34 2026-12-27 98%".to_string(),
            "https://example.com/secret/path".to_string(),
            "ContextCollector and ScreenCaptureKit in 飞书文档".to_string(),
            "token sk-1234567890abcdefghijklmnop".to_string(),
            "user@Example.com foo=BarBaz api.internal.corp".to_string(),
        ];
        let terms = extract_ocr_vocabulary_terms(&lines).expect("should not drop all");
        assert!(terms.contains(&"ContextCollector".to_string()));
        assert!(terms.contains(&"ScreenCaptureKit".to_string()));
        assert!(terms.contains(&"飞书文档".to_string()));
        assert!(!terms
            .iter()
            .any(|t| t == "File" || t == "12:34" || t == "98%"));
        assert!(!terms
            .iter()
            .any(|t| t.contains("sk-") || t.contains('@') || t.contains('=') || t.contains('.')));
    }

    #[test]
    fn ocr_extractor_drops_all_when_private_key_is_on_screen() {
        let lines = vec![
            "ContextCollector".to_string(),
            "-----BEGIN RSA PRIVATE KEY-----".to_string(),
            "MIIEpAIBAAKCAQEA...".to_string(),
        ];
        assert!(extract_ocr_vocabulary_terms(&lines).is_none());
    }

    #[test]
    fn downscale_and_base64_work_correctly() {
        let src = vec![42u8; 200 * 100 * 4];
        let (dst, dw, dh) = downscale_4bpp_max_edge(&src, 200, 100, 100).unwrap();
        assert_eq!((dw, dh), (100, 50));
        assert_eq!(dst.len(), 100 * 50 * 4);

        assert_eq!(encode_base64(b"hello"), "aGVsbG8=");
        assert_eq!(encode_base64(b"hi"), "aGk=");
        assert_eq!(encode_base64(b"abc"), "YWJj");
    }

    #[test]
    fn downscale_uses_box_averaging_to_preserve_thin_strokes() {
        // 4x2 image where column x=1 is bright white (255) and others are black (0).
        // Nearest-neighbor 2x downscale picks x=0 and x=2, dropping the 1px stroke completely.
        // Box-area averaging preserves it at ~128.
        let mut src = vec![0u8; 4 * 2 * 4];
        for y in 0..2 {
            let off = (y * 4 + 1) * 4;
            src[off..off + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
        let (dst, dw, dh) = downscale_4bpp_max_edge(&src, 4, 2, 2).unwrap();
        assert_eq!((dw, dh), (2, 1));
        assert_eq!(dst[0], 128);
        assert_eq!(dst[1], 128);
        assert_eq!(dst[2], 128);
        assert_eq!(dst[3], 128);
        assert_eq!(&dst[4..8], &[0, 0, 0, 0]);
    }

    #[test]
    fn downscale_handles_non_integer_ratios_and_invalid_inputs() {
        let src = vec![100u8; 5 * 3 * 4];
        let (dst, dw, dh) = downscale_4bpp_max_edge(&src, 5, 3, 2).unwrap();
        assert_eq!((dw, dh), (2, 1));
        assert!(dst.iter().all(|&b| b == 100));
        assert!(downscale_4bpp_max_edge(&src, 5, 3, 0).is_none());
        assert!(downscale_4bpp_max_edge(&src[..10], 5, 3, 2).is_none());
    }

    #[test]
    fn ocr_extractor_captures_lowercase_project_phrases_and_survives_ide_chrome_flood() {
        let mut lines: Vec<String> = vec![
            "Explorer Problems Output Debug Console Ports Extensions Outline Timeline".to_string(),
            "Source Control Branches Changes Staged Commit Sync Notifications".to_string(),
        ];
        // Flood with 20 generic capitalized labels before the real project names.
        for i in 0..20 {
            lines.push(format!("Label{}", (b'A' + (i % 26) as u8) as char));
        }
        lines.push("当前页面显示 job copilot 项目".to_string());
        lines.push("仓库路径 job_copilot 和 PonySpeak".to_string());

        let terms = extract_ocr_vocabulary_terms(&lines).expect("no secrets");
        assert!(
            terms.iter().any(|t| t.eq_ignore_ascii_case("job copilot")),
            "expected 'job copilot' in {terms:?}"
        );
        assert!(
            terms.iter().any(|t| t == "job_copilot"),
            "expected 'job_copilot' in {terms:?}"
        );
        assert!(
            terms.iter().any(|t| t == "PonySpeak"),
            "expected 'PonySpeak' in {terms:?}"
        );
        assert!(!terms.iter().any(|t| t.eq_ignore_ascii_case("Explorer")));
        assert!(!terms.iter().any(|t| t.eq_ignore_ascii_case("Problems")));
    }

    #[test]
    fn ocr_extractor_prioritizes_tech_identifiers_over_prose_bigrams_and_blocks_noise() {
        let mut lines = vec![
            "fn main let mut public static void return error in rust is ready".to_string(),
            "alpha. Beta gamma: Delta".to_string(),
            "superlongprefixword secondlongword".to_string(),
        ];
        // Flood 30 pure-alphabetic prose bigrams ahead of real technical identifiers.
        for i in 0..15u8 {
            let suffix = (b'a' + i) as char;
            lines.push(format!("custom{suffix} phrase{suffix} extra{suffix}"));
        }
        lines.push("job_copilot PonySpeak".to_string());

        let terms = extract_ocr_vocabulary_terms(&lines).expect("no secrets");
        // High-signal tech identifiers must not be evicted by prose bigrams.
        assert!(
            terms.iter().any(|t| t == "job_copilot"),
            "missing job_copilot in {terms:?}"
        );
        assert!(
            terms.iter().any(|t| t == "PonySpeak"),
            "missing PonySpeak in {terms:?}"
        );
        // Stopwords, code keywords, cross-sentence pairs, and >24 char phrases must be excluded.
        assert!(!terms.iter().any(|t| t.eq_ignore_ascii_case("in rust")));
        assert!(!terms.iter().any(|t| t.eq_ignore_ascii_case("fn main")));
        assert!(!terms.iter().any(|t| t.eq_ignore_ascii_case("alpha Beta")));
        assert!(!terms.iter().any(|t| t.eq_ignore_ascii_case("gamma Delta")));
        assert!(terms.iter().all(|t| t.chars().count() <= 24));
    }
}
