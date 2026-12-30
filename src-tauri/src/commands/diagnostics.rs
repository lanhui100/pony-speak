use regex::Regex;
use serde::{Deserialize, Serialize};
use specta::Type;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::OnceLock;
use tauri::AppHandle;

const LOG_FILE_NAME: &str = "pony-speak.log";
const DEFAULT_LIMIT: u32 = 50;
const MAX_LIMIT: u32 = 200;
const MAX_LOG_READ_BYTES: u64 = 256 * 1024;
const MAX_ENTRY_MESSAGE_CHARS: usize = 2000;

#[derive(Clone, Debug, Serialize, Deserialize, Type, PartialEq, Eq)]
pub struct ErrorLogEntry {
    pub timestamp: String,
    pub level: String,
    pub target: String,
    pub message: String,
}

#[specta::specta]
#[tauri::command]
pub fn get_recent_error_logs(
    app: AppHandle,
    limit: Option<u32>,
    module_filter: Option<String>,
) -> Result<Vec<ErrorLogEntry>, String> {
    let log_dir = crate::portable::app_log_dir(&app)
        .map_err(|e| format!("Failed to get log directory: {}", e))?;
    let log_path = log_dir.join(LOG_FILE_NAME);
    read_recent_error_logs_from_path(&log_path, limit, module_filter.as_deref())
}

fn read_recent_error_logs_from_path(
    log_path: &Path,
    limit: Option<u32>,
    module_filter: Option<&str>,
) -> Result<Vec<ErrorLogEntry>, String> {
    if !log_path.exists() {
        return Ok(Vec::new());
    }

    let content = read_bounded_tail(log_path, MAX_LOG_READ_BYTES)?;
    Ok(parse_recent_error_logs(&content, limit, module_filter))
}

fn read_bounded_tail(path: &Path, max_bytes: u64) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("Failed to open log file: {}", e))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("Failed to stat log file: {}", e))?
        .len();

    let start_offset = file_len.saturating_sub(max_bytes);
    if start_offset > 0 {
        file.seek(SeekFrom::Start(start_offset))
            .map_err(|e| format!("Failed to seek log file: {}", e))?;
    }

    let mut buf = Vec::with_capacity((file_len - start_offset).min(max_bytes) as usize);
    file.take(max_bytes)
        .read_to_end(&mut buf)
        .map_err(|e| format!("Failed to read log file: {}", e))?;

    let text = String::from_utf8_lossy(&buf);
    if start_offset > 0 {
        if let Some(pos) = text.find('\n') {
            return Ok(text[pos + 1..].to_string());
        }
        return Ok(String::new());
    }
    Ok(text.into_owned())
}

fn is_valid_log_level(level: &str) -> bool {
    matches!(level, "ERROR" | "WARN" | "INFO" | "DEBUG" | "TRACE")
}

/// Parses `[YYYY-MM-DD][HH:MM:SS][target][LEVEL] message` (default `tauri_plugin_log`
/// fern format) or `[YYYY-MM-DD HH:MM:SS][target][LEVEL] message`.
fn parse_log_header(line: &str) -> Option<(String, String, String, String)> {
    let rest = line.strip_prefix('[')?;
    let (first, rest) = rest.split_once(']')?;
    let after_second_open = rest.strip_prefix('[')?;
    let (second, after_second) = after_second_open.split_once(']')?;
    let after_third_open = after_second.strip_prefix('[')?;
    let (third, after_third) = after_third_open.split_once(']')?;

    if let Some(after_fourth_open) = after_third.strip_prefix('[') {
        // 4 bracketed tokens: [date][time][target][LEVEL]
        let (fourth, msg) = after_fourth_open.split_once(']')?;
        let level = fourth.trim().to_ascii_uppercase();
        if is_valid_log_level(&level) {
            let ts = format!("{} {}", first.trim(), second.trim());
            return Some((
                ts,
                third.trim().to_string(),
                level,
                msg.trim_start().to_string(),
            ));
        }
    }

    // 3 bracketed tokens: [datetime][target][LEVEL]
    let level = third.trim().to_ascii_uppercase();
    if !is_valid_log_level(&level) {
        return None;
    }
    Some((
        first.trim().to_string(),
        second.trim().to_string(),
        level,
        after_third.trim_start().to_string(),
    ))
}

struct RedactPatterns {
    auth_scheme: Regex,
    quoted_kv_secret: Regex,
    unquoted_kv_secret: Regex,
    prefixed_key: Regex,
    url_userinfo: Regex,
    data_uri: Regex,
    transcript_block: Regex,
    unix_home: Regex,
    windows_home: Regex,
}

fn redact_patterns() -> &'static RedactPatterns {
    static PATTERNS: OnceLock<RedactPatterns> = OnceLock::new();
    PATTERNS.get_or_init(|| RedactPatterns {
        auth_scheme: Regex::new(r"(?i)\b(Bearer|Basic|Token|ApiKey|Digest)\s+[A-Za-z0-9._~+/=-]{4,}")
            .expect("valid regex"),
        quoted_kv_secret: Regex::new(
            r#"(?i)(["']?(?:authorization|x-api-key|api[-_]?key|access[-_]?token|auth[-_]?token|secret[-_]?key|client[-_]?secret|token|password|passwd)["']?\s*[:=]\s*)(["'])[^"'\r\n]+(["'])"#,
        )
        .expect("valid regex"),
        unquoted_kv_secret: Regex::new(
            r"(?i)\b(authorization|x-api-key|api[-_]?key|access[-_]?token|auth[-_]?token|secret[-_]?key|client[-_]?secret|token|password|passwd)(\s*[:=]\s*)[^\s&;,\}\]\x22'\r\n]+",
        )
        .expect("valid regex"),
        prefixed_key: Regex::new(r"\b(?:sk-lf|pk-lf|sk-ant|sk-proj|sk)-[A-Za-z0-9_-]{8,}\b")
            .expect("valid regex"),
        url_userinfo: Regex::new(r"(https?://)([^/\s@]+)@").expect("valid regex"),
        data_uri: Regex::new(r"(?i)data:image/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{16,}").expect("valid regex"),
        transcript_block: Regex::new(r"(?is)<transcript>.*?</transcript>").expect("valid regex"),
        unix_home: Regex::new(r"(/(?:Users|home)/)[^/\s\x22'\r\n]+").expect("valid regex"),
        windows_home: Regex::new(r"(?i)([A-Z]:\\Users\\)[^\\\s\x22'\r\n]+").expect("valid regex"),
    })
}

pub(crate) fn redact_log_message(message: &str) -> String {
    let p = redact_patterns();
    // 1. Redact explicit auth schemes first (`Bearer <tok>`, `Basic <b64>`).
    let s = p.auth_scheme.replace_all(message, "$1 [REDACTED]");
    // 2. Redact quoted/JSON secret values (`"api_key": "..."`, `token='...'`),
    //    preserving the enclosing quotes and avoiding double-redacting already-redacted schemes.
    let s = p
        .quoted_kv_secret
        .replace_all(&s, |caps: &regex::Captures| {
            let prefix = &caps[1];
            let open_q = &caps[2];
            let close_q = &caps[3];
            let full = caps.get(0).map(|m| m.as_str()).unwrap_or("");
            if full.contains("[REDACTED]") {
                full.to_string()
            } else {
                format!("{}{}[REDACTED]{}", prefix, open_q, close_q)
            }
        });
    // 3. Redact unquoted key:value / key=value secrets (`x-api-key: foo`, `api_key=bar`),
    //    preserving already-redacted `Authorization: Bearer [REDACTED]`.
    let s = p
        .unquoted_kv_secret
        .replace_all(&s, |caps: &regex::Captures| {
            let full = caps.get(0).map(|m| m.as_str()).unwrap_or("");
            let lower = full.to_ascii_lowercase();
            if ["bearer", "basic", "token", "apikey", "digest"]
                .iter()
                .any(|scheme| lower.ends_with(scheme))
            {
                full.to_string()
            } else {
                format!("{}{}[REDACTED]", &caps[1], &caps[2])
            }
        });
    // 4. Redact standalone prefixed API keys (`sk-...`, `pk-lf-...`, `sk-lf-...`, etc.).
    let s = p.prefixed_key.replace_all(&s, "[REDACTED_KEY]");
    // 5. Redact URL credentials (`https://user:pass@host` or `https://token@host`).
    let s = p.url_userinfo.replace_all(&s, "${1}[REDACTED]@");
    // 5b. Redact inline base64 data URIs and transcript blocks.
    let s = p.data_uri.replace_all(&s, "[REDACTED_IMAGE_DATA]");
    let s = p
        .transcript_block
        .replace_all(&s, "<transcript>[REDACTED]</transcript>");
    // 6. Mask OS user home folder names (`/Users/<name>`, `/home/<name>`, `C:\Users\<name>`).
    let s = p.unix_home.replace_all(&s, "${1}<user>");
    let s = p.windows_home.replace_all(&s, "${1}<user>");
    s.into_owned()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let keep = max_chars.saturating_sub(1);
    let truncated: String = s.chars().take(keep).collect();
    format!("{}…", truncated)
}

pub(crate) fn parse_recent_error_logs(
    content: &str,
    limit: Option<u32>,
    module_filter: Option<&str>,
) -> Vec<ErrorLogEntry> {
    let effective_limit = limit.unwrap_or(DEFAULT_LIMIT).clamp(1, MAX_LIMIT) as usize;
    let normalized_filter = module_filter
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase());

    let mut entries: Vec<ErrorLogEntry> = Vec::new();
    let mut capturing_current = false;
    let mut current_chars: usize = 0;

    for raw_line in content.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some((timestamp, target, level, message)) = parse_log_header(line) {
            if level == "ERROR" || level == "WARN" {
                current_chars = message.chars().count();
                entries.push(ErrorLogEntry {
                    timestamp,
                    level,
                    target,
                    message,
                });
                capturing_current = true;
            } else {
                capturing_current = false;
                current_chars = 0;
            }
        } else if capturing_current
            && !line.trim().is_empty()
            && current_chars < MAX_ENTRY_MESSAGE_CHARS
        {
            if let Some(last) = entries.last_mut() {
                if !last.message.is_empty() {
                    last.message.push('\n');
                    current_chars += 1;
                }
                last.message.push_str(line);
                current_chars += line.chars().count();
            }
        }
    }

    let mut filtered: Vec<ErrorLogEntry> = entries
        .into_iter()
        .map(|mut entry| {
            let redacted = redact_log_message(&entry.message);
            entry.message = truncate_chars(&redacted, MAX_ENTRY_MESSAGE_CHARS);
            entry
        })
        .filter(|entry| {
            if let Some(ref filter) = normalized_filter {
                entry.target.to_ascii_lowercase().contains(filter)
                    || entry.message.to_ascii_lowercase().contains(filter)
            } else {
                true
            }
        })
        .collect();

    if filtered.len() > effective_limit {
        let drain_count = filtered.len() - effective_limit;
        filtered.drain(0..drain_count);
    }

    filtered.reverse();
    filtered
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn parses_fern_logs_filters_levels_and_returns_newest_first() {
        let sample = "\
[2026-12-30][08:18:10][pony_speak_lib::actions][INFO] Starting dictation\r\n\
[2026-12-30][08:18:11][pony_speak_lib::llm_client][WARN] Vision request timed out after 12s\r\n\
[2026-12-30][08:18:12][pony_speak_lib::llm_client][ERROR] HTTP retry failed: os error 10053\r\n\
  [nested][bracket][not_a_level] caused by: connection aborted\r\n\
[2026-12-30][08:18:13][pony_speak_lib::actions][DEBUG] Pasted raw transcription\r\n\
  continuation on debug should not attach\r\n";

        let entries = parse_recent_error_logs(sample, Some(50), None);
        assert_eq!(entries.len(), 2);

        assert_eq!(entries[0].level, "ERROR");
        assert_eq!(entries[0].timestamp, "2026-12-30 08:18:12");
        assert_eq!(entries[0].target, "pony_speak_lib::llm_client");
        assert!(entries[0].message.contains("os error 10053"));
        assert!(entries[0]
            .message
            .contains("[nested][bracket][not_a_level] caused by: connection aborted"));
        assert!(!entries[0].message.contains("continuation on debug"));

        assert_eq!(entries[1].level, "WARN");
        assert_eq!(entries[1].timestamp, "2026-12-30 08:18:11");
    }

    #[test]
    fn filters_by_module_or_message_case_insensitively() {
        let sample = "\
[2026-12-30][08:00:01][pony_speak_lib::audio][WARN] Mic buffer underrun\n\
[2026-12-30][08:00:02][pony_speak_lib::llm_client][ERROR] 400 invalid request header\n\
[2026-12-30][08:00:03][pony_speak_lib::context::ocr][WARN] OCR model missing\n";

        let llm_only = parse_recent_error_logs(sample, None, Some("LLM_CLIENT"));
        assert_eq!(llm_only.len(), 1);
        assert_eq!(llm_only[0].target, "pony_speak_lib::llm_client");

        let by_msg = parse_recent_error_logs(sample, None, Some("underrun"));
        assert_eq!(by_msg.len(), 1);
        assert_eq!(by_msg[0].target, "pony_speak_lib::audio");
    }

    #[test]
    fn clamps_limit_and_keeps_most_recent_entries() {
        let mut sample = String::new();
        for i in 0..10 {
            sample.push_str(&format!(
                "[2026-12-30][08:00:{:02}][pony_speak_lib::llm_client][ERROR] err #{}\n",
                i, i
            ));
        }

        let entries = parse_recent_error_logs(&sample, Some(3), None);
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].message, "err #9");
        assert_eq!(entries[1].message, "err #8");
        assert_eq!(entries[2].message, "err #7");

        // Zero clamps to 1; huge limit clamps to MAX_LIMIT (returning all 10 here).
        let min_clamped = parse_recent_error_logs(&sample, Some(0), None);
        assert_eq!(min_clamped.len(), 1);
        assert_eq!(min_clamped[0].message, "err #9");

        let max_clamped = parse_recent_error_logs(&sample, Some(999), None);
        assert_eq!(max_clamped.len(), 10);
    }

    #[test]
    fn redacts_tokens_json_secrets_basic_auth_urls_and_home_paths() {
        let raw = r#"Authorization: Bearer sk-abc1234567890xyz Authorization: Token toksecret999 <transcript>private speech</transcript> data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ x-api-key: topsecret123 {"api_key": "my-json-secret", "authorization": "Basic dXNlcjpwYXNz", "password": "pw123"} token='quotedtok' https://alice:s3cr3t@otel.example.com/v1?api_key=mysecretkey https://tokonly@host.example/v1 langfuse=pk-lf-1234567890ab sk-lf-9876543210cd /Users/testuser/secret.wav C:\Users\testuser\AppData\log.txt"#;
        let redacted = redact_log_message(raw);
        for leaked in [
            "sk-abc1234567890xyz",
            "toksecret999",
            "private speech",
            "iVBORw0KGgo",
            "topsecret123",
            "my-json-secret",
            "dXNlcjpwYXNz",
            "pw123",
            "quotedtok",
            "alice:s3cr3t",
            "mysecretkey",
            "tokonly",
            "pk-lf-1234567890ab",
            "sk-lf-9876543210cd",
            "testuser",
        ] {
            assert!(
                !redacted.contains(leaked),
                "expected '{}' to be redacted in: {}",
                leaked,
                redacted
            );
        }
        assert!(redacted.contains("Authorization: Bearer [REDACTED]"));
        assert!(!redacted.contains("[REDACTED] [REDACTED]"));
        assert!(redacted.contains("Basic [REDACTED]"));
        assert!(redacted.contains("/Users/<user>/secret.wav"));
        assert!(redacted.contains(r"C:\Users\<user>\AppData\log.txt"));
    }

    #[test]
    fn truncates_long_multibyte_messages_to_max_chars() {
        let long_msg = "错".repeat(MAX_ENTRY_MESSAGE_CHARS + 50);
        let sample = format!(
            "[2026-12-30][08:00:00][pony_speak_lib::llm_client][ERROR] {}\n",
            long_msg
        );
        let entries = parse_recent_error_logs(&sample, Some(10), None);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].message.chars().count(), MAX_ENTRY_MESSAGE_CHARS);
        assert!(entries[0].message.ends_with('…'));
    }

    #[test]
    fn bounded_tail_read_drops_partial_first_line_including_multibyte() {
        let temp_dir =
            std::env::temp_dir().join(format!("pony-speak-diag-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&temp_dir);
        let log_path = temp_dir.join(LOG_FILE_NAME);

        {
            let mut f = File::create(&log_path).expect("create temp log");
            for i in 0..40 {
                writeln!(
                    f,
                    "[2026-12-30][08:00:00][pony_speak_lib::llm_client][ERROR] 中文条目-{:02}-{}",
                    i,
                    "x".repeat(60)
                )
                .expect("write line");
            }
        }

        let tail = read_bounded_tail(&log_path, 400).expect("read tail");
        let parsed = parse_recent_error_logs(&tail, Some(20), None);
        assert!(!parsed.is_empty());
        assert!(parsed[0].message.starts_with("中文条目-39"));

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn missing_log_file_returns_empty_vec() {
        let missing = std::env::temp_dir().join("pony-speak-nonexistent-log-file.log");
        let entries = read_recent_error_logs_from_path(&missing, None, None).expect("ok");
        assert!(entries.is_empty());
    }
}
