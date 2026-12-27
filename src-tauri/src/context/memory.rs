//! In-memory, bounded two-tier session memory (`WindowSessionMemory`).
//!
//! Stores per-window recent polished utterances (short memory) and extracted
//! domain terms (session glossary) strictly in RAM — never persisted to disk,
//! SQLite history, logs, or OTLP/Langfuse spans.

use once_cell::sync::Lazy;
use regex::Regex;
use sha2::{Digest, Sha256};
use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::time::{Duration, Instant};

use super::budget::{MAX_COMBINED_VOCAB_TERMS, MAX_RECENT_HISTORY_CHARS};
use super::sanitizer::{
    sanitize_secret_text, sanitize_vocabulary_terms, truncate_chars_tail, SanitizedText,
};
use crate::active_app::ActiveWindowContext;

/// Maximum number of distinct window buckets retained in LRU memory.
pub const MAX_SESSION_BUCKETS: usize = 5;
/// Maximum number of recent utterances retained per bucket.
pub const MAX_RECENT_UTTERANCES: usize = 2;
/// TTL for high-trust window boundaries (IDEs, docs, per-tab-titled browsers).
pub const HIGH_TRUST_TTL: Duration = Duration::from_secs(15 * 60);
/// Stricter TTL for low-trust multi-conversation IM windows when no
/// `conversation_hash` is available.
pub const LOW_TRUST_TTL: Duration = Duration::from_secs(90);
/// Similarity threshold for fuzzy deduplication between recent utterances and
/// L1 `text_before_cursor`.
pub const FUZZY_DEDUP_THRESHOLD: f64 = 0.75;

/// Confidence that `(window_handle, title_hash)` uniquely identifies a single
/// conversation / document rather than multiplexing multiple chats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionBoundaryTrust {
    High,
    Low,
}

/// Classify whether a foreground app multiplexes multiple unrelated chats
/// inside a single window handle with an unchanging window title.
pub fn session_boundary_trust(app_name: Option<&str>) -> SessionBoundaryTrust {
    let Some(name) = app_name else {
        return SessionBoundaryTrust::Low;
    };
    let lower = name.trim().to_ascii_lowercase();
    match lower.as_str() {
        "wechat" | "weixin" | "微信" | "qq" | "tim" | "feishu" | "飞书" | "lark" | "dingtalk"
        | "钉钉" | "slack" | "discord" | "telegram" | "teams" | "ms-teams" | "microsoft teams"
        | "whatsapp" | "messages" | "wecom" | "wxwork" | "企业微信" | "line" | "chrome"
        | "google chrome" | "msedge" | "edge" | "microsoft edge" | "firefox" | "safari" | "arc"
        | "brave" | "opera" | "vivaldi" => SessionBoundaryTrust::Low,
        _ => SessionBoundaryTrust::High,
    }
}

/// Privacy-safe local hash of a window title or conversation header.
pub fn hash_local_u64(input: &str) -> u64 {
    let digest = Sha256::digest(input.trim().as_bytes());
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

/// Bucket identifier for `WindowSessionMemory`. Contains no plaintext titles or
/// conversation names.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct SessionKey {
    pub window_handle: Option<isize>,
    pub app_name_lower: String,
    pub title_hash: Option<u64>,
    pub conversation_hash: Option<u64>,
}

impl fmt::Debug for SessionKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionKey")
            .field("window_handle", &self.window_handle)
            .field("app_name_lower", &self.app_name_lower)
            .field("has_title_hash", &self.title_hash.is_some())
            .field("has_conversation_hash", &self.conversation_hash.is_some())
            .finish()
    }
}

impl SessionKey {
    pub fn from_window(window: &ActiveWindowContext, conversation_hash: Option<u64>) -> Self {
        let app_name_lower = window
            .app_name
            .as_deref()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let title_hash = window
            .window_title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(hash_local_u64);
        Self {
            window_handle: window.window_handle,
            app_name_lower,
            title_hash,
            conversation_hash,
        }
    }
}

struct SessionSlot {
    key: SessionKey,
    trust: SessionBoundaryTrust,
    recent_utterances: VecDeque<String>,
    session_terms: VecDeque<String>,
    last_ocr_phash: Option<u64>,
    last_ocr_terms: Vec<String>,
    last_ocr_at: Option<Instant>,
    last_active_at: Instant,
}

impl fmt::Debug for SessionSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionSlot")
            .field("key", &self.key)
            .field("trust", &self.trust)
            .field("recent_count", &self.recent_utterances.len())
            .field("terms_count", &self.session_terms.len())
            .field("has_ocr_cache", &self.last_ocr_phash.is_some())
            .finish()
    }
}

impl SessionSlot {
    fn effective_ttl(&self) -> Duration {
        if self.trust == SessionBoundaryTrust::Low && self.key.conversation_hash.is_none() {
            LOW_TRUST_TTL
        } else {
            HIGH_TRUST_TTL
        }
    }

    fn is_expired(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.last_active_at) > self.effective_ttl()
    }
}

/// Snapshot retrieved from `WindowSessionMemory` for prompt assembly.
#[derive(Default, Clone)]
pub struct SessionRecall {
    pub recent_utterances: Vec<String>,
    pub session_terms: Vec<String>,
}

impl fmt::Debug for SessionRecall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionRecall")
            .field("recent_count", &self.recent_utterances.len())
            .field("terms_count", &self.session_terms.len())
            .finish()
    }
}

/// Pure in-memory LRU session memory keyed by `SessionKey`.
pub struct WindowSessionMemory {
    slots: VecDeque<SessionSlot>,
    last_active_key: Option<SessionKey>,
}

impl Default for WindowSessionMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for WindowSessionMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WindowSessionMemory")
            .field("slot_count", &self.slots.len())
            .field("has_last_active_key", &self.last_active_key.is_some())
            .finish()
    }
}

impl WindowSessionMemory {
    pub fn new() -> Self {
        Self {
            slots: VecDeque::with_capacity(MAX_SESSION_BUCKETS),
            last_active_key: None,
        }
    }

    /// Clear all in-memory session state (e.g., when user disables context
    /// memory or on sleep/lock).
    pub fn clear_all(&mut self) {
        self.slots.clear();
        self.last_active_key = None;
    }

    /// Notify memory that foreground focus shifted away from `previous_key` or
    /// to a different window. Immediately clears `recent_utterances` on
    /// low-trust IM slots lacking a verified `conversation_hash`.
    pub fn on_focus_changed(&mut self, current_key: Option<&SessionKey>) {
        if self.last_active_key.as_ref() == current_key {
            return;
        }
        for slot in &mut self.slots {
            if slot.trust == SessionBoundaryTrust::Low && slot.key.conversation_hash.is_none() {
                slot.recent_utterances.clear();
                slot.session_terms.clear();
                slot.last_ocr_phash = None;
                slot.last_ocr_terms.clear();
                slot.last_ocr_at = None;
            }
        }
        self.last_active_key = current_key.cloned();
    }

    /// Recall bounded recent utterances and session terms for `key`, applying
    /// TTL eviction, low-trust IM safety guards, and fuzzy deduplication
    /// against `text_before_cursor`.
    pub fn recall(
        &mut self,
        key: &SessionKey,
        text_before_cursor: Option<&str>,
        now: Instant,
    ) -> SessionRecall {
        self.evict_expired(now);

        let focused_away = self
            .last_active_key
            .as_ref()
            .is_some_and(|prev| prev != key);
        if focused_away {
            self.on_focus_changed(Some(key));
        } else {
            self.last_active_key = Some(key.clone());
        }

        let Some(pos) = self.slots.iter().position(|s| &s.key == key) else {
            return SessionRecall::default();
        };

        // Move hit to MRU front.
        let mut slot = self.slots.remove(pos).unwrap();
        let allow_recent =
            if slot.trust == SessionBoundaryTrust::Low && slot.key.conversation_hash.is_none() {
                // Only inject recent utterances for unverified IM windows when
                // within 90s and unbroken focus, or when L1 cursor text confirms
                // continuity.
                !focused_away || text_before_cursor.is_some_and(|cursor| !cursor.trim().is_empty())
            } else {
                true
            };

        let recent_utterances = if allow_recent {
            let raw: Vec<String> = slot.recent_utterances.iter().cloned().collect();
            dedup_recent_against_cursor(&raw, text_before_cursor)
        } else {
            Vec::new()
        };
        let session_terms: Vec<String> = slot.session_terms.iter().cloned().collect();

        // Do not turn Low-trust 90s TTL into an indefinite sliding window on recall();
        // only High-trust windows refresh last_active_at on read.
        if slot.trust == SessionBoundaryTrust::High {
            slot.last_active_at = now;
        }
        self.slots.push_front(slot);

        SessionRecall {
            recent_utterances,
            session_terms,
        }
    }

    /// Record a successfully polished & pasted utterance into the window's
    /// two-tier memory.
    pub fn record_committed_utterance(
        &mut self,
        key: SessionKey,
        trust: SessionBoundaryTrust,
        committed_text: &str,
        now: Instant,
    ) {
        self.evict_expired(now);

        let clean = match sanitize_secret_text(committed_text.trim()) {
            SanitizedText::DropAll => return,
            SanitizedText::Clean(c) if c.trim().is_empty() => return,
            SanitizedText::Clean(c) => c,
        };

        let extracted = extract_session_terms(&clean);

        let mut slot = if let Some(pos) = self.slots.iter().position(|s| s.key == key) {
            self.slots.remove(pos).unwrap()
        } else {
            while self.slots.len() >= MAX_SESSION_BUCKETS {
                self.slots.pop_back();
            }
            SessionSlot {
                key: key.clone(),
                trust,
                recent_utterances: VecDeque::with_capacity(MAX_RECENT_UTTERANCES),
                session_terms: VecDeque::with_capacity(MAX_COMBINED_VOCAB_TERMS),
                last_ocr_phash: None,
                last_ocr_terms: Vec::new(),
                last_ocr_at: None,
                last_active_at: now,
            }
        };

        slot.trust = trust;
        slot.last_active_at = now;

        // Tier 1: bounded recent utterances (<= 2 items, <= MAX_RECENT_HISTORY_CHARS)
        let clipped = truncate_chars_tail(&clean, MAX_RECENT_HISTORY_CHARS);
        slot.recent_utterances.push_back(clipped);
        while slot.recent_utterances.len() > MAX_RECENT_UTTERANCES {
            slot.recent_utterances.pop_front();
        }
        while slot
            .recent_utterances
            .iter()
            .map(|u| u.chars().count())
            .sum::<usize>()
            > MAX_RECENT_HISTORY_CHARS
            && slot.recent_utterances.len() > 1
        {
            slot.recent_utterances.pop_front();
        }

        // Tier 2: deduplicated LRU session glossary (<= 35 terms)
        for term in sanitize_vocabulary_terms(&extracted, MAX_COMBINED_VOCAB_TERMS) {
            let lower = term.to_ascii_lowercase();
            if let Some(idx) = slot
                .session_terms
                .iter()
                .position(|existing| existing.to_ascii_lowercase() == lower)
            {
                slot.session_terms.remove(idx);
            }
            slot.session_terms.push_front(term);
            while slot.session_terms.len() > MAX_COMBINED_VOCAB_TERMS {
                slot.session_terms.pop_back();
            }
        }

        self.last_active_key = Some(key);
        self.slots.push_front(slot);
    }

    /// Look up cached `(phash, terms)` for `key` if captured within the 60s
    /// OCR cache TTL and the slot has not expired.
    pub fn lookup_ocr_cache(&self, key: &SessionKey, now: Instant) -> Option<(u64, Vec<String>)> {
        let slot = self.slots.iter().find(|s| &s.key == key)?;
        if slot.is_expired(now) {
            return None;
        }
        let phash = slot.last_ocr_phash?;
        let ocr_at = slot.last_ocr_at?;
        if now.saturating_duration_since(ocr_at) > super::ocr::OCR_CACHE_TTL
            || slot.last_ocr_terms.is_empty()
        {
            return None;
        }
        Some((phash, slot.last_ocr_terms.clone()))
    }

    /// Update per-window cached `(phash, terms)` after a fresh L2 OCR pass.
    pub fn update_ocr_cache(
        &mut self,
        key: SessionKey,
        trust: SessionBoundaryTrust,
        phash: u64,
        terms: Vec<String>,
        now: Instant,
    ) {
        self.evict_expired(now);
        let clean_terms = sanitize_vocabulary_terms(&terms, super::ocr::MAX_OCR_TERMS);
        if clean_terms.is_empty() {
            return;
        }
        let mut slot = if let Some(pos) = self.slots.iter().position(|s| s.key == key) {
            self.slots.remove(pos).unwrap()
        } else {
            while self.slots.len() >= MAX_SESSION_BUCKETS {
                self.slots.pop_back();
            }
            SessionSlot {
                key,
                trust,
                recent_utterances: VecDeque::with_capacity(MAX_RECENT_UTTERANCES),
                session_terms: VecDeque::with_capacity(MAX_COMBINED_VOCAB_TERMS),
                last_ocr_phash: None,
                last_ocr_terms: Vec::new(),
                last_ocr_at: None,
                last_active_at: now,
            }
        };
        slot.trust = trust;
        slot.last_ocr_phash = Some(phash);
        slot.last_ocr_terms = clean_terms;
        slot.last_ocr_at = Some(now);
        slot.last_active_at = now;
        self.slots.push_front(slot);
    }

    fn evict_expired(&mut self, now: Instant) {
        self.slots.retain(|slot| !slot.is_expired(now));
    }
}

static ENGLISH_OR_CODE_TERM_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"\b(?:[A-Z][a-zA-Z0-9]{1,23}|[a-z]+(?:[A-Z][a-z0-9]+)+|[a-zA-Z][a-zA-Z0-9]*_[a-zA-Z0-9_]+|[A-Za-z]{2,12}\d+(?:\.\d+)*)\b").unwrap()
});

/// Extract high-value English/code/version terms from committed text for the
/// session glossary.
pub fn extract_session_terms(text: &str) -> Vec<String> {
    let mut terms = Vec::new();
    for m in ENGLISH_OR_CODE_TERM_RE.find_iter(text) {
        let s = m.as_str();
        // Skip common English stop words capitalized at sentence start.
        if matches!(
            s,
            "The"
                | "This"
                | "That"
                | "These"
                | "Those"
                | "When"
                | "Where"
                | "What"
                | "Which"
                | "With"
                | "From"
                | "Have"
                | "Will"
                | "Would"
                | "Could"
                | "Should"
        ) {
            continue;
        }
        terms.push(s.to_string());
    }
    terms
}

/// Normalize text by removing punctuation and whitespace and lowercasing ASCII
/// so fuzzy deduplication tolerates manual punctuation or minor edits.
fn normalize_for_dedup(s: &str) -> Vec<char> {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Compute character bigram overlap ratio (intersection / len(a_bigrams))
/// between utterance `a` and candidate tail `b`.
fn bigram_containment(a: &[char], b: &[char]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    if a.len() == 1 {
        return if b.contains(&a[0]) { 1.0 } else { 0.0 };
    }
    let a_bigrams: HashSet<(char, char)> = a.windows(2).map(|w| (w[0], w[1])).collect();
    if a_bigrams.is_empty() {
        return 0.0;
    }
    let b_bigrams: HashSet<(char, char)> = b.windows(2).map(|w| (w[0], w[1])).collect();
    let hits = a_bigrams.iter().filter(|bg| b_bigrams.contains(bg)).count();
    hits as f64 / a_bigrams.len() as f64
}

/// Remove recent utterances that are already reflected in L1
/// `text_before_cursor` (using normalized bigram containment >= 0.75).
pub fn dedup_recent_against_cursor(
    recent: &[String],
    text_before_cursor: Option<&str>,
) -> Vec<String> {
    let Some(cursor) = text_before_cursor else {
        return recent.to_vec();
    };
    let cursor_norm = normalize_for_dedup(cursor);
    if cursor_norm.is_empty() {
        return recent.to_vec();
    }

    recent
        .iter()
        .filter(|utt| {
            let utt_norm = normalize_for_dedup(utt);
            if utt_norm.is_empty() {
                return false;
            }
            bigram_containment(&utt_norm, &cursor_norm) < FUZZY_DEDUP_THRESHOLD
        })
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn win(app: &str, title: &str, hwnd: isize) -> ActiveWindowContext {
        ActiveWindowContext {
            app_name: Some(app.to_string()),
            window_title: Some(title.to_string()),
            window_handle: Some(hwnd),
        }
    }

    #[test]
    fn high_trust_window_persists_across_switch_and_return() {
        let mut mem = WindowSessionMemory::new();
        let t0 = Instant::now();
        let code_key = SessionKey::from_window(&win("Code", "actions.rs", 101), None);
        let docs_key = SessionKey::from_window(&win("Notion", "Design Doc", 202), None);

        mem.record_committed_utterance(
            code_key.clone(),
            SessionBoundaryTrust::High,
            "我们把 Redis 迁移到 Valkey。",
            t0,
        );
        mem.record_committed_utterance(
            docs_key.clone(),
            SessionBoundaryTrust::High,
            "周报更新完毕。",
            t0 + Duration::from_secs(10),
        );

        let recalled = mem.recall(&code_key, None, t0 + Duration::from_secs(20));
        assert_eq!(recalled.recent_utterances.len(), 1);
        assert!(recalled.recent_utterances[0].contains("Valkey"));
        assert!(recalled.session_terms.iter().any(|t| t == "Valkey"));
        assert!(!recalled.recent_utterances[0].contains("周报"));
    }

    #[test]
    fn low_trust_im_clears_recent_on_focus_change_and_90s_ttl() {
        let mut mem = WindowSessionMemory::new();
        let t0 = Instant::now();
        let wechat_key = SessionKey::from_window(&win("WeChat", "微信", 301), None);
        let code_key = SessionKey::from_window(&win("Code", "main.rs", 101), None);

        mem.record_committed_utterance(
            wechat_key.clone(),
            SessionBoundaryTrust::Low,
            "刚才跟同事A讨论了项目报价。",
            t0,
        );

        // Within 90s without focus change -> available
        let r1 = mem.recall(&wechat_key, None, t0 + Duration::from_secs(30));
        assert_eq!(r1.recent_utterances.len(), 1);

        // Switching away clears low-trust recent_utterances to prevent cross-contact bleed
        mem.on_focus_changed(Some(&code_key));
        let r2 = mem.recall(&wechat_key, None, t0 + Duration::from_secs(40));
        assert!(r2.recent_utterances.is_empty());

        // Re-record and verify 90s TTL expiration
        mem.record_committed_utterance(
            wechat_key.clone(),
            SessionBoundaryTrust::Low,
            "发完这条马上过90秒。",
            t0 + Duration::from_secs(45),
        );
        let r3 = mem.recall(&wechat_key, None, t0 + Duration::from_secs(140));
        assert!(r3.recent_utterances.is_empty());
    }

    #[test]
    fn fuzzy_dedup_tolerates_minor_punctuation_and_char_edits() {
        let recent = vec!["我们下周把 Redis 迁移到 Valkey。".to_string()];
        // User edited punctuation and added a trailing word
        let cursor = "前文内容。我们下周把Redis迁移到Valkey！另外";
        let deduped = dedup_recent_against_cursor(&recent, Some(cursor));
        assert!(deduped.is_empty());
    }

    #[test]
    fn ocr_cache_respects_60s_ttl_and_clears_on_low_trust_focus_switch() {
        let mut mem = WindowSessionMemory::new();
        let t0 = Instant::now();

        let code_key = SessionKey::from_window(&win("Code", "ocr.rs", 100), None);
        mem.update_ocr_cache(
            code_key.clone(),
            SessionBoundaryTrust::High,
            0xABCD_1234,
            vec!["ScreenCaptureKit".to_string()],
            t0,
        );
        assert_eq!(
            mem.lookup_ocr_cache(&code_key, t0 + Duration::from_secs(30)),
            Some((0xABCD_1234, vec!["ScreenCaptureKit".to_string()]))
        );
        assert_eq!(
            mem.lookup_ocr_cache(&code_key, t0 + Duration::from_secs(61)),
            None
        );

        let im_key = SessionKey::from_window(&win("WeChat", "WeChat", 200), None);
        mem.update_ocr_cache(
            im_key.clone(),
            SessionBoundaryTrust::Low,
            0x9999,
            vec!["InternalProjectX".to_string()],
            t0,
        );
        assert!(mem
            .lookup_ocr_cache(&im_key, t0 + Duration::from_secs(5))
            .is_some());
        mem.on_focus_changed(Some(&code_key));
        assert!(mem
            .lookup_ocr_cache(&im_key, t0 + Duration::from_secs(6))
            .is_none());
    }

    #[test]
    fn debug_output_never_leaks_plaintext_utterances() {
        let mut mem = WindowSessionMemory::new();
        let key = SessionKey::from_window(&win("Code", "secret_title.rs", 1), None);
        mem.record_committed_utterance(
            key,
            SessionBoundaryTrust::High,
            "SUPER_SECRET_UTTERANCE_BODY",
            Instant::now(),
        );
        let dbg = format!("{mem:?}");
        assert!(!dbg.contains("SUPER_SECRET_UTTERANCE_BODY"));
        assert!(!dbg.contains("secret_title"));
    }
}
