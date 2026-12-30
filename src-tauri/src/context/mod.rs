//! Privacy-preserving desktop context collection, two-tier bounded session
//! memory, secret sanitization, and deterministic token budgeting for LLM
//! post-processing.

pub mod budget;
pub mod memory;
pub mod ocr;
pub mod ocr_manager;
pub mod paddle_ocr;
pub mod sanitizer;
pub mod worker;

#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(target_os = "windows")]
pub mod windows;

use std::fmt;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::oneshot;

use crate::active_app::ActiveWindowContext;
use crate::settings::AppSettings;
use memory::{session_boundary_trust, SessionKey, SessionRecall, WindowSessionMemory};
use worker::ContextWorker;

/// Default excluded application names (password managers & credential vaults).
pub fn default_excluded_apps() -> Vec<String> {
    vec![
        "1password".to_string(),
        "bitwarden".to_string(),
        "keepass".to_string(),
        "keepassxc".to_string(),
        "keychain access".to_string(),
        "lastpass".to_string(),
        "dashlane".to_string(),
        "enpass".to_string(),
        "authy".to_string(),
    ]
}

/// Mutually exclusive visual desktop context channel for LLM post-processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisualContextMode {
    /// Post-processing disabled, Apple Intelligence (on-device small budget),
    /// or user opted out of both screenshot and OCR.
    None,
    /// L3 window screenshot only (skips L2 OCR completely to avoid dirty OCR
    /// noise and extra local CPU load).
    Screenshot,
    /// L2 on-device OCR only (used when screenshot is disabled or the active
    /// model/endpoint is in vision-rejection cooldown).
    Ocr,
}

/// Resolve the mutually exclusive visual context channel (`Screenshot` vs `Ocr`
/// vs `None`) from current settings and live vision-rejection state.
pub fn resolve_visual_context_mode(
    settings: &AppSettings,
    vision_rejected: bool,
) -> VisualContextMode {
    if !settings.post_process_enabled {
        return VisualContextMode::None;
    }
    if settings.post_process_provider_id == crate::settings::APPLE_INTELLIGENCE_PROVIDER_ID {
        return VisualContextMode::None;
    }
    if settings.context_multimodal_screenshot_enabled && !vision_rejected {
        return VisualContextMode::Screenshot;
    }
    if settings.context_screen_ocr_enabled {
        return VisualContextMode::Ocr;
    }
    VisualContextMode::None
}

/// Helper to query whether the currently selected post-processing provider and
/// model are in vision-rejection cooldown.
pub fn active_provider_vision_rejected(settings: &AppSettings) -> bool {
    let Some(provider) = settings
        .post_process_providers
        .iter()
        .find(|p| p.id == settings.post_process_provider_id)
    else {
        return false;
    };
    let model = settings
        .post_process_models
        .get(&settings.post_process_provider_id)
        .map(String::as_str)
        .unwrap_or("");
    crate::llm_client::is_provider_vision_rejected(provider, model)
}

/// Source of screen-derived vocabulary (Phase 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum OcrSource {
    Fresh,
    Cached,
}

/// L1 text context read from the currently focused editable control.
/// Never derives `Debug` directly so editor plaintext cannot leak into logs.
#[derive(Clone, Default)]
pub struct EditorContext {
    pub text_before_cursor: String,
    pub text_after_cursor: String,
    pub selected_text: Option<String>,
}

impl fmt::Debug for EditorContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EditorContext")
            .field("before_chars", &self.text_before_cursor.chars().count())
            .field("after_chars", &self.text_after_cursor.chars().count())
            .field(
                "selected_chars",
                &self.selected_text.as_ref().map(|s| s.chars().count()),
            )
            .finish()
    }
}

/// L2 screen OCR vocabulary (Phase 2).
#[derive(Clone, Default)]
#[allow(dead_code)]
pub struct ScreenVocabulary {
    pub source: Option<OcrSource>,
    pub phash: Option<u64>,
    pub terms: Vec<String>,
}

impl fmt::Debug for ScreenVocabulary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScreenVocabulary")
            .field("source", &self.source)
            .field("has_phash", &self.phash.is_some())
            .field("term_count", &self.terms.len())
            .finish()
    }
}

/// Snapshot of desktop context collected for a single utterance.
/// Implements a redacted `Debug` to prevent leaking editor text, titles, or
/// screenshots into log files or telemetry spans.
#[derive(Clone)]
pub struct DesktopContextSnapshot {
    pub captured_at: Instant,
    pub window: ActiveWindowContext,
    pub conversation_hash: Option<u64>,
    pub editor: Option<EditorContext>,
    pub screen_vocab: Option<ScreenVocabulary>,
    pub screenshot_jpeg_b64: Option<String>,
}

impl fmt::Debug for DesktopContextSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DesktopContextSnapshot")
            .field("window", &self.window)
            .field("has_conversation_hash", &self.conversation_hash.is_some())
            .field("editor", &self.editor)
            .field("screen_vocab", &self.screen_vocab)
            .field(
                "screenshot_bytes",
                &self.screenshot_jpeg_b64.as_ref().map(|s| s.len()),
            )
            .finish()
    }
}

/// Returns true if `window` matches the excluded apps list, a private/incognito
/// browser window, or a sensitive authentication/payment window title.
/// All checks happen strictly locally; raw titles never leave the device.
pub fn should_skip_context(window: &ActiveWindowContext, excluded_apps: &[String]) -> bool {
    if let Some(app_name) = window.app_name.as_deref() {
        let lower_app = app_name.trim().to_ascii_lowercase();
        if !lower_app.is_empty()
            && excluded_apps.iter().any(|ex| {
                let ex_lower = ex.trim().to_ascii_lowercase();
                !ex_lower.is_empty() && (lower_app == ex_lower || lower_app.contains(&ex_lower))
            })
        {
            return true;
        }
    }

    if let Some(title) = window.window_title.as_deref() {
        let lower = title.trim().to_ascii_lowercase();
        // Use raw `category()` (app-level) rather than `polish_category()`, because
        // `polish_category()` reclassifies browser tabs like "Sign in to GitHub - Chrome"
        // or "Log in to Gmail - Chrome" into Ide/Email/Chat and would bypass auth blocking.
        let check_auth_markers = matches!(
            window.category(),
            crate::active_app::ActiveAppCategory::Browser
                | crate::active_app::ActiveAppCategory::Other
        );
        if is_incognito_or_sensitive_title(&lower, check_auth_markers) {
            return true;
        }
    }

    false
}

fn is_incognito_or_sensitive_title(lower_title: &str, check_auth_markers: bool) -> bool {
    if lower_title.is_empty() {
        return false;
    }
    const INCOGNITO_MARKERS: &[&str] = &[
        "incognito",
        "inprivate",
        "private browsing",
        "无痕",
        "隐私浏览",
    ];
    if INCOGNITO_MARKERS.iter().any(|m| lower_title.contains(m)) {
        return true;
    }
    // Sensitive credential/key file titles must be skipped in ALL app categories
    // (including IDEs & terminals) so `.env` or private key buffers never leave the device.
    const SENSITIVE_FILE_MARKERS: &[&str] = &[
        ".env",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "credentials.json",
        "secrets.yaml",
        "secrets.yml",
        "secrets.json",
        ".pem",
        ".p12",
        ".pfx",
        ".kdbx",
    ];
    if SENSITIVE_FILE_MARKERS
        .iter()
        .any(|m| lower_title.contains(m))
    {
        return true;
    }
    if !check_auth_markers {
        return false;
    }
    const AUTH_PAYMENT_MARKERS: &[&str] = &[
        "sign in",
        "log in",
        "login",
        "password",
        "checkout",
        "支付",
        "收银台",
        "密码",
        "登录",
    ];
    AUTH_PAYMENT_MARKERS.iter().any(|m| lower_title.contains(m))
}

/// Managed Tauri state coordinating asynchronous context collection and
/// in-memory two-tier session recall.
pub struct ContextCollector {
    worker: ContextWorker,
    memory: Arc<Mutex<WindowSessionMemory>>,
    ocr_manager: Option<Arc<ocr_manager::OcrModelManager>>,
    app_handle: Option<tauri::AppHandle>,
}

impl Default for ContextCollector {
    fn default() -> Self {
        Self::new()
    }
}

impl ContextCollector {
    pub fn new() -> Self {
        let memory = Arc::new(Mutex::new(WindowSessionMemory::new()));
        Self {
            worker: ContextWorker::new(Arc::clone(&memory)),
            memory,
            ocr_manager: None,
            app_handle: None,
        }
    }

    pub fn with_ocr_manager(
        ocr_manager: Arc<ocr_manager::OcrModelManager>,
        app_handle: Option<tauri::AppHandle>,
    ) -> Self {
        let memory = Arc::new(Mutex::new(WindowSessionMemory::new()));
        Self {
            worker: ContextWorker::with_ocr_manager(
                Arc::clone(&memory),
                Some(Arc::clone(&ocr_manager)),
            ),
            memory,
            ocr_manager: Some(ocr_manager),
            app_handle,
        }
    }

    /// Trigger asynchronous L1 (and Phase 2/3 L2/L3) collection for an active
    /// utterance session. Returns immediately without blocking the caller.
    pub fn start_collection(
        &self,
        session_id: u64,
        window: ActiveWindowContext,
        owner_pid: Option<i32>,
        settings: &AppSettings,
        cancel: Arc<AtomicBool>,
    ) -> oneshot::Receiver<Option<DesktopContextSnapshot>> {
        if should_skip_context(&window, &settings.context_excluded_apps) {
            let (tx, rx) = oneshot::channel();
            let _ = tx.send(None);
            return rx;
        }
        if !settings.post_process_enabled {
            let (tx, rx) = oneshot::channel();
            let _ = tx.send(None);
            return rx;
        }
        let editor_enabled = settings.context_editor_enabled;
        let vision_rejected = active_provider_vision_rejected(settings);
        let visual_mode = resolve_visual_context_mode(settings, vision_rejected);
        let ocr_enabled = matches!(visual_mode, VisualContextMode::Ocr);
        let multimodal_enabled = matches!(visual_mode, VisualContextMode::Screenshot);

        #[cfg(target_os = "windows")]
        if ocr_enabled {
            if let (Some(ocr_mgr), Some(app_handle)) = (&self.ocr_manager, &self.app_handle) {
                ocr_mgr.maybe_trigger_auto_download(app_handle);
            }
        }
        #[cfg(not(target_os = "windows"))]
        let _ = (&self.ocr_manager, &self.app_handle);

        self.worker.request_async(
            session_id,
            window,
            owner_pid,
            editor_enabled,
            ocr_enabled,
            multimodal_enabled,
            settings.context_excluded_apps.clone(),
            cancel,
        )
    }

    /// Update the per-window incremental OCR pHash & vocabulary cache.
    pub fn update_ocr_cache(
        &self,
        window: &ActiveWindowContext,
        conversation_hash: Option<u64>,
        phash: u64,
        terms: Vec<String>,
        settings: &AppSettings,
    ) {
        let visual_mode =
            resolve_visual_context_mode(settings, active_provider_vision_rejected(settings));
        if !matches!(visual_mode, VisualContextMode::Ocr)
            || should_skip_context(window, &settings.context_excluded_apps)
        {
            return;
        }
        let key = SessionKey::from_window(window, conversation_hash);
        let trust = session_boundary_trust(window.app_name.as_deref());
        if let Ok(mut guard) = self.memory.lock() {
            guard.update_ocr_cache(key, trust, phash, terms, Instant::now());
        }
    }

    /// Recall bounded session history and glossary for `window` if enabled and
    /// not excluded.
    pub fn recall_session(
        &self,
        window: &ActiveWindowContext,
        conversation_hash: Option<u64>,
        text_before_cursor: Option<&str>,
        settings: &AppSettings,
    ) -> SessionRecall {
        if !settings.context_session_memory_enabled
            || should_skip_context(window, &settings.context_excluded_apps)
        {
            return SessionRecall::default();
        }
        let key = SessionKey::from_window(window, conversation_hash);
        let Ok(mut guard) = self.memory.lock() else {
            return SessionRecall::default();
        };
        guard.recall(&key, text_before_cursor, Instant::now())
    }

    /// Record a successfully pasted utterance into in-memory two-tier session
    /// memory.
    pub fn record_committed(
        &self,
        window: &ActiveWindowContext,
        conversation_hash: Option<u64>,
        committed_text: &str,
        settings: &AppSettings,
    ) {
        if !settings.context_session_memory_enabled
            || should_skip_context(window, &settings.context_excluded_apps)
        {
            return;
        }
        let key = SessionKey::from_window(window, conversation_hash);
        let trust = session_boundary_trust(window.app_name.as_deref());
        if let Ok(mut guard) = self.memory.lock() {
            guard.record_committed_utterance(key, trust, committed_text, Instant::now());
        }
    }

    /// Notify session memory that focus shifted away so low-trust IM buffers
    /// are cleared immediately.
    pub fn notify_focus_changed(&self, current_window: Option<&ActiveWindowContext>) {
        let key = current_window.map(|w| SessionKey::from_window(w, None));
        if let Ok(mut guard) = self.memory.lock() {
            guard.on_focus_changed(key.as_ref());
        }
    }

    /// Clear all in-memory session data (e.g., when user disables session
    /// memory).
    pub fn clear_memory(&self) {
        if let Ok(mut guard) = self.memory.lock() {
            guard.clear_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_visual_context_mode_enforces_mutual_exclusion_and_fallback() {
        let mut s = crate::settings::get_default_settings();
        s.post_process_provider_id = "custom".to_string();

        // Post-processing disabled -> None regardless of context toggles.
        s.post_process_enabled = false;
        s.context_multimodal_screenshot_enabled = true;
        s.context_screen_ocr_enabled = true;
        assert_eq!(
            resolve_visual_context_mode(&s, false),
            VisualContextMode::None
        );

        // Post-processing enabled + screenshot enabled + vision healthy -> Screenshot only.
        s.post_process_enabled = true;
        assert_eq!(
            resolve_visual_context_mode(&s, false),
            VisualContextMode::Screenshot
        );

        // Vision rejected -> auto-fallback to OCR even if user had screenshot enabled.
        assert_eq!(
            resolve_visual_context_mode(&s, true),
            VisualContextMode::Ocr
        );

        // Screenshot disabled + default OCR enabled -> OCR only.
        s.context_multimodal_screenshot_enabled = false;
        s.context_screen_ocr_enabled = true;
        assert_eq!(
            resolve_visual_context_mode(&s, false),
            VisualContextMode::Ocr
        );

        // Both disabled and not rejected -> None.
        s.context_screen_ocr_enabled = false;
        assert_eq!(
            resolve_visual_context_mode(&s, false),
            VisualContextMode::None
        );

        // Apple Intelligence -> None (on-device small budget).
        s.post_process_provider_id = crate::settings::APPLE_INTELLIGENCE_PROVIDER_ID.to_string();
        s.context_multimodal_screenshot_enabled = true;
        s.context_screen_ocr_enabled = true;
        assert_eq!(
            resolve_visual_context_mode(&s, false),
            VisualContextMode::None
        );

        // Explicit OCR opt-out must be respected even during vision-rejection cooldown.
        s.post_process_provider_id = "custom".to_string();
        s.context_multimodal_screenshot_enabled = true;
        s.context_screen_ocr_enabled = false;
        assert_eq!(
            resolve_visual_context_mode(&s, true),
            VisualContextMode::None
        );
    }

    #[test]
    fn skips_password_managers_incognito_and_sensitive_titles() {
        let excluded = default_excluded_apps();

        let pw_app = ActiveWindowContext {
            app_name: Some("1Password".to_string()),
            window_title: Some("Vault".to_string()),
            window_handle: Some(1),
        };
        assert!(should_skip_context(&pw_app, &excluded));

        let incognito = ActiveWindowContext {
            app_name: Some("Chrome".to_string()),
            window_title: Some("Docs - Google Chrome (Incognito)".to_string()),
            window_handle: Some(2),
        };
        assert!(should_skip_context(&incognito, &excluded));

        let login_page = ActiveWindowContext {
            app_name: Some("Edge".to_string()),
            window_title: Some("Sign in to GitHub".to_string()),
            window_handle: Some(3),
        };
        assert!(should_skip_context(&login_page, &excluded));

        let normal = ActiveWindowContext {
            app_name: Some("Code".to_string()),
            window_title: Some("actions.rs — pony-speak".to_string()),
            window_handle: Some(4),
        };
        assert!(!should_skip_context(&normal, &excluded));

        let ide_login_file = ActiveWindowContext {
            app_name: Some("Code".to_string()),
            window_title: Some("login_handler.rs — pony-speak".to_string()),
            window_handle: Some(5),
        };
        assert!(!should_skip_context(&ide_login_file, &excluded));

        // Browser tabs for GitHub/Feishu/Gmail login MUST still be blocked even though
        // `polish_category()` would reclassify them as Ide/Chat/Email.
        let chrome_github_login = ActiveWindowContext {
            app_name: Some("Chrome".to_string()),
            window_title: Some("Sign in to GitHub - Google Chrome".to_string()),
            window_handle: Some(6),
        };
        assert!(should_skip_context(&chrome_github_login, &excluded));

        let chrome_feishu_login = ActiveWindowContext {
            app_name: Some("Google Chrome".to_string()),
            window_title: Some("飞书登录 - Google Chrome".to_string()),
            window_handle: Some(7),
        };
        assert!(should_skip_context(&chrome_feishu_login, &excluded));
    }

    #[test]
    fn snapshot_debug_redacts_editor_and_screenshot_contents() {
        let snap = DesktopContextSnapshot {
            captured_at: Instant::now(),
            window: ActiveWindowContext {
                app_name: Some("Code".to_string()),
                window_title: Some("SECRET_TITLE".to_string()),
                window_handle: Some(10),
            },
            conversation_hash: Some(999),
            editor: Some(EditorContext {
                text_before_cursor: "SECRET_BEFORE_TEXT".to_string(),
                text_after_cursor: "SECRET_AFTER_TEXT".to_string(),
                selected_text: Some("SECRET_SELECTED".to_string()),
            }),
            screen_vocab: Some(ScreenVocabulary {
                source: Some(OcrSource::Fresh),
                phash: Some(0x1234_5678),
                terms: vec!["SECRET_TERM".to_string()],
            }),
            screenshot_jpeg_b64: Some("BASE64_SECRET_PAYLOAD".to_string()),
        };

        let dbg = format!("{snap:?}");
        assert!(!dbg.contains("SECRET_TITLE"));
        assert!(!dbg.contains("SECRET_BEFORE_TEXT"));
        assert!(!dbg.contains("SECRET_AFTER_TEXT"));
        assert!(!dbg.contains("SECRET_SELECTED"));
        assert!(!dbg.contains("SECRET_TERM"));
        assert!(!dbg.contains("BASE64_SECRET_PAYLOAD"));
    }

    #[test]
    fn skips_sensitive_file_titles_in_ide() {
        let excluded = default_excluded_apps();
        let env_ide = ActiveWindowContext {
            app_name: Some("Code".to_string()),
            window_title: Some(".env.local - pony-speak - Visual Studio Code".to_string()),
            window_handle: Some(1),
        };
        assert!(should_skip_context(&env_ide, &excluded));

        let key_ide = ActiveWindowContext {
            app_name: Some("Cursor".to_string()),
            window_title: Some("id_rsa - Cursor".to_string()),
            window_handle: Some(2),
        };
        assert!(should_skip_context(&key_ide, &excluded));

        let normal_ide = ActiveWindowContext {
            app_name: Some("Cursor".to_string()),
            window_title: Some("login_handler.rs - pony-speak - Cursor".to_string()),
            window_handle: Some(3),
        };
        assert!(!should_skip_context(&normal_ide, &excluded));
    }
}
