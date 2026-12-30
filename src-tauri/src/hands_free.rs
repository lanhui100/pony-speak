use crate::managers::audio::AudioRecordingManager;
use crate::overlay;
use crate::settings::{self, OverlayStyle, ShortcutActivation};
use crate::TranscriptionCoordinator;
use log::{debug, info, warn};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager};

/// Encapsulated runtime state for Hands-Free continuous dictation.
///
/// Can be instantiated independently per host/test instance; free functions
/// below delegate to `DEFAULT_STATE` for backward compatibility.
pub struct HandsFreeState {
    active: AtomicBool,
    paused_by_user: AtomicBool,
    semantic_turn_ended: AtomicBool,
    preview_accepting: AtomicBool,
    preview_text_generation: AtomicU64,
    latest_preview_text: Mutex<String>,
    resume_generation: AtomicU64,
}

impl HandsFreeState {
    pub const fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            paused_by_user: AtomicBool::new(false),
            semantic_turn_ended: AtomicBool::new(false),
            preview_accepting: AtomicBool::new(false),
            preview_text_generation: AtomicU64::new(0),
            latest_preview_text: Mutex::new(String::new()),
            resume_generation: AtomicU64::new(0),
        }
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::SeqCst)
    }

    pub fn clear_active(&self) {
        self.active.store(false, Ordering::SeqCst);
        self.semantic_turn_ended.store(false, Ordering::SeqCst);
        self.clear_latest_preview_text();
        self.resume_generation.fetch_add(1, Ordering::SeqCst);
    }

    pub fn clear_paused_by_user(&self) {
        self.paused_by_user.store(false, Ordering::SeqCst);
    }

    pub fn mark_semantic_turn_ended(&self) {
        self.semantic_turn_ended.store(true, Ordering::Release);
    }

    pub fn clear_semantic_turn_ended(&self) {
        self.semantic_turn_ended.store(false, Ordering::Release);
    }

    pub fn is_semantic_turn_ended(&self) -> bool {
        self.semantic_turn_ended.load(Ordering::Acquire)
    }

    pub fn begin_utterance_preview(&self) {
        self.preview_text_generation.store(0, Ordering::Release);
        self.latest_preview_text
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.preview_accepting.store(true, Ordering::Release);
    }

    pub fn stop_auto_send_preview_signal(&self) {
        self.preview_accepting.store(false, Ordering::Release);
        self.preview_text_generation.store(0, Ordering::Release);
    }

    pub fn preview_text_generation(&self) -> u64 {
        self.preview_text_generation.load(Ordering::Acquire)
    }

    pub fn set_latest_preview_text(&self, committed: &str, tentative: &str) {
        if !self.preview_accepting.load(Ordering::Acquire) {
            return;
        }
        let combined = combine_preview_text(committed, tentative);
        let mut guard = self
            .latest_preview_text
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let changed = *guard != combined;
        let has_text = !combined.is_empty();
        *guard = combined;
        if has_text && (changed || self.preview_text_generation.load(Ordering::Acquire) == 0) {
            self.preview_text_generation.fetch_add(1, Ordering::AcqRel);
        }
    }

    pub fn take_latest_preview_text(&self) -> String {
        self.preview_accepting.store(false, Ordering::Release);
        self.preview_text_generation.store(0, Ordering::Release);
        let mut guard = self
            .latest_preview_text
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    }

    pub fn clear_latest_preview_text(&self) {
        self.preview_accepting.store(false, Ordering::Release);
        self.preview_text_generation.store(0, Ordering::Release);
        self.latest_preview_text
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0x3040..=0x30FF
            | 0xAC00..=0xD7AF
    )
}

fn combine_preview_text(committed: &str, tentative: &str) -> String {
    let c = committed.trim();
    let t = tentative.trim();
    if c.is_empty() {
        return t.to_string();
    }
    if t.is_empty() {
        return c.to_string();
    }
    let last = c.chars().last();
    let first = t.chars().next();
    let needs_space = match (last, first) {
        (Some(l), Some(f)) => {
            !l.is_whitespace()
                && !f.is_whitespace()
                && !is_cjk_char(l)
                && !is_cjk_char(f)
                && !matches!(f, '.' | ',' | '!' | '?' | ':' | ';' | ')' | ']' | '}')
        }
        _ => false,
    };
    if needs_space {
        format!("{c} {t}")
    } else {
        format!("{c}{t}")
    }
}

impl Default for HandsFreeState {
    fn default() -> Self {
        Self::new()
    }
}

static DEFAULT_STATE: HandsFreeState = HandsFreeState::new();

/// Returns true if a Hands-Free dictation session is currently active.
pub fn is_active() -> bool {
    DEFAULT_STATE.is_active()
}

/// Clears the active flag (e.g. when a session completes with a fatal error or is cancelled).
pub fn clear_active() {
    DEFAULT_STATE.clear_active();
}

/// Clears the paused-by-user flag when a brand-new recording starts.
pub fn clear_paused_by_user() {
    DEFAULT_STATE.clear_paused_by_user();
}

/// Marks that `smart-turn-v3.2` detected a completed semantic turn.
pub fn mark_semantic_turn_ended() {
    DEFAULT_STATE.mark_semantic_turn_ended();
}

/// Clears the semantic turn completion flag (e.g., when speech resumes or a new
/// recording session begins).
pub fn clear_semantic_turn_ended() {
    DEFAULT_STATE.clear_semantic_turn_ended();
}

/// Returns whether `smart-turn-v3.2` has confirmed semantic turn completion since
/// the last active speech frame.
pub fn is_semantic_turn_ended() -> bool {
    DEFAULT_STATE.is_semantic_turn_ended()
}

/// Opens preview capture for a brand-new utterance, clearing any prior preview text.
pub fn begin_utterance_preview() {
    DEFAULT_STATE.begin_utterance_preview();
}

/// Returns the monotonic generation of non-empty streaming preview updates for
/// the current utterance (`0` when no preview text has been emitted yet).
pub fn preview_text_generation() -> u64 {
    DEFAULT_STATE.preview_text_generation()
}

/// Updates the cached live preview text for the current utterance.
pub fn set_latest_preview_text(committed: &str, tentative: &str) {
    DEFAULT_STATE.set_latest_preview_text(committed, tentative);
}

/// Takes and clears the cached live preview text for immediate commit.
pub fn take_latest_preview_text() -> String {
    DEFAULT_STATE.take_latest_preview_text()
}

/// Clears the cached live preview text at utterance boundaries.
pub fn clear_latest_preview_text() {
    DEFAULT_STATE.clear_latest_preview_text();
}

/// Triggers auto-send (finalize → polish → paste) for the currently active
/// locked dictation session after post-speech silence is confirmed.
pub fn trigger_auto_send(app: &AppHandle) {
    clear_semantic_turn_ended();
    // Disarm the auto-send preview signal so delayed streaming tokens cannot
    // re-arm auto-send, while keeping `latest_preview_text` available so the
    // user can still press `commit_preview` during ASR finalization or polishing.
    DEFAULT_STATE.stop_auto_send_preview_signal();
    let Some(coordinator) = app.try_state::<TranscriptionCoordinator>() else {
        debug!("Skipping auto-send: TranscriptionCoordinator not initialized");
        return;
    };
    info!("Post-speech silence confirmed; triggering automatic finalize & send");
    coordinator.stop_active_recording();
}

/// Schedules seamless Hands-Free re-arming after an utterance completes and
/// finishes pasting, so the user can keep dictating continuously without
/// touching any hotkey. Does not re-arm on fatal/muted-mic outcomes (`should_resume = false`).
pub fn on_utterance_completed(app: &AppHandle, should_resume: bool, delay_ms: u64) {
    if !is_active() {
        return;
    }
    let settings = settings::get_settings(app);
    if !should_resume || !settings.hands_free_mode || settings.overlay_style == OverlayStyle::None {
        clear_active();
        if let Some(am) = app.try_state::<Arc<AudioRecordingManager>>() {
            if !am.is_recording() {
                am.stop_microphone_stream();
            }
        }
        return;
    }

    let gen = DEFAULT_STATE
        .resume_generation
        .fetch_add(1, Ordering::SeqCst)
        + 1;
    let app_clone = app.clone();
    tauri::async_runtime::spawn(async move {
        if delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
        }
        if !is_active() || DEFAULT_STATE.resume_generation.load(Ordering::SeqCst) != gen {
            return;
        }
        let latest = settings::get_settings(&app_clone);
        if !latest.hands_free_mode || latest.overlay_style == OverlayStyle::None {
            clear_active();
            return;
        }
        if let Some(am) = app_clone.try_state::<Arc<AudioRecordingManager>>() {
            if am.is_recording() {
                return;
            }
        }
        let Some(coordinator) = app_clone.try_state::<TranscriptionCoordinator>() else {
            return;
        };
        clear_semantic_turn_ended();
        clear_latest_preview_text();
        clear_paused_by_user();
        debug!("Hands-Free auto-resuming listening for next utterance");
        let _ = app_clone.emit_to("recording_overlay", "hands-free-state", "listening");
        coordinator.start_if_idle("transcribe", "hands_free");
    });
}

/// Consumes the paused-by-user flag and returns the appropriate OTLP trace outcome.
pub fn take_cancel_outcome() -> &'static str {
    if DEFAULT_STATE.paused_by_user.swap(false, Ordering::SeqCst) {
        "paused_by_user"
    } else {
        "cancelled"
    }
}

/// Called when the user toggles the `hands_free_mode` setting in the Settings UI.
pub fn on_hands_free_mode_changed(app: &AppHandle, enabled: bool) {
    let recording = app
        .try_state::<Arc<AudioRecordingManager>>()
        .is_some_and(|am| am.is_recording());
    let session_active = recording || overlay::is_session_showing();

    if enabled {
        info!("Hands-Free mode enabled");
        if !session_active {
            clear_active();
            if let Some(audio_manager) = app.try_state::<Arc<AudioRecordingManager>>() {
                audio_manager.stop_microphone_stream();
            }
            overlay::show_deactivated_overlay(app);
            let _ = app.emit_to("recording_overlay", "hands-free-state", "deactivated");
        } else {
            // Sync active overlay immediately so the pause control and shortcut stay current.
            let _ = app.emit_to("recording_overlay", "hands-free-state", "listening");
        }
    } else {
        info!("Hands-Free mode disabled");
        DEFAULT_STATE
            .resume_generation
            .fetch_add(1, Ordering::SeqCst);
        DEFAULT_STATE
            .semantic_turn_ended
            .store(false, Ordering::SeqCst);
        clear_latest_preview_text();
        let was_active = DEFAULT_STATE.active.swap(false, Ordering::SeqCst);
        if was_active {
            DEFAULT_STATE.paused_by_user.store(true, Ordering::SeqCst);
            crate::utils::cancel_current_operation_with_outcome(app, "paused_by_user");
            overlay::force_hide_recording_overlay(app);
        } else if !session_active {
            // Only hide when idle (e.g. showing the deactivated circle); never hide
            // an unrelated regular `transcribe` session that is currently in progress.
            overlay::force_hide_recording_overlay(app);
        }
        let _ = app.emit_to("recording_overlay", "hands-free-state", "off");
    }
}

/// Immediately pauses an active session without pasting, records
/// `outcome = "paused_by_user"` on the active trace (including during
/// `Stage::Processing`), releases the microphone completely, and returns
/// the overlay to the circular `Deactivated` state.
pub fn pause_to_deactivated(app: &AppHandle) {
    info!("Hands-Free paused by user — aborting without paste and releasing microphone");
    DEFAULT_STATE
        .resume_generation
        .fetch_add(1, Ordering::SeqCst);
    DEFAULT_STATE
        .semantic_turn_ended
        .store(false, Ordering::SeqCst);
    clear_latest_preview_text();
    DEFAULT_STATE.active.store(false, Ordering::SeqCst);
    DEFAULT_STATE.paused_by_user.store(true, Ordering::SeqCst);

    crate::utils::cancel_current_operation_with_outcome(app, "paused_by_user");

    // Guarantee complete microphone release (zero capture/inference) even if
    // `always_on_microphone` or `lazy_stream_close` is enabled.
    // Note: `cancel_current_operation_with_outcome` already transitions the
    // overlay to `deactivated` and emits `hands-free-state` when Hands-Free
    // mode is enabled, so do not trigger a duplicate transition here.
    if let Some(audio_manager) = app.try_state::<Arc<AudioRecordingManager>>() {
        audio_manager.stop_microphone_stream();
    }
}

/// Toggles Hands-Free between `Deactivated` (circular MicOff icon, mic released)
/// and `Active` (listening / streaming / transcribing).
pub fn toggle_active(app: &AppHandle) -> Result<(), String> {
    let settings = settings::get_settings(app);
    if !settings.hands_free_mode {
        debug!("Ignoring hands_free_toggle: hands_free_mode is disabled");
        return Ok(());
    }

    let recording = app
        .try_state::<Arc<AudioRecordingManager>>()
        .is_some_and(|am| am.is_recording());

    if is_active() || recording || overlay::is_session_showing() {
        pause_to_deactivated(app);
        return Ok(());
    }

    if settings.overlay_style == OverlayStyle::None {
        warn!("Ignoring hands_free_toggle start: overlay_style is None");
        return Ok(());
    }

    // Activate Hands-Free listening via the standard TranscriptionCoordinator.
    let Some(coordinator) = app.try_state::<TranscriptionCoordinator>() else {
        warn!("TranscriptionCoordinator is not initialized; cannot start hands-free");
        return Err("TranscriptionCoordinator is not initialized".to_string());
    };

    DEFAULT_STATE
        .resume_generation
        .fetch_add(1, Ordering::SeqCst);
    clear_semantic_turn_ended();
    clear_latest_preview_text();
    clear_paused_by_user();
    DEFAULT_STATE.active.store(true, Ordering::SeqCst);
    let _ = app.emit_to("recording_overlay", "hands-free-state", "listening");

    coordinator.send_input(
        "transcribe",
        "hands_free",
        true,
        ShortcutActivation::Toggle,
        Duration::ZERO,
    );

    Ok(())
}

/// Restores the circular `Deactivated` capsule at startup when `hands_free_mode`
/// is already enabled in persisted settings.
pub fn init_at_startup(app: &AppHandle) {
    let settings = settings::get_settings(app);
    if settings.hands_free_mode && settings.overlay_style != OverlayStyle::None {
        clear_active();
        if let Some(audio_manager) = app.try_state::<Arc<AudioRecordingManager>>() {
            audio_manager.stop_microphone_stream();
        }
        overlay::show_deactivated_overlay(app);
        let _ = app.emit_to("recording_overlay", "hands-free-state", "deactivated");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paused_by_user_flag_is_consumed_once() {
        clear_paused_by_user();
        assert_eq!(take_cancel_outcome(), "cancelled");

        DEFAULT_STATE.paused_by_user.store(true, Ordering::SeqCst);
        assert_eq!(take_cancel_outcome(), "paused_by_user");
        assert_eq!(take_cancel_outcome(), "cancelled");
    }

    #[test]
    fn semantic_turn_flag_sets_and_clears() {
        clear_semantic_turn_ended();
        assert!(!is_semantic_turn_ended());
        mark_semantic_turn_ended();
        assert!(is_semantic_turn_ended());
        clear_semantic_turn_ended();
        assert!(!is_semantic_turn_ended());
    }

    #[test]
    fn preview_generation_tracks_changes_and_rejects_stale_updates() {
        clear_latest_preview_text();
        assert_eq!(preview_text_generation(), 0);
        // Updates while not accepting are ignored.
        set_latest_preview_text("stale", "");
        assert_eq!(preview_text_generation(), 0);
        assert_eq!(take_latest_preview_text(), "");

        begin_utterance_preview();
        set_latest_preview_text("同", "");
        let gen1 = preview_text_generation();
        assert!(gen1 > 0);
        // Duplicate identical text does not advance generation.
        set_latest_preview_text("同", "");
        assert_eq!(preview_text_generation(), gen1);
        // Growing text advances generation.
        set_latest_preview_text("同", "意");
        assert!(preview_text_generation() > gen1);

        // Disarming auto-send preview signal zeroes generation but preserves text for commit_preview.
        DEFAULT_STATE.stop_auto_send_preview_signal();
        assert_eq!(preview_text_generation(), 0);
        set_latest_preview_text("stale-after-auto-send", "");
        assert_eq!(preview_text_generation(), 0);
        assert_eq!(take_latest_preview_text(), "同意");
        assert_eq!(take_latest_preview_text(), "");
    }

    #[test]
    fn latest_preview_text_combines_cjk_and_latin_and_clears_on_take() {
        begin_utterance_preview();
        set_latest_preview_text("同", "意");
        assert!(preview_text_generation() > 0);
        assert_eq!(take_latest_preview_text(), "同意");
        assert_eq!(preview_text_generation(), 0);
        assert_eq!(take_latest_preview_text(), "");

        begin_utterance_preview();
        set_latest_preview_text("hello", "world");
        assert_eq!(take_latest_preview_text(), "hello world");
    }
}
