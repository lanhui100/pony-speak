use crate::managers::audio::AudioRecordingManager;
use crate::overlay;
use crate::settings::{self, OverlayStyle, ShortcutActivation};
use crate::TranscriptionCoordinator;
use log::{debug, info, warn};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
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
    resume_generation: AtomicU64,
}

impl HandsFreeState {
    pub const fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            paused_by_user: AtomicBool::new(false),
            semantic_turn_ended: AtomicBool::new(false),
            resume_generation: AtomicU64::new(0),
        }
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::SeqCst)
    }

    pub fn clear_active(&self) {
        self.active.store(false, Ordering::SeqCst);
        self.semantic_turn_ended.store(false, Ordering::SeqCst);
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

/// Triggers auto-send (finalize → polish → paste) for the currently active
/// locked dictation session after post-speech silence is confirmed.
pub fn trigger_auto_send(app: &AppHandle) {
    clear_semantic_turn_ended();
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
}
