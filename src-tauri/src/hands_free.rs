use crate::managers::audio::AudioRecordingManager;
use crate::overlay;
use crate::settings::{self, OverlayStyle, ShortcutActivation};
use crate::TranscriptionCoordinator;
use log::{debug, info, warn};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager};

/// Tracks whether Hands-Free mode is currently actively listening / transcribing.
/// When `hands_free_mode` is enabled in settings and this flag is `false`, the
/// app is in the circular `Deactivated` state with the microphone completely released.
static HANDS_FREE_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Set when the user pauses an active session via Hands-Free (`hands_free_toggle`
/// or capsule stop button) so in-flight `Stage::Processing` cancellation branches
/// record `outcome = "paused_by_user"` instead of `"cancelled"`.
static PAUSED_BY_USER: AtomicBool = AtomicBool::new(false);

/// Returns true if a Hands-Free dictation session is currently active.
pub fn is_active() -> bool {
    HANDS_FREE_ACTIVE.load(Ordering::SeqCst)
}

/// Clears the active flag (e.g. when a session completes naturally or is cancelled).
pub fn clear_active() {
    HANDS_FREE_ACTIVE.store(false, Ordering::SeqCst);
}

/// Clears the paused-by-user flag when a brand-new recording starts.
pub fn clear_paused_by_user() {
    PAUSED_BY_USER.store(false, Ordering::SeqCst);
}

/// Consumes the paused-by-user flag and returns the appropriate OTLP trace outcome.
pub fn take_cancel_outcome() -> &'static str {
    if PAUSED_BY_USER.swap(false, Ordering::SeqCst) {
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
        let was_active = HANDS_FREE_ACTIVE.swap(false, Ordering::SeqCst);
        if was_active {
            PAUSED_BY_USER.store(true, Ordering::SeqCst);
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
    HANDS_FREE_ACTIVE.store(false, Ordering::SeqCst);
    PAUSED_BY_USER.store(true, Ordering::SeqCst);

    crate::utils::cancel_current_operation_with_outcome(app, "paused_by_user");

    // Guarantee complete microphone release (zero capture/inference) even if
    // `always_on_microphone` or `lazy_stream_close` is enabled.
    if let Some(audio_manager) = app.try_state::<Arc<AudioRecordingManager>>() {
        audio_manager.stop_microphone_stream();
    }

    if settings::get_settings(app).hands_free_mode {
        overlay::show_deactivated_overlay(app);
        let _ = app.emit_to("recording_overlay", "hands-free-state", "deactivated");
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

    clear_paused_by_user();
    HANDS_FREE_ACTIVE.store(true, Ordering::SeqCst);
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

        PAUSED_BY_USER.store(true, Ordering::SeqCst);
        assert_eq!(take_cancel_outcome(), "paused_by_user");
        assert_eq!(take_cancel_outcome(), "cancelled");
    }
}
