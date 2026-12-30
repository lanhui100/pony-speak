//! Shared shortcut event handling logic
//!
//! This module contains the common logic for handling shortcut events,
//! used by both the Tauri and hotkey implementations.

use log::{debug, warn};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager};

use crate::actions::ACTION_MAP;
use crate::managers::audio::AudioRecordingManager;
use crate::settings::{get_settings, ShortcutActivation};
use crate::transcription_coordinator::is_transcribe_binding;
use crate::TranscriptionCoordinator;

/// Maximum interval between two `Escape` presses to count as a deliberate
/// double-Esc cancel gesture during dictation.
const DOUBLE_ESC_WINDOW: Duration = Duration::from_millis(400);

#[derive(Default)]
struct DoubleEscDetector {
    last_press: Option<Instant>,
    is_held: bool,
}

impl DoubleEscDetector {
    fn on_event(&mut self, is_pressed: bool, now: Instant) -> bool {
        if !is_pressed {
            self.is_held = false;
            return false;
        }

        // Ignore OS key auto-repeat while Escape is held down.
        if self.is_held {
            return false;
        }
        self.is_held = true;

        if let Some(prev) = self.last_press {
            if now.saturating_duration_since(prev) <= DOUBLE_ESC_WINDOW {
                self.last_press = None;
                return true;
            }
        }

        self.last_press = Some(now);
        false
    }

    fn reset(&mut self) {
        self.last_press = None;
        self.is_held = false;
    }
}

static DOUBLE_ESC_DETECTOR: Mutex<DoubleEscDetector> = Mutex::new(DoubleEscDetector {
    last_press: None,
    is_held: false,
});

/// Reset the double-Esc cancel detector (called when a dictation session starts or ends).
pub fn reset_cancel_double_tap() {
    let mut detector = DOUBLE_ESC_DETECTOR
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    detector.reset();
}

fn is_escape_shortcut(hotkey_string: &str) -> bool {
    hotkey_string.trim().eq_ignore_ascii_case("escape")
}

/// Handle a shortcut event from either implementation.
///
/// This function contains the shared logic for:
/// - Looking up the action in ACTION_MAP
/// - Handling the cancel binding (only fires when dictating; double-tap for Escape)
/// - Routing transcribe bindings to the coordinator, which applies the
///   configured activation mode (toggle / push-to-talk / hold-or-toggle)
///
/// # Arguments
/// * `app` - The Tauri app handle
/// * `binding_id` - The ID of the binding (e.g., "transcribe", "cancel")
/// * `hotkey_string` - The string representation of the hotkey
/// * `is_pressed` - Whether this is a key press (true) or release (false)
pub fn handle_shortcut_event(
    app: &AppHandle,
    binding_id: &str,
    hotkey_string: &str,
    is_pressed: bool,
) {
    let settings = get_settings(app);

    // Unified shortcut routing:
    // - Hands-Free ON: `transcribe` toggles Deactivated <-> Active on key press only.
    // - Hands-Free OFF: `push_to_talk` (or `transcribe`) runs direct Push-to-Talk.
    if binding_id == "transcribe" && settings.hands_free_mode {
        if is_pressed {
            if let Err(e) = crate::hands_free::toggle_active(app) {
                warn!("Failed to toggle hands-free active state: {e}");
            }
        }
        return;
    }

    if binding_id == "push_to_talk" || (binding_id == "transcribe" && !settings.hands_free_mode) {
        if let Some(coordinator) = app.try_state::<TranscriptionCoordinator>() {
            coordinator.send_input(
                "transcribe",
                hotkey_string,
                is_pressed,
                ShortcutActivation::PushToTalk,
                std::time::Duration::ZERO,
            );
        } else {
            warn!("TranscriptionCoordinator is not initialized");
        }
        return;
    }

    // Remaining transcribe bindings (e.g. transcribe_with_post_process) use the coordinator.
    if is_transcribe_binding(binding_id) {
        if let Some(coordinator) = app.try_state::<TranscriptionCoordinator>() {
            coordinator.send_input(
                binding_id,
                hotkey_string,
                is_pressed,
                settings.shortcut_activation,
                std::time::Duration::from_millis(settings.hold_threshold_ms),
            );
        } else {
            warn!("TranscriptionCoordinator is not initialized");
        }
        return;
    }

    let Some(action) = ACTION_MAP.get(binding_id) else {
        warn!(
            "No action defined in ACTION_MAP for shortcut ID '{}'. Shortcut: '{}', Pressed: {}",
            binding_id, hotkey_string, is_pressed
        );
        return;
    };

    // Cancel binding: active throughout the entire capsule dictation lifecycle
    // (recording, streaming, transcribing, and post-processing).
    // When bound to Escape, require a quick double-press so accidental single
    // Esc presses never discard in-progress dictation.
    if binding_id == "cancel" {
        let audio_manager = app.state::<Arc<AudioRecordingManager>>();
        let dictation_active = audio_manager.is_recording() || crate::overlay::is_session_showing();

        if is_escape_shortcut(hotkey_string) {
            if !dictation_active {
                reset_cancel_double_tap();
                return;
            }
            let triggered = {
                let mut detector = DOUBLE_ESC_DETECTOR
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                detector.on_event(is_pressed, Instant::now())
            };
            if triggered {
                debug!("Double-Esc detected during dictation; cancelling and discarding");
                action.start(app, binding_id, hotkey_string);
            }
        } else if dictation_active && is_pressed {
            action.start(app, binding_id, hotkey_string);
        }
        return;
    }

    // Commit-preview binding: immediately paste current live preview text on press
    // during an active dictation session without waiting for ASR finalize or LLM polish.
    if binding_id == "commit_preview" {
        let audio_manager = app.state::<Arc<AudioRecordingManager>>();
        let dictation_active = audio_manager.is_recording() || crate::overlay::is_session_showing();
        if dictation_active && is_pressed {
            action.start(app, binding_id, hotkey_string);
        }
        return;
    }

    // Hands-Free toggle: trigger only on key press so release never double-toggles
    if binding_id == "hands_free_toggle" {
        if is_pressed {
            action.start(app, binding_id, hotkey_string);
        }
        return;
    }

    // Remaining bindings (e.g. "test") use simple start/stop on press/release.
    if is_pressed {
        action.start(app, binding_id, hotkey_string);
    } else {
        action.stop(app, binding_id, hotkey_string);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_esc_press_does_not_trigger_cancel() {
        let mut detector = DoubleEscDetector::default();
        let t0 = Instant::now();
        assert!(!detector.on_event(true, t0));
        assert!(!detector.on_event(false, t0 + Duration::from_millis(50)));
    }

    #[test]
    fn double_esc_within_window_triggers_cancel_once() {
        let mut detector = DoubleEscDetector::default();
        let t0 = Instant::now();
        assert!(!detector.on_event(true, t0));
        assert!(!detector.on_event(false, t0 + Duration::from_millis(60)));
        assert!(detector.on_event(true, t0 + Duration::from_millis(200)));
        assert!(!detector.on_event(false, t0 + Duration::from_millis(240)));
        // A third press immediately after should start a new sequence, not fire again.
        assert!(!detector.on_event(true, t0 + Duration::from_millis(300)));
    }

    #[test]
    fn holding_esc_auto_repeat_does_not_trigger_cancel() {
        let mut detector = DoubleEscDetector::default();
        let t0 = Instant::now();
        assert!(!detector.on_event(true, t0));
        // Repeated press events without an intervening release must be ignored.
        assert!(!detector.on_event(true, t0 + Duration::from_millis(80)));
        assert!(!detector.on_event(true, t0 + Duration::from_millis(160)));
    }

    #[test]
    fn slow_two_presses_outside_window_do_not_trigger() {
        let mut detector = DoubleEscDetector::default();
        let t0 = Instant::now();
        assert!(!detector.on_event(true, t0));
        assert!(!detector.on_event(false, t0 + Duration::from_millis(50)));
        // Second press is outside 400ms window, so it becomes the new first press.
        let t1 = t0 + Duration::from_millis(500);
        assert!(!detector.on_event(true, t1));
        assert!(!detector.on_event(false, t1 + Duration::from_millis(50)));
        // A third press within 400ms of t1 should trigger.
        assert!(detector.on_event(true, t1 + Duration::from_millis(200)));
    }

    #[test]
    fn reset_clears_pending_press_and_held_state() {
        let mut detector = DoubleEscDetector::default();
        let t0 = Instant::now();
        assert!(!detector.on_event(true, t0));
        detector.reset();
        // After reset, the next press is treated as a fresh first press.
        assert!(!detector.on_event(true, t0 + Duration::from_millis(100)));
    }

    #[test]
    fn escape_shortcut_matching_is_case_insensitive() {
        assert!(is_escape_shortcut("escape"));
        assert!(is_escape_shortcut("Escape"));
        assert!(is_escape_shortcut(" ESCAPE "));
        assert!(!is_escape_shortcut("ctrl+escape"));
        assert!(!is_escape_shortcut("ctrl+shift+c"));
    }
}
