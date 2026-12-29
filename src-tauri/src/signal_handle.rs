use crate::TranscriptionCoordinator;
#[cfg(all(unix, feature = "standalone"))]
use log::debug;
use log::warn;
use tauri::{AppHandle, Manager};

#[cfg(all(target_os = "macos", feature = "standalone"))]
use signal_hook::consts::SIGUSR1;
#[cfg(all(unix, feature = "standalone"))]
use signal_hook::consts::SIGUSR2;
#[cfg(all(unix, feature = "standalone"))]
use signal_hook::iterator::Signals;
#[cfg(all(unix, feature = "standalone"))]
use std::thread;

/// Send a transcription input to the coordinator.
/// Used by signal handlers, CLI flags, and any other external trigger.
pub fn send_transcription_input(app: &AppHandle, binding_id: &str, source: &str) {
    if let Some(c) = app.try_state::<TranscriptionCoordinator>() {
        c.send_external_input(binding_id, source);
    } else {
        warn!("TranscriptionCoordinator not initialized");
    }
}

/// Listen for Unix signals that remotely toggle transcription.
///
/// SIGUSR2 toggles plain transcription on all Unix platforms. SIGUSR1
/// (transcription with post-processing) is only handled on macOS: on Linux,
/// WebKitGTK's JavaScriptCore garbage collector sends SIGUSR1 to its own
/// threads to suspend them, so handling it caused phantom recordings on every
/// GC cycle (#1660). Linux users should use `pony-speak --toggle-post-process`
/// instead.
#[cfg(all(unix, feature = "standalone"))]
pub fn setup_signal_handler(app_handle: AppHandle) {
    #[cfg(target_os = "macos")]
    let signals_res = Signals::new([SIGUSR1, SIGUSR2]);
    #[cfg(not(target_os = "macos"))]
    let signals_res = Signals::new([SIGUSR2]);

    let mut signals = match signals_res {
        Ok(s) => s,
        Err(err) => {
            warn!("Failed to register transcription signal handlers: {err}");
            return;
        }
    };

    #[cfg(target_os = "macos")]
    debug!("Signal handlers registered (SIGUSR1, SIGUSR2)");
    #[cfg(not(target_os = "macos"))]
    debug!("Signal handler registered (SIGUSR2; SIGUSR1 is left to WebKitGTK)");
    thread::spawn(move || {
        for sig in signals.forever() {
            let (binding_id, signal_name) = match sig {
                #[cfg(target_os = "macos")]
                SIGUSR1 => ("transcribe_with_post_process", "SIGUSR1"),
                SIGUSR2 => ("transcribe", "SIGUSR2"),
                _ => continue,
            };
            debug!("Received {signal_name}");
            send_transcription_input(&app_handle, binding_id, signal_name);
        }
    });
}
