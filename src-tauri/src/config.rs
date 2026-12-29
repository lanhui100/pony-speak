//! Explicit runtime configuration for `pony_speak_app_lib`.
//!
//! Keeps environment variable reading, CLI parsing, global logging setup,
//! single-instance locking, and OS signal handling strictly opt-in so an
//! embedding host application can supply its own configuration and lifecycle
//! orchestration without process-wide side effects.

use crate::cli::CliArgs;
use tokio_util::sync::CancellationToken;

/// Configuration injected into [`crate::run_with_config`].
#[derive(Debug, Clone)]
pub struct PonySpeakConfig {
    /// Runtime flags (parsed from CLI in standalone mode or defaulted when embedded).
    pub cli_args: CliArgs,
    /// Optional `RUST_LOG`-style console filter specification passed by the host.
    pub console_log_spec: Option<String>,
    /// Whether Pony Speak should register its own global `tauri-plugin-log` logger.
    /// Set to `false` when embedding into a host that already initialized logging.
    pub enable_global_logging: bool,
    /// Whether Pony Speak should claim the process single-instance lock.
    pub enable_single_instance: bool,
    /// Whether Pony Speak should register Unix `SIGUSR1`/`SIGUSR2` signal handlers.
    pub enable_signal_handlers: bool,
    /// Whether Pony Speak should register/apply OS autostart settings.
    pub enable_autostart: bool,
    /// External cancellation token for host-orchestrated graceful shutdown.
    pub shutdown: CancellationToken,
}

impl PonySpeakConfig {
    /// Configuration for running Pony Speak as a standalone desktop/CLI application.
    pub fn from_standalone(cli_args: CliArgs, console_log_spec: Option<String>) -> Self {
        Self {
            cli_args,
            console_log_spec,
            enable_global_logging: true,
            enable_single_instance: true,
            enable_signal_handlers: true,
            enable_autostart: true,
            shutdown: CancellationToken::new(),
        }
    }

    /// Side-effect-free defaults for embedding Pony Speak inside a host application.
    pub fn embedded() -> Self {
        Self {
            cli_args: CliArgs::default(),
            console_log_spec: None,
            enable_global_logging: false,
            enable_single_instance: false,
            enable_signal_handlers: false,
            enable_autostart: false,
            shutdown: CancellationToken::new(),
        }
    }

    /// Attach an external shutdown token controlled by the host application.
    pub fn with_shutdown(mut self, shutdown: CancellationToken) -> Self {
        self.shutdown = shutdown;
        self
    }

    /// Supply a console log filter directive (e.g. `"info,pony_speak_app_lib=debug"`).
    pub fn with_console_log_spec(mut self, spec: impl Into<String>) -> Self {
        self.console_log_spec = Some(spec.into());
        self
    }
}

impl Default for PonySpeakConfig {
    fn default() -> Self {
        Self::embedded()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_config_disables_all_process_global_hooks() {
        let cfg = PonySpeakConfig::embedded();
        assert!(!cfg.enable_global_logging);
        assert!(!cfg.enable_single_instance);
        assert!(!cfg.enable_signal_handlers);
        assert!(!cfg.enable_autostart);
        assert!(cfg.console_log_spec.is_none());
        assert!(!cfg.shutdown.is_cancelled());
    }

    #[test]
    fn standalone_config_enables_host_shell_hooks() {
        let cfg = PonySpeakConfig::from_standalone(CliArgs::default(), Some("debug".into()));
        assert!(cfg.enable_global_logging);
        assert!(cfg.enable_single_instance);
        assert!(cfg.enable_signal_handlers);
        assert!(cfg.enable_autostart);
        assert_eq!(cfg.console_log_spec.as_deref(), Some("debug"));
    }
}
