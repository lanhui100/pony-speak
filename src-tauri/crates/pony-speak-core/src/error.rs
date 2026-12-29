//! Structured error types exposed by the Pony Speak library crate.
//!
//! Following integrable Rust crate boundaries, library entry points return
//! explicit `Result<T, PonySpeakError>` rather than panicking or exiting the
//! host process.

use thiserror::Error;

/// Top-level error returned by `pony_speak_app_lib` initialization and runtime
/// entry points.
#[derive(Debug, Error)]
pub enum PonySpeakError {
    #[error("failed to initialize model manager: {0}")]
    ModelManagerInit(String),

    #[error("failed to initialize transcription manager: {0}")]
    TranscriptionManagerInit(String),

    #[error("failed to initialize recording manager: {0}")]
    RecordingManagerInit(String),

    #[error("failed to initialize history manager: {0}")]
    HistoryManagerInit(String),

    #[error("failed to resolve application data directory: {0}")]
    AppDataDir(String),

    #[error("failed to initialize system tray: {0}")]
    TrayInit(String),

    #[error("failed to export TypeScript bindings: {0}")]
    SpectaExport(String),

    #[error("failed to build Tauri application: {0}")]
    TauriBuild(String),

    #[error("observability configuration error: {0}")]
    Observability(String),

    #[error("configuration error: {0}")]
    Config(String),
}
