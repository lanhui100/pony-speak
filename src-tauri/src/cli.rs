#[cfg(feature = "standalone")]
use clap::Parser;
use std::path::PathBuf;

#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "standalone", derive(Parser))]
#[cfg_attr(
    feature = "standalone",
    command(name = "pony-speak", about = "Pony Speak - Speech to Text")
)]
pub struct CliArgs {
    /// Start with the main window hidden
    #[cfg_attr(feature = "standalone", arg(long))]
    pub start_hidden: bool,

    /// Disable the system tray icon
    #[cfg_attr(feature = "standalone", arg(long))]
    pub no_tray: bool,

    /// Toggle transcription on/off (sent to the running instance, or starts
    /// recording once Pony Speak has launched)
    #[cfg_attr(feature = "standalone", arg(long))]
    pub toggle_transcription: bool,

    /// Toggle transcription with post-processing on/off (sent to the running
    /// instance, or starts recording once Pony Speak has launched)
    #[cfg_attr(feature = "standalone", arg(long))]
    pub toggle_post_process: bool,

    /// Cancel the current operation (sent to the running instance; does
    /// nothing if Pony Speak isn't running yet)
    #[cfg_attr(feature = "standalone", arg(long))]
    pub cancel: bool,

    /// Enable debug mode with verbose logging
    #[cfg_attr(feature = "standalone", arg(long))]
    pub debug: bool,

    /// Transcribe this WAV (16 kHz mono) headlessly and exit. Runs the same
    /// batch transcription path as the app — no mic, no silence removal, no
    /// download (the model must already be installed). Long audio is still
    /// chunked at pauses, as in the app.
    #[cfg_attr(feature = "standalone", arg(short = 'f', long, value_name = "WAV"))]
    pub transcribe_file: Option<PathBuf>,

    /// Model id to load for --transcribe-file (default: the selected model).
    #[cfg_attr(feature = "standalone", arg(long))]
    pub model: Option<String>,

    /// Hard-select the compute device for --transcribe-file by its registry
    /// index (see --list-devices). Omit to use the persisted accelerator
    /// setting. transcribe-cpp (whisper-family) models only.
    #[cfg_attr(feature = "standalone", arg(long, value_name = "N"))]
    pub device_index: Option<usize>,

    /// List the transcribe-cpp compute devices (with indices) and exit.
    #[cfg_attr(feature = "standalone", arg(long))]
    pub list_devices: bool,

    /// List the available models (with ids) and exit. Pass an id to --model.
    /// Honors --json for machine-readable output.
    #[cfg_attr(feature = "standalone", arg(long))]
    pub list_models: bool,

    /// Repeat the transcription N times (best_ms reports the fastest run).
    #[cfg_attr(feature = "standalone", arg(long, value_name = "N"))]
    pub repeat: Option<usize>,

    /// Emit --transcribe-file results as JSON.
    #[cfg_attr(feature = "standalone", arg(long))]
    pub json: bool,
}
