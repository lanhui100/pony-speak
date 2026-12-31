// Re-export all audio components
mod decode;
mod denoiser;
mod device;
pub mod near_field_gate;
mod sink;
pub mod spectral_suppressor;
mod utils;
mod visualizer;

pub use decode::decode_audio_file;
pub use denoiser::{
    ActiveDenoiserBackend, DenoiserBackend, DenoiserTelemetry, GtcrnDenoiser, RealtimeDenoiser,
    SpeechDenoiserPipeline, ENV_GTCRN_MODEL_PATH,
};
pub use device::{list_output_devices, output_device_name, OutputDeviceInfo};
pub use near_field_gate::{
    compute_p75_rms, evaluate_post_asr_near_field, rms_to_dbfs, safe_frame_rms, sanitize_baseline,
    update_baseline_ema, update_baseline_ema_snr_guarded, AcousticCue, AcousticNearFieldAnalyzer,
    AmbientRegime, CaptureRmsStats, HighPassFilter2ndOrder, NearFieldGate, NearFieldGateConfig,
    NearFieldGateTelemetry, NearFieldSensitivity, PostAsrNearFieldInput, PostAsrRejectionReason,
    DEFAULT_NEAR_FIELD_BASELINE_RMS, MAX_FAR_FIELD_PENALTY_DB, MAX_NEAR_FIELD_BONUS_DB,
    MAX_RMS_STAT_FRAMES,
};
pub use sink::{
    AudioFrameCallback, AutoSendHooks, CaptureSink, CaptureVad, CapturedAudio, LevelCallback,
    VadPolicy,
};
pub use spectral_suppressor::SpectralNearFieldSuppressor;
pub use utils::{read_wav_samples, save_wav_file, verify_wav_file};
pub use visualizer::AudioVisualiser;
