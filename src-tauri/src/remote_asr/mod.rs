//! Remote streaming ASR backends (currently Alibaba Cloud Model Studio
//! `qwen-audio-4-asr-streaming` over WebSocket).
//!
//! Kept behind a narrow boundary so vendor wire protocols never leak into
//! `TranscriptionManager`, settings UI, or future `ponyllm` gateway migration.

#[cfg(test)]
mod phase1_tests;
pub mod qwen_audio_4;
mod ws;

use std::time::Duration;

/// Default model slug for Alibaba Cloud Qwen-Audio-4 streaming ASR.
pub const DEFAULT_QWEN_AUDIO_4_MODEL: &str = "qwen-audio-4-asr-streaming";

/// Default DashScope region (`beijing`).
pub const DEFAULT_REMOTE_ASR_REGION: &str = "beijing";

/// Live text snapshot emitted by a remote streaming ASR session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteStreamSnapshot {
    pub committed: String,
    pub tentative: String,
}

/// Completed transcription result and latency telemetry from a remote ASR run.
#[derive(Clone, Debug)]
pub struct RemoteTranscriptionResult {
    pub text: String,
    pub language: Option<String>,
    pub reused_connection: bool,
    pub connect_ms: u64,
    pub first_partial_ms: Option<u64>,
    pub finalize_ms: u64,
    pub total_ms: u64,
    pub billed_duration_secs: Option<u64>,
}

/// Handle to an active remote streaming ASR session.
pub struct RemoteStreamHandle {
    inner: qwen_audio_4::QwenAudio4Session,
}

impl RemoteStreamHandle {
    pub fn start<F>(config: qwen_audio_4::QwenAudio4Config, on_snapshot: F) -> anyhow::Result<Self>
    where
        F: Fn(RemoteStreamSnapshot) + Send + Sync + 'static,
    {
        let inner = qwen_audio_4::QwenAudio4Session::start(config, on_snapshot)?;
        Ok(Self { inner })
    }

    pub fn feed(&self, pcm_f32: Vec<f32>) {
        self.inner.feed(pcm_f32);
    }

    pub fn finish(self, timeout: Duration) -> anyhow::Result<RemoteTranscriptionResult> {
        self.inner.finish(timeout)
    }

    pub fn cancel(self) {
        self.inner.cancel();
    }
}
