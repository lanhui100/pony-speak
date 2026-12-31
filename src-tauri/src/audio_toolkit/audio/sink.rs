use std::path::Path;
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use handy_recorder::{AudioChunk, Sink};

use crate::audio_toolkit::{
    audio::{
        compute_p75_rms, AudioVisualiser, CaptureRmsStats, DenoiserBackend, HighPassFilter2ndOrder,
        NearFieldGateConfig, SpeechDenoiserPipeline, DEFAULT_NEAR_FIELD_BASELINE_RMS,
        MAX_RMS_STAT_FRAMES,
    },
    constants,
    vad::{VadFrame, VoiceActivityDetector},
};

/// Minimum accumulated active-speech samples (~160 ms at 16 kHz, 5 Silero
/// frames) before post-speech silence is allowed to trigger auto-send.
/// Blocks brief 1-3 frame clicks/taps while allowing brisk 2-syllable replies
/// (e.g. "同意", "好的").
const MIN_AUTO_SEND_SPEECH_SAMPLES: usize = (constants::WHISPER_SAMPLE_RATE as usize * 4) / 25;
/// Default silence confirmation window after `smart-turn-v3.2` confirms a semantic turn ended.
const DEFAULT_AUTO_SEND_SEMANTIC_SILENCE: Duration = Duration::from_millis(1200);
/// Default fallback silence confirmation window when no semantic turn signal is available.
const DEFAULT_AUTO_SEND_FALLBACK_SILENCE: Duration = Duration::from_millis(3000);
/// Minimum RMS energy for a VAD-accepted frame to count as active speech rather
/// than post-speech VAD hangover silence.
const AUTO_SEND_SPEECH_RMS_FLOOR: f32 = 0.008;
/// Higher RMS threshold when VAD is completely disabled.
const AUTO_SEND_NO_VAD_RMS_FLOOR: f32 = 0.012;

/// How 16 kHz mono frames should be filtered for one recording session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VadPolicy {
    /// Bypass VAD and forward every frame.
    Disabled,
    /// Current offline-tuned VAD profile.
    Offline,
    /// VAD profile with a longer post-speech tail for streaming-capable models.
    Streaming,
}

/// A single VAD engine plus the two hangover-tail lengths its smoothing wrapper
/// should use. The offline and streaming policies are never active
/// concurrently, so one detector is reconfigured per recording rather than
/// kept as two resident engines.
pub struct CaptureVad {
    detector: Box<dyn VoiceActivityDetector>,
    offline_hangover_frames: usize,
    streaming_hangover_frames: usize,
}

impl CaptureVad {
    pub fn new(
        detector: Box<dyn VoiceActivityDetector>,
        offline_hangover_frames: usize,
        streaming_hangover_frames: usize,
    ) -> Self {
        assert!(
            detector.frame_samples() > 0,
            "VAD frame size must be non-zero"
        );
        Self {
            detector,
            offline_hangover_frames,
            streaming_hangover_frames,
        }
    }

    /// Samples per detector frame; the recorder delivers chunks of this size.
    pub fn frame_samples(&self) -> usize {
        self.detector.frame_samples()
    }

    /// Post-speech hangover tail (in detector frames) for the given policy.
    /// `Disabled` never reaches the detector, so it maps to the offline value.
    fn hangover_for(&self, policy: VadPolicy) -> usize {
        match policy {
            VadPolicy::Streaming => self.streaming_hangover_frames,
            VadPolicy::Offline | VadPolicy::Disabled => self.offline_hangover_frames,
        }
    }
}

/// Receives spectrum levels for the recording overlay.
pub type LevelCallback = Arc<dyn Fn(Vec<f32>) + Send + Sync + 'static>;
/// Receives each 16 kHz mono frame that passes the recording's VAD policy, in
/// order. Used to feed live streaming transcription as audio arrives.
pub type AudioFrameCallback = Arc<dyn Fn(&[f32]) + Send + Sync + 'static>;

/// Callbacks and timing thresholds that enable post-speech silence auto-send inside `CaptureSink`.
pub struct AutoSendHooks {
    /// Invoked once when post-speech silence crosses the active endpoint threshold.
    pub on_auto_send: Arc<dyn Fn() + Send + Sync + 'static>,
    /// Returns true if `smart-turn-v3.2` has confirmed semantic turn completion.
    pub is_semantic_turn_ended: Arc<dyn Fn() -> bool + Send + Sync + 'static>,
    /// Returns the monotonic generation of non-empty streaming preview updates
    /// for the current utterance (`0` when no preview text has been emitted yet).
    /// Ensures short/soft replies visible in preview still auto-send after
    /// post-speech silence while refreshing the silence window as text grows.
    pub preview_text_generation: Arc<dyn Fn() -> u64 + Send + Sync + 'static>,
    /// Invoked when fresh active speech resumes so a stale semantic-turn flag is cleared.
    pub on_speech_resumed: Arc<dyn Fn() + Send + Sync + 'static>,
    /// Silence confirmation window after `smart-turn-v3.2` confirms semantic completion.
    pub semantic_silence: Duration,
    /// Fallback silence confirmation window when no semantic turn signal is available.
    pub fallback_silence: Duration,
}

/// Pure, deterministic post-speech silence tracker for automatic finalize & send.
pub(crate) struct AutoSendTracker {
    speech_samples: usize,
    last_speech_at: Option<Instant>,
    last_preview_generation: u64,
    fired: bool,
    semantic_silence: Duration,
    fallback_silence: Duration,
}

impl AutoSendTracker {
    pub(crate) fn new() -> Self {
        Self::with_windows(
            DEFAULT_AUTO_SEND_SEMANTIC_SILENCE,
            DEFAULT_AUTO_SEND_FALLBACK_SILENCE,
        )
    }

    pub(crate) fn with_windows(semantic_silence: Duration, fallback_silence: Duration) -> Self {
        Self {
            speech_samples: 0,
            last_speech_at: None,
            last_preview_generation: 0,
            fired: false,
            semantic_silence,
            fallback_silence,
        }
    }

    /// Observe one frame and return `(should_fire_auto_send, speech_active)`.
    pub(crate) fn observe(
        &mut self,
        is_active_speech: bool,
        frame_samples: usize,
        extra_speech_samples: usize,
        now: Instant,
        semantic_turn_ended: bool,
        preview_generation: u64,
    ) -> (bool, bool) {
        if self.fired {
            return (false, false);
        }
        if extra_speech_samples > 0 {
            self.speech_samples = self.speech_samples.saturating_add(extra_speech_samples);
            if self.last_speech_at.is_none() {
                self.last_speech_at = Some(now);
            }
        }
        if is_active_speech {
            self.speech_samples = self.speech_samples.saturating_add(frame_samples);
            self.last_speech_at = Some(now);
            if preview_generation > 0 {
                self.last_preview_generation = preview_generation;
            }
            return (false, true);
        }

        if preview_generation > 0 && preview_generation != self.last_preview_generation {
            self.last_preview_generation = preview_generation;
            self.last_speech_at = Some(now);
        }
        if self.speech_samples < MIN_AUTO_SEND_SPEECH_SAMPLES && preview_generation == 0 {
            return (false, false);
        }
        let Some(last_speech) = self.last_speech_at else {
            return (false, false);
        };
        let threshold = if semantic_turn_ended {
            self.semantic_silence
        } else {
            self.fallback_silence
        };
        if now.saturating_duration_since(last_speech) >= threshold {
            self.fired = true;
            return (true, false);
        }
        (false, false)
    }
}

/// What a finished recording hands back.
pub struct CapturedAudio {
    /// 16 kHz mono samples that passed the VAD policy.
    pub samples: Vec<f32>,
    /// Every sample received (pre-VAD) was exactly zero, e.g. a muted mic.
    /// False when no audio arrived at all.
    pub input_silent: bool,
    /// Active speech RMS summary for near-field baseline adaptation and post-ASR gating.
    pub rms_stats: CaptureRmsStats,
    /// The detector the recording borrowed, for the next one.
    pub vad: CaptureVad,
}

/// One recording's consumer of 16 kHz mono audio from the recorder crate. Runs on
/// the recorder's delivery thread, never the real-time audio thread, so it
/// can run speech denoising and VAD inline. Chunks are one VAD frame long.
pub struct CaptureSink {
    vad: CaptureVad,
    policy: VadPolicy,
    denoiser: SpeechDenoiserPipeline,
    denoised_buf: Vec<f32>,
    auto_send_hooks: Option<AutoSendHooks>,
    auto_send_tracker: AutoSendTracker,
    /// Voiced samples above `AUTO_SEND_SPEECH_RMS_FLOOR` withheld during
    /// `SmoothedVad` onset accumulation, credited once speech is confirmed.
    pending_onset_speech_samples: usize,
    visualizer: AudioVisualiser,
    on_levels: LevelCallback,
    on_audio: AudioFrameCallback,
    /// Signalled on the first chunk: the device is delivering audio. Silence
    /// counts; readiness is not speech.
    ready: Option<mpsc::Sender<()>>,
    samples: Vec<f32>,
    heard_sound: bool,
    speech_frame_rms: Vec<f32>,
    raw_speech_frame_rms: Vec<f32>,
    max_speech_rms: f32,
    near_field_baseline_rms: f32,
    near_field_auto_regime: bool,
    rms_hpf: HighPassFilter2ndOrder,
    post_l4_rms_hpf: HighPassFilter2ndOrder,
    was_in_speech: bool,
}

/// Spectrum window at 16 kHz: 32 ms, near the overlay's ~30 Hz refresh.
const VISUALIZER_WINDOW: usize = 512;
const VISUALIZER_BUCKETS: usize = 16;

impl CaptureSink {
    /// A sink for one recording. Resets the detector and applies the policy's
    /// hangover tail, so no state carries over from the previous recording.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vad: CaptureVad,
        policy: VadPolicy,
        noise_suppression: bool,
        near_field_config: Option<NearFieldGateConfig>,
        auto_send_hooks: Option<AutoSendHooks>,
        on_levels: LevelCallback,
        on_audio: AudioFrameCallback,
        ready: mpsc::Sender<()>,
    ) -> Self {
        let backend = if noise_suppression {
            DenoiserBackend::Auto
        } else if near_field_config.is_some() && policy != VadPolicy::Disabled {
            DenoiserBackend::SpectralL4
        } else {
            DenoiserBackend::None
        };
        Self::with_denoiser_backend(
            vad,
            policy,
            backend,
            None,
            near_field_config,
            auto_send_hooks,
            on_levels,
            on_audio,
            ready,
        )
    }

    /// Construct a capture sink with an explicit [`DenoiserBackend`] and optional
    /// local GTCRN ONNX model path.
    #[allow(clippy::too_many_arguments)]
    pub fn with_denoiser_backend(
        mut vad: CaptureVad,
        policy: VadPolicy,
        denoiser_backend: DenoiserBackend,
        gtcrn_model_path: Option<&Path>,
        near_field_config: Option<NearFieldGateConfig>,
        auto_send_hooks: Option<AutoSendHooks>,
        on_levels: LevelCallback,
        on_audio: AudioFrameCallback,
        ready: mpsc::Sender<()>,
    ) -> Self {
        let near_field_baseline_rms = near_field_config
            .map(|cfg| crate::audio_toolkit::audio::sanitize_baseline(cfg.baseline_rms))
            .unwrap_or(DEFAULT_NEAR_FIELD_BASELINE_RMS);
        if policy != VadPolicy::Disabled {
            let hangover = vad.hangover_for(policy);
            vad.detector.set_hangover_frames(hangover);
            vad.detector.set_near_field_gate(near_field_config);
            vad.detector.reset();
        }
        let frame_samples = vad.frame_samples();
        let auto_send_tracker = match auto_send_hooks.as_ref() {
            Some(hooks) => {
                AutoSendTracker::with_windows(hooks.semantic_silence, hooks.fallback_silence)
            }
            None => AutoSendTracker::new(),
        };
        let prefill_frames = (450usize * constants::WHISPER_SAMPLE_RATE as usize)
            .div_ceil(1000 * frame_samples.max(1))
            + 2;
        let buf_capacity = frame_samples * prefill_frames;
        let near_field_auto_regime = near_field_config.is_some_and(|cfg| {
            cfg.sensitivity == crate::audio_toolkit::audio::NearFieldSensitivity::Auto
        });
        let denoiser = SpeechDenoiserPipeline::new(
            denoiser_backend,
            near_field_config,
            policy != VadPolicy::Disabled,
            gtcrn_model_path,
            buf_capacity,
        );
        let denoised_buf = if denoiser.is_active() {
            Vec::with_capacity(buf_capacity)
        } else {
            Vec::new()
        };
        Self {
            vad,
            policy,
            denoiser,
            denoised_buf,
            auto_send_hooks,
            auto_send_tracker,
            pending_onset_speech_samples: 0,
            visualizer: AudioVisualiser::new(
                constants::WHISPER_SAMPLE_RATE,
                VISUALIZER_WINDOW,
                VISUALIZER_BUCKETS,
                400.0,
                4000.0,
            ),
            on_levels,
            on_audio,
            ready: Some(ready),
            samples: Vec::new(),
            heard_sound: false,
            speech_frame_rms: Vec::new(),
            raw_speech_frame_rms: Vec::new(),
            max_speech_rms: 0.0,
            near_field_baseline_rms,
            near_field_auto_regime,
            rms_hpf: HighPassFilter2ndOrder::speech_default(),
            post_l4_rms_hpf: HighPassFilter2ndOrder::speech_default(),
            was_in_speech: false,
        }
    }

    /// The detector, from a sink that never recorded (its start failed).
    pub fn into_vad(self) -> CaptureVad {
        self.vad
    }

    /// Hands back the recording and the detector. Logs what VAD still held
    /// back when the recording stopped.
    pub fn finish(mut self) -> CapturedAudio {
        // Flush any buffered denoiser / L4 OLA tail from the speech path.
        if self.denoiser.is_active() {
            self.denoised_buf.clear();
            self.denoiser.flush(&mut self.denoised_buf);
            if !self.denoised_buf.is_empty() {
                Self::emit(&mut self.samples, &self.on_audio, &self.denoised_buf);
            }
        }

        // Diagnostic for audio still withheld when capture stopped; it is not
        // conclusive in either direction.
        if self.policy != VadPolicy::Disabled {
            if let Some(report) = self.vad.detector.tail_report() {
                log::debug!(
                    "VAD at stop: withheld tail {} frames (~{}ms, {} voiced), in_speech={}, onset_counter={}, hangover_counter={}",
                    report.withheld_frames,
                    report.withheld_frames * self.vad.frame_samples() * 1000
                        / constants::WHISPER_SAMPLE_RATE as usize,
                    report.withheld_voiced_frames,
                    report.in_speech,
                    report.onset_counter,
                    report.hangover_counter
                );
            }
        }
        let nf_telemetry = if self.policy != VadPolicy::Disabled {
            self.vad.detector.near_field_telemetry().unwrap_or_default()
        } else {
            crate::audio_toolkit::audio::NearFieldGateTelemetry::default()
        };
        let speech_p75_rms = compute_p75_rms(&self.speech_frame_rms);
        let raw_speech_p75_rms = compute_p75_rms(&self.raw_speech_frame_rms).or(speech_p75_rms);
        let rms_stats = CaptureRmsStats {
            speech_p75_rms,
            raw_speech_p75_rms,
            max_frame_rms: self.max_speech_rms,
            active_speech_frames: self.speech_frame_rms.len(),
            baseline_rms: self.near_field_baseline_rms,
            rejected_voiced_frames: nf_telemetry.rejected_voiced_frames,
            mean_acoustic_penalty_db: nf_telemetry.mean_acoustic_penalty_db,
            ambient_noise_floor_rms: nf_telemetry.ambient_noise_floor_rms,
            ambient_regime: nf_telemetry.ambient_regime,
            hold_capped_count: nf_telemetry.hold_capped_count,
            prefill_trimmed_samples: nf_telemetry.prefill_trimmed_samples,
            denoiser: self.denoiser.telemetry(),
        };
        CapturedAudio {
            samples: self.samples,
            // `ready` is spent on the first chunk, so `None` means audio came.
            input_silent: self.ready.is_none() && !self.heard_sound,
            rms_stats,
            vad: self.vad,
        }
    }

    fn update_auto_send(
        &mut self,
        is_active_speech: bool,
        frame_samples: usize,
        extra_speech_samples: usize,
    ) {
        let Some(hooks) = self.auto_send_hooks.as_ref() else {
            return;
        };
        let semantic_ended = (hooks.is_semantic_turn_ended)();
        let preview_generation = (hooks.preview_text_generation)();
        let (should_fire, speech_active) = self.auto_send_tracker.observe(
            is_active_speech,
            frame_samples,
            extra_speech_samples,
            Instant::now(),
            semantic_ended,
            preview_generation,
        );
        if speech_active {
            (hooks.on_speech_resumed)();
        } else if should_fire {
            (hooks.on_auto_send)();
        }
    }

    fn record_raw_speech_rms(&mut self, rms: f32) {
        if rms.is_finite() && rms > 0.0 && self.raw_speech_frame_rms.len() < MAX_RMS_STAT_FRAMES {
            self.raw_speech_frame_rms.push(rms);
        }
    }

    fn record_speech_rms(&mut self, rms: f32) {
        if rms.is_finite() && rms > 0.0 {
            if rms > self.max_speech_rms {
                self.max_speech_rms = rms;
            }
            if self.speech_frame_rms.len() < MAX_RMS_STAT_FRAMES {
                self.speech_frame_rms.push(rms);
            }
        }
    }

    fn emit(samples: &mut Vec<f32>, on_audio: &AudioFrameCallback, frame: &[f32]) {
        samples.extend_from_slice(frame);
        on_audio(frame);
    }
}

impl Sink for CaptureSink {
    fn process_chunk(&mut self, chunk: AudioChunk<'_>) {
        if let Some(ready) = self.ready.take() {
            let _ = ready.send(());
        }
        if !self.heard_sound && !chunk.is_digital_silence() {
            self.heard_sound = true;
        }

        // Mono by construction: the recorder mixes down or picks one channel.
        let real = &chunk.samples[..chunk.valid_frames];

        if self.policy == VadPolicy::Disabled {
            let raw_rms = self.rms_hpf.frame_rms(real);
            if self.denoiser.is_active() {
                self.denoised_buf.clear();
                self.denoiser.process_speech(real, &mut self.denoised_buf);
                if self.denoised_buf.is_empty() {
                    return;
                }
                if let Some(levels) = self.visualizer.feed(&self.denoised_buf) {
                    (self.on_levels)(levels);
                }
                let out_rms = self.post_l4_rms_hpf.frame_rms(&self.denoised_buf);
                let len = self.denoised_buf.len();
                if raw_rms >= AUTO_SEND_NO_VAD_RMS_FLOOR {
                    self.record_raw_speech_rms(raw_rms);
                }
                if out_rms >= AUTO_SEND_NO_VAD_RMS_FLOOR {
                    self.record_speech_rms(out_rms);
                }
                Self::emit(&mut self.samples, &self.on_audio, &self.denoised_buf);
                self.update_auto_send(out_rms >= AUTO_SEND_NO_VAD_RMS_FLOOR, len, 0);
                return;
            }
            if let Some(levels) = self.visualizer.feed(real) {
                (self.on_levels)(levels);
            }
            if raw_rms >= AUTO_SEND_NO_VAD_RMS_FLOOR {
                self.record_raw_speech_rms(raw_rms);
                self.record_speech_rms(raw_rms);
            }
            Self::emit(&mut self.samples, &self.on_audio, real);
            self.update_auto_send(raw_rms >= AUTO_SEND_NO_VAD_RMS_FLOOR, real.len(), 0);
            return;
        }

        if let Some(levels) = self.visualizer.feed(real) {
            (self.on_levels)(levels);
        }

        // Dual-Path Decoupling:
        // Control Path ALWAYS inspects raw PCM so NearFieldGate, ambient noise
        // floor tracking, and L2 acoustic cues are never distorted by denoising.
        // Speech Path runs primary denoiser + L4 spectral near-field cascade only
        // on accepted speech frames while keeping noise estimators warm on non-speech.
        let rms = self.rms_hpf.frame_rms(real);
        let mut emitted_speech_rms = rms;
        let (vad_is_speech, onset_credit) = match self
            .vad
            .detector
            .push_frame(chunk.samples)
            .unwrap_or(VadFrame::Speech(chunk.samples))
        {
            VadFrame::Speech(frame) => {
                let entering_speech = !self.was_in_speech;
                self.was_in_speech = true;
                if self.denoiser.is_active() {
                    if entering_speech {
                        self.denoiser.reset_noise_pending();
                    }
                    self.denoised_buf.clear();
                    self.denoiser.process_speech(frame, &mut self.denoised_buf);
                    if !self.denoised_buf.is_empty() {
                        Self::emit(&mut self.samples, &self.on_audio, &self.denoised_buf);
                        let tail_start = self.denoised_buf.len().saturating_sub(real.len());
                        emitted_speech_rms = self
                            .post_l4_rms_hpf
                            .frame_rms(&self.denoised_buf[tail_start..]);
                    }
                } else {
                    Self::emit(&mut self.samples, &self.on_audio, frame);
                }
                (true, std::mem::take(&mut self.pending_onset_speech_samples))
            }
            VadFrame::Noise => {
                let in_onset = self.vad.detector.is_in_onset();
                if in_onset {
                    if rms >= AUTO_SEND_SPEECH_RMS_FLOOR {
                        self.pending_onset_speech_samples =
                            self.pending_onset_speech_samples.saturating_add(real.len());
                    }
                } else {
                    self.pending_onset_speech_samples = 0;
                }
                if self.denoiser.is_active() {
                    if self.was_in_speech {
                        self.denoised_buf.clear();
                        self.denoiser.flush(&mut self.denoised_buf);
                        if !self.denoised_buf.is_empty() {
                            Self::emit(&mut self.samples, &self.on_audio, &self.denoised_buf);
                        }
                        self.post_l4_rms_hpf.reset();
                    }
                    // Never feed withheld near-field speech onset frames into noise estimators.
                    if !in_onset {
                        self.denoiser.observe_noise(real);
                    }
                }
                self.was_in_speech = false;
                (false, 0)
            }
        };
        // Sync L4 attenuation floor with the latest AmbientRegime right after
        // `push_frame` updates the noise floor (takes effect on the next speech frame).
        if self.near_field_auto_regime {
            if let Some(tel) = self.vad.detector.near_field_telemetry() {
                self.denoiser.set_gain_floor_for_regime(tel.ambient_regime);
            }
        }
        if vad_is_speech {
            if rms >= AUTO_SEND_SPEECH_RMS_FLOOR {
                self.record_raw_speech_rms(rms);
            }
            if emitted_speech_rms >= AUTO_SEND_SPEECH_RMS_FLOOR {
                self.record_speech_rms(emitted_speech_rms);
            }
        }
        let is_active = vad_is_speech && rms >= AUTO_SEND_SPEECH_RMS_FLOOR;
        self.update_auto_send(is_active, real.len(), onset_credit);
    }
}

#[cfg(test)]
mod tests;
