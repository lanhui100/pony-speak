use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use handy_recorder::{AudioChunk, Sink};

use crate::audio_toolkit::{
    audio::{
        compute_p75_rms, AudioVisualiser, CaptureRmsStats, HighPassFilter2ndOrder,
        NearFieldGateConfig, RealtimeDenoiser, SpectralNearFieldSuppressor,
        DEFAULT_NEAR_FIELD_BASELINE_RMS, MAX_RMS_STAT_FRAMES,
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
/// can run RNNoise denoising and VAD inline. Chunks are one VAD frame long.
pub struct CaptureSink {
    vad: CaptureVad,
    policy: VadPolicy,
    denoiser: Option<RealtimeDenoiser>,
    denoised_buf: Vec<f32>,
    vad_pending: Vec<f32>,
    vad_frame_buf: Vec<f32>,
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
    max_speech_rms: f32,
    near_field_baseline_rms: f32,
    rms_hpf: HighPassFilter2ndOrder,
    post_l4_rms_hpf: HighPassFilter2ndOrder,
    spectral_suppressor: Option<SpectralNearFieldSuppressor>,
    spectral_buf: Vec<f32>,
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
        mut vad: CaptureVad,
        policy: VadPolicy,
        noise_suppression: bool,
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
        Self {
            vad,
            policy,
            denoiser: noise_suppression.then(RealtimeDenoiser::new),
            denoised_buf: Vec::with_capacity(frame_samples),
            vad_pending: Vec::with_capacity(frame_samples * 2),
            vad_frame_buf: vec![0.0; frame_samples],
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
            max_speech_rms: 0.0,
            near_field_baseline_rms,
            rms_hpf: HighPassFilter2ndOrder::speech_default(),
            post_l4_rms_hpf: HighPassFilter2ndOrder::speech_default(),
            // L4 runs only when RNNoise is off: when RNNoise is on, its
            // denoiser path feeds `drain_complete_vad_frames` and owns noise
            // suppression, so running both would double-process the signal.
            spectral_suppressor: (!noise_suppression && policy != VadPolicy::Disabled)
                .then_some(near_field_config)
                .flatten()
                .map(|cfg| SpectralNearFieldSuppressor::new(cfg.sensitivity)),
            // Pre-size for SmoothedVad's 450 ms prefill plus the current onset
            // burst (17 frames for Silero 512, 31 frames for Earshot 256) so the
            // first speech rise never reallocates on the audio delivery thread.
            spectral_buf: if !noise_suppression
                && policy != VadPolicy::Disabled
                && near_field_config.is_some()
            {
                let prefill_frames = (450usize * constants::WHISPER_SAMPLE_RATE as usize)
                    .div_ceil(1000 * frame_samples.max(1))
                    + 2;
                Vec::with_capacity(frame_samples * prefill_frames)
            } else {
                Vec::new()
            },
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
        // Flush any <10ms denoiser tail and remaining VAD-aligned buffer.
        if let Some(denoiser) = self.denoiser.as_mut() {
            self.denoised_buf.clear();
            denoiser.flush(&mut self.denoised_buf);
            if !self.denoised_buf.is_empty() {
                if self.policy == VadPolicy::Disabled {
                    Self::emit(&mut self.samples, &self.on_audio, &self.denoised_buf);
                } else {
                    self.vad_pending.extend_from_slice(&self.denoised_buf);
                }
            }
            if self.policy != VadPolicy::Disabled && !self.vad_pending.is_empty() {
                self.drain_complete_vad_frames();
                if !self.vad_pending.is_empty() {
                    let frame_samples = self.vad.frame_samples();
                    let valid = self.vad_pending.len().min(frame_samples);
                    self.vad_frame_buf.fill(0.0);
                    self.vad_frame_buf[..valid].copy_from_slice(&self.vad_pending[..valid]);
                    self.vad_pending.clear();
                    match self
                        .vad
                        .detector
                        .push_frame(&self.vad_frame_buf)
                        .unwrap_or(VadFrame::Speech(&self.vad_frame_buf))
                    {
                        VadFrame::Speech(frame) => {
                            Self::emit(&mut self.samples, &self.on_audio, frame)
                        }
                        VadFrame::Noise => {}
                    }
                }
            }
        }

        if let Some(sup) = self.spectral_suppressor.as_mut() {
            self.spectral_buf.clear();
            sup.flush(&mut self.spectral_buf);
            if !self.spectral_buf.is_empty() {
                Self::emit(&mut self.samples, &self.on_audio, &self.spectral_buf);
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
        let rms_stats = CaptureRmsStats {
            speech_p75_rms: compute_p75_rms(&self.speech_frame_rms),
            max_frame_rms: self.max_speech_rms,
            active_speech_frames: self.speech_frame_rms.len(),
            baseline_rms: self.near_field_baseline_rms,
            rejected_voiced_frames: nf_telemetry.rejected_voiced_frames,
            mean_acoustic_penalty_db: nf_telemetry.mean_acoustic_penalty_db,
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

    fn drain_complete_vad_frames(&mut self) {
        let frame_samples = self.vad.frame_samples();
        while self.vad_pending.len() >= frame_samples {
            self.vad_frame_buf
                .copy_from_slice(&self.vad_pending[..frame_samples]);
            self.vad_pending.drain(..frame_samples);
            let rms = self.rms_hpf.frame_rms(&self.vad_frame_buf);
            let (vad_is_speech, onset_credit) = match self
                .vad
                .detector
                .push_frame(&self.vad_frame_buf)
                .unwrap_or(VadFrame::Speech(&self.vad_frame_buf))
            {
                VadFrame::Speech(frame) => {
                    Self::emit(&mut self.samples, &self.on_audio, frame);
                    (true, std::mem::take(&mut self.pending_onset_speech_samples))
                }
                VadFrame::Noise => {
                    if self.vad.detector.is_in_onset() {
                        if rms >= AUTO_SEND_SPEECH_RMS_FLOOR {
                            self.pending_onset_speech_samples = self
                                .pending_onset_speech_samples
                                .saturating_add(frame_samples);
                        }
                    } else {
                        self.pending_onset_speech_samples = 0;
                    }
                    (false, 0)
                }
            };
            let is_active = vad_is_speech && rms >= AUTO_SEND_SPEECH_RMS_FLOOR;
            if is_active {
                self.record_speech_rms(rms);
            }
            self.update_auto_send(is_active, frame_samples, onset_credit);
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

        if let Some(denoiser) = self.denoiser.as_mut() {
            self.denoised_buf.clear();
            denoiser.process(real, &mut self.denoised_buf);
            if self.denoised_buf.is_empty() {
                return;
            }
            if let Some(levels) = self.visualizer.feed(&self.denoised_buf) {
                (self.on_levels)(levels);
            }
            if self.policy == VadPolicy::Disabled {
                let rms = self.rms_hpf.frame_rms(&self.denoised_buf);
                let len = self.denoised_buf.len();
                if rms >= AUTO_SEND_NO_VAD_RMS_FLOOR {
                    self.record_speech_rms(rms);
                }
                Self::emit(&mut self.samples, &self.on_audio, &self.denoised_buf);
                self.update_auto_send(rms >= AUTO_SEND_NO_VAD_RMS_FLOOR, len, 0);
                return;
            }
            self.vad_pending.extend_from_slice(&self.denoised_buf);
            self.drain_complete_vad_frames();
            return;
        }

        if let Some(levels) = self.visualizer.feed(real) {
            (self.on_levels)(levels);
        }

        if self.policy == VadPolicy::Disabled {
            let rms = self.rms_hpf.frame_rms(real);
            if rms >= AUTO_SEND_NO_VAD_RMS_FLOOR {
                self.record_speech_rms(rms);
            }
            Self::emit(&mut self.samples, &self.on_audio, real);
            self.update_auto_send(rms >= AUTO_SEND_NO_VAD_RMS_FLOOR, real.len(), 0);
            return;
        }

        // The detector needs whole frames, so the final chunk goes in with its
        // zero padding; at most one frame of silence reaches the recording.
        let rms = self.rms_hpf.frame_rms(real);
        let mut emitted_speech_rms = rms;
        let (vad_is_speech, onset_credit) = match self
            .vad
            .detector
            .push_frame(chunk.samples)
            .unwrap_or(VadFrame::Speech(chunk.samples))
        {
            VadFrame::Speech(frame) => {
                self.was_in_speech = true;
                if let Some(sup) = self.spectral_suppressor.as_mut() {
                    self.spectral_buf.clear();
                    sup.process_speech(frame, &mut self.spectral_buf);
                    if !self.spectral_buf.is_empty() {
                        Self::emit(&mut self.samples, &self.on_audio, &self.spectral_buf);
                        // Measure speech RMS on the post-L4 emitted signal using a
                        // continuous HPF so CaptureRmsStats, learned baseline_rms,
                        // and downstream CaptureRmsStats::from_pcm share one scale.
                        let tail_start = self.spectral_buf.len().saturating_sub(real.len());
                        emitted_speech_rms = self
                            .post_l4_rms_hpf
                            .frame_rms(&self.spectral_buf[tail_start..]);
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
                if let Some(sup) = self.spectral_suppressor.as_mut() {
                    // On Speech -> Noise transition, flush the utterance OLA tail so
                    // the next utterance starts with clean overlap-add & SNR state.
                    if self.was_in_speech {
                        self.spectral_buf.clear();
                        sup.flush(&mut self.spectral_buf);
                        if !self.spectral_buf.is_empty() {
                            Self::emit(&mut self.samples, &self.on_audio, &self.spectral_buf);
                        }
                        self.post_l4_rms_hpf.reset();
                    }
                    // Never feed withheld near-field speech onset frames into noise PSD.
                    if !in_onset {
                        sup.observe_noise(real);
                    }
                }
                self.was_in_speech = false;
                (false, 0)
            }
        };
        if vad_is_speech && emitted_speech_rms >= AUTO_SEND_SPEECH_RMS_FLOOR {
            self.record_speech_rms(emitted_speech_rms);
        }
        let is_active = vad_is_speech && rms >= AUTO_SEND_SPEECH_RMS_FLOOR;
        self.update_auto_send(is_active, real.len(), onset_credit);
    }
}

#[cfg(test)]
mod tests;
