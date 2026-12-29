//! Adaptive near-field energy gate with dual-threshold hysteresis and
//! per-device baseline tracking.
//!
//! Designed to sit right beside the VAD decision inside `SmoothedVad` so that:
//! - The underlying neural VAD (`SileroVad` / `EarshotVad`) still sees every
//!   frame (keeping recurrent state continuous),
//! - Distant/far-field voices that fall below the speaker's near-field open
//!   threshold never trigger speech onset or streaming ASR,
//! - Once near-field speech opens, a lower hold threshold plus hangover tail
//!   preserves soft consonants and trailing syllables without clipping.

use serde::{Deserialize, Serialize};
use specta::Type;

use crate::audio_toolkit::constants;

/// Default personal near-field RMS baseline (~ -25 dBFS) used before a device
/// has learned its own baseline from confirmed utterances.
pub const DEFAULT_NEAR_FIELD_BASELINE_RMS: f32 = 0.055;
/// Lower sanity bound for a learned near-field baseline (~ -36.5 dBFS).
pub const MIN_NEAR_FIELD_BASELINE_RMS: f32 = 0.015;
/// Upper sanity bound for a learned near-field baseline (~ -7 dBFS).
pub const MAX_NEAR_FIELD_BASELINE_RMS: f32 = 0.45;
/// Initial stationary background noise floor estimate (~ -54 dBFS).
const INITIAL_NOISE_FLOOR_RMS: f32 = 0.002;
/// Maximum noise floor estimate relative to the speaker's baseline so sudden
/// ambient noise cannot permanently lock out the user.
const MAX_NOISE_FLOOR_RATIO: f32 = 0.6;
/// Safety cap on the open threshold relative to the speaker's baseline.
const MAX_OPEN_THRESHOLD_RATIO: f32 = 0.62;
/// Maximum duration (ms) the gate may stay open on hold-only energy without
/// re-crossing `open_threshold`, preventing distant TV/office chatter from
/// latching the gate open indefinitely after the user finishes speaking.
pub const MAX_HOLD_WITHOUT_REOPEN_MS: u64 = 1_500;
/// Hangover duration (ms) that keeps the near-field gate open across brief
/// intra-word energy dips once speech has started.
pub const NEAR_FIELD_HANGOVER_MS: u64 = 320;
/// Minimum number of active speech frames before computing a P75 RMS summary
/// (~320 ms at 32 ms/frame).
pub const MIN_STATS_ACTIVE_FRAMES: usize = 10;
/// Cap per-recording RMS samples (~64 s at 32 ms/frame) so long recordings
/// never accumulate unbounded statistics vectors.
pub const MAX_RMS_STAT_FRAMES: usize = 2_000;
/// Conservative upper cap when bootstrapping a device's near-field baseline
/// from an enrolled voiceprint profile (prevents catch-22 lockout if the user
/// switches from a hot close-talk mic to a quieter laptop/Bluetooth mic).
pub const MAX_VOICEPRINT_BOOTSTRAP_RMS: f32 = 0.10;
/// Conservative EMA smoothing factor for updating a device's near-field
/// baseline from confirmed utterances.
const BASELINE_EMA_ALPHA: f32 = 0.15;
/// Reject downward baseline outliers below this fraction of the existing
/// baseline so an occasional quiet/far-field leak cannot drag the baseline down.
const BASELINE_DOWNWARD_OUTLIER_RATIO: f32 = 0.45;
/// Noise-floor EMA attack time constant (ms) when ambient energy rises.
const NOISE_FLOOR_TAU_UP_MS: f64 = 1_600.0;
/// Noise-floor EMA release time constant (ms) when ambient energy drops.
const NOISE_FLOOR_TAU_DOWN_MS: f64 = 210.0;

/// Sensitivity preset for the near-field energy gate.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default, Type)]
#[serde(rename_all = "snake_case")]
pub enum NearFieldSensitivity {
    /// Wide tolerance (-15 dB open / -22 dB hold): best for quiet speakers or
    /// microphones placed farther away.
    Relaxed,
    /// Default everyday setting (-11 dB open / -18 dB hold): blocks typical
    /// distant TV / office chatter while preserving natural speech.
    #[default]
    Balanced,
    /// Aggressive far-field rejection (-8 dB open / -15 dB hold): best for
    /// noisy shared offices when speaking close to the mic.
    Strict,
}

impl NearFieldSensitivity {
    /// Returns `(open_ratio, hold_ratio, snr_margin, min_open_rms, min_hold_rms)`.
    ///
    /// Ratios are linear amplitude multipliers relative to `baseline_rms`:
    /// - `-8 dB`  ≈ `0.3981`
    /// - `-11 dB` ≈ `0.2818`
    /// - `-15 dB` ≈ `0.1778`
    /// - `-18 dB` ≈ `0.1259`
    /// - `-22 dB` ≈ `0.0794`
    pub const fn params(self) -> (f32, f32, f32, f32, f32) {
        match self {
            Self::Relaxed => (0.1778, 0.0794, 2.0, 0.006, 0.003),
            Self::Balanced => (0.2818, 0.1259, 2.5, 0.010, 0.005),
            Self::Strict => (0.3981, 0.1778, 3.2, 0.015, 0.007),
        }
    }
}

/// Configuration for one recording session's near-field gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NearFieldGateConfig {
    pub sensitivity: NearFieldSensitivity,
    pub baseline_rms: f32,
    pub frame_samples: usize,
}

impl NearFieldGateConfig {
    pub fn new(sensitivity: NearFieldSensitivity, baseline_rms: f32, frame_samples: usize) -> Self {
        Self {
            sensitivity,
            baseline_rms: sanitize_baseline(baseline_rms),
            frame_samples: frame_samples.max(1),
        }
    }
}

/// Sanitize and clamp a near-field baseline RMS into safe physical bounds.
pub fn sanitize_baseline(rms: f32) -> f32 {
    if !rms.is_finite() || rms <= 0.0 {
        DEFAULT_NEAR_FIELD_BASELINE_RMS
    } else {
        rms.clamp(MIN_NEAR_FIELD_BASELINE_RMS, MAX_NEAR_FIELD_BASELINE_RMS)
    }
}

/// Compute finite-safe RMS energy for a PCM slice.
pub fn safe_frame_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&raw| {
            let s = if raw.is_finite() { raw as f64 } else { 0.0 };
            s * s
        })
        .sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

/// High-pass cutoff frequency (Hz) for energy/RMS measurement to reject DC
/// offset and sub-50 Hz HVAC/desk rumble (and attenuate 50/60 Hz mains hum by
/// ~7–10 dB) without altering the PCM stream forwarded to ASR.
pub const HIGH_PASS_CUTOFF_HZ: f64 = 85.0;

/// Second-order Butterworth high-pass biquad filter (Direct Form II Transposed)
/// used strictly for speech-band energy estimation.
///
/// Primes its delay state to exact DC equilibrium on the first finite sample
/// after construction or `reset()` so a microphone DC offset cannot trigger a
/// frame-0 startup transient.
#[derive(Debug, Clone)]
pub struct HighPassFilter2ndOrder {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
    initialized: bool,
}

impl HighPassFilter2ndOrder {
    /// Construct a 2nd-order Butterworth high-pass filter at `cutoff_hz` for `sample_rate_hz`.
    pub fn new(cutoff_hz: f64, sample_rate_hz: f64) -> Self {
        let fs = if sample_rate_hz.is_finite() && sample_rate_hz > 100.0 {
            sample_rate_hz
        } else {
            constants::WHISPER_SAMPLE_RATE as f64
        };
        let fc = if cutoff_hz.is_finite() {
            cutoff_hz.clamp(1.0, fs * 0.45)
        } else {
            HIGH_PASS_CUTOFF_HZ
        };

        let w0 = 2.0 * std::f64::consts::PI * fc / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let q = std::f64::consts::FRAC_1_SQRT_2; // Butterworth maximally flat Q
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;

        Self {
            b0: ((1.0 + cos_w0) * 0.5) / a0,
            b1: -(1.0 + cos_w0) / a0,
            b2: ((1.0 + cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
            initialized: false,
        }
    }

    /// Create the default 85 Hz @ 16 kHz speech-band high-pass filter.
    pub fn speech_default() -> Self {
        Self::new(HIGH_PASS_CUTOFF_HZ, constants::WHISPER_SAMPLE_RATE as f64)
    }

    /// Clear internal biquad delay state between recording sessions.
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
        self.initialized = false;
    }

    /// Filter a single finite-sanitized sample.
    #[inline]
    pub fn process_sample(&mut self, raw: f32) -> f64 {
        let x = if raw.is_finite() { raw as f64 } else { 0.0 };
        if !self.initialized {
            // Exact DC steady-state equilibrium for HPF where b0 + b1 + b2 == 0:
            // y = b0*x + z1 = 0, z1_next = b1*x + z2 = -b0*x, z2_next = b2*x.
            self.z1 = -self.b0 * x;
            self.z2 = self.b2 * x;
            self.initialized = true;
            return 0.0;
        }
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        if !y.is_finite() || !self.z1.is_finite() || !self.z2.is_finite() {
            self.z1 = 0.0;
            self.z2 = 0.0;
            self.initialized = false;
            return 0.0;
        }
        y
    }

    /// Compute the speech-band RMS energy of a frame without mutating `samples`.
    pub fn frame_rms(&mut self, samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut sum_sq = 0.0_f64;
        for &s in samples {
            let y = self.process_sample(s);
            sum_sq += y * y;
        }
        (sum_sq / samples.len() as f64).sqrt() as f32
    }
}

/// Summary of RMS energy observed during a completed recording session.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaptureRmsStats {
    /// 75th-percentile RMS of active speech frames, if enough frames were captured.
    pub speech_p75_rms: Option<f32>,
    /// Peak frame RMS observed across active speech frames.
    pub max_frame_rms: f32,
    /// Number of active speech frames observed.
    pub active_speech_frames: usize,
    /// Personal near-field baseline RMS active during this recording.
    pub baseline_rms: f32,
}

impl Default for CaptureRmsStats {
    fn default() -> Self {
        Self {
            speech_p75_rms: None,
            max_frame_rms: 0.0,
            active_speech_frames: 0,
            baseline_rms: DEFAULT_NEAR_FIELD_BASELINE_RMS,
        }
    }
}

impl CaptureRmsStats {
    /// Relative speech level in dB compared to the active near-field baseline.
    /// Negative values indicate speech quieter than the personal baseline.
    pub fn energy_ratio_db(&self) -> Option<f32> {
        let p75 = self.speech_p75_rms?;
        let base = sanitize_baseline(self.baseline_rms);
        if p75 <= 1e-7 || !p75.is_finite() {
            return None;
        }
        let db = (20.0 * (p75 as f64 / base as f64).log10()) as f32;
        db.is_finite().then_some(db)
    }

    /// Recompute RMS statistics directly from a filtered PCM buffer (e.g. after
    /// voiceprint segment filtering removes impostor/far-field windows).
    pub fn from_pcm(pcm: &[f32], frame_samples: usize, baseline_rms: f32) -> Self {
        let step = frame_samples.max(1);
        let mut hpf = HighPassFilter2ndOrder::speech_default();
        let mut frame_rms = Vec::new();
        let mut max_rms = 0.0f32;
        for chunk in pcm.chunks(step) {
            if chunk.is_empty() {
                continue;
            }
            let rms = hpf.frame_rms(chunk);
            if rms >= 0.008 {
                if rms > max_rms {
                    max_rms = rms;
                }
                if frame_rms.len() < MAX_RMS_STAT_FRAMES {
                    frame_rms.push(rms);
                }
            }
        }
        Self {
            speech_p75_rms: compute_p75_rms(&frame_rms),
            max_frame_rms: max_rms,
            active_speech_frames: frame_rms.len(),
            baseline_rms: sanitize_baseline(baseline_rms),
        }
    }
}

/// Compute the 75th percentile of active speech frame RMS values.
/// Returns `None` if fewer than `MIN_STATS_ACTIVE_FRAMES` valid frames exist.
pub fn compute_p75_rms(frame_rms_values: &[f32]) -> Option<f32> {
    let mut valid: Vec<f32> = frame_rms_values
        .iter()
        .copied()
        .filter(|&v| v.is_finite() && v > 0.0)
        .collect();
    if valid.len() < MIN_STATS_ACTIVE_FRAMES {
        return None;
    }
    valid.sort_by(|a, b| a.total_cmp(b));
    let idx = ((valid.len() - 1) * 3) / 4;
    Some(valid[idx])
}

/// Conservatively update a device's learned near-field baseline RMS with a new
/// confirmed utterance's `observed_p75_rms`.
///
/// Returns `None` if the observation is invalid or rejected as a quiet outlier.
pub fn update_baseline_ema(current: Option<f32>, observed_p75_rms: f32) -> Option<f32> {
    if !observed_p75_rms.is_finite()
        || observed_p75_rms < MIN_NEAR_FIELD_BASELINE_RMS
        || observed_p75_rms > MAX_NEAR_FIELD_BASELINE_RMS
    {
        return None;
    }

    match current.filter(|v| v.is_finite() && *v > 0.0) {
        None => Some(observed_p75_rms),
        Some(prev) => {
            let prev_clamped = sanitize_baseline(prev);
            if observed_p75_rms < prev_clamped * BASELINE_DOWNWARD_OUTLIER_RATIO {
                return None;
            }
            let next =
                prev_clamped * (1.0 - BASELINE_EMA_ALPHA) + observed_p75_rms * BASELINE_EMA_ALPHA;
            Some(next.clamp(MIN_NEAR_FIELD_BASELINE_RMS, MAX_NEAR_FIELD_BASELINE_RMS))
        }
    }
}

/// Stateful per-recording near-field hysteresis gate.
#[derive(Debug, Clone)]
pub struct NearFieldGate {
    config: NearFieldGateConfig,
    is_open: bool,
    hangover_remaining: usize,
    hangover_frames: usize,
    frames_since_open_crossing: usize,
    max_hold_without_reopen_frames: usize,
    noise_floor_alpha_up: f32,
    noise_floor_alpha_down: f32,
    noise_floor_rms: f32,
    hpf: HighPassFilter2ndOrder,
}

impl NearFieldGate {
    pub fn new(config: NearFieldGateConfig) -> Self {
        let sanitized = NearFieldGateConfig::new(
            config.sensitivity,
            config.baseline_rms,
            config.frame_samples,
        );
        let sr = constants::WHISPER_SAMPLE_RATE as u64;
        let denominator = sanitized.frame_samples as u64 * 1000;
        let hangover_frames = (NEAR_FIELD_HANGOVER_MS * sr).div_ceil(denominator).max(1) as usize;
        let max_hold_without_reopen_frames = (MAX_HOLD_WITHOUT_REOPEN_MS * sr)
            .div_ceil(denominator)
            .max(1) as usize;
        let dt_ms =
            (sanitized.frame_samples as f64 / constants::WHISPER_SAMPLE_RATE as f64) * 1000.0;
        let noise_floor_alpha_up = (1.0 - (-dt_ms / NOISE_FLOOR_TAU_UP_MS).exp()) as f32;
        let noise_floor_alpha_down = (1.0 - (-dt_ms / NOISE_FLOOR_TAU_DOWN_MS).exp()) as f32;

        Self {
            config: sanitized,
            is_open: false,
            hangover_remaining: 0,
            hangover_frames,
            frames_since_open_crossing: 0,
            max_hold_without_reopen_frames,
            noise_floor_alpha_up,
            noise_floor_alpha_down,
            noise_floor_rms: INITIAL_NOISE_FLOOR_RMS,
            hpf: HighPassFilter2ndOrder::speech_default(),
        }
    }

    pub fn reset(&mut self) {
        self.is_open = false;
        self.hangover_remaining = 0;
        self.frames_since_open_crossing = 0;
        self.noise_floor_rms = INITIAL_NOISE_FLOOR_RMS;
        self.hpf.reset();
    }

    pub fn is_open(&self) -> bool {
        self.is_open
    }

    pub fn noise_floor_rms(&self) -> f32 {
        self.noise_floor_rms
    }

    /// Current RMS threshold required to open the gate from idle/closed state.
    pub fn open_threshold(&self) -> f32 {
        let (open_ratio, _, snr_margin, min_open_rms, _) = self.config.sensitivity.params();
        let by_baseline = (self.config.baseline_rms * open_ratio).max(min_open_rms);
        let by_noise = self.noise_floor_rms * snr_margin;
        let ceiling = self.config.baseline_rms * MAX_OPEN_THRESHOLD_RATIO;
        by_baseline.max(by_noise).min(ceiling)
    }

    /// Lower RMS threshold used to keep the gate open while speech is active.
    pub fn hold_threshold(&self) -> f32 {
        let (_, hold_ratio, _, _, min_hold_rms) = self.config.sensitivity.params();
        let by_baseline = (self.config.baseline_rms * hold_ratio).max(min_hold_rms);
        by_baseline.min(self.open_threshold() * 0.75)
    }

    /// Evaluate one VAD-sized audio frame together with the underlying VAD's
    /// boolean speech decision.
    ///
    /// Returns `true` only when the frame is both voiced (`vad_is_voice`) and
    /// passes the near-field hysteresis gate.
    pub fn observe(&mut self, frame: &[f32], vad_is_voice: bool) -> bool {
        let rms = self.hpf.frame_rms(frame);

        if !vad_is_voice {
            self.update_noise_floor(rms);
            if self.is_open {
                if self.hangover_remaining > 0 {
                    self.hangover_remaining -= 1;
                } else {
                    self.is_open = false;
                }
            }
            return false;
        }

        let open_th = self.open_threshold();
        let hold_th = self.hold_threshold();

        if self.is_open {
            if rms >= open_th {
                self.frames_since_open_crossing = 0;
                self.hangover_remaining = self.hangover_frames;
                true
            } else if rms >= hold_th
                && self.frames_since_open_crossing < self.max_hold_without_reopen_frames
            {
                self.frames_since_open_crossing += 1;
                self.hangover_remaining = self.hangover_frames;
                true
            } else if self.hangover_remaining > 0 {
                self.hangover_remaining -= 1;
                true
            } else {
                self.is_open = false;
                self.frames_since_open_crossing = 0;
                false
            }
        } else if rms >= open_th {
            self.is_open = true;
            self.frames_since_open_crossing = 0;
            self.hangover_remaining = self.hangover_frames;
            true
        } else {
            false
        }
    }

    fn update_noise_floor(&mut self, rms: f32) {
        if !rms.is_finite() || rms < 0.0 {
            return;
        }
        let alpha = if rms > self.noise_floor_rms {
            self.noise_floor_alpha_up
        } else {
            self.noise_floor_alpha_down
        };
        let max_floor = self.config.baseline_rms * MAX_NOISE_FLOOR_RATIO;
        self.noise_floor_rms =
            (self.noise_floor_rms * (1.0 - alpha) + rms * alpha).clamp(0.0005, max_floor);
    }
}

/// Reason an utterance was rejected by the post-ASR far-field joint gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PostAsrRejectionReason {
    /// Active speech energy is severely below the speaker's near-field baseline.
    SevereFarFieldEnergy,
    /// Borderline voiceprint match combined with far-field energy attenuation.
    FarFieldWithBorderlineVoiceprint,
    /// Low ASR token confidence combined with far-field energy attenuation.
    FarFieldWithLowConfidence,
    /// Short far-field fragment likely leaked from background TV or office speech.
    FarFieldShortFragment,
}

/// Inputs for post-ASR joint far-field rejection.
#[derive(Debug, Clone, Copy)]
pub struct PostAsrNearFieldInput<'a> {
    pub enabled: bool,
    pub sensitivity: NearFieldSensitivity,
    pub rms_stats: CaptureRmsStats,
    pub text: &'a str,
    pub audio_duration_ms: i64,
    pub mean_token_confidence: Option<f32>,
    pub voiceprint_borderline: bool,
    pub is_hands_free: bool,
}

impl NearFieldSensitivity {
    /// Post-ASR thresholds: `(hard_reject_db, soft_reject_db, low_conf_threshold)`.
    pub const fn post_asr_params(self) -> (f32, f32, f32) {
        match self {
            Self::Relaxed => (-20.0, -16.0, 0.45),
            Self::Balanced => (-16.0, -12.0, 0.55),
            Self::Strict => (-13.0, -9.0, 0.65),
        }
    }
}

/// Evaluate whether a completed transcription should be rejected as far-field
/// background speech using energy ratio relative to baseline, ASR token
/// confidence (when available), voiceprint borderline status, and fragment size.
pub fn evaluate_post_asr_near_field(
    input: PostAsrNearFieldInput<'_>,
) -> Option<PostAsrRejectionReason> {
    if !input.enabled {
        return None;
    }
    let ratio_db = input.rms_stats.energy_ratio_db()?;
    let (hard_reject_db, soft_reject_db, low_conf_th) = input.sensitivity.post_asr_params();

    // 1. Severe far-field energy deficit across a sustained clip
    if input.rms_stats.active_speech_frames >= MIN_STATS_ACTIVE_FRAMES && ratio_db <= hard_reject_db
    {
        return Some(PostAsrRejectionReason::SevereFarFieldEnergy);
    }

    if ratio_db > soft_reject_db {
        return None;
    }

    // 2. Synergy with voiceprint: borderline speaker match + quiet far-field energy
    if input.voiceprint_borderline {
        return Some(PostAsrRejectionReason::FarFieldWithBorderlineVoiceprint);
    }

    // 3. Synergy with ASR confidence: low token confidence + quiet far-field energy
    if let Some(conf) = input.mean_token_confidence {
        if conf.is_finite() && conf < low_conf_th {
            return Some(PostAsrRejectionReason::FarFieldWithLowConfidence);
        }
    }

    // 4. Short garbled fragment in hands-free mode at far-field energy,
    //    skipped when ASR token confidence is clearly high (>= 0.80).
    let non_ws_chars = input.text.chars().filter(|c| !c.is_whitespace()).count();
    let high_confidence = input
        .mean_token_confidence
        .is_some_and(|c| c.is_finite() && c >= 0.80);
    if input.is_hands_free
        && !high_confidence
        && input.audio_duration_ms <= 2_500
        && non_ws_chars <= 6
    {
        return Some(PostAsrRejectionReason::FarFieldShortFragment);
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generate a speech-band (300 Hz) sine frame with target RMS `rms` so it
    /// passes the 85 Hz Butterworth high-pass filter cleanly.
    fn speech_frame(rms: f32, len: usize) -> Vec<f32> {
        let amp = rms * std::f32::consts::SQRT_2;
        (0..len)
            .map(|i| {
                let t = i as f32 / constants::WHISPER_SAMPLE_RATE as f32;
                amp * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
            })
            .collect()
    }

    fn tone_frame(freq_hz: f32, rms: f32, len: usize, sample_offset: usize) -> Vec<f32> {
        let amp = rms * std::f32::consts::SQRT_2;
        (0..len)
            .map(|i| {
                let t = (sample_offset + i) as f32 / constants::WHISPER_SAMPLE_RATE as f32;
                amp * (2.0 * std::f32::consts::PI * freq_hz * t).sin()
            })
            .collect()
    }

    #[test]
    fn blocks_distant_speech_below_open_threshold() {
        let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Balanced, 0.08, 512);
        let mut gate = NearFieldGate::new(cfg);

        // Open threshold for Balanced @ 0.08 baseline is ~0.0225.
        // Distant speech at RMS 0.009 should be blocked even when VAD says voice.
        let distant = speech_frame(0.009, 512);
        for _ in 0..20 {
            assert!(!gate.observe(&distant, true));
        }
        assert!(!gate.is_open());
    }

    #[test]
    fn opens_on_near_field_and_holds_softer_tail() {
        let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Balanced, 0.08, 512);
        let mut gate = NearFieldGate::new(cfg);

        let loud = speech_frame(0.06, 512);
        assert!(gate.observe(&loud, true));
        assert!(gate.is_open());

        // Softer trailing syllable (0.014) is below open (~0.0225) but above hold (~0.010).
        let soft_tail = speech_frame(0.014, 512);
        for _ in 0..15 {
            assert!(gate.observe(&soft_tail, true));
        }
        assert!(gate.is_open());

        // Once energy drops below hold and hangover expires, gate closes.
        let tiny = speech_frame(0.003, 512);
        let mut closed = false;
        for _ in 0..30 {
            if !gate.observe(&tiny, true) {
                closed = true;
                break;
            }
        }
        assert!(closed);
        assert!(!gate.is_open());
    }

    #[test]
    fn noise_floor_adapts_on_non_speech_and_respects_ceiling() {
        let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Balanced, 0.06, 512);
        let mut gate = NearFieldGate::new(cfg);

        let initial_open = gate.open_threshold();
        let ambient = speech_frame(0.012, 512);
        for _ in 0..150 {
            assert!(!gate.observe(&ambient, false));
        }
        assert!(gate.noise_floor_rms() > 0.008);
        assert!(gate.open_threshold() >= initial_open);
        assert!(gate.open_threshold() <= 0.06 * MAX_OPEN_THRESHOLD_RATIO + 1e-6);
    }

    #[test]
    fn baseline_ema_learns_and_rejects_quiet_outliers() {
        // First valid sample initializes directly.
        let b1 = update_baseline_ema(None, 0.07).unwrap();
        assert!((b1 - 0.07).abs() < 1e-6);

        // Normal near-field update nudges smoothly.
        let b2 = update_baseline_ema(Some(b1), 0.09).unwrap();
        assert!(b2 > 0.07 && b2 < 0.08);

        // Quiet far-field outlier (< 45% of 0.073) is ignored.
        assert!(update_baseline_ema(Some(b2), 0.02).is_none());

        // Sub-floor or NaN values are rejected.
        assert!(update_baseline_ema(Some(b2), 0.005).is_none());
        assert!(update_baseline_ema(Some(b2), f32::NAN).is_none());
    }

    #[test]
    fn p75_rms_and_energy_ratio_db_work() {
        assert!(compute_p75_rms(&[0.05; 5]).is_none());
        let values: Vec<f32> = (1..=20).map(|i| i as f32 * 0.01).collect();
        let p75 = compute_p75_rms(&values).unwrap();
        assert!((p75 - 0.15).abs() < 1e-5);

        let stats = CaptureRmsStats {
            speech_p75_rms: Some(0.02),
            max_frame_rms: 0.03,
            active_speech_frames: 20,
            baseline_rms: 0.08,
        };
        let db = stats.energy_ratio_db().unwrap();
        // 20 * log10(0.02 / 0.08) = -12.04 dB
        assert!((db - (-12.0412)).abs() < 0.05);
    }

    #[test]
    fn hold_only_distant_chatter_cannot_latch_gate_open_indefinitely() {
        let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Balanced, 0.08, 512);
        let mut gate = NearFieldGate::new(cfg);

        // Open with near-field speech
        assert!(gate.observe(&speech_frame(0.08, 512), true));
        assert!(gate.is_open());

        // Continuous distant chatter between hold_th (~0.010) and open_th (~0.0225)
        let distant = speech_frame(0.014, 512);
        let mut closed = false;
        for _ in 0..80 {
            if !gate.observe(&distant, true) {
                closed = true;
                break;
            }
        }
        assert!(
            closed,
            "gate should close after MAX_HOLD_WITHOUT_REOPEN_MS + hangover"
        );
        assert!(!gate.is_open());
    }

    #[test]
    fn post_asr_rejects_severe_far_field_energy() {
        // Baseline 0.08, observed p75 0.010 -> -18.06 dB (<= -16 dB Balanced hard threshold)
        let stats = CaptureRmsStats {
            speech_p75_rms: Some(0.010),
            max_frame_rms: 0.014,
            active_speech_frames: 25,
            baseline_rms: 0.08,
        };
        let reason = evaluate_post_asr_near_field(PostAsrNearFieldInput {
            enabled: true,
            sensitivity: NearFieldSensitivity::Balanced,
            rms_stats: stats,
            text: "这是一段远处电视里的正常长度句子",
            audio_duration_ms: 4_000,
            mean_token_confidence: Some(0.85),
            voiceprint_borderline: false,
            is_hands_free: false,
        });
        assert_eq!(reason, Some(PostAsrRejectionReason::SevereFarFieldEnergy));
    }

    #[test]
    fn post_asr_jointly_rejects_borderline_voiceprint_and_soft_far_field() {
        // Baseline 0.08, observed p75 0.020 -> -12.04 dB (<= -11 dB Balanced soft threshold)
        let stats = CaptureRmsStats {
            speech_p75_rms: Some(0.020),
            max_frame_rms: 0.028,
            active_speech_frames: 20,
            baseline_rms: 0.08,
        };
        let reason = evaluate_post_asr_near_field(PostAsrNearFieldInput {
            enabled: true,
            sensitivity: NearFieldSensitivity::Balanced,
            rms_stats: stats,
            text: "远处的模糊声音",
            audio_duration_ms: 3_000,
            mean_token_confidence: None,
            voiceprint_borderline: true,
            is_hands_free: false,
        });
        assert_eq!(
            reason,
            Some(PostAsrRejectionReason::FarFieldWithBorderlineVoiceprint)
        );
    }

    #[test]
    fn post_asr_jointly_rejects_low_confidence_and_soft_far_field() {
        let stats = CaptureRmsStats {
            speech_p75_rms: Some(0.020),
            max_frame_rms: 0.026,
            active_speech_frames: 18,
            baseline_rms: 0.08,
        };
        let reason = evaluate_post_asr_near_field(PostAsrNearFieldInput {
            enabled: true,
            sensitivity: NearFieldSensitivity::Balanced,
            rms_stats: stats,
            text: "胡言乱语的误识别结果",
            audio_duration_ms: 3_000,
            mean_token_confidence: Some(0.42),
            voiceprint_borderline: false,
            is_hands_free: false,
        });
        assert_eq!(
            reason,
            Some(PostAsrRejectionReason::FarFieldWithLowConfidence)
        );
    }

    #[test]
    fn post_asr_rejects_hands_free_short_far_field_fragment() {
        let stats = CaptureRmsStats {
            speech_p75_rms: Some(0.020),
            max_frame_rms: 0.025,
            active_speech_frames: 12,
            baseline_rms: 0.08,
        };
        let reason = evaluate_post_asr_near_field(PostAsrNearFieldInput {
            enabled: true,
            sensitivity: NearFieldSensitivity::Balanced,
            rms_stats: stats,
            text: "好的吧",
            audio_duration_ms: 1_800,
            mean_token_confidence: None,
            voiceprint_borderline: false,
            is_hands_free: true,
        });
        assert_eq!(reason, Some(PostAsrRejectionReason::FarFieldShortFragment));
    }

    #[test]
    fn post_asr_accepts_normal_near_field_speech_and_disabled_gate() {
        // Near-field: -3.5 dB relative to baseline
        let near_stats = CaptureRmsStats {
            speech_p75_rms: Some(0.053),
            max_frame_rms: 0.09,
            active_speech_frames: 20,
            baseline_rms: 0.08,
        };
        assert_eq!(
            evaluate_post_asr_near_field(PostAsrNearFieldInput {
                enabled: true,
                sensitivity: NearFieldSensitivity::Strict,
                rms_stats: near_stats,
                text: "好的",
                audio_duration_ms: 1_200,
                mean_token_confidence: Some(0.35),
                voiceprint_borderline: true,
                is_hands_free: true,
            }),
            None
        );

        // Disabled gate always returns None even for severe far-field
        let far_stats = CaptureRmsStats {
            speech_p75_rms: Some(0.005),
            max_frame_rms: 0.007,
            active_speech_frames: 30,
            baseline_rms: 0.08,
        };
        assert_eq!(
            evaluate_post_asr_near_field(PostAsrNearFieldInput {
                enabled: false,
                sensitivity: NearFieldSensitivity::Strict,
                rms_stats: far_stats,
                text: "远处声音",
                audio_duration_ms: 1_000,
                mean_token_confidence: Some(0.1),
                voiceprint_borderline: true,
                is_hands_free: true,
            }),
            None
        );
    }

    #[test]
    fn post_asr_preserves_short_ptt_and_high_confidence_hands_free_and_from_pcm() {
        // Soft PTT short phrase at -12 dB should NOT be rejected by FarFieldShortFragment
        let stats = CaptureRmsStats::from_pcm(&speech_frame(0.020, 512 * 16), 512, 0.08);
        assert!(stats.speech_p75_rms.is_some());
        assert_eq!(
            evaluate_post_asr_near_field(PostAsrNearFieldInput {
                enabled: true,
                sensitivity: NearFieldSensitivity::Strict,
                rms_stats: stats,
                text: "好的",
                audio_duration_ms: 512,
                mean_token_confidence: None,
                voiceprint_borderline: false,
                is_hands_free: false,
            }),
            None
        );

        // High-confidence hands-free short phrase at -12 dB should NOT be rejected
        assert_eq!(
            evaluate_post_asr_near_field(PostAsrNearFieldInput {
                enabled: true,
                sensitivity: NearFieldSensitivity::Balanced,
                rms_stats: stats,
                text: "好的",
                audio_duration_ms: 800,
                mean_token_confidence: Some(0.92),
                voiceprint_borderline: false,
                is_hands_free: true,
            }),
            None
        );
    }

    #[test]
    fn hpf_rejects_dc_offset_and_low_freq_rumble_while_passing_speech() {
        let mut hpf = HighPassFilter2ndOrder::speech_default();
        // Settle DC offset of 0.30 across several frames: output must decay to ~0.
        let dc = vec![0.30f32; 512];
        let mut dc_rms = 1.0f32;
        for _ in 0..8 {
            dc_rms = hpf.frame_rms(&dc);
        }
        assert!(
            dc_rms < 0.001,
            "85 Hz HPF should eliminate DC offset, got {dc_rms}"
        );

        // 30 Hz HVAC/desk rumble at RMS 0.10 should be heavily attenuated (> 18 dB).
        hpf.reset();
        let mut rumble_rms = 1.0f32;
        for i in 0..8 {
            let f = tone_frame(30.0, 0.10, 512, i * 512);
            rumble_rms = hpf.frame_rms(&f);
        }
        assert!(
            rumble_rms < 0.015,
            "85 Hz HPF should attenuate 30 Hz rumble, got {rumble_rms}"
        );

        // 300 Hz speech-band tone at RMS 0.08 should pass nearly unattenuated.
        hpf.reset();
        let mut speech_rms = 0.0f32;
        for i in 0..4 {
            let f = tone_frame(300.0, 0.08, 512, i * 512);
            speech_rms = hpf.frame_rms(&f);
        }
        assert!(
            (speech_rms - 0.08).abs() < 0.004,
            "85 Hz HPF should preserve 300 Hz speech, got {speech_rms}"
        );
    }

    #[test]
    fn hpf_recovers_safely_from_non_finite_samples() {
        let mut hpf = HighPassFilter2ndOrder::speech_default();
        let mut dirty = speech_frame(0.05, 512);
        dirty[10] = f32::NAN;
        dirty[20] = f32::INFINITY;
        dirty[30] = f32::NEG_INFINITY;
        let rms = hpf.frame_rms(&dirty);
        assert!(rms.is_finite() && rms > 0.0);

        // Subsequent clean frame still produces accurate finite RMS.
        let clean = speech_frame(0.06, 512);
        let clean_rms = hpf.frame_rms(&clean);
        assert!(clean_rms.is_finite() && (clean_rms - 0.06).abs() < 0.01);
    }

    #[test]
    fn frame_zero_dc_step_cannot_falsely_open_near_field_gate() {
        let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Relaxed, 0.055, 512);
        let mut gate = NearFieldGate::new(cfg);

        // Even a huge 0.30 DC offset starting on frame 0 with vad_is_voice=true
        // must produce zero startup spike and never open the gate.
        let dc = vec![0.30f32; 512];
        for _ in 0..10 {
            assert!(
                !gate.observe(&dc, true),
                "frame-0 DC step must not open near-field gate"
            );
        }
        assert!(!gate.is_open());
    }

    #[test]
    fn dc_and_sub_bass_rumble_cannot_open_near_field_gate() {
        let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Balanced, 0.06, 512);
        let mut gate = NearFieldGate::new(cfg);

        // Let the 30 Hz rumble settle past frame 0 startup transient.
        for i in 0..10 {
            let rumble = tone_frame(30.0, 0.08, 512, i * 512);
            let _ = gate.observe(&rumble, false);
        }
        // Even with VAD=true, 30 Hz rumble at 0.08 RMS must stay blocked.
        for i in 10..20 {
            let rumble = tone_frame(30.0, 0.08, 512, i * 512);
            assert!(
                !gate.observe(&rumble, true),
                "30 Hz rumble should not open near-field gate"
            );
        }
        assert!(!gate.is_open());
    }
}
