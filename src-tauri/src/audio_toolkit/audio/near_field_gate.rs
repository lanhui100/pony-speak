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

use std::sync::Arc;

use rustfft::{num_complex::Complex32, Fft, FftPlanner};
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

/// Automatically classified ambient noise regime based on raw HPF noise floor
/// and rejected far-field burst pressure.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default, Type)]
#[serde(rename_all = "snake_case")]
pub enum AmbientRegime {
    /// Quiet room (`noise_floor_rms < 0.0056`, ~ -45 dBFS).
    #[default]
    Quiet,
    /// Moderate background noise (`-45 dBFS .. -35 dBFS`).
    Moderate,
    /// Noisy environment (`>= -35 dBFS` or sustained far-field chatter).
    Noisy,
}

impl AmbientRegime {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Quiet => "quiet",
            Self::Moderate => "moderate",
            Self::Noisy => "noisy",
        }
    }
}

/// Convert linear RMS amplitude in `[0, 1]` to dBFS (clamped at -120 dBFS).
pub fn rms_to_dbfs(rms: f32) -> f32 {
    if !rms.is_finite() || rms <= 1e-6 {
        -120.0
    } else {
        (20.0 * (rms as f64).log10()) as f32
    }
}

/// Sensitivity preset for the near-field energy gate.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default, Type)]
#[serde(rename_all = "snake_case")]
pub enum NearFieldSensitivity {
    /// Automatic environment-adaptive mode (default): dynamically adjusts open/hold
    /// thresholds, hold timeout, prefill trimming, and L2 reverb penalty based on
    /// real-time raw ambient noise floor.
    #[default]
    Auto,
    /// Wide tolerance (-15 dB open / -22 dB hold): best for quiet speakers or
    /// microphones placed farther away.
    Relaxed,
    /// Everyday static setting (-11 dB open / -18 dB hold): blocks typical
    /// distant TV / office chatter while preserving natural speech.
    Balanced,
    /// Aggressive far-field rejection (-8 dB open / -15 dB hold): best for
    /// noisy shared offices when speaking close to the mic.
    Strict,
}

impl NearFieldSensitivity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Relaxed => "relaxed",
            Self::Balanced => "balanced",
            Self::Strict => "strict",
        }
    }

    /// Returns `(open_ratio, hold_ratio, snr_margin, min_open_rms, min_hold_rms)`.
    ///
    /// Ratios are linear amplitude multipliers relative to `baseline_rms`:
    /// - `-8 dB`  ≈ `0.3981`
    /// - `-11 dB` ≈ `0.2818`
    /// - `-12 dB` ≈ `0.2512`
    /// - `-15 dB` ≈ `0.1778`
    /// - `-18 dB` ≈ `0.1259`
    /// - `-22 dB` ≈ `0.0794`
    pub const fn params(self) -> (f32, f32, f32, f32, f32) {
        self.params_for_regime(AmbientRegime::Quiet)
    }

    /// Regime-aware parameters: static presets ignore `regime`, while `Auto`
    /// smoothly tightens gating as ambient noise rises.
    pub const fn params_for_regime(self, regime: AmbientRegime) -> (f32, f32, f32, f32, f32) {
        match self {
            Self::Auto => match regime {
                AmbientRegime::Quiet => (0.2512, 0.1122, 2.4, 0.008, 0.004),
                AmbientRegime::Moderate => (0.2818, 0.1259, 2.7, 0.011, 0.005),
                AmbientRegime::Noisy => (0.3981, 0.1778, 3.2, 0.016, 0.008),
            },
            Self::Relaxed => (0.1778, 0.0794, 2.0, 0.006, 0.003),
            Self::Balanced => (0.2818, 0.1259, 2.5, 0.010, 0.005),
            Self::Strict => (0.3981, 0.1778, 3.2, 0.015, 0.007),
        }
    }

    /// Maximum hold duration (ms) without re-crossing `open_threshold`.
    pub const fn max_hold_without_reopen_ms(self, regime: AmbientRegime) -> u64 {
        match self {
            Self::Auto => match regime {
                AmbientRegime::Quiet => MAX_HOLD_WITHOUT_REOPEN_MS,
                AmbientRegime::Moderate => 1_000,
                AmbientRegime::Noisy => 650,
            },
            Self::Relaxed | Self::Balanced => MAX_HOLD_WITHOUT_REOPEN_MS,
            Self::Strict => 800,
        }
    }

    /// Maximum L2 far-field acoustic penalty (dB) applied to `open_threshold`.
    pub const fn max_far_field_penalty_db(self, regime: AmbientRegime) -> f32 {
        match self {
            Self::Auto => match regime {
                AmbientRegime::Quiet => MAX_FAR_FIELD_PENALTY_DB,
                AmbientRegime::Moderate => 4.5,
                AmbientRegime::Noisy => 6.0,
            },
            Self::Relaxed | Self::Balanced | Self::Strict => MAX_FAR_FIELD_PENALTY_DB,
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

/// Minimum frame length required for FFT-based acoustic near/far-field analysis.
const MIN_ACOUSTIC_ANALYSIS_SAMPLES: usize = 64;
/// Speech core lower frequency bound (Hz) for spectral flatness analysis.
const ACOUSTIC_BAND_MIN_HZ: f32 = 150.0;
/// Speech core upper frequency bound (Hz) for spectral flatness analysis.
const ACOUSTIC_BAND_MAX_HZ: f32 = 3_500.0;
/// Maximum threshold relaxation (dB) for crisp, harmonic near-field speech.
pub const MAX_NEAR_FIELD_BONUS_DB: f32 = -1.5;
/// Maximum threshold penalty (dB) for diffuse/reverberant far-field speech.
pub const MAX_FAR_FIELD_PENALTY_DB: f32 = 3.0;

/// Instantaneous acoustic cues computed for one voiced frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticCue {
    /// Spectral flatness (Wiener entropy) in [0.0, 1.0] across 150-3500 Hz.
    /// Lower values indicate crisp harmonic near-field speech; higher values
    /// indicate diffuse/reverberant or noisy far-field audio.
    pub spectral_flatness: f32,
    /// Peak-to-RMS crest factor (linear ratio >= 1.0) on the filtered frame.
    pub crest_factor: f32,
    /// Bounded open-threshold adjustment in dB (`[MAX_NEAR_FIELD_BONUS_DB, MAX_FAR_FIELD_PENALTY_DB]`).
    pub penalty_db: f32,
}

impl Default for AcousticCue {
    fn default() -> Self {
        Self {
            spectral_flatness: 0.25,
            crest_factor: 2.5,
            penalty_db: 0.0,
        }
    }
}

/// Zero-allocation per-frame acoustic near/far-field analyzer.
///
/// Uses `rustfft` (already in the dependency tree) with a pre-allocated scratch
/// buffer to measure speech-band spectral flatness (150-3500 Hz), high-frequency
/// fricative ratio (2500-6500 Hz), and temporal crest factor on HPF-filtered
/// frames, turning diffuse reverberation cues into a bounded dB penalty on
/// `open_threshold` while protecting unvoiced near-field consonant onsets.
#[derive(Clone)]
pub struct AcousticNearFieldAnalyzer {
    fft: Arc<dyn Fft<f32>>,
    fft_len: usize,
    hann_window: Vec<f32>,
    fft_buf: Vec<Complex32>,
    fft_scratch: Vec<Complex32>,
    filtered_buf: Vec<f32>,
    bin_start: usize,
    bin_end: usize,
    hf_bin_start: usize,
    hf_bin_end: usize,
    smoothed_penalty_db: f32,
    has_observed: bool,
}

impl std::fmt::Debug for AcousticNearFieldAnalyzer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AcousticNearFieldAnalyzer")
            .field("fft_len", &self.fft_len)
            .field("bin_start", &self.bin_start)
            .field("bin_end", &self.bin_end)
            .field("hf_bin_start", &self.hf_bin_start)
            .field("hf_bin_end", &self.hf_bin_end)
            .field("smoothed_penalty_db", &self.smoothed_penalty_db)
            .finish()
    }
}

impl AcousticNearFieldAnalyzer {
    pub fn new(frame_samples: usize) -> Self {
        let fft_len = frame_samples
            .clamp(MIN_ACOUSTIC_ANALYSIS_SAMPLES, 1024)
            .next_power_of_two()
            .min(1024);
        let window_len = frame_samples.clamp(MIN_ACOUSTIC_ANALYSIS_SAMPLES, fft_len);
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(fft_len);
        let scratch_len = fft.get_inplace_scratch_len();

        // Precompute periodic Hann window for the expected frame length so
        // non-power-of-two frames (e.g. 480 samples) taper cleanly to zero
        // without step-discontinuity spectral leakage before zero-padding.
        let hann_window: Vec<f32> = (0..window_len)
            .map(|i| {
                0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / window_len as f32).cos())
            })
            .collect();

        let sr = constants::WHISPER_SAMPLE_RATE as f32;
        let half = fft_len / 2;
        let bin_start = ((ACOUSTIC_BAND_MIN_HZ * fft_len as f32) / sr)
            .floor()
            .max(1.0) as usize;
        let bin_end = (((ACOUSTIC_BAND_MAX_HZ * fft_len as f32) / sr).ceil() as usize)
            .clamp(bin_start + 1, half);
        let hf_bin_start = ((2_500.0 * fft_len as f32) / sr)
            .floor()
            .max(bin_start as f32) as usize;
        let hf_bin_end =
            (((6_500.0 * fft_len as f32) / sr).ceil() as usize).clamp(hf_bin_start + 1, half);

        Self {
            fft,
            fft_len,
            hann_window,
            fft_buf: vec![Complex32::new(0.0, 0.0); fft_len],
            fft_scratch: vec![Complex32::new(0.0, 0.0); scratch_len],
            filtered_buf: Vec::with_capacity(fft_len),
            bin_start,
            bin_end,
            hf_bin_start,
            hf_bin_end,
            smoothed_penalty_db: 0.0,
            has_observed: false,
        }
    }

    pub fn reset(&mut self) {
        self.smoothed_penalty_db = 0.0;
        self.has_observed = false;
    }

    /// Analyze a slice of already HPF-filtered speech-band samples and return
    /// its acoustic cue plus bounded threshold adjustment in dB.
    pub fn analyze_filtered(&mut self, filtered: &[f32]) -> AcousticCue {
        if filtered.len() < MIN_ACOUSTIC_ANALYSIS_SAMPLES {
            return AcousticCue::default();
        }

        let mut sum_sq = 0.0_f64;
        let mut peak = 0.0_f32;
        for &s in filtered {
            let v = if s.is_finite() { s } else { 0.0 };
            let abs_v = v.abs();
            if abs_v > peak {
                peak = abs_v;
            }
            sum_sq += (v as f64) * (v as f64);
        }
        let rms = (sum_sq / filtered.len() as f64).sqrt() as f32;
        if rms <= 1e-6 || !rms.is_finite() {
            return AcousticCue::default();
        }

        let copy_len = filtered.len().min(self.fft_len);
        self.load_windowed_fft_buf(&filtered[..copy_len]);
        self.compute_cue_from_fft(rms, peak)
    }

    /// Zero-allocation internal path used by `NearFieldGate::observe`, reading
    /// directly from `self.filtered_buf` using pre-computed `(rms, peak)`.
    fn analyze_buffered(&mut self, rms: f32, peak: f32) -> AcousticCue {
        if self.filtered_buf.len() < MIN_ACOUSTIC_ANALYSIS_SAMPLES
            || rms <= 1e-6
            || !rms.is_finite()
        {
            return AcousticCue::default();
        }

        let copy_len = self.filtered_buf.len().min(self.fft_len);
        let use_precomputed = copy_len == self.hann_window.len();
        for i in 0..copy_len {
            let v = self.filtered_buf[i];
            let w = if use_precomputed {
                self.hann_window[i]
            } else {
                0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / copy_len as f32).cos())
            };
            self.fft_buf[i] = Complex32::new(v * w, 0.0);
        }
        for i in copy_len..self.fft_len {
            self.fft_buf[i] = Complex32::new(0.0, 0.0);
        }
        self.compute_cue_from_fft(rms, peak)
    }

    fn load_windowed_fft_buf(&mut self, samples: &[f32]) {
        let copy_len = samples.len().min(self.fft_len);
        let use_precomputed = copy_len == self.hann_window.len();
        for i in 0..copy_len {
            let v = if samples[i].is_finite() {
                samples[i]
            } else {
                0.0
            };
            let w = if use_precomputed {
                self.hann_window[i]
            } else {
                0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / copy_len as f32).cos())
            };
            self.fft_buf[i] = Complex32::new(v * w, 0.0);
        }
        for i in copy_len..self.fft_len {
            self.fft_buf[i] = Complex32::new(0.0, 0.0);
        }
    }

    fn compute_cue_from_fft(&mut self, rms: f32, peak: f32) -> AcousticCue {
        let crest_factor = (peak / rms).clamp(1.0, 12.0);
        self.fft
            .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);

        // Spectral flatness (geometric mean / arithmetic mean of power spectrum) in 150-3500 Hz
        const EPS: f64 = 1e-12;
        let count = (self.bin_end - self.bin_start) as f64;
        let mut log_sum = 0.0_f64;
        let mut lin_sum = 0.0_f64;
        for bin in &self.fft_buf[self.bin_start..self.bin_end] {
            let power = (bin.re as f64) * (bin.re as f64) + (bin.im as f64) * (bin.im as f64) + EPS;
            log_sum += power.ln();
            lin_sum += power;
        }
        let geo_mean = (log_sum / count).exp();
        let arith_mean = lin_sum / count;
        let spectral_flatness = if arith_mean > EPS {
            (geo_mean / arith_mean).clamp(0.0, 1.0) as f32
        } else {
            0.5
        };

        // High-frequency energy ratio (2500-6500 Hz vs 150-6500 Hz) to distinguish
        // crisp near-field unvoiced fricatives/sibilants ("s", "sh", "f", "ch") from
        // low-pass-attenuated distant room reverberation.
        let mut hf_power = 0.0_f64;
        for bin in &self.fft_buf[self.hf_bin_start..self.hf_bin_end] {
            hf_power += (bin.re as f64) * (bin.re as f64) + (bin.im as f64) * (bin.im as f64);
        }
        let mut total_power = lin_sum;
        if self.hf_bin_end > self.bin_end {
            for bin in &self.fft_buf[self.bin_end..self.hf_bin_end] {
                total_power +=
                    (bin.re as f64) * (bin.re as f64) + (bin.im as f64) * (bin.im as f64);
            }
        }
        let hf_ratio = if total_power > EPS {
            (hf_power / total_power).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };

        // Map (spectral_flatness, crest_factor) -> raw penalty in [-1.5 dB, +3.0 dB].
        let mut sfm_penalty = if spectral_flatness < 0.15 {
            ((spectral_flatness / 0.15) - 1.0) * MAX_NEAR_FIELD_BONUS_DB.abs()
        } else if spectral_flatness > 0.35 {
            ((spectral_flatness - 0.35) / 0.40).clamp(0.0, 1.0) * 2.4
        } else {
            0.0
        };

        let mut crest_penalty = if spectral_flatness > 0.30 && crest_factor < 2.2 {
            ((2.2 - crest_factor) / 0.8).clamp(0.0, 1.0) * 0.6
        } else {
            0.0
        };

        // Protect unvoiced near-field fricative/sibilant onsets (> 2.5 kHz dominant)
        // from being over-penalized as diffuse far-field speech.
        if sfm_penalty > 0.0 && hf_ratio > 0.72 {
            let fricative_scale = ((0.85 - hf_ratio) / 0.13).clamp(0.0, 1.0);
            sfm_penalty *= fricative_scale;
            crest_penalty *= fricative_scale;
        }

        let raw_penalty_db =
            (sfm_penalty + crest_penalty).clamp(MAX_NEAR_FIELD_BONUS_DB, MAX_FAR_FIELD_PENALTY_DB);

        // Initialize immediately on the first voiced frame after silence, then use
        // asymmetric EMA smoothing: faster release toward near-field vowels (0.50)
        // and moderate attack toward far-field penalties (0.35).
        if !self.has_observed {
            self.smoothed_penalty_db = raw_penalty_db;
            self.has_observed = true;
        } else {
            let alpha = if raw_penalty_db < self.smoothed_penalty_db {
                0.50
            } else {
                0.35
            };
            self.smoothed_penalty_db = (self.smoothed_penalty_db * (1.0 - alpha)
                + raw_penalty_db * alpha)
                .clamp(MAX_NEAR_FIELD_BONUS_DB, MAX_FAR_FIELD_PENALTY_DB);
        }

        AcousticCue {
            spectral_flatness,
            crest_factor,
            penalty_db: self.smoothed_penalty_db,
        }
    }
}

/// Per-session near-field gate telemetry snapshot for observability.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NearFieldGateTelemetry {
    /// Total voiced frames rejected by the near-field gate during this session.
    pub rejected_voiced_frames: usize,
    /// Mean L2 acoustic penalty (in dB) observed across voiced frames in this session.
    pub mean_acoustic_penalty_db: f32,
    /// Last tracked raw ambient noise floor RMS.
    pub ambient_noise_floor_rms: f32,
    /// Classified ambient noise regime at end of session.
    pub ambient_regime: AmbientRegime,
    /// Number of times hold-without-reopen timeout closed the gate.
    pub hold_capped_count: usize,
    /// Number of prefill samples trimmed in noisy regimes.
    pub prefill_trimmed_samples: usize,
}

/// Summary of RMS energy and near-field gate telemetry observed during a completed recording session.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaptureRmsStats {
    /// 75th-percentile RMS of active speech frames, if enough frames were captured.
    pub speech_p75_rms: Option<f32>,
    /// 75th-percentile RMS of raw (pre-denoise) active speech frames.
    pub raw_speech_p75_rms: Option<f32>,
    /// Peak frame RMS observed across active speech frames.
    pub max_frame_rms: f32,
    /// Number of active speech frames observed.
    pub active_speech_frames: usize,
    /// Personal near-field baseline RMS active during this recording.
    pub baseline_rms: f32,
    /// Voiced frames dropped by the real-time near-field gate during capture.
    pub rejected_voiced_frames: usize,
    /// Mean L2 acoustic penalty (dB) observed across voiced frames during capture.
    pub mean_acoustic_penalty_db: f32,
    /// Raw ambient noise floor RMS observed during non-speech frames.
    pub ambient_noise_floor_rms: f32,
    /// Classified ambient noise regime during capture.
    pub ambient_regime: AmbientRegime,
    /// Number of times hold-without-reopen cap forced the gate closed.
    pub hold_capped_count: usize,
    /// Number of leading noisy prefill samples trimmed on speech onset.
    pub prefill_trimmed_samples: usize,
    /// Per-recording denoiser routing, runtime, and noise attenuation telemetry.
    pub denoiser: super::denoiser::DenoiserTelemetry,
}

impl Default for CaptureRmsStats {
    fn default() -> Self {
        Self {
            speech_p75_rms: None,
            raw_speech_p75_rms: None,
            max_frame_rms: 0.0,
            active_speech_frames: 0,
            baseline_rms: DEFAULT_NEAR_FIELD_BASELINE_RMS,
            rejected_voiced_frames: 0,
            mean_acoustic_penalty_db: 0.0,
            ambient_noise_floor_rms: INITIAL_NOISE_FLOOR_RMS,
            ambient_regime: AmbientRegime::Quiet,
            hold_capped_count: 0,
            prefill_trimmed_samples: 0,
            denoiser: super::denoiser::DenoiserTelemetry::default(),
        }
    }
}

impl CaptureRmsStats {
    /// Relative speech level in dB compared to the active near-field baseline.
    /// Negative values indicate speech quieter than the personal baseline.
    pub fn energy_ratio_db(&self) -> Option<f32> {
        let p75 = self.raw_speech_p75_rms.or(self.speech_p75_rms)?;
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
        let p75 = compute_p75_rms(&frame_rms);
        Self {
            speech_p75_rms: p75,
            raw_speech_p75_rms: p75,
            max_frame_rms: max_rms,
            active_speech_frames: frame_rms.len(),
            baseline_rms: sanitize_baseline(baseline_rms),
            ..Self::default()
        }
    }

    /// Compute the relative near-field energy ratio (dB vs `baseline_rms`) for a
    /// short Stage 1 pre-stream clip (~0.7 s). Uses the same 0.005 RMS activity
    /// floor as `StreamGateSession` and requires at least 4 active frames (~128 ms)
    /// so quiet far-field speech and VAD prefill buffers still produce a valid ratio.
    pub fn stage1_energy_ratio_db(
        pcm: &[f32],
        frame_samples: usize,
        baseline_rms: f32,
    ) -> Option<f32> {
        const STAGE1_ACTIVE_RMS_FLOOR: f32 = 0.005;
        const STAGE1_MIN_ACTIVE_FRAMES: usize = 4;

        let step = frame_samples.max(1);
        let mut hpf = HighPassFilter2ndOrder::speech_default();
        let mut active = Vec::new();
        for chunk in pcm.chunks(step) {
            if chunk.is_empty() {
                continue;
            }
            let rms = hpf.frame_rms(chunk);
            if rms.is_finite() && rms >= STAGE1_ACTIVE_RMS_FLOOR {
                active.push(rms);
            }
        }
        if active.len() < STAGE1_MIN_ACTIVE_FRAMES {
            return None;
        }
        active.sort_by(|a, b| a.total_cmp(b));
        let p75 = active[((active.len() - 1) * 3) / 4];
        let base = sanitize_baseline(baseline_rms);
        if p75 <= 1e-7 || !p75.is_finite() {
            return None;
        }
        let db = (20.0 * (p75 as f64 / base as f64).log10()) as f32;
        db.is_finite().then_some(db)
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

/// Minimum speech-to-ambient-noise linear ratio (~6 dB SNR) required before
/// trusting a recording to update the learned near-field baseline.
const MIN_BASELINE_UPDATE_SNR_RATIO: f32 = 2.0;

/// SNR-guarded baseline EMA update: refuses to let low-SNR noisy recordings
/// corrupt `baseline_rms`, while preserving normal convergence on clean near-field speech.
pub fn update_baseline_ema_snr_guarded(
    current: Option<f32>,
    observed_p75_rms: f32,
    ambient_noise_floor_rms: f32,
) -> Option<f32> {
    if ambient_noise_floor_rms.is_finite()
        && ambient_noise_floor_rms > 0.0
        && observed_p75_rms < ambient_noise_floor_rms * MIN_BASELINE_UPDATE_SNR_RATIO
    {
        return None;
    }
    update_baseline_ema(current, observed_p75_rms)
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
    current_regime: AmbientRegime,
    hpf: HighPassFilter2ndOrder,
    acoustic: AcousticNearFieldAnalyzer,
    last_acoustic_cue: AcousticCue,
    rejected_voiced_frames: usize,
    hold_capped_count: usize,
    acoustic_penalty_sum_db: f64,
    acoustic_voiced_frames: usize,
}

impl NearFieldGate {
    pub fn new(config: NearFieldGateConfig) -> Self {
        let sanitized = NearFieldGateConfig::new(
            config.sensitivity,
            config.baseline_rms,
            config.frame_samples,
        );
        let sr = constants::WHISPER_SAMPLE_RATE as u64;
        let denominator = (sanitized.frame_samples as u64).saturating_mul(1000).max(1);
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
            current_regime: AmbientRegime::Quiet,
            hpf: HighPassFilter2ndOrder::speech_default(),
            acoustic: AcousticNearFieldAnalyzer::new(sanitized.frame_samples),
            last_acoustic_cue: AcousticCue::default(),
            rejected_voiced_frames: 0,
            hold_capped_count: 0,
            acoustic_penalty_sum_db: 0.0,
            acoustic_voiced_frames: 0,
        }
    }

    pub fn reset(&mut self) {
        self.is_open = false;
        self.hangover_remaining = 0;
        self.frames_since_open_crossing = 0;
        self.noise_floor_rms = INITIAL_NOISE_FLOOR_RMS;
        self.current_regime = AmbientRegime::Quiet;
        self.hpf.reset();
        self.acoustic.reset();
        self.last_acoustic_cue = AcousticCue::default();
        self.rejected_voiced_frames = 0;
        self.hold_capped_count = 0;
        self.acoustic_penalty_sum_db = 0.0;
        self.acoustic_voiced_frames = 0;
    }

    /// Current hysteresis-stabilized ambient noise regime.
    ///
    /// Note: Because `noise_floor_rms` is capped at `baseline_rms * MAX_NOISE_FLOOR_RATIO`
    /// (`0.6`) to prevent lockout on very quiet microphones, devices with
    /// `baseline_rms <= 0.030` reach `Noisy` only via combined floor + rejected
    /// chatter pressure (or stay in `Moderate`).
    pub fn ambient_regime(&self) -> AmbientRegime {
        self.current_regime
    }

    /// Update `current_regime` using Schmitt-trigger enter/exit deadbands so a
    /// noise floor hovering near a boundary cannot oscillate frame-by-frame.
    fn refresh_ambient_regime(&mut self) {
        let nf = self.noise_floor_rms;
        let chatter_enter = nf >= 0.010 && self.rejected_voiced_frames >= 8;
        let chatter_hold = nf >= 0.008 && self.rejected_voiced_frames >= 8;
        self.current_regime = match self.current_regime {
            AmbientRegime::Quiet => {
                if nf >= 0.018 || chatter_enter {
                    AmbientRegime::Noisy
                } else if nf >= 0.0056 {
                    AmbientRegime::Moderate
                } else {
                    AmbientRegime::Quiet
                }
            }
            AmbientRegime::Moderate => {
                if nf >= 0.018 || chatter_enter {
                    AmbientRegime::Noisy
                } else if nf < 0.0044 {
                    AmbientRegime::Quiet
                } else {
                    AmbientRegime::Moderate
                }
            }
            AmbientRegime::Noisy => {
                if nf < 0.014 && !chatter_hold {
                    if nf < 0.0044 {
                        AmbientRegime::Quiet
                    } else {
                        AmbientRegime::Moderate
                    }
                } else {
                    AmbientRegime::Noisy
                }
            }
        };
    }

    fn effective_max_hold_frames(&self) -> usize {
        let ms = self
            .config
            .sensitivity
            .max_hold_without_reopen_ms(self.ambient_regime());
        if ms == MAX_HOLD_WITHOUT_REOPEN_MS {
            return self.max_hold_without_reopen_frames;
        }
        let sr = constants::WHISPER_SAMPLE_RATE as u64;
        let denominator = (self.config.frame_samples as u64)
            .saturating_mul(1000)
            .max(1);
        (ms * sr).div_ceil(denominator).max(1) as usize
    }

    /// Per-session near-field gate telemetry snapshot (monotonic until `reset()`).
    pub fn telemetry(&self) -> NearFieldGateTelemetry {
        let raw_mean = if self.acoustic_voiced_frames > 0 {
            (self.acoustic_penalty_sum_db / self.acoustic_voiced_frames as f64) as f32
        } else {
            0.0
        };
        let mean_acoustic_penalty_db = if raw_mean.is_finite() { raw_mean } else { 0.0 };
        NearFieldGateTelemetry {
            rejected_voiced_frames: self.rejected_voiced_frames,
            mean_acoustic_penalty_db,
            ambient_noise_floor_rms: self.noise_floor_rms,
            ambient_regime: self.ambient_regime(),
            hold_capped_count: self.hold_capped_count,
            prefill_trimmed_samples: 0,
        }
    }

    pub fn last_acoustic_cue(&self) -> AcousticCue {
        self.last_acoustic_cue
    }

    /// Monotonic per-session count of voiced frames rejected by the near-field
    /// gate (reset when `NearFieldGate::reset` is called between recordings).
    pub fn rejected_voiced_frames(&self) -> usize {
        self.rejected_voiced_frames
    }

    pub fn is_open(&self) -> bool {
        self.is_open
    }

    pub fn noise_floor_rms(&self) -> f32 {
        self.noise_floor_rms
    }

    /// Current RMS threshold required to open the gate from idle/closed state.
    pub fn open_threshold(&self) -> f32 {
        let regime = self.ambient_regime();
        let (open_ratio, _, snr_margin, min_open_rms, _) =
            self.config.sensitivity.params_for_regime(regime);
        let by_baseline = (self.config.baseline_rms * open_ratio).max(min_open_rms);
        let by_noise = self.noise_floor_rms * snr_margin;
        let ceiling = self.config.baseline_rms * MAX_OPEN_THRESHOLD_RATIO;
        by_baseline.max(by_noise).min(ceiling)
    }

    /// Lower RMS threshold used to keep the gate open while speech is active.
    pub fn hold_threshold(&self) -> f32 {
        let regime = self.ambient_regime();
        let (_, hold_ratio, _, _, min_hold_rms) = self.config.sensitivity.params_for_regime(regime);
        let by_baseline = (self.config.baseline_rms * hold_ratio).max(min_hold_rms);
        by_baseline.min(self.open_threshold() * 0.75)
    }

    /// Evaluate one VAD-sized audio frame together with the underlying VAD's
    /// boolean speech decision.
    ///
    /// Returns `true` only when the frame is both voiced (`vad_is_voice`) and
    /// passes the near-field hysteresis gate.
    pub fn observe(&mut self, frame: &[f32], vad_is_voice: bool) -> bool {
        // Filter once: only populate `filtered_buf` (capped at `fft_len`) on
        // voiced frames so non-speech frames avoid unnecessary writes and
        // oversized frames never reallocate.
        let mut sum_sq = 0.0_f64;
        let mut peak = 0.0_f32;
        if vad_is_voice {
            self.acoustic.filtered_buf.clear();
            let cap = self.acoustic.fft_len;
            for &raw in frame {
                let y = self.hpf.process_sample(raw);
                sum_sq += y * y;
                let y_f32 = y as f32;
                let abs_y = y_f32.abs();
                if abs_y > peak {
                    peak = abs_y;
                }
                if self.acoustic.filtered_buf.len() < cap {
                    self.acoustic.filtered_buf.push(y_f32);
                }
            }
        } else {
            for &raw in frame {
                let y = self.hpf.process_sample(raw);
                sum_sq += y * y;
            }
        }
        let rms = if frame.is_empty() {
            0.0
        } else {
            (sum_sq / frame.len() as f64).sqrt() as f32
        };

        if !vad_is_voice {
            self.update_noise_floor(rms);
            if self.is_open {
                if self.hangover_remaining > 0 {
                    self.hangover_remaining -= 1;
                } else {
                    self.is_open = false;
                    self.acoustic.reset();
                    self.last_acoustic_cue = AcousticCue::default();
                }
            } else {
                // Clear stale acoustic penalty from prior utterances or rejected
                // far-field bursts once silence resumes.
                self.acoustic.reset();
                self.last_acoustic_cue = AcousticCue::default();
            }
            return false;
        }

        // Stage 2 (L2): compute acoustic near/far-field cues on voiced frames
        // and apply a bounded dB adjustment to `open_threshold`.
        let cue = self.acoustic.analyze_buffered(rms, peak);
        self.last_acoustic_cue = cue;
        if cue.penalty_db.is_finite() {
            self.acoustic_penalty_sum_db += cue.penalty_db as f64;
            self.acoustic_voiced_frames += 1;
        }

        let regime = self.ambient_regime();
        let base_open_th = self.open_threshold();
        let (_, _, _, min_open_rms, _) = self.config.sensitivity.params_for_regime(regime);
        let ceiling = self.config.baseline_rms * MAX_OPEN_THRESHOLD_RATIO;
        let floor = min_open_rms.min(ceiling);
        // Scale positive far-field penalty when Auto mode enters Moderate/Noisy regimes.
        let max_far_penalty = self.config.sensitivity.max_far_field_penalty_db(regime);
        let effective_penalty_db =
            if cue.penalty_db > 0.0 && max_far_penalty > MAX_FAR_FIELD_PENALTY_DB {
                (cue.penalty_db * (max_far_penalty / MAX_FAR_FIELD_PENALTY_DB)).min(max_far_penalty)
            } else {
                cue.penalty_db
            };
        let penalty_mult = (effective_penalty_db * (std::f32::consts::LN_10 / 20.0)).exp();
        let open_th = (base_open_th * penalty_mult).clamp(floor, ceiling);
        let hold_th = self.hold_threshold();
        let max_hold_frames = self.effective_max_hold_frames();

        if self.is_open {
            if rms >= open_th {
                self.frames_since_open_crossing = 0;
                self.hangover_remaining = self.hangover_frames;
                true
            } else if rms >= hold_th && self.frames_since_open_crossing < max_hold_frames {
                self.frames_since_open_crossing += 1;
                self.hangover_remaining = self.hangover_frames;
                true
            } else if self.hangover_remaining > 0 {
                if rms >= hold_th && self.frames_since_open_crossing >= max_hold_frames {
                    self.hold_capped_count += 1;
                    self.hangover_remaining = 0;
                    self.is_open = false;
                    self.frames_since_open_crossing = 0;
                    self.acoustic.reset();
                    self.last_acoustic_cue = AcousticCue::default();
                    self.rejected_voiced_frames += 1;
                    self.refresh_ambient_regime();
                    return false;
                }
                self.hangover_remaining -= 1;
                true
            } else {
                if rms >= hold_th && self.frames_since_open_crossing >= max_hold_frames {
                    self.hold_capped_count += 1;
                }
                self.is_open = false;
                self.frames_since_open_crossing = 0;
                self.acoustic.reset();
                self.last_acoustic_cue = AcousticCue::default();
                self.rejected_voiced_frames += 1;
                self.refresh_ambient_regime();
                false
            }
        } else if rms >= open_th {
            self.is_open = true;
            self.frames_since_open_crossing = 0;
            self.hangover_remaining = self.hangover_frames;
            true
        } else {
            self.rejected_voiced_frames += 1;
            self.refresh_ambient_regime();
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
        self.refresh_ambient_regime();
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

impl PostAsrRejectionReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SevereFarFieldEnergy => "severe_far_field_energy",
            Self::FarFieldWithBorderlineVoiceprint => "far_field_borderline_voiceprint",
            Self::FarFieldWithLowConfidence => "far_field_low_confidence",
            Self::FarFieldShortFragment => "far_field_short_fragment",
        }
    }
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
        self.post_asr_params_for_regime(AmbientRegime::Quiet)
    }

    pub const fn post_asr_params_for_regime(self, regime: AmbientRegime) -> (f32, f32, f32) {
        match self {
            Self::Auto => match regime {
                AmbientRegime::Quiet => (-17.0, -13.0, 0.52),
                AmbientRegime::Moderate => (-15.0, -11.0, 0.58),
                AmbientRegime::Noisy => (-13.0, -9.0, 0.65),
            },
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
    let (hard_reject_db, soft_reject_db, low_conf_th) = input
        .sensitivity
        .post_asr_params_for_regime(input.rms_stats.ambient_regime);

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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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
            ..Default::default()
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

    fn diffuse_noise_frame(rms: f32, len: usize, seed_init: u32) -> Vec<f32> {
        let mut seed = seed_init;
        let raw: Vec<f32> = (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
            })
            .collect();
        let cur_rms = safe_frame_rms(&raw).max(1e-6);
        raw.into_iter().map(|v| v * (rms / cur_rms)).collect()
    }

    #[test]
    fn acoustic_analyzer_rewards_harmonic_near_field_and_penalizes_diffuse_far_field() {
        let mut analyzer = AcousticNearFieldAnalyzer::new(512);

        // Harmonic near-field vowel (300 Hz + 600 Hz + 900 Hz)
        let harmonic: Vec<f32> = (0..512)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                0.05 * (2.0 * std::f32::consts::PI * 300.0 * t).sin()
                    + 0.03 * (2.0 * std::f32::consts::PI * 600.0 * t).sin()
                    + 0.02 * (2.0 * std::f32::consts::PI * 900.0 * t).sin()
            })
            .collect();
        let mut cue_near = AcousticCue::default();
        for _ in 0..8 {
            cue_near = analyzer.analyze_filtered(&harmonic);
        }
        assert!(
            cue_near.spectral_flatness < 0.15,
            "harmonic speech should have low spectral flatness, got {}",
            cue_near.spectral_flatness
        );
        assert!(
            cue_near.penalty_db < 0.0 && cue_near.penalty_db >= MAX_NEAR_FIELD_BONUS_DB,
            "harmonic near-field should receive bounded negative penalty, got {}",
            cue_near.penalty_db
        );

        // Diffuse broadband/reverberant far-field signal
        analyzer.reset();
        let mut cue_far = AcousticCue::default();
        for k in 0..10 {
            let diffuse = diffuse_noise_frame(0.05, 512, 0x1020_3040u32.wrapping_add(k * 997));
            cue_far = analyzer.analyze_filtered(&diffuse);
        }
        assert!(
            cue_far.spectral_flatness > 0.45,
            "diffuse signal should have high spectral flatness, got {}",
            cue_far.spectral_flatness
        );
        assert!(
            cue_far.penalty_db > 1.0 && cue_far.penalty_db <= MAX_FAR_FIELD_PENALTY_DB,
            "diffuse far-field should receive bounded positive penalty, got {}",
            cue_far.penalty_db
        );
    }

    #[test]
    fn gray_zone_diffuse_far_field_is_rejected_while_equal_rms_harmonic_near_field_opens() {
        // Baseline 0.08, Balanced base open_threshold = 0.08 * 0.2818 = 0.02254.
        // At RMS = 0.024 (just above base open_threshold):
        // - Diffuse/reverberant far-field gets positive penalty -> open_th rises above 0.024 -> stays CLOSED
        // - Harmonic near-field gets negative bonus -> open_th drops -> OPENS cleanly
        let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Balanced, 0.08, 512);

        let mut far_gate = NearFieldGate::new(cfg);
        let mut far_opened = false;
        for k in 0..12 {
            let diffuse = diffuse_noise_frame(0.024, 512, 0xABCD_0001u32.wrapping_add(k * 131));
            if far_gate.observe(&diffuse, true) {
                far_opened = true;
            }
        }
        assert!(
            !far_opened,
            "gray-zone diffuse far-field at 0.024 RMS should be rejected by L2 penalty (last penalty={} dB)",
            far_gate.last_acoustic_cue().penalty_db
        );
        assert!(far_gate.rejected_voiced_frames() > 0);

        let mut near_gate = NearFieldGate::new(cfg);
        let near = tone_frame(300.0, 0.024, 512, 0);
        assert!(
            near_gate.observe(&near, true),
            "harmonic near-field at equal 0.024 RMS should open cleanly"
        );
        assert!(near_gate.is_open());
    }

    #[test]
    fn acoustic_analyzer_handles_short_frames_and_nans_safely() {
        let mut analyzer = AcousticNearFieldAnalyzer::new(4);
        assert_eq!(
            analyzer
                .analyze_filtered(&[0.1, -0.1, 0.1, -0.1])
                .penalty_db,
            0.0
        );

        let mut analyzer512 = AcousticNearFieldAnalyzer::new(512);
        let mut dirty = tone_frame(300.0, 0.05, 512, 0);
        dirty[0] = f32::NAN;
        dirty[100] = f32::INFINITY;
        let cue = analyzer512.analyze_filtered(&dirty);
        assert!(cue.spectral_flatness.is_finite());
        assert!(cue.crest_factor.is_finite());
        assert!(cue.penalty_db.is_finite());
    }

    #[test]
    fn low_baseline_never_panics_across_all_sensitivities() {
        for sensitivity in [
            NearFieldSensitivity::Relaxed,
            NearFieldSensitivity::Balanced,
            NearFieldSensitivity::Strict,
        ] {
            let cfg = NearFieldGateConfig::new(sensitivity, MIN_NEAR_FIELD_BASELINE_RMS, 512);
            let mut gate = NearFieldGate::new(cfg);
            let near = tone_frame(300.0, 0.02, 512, 0);
            let _ = gate.observe(&near, true);
            let diffuse = diffuse_noise_frame(0.008, 512, 0x5555_1234);
            let _ = gate.observe(&diffuse, true);
            assert!(gate.last_acoustic_cue().penalty_db.is_finite());
        }
    }

    #[test]
    fn unvoiced_fricative_onset_does_not_receive_full_far_field_penalty() {
        let mut analyzer = AcousticNearFieldAnalyzer::new(512);
        // Simulate a crisp near-field sibilant ("s"/"sh") with high-frequency energy
        // concentrated in 3500-6000 Hz.
        let sibilant: Vec<f32> = (0..512)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                let mut acc = 0.0_f32;
                for k in 0..10 {
                    let freq = 3_200.0 + (k as f32) * 280.0;
                    acc += (2.0 * std::f32::consts::PI * freq * t + k as f32).sin();
                }
                acc * 0.008
            })
            .collect();
        let cue = analyzer.analyze_filtered(&sibilant);
        assert!(
            cue.penalty_db <= 0.5,
            "near-field high-HF sibilant onset should not be heavily penalized, got {} dB",
            cue.penalty_db
        );
    }

    #[test]
    fn diffuse_to_harmonic_transition_and_silence_gap_reset() {
        let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Balanced, 0.08, 512);
        let mut gate = NearFieldGate::new(cfg);

        // 1. Rejected diffuse far-field burst builds positive penalty.
        for k in 0..5 {
            let diffuse = diffuse_noise_frame(0.023, 512, 0xCAFE_0001u32.wrapping_add(k * 97));
            assert!(!gate.observe(&diffuse, true));
        }
        assert_eq!(gate.rejected_voiced_frames(), 5);
        assert!(gate.last_acoustic_cue().penalty_db > 0.5);

        // 2. Silence resets stale penalty immediately so next near-field onset is unpenalized.
        let silence = vec![0.0_f32; 512];
        assert!(!gate.observe(&silence, false));
        assert_eq!(gate.last_acoustic_cue().penalty_db, 0.0);

        // 3. Harmonic near-field vowel opens immediately on frame 0 after silence.
        let near = tone_frame(300.0, 0.024, 512, 0);
        assert!(gate.observe(&near, true));
        assert!(gate.last_acoustic_cue().penalty_db < 0.0);

        // 4. Full reset clears rejected_voiced_frames counter as well.
        gate.reset();
        assert_eq!(gate.rejected_voiced_frames(), 0);
        assert_eq!(gate.last_acoustic_cue().penalty_db, 0.0);
    }

    #[test]
    fn non_power_of_two_frame_hann_window_avoids_spectral_leakage() {
        // 30 ms at 16 kHz = 480 samples (non-power-of-two, zero-padded to 512).
        let mut analyzer = AcousticNearFieldAnalyzer::new(480);
        let harmonic = tone_frame(400.0, 0.05, 480, 0);
        let cue = analyzer.analyze_filtered(&harmonic);
        assert!(
            cue.spectral_flatness < 0.15,
            "480-sample harmonic tone should remain low SFM with matched Hann window, got {}",
            cue.spectral_flatness
        );
        assert!(cue.penalty_db < 0.0);
    }

    #[test]
    fn relaxed_and_strict_presets_apply_l2_acoustic_cue() {
        // Strict preset: baseline 0.08 -> base open = 0.08 * 0.3981 = 0.03185.
        // At 0.033 RMS, diffuse far-field is rejected while harmonic near-field opens.
        let strict_cfg = NearFieldGateConfig::new(NearFieldSensitivity::Strict, 0.08, 512);
        let mut far_strict = NearFieldGate::new(strict_cfg);
        let mut far_opened = false;
        for k in 0..8 {
            let diffuse = diffuse_noise_frame(0.033, 512, 0x2222_0001u32.wrapping_add(k * 73));
            if far_strict.observe(&diffuse, true) {
                far_opened = true;
            }
        }
        assert!(
            !far_opened,
            "Strict + L2 should reject gray-zone diffuse far-field"
        );

        let mut near_strict = NearFieldGate::new(strict_cfg);
        assert!(near_strict.observe(&tone_frame(300.0, 0.033, 512, 0), true));

        // Relaxed preset: baseline 0.08 -> base open = 0.08 * 0.1778 = 0.01422.
        let relaxed_cfg = NearFieldGateConfig::new(NearFieldSensitivity::Relaxed, 0.08, 512);
        let mut near_relaxed = NearFieldGate::new(relaxed_cfg);
        assert!(near_relaxed.observe(&tone_frame(300.0, 0.014, 512, 0), true));
    }

    #[test]
    fn near_field_gate_telemetry_tracks_rejected_frames_and_mean_penalty_and_resets() {
        let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Balanced, 0.08, 512);
        let mut gate = NearFieldGate::new(cfg);
        assert_eq!(gate.telemetry().rejected_voiced_frames, 0);
        assert_eq!(gate.telemetry().mean_acoustic_penalty_db, 0.0);

        for k in 0..4 {
            let diffuse = diffuse_noise_frame(0.023, 512, 0x7777_0001u32.wrapping_add(k * 53));
            assert!(!gate.observe(&diffuse, true));
        }
        let t = gate.telemetry();
        assert_eq!(t.rejected_voiced_frames, 4);
        assert!(t.mean_acoustic_penalty_db > 0.5 && t.mean_acoustic_penalty_db.is_finite());

        gate.reset();
        let t_reset = gate.telemetry();
        assert_eq!(t_reset.rejected_voiced_frames, 0);
        assert_eq!(t_reset.mean_acoustic_penalty_db, 0.0);
    }

    #[test]
    fn auto_mode_adapts_regime_and_tightens_open_and_hold_cap_in_noisy_environment() {
        let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Auto, 0.08, 512);
        let mut gate = NearFieldGate::new(cfg);

        assert_eq!(gate.ambient_regime(), AmbientRegime::Quiet);
        let quiet_open = gate.open_threshold();

        // Feed sustained noisy ambient (~0.025 RMS) as non-speech frames.
        let noisy_bg = speech_frame(0.025, 512);
        for _ in 0..160 {
            assert!(!gate.observe(&noisy_bg, false));
        }
        assert_eq!(gate.ambient_regime(), AmbientRegime::Noisy);
        let noisy_open = gate.open_threshold();
        assert!(
            noisy_open > quiet_open * 1.3,
            "Auto mode should tighten open threshold in Noisy regime (quiet={quiet_open:.4}, noisy={noisy_open:.4})"
        );

        // Open with strong near-field speech, then sustain hold-only chatter.
        let near = speech_frame(0.08, 512);
        assert!(gate.observe(&near, true));
        let hold_only = speech_frame(0.018, 512);
        let mut closed_at = None;
        for step in 0..40 {
            if !gate.observe(&hold_only, true) {
                closed_at = Some(step);
                break;
            }
        }
        let closed_step = closed_at.expect("Noisy regime hold cap should force gate closed");
        // 650 ms @ 32 ms/frame = 21 frames (much tighter than 1500 ms = 47 frames).
        assert!(
            closed_step <= 25,
            "expected Noisy hold cap <= 25 frames, closed at {closed_step}"
        );
        assert!(gate.telemetry().hold_capped_count >= 1);
    }

    #[test]
    fn snr_guarded_baseline_update_rejects_low_snr_noisy_recordings() {
        // Low SNR (< 6 dB): speech 0.045 vs ambient 0.030 -> rejected
        assert!(update_baseline_ema_snr_guarded(Some(0.07), 0.045, 0.030).is_none());
        // Clean near-field (> 6 dB): speech 0.080 vs ambient 0.005 -> accepted
        let updated = update_baseline_ema_snr_guarded(Some(0.07), 0.080, 0.005).unwrap();
        assert!(updated > 0.07 && updated < 0.08);
    }

    #[test]
    fn ambient_regime_uses_schmitt_hysteresis_to_prevent_boundary_chatter() {
        let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Auto, 0.08, 512);
        let mut gate = NearFieldGate::new(cfg);

        // Ramp into Moderate (>= 0.0056)
        let mod_bg = speech_frame(0.008, 512);
        for _ in 0..80 {
            assert!(!gate.observe(&mod_bg, false));
        }
        assert_eq!(gate.ambient_regime(), AmbientRegime::Moderate);

        // Dip slightly below 0.0056 (to 0.0050, above exit deadband 0.0044) -> stays Moderate
        let hover_bg = speech_frame(0.0050, 512);
        for _ in 0..40 {
            assert!(!gate.observe(&hover_bg, false));
        }
        assert_eq!(gate.ambient_regime(), AmbientRegime::Moderate);

        // Drop well below 0.0044 -> exits back to Quiet
        let quiet_bg = speech_frame(0.001, 512);
        for _ in 0..60 {
            assert!(!gate.observe(&quiet_bg, false));
        }
        assert_eq!(gate.ambient_regime(), AmbientRegime::Quiet);
    }
}
