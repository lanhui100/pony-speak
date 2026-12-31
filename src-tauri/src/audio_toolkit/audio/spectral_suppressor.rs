//! Zero-allocation real-time spectral near-field Wiener suppressor (Stage 4 / L4).
//!
//! Uses a 50%-overlap COLA-exact sine-windowed 256-point STFT (16 ms window,
//! 8 ms hop at 16 kHz) backed by `rustfft` (already in the dependency tree)
//! with pre-allocated scratch buffers:
//!
//! - On non-speech or near-field-rejected frames (`observe_noise`), adapts a
//!   per-bin background & far-field PSD estimate (`noise_psd`).
//! - On accepted near-field speech frames (`process_speech`), applies an
//!   Ephraim-Malah decision-directed Wiener gain with a sensitivity-bounded
//!   attenuation floor (`-6 dB` Relaxed / `-9 dB` Balanced / `-12 dB` Strict)
//!   so overlapping distant chatter and late room reverb are attenuated while
//!   near-field speech harmonics remain undistorted for Whisper/ASR.

use std::sync::Arc;

use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

use super::near_field_gate::{AmbientRegime, NearFieldSensitivity};

/// 256-sample STFT window (16 ms at 16 kHz).
pub const SPECTRAL_FFT_LEN: usize = 256;
/// 128-sample hop (50% overlap, 8 ms algorithmic latency at 16 kHz).
pub const SPECTRAL_HOP_LEN: usize = SPECTRAL_FFT_LEN / 2;
/// Number of non-redundant real-FFT bins (`0..=N/2`).
const NUM_BINS: usize = SPECTRAL_FFT_LEN / 2 + 1;
/// Ephraim-Malah decision-directed smoothing factor (suppresses musical noise).
const ALPHA_DD: f32 = 0.92;
/// Asymmetric noise PSD adaptation on confirmed non-speech / rejected frames:
/// slower upward rate + spike cap prevents loud transients from poisoning the
/// floor, while faster downward rate tracks drops in background noise quickly.
const NOISE_ALPHA_SILENCE_UP: f32 = 0.08;
const NOISE_ALPHA_SILENCE_DOWN: f32 = 0.25;
/// Maximum per-hop upward power jump factor (+6 dB) during noise PSD updates.
const MAX_NOISE_JUMP_FACTOR: f32 = 4.0;
/// Conservative noise PSD adaptation rate on noise-dominated bins during speech.
const NOISE_ALPHA_SPEECH: f32 = 0.02;
/// Faster downward recovery rate when observed speech-frame bin power drops far
/// below an overestimated `noise_psd` (e.g., after a pre-speech bump/cough).
const NOISE_ALPHA_SPEECH_DOWN: f32 = 0.20;
/// Number of non-silent full noise hops (~32 ms + 8 ms priming) required to
/// bootstrap `noise_psd` via per-bin running minimum so a cold-start transient
/// (e.g., PTT keystroke or mic tap right before speaking) cannot poison the floor.
const NOISE_WARMUP_HOPS: usize = 4;
/// Numerical floor for power spectral density division.
const PSD_EPS: f32 = 1e-10;

/// Minimum linear spectral gain floor for each near-field sensitivity preset.
pub fn spectral_gain_floor(sensitivity: NearFieldSensitivity) -> f32 {
    match sensitivity {
        // Adaptive default (~ -10.5 dB); updated dynamically per AmbientRegime
        NearFieldSensitivity::Auto => 0.30,
        // Max -6 dB attenuation
        NearFieldSensitivity::Relaxed => 0.50,
        // Max -9 dB attenuation
        NearFieldSensitivity::Balanced => 0.35,
        // Max -12 dB attenuation
        NearFieldSensitivity::Strict => 0.25,
    }
}

/// Zero-allocation per-frame spectral near-field Wiener suppressor.
pub struct SpectralNearFieldSuppressor {
    fft_forward: Arc<dyn Fft<f32>>,
    fft_inverse: Arc<dyn Fft<f32>>,
    window: [f32; SPECTRAL_FFT_LEN],
    fft_buf: Vec<Complex32>,
    fft_scratch: Vec<Complex32>,
    noise_analysis_buf: [f32; SPECTRAL_FFT_LEN],
    speech_analysis_buf: [f32; SPECTRAL_FFT_LEN],
    ola_buf: [f32; SPECTRAL_HOP_LEN],
    noise_psd: [f32; NUM_BINS],
    noise_warmup_min_psd: [f32; NUM_BINS],
    noise_warmup_hops: usize,
    noise_primed: bool,
    prev_post_snr: [f32; NUM_BINS],
    prev_gain: [f32; NUM_BINS],
    pending_speech: Vec<f32>,
    pending_noise: Vec<f32>,
    gain_floor: f32,
    has_noise_estimate: bool,
    priming_remaining: usize,
    total_speech_in: usize,
    total_speech_out: usize,
}

impl std::fmt::Debug for SpectralNearFieldSuppressor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpectralNearFieldSuppressor")
            .field("gain_floor", &self.gain_floor)
            .field("has_noise_estimate", &self.has_noise_estimate)
            .field("total_speech_in", &self.total_speech_in)
            .field("total_speech_out", &self.total_speech_out)
            .finish()
    }
}

impl SpectralNearFieldSuppressor {
    pub fn new(sensitivity: NearFieldSensitivity) -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft_forward = planner.plan_fft_forward(SPECTRAL_FFT_LEN);
        let fft_inverse = planner.plan_fft_inverse(SPECTRAL_FFT_LEN);
        let scratch_len = fft_forward
            .get_inplace_scratch_len()
            .max(fft_inverse.get_inplace_scratch_len());

        // Half-sample-shifted sine window: w[n]^2 + w[n + N/2]^2 == 1.0 identically
        // for every sample n, giving exact COLA unity reconstruction at 50% overlap.
        let mut window = [0.0_f32; SPECTRAL_FFT_LEN];
        for (i, slot) in window.iter_mut().enumerate() {
            *slot = (std::f32::consts::PI * (i as f32 + 0.5) / SPECTRAL_FFT_LEN as f32).sin();
        }

        Self {
            fft_forward,
            fft_inverse,
            window,
            fft_buf: vec![Complex32::new(0.0, 0.0); SPECTRAL_FFT_LEN],
            fft_scratch: vec![Complex32::new(0.0, 0.0); scratch_len],
            noise_analysis_buf: [0.0; SPECTRAL_FFT_LEN],
            speech_analysis_buf: [0.0; SPECTRAL_FFT_LEN],
            ola_buf: [0.0; SPECTRAL_HOP_LEN],
            noise_psd: [0.0; NUM_BINS],
            noise_warmup_min_psd: [f32::INFINITY; NUM_BINS],
            noise_warmup_hops: 0,
            noise_primed: false,
            prev_post_snr: [0.0; NUM_BINS],
            prev_gain: [spectral_gain_floor(sensitivity); NUM_BINS],
            pending_speech: Vec::with_capacity(SPECTRAL_FFT_LEN * 4),
            pending_noise: Vec::with_capacity(SPECTRAL_FFT_LEN * 4),
            gain_floor: spectral_gain_floor(sensitivity),
            has_noise_estimate: false,
            priming_remaining: SPECTRAL_HOP_LEN,
            total_speech_in: 0,
            total_speech_out: 0,
        }
    }

    pub fn has_noise_estimate(&self) -> bool {
        self.has_noise_estimate
    }

    /// Clear buffered noise remainder on `Noise -> Speech` transitions while
    /// preserving the learned `noise_psd` estimate.
    pub fn reset_noise_pending(&mut self) {
        self.pending_noise.clear();
        self.noise_analysis_buf.fill(0.0);
        self.noise_primed = false;
    }

    /// Adapt attenuation floor dynamically for `Auto` mode based on ambient noise regime.
    pub fn set_gain_floor_for_regime(&mut self, regime: AmbientRegime) {
        self.gain_floor = match regime {
            AmbientRegime::Quiet => 0.45,
            AmbientRegime::Moderate => 0.32,
            AmbientRegime::Noisy => 0.22,
        };
    }

    /// Update the per-bin background / far-field noise PSD from a frame
    /// rejected by VAD or the near-field gate. Never emits audio samples.
    pub fn observe_noise(&mut self, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        // Cap pending_noise so an unexpectedly huge slice never grows unboundedly.
        let mut offset = 0usize;
        while offset < samples.len() {
            let chunk_end = (offset + SPECTRAL_FFT_LEN).min(samples.len());
            for &raw in &samples[offset..chunk_end] {
                self.pending_noise.push(sanitize_sample(raw));
            }
            offset = chunk_end;

            while self.pending_noise.len() >= SPECTRAL_HOP_LEN {
                self.noise_analysis_buf
                    .copy_within(SPECTRAL_HOP_LEN..SPECTRAL_FFT_LEN, 0);
                self.noise_analysis_buf[SPECTRAL_HOP_LEN..SPECTRAL_FFT_LEN]
                    .copy_from_slice(&self.pending_noise[..SPECTRAL_HOP_LEN]);
                self.pending_noise.drain(..SPECTRAL_HOP_LEN);
                if !self.noise_primed {
                    // First hop only primes the analysis window so PSD never sees
                    // a half-zero buffer or a hard splice across a speech gap.
                    self.noise_primed = true;
                    continue;
                }
                self.update_noise_psd_from_buf();
            }
        }
    }

    /// Process accepted near-field speech samples and append denoised/dereverberated
    /// samples into `output`. Call `flush()` at the end of the recording to emit
    /// the remaining `<= SPECTRAL_HOP_LEN` OLA tail so sample count is preserved 1:1.
    pub fn process_speech(&mut self, samples: &[f32], output: &mut Vec<f32>) {
        if samples.is_empty() {
            return;
        }
        self.total_speech_in += samples.len();
        let mut offset = 0usize;
        while offset < samples.len() {
            let chunk_end = (offset + SPECTRAL_FFT_LEN).min(samples.len());
            for &raw in &samples[offset..chunk_end] {
                self.pending_speech.push(sanitize_sample(raw));
            }
            offset = chunk_end;

            while self.pending_speech.len() >= SPECTRAL_HOP_LEN {
                self.speech_analysis_buf
                    .copy_within(SPECTRAL_HOP_LEN..SPECTRAL_FFT_LEN, 0);
                self.speech_analysis_buf[SPECTRAL_HOP_LEN..SPECTRAL_FFT_LEN]
                    .copy_from_slice(&self.pending_speech[..SPECTRAL_HOP_LEN]);
                self.pending_speech.drain(..SPECTRAL_HOP_LEN);
                self.process_one_speech_hop(output, usize::MAX);
            }
        }
    }

    /// Flush the remaining overlap-add tail at the end of a recording so that
    /// `total_speech_out == total_speech_in` identically.
    pub fn flush(&mut self, output: &mut Vec<f32>) {
        let remaining_to_emit = self.total_speech_in.saturating_sub(self.total_speech_out);
        if remaining_to_emit == 0 {
            self.reset_state();
            return;
        }

        // Pad any partial hop plus one full hop of zeros to drain the 128-sample OLA tail.
        let partial = self.pending_speech.len();
        let pad_to_hop = if partial == 0 {
            0
        } else {
            SPECTRAL_HOP_LEN - (partial % SPECTRAL_HOP_LEN)
        };
        let total_pad = pad_to_hop + SPECTRAL_HOP_LEN;
        for _ in 0..total_pad {
            self.pending_speech.push(0.0);
        }

        let mut budget = remaining_to_emit;
        while self.pending_speech.len() >= SPECTRAL_HOP_LEN && budget > 0 {
            self.speech_analysis_buf
                .copy_within(SPECTRAL_HOP_LEN..SPECTRAL_FFT_LEN, 0);
            self.speech_analysis_buf[SPECTRAL_HOP_LEN..SPECTRAL_FFT_LEN]
                .copy_from_slice(&self.pending_speech[..SPECTRAL_HOP_LEN]);
            self.pending_speech.drain(..SPECTRAL_HOP_LEN);
            let emitted = self.process_one_speech_hop(output, budget);
            budget = budget.saturating_sub(emitted);
        }
        // Reset speech-path OLA, Ephraim-Malah, and noise analysis window state so
        // subsequent utterances (after a silence gap) start cleanly without clicks or
        // cross-gap splice transients, while preserving the learned `noise_psd` estimate.
        self.reset_state();
    }

    /// Clear per-utterance STFT/OLA, decision-directed gain, and noise-warmup
    /// state while preserving the learned `noise_psd` estimate.
    fn reset_state(&mut self) {
        self.pending_speech.clear();
        self.pending_noise.clear();
        self.speech_analysis_buf.fill(0.0);
        self.noise_analysis_buf.fill(0.0);
        self.noise_primed = false;
        self.noise_warmup_min_psd.fill(f32::INFINITY);
        self.noise_warmup_hops = 0;
        self.ola_buf.fill(0.0);
        self.prev_post_snr.fill(0.0);
        self.prev_gain.fill(self.gain_floor);
        self.priming_remaining = SPECTRAL_HOP_LEN;
        self.total_speech_in = 0;
        self.total_speech_out = 0;
    }

    fn update_noise_psd_from_buf(&mut self) {
        for i in 0..SPECTRAL_FFT_LEN {
            self.fft_buf[i] = Complex32::new(self.noise_analysis_buf[i] * self.window[i], 0.0);
        }
        self.fft_forward
            .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);

        // Ignore pure digital silence so all-zero buffers never pin `noise_psd`
        // to `PSD_EPS` and disable the exact COLA bypass prematurely.
        let mut max_bin_power = 0.0_f32;
        for bin in &self.fft_buf[..NUM_BINS] {
            let p = bin.re * bin.re + bin.im * bin.im;
            if p > max_bin_power {
                max_bin_power = p;
            }
        }
        if max_bin_power <= PSD_EPS * 10.0 {
            return;
        }

        if !self.has_noise_estimate {
            // Minimum-statistics warmup over `NOISE_WARMUP_HOPS` full hops so a
            // cold-start transient (keystroke / mic bump right before speaking)
            // cannot anchor `noise_psd` at a high level.
            for (k, bin) in self.fft_buf[..NUM_BINS].iter().enumerate() {
                let raw_p = (bin.re * bin.re + bin.im * bin.im).max(PSD_EPS);
                self.noise_warmup_min_psd[k] = self.noise_warmup_min_psd[k].min(raw_p);
            }
            self.noise_warmup_hops += 1;
            if self.noise_warmup_hops >= NOISE_WARMUP_HOPS {
                for k in 0..NUM_BINS {
                    self.noise_psd[k] = self.noise_warmup_min_psd[k].max(PSD_EPS);
                }
                self.has_noise_estimate = true;
            }
        } else {
            for (k, bin) in self.fft_buf[..NUM_BINS].iter().enumerate() {
                let raw_p = (bin.re * bin.re + bin.im * bin.im).max(PSD_EPS);
                let prev = self.noise_psd[k].max(PSD_EPS);
                if raw_p > prev {
                    // Cap sudden transient spikes (e.g. desk bump / keystroke) to +6 dB/hop.
                    let capped = raw_p.min(prev * MAX_NOISE_JUMP_FACTOR);
                    self.noise_psd[k] =
                        prev * (1.0 - NOISE_ALPHA_SILENCE_UP) + capped * NOISE_ALPHA_SILENCE_UP;
                } else {
                    self.noise_psd[k] =
                        prev * (1.0 - NOISE_ALPHA_SILENCE_DOWN) + raw_p * NOISE_ALPHA_SILENCE_DOWN;
                }
            }
        }
    }

    /// Run one STFT-Wiener-ISTFT hop and append up to `max_emit` samples to `output`.
    /// Returns the number of samples appended.
    fn process_one_speech_hop(&mut self, output: &mut Vec<f32>, max_emit: usize) -> usize {
        for i in 0..SPECTRAL_FFT_LEN {
            self.fft_buf[i] = Complex32::new(self.speech_analysis_buf[i] * self.window[i], 0.0);
        }
        self.fft_forward
            .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);

        if self.has_noise_estimate {
            for k in 0..NUM_BINS {
                let bin = self.fft_buf[k];
                let p_in = bin.re * bin.re + bin.im * bin.im;
                let n_psd = self.noise_psd[k].max(PSD_EPS);
                let post_snr = (p_in / n_psd).clamp(0.0, 1e6);

                let prior_snr =
                    (ALPHA_DD * self.prev_gain[k] * self.prev_gain[k] * self.prev_post_snr[k]
                        + (1.0 - ALPHA_DD) * (post_snr - 1.0).max(0.0))
                    .max(0.0);

                let gain = (prior_snr / (1.0 + prior_snr)).clamp(self.gain_floor, 1.0);
                self.prev_post_snr[k] = post_snr;
                self.prev_gain[k] = gain;

                // Track noise drift during speech; recover quickly downward if
                // `noise_psd` was overestimated by a pre-speech transient.
                if post_snr < 0.25 {
                    self.noise_psd[k] = self.noise_psd[k] * (1.0 - NOISE_ALPHA_SPEECH_DOWN)
                        + p_in.max(PSD_EPS) * NOISE_ALPHA_SPEECH_DOWN;
                } else if post_snr < 1.5 {
                    self.noise_psd[k] = self.noise_psd[k] * (1.0 - NOISE_ALPHA_SPEECH)
                        + p_in.max(PSD_EPS) * NOISE_ALPHA_SPEECH;
                }

                // Apply identical real gain to bin k and its conjugate partner N-k
                // so the inverse FFT remains strictly real-valued with zero phase warp.
                self.fft_buf[k] = Complex32::new(bin.re * gain, bin.im * gain);
                if k > 0 && k < SPECTRAL_FFT_LEN / 2 {
                    let mirror = SPECTRAL_FFT_LEN - k;
                    let mb = self.fft_buf[mirror];
                    self.fft_buf[mirror] = Complex32::new(mb.re * gain, mb.im * gain);
                }
            }
        }

        self.fft_inverse
            .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);

        let inv_n = 1.0 / SPECTRAL_FFT_LEN as f32;
        let mut emitted = 0usize;
        for i in 0..SPECTRAL_HOP_LEN {
            let synth_first = self.fft_buf[i].re * inv_n * self.window[i];
            let sample = (self.ola_buf[i] + synth_first).clamp(-1.0, 1.0);
            self.ola_buf[i] =
                self.fft_buf[i + SPECTRAL_HOP_LEN].re * inv_n * self.window[i + SPECTRAL_HOP_LEN];

            if self.priming_remaining > 0 {
                self.priming_remaining -= 1;
            } else if emitted < max_emit {
                output.push(if sample.is_finite() { sample } else { 0.0 });
                self.total_speech_out += 1;
                emitted += 1;
            }
        }
        emitted
    }
}

#[inline]
fn sanitize_sample(raw: f32) -> f32 {
    if raw.is_finite() {
        raw.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_toolkit::audio::safe_frame_rms;

    fn sine_wave(freq_hz: f32, amp: f32, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                amp * (2.0 * std::f32::consts::PI * freq_hz * t).sin()
            })
            .collect()
    }

    fn white_noise(amp: f32, len: usize, mut seed: u32) -> Vec<f32> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * amp
            })
            .collect()
    }

    #[test]
    fn cola_unity_reconstruction_without_noise_estimate_preserves_signal_and_length() {
        let mut sup = SpectralNearFieldSuppressor::new(NearFieldSensitivity::Balanced);
        let input = sine_wave(440.0, 0.25, 1000); // non-multiple of 128

        let mut out = Vec::new();
        for chunk in input.chunks(173) {
            sup.process_speech(chunk, &mut out);
        }
        sup.flush(&mut out);

        assert_eq!(out.len(), input.len());
        let max_err = input
            .iter()
            .zip(out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-4,
            "COLA unity reconstruction error too high: {max_err}"
        );
    }

    #[test]
    fn attenuates_observed_far_field_noise_while_preserving_near_field_speech() {
        let mut sup = SpectralNearFieldSuppressor::new(NearFieldSensitivity::Balanced);

        // 1. Observe stationary far-field background noise (~0.02 amp)
        let bg_noise = white_noise(0.025, 16_000 / 2, 0x1234_5678);
        sup.observe_noise(&bg_noise);
        assert!(sup.has_noise_estimate());

        // 2. Process pure background noise leaked into speech -> should be attenuated significantly
        let leaked_noise = white_noise(0.025, 4096, 0x9ABC_DEF0);
        let mut cleaned_noise = Vec::new();
        sup.process_speech(&leaked_noise, &mut cleaned_noise);
        sup.flush(&mut cleaned_noise);
        assert_eq!(cleaned_noise.len(), leaked_noise.len());

        let in_noise_rms = safe_frame_rms(&leaked_noise[512..]);
        let out_noise_rms = safe_frame_rms(&cleaned_noise[512..]);
        assert!(
            out_noise_rms < in_noise_rms * 0.55,
            "observed background noise should be attenuated (in={in_noise_rms:.4}, out={out_noise_rms:.4})"
        );

        // 3. Process strong near-field speech harmonic (0.20 amp) -> should stay well preserved
        let mut sup2 = SpectralNearFieldSuppressor::new(NearFieldSensitivity::Balanced);
        sup2.observe_noise(&bg_noise);
        let speech = sine_wave(350.0, 0.20, 4096);
        let mut cleaned_speech = Vec::new();
        sup2.process_speech(&speech, &mut cleaned_speech);
        sup2.flush(&mut cleaned_speech);
        assert_eq!(cleaned_speech.len(), speech.len());

        let in_speech_rms = safe_frame_rms(&speech[512..3584]);
        let out_speech_rms = safe_frame_rms(&cleaned_speech[512..3584]);
        assert!(
            out_speech_rms > in_speech_rms * 0.90,
            "strong near-field speech should be preserved (in={in_speech_rms:.4}, out={out_speech_rms:.4})"
        );
    }

    #[test]
    fn handles_non_finite_and_saturated_inputs_safely() {
        let mut sup = SpectralNearFieldSuppressor::new(NearFieldSensitivity::Strict);
        let mut dirty_noise = vec![f32::NAN; 256];
        dirty_noise[10] = f32::INFINITY;
        sup.observe_noise(&dirty_noise);

        let mut dirty_speech = vec![2.5_f32; 300];
        dirty_speech[5] = f32::NAN;
        dirty_speech[50] = f32::NEG_INFINITY;
        let mut out = Vec::new();
        sup.process_speech(&dirty_speech, &mut out);
        sup.flush(&mut out);

        assert_eq!(out.len(), dirty_speech.len());
        assert!(out
            .iter()
            .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
    }

    #[test]
    fn simultaneous_overlapping_speech_and_noise_improves_snr() {
        let mut sup = SpectralNearFieldSuppressor::new(NearFieldSensitivity::Balanced);
        let bg = white_noise(0.03, 16_000 / 2, 0x1111_2222);
        sup.observe_noise(&bg);

        let speech = sine_wave(350.0, 0.18, 4096);
        let noise = white_noise(0.03, 4096, 0x3333_4444);
        let mixed: Vec<f32> = speech
            .iter()
            .zip(noise.iter())
            .map(|(s, n)| s + n)
            .collect();

        let mut cleaned = Vec::new();
        sup.process_speech(&mixed, &mut cleaned);
        sup.flush(&mut cleaned);
        assert_eq!(cleaned.len(), mixed.len());

        // Measure residual error relative to clean speech in the steady interior.
        let in_err: Vec<f32> = mixed[512..3584]
            .iter()
            .zip(speech[512..3584].iter())
            .map(|(m, s)| m - s)
            .collect();
        let out_err: Vec<f32> = cleaned[512..3584]
            .iter()
            .zip(speech[512..3584].iter())
            .map(|(c, s)| c - s)
            .collect();
        let in_err_rms = safe_frame_rms(&in_err);
        let out_err_rms = safe_frame_rms(&out_err);
        assert!(
            out_err_rms < in_err_rms * 0.75,
            "overlapping speech+noise error should drop (in_err={in_err_rms:.4}, out_err={out_err_rms:.4})"
        );
    }

    #[test]
    fn short_clips_empty_flush_double_flush_and_reused_utterance_are_exact() {
        // Empty flush emits nothing
        let mut empty = SpectralNearFieldSuppressor::new(NearFieldSensitivity::Balanced);
        let mut out = Vec::new();
        empty.flush(&mut out);
        assert!(out.is_empty());

        // Short lengths < SPECTRAL_HOP_LEN (1, 64, 127) reconstruct identically
        for len in [1usize, 64, 127, 128, 255] {
            let mut sup = SpectralNearFieldSuppressor::new(NearFieldSensitivity::Balanced);
            let input = sine_wave(440.0, 0.2, len);
            let mut buf = Vec::new();
            sup.process_speech(&input, &mut buf);
            sup.flush(&mut buf);
            assert_eq!(buf.len(), len, "len={len} mismatch");
            let max_err = input
                .iter()
                .zip(buf.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_err < 1e-4, "len={len} COLA error {max_err}");

            // Double flush emits 0 extra samples
            let before = buf.len();
            sup.flush(&mut buf);
            assert_eq!(buf.len(), before);

            // Second utterance after flush also reconstructs identically
            let mut buf2 = Vec::new();
            sup.process_speech(&input, &mut buf2);
            sup.flush(&mut buf2);
            assert_eq!(buf2.len(), len);
            let max_err2 = input
                .iter()
                .zip(buf2.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err2 < 1e-4,
                "second utterance len={len} COLA error {max_err2}"
            );
        }
    }

    #[test]
    fn sensitivity_presets_apply_monotonic_gain_floors() {
        let bg = white_noise(0.03, 16_000 / 2, 0xAAAA_BBBB);
        let test_noise = white_noise(0.03, 4096, 0xCCCC_DDDD);

        let run = |sens: NearFieldSensitivity| -> f32 {
            let mut sup = SpectralNearFieldSuppressor::new(sens);
            sup.observe_noise(&bg);
            let mut out = Vec::new();
            sup.process_speech(&test_noise, &mut out);
            sup.flush(&mut out);
            safe_frame_rms(&out[512..3584])
        };

        let relaxed = run(NearFieldSensitivity::Relaxed);
        let balanced = run(NearFieldSensitivity::Balanced);
        let strict = run(NearFieldSensitivity::Strict);
        assert!(
            strict < balanced && balanced < relaxed,
            "expected strict ({strict:.4}) < balanced ({balanced:.4}) < relaxed ({relaxed:.4})"
        );
    }

    #[test]
    fn digital_silence_does_not_initialize_noise_estimate_and_transient_spike_is_capped() {
        let mut sup = SpectralNearFieldSuppressor::new(NearFieldSensitivity::Balanced);
        sup.observe_noise(&vec![0.0_f32; 1024]);
        assert!(!sup.has_noise_estimate());

        // Establish quiet noise floor, then hit with a single loud transient spike.
        let quiet = white_noise(0.01, 4096, 0x1010_2020);
        sup.observe_noise(&quiet);
        assert!(sup.has_noise_estimate());
        let spike = white_noise(0.50, 256, 0x3030_4040);
        sup.observe_noise(&spike);

        // Near-field speech (0.15 amp) must still pass cleanly despite the transient.
        let speech = sine_wave(350.0, 0.15, 2048);
        let mut out = Vec::new();
        sup.process_speech(&speech, &mut out);
        sup.flush(&mut out);
        assert!(safe_frame_rms(&out[256..1792]) > safe_frame_rms(&speech[256..1792]) * 0.85);
    }

    #[test]
    fn preserves_high_snr_near_field_speech_waveform_fidelity() {
        let mut sup = SpectralNearFieldSuppressor::new(NearFieldSensitivity::Balanced);
        let quiet_room = white_noise(0.002, 16_000 / 2, 0xCAFE_BABE);
        sup.observe_noise(&quiet_room);

        // Multi-harmonic near-field speech proxy (fundamental + 2nd + 3rd formants)
        let n = 4096;
        let speech: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                0.14 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.08 * (2.0 * std::f32::consts::PI * 660.0 * t).sin()
                    + 0.04 * (2.0 * std::f32::consts::PI * 1320.0 * t).sin()
            })
            .collect();

        let mut out = Vec::new();
        sup.process_speech(&speech, &mut out);
        sup.flush(&mut out);
        assert_eq!(out.len(), speech.len());

        // Cosine similarity in steady-state interior confirms near-field voiceprint harmonics are undistorted.
        let a = &speech[512..3584];
        let b = &out[512..3584];
        let dot: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (*x as f64) * (*y as f64))
            .sum();
        let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (na * nb);
        assert!(
            cos > 0.99,
            "high-SNR near-field speech cosine similarity should exceed 0.99, got {cos:.5}"
        );
    }

    #[test]
    fn cold_start_transient_keystroke_does_not_suppress_immediate_near_field_speech() {
        // Multi-harmonic near-field speech at personal baseline (~0.055 RMS, 0.8s).
        let speech_len = 12_800;
        let speech: Vec<f32> = (0..speech_len)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                let mut s = 0.0_f32;
                for h in 1..=12 {
                    let freq = 130.0 * h as f32;
                    s += (1.0 / h as f32) * (2.0 * std::f32::consts::PI * freq * t).sin();
                }
                s
            })
            .collect();
        let raw_rms = safe_frame_rms(&speech);
        let speech: Vec<f32> = speech.into_iter().map(|s| s * (0.055 / raw_rms)).collect();

        // Case 1: 8 ms loud broadband PTT keystroke at end of frame 0, then immediate speech.
        for sensitivity in [NearFieldSensitivity::Balanced, NearFieldSensitivity::Strict] {
            let mut sup = SpectralNearFieldSuppressor::new(sensitivity);
            let mut frame0 = vec![0.0_f32; 512];
            let keystroke = white_noise(0.50, 128, 0xDEAD_BEEF);
            frame0[384..512].copy_from_slice(&keystroke);
            sup.observe_noise(&frame0);

            let mut out = Vec::new();
            sup.process_speech(&speech, &mut out);
            sup.flush(&mut out);
            assert_eq!(out.len(), speech.len());

            let in_rms = safe_frame_rms(&speech[512..]);
            let out_rms = safe_frame_rms(&out[512..]);
            let atten_db = 20.0 * (out_rms / in_rms).log10();
            assert!(
                atten_db > -1.5,
                "cold-start keystroke should not suppress immediate near-field speech ({sensitivity:?}: {atten_db:.2} dB)"
            );
        }

        // Case 2: Cold-start keystroke followed by quiet room noise (>= warmup hops), then speech.
        let mut sup = SpectralNearFieldSuppressor::new(NearFieldSensitivity::Strict);
        let mut pre_speech = white_noise(0.005, 1024, 0xFACE_B00C);
        let keystroke = white_noise(0.50, 128, 0x1357_2468);
        pre_speech[128..256].copy_from_slice(&keystroke);
        sup.observe_noise(&pre_speech);
        assert!(sup.has_noise_estimate());

        let mut out = Vec::new();
        sup.process_speech(&speech, &mut out);
        sup.flush(&mut out);
        let in_rms = safe_frame_rms(&speech[512..]);
        let out_rms = safe_frame_rms(&out[512..]);
        let atten_db = 20.0 * (out_rms / in_rms).log10();
        assert!(
            atten_db > -1.5,
            "minimum-statistics warmup should reject keystroke spike ({atten_db:.2} dB)"
        );
    }
}
