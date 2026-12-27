//! Kaldi-compatible 80-dimensional log-Mel filterbank feature extractor
//! (16 kHz mono float32 PCM -> `[T, 80]` with per-utterance CMN).
//!
//! Parameters match WeSpeaker / 3D-Speaker (`torchaudio.compliance.kaldi.fbank`):
//! - sample_rate = 16000 Hz
//! - frame_length = 25 ms (400 samples)
//! - frame_shift = 10 ms (160 samples)
//! - fft_size = 512 (next power of two >= 400)
//! - window = Povey (`(0.5 - 0.5 * cos(2*pi*n/(N-1)))^0.85`)
//! - remove_dc_offset = true
//! - preemphasis_coefficient = 0.97
//! - num_mel_bins = 80, low_freq = 20.0 Hz, high_freq = 8000.0 Hz
//! - per-utterance Cepstral Mean Normalization (CMN)

use std::f32::consts::PI;
use std::sync::{Arc, OnceLock};

use rustfft::{num_complex::Complex, Fft, FftPlanner};

pub const FBANK_SAMPLE_RATE: usize = 16_000;
pub const FBANK_FRAME_LENGTH: usize = 400; // 25 ms at 16 kHz
pub const FBANK_FRAME_SHIFT: usize = 160; // 10 ms at 16 kHz
pub const FBANK_FFT_SIZE: usize = 512;
pub const FBANK_NUM_MELS: usize = 80;
const FBANK_LOW_FREQ: f32 = 20.0;
const FBANK_HIGH_FREQ: f32 = 8_000.0;
const FBANK_PREEMPH: f32 = 0.97;
const LOG_EPS: f32 = 1.1920929e-7; // f32::EPSILON (Kaldi floor)

struct FbankAssets {
    window: [f32; FBANK_FRAME_LENGTH],
    /// Sparse triangular Mel filterbank: per mel bin, only non-zero `(fft_bin, weight)` pairs.
    mel_filters: Vec<Vec<(usize, f32)>>,
    fft: Arc<dyn Fft<f32>>,
}

static FBANK_ASSETS: OnceLock<FbankAssets> = OnceLock::new();

#[inline]
fn hz_to_mel(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

/// Precompute the sparse `[FBANK_NUM_MELS]` triangular Mel filterbank.
fn build_mel_filterbank() -> Vec<Vec<(usize, f32)>> {
    let num_bins = FBANK_FFT_SIZE / 2 + 1;
    let mel_low = hz_to_mel(FBANK_LOW_FREQ);
    let mel_high = hz_to_mel(FBANK_HIGH_FREQ);
    let mel_delta = (mel_high - mel_low) / (FBANK_NUM_MELS as f32 + 1.0);

    let bin_hz = FBANK_SAMPLE_RATE as f32 / FBANK_FFT_SIZE as f32;
    let mut filters = Vec::with_capacity(FBANK_NUM_MELS);

    for m in 0..FBANK_NUM_MELS {
        let left_mel = mel_low + (m as f32) * mel_delta;
        let center_mel = mel_low + (m as f32 + 1.0) * mel_delta;
        let right_mel = mel_low + (m as f32 + 2.0) * mel_delta;

        let mut sparse = Vec::new();
        for k in 0..num_bins {
            let freq = k as f32 * bin_hz;
            let mel = hz_to_mel(freq);
            let up = (mel - left_mel) / (center_mel - left_mel);
            let down = (right_mel - mel) / (right_mel - center_mel);
            let w = up.min(down).max(0.0);
            if w > 0.0 {
                sparse.push((k, w));
            }
        }
        filters.push(sparse);
    }
    filters
}

/// Precompute the 400-sample Povey window used by Kaldi Fbank.
fn build_povey_window() -> [f32; FBANK_FRAME_LENGTH] {
    let mut win = [0.0_f32; FBANK_FRAME_LENGTH];
    let denom = (FBANK_FRAME_LENGTH - 1) as f32;
    for (n, slot) in win.iter_mut().enumerate() {
        let hann = 0.5 - 0.5 * (2.0 * PI * n as f32 / denom).cos();
        *slot = hann.max(0.0).powf(0.85);
    }
    win
}

fn fbank_assets() -> &'static FbankAssets {
    FBANK_ASSETS.get_or_init(|| {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(FBANK_FFT_SIZE);
        FbankAssets {
            window: build_povey_window(),
            mel_filters: build_mel_filterbank(),
            fft,
        }
    })
}

/// Extract `[T, 80]` Kaldi-compatible log-Mel filterbank features with per-utterance CMN.
///
/// Non-finite PCM samples (`NaN`/`Inf`) are sanitized to `0.0` so a single corrupted
/// sample cannot poison the utterance.
///
/// Returns `(num_frames, flat_features)` where `flat_features.len() == num_frames * 80`
/// in row-major `[T, 80]` layout. Returns `(0, Vec::new())` if `pcm_16k.len() < FBANK_FRAME_LENGTH`.
pub fn extract_fbank_80_cmn(pcm_16k: &[f32]) -> (usize, Vec<f32>) {
    if pcm_16k.len() < FBANK_FRAME_LENGTH {
        return (0, Vec::new());
    }

    let assets = fbank_assets();
    let num_frames = 1 + (pcm_16k.len() - FBANK_FRAME_LENGTH) / FBANK_FRAME_SHIFT;
    let num_bins = FBANK_FFT_SIZE / 2 + 1;

    let mut frame_buf = [0.0_f32; FBANK_FRAME_LENGTH];
    let mut fft_buf = vec![Complex::new(0.0_f32, 0.0_f32); FBANK_FFT_SIZE];
    let mut power_spec = vec![0.0_f32; num_bins];
    let mut features = vec![0.0_f32; num_frames * FBANK_NUM_MELS];
    let mut col_sums = [0.0_f64; FBANK_NUM_MELS];

    // Kaldi scales normalized [-1, 1] waveforms to int16 range (32768.0) before
    // computing log-energy so the dynamic range matches torchaudio / WeSpeaker training.
    const PCM_SCALE: f32 = 32768.0;

    for t in 0..num_frames {
        let start = t * FBANK_FRAME_SHIFT;
        let slice = &pcm_16k[start..start + FBANK_FRAME_LENGTH];

        // 1. Sanitize, scale & remove DC offset.
        let mut mean = 0.0_f64;
        for &raw in slice {
            let s = if raw.is_finite() { raw } else { 0.0 };
            mean += (s * PCM_SCALE) as f64;
        }
        let mean_f32 = (mean / FBANK_FRAME_LENGTH as f64) as f32;
        for (dst, &raw) in frame_buf.iter_mut().zip(slice.iter()) {
            let s = if raw.is_finite() { raw } else { 0.0 };
            *dst = s * PCM_SCALE - mean_f32;
        }

        // 2. Pre-emphasis (reverse pass in-place, Kaldi convention: x[0] -= coeff * x[0]).
        for i in (1..FBANK_FRAME_LENGTH).rev() {
            frame_buf[i] -= FBANK_PREEMPH * frame_buf[i - 1];
        }
        frame_buf[0] *= 1.0 - FBANK_PREEMPH;

        // 3. Apply Povey window and zero-pad to 512.
        for i in 0..FBANK_FRAME_LENGTH {
            fft_buf[i] = Complex::new(frame_buf[i] * assets.window[i], 0.0);
        }
        for slot in fft_buf.iter_mut().skip(FBANK_FRAME_LENGTH) {
            *slot = Complex::new(0.0, 0.0);
        }

        // 4. Forward FFT & power spectrum.
        assets.fft.process(&mut fft_buf);
        for k in 0..num_bins {
            let c = fft_buf[k];
            power_spec[k] = c.re * c.re + c.im * c.im;
        }

        // 5. Sparse Mel filterbank dot product + natural log.
        let row_offset = t * FBANK_NUM_MELS;
        for (m, filter) in assets.mel_filters.iter().enumerate() {
            let mut energy = 0.0_f32;
            for &(k, w) in filter {
                energy += w * power_spec[k];
            }
            let log_e = energy.max(LOG_EPS).ln();
            features[row_offset + m] = log_e;
            col_sums[m] += log_e as f64;
        }
    }

    // 6. Per-utterance Cepstral Mean Normalization (CMN).
    let inv_t = 1.0 / (num_frames as f64);
    let mut col_means = [0.0_f32; FBANK_NUM_MELS];
    for m in 0..FBANK_NUM_MELS {
        col_means[m] = (col_sums[m] * inv_t) as f32;
    }
    for t in 0..num_frames {
        let row_offset = t * FBANK_NUM_MELS;
        for m in 0..FBANK_NUM_MELS {
            features[row_offset + m] -= col_means[m];
        }
    }

    (num_frames, features)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn too_short_audio_returns_empty() {
        let pcm = vec![0.0_f32; FBANK_FRAME_LENGTH - 1];
        let (frames, feats) = extract_fbank_80_cmn(&pcm);
        assert_eq!(frames, 0);
        assert!(feats.is_empty());
    }

    #[test]
    fn frame_count_and_zero_mean_cmn_hold_for_sine_wave() {
        // 1.0 s of 440 Hz sine wave at 16 kHz.
        let pcm: Vec<f32> = (0..16_000)
            .map(|i| 0.25 * (2.0 * PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        let (frames, feats) = extract_fbank_80_cmn(&pcm);
        // 1 + (16000 - 400) / 160 = 98 frames.
        assert_eq!(frames, 98);
        assert_eq!(feats.len(), 98 * FBANK_NUM_MELS);
        assert!(feats.iter().all(|v| v.is_finite()));

        // Every mel bin should have ~0 mean after CMN.
        for m in 0..FBANK_NUM_MELS {
            let mean: f32 = (0..frames)
                .map(|t| feats[t * FBANK_NUM_MELS + m])
                .sum::<f32>()
                / frames as f32;
            assert!(mean.abs() < 1e-4, "bin {m} mean={mean}");
        }
    }

    #[test]
    fn digital_silence_produces_finite_zero_cmn() {
        let pcm = vec![0.0_f32; 8_000];
        let (frames, feats) = extract_fbank_80_cmn(&pcm);
        assert!(frames > 0);
        assert!(feats.iter().all(|v| v.is_finite() && v.abs() < 1e-5));
    }

    #[test]
    fn non_finite_samples_are_sanitized() {
        let mut pcm: Vec<f32> = (0..8_000)
            .map(|i| 0.1 * (2.0 * PI * 220.0 * i as f32 / 16_000.0).sin())
            .collect();
        pcm[100] = f32::NAN;
        pcm[500] = f32::INFINITY;
        pcm[1000] = f32::NEG_INFINITY;
        let (frames, feats) = extract_fbank_80_cmn(&pcm);
        assert!(frames > 0);
        assert!(feats.iter().all(|v| v.is_finite()));
    }
}
