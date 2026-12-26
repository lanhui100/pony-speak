use nnnoiseless::DenoiseState;

/// 16 kHz input samples per 10 ms frame (matches RNNoise's 480 samples at 48 kHz).
const INPUT_FRAME_SAMPLES: usize = 160;
const RNNOISE_FRAME_SAMPLES: usize = DenoiseState::FRAME_SIZE;
const PCM_SCALE: f32 = 32768.0;
const INV_PCM_SCALE: f32 = 1.0 / 32768.0;

/// Real-time 16 kHz mono noise suppressor backed by RNNoise (`nnnoiseless`).
///
/// Internally upsamples 16 kHz -> 48 kHz (exact 3x ratio), processes 10 ms
/// (480-sample) frames with RNNoise, and downsamples back to 16 kHz.
/// Algorithmic buffering latency is at most 10 ms (160 samples).
pub struct RealtimeDenoiser {
    state: Box<DenoiseState<'static>>,
    pending_16k: Vec<f32>,
    last_sample: f32,
}

impl Default for RealtimeDenoiser {
    fn default() -> Self {
        Self::new()
    }
}

impl RealtimeDenoiser {
    pub fn new() -> Self {
        Self {
            state: DenoiseState::new(),
            pending_16k: Vec::with_capacity(INPUT_FRAME_SAMPLES * 4),
            last_sample: 0.0,
        }
    }

    /// Denoise an arbitrary slice of 16 kHz mono samples (`[-1.0, 1.0]`),
    /// appending denoised 16 kHz samples to `output`.
    pub fn process(&mut self, input_16k: &[f32], output: &mut Vec<f32>) {
        if input_16k.is_empty() {
            return;
        }
        self.pending_16k.extend_from_slice(input_16k);

        let full_frames = self.pending_16k.len() / INPUT_FRAME_SAMPLES;
        if full_frames == 0 {
            return;
        }

        let consume = full_frames * INPUT_FRAME_SAMPLES;
        output.reserve(consume);

        let mut frame_16k = [0.0_f32; INPUT_FRAME_SAMPLES];
        let mut in_48k = [0.0_f32; RNNOISE_FRAME_SAMPLES];
        let mut out_48k = [0.0_f32; RNNOISE_FRAME_SAMPLES];

        for frame_idx in 0..full_frames {
            let start = frame_idx * INPUT_FRAME_SAMPLES;
            frame_16k.copy_from_slice(&self.pending_16k[start..start + INPUT_FRAME_SAMPLES]);
            self.process_one_frame(
                &frame_16k,
                &mut in_48k,
                &mut out_48k,
                output,
                INPUT_FRAME_SAMPLES,
            );
        }

        self.pending_16k.drain(..consume);
    }

    /// Flush any remaining `< 160` buffered 16 kHz samples at the end of a recording.
    pub fn flush(&mut self, output: &mut Vec<f32>) {
        let remaining = self.pending_16k.len();
        if remaining == 0 {
            return;
        }

        let mut padded = [0.0_f32; INPUT_FRAME_SAMPLES];
        padded[..remaining].copy_from_slice(&self.pending_16k);
        self.pending_16k.clear();

        let mut in_48k = [0.0_f32; RNNOISE_FRAME_SAMPLES];
        let mut out_48k = [0.0_f32; RNNOISE_FRAME_SAMPLES];
        output.reserve(remaining);
        self.process_one_frame(&padded, &mut in_48k, &mut out_48k, output, remaining);
    }

    fn process_one_frame(
        &mut self,
        frame_16k: &[f32],
        in_48k: &mut [f32; RNNOISE_FRAME_SAMPLES],
        out_48k: &mut [f32; RNNOISE_FRAME_SAMPLES],
        output: &mut Vec<f32>,
        emit_count: usize,
    ) {
        debug_assert_eq!(frame_16k.len(), INPUT_FRAME_SAMPLES);
        debug_assert_eq!(RNNOISE_FRAME_SAMPLES, INPUT_FRAME_SAMPLES * 3);

        // 16 kHz -> 48 kHz linear interpolation + i16-range scaling required by RNNoise.
        let mut prev = self.last_sample;
        for (i, &raw) in frame_16k.iter().enumerate() {
            let curr = if raw.is_finite() {
                raw.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let base = i * 3;
            in_48k[base] = ((2.0 * prev + curr) * (1.0 / 3.0) * PCM_SCALE).clamp(-32768.0, 32767.0);
            in_48k[base + 1] =
                ((prev + 2.0 * curr) * (1.0 / 3.0) * PCM_SCALE).clamp(-32768.0, 32767.0);
            in_48k[base + 2] = (curr * PCM_SCALE).clamp(-32768.0, 32767.0);
            prev = curr;
        }
        self.last_sample = prev;

        self.state.process_frame(out_48k, in_48k);

        // 48 kHz -> 16 kHz 3-tap box decimation + normalization back to [-1.0, 1.0].
        for i in 0..emit_count {
            let base = i * 3;
            let avg = (out_48k[base] + out_48k[base + 1] + out_48k[base + 2]) * (1.0 / 3.0);
            let sample = (avg * INV_PCM_SCALE).clamp(-1.0, 1.0);
            output.push(if sample.is_finite() { sample } else { 0.0 });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_exact_sample_count_across_non_aligned_chunks() {
        let mut denoiser = RealtimeDenoiser::new();
        let total = 512 * 5 + 73;
        let input: Vec<f32> = (0..total)
            .map(|i| ((i as f32) * 440.0 * 2.0 * std::f32::consts::PI / 16_000.0).sin() * 0.3)
            .collect();

        let mut out = Vec::new();
        for chunk in input.chunks(512) {
            denoiser.process(chunk, &mut out);
        }
        denoiser.flush(&mut out);

        assert_eq!(out.len(), total);
        assert!(out
            .iter()
            .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
    }

    #[test]
    fn handles_non_finite_and_saturated_inputs_safely() {
        let mut denoiser = RealtimeDenoiser::new();
        let mut input = vec![2.5_f32; 320];
        input[10] = f32::NAN;
        input[20] = f32::INFINITY;
        input[30] = f32::NEG_INFINITY;

        let mut out = Vec::new();
        denoiser.process(&input, &mut out);
        denoiser.flush(&mut out);

        assert_eq!(out.len(), 320);
        assert!(out
            .iter()
            .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
    }

    #[test]
    fn attenuates_stationary_white_noise() {
        let mut denoiser = RealtimeDenoiser::new();
        // Deterministic LCG pseudo-white noise at moderate ambient level (~-26 dBFS)
        let mut seed: u32 = 0x1234_5678;
        let noise: Vec<f32> = (0..16_000)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let u = ((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                u * 0.08
            })
            .collect();

        let mut out = Vec::new();
        denoiser.process(&noise, &mut out);
        denoiser.flush(&mut out);

        // Compare RMS on the second half (after RNNoise adapts to the noise floor)
        let in_rms = (noise[8000..].iter().map(|s| s * s).sum::<f32>() / 8000.0).sqrt();
        let out_rms = (out[8000..].iter().map(|s| s * s).sum::<f32>() / 8000.0).sqrt();
        assert!(
            out_rms < in_rms * 0.5,
            "expected RNNoise to attenuate stationary noise: in_rms={in_rms}, out_rms={out_rms}"
        );
    }
}
