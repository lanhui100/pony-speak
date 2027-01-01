use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use anyhow::{Context, Result};
use log::warn;
use nnnoiseless::DenoiseState;
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use serde::{Deserialize, Serialize};
use specta::Type;
use tract_onnx::prelude::*;

use super::near_field_gate::{AmbientRegime, NearFieldGateConfig};
use super::spectral_suppressor::SpectralNearFieldSuppressor;

/// 16 kHz input samples per 10 ms frame (matches RNNoise's 480 samples at 48 kHz).
const INPUT_FRAME_SAMPLES: usize = 160;
const RNNOISE_FRAME_SAMPLES: usize = DenoiseState::FRAME_SIZE;
const PCM_SCALE: f32 = 32768.0;
const INV_PCM_SCALE: f32 = 1.0 / 32768.0;

/// GTCRN native 16 kHz STFT parameters (`gtcrn_simple.onnx`).
const GTCRN_FFT_LEN: usize = 512;
const GTCRN_HOP_LEN: usize = 256;
const GTCRN_NUM_BINS: usize = GTCRN_FFT_LEN / 2 + 1;

/// Minimum observed non-speech samples (100 ms at 16 kHz) before reporting
/// `noise_attenuation_db` telemetry.
const MIN_ATTENUATION_NOISE_SAMPLES: usize = 1600;

/// Environment variable pointing to an optional local `gtcrn_simple.onnx` model.
pub const ENV_GTCRN_MODEL_PATH: &str = "PONY_AUDIO_GTCRN_MODEL_PATH";

/// Requested audio denoiser backend (backend-only config, controllable via
/// `PONY_AUDIO_DENOISER_BACKEND` env var or `AppSettings::denoiser_backend`).
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default, Type)]
#[serde(rename_all = "snake_case")]
pub enum DenoiserBackend {
    /// Automatic selection: GTCRN if a local model is present, otherwise
    /// RNNoise + L4 spectral near-field post-suppressor cascade.
    #[default]
    Auto,
    /// Native 16 kHz neural denoiser (GTCRN via ONNX), with graceful fallback
    /// to RNNoise if the model file is unavailable.
    Gtcrn,
    /// 48 kHz RNNoise (`nnnoiseless`) + L4 spectral near-field cascade.
    Rnnoise,
    /// Zero-allocation 16 kHz STFT Ephraim-Malah Wiener suppressor (L4) only.
    SpectralL4,
    /// Bypass all denoising and spectral suppression.
    None,
}

impl DenoiserBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gtcrn => "gtcrn",
            Self::Rnnoise => "rnnoise",
            Self::SpectralL4 => "spectral_l4",
            Self::None => "none",
        }
    }

    pub fn parse_override(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "gtcrn" => Some(Self::Gtcrn),
            "rnnoise" => Some(Self::Rnnoise),
            "spectral_l4" | "spectral" | "l4" => Some(Self::SpectralL4),
            "none" | "off" | "disabled" => Some(Self::None),
            _ => None,
        }
    }
}

/// Concrete denoiser backend actually running for a recording session after
/// `Auto` resolution and any fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ActiveDenoiserBackend {
    Gtcrn,
    Rnnoise,
    SpectralL4,
    #[default]
    None,
}

impl ActiveDenoiserBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gtcrn => "gtcrn",
            Self::Rnnoise => "rnnoise",
            Self::SpectralL4 => "spectral_l4",
            Self::None => "none",
        }
    }
}

/// Per-recording denoiser telemetry surfaced to Langfuse / OTEL spans.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct DenoiserTelemetry {
    pub requested_backend: DenoiserBackend,
    pub active_backend: ActiveDenoiserBackend,
    pub spectral_suppressor_active: bool,
    pub clean_mic_bypass_active: bool,
    pub denoiser_ms: u64,
    pub noise_attenuation_db: Option<f32>,
}

#[inline]
fn sanitize_sample(raw: f32) -> f32 {
    if raw.is_finite() {
        raw.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Real-time 16 kHz mono noise suppressor backed by RNNoise (`nnnoiseless`).
///
/// Internally upsamples 16 kHz -> 48 kHz (exact 3x ratio), processes 10 ms
/// (480-sample) frames with RNNoise, and downsamples back to 16 kHz.
/// Algorithmic buffering latency is at most 10 ms (160 samples).
pub struct RealtimeDenoiser {
    state: Box<DenoiseState<'static>>,
    pending_16k: Vec<f32>,
    noise_pending_16k: Vec<f32>,
    noise_discard_buf: Vec<f32>,
    last_sample: f32,
    last_noise_sample: f32,
    speech_primed: bool,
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
            noise_pending_16k: Vec::with_capacity(INPUT_FRAME_SAMPLES * 4),
            noise_discard_buf: Vec::with_capacity(INPUT_FRAME_SAMPLES * 4),
            last_sample: 0.0,
            last_noise_sample: 0.0,
            speech_primed: false,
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

        if !self.speech_primed {
            self.last_sample = sanitize_sample(self.pending_16k[0]);
            self.speech_primed = true;
        }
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

    /// Warm RNNoise's internal GRU noise-floor estimate on non-speech frames
    /// without emitting audio downstream or polluting `pending_16k`.
    pub fn observe_noise(&mut self, input_16k: &[f32]) {
        let mut scratch = std::mem::take(&mut self.noise_discard_buf);
        scratch.clear();
        let _ = self.observe_noise_into(input_16k, &mut scratch);
        scratch.clear();
        self.noise_discard_buf = scratch;
    }

    /// Warm RNNoise on non-speech frames and append the post-RNNoise 16 kHz
    /// noise samples into `denoised_out` (used for domain-matched L4 noise PSD
    /// estimation and noise attenuation telemetry).
    ///
    /// Returns `(raw_energy_sq, consumed_samples)` for the exact full frames
    /// processed so input/output attenuation ratios remain 1:1 sample-aligned.
    pub fn observe_noise_into(
        &mut self,
        input_16k: &[f32],
        denoised_out: &mut Vec<f32>,
    ) -> (f64, usize) {
        if input_16k.is_empty() {
            return (0.0, 0);
        }
        self.noise_pending_16k.extend_from_slice(input_16k);
        let full_frames = self.noise_pending_16k.len() / INPUT_FRAME_SAMPLES;
        if full_frames == 0 {
            return (0.0, 0);
        }
        let consume = full_frames * INPUT_FRAME_SAMPLES;
        denoised_out.reserve(consume);

        let mut raw_energy_sq = 0.0_f64;
        for &s in &self.noise_pending_16k[..consume] {
            let clean = sanitize_sample(s) as f64;
            raw_energy_sq += clean * clean;
        }

        let mut frame_16k = [0.0_f32; INPUT_FRAME_SAMPLES];
        let mut in_48k = [0.0_f32; RNNOISE_FRAME_SAMPLES];
        let mut out_48k = [0.0_f32; RNNOISE_FRAME_SAMPLES];
        let saved_speech_last = self.last_sample;
        self.last_sample = self.last_noise_sample;
        for frame_idx in 0..full_frames {
            let start = frame_idx * INPUT_FRAME_SAMPLES;
            frame_16k.copy_from_slice(&self.noise_pending_16k[start..start + INPUT_FRAME_SAMPLES]);
            self.process_one_frame(
                &frame_16k,
                &mut in_48k,
                &mut out_48k,
                denoised_out,
                INPUT_FRAME_SAMPLES,
            );
        }
        self.last_noise_sample = self.last_sample;
        self.last_sample = saved_speech_last;
        self.noise_pending_16k.drain(..consume);
        (raw_energy_sq, consume)
    }

    /// Clear buffered noise remainder when transitioning into speech so stale
    /// pre-speech noise samples are never spliced onto post-speech noise.
    pub fn reset_noise_pending(&mut self) {
        self.noise_pending_16k.clear();
        self.speech_primed = false;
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
        self.speech_primed = false;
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
            let curr = sanitize_sample(raw);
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

type TractRunnableModel =
    SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

static GTCRN_PLAN_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<TractRunnableModel>>>> =
    OnceLock::new();

fn load_cached_gtcrn_plan(model_path: &Path) -> Result<Arc<TractRunnableModel>> {
    let cache = GTCRN_PLAN_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(plan) = guard.get(model_path) {
            return Ok(Arc::clone(plan));
        }
    }
    let plan = tract_onnx::onnx()
        .model_for_path(model_path)
        .with_context(|| format!("Failed to parse GTCRN ONNX model {:?}", model_path))?
        .into_optimized()
        .context("Failed to optimize GTCRN ONNX graph")?
        .into_runnable()
        .context("Failed to compile runnable GTCRN plan")?;
    let plan = Arc::new(plan);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(model_path.to_path_buf(), Arc::clone(&plan));
    }
    Ok(plan)
}

/// Native 16 kHz neural speech enhancement denoiser backed by `gtcrn_simple.onnx`
/// via `tract-onnx` (512-point sqrt-Hann STFT, 256-sample / 16 ms hop, 50% COLA overlap).
pub struct GtcrnDenoiser {
    plan: Arc<TractRunnableModel>,
    fft_forward: Arc<dyn Fft<f32>>,
    fft_inverse: Arc<dyn Fft<f32>>,
    window: [f32; GTCRN_FFT_LEN],
    fft_buf: Vec<Complex32>,
    fft_scratch: Vec<Complex32>,
    speech_analysis_buf: [f32; GTCRN_FFT_LEN],
    noise_analysis_buf: [f32; GTCRN_FFT_LEN],
    ola_buf: [f32; GTCRN_HOP_LEN],
    noise_ola_buf: [f32; GTCRN_HOP_LEN],
    pending_speech: Vec<f32>,
    pending_noise: Vec<f32>,
    conv_cache: Tensor,
    tra_cache: Tensor,
    inter_cache: Tensor,
    priming_remaining: usize,
    noise_primed: bool,
    prev_noise_hop_energy_sq: f64,
    total_speech_in: usize,
    total_speech_out: usize,
}

impl GtcrnDenoiser {
    /// Resolve an available GTCRN ONNX model path from an explicit hint or
    /// `PONY_AUDIO_GTCRN_MODEL_PATH`.
    pub fn resolve_model_path(explicit: Option<&Path>) -> Option<PathBuf> {
        if let Some(path) = explicit {
            if path.is_file() {
                return Some(path.to_path_buf());
            }
        }
        if let Ok(env_path) = std::env::var(ENV_GTCRN_MODEL_PATH) {
            let path = PathBuf::from(env_path.trim());
            if path.is_file() {
                return Some(path);
            }
        }
        None
    }

    pub fn load(model_path: &Path) -> Result<Self> {
        let plan = load_cached_gtcrn_plan(model_path)?;
        let mut planner = FftPlanner::<f32>::new();
        let fft_forward = planner.plan_fft_forward(GTCRN_FFT_LEN);
        let fft_inverse = planner.plan_fft_inverse(GTCRN_FFT_LEN);
        let scratch_len = fft_forward
            .get_inplace_scratch_len()
            .max(fft_inverse.get_inplace_scratch_len());

        // Periodic sqrt-Hann window: w[n]^2 + w[n + N/2]^2 == 1.0 identically (exact COLA).
        let mut window = [0.0_f32; GTCRN_FFT_LEN];
        for (i, slot) in window.iter_mut().enumerate() {
            let hann =
                0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / GTCRN_FFT_LEN as f32).cos());
            *slot = hann.max(0.0).sqrt();
        }

        Ok(Self {
            plan,
            fft_forward,
            fft_inverse,
            window,
            fft_buf: vec![Complex32::new(0.0, 0.0); GTCRN_FFT_LEN],
            fft_scratch: vec![Complex32::new(0.0, 0.0); scratch_len],
            speech_analysis_buf: [0.0; GTCRN_FFT_LEN],
            noise_analysis_buf: [0.0; GTCRN_FFT_LEN],
            ola_buf: [0.0; GTCRN_HOP_LEN],
            noise_ola_buf: [0.0; GTCRN_HOP_LEN],
            pending_speech: Vec::with_capacity(GTCRN_FFT_LEN * 4),
            pending_noise: Vec::with_capacity(GTCRN_FFT_LEN * 4),
            conv_cache: tract_ndarray::Array5::<f32>::zeros((2, 1, 16, 16, 33)).into(),
            tra_cache: tract_ndarray::Array5::<f32>::zeros((2, 3, 1, 1, 16)).into(),
            inter_cache: tract_ndarray::Array4::<f32>::zeros((2, 1, 33, 16)).into(),
            priming_remaining: GTCRN_HOP_LEN,
            noise_primed: false,
            prev_noise_hop_energy_sq: 0.0,
            total_speech_in: 0,
            total_speech_out: 0,
        })
    }

    pub fn process(&mut self, input_16k: &[f32], output: &mut Vec<f32>) {
        if input_16k.is_empty() {
            return;
        }
        self.total_speech_in += input_16k.len();
        self.pending_speech
            .extend(input_16k.iter().map(|&s| sanitize_sample(s)));
        while self.pending_speech.len() >= GTCRN_HOP_LEN {
            self.speech_analysis_buf
                .copy_within(GTCRN_HOP_LEN..GTCRN_FFT_LEN, 0);
            self.speech_analysis_buf[GTCRN_HOP_LEN..GTCRN_FFT_LEN]
                .copy_from_slice(&self.pending_speech[..GTCRN_HOP_LEN]);
            self.pending_speech.drain(..GTCRN_HOP_LEN);
            self.process_one_hop(true, output, usize::MAX);
        }
    }

    pub fn observe_noise_into(
        &mut self,
        input_16k: &[f32],
        denoised_out: &mut Vec<f32>,
    ) -> (f64, usize) {
        if input_16k.is_empty() {
            return (0.0, 0);
        }
        self.pending_noise
            .extend(input_16k.iter().map(|&s| sanitize_sample(s)));
        let mut raw_energy_sq = 0.0_f64;
        let mut consumed = 0usize;
        let mut discard = Vec::new();
        while self.pending_noise.len() >= GTCRN_HOP_LEN {
            self.noise_analysis_buf
                .copy_within(GTCRN_HOP_LEN..GTCRN_FFT_LEN, 0);
            self.noise_analysis_buf[GTCRN_HOP_LEN..GTCRN_FFT_LEN]
                .copy_from_slice(&self.pending_noise[..GTCRN_HOP_LEN]);
            let hop_energy_sq: f64 = self.pending_noise[..GTCRN_HOP_LEN]
                .iter()
                .map(|&s| {
                    let v = s as f64;
                    v * v
                })
                .sum();
            self.pending_noise.drain(..GTCRN_HOP_LEN);
            if !self.noise_primed {
                self.noise_primed = true;
                // Prime the OLA tail (`noise_ola_buf`) with hop 0 without emitting
                // the half-zero prefix, and store hop 0's energy so hop 1 aligns 1:1.
                self.process_one_hop(false, &mut discard, 0);
                self.prev_noise_hop_energy_sq = hop_energy_sq;
                continue;
            }
            let before = denoised_out.len();
            self.process_one_hop(false, denoised_out, usize::MAX);
            let emitted = denoised_out.len().saturating_sub(before);
            if emitted == GTCRN_HOP_LEN {
                raw_energy_sq += self.prev_noise_hop_energy_sq;
                consumed += emitted;
            }
            self.prev_noise_hop_energy_sq = hop_energy_sq;
        }
        (raw_energy_sq, consumed)
    }

    pub fn reset_noise_pending(&mut self) {
        self.pending_noise.clear();
        self.noise_analysis_buf.fill(0.0);
        self.noise_ola_buf.fill(0.0);
        self.noise_primed = false;
        self.prev_noise_hop_energy_sq = 0.0;
    }

    pub fn flush(&mut self, output: &mut Vec<f32>) {
        let remaining_to_emit = self.total_speech_in.saturating_sub(self.total_speech_out);
        if remaining_to_emit == 0 {
            self.reset_speech_ola();
            return;
        }
        let partial = self.pending_speech.len();
        let pad_to_hop = if partial == 0 {
            0
        } else {
            GTCRN_HOP_LEN - (partial % GTCRN_HOP_LEN)
        };
        let total_pad = pad_to_hop + GTCRN_HOP_LEN;
        self.pending_speech
            .resize(self.pending_speech.len() + total_pad, 0.0);

        let mut budget = remaining_to_emit;
        while self.pending_speech.len() >= GTCRN_HOP_LEN && budget > 0 {
            self.speech_analysis_buf
                .copy_within(GTCRN_HOP_LEN..GTCRN_FFT_LEN, 0);
            self.speech_analysis_buf[GTCRN_HOP_LEN..GTCRN_FFT_LEN]
                .copy_from_slice(&self.pending_speech[..GTCRN_HOP_LEN]);
            self.pending_speech.drain(..GTCRN_HOP_LEN);
            let emitted = self.process_one_hop(true, output, budget);
            budget = budget.saturating_sub(emitted);
        }
        self.reset_speech_ola();
    }

    fn reset_speech_ola(&mut self) {
        self.pending_speech.clear();
        self.speech_analysis_buf.fill(0.0);
        self.ola_buf.fill(0.0);
        self.priming_remaining = GTCRN_HOP_LEN;
        self.total_speech_in = 0;
        self.total_speech_out = 0;
    }

    fn process_one_hop(&mut self, is_speech: bool, output: &mut Vec<f32>, budget: usize) -> usize {
        let analysis = if is_speech {
            &self.speech_analysis_buf
        } else {
            &self.noise_analysis_buf
        };
        for ((slot, &sample), &win) in self
            .fft_buf
            .iter_mut()
            .zip(analysis.iter())
            .zip(self.window.iter())
        {
            *slot = Complex32::new(sample * win, 0.0);
        }
        self.fft_forward
            .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);

        let mut mix = tract_ndarray::Array4::<f32>::zeros((1, GTCRN_NUM_BINS, 1, 2));
        for k in 0..GTCRN_NUM_BINS {
            mix[[0, k, 0, 0]] = self.fft_buf[k].re;
            mix[[0, k, 0, 1]] = self.fft_buf[k].im;
        }
        let mix_tensor: Tensor = mix.into();
        let conv_in = std::mem::replace(
            &mut self.conv_cache,
            tract_ndarray::Array5::<f32>::zeros((2, 1, 16, 16, 33)).into(),
        );
        let tra_in = std::mem::replace(
            &mut self.tra_cache,
            tract_ndarray::Array5::<f32>::zeros((2, 3, 1, 1, 16)).into(),
        );
        let inter_in = std::mem::replace(
            &mut self.inter_cache,
            tract_ndarray::Array4::<f32>::zeros((2, 1, 33, 16)).into(),
        );

        let run_result = self.plan.run(tvec!(
            mix_tensor.into(),
            conv_in.into(),
            tra_in.into(),
            inter_in.into()
        ));

        match run_result {
            Ok(outputs) => {
                if outputs.len() >= 4 {
                    if let Ok(enh) = outputs[0].to_array_view::<f32>() {
                        if enh.shape() == [1, GTCRN_NUM_BINS, 1, 2] {
                            for k in 0..GTCRN_NUM_BINS {
                                let re = enh[[0, k, 0, 0]];
                                let im = enh[[0, k, 0, 1]];
                                let c = Complex32::new(
                                    if re.is_finite() { re } else { 0.0 },
                                    if im.is_finite() { im } else { 0.0 },
                                );
                                self.fft_buf[k] = c;
                                if k > 0 && k < GTCRN_FFT_LEN / 2 {
                                    self.fft_buf[GTCRN_FFT_LEN - k] = c.conj();
                                }
                            }
                        } else {
                            warn!(
                                "GTCRN output shape mismatch: expected [1, {}, 1, 2], got {:?}; passing hop through",
                                GTCRN_NUM_BINS,
                                enh.shape()
                            );
                        }
                    }
                    self.conv_cache = outputs[1].clone().into_tensor();
                    self.tra_cache = outputs[2].clone().into_tensor();
                    self.inter_cache = outputs[3].clone().into_tensor();
                }
            }
            Err(err) => {
                // On unexpected inference error, fall back to unmodified spectrum
                // for this hop so audio never drops or panics.
                warn!("GTCRN frame inference failed; passing hop through: {err}");
            }
        }

        self.fft_inverse
            .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);
        let inv_n = 1.0 / GTCRN_FFT_LEN as f32;

        let ola = if is_speech {
            &mut self.ola_buf
        } else {
            &mut self.noise_ola_buf
        };
        let mut emitted = 0usize;
        for (i, ola_slot) in ola.iter_mut().enumerate() {
            let sample = (*ola_slot + self.fft_buf[i].re * inv_n * self.window[i]).clamp(-1.0, 1.0);
            *ola_slot = self.fft_buf[i + GTCRN_HOP_LEN].re * inv_n * self.window[i + GTCRN_HOP_LEN];
            if is_speech {
                if self.priming_remaining > 0 {
                    self.priming_remaining -= 1;
                    continue;
                }
                if emitted < budget {
                    output.push(if sample.is_finite() { sample } else { 0.0 });
                    self.total_speech_out += 1;
                    emitted += 1;
                }
            } else if emitted < budget {
                output.push(if sample.is_finite() { sample } else { 0.0 });
                emitted += 1;
            }
        }
        emitted
    }
}

enum PrimaryDenoiser {
    Rnnoise(RealtimeDenoiser),
    Gtcrn(Box<GtcrnDenoiser>),
}

impl PrimaryDenoiser {
    fn process(&mut self, input_16k: &[f32], output: &mut Vec<f32>) {
        match self {
            Self::Rnnoise(d) => d.process(input_16k, output),
            Self::Gtcrn(d) => d.process(input_16k, output),
        }
    }

    fn observe_noise_into(
        &mut self,
        input_16k: &[f32],
        denoised_out: &mut Vec<f32>,
    ) -> (f64, usize) {
        match self {
            Self::Rnnoise(d) => d.observe_noise_into(input_16k, denoised_out),
            Self::Gtcrn(d) => d.observe_noise_into(input_16k, denoised_out),
        }
    }

    fn reset_noise_pending(&mut self) {
        match self {
            Self::Rnnoise(d) => d.reset_noise_pending(),
            Self::Gtcrn(d) => d.reset_noise_pending(),
        }
    }

    fn flush(&mut self, output: &mut Vec<f32>) {
        match self {
            Self::Rnnoise(d) => d.flush(output),
            Self::Gtcrn(d) => d.flush(output),
        }
    }
}

/// Unified speech-path denoising pipeline combining a primary broadband denoiser
/// (`GTCRN` or `RNNoise`) with the Stage-4 near-field spectral Wiener suppressor
/// (`SpectralNearFieldSuppressor`) in a domain-matched cascade.
pub struct SpeechDenoiserPipeline {
    requested_backend: DenoiserBackend,
    active_backend: ActiveDenoiserBackend,
    primary: Option<PrimaryDenoiser>,
    spectral_l4: Option<SpectralNearFieldSuppressor>,
    /// True when `DenoiserBackend::Auto` fell back to RNNoise + L4 without
    /// GTCRN. On clean/high-SNR desktop microphones (`AmbientRegime::Quiet`),
    /// RNNoise smears 3–8 kHz consonants and degrades ASR accuracy, so `Auto`
    /// bypasses RNNoise+L4 until ambient noise rises to `Moderate`/`Noisy`.
    auto_clean_bypass_enabled: bool,
    current_regime: AmbientRegime,
    /// Tracks whether `primary`/`spectral_l4` currently hold buffered speech
    /// samples so a mid-utterance regime drop back to `Quiet` stays engaged
    /// until `flush()` drains them (preserving strict 1:1 sample order/count).
    has_buffered_speech_state: bool,
    mid_buf: Vec<f32>,
    noise_mid_buf: Vec<f32>,
    total_process_nanos: u64,
    noise_in_energy_sq: f64,
    noise_out_energy_sq: f64,
    noise_measured_samples: usize,
}

impl SpeechDenoiserPipeline {
    pub fn new(
        requested_backend: DenoiserBackend,
        near_field_config: Option<NearFieldGateConfig>,
        vad_enabled: bool,
        gtcrn_model_path: Option<&Path>,
        buf_capacity: usize,
    ) -> Self {
        let make_l4 = || {
            (vad_enabled)
                .then_some(near_field_config)
                .flatten()
                .map(|cfg| SpectralNearFieldSuppressor::new(cfg.sensitivity))
        };

        let (primary, spectral_l4, active_backend) = match requested_backend {
            DenoiserBackend::None => (None, None, ActiveDenoiserBackend::None),
            DenoiserBackend::SpectralL4 => {
                let l4 = make_l4();
                let active = if l4.is_some() {
                    ActiveDenoiserBackend::SpectralL4
                } else {
                    ActiveDenoiserBackend::None
                };
                (None, l4, active)
            }
            DenoiserBackend::Rnnoise => (
                Some(PrimaryDenoiser::Rnnoise(RealtimeDenoiser::new())),
                make_l4(),
                ActiveDenoiserBackend::Rnnoise,
            ),
            DenoiserBackend::Gtcrn => {
                if let Some(path) = GtcrnDenoiser::resolve_model_path(gtcrn_model_path) {
                    match GtcrnDenoiser::load(&path) {
                        Ok(gtcrn) => (
                            Some(PrimaryDenoiser::Gtcrn(Box::new(gtcrn))),
                            make_l4(),
                            ActiveDenoiserBackend::Gtcrn,
                        ),
                        Err(err) => {
                            warn!(
                                "Failed to load GTCRN model at {:?} ({err}); falling back to RNNoise",
                                path
                            );
                            (
                                Some(PrimaryDenoiser::Rnnoise(RealtimeDenoiser::new())),
                                make_l4(),
                                ActiveDenoiserBackend::Rnnoise,
                            )
                        }
                    }
                } else {
                    warn!(
                        "GTCRN denoiser requested but no model file found (set {}); falling back to RNNoise",
                        ENV_GTCRN_MODEL_PATH
                    );
                    (
                        Some(PrimaryDenoiser::Rnnoise(RealtimeDenoiser::new())),
                        make_l4(),
                        ActiveDenoiserBackend::Rnnoise,
                    )
                }
            }
            DenoiserBackend::Auto => {
                if let Some(path) = GtcrnDenoiser::resolve_model_path(gtcrn_model_path) {
                    match GtcrnDenoiser::load(&path) {
                        Ok(gtcrn) => (
                            Some(PrimaryDenoiser::Gtcrn(Box::new(gtcrn))),
                            make_l4(),
                            ActiveDenoiserBackend::Gtcrn,
                        ),
                        Err(err) => {
                            warn!(
                                "Auto denoiser: GTCRN load failed at {:?} ({err}); using RNNoise + L4",
                                path
                            );
                            (
                                Some(PrimaryDenoiser::Rnnoise(RealtimeDenoiser::new())),
                                make_l4(),
                                ActiveDenoiserBackend::Rnnoise,
                            )
                        }
                    }
                } else {
                    (
                        Some(PrimaryDenoiser::Rnnoise(RealtimeDenoiser::new())),
                        make_l4(),
                        ActiveDenoiserBackend::Rnnoise,
                    )
                }
            }
        };

        let needs_mid = primary.is_some() && spectral_l4.is_some();
        let needs_noise_mid = primary.is_some();
        let auto_clean_bypass_enabled = requested_backend == DenoiserBackend::Auto
            && active_backend == ActiveDenoiserBackend::Rnnoise;
        Self {
            requested_backend,
            active_backend,
            primary,
            spectral_l4,
            auto_clean_bypass_enabled,
            current_regime: AmbientRegime::Quiet,
            has_buffered_speech_state: false,
            mid_buf: if needs_mid {
                Vec::with_capacity(buf_capacity)
            } else {
                Vec::new()
            },
            noise_mid_buf: if needs_noise_mid {
                Vec::with_capacity(buf_capacity.max(INPUT_FRAME_SAMPLES * 4))
            } else {
                Vec::new()
            },
            total_process_nanos: 0,
            noise_in_energy_sq: 0.0,
            noise_out_energy_sq: 0.0,
            noise_measured_samples: 0,
        }
    }

    pub fn is_active(&self) -> bool {
        self.primary.is_some() || self.spectral_l4.is_some()
    }

    pub fn active_backend(&self) -> ActiveDenoiserBackend {
        self.active_backend
    }

    pub fn spectral_suppressor_active(&self) -> bool {
        self.spectral_l4.is_some()
    }

    pub fn set_gain_floor_for_regime(&mut self, regime: AmbientRegime) {
        self.current_regime = regime;
        if let Some(sup) = self.spectral_l4.as_mut() {
            sup.set_gain_floor_for_regime(regime);
        }
    }

    /// Returns `true` when `DenoiserBackend::Auto` is bypassing RNNoise + L4
    /// on a clean/quiet microphone to preserve 3–8 kHz consonant clarity.
    pub fn is_clean_mic_bypass_active(&self) -> bool {
        self.auto_clean_bypass_enabled
            && self.current_regime == AmbientRegime::Quiet
            && !self.has_buffered_speech_state
    }

    pub fn reset_noise_pending(&mut self) {
        if let Some(primary) = self.primary.as_mut() {
            primary.reset_noise_pending();
        }
        if let Some(sup) = self.spectral_l4.as_mut() {
            sup.reset_noise_pending();
        }
    }

    /// Process accepted speech samples through the active cascade, appending
    /// denoised samples to `output`.
    pub fn process_speech(&mut self, input_16k: &[f32], output: &mut Vec<f32>) {
        if input_16k.is_empty() {
            return;
        }
        if !self.is_active() || self.is_clean_mic_bypass_active() {
            output.extend_from_slice(input_16k);
            return;
        }
        self.has_buffered_speech_state = true;
        let started = Instant::now();
        match (&mut self.primary, &mut self.spectral_l4) {
            (Some(primary), Some(l4)) => {
                self.mid_buf.clear();
                primary.process(input_16k, &mut self.mid_buf);
                if !self.mid_buf.is_empty() {
                    l4.process_speech(&self.mid_buf, output);
                }
            }
            (Some(primary), None) => {
                primary.process(input_16k, output);
            }
            (None, Some(l4)) => {
                l4.process_speech(input_16k, output);
            }
            (None, None) => {
                output.extend_from_slice(input_16k);
            }
        }
        self.total_process_nanos = self
            .total_process_nanos
            .saturating_add(started.elapsed().as_nanos().min(u64::MAX as u128) as u64);
    }

    /// Warm noise estimators on confirmed non-speech / far-field-rejected frames.
    /// When both primary denoiser and L4 are active, L4 observes the post-primary
    /// noise residual so it learns far-field chatter that survived broadband
    /// denoising without double-suppressing stationary noise.
    pub fn observe_noise(&mut self, input_16k: &[f32]) {
        if input_16k.is_empty() || !self.is_active() || self.is_clean_mic_bypass_active() {
            return;
        }
        let started = Instant::now();
        match (&mut self.primary, &mut self.spectral_l4) {
            (Some(primary), l4_opt) => {
                self.noise_mid_buf.clear();
                let (raw_sq, consumed) =
                    primary.observe_noise_into(input_16k, &mut self.noise_mid_buf);
                if consumed > 0 && self.noise_mid_buf.len() == consumed {
                    let out_sq: f64 = self
                        .noise_mid_buf
                        .iter()
                        .map(|&s| {
                            let v = sanitize_sample(s) as f64;
                            v * v
                        })
                        .sum();
                    self.noise_in_energy_sq += raw_sq;
                    self.noise_out_energy_sq += out_sq;
                    self.noise_measured_samples =
                        self.noise_measured_samples.saturating_add(consumed);
                }
                if let Some(l4) = l4_opt {
                    if !self.noise_mid_buf.is_empty() {
                        l4.observe_noise(&self.noise_mid_buf);
                    }
                }
            }
            (None, Some(l4)) => {
                l4.observe_noise(input_16k);
            }
            (None, None) => {}
        }
        self.total_process_nanos = self
            .total_process_nanos
            .saturating_add(started.elapsed().as_nanos().min(u64::MAX as u128) as u64);
    }

    /// Flush all buffered speech tails across primary + L4 so exact 1:1 sample
    /// count is preserved at utterance boundaries and recording stop.
    pub fn flush(&mut self, output: &mut Vec<f32>) {
        if !self.is_active() || !self.has_buffered_speech_state {
            return;
        }
        let started = Instant::now();
        match (&mut self.primary, &mut self.spectral_l4) {
            (Some(primary), Some(l4)) => {
                self.mid_buf.clear();
                primary.flush(&mut self.mid_buf);
                if !self.mid_buf.is_empty() {
                    l4.process_speech(&self.mid_buf, output);
                }
                l4.flush(output);
            }
            (Some(primary), None) => {
                primary.flush(output);
            }
            (None, Some(l4)) => {
                l4.flush(output);
            }
            (None, None) => {}
        }
        self.has_buffered_speech_state = false;
        self.total_process_nanos = self
            .total_process_nanos
            .saturating_add(started.elapsed().as_nanos().min(u64::MAX as u128) as u64);
    }

    pub fn telemetry(&self) -> DenoiserTelemetry {
        let noise_attenuation_db = if self.noise_measured_samples >= MIN_ATTENUATION_NOISE_SAMPLES
            && self.noise_in_energy_sq > 1e-10 * self.noise_measured_samples as f64
        {
            let ratio = self.noise_in_energy_sq / self.noise_out_energy_sq.max(1e-12);
            let db = (10.0 * ratio.log10()).clamp(-12.0, 60.0) as f32;
            db.is_finite().then_some(db)
        } else {
            None
        };
        DenoiserTelemetry {
            requested_backend: self.requested_backend,
            active_backend: self.active_backend,
            spectral_suppressor_active: self.spectral_l4.is_some(),
            clean_mic_bypass_active: self.is_clean_mic_bypass_active(),
            denoiser_ms: self.total_process_nanos / 1_000_000,
            noise_attenuation_db,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_toolkit::audio::NearFieldSensitivity;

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

    #[test]
    fn hybrid_pipeline_enables_both_rnnoise_and_l4_and_preserves_sample_count() {
        let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Auto, 0.08, 512);
        let mut pipeline =
            SpeechDenoiserPipeline::new(DenoiserBackend::Rnnoise, Some(cfg), true, None, 2048);
        assert_eq!(pipeline.active_backend(), ActiveDenoiserBackend::Rnnoise);
        assert!(pipeline.spectral_suppressor_active());

        // Feed stationary noise to warm both RNNoise and L4 and measure attenuation
        let mut seed: u32 = 0xCAFE_BABE;
        let noise: Vec<f32> = (0..8_192)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * 0.06
            })
            .collect();
        for chunk in noise.chunks(512) {
            pipeline.observe_noise(chunk);
        }

        // Transition to speech across non-aligned chunks and flush
        pipeline.reset_noise_pending();
        pipeline.set_gain_floor_for_regime(AmbientRegime::Noisy);
        let total = 512 * 7 + 37;
        let speech: Vec<f32> = (0..total)
            .map(|i| ((i as f32) * 320.0 * 2.0 * std::f32::consts::PI / 16_000.0).sin() * 0.25)
            .collect();
        let mut out = Vec::new();
        for chunk in speech.chunks(512) {
            pipeline.process_speech(chunk, &mut out);
        }
        pipeline.flush(&mut out);

        assert_eq!(out.len(), total);
        assert!(out
            .iter()
            .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));

        let tel = pipeline.telemetry();
        assert_eq!(tel.requested_backend, DenoiserBackend::Rnnoise);
        assert_eq!(tel.active_backend, ActiveDenoiserBackend::Rnnoise);
        assert!(tel.spectral_suppressor_active);
        assert!(
            tel.noise_attenuation_db.is_some_and(|db| db > 3.0),
            "expected positive noise attenuation telemetry, got {:?}",
            tel.noise_attenuation_db
        );
    }

    #[test]
    fn gtcrn_backend_falls_back_gracefully_to_rnnoise_when_model_missing() {
        let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Auto, 0.08, 512);
        let missing = Path::new("/nonexistent/gtcrn_simple.onnx");
        let pipeline = SpeechDenoiserPipeline::new(
            DenoiserBackend::Gtcrn,
            Some(cfg),
            true,
            Some(missing),
            1024,
        );
        assert_eq!(pipeline.active_backend(), ActiveDenoiserBackend::Rnnoise);
        assert!(pipeline.spectral_suppressor_active());
    }

    #[test]
    fn spectral_l4_and_none_backends_route_cleanly() {
        let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Balanced, 0.08, 512);

        let l4_only =
            SpeechDenoiserPipeline::new(DenoiserBackend::SpectralL4, Some(cfg), true, None, 1024);
        assert_eq!(l4_only.active_backend(), ActiveDenoiserBackend::SpectralL4);
        assert!(l4_only.spectral_suppressor_active());

        let bypassed =
            SpeechDenoiserPipeline::new(DenoiserBackend::None, Some(cfg), true, None, 1024);
        assert_eq!(bypassed.active_backend(), ActiveDenoiserBackend::None);
        assert!(!bypassed.spectral_suppressor_active());
        assert!(!bypassed.is_active());
    }

    #[test]
    fn auto_backend_bypasses_rnnoise_on_quiet_mic_and_engages_on_noisy_regime() {
        let cfg = NearFieldGateConfig::new(NearFieldSensitivity::Auto, 0.08, 512);
        let missing = Path::new("/nonexistent/gtcrn_simple.onnx");
        let mut pipeline = SpeechDenoiserPipeline::new(
            DenoiserBackend::Auto,
            Some(cfg),
            true,
            Some(missing),
            2048,
        );
        assert!(pipeline.is_clean_mic_bypass_active());

        // Quiet desktop mic: speech passes through bit-exact with 1:1 count,
        // and observe_noise is skipped to save CPU and keep denoiser_ms at 0.
        let quiet_noise = vec![0.001_f32; 1_024];
        pipeline.observe_noise(&quiet_noise);
        let clean_speech: Vec<f32> = (0..1_097)
            .map(|i| ((i as f32) * 440.0 * 2.0 * std::f32::consts::PI / 16_000.0).sin() * 0.25)
            .collect();
        let mut clean_out = Vec::new();
        for chunk in clean_speech.chunks(512) {
            pipeline.process_speech(chunk, &mut clean_out);
        }
        pipeline.flush(&mut clean_out);
        assert_eq!(clean_out, clean_speech);
        let quiet_tel = pipeline.telemetry();
        assert!(quiet_tel.clean_mic_bypass_active);
        assert_eq!(quiet_tel.denoiser_ms, 0);
        assert!(quiet_tel.noise_attenuation_db.is_none());

        // Ambient noise escalates: pipeline engages RNNoise+L4 and stays engaged
        // across mid-utterance regime changes until flush() drains buffers.
        pipeline.set_gain_floor_for_regime(AmbientRegime::Noisy);
        assert!(!pipeline.is_clean_mic_bypass_active());

        let mut noisy_out = Vec::new();
        pipeline.process_speech(&clean_speech[..512], &mut noisy_out);
        pipeline.set_gain_floor_for_regime(AmbientRegime::Quiet);
        // Must stay engaged until flush() so sample order & count remain 1:1.
        assert!(!pipeline.is_clean_mic_bypass_active());
        pipeline.process_speech(&clean_speech[512..], &mut noisy_out);
        pipeline.flush(&mut noisy_out);
        assert_eq!(noisy_out.len(), clean_speech.len());
        assert!(noisy_out
            .iter()
            .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));

        // After flush() drains state, Quiet regime restores clean-mic bypass.
        assert!(pipeline.is_clean_mic_bypass_active());
    }
}
