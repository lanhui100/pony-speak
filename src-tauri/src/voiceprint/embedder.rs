//! Speaker embedding backend abstraction and pure-Rust `tract-onnx` implementation.
//!
//! All upper-layer voiceprint logic (enrollment, multi-template scoring,
//! dual-threshold gating, segment filtering) depends strictly on the
//! [`SpeakerEmbedder`] trait so the underlying inference engine can be swapped
//! cleanly (e.g. to a future native `transcribe-cpp` GGUF speaker role) without
//! changing any product code.

use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use log::info;
use tract_onnx::prelude::*;

use crate::audio_toolkit::fbank::{extract_fbank_80_cmn, FBANK_NUM_MELS};

/// Canonical model identifier stored in voiceprint profiles to detect model
/// mismatches if a user upgrades to a different embedding architecture.
pub const VOICEPRINT_MODEL_ID: &str = "wespeaker-zh-cnceleb-resnet34";
/// Local filename under `<app_data_dir>/models/voiceprint/`.
pub const VOICEPRINT_MODEL_FILENAME: &str = "wespeaker_zh_cnceleb_resnet34.onnx";
/// Public Hugging Face download URL (sherpa-onnx official speaker-embedding mirror).
pub const VOICEPRINT_MODEL_URL: &str =
    "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/wespeaker_zh_cnceleb_resnet34.onnx";
/// Expected SHA-256 hex digest of `wespeaker_zh_cnceleb_resnet34.onnx`.
pub const VOICEPRINT_MODEL_SHA256: &str =
    "1a1de78b9c4a5c2d1c652a39edcb664381dc1a7d9ac86eb93dd1a83c8b24a4b4";
/// Exact file size in bytes (used for progress reporting & integrity sanity check).
pub const VOICEPRINT_MODEL_SIZE_BYTES: u64 = 26_534_402;
/// Output embedding dimension of WeSpeaker ResNet34.
pub const VOICEPRINT_EMBEDDING_DIM: usize = 256;

/// Trait implemented by any speaker-embedding backend.
pub trait SpeakerEmbedder: Send {
    /// Extract an L2-normalized speaker embedding vector from 16 kHz mono float32 PCM.
    fn embed(&mut self, pcm_16k: &[f32]) -> Result<Vec<f32>>;

    /// Dimensionality of embeddings produced by this backend.
    fn dim(&self) -> usize;
}

type TractRunnableModel =
    SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

/// Pure-Rust ONNX speaker embedder powered by `tract-onnx` (zero native DLLs).
pub struct TractSpeakerEmbedder {
    plan: TractRunnableModel,
    dim: usize,
}

impl TractSpeakerEmbedder {
    /// Load and optimize an ONNX speaker embedding model from disk.
    pub fn load(model_path: &Path) -> Result<Self> {
        let started = Instant::now();
        let plan = tract_onnx::onnx()
            .model_for_path(model_path)
            .with_context(|| format!("Failed to parse voiceprint ONNX model {:?}", model_path))?
            .into_optimized()
            .context("Failed to optimize voiceprint ONNX graph")?
            .into_runnable()
            .context("Failed to compile runnable voiceprint plan")?;

        let dim = plan
            .model()
            .output_fact(0)
            .ok()
            .and_then(|fact| fact.shape.as_concrete().and_then(|s| s.last().copied()))
            .unwrap_or(VOICEPRINT_EMBEDDING_DIM);

        info!(
            "Loaded voiceprint model {} (dim={}) in {} ms",
            model_path.file_name().unwrap_or_default().to_string_lossy(),
            dim,
            started.elapsed().as_millis()
        );

        Ok(Self { plan, dim })
    }
}

impl SpeakerEmbedder for TractSpeakerEmbedder {
    fn embed(&mut self, pcm_16k: &[f32]) -> Result<Vec<f32>> {
        let (num_frames, features) = extract_fbank_80_cmn(pcm_16k);
        if num_frames == 0 {
            return Err(anyhow!(
                "Audio too short for voiceprint extraction ({} samples)",
                pcm_16k.len()
            ));
        }

        let input =
            tract_ndarray::Array3::from_shape_vec((1, num_frames, FBANK_NUM_MELS), features)
                .context("Failed to construct Fbank tensor")?;
        let tensor: Tensor = input.into();
        let outputs = self
            .plan
            .run(tvec!(tensor.into()))
            .context("Voiceprint ONNX inference failed")?;

        let view = outputs[0]
            .to_array_view::<f32>()
            .context("Unexpected voiceprint output tensor dtype")?;
        let mut embedding: Vec<f32> = view.iter().copied().collect();
        l2_normalize_in_place(&mut embedding)?;
        Ok(embedding)
    }

    fn dim(&self) -> usize {
        self.dim
    }
}

/// Normalize a vector to unit L2 norm in place. Errors on zero/non-finite norm.
pub fn l2_normalize_in_place(vec: &mut [f32]) -> Result<()> {
    if vec.is_empty() {
        return Err(anyhow!("Empty embedding vector"));
    }
    let norm_sq: f64 = vec.iter().map(|&v| (v as f64) * (v as f64)).sum();
    if !norm_sq.is_finite() || norm_sq <= 1e-12 {
        return Err(anyhow!("Degenerate zero or non-finite speaker embedding"));
    }
    let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
    for v in vec.iter_mut() {
        *v *= inv_norm;
    }
    Ok(())
}

/// Cosine similarity between two L2-normalized vectors of equal length.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum();
    (dot as f32).clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_normalize_and_cosine_work() {
        let mut a = vec![3.0_f32, 4.0];
        l2_normalize_in_place(&mut a).unwrap();
        assert!((a[0] - 0.6).abs() < 1e-5);
        assert!((a[1] - 0.8).abs() < 1e-5);
        assert!((cosine_similarity(&a, &a) - 1.0).abs() < 1e-5);

        let b = vec![-0.6_f32, -0.8];
        assert!((cosine_similarity(&a, &b) + 1.0).abs() < 1e-5);
    }

    #[test]
    fn zero_vector_fails_normalization() {
        let mut z = vec![0.0_f32; 8];
        assert!(l2_normalize_in_place(&mut z).is_err());
    }
}
