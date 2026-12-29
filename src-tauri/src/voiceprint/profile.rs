//! Voiceprint profile storage, enrollment quality checks, and multi-template
//! Top-K cosine scoring.

use std::fs;
use std::path::Path;

use anyhow::{anyhow, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use specta::Type;

use super::embedder::{cosine_similarity, l2_normalize_in_place, VOICEPRINT_MODEL_ID};

pub const PROFILE_SCHEMA_VERSION: u32 = 1;
/// Recommended number of enrollment utterances for a robust multi-template profile.
pub const RECOMMENDED_ENROLLMENT_SAMPLES: usize = 3;
/// Maximum stored enrollment templates per profile.
pub const MAX_ENROLLMENT_SAMPLES: usize = 6;
/// Minimum duration (ms) of an enrollment clip.
pub const MIN_ENROLLMENT_DURATION_MS: u64 = 1_200;
/// Minimum RMS energy of an enrollment clip so silent/muted takes are rejected.
pub const MIN_ENROLLMENT_RMS: f32 = 0.008;
/// Minimum cosine similarity between a new enrollment sample and the existing
/// centroid so accidental background speech cannot poison the profile.
pub const MIN_ENROLLMENT_CONSISTENCY: f32 = 0.35;

/// Quality assessment of a candidate enrollment audio take.
#[derive(Debug, Clone, Serialize, Deserialize, Type)]
pub struct EnrollmentQuality {
    pub duration_ms: u32,
    pub rms: f32,
    pub clipping_ratio: f32,
}

/// One enrolled utterance template inside a user's voiceprint profile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceprintSample {
    pub id: String,
    pub embedding: Vec<f32>,
    pub duration_ms: u32,
    pub rms: f32,
    pub created_at: i64,
}

/// Persisted voiceprint profile for the enrolled speaker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceprintProfile {
    pub version: u32,
    pub model_id: String,
    pub embedding_dim: usize,
    pub samples: Vec<VoiceprintSample>,
    pub centroid: Vec<f32>,
    pub updated_at: i64,
    /// Optional HPF-aligned near-field RMS calibration captured from enrollment takes.
    /// Defaults to `None` when loading older v1 profile JSON files.
    #[serde(default)]
    pub near_field_median_rms: Option<f32>,
}

/// Compute RMS and clipping ratio on 16 kHz mono float32 PCM.
pub fn assess_audio_quality(pcm_16k: &[f32]) -> EnrollmentQuality {
    let duration_ms = ((pcm_16k.len() as u64 * 1_000) / 16_000) as u32;
    if pcm_16k.is_empty() {
        return EnrollmentQuality {
            duration_ms: 0,
            rms: 0.0,
            clipping_ratio: 0.0,
        };
    }
    let mut clipped = 0usize;
    for &s in pcm_16k {
        if s.is_finite() && s.abs() >= 0.99 {
            clipped += 1;
        }
    }
    // Use the same 85 Hz speech-band HPF as NearFieldGate so enrollment RMS
    // and runtime near-field energy share an identical scale.
    let mut hpf = crate::audio_toolkit::audio::HighPassFilter2ndOrder::speech_default();
    let rms = hpf.frame_rms(pcm_16k);
    let clipping_ratio = clipped as f32 / pcm_16k.len() as f32;
    EnrollmentQuality {
        duration_ms,
        rms,
        clipping_ratio,
    }
}

/// Validate that an enrollment recording meets minimum duration and volume requirements.
pub fn validate_enrollment_audio(pcm_16k: &[f32]) -> Result<EnrollmentQuality> {
    let quality = assess_audio_quality(pcm_16k);
    if (quality.duration_ms as u64) < MIN_ENROLLMENT_DURATION_MS {
        return Err(anyhow!(
            "Recording too short ({} ms). Please speak for at least {:.1} seconds.",
            quality.duration_ms,
            MIN_ENROLLMENT_DURATION_MS as f32 / 1000.0
        ));
    }
    if quality.rms < MIN_ENROLLMENT_RMS {
        return Err(anyhow!(
            "Recording volume is too low (RMS {:.4}). Please speak closer to the microphone.",
            quality.rms
        ));
    }
    Ok(quality)
}

impl VoiceprintProfile {
    /// Return the median finite positive RMS across enrolled samples, used to
    /// bootstrap the near-field gate baseline before per-device EMA converges.
    /// Returns the stored near-field calibration RMS if valid, falling back to
    /// the live median of enrolled sample RMS values for legacy v1 profiles.
    pub fn effective_near_field_rms(&self) -> Option<f32> {
        self.near_field_median_rms
            .filter(|v| v.is_finite() && *v > 0.0)
            .or_else(|| self.median_sample_rms())
    }

    pub fn median_sample_rms(&self) -> Option<f32> {
        let mut values: Vec<f32> = self
            .samples
            .iter()
            .map(|s| s.rms)
            .filter(|v| v.is_finite() && *v > 0.0)
            .collect();
        if values.is_empty() {
            return None;
        }
        values.sort_by(|a, b| a.total_cmp(b));
        let mid = values.len() / 2;
        if values.len() % 2 == 1 {
            Some(values[mid])
        } else {
            Some((values[mid - 1] + values[mid]) * 0.5)
        }
    }

    /// Create a brand-new profile from its first L2-normalized embedding.
    pub fn from_first_sample(embedding: Vec<f32>, quality: &EnrollmentQuality) -> Result<Self> {
        let mut normalized = embedding;
        l2_normalize_in_place(&mut normalized)?;
        let dim = normalized.len();
        let now = Utc::now().timestamp();
        let sample = VoiceprintSample {
            id: uuid::Uuid::new_v4().to_string(),
            embedding: normalized.clone(),
            duration_ms: quality.duration_ms,
            rms: quality.rms,
            created_at: now,
        };
        Ok(Self {
            version: PROFILE_SCHEMA_VERSION,
            model_id: VOICEPRINT_MODEL_ID.to_string(),
            embedding_dim: dim,
            samples: vec![sample],
            centroid: normalized,
            updated_at: now,
            near_field_median_rms: (quality.rms.is_finite() && quality.rms > 0.0)
                .then_some(quality.rms),
        })
    }

    /// Append a new enrollment sample after checking embedding consistency with
    /// the existing centroid, then recompute the L2-normalized centroid.
    pub fn add_sample(&mut self, embedding: Vec<f32>, quality: &EnrollmentQuality) -> Result<f32> {
        let mut normalized = embedding;
        l2_normalize_in_place(&mut normalized)?;
        if normalized.len() != self.embedding_dim {
            return Err(anyhow!(
                "Embedding dimension mismatch: expected {}, got {}",
                self.embedding_dim,
                normalized.len()
            ));
        }

        let consistency = cosine_similarity(&normalized, &self.centroid);
        if !self.samples.is_empty() && consistency < MIN_ENROLLMENT_CONSISTENCY {
            return Err(anyhow!(
                "Sample voice differs significantly from previous samples (similarity {:.2}). Please re-record in a quiet spot.",
                consistency
            ));
        }

        if self.samples.len() >= MAX_ENROLLMENT_SAMPLES {
            self.samples.remove(0);
        }

        let now = Utc::now().timestamp();
        self.samples.push(VoiceprintSample {
            id: uuid::Uuid::new_v4().to_string(),
            embedding: normalized,
            duration_ms: quality.duration_ms,
            rms: quality.rms,
            created_at: now,
        });
        self.recompute_centroid()?;
        self.updated_at = now;
        Ok(consistency)
    }

    fn recompute_centroid(&mut self) -> Result<()> {
        if self.samples.is_empty() {
            return Err(anyhow!("Cannot compute centroid with zero samples"));
        }
        let mut sum_f64 = vec![0.0_f64; self.embedding_dim];
        for sample in &self.samples {
            for (acc, &v) in sum_f64.iter_mut().zip(sample.embedding.iter()) {
                *acc += v as f64;
            }
        }
        let mut sum: Vec<f32> = sum_f64.into_iter().map(|v| v as f32).collect();
        l2_normalize_in_place(&mut sum)?;
        self.centroid = sum;
        self.near_field_median_rms = self.median_sample_rms();
        Ok(())
    }

    /// Enhanced multi-template similarity score:
    /// combines centroid similarity with the Top-2 template mean similarity
    /// (`0.5 * centroid + 0.5 * top2_mean`) to stay robust across mic/pitch shifts.
    pub fn score_embedding(&self, candidate: &[f32]) -> f32 {
        if self.samples.is_empty() || candidate.len() != self.embedding_dim {
            return 0.0;
        }
        let centroid_sim = cosine_similarity(candidate, &self.centroid);
        if self.samples.len() == 1 {
            return centroid_sim;
        }

        let mut sims: Vec<f32> = self
            .samples
            .iter()
            .map(|s| cosine_similarity(candidate, &s.embedding))
            .collect();
        sims.sort_by(|a, b| b.total_cmp(a));
        let top_k = sims.len().min(2);
        let top_mean = sims[..top_k].iter().sum::<f32>() / top_k as f32;
        (0.5 * centroid_sim + 0.5 * top_mean).clamp(-1.0, 1.0)
    }

    /// Verify structural and numerical invariants of a deserialized profile.
    fn is_valid(&self) -> bool {
        if self.version != PROFILE_SCHEMA_VERSION
            || self.model_id != VOICEPRINT_MODEL_ID
            || self.embedding_dim == 0
            || self.samples.is_empty()
            || self.centroid.len() != self.embedding_dim
        {
            return false;
        }
        if !self.centroid.iter().all(|v| v.is_finite()) {
            return false;
        }
        let centroid_norm_sq: f64 = self.centroid.iter().map(|&v| (v as f64) * (v as f64)).sum();
        if centroid_norm_sq <= 1e-12 {
            return false;
        }
        if self
            .near_field_median_rms
            .is_some_and(|v| !v.is_finite() || v <= 0.0)
        {
            return false;
        }
        for sample in &self.samples {
            if sample.embedding.len() != self.embedding_dim
                || !sample.embedding.iter().all(|v| v.is_finite())
            {
                return false;
            }
        }
        true
    }

    /// Load a profile from disk if it exists, matches the current model ID,
    /// and passes all structural/numerical invariant checks.
    pub fn load(path: &Path) -> Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let raw = fs::read_to_string(path)
            .with_context(|| format!("Failed to read voiceprint profile {:?}", path))?;
        let profile: Self = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse voiceprint profile {:?}", path))?;
        if !profile.is_valid() {
            log::warn!(
                "Ignoring voiceprint profile at {:?}: schema/model/dimension invariant mismatch",
                path
            );
            return Ok(None);
        }
        Ok(Some(profile))
    }

    /// Persist durably via a synced temporary file and atomic rename.
    pub fn save(&self, path: &Path) -> Result<()> {
        use std::io::Write;

        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("json.tmp");
        let json = serde_json::to_string_pretty(self)?;
        let write_result = (|| -> Result<()> {
            let mut file = fs::File::create(&tmp)?;
            file.write_all(json.as_bytes())?;
            file.sync_all()?;
            drop(file);
            fs::rename(&tmp, path)?;
            Ok(())
        })();
        if write_result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        write_result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(x: f32, y: f32, z: f32) -> Vec<f32> {
        let mut v = vec![x, y, z];
        l2_normalize_in_place(&mut v).unwrap();
        v
    }

    #[test]
    fn enrollment_validation_rejects_short_and_silent() {
        let short = vec![0.1_f32; 8_000];
        assert!(validate_enrollment_audio(&short).is_err());

        let silent = vec![0.0001_f32; 24_000];
        assert!(validate_enrollment_audio(&silent).is_err());

        // Pure DC offset must be rejected by the 85 Hz HPF.
        let dc_only = vec![0.05_f32; 24_000];
        assert!(validate_enrollment_audio(&dc_only).is_err());

        let good: Vec<f32> = (0..24_000)
            .map(|i| {
                0.05_f32
                    * std::f32::consts::SQRT_2
                    * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / 16_000.0).sin()
            })
            .collect();
        let q = validate_enrollment_audio(&good).unwrap();
        assert_eq!(q.duration_ms, 1500);
        assert!(q.rms >= MIN_ENROLLMENT_RMS);
    }

    #[test]
    fn multi_template_scoring_rewards_consistent_speaker_and_rejects_impostor() {
        let q = EnrollmentQuality {
            duration_ms: 2000,
            rms: 0.05,
            clipping_ratio: 0.0,
        };
        let mut profile = VoiceprintProfile::from_first_sample(unit(1.0, 0.1, 0.0), &q).unwrap();
        profile.add_sample(unit(0.95, 0.25, 0.05), &q).unwrap();
        profile.add_sample(unit(0.98, 0.0, 0.15), &q).unwrap();

        let same_speaker = unit(0.97, 0.18, 0.05);
        let impostor = unit(0.0, 0.1, 1.0);
        assert!(profile.score_embedding(&same_speaker) > 0.95);
        assert!(profile.score_embedding(&impostor) < 0.25);
    }

    #[test]
    fn inconsistent_enrollment_sample_is_rejected() {
        let q = EnrollmentQuality {
            duration_ms: 2000,
            rms: 0.05,
            clipping_ratio: 0.0,
        };
        let mut profile = VoiceprintProfile::from_first_sample(unit(1.0, 0.0, 0.0), &q).unwrap();
        let err = profile.add_sample(unit(0.0, 1.0, 0.0), &q);
        assert!(err.is_err());
    }

    #[test]
    fn profile_save_load_roundtrip_and_corruption_guards() {
        let dir = std::env::temp_dir().join(format!("pony_speak_vp_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("profile.json");

        let q = EnrollmentQuality {
            duration_ms: 2000,
            rms: 0.05,
            clipping_ratio: 0.0,
        };
        let profile = VoiceprintProfile::from_first_sample(unit(1.0, 0.2, 0.0), &q).unwrap();
        profile.save(&path).unwrap();
        let loaded = VoiceprintProfile::load(&path).unwrap().unwrap();
        assert_eq!(loaded.samples.len(), 1);
        assert_eq!(loaded.embedding_dim, 3);

        // Malformed JSON returns Err.
        fs::write(&path, "{not valid json").unwrap();
        assert!(VoiceprintProfile::load(&path).is_err());

        // Schema version mismatch returns Ok(None).
        let mut bad_ver = profile.clone();
        bad_ver.version = 999;
        bad_ver.save(&path).unwrap();
        assert!(VoiceprintProfile::load(&path).unwrap().is_none());

        // Dimension mismatch returns Ok(None).
        let mut bad_dim = profile.clone();
        bad_dim.centroid.pop();
        bad_dim.save(&path).unwrap();
        assert!(VoiceprintProfile::load(&path).unwrap().is_none());

        // Zero centroid returns Ok(None).
        let mut bad_zero = profile.clone();
        bad_zero.centroid = vec![0.0, 0.0, 0.0];
        bad_zero.save(&path).unwrap();
        assert!(VoiceprintProfile::load(&path).unwrap().is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn median_sample_rms_computes_odd_even_and_ignores_invalid() {
        let mut profile = VoiceprintProfile {
            version: PROFILE_SCHEMA_VERSION,
            model_id: VOICEPRINT_MODEL_ID.to_string(),
            embedding_dim: 2,
            samples: Vec::new(),
            centroid: vec![1.0, 0.0],
            updated_at: 0,
            near_field_median_rms: None,
        };
        assert!(profile.median_sample_rms().is_none());

        let mk = |rms: f32| VoiceprintSample {
            id: "s".to_string(),
            embedding: vec![1.0, 0.0],
            duration_ms: 1500,
            rms,
            created_at: 0,
        };
        profile.samples = vec![mk(0.09), mk(0.04), mk(0.06), mk(f32::NAN), mk(0.0)];
        // Valid sorted: [0.04, 0.06, 0.09] -> median 0.06
        assert!((profile.median_sample_rms().unwrap() - 0.06).abs() < 1e-6);

        profile.samples.push(mk(0.08));
        // Valid sorted: [0.04, 0.06, 0.08, 0.09] -> median 0.07
        assert!((profile.median_sample_rms().unwrap() - 0.07).abs() < 1e-6);
    }

    #[test]
    fn legacy_v1_profile_json_without_near_field_field_deserializes_cleanly() {
        let legacy_json = format!(
            r#"{{
                "version": 1,
                "model_id": "{VOICEPRINT_MODEL_ID}",
                "embedding_dim": 2,
                "samples": [{{
                    "id": "s1",
                    "embedding": [1.0, 0.0],
                    "duration_ms": 2000,
                    "rms": 0.075,
                    "created_at": 1700000000
                }}],
                "centroid": [1.0, 0.0],
                "updated_at": 1700000000
            }}"#
        );
        let parsed: VoiceprintProfile = serde_json::from_str(&legacy_json).unwrap();
        assert!(parsed.near_field_median_rms.is_none());
        assert!(parsed.is_valid());
        assert!((parsed.effective_near_field_rms().unwrap() - 0.075).abs() < 1e-6);

        let mut invalid = parsed.clone();
        invalid.near_field_median_rms = Some(-0.05);
        assert!(!invalid.is_valid());
    }
}
