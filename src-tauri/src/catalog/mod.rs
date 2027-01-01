//! The bundled, offline model catalog.
//!
//! `catalog.json` is a verbatim copy of the `@handy-computer/models` package's
//! catalog (the version pinned in `package.json`; `bun run check:catalog`
//! keeps the two identical). It lists every model transcribe.cpp publishes,
//! with pinned revisions, per-quant hashes and benchmark results, and marks
//! the curated subset. It is compiled into the binary so Pony Speak ships a
//! complete model list with zero network access.
//!
//! Every supported transcription model is offered for download and mirrored
//! at the package's default quant, independently of recommendation ranking.
//!
//! Each entry is normalised into a [`ModelDescriptor`] — the same source-agnostic
//! shape every other producer (HF discovery, on-disk scans, the legacy table)
//! yields — so the catalog is "just another producer". Its explicit capabilities
//! become a [`CapabilityProbe`] with confident `Some(..)` values; the runtime
//! `GgufHeaderProber` is the same shape with `None` where a header omits a key,
//! which is why the two are interchangeable (the catalog is a baked probe).

use std::collections::{BTreeSet, HashMap, HashSet};

use once_cell::sync::Lazy;
use serde::Deserialize;

#[cfg(feature = "tinyasr")]
pub mod tinyasr;

use crate::managers::model::{default_quant_file, ModelDescriptor, ModelSource, QuantFile};
use crate::managers::model_capabilities::{CapabilityProbe, Compatibility};

/// Catalog schema this loader understands. The package bumps it on any
/// breaking change; additive fields are ignored.
const SCHEMA: u32 = 2;

/// Base URLs tried in order when the Hugging Face download fails. The full
/// file URL is `{mirror}/{repo_id}/{revision}/{filename}` — the same three
/// values that form the HF resolve URL, so a mirror is a plain static host.
/// `scripts/mirror_models.py` populates it from this catalog.
const MIRRORS: &[&str] = &["https://blob.handy.computer"];

/// Pony Speak's list order and onboarding set, keyed by catalog id. Kept from the
/// previous generator until onboarding moves to the package's recommendations.
/// `(id, rank, recommended)`: rank is the editorial sort position (lower =
/// higher); recommended is the small badged onboarding subset.
const PONY_SPEAK_RANKING: &[(&str, u32, bool)] = &[
    ("parakeet-unified-en-0.6b", 1, true),
    ("nemotron-3.5-asr-streaming-0.6b", 2, true),
    ("canary-180m-flash", 3, true),
    ("cohere-transcribe-03-2026", 4, true),
    ("whisper-medium", 5, true),
    ("Voxtral-Mini-4B-Realtime-2602", 6, false),
    ("parakeet-tdt-0.6b-v3", 7, false),
    ("parakeet-tdt-0.6b-v2", 8, false),
    ("Qwen3-ASR-0.6B", 9, false),
    ("Fun-ASR-MLT-Nano-2512", 10, false),
];

/// Chinese/bilingual editorial rank override. Small Audio-LLMs (`Qwen3-ASR-0.6B`
/// at 7.57% zh_err and `Fun-ASR-MLT-Nano-2512` at 7.33% zh_err) substantially
/// outperform `nemotron-3.5-asr-streaming-0.6b` (18.87%) and `whisper-medium`
/// (13.13%) on Mandarin and mixed ZH-EN speech.
const PONY_SPEAK_RANKING_ZH: &[(&str, u32)] = &[
    ("Qwen3-ASR-0.6B", 1),
    ("Fun-ASR-MLT-Nano-2512", 2),
    ("whisper-large-v3-turbo", 3),
    ("whisper-medium", 4),
    ("cohere-transcribe-03-2026", 5),
    ("parakeet-unified-en-0.6b", 6),
    ("nemotron-3.5-asr-streaming-0.6b", 7),
    ("canary-180m-flash", 8),
    ("Voxtral-Mini-4B-Realtime-2602", 9),
    ("parakeet-tdt-0.6b-v3", 10),
    ("parakeet-tdt-0.6b-v2", 11),
];

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CatalogRoot {
    schema: u32,
    /// The transcribe.cpp release the catalog was built from.
    #[cfg_attr(not(test), allow(dead_code))]
    transcribe_cpp: String,
    models: Vec<CatalogModel>,
    /// Catalog id of the spoken-language detector for transcription models
    /// without their own language detection.
    #[serde(default)]
    language_detector: Option<String>,
    /// Benchmark results keyed by catalog id.
    #[serde(default)]
    results: HashMap<String, ModelResults>,
}

/// One model as written in `catalog.json`. Only the fields Pony Speak needs are
/// declared; serde ignores the rest (license, parameters, …).
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CatalogModel {
    /// Stable package id: the HF repo name without `-gguf`.
    id: String,
    name: String,
    /// Editorial copy; empty for models that aren't curated.
    description: String,
    /// HF repo id, e.g. `handy-computer/whisper-small-gguf`.
    repository: String,
    /// Commit the files and hashes are pinned to. Both HF acquisition and
    /// mirror keys use it, so downloaded bytes provably match the hashes.
    revision: String,
    /// The loader architecture (`general.architecture`).
    family: String,
    languages: Vec<String>,
    capabilities: CatalogCaps,
    /// Key of the default file in `files`.
    quant: String,
    /// `asr`, `langid`, `vad` or `diarize`; only `asr` models transcribe.
    role: String,
    /// Oldest transcribe.cpp release that can load these files.
    #[cfg_attr(not(test), allow(dead_code))]
    min_engine: Option<String>,
    /// Every published file, keyed by quant.
    files: HashMap<String, CatalogFile>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CatalogCaps {
    streaming: bool,
    translate: bool,
    language_detection: bool,
    #[serde(default)]
    timestamps: bool,
}

#[derive(Deserialize)]
struct CatalogFile {
    filename: String,
    size: u64,
    sha256: String,
}

#[derive(Deserialize, Default)]
struct ModelResults {
    /// Error percent per language identity, measured at the default quant.
    #[serde(default)]
    accuracy: HashMap<String, AccuracyCell>,
    #[serde(default)]
    performance: Performance,
}

#[derive(Deserialize)]
struct AccuracyCell {
    error: f64,
}

#[derive(Deserialize, Default)]
struct Performance {
    /// Real-time factor on the benchmark GPU (Vulkan).
    accelerated: Option<f64>,
    cpu: Option<f64>,
}

impl CatalogModel {
    fn default_file(&self) -> Option<&CatalogFile> {
        self.files.get(&self.quant)
    }

    /// Pony Speak uses a flat models directory for mirror downloads, so only
    /// transcription models with root-level default files can be offered.
    /// Must match `offered_models` in `scripts/mirror_models.py`.
    fn is_offered(&self) -> bool {
        self.role == "asr"
            && self
                .default_file()
                .is_some_and(|file| !file.filename.contains('/'))
    }

    /// Files ordered largest first, so the list reads F32 → Q4 like the HF repo.
    fn quant_files(&self) -> Vec<QuantFile> {
        let mut files: Vec<QuantFile> = self
            .files
            .iter()
            .map(|(quant, file)| QuantFile {
                filename: file.filename.clone(),
                quant: quant.clone(),
                size_bytes: file.size,
            })
            .collect();
        files.sort_by_key(|f| std::cmp::Reverse(f.size_bytes));
        files
    }
}

// ───────────────────────── scores ─────────────────────────
// The list's 0–100 bars, from the package's benchmarks with the formulas the
// previous generator used.

/// speed = 100·(1 − e^(−rtf/8)), growing toward 100.
const SPEED_SCALE: f64 = 8.0;
/// accuracy = 100·e^(−error/15), decaying from 100.
const ACCURACY_SCALE: f64 = 15.0;
/// No benchmark speed (too heavy to measure): assume slow.
const SPEED_FLOOR: f64 = 10.0;

fn speed_score(results: Option<&ModelResults>) -> f32 {
    let rtf = results.and_then(|r| r.performance.accelerated.or(r.performance.cpu));
    let score = match rtf {
        Some(rtf) if rtf > 0.0 => 100.0 * (1.0 - (-rtf / SPEED_SCALE).exp()),
        _ => SPEED_FLOOR,
    };
    score.round() as f32
}

/// Accuracy on English when measured, else on the model's first language.
fn accuracy_score(model: &CatalogModel, results: Option<&ModelResults>) -> f32 {
    let Some(results) = results else {
        return 0.0;
    };
    let headline = std::iter::once("en".to_string())
        .chain(model.languages.first().map(|l| language_identity(l)))
        .find_map(|language| results.accuracy.get(&language));
    headline
        .map(|cell| (100.0 * (-cell.error / ACCURACY_SCALE).exp()).round() as f32)
        .unwrap_or(0.0)
}

/// The package's language identity (its `languageIdentity`): base code, with
/// the aliases its benchmark keys use.
pub(crate) fn language_identity(language: &str) -> String {
    crate::managers::model::canonical_language_code(&language.to_ascii_lowercase()).to_string()
}

// ───────────────────────── descriptions ─────────────────────────

/// A factual one-liner for models the package has no editorial copy for.
fn generated_description(model: &CatalogModel) -> String {
    let mut features = Vec::new();
    if model.capabilities.translate {
        features.push("translation");
    }
    if model.capabilities.language_detection {
        features.push("auto language detection");
    }
    if model.capabilities.streaming {
        features.push("streaming");
    }
    if model.capabilities.timestamps {
        features.push("timestamps");
    }

    let languages: BTreeSet<String> = model
        .languages
        .iter()
        .map(|l| language_identity(l))
        .collect();
    let base = if languages.len() > 1 {
        format!("{}-language speech-to-text", languages.len())
    } else {
        let name = match languages.iter().next().map(String::as_str) {
            None | Some("en") => "English",
            Some("ar") => "Arabic",
            Some("ja") => "Japanese",
            Some("ko") => "Korean",
            Some("ru") => "Russian",
            Some("uk") => "Ukrainian",
            Some("vi") => "Vietnamese",
            Some("zh") => "Chinese",
            Some(other) => other,
        };
        format!("{name} speech-to-text")
    };

    if features.is_empty() {
        format!("{base}.")
    } else {
        format!("{base} with {}.", features.join(", "))
    }
}

impl From<&CatalogModel> for ModelDescriptor {
    fn from(m: &CatalogModel) -> Self {
        // The default download file. Its name is folded into the id so a catalog
        // entry collides (dedups) with the very same file later discovered in
        // the HF cache — both compute `"{repo_id}/{filename}"`.
        let files = m.quant_files();
        let default_filename = default_quant_file(&files, Some(&m.quant))
            .map(|f| f.filename.clone())
            .unwrap_or_default();
        let ranking = PONY_SPEAK_RANKING.iter().find(|(id, _, _)| *id == m.id);
        let results = ROOT.results.get(&m.id);

        ModelDescriptor {
            id: format!("{}/{}", m.repository, default_filename),
            source: ModelSource::HuggingFace {
                repo_id: m.repository.clone(),
                // Acquire at the pin: `resolve/<sha>` is immutable (CDN-friendly)
                // and guarantees the bytes match the catalog's hashes.
                revision: m.revision.clone(),
            },
            name: m.name.clone(),
            description: if m.description.is_empty() {
                generated_description(m)
            } else {
                m.description.clone()
            },
            caps: CapabilityProbe {
                verdict: Compatibility::Compatible, // published by transcribe.cpp
                display_name: None,
                architecture: Some(m.family.clone()),
                variant: None,
                languages: Some(m.languages.clone()),
                supports_streaming: Some(m.capabilities.streaming),
                supports_translation: Some(m.capabilities.translate),
                supports_language_detect: Some(m.capabilities.language_detection),
            },
            files,
            default_quant: Some(m.quant.clone()),
            // ModelInfo / the UI bars use 0.0–1.0.
            speed_score: speed_score(results) / 100.0,
            accuracy_score: accuracy_score(m, results) / 100.0,
            recommended_rank: ranking.map(|(_, rank, _)| *rank),
            recommended: ranking.is_some_and(|(_, _, recommended)| *recommended),
        }
    }
}

/// The raw parsed catalog. Kept alive (not consumed) so data that deliberately
/// stays out of [`ModelDescriptor`] (mirrors, results) can
/// be looked up separately.
static ROOT: Lazy<CatalogRoot> = Lazy::new(|| {
    let root: CatalogRoot = serde_json::from_str(include_str!("catalog.json"))
        .expect("bundled catalog.json is valid JSON matching the catalog schema");
    assert_eq!(
        root.schema, SCHEMA,
        "bundled catalog.json has an unsupported schema"
    );
    root
});

/// Transcription models: the only role Pony Speak can load. Language ID, VAD and
/// diarization models are published alongside them but produce no text.
fn transcription_models() -> impl Iterator<Item = &'static CatalogModel> {
    ROOT.models.iter().filter(|m| m.role == "asr")
}

/// Every language a transcription model in the catalog hears, as identities:
/// the languages the frontend's picker offers (its `LANGUAGES`).
static LANGUAGES: Lazy<HashSet<String>> = Lazy::new(|| {
    #[allow(unused_mut)]
    let mut langs: HashSet<String> = transcription_models()
        .flat_map(|m| m.languages.iter().map(|l| language_identity(l)))
        .collect();
    #[cfg(feature = "tinyasr")]
    for desc in tinyasr::tinyasr_descriptors() {
        if let Some(model_langs) = desc.caps.languages {
            langs.extend(model_langs.iter().map(|l| language_identity(l)));
        }
    }
    langs
});

/// Whether the picker offers this language identity.
pub fn offers_language(identity: &str) -> bool {
    LANGUAGES.contains(identity)
}

/// Additional quantizations of catalog models explicitly offered for one-click
/// download alongside the package default (without mutating verbatim `catalog.json`).
/// - Lighter Q5_K_M / Q4_K_M quants of Qwen3-ASR 1.7B cut memory-bandwidth decode
///   latency by ~30-40% on laptops while preserving near-identical accuracy.
/// - `whisper-large-v3-turbo` Q4_K_M stays within +0.01pp WER of Q8_0 while
///   cutting model footprint from ~886 MB to ~536 MB.
/// (`Qwen3-ASR-0.6B` intentionally stays at Q8_0 to avoid tied-head regression.)
const EXTRA_OFFERED_QUANTS: &[(&str, &[&str])] = &[
    ("handy-computer/Qwen3-ASR-1.7B-gguf", &["Q5_K_M", "Q4_K_M"]),
    ("handy-computer/whisper-large-v3-turbo-gguf", &["Q4_K_M"]),
];

/// Every transcription model Pony Speak can download, normalised into descriptors.
pub static CATALOG: Lazy<Vec<ModelDescriptor>> = Lazy::new(|| {
    #[allow(unused_mut)]
    let mut entries: Vec<ModelDescriptor> = transcription_models()
        .filter(|m| m.is_offered())
        .map(ModelDescriptor::from)
        .collect();
    #[cfg(feature = "tinyasr")]
    entries.extend(tinyasr::tinyasr_descriptors());
    entries
});

/// Extra non-default quantizations offered for one-click download in the UI.
pub fn extra_offered_quant_models() -> Vec<(&'static ModelDescriptor, &'static QuantFile)> {
    let mut out = Vec::new();
    for (repo, quants) in EXTRA_OFFERED_QUANTS {
        let Some(desc) = CATALOG.iter().find(
            |d| matches!(&d.source, ModelSource::HuggingFace { repo_id, .. } if repo_id == repo),
        ) else {
            continue;
        };
        for quant in *quants {
            if let Some(file) = desc.files.iter().find(|f| f.quant == *quant) {
                out.push((desc, file));
            }
        }
    }
    out
}

/// Whether `(repo_id, filename)` is one of the explicitly offered extra quants.
pub fn is_extra_offered_quant(repo_id: &str, filename: &str) -> bool {
    extra_offered_quant_models()
        .into_iter()
        .any(|(desc, file)| {
            matches!(&desc.source, ModelSource::HuggingFace { repo_id: r, .. } if r == repo_id)
                && file.filename == filename
        })
}

/// The spoken-language detector the catalog names (`languageDetector`): the
/// file Pony Speak fetches, at the package's default quant, and the labels it can
/// tell apart.
pub struct LanguageDetectorFile {
    pub repo_id: String,
    pub revision: String,
    pub filename: String,
    pub size_bytes: u64,
    sha256: String,
    /// The detector's own codes (`iw`, `jw`, `tl`, `no` included).
    pub labels: Vec<String>,
}

pub static LANGUAGE_DETECTOR: Lazy<Option<LanguageDetectorFile>> = Lazy::new(|| {
    let id = ROOT.language_detector.as_deref()?;
    let model = ROOT
        .models
        .iter()
        .find(|m| m.id == id && m.role == "langid")?;
    let file = model.default_file()?;
    Some(LanguageDetectorFile {
        repo_id: model.repository.clone(),
        revision: model.revision.clone(),
        filename: file.filename.clone(),
        size_bytes: file.size,
        sha256: file.sha256.clone(),
        labels: model.languages.clone(),
    })
});

/// Catalog metadata for the bundled semantic end-of-turn detector (`smart-turn-v3.2`).
pub struct TurnDetectorFile {
    pub repo_id: String,
    pub revision: String,
    pub filename: String,
    pub size_bytes: u64,
    pub sha256: String,
}

pub static TURN_DETECTOR: Lazy<Option<TurnDetectorFile>> = Lazy::new(|| {
    let model = ROOT
        .models
        .iter()
        .find(|m| m.id == "smart-turn-v3.2" && m.role == "turn")?;
    let file = model.default_file()?;
    Some(TurnDetectorFile {
        repo_id: model.repository.clone(),
        revision: model.revision.clone(),
        filename: file.filename.clone(),
        size_bytes: file.size,
        sha256: file.sha256.clone(),
    })
});

/// A mirror copy of a catalog model's file, with the expected content hash for
/// end-to-end verification. Mirrors are untrusted bit-pipes: the sha256 here
/// (from the catalog compiled into the binary) is the trust anchor.
pub struct MirrorFile {
    pub url: String,
    pub sha256: String,
    /// Catalog size — drives progress totals and resume sanity checks.
    pub size_bytes: u64,
}

/// Ordered mirror URLs for an offered catalog model's file — any listed quant,
/// not just the default — or empty when the model isn't offered from the
/// catalog. `model_id` is the registry id (`"{repo_id}/{filename}"`). (The
/// mirror only hosts default quants; a miss there just 404s and the caller
/// reports it, so listing every quant here costs nothing.)
pub fn mirror_fallbacks(model_id: &str) -> Vec<MirrorFile> {
    let Some((m, file)) = transcription_models()
        .filter(|m| m.is_offered())
        .find_map(|m| {
            m.files
                .values()
                .find(|f| format!("{}/{}", m.repository, f.filename) == model_id)
                .map(|f| (m, f))
        })
    else {
        return Vec::new();
    };
    mirror_files(
        &m.repository,
        &m.revision,
        &file.filename,
        &file.sha256,
        file.size,
    )
}

/// Ordered mirror URLs for the language detector's file.
pub fn language_detector_mirrors() -> Vec<MirrorFile> {
    LANGUAGE_DETECTOR.as_ref().map_or_else(Vec::new, |d| {
        mirror_files(
            &d.repo_id,
            &d.revision,
            &d.filename,
            &d.sha256,
            d.size_bytes,
        )
    })
}

/// Ordered mirror URLs for the semantic end-of-turn detector (`smart-turn-v3.2`).
#[allow(dead_code)]
pub fn turn_detector_mirrors() -> Vec<MirrorFile> {
    TURN_DETECTOR.as_ref().map_or_else(Vec::new, |d| {
        mirror_files(
            &d.repo_id,
            &d.revision,
            &d.filename,
            &d.sha256,
            d.size_bytes,
        )
    })
}

fn mirror_files(
    repository: &str,
    revision: &str,
    filename: &str,
    sha256: &str,
    size_bytes: u64,
) -> Vec<MirrorFile> {
    MIRRORS
        .iter()
        .map(|base| MirrorFile {
            url: format!(
                "{}/{}/{}/{}",
                base.trim_end_matches('/'),
                repository,
                revision,
                filename
            ),
            sha256: sha256.to_string(),
            size_bytes,
        })
        .collect()
}

/// The catalog descriptor + specific `files[]` entry owning `filename`,
/// matched across every listed quant (not just the default) of every offered
/// transcription model. `repo_id`, when given, must also match — the HF-cache
/// scan uses it to keep a foreign repo that happens to reuse a catalog
/// filename from masquerading as ours.
pub fn file_in_catalog(
    filename: &str,
    repo_id: Option<&str>,
) -> Option<(&'static ModelDescriptor, &'static QuantFile)> {
    let catalog: &'static Vec<ModelDescriptor> = Lazy::force(&CATALOG);
    catalog.iter().find_map(|d| {
        if let Some(repo) = repo_id {
            match &d.source {
                ModelSource::HuggingFace { repo_id: r, .. } if r == repo => {}
                _ => return None,
            }
        }
        d.files
            .iter()
            .find(|f| f.filename == filename)
            .map(|f| (d, f))
    })
}

/// Editorial recommended rank keyed by descriptor id (the same id the model
/// registry uses). Built once from the catalog.
static RANK_BY_ID: Lazy<HashMap<String, u32>> = Lazy::new(|| {
    CATALOG
        .iter()
        .filter_map(|d| d.recommended_rank.map(|r| (d.id.clone(), r)))
        .collect()
});

/// Chinese-locale editorial rank keyed by descriptor id.
static RANK_BY_ID_ZH: Lazy<HashMap<String, u32>> = Lazy::new(|| {
    transcription_models()
        .filter(|m| m.is_offered())
        .filter_map(|m| {
            let rank = PONY_SPEAK_RANKING_ZH
                .iter()
                .find(|(id, _)| *id == m.id)
                .map(|(_, r)| *r)?;
            let filename = m.default_file()?.filename.as_str();
            Some((format!("{}/{}", m.repository, filename), rank))
        })
        .collect()
});

/// Returns `true` when `lang` identifies Chinese (Mandarin or Cantonese).
pub fn is_chinese_language_hint(lang: Option<&str>) -> bool {
    let Some(raw) = lang.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let identity = language_identity(raw);
    matches!(identity.as_str(), "zh" | "yue")
}

/// Recommended rank for a model id (lower = higher priority). Returns
/// `u32::MAX` for unranked/unknown ids so they sort last in an ascending sort.
pub fn rank_of(model_id: &str) -> u32 {
    RANK_BY_ID.get(model_id).copied().unwrap_or(u32::MAX)
}

/// Locale-aware recommended rank for a model id (lower = higher priority).
/// For Chinese/bilingual locales, promotes `Qwen3-ASR-0.6B` and
/// `Fun-ASR-MLT-Nano-2512` ahead of English-centric models.
pub fn rank_of_for_language(model_id: &str, preferred_language: Option<&str>) -> u32 {
    if is_chinese_language_hint(preferred_language) {
        if let Some(&rank) = RANK_BY_ID_ZH.get(model_id) {
            return rank;
        }
    }
    rank_of(model_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::managers::model_capabilities::KNOWN_ARCHES;

    #[test]
    fn catalog_parses_and_offers_models() {
        assert!(!CATALOG.is_empty(), "bundled catalog should offer models");
    }

    #[test]
    fn ids_are_unique() {
        let mut ids: Vec<&str> = CATALOG.iter().map(|d| d.id.as_str()).collect();
        ids.sort_unstable();
        let before = ids.len();
        ids.dedup();
        assert_eq!(before, ids.len(), "catalog descriptor ids must be unique");
    }

    #[test]
    fn names_a_turn_detector() {
        let detector = TURN_DETECTOR
            .as_ref()
            .expect("smart-turn-v3.2 should be in catalog");
        assert!(detector.filename.ends_with(".gguf"));
        assert!(!detector.sha256.is_empty());
        assert!(detector.size_bytes > 0);
    }

    #[test]
    fn names_a_language_detector() {
        let detector = LANGUAGE_DETECTOR
            .as_ref()
            .expect("catalog names a language detector");
        assert!(detector.filename.ends_with(".gguf"));
        assert!(detector.labels.iter().any(|l| l == "en"));
        assert!(detector.labels.iter().any(|l| l == "iw"));
    }

    #[test]
    fn only_transcription_models_are_loaded() {
        // Language ID (ecapa_tdnn), VAD (silero_vad) and diarization
        // (sortformer) models are published but produce no transcription text.
        for arch in ["ecapa_tdnn", "silero_vad", "sortformer"] {
            assert!(
                CATALOG
                    .iter()
                    .all(|d| d.caps.architecture.as_deref() != Some(arch)),
                "{arch} must not be in the transcription catalog"
            );
        }
    }

    #[test]
    fn all_flat_asr_models_are_offered_at_the_package_default() {
        for m in transcription_models()
            .filter(|m| m.default_file().is_some_and(|f| !f.filename.contains('/')))
        {
            let id = format!("{}/{}", m.repository, m.default_file().unwrap().filename);
            let desc = CATALOG
                .iter()
                .find(|d| d.id == id)
                .expect("ASR model is offered");
            assert_eq!(desc.default_quant.as_deref(), Some(m.quant.as_str()));
            assert_eq!(m.quant, "Q8_0");
        }
    }

    #[test]
    fn scores_are_normalised_0_to_1() {
        for d in CATALOG.iter() {
            assert!((0.0..=1.0).contains(&d.speed_score), "{} speed", d.id);
            assert!((0.0..=1.0).contains(&d.accuracy_score), "{} acc", d.id);
        }
    }

    #[test]
    fn every_description_is_filled() {
        for d in CATALOG.iter() {
            assert!(!d.description.is_empty(), "{}: empty description", d.id);
        }
    }

    #[test]
    fn pony_speak_ranking_names_offered_models() {
        for (id, _, _) in PONY_SPEAK_RANKING {
            let model = transcription_models()
                .find(|m| m.id == *id)
                .unwrap_or_else(|| panic!("ranked model {id} is not in the catalog"));
            assert!(model.is_offered(), "ranked model {id} is not offered");
        }
        assert_eq!(
            CATALOG.iter().filter(|d| d.recommended).count(),
            PONY_SPEAK_RANKING.iter().filter(|(_, _, r)| *r).count()
        );
    }

    #[test]
    fn every_offered_model_has_mirror_fallbacks_with_hashes() {
        // The mirror fallback is the safety net for HF outages and blocked
        // networks; every catalog.json offered entry must have one.
        // Optional TinyASR entries live on TelegramMessenger/TinyASR and verify
        // pinned LFS SHA-256 digests directly in `catalog::tinyasr::tests`.
        for m in transcription_models().filter(|m| m.is_offered()) {
            let id = format!("{}/{}", m.repository, m.default_file().unwrap().filename);
            let mirrors = mirror_fallbacks(&id);
            assert!(!mirrors.is_empty(), "{}: no mirror fallbacks", id);
            for mirror in &mirrors {
                assert_eq!(
                    mirror.sha256.len(),
                    64,
                    "{}: mirror entry lacks a sha256",
                    id
                );
                assert!(mirror.size_bytes > 0, "{}: mirror entry lacks a size", id);
                assert!(
                    mirror.url.starts_with("https://"),
                    "{}: bad url {}",
                    id,
                    mirror.url
                );
            }
        }
    }

    #[test]
    fn catalog_matches_the_engine_pony_speak_ships() {
        // Every model must be loadable by the transcribe-cpp crate we link.
        let cargo = include_str!("../../Cargo.toml");
        let engine = cargo
            .lines()
            .find_map(|line| {
                line.strip_prefix("transcribe-cpp = { version = \"")
                    .and_then(|rest| rest.split('"').next())
            })
            .expect("Cargo.toml pins a transcribe-cpp version");
        let parse = |v: &str| -> Vec<u32> {
            v.trim_start_matches('v')
                .split(['.', '-', '+'])
                .take(3)
                .map(|p| p.parse().unwrap_or(0))
                .collect()
        };
        assert!(
            parse(&ROOT.transcribe_cpp) <= parse(engine),
            "catalog built for transcribe.cpp {} but Pony Speak links {}",
            ROOT.transcribe_cpp,
            engine
        );
        for m in transcription_models() {
            if let Some(min) = &m.min_engine {
                assert!(
                    parse(min) <= parse(engine),
                    "{} needs transcribe.cpp {min}, Pony Speak links {engine}",
                    m.id
                );
            }
        }
    }

    #[test]
    fn catalog_architectures_are_known_to_capability_probe() {
        let missing: BTreeSet<&str> = CATALOG
            .iter()
            .filter_map(|d| d.caps.architecture.as_deref())
            .filter(|arch| !KNOWN_ARCHES.contains(arch))
            .collect();

        assert!(
            missing.is_empty(),
            "catalog architecture(s) missing from KNOWN_ARCHES: {:?}",
            missing
        );
    }

    #[test]
    fn generated_descriptions_read_naturally() {
        let gigaam = transcription_models()
            .find(|m| m.id == "gigaam-v3-ctc")
            .unwrap();
        assert!(generated_description(gigaam).starts_with("Russian speech-to-text"));
        let whisper = transcription_models()
            .find(|m| m.id == "whisper-tiny")
            .unwrap();
        assert!(generated_description(whisper).contains("-language speech-to-text with"));
    }

    #[test]
    fn extra_offered_qwen3_17b_quants_are_exposed_with_mirror_hashes() {
        let extras = extra_offered_quant_models();
        let filenames: Vec<&str> = extras.iter().map(|(_, f)| f.filename.as_str()).collect();
        assert!(filenames.contains(&"Qwen3-ASR-1.7B-Q5_K_M.gguf"));
        assert!(filenames.contains(&"Qwen3-ASR-1.7B-Q4_K_M.gguf"));
        assert!(filenames.contains(&"whisper-large-v3-turbo-Q4_K_M.gguf"));
        assert!(is_extra_offered_quant(
            "handy-computer/whisper-large-v3-turbo-gguf",
            "whisper-large-v3-turbo-Q4_K_M.gguf"
        ));
        assert!(is_extra_offered_quant(
            "handy-computer/Qwen3-ASR-1.7B-gguf",
            "Qwen3-ASR-1.7B-Q5_K_M.gguf"
        ));
        assert!(is_extra_offered_quant(
            "handy-computer/Qwen3-ASR-1.7B-gguf",
            "Qwen3-ASR-1.7B-Q4_K_M.gguf"
        ));
        assert!(!is_extra_offered_quant(
            "handy-computer/Qwen3-ASR-1.7B-gguf",
            "Qwen3-ASR-1.7B-Q8_0.gguf"
        ));
        for (desc, file) in extras {
            let info =
                desc.to_model_info_for_file(file, &crate::managers::model::DiskStatus::default());
            let mirrors = mirror_fallbacks(&info.id);
            assert!(!mirrors.is_empty(), "{}: missing mirror fallback", info.id);
            assert_eq!(mirrors[0].sha256.len(), 64);
        }
    }

    #[test]
    fn chinese_locale_ranking_promotes_qwen3_and_fun_asr_over_english_centric_models() {
        let qwen = "handy-computer/Qwen3-ASR-0.6B-gguf/Qwen3-ASR-0.6B-Q8_0.gguf";
        let fun_asr = "handy-computer/Fun-ASR-MLT-Nano-2512-gguf/Fun-ASR-MLT-Nano-2512-Q8_0.gguf";
        let nemotron = "handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf/nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf";
        let whisper_med = "handy-computer/whisper-medium-gguf/whisper-medium-Q8_0.gguf";

        // Default / English ranking stays unchanged.
        assert!(
            rank_of_for_language(nemotron, Some("en")) < rank_of_for_language(qwen, Some("en"))
        );
        assert_eq!(rank_of_for_language(qwen, None), rank_of(qwen));

        // Chinese locales promote Qwen3-ASR-0.6B (#1) and Fun-ASR-MLT-Nano (#2).
        for locale in ["zh", "zh-Hans-CN", "zh-Hant-TW", "yue-Hant-HK"] {
            assert_eq!(rank_of_for_language(qwen, Some(locale)), 1, "{locale}");
            assert_eq!(rank_of_for_language(fun_asr, Some(locale)), 2, "{locale}");
            assert!(
                rank_of_for_language(qwen, Some(locale))
                    < rank_of_for_language(whisper_med, Some(locale))
            );
            assert!(
                rank_of_for_language(fun_asr, Some(locale))
                    < rank_of_for_language(nemotron, Some(locale))
            );
        }
    }
}
