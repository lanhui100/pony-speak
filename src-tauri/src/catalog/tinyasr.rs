//! Bundled catalog entries for the optional TinyASR engine (`--features tinyasr`).
//!
//! Kept separate from `catalog.json` so `catalog.json` stays byte-identical to
//! `@handy-computer/models` (`bun run check:catalog`) and default MIT builds do
//! not surface GPL-backed TinyASR entries.

use crate::managers::model::{ModelDescriptor, ModelSource, QuantFile};
use crate::managers::model_capabilities::{CapabilityProbe, Compatibility};

/// Hugging Face repository publishing official TinyASR `.tzf.gz` packs and
/// the companion Silero VAD weights.
pub const TINYASR_REPO_ID: &str = "TelegramMessenger/TinyASR";

/// Immutable commit SHA pinned from `TelegramMessenger/TinyASR` so downloaded
/// bytes match the verified LFS SHA-256 digests below.
pub const TINYASR_REVISION: &str = "7a22af6ecb5b28aab96afb92be6b528b079a4d7d";

/// Companion Silero VAD ONNX file required by `tinyasr::Models::load`.
pub struct TinyAsrVadFile {
    pub repo_id: &'static str,
    pub revision: &'static str,
    pub filename: &'static str,
    pub size_bytes: u64,
    pub sha256: &'static str,
}

pub const TINYASR_VAD: TinyAsrVadFile = TinyAsrVadFile {
    repo_id: TINYASR_REPO_ID,
    revision: TINYASR_REVISION,
    filename: "models/silero_vad.onnx.gz",
    size_bytes: 1_936_861,
    sha256: "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
};

struct TinyAsrPack {
    name: &'static str,
    description: &'static str,
    filename: &'static str,
    size_bytes: u64,
    sha256: &'static str,
    languages: &'static [&'static str],
}

const TINYASR_PACKS: &[TinyAsrPack] = &[
    TinyAsrPack {
        name: "TinyASR Chinese",
        description: "Ultra-lightweight CPU streaming speech-to-text for Chinese (37 MB, int4).",
        filename: "models/zh.tzf.gz",
        size_bytes: 37_248_428,
        sha256: "533cd1ccf30fc6f4e0308dfa81f80f0323bacc51a927c1850a24e7a8e176bb59",
        languages: &["zh-Hans", "zh-Hant"],
    },
    TinyAsrPack {
        name: "TinyASR English / Russian / Ukrainian",
        description: "Ultra-lightweight CPU streaming speech-to-text for English, Russian, and Ukrainian (33 MB, int4).",
        filename: "models/en-ru-uk.tzf.gz",
        size_bytes: 33_400_935,
        sha256: "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53",
        languages: &["en", "ru", "uk"],
    },
    TinyAsrPack {
        name: "TinyASR Cantonese",
        description: "Ultra-lightweight CPU streaming speech-to-text for Cantonese (40 MB, int4).",
        filename: "models/yue.tzf.gz",
        size_bytes: 39_728_127,
        sha256: "8e7cce5aed5c546930259bb7f0eb5073b72194c2a403775b5b30e00c32fec29e",
        languages: &["yue"],
    },
    TinyAsrPack {
        name: "TinyASR Japanese",
        description: "Ultra-lightweight CPU streaming speech-to-text for Japanese (39 MB, int4).",
        filename: "models/ja.tzf.gz",
        size_bytes: 38_764_152,
        sha256: "a45ae9ceefd835f445129186d305162ee40a2c7603b2c8bd762e4a51cbb303d7",
        languages: &["ja"],
    },
    TinyAsrPack {
        name: "TinyASR Korean",
        description: "Ultra-lightweight CPU streaming speech-to-text for Korean (38 MB, int4).",
        filename: "models/ko.tzf.gz",
        size_bytes: 37_771_646,
        sha256: "90628502ceb88b0d06f7d47a0d01f2a2c5be7ff5df940050c8a58837396a24f0",
        languages: &["ko"],
    },
];

/// Build normalized [`ModelDescriptor`] entries for all bundled TinyASR packs.
pub fn tinyasr_descriptors() -> Vec<ModelDescriptor> {
    TINYASR_PACKS
        .iter()
        .map(|pack| ModelDescriptor {
            id: format!("{TINYASR_REPO_ID}/{}", pack.filename),
            source: ModelSource::HuggingFace {
                repo_id: TINYASR_REPO_ID.to_string(),
                revision: TINYASR_REVISION.to_string(),
            },
            name: pack.name.to_string(),
            description: pack.description.to_string(),
            caps: CapabilityProbe {
                verdict: Compatibility::Compatible,
                display_name: None,
                architecture: Some("tinyasr".to_string()),
                variant: Some("int4".to_string()),
                languages: Some(pack.languages.iter().map(|s| (*s).to_string()).collect()),
                supports_streaming: Some(true),
                supports_translation: Some(false),
                supports_language_detect: Some(false),
            },
            files: vec![QuantFile {
                filename: pack.filename.to_string(),
                quant: "INT4".to_string(),
                size_bytes: pack.size_bytes,
            }],
            default_quant: Some("INT4".to_string()),
            speed_score: 0.90,
            accuracy_score: 0.72,
            recommended_rank: None,
            recommended: false,
        })
        .collect()
}

/// Look up the pinned SHA-256 digest for a TinyASR model pack or companion VAD file.
pub fn tinyasr_sha256(repo_id: &str, filename: &str) -> Option<&'static str> {
    if repo_id != TINYASR_REPO_ID {
        return None;
    }
    if filename == TINYASR_VAD.filename {
        return Some(TINYASR_VAD.sha256);
    }
    TINYASR_PACKS
        .iter()
        .find(|p| p.filename == filename)
        .map(|p| p.sha256)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tinyasr_catalog_entries_have_valid_pins_and_hashes() {
        assert_eq!(TINYASR_REVISION.len(), 40);
        assert_eq!(TINYASR_VAD.sha256.len(), 64);
        assert!(TINYASR_VAD.size_bytes > 0);
        assert_eq!(
            tinyasr_sha256(TINYASR_REPO_ID, TINYASR_VAD.filename),
            Some(TINYASR_VAD.sha256)
        );

        let descriptors = tinyasr_descriptors();
        assert_eq!(descriptors.len(), TINYASR_PACKS.len());
        for (pack, desc) in TINYASR_PACKS.iter().zip(descriptors.iter()) {
            assert_eq!(pack.sha256.len(), 64, "{} bad sha256", pack.filename);
            assert!(pack.size_bytes > 0, "{} zero size", pack.filename);
            assert_eq!(
                tinyasr_sha256(TINYASR_REPO_ID, pack.filename),
                Some(pack.sha256)
            );
            assert_eq!(desc.caps.architecture.as_deref(), Some("tinyasr"));
            assert_eq!(desc.caps.supports_streaming, Some(true));
            assert_eq!(desc.caps.supports_language_detect, Some(false));
            assert_eq!(desc.caps.supports_translation, Some(false));
            for lang in pack.languages {
                let canonical = crate::managers::model::canonical_language_code(lang);
                assert!(
                    !canonical.is_empty(),
                    "TinyASR language {lang} must canonicalize cleanly"
                );
            }
        }
    }
}
