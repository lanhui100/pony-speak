//! CPU-only TinyASR backend adapter for the isolated worker process.
//!
//! Keeps all `tinyasr` (GPL-3.0-or-later) calls behind `#[cfg(feature = "tinyasr")]`
//! and translates outputs into `transcribe_cpp` plain-data types so the parent
//! `EngineSupervisor` and `TranscriptionManager` remain engine-agnostic.

use super::protocol::LoadedInfo;
use flate2::read::GzDecoder;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::time::Instant;
use transcribe_cpp::{
    Capabilities, RunOptions, Segment, StreamText, StreamUpdate, TimestampKind, Timings,
    Transcript, Word,
};

const SAMPLE_RATE: i32 = 16_000;
const MAX_TINYASR_THREADS: usize = 4;

/// Valid uncompressed TinyASR model magic prefixes (`TZF1`..=`TZF7`).
const TZF_MAGICS: &[[u8; 4]] = &[
    *b"TZF1", *b"TZF2", *b"TZF3", *b"TZF4", *b"TZF5", *b"TZF6", *b"TZF7",
];

pub fn is_valid_tzf_magic(header: &[u8]) -> bool {
    header.len() >= 4 && TZF_MAGICS.iter().any(|m| &header[..4] == m)
}

fn read_maybe_gzip(path: &Path) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| format!("Failed to open '{}': {e}", path.display()))?;
    let mut reader = BufReader::new(file);
    let head = reader
        .fill_buf()
        .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
    let is_gzip = head.len() >= 2 && head[0] == 0x1f && head[1] == 0x8b;

    let mut out = Vec::new();
    if is_gzip {
        let mut decoder = GzDecoder::new(reader);
        decoder
            .read_to_end(&mut out)
            .map_err(|e| format!("Failed to decompress gzip '{}': {e}", path.display()))?;
    } else {
        reader
            .read_to_end(&mut out)
            .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
    }
    Ok(out)
}

pub struct TinyAsrSession {
    models: tinyasr::Models,
}

impl TinyAsrSession {
    pub fn load(asr_path: &Path, vad_path: Option<&Path>) -> Result<(Self, LoadedInfo), String> {
        let vad_path = vad_path.ok_or_else(|| {
            "TinyASR requires silero_vad.onnx(.gz); download it via Model Manager or place it in the models directory".to_string()
        })?;

        let asr_bytes = read_maybe_gzip(asr_path)?;
        if !is_valid_tzf_magic(&asr_bytes) {
            return Err(format!(
                "Invalid TinyASR model header in '{}': expected TZF1..TZF7",
                asr_path.display()
            ));
        }
        let vad_bytes = read_maybe_gzip(vad_path)?;

        let mut models = tinyasr::Models::load(tinyasr::Files {
            asr: &asr_bytes,
            vad: &vad_bytes,
        })
        .map_err(|e| format!("Failed to load TinyASR model '{}': {e}", asr_path.display()))?;

        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, MAX_TINYASR_THREADS))
            .unwrap_or(2);
        models.set_threads(threads);

        let languages: Vec<String> = models.langs().into_iter().map(str::to_string).collect();
        let info = LoadedInfo {
            arch: "tinyasr".to_string(),
            variant: "int4".to_string(),
            backend: "cpu".to_string(),
            device: format!("CPU (TinyASR SIMD, {threads} threads)"),
            device_uuid: None,
            on_gpu: false,
            capabilities: Capabilities {
                native_sample_rate: SAMPLE_RATE,
                languages,
                translate_target_languages: Vec::new(),
                max_timestamp_kind: TimestampKind::Word,
                supports_language_detect: false,
                supports_translate: false,
                supports_streaming: true,
                supports_spec_decode: false,
                max_audio_ms: 0,
            },
            supports_initial_prompt: false,
            supports_long_form: true,
            supports_vocabulary: false,
        };

        Ok((Self { models }, info))
    }

    fn resolve_language(&self, requested: Option<&str>) -> Result<String, String> {
        resolve_language_from_list(&self.models.langs(), requested)
    }

    pub fn run(&self, pcm: &[f32], options: &RunOptions) -> Result<Transcript, String> {
        let started = Instant::now();
        let lang = self.resolve_language(options.language.as_deref())?;

        let mut transcription =
            tinyasr::Transcription::new(&self.models, &lang, tinyasr::DEFAULT_BEAM)?;
        transcription.push(pcm);
        transcription.finish();

        let mut all_words: Vec<tinyasr::Word> = Vec::new();
        for chunk in transcription {
            all_words.extend(chunk);
        }

        let text = format_words(&all_words);
        let words: Vec<Word> = all_words
            .iter()
            .map(|w| Word {
                t0_ms: (w.start * 1000.0).round() as i64,
                t1_ms: (w.end * 1000.0).round() as i64,
                seg_index: 0,
                first_token: 0,
                n_tokens: 0,
                text: w.text.clone(),
            })
            .collect();

        let segments = if text.is_empty() {
            Vec::new()
        } else {
            let t0_ms = words.first().map_or(0, |w| w.t0_ms);
            let t1_ms = words.last().map_or(0, |w| w.t1_ms);
            vec![Segment {
                t0_ms,
                t1_ms,
                first_word: 0,
                n_words: words.len() as i32,
                first_token: 0,
                n_tokens: 0,
                text: text.clone(),
                speaker_id: 0,
            }]
        };

        let decode_ms = started.elapsed().as_secs_f32() * 1000.0;
        Ok(Transcript {
            raw_text: text.clone(),
            text,
            language: Some(lang),
            timestamp_kind: TimestampKind::Word,
            segments,
            speaker_segments: Vec::new(),
            words,
            tokens: Vec::new(),
            timings: Timings {
                load_ms: 0.0,
                mel_ms: 0.0,
                encode_ms: 0.0,
                decode_ms,
            },
        })
    }

    pub fn stream(&self, options: &RunOptions) -> Result<TinyAsrStream<'_>, String> {
        let lang = self.resolve_language(options.language.as_deref())?;
        let session = tinyasr::Session::new(&self.models, &lang, tinyasr::Options::default())?;
        Ok(TinyAsrStream {
            session,
            lang,
            committed_words: Vec::new(),
            open_words: Vec::new(),
            tail_words: Vec::new(),
            prev_committed: String::new(),
            prev_tentative: String::new(),
            revision: 0,
            input_samples: 0,
            input_received_ms: 0,
            audio_committed_ms: 0,
        })
    }
}

pub struct TinyAsrStream<'a> {
    session: tinyasr::Session<'a>,
    lang: String,
    committed_words: Vec<tinyasr::Word>,
    open_words: Vec<tinyasr::Word>,
    tail_words: Vec<tinyasr::Word>,
    prev_committed: String,
    prev_tentative: String,
    revision: i32,
    input_samples: i64,
    input_received_ms: i64,
    audio_committed_ms: i64,
}

impl<'a> TinyAsrStream<'a> {
    pub fn feed(&mut self, pcm: &[f32]) -> (StreamUpdate, Option<StreamText>) {
        self.input_samples = self.input_samples.saturating_add(pcm.len() as i64);
        self.input_received_ms = self.input_samples.saturating_mul(1000) / SAMPLE_RATE as i64;
        let events = self.session.push(pcm);
        self.apply_events(events);
        self.build_update(false)
    }

    pub fn finalize(&mut self, want_language: bool) -> (StreamUpdate, StreamText, Option<String>) {
        let events = self.session.finish();
        self.apply_events(events);
        self.open_words.clear();
        self.tail_words.clear();
        self.audio_committed_ms = self.input_received_ms;

        let (update, maybe_text) = self.build_update(true);
        let text = maybe_text.unwrap_or_else(|| self.current_stream_text());
        let language = want_language.then(|| self.lang.clone());
        (update, text, language)
    }

    fn apply_events(&mut self, events: Vec<tinyasr::Event>) {
        for event in events {
            match event {
                tinyasr::Event::Commit(words) => {
                    if let Some(last) = words.last() {
                        self.audio_committed_ms = self
                            .audio_committed_ms
                            .max((last.end * 1000.0).round() as i64);
                    }
                    self.committed_words.extend(words);
                }
                tinyasr::Event::Replace(words) => {
                    if let Some(last) = words.last() {
                        self.audio_committed_ms = self
                            .audio_committed_ms
                            .max((last.end * 1000.0).round() as i64);
                    }
                    self.committed_words = words;
                }
                tinyasr::Event::Partial { open, tail } => {
                    self.open_words = open;
                    self.tail_words = tail;
                }
                tinyasr::Event::Eou { .. } => {}
            }
        }
    }

    fn current_stream_text(&self) -> StreamText {
        let committed = format_words(&self.committed_words);
        let mut tentative_words = Vec::with_capacity(self.open_words.len() + self.tail_words.len());
        tentative_words.extend_from_slice(&self.open_words);
        tentative_words.extend_from_slice(&self.tail_words);
        let tentative = format_words_after(&self.committed_words, &tentative_words);

        let full = if committed.is_empty() {
            tentative.trim_start().to_string()
        } else if tentative.is_empty() {
            committed.clone()
        } else {
            format!("{committed}{tentative}")
        };

        StreamText {
            full,
            committed,
            tentative,
        }
    }

    fn build_update(&mut self, is_final: bool) -> (StreamUpdate, Option<StreamText>) {
        let text = self.current_stream_text();
        let committed_changed = text.committed != self.prev_committed;
        let tentative_changed = text.tentative != self.prev_tentative;
        let result_changed = committed_changed || tentative_changed || is_final;

        if result_changed {
            self.revision += 1;
            self.prev_committed = text.committed.clone();
            self.prev_tentative = text.tentative.clone();
        }

        let buffered_ms = if is_final {
            0
        } else {
            (self.input_received_ms - self.audio_committed_ms).max(0)
        };

        let update = StreamUpdate {
            result_changed,
            is_final,
            revision: self.revision,
            input_received_ms: self.input_received_ms,
            audio_committed_ms: self.audio_committed_ms,
            buffered_ms,
            committed_changed,
            tentative_changed,
        };

        let emitted = (committed_changed || tentative_changed || is_final).then_some(text);
        (update, emitted)
    }
}

/// Join `tinyasr::Word` tokens into readable text, respecting `Word::join`
/// (which is `true` when no leading space should be inserted, e.g. CJK or punctuation).
pub fn format_words(words: &[tinyasr::Word]) -> String {
    let mut out = String::new();
    for word in words {
        if word.text.is_empty() {
            continue;
        }
        if !out.is_empty() && !word.join {
            out.push(' ');
        }
        out.push_str(&word.text);
    }
    out
}

/// Format tentative words relative to an existing committed prefix, preserving
/// a leading space if the first tentative word does not `join` onto committed text.
fn format_words_after(committed: &[tinyasr::Word], tentative: &[tinyasr::Word]) -> String {
    let mut out = String::new();
    let has_committed = committed.iter().any(|w| !w.text.is_empty());
    for word in tentative {
        if word.text.is_empty() {
            continue;
        }
        let need_space = if out.is_empty() {
            has_committed && !word.join
        } else {
            !word.join
        };
        if need_space {
            out.push(' ');
        }
        out.push_str(&word.text);
    }
    out
}

fn lang_tag_eq(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes().zip(b.bytes()).all(|(x, y)| {
            x.eq_ignore_ascii_case(&y) || (matches!(x, b'-' | b'_') && matches!(y, b'-' | b'_'))
        })
}

fn resolve_language_from_list(langs: &[&str], requested: Option<&str>) -> Result<String, String> {
    let normalized = requested
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));

    if let Some(req) = normalized {
        if let Some(&exact) = langs.iter().find(|&&l| lang_tag_eq(l, req)) {
            return Ok(exact.to_string());
        }
        // Normalize BCP-47 subtags like `zh-Hans`, `zh-CN`, `en-US` to base code.
        let base = req.split(['-', '_']).next().unwrap_or(req);
        if let Some(&matched) = langs.iter().find(|&&l| {
            l.eq_ignore_ascii_case(base)
                || l.split(['-', '_'])
                    .next()
                    .is_some_and(|lb| lb.eq_ignore_ascii_case(base))
        }) {
            return Ok(matched.to_string());
        }
        return Err(format!(
            "Language '{}' is not supported by this TinyASR pack (supported: {})",
            req,
            langs.join(", ")
        ));
    }

    let same_base = langs.first().is_some_and(|first| {
        let base = first.split(['-', '_']).next().unwrap_or(first);
        langs.iter().all(|l| {
            l.split(['-', '_'])
                .next()
                .is_some_and(|lb| lb.eq_ignore_ascii_case(base))
        })
    });
    if langs.len() == 1 || same_base {
        Ok(langs[0].to_string())
    } else {
        Err(format!(
            "TinyASR multilingual pack ({}) requires an explicit single language",
            langs.join(", ")
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(text: &str, join: bool) -> tinyasr::Word {
        tinyasr::Word {
            text: text.to_string(),
            start: 0.0,
            end: 0.5,
            join,
        }
    }

    #[test]
    fn format_words_respects_join_for_english_and_cjk() {
        let en = vec![
            w("Hello", false),
            w(",", true),
            w("world", false),
            w("!", true),
        ];
        assert_eq!(format_words(&en), "Hello, world!");

        let zh = vec![
            w("你好", true),
            w("，", true),
            w("世界", true),
            w("。", true),
        ];
        assert_eq!(format_words(&zh), "你好，世界。");
    }

    #[test]
    fn format_words_after_preserves_boundary_space_when_not_joining() {
        let committed = vec![w("Hello", false)];
        let tentative = vec![w("world", false)];
        assert_eq!(format_words_after(&committed, &tentative), " world");

        let zh_committed = vec![w("你好", true)];
        let zh_tentative = vec![w("世界", true)];
        assert_eq!(format_words_after(&zh_committed, &zh_tentative), "世界");
    }

    #[test]
    fn valid_tzf_magic_checks_versions_1_to_7() {
        assert!(is_valid_tzf_magic(b"TZF1rest"));
        assert!(is_valid_tzf_magic(b"TZF7rest"));
        assert!(!is_valid_tzf_magic(b"GGUFrest"));
        assert!(!is_valid_tzf_magic(b"TZF"));
    }

    #[test]
    fn format_words_after_handles_leading_empty_tentative_word() {
        let committed = vec![w("Hello", false)];
        let tentative = vec![w("", false), w("world", false)];
        assert_eq!(format_words_after(&committed, &tentative), " world");
    }

    #[test]
    fn resolve_language_normalizes_separators_and_enforces_single_lang() {
        assert_eq!(
            resolve_language_from_list(&["uz-Latn", "uz-Cyrl"], Some("uz_cyrl")).unwrap(),
            "uz-Cyrl"
        );
        assert_eq!(
            resolve_language_from_list(&["zh"], Some("zh-Hans")).unwrap(),
            "zh"
        );
        assert_eq!(
            resolve_language_from_list(&["zh"], Some("auto")).unwrap(),
            "zh"
        );
        assert_eq!(
            resolve_language_from_list(&["zh-Hans", "zh-Hant"], Some("auto")).unwrap(),
            "zh-Hans"
        );
        assert_eq!(
            resolve_language_from_list(&["zh-Hans", "zh-Hant"], Some("zh-Hant")).unwrap(),
            "zh-Hant"
        );
        assert!(resolve_language_from_list(&["en", "ru", "uk"], None).is_err());
        assert!(resolve_language_from_list(&["en", "ru", "uk"], Some("auto")).is_err());
        assert!(resolve_language_from_list(&["en", "ru", "uk"], Some("fr")).is_err());
    }

    /// Real end-to-end acceptance test against an actual `.tzf.gz` model and
    /// `silero_vad.onnx.gz` on disk. Set `PONY_SPEAK_TINYASR_MODEL` and
    /// `PONY_SPEAK_TINYASR_VAD` (and optional `PONY_SPEAK_TINYASR_WAV` 16 kHz mono WAV).
    #[test]
    #[ignore]
    fn real_tinyasr_model_load_batch_and_stream() {
        use crate::managers::model_capabilities::{
            CapabilityProber, Compatibility, CompositeProber,
        };

        let model_path = Path::new(
            &std::env::var("PONY_SPEAK_TINYASR_MODEL").expect("set PONY_SPEAK_TINYASR_MODEL"),
        )
        .to_path_buf();
        let vad_path = Path::new(
            &std::env::var("PONY_SPEAK_TINYASR_VAD").expect("set PONY_SPEAK_TINYASR_VAD"),
        )
        .to_path_buf();

        // 1. Prober validates real gzipped TZF header.
        let probe = CompositeProber.probe_file(&model_path);
        assert_eq!(probe.verdict, Compatibility::Compatible);
        assert_eq!(probe.architecture.as_deref(), Some("tinyasr"));
        assert_eq!(probe.supports_streaming, Some(true));
        assert_eq!(probe.supports_language_detect, Some(false));

        // 2. Load real model + companion Silero VAD.
        let t0 = Instant::now();
        let (session, info) =
            TinyAsrSession::load(&model_path, Some(&vad_path)).expect("load real TinyASR model");
        let load_ms = t0.elapsed().as_millis();
        assert_eq!(info.arch, "tinyasr");
        assert!(!info.on_gpu);
        assert!(info.capabilities.supports_streaming);
        assert!(!info.capabilities.supports_language_detect);
        assert!(!info.capabilities.languages.is_empty());

        // 3. Prepare audio (optional real WAV, else 2.0s silence + gentle tone).
        let pcm: Vec<f32> = if let Ok(wav) = std::env::var("PONY_SPEAK_TINYASR_WAV") {
            crate::audio_toolkit::read_wav_samples(Path::new(&wav)).expect("read test wav")
        } else {
            vec![0.0f32; SAMPLE_RATE as usize * 2]
        };

        // 4. Batch run.
        let mut opts = RunOptions::default();
        opts.language = Some(info.capabilities.languages[0].clone());
        let transcript = session.run(&pcm, &opts).expect("batch transcribe");
        assert_eq!(
            transcript.language.as_deref(),
            Some(info.capabilities.languages[0].as_str())
        );

        // 5. Streaming feed (160 ms chunks) + finalize.
        let mut stream = session.stream(&opts).expect("start stream");
        let chunk_len = (SAMPLE_RATE as usize) * 160 / 1000;
        let mut last_received_ms = 0;
        for chunk in pcm.chunks(chunk_len) {
            let (upd, _text) = stream.feed(chunk);
            assert!(upd.input_received_ms >= last_received_ms);
            assert!(!upd.is_final);
            last_received_ms = upd.input_received_ms;
        }
        let expected_ms = (pcm.len() as i64 * 1000) / SAMPLE_RATE as i64;
        assert_eq!(last_received_ms, expected_ms);

        let (final_upd, final_text, final_lang) = stream.finalize(true);
        assert!(final_upd.is_final);
        assert_eq!(final_upd.buffered_ms, 0);
        assert_eq!(
            final_lang.as_deref(),
            Some(info.capabilities.languages[0].as_str())
        );
        eprintln!(
            "[TinyASR E2E] load={}ms langs={:?} batch_text={:?} stream_text={:?}",
            load_ms, info.capabilities.languages, transcript.text, final_text.full
        );
    }
}
