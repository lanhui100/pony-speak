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

/// Maximum buffered PCM length (~120 s at 16 kHz, ~7.3 MiB) kept by `TinyAsrStream`
/// so `finalize()` can run a full-context `tinyasr::Transcription` pass that avoids
/// streaming `Session` premature 1.6 s `end_sentence()` cuts and `gap` throttling.
const MAX_STREAM_BUFFER_SAMPLES: usize = (SAMPLE_RATE as usize) * 120;

/// Longest buffered utterance (s) still worth that full-context pass. `finalize`
/// runs under a deadline sized from the *uncommitted* tail, whose CPU floor is
/// 120 s; a clip this short at beam=4 stays inside it, while a longer one could
/// be killed as hung and needlessly re-run as a batch. Longer dictation keeps
/// the streaming result instead.
const FULL_CONTEXT_MAX_SECS: f32 = 30.0;

/// 20 ms frame size at 16 kHz for spike-resistant active-frame RMS estimation.
const RMS_FRAME_SAMPLES: usize = (SAMPLE_RATE as usize) / 50;
/// Minimum clip duration (s) before checking sparse output for quiet-audio VAD rescue,
/// chosen above typical upstream VAD prefill + hangover padding (0.45 s + 1.65 s = 2.10 s).
const QUIET_VAD_RESCUE_MIN_SECS: f32 = 2.8;
/// Minimum active-frame (p90) RMS required to consider the clip speech rather than hiss.
const QUIET_VAD_RESCUE_MIN_RMS: f32 = 0.006;
/// Active-frame (p90) RMS threshold below which speech is quiet enough to be
/// worth a boosted re-decode. This is a linear-amplitude heuristic (not a
/// Silero speech probability) chosen so stationary room noise stays out of
/// the rescue path.
const QUIET_VAD_RESCUE_MAX_RMS: f32 = 0.08;
const QUIET_VAD_RESCUE_TARGET_RMS: f32 = 0.15;
/// Cap gain at 4x (+12 dB) to rescue quiet mics without over-amplifying room noise.
const QUIET_VAD_RESCUE_MAX_GAIN: f32 = 4.0;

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

fn run_transcription_pass(
    models: &tinyasr::Models,
    lang: &str,
    pcm: &[f32],
) -> Result<Vec<tinyasr::Word>, String> {
    let mut transcription = tinyasr::Transcription::new(models, lang, tinyasr::DEFAULT_BEAM)?;
    transcription.push(pcm);
    transcription.finish();

    let mut all_words: Vec<tinyasr::Word> = Vec::new();
    for chunk in transcription {
        all_words.extend(chunk);
    }
    Ok(all_words)
}

fn non_whitespace_char_count(words: &[tinyasr::Word]) -> usize {
    words
        .iter()
        .flat_map(|w| w.text.chars())
        .filter(|c| !c.is_whitespace())
        .count()
}

/// Computes the 90th-percentile 20 ms frame RMS so a single keyboard click or
/// mic pop cannot mask genuinely quiet speech, while pure silence/hiss stays
/// below `QUIET_VAD_RESCUE_MIN_RMS`.
fn p90_frame_rms(pcm: &[f32]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let mut rms_values: Vec<f32> = pcm
        .chunks(RMS_FRAME_SAMPLES)
        .map(|frame| {
            let energy: f32 = frame.iter().map(|&s| s * s).sum();
            (energy / frame.len() as f32).sqrt()
        })
        .collect();
    rms_values.sort_by(|a, b| a.total_cmp(b));
    let idx = ((rms_values.len().saturating_sub(1)) * 9) / 10;
    rms_values[idx]
}

/// Returns a gain-boosted copy of `pcm` when active-frame (p90) RMS indicates
/// quiet speech that TinyASR's stricter internal Silero VAD (`vad_on = 0.50`)
/// may have missed after passing upstream VAD (`0.45`). Returns `None` for
/// silence/hiss or already-loud audio.
fn normalize_quiet_pcm_for_vad(pcm: &[f32]) -> Option<Vec<f32>> {
    let active_rms = p90_frame_rms(pcm);
    if !(QUIET_VAD_RESCUE_MIN_RMS..QUIET_VAD_RESCUE_MAX_RMS).contains(&active_rms) {
        return None;
    }
    let gain = (QUIET_VAD_RESCUE_TARGET_RMS / active_rms).min(QUIET_VAD_RESCUE_MAX_GAIN);
    Some(pcm.iter().map(|&s| (s * gain).clamp(-1.0, 1.0)).collect())
}

/// Compares the first pass and a boosted re-decode by text, not just length: a
/// boost that merely yields more characters (e.g. a longer hallucination on
/// amplified noise) must not replace the first pass. The rescued text is
/// adopted only when the first pass already produced words and the boosted
/// pass extends them (ignoring whitespace).
fn rescued_extends(base: &[tinyasr::Word], rescued: &[tinyasr::Word]) -> bool {
    let base_text: String = base
        .iter()
        .flat_map(|w| w.text.chars())
        .filter(|c| !c.is_whitespace())
        .collect();
    let rescued_text: String = rescued
        .iter()
        .flat_map(|w| w.text.chars())
        .filter(|c| !c.is_whitespace())
        .collect();
    !base_text.is_empty()
        && rescued_text.len() > base_text.len()
        && rescued_text.starts_with(&base_text)
}

/// Runs a full-context `tinyasr::Transcription` pass (`DEFAULT_BEAM`, 3.0 s
/// silence window). When `allow_rescue` is set and a longer clip's output is
/// suspiciously sparse relative to duration, retries once on gain-boosted audio
/// and adopts the result only if it extends the first pass's text.
fn decode_full_context(
    models: &tinyasr::Models,
    lang: &str,
    pcm: &[f32],
    allow_rescue: bool,
) -> Result<Vec<tinyasr::Word>, String> {
    let words = run_transcription_pass(models, lang, pcm)?;
    let audio_secs = pcm.len() as f32 / SAMPLE_RATE as f32;
    let chars = non_whitespace_char_count(&words);

    if allow_rescue
        && audio_secs >= QUIET_VAD_RESCUE_MIN_SECS
        && (chars as f32) < (audio_secs * 1.5)
    {
        if let Some(boosted) = normalize_quiet_pcm_for_vad(pcm) {
            if let Ok(rescued) = run_transcription_pass(models, lang, &boosted) {
                if rescued_extends(&words, &rescued) {
                    return Ok(rescued);
                }
            }
        }
    }

    Ok(words)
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
        let all_words = decode_full_context(&self.models, &lang, pcm, false)?;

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
            models: &self.models,
            session,
            lang,
            committed_words: Vec::new(),
            open_words: Vec::new(),
            tail_words: Vec::new(),
            recorded_pcm: Vec::new(),
            pcm_truncated: false,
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
    models: &'a tinyasr::Models,
    session: tinyasr::Session<'a>,
    lang: String,
    committed_words: Vec<tinyasr::Word>,
    open_words: Vec<tinyasr::Word>,
    tail_words: Vec<tinyasr::Word>,
    recorded_pcm: Vec<f32>,
    pcm_truncated: bool,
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
        if !self.pcm_truncated {
            if self.recorded_pcm.len().saturating_add(pcm.len()) <= MAX_STREAM_BUFFER_SAMPLES {
                self.recorded_pcm.extend_from_slice(pcm);
            } else {
                self.recorded_pcm.clear();
                self.recorded_pcm.shrink_to_fit();
                self.pcm_truncated = true;
            }
        }
        let events = self.session.push(pcm);
        self.apply_events(events);
        self.build_update(false)
    }

    pub fn finalize(&mut self, want_language: bool) -> (StreamUpdate, StreamText, Option<String>) {
        // Drain the buffered PCM immediately so memory is released on exit and
        // any accidental repeat `finalize()` does not re-decode.
        let recorded_pcm = std::mem::take(&mut self.recorded_pcm);
        let mut finalized_by_full_pass = false;

        // Prefer a single full-context `tinyasr::Transcription` pass over the
        // buffered utterance when available (3.0 s silence window, beam=4, no
        // 1.6 s `end_sentence()` cutoff or wall-clock `gap` throttling). Only
        // short utterances qualify: the pass runs under a finalize deadline
        // sized from the uncommitted tail, so an unbounded re-decode of a
        // minute-long recording could be killed as hung. When it yields words,
        // skip `session.finish()` to avoid redundant double decoding.
        let recorded_secs = recorded_pcm.len() as f32 / SAMPLE_RATE as f32;
        if !self.pcm_truncated && !recorded_pcm.is_empty() && recorded_secs <= FULL_CONTEXT_MAX_SECS
        {
            if let Ok(full_words) =
                decode_full_context(self.models, &self.lang, &recorded_pcm, true)
            {
                if non_whitespace_char_count(&full_words) > 0 {
                    self.committed_words = full_words;
                    finalized_by_full_pass = true;
                }
            }
        }

        if !finalized_by_full_pass {
            let prev_open = self.open_words.clone();
            let prev_tail = self.tail_words.clone();
            let prev_audio_committed_ms = self.audio_committed_ms;

            let events = self.session.finish();
            let saw_commit = events.iter().any(|event| match event {
                tinyasr::Event::Commit(words) | tinyasr::Event::Replace(words) => !words.is_empty(),
                _ => false,
            });
            self.apply_events(events);

            // If `finish()` produced no committed result despite live partial
            // words being present (e.g. `compress()` stripped unvoiced trailing
            // frames on a multi-sentence utterance), rescue the last partial
            // words; when `finish()` emitted a fresh partial, prefer it.
            if !saw_commit
                && self.audio_committed_ms == prev_audio_committed_ms
                && (!prev_open.is_empty() || !prev_tail.is_empty())
            {
                let rescue = if !self.open_words.is_empty() || !self.tail_words.is_empty() {
                    let mut words = std::mem::take(&mut self.open_words);
                    words.extend(std::mem::take(&mut self.tail_words));
                    words
                } else {
                    let mut words = prev_open;
                    words.extend(prev_tail);
                    words
                };
                self.committed_words.extend(rescue);
            }
        }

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

/// Returns `true` for scripts and fullwidth forms written without inter-word
/// ASCII spaces (CJK ideographs, kana, Bopomofo, Thai, Lao, Myanmar, Khmer,
/// and CJK/fullwidth punctuation). Excludes Hangul (space-delimited) and shared
/// Western curly quotes/ellipsis so English typography is unaffected.
fn is_no_space_script(c: char) -> bool {
    matches!(
        c,
        '\u{2E80}'..='\u{2EFF}' // CJK Radicals Supplement
            | '\u{2F00}'..='\u{2FDF}' // Kangxi Radicals
            | '\u{3000}'..='\u{303F}' // CJK Symbols and Punctuation
            | '\u{3040}'..='\u{309F}' // Hiragana
            | '\u{30A0}'..='\u{30FF}' // Katakana
            | '\u{3100}'..='\u{312F}' // Bopomofo
            | '\u{3400}'..='\u{4DBF}' // CJK Unified Ideographs Extension A
            | '\u{4E00}'..='\u{9FFF}' // CJK Unified Ideographs
            | '\u{F900}'..='\u{FAFF}' // CJK Compatibility Ideographs
            | '\u{FF00}'..='\u{FFEF}' // Halfwidth and Fullwidth Forms
            | '\u{20000}'..='\u{2EBEF}' // CJK Unified Ideographs Extensions B-F
            | '\u{0E00}'..='\u{0E7F}' // Thai
            | '\u{0E80}'..='\u{0EFF}' // Lao
            | '\u{1000}'..='\u{109F}' // Myanmar
            | '\u{1780}'..='\u{17FF}' // Khmer
    )
}

fn is_closing_or_stop_punct(c: char) -> bool {
    matches!(
        c,
        ',' | '.'
            | ';'
            | ':'
            | '!'
            | '?'
            | ')'
            | ']'
            | '}'
            | '，'
            | '。'
            | '！'
            | '？'
            | '：'
            | '；'
            | '、'
            | '）'
            | '】'
            | '》'
            | '」'
            | '』'
    )
}

fn is_opening_bracket(c: char) -> bool {
    matches!(c, '(' | '[' | '{' | '（' | '【' | '《' | '「' | '『')
}

/// Decides whether an ASCII space should separate `prev_char` and `word`.
///
/// `tinyasr::text::words()` marks every SentencePiece `▁`-prefixed piece (and
/// every sentence-initial CJK unit) with `join = false`, which would otherwise
/// inject spaces between Chinese characters/words. Suppress spaces when both
/// sides belong to a no-space script (or across attached punctuation/brackets)
/// while preserving normal spacing for Latin and mixed-script text.
fn should_insert_space(prev_char: Option<char>, word: &tinyasr::Word) -> bool {
    let Some(prev) = prev_char else {
        return false;
    };
    let Some(next) = word.text.chars().next() else {
        return false;
    };
    if word.join || prev.is_whitespace() || next.is_whitespace() {
        return false;
    }
    if is_closing_or_stop_punct(next) || is_opening_bracket(prev) {
        return false;
    }
    !(is_no_space_script(prev) && is_no_space_script(next))
}

/// Join `tinyasr::Word` tokens into readable text, respecting `Word::join`
/// and suppressing spurious ASCII spaces between no-space CJK characters.
pub fn format_words(words: &[tinyasr::Word]) -> String {
    let mut out = String::new();
    for word in words {
        if word.text.is_empty() {
            continue;
        }
        if should_insert_space(out.chars().next_back(), word) {
            out.push(' ');
        }
        out.push_str(&word.text);
    }
    out
}

/// Format tentative words relative to an existing committed prefix, preserving
/// a leading space if the first tentative word does not `join` onto committed
/// text (except across no-space CJK character boundaries).
fn format_words_after(committed: &[tinyasr::Word], tentative: &[tinyasr::Word]) -> String {
    let mut out = String::new();
    let last_committed_char = committed
        .iter()
        .rev()
        .find_map(|w| w.text.chars().next_back());
    for word in tentative {
        if word.text.is_empty() {
            continue;
        }
        let prev = if out.is_empty() {
            last_committed_char
        } else {
            out.chars().next_back()
        };
        if should_insert_space(prev, word) {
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
    fn format_words_suppresses_spurious_spaces_between_cjk_char_units() {
        // `zh.tzf.gz` emits `join: false` on `▁`-prefixed CJK pieces and
        // sentence-initial characters; Chinese output must stay contiguous.
        let zh_chars = vec![
            w("我", false),
            w("们", true),
            w("今", false),
            w("天", true),
            w("去", false),
            w("。", true),
            w("好", false),
            w("的", true),
        ];
        assert_eq!(format_words(&zh_chars), "我们今天去。好的");

        // Mixed CJK + Latin retains natural spacing around ASCII words.
        let mixed = vec![
            w("今天", false),
            w("用", false),
            w("Rust", false),
            w("写", false),
            w("代码", false),
        ];
        assert_eq!(format_words(&mixed), "今天用 Rust 写代码");

        // English curly quotes & ellipsis must retain inter-word spaces.
        let quoted = vec![w("“Hello.”", false), w("“World”", false)];
        assert_eq!(format_words(&quoted), "“Hello.” “World”");
        let ellipsis = vec![w("Wait…", false), w("“really?”", false)];
        assert_eq!(format_words(&ellipsis), "Wait… “really?”");

        // Fullwidth stop after Latin attaches without a spurious space.
        let latin_stop = vec![w("Hello", false), w("。", false)];
        assert_eq!(format_words(&latin_stop), "Hello。");
    }

    #[test]
    fn format_words_after_preserves_boundary_space_when_not_joining() {
        let committed = vec![w("Hello", false)];
        let tentative = vec![w("world", false)];
        assert_eq!(format_words_after(&committed, &tentative), " world");

        let zh_committed = vec![w("你好", true)];
        let zh_tentative = vec![w("世界", true)];
        assert_eq!(format_words_after(&zh_committed, &zh_tentative), "世界");

        // Even when `tinyasr` emits `join: false` across a CJK sentence or
        // `▁`-prefixed boundary, no ASCII space should be inserted.
        let zh_sentence_end = vec![w("你好。", false)];
        let zh_next = vec![w("我", false), w("来", true), w("了", true)];
        assert_eq!(format_words_after(&zh_sentence_end, &zh_next), "我来了");
    }

    #[test]
    fn normalize_quiet_pcm_for_vad_rescues_only_quiet_speech_even_with_click_spike() {
        // Silence / noise floor is untouched.
        assert!(normalize_quiet_pcm_for_vad(&vec![0.001; RMS_FRAME_SAMPLES * 10]).is_none());
        // Already-loud speech is untouched.
        assert!(normalize_quiet_pcm_for_vad(&vec![0.25; RMS_FRAME_SAMPLES * 10]).is_none());
        // Quiet speech (RMS = 0.03) with a single keyboard click spike (0.85) is still rescued.
        let mut quiet_with_spike = vec![0.03; RMS_FRAME_SAMPLES * 10];
        quiet_with_spike[0] = 0.85;
        let boosted = normalize_quiet_pcm_for_vad(&quiet_with_spike).expect("should boost");
        assert!((boosted[RMS_FRAME_SAMPLES] - 0.12).abs() < 1e-4);
        assert_eq!(boosted[0], 1.0);
    }

    #[test]
    fn rescued_extends_requires_first_pass_prefix_and_longer_text() {
        let base = vec![w("你好", false)];
        let rescued = vec![w("你好", false), w("世界", false)];
        assert!(rescued_extends(&base, &rescued));

        // A boost that yields unrelated text is not a better transcript.
        let unrelated = vec![w("张王李赵", false)];
        assert!(!rescued_extends(&base, &unrelated));

        // An empty first pass cannot be validated by text, so it is not rescued.
        assert!(!rescued_extends(&[], &rescued));

        // Shorter or equal output never replaces the first pass.
        assert!(!rescued_extends(&rescued, &base));
        assert!(!rescued_extends(&base, &base));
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
