//! Standalone evaluation runner for TinyASR Chinese (`zh.tzf.gz` + `silero_vad.onnx.gz`).
//!
//! Usage:
//!   cargo build --manifest-path src-tauri/Cargo.toml --example eval_tinyasr --features tinyasr
//!   /tmp/pony-eval/target-asr/debug/examples/eval_tinyasr \
//!     --models-dir /tmp/pony-eval/models \
//!     --manifest /path/to/manifest.jsonl \
//!     --output /path/to/output.jsonl

#[cfg(feature = "tinyasr")]
mod app {
    use flate2::read::GzDecoder;
    use serde::{Deserialize, Serialize};
    use std::env;
    use std::fs::{self, File};
    use std::io::{BufRead, BufReader, BufWriter, Read, Write};
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    const EXPECTED_SAMPLE_RATE: u32 = 16_000;
    const MAX_TINYASR_THREADS: usize = 4;

    const TZF_MAGICS: &[[u8; 4]] = &[
        *b"TZF1", *b"TZF2", *b"TZF3", *b"TZF4", *b"TZF5", *b"TZF6", *b"TZF7",
    ];

    #[derive(Debug, Deserialize)]
    struct ManifestEntry {
        id: String,
        track: String,
        wav_path: String,
    }

    #[derive(Debug, Serialize)]
    struct EvalWord {
        text: String,
        t0_ms: i64,
        t1_ms: i64,
    }

    #[derive(Debug, Serialize)]
    struct EvalResult {
        id: String,
        track: String,
        raw_text: String,
        decode_ms: f64,
        audio_duration_ms: f64,
        rtf: f64,
        words: Vec<EvalWord>,
    }

    struct CliArgs {
        models_dir: PathBuf,
        manifest: PathBuf,
        output: PathBuf,
    }

    fn parse_args() -> Result<CliArgs, String> {
        let mut args = env::args().skip(1);
        let mut models_dir: Option<PathBuf> = None;
        let mut manifest: Option<PathBuf> = None;
        let mut output: Option<PathBuf> = None;

        while let Some(flag) = args.next() {
            match flag.as_str() {
                "--models-dir" => {
                    models_dir =
                        Some(PathBuf::from(args.next().ok_or_else(|| {
                            "Missing value for --models-dir".to_string()
                        })?));
                }
                "--manifest" => {
                    manifest = Some(PathBuf::from(
                        args.next()
                            .ok_or_else(|| "Missing value for --manifest".to_string())?,
                    ));
                }
                "--output" => {
                    output = Some(PathBuf::from(
                        args.next()
                            .ok_or_else(|| "Missing value for --output".to_string())?,
                    ));
                }
                "-h" | "--help" => {
                    return Err(
                        "Usage: eval_tinyasr --models-dir <dir> --manifest <jsonl> --output <jsonl>"
                            .to_string(),
                    );
                }
                other => {
                    return Err(format!("Unknown argument: {other}"));
                }
            }
        }

        Ok(CliArgs {
            models_dir: models_dir.ok_or_else(|| "Missing required --models-dir".to_string())?,
            manifest: manifest.ok_or_else(|| "Missing required --manifest".to_string())?,
            output: output.ok_or_else(|| "Missing required --output".to_string())?,
        })
    }

    fn is_valid_tzf_magic(header: &[u8]) -> bool {
        header.len() >= 4 && TZF_MAGICS.iter().any(|m| &header[..4] == m)
    }

    fn read_maybe_gzip(path: &Path) -> Result<Vec<u8>, String> {
        let file =
            File::open(path).map_err(|e| format!("Failed to open '{}': {e}", path.display()))?;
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

    fn find_model_file(dir: &Path, candidates: &[&str]) -> Result<PathBuf, String> {
        for name in candidates {
            let p = dir.join(name);
            if p.is_file() {
                return Ok(p);
            }
        }
        Err(format!(
            "Could not find any of {:?} in '{}'",
            candidates,
            dir.display()
        ))
    }

    fn load_wav_pcm16_mono_16k(path: &Path) -> Result<Vec<f32>, String> {
        let mut reader = hound::WavReader::open(path)
            .map_err(|e| format!("Failed to open WAV '{}': {e}", path.display()))?;
        let spec = reader.spec();
        if spec.channels != 1 {
            return Err(format!(
                "Expected mono WAV (1 channel) in '{}', got {}",
                path.display(),
                spec.channels
            ));
        }
        if spec.sample_rate != EXPECTED_SAMPLE_RATE {
            return Err(format!(
                "Expected {} Hz WAV in '{}', got {} Hz",
                EXPECTED_SAMPLE_RATE,
                path.display(),
                spec.sample_rate
            ));
        }
        if spec.sample_format != hound::SampleFormat::Int || spec.bits_per_sample != 16 {
            return Err(format!(
                "Expected 16-bit integer PCM WAV in '{}', got {:?} {}-bit",
                path.display(),
                spec.sample_format,
                spec.bits_per_sample
            ));
        }

        let samples: Result<Vec<f32>, _> = reader
            .samples::<i16>()
            .map(|s| s.map(|v| v as f32 / 32768.0))
            .collect();
        samples.map_err(|e| format!("Failed to decode WAV samples '{}': {e}", path.display()))
    }

    fn is_no_space_script(c: char) -> bool {
        matches!(
            c,
            '\u{2E80}'..='\u{2EFF}'
                | '\u{2F00}'..='\u{2FDF}'
                | '\u{3000}'..='\u{303F}'
                | '\u{3040}'..='\u{309F}'
                | '\u{30A0}'..='\u{30FF}'
                | '\u{3100}'..='\u{312F}'
                | '\u{3400}'..='\u{4DBF}'
                | '\u{4E00}'..='\u{9FFF}'
                | '\u{F900}'..='\u{FAFF}'
                | '\u{FF00}'..='\u{FFEF}'
                | '\u{20000}'..='\u{2EBEF}'
                | '\u{0E00}'..='\u{0E7F}'
                | '\u{0E80}'..='\u{0EFF}'
                | '\u{1000}'..='\u{109F}'
                | '\u{1780}'..='\u{17FF}'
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

    fn format_words(words: &[tinyasr::Word]) -> String {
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

    fn resolve_zh_lang(langs: &[&str]) -> Result<String, String> {
        if let Some(&exact) = langs.iter().find(|&&l| l.eq_ignore_ascii_case("zh")) {
            return Ok(exact.to_string());
        }
        if let Some(&pref) = langs.iter().find(|&&l| {
            l.split(['-', '_'])
                .next()
                .is_some_and(|b| b.eq_ignore_ascii_case("zh"))
        }) {
            return Ok(pref.to_string());
        }
        Err(format!(
            "Chinese language ('zh') not found in TinyASR model (supported: {})",
            langs.join(", ")
        ))
    }

    fn decode_full_context(
        models: &tinyasr::Models,
        lang: &str,
        pcm: &[f32],
    ) -> Result<Vec<tinyasr::Word>, String> {
        let mut transcription = tinyasr::Transcription::new(models, lang, tinyasr::DEFAULT_BEAM)?;
        transcription.push(pcm);
        transcription.finish();

        let mut all_words = Vec::new();
        for chunk in transcription {
            all_words.extend(chunk);
        }
        Ok(all_words)
    }

    pub fn run() -> Result<(), String> {
        let args = parse_args()?;

        let asr_path = find_model_file(&args.models_dir, &["zh.tzf.gz", "zh.tzf"])?;
        let vad_path =
            find_model_file(&args.models_dir, &["silero_vad.onnx.gz", "silero_vad.onnx"])?;

        let asr_bytes = read_maybe_gzip(&asr_path)?;
        if !is_valid_tzf_magic(&asr_bytes) {
            return Err(format!(
                "Invalid TinyASR model header in '{}': expected TZF1..TZF7",
                asr_path.display()
            ));
        }
        let vad_bytes = read_maybe_gzip(&vad_path)?;

        let mut models = tinyasr::Models::load(tinyasr::Files {
            asr: &asr_bytes,
            vad: &vad_bytes,
        })
        .map_err(|e| format!("Failed to load TinyASR model '{}': {e}", asr_path.display()))?;

        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, MAX_TINYASR_THREADS))
            .unwrap_or(2);
        models.set_threads(threads);

        let lang = resolve_zh_lang(&models.langs())?;
        eprintln!(
            "Loaded TinyASR model '{}' (lang={}, threads={}, beam={})",
            asr_path.display(),
            lang,
            threads,
            tinyasr::DEFAULT_BEAM
        );

        let manifest_file = File::open(&args.manifest)
            .map_err(|e| format!("Failed to open manifest '{}': {e}", args.manifest.display()))?;
        let reader = BufReader::new(manifest_file);

        if let Some(parent) = args.output.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!(
                        "Failed to create output directory '{}': {e}",
                        parent.display()
                    )
                })?;
            }
        }
        let out_file = File::create(&args.output)
            .map_err(|e| format!("Failed to create output '{}': {e}", args.output.display()))?;
        let mut writer = BufWriter::new(out_file);

        let mut processed = 0usize;
        for (line_idx, line) in reader.lines().enumerate() {
            let line =
                line.map_err(|e| format!("Failed to read manifest line {}: {e}", line_idx + 1))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let entry: ManifestEntry = serde_json::from_str(trimmed)
                .map_err(|e| format!("Invalid JSON on manifest line {}: {e}", line_idx + 1))?;

            let pcm = load_wav_pcm16_mono_16k(Path::new(&entry.wav_path))?;
            let audio_duration_ms = (pcm.len() as f64 / EXPECTED_SAMPLE_RATE as f64) * 1000.0;

            let started = Instant::now();
            let all_words = decode_full_context(&models, &lang, &pcm)?;
            let decode_ms = started.elapsed().as_secs_f64() * 1000.0;

            let rtf = if audio_duration_ms > 0.0 {
                decode_ms / audio_duration_ms
            } else {
                0.0
            };

            let raw_text = format_words(&all_words);
            let words: Vec<EvalWord> = all_words
                .iter()
                .map(|w| EvalWord {
                    text: w.text.clone(),
                    t0_ms: (w.start * 1000.0).round() as i64,
                    t1_ms: (w.end * 1000.0).round() as i64,
                })
                .collect();

            let result = EvalResult {
                id: entry.id,
                track: entry.track,
                raw_text,
                decode_ms,
                audio_duration_ms,
                rtf,
                words,
            };

            let json = serde_json::to_string(&result)
                .map_err(|e| format!("Failed to serialize result: {e}"))?;
            writeln!(writer, "{json}").map_err(|e| format!("Failed to write output line: {e}"))?;
            processed += 1;
        }

        writer
            .flush()
            .map_err(|e| format!("Failed to flush output '{}': {e}", args.output.display()))?;
        eprintln!(
            "Processed {} utterance(s) -> {}",
            processed,
            args.output.display()
        );
        Ok(())
    }
}

fn main() {
    #[cfg(feature = "tinyasr")]
    {
        if let Err(err) = app::run() {
            eprintln!("error: {err}");
            std::process::exit(1);
        }
    }
    #[cfg(not(feature = "tinyasr"))]
    {
        eprintln!("error: eval_tinyasr must be built with --features tinyasr");
        std::process::exit(1);
    }
}
