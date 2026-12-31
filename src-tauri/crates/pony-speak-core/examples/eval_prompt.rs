//! Eval prompt bridge CLI for `pony-speak-core`.
//!
//! Reads a single JSON object from stdin (or `--batch` JSONL, one object per
//! line) and emits one JSON line per input using the exact production context
//! assembly and intent profile prompt builders.

use std::env;
use std::io::{self, BufRead, Read, Write};

use pony_speak_core::context::budget::{
    assemble_context_xml_with_asr, extract_window_title_terms, AsrSignalMetadata,
    ContextAssemblyInput, CLOUD_CONTEXT_TOKEN_BUDGET,
};
use pony_speak_core::context::intent_profile::{
    asr_model_tier_from_id_or_arch, build_intent_profile_system_prompt, detect_intent_profile,
    CorrectionPair, PinyinHint, PolishIntentProfile,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Default, Deserialize)]
struct EvalInput {
    #[serde(default)]
    asr_model_id: String,
    #[serde(default)]
    asr_arch: Option<String>,
    #[serde(default)]
    intent_profile: Option<String>,
    #[serde(default)]
    app_name: Option<String>,
    #[serde(default)]
    window_title: Option<String>,
    #[serde(default)]
    text_before_cursor: Option<String>,
    #[serde(default)]
    text_after_cursor: Option<String>,
    #[serde(default)]
    selected_text: Option<String>,
    #[serde(default)]
    recent_utterances: Vec<String>,
    #[serde(default)]
    reference_vocabulary: Vec<String>,
    #[serde(default)]
    screen_terms: Vec<String>,
    #[serde(default)]
    raw_text: String,
    #[serde(default)]
    expected_lang: Option<String>,
    #[serde(default)]
    chinese_script: Option<String>,
    #[serde(default)]
    audio_duration_ms: Option<u64>,
    #[serde(default)]
    chunk_count: Option<u32>,
    #[serde(default)]
    pause_hints: Vec<String>,
    #[serde(default)]
    correction_pairs: Vec<CorrectionPair>,
    #[serde(default)]
    pinyin_hints: Vec<PinyinHint>,
    #[serde(default)]
    uncertain_spans: Vec<String>,
    #[serde(default)]
    include_asr_signals: bool,
}

#[derive(Debug, Serialize)]
struct EvalOutput {
    detected_intent: &'static str,
    asr_tier: &'static str,
    system_prompt: String,
    user_content: String,
}

fn parse_intent_override(spec: Option<&str>) -> Option<PolishIntentProfile> {
    let s = spec?.trim().to_ascii_lowercase();
    if s.is_empty() || s == "auto" {
        return None;
    }
    match s.as_str() {
        "default" => Some(PolishIntentProfile::Default),
        "software_engineering" => Some(PolishIntentProfile::SoftwareEngineering),
        "edit_selection" => Some(PolishIntentProfile::EditSelection),
        "dictation_chat" => Some(PolishIntentProfile::DictationChat),
        "dictation_formal" => Some(PolishIntentProfile::DictationFormal),
        "passthrough_light" => Some(PolishIntentProfile::PassthroughLight),
        _ => None,
    }
}

fn process_item(input: &EvalInput) -> EvalOutput {
    let asr_tier = asr_model_tier_from_id_or_arch(&input.asr_model_id, input.asr_arch.as_deref());
    let has_selected_text = input
        .selected_text
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());

    let profile = parse_intent_override(input.intent_profile.as_deref()).unwrap_or_else(|| {
        detect_intent_profile(
            input.app_name.as_deref(),
            input.window_title.as_deref(),
            has_selected_text,
            &input.raw_text,
        )
    });

    let mut session_terms = input.reference_vocabulary.clone();
    if let Some(title) = input.window_title.as_deref() {
        for term in extract_window_title_terms(title) {
            if !session_terms.iter().any(|t| t.eq_ignore_ascii_case(&term)) {
                session_terms.push(term);
            }
        }
    }

    let pair_tuples: Vec<(String, String)> = input
        .correction_pairs
        .iter()
        .map(|p| (p.wrong.clone(), p.right.clone()))
        .collect();

    let system_prompt =
        build_intent_profile_system_prompt(profile, asr_tier, &session_terms, &pair_tuples);

    let ctx_input = ContextAssemblyInput {
        app_name: input.app_name.as_deref(),
        scene_hint: None,
        text_before_cursor: input.text_before_cursor.as_deref(),
        text_after_cursor: input.text_after_cursor.as_deref(),
        selected_text: input.selected_text.as_deref(),
        recent_utterances: &input.recent_utterances,
        session_terms: &session_terms,
        screen_terms: &input.screen_terms,
    };

    let asr_meta = AsrSignalMetadata {
        model_tier: asr_tier,
        expected_lang: input.expected_lang.as_deref(),
        chinese_script: input.chinese_script.as_deref(),
        audio_duration_ms: input.audio_duration_ms,
        chunk_count: input.chunk_count,
        uncertain_spans: &input.uncertain_spans,
        pause_hints: &input.pause_hints,
        correction_pairs: &input.correction_pairs,
        pinyin_hints: &input.pinyin_hints,
    };

    let assembled = assemble_context_xml_with_asr(
        &ctx_input,
        input.include_asr_signals.then_some(&asr_meta),
        CLOUD_CONTEXT_TOKEN_BUDGET,
    );

    let user_content = if assembled.has_structured_context {
        format!(
            "{}\n\n<transcript>\n{}\n</transcript>",
            assembled.xml_prefix, input.raw_text
        )
    } else {
        format!("<transcript>\n{}\n</transcript>", input.raw_text)
    };

    EvalOutput {
        detected_intent: profile.as_str(),
        asr_tier: asr_tier.as_str(),
        system_prompt,
        user_content,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let batch = env::args().any(|a| a == "--batch");
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    if batch {
        for line in stdin.lock().lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let input: EvalInput = serde_json::from_str(trimmed)?;
            let result = process_item(&input);
            serde_json::to_writer(&mut out, &result)?;
            writeln!(&mut out)?;
        }
    } else {
        let mut buf = String::new();
        stdin.lock().read_to_string(&mut buf)?;
        let input: EvalInput = serde_json::from_str(buf.trim())?;
        let result = process_item(&input);
        serde_json::to_writer(&mut out, &result)?;
        writeln!(&mut out)?;
    }

    out.flush()?;
    Ok(())
}
