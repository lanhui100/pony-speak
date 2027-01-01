use crate::active_app::ActiveAppCategory;
use crate::observability::provider::with_tracer;
use crate::settings::PostProcessApiFormat;
use log::debug;
use opentelemetry::trace::{Span as _, SpanKind, Status, TraceContextExt, Tracer as _};
use opentelemetry::{Context, KeyValue, Value};
use opentelemetry_sdk::trace::Span as SdkSpan;

// ---- Resource & Identity Constants ----
pub const SERVICE_NAME: &str = "pony-speak";
pub const ATTR_CLIENT_SERVICE_NAME: &str = "client.service.name";
pub const ATTR_PONY_APP_NAME: &str = "pony.app.name";
pub const ATTR_LANGFUSE_RELEASE: &str = "langfuse.release";
pub const ATTR_DEPLOYMENT_ENVIRONMENT: &str = "deployment.environment";

// ---- Langfuse / Trace Constants ----
pub const SPAN_DICTATION: &str = "dictation";
pub const SPAN_TRANSCRIPTION_LOCAL: &str = "transcription.local";
pub const SPAN_TRANSCRIPTION_PREVIEW: &str = "transcription.preview";
pub const SPAN_TURN_DETECT: &str = "turn.detect";
pub const SPAN_VOICEPRINT_VERIFY: &str = "voiceprint.verify";
pub const SPAN_LLM_CHAT: &str = "llm.chat";
pub const SPAN_DECISION_EVALUATE: &str = "decision.evaluate";

pub const ATTR_DECISION_OPERATION: &str = "decision.operation";
pub const ATTR_DECISION_PROTOCOL: &str = "decision.protocol";
pub const ATTR_DECISION_ENDPOINT_HOST: &str = "decision.endpoint_host";
pub const ATTR_DECISION_MODEL: &str = "decision.model";
pub const ATTR_DECISION_TTFT_MS: &str = "decision.ttft_ms";
pub const ATTR_DECISION_TOTAL_MS: &str = "decision.total_ms";
pub const ATTR_DECISION_HTTP_STATUS: &str = "decision.http_status";
pub const ATTR_DECISION_OUTCOME: &str = "decision.outcome";
pub const ATTR_DECISION_VIA_PROXY_CLIENT: &str = "decision.via_proxy_client";
pub const ATTR_DECISION_ROUTE_SCENE: &str = "decision.route.scene";
pub const ATTR_DECISION_ROUTE_SCENE_CONFIDENCE: &str = "decision.route.scene_confidence";
pub const ATTR_DECISION_ROUTE_INTENT: &str = "decision.route.intent";
pub const ATTR_DECISION_ROUTE_NEEDS_VISUAL: &str = "decision.route.needs_visual";
pub const ATTR_DECISION_ROUTE_ASR_CORRUPTED: &str = "decision.route.asr_looks_corrupted";
pub const ATTR_DECISION_ROUTE_CONFIDENCE: &str = "decision.route.confidence";
pub const ATTR_DECISION_GUARDRAIL_OVER_CORRECTED: &str = "decision.guardrail.is_over_corrected";
pub const ATTR_DECISION_GUARDRAIL_ASSISTANT_LEAK: &str = "decision.guardrail.is_assistant_leak";
pub const ATTR_DECISION_GUARDRAIL_FLAGGED: &str = "decision.guardrail.flagged";
pub const ATTR_LLM_INTENT_PROFILE: &str = "pony.llm.intent_profile";
pub const ATTR_LLM_DECISION_SCENE_APPLIED: &str = "pony.llm.decision_scene_applied";
/// True when Decision 2 routing suppressed an L3 screenshot under `Auto` mode;
/// `pony.llm.has_screenshot` is evaluated *after* suppression to reflect the
/// actual payload sent to the polish LLM.
pub const ATTR_LLM_DECISION_VISUAL_SKIPPED: &str = "pony.llm.decision_visual_skipped";
pub const SPAN_PASTE_COMMIT: &str = "paste.commit";

pub const ATTR_LANGFUSE_TRACE_NAME: &str = "langfuse.trace.name";
pub const ATTR_LANGFUSE_TRACE_TAGS: &str = "langfuse.trace.tags";
pub const ATTR_LANGFUSE_SESSION_ID: &str = "langfuse.session.id";
pub const ATTR_LANGFUSE_OBS_TYPE: &str = "langfuse.observation.type";
pub const ATTR_LANGFUSE_OBS_LEVEL: &str = "langfuse.observation.level";

// ---- GenAI Semantic Convention Constants ----
// Note: Any numeric attribute under `gen_ai.usage.*` is summed into Langfuse `usage.total`.
// Only true token counters may use the `gen_ai.usage.*` prefix.
pub const ATTR_GEN_AI_OPERATION_NAME: &str = "gen_ai.operation.name";
pub const ATTR_GEN_AI_SYSTEM: &str = "gen_ai.system";
pub const ATTR_GEN_AI_REQUEST_MODEL: &str = "gen_ai.request.model";
pub const ATTR_GEN_AI_USAGE_INPUT_TOKENS: &str = "gen_ai.usage.input_tokens";
pub const ATTR_GEN_AI_USAGE_OUTPUT_TOKENS: &str = "gen_ai.usage.output_tokens";
pub const ATTR_GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS: &str = "gen_ai.usage.cache_read.input_tokens";
pub const ATTR_GEN_AI_REQUEST_RETRY_COUNT: &str = "gen_ai.request.retry_count";
pub const ATTR_GEN_AI_RESPONSE_FINISH_REASON: &str = "gen_ai.response.finish_reason";

// ---- Pony Speak Domain Attributes (strictly outside `gen_ai.usage.*`) ----
pub const ATTR_DICTATION_OUTCOME: &str = "pony.dictation.outcome";
pub const ATTR_DICTATION_POST_PROCESS_ENABLED: &str = "pony.dictation.post_process_enabled";
pub const ATTR_DICTATION_POST_PROCESS_FAILED: &str = "pony.dictation.post_process_failed";
pub const ATTR_DICTATION_TRIGGER_MODE: &str = "pony.dictation.trigger_mode";
pub const ATTR_DICTATION_ACTIVE_APP_CATEGORY: &str = "pony.dictation.active_app_category";
pub const ATTR_DICTATION_TTFP_MS: &str = "pony.dictation.ttfp_ms";
pub const ATTR_DICTATION_IDLE_WAIT_MS: &str = "pony.dictation.idle_wait_ms";
pub const ATTR_DICTATION_UTTERANCE_COUNT: &str = "pony.dictation.utterance_count";

pub const ATTR_ASR_MODEL: &str = "pony.asr.model";
pub const ATTR_ASR_BACKEND: &str = "pony.asr.backend";
pub const ATTR_ASR_DEVICE: &str = "pony.asr.device";
pub const ATTR_ASR_ON_GPU: &str = "pony.asr.on_gpu";
pub const ATTR_ASR_AUDIO_DURATION_MS: &str = "pony.asr.audio_duration_ms";
pub const ATTR_ASR_RTF: &str = "pony.asr.rtf";
pub const ATTR_ASR_LANGUAGE: &str = "pony.asr.language";
pub const ATTR_ASR_CHUNK_COUNT: &str = "pony.asr.chunk_count";
pub const ATTR_ASR_VAD_FILTERED: &str = "pony.asr.vad_filtered";
pub const ATTR_ASR_LIVE_DECODE: &str = "pony.asr.live_decode";

pub const ATTR_PREVIEW_TRIGGER: &str = "pony.preview.trigger";
pub const ATTR_PREVIEW_AUDIO_MS: &str = "pony.preview.audio_ms";
pub const ATTR_PREVIEW_RTF: &str = "pony.preview.rtf";
pub const ATTR_PREVIEW_ROLLBACK_CHARS: &str = "pony.preview.rollback_chars";
pub const ATTR_PREVIEW_TOTAL_CHARS: &str = "pony.preview.total_chars";

pub const ATTR_TURN_SILENCE_MS: &str = "pony.turn.silence_ms";
pub const ATTR_TURN_WINDOW_MS: &str = "pony.turn.window_ms";
pub const ATTR_TURN_COMPLETE_PROB: &str = "pony.turn.complete_prob";
pub const ATTR_TURN_DECISION: &str = "pony.turn.decision";

// Voiceprint verification span attributes
pub const ATTR_VOICEPRINT_SCORE: &str = "pony.voiceprint.score";
pub const ATTR_VOICEPRINT_HIGH_THRESHOLD: &str = "pony.voiceprint.high_threshold";
pub const ATTR_VOICEPRINT_LOW_THRESHOLD: &str = "pony.voiceprint.low_threshold";
pub const ATTR_VOICEPRINT_DECISION: &str = "pony.voiceprint.decision";
pub const ATTR_VOICEPRINT_AUDIO_MS: &str = "pony.voiceprint.audio_ms";
pub const ATTR_VOICEPRINT_INFER_MS: &str = "pony.voiceprint.infer_ms";
pub const ATTR_VOICEPRINT_LOCKED_WINDOW: &str = "pony.voiceprint.locked_window";
pub const ATTR_VOICEPRINT_SEGMENTS_KEPT: &str = "pony.voiceprint.segments_kept";
pub const ATTR_VOICEPRINT_SEGMENTS_DROPPED: &str = "pony.voiceprint.segments_dropped";

// Near-field isolation telemetry attributes (strictly outside `gen_ai.usage.*`).
pub const ATTR_NEAR_FIELD_ENABLED: &str = "pony.near_field.enabled";
pub const ATTR_NEAR_FIELD_BASELINE_RMS: &str = "pony.near_field.baseline_rms";
pub const ATTR_NEAR_FIELD_ENERGY_RATIO_DB: &str = "pony.near_field.energy_ratio_db";
pub const ATTR_NEAR_FIELD_REJECTED_FRAMES: &str = "pony.near_field.rejected_frames";
pub const ATTR_NEAR_FIELD_ACOUSTIC_PENALTY_DB: &str = "pony.near_field.acoustic_penalty_db";
pub const ATTR_NEAR_FIELD_REJECTION_REASON: &str = "pony.near_field.rejection_reason";

// Audio denoising & adaptive capture telemetry attributes (strictly outside `gen_ai.usage.*`).
pub const ATTR_AUDIO_NOISE_SUPPRESSION_ENABLED: &str = "pony.audio.noise_suppression_enabled";
pub const ATTR_AUDIO_DENOISER_REQUESTED: &str = "pony.audio.denoiser_requested";
pub const ATTR_AUDIO_DENOISER_BACKEND: &str = "pony.audio.denoiser_backend";
pub const ATTR_AUDIO_SPECTRAL_SUPPRESSOR_ACTIVE: &str = "pony.audio.spectral_suppressor_active";
pub const ATTR_AUDIO_CLEAN_MIC_BYPASS_ACTIVE: &str = "pony.audio.clean_mic_bypass_active";
pub const ATTR_AUDIO_NEAR_FIELD_MODE: &str = "pony.audio.near_field_mode";
pub const ATTR_AUDIO_VAD_ENABLED: &str = "pony.audio.vad_enabled";
pub const ATTR_AUDIO_VAD_BACKEND: &str = "pony.audio.vad_backend";
pub const ATTR_AUDIO_VOICEPRINT_ENABLED: &str = "pony.audio.voiceprint_enabled";
pub const ATTR_AUDIO_AMBIENT_REGIME: &str = "pony.audio.ambient_regime";
pub const ATTR_AUDIO_AMBIENT_NOISE_FLOOR_DBFS: &str = "pony.audio.ambient_noise_floor_dbfs";
pub const ATTR_AUDIO_NOISE_ATTENUATION_DB: &str = "pony.audio.noise_attenuation_db";
pub const ATTR_AUDIO_DENOISER_MS: &str = "pony.audio.denoiser_ms";
pub const ATTR_AUDIO_HOLD_CAPPED_COUNT: &str = "pony.audio.hold_capped_count";
pub const ATTR_AUDIO_PREFILL_TRIMMED_MS: &str = "pony.audio.prefill_trimmed_ms";

pub const ATTR_LLM_MODE: &str = "pony.llm.mode";
pub const ATTR_LLM_ENDPOINT_SANITIZED: &str = "pony.llm.endpoint";
pub const ATTR_LLM_ACTIVE_APP_CATEGORY: &str = "pony.llm.active_app_category";
pub const ATTR_LLM_DRAFT_CHARS: &str = "pony.llm.draft_chars";
pub const ATTR_LLM_OUTPUT_CHARS: &str = "pony.llm.output_chars";
pub const ATTR_LLM_SEGMENT_COUNT: &str = "pony.llm.segment_count";
pub const ATTR_LLM_TEXT_CHANGED: &str = "pony.llm.text_changed";
pub const ATTR_LLM_EDIT_DISTANCE: &str = "pony.llm.edit_distance";
pub const ATTR_LLM_NORMALIZED_EDIT_DISTANCE: &str = "pony.llm.normalized_edit_distance";
pub const ATTR_LLM_LENGTH_RATIO: &str = "pony.llm.length_ratio";
pub const ATTR_LLM_GUARD_REJECT_REASON: &str = "pony.llm.guard_reject_reason";
pub const ATTR_LLM_SCREENSHOT_SENT: &str = "pony.llm.screenshot_sent";
pub const ATTR_LLM_VISION_FALLBACK: &str = "pony.llm.vision_fallback";
pub const ATTR_LLM_VISION_FALLBACK_STATUS: &str = "pony.llm.vision_fallback_status";
pub const ATTR_LLM_VISION_FALLBACK_ERROR: &str = "pony.llm.vision_fallback_error";

// Privacy-safe context collection & injection metrics (strictly outside `gen_ai.usage.*`).
pub const ATTR_CONTEXT_EDITOR_ENABLED: &str = "pony.context.editor_enabled";
pub const ATTR_CONTEXT_OCR_ENABLED: &str = "pony.context.ocr_enabled";
pub const ATTR_CONTEXT_MULTIMODAL_ENABLED: &str = "pony.context.multimodal_enabled";
pub const ATTR_CONTEXT_SESSION_MEMORY_ENABLED: &str = "pony.context.session_memory_enabled";
pub const ATTR_CONTEXT_HAS_EDITOR: &str = "pony.context.has_editor";
pub const ATTR_CONTEXT_EDITOR_CHARS: &str = "pony.context.editor_chars";
pub const ATTR_CONTEXT_HAS_SELECTED_TEXT: &str = "pony.context.has_selected_text";
pub const ATTR_CONTEXT_OCR_SOURCE: &str = "pony.context.ocr_source";
pub const ATTR_CONTEXT_OCR_TERMS_COUNT: &str = "pony.context.ocr_terms_count";
pub const ATTR_CONTEXT_HAS_SCREENSHOT: &str = "pony.context.has_screenshot";
pub const ATTR_CONTEXT_SESSION_UTTERANCES: &str = "pony.context.session_utterances";
pub const ATTR_CONTEXT_SESSION_TERMS_COUNT: &str = "pony.context.session_terms_count";
pub const ATTR_CONTEXT_ESTIMATED_TOKENS: &str = "pony.context.estimated_tokens";
pub const ATTR_CONTEXT_WAIT_TIMED_OUT: &str = "pony.context.wait_timed_out";

pub const ATTR_PASTE_HWND_MATCHED: &str = "pony.paste.hwnd_matched";
pub const ATTR_PASTE_BLOCKED_BY_FOCUS_CHANGE: &str = "pony.paste.blocked_by_focus_change";

/// How a dictation session was triggered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TriggerMode {
    #[default]
    Hotkey,
    HandsFree,
}

impl TriggerMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hotkey => "hotkey",
            Self::HandsFree => "hands_free",
        }
    }
}

/// Whitelist mapping for `gen_ai.system` so arbitrary user strings never hit the wire.
pub fn gen_ai_system_for_provider(
    provider_id: &str,
    api_format: PostProcessApiFormat,
) -> &'static str {
    match provider_id {
        "openai" => "openai",
        "anthropic" => "anthropic",
        "openrouter" => "openrouter",
        "groq" => "groq",
        "cerebras" => "cerebras",
        "deepseek" => "deepseek",
        "dashscope" => "dashscope",
        "siliconflow" => "siliconflow",
        "minimax" => "minimax",
        "ollama" => "ollama",
        "gemini" => "gemini",
        "apple_intelligence" => "apple_intelligence",
        _ => match api_format {
            PostProcessApiFormat::Anthropic => "anthropic",
            PostProcessApiFormat::OpenAi => "openai_compatible",
        },
    }
}

/// Privacy-safe numeric/boolean/enum telemetry describing desktop & session
/// context collection and injection on an `llm.chat` span. Never contains raw
/// editor text, app names, window titles, or OCR terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextMetrics {
    pub editor_enabled: bool,
    pub ocr_enabled: bool,
    pub multimodal_enabled: bool,
    pub session_memory_enabled: bool,
    pub has_editor: bool,
    pub editor_chars: usize,
    pub has_selected_text: bool,
    pub ocr_source: &'static str,
    pub ocr_terms_count: usize,
    pub has_screenshot: bool,
    pub session_utterances: usize,
    pub session_terms_count: usize,
    pub estimated_tokens: usize,
    pub wait_timed_out: bool,
    pub intent_profile: &'static str,
    pub decision_scene_applied: bool,
    pub decision_visual_skipped: bool,
}

impl Default for ContextMetrics {
    fn default() -> Self {
        Self {
            editor_enabled: false,
            ocr_enabled: false,
            multimodal_enabled: false,
            session_memory_enabled: false,
            has_editor: false,
            editor_chars: 0,
            has_selected_text: false,
            ocr_source: "none",
            ocr_terms_count: 0,
            has_screenshot: false,
            session_utterances: 0,
            session_terms_count: 0,
            estimated_tokens: 0,
            wait_timed_out: false,
            intent_profile: "default",
            decision_scene_applied: false,
            decision_visual_skipped: false,
        }
    }
}

/// Token usage reported by an LLM provider.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LlmUsage {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cache_read_input_tokens: Option<u64>,
}

/// Metadata captured for a local ASR run (`transcription.local`).
#[derive(Debug, Clone, Default)]
pub struct TranscriptionMetadata {
    pub model: Option<String>,
    pub backend: Option<String>,
    pub device: Option<String>,
    pub on_gpu: Option<bool>,
    pub audio_duration_ms: i64,
    pub rtf: f64,
    pub language: Option<String>,
    pub chunk_count: Option<i64>,
    pub vad_filtered: bool,
    pub live_decode: bool,
}

/// Privacy-safe numeric/categorical metrics for one adaptive preview refresh.
#[derive(Debug, Clone, Default)]
pub struct PreviewMetrics {
    pub trigger: &'static str,
    pub audio_ms: i64,
    pub rtf: f64,
    pub rollback_chars: i64,
    pub total_chars: i64,
}

/// Privacy-safe metrics for one semantic end-of-turn check (`smart-turn-v3.2`).
#[derive(Debug, Clone, Default)]
pub struct TurnDetectMetrics {
    pub silence_ms: i64,
    pub window_ms: i64,
    pub complete_prob: f64,
    pub complete: bool,
}

/// Metrics recorded on a `voiceprint.verify` child span.
#[derive(Debug, Clone)]
pub struct VoiceprintMetrics {
    pub score: f64,
    pub high_threshold: f64,
    pub low_threshold: f64,
    pub decision: &'static str,
    pub audio_ms: i64,
    pub infer_ms: i64,
    pub locked_window: bool,
    pub segments_kept: i64,
    pub segments_dropped: i64,
}

/// Privacy-safe near-field isolation metrics recorded on the root `dictation` trace.
#[derive(Debug, Clone, Copy, Default)]
pub struct NearFieldMetrics {
    pub enabled: bool,
    pub baseline_rms: f64,
    pub energy_ratio_db: Option<f64>,
    pub rejected_frames: i64,
    pub acoustic_penalty_db: f64,
    pub rejection_reason: Option<&'static str>,
}

/// Backend audio-pipeline switch state and acoustic denoising telemetry for one
/// dictation session (privacy-safe: no raw audio, transcripts, or device names).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioPipelineMetrics {
    pub noise_suppression_enabled: bool,
    pub denoiser_requested: &'static str,
    pub denoiser_backend: &'static str,
    pub spectral_suppressor_active: bool,
    pub clean_mic_bypass_active: bool,
    pub near_field_mode: &'static str,
    pub vad_enabled: bool,
    pub vad_backend: &'static str,
    pub voiceprint_enabled: bool,
    pub ambient_regime: &'static str,
    pub ambient_noise_floor_dbfs: f64,
    pub noise_attenuation_db: Option<f64>,
    pub denoiser_ms: i64,
    pub hold_capped_count: i64,
    pub prefill_trimmed_ms: i64,
}

/// Root trace guard for one dictation session (`dictation`).
/// Holds `None` when trace reporting is disabled (zero allocation).
pub struct DictationTrace {
    cx: Option<Context>,
}

impl DictationTrace {
    pub fn start(session_id: &str) -> Self {
        Self::start_with_metadata(session_id, TriggerMode::Hotkey, ActiveAppCategory::Other)
    }

    pub fn start_with_metadata(
        session_id: &str,
        trigger_mode: TriggerMode,
        app_category: ActiveAppCategory,
    ) -> Self {
        let cx = with_tracer(|tracer| {
            let span = tracer
                .span_builder(SPAN_DICTATION)
                .with_kind(SpanKind::Internal)
                .with_attributes([
                    KeyValue::new(ATTR_LANGFUSE_TRACE_NAME, SPAN_DICTATION),
                    KeyValue::new(
                        ATTR_LANGFUSE_TRACE_TAGS,
                        Value::Array(opentelemetry::Array::String(vec![
                            "desktop".into(),
                            trigger_mode.as_str().into(),
                        ])),
                    ),
                    KeyValue::new(ATTR_LANGFUSE_SESSION_ID, session_id.to_string()),
                    KeyValue::new(ATTR_DICTATION_TRIGGER_MODE, trigger_mode.as_str()),
                    KeyValue::new(ATTR_DICTATION_ACTIVE_APP_CATEGORY, app_category.as_str()),
                ])
                .start(&tracer);

            let trace_id = span.span_context().trace_id();
            debug!("Started dictation trace_id={trace_id}");
            Context::new().with_span(span)
        });

        Self { cx }
    }

    pub fn context(&self) -> Option<&Context> {
        self.cx.as_ref()
    }

    pub fn record_active_app_category(&self, app_category: ActiveAppCategory) {
        if let Some(cx) = &self.cx {
            cx.span().set_attribute(KeyValue::new(
                ATTR_DICTATION_ACTIVE_APP_CATEGORY,
                app_category.as_str(),
            ));
        }
    }

    pub fn record_ttfp_ms(&self, ttfp_ms: i64) {
        if let Some(cx) = &self.cx {
            cx.span()
                .set_attribute(KeyValue::new(ATTR_DICTATION_TTFP_MS, ttfp_ms));
        }
    }

    pub fn record_utterance_count(&self, count: i64) {
        if let Some(cx) = &self.cx {
            cx.span()
                .set_attribute(KeyValue::new(ATTR_DICTATION_UTTERANCE_COUNT, count));
        }
    }

    pub fn record_near_field(&self, metrics: &NearFieldMetrics) {
        if let Some(cx) = &self.cx {
            let span = cx.span();
            span.set_attribute(KeyValue::new(ATTR_NEAR_FIELD_ENABLED, metrics.enabled));
            if metrics.baseline_rms.is_finite() {
                span.set_attribute(KeyValue::new(
                    ATTR_NEAR_FIELD_BASELINE_RMS,
                    metrics.baseline_rms,
                ));
            }
            if let Some(ratio_db) = metrics.energy_ratio_db.filter(|v| v.is_finite()) {
                span.set_attribute(KeyValue::new(ATTR_NEAR_FIELD_ENERGY_RATIO_DB, ratio_db));
            }
            span.set_attribute(KeyValue::new(
                ATTR_NEAR_FIELD_REJECTED_FRAMES,
                metrics.rejected_frames,
            ));
            if metrics.acoustic_penalty_db.is_finite() {
                span.set_attribute(KeyValue::new(
                    ATTR_NEAR_FIELD_ACOUSTIC_PENALTY_DB,
                    metrics.acoustic_penalty_db,
                ));
            }
            if let Some(reason) = metrics.rejection_reason {
                span.set_attribute(KeyValue::new(ATTR_NEAR_FIELD_REJECTION_REASON, reason));
            }
        }
    }

    pub fn record_audio_pipeline(&self, metrics: &AudioPipelineMetrics) {
        if let Some(cx) = &self.cx {
            let span = cx.span();
            span.set_attribute(KeyValue::new(
                ATTR_AUDIO_NOISE_SUPPRESSION_ENABLED,
                metrics.noise_suppression_enabled,
            ));
            span.set_attribute(KeyValue::new(
                ATTR_AUDIO_DENOISER_REQUESTED,
                metrics.denoiser_requested,
            ));
            span.set_attribute(KeyValue::new(
                ATTR_AUDIO_DENOISER_BACKEND,
                metrics.denoiser_backend,
            ));
            span.set_attribute(KeyValue::new(
                ATTR_AUDIO_SPECTRAL_SUPPRESSOR_ACTIVE,
                metrics.spectral_suppressor_active,
            ));
            span.set_attribute(KeyValue::new(
                ATTR_AUDIO_CLEAN_MIC_BYPASS_ACTIVE,
                metrics.clean_mic_bypass_active,
            ));
            span.set_attribute(KeyValue::new(
                ATTR_AUDIO_NEAR_FIELD_MODE,
                metrics.near_field_mode,
            ));
            span.set_attribute(KeyValue::new(ATTR_AUDIO_VAD_ENABLED, metrics.vad_enabled));
            span.set_attribute(KeyValue::new(ATTR_AUDIO_VAD_BACKEND, metrics.vad_backend));
            span.set_attribute(KeyValue::new(
                ATTR_AUDIO_VOICEPRINT_ENABLED,
                metrics.voiceprint_enabled,
            ));
            span.set_attribute(KeyValue::new(
                ATTR_AUDIO_AMBIENT_REGIME,
                metrics.ambient_regime,
            ));
            if metrics.ambient_noise_floor_dbfs.is_finite() {
                span.set_attribute(KeyValue::new(
                    ATTR_AUDIO_AMBIENT_NOISE_FLOOR_DBFS,
                    metrics.ambient_noise_floor_dbfs,
                ));
            }
            if let Some(atten_db) = metrics.noise_attenuation_db.filter(|v| v.is_finite()) {
                span.set_attribute(KeyValue::new(ATTR_AUDIO_NOISE_ATTENUATION_DB, atten_db));
            }
            span.set_attribute(KeyValue::new(ATTR_AUDIO_DENOISER_MS, metrics.denoiser_ms));
            span.set_attribute(KeyValue::new(
                ATTR_AUDIO_HOLD_CAPPED_COUNT,
                metrics.hold_capped_count,
            ));
            span.set_attribute(KeyValue::new(
                ATTR_AUDIO_PREFILL_TRIMMED_MS,
                metrics.prefill_trimmed_ms,
            ));
        }
    }

    pub fn record_outcome(
        &self,
        outcome: &str,
        post_process_enabled: bool,
        post_process_failed: bool,
    ) {
        if let Some(cx) = &self.cx {
            let span = cx.span();
            span.set_attribute(KeyValue::new(ATTR_DICTATION_OUTCOME, outcome.to_string()));
            span.set_attribute(KeyValue::new(
                ATTR_DICTATION_POST_PROCESS_ENABLED,
                post_process_enabled,
            ));
            span.set_attribute(KeyValue::new(
                ATTR_DICTATION_POST_PROCESS_FAILED,
                post_process_failed,
            ));
            if post_process_failed {
                span.set_attribute(KeyValue::new(ATTR_LANGFUSE_OBS_LEVEL, "ERROR"));
                span.set_status(Status::error("post-processing failed"));
            }
        }
    }

    pub fn record_error(&self, message: &str) {
        if let Some(cx) = &self.cx {
            let span = cx.span();
            span.set_attribute(KeyValue::new(ATTR_LANGFUSE_OBS_LEVEL, "ERROR"));
            span.set_status(Status::error(message.to_string()));
        }
    }

    pub fn finish(mut self) {
        if let Some(cx) = self.cx.take() {
            cx.span().end();
        }
    }
}

impl Drop for DictationTrace {
    fn drop(&mut self) {
        if let Some(cx) = self.cx.take() {
            cx.span().end();
        }
    }
}

/// Child span guard for local ASR (`transcription.local`).
pub struct TranscriptionSpan {
    span: Option<SdkSpan>,
}

impl TranscriptionSpan {
    pub fn start(parent_cx: Option<&Context>) -> Self {
        Self::start_at(parent_cx, None)
    }

    pub fn start_at(
        parent_cx: Option<&Context>,
        start_time: Option<std::time::SystemTime>,
    ) -> Self {
        let span = with_tracer(|tracer| {
            let mut builder = tracer
                .span_builder(SPAN_TRANSCRIPTION_LOCAL)
                .with_kind(SpanKind::Internal)
                .with_attributes([KeyValue::new(ATTR_LANGFUSE_OBS_TYPE, "span")]);
            if let Some(ts) = start_time {
                builder = builder.with_start_time(ts);
            }
            match parent_cx {
                Some(cx) => tracer.build_with_context(builder, cx),
                None => tracer.build(builder),
            }
        });
        Self { span }
    }

    pub fn record_metadata(&mut self, meta: &TranscriptionMetadata) {
        let Some(span) = self.span.as_mut() else {
            return;
        };
        if let Some(model) = &meta.model {
            span.set_attribute(KeyValue::new(ATTR_ASR_MODEL, model.clone()));
        }
        if let Some(backend) = &meta.backend {
            span.set_attribute(KeyValue::new(ATTR_ASR_BACKEND, backend.clone()));
        }
        if let Some(device) = &meta.device {
            span.set_attribute(KeyValue::new(ATTR_ASR_DEVICE, device.clone()));
        }
        if let Some(on_gpu) = meta.on_gpu {
            span.set_attribute(KeyValue::new(ATTR_ASR_ON_GPU, on_gpu));
        }
        span.set_attribute(KeyValue::new(
            ATTR_ASR_AUDIO_DURATION_MS,
            meta.audio_duration_ms,
        ));
        span.set_attribute(KeyValue::new(ATTR_ASR_RTF, meta.rtf));
        if let Some(lang) = &meta.language {
            span.set_attribute(KeyValue::new(ATTR_ASR_LANGUAGE, lang.clone()));
        }
        if let Some(chunks) = meta.chunk_count {
            span.set_attribute(KeyValue::new(ATTR_ASR_CHUNK_COUNT, chunks));
        }
        span.set_attribute(KeyValue::new(ATTR_ASR_VAD_FILTERED, meta.vad_filtered));
        span.set_attribute(KeyValue::new(ATTR_ASR_LIVE_DECODE, meta.live_decode));
    }

    pub fn record_error(&mut self, message: &str) {
        if let Some(span) = self.span.as_mut() {
            span.set_attribute(KeyValue::new(ATTR_LANGFUSE_OBS_LEVEL, "ERROR"));
            span.set_status(Status::error(message.to_string()));
        }
    }
}

impl Drop for TranscriptionSpan {
    fn drop(&mut self) {
        if let Some(mut span) = self.span.take() {
            span.end();
        }
    }
}

/// Child span guard for one adaptive preview refresh (`transcription.preview`).
/// Accepts an explicit `parent_cx` so worker threads across `mpsc` channels stay
/// attached to the root `dictation` trace.
pub struct PreviewSpan {
    span: Option<SdkSpan>,
}

impl PreviewSpan {
    pub fn start(parent_cx: Option<&Context>) -> Self {
        let span = with_tracer(|tracer| {
            let builder = tracer
                .span_builder(SPAN_TRANSCRIPTION_PREVIEW)
                .with_kind(SpanKind::Internal)
                .with_attributes([KeyValue::new(ATTR_LANGFUSE_OBS_TYPE, "span")]);
            match parent_cx {
                Some(cx) => tracer.build_with_context(builder, cx),
                None => tracer.build(builder),
            }
        });
        Self { span }
    }

    pub fn record(&mut self, metrics: &PreviewMetrics) {
        let Some(span) = self.span.as_mut() else {
            return;
        };
        span.set_attribute(KeyValue::new(ATTR_PREVIEW_TRIGGER, metrics.trigger));
        span.set_attribute(KeyValue::new(ATTR_PREVIEW_AUDIO_MS, metrics.audio_ms));
        span.set_attribute(KeyValue::new(ATTR_PREVIEW_RTF, metrics.rtf));
        span.set_attribute(KeyValue::new(
            ATTR_PREVIEW_ROLLBACK_CHARS,
            metrics.rollback_chars,
        ));
        span.set_attribute(KeyValue::new(ATTR_PREVIEW_TOTAL_CHARS, metrics.total_chars));
    }

    pub fn record_error(&mut self, message: &str) {
        if let Some(span) = self.span.as_mut() {
            span.set_attribute(KeyValue::new(ATTR_LANGFUSE_OBS_LEVEL, "ERROR"));
            span.set_status(Status::error(message.to_string()));
        }
    }
}

impl Drop for PreviewSpan {
    fn drop(&mut self) {
        if let Some(mut span) = self.span.take() {
            span.end();
        }
    }
}

/// Child span guard for one semantic end-of-turn check (`turn.detect`).
pub struct TurnDetectSpan {
    span: Option<SdkSpan>,
}

impl TurnDetectSpan {
    pub fn start(parent_cx: Option<&Context>) -> Self {
        let span = with_tracer(|tracer| {
            let builder = tracer
                .span_builder(SPAN_TURN_DETECT)
                .with_kind(SpanKind::Internal)
                .with_attributes([KeyValue::new(ATTR_LANGFUSE_OBS_TYPE, "span")]);
            match parent_cx {
                Some(cx) => tracer.build_with_context(builder, cx),
                None => tracer.build(builder),
            }
        });
        Self { span }
    }

    pub fn record(&mut self, metrics: &TurnDetectMetrics) {
        let Some(span) = self.span.as_mut() else {
            return;
        };
        span.set_attribute(KeyValue::new(ATTR_TURN_SILENCE_MS, metrics.silence_ms));
        span.set_attribute(KeyValue::new(ATTR_TURN_WINDOW_MS, metrics.window_ms));
        span.set_attribute(KeyValue::new(
            ATTR_TURN_COMPLETE_PROB,
            metrics.complete_prob,
        ));
        span.set_attribute(KeyValue::new(
            ATTR_TURN_DECISION,
            if metrics.complete {
                "complete"
            } else {
                "incomplete"
            },
        ));
    }

    pub fn record_error(&mut self, message: &str) {
        if let Some(span) = self.span.as_mut() {
            span.set_attribute(KeyValue::new(ATTR_LANGFUSE_OBS_LEVEL, "ERROR"));
            span.set_status(Status::error(message.to_string()));
        }
    }
}

impl Drop for TurnDetectSpan {
    fn drop(&mut self) {
        if let Some(mut span) = self.span.take() {
            span.end();
        }
    }
}

/// Child span for a voiceprint verification gate (`voiceprint.verify`).
pub struct VoiceprintSpan {
    span: Option<SdkSpan>,
}

impl VoiceprintSpan {
    pub fn start(parent_cx: Option<&Context>) -> Self {
        let span = with_tracer(|tracer| {
            let builder = tracer
                .span_builder(SPAN_VOICEPRINT_VERIFY)
                .with_kind(SpanKind::Internal)
                .with_attributes([KeyValue::new(ATTR_LANGFUSE_OBS_TYPE, "span")]);
            match parent_cx {
                Some(cx) => tracer.build_with_context(builder, cx),
                None => tracer.build(builder),
            }
        });
        Self { span }
    }

    pub fn record(&mut self, metrics: &VoiceprintMetrics) {
        let Some(span) = self.span.as_mut() else {
            return;
        };
        span.set_attribute(KeyValue::new(ATTR_VOICEPRINT_SCORE, metrics.score));
        span.set_attribute(KeyValue::new(
            ATTR_VOICEPRINT_HIGH_THRESHOLD,
            metrics.high_threshold,
        ));
        span.set_attribute(KeyValue::new(
            ATTR_VOICEPRINT_LOW_THRESHOLD,
            metrics.low_threshold,
        ));
        span.set_attribute(KeyValue::new(ATTR_VOICEPRINT_DECISION, metrics.decision));
        span.set_attribute(KeyValue::new(ATTR_VOICEPRINT_AUDIO_MS, metrics.audio_ms));
        span.set_attribute(KeyValue::new(ATTR_VOICEPRINT_INFER_MS, metrics.infer_ms));
        span.set_attribute(KeyValue::new(
            ATTR_VOICEPRINT_LOCKED_WINDOW,
            metrics.locked_window,
        ));
        span.set_attribute(KeyValue::new(
            ATTR_VOICEPRINT_SEGMENTS_KEPT,
            metrics.segments_kept,
        ));
        span.set_attribute(KeyValue::new(
            ATTR_VOICEPRINT_SEGMENTS_DROPPED,
            metrics.segments_dropped,
        ));
    }
}

impl Drop for VoiceprintSpan {
    fn drop(&mut self) {
        if let Some(mut span) = self.span.take() {
            span.end();
        }
    }
}

/// Child span guard for final paste commit (`paste.commit`).
pub struct PasteCommitSpan {
    span: Option<SdkSpan>,
}

impl PasteCommitSpan {
    pub fn start(parent_cx: Option<&Context>) -> Self {
        let span = with_tracer(|tracer| {
            let builder = tracer
                .span_builder(SPAN_PASTE_COMMIT)
                .with_kind(SpanKind::Internal)
                .with_attributes([KeyValue::new(ATTR_LANGFUSE_OBS_TYPE, "span")]);
            match parent_cx {
                Some(cx) => tracer.build_with_context(builder, cx),
                None => tracer.build(builder),
            }
        });
        Self { span }
    }

    pub fn record(&mut self, hwnd_matched: Option<bool>, blocked_by_focus_change: bool) {
        let Some(span) = self.span.as_mut() else {
            return;
        };
        if let Some(matched) = hwnd_matched {
            span.set_attribute(KeyValue::new(ATTR_PASTE_HWND_MATCHED, matched));
        }
        span.set_attribute(KeyValue::new(
            ATTR_PASTE_BLOCKED_BY_FOCUS_CHANGE,
            blocked_by_focus_change,
        ));
    }

    pub fn record_error(&mut self, message: &str) {
        if let Some(span) = self.span.as_mut() {
            span.set_attribute(KeyValue::new(ATTR_LANGFUSE_OBS_LEVEL, "ERROR"));
            span.set_status(Status::error(message.to_string()));
        }
    }
}

impl Drop for PasteCommitSpan {
    fn drop(&mut self) {
        if let Some(mut span) = self.span.take() {
            span.end();
        }
    }
}

/// Child span guard for an LLM post-processing request (`llm.chat`, Langfuse `generation`).
/// Automatically attaches to `Context::current()` when invoked inside a `DictationTrace`.
pub struct LlmChatSpan {
    span: Option<SdkSpan>,
}

impl LlmChatSpan {
    pub fn start(
        provider_id: &str,
        api_format: PostProcessApiFormat,
        model: &str,
        mode: &str,
        sanitized_endpoint: &str,
    ) -> Self {
        let span = with_tracer(|tracer| {
            let system = gen_ai_system_for_provider(provider_id, api_format);
            let builder = tracer
                .span_builder(SPAN_LLM_CHAT)
                .with_kind(SpanKind::Client)
                .with_attributes([
                    KeyValue::new(ATTR_LANGFUSE_OBS_TYPE, "generation"),
                    KeyValue::new(ATTR_GEN_AI_OPERATION_NAME, "chat"),
                    KeyValue::new(ATTR_GEN_AI_SYSTEM, system),
                    KeyValue::new(ATTR_GEN_AI_REQUEST_MODEL, model.to_string()),
                    KeyValue::new(ATTR_GEN_AI_REQUEST_RETRY_COUNT, 0_i64),
                    KeyValue::new(ATTR_LLM_MODE, mode.to_string()),
                    KeyValue::new(ATTR_LLM_ENDPOINT_SANITIZED, sanitized_endpoint.to_string()),
                ]);
            let current = Context::current();
            if current.has_active_span() {
                tracer.build_with_context(builder, &current)
            } else {
                tracer.build(builder)
            }
        });
        Self { span }
    }

    pub fn set_retry_count(&mut self, retry_count: i64) {
        if let Some(span) = self.span.as_mut() {
            span.set_attribute(KeyValue::new(ATTR_GEN_AI_REQUEST_RETRY_COUNT, retry_count));
        }
    }

    pub fn record_vision_delivery(&mut self, screenshot_sent: bool, fallback_reason: &'static str) {
        let Some(span) = self.span.as_mut() else {
            return;
        };
        span.set_attribute(KeyValue::new(ATTR_LLM_SCREENSHOT_SENT, screenshot_sent));
        span.set_attribute(KeyValue::new(ATTR_LLM_VISION_FALLBACK, fallback_reason));
    }

    /// Record HTTP status and a privacy-safe, bounded error preview when an
    /// endpoint rejects a multimodal screenshot (`vision_fallback == "rejected"`).
    pub fn record_vision_rejection_detail(&mut self, status_code: u16, sanitized_error: &str) {
        let Some(span) = self.span.as_mut() else {
            return;
        };
        span.set_attribute(KeyValue::new(
            ATTR_LLM_VISION_FALLBACK_STATUS,
            i64::from(status_code),
        ));
        let preview = sanitize_vision_rejection_preview(sanitized_error);
        if !preview.is_empty() {
            span.set_attribute(KeyValue::new(ATTR_LLM_VISION_FALLBACK_ERROR, preview));
        }
    }

    pub fn record_polish_metrics(
        &mut self,
        app_category: ActiveAppCategory,
        draft_chars: usize,
        output_chars: usize,
        segment_count: i64,
    ) {
        let Some(span) = self.span.as_mut() else {
            return;
        };
        span.set_attribute(KeyValue::new(
            ATTR_LLM_ACTIVE_APP_CATEGORY,
            app_category.as_str(),
        ));
        span.set_attribute(KeyValue::new(
            ATTR_LLM_DRAFT_CHARS,
            i64::try_from(draft_chars).unwrap_or(i64::MAX),
        ));
        span.set_attribute(KeyValue::new(
            ATTR_LLM_OUTPUT_CHARS,
            i64::try_from(output_chars).unwrap_or(i64::MAX),
        ));
        span.set_attribute(KeyValue::new(ATTR_LLM_SEGMENT_COUNT, segment_count));
    }

    pub fn record_context_metrics(&mut self, ctx: &ContextMetrics) {
        let Some(span) = self.span.as_mut() else {
            return;
        };
        span.set_attribute(KeyValue::new(
            ATTR_CONTEXT_EDITOR_ENABLED,
            ctx.editor_enabled,
        ));
        span.set_attribute(KeyValue::new(ATTR_CONTEXT_OCR_ENABLED, ctx.ocr_enabled));
        span.set_attribute(KeyValue::new(
            ATTR_CONTEXT_MULTIMODAL_ENABLED,
            ctx.multimodal_enabled,
        ));
        span.set_attribute(KeyValue::new(
            ATTR_CONTEXT_SESSION_MEMORY_ENABLED,
            ctx.session_memory_enabled,
        ));
        span.set_attribute(KeyValue::new(ATTR_CONTEXT_HAS_EDITOR, ctx.has_editor));
        span.set_attribute(KeyValue::new(
            ATTR_CONTEXT_EDITOR_CHARS,
            i64::try_from(ctx.editor_chars).unwrap_or(i64::MAX),
        ));
        span.set_attribute(KeyValue::new(
            ATTR_CONTEXT_HAS_SELECTED_TEXT,
            ctx.has_selected_text,
        ));
        span.set_attribute(KeyValue::new(ATTR_CONTEXT_OCR_SOURCE, ctx.ocr_source));
        span.set_attribute(KeyValue::new(
            ATTR_CONTEXT_OCR_TERMS_COUNT,
            i64::try_from(ctx.ocr_terms_count).unwrap_or(i64::MAX),
        ));
        span.set_attribute(KeyValue::new(
            ATTR_CONTEXT_HAS_SCREENSHOT,
            ctx.has_screenshot,
        ));
        span.set_attribute(KeyValue::new(
            ATTR_CONTEXT_SESSION_UTTERANCES,
            i64::try_from(ctx.session_utterances).unwrap_or(i64::MAX),
        ));
        span.set_attribute(KeyValue::new(
            ATTR_CONTEXT_SESSION_TERMS_COUNT,
            i64::try_from(ctx.session_terms_count).unwrap_or(i64::MAX),
        ));
        span.set_attribute(KeyValue::new(
            ATTR_CONTEXT_ESTIMATED_TOKENS,
            i64::try_from(ctx.estimated_tokens).unwrap_or(i64::MAX),
        ));
        span.set_attribute(KeyValue::new(
            ATTR_CONTEXT_WAIT_TIMED_OUT,
            ctx.wait_timed_out,
        ));
        span.set_attribute(KeyValue::new(ATTR_LLM_INTENT_PROFILE, ctx.intent_profile));
        span.set_attribute(KeyValue::new(
            ATTR_LLM_DECISION_SCENE_APPLIED,
            ctx.decision_scene_applied,
        ));
        span.set_attribute(KeyValue::new(
            ATTR_LLM_DECISION_VISUAL_SKIPPED,
            ctx.decision_visual_skipped,
        ));
    }

    pub fn record_usage(&mut self, usage: &LlmUsage) {
        let Some(span) = self.span.as_mut() else {
            return;
        };
        if let Some(input) = usage.input_tokens {
            span.set_attribute(KeyValue::new(
                ATTR_GEN_AI_USAGE_INPUT_TOKENS,
                i64::try_from(input).unwrap_or(i64::MAX),
            ));
        }
        if let Some(output) = usage.output_tokens {
            span.set_attribute(KeyValue::new(
                ATTR_GEN_AI_USAGE_OUTPUT_TOKENS,
                i64::try_from(output).unwrap_or(i64::MAX),
            ));
        }
        if let Some(cache_read) = usage.cache_read_input_tokens {
            span.set_attribute(KeyValue::new(
                ATTR_GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
                i64::try_from(cache_read).unwrap_or(i64::MAX),
            ));
        }
    }

    pub fn record_polish_outcome(&mut self, metrics: &PolishOutcomeMetrics) {
        let Some(span) = self.span.as_mut() else {
            return;
        };
        span.set_attribute(KeyValue::new(
            ATTR_LLM_OUTPUT_CHARS,
            i64::try_from(metrics.output_chars).unwrap_or(i64::MAX),
        ));
        span.set_attribute(KeyValue::new(ATTR_LLM_TEXT_CHANGED, metrics.text_changed));
        span.set_attribute(KeyValue::new(
            ATTR_LLM_EDIT_DISTANCE,
            i64::try_from(metrics.edit_distance).unwrap_or(i64::MAX),
        ));
        span.set_attribute(KeyValue::new(
            ATTR_LLM_NORMALIZED_EDIT_DISTANCE,
            metrics.normalized_edit_distance,
        ));
        span.set_attribute(KeyValue::new(ATTR_LLM_LENGTH_RATIO, metrics.length_ratio));
        span.set_attribute(KeyValue::new(
            ATTR_LLM_GUARD_REJECT_REASON,
            metrics.guard_reject_reason,
        ));
        if metrics.guard_reject_reason != "none" {
            // Keep guardrail rejections as WARNING without setting OTel Status::error,
            // so Langfuse/Tempo dashboards distinguish guardrail fallbacks from hard
            // HTTP/provider errors.
            span.set_attribute(KeyValue::new(ATTR_LANGFUSE_OBS_LEVEL, "WARNING"));
        }
    }

    pub fn record_finish_reason(&mut self, reason: &str) {
        if let Some(span) = self.span.as_mut() {
            span.set_attribute(KeyValue::new(
                ATTR_GEN_AI_RESPONSE_FINISH_REASON,
                reason.to_string(),
            ));
        }
    }

    pub fn record_error(&mut self, message: &str) {
        if let Some(span) = self.span.as_mut() {
            span.set_attribute(KeyValue::new(ATTR_LANGFUSE_OBS_LEVEL, "ERROR"));
            span.set_status(Status::error(message.to_string()));
        }
    }
}

impl Drop for LlmChatSpan {
    fn drop(&mut self) {
        if let Some(mut span) = self.span.take() {
            span.end();
        }
    }
}

/// Child span guard for a Gemini Decision 2 evaluation (`decision.evaluate`, Langfuse `generation`).
/// Automatically attaches to `Context::current()` when invoked inside a `DictationTrace`
/// (including async guardrail tasks spawned via `.with_context(parent_ctx)`).
/// Never records raw transcript text, selected text, or API keys.
pub struct DecisionSpan {
    span: Option<SdkSpan>,
}

impl DecisionSpan {
    pub fn start(
        operation: &str,
        protocol: &str,
        endpoint_host: &str,
        model: &str,
        via_proxy_client: bool,
    ) -> Self {
        let span = with_tracer(|tracer| {
            let builder = tracer
                .span_builder(SPAN_DECISION_EVALUATE)
                .with_kind(SpanKind::Client)
                .with_attributes([
                    KeyValue::new(ATTR_LANGFUSE_OBS_TYPE, "generation"),
                    KeyValue::new(ATTR_DECISION_OPERATION, operation.to_string()),
                    KeyValue::new(ATTR_DECISION_PROTOCOL, protocol.to_string()),
                    KeyValue::new(ATTR_DECISION_ENDPOINT_HOST, endpoint_host.to_string()),
                    KeyValue::new(ATTR_DECISION_MODEL, model.to_string()),
                    KeyValue::new(ATTR_DECISION_VIA_PROXY_CLIENT, via_proxy_client),
                ]);
            let current = Context::current();
            if current.has_active_span() {
                tracer.build_with_context(builder, &current)
            } else {
                tracer.build(builder)
            }
        });
        Self { span }
    }

    pub fn record_ttft_ms(&mut self, ttft_ms: f64) {
        if let Some(span) = self.span.as_mut() {
            span.set_attribute(KeyValue::new(ATTR_DECISION_TTFT_MS, ttft_ms));
        }
    }

    pub fn record_total_ms(&mut self, total_ms: f64) {
        if let Some(span) = self.span.as_mut() {
            span.set_attribute(KeyValue::new(ATTR_DECISION_TOTAL_MS, total_ms));
        }
    }

    pub fn record_http_status(&mut self, status_code: u16) {
        if let Some(span) = self.span.as_mut() {
            span.set_attribute(KeyValue::new(
                ATTR_DECISION_HTTP_STATUS,
                i64::from(status_code),
            ));
        }
    }

    pub fn record_outcome(&mut self, outcome: &str) {
        if let Some(span) = self.span.as_mut() {
            span.set_attribute(KeyValue::new(ATTR_DECISION_OUTCOME, outcome.to_string()));
            if outcome != "ok" {
                span.set_attribute(KeyValue::new(ATTR_LANGFUSE_OBS_LEVEL, "WARNING"));
            }
        }
    }

    pub fn record_usage(&mut self, input_tokens: Option<u64>, output_tokens: Option<u64>) {
        let Some(span) = self.span.as_mut() else {
            return;
        };
        if let Some(input) = input_tokens {
            span.set_attribute(KeyValue::new(
                ATTR_GEN_AI_USAGE_INPUT_TOKENS,
                i64::try_from(input).unwrap_or(i64::MAX),
            ));
        }
        if let Some(output) = output_tokens {
            span.set_attribute(KeyValue::new(
                ATTR_GEN_AI_USAGE_OUTPUT_TOKENS,
                i64::try_from(output).unwrap_or(i64::MAX),
            ));
        }
    }

    pub fn record_route_verdict(
        &mut self,
        scene: Option<&str>,
        scene_confidence: f32,
        intent: &str,
        needs_visual: bool,
        asr_looks_corrupted: bool,
        confidence: f32,
    ) {
        if let Some(span) = self.span.as_mut() {
            if let Some(scene_value) = scene {
                span.set_attribute(KeyValue::new(
                    ATTR_DECISION_ROUTE_SCENE,
                    scene_value.to_string(),
                ));
            }
            let round4 = |v: f32| (f64::from(v) * 10_000.0).round() / 10_000.0;
            span.set_attribute(KeyValue::new(
                ATTR_DECISION_ROUTE_SCENE_CONFIDENCE,
                round4(scene_confidence),
            ));
            span.set_attribute(KeyValue::new(
                ATTR_DECISION_ROUTE_INTENT,
                intent.to_string(),
            ));
            span.set_attribute(KeyValue::new(
                ATTR_DECISION_ROUTE_NEEDS_VISUAL,
                needs_visual,
            ));
            span.set_attribute(KeyValue::new(
                ATTR_DECISION_ROUTE_ASR_CORRUPTED,
                asr_looks_corrupted,
            ));
            span.set_attribute(KeyValue::new(
                ATTR_DECISION_ROUTE_CONFIDENCE,
                round4(confidence),
            ));
        }
    }

    pub fn record_guardrail_verdict(&mut self, is_over_corrected: bool, is_assistant_leak: bool) {
        if let Some(span) = self.span.as_mut() {
            let flagged = is_over_corrected || is_assistant_leak;
            span.set_attribute(KeyValue::new(
                ATTR_DECISION_GUARDRAIL_OVER_CORRECTED,
                is_over_corrected,
            ));
            span.set_attribute(KeyValue::new(
                ATTR_DECISION_GUARDRAIL_ASSISTANT_LEAK,
                is_assistant_leak,
            ));
            span.set_attribute(KeyValue::new(ATTR_DECISION_GUARDRAIL_FLAGGED, flagged));
            if flagged {
                // Mark flagged guardrail verdicts as WARNING without OTel Status::error
                // so Langfuse distinguishes semantic warnings from hard transport/HTTP errors.
                span.set_attribute(KeyValue::new(ATTR_LANGFUSE_OBS_LEVEL, "WARNING"));
            }
        }
    }

    pub fn record_error(&mut self, message: &str) {
        if let Some(span) = self.span.as_mut() {
            span.set_attribute(KeyValue::new(ATTR_LANGFUSE_OBS_LEVEL, "ERROR"));
            span.set_status(Status::error(message.to_string()));
        }
    }
}

impl Drop for DecisionSpan {
    fn drop(&mut self) {
        if let Some(mut span) = self.span.take() {
            span.end();
        }
    }
}

fn sanitize_vision_rejection_preview(raw: &str) -> String {
    const MAX_PREVIEW_CHARS: usize = 200;
    let trimmed_raw = raw.trim();
    if trimmed_raw.is_empty() {
        return String::new();
    }
    let lower = trimmed_raw.to_ascii_lowercase();
    if lower.contains("<transcript") || lower.contains("data:image") {
        return "[REDACTED]".to_string();
    }
    // Run secret detection before collapsing newlines so multi-line `.env`
    // dumps still trigger `SanitizedText::DropAll`.
    let safe = match pony_speak_core::context::sanitizer::sanitize_secret_text(trimmed_raw) {
        pony_speak_core::context::sanitizer::SanitizedText::DropAll => {
            return "[REDACTED]".to_string();
        }
        pony_speak_core::context::sanitizer::SanitizedText::Clean(c) => c,
    };
    let normalized: String = safe
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let clean = normalized.trim();
    if clean.is_empty() {
        return String::new();
    }
    let char_count = clean.chars().count();
    if char_count <= MAX_PREVIEW_CHARS {
        clean.to_string()
    } else {
        let prefix: String = clean.chars().take(MAX_PREVIEW_CHARS - 1).collect();
        format!("{prefix}…")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_field_attribute_keys_stay_under_pony_namespace() {
        let keys = [
            ATTR_NEAR_FIELD_ENABLED,
            ATTR_NEAR_FIELD_BASELINE_RMS,
            ATTR_NEAR_FIELD_ENERGY_RATIO_DB,
            ATTR_NEAR_FIELD_REJECTED_FRAMES,
            ATTR_NEAR_FIELD_ACOUSTIC_PENALTY_DB,
            ATTR_NEAR_FIELD_REJECTION_REASON,
        ];
        for key in keys {
            assert!(
                key.starts_with("pony.near_field."),
                "unexpected near-field attribute namespace: {key}"
            );
            assert!(
                !key.starts_with("gen_ai."),
                "near-field attribute must not pollute gen_ai.*: {key}"
            );
        }
    }

    #[test]
    fn record_near_field_handles_disabled_trace_and_non_finite_values() {
        let trace = DictationTrace::start("test-near-field-session");
        trace.record_near_field(&NearFieldMetrics {
            enabled: true,
            baseline_rms: 0.06,
            energy_ratio_db: Some(-1.5),
            rejected_frames: 4,
            acoustic_penalty_db: 1.2,
            rejection_reason: Some("severe_far_field_energy"),
        });
        trace.record_near_field(&NearFieldMetrics {
            enabled: false,
            baseline_rms: f64::NAN,
            energy_ratio_db: Some(f64::INFINITY),
            rejected_frames: 0,
            acoustic_penalty_db: f64::NEG_INFINITY,
            rejection_reason: None,
        });
        trace.finish();
    }

    #[test]
    fn audio_pipeline_attribute_names_stay_under_pony_audio_namespace_and_outside_gen_ai() {
        let keys = [
            ATTR_AUDIO_NOISE_SUPPRESSION_ENABLED,
            ATTR_AUDIO_DENOISER_REQUESTED,
            ATTR_AUDIO_DENOISER_BACKEND,
            ATTR_AUDIO_SPECTRAL_SUPPRESSOR_ACTIVE,
            ATTR_AUDIO_NEAR_FIELD_MODE,
            ATTR_AUDIO_VAD_ENABLED,
            ATTR_AUDIO_VAD_BACKEND,
            ATTR_AUDIO_VOICEPRINT_ENABLED,
            ATTR_AUDIO_AMBIENT_REGIME,
            ATTR_AUDIO_AMBIENT_NOISE_FLOOR_DBFS,
            ATTR_AUDIO_NOISE_ATTENUATION_DB,
            ATTR_AUDIO_DENOISER_MS,
            ATTR_AUDIO_HOLD_CAPPED_COUNT,
            ATTR_AUDIO_PREFILL_TRIMMED_MS,
        ];
        for key in keys {
            assert!(
                key.starts_with("pony.audio."),
                "unexpected audio attribute namespace: {key}"
            );
            assert!(
                !key.starts_with("gen_ai."),
                "audio attribute must not pollute gen_ai.*: {key}"
            );
        }
    }

    #[test]
    fn record_audio_pipeline_handles_disabled_trace_and_non_finite_values() {
        let trace = DictationTrace::start("test-audio-pipeline-session");
        trace.record_audio_pipeline(&AudioPipelineMetrics {
            noise_suppression_enabled: true,
            denoiser_requested: "auto",
            denoiser_backend: "rnnoise",
            spectral_suppressor_active: true,
            clean_mic_bypass_active: false,
            near_field_mode: "auto",
            vad_enabled: true,
            vad_backend: "silero",
            voiceprint_enabled: false,
            ambient_regime: "noisy",
            ambient_noise_floor_dbfs: -31.5,
            noise_attenuation_db: Some(11.4),
            denoiser_ms: 8,
            hold_capped_count: 2,
            prefill_trimmed_ms: 320,
        });
        trace.record_audio_pipeline(&AudioPipelineMetrics {
            noise_suppression_enabled: false,
            denoiser_requested: "none",
            denoiser_backend: "none",
            spectral_suppressor_active: false,
            clean_mic_bypass_active: true,
            near_field_mode: "balanced",
            vad_enabled: false,
            vad_backend: "earshot",
            voiceprint_enabled: false,
            ambient_regime: "quiet",
            ambient_noise_floor_dbfs: f64::NAN,
            noise_attenuation_db: Some(f64::INFINITY),
            denoiser_ms: 0,
            hold_capped_count: 0,
            prefill_trimmed_ms: 0,
        });
        trace.finish();
    }

    #[test]
    fn vision_rejection_preview_bounds_utf8_and_redacts_secrets() {
        let secret = "invalid image payload for key sk-proj-abcdefghijklmnopqrstuvwxyz123456";
        let preview = sanitize_vision_rejection_preview(secret);
        assert!(!preview.contains("sk-proj-"));
        assert!(preview.contains("[REDACTED]"));

        // Multiline .env dump must still trigger DropAll before newline normalization.
        let env_dump = "API_KEY=abcdef1234567890\nSECRET_TOKEN=xyz9876543210";
        assert_eq!(sanitize_vision_rejection_preview(env_dump), "[REDACTED]");

        // Defense-in-depth: raw transcript echoes or base64 image URIs fail closed.
        assert_eq!(
            sanitize_vision_rejection_preview("bad request: <transcript>hello</transcript>"),
            "[REDACTED]"
        );
        assert_eq!(
            sanitize_vision_rejection_preview("unsupported data:image/jpeg;base64,/9j/4AAQ"),
            "[REDACTED]"
        );

        let long_zh = "多模态请求被拒收：".repeat(30);
        let bounded = sanitize_vision_rejection_preview(&long_zh);
        assert!(bounded.chars().count() <= 200);
        assert!(bounded.ends_with('…'));

        assert_eq!(sanitize_vision_rejection_preview("   \n\t  "), "");
    }
}

/// Privacy-safe quality and guardrail outcome metrics attached to `llm.chat`
/// after post-processing validation completes. Contains counts/ratios only —
/// never raw transcript or polished text.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolishOutcomeMetrics {
    pub output_chars: usize,
    pub text_changed: bool,
    pub edit_distance: usize,
    pub normalized_edit_distance: f64,
    pub length_ratio: f64,
    pub guard_reject_reason: &'static str,
}

/// Cap per-side char length for Levenshtein calculation so worst-case memory
/// and CPU remain bounded even on unusually long dictations.
const MAX_EDIT_DISTANCE_CHARS: usize = 512;

fn char_levenshtein(a: &[char], b: &[char]) -> usize {
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

/// Compute privacy-safe edit/ratio/guard metrics between the ASR draft and
/// post-processed LLM output.
pub fn compute_polish_outcome_metrics(
    draft: &str,
    output: &str,
    guard_reject_reason: &'static str,
) -> PolishOutcomeMetrics {
    let draft_trimmed = draft.trim();
    let output_trimmed = output.trim();
    let draft_chars: Vec<char> = draft_trimmed.chars().collect();
    let output_chars: Vec<char> = output_trimmed.chars().collect();
    let draft_len = draft_chars.len();
    let output_len = output_chars.len();
    let text_changed = draft_trimmed != output_trimmed;

    let edit_distance = if !text_changed {
        0
    } else {
        // Trim common prefix and suffix in O(n) before bounding Levenshtein so
        // tail-only edits on long (>512 char) dictations are measured accurately.
        let prefix_len = draft_chars
            .iter()
            .zip(output_chars.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let draft_rem = &draft_chars[prefix_len..];
        let output_rem = &output_chars[prefix_len..];
        let suffix_len = draft_rem
            .iter()
            .rev()
            .zip(output_rem.iter().rev())
            .take_while(|(a, b)| a == b)
            .count();
        let d_mid = &draft_rem[..draft_rem.len() - suffix_len];
        let o_mid = &output_rem[..output_rem.len() - suffix_len];

        if d_mid.len() <= MAX_EDIT_DISTANCE_CHARS && o_mid.len() <= MAX_EDIT_DISTANCE_CHARS {
            char_levenshtein(d_mid, o_mid)
        } else {
            let d_cap = &d_mid[..d_mid.len().min(MAX_EDIT_DISTANCE_CHARS)];
            let o_cap = &o_mid[..o_mid.len().min(MAX_EDIT_DISTANCE_CHARS)];
            let dist = char_levenshtein(d_cap, o_cap) + d_mid.len().abs_diff(o_mid.len());
            dist.max(1)
        }
    };

    let denom = draft_len.max(output_len).max(1) as f64;
    let normalized_edit_distance = (edit_distance as f64 / denom).min(1.0);
    let length_ratio = if draft_len == 0 {
        if output_len == 0 {
            1.0
        } else {
            output_len as f64
        }
    } else {
        output_len as f64 / draft_len as f64
    };

    PolishOutcomeMetrics {
        output_chars: output_len,
        text_changed,
        edit_distance,
        normalized_edit_distance,
        length_ratio,
        guard_reject_reason,
    }
}
