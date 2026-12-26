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
pub const SPAN_LLM_CHAT: &str = "llm.chat";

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

pub const ATTR_ASR_MODEL: &str = "pony.asr.model";
pub const ATTR_ASR_AUDIO_DURATION_MS: &str = "pony.asr.audio_duration_ms";
pub const ATTR_ASR_RTF: &str = "pony.asr.rtf";
pub const ATTR_ASR_LANGUAGE: &str = "pony.asr.language";
pub const ATTR_ASR_CHUNK_COUNT: &str = "pony.asr.chunk_count";
pub const ATTR_ASR_VAD_FILTERED: &str = "pony.asr.vad_filtered";
pub const ATTR_ASR_LIVE_DECODE: &str = "pony.asr.live_decode";

pub const ATTR_LLM_MODE: &str = "pony.llm.mode";
pub const ATTR_LLM_ENDPOINT_SANITIZED: &str = "pony.llm.endpoint";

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
    pub audio_duration_ms: i64,
    pub rtf: f64,
    pub language: Option<String>,
    pub chunk_count: Option<i64>,
    pub vad_filtered: bool,
    pub live_decode: bool,
}

/// Root trace guard for one dictation session (`dictation`).
/// Holds `None` when trace reporting is disabled (zero allocation).
pub struct DictationTrace {
    cx: Option<Context>,
}

impl DictationTrace {
    pub fn start(session_id: &str) -> Self {
        let cx = with_tracer(|tracer| {
            let span = tracer
                .span_builder(SPAN_DICTATION)
                .with_kind(SpanKind::Internal)
                .with_attributes([
                    KeyValue::new(ATTR_LANGFUSE_TRACE_NAME, SPAN_DICTATION),
                    KeyValue::new(
                        ATTR_LANGFUSE_TRACE_TAGS,
                        Value::Array(opentelemetry::Array::String(vec!["desktop".into()])),
                    ),
                    KeyValue::new(ATTR_LANGFUSE_SESSION_ID, session_id.to_string()),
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
        let span = with_tracer(|tracer| {
            let builder = tracer
                .span_builder(SPAN_TRANSCRIPTION_LOCAL)
                .with_kind(SpanKind::Internal);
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
