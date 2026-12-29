use crate::settings::{PostProcessApiFormat, PostProcessProvider};
use log::{debug, error, info};
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE, REFERER, USER_AGENT};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::error::Error as StdError;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Serialize)]
#[serde(untagged)]
enum ChatMessageContent {
    Text(String),
    Parts(Vec<OpenAiContentPart>),
}

impl std::fmt::Debug for ChatMessageContent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Text(s) => f.debug_tuple("Text").field(&s.len()).finish(),
            Self::Parts(p) => f.debug_tuple("Parts").field(&p.len()).finish(),
        }
    }
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum OpenAiContentPart {
    Text { text: String },
    ImageUrl { image_url: OpenAiImageUrl },
}

#[derive(Serialize)]
struct OpenAiImageUrl {
    url: String,
    detail: &'static str,
}

#[derive(Debug, Serialize)]
struct ChatMessage {
    role: String,
    content: ChatMessageContent,
}

#[derive(Debug, Serialize)]
struct JsonSchema {
    name: String,
    strict: bool,
    schema: Value,
}

#[derive(Debug, Serialize)]
struct ResponseFormat {
    #[serde(rename = "type")]
    format_type: String,
    json_schema: JsonSchema,
}

#[derive(Debug, Serialize, Clone, Default, PartialEq)]
struct ReasoningConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    exclude: Option<bool>,
}

/// Request fields used to ask an endpoint to skip reasoning/thinking.
/// Providers disagree on the field name and accepted values, so at most one of
/// these is set per request (see `reasoning_disable_params`).
#[derive(Debug, Serialize, Clone, Default, PartialEq)]
struct ReasoningParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<ReasoningConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    enable_thinking: Option<bool>,
}

impl ReasoningParams {
    fn is_empty(&self) -> bool {
        self.reasoning_effort.is_none()
            && self.reasoning.is_none()
            && self.thinking.is_none()
            && self.enable_thinking.is_none()
    }
}

/// Pick the reasoning-disable request fields an endpoint understands.
/// Unknown endpoints get the common OpenAI-style field; if they reject it,
/// the request is retried without it (see `send_chat_completion_with_schema`).
fn reasoning_disable_params(provider: &PostProcessProvider) -> ReasoningParams {
    let base_url = provider.base_url.to_lowercase();
    if base_url.contains("api.deepseek.com") {
        // DeepSeek rejects reasoning_effort "none" and uses its own field:
        // https://api-docs.deepseek.com/guides/thinking_mode
        ReasoningParams {
            thinking: Some(serde_json::json!({ "type": "disabled" })),
            ..Default::default()
        }
    } else if base_url.contains("dashscope.aliyuncs.com") || base_url.contains("api.siliconflow.cn")
    {
        // Alibaba Cloud Model Studio (DashScope) and SiliconFlow use
        // `enable_thinking: false` to disable chain-of-thought on Qwen/thinking models.
        ReasoningParams {
            enable_thinking: Some(false),
            ..Default::default()
        }
    } else if provider.id == "openrouter" {
        // OpenRouter nested object; exclude:true also keeps reasoning text out
        // of the response so it can't pollute structured-output JSON parsing
        ReasoningParams {
            reasoning: Some(ReasoningConfig {
                effort: Some("none".to_string()),
                exclude: Some(true),
            }),
            ..Default::default()
        }
    } else {
        ReasoningParams {
            reasoning_effort: Some("none".to_string()),
            ..Default::default()
        }
    }
}

/// Per-instance cache of endpoint capability rejections and pre-warm cooldowns.
///
/// Encapsulating these maps in a struct allows tests and embedded host instances
/// to isolate endpoint state instead of sharing uncoordinated module globals.
#[derive(Default)]
pub(crate) struct LlmEndpointCache {
    reasoning_rejections: Mutex<HashSet<String>>,
    vision_rejections: Mutex<HashSet<String>>,
    prewarm_history: Mutex<HashMap<String, Instant>>,
}

impl LlmEndpointCache {
    pub(crate) fn new() -> Self {
        Self::default()
    }
}

fn default_endpoint_cache() -> &'static LlmEndpointCache {
    static CACHE: OnceLock<LlmEndpointCache> = OnceLock::new();
    CACHE.get_or_init(LlmEndpointCache::new)
}

fn reasoning_rejections() -> &'static Mutex<HashSet<String>> {
    &default_endpoint_cache().reasoning_rejections
}

fn endpoint_key(provider: &PostProcessProvider, model: &str) -> String {
    format!("{}|{}", provider.base_url.trim_end_matches('/'), model)
}

fn is_known_rejected(key: &str) -> bool {
    reasoning_rejections()
        .lock()
        .map(|set| set.contains(key))
        .unwrap_or(false)
}

fn remember_rejection(key: String) {
    if let Ok(mut set) = reasoning_rejections().lock() {
        set.insert(key);
    }
}

/// Request timeout applied when attaching an L3 multimodal screenshot so a
/// stalled vision endpoint degrades promptly to a text-only retry.
const VISION_REQUEST_TIMEOUT: Duration = Duration::from_secs(12);
const VISION_REJECTIONS_CAP: usize = 256;

/// Endpoints (base_url|model) that rejected multimodal image input with HTTP
/// 400/415/422. Tracked independently of `reasoning_rejections()` so text-only
/// models skip screenshot uploads on subsequent requests without disabling
/// reasoning-parameter handling.
fn vision_rejections() -> &'static Mutex<HashSet<String>> {
    &default_endpoint_cache().vision_rejections
}

fn is_vision_rejected(key: &str) -> bool {
    vision_rejections()
        .lock()
        .map(|set| set.contains(key))
        .unwrap_or(false)
}

fn remember_vision_rejection(key: String) {
    if let Ok(mut set) = vision_rejections().lock() {
        if set.len() < VISION_REJECTIONS_CAP {
            set.insert(key);
        }
    }
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest {
    model: String,
    messages: Vec<ChatMessage>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat>,
    #[serde(flatten)]
    reasoning: ReasoningParams,
}

#[derive(Debug, Deserialize, Default)]
struct ChatPromptTokensDetails {
    #[serde(default)]
    cached_tokens: Option<u64>,
}

#[derive(Debug, Deserialize, Default)]
struct ChatCompletionUsage {
    #[serde(default)]
    prompt_tokens: Option<u64>,
    #[serde(default)]
    completion_tokens: Option<u64>,
    #[serde(default)]
    prompt_tokens_details: Option<ChatPromptTokensDetails>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<ChatChoice>,
    #[serde(default)]
    usage: Option<ChatCompletionUsage>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatMessageResponse,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatMessageResponse {
    content: Option<String>,
}

/// Output budget for Anthropic Messages requests, where `max_tokens` is
/// required. Ample for a cleaned-up dictation.
const ANTHROPIC_MAX_TOKENS: u32 = 4096;

#[derive(Serialize)]
#[serde(untagged)]
enum AnthropicMessageContent {
    Text(String),
    Blocks(Vec<AnthropicInputBlock>),
}

impl std::fmt::Debug for AnthropicMessageContent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Text(s) => f.debug_tuple("Text").field(&s.len()).finish(),
            Self::Blocks(b) => f.debug_tuple("Blocks").field(&b.len()).finish(),
        }
    }
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicInputBlock {
    Text { text: String },
    Image { source: AnthropicImageSource },
}

#[derive(Serialize)]
struct AnthropicImageSource {
    #[serde(rename = "type")]
    source_type: &'static str,
    media_type: &'static str,
    data: String,
}

#[derive(Debug, Serialize)]
struct AnthropicMessage {
    role: String,
    content: AnthropicMessageContent,
}

#[derive(Debug, Serialize)]
struct AnthropicMessagesRequest {
    model: String,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    messages: Vec<AnthropicMessage>,
}

#[derive(Debug, Deserialize, Default)]
struct AnthropicUsage {
    #[serde(default)]
    input_tokens: Option<u64>,
    #[serde(default)]
    output_tokens: Option<u64>,
    #[serde(default)]
    cache_read_input_tokens: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessagesResponse {
    content: Vec<AnthropicContentBlock>,
    stop_reason: Option<String>,
    #[serde(default)]
    usage: Option<AnthropicUsage>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum AnthropicContentBlock {
    Text {
        text: String,
    },
    /// Thinking and any other non-text blocks
    #[serde(other)]
    Other,
}

impl AnthropicMessagesResponse {
    fn into_text(self) -> Option<String> {
        let text: String = self
            .content
            .into_iter()
            .filter_map(|block| match block {
                AnthropicContentBlock::Text { text } => Some(text),
                AnthropicContentBlock::Other => None,
            })
            .collect();
        (!text.is_empty()).then_some(text)
    }
}

/// Build headers for API requests based on provider type
fn build_headers(provider: &PostProcessProvider, api_key: &str) -> Result<HeaderMap, String> {
    let mut headers = HeaderMap::new();

    // Common headers
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    headers.insert(
        REFERER,
        HeaderValue::from_static("https://github.com/lanhui100/pony-speak"),
    );
    headers.insert(
        USER_AGENT,
        HeaderValue::from_static("PonySpeak/1.0 (+https://github.com/lanhui100/pony-speak)"),
    );
    headers.insert("X-Title", HeaderValue::from_static("Pony Speak"));

    // Provider-specific auth headers
    if !api_key.is_empty() {
        if provider.api_format == PostProcessApiFormat::Anthropic {
            headers.insert(
                "x-api-key",
                HeaderValue::from_str(api_key)
                    .map_err(|e| format!("Invalid API key header value: {}", e))?,
            );
            headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        } else {
            headers.insert(
                AUTHORIZATION,
                HeaderValue::from_str(&format!("Bearer {}", api_key))
                    .map_err(|e| format!("Invalid authorization header value: {}", e))?,
            );
        }
    }

    Ok(headers)
}

/// HTTP client with provider-specific headers. The headers are set per
/// request, so every instance can share one connection pool and consecutive
/// requests reuse an open connection instead of a new TCP + TLS handshake.
struct ProviderClient {
    client: &'static reqwest::Client,
    headers: HeaderMap,
}

impl ProviderClient {
    fn post(&self, url: &str) -> reqwest::RequestBuilder {
        self.client.post(url).headers(self.headers.clone())
    }

    fn get(&self, url: &str) -> reqwest::RequestBuilder {
        self.client.get(url).headers(self.headers.clone())
    }
}

/// Whether the URL points at this machine. reqwest has no built-in proxy
/// bypass for loopback, so a system proxy would otherwise capture requests to
/// a local server.
fn is_loopback(url: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(url) else {
        return false;
    };
    let Some(host) = url.host_str() else {
        return false;
    };
    let host = host.to_ascii_lowercase();
    host == "localhost"
        || host.ends_with(".localhost")
        || host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Process-wide clients, one that follows the system proxy and one that
/// connects directly for loopback providers. A short idle timeout and TCP
/// keepalive keep the pool from handing out connections that died during sleep
/// or a network change.
fn shared_client(base_url: &str) -> Result<&'static reqwest::Client, String> {
    static PROXIED: OnceLock<reqwest::Client> = OnceLock::new();
    static DIRECT: OnceLock<reqwest::Client> = OnceLock::new();
    let direct = is_loopback(base_url);
    let cell = if direct { &DIRECT } else { &PROXIED };
    if let Some(client) = cell.get() {
        return Ok(client);
    }
    let mut builder = reqwest::Client::builder()
        .pool_idle_timeout(Duration::from_secs(30))
        .tcp_keepalive(Duration::from_secs(15))
        .connect_timeout(Duration::from_secs(10));
    if direct {
        builder = builder.no_proxy();
    }
    let client = builder
        .build()
        .map_err(|e| report_reqwest_error("Failed to build HTTP client", &e))?;
    Ok(cell.get_or_init(|| client))
}

/// Create an HTTP client with provider-specific headers
fn create_client(provider: &PostProcessProvider, api_key: &str) -> Result<ProviderClient, String> {
    Ok(ProviderClient {
        client: shared_client(&provider.base_url)?,
        headers: build_headers(provider, api_key)?,
    })
}

const PREWARM_COOLDOWN: Duration = Duration::from_secs(15);
const PREWARM_RATE_LIMIT_BACKOFF: Duration = Duration::from_secs(120);
const PREWARM_TIMEOUT: Duration = Duration::from_secs(3);
const PREWARM_HISTORY_CAP: usize = 32;

/// Maps each origin to the earliest `Instant` when the next pre-warm is allowed.
fn prewarm_history() -> &'static Mutex<HashMap<String, Instant>> {
    &default_endpoint_cache().prewarm_history
}

/// Extract a normalized `scheme://host[:port]` origin for HTTP(S) connection
/// pre-warming. Returns `None` for non-HTTP schemes or invalid URLs.
fn prewarm_origin(base_url: &str) -> Option<String> {
    let parsed = reqwest::Url::parse(base_url.trim()).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    let host = parsed.host_str()?;
    Some(match parsed.port() {
        Some(port) => format!("{}://{}:{}", parsed.scheme(), host, port),
        None => format!("{}://{}", parsed.scheme(), host),
    })
}

fn should_prewarm_origin(origin: &str, now: Instant) -> bool {
    let Ok(mut map) = prewarm_history().lock() else {
        return false;
    };
    if map
        .get(origin)
        .is_some_and(|next_allowed| now < *next_allowed)
    {
        return false;
    }
    if map.len() >= PREWARM_HISTORY_CAP {
        map.retain(|_, next_allowed| now < *next_allowed);
    }
    map.insert(origin.to_string(), now + PREWARM_COOLDOWN);
    true
}

fn extend_prewarm_backoff(origin: &str, backoff: Duration) {
    if let Ok(mut map) = prewarm_history().lock() {
        map.insert(origin.to_string(), Instant::now() + backoff);
    }
}

/// Fire-and-forget TCP/TLS connection pre-warming for the active LLM provider.
/// Called when recording starts so handshake latency is hidden behind speech
/// capture rather than added after transcription finishes.
pub fn prewarm_connection(provider: &PostProcessProvider) {
    if provider.id == "apple_intelligence" {
        return;
    }
    let Some(origin) = prewarm_origin(&provider.base_url) else {
        return;
    };
    if !should_prewarm_origin(&origin, Instant::now()) {
        return;
    }
    let base_url = provider.base_url.clone();
    tauri::async_runtime::spawn(async move {
        let Ok(client) = shared_client(&base_url) else {
            return;
        };
        let target = format!("{origin}/");
        if let Ok(resp) = client
            .head(&target)
            .header(
                USER_AGENT,
                HeaderValue::from_static(
                    "PonySpeak/1.0 (+https://github.com/lanhui100/pony-speak)",
                ),
            )
            .timeout(PREWARM_TIMEOUT)
            .send()
            .await
        {
            if resp.status().as_u16() == 429 {
                extend_prewarm_backoff(&origin, PREWARM_RATE_LIMIT_BACKOFF);
            }
        }
        debug!("Pre-warmed LLM connection pool for {}", origin);
    });
}

/// Format a bounded error source chain.
///
/// `reqwest::Error`'s Display implementation intentionally gives only a short
/// summary. Nested causes contain the useful transport details, such as a
/// certificate validation failure, an HTTP/2 error, or a connection reset.
/// Callers must skip source types whose Display text can quote payload data.
fn error_source_chain(error: &(dyn StdError + 'static)) -> Vec<String> {
    let mut causes = Vec::new();
    let mut source = error.source();

    // Defensive cap in case a third-party error exposes a cyclic source chain.
    for _ in 0..16 {
        let Some(cause) = source else {
            break;
        };
        causes.push(cause.to_string());
        source = cause.source();
    }

    causes
}

fn reqwest_error_kinds(error: &reqwest::Error) -> String {
    let mut kinds = Vec::new();

    if error.is_builder() {
        kinds.push("builder");
    }
    if error.is_connect() {
        kinds.push("connect");
    }
    if error.is_request() {
        kinds.push("request");
    }
    if error.is_redirect() {
        kinds.push("redirect");
    }
    if error.is_timeout() {
        kinds.push("timeout");
    }
    if error.is_status() {
        kinds.push("status");
    }
    if error.is_body() {
        kinds.push("body");
    }
    if error.is_decode() {
        kinds.push("decode");
    }
    if error.is_upgrade() {
        kinds.push("upgrade");
    }

    if kinds.is_empty() {
        "unknown".to_string()
    } else {
        kinds.join(", ")
    }
}

fn sanitized_url(url: &reqwest::Url) -> String {
    let mut url = url.clone();

    // Custom endpoints should not contain credentials or query-string tokens,
    // but omit them from diagnostics in case one does.
    let _ = url.set_username("");
    let _ = url.set_password(None);
    url.set_query(None);
    url.set_fragment(None);

    url.to_string()
}

fn sanitized_url_for_log(url: &str) -> String {
    reqwest::Url::parse(url)
        .map(|url| sanitized_url(&url))
        // Do not echo an invalid URL: the parse failure might have been caused
        // by sensitive data entered in the custom endpoint field.
        .unwrap_or_else(|_| "<invalid URL>".to_string())
}

/// Redact any echoed `data:image/...` base64 URI from a provider error body so
/// misbehaving proxies cannot leak screenshot bytes into logs or error strings.
fn sanitize_error_body(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(512));
    let mut rest = raw;
    while let Some(idx) = rest.find("data:image/") {
        out.push_str(&rest[..idx]);
        out.push_str("<redacted-image-data>");
        let after = &rest[idx + "data:image/".len()..];
        let end = after
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ')' | '}' | ']'))
            .unwrap_or(after.len());
        rest = &after[end..];
    }
    out.push_str(rest);
    out
}

fn report_reqwest_error(context: &str, error: &reqwest::Error) -> String {
    let kinds = reqwest_error_kinds(error);
    let url = error
        .url()
        .map(sanitized_url)
        .map(|url| format!(", url: {url}"))
        .unwrap_or_default();

    // serde_json's error text can quote values from a malformed response. That
    // response may contain transcription content, so retain the useful decode
    // classification but never put its nested source in logs or UI errors.
    let causes = if error.is_decode() {
        Vec::new()
    } else {
        error_source_chain(error)
    };
    let cause_details = if !causes.is_empty() {
        format!(": caused by: {}", causes.join(" -> "))
    } else if error.url().is_none() {
        // Reqwest's short Display text is safe when it cannot append a raw URL.
        format!(": {error}")
    } else {
        // The sanitized URL is already included above. Avoid formatting the
        // original error because its Display implementation includes the raw URL.
        String::new()
    };

    let details = format!("{context} (kind: {kinds}{url}){cause_details}");
    error!("{details}");
    details
}

/// Send a chat completion request to an OpenAI-compatible API
/// Returns Ok(Some(content)) on success, Ok(None) if response has no content,
/// or Err on actual errors (HTTP, parsing, etc.)
/// Privacy-safe metadata attached to the `llm.chat` Langfuse generation span
/// during full-context dictation polishing.
#[derive(Debug, Clone, Copy)]
pub struct PolishTelemetry {
    pub app_category: crate::active_app::ActiveAppCategory,
    pub draft_chars: usize,
    pub segment_count: i64,
    pub context: crate::observability::ContextMetrics,
}

pub async fn send_chat_completion(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    prompt: String,
    disable_reasoning: bool,
) -> Result<Option<String>, String> {
    send_chat_completion_with_telemetry(provider, api_key, model, prompt, disable_reasoning, None)
        .await
}

pub async fn send_chat_completion_with_telemetry(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    prompt: String,
    disable_reasoning: bool,
    telemetry: Option<PolishTelemetry>,
) -> Result<Option<String>, String> {
    send_chat_completion_with_system_and_telemetry(
        provider,
        api_key,
        model,
        prompt,
        None,
        disable_reasoning,
        telemetry,
    )
    .await
}

/// Send a chat completion request with an optional separate `system` message
/// (no JSON schema). Keeping static instructions in `system` and dynamic text
/// in `user` enables server-side prefix prompt caching across turns.
#[allow(clippy::too_many_arguments)]
pub async fn send_chat_completion_with_system_and_telemetry(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    user_content: String,
    system_prompt: Option<String>,
    disable_reasoning: bool,
    telemetry: Option<PolishTelemetry>,
) -> Result<Option<String>, String> {
    send_chat_completion_with_system_image_and_telemetry(
        provider,
        api_key,
        model,
        user_content,
        system_prompt,
        disable_reasoning,
        None,
        telemetry,
    )
    .await
}

/// Send a split `system` + `user` chat completion request with an optional
/// base64-encoded JPEG screenshot attachment (cloud providers only).
#[allow(clippy::too_many_arguments)]
pub async fn send_chat_completion_with_system_image_and_telemetry(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    user_content: String,
    system_prompt: Option<String>,
    disable_reasoning: bool,
    screenshot_jpeg_b64: Option<&str>,
    telemetry: Option<PolishTelemetry>,
) -> Result<Option<String>, String> {
    send_chat_completion_with_system_image_and_span(
        provider,
        api_key,
        model,
        user_content,
        system_prompt,
        disable_reasoning,
        screenshot_jpeg_b64,
        telemetry,
    )
    .await
    .0
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn send_chat_completion_with_system_image_and_span(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    user_content: String,
    system_prompt: Option<String>,
    disable_reasoning: bool,
    screenshot_jpeg_b64: Option<&str>,
    telemetry: Option<PolishTelemetry>,
) -> (
    Result<Option<String>, String>,
    crate::observability::LlmChatSpan,
) {
    if provider.api_format == PostProcessApiFormat::Anthropic {
        return send_anthropic_message_with_span(
            provider,
            api_key,
            model,
            user_content,
            system_prompt,
            screenshot_jpeg_b64,
            telemetry,
        )
        .await;
    }

    send_chat_completion_with_schema_image_and_span(
        provider,
        api_key,
        model,
        user_content,
        system_prompt,
        None,
        disable_reasoning,
        screenshot_jpeg_b64,
        telemetry,
    )
    .await
}

/// Send a chat completion request with structured output support.
/// When json_schema is provided, uses structured outputs mode.
/// system_prompt is used as the system message when provided.
///
/// When disable_reasoning is set, the request carries the reasoning-disable
/// fields the endpoint is expected to understand. Not every OpenAI-compatible
/// endpoint accepts them (DeepSeek, Gemini's compat layer, and some OpenRouter
/// upstreams reject with 400), so a 400/422 answer to such a request triggers
/// one retry without the fields, and the rejection is remembered per
/// (base_url, model) so later requests skip the failing attempt entirely.
#[allow(dead_code)]
pub async fn send_chat_completion_with_schema(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    user_content: String,
    system_prompt: Option<String>,
    json_schema: Option<Value>,
    disable_reasoning: bool,
) -> Result<Option<String>, String> {
    send_chat_completion_with_schema_and_telemetry(
        provider,
        api_key,
        model,
        user_content,
        system_prompt,
        json_schema,
        disable_reasoning,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn send_chat_completion_with_schema_and_telemetry(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    user_content: String,
    system_prompt: Option<String>,
    json_schema: Option<Value>,
    disable_reasoning: bool,
    telemetry: Option<PolishTelemetry>,
) -> Result<Option<String>, String> {
    send_chat_completion_with_schema_image_and_telemetry(
        provider,
        api_key,
        model,
        user_content,
        system_prompt,
        json_schema,
        disable_reasoning,
        None,
        telemetry,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn send_chat_completion_with_schema_image_and_telemetry(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    user_content: String,
    system_prompt: Option<String>,
    json_schema: Option<Value>,
    disable_reasoning: bool,
    screenshot_jpeg_b64: Option<&str>,
    telemetry: Option<PolishTelemetry>,
) -> Result<Option<String>, String> {
    send_chat_completion_with_schema_image_and_span(
        provider,
        api_key,
        model,
        user_content,
        system_prompt,
        json_schema,
        disable_reasoning,
        screenshot_jpeg_b64,
        telemetry,
    )
    .await
    .0
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn send_chat_completion_with_schema_image_and_span(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    user_content: String,
    system_prompt: Option<String>,
    json_schema: Option<Value>,
    disable_reasoning: bool,
    screenshot_jpeg_b64: Option<&str>,
    telemetry: Option<PolishTelemetry>,
) -> (
    Result<Option<String>, String>,
    crate::observability::LlmChatSpan,
) {
    send_chat_completion_with_schema_image_timeout_and_span(
        provider,
        api_key,
        model,
        user_content,
        system_prompt,
        json_schema,
        disable_reasoning,
        screenshot_jpeg_b64,
        VISION_REQUEST_TIMEOUT,
        telemetry,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
async fn send_chat_completion_with_schema_image_timeout_and_telemetry(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    user_content: String,
    system_prompt: Option<String>,
    json_schema: Option<Value>,
    disable_reasoning: bool,
    screenshot_jpeg_b64: Option<&str>,
    vision_timeout: Duration,
    telemetry: Option<PolishTelemetry>,
) -> Result<Option<String>, String> {
    send_chat_completion_with_schema_image_timeout_and_span(
        provider,
        api_key,
        model,
        user_content,
        system_prompt,
        json_schema,
        disable_reasoning,
        screenshot_jpeg_b64,
        vision_timeout,
        telemetry,
    )
    .await
    .0
}

#[allow(clippy::too_many_arguments)]
async fn send_chat_completion_with_schema_image_timeout_and_span(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    user_content: String,
    system_prompt: Option<String>,
    json_schema: Option<Value>,
    disable_reasoning: bool,
    screenshot_jpeg_b64: Option<&str>,
    vision_timeout: Duration,
    telemetry: Option<PolishTelemetry>,
) -> (
    Result<Option<String>, String>,
    crate::observability::LlmChatSpan,
) {
    let base_url = provider.base_url.trim_end_matches('/');
    let url = format!("{}/chat/completions", base_url);
    let sanitized_endpoint = sanitized_url_for_log(&url);
    let mode = if json_schema.is_some() {
        "structured"
    } else if system_prompt
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
    {
        "chat"
    } else {
        "legacy"
    };
    let mut llm_span = crate::observability::LlmChatSpan::start(
        &provider.id,
        provider.api_format,
        model,
        mode,
        &sanitized_endpoint,
    );
    if let Some(t) = telemetry {
        llm_span.record_polish_metrics(t.app_category, t.draft_chars, 0, t.segment_count);
        llm_span.record_context_metrics(&t.context);
    }

    let result = execute_openai_chat_completion(
        provider,
        api_key,
        model,
        user_content,
        system_prompt,
        json_schema,
        disable_reasoning,
        screenshot_jpeg_b64,
        vision_timeout,
        telemetry,
        url,
        &sanitized_endpoint,
        &mut llm_span,
    )
    .await;
    (result, llm_span)
}

#[allow(clippy::too_many_arguments)]
async fn execute_openai_chat_completion(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    user_content: String,
    system_prompt: Option<String>,
    json_schema: Option<Value>,
    disable_reasoning: bool,
    screenshot_jpeg_b64: Option<&str>,
    vision_timeout: Duration,
    telemetry: Option<PolishTelemetry>,
    url: String,
    sanitized_endpoint: &str,
    llm_span: &mut crate::observability::LlmChatSpan,
) -> Result<Option<String>, String> {
    let base_url = provider.base_url.trim_end_matches('/');
    debug!("Sending chat completion request to: {}", sanitized_endpoint);

    let client = match create_client(provider, &api_key) {
        Ok(client) => client,
        Err(err) => {
            llm_span.record_error("Failed to build HTTP client");
            return Err(err);
        }
    };

    let key = endpoint_key(provider, model);
    let image_b64 = screenshot_jpeg_b64
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .filter(|_| !is_vision_rejected(&key));
    let mut has_image = image_b64.is_some();
    let mut plain_user_content = has_image.then(|| user_content.clone());

    // Build messages vector
    let mut messages = Vec::new();

    // Add system prompt if provided
    if let Some(system) = system_prompt.filter(|s| !s.trim().is_empty()) {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: ChatMessageContent::Text(system),
        });
    }

    // Add user message (multimodal parts when an L3 screenshot is attached)
    let user_msg_content = if let Some(b64) = image_b64 {
        ChatMessageContent::Parts(vec![
            OpenAiContentPart::Text { text: user_content },
            OpenAiContentPart::ImageUrl {
                image_url: OpenAiImageUrl {
                    url: format!("data:image/jpeg;base64,{b64}"),
                    detail: "low",
                },
            },
        ])
    } else {
        ChatMessageContent::Text(user_content)
    };
    messages.push(ChatMessage {
        role: "user".to_string(),
        content: user_msg_content,
    });

    // Build response_format if schema is provided
    let response_format = json_schema.map(|schema| ResponseFormat {
        format_type: "json_schema".to_string(),
        json_schema: JsonSchema {
            name: "transcription_output".to_string(),
            strict: true,
            schema,
        },
    });

    let reasoning = if disable_reasoning && !is_known_rejected(&key) {
        reasoning_disable_params(provider)
    } else {
        ReasoningParams::default()
    };

    let mut request_body = ChatCompletionRequest {
        model: model.to_string(),
        messages,
        stream: false,
        response_format,
        reasoning,
    };

    let mut retry_count = 0usize;
    let first_req = {
        let req = client.post(&url).json(&request_body);
        if has_image {
            req.timeout(vision_timeout)
        } else {
            req
        }
    };

    let mut response = match first_req.send().await {
        Ok(resp) => resp,
        Err(e) if has_image && e.is_timeout() => {
            info!(
                "Multimodal chat completion timed out after {:?}; retrying text-only",
                vision_timeout
            );
            has_image = false;
            retry_count += 1;
            llm_span.set_retry_count(retry_count as _);
            if let Some(last) = request_body.messages.last_mut() {
                if let Some(plain) = plain_user_content.take() {
                    last.content = ChatMessageContent::Text(plain);
                }
            }
            client
                .post(&url)
                .json(&request_body)
                .send()
                .await
                .map_err(|e| {
                    let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                    llm_span.record_error(&msg);
                    msg
                })?
        }
        Err(e) => {
            let msg = report_reqwest_error("HTTP request failed", &e);
            llm_span.record_error(&msg);
            return Err(msg);
        }
    };
    let mut status = response.status();
    debug!(
        "Chat completion response received with status {} over {:?} from {}",
        status,
        response.version(),
        sanitized_url(response.url())
    );

    // 1. If a request carrying reasoning-disable fields returned 400/422, try
    //    dropping reasoning fields FIRST (preserving any attached screenshot)
    //    so vision-capable endpoints that reject reasoning params succeed in a
    //    single retry with the screenshot intact.
    if !status.is_success()
        && matches!(status.as_u16(), 400 | 422)
        && !request_body.reasoning.is_empty()
    {
        let error_text = sanitize_error_body(&response.text().await.unwrap_or_else(|e| {
            report_reqwest_error("Failed to read reasoning rejection response", &e)
        }));
        info!(
            "Endpoint rejected request with reasoning disabled (status {}): {}. Retrying without reasoning fields",
            status, error_text
        );

        retry_count += 1;
        llm_span.set_retry_count(retry_count as _);
        request_body.reasoning = ReasoningParams::default();
        let retry_req = {
            let req = client.post(&url).json(&request_body);
            if has_image {
                req.timeout(vision_timeout)
            } else {
                req
            }
        };
        response = match retry_req.send().await {
            Ok(resp) => resp,
            Err(e) if has_image && e.is_timeout() => {
                info!(
                    "Multimodal retry timed out after {:?}; retrying text-only",
                    vision_timeout
                );
                has_image = false;
                retry_count += 1;
                llm_span.set_retry_count(retry_count as _);
                if let Some(last) = request_body.messages.last_mut() {
                    if let Some(plain) = plain_user_content.take() {
                        last.content = ChatMessageContent::Text(plain);
                    }
                }
                client
                    .post(&url)
                    .json(&request_body)
                    .send()
                    .await
                    .map_err(|e| {
                        let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                        llm_span.record_error(&msg);
                        msg
                    })?
            }
            Err(e) => {
                let msg = report_reqwest_error("HTTP retry failed", &e);
                llm_span.record_error(&msg);
                return Err(msg);
            }
        };
        status = response.status();
        debug!(
            "Chat completion retry response received with status {} over {:?} from {}",
            status,
            response.version(),
            sanitized_url(response.url())
        );

        if status.is_success() {
            info!(
                "Retry without reasoning fields succeeded; '{}' (model '{}') will skip them from now on",
                sanitized_url_for_log(base_url),
                model
            );
            remember_rejection(key.clone());
        }
    }

    // 2. If the request still has an L3 screenshot and returned 400/415/422,
    //    retry once text-only and remember vision rejection only when dropping
    //    the image makes it succeed.
    if !status.is_success() && has_image && matches!(status.as_u16(), 400 | 415 | 422) {
        let _ = response.bytes().await;
        info!(
            "Endpoint rejected multimodal request (status {}); retrying text-only",
            status
        );
        has_image = false;
        retry_count += 1;
        llm_span.set_retry_count(retry_count as _);
        if let Some(last) = request_body.messages.last_mut() {
            if let Some(plain) = plain_user_content.take() {
                last.content = ChatMessageContent::Text(plain);
            }
        }
        response = client
            .post(&url)
            .json(&request_body)
            .send()
            .await
            .map_err(|e| {
                let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                llm_span.record_error(&msg);
                msg
            })?;
        status = response.status();
        debug!(
            "Chat completion text-only retry response received with status {} over {:?} from {}",
            status,
            response.version(),
            sanitized_url(response.url())
        );

        if status.is_success() {
            info!(
                "Text-only retry succeeded; '{}' (model '{}') will skip screenshots from now on",
                sanitized_url_for_log(base_url),
                model
            );
            remember_vision_rejection(key);
        }
    }
    let _ = has_image;

    if !status.is_success() {
        let error_text = sanitize_error_body(
            &response
                .text()
                .await
                .unwrap_or_else(|e| report_reqwest_error("Failed to read API error response", &e)),
        );
        llm_span.record_error(&format!(
            "API request failed with status {} ({})",
            status, sanitized_endpoint
        ));
        return Err(format!(
            "API request failed with status {}: {}",
            status, error_text
        ));
    }

    let completion: ChatCompletionResponse = response.json().await.map_err(|e| {
        let msg = report_reqwest_error("Failed to parse API response", &e);
        llm_span.record_error(&msg);
        msg
    })?;

    if let Some(usage) = &completion.usage {
        llm_span.record_usage(&crate::observability::LlmUsage {
            input_tokens: usage.prompt_tokens,
            output_tokens: usage.completion_tokens,
            cache_read_input_tokens: usage
                .prompt_tokens_details
                .as_ref()
                .and_then(|d| d.cached_tokens),
        });
    }

    let Some(choice) = completion.choices.into_iter().next() else {
        return Ok(None);
    };

    if let Some(reason) = choice.finish_reason.as_deref() {
        llm_span.record_finish_reason(reason);
    }

    // A response cut off at the provider's output limit is incomplete; pasting
    // it would silently drop the end of the dictation (or, for structured
    // output, paste unparseable JSON).
    if choice.finish_reason.as_deref() == Some("length") {
        let msg = "Response was truncated at the provider's output token limit".to_string();
        llm_span.record_error(&msg);
        return Err(msg);
    }

    if let (Some(t), Some(raw)) = (telemetry, choice.message.content.as_deref()) {
        llm_span.record_polish_metrics(
            t.app_category,
            t.draft_chars,
            raw.chars().count(),
            t.segment_count,
        );
    }

    Ok(choice.message.content)
}

/// Send a single-prompt request to an Anthropic Messages API (`/messages`).
/// Used by every provider with the Anthropic format (the built-in Anthropic
/// provider and a custom provider set to it). None of them use structured
/// output, and thinking is off unless requested, so no reasoning fields are
/// needed.
async fn send_anthropic_message_with_span(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    user_content: String,
    system_prompt: Option<String>,
    screenshot_jpeg_b64: Option<&str>,
    telemetry: Option<PolishTelemetry>,
) -> (
    Result<Option<String>, String>,
    crate::observability::LlmChatSpan,
) {
    let base_url = provider.base_url.trim_end_matches('/');
    let url = format!("{}/messages", base_url);
    let sanitized_endpoint = sanitized_url_for_log(&url);
    let mut llm_span = crate::observability::LlmChatSpan::start(
        &provider.id,
        provider.api_format,
        model,
        "anthropic",
        &sanitized_endpoint,
    );
    if let Some(t) = telemetry {
        llm_span.record_polish_metrics(t.app_category, t.draft_chars, 0, t.segment_count);
        llm_span.record_context_metrics(&t.context);
    }

    let result = execute_anthropic_message(
        provider,
        api_key,
        model,
        user_content,
        system_prompt,
        screenshot_jpeg_b64,
        telemetry,
        url,
        &sanitized_endpoint,
        &mut llm_span,
    )
    .await;
    (result, llm_span)
}

#[allow(clippy::too_many_arguments)]
async fn execute_anthropic_message(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    user_content: String,
    system_prompt: Option<String>,
    screenshot_jpeg_b64: Option<&str>,
    telemetry: Option<PolishTelemetry>,
    url: String,
    sanitized_endpoint: &str,
    llm_span: &mut crate::observability::LlmChatSpan,
) -> Result<Option<String>, String> {
    let base_url = provider.base_url.trim_end_matches('/');
    debug!(
        "Sending Anthropic Messages request to: {}",
        sanitized_endpoint
    );

    let key = endpoint_key(provider, model);
    let image_b64 = screenshot_jpeg_b64
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .filter(|_| !is_vision_rejected(&key));
    let mut has_image = image_b64.is_some();
    let mut plain_user_content = has_image.then(|| user_content.clone());

    let msg_content = if let Some(b64) = image_b64 {
        AnthropicMessageContent::Blocks(vec![
            AnthropicInputBlock::Text { text: user_content },
            AnthropicInputBlock::Image {
                source: AnthropicImageSource {
                    source_type: "base64",
                    media_type: "image/jpeg",
                    data: b64.to_string(),
                },
            },
        ])
    } else {
        AnthropicMessageContent::Text(user_content)
    };

    let mut request_body = AnthropicMessagesRequest {
        model: model.to_string(),
        max_tokens: ANTHROPIC_MAX_TOKENS,
        system: system_prompt.filter(|s| !s.trim().is_empty()),
        messages: vec![AnthropicMessage {
            role: "user".to_string(),
            content: msg_content,
        }],
    };

    let client = match create_client(provider, &api_key) {
        Ok(client) => client,
        Err(err) => {
            llm_span.record_error("Failed to build HTTP client");
            return Err(err);
        }
    };

    let first_req = {
        let req = client.post(&url).json(&request_body);
        if has_image {
            req.timeout(VISION_REQUEST_TIMEOUT)
        } else {
            req
        }
    };

    let mut response = match first_req.send().await {
        Ok(resp) => resp,
        Err(e) if has_image && e.is_timeout() => {
            info!(
                "Multimodal Anthropic request timed out after {}s; retrying text-only",
                VISION_REQUEST_TIMEOUT.as_secs()
            );
            has_image = false;
            llm_span.set_retry_count(1);
            if let Some(first) = request_body.messages.first_mut() {
                if let Some(plain) = plain_user_content.take() {
                    first.content = AnthropicMessageContent::Text(plain);
                }
            }
            client
                .post(&url)
                .json(&request_body)
                .send()
                .await
                .map_err(|e| {
                    let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                    llm_span.record_error(&msg);
                    msg
                })?
        }
        Err(e) => {
            let msg = report_reqwest_error("HTTP request failed", &e);
            llm_span.record_error(&msg);
            return Err(msg);
        }
    };
    let mut status = response.status();
    debug!(
        "Anthropic Messages response received with status {} over {:?} from {}",
        status,
        response.version(),
        sanitized_url(response.url())
    );

    if !status.is_success() && has_image && matches!(status.as_u16(), 400 | 415 | 422) {
        let _ = response.bytes().await;
        info!(
            "Anthropic endpoint rejected multimodal request (status {}); retrying text-only",
            status
        );
        has_image = false;
        llm_span.set_retry_count(1);
        if let Some(first) = request_body.messages.first_mut() {
            if let Some(plain) = plain_user_content.take() {
                first.content = AnthropicMessageContent::Text(plain);
            }
        }
        response = client
            .post(&url)
            .json(&request_body)
            .send()
            .await
            .map_err(|e| {
                let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                llm_span.record_error(&msg);
                msg
            })?;
        status = response.status();
        debug!(
            "Anthropic Messages text-only retry response received with status {} over {:?} from {}",
            status,
            response.version(),
            sanitized_url(response.url())
        );

        if status.is_success() {
            info!(
                "Anthropic text-only retry succeeded; '{}' (model '{}') will skip screenshots from now on",
                sanitized_url_for_log(base_url),
                model
            );
            remember_vision_rejection(key);
        }
    }

    let _ = has_image;

    if !status.is_success() {
        let error_text = sanitize_error_body(
            &response
                .text()
                .await
                .unwrap_or_else(|e| report_reqwest_error("Failed to read API error response", &e)),
        );
        llm_span.record_error(&format!(
            "API request failed with status {} ({})",
            status, sanitized_endpoint
        ));
        return Err(format!(
            "API request failed with status {}: {}",
            status, error_text
        ));
    }

    let message: AnthropicMessagesResponse = response.json().await.map_err(|e| {
        let msg = report_reqwest_error("Failed to parse API response", &e);
        llm_span.record_error(&msg);
        msg
    })?;

    if let Some(usage) = &message.usage {
        llm_span.record_usage(&crate::observability::LlmUsage {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            cache_read_input_tokens: usage.cache_read_input_tokens,
        });
    }

    if let Some(reason) = message.stop_reason.as_deref() {
        llm_span.record_finish_reason(reason);
    }

    // A response cut off at the token budget is incomplete; pasting it would
    // silently drop the end of the dictation.
    if message.stop_reason.as_deref() == Some("max_tokens") {
        let msg = format!(
            "Response was truncated at the {} token limit",
            ANTHROPIC_MAX_TOKENS
        );
        llm_span.record_error(&msg);
        return Err(msg);
    }

    let text = message.into_text();
    if let (Some(t), Some(raw)) = (telemetry, text.as_deref()) {
        llm_span.record_polish_metrics(
            t.app_category,
            t.draft_chars,
            raw.chars().count(),
            t.segment_count,
        );
    }

    Ok(text)
}

/// Fetch available models from an OpenAI-compatible API
/// Returns a list of model IDs
pub async fn fetch_models(
    provider: &PostProcessProvider,
    api_key: String,
) -> Result<Vec<String>, String> {
    let base_url = provider.base_url.trim_end_matches('/');
    let url = format!("{}/models", base_url);

    debug!("Fetching models from: {}", sanitized_url_for_log(&url));

    let client = create_client(provider, &api_key)?;

    let response = client
        .get(&url)
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .map_err(|e| report_reqwest_error("Failed to fetch models", &e))?;

    let status = response.status();
    debug!(
        "Model list response received with status {} over {:?} from {}",
        status,
        response.version(),
        sanitized_url(response.url())
    );
    if !status.is_success() {
        let error_text = response
            .text()
            .await
            .unwrap_or_else(|e| report_reqwest_error("Failed to read model list error", &e));
        return Err(format!(
            "Model list request failed ({}): {}",
            status, error_text
        ));
    }

    let parsed: serde_json::Value = response
        .json()
        .await
        .map_err(|e| report_reqwest_error("Failed to parse model list response", &e))?;

    let mut models = Vec::new();

    // Handle OpenAI format: { data: [ { id: "..." }, ... ] }
    if let Some(data) = parsed.get("data").and_then(|d| d.as_array()) {
        for entry in data {
            if let Some(id) = entry.get("id").and_then(|i| i.as_str()) {
                models.push(id.to_string());
            } else if let Some(name) = entry.get("name").and_then(|n| n.as_str()) {
                models.push(name.to_string());
            }
        }
    }
    // Handle array format: [ "model1", "model2", ... ]
    else if let Some(array) = parsed.as_array() {
        for entry in array {
            if let Some(model) = entry.as_str() {
                models.push(model.to_string());
            }
        }
    }

    Ok(models)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[derive(Debug)]
    struct TestError {
        message: &'static str,
        source: Option<Box<TestError>>,
    }

    impl fmt::Display for TestError {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str(self.message)
        }
    }

    impl StdError for TestError {
        fn source(&self) -> Option<&(dyn StdError + 'static)> {
            self.source
                .as_deref()
                .map(|source| source as &(dyn StdError + 'static))
        }
    }

    fn provider(id: &str, base_url: &str) -> PostProcessProvider {
        PostProcessProvider {
            id: id.to_string(),
            label: id.to_string(),
            base_url: base_url.to_string(),
            allow_base_url_edit: true,
            models_endpoint: None,
            supports_structured_output: false,
            api_format: PostProcessApiFormat::OpenAi,
        }
    }

    fn anthropic_format_provider(base_url: &str) -> PostProcessProvider {
        PostProcessProvider {
            api_format: PostProcessApiFormat::Anthropic,
            ..provider("custom", base_url)
        }
    }

    fn request_json(reasoning: ReasoningParams) -> Value {
        let request = ChatCompletionRequest {
            model: "test-model".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: ChatMessageContent::Text("hi".to_string()),
            }],
            stream: false,
            response_format: None,
            reasoning,
        };
        serde_json::to_value(&request).unwrap()
    }

    async fn serve_one_response(status: &str, body: &str) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let response = format!(
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );

        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 2048];
            let _ = stream.read(&mut request).await.unwrap();
            stream.write_all(response.as_bytes()).await.unwrap();
        });

        format!("http://{address}")
    }

    #[test]
    fn error_source_chain_includes_all_nested_causes() {
        let error = TestError {
            message: "request failed",
            source: Some(Box::new(TestError {
                message: "TLS handshake failed",
                source: Some(Box::new(TestError {
                    message: "unknown certificate authority",
                    source: None,
                })),
            })),
        };

        assert_eq!(
            error_source_chain(&error),
            vec!["TLS handshake failed", "unknown certificate authority"]
        );
    }

    #[test]
    fn log_url_sanitization_removes_credentials_and_tokens() {
        let url = "https://user:password@example.com/v1/models?api_key=secret#private";
        assert_eq!(sanitized_url_for_log(url), "https://example.com/v1/models");
    }

    #[test]
    fn loopback_base_urls_bypass_the_proxy() {
        for url in [
            "http://localhost:8080/v1",
            "http://LOCALHOST:8080/v1",
            "http://llm.localhost/v1",
            "http://127.0.0.1:8080/v1",
            "http://127.1.2.3/v1",
            "http://[::1]:8080/v1",
        ] {
            assert!(is_loopback(url), "{url} should be loopback");
        }
        for url in [
            "https://api.openai.com/v1",
            "http://192.168.1.5:8080/v1",
            "http://localhost.example.com/v1",
            "not a URL",
        ] {
            assert!(!is_loopback(url), "{url} should not be loopback");
        }
    }

    #[test]
    fn invalid_log_urls_are_not_echoed() {
        assert_eq!(
            sanitized_url_for_log("not a URL containing secret"),
            "<invalid URL>"
        );
    }

    #[tokio::test]
    async fn decode_error_does_not_echo_response_values() {
        let base_url =
            serve_one_response("200 OK", r#"{"choices":"PRIVATE TRANSCRIPTION CONTENT"}"#).await;
        let error = reqwest::get(base_url)
            .await
            .unwrap()
            .json::<ChatCompletionResponse>()
            .await
            .unwrap_err();

        let details = report_reqwest_error("Failed to parse API response", &error);
        assert!(details.contains("kind: decode"));
        assert!(!details.contains("PRIVATE TRANSCRIPTION CONTENT"));
    }

    #[tokio::test]
    async fn raw_error_url_is_not_reintroduced_without_a_source() {
        let base_url = serve_one_response("400 Bad Request", "bad request").await;
        let error = reqwest::get(format!(
            "{base_url}/private?api_key=SECRET_QUERY_TOKEN#private"
        ))
        .await
        .unwrap()
        .error_for_status()
        .unwrap_err();

        let details = report_reqwest_error("Request failed", &error);
        assert!(details.contains(&format!("url: {base_url}/private")));
        assert!(!details.contains("SECRET_QUERY_TOKEN"));
        assert!(!details.contains("#private"));
    }

    #[test]
    fn requests_explicitly_disable_streaming() {
        let json = request_json(ReasoningParams::default());
        assert_eq!(json["stream"], false);
    }

    #[test]
    fn default_reasoning_params_serialize_to_no_fields() {
        let json = request_json(ReasoningParams::default());
        assert!(json.get("reasoning_effort").is_none());
        assert!(json.get("reasoning").is_none());
        assert!(json.get("thinking").is_none());
    }

    #[test]
    fn custom_provider_uses_top_level_reasoning_effort() {
        let params = reasoning_disable_params(&provider("custom", "http://localhost:11434/v1"));
        let json = request_json(params);
        assert_eq!(json["reasoning_effort"], "none");
        assert!(json.get("reasoning").is_none());
        assert!(json.get("thinking").is_none());
    }

    #[test]
    fn openrouter_uses_nested_reasoning_object() {
        let params =
            reasoning_disable_params(&provider("openrouter", "https://openrouter.ai/api/v1"));
        let json = request_json(params);
        assert!(json.get("reasoning_effort").is_none());
        assert_eq!(json["reasoning"]["effort"], "none");
        assert_eq!(json["reasoning"]["exclude"], true);
        assert!(json.get("thinking").is_none());
    }

    #[test]
    fn deepseek_base_url_uses_thinking_disabled() {
        let params = reasoning_disable_params(&provider("custom", "https://api.deepseek.com"));
        let json = request_json(params);
        assert!(json.get("reasoning_effort").is_none());
        assert!(json.get("reasoning").is_none());
        assert_eq!(json["thinking"]["type"], "disabled");
    }

    #[test]
    fn reasoning_params_is_empty_tracks_all_fields() {
        assert!(ReasoningParams::default().is_empty());
        assert!(!ReasoningParams {
            reasoning_effort: Some("none".to_string()),
            ..Default::default()
        }
        .is_empty());
        assert!(!ReasoningParams {
            thinking: Some(serde_json::json!({ "type": "disabled" })),
            ..Default::default()
        }
        .is_empty());
    }

    #[test]
    fn rejection_memo_is_keyed_by_base_url_and_model() {
        let deepseek = provider("custom", "https://api.deepseek.com/");
        let key = endpoint_key(&deepseek, "deepseek-chat");
        assert_eq!(key, "https://api.deepseek.com|deepseek-chat");
        assert!(!is_known_rejected(&key));
        remember_rejection(key.clone());
        assert!(is_known_rejected(&key));
        // A different model on the same endpoint is tracked separately
        assert!(!is_known_rejected(&endpoint_key(&deepseek, "other-model")));
    }

    #[test]
    fn anthropic_format_uses_api_key_headers() {
        let headers = build_headers(
            &anthropic_format_provider("https://example.com/anthropic/v1"),
            "key",
        )
        .unwrap();
        assert_eq!(headers["x-api-key"], "key");
        assert_eq!(headers["anthropic-version"], "2023-06-01");
        assert!(headers.get(AUTHORIZATION).is_none());

        let headers =
            build_headers(&provider("custom", "http://localhost:11434/v1"), "key").unwrap();
        assert_eq!(headers[AUTHORIZATION], "Bearer key");
        assert!(headers.get("x-api-key").is_none());
    }

    #[test]
    fn anthropic_request_carries_required_max_tokens() {
        let request = AnthropicMessagesRequest {
            model: "claude-haiku".to_string(),
            max_tokens: ANTHROPIC_MAX_TOKENS,
            system: None,
            messages: vec![AnthropicMessage {
                role: "user".to_string(),
                content: AnthropicMessageContent::Text("hi".to_string()),
            }],
        };
        let json = serde_json::to_value(&request).unwrap();
        assert_eq!(json["max_tokens"], ANTHROPIC_MAX_TOKENS);
        assert_eq!(json["messages"][0]["role"], "user");
        assert!(json.get("stream").is_none());
        assert!(json.get("reasoning_effort").is_none());
    }

    #[test]
    fn anthropic_response_keeps_only_text_blocks() {
        let response: AnthropicMessagesResponse = serde_json::from_str(
            r#"{"content":[{"type":"thinking","thinking":"hmm"},{"type":"text","text":"Hello"},{"type":"text","text":" world"}]}"#,
        )
        .unwrap();
        assert_eq!(response.into_text().as_deref(), Some("Hello world"));

        let empty: AnthropicMessagesResponse = serde_json::from_str(r#"{"content":[]}"#).unwrap();
        assert_eq!(empty.into_text(), None);
    }

    #[tokio::test]
    async fn anthropic_format_parses_messages_response() {
        let base_url = serve_one_response(
            "200 OK",
            r#"{"type":"message","role":"assistant","content":[{"type":"text","text":"Cleaned text"}]}"#,
        )
        .await;
        let result = send_chat_completion(
            &anthropic_format_provider(&base_url),
            "key".to_string(),
            "claude-haiku",
            "raw text".to_string(),
            true,
        )
        .await;
        assert_eq!(result, Ok(Some("Cleaned text".to_string())));
    }

    #[tokio::test]
    async fn chat_completion_rejects_truncated_response() {
        let base_url = serve_one_response(
            "200 OK",
            r#"{"choices":[{"message":{"content":"Cut off"},"finish_reason":"length"}]}"#,
        )
        .await;
        let result = send_chat_completion(
            &provider("custom", &base_url),
            "key".to_string(),
            "test-model",
            "raw text".to_string(),
            false,
        )
        .await;
        assert!(result.unwrap_err().contains("truncated"));
    }

    #[tokio::test]
    async fn anthropic_format_rejects_truncated_response() {
        let base_url = serve_one_response(
            "200 OK",
            r#"{"type":"message","stop_reason":"max_tokens","content":[{"type":"text","text":"Cut off"}]}"#,
        )
        .await;
        let result = send_chat_completion(
            &anthropic_format_provider(&base_url),
            "key".to_string(),
            "claude-haiku",
            "raw text".to_string(),
            true,
        )
        .await;
        assert!(result.unwrap_err().contains("truncated"));
    }

    #[test]
    fn reasoning_disable_params_uses_enable_thinking_for_dashscope_and_siliconflow() {
        let dashscope = provider(
            "dashscope",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        );
        let ds_params = reasoning_disable_params(&dashscope);
        assert_eq!(ds_params.enable_thinking, Some(false));
        assert!(ds_params.reasoning_effort.is_none());

        let siliconflow = provider("siliconflow", "https://api.siliconflow.cn/v1");
        let sf_params = reasoning_disable_params(&siliconflow);
        assert_eq!(sf_params.enable_thinking, Some(false));
        assert!(sf_params.reasoning_effort.is_none());

        let deepseek = provider("deepseek", "https://api.deepseek.com/v1");
        let dk_params = reasoning_disable_params(&deepseek);
        assert_eq!(
            dk_params.thinking,
            Some(serde_json::json!({ "type": "disabled" }))
        );
    }

    #[test]
    fn prewarm_origin_extracts_http_origins_and_rejects_invalid() {
        assert_eq!(
            prewarm_origin("https://tokens.ponyjob.top/v1").as_deref(),
            Some("https://tokens.ponyjob.top")
        );
        assert_eq!(
            prewarm_origin("http://127.0.0.1:11434/v1/chat/completions").as_deref(),
            Some("http://127.0.0.1:11434")
        );
        assert_eq!(prewarm_origin("ftp://example.com"), None);
        assert_eq!(prewarm_origin("not-a-url"), None);
    }

    #[test]
    fn anthropic_request_serializes_optional_system_field() {
        let with_sys = AnthropicMessagesRequest {
            model: "claude-3-5-haiku".to_string(),
            max_tokens: 1024,
            system: Some("Static rules".to_string()),
            messages: vec![AnthropicMessage {
                role: "user".to_string(),
                content: AnthropicMessageContent::Text("<transcript>hi</transcript>".to_string()),
            }],
        };
        let v = serde_json::to_value(&with_sys).unwrap();
        assert_eq!(v["system"], "Static rules");

        let without_sys = AnthropicMessagesRequest {
            model: "claude-3-5-haiku".to_string(),
            max_tokens: 1024,
            system: None,
            messages: vec![AnthropicMessage {
                role: "user".to_string(),
                content: AnthropicMessageContent::Text("hello".to_string()),
            }],
        };
        let v2 = serde_json::to_value(&without_sys).unwrap();
        assert!(v2.get("system").is_none());
    }

    async fn serve_sequence(
        responses: Vec<(&'static str, &'static str)>,
    ) -> (String, tokio::sync::mpsc::Receiver<String>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (tx, rx) = tokio::sync::mpsc::channel(responses.len().max(1));

        tokio::spawn(async move {
            for (status, body) in responses {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0_u8; 16384];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                let _ = tx
                    .send(String::from_utf8_lossy(&buf[..n]).into_owned())
                    .await;
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes()).await;
            }
        });

        (format!("http://{address}"), rx)
    }

    #[test]
    fn openai_multimodal_request_serializes_image_url_with_low_detail_and_redacts_debug() {
        let req = ChatCompletionRequest {
            model: "gpt-4o-mini".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: ChatMessageContent::Parts(vec![
                    OpenAiContentPart::Text {
                        text: "hello".to_string(),
                    },
                    OpenAiContentPart::ImageUrl {
                        image_url: OpenAiImageUrl {
                            url: "data:image/jpeg;base64,SECRET_IMG_B64".to_string(),
                            detail: "low",
                        },
                    },
                ]),
            }],
            stream: false,
            response_format: None,
            reasoning: ReasoningParams::default(),
        };
        let v = serde_json::to_value(&req).unwrap();
        assert_eq!(v["messages"][0]["content"][0]["type"], "text");
        assert_eq!(v["messages"][0]["content"][0]["text"], "hello");
        assert_eq!(v["messages"][0]["content"][1]["type"], "image_url");
        assert_eq!(
            v["messages"][0]["content"][1]["image_url"]["url"],
            "data:image/jpeg;base64,SECRET_IMG_B64"
        );
        assert_eq!(v["messages"][0]["content"][1]["image_url"]["detail"], "low");

        let dbg = format!("{req:?}");
        assert!(!dbg.contains("SECRET_IMG_B64"));
    }

    #[test]
    fn anthropic_multimodal_request_serializes_base64_image_block_and_redacts_debug() {
        let req = AnthropicMessagesRequest {
            model: "claude-3-5-haiku".to_string(),
            max_tokens: ANTHROPIC_MAX_TOKENS,
            system: Some("sys".to_string()),
            messages: vec![AnthropicMessage {
                role: "user".to_string(),
                content: AnthropicMessageContent::Blocks(vec![
                    AnthropicInputBlock::Text {
                        text: "hello".to_string(),
                    },
                    AnthropicInputBlock::Image {
                        source: AnthropicImageSource {
                            source_type: "base64",
                            media_type: "image/jpeg",
                            data: "SECRET_ANTH_B64".to_string(),
                        },
                    },
                ]),
            }],
        };
        let v = serde_json::to_value(&req).unwrap();
        assert_eq!(v["messages"][0]["content"][0]["type"], "text");
        assert_eq!(v["messages"][0]["content"][1]["type"], "image");
        assert_eq!(v["messages"][0]["content"][1]["source"]["type"], "base64");
        assert_eq!(
            v["messages"][0]["content"][1]["source"]["media_type"],
            "image/jpeg"
        );
        assert_eq!(
            v["messages"][0]["content"][1]["source"]["data"],
            "SECRET_ANTH_B64"
        );

        let dbg = format!("{req:?}");
        assert!(!dbg.contains("SECRET_ANTH_B64"));
    }

    #[test]
    fn vision_rejection_memo_is_independent_from_reasoning_memo() {
        let p = provider("custom", "https://vision-isolation.example/v1/");
        let key = endpoint_key(&p, "text-only-model");
        assert!(!is_vision_rejected(&key));
        assert!(!is_known_rejected(&key));

        remember_vision_rejection(key.clone());
        assert!(is_vision_rejected(&key));
        // Reasoning memo must remain completely unaffected.
        assert!(!is_known_rejected(&key));
    }

    #[tokio::test]
    async fn openai_vision_415_retries_text_only_and_remembers_vision_rejection() {
        let (base_url, mut rx) = serve_sequence(vec![
            (
                "415 Unsupported Media Type",
                r#"{"error":"images not supported"}"#,
            ),
            (
                "200 OK",
                r#"{"choices":[{"message":{"content":"Polished"},"finish_reason":"stop"}]}"#,
            ),
            (
                "200 OK",
                r#"{"choices":[{"message":{"content":"Second"},"finish_reason":"stop"}]}"#,
            ),
        ])
        .await;
        let prov = provider("custom", &base_url);
        let model = "text-only-openai-test";

        let res = send_chat_completion_with_system_image_and_telemetry(
            &prov,
            "key".to_string(),
            model,
            "raw text".to_string(),
            Some("sys".to_string()),
            false,
            Some("ZmFrZV9qcGVn"),
            None,
        )
        .await;
        assert_eq!(res, Ok(Some("Polished".to_string())));

        let req1 = rx.recv().await.unwrap();
        assert!(req1.contains("image_url"));
        assert!(req1.contains("ZmFrZV9qcGVn"));

        let req2 = rx.recv().await.unwrap();
        assert!(!req2.contains("image_url"));
        assert!(!req2.contains("ZmFrZV9qcGVn"));

        // Subsequent request skips image directly due to VISION_REJECTIONS memo.
        let res2 = send_chat_completion_with_system_image_and_telemetry(
            &prov,
            "key".to_string(),
            model,
            "raw text 2".to_string(),
            Some("sys".to_string()),
            false,
            Some("ZmFrZV9qcGVn"),
            None,
        )
        .await;
        assert_eq!(res2, Ok(Some("Second".to_string())));
        let req3 = rx.recv().await.unwrap();
        assert!(!req3.contains("image_url"));
    }

    #[tokio::test]
    async fn anthropic_vision_400_retries_text_only_and_remembers_vision_rejection() {
        let (base_url, mut rx) = serve_sequence(vec![
            ("400 Bad Request", r#"{"error":"vision unsupported"}"#),
            ("200 OK", r#"{"type":"message","role":"assistant","content":[{"type":"text","text":"Cleaned"}]}"#),
        ])
        .await;
        let prov = anthropic_format_provider(&base_url);
        let model = "text-only-claude-test";

        let res = send_chat_completion_with_system_image_and_telemetry(
            &prov,
            "key".to_string(),
            model,
            "raw text".to_string(),
            Some("sys".to_string()),
            false,
            Some("YW50aHJvcGljX2pwZWc="),
            None,
        )
        .await;
        assert_eq!(res, Ok(Some("Cleaned".to_string())));

        let req1 = rx.recv().await.unwrap();
        assert!(req1.contains("YW50aHJvcGljX2pwZWc="));
        assert!(req1.contains(r#""media_type":"image/jpeg""#));

        let req2 = rx.recv().await.unwrap();
        assert!(!req2.contains("YW50aHJvcGljX2pwZWc="));
        assert!(is_vision_rejected(&endpoint_key(&prov, model)));
    }

    #[test]
    fn sanitize_error_body_redacts_echoed_image_data_uris() {
        let raw = r#"{"error":"bad field data:image/jpeg;base64,/9j/4AAQSECRET=="}"#;
        let clean = sanitize_error_body(raw);
        assert!(!clean.contains("SECRET"));
        assert!(clean.contains("<redacted-image-data>"));
    }

    #[tokio::test]
    async fn reasoning_rejection_with_image_preserves_image_and_does_not_poison_vision_memo() {
        let (base_url, mut rx) = serve_sequence(vec![
            (
                "400 Bad Request",
                r#"{"error":"unknown field reasoning_effort"}"#,
            ),
            (
                "200 OK",
                r#"{"choices":[{"message":{"content":"PolishedWithImg"},"finish_reason":"stop"}]}"#,
            ),
        ])
        .await;
        let prov = provider("custom", &base_url);
        let model = "vision-no-reasoning-test";

        let res = send_chat_completion_with_system_image_and_telemetry(
            &prov,
            "key".to_string(),
            model,
            "raw text".to_string(),
            Some("sys".to_string()),
            true,
            Some("aW1hZ2VfZGF0YQ=="),
            None,
        )
        .await;
        assert_eq!(res, Ok(Some("PolishedWithImg".to_string())));

        let req1 = rx.recv().await.unwrap();
        assert!(req1.contains("reasoning_effort"));
        assert!(req1.contains("image_url"));

        let req2 = rx.recv().await.unwrap();
        assert!(!req2.contains("reasoning_effort"));
        // Screenshot must be preserved on the reasoning-stripped retry!
        assert!(req2.contains("image_url"));

        let key = endpoint_key(&prov, model);
        assert!(is_known_rejected(&key));
        assert!(!is_vision_rejected(&key));
    }

    #[tokio::test]
    async fn vision_timeout_retries_text_only_without_poisoning_vision_memo() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (tx, mut rx) = tokio::sync::mpsc::channel(2);

        tokio::spawn(async move {
            // Request 1: stall beyond the short test timeout
            if let Ok((mut s1, _)) = listener.accept().await {
                let mut buf = vec![0_u8; 8192];
                let n = s1.read(&mut buf).await.unwrap_or(0);
                let _ = tx
                    .send(String::from_utf8_lossy(&buf[..n]).into_owned())
                    .await;
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
            // Request 2: fast text-only retry succeeds
            if let Ok((mut s2, _)) = listener.accept().await {
                let mut buf = vec![0_u8; 8192];
                let n = s2.read(&mut buf).await.unwrap_or(0);
                let _ = tx
                    .send(String::from_utf8_lossy(&buf[..n]).into_owned())
                    .await;
                let body = r#"{"choices":[{"message":{"content":"TimeoutFallback"},"finish_reason":"stop"}]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = s2.write_all(resp.as_bytes()).await;
            }
        });

        let prov = provider("custom", &format!("http://{address}"));
        let model = "slow-vision-timeout-test";
        let res = send_chat_completion_with_schema_image_timeout_and_telemetry(
            &prov,
            "key".to_string(),
            model,
            "raw".to_string(),
            Some("sys".to_string()),
            None,
            false,
            Some("dGltZW91dF9pbWc="),
            Duration::from_millis(60),
            None,
        )
        .await;
        assert_eq!(res, Ok(Some("TimeoutFallback".to_string())));

        let req1 = rx.recv().await.unwrap();
        assert!(req1.contains("image_url"));
        let req2 = rx.recv().await.unwrap();
        assert!(!req2.contains("image_url"));
        // Transient timeout must NOT permanently blacklist vision!
        assert!(!is_vision_rejected(&endpoint_key(&prov, model)));
    }

    #[tokio::test]
    async fn text_only_retry_failure_does_not_poison_vision_memo() {
        let (base_url, _rx) = serve_sequence(vec![
            ("400 Bad Request", r#"{"error":"bad request 1"}"#),
            ("400 Bad Request", r#"{"error":"bad request 2"}"#),
        ])
        .await;
        let prov = provider("custom", &base_url);
        let model = "double-400-test";

        let res = send_chat_completion_with_system_image_and_telemetry(
            &prov,
            "key".to_string(),
            model,
            "raw".to_string(),
            None,
            false,
            Some("ZmFrZQ=="),
            None,
        )
        .await;
        assert!(res.is_err());
        assert!(!is_vision_rejected(&endpoint_key(&prov, model)));
    }
}
