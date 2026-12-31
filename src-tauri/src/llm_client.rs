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
#[derive(Debug, Clone, Copy)]
struct VisionRejectionState {
    consecutive_failures: u8,
    last_failure_at: Instant,
    blocked_until: Option<Instant>,
}

#[derive(Default)]
pub(crate) struct LlmEndpointCache {
    reasoning_rejections: Mutex<HashSet<String>>,
    vision_rejections: Mutex<HashMap<String, VisionRejectionState>>,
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
/// OpenAI `image_url.detail` level for L3 multimodal window screenshots.
/// `"auto"` allows vision encoders to keep small IDE/UI typography legible
/// instead of downsampling the entire window to a single 512x512 tile (`"low"`).
const OPENAI_VISION_DETAIL: &str = "auto";
const VISION_REJECTIONS_CAP: usize = 256;
/// Number of consecutive confirmed vision rejections (HTTP 400/415/422 where
/// dropping the image succeeds) required before temporarily skipping screenshots.
const VISION_REJECTION_THRESHOLD: u8 = 2;
/// Cooldown duration after hitting `VISION_REJECTION_THRESHOLD` so a transient
/// upstream issue never permanently disables screenshots for the whole session.
const VISION_REJECTION_COOLDOWN: Duration = Duration::from_secs(300);
/// Short backoff before a single in-place retry on transient gateway/network errors.
const TRANSIENT_RETRY_DELAY: Duration = Duration::from_millis(200);

fn is_transient_status(status: reqwest::StatusCode) -> bool {
    matches!(status.as_u16(), 500 | 502 | 503 | 504 | 520..=524)
}

fn is_transient_io_kind(kind: std::io::ErrorKind) -> bool {
    matches!(
        kind,
        std::io::ErrorKind::ConnectionReset
            | std::io::ErrorKind::ConnectionAborted
            | std::io::ErrorKind::BrokenPipe
            | std::io::ErrorKind::UnexpectedEof
            | std::io::ErrorKind::Interrupted
            | std::io::ErrorKind::NotConnected
    )
}

fn is_non_retryable_transport_message(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("certificate")
        || lower.contains("tls")
        || lower.contains("handshake")
        || lower.contains("invalid header")
        || lower.contains("invalid url")
        || lower.contains("dns error")
}

fn is_transient_transport_message(msg: &str) -> bool {
    if is_non_retryable_transport_message(msg) {
        return false;
    }
    let lower = msg.to_ascii_lowercase();
    lower.contains("os error 10053")
        || lower.contains("os error 10054")
        || lower.contains("connection closed before message completed")
        || lower.contains("connection was closed")
        || lower.contains("connection reset")
        || lower.contains("connection aborted")
        || lower.contains("broken pipe")
        || lower.contains("incomplete message")
}

/// Returns true for transient transport/connection errors that are safe to retry
/// once (including Windows `os error 10053` / `WSAECONNABORTED` and `ECONNRESET`
/// on stale keep-alive connections, which `reqwest` classifies as `is_request()`
/// rather than `is_connect()`).
fn is_transient_network_error(err: &reqwest::Error) -> bool {
    if err.is_timeout() {
        return false;
    }
    if err.is_connect() || err.is_body() {
        return true;
    }
    if !err.is_request() {
        return false;
    }
    // Walk the full chain first so a non-retryable inner cause (e.g., TLS
    // certificate error wrapped in a generic hyper error) is never misclassified.
    let mut matched_transient = false;
    let mut current: Option<&(dyn std::error::Error + 'static)> = std::error::Error::source(err);
    while let Some(source) = current {
        let rendered = source.to_string();
        if is_non_retryable_transport_message(&rendered) {
            return false;
        }
        if let Some(io_err) = source.downcast_ref::<std::io::Error>() {
            if is_transient_io_kind(io_err.kind()) {
                matched_transient = true;
            }
        }
        if is_transient_transport_message(&rendered) {
            matched_transient = true;
        }
        current = source.source();
    }
    matched_transient
}

/// Send a text-only JSON POST request, consuming at most one shared transient
/// transport retry per top-level completion call (e.g., recovering from a stale
/// pooled keep-alive connection aborted right after a gateway 400 response).
async fn send_text_only_with_transient_retry<T: Serialize + ?Sized>(
    client: &ProviderClient,
    url: &str,
    body: &T,
    retry_count: &mut usize,
    transient_retry_used: &mut bool,
    llm_span: &mut crate::observability::LlmChatSpan,
) -> Result<reqwest::Response, reqwest::Error> {
    match client.post(url).json(body).send().await {
        Ok(resp) => Ok(resp),
        Err(e) if !*transient_retry_used && is_transient_network_error(&e) => {
            *transient_retry_used = true;
            info!(
                "Text-only request hit transient network error ({}); retrying once in {:?}",
                report_reqwest_error("HTTP text-only request failed", &e),
                TRANSIENT_RETRY_DELAY
            );
            tokio::time::sleep(TRANSIENT_RETRY_DELAY).await;
            *retry_count += 1;
            llm_span.set_retry_count(*retry_count as _);
            client.post(url).json(body).send().await
        }
        Err(e) => Err(e),
    }
}

/// Endpoints (base_url|model) that rejected multimodal image input with HTTP
/// 400/415/422. Uses a consecutive-failure + TTL circuit breaker independent of
/// `reasoning_rejections()` so text-only models skip screenshot uploads during
/// cooldown while transient upstream glitches self-heal.
fn vision_rejections() -> &'static Mutex<HashMap<String, VisionRejectionState>> {
    &default_endpoint_cache().vision_rejections
}

fn is_vision_rejected_at(key: &str, now: Instant) -> bool {
    vision_rejections()
        .lock()
        .map(|map| {
            map.get(key)
                .and_then(|s| s.blocked_until)
                .is_some_and(|until| now < until)
        })
        .unwrap_or(false)
}

fn is_vision_rejected(key: &str) -> bool {
    is_vision_rejected_at(key, Instant::now())
}

/// Returns true when the given post-processing provider+model is currently in
/// multimodal vision-rejection cooldown (after consecutive 400/415/422 image
/// rejections), allowing desktop context collection to switch cleanly to OCR.
pub fn is_provider_vision_rejected(provider: &PostProcessProvider, model: &str) -> bool {
    if model.trim().is_empty() {
        return false;
    }
    is_vision_rejected(&endpoint_key(provider, model))
}

fn remember_vision_rejection_at(key: String, now: Instant) {
    if let Ok(mut map) = vision_rejections().lock() {
        if !map.contains_key(&key) && map.len() >= VISION_REJECTIONS_CAP {
            map.retain(|_, s| {
                s.blocked_until.is_some_and(|until| now < until)
                    || (s.blocked_until.is_none()
                        && now.saturating_duration_since(s.last_failure_at)
                            < VISION_REJECTION_COOLDOWN)
            });
            if map.len() >= VISION_REJECTIONS_CAP {
                return;
            }
        }
        let entry = map.entry(key).or_insert(VisionRejectionState {
            consecutive_failures: 0,
            last_failure_at: now,
            blocked_until: None,
        });
        let cooldown_expired = entry.blocked_until.is_some_and(|until| now >= until);
        let half_open_expired = entry.blocked_until.is_none()
            && now.saturating_duration_since(entry.last_failure_at) >= VISION_REJECTION_COOLDOWN;
        if cooldown_expired || half_open_expired {
            entry.consecutive_failures = 0;
            entry.blocked_until = None;
        }
        entry.last_failure_at = now;
        entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
        if entry.consecutive_failures >= VISION_REJECTION_THRESHOLD {
            entry.blocked_until = Some(now + VISION_REJECTION_COOLDOWN);
        }
    }
}

fn remember_vision_rejection(key: String) {
    remember_vision_rejection_at(key, Instant::now());
}

fn reset_vision_rejection(key: &str) {
    if let Ok(mut map) = vision_rejections().lock() {
        map.remove(key);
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
        .pool_idle_timeout(Duration::from_secs(120))
        .tcp_keepalive(Some(Duration::from_secs(30)))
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

const PREWARM_COOLDOWN: Duration = Duration::from_secs(20);
const PREWARM_RATE_LIMIT_BACKOFF: Duration = Duration::from_secs(120);
const PREWARM_TIMEOUT: Duration = Duration::from_millis(800);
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

/// Async TCP/TLS connection pre-warming for an arbitrary HTTP(S) `base_url`.
/// Sends a lightweight HEAD request with an 800ms timeout, debounced to at most
/// once every 20s per host/origin so PTT KeyDown and Hands-Free SpeechStart
/// eliminate cold-start handshake latency.
pub async fn prewarm_connection_url(base_url: &str) {
    let Some(origin) = prewarm_origin(base_url) else {
        return;
    };
    if !should_prewarm_origin(&origin, Instant::now()) {
        return;
    }
    let Ok(client) = shared_client(base_url) else {
        return;
    };
    let target = format!("{origin}/");
    if let Ok(resp) = client
        .head(&target)
        .header(
            USER_AGENT,
            HeaderValue::from_static("PonySpeak/1.0 (+https://github.com/lanhui100/pony-speak)"),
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
}

/// Fire-and-forget TCP/TLS connection pre-warming for the active LLM provider.
/// Called when recording starts so handshake latency is hidden behind speech
/// capture rather than added after transcription finishes.
pub fn prewarm_connection(provider: &PostProcessProvider) {
    if provider.id == "apple_intelligence" {
        return;
    }
    let base_url = provider.base_url.clone();
    if prewarm_origin(&base_url).is_none() {
        return;
    }
    tauri::async_runtime::spawn(async move {
        prewarm_connection_url(&base_url).await;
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

/// Maximum character length emitted by `sanitize_error_body` so multi-megabyte
/// gateway error payloads never flood local logs.
const MAX_SANITIZED_ERROR_BODY_CHARS: usize = 512;

/// Redact echoed image data URIs (case-insensitive), long raw base64 runs
/// (such as Anthropic `source.data`), API keys/Bearer tokens, and `<transcript>`
/// blocks from provider error bodies, bounding the final output length.
fn sanitize_error_body(raw: &str) -> String {
    // 1. Strip `<transcript>...</transcript>` blocks (case-insensitive).
    let mut stage1 = String::with_capacity(raw.len().min(MAX_SANITIZED_ERROR_BODY_CHARS));
    let lower = raw.to_ascii_lowercase();
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find("<transcript>") {
        let start = pos + rel;
        stage1.push_str(&raw[pos..start]);
        stage1.push_str("<redacted-transcript>");
        if let Some(close_rel) = lower[start..].find("</transcript>") {
            pos = start + close_rel + "</transcript>".len();
        } else {
            pos = raw.len();
            break;
        }
    }
    stage1.push_str(&raw[pos..]);

    // 2. Strip `data:image/...` URIs (case-insensitive, including JSON-escaped `data:image\/`).
    let mut stage2 = String::with_capacity(stage1.len().min(MAX_SANITIZED_ERROR_BODY_CHARS));
    let lower2 = stage1.to_ascii_lowercase();
    let mut pos2 = 0usize;
    while let Some(rel) = lower2[pos2..].find("data:image") {
        let start = pos2 + rel;
        let after_prefix = &lower2[start + "data:image".len()..];
        if !(after_prefix.starts_with('/') || after_prefix.starts_with("\\/")) {
            stage2.push_str(&stage1[pos2..start + "data:image".len()]);
            pos2 = start + "data:image".len();
            continue;
        }
        stage2.push_str(&stage1[pos2..start]);
        stage2.push_str("<redacted-image-data>");
        let after = &stage1[start + "data:image".len()..];
        let end = after
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ')' | '}' | ']'))
            .unwrap_or(after.len());
        pos2 = start + "data:image".len() + end;
    }
    stage2.push_str(&stage1[pos2..]);

    // 3. Redact Bearer tokens, `sk-...` keys, and long raw base64 blobs (>= 96 chars).
    let mut stage3 = String::with_capacity(stage2.len().min(MAX_SANITIZED_ERROR_BODY_CHARS));
    let bytes = stage2.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let rem = &stage2[i..];
        if rem.len() >= 7 && rem[..7].eq_ignore_ascii_case("bearer ") {
            stage3.push_str("Bearer <redacted-token>");
            i += 7;
            while i < bytes.len()
                && !bytes[i].is_ascii_whitespace()
                && !matches!(bytes[i], b'"' | b'\'' | b',' | b'}' | b']')
            {
                i += 1;
            }
            continue;
        }
        if rem.starts_with("sk-") {
            let mut j = i + 3;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'-' | b'_'))
            {
                j += 1;
            }
            if j - i >= 16 {
                stage3.push_str("<redacted-key>");
                i = j;
                continue;
            }
        }
        // Long contiguous base64 payload (e.g. echoed Anthropic `source.data`)
        if bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'+' | b'/') {
            let mut j = i;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'+' | b'/' | b'='))
            {
                j += 1;
            }
            if j - i >= 96 {
                stage3.push_str("<redacted-base64>");
                i = j;
                continue;
            }
        }
        let ch = rem.chars().next().unwrap();
        stage3.push(ch);
        i += ch.len_utf8();
    }

    // 4. Bound total character length.
    if stage3.chars().count() > MAX_SANITIZED_ERROR_BODY_CHARS {
        let mut bounded: String = stage3
            .chars()
            .take(MAX_SANITIZED_ERROR_BODY_CHARS)
            .collect();
        bounded.push_str("...(truncated)");
        bounded
    } else {
        stage3
    }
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

/// Known assistant-reply leak prefixes checked during the first 24 chars of an
/// SSE stream so we abort immediately instead of waiting for full completion.
const ASSISTANT_REPLY_LEAK_PREFIXES: &[&str] =
    &["好的，以下是", "以下是润色", "当然，", "Sure, here"];
const LEAK_GUARD_PREFIX_CHARS: usize = 24;

/// Result of [`chat_completion_stream`], distinguishing a clean completion from
/// an early abort triggered by the assistant-reply leak guardrail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamCompletionOutcome {
    Completed(String),
    AbortedLeak { prefix: String },
}

/// Inspect the leading window (up to [`LEAK_GUARD_PREFIX_CHARS`] chars after
/// trimming leading whitespace) for known assistant-reply leak prefixes.
pub(crate) fn detect_assistant_reply_leak_prefix(accumulated: &str) -> Option<&'static str> {
    let trimmed = accumulated.trim_start();
    let prefix: String = trimmed.chars().take(LEAK_GUARD_PREFIX_CHARS).collect();
    ASSISTANT_REPLY_LEAK_PREFIXES
        .iter()
        .copied()
        .find(|p| prefix.starts_with(p))
}

/// Extract `choices[0].delta.content` from a single OpenAI-compatible SSE `data:` line.
fn extract_sse_delta_content(line: &str) -> Option<String> {
    let payload = line.trim().strip_prefix("data:")?.trim();
    if payload.is_empty() || payload == "[DONE]" {
        return None;
    }
    let value: Value = serde_json::from_str(payload).ok()?;
    value
        .get("choices")?
        .get(0)?
        .get("delta")?
        .get("content")?
        .as_str()
        .map(str::to_string)
}

/// Stream an OpenAI-compatible `/chat/completions` response over SSE with an
/// early-abort guardrail: if the first 24 chars of accumulated content match a
/// known assistant-reply leak prefix (`"好的，以下是"`, `"以下是润色"`, `"当然，"`,
/// `"Sure, here"`), the stream is dropped immediately and
/// [`StreamCompletionOutcome::AbortedLeak`] is returned so callers can fall back
/// cleanly without waiting for full completion.
///
/// Leaves all existing non-streaming `send_chat_completion*` APIs untouched.
#[allow(clippy::too_many_arguments)]
pub async fn chat_completion_stream(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    user_content: String,
    system_prompt: Option<String>,
    disable_reasoning: bool,
) -> Result<StreamCompletionOutcome, String> {
    use futures_util::StreamExt;

    if provider.api_format == PostProcessApiFormat::Anthropic {
        return Err("chat_completion_stream only supports OpenAI-compatible endpoints".to_string());
    }

    let base_url = provider.base_url.trim_end_matches('/');
    let url = format!("{base_url}/chat/completions");
    let client = create_client(provider, &api_key)?;
    let key = endpoint_key(provider, model);

    let mut messages = Vec::with_capacity(2);
    if let Some(sys) = system_prompt.filter(|s| !s.trim().is_empty()) {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: ChatMessageContent::Text(sys),
        });
    }
    messages.push(ChatMessage {
        role: "user".to_string(),
        content: ChatMessageContent::Text(user_content),
    });

    let reasoning = if disable_reasoning && !is_known_rejected(&key) {
        reasoning_disable_params(provider)
    } else {
        ReasoningParams::default()
    };

    let request_body = ChatCompletionRequest {
        model: model.to_string(),
        messages,
        stream: true,
        response_format: None,
        reasoning,
    };

    let response = client
        .post(&url)
        .json(&request_body)
        .send()
        .await
        .map_err(|e| report_reqwest_error("Streaming chat completion request failed", &e))?;

    let status = response.status();
    if !status.is_success() {
        let err_text = response
            .text()
            .await
            .unwrap_or_else(|e| report_reqwest_error("Failed to read stream error body", &e));
        return Err(format!(
            "Streaming API request failed with status {}: {}",
            status,
            sanitize_error_body(&err_text)
        ));
    }

    let mut stream = response.bytes_stream();
    let mut line_buf = String::new();
    let mut accumulated = String::new();
    let mut leak_checked = false;

    while let Some(chunk_res) = stream.next().await {
        let bytes =
            chunk_res.map_err(|e| report_reqwest_error("Failed reading SSE stream chunk", &e))?;
        line_buf.push_str(&String::from_utf8_lossy(&bytes));

        while let Some(newline_idx) = line_buf.find('\n') {
            let line = line_buf[..newline_idx].to_string();
            line_buf.drain(..=newline_idx);

            let trimmed = line.trim();
            if trimmed == "data: [DONE]" {
                return Ok(StreamCompletionOutcome::Completed(accumulated));
            }
            if let Some(delta) = extract_sse_delta_content(trimmed) {
                accumulated.push_str(&delta);
                if !leak_checked {
                    if let Some(leak) = detect_assistant_reply_leak_prefix(&accumulated) {
                        info!(
                            "Aborting SSE stream early due to assistant-reply leak prefix: {:?}",
                            leak
                        );
                        drop(stream);
                        return Ok(StreamCompletionOutcome::AbortedLeak {
                            prefix: leak.to_string(),
                        });
                    }
                    if accumulated.trim_start().chars().count() >= LEAK_GUARD_PREFIX_CHARS {
                        leak_checked = true;
                    }
                }
            }
        }
    }

    if let Some(delta) = extract_sse_delta_content(&line_buf) {
        accumulated.push_str(&delta);
        if !leak_checked {
            if let Some(leak) = detect_assistant_reply_leak_prefix(&accumulated) {
                return Ok(StreamCompletionOutcome::AbortedLeak {
                    prefix: leak.to_string(),
                });
            }
        }
    }

    Ok(StreamCompletionOutcome::Completed(accumulated))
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

    let key = endpoint_key(provider, model);
    let raw_image_b64 = screenshot_jpeg_b64.map(str::trim).filter(|s| !s.is_empty());
    let vision_cooldown_active = raw_image_b64.is_some() && is_vision_rejected(&key);
    let image_b64 = raw_image_b64.filter(|_| !vision_cooldown_active);
    let mut has_image = image_b64.is_some();
    let mut vision_fallback: &'static str = if vision_cooldown_active {
        "cooldown_skipped"
    } else {
        "none"
    };

    let client = match create_client(provider, &api_key) {
        Ok(client) => client,
        Err(err) => {
            llm_span.record_vision_delivery(false, vision_fallback);
            llm_span.record_error("Failed to build HTTP client");
            return Err(err);
        }
    };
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
                    detail: OPENAI_VISION_DETAIL,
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

    let initial_reasoning = if disable_reasoning && !is_known_rejected(&key) {
        reasoning_disable_params(provider)
    } else {
        ReasoningParams::default()
    };

    let mut request_body = ChatCompletionRequest {
        model: model.to_string(),
        messages,
        stream: false,
        response_format,
        reasoning: initial_reasoning.clone(),
    };

    let mut retry_count = 0usize;
    let mut transient_retry_used = false;
    let first_req = {
        let req = client.post(&url).json(&request_body);
        if has_image {
            req.timeout(vision_timeout)
        } else {
            req
        }
    };

    let mut response = match first_req.send().await {
        Ok(resp) => {
            if is_transient_status(resp.status()) {
                let transient_status = resp.status();
                let err_preview = sanitize_error_body(&resp.text().await.unwrap_or_else(|e| {
                    report_reqwest_error("Failed to read transient error", &e)
                }));
                transient_retry_used = true;
                if has_image {
                    info!(
                        "Multimodal transient gateway error (status {}): {}. Falling back immediately to text-only",
                        transient_status, err_preview
                    );
                    has_image = false;
                    vision_fallback = "transient_status";
                    retry_count += 1;
                    llm_span.set_retry_count(retry_count as _);
                    if let Some(last) = request_body.messages.last_mut() {
                        if let Some(plain) = plain_user_content.take() {
                            last.content = ChatMessageContent::Text(plain);
                        }
                    }
                    send_text_only_with_transient_retry(
                        &client,
                        &url,
                        &request_body,
                        &mut retry_count,
                        &mut transient_retry_used,
                        llm_span,
                    )
                    .await
                    .map_err(|e| {
                        llm_span.record_vision_delivery(false, vision_fallback);
                        let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                        llm_span.record_error(&msg);
                        msg
                    })?
                } else {
                    info!(
                        "Transient gateway error (status {}): {}. Retrying once in {:?}",
                        transient_status, err_preview, TRANSIENT_RETRY_DELAY
                    );
                    tokio::time::sleep(TRANSIENT_RETRY_DELAY).await;
                    retry_count += 1;
                    llm_span.set_retry_count(retry_count as _);
                    let retry_req = client.post(&url).json(&request_body);
                    match retry_req.send().await {
                        Ok(r) => r,
                        Err(e)
                            if has_image && (e.is_timeout() || is_transient_network_error(&e)) =>
                        {
                            let timed_out = e.is_timeout();
                            info!(
                                "Multimodal transient retry {} ({}); retrying text-only",
                                if timed_out {
                                    "timed out"
                                } else {
                                    "hit connection error"
                                },
                                report_reqwest_error("HTTP transient retry failed", &e)
                            );
                            if !timed_out {
                                tokio::time::sleep(TRANSIENT_RETRY_DELAY).await;
                            }
                            has_image = false;
                            vision_fallback = if timed_out {
                                "timeout"
                            } else {
                                "transport_error"
                            };
                            retry_count += 1;
                            llm_span.set_retry_count(retry_count as _);
                            if let Some(last) = request_body.messages.last_mut() {
                                if let Some(plain) = plain_user_content.take() {
                                    last.content = ChatMessageContent::Text(plain);
                                }
                            }
                            send_text_only_with_transient_retry(
                                &client,
                                &url,
                                &request_body,
                                &mut retry_count,
                                &mut transient_retry_used,
                                llm_span,
                            )
                            .await
                            .map_err(|e| {
                                llm_span.record_vision_delivery(false, vision_fallback);
                                let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                                llm_span.record_error(&msg);
                                msg
                            })?
                        }
                        Err(e) => {
                            llm_span.record_vision_delivery(false, vision_fallback);
                            let msg = report_reqwest_error("HTTP transient retry failed", &e);
                            llm_span.record_error(&msg);
                            return Err(msg);
                        }
                    }
                }
            } else {
                resp
            }
        }
        Err(e) if has_image && e.is_timeout() => {
            info!(
                "Multimodal chat completion timed out after {:?}; retrying text-only",
                vision_timeout
            );
            has_image = false;
            vision_fallback = "timeout";
            retry_count += 1;
            llm_span.set_retry_count(retry_count as _);
            if let Some(last) = request_body.messages.last_mut() {
                if let Some(plain) = plain_user_content.take() {
                    last.content = ChatMessageContent::Text(plain);
                }
            }
            send_text_only_with_transient_retry(
                &client,
                &url,
                &request_body,
                &mut retry_count,
                &mut transient_retry_used,
                llm_span,
            )
            .await
            .map_err(|e| {
                llm_span.record_vision_delivery(false, vision_fallback);
                let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                llm_span.record_error(&msg);
                msg
            })?
        }
        Err(e) if is_transient_network_error(&e) => {
            transient_retry_used = true;
            if has_image {
                info!(
                    "Multimodal transient network error ({}); falling back immediately to text-only",
                    report_reqwest_error("HTTP request failed", &e)
                );
                has_image = false;
                vision_fallback = "transport_error";
                retry_count += 1;
                llm_span.set_retry_count(retry_count as _);
                if let Some(last) = request_body.messages.last_mut() {
                    if let Some(plain) = plain_user_content.take() {
                        last.content = ChatMessageContent::Text(plain);
                    }
                }
                send_text_only_with_transient_retry(
                    &client,
                    &url,
                    &request_body,
                    &mut retry_count,
                    &mut transient_retry_used,
                    llm_span,
                )
                .await
                .map_err(|e| {
                    llm_span.record_vision_delivery(false, vision_fallback);
                    let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                    llm_span.record_error(&msg);
                    msg
                })?
            } else {
                info!(
                    "Transient network error ({}); retrying once in {:?}",
                    report_reqwest_error("HTTP request failed", &e),
                    TRANSIENT_RETRY_DELAY
                );
                tokio::time::sleep(TRANSIENT_RETRY_DELAY).await;
                retry_count += 1;
                llm_span.set_retry_count(retry_count as _);
                let retry_req = client.post(&url).json(&request_body);
                match retry_req.send().await {
                    Ok(r) => r,
                    Err(e) if has_image && (e.is_timeout() || is_transient_network_error(&e)) => {
                        let timed_out = e.is_timeout();
                        info!(
                            "Multimodal network retry {} ({}); retrying text-only",
                            if timed_out {
                                "timed out"
                            } else {
                                "hit connection error"
                            },
                            report_reqwest_error("HTTP transient retry failed", &e)
                        );
                        if !timed_out {
                            tokio::time::sleep(TRANSIENT_RETRY_DELAY).await;
                        }
                        has_image = false;
                        vision_fallback = if timed_out {
                            "timeout"
                        } else {
                            "transport_error"
                        };
                        retry_count += 1;
                        llm_span.set_retry_count(retry_count as _);
                        if let Some(last) = request_body.messages.last_mut() {
                            if let Some(plain) = plain_user_content.take() {
                                last.content = ChatMessageContent::Text(plain);
                            }
                        }
                        send_text_only_with_transient_retry(
                            &client,
                            &url,
                            &request_body,
                            &mut retry_count,
                            &mut transient_retry_used,
                            llm_span,
                        )
                        .await
                        .map_err(|e| {
                            llm_span.record_vision_delivery(false, vision_fallback);
                            let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                            llm_span.record_error(&msg);
                            msg
                        })?
                    }
                    Err(e) => {
                        llm_span.record_vision_delivery(false, vision_fallback);
                        let msg = report_reqwest_error("HTTP transient retry failed", &e);
                        llm_span.record_error(&msg);
                        return Err(msg);
                    }
                }
            }
        }
        Err(e) => {
            llm_span.record_vision_delivery(false, vision_fallback);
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
    let mut reasoning_stripped_in_step1 = false;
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

        reasoning_stripped_in_step1 = true;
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
        let mut step1_fell_back_to_text = false;
        response = match retry_req.send().await {
            Ok(resp) => resp,
            Err(e) if has_image && (e.is_timeout() || is_transient_network_error(&e)) => {
                let timed_out = e.is_timeout();
                info!(
                    "Multimodal reasoning-strip retry {} ({}); falling back to text-only with reasoning params restored",
                    if timed_out { "timed out" } else { "hit connection error" },
                    report_reqwest_error("HTTP retry failed", &e)
                );
                if !timed_out {
                    tokio::time::sleep(TRANSIENT_RETRY_DELAY).await;
                }
                has_image = false;
                step1_fell_back_to_text = true;
                vision_fallback = if timed_out {
                    "timeout"
                } else {
                    "transport_error"
                };
                request_body.reasoning = initial_reasoning.clone();
                retry_count += 1;
                llm_span.set_retry_count(retry_count as _);
                if let Some(last) = request_body.messages.last_mut() {
                    if let Some(plain) = plain_user_content.take() {
                        last.content = ChatMessageContent::Text(plain);
                    }
                }
                send_text_only_with_transient_retry(
                    &client,
                    &url,
                    &request_body,
                    &mut retry_count,
                    &mut transient_retry_used,
                    llm_span,
                )
                .await
                .map_err(|e| {
                    llm_span.record_vision_delivery(false, vision_fallback);
                    let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                    llm_span.record_error(&msg);
                    msg
                })?
            }
            Err(e) if !has_image && !transient_retry_used && is_transient_network_error(&e) => {
                transient_retry_used = true;
                info!(
                    "Reasoning-strip retry hit transient network error ({}); retrying once in {:?}",
                    report_reqwest_error("HTTP retry failed", &e),
                    TRANSIENT_RETRY_DELAY
                );
                tokio::time::sleep(TRANSIENT_RETRY_DELAY).await;
                retry_count += 1;
                llm_span.set_retry_count(retry_count as _);
                client
                    .post(&url)
                    .json(&request_body)
                    .send()
                    .await
                    .map_err(|e| {
                        llm_span.record_vision_delivery(false, vision_fallback);
                        let msg = report_reqwest_error("HTTP retry failed", &e);
                        llm_span.record_error(&msg);
                        msg
                    })?
            }
            Err(e) => {
                llm_span.record_vision_delivery(false, vision_fallback);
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

        // If Step 1 fell back to text-only with `initial_reasoning` restored and
        // the endpoint rejects reasoning fields too, retry once without them.
        if step1_fell_back_to_text
            && !status.is_success()
            && matches!(status.as_u16(), 400 | 422)
            && !request_body.reasoning.is_empty()
        {
            let err2 = sanitize_error_body(&response.text().await.unwrap_or_else(|e| {
                report_reqwest_error("Failed to read text-only reasoning rejection", &e)
            }));
            info!(
                "Step-1 text-only fallback with reasoning disabled rejected (status {}): {}. Retrying without reasoning fields",
                status, err2
            );
            request_body.reasoning = ReasoningParams::default();
            retry_count += 1;
            llm_span.set_retry_count(retry_count as _);
            response = send_text_only_with_transient_retry(
                &client,
                &url,
                &request_body,
                &mut retry_count,
                &mut transient_retry_used,
                llm_span,
            )
            .await
            .map_err(|e| {
                llm_span.record_vision_delivery(false, vision_fallback);
                let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                llm_span.record_error(&msg);
                msg
            })?;
            status = response.status();
        }

        if status.is_success() && request_body.reasoning.is_empty() {
            info!(
                "Retry without reasoning fields succeeded; '{}' (model '{}') will skip them from now on",
                sanitized_url_for_log(base_url),
                model
            );
            remember_rejection(key.clone());
        }
    }

    // 2. If the request still has an L3 screenshot and returned 400/415/422,
    //    retry text-only while restoring `initial_reasoning` (since step 1 did
    //    not succeed, reasoning params were not proven unsupported). Only when
    //    dropping the image makes it succeed do we count a vision rejection.
    if !status.is_success() && has_image && matches!(status.as_u16(), 400 | 415 | 422) {
        let error_text = sanitize_error_body(&response.text().await.unwrap_or_else(|e| {
            report_reqwest_error("Failed to read multimodal rejection response", &e)
        }));
        info!(
            "Endpoint rejected multimodal request (status {}): {}. Retrying text-only",
            status, error_text
        );
        has_image = false;
        vision_fallback = "rejected";
        llm_span.record_vision_rejection_detail(status.as_u16(), &error_text);
        request_body.reasoning = initial_reasoning.clone();
        retry_count += 1;
        llm_span.set_retry_count(retry_count as _);
        if let Some(last) = request_body.messages.last_mut() {
            if let Some(plain) = plain_user_content.take() {
                last.content = ChatMessageContent::Text(plain);
            }
        }
        response = send_text_only_with_transient_retry(
            &client,
            &url,
            &request_body,
            &mut retry_count,
            &mut transient_retry_used,
            llm_span,
        )
        .await
        .map_err(|e| {
            llm_span.record_vision_delivery(false, vision_fallback);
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

        // Edge case: endpoint rejects BOTH image AND reasoning fields.
        if !status.is_success()
            && reasoning_stripped_in_step1
            && matches!(status.as_u16(), 400 | 422)
            && !request_body.reasoning.is_empty()
        {
            let err2 = sanitize_error_body(&response.text().await.unwrap_or_else(|e| {
                report_reqwest_error("Failed to read text-only reasoning rejection", &e)
            }));
            info!(
                "Text-only retry with reasoning disabled also rejected (status {}): {}. Retrying without reasoning fields",
                status, err2
            );
            request_body.reasoning = ReasoningParams::default();
            retry_count += 1;
            llm_span.set_retry_count(retry_count as _);
            response = send_text_only_with_transient_retry(
                &client,
                &url,
                &request_body,
                &mut retry_count,
                &mut transient_retry_used,
                llm_span,
            )
            .await
            .map_err(|e| {
                llm_span.record_vision_delivery(false, vision_fallback);
                let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                llm_span.record_error(&msg);
                msg
            })?;
            status = response.status();
            if status.is_success() {
                remember_rejection(key.clone());
            }
        }

        if status.is_success() {
            info!(
                "Text-only retry succeeded for '{}' (model '{}'); recording vision rejection",
                sanitized_url_for_log(base_url),
                model
            );
            remember_vision_rejection(key);
        }
    } else if status.is_success() && has_image {
        reset_vision_rejection(&key);
    }
    llm_span.record_vision_delivery(has_image, vision_fallback);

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
    let raw_image_b64 = screenshot_jpeg_b64.map(str::trim).filter(|s| !s.is_empty());
    let vision_cooldown_active = raw_image_b64.is_some() && is_vision_rejected(&key);
    let image_b64 = raw_image_b64.filter(|_| !vision_cooldown_active);
    let mut has_image = image_b64.is_some();
    let mut vision_fallback: &'static str = if vision_cooldown_active {
        "cooldown_skipped"
    } else {
        "none"
    };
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
            llm_span.record_vision_delivery(false, vision_fallback);
            llm_span.record_error("Failed to build HTTP client");
            return Err(err);
        }
    };

    let mut retry_count = 0usize;
    let mut transient_retry_used = false;
    let first_req = {
        let req = client.post(&url).json(&request_body);
        if has_image {
            req.timeout(VISION_REQUEST_TIMEOUT)
        } else {
            req
        }
    };

    let mut response = match first_req.send().await {
        Ok(resp) => {
            if is_transient_status(resp.status()) {
                let transient_status = resp.status();
                let err_preview = sanitize_error_body(&resp.text().await.unwrap_or_else(|e| {
                    report_reqwest_error("Failed to read transient error", &e)
                }));
                transient_retry_used = true;
                if has_image {
                    info!(
                        "Multimodal Anthropic transient gateway error (status {}): {}. Falling back immediately to text-only",
                        transient_status, err_preview
                    );
                    has_image = false;
                    vision_fallback = "transient_status";
                    retry_count += 1;
                    llm_span.set_retry_count(retry_count as _);
                    if let Some(first) = request_body.messages.first_mut() {
                        if let Some(plain) = plain_user_content.take() {
                            first.content = AnthropicMessageContent::Text(plain);
                        }
                    }
                    send_text_only_with_transient_retry(
                        &client,
                        &url,
                        &request_body,
                        &mut retry_count,
                        &mut transient_retry_used,
                        llm_span,
                    )
                    .await
                    .map_err(|e| {
                        llm_span.record_vision_delivery(false, vision_fallback);
                        let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                        llm_span.record_error(&msg);
                        msg
                    })?
                } else {
                    info!(
                        "Anthropic transient gateway error (status {}): {}. Retrying once in {:?}",
                        transient_status, err_preview, TRANSIENT_RETRY_DELAY
                    );
                    tokio::time::sleep(TRANSIENT_RETRY_DELAY).await;
                    retry_count += 1;
                    llm_span.set_retry_count(retry_count as _);
                    let retry_req = client.post(&url).json(&request_body);
                    match retry_req.send().await {
                        Ok(r) => r,
                        Err(e)
                            if has_image && (e.is_timeout() || is_transient_network_error(&e)) =>
                        {
                            let timed_out = e.is_timeout();
                            info!(
                                "Multimodal Anthropic retry {} ({}); retrying text-only",
                                if timed_out {
                                    "timed out"
                                } else {
                                    "hit connection error"
                                },
                                report_reqwest_error("HTTP transient retry failed", &e)
                            );
                            if !timed_out {
                                tokio::time::sleep(TRANSIENT_RETRY_DELAY).await;
                            }
                            has_image = false;
                            vision_fallback = if timed_out {
                                "timeout"
                            } else {
                                "transport_error"
                            };
                            retry_count += 1;
                            llm_span.set_retry_count(retry_count as _);
                            if let Some(first) = request_body.messages.first_mut() {
                                if let Some(plain) = plain_user_content.take() {
                                    first.content = AnthropicMessageContent::Text(plain);
                                }
                            }
                            send_text_only_with_transient_retry(
                                &client,
                                &url,
                                &request_body,
                                &mut retry_count,
                                &mut transient_retry_used,
                                llm_span,
                            )
                            .await
                            .map_err(|e| {
                                llm_span.record_vision_delivery(false, vision_fallback);
                                let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                                llm_span.record_error(&msg);
                                msg
                            })?
                        }
                        Err(e) => {
                            llm_span.record_vision_delivery(false, vision_fallback);
                            let msg = report_reqwest_error("HTTP transient retry failed", &e);
                            llm_span.record_error(&msg);
                            return Err(msg);
                        }
                    }
                }
            } else {
                resp
            }
        }
        Err(e) if has_image && e.is_timeout() => {
            info!(
                "Multimodal Anthropic request timed out after {}s; retrying text-only",
                VISION_REQUEST_TIMEOUT.as_secs()
            );
            has_image = false;
            vision_fallback = "timeout";
            retry_count += 1;
            llm_span.set_retry_count(retry_count as _);
            if let Some(first) = request_body.messages.first_mut() {
                if let Some(plain) = plain_user_content.take() {
                    first.content = AnthropicMessageContent::Text(plain);
                }
            }
            send_text_only_with_transient_retry(
                &client,
                &url,
                &request_body,
                &mut retry_count,
                &mut transient_retry_used,
                llm_span,
            )
            .await
            .map_err(|e| {
                llm_span.record_vision_delivery(false, vision_fallback);
                let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                llm_span.record_error(&msg);
                msg
            })?
        }
        Err(e) if is_transient_network_error(&e) => {
            transient_retry_used = true;
            if has_image {
                info!(
                    "Multimodal Anthropic transient network error ({}); falling back immediately to text-only",
                    report_reqwest_error("HTTP request failed", &e)
                );
                has_image = false;
                vision_fallback = "transport_error";
                retry_count += 1;
                llm_span.set_retry_count(retry_count as _);
                if let Some(first) = request_body.messages.first_mut() {
                    if let Some(plain) = plain_user_content.take() {
                        first.content = AnthropicMessageContent::Text(plain);
                    }
                }
                send_text_only_with_transient_retry(
                    &client,
                    &url,
                    &request_body,
                    &mut retry_count,
                    &mut transient_retry_used,
                    llm_span,
                )
                .await
                .map_err(|e| {
                    llm_span.record_vision_delivery(false, vision_fallback);
                    let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                    llm_span.record_error(&msg);
                    msg
                })?
            } else {
                info!(
                    "Anthropic transient network error ({}); retrying once in {:?}",
                    report_reqwest_error("HTTP request failed", &e),
                    TRANSIENT_RETRY_DELAY
                );
                tokio::time::sleep(TRANSIENT_RETRY_DELAY).await;
                retry_count += 1;
                llm_span.set_retry_count(retry_count as _);
                let retry_req = client.post(&url).json(&request_body);
                match retry_req.send().await {
                    Ok(r) => r,
                    Err(e) if has_image && (e.is_timeout() || is_transient_network_error(&e)) => {
                        let timed_out = e.is_timeout();
                        info!(
                            "Multimodal Anthropic network retry {} ({}); retrying text-only",
                            if timed_out {
                                "timed out"
                            } else {
                                "hit connection error"
                            },
                            report_reqwest_error("HTTP transient retry failed", &e)
                        );
                        if !timed_out {
                            tokio::time::sleep(TRANSIENT_RETRY_DELAY).await;
                        }
                        has_image = false;
                        vision_fallback = if timed_out {
                            "timeout"
                        } else {
                            "transport_error"
                        };
                        retry_count += 1;
                        llm_span.set_retry_count(retry_count as _);
                        if let Some(first) = request_body.messages.first_mut() {
                            if let Some(plain) = plain_user_content.take() {
                                first.content = AnthropicMessageContent::Text(plain);
                            }
                        }
                        send_text_only_with_transient_retry(
                            &client,
                            &url,
                            &request_body,
                            &mut retry_count,
                            &mut transient_retry_used,
                            llm_span,
                        )
                        .await
                        .map_err(|e| {
                            llm_span.record_vision_delivery(false, vision_fallback);
                            let msg = report_reqwest_error("HTTP text-only retry failed", &e);
                            llm_span.record_error(&msg);
                            msg
                        })?
                    }
                    Err(e) => {
                        llm_span.record_vision_delivery(false, vision_fallback);
                        let msg = report_reqwest_error("HTTP transient retry failed", &e);
                        llm_span.record_error(&msg);
                        return Err(msg);
                    }
                }
            }
        }
        Err(e) => {
            llm_span.record_vision_delivery(false, vision_fallback);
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
        let error_text = sanitize_error_body(&response.text().await.unwrap_or_else(|e| {
            report_reqwest_error("Failed to read Anthropic multimodal rejection", &e)
        }));
        info!(
            "Anthropic endpoint rejected multimodal request (status {}): {}. Retrying text-only",
            status, error_text
        );
        has_image = false;
        vision_fallback = "rejected";
        llm_span.record_vision_rejection_detail(status.as_u16(), &error_text);
        retry_count += 1;
        llm_span.set_retry_count(retry_count as _);
        if let Some(first) = request_body.messages.first_mut() {
            if let Some(plain) = plain_user_content.take() {
                first.content = AnthropicMessageContent::Text(plain);
            }
        }
        response = send_text_only_with_transient_retry(
            &client,
            &url,
            &request_body,
            &mut retry_count,
            &mut transient_retry_used,
            llm_span,
        )
        .await
        .map_err(|e| {
            llm_span.record_vision_delivery(false, vision_fallback);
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
                "Anthropic text-only retry succeeded for '{}' (model '{}'); recording vision rejection",
                sanitized_url_for_log(base_url),
                model
            );
            remember_vision_rejection(key);
        }
    } else if status.is_success() && has_image {
        reset_vision_rejection(&key);
    }
    llm_span.record_vision_delivery(has_image, vision_fallback);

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
    fn leak_prefix_guardrail_catches_known_assistant_replies() {
        assert_eq!(
            detect_assistant_reply_leak_prefix("好的，以下是润色后的文本：你好"),
            Some("好的，以下是")
        );
        assert_eq!(
            detect_assistant_reply_leak_prefix("  以下是润色结果"),
            Some("以下是润色")
        );
        assert_eq!(
            detect_assistant_reply_leak_prefix("当然，我可以帮你整理"),
            Some("当然，")
        );
        assert_eq!(
            detect_assistant_reply_leak_prefix("Sure, here is the cleaned version:"),
            Some("Sure, here")
        );
        assert_eq!(
            detect_assistant_reply_leak_prefix("我们今天下午三点开会，确认一下方案。"),
            None
        );
    }

    #[test]
    fn sse_delta_parser_extracts_content_and_skips_done() {
        let line = r#"data: {"choices":[{"delta":{"content":"你好"}}]}"#;
        assert_eq!(extract_sse_delta_content(line).as_deref(), Some("你好"));
        assert_eq!(extract_sse_delta_content("data: [DONE]"), None);
        assert_eq!(extract_sse_delta_content(": keepalive"), None);
    }

    #[test]
    fn custom_gateway_for_deepseek_v4_1_flash_sends_reasoning_effort_none() {
        let custom_gateway = provider("custom", "https://gateway.example.invalid/v1");
        let params = reasoning_disable_params(&custom_gateway);
        let json = serde_json::to_value(&params).unwrap();
        assert_eq!(json["reasoning_effort"], "none");
        assert_eq!(PREWARM_COOLDOWN, Duration::from_secs(20));
        assert_eq!(PREWARM_TIMEOUT, Duration::from_millis(800));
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
    fn transient_io_and_transport_error_classifiers_cover_win_10053_and_reject_tls_errors() {
        assert!(is_transient_io_kind(std::io::ErrorKind::ConnectionAborted));
        assert!(is_transient_io_kind(std::io::ErrorKind::ConnectionReset));
        assert!(is_transient_io_kind(std::io::ErrorKind::BrokenPipe));
        assert!(is_transient_io_kind(std::io::ErrorKind::UnexpectedEof));
        assert!(!is_transient_io_kind(std::io::ErrorKind::TimedOut));
        assert!(!is_transient_io_kind(std::io::ErrorKind::PermissionDenied));
        assert!(!is_transient_io_kind(std::io::ErrorKind::InvalidInput));

        assert!(is_transient_transport_message(
            "client error (SendRequest) -> connection error -> os error 10053"
        ));
        assert!(is_transient_transport_message(
            "connection closed before message completed"
        ));
        assert!(is_transient_transport_message(
            "connection reset by peer (os error 10054)"
        ));
        assert!(!is_transient_transport_message(
            "connection error: invalid certificate: UnknownIssuer"
        ));
        assert!(!is_transient_transport_message(
            "connection error: TLS handshake failure"
        ));
        assert!(!is_transient_transport_message(
            "invalid certificate: UnknownIssuer"
        ));
        assert!(!is_transient_transport_message("invalid HTTP header value"));
    }

    #[tokio::test]
    async fn openai_step1_connection_abort_falls_back_to_text_only_with_reasoning_restored() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let captured_bodies =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::<serde_json::Value>::new()));
        let captured_clone = captured_bodies.clone();

        let server = tokio::spawn(async move {
            for attempt in 0..3 {
                let (mut socket, _) = listener.accept().await.expect("accept");
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = socket.read(&mut chunk).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&buf[..pos]);
                            for line in hdr.lines() {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.trim().eq_ignore_ascii_case("content-length") {
                                        content_len = v.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(end) = header_end {
                        if buf.len() >= end + content_len {
                            break;
                        }
                    }
                }
                if let Some(end) = header_end {
                    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&buf[end..]) {
                        captured_clone.lock().unwrap().push(val);
                    }
                }
                match attempt {
                    0 => {
                        // First request (multimodal + reasoning): 400 triggers Step 1 reasoning-strip retry.
                        let body = r#"{"error":"invalid request header"}"#;
                        let resp = format!(
                            "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = socket.write_all(resp.as_bytes()).await;
                    }
                    1 => {
                        // Step 1 retry (still multimodal, reasoning stripped): abrupt EOF/connection abort!
                        drop(socket);
                    }
                    _ => {
                        // Step 1 transport fallback (text-only, reasoning restored): 200 OK.
                        let body = r#"{"choices":[{"message":{"content":"润色成功"}}]}"#;
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = socket.write_all(resp.as_bytes()).await;
                    }
                }
            }
        });

        let provider = PostProcessProvider {
            id: "test_step1_abort".to_string(),
            label: "Test Step1 Abort".to_string(),
            base_url: format!("http://{}/v1", addr),
            allow_base_url_edit: true,
            models_endpoint: None,
            supports_structured_output: false,
            api_format: PostProcessApiFormat::OpenAi,
        };
        let model = "workbuddy/deepseek-v4.1-flash";
        let result = send_chat_completion_with_system_image_and_telemetry(
            &provider,
            "test-key".to_string(),
            model,
            "raw draft".to_string(),
            Some("system".to_string()),
            true,
            Some("aGVsbG8="),
            None,
        )
        .await
        .expect("Step 1 connection abort should fall back to text-only and succeed");
        tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .expect("mock server timed out")
            .expect("server task");

        assert_eq!(result.as_deref(), Some("润色成功"));
        let bodies = captured_bodies.lock().unwrap();
        assert_eq!(
            bodies.len(),
            3,
            "expected 3 requests: initial, step1 abort, text-only fallback"
        );
        // Final text-only request must NOT contain image_url and MUST restore reasoning_effort
        let final_body = &bodies[2];
        assert!(
            final_body["messages"][1]["content"].is_string(),
            "fallback must be text-only"
        );
        assert!(
            final_body.get("reasoning_effort").is_some(),
            "reasoning_effort must be restored on Step 1 vision transport fallback"
        );
        // Must NOT falsely mark reasoning as rejected
        assert!(!is_known_rejected(&endpoint_key(&provider, model)));
    }

    #[test]
    fn openai_multimodal_request_serializes_image_url_with_auto_detail_and_redacts_debug() {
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
                            detail: OPENAI_VISION_DETAIL,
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
        assert_eq!(
            v["messages"][0]["content"][1]["image_url"]["detail"],
            "auto"
        );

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
    fn vision_rejection_memo_uses_threshold_ttl_and_is_independent_from_reasoning_memo() {
        let p = provider("custom", "https://vision-isolation.example/v1/");
        let key = endpoint_key(&p, "text-only-model");
        let t0 = Instant::now();
        assert!(!is_vision_rejected_at(&key, t0));
        assert!(!is_known_rejected(&key));

        // Single transient rejection does NOT trip the circuit breaker.
        remember_vision_rejection_at(key.clone(), t0);
        assert!(!is_vision_rejected_at(&key, t0));

        // Second consecutive rejection activates cooldown.
        remember_vision_rejection_at(key.clone(), t0 + Duration::from_secs(1));
        assert!(is_vision_rejected_at(&key, t0 + Duration::from_secs(2)));
        // Cooldown expires after VISION_REJECTION_COOLDOWN.
        assert!(!is_vision_rejected_at(
            &key,
            t0 + Duration::from_secs(1) + VISION_REJECTION_COOLDOWN + Duration::from_secs(1)
        ));
        // Reset clears circuit breaker immediately.
        reset_vision_rejection(&key);
        assert!(!is_vision_rejected_at(&key, t0 + Duration::from_secs(2)));
        // Reasoning memo must remain completely unaffected.
        assert!(!is_known_rejected(&key));
    }

    #[tokio::test]
    async fn openai_vision_415_retries_text_only_and_trips_cooldown_after_two_consecutive_rejections(
    ) {
        let (base_url, mut rx) = serve_sequence(vec![
            (
                "415 Unsupported Media Type",
                r#"{"error":"images not supported"}"#,
            ),
            (
                "200 OK",
                r#"{"choices":[{"message":{"content":"First"},"finish_reason":"stop"}]}"#,
            ),
            (
                "415 Unsupported Media Type",
                r#"{"error":"images not supported"}"#,
            ),
            (
                "200 OK",
                r#"{"choices":[{"message":{"content":"Second"},"finish_reason":"stop"}]}"#,
            ),
            (
                "200 OK",
                r#"{"choices":[{"message":{"content":"Third"},"finish_reason":"stop"}]}"#,
            ),
        ])
        .await;
        let prov = provider("custom", &base_url);
        let model = "text-only-openai-test";

        // 1st call: image rejected -> falls back to text-only, but does NOT trip cooldown yet.
        let res1 = send_chat_completion_with_system_image_and_telemetry(
            &prov,
            "key".to_string(),
            model,
            "raw text 1".to_string(),
            Some("sys".to_string()),
            false,
            Some("ZmFrZV9qcGVn"),
            None,
        )
        .await;
        assert_eq!(res1, Ok(Some("First".to_string())));
        assert!(rx.recv().await.unwrap().contains("image_url"));
        assert!(!rx.recv().await.unwrap().contains("image_url"));
        assert!(!is_vision_rejected(&endpoint_key(&prov, model)));

        // 2nd call: tries image again -> rejected again -> trips cooldown.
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
        assert!(rx.recv().await.unwrap().contains("image_url"));
        assert!(!rx.recv().await.unwrap().contains("image_url"));
        assert!(is_vision_rejected(&endpoint_key(&prov, model)));

        // 3rd call: skips image directly during cooldown.
        let res3 = send_chat_completion_with_system_image_and_telemetry(
            &prov,
            "key".to_string(),
            model,
            "raw text 3".to_string(),
            Some("sys".to_string()),
            false,
            Some("ZmFrZV9qcGVn"),
            None,
        )
        .await;
        assert_eq!(res3, Ok(Some("Third".to_string())));
        assert!(!rx.recv().await.unwrap().contains("image_url"));
    }

    #[tokio::test]
    async fn openai_vision_fallback_restores_reasoning_disable_params() {
        let (base_url, mut rx) = serve_sequence(vec![
            ("400 Bad Request", r#"{"error":"image payload rejected"}"#),
            ("400 Bad Request", r#"{"error":"image payload rejected"}"#),
            (
                "200 OK",
                r#"{"choices":[{"message":{"content":"PolishedNoThink"},"finish_reason":"stop"}]}"#,
            ),
        ])
        .await;
        let prov = provider("custom", &base_url);
        let model = "vision-restore-reasoning-test";

        let res = send_chat_completion_with_system_image_and_telemetry(
            &prov,
            "key".to_string(),
            model,
            "raw text".to_string(),
            Some("sys".to_string()),
            true,
            Some("ZmFrZV9qcGVn"),
            None,
        )
        .await;
        assert_eq!(res, Ok(Some("PolishedNoThink".to_string())));

        // Attempt 0: image + reasoning_effort
        let req1 = rx.recv().await.unwrap();
        assert!(req1.contains("image_url"));
        assert!(req1.contains("reasoning_effort"));

        // Attempt 1 (Step 1): image without reasoning_effort
        let req2 = rx.recv().await.unwrap();
        assert!(req2.contains("image_url"));
        assert!(!req2.contains("reasoning_effort"));

        // Attempt 2 (Step 2): text-only WITH reasoning_effort restored!
        let req3 = rx.recv().await.unwrap();
        assert!(!req3.contains("image_url"));
        assert!(req3.contains("reasoning_effort"));
        assert!(!is_known_rejected(&endpoint_key(&prov, model)));
    }

    #[tokio::test]
    async fn openai_transient_522_falls_back_immediately_to_text_only() {
        let (base_url, mut rx) = serve_sequence(vec![
            ("522 Origin Connection Time-out", ""),
            (
                "200 OK",
                r#"{"choices":[{"message":{"content":"RecoveredTextOnly"},"finish_reason":"stop"}]}"#,
            ),
        ])
        .await;
        let prov = provider("custom", &base_url);
        let model = "transient-522-vision-test";

        let res = send_chat_completion_with_system_image_and_telemetry(
            &prov,
            "key".to_string(),
            model,
            "raw text".to_string(),
            Some("sys".to_string()),
            true,
            Some("ZmFrZV9qcGVn"),
            None,
        )
        .await;
        assert_eq!(res, Ok(Some("RecoveredTextOnly".to_string())));

        let req1 = rx.recv().await.unwrap();
        assert!(req1.contains("image_url"));
        assert!(req1.contains("reasoning_effort"));

        // Skip redundant second multimodal retry on 522; drop image immediately
        // while keeping reasoning_effort and without poisoning the vision memo.
        let req2 = rx.recv().await.unwrap();
        assert!(!req2.contains("image_url"));
        assert!(req2.contains("reasoning_effort"));
        assert!(!is_vision_rejected(&endpoint_key(&prov, model)));
    }

    #[tokio::test]
    async fn anthropic_vision_400_retries_text_only_and_trips_after_two_consecutive() {
        let (base_url, mut rx) = serve_sequence(vec![
            ("400 Bad Request", r#"{"error":"vision unsupported"}"#),
            ("200 OK", r#"{"type":"message","role":"assistant","content":[{"type":"text","text":"Cleaned1"}]}"#),
            ("400 Bad Request", r#"{"error":"vision unsupported"}"#),
            ("200 OK", r#"{"type":"message","role":"assistant","content":[{"type":"text","text":"Cleaned2"}]}"#),
        ])
        .await;
        let prov = anthropic_format_provider(&base_url);
        let model = "text-only-claude-test";

        let res1 = send_chat_completion_with_system_image_and_telemetry(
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
        assert_eq!(res1, Ok(Some("Cleaned1".to_string())));
        assert!(rx.recv().await.unwrap().contains("YW50aHJvcGljX2pwZWc="));
        assert!(!rx.recv().await.unwrap().contains("YW50aHJvcGljX2pwZWc="));
        assert!(!is_vision_rejected(&endpoint_key(&prov, model)));

        let res2 = send_chat_completion_with_system_image_and_telemetry(
            &prov,
            "key".to_string(),
            model,
            "raw text 2".to_string(),
            Some("sys".to_string()),
            false,
            Some("YW50aHJvcGljX2pwZWc="),
            None,
        )
        .await;
        assert_eq!(res2, Ok(Some("Cleaned2".to_string())));
        assert!(rx.recv().await.unwrap().contains("YW50aHJvcGljX2pwZWc="));
        assert!(!rx.recv().await.unwrap().contains("YW50aHJvcGljX2pwZWc="));
        assert!(is_vision_rejected(&endpoint_key(&prov, model)));
    }

    #[test]
    fn vision_rejection_half_open_single_failure_expires_after_cooldown() {
        let p = provider("custom", "https://half-open.example/v1/");
        let key = endpoint_key(&p, "half-open-model");
        let t0 = Instant::now();
        remember_vision_rejection_at(key.clone(), t0);
        assert!(!is_vision_rejected_at(&key, t0));
        let t1 = t0 + VISION_REJECTION_COOLDOWN + Duration::from_secs(5);
        remember_vision_rejection_at(key.clone(), t1);
        assert!(!is_vision_rejected_at(&key, t1));
    }

    #[tokio::test]
    async fn openai_vision_success_resets_prior_single_rejection() {
        let (base_url, mut rx) = serve_sequence(vec![
            ("415 Unsupported Media Type", r#"{"error":"transient"}"#),
            (
                "200 OK",
                r#"{"choices":[{"message":{"content":"Fallback1"},"finish_reason":"stop"}]}"#,
            ),
            (
                "200 OK",
                r#"{"choices":[{"message":{"content":"VisionOk"},"finish_reason":"stop"}]}"#,
            ),
            ("415 Unsupported Media Type", r#"{"error":"transient2"}"#),
            (
                "200 OK",
                r#"{"choices":[{"message":{"content":"Fallback2"},"finish_reason":"stop"}]}"#,
            ),
        ])
        .await;
        let prov = provider("custom", &base_url);
        let model = "vision-reset-on-success-test";

        assert_eq!(
            send_chat_completion_with_system_image_and_telemetry(
                &prov,
                "k".into(),
                model,
                "a".into(),
                Some("s".into()),
                false,
                Some("aW1n"),
                None
            )
            .await,
            Ok(Some("Fallback1".to_string()))
        );
        let _ = rx.recv().await;
        let _ = rx.recv().await;
        assert!(!is_vision_rejected(&endpoint_key(&prov, model)));

        assert_eq!(
            send_chat_completion_with_system_image_and_telemetry(
                &prov,
                "k".into(),
                model,
                "b".into(),
                Some("s".into()),
                false,
                Some("aW1n"),
                None
            )
            .await,
            Ok(Some("VisionOk".to_string()))
        );
        assert!(rx.recv().await.unwrap().contains("image_url"));

        assert_eq!(
            send_chat_completion_with_system_image_and_telemetry(
                &prov,
                "k".into(),
                model,
                "c".into(),
                Some("s".into()),
                false,
                Some("aW1n"),
                None
            )
            .await,
            Ok(Some("Fallback2".to_string()))
        );
        assert!(!is_vision_rejected(&endpoint_key(&prov, model)));
    }

    #[tokio::test]
    async fn openai_rejects_both_image_and_reasoning_falls_back_cleanly() {
        let (base_url, mut rx) = serve_sequence(vec![
            ("400 Bad Request", r#"{"error":"bad image and reasoning"}"#),
            ("400 Bad Request", r#"{"error":"bad image"}"#),
            ("400 Bad Request", r#"{"error":"bad reasoning"}"#),
            (
                "200 OK",
                r#"{"choices":[{"message":{"content":"BothStripped"},"finish_reason":"stop"}]}"#,
            ),
        ])
        .await;
        let prov = provider("custom", &base_url);
        let model = "rejects-both-image-and-reasoning-test";

        let res = send_chat_completion_with_system_image_and_telemetry(
            &prov,
            "key".to_string(),
            model,
            "raw".to_string(),
            Some("sys".to_string()),
            true,
            Some("aW1n"),
            None,
        )
        .await;
        assert_eq!(res, Ok(Some("BothStripped".to_string())));

        let r1 = rx.recv().await.unwrap();
        assert!(r1.contains("image_url") && r1.contains("reasoning_effort"));
        let r2 = rx.recv().await.unwrap();
        assert!(r2.contains("image_url") && !r2.contains("reasoning_effort"));
        let r3 = rx.recv().await.unwrap();
        assert!(!r3.contains("image_url") && r3.contains("reasoning_effort"));
        let r4 = rx.recv().await.unwrap();
        assert!(!r4.contains("image_url") && !r4.contains("reasoning_effort"));
        assert!(is_known_rejected(&endpoint_key(&prov, model)));
    }

    #[test]
    fn sanitize_error_body_redacts_base64_tokens_transcript_and_bounds_length() {
        let long_b64 = "A".repeat(140);
        let raw = format!(
            "DATA:IMAGE/jpeg;base64,ABC123 raw={long_b64} Bearer secret_tok_999 sk-abcdefghijklmnop12345 <transcript>private speech</transcript>"
        );
        let clean = sanitize_error_body(&raw);
        assert!(!clean.contains("ABC123"));
        assert!(!clean.contains(&long_b64));
        assert!(!clean.contains("secret_tok_999"));
        assert!(!clean.contains("sk-abcdefghijklmnop12345"));
        assert!(!clean.contains("private speech"));
        assert!(clean.contains("<redacted-image-data>"));
        assert!(clean.contains("<redacted-base64>"));
        assert!(clean.contains("<redacted-token>"));
        assert!(clean.contains("<redacted-key>"));
        assert!(clean.contains("<redacted-transcript>"));

        let huge = "error detail! ".repeat(100);
        let bounded = sanitize_error_body(&huge);
        assert!(bounded.ends_with("...(truncated)"));
        assert!(bounded.chars().count() <= MAX_SANITIZED_ERROR_BODY_CHARS + 20);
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
