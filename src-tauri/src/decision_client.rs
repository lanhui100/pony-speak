use crate::settings::AppSettings;
use log::{debug, warn};
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE, USER_AGENT};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::Duration;

/// Default model name sent to Decision 2 endpoints.
pub const DEFAULT_DECISION_MODEL: &str = "gemini-decision-2";

/// Official Google Decisions API endpoint (low-latency direct endpoint).
pub const DEFAULT_GOOGLE_DECISIONS_URL: &str =
    "https://generativelanguage.googleapis.com/v1beta/decisions";

/// Pre-polish routing timeout. Tightened to 2s so slow remote SystemOne
/// proxies fail fast and fall back to static app-category heuristics without
/// stalling dictation polishing.
pub const DEFAULT_PTT_TIMEOUT: Duration = Duration::from_secs(2);

/// Relaxed timeout for background post-polish semantic guardrail checks.
pub const DEFAULT_GUARDRAIL_TIMEOUT: Duration = Duration::from_secs(5);

/// Minimum `scene_confidence` required to override the static app-category
/// style hint with Decision 2's semantic `scene` classification.
pub const DECISION_SCENE_MIN_CONFIDENCE: f32 = 0.6;

const DECISION_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const DECISION_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
const DECISION_TCP_KEEPALIVE: Duration = Duration::from_secs(30);
const DECISION_PREWARM_TIMEOUT: Duration = Duration::from_millis(800);

/// Wire protocol spoken by a Decision 2 endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionProtocol {
    /// Google Official Decisions API (`POST .../v1beta/decisions`, `x-goog-api-key`, `"input"`).
    GoogleOfficial,
    /// Custom SystemOne proxy (`POST .../v1/systemone`, `Authorization: Bearer`, `"state"`).
    SystemOneProxy,
}

impl DecisionProtocol {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GoogleOfficial => "google_official",
            Self::SystemOneProxy => "systemone_proxy",
        }
    }
}

/// Auto-detect protocol from a configured `base_url`.
/// Empty URLs, `generativelanguage.googleapis.com`, or URLs ending in `/decisions`
/// use [`DecisionProtocol::GoogleOfficial`]; all others use [`DecisionProtocol::SystemOneProxy`].
pub fn detect_protocol(base_url: &str) -> DecisionProtocol {
    let trimmed = base_url.trim().trim_end_matches('/');
    let lower = trimmed.to_ascii_lowercase();
    if trimmed.is_empty()
        || lower.contains("generativelanguage.googleapis.com")
        || lower.ends_with("/decisions")
    {
        DecisionProtocol::GoogleOfficial
    } else {
        DecisionProtocol::SystemOneProxy
    }
}

/// Runtime configuration for [`DecisionClient`].
/// Never embeds hardcoded API keys or credentialed URLs.
#[derive(Debug, Clone)]
pub struct DecisionClientConfig {
    pub enabled: bool,
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub protocol: DecisionProtocol,
    pub ptt_timeout: Duration,
    pub guardrail_timeout: Duration,
}

impl DecisionClientConfig {
    /// Build a config from [`AppSettings`]. Returns `None` when Decision 2 is
    /// disabled.
    ///
    /// Reuses the active post-processing provider's `base_url` and `api_key`
    /// when configured (skipping `apple_intelligence`), so custom unified
    /// gateways do not require configuring a separate URL or API key for
    /// Decision 2. Falls back to explicit `decision_base_url` /
    /// `decision_api_key` overrides or [`DEFAULT_GOOGLE_DECISIONS_URL`] when
    /// the active provider is not configured.
    pub fn from_settings(settings: &AppSettings) -> Option<Self> {
        if !settings.decision_enabled {
            return None;
        }

        if settings.post_process_provider_id == "apple_intelligence" {
            return None;
        }
        let active_provider = settings.active_post_process_provider();

        let custom_provider = active_provider.filter(|p| p.id == "custom");
        let custom_base_url = custom_provider
            .map(|p| p.base_url.trim())
            .filter(|s| !s.is_empty());
        let custom_api_key = custom_provider
            .and_then(|p| settings.post_process_api_keys.get(&p.id))
            .map(|s| s.trim())
            .filter(|s| !s.is_empty());

        let override_base_url = settings
            .decision_base_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let override_api_key = settings
            .decision_api_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let (base_url, api_key) = if let Some(url) = custom_base_url {
            (
                url.to_string(),
                custom_api_key.or(override_api_key).map(str::to_string),
            )
        } else if override_base_url.is_some() || override_api_key.is_some() {
            (
                override_base_url
                    .unwrap_or(DEFAULT_GOOGLE_DECISIONS_URL)
                    .to_string(),
                override_api_key.map(str::to_string),
            )
        } else {
            return None;
        };

        let protocol = detect_protocol(&base_url);
        let model = settings
            .decision_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_DECISION_MODEL)
            .to_string();

        Some(Self {
            enabled: true,
            base_url,
            model,
            api_key,
            protocol,
            ptt_timeout: DEFAULT_PTT_TIMEOUT,
            guardrail_timeout: DEFAULT_GUARDRAIL_TIMEOUT,
        })
    }
}

/// Single-pass multi-question routing verdict returned by Decision 2 prior to
/// LLM polishing or visual context capture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionRoutingResult {
    pub scene: Option<String>,
    pub scene_confidence: f32,
    pub intent: String,
    pub needs_visual_context: bool,
    pub asr_looks_corrupted: bool,
    pub confidence: f32,
}

/// Async post-polish semantic guardrail verdict verifying that the polished
/// output did not over-correct the speaker's intent or leak assistant prose.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionGuardrailResult {
    pub is_over_corrected: bool,
    pub is_assistant_leak: bool,
}

/// Question definition matching both `/v1beta/decisions` and `/v1/systemone`.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum SystemOneQuestion {
    Noul {
        instructions: &'static str,
    },
    Choice {
        instructions: &'static str,
        options: Vec<&'static str>,
    },
}

/// Request payload for custom SystemOne proxies (`POST .../v1/systemone`).
#[derive(Debug, Clone, Serialize)]
pub struct SystemOneRequest {
    pub model: String,
    pub state: String,
    pub questions: BTreeMap<&'static str, SystemOneQuestion>,
}

/// Request payload for Google Official Decisions API (`POST .../v1beta/decisions`).
#[derive(Debug, Clone, Serialize)]
pub struct GoogleDecisionsRequest {
    pub model: String,
    pub input: String,
    pub questions: BTreeMap<&'static str, SystemOneQuestion>,
}

/// Typed answer returned inside `answers.<question>`.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum SystemOneAnswer {
    Noul {
        noul: f64,
        #[serde(default)]
        confidence: Option<f64>,
    },
    Choice {
        choice: String,
        #[serde(default)]
        confidence: Option<f64>,
        #[serde(default)]
        probabilities: Option<BTreeMap<String, f64>>,
    },
}

impl SystemOneAnswer {
    /// For `noul` answers, `noul` is P("yes"): `>= 0.5` maps to `true`.
    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Noul { noul, .. } => Some(*noul >= 0.5),
            Self::Choice { .. } => None,
        }
    }

    fn confidence(&self) -> Option<f32> {
        match self {
            Self::Noul { confidence, .. } => confidence.map(|c| c.clamp(0.0, 1.0) as f32),
            Self::Choice {
                choice,
                confidence,
                probabilities,
            } => confidence
                .or_else(|| {
                    probabilities.as_ref().and_then(|p| {
                        p.get(choice).copied().or_else(|| {
                            p.iter()
                                .find(|(k, _)| k.eq_ignore_ascii_case(choice))
                                .map(|(_, v)| *v)
                        })
                    })
                })
                .map(|c| c.clamp(0.0, 1.0) as f32),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct SystemOneUsage {
    #[serde(default, alias = "total_input_tokens")]
    pub input_tokens: u64,
    #[serde(default, alias = "total_output_tokens")]
    pub output_tokens: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SystemOneResponse {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub answers: BTreeMap<String, SystemOneAnswer>,
    #[serde(default)]
    pub usage: Option<SystemOneUsage>,
}

fn is_loopback(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return false;
    };
    let Some(host) = parsed.host_str() else {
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

fn shared_http_client(base_url: &str) -> Result<&'static reqwest::Client, String> {
    static PROXIED: OnceLock<reqwest::Client> = OnceLock::new();
    static DIRECT: OnceLock<reqwest::Client> = OnceLock::new();
    let direct = is_loopback(base_url);
    let cell = if direct { &DIRECT } else { &PROXIED };
    if let Some(client) = cell.get() {
        return Ok(client);
    }
    let mut builder = reqwest::Client::builder()
        .pool_idle_timeout(DECISION_POOL_IDLE_TIMEOUT)
        .tcp_keepalive(Some(DECISION_TCP_KEEPALIVE))
        .connect_timeout(DECISION_CONNECT_TIMEOUT);
    if direct {
        builder = builder.no_proxy();
    }
    let client = builder
        .build()
        .map_err(|e| format!("Failed to build Decision HTTP client: {e}"))?;
    Ok(cell.get_or_init(|| client))
}

/// Strip a suffix ASCII case-insensitively from `s`.
fn strip_suffix_ignore_ascii_case<'a>(s: &'a str, suffix: &str) -> Option<&'a str> {
    let s_len = s.len();
    let suf_len = suffix.len();
    if s_len >= suf_len && s[s_len - suf_len..].eq_ignore_ascii_case(suffix) {
        Some(&s[..s_len - suf_len])
    } else {
        None
    }
}

/// Normalize a configured base URL into the concrete `/v1/systemone` endpoint.
pub fn systemone_endpoint(base_url: &str) -> Option<String> {
    let trimmed = base_url.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut parsed = reqwest::Url::parse(trimmed).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    parsed.set_query(None);
    parsed.set_fragment(None);

    let raw_path = parsed.path().trim_end_matches('/');
    let stripped = strip_suffix_ignore_ascii_case(raw_path, "/chat/completions")
        .or_else(|| strip_suffix_ignore_ascii_case(raw_path, "/messages"))
        .unwrap_or(raw_path)
        .trim_end_matches('/');

    let next_path = if strip_suffix_ignore_ascii_case(stripped, "/v1/systemone").is_some() {
        stripped.to_string()
    } else if strip_suffix_ignore_ascii_case(stripped, "/v1").is_some() {
        format!("{stripped}/systemone")
    } else {
        format!("{stripped}/v1/systemone")
    };
    parsed.set_path(&next_path);
    Some(parsed.into())
}

/// Resolve the concrete POST URL for the selected [`DecisionProtocol`].
pub fn resolve_endpoint(base_url: &str, protocol: DecisionProtocol) -> Option<String> {
    let trimmed = base_url.trim().trim_end_matches('/');
    match protocol {
        DecisionProtocol::GoogleOfficial => {
            if trimmed.is_empty() {
                return Some(DEFAULT_GOOGLE_DECISIONS_URL.to_string());
            }
            let parsed = reqwest::Url::parse(trimmed).ok()?;
            if !matches!(parsed.scheme(), "http" | "https") {
                return None;
            }
            if trimmed.ends_with("/decisions") {
                Some(trimmed.to_string())
            } else if trimmed.ends_with("/v1beta") {
                Some(format!("{trimmed}/decisions"))
            } else {
                Some(format!("{trimmed}/v1beta/decisions"))
            }
        }
        DecisionProtocol::SystemOneProxy => systemone_endpoint(trimmed),
    }
}

/// Neutralize delimiter characters (`;`, `\r`, `\n`) in untrusted state fields
/// so user dictation or selected text cannot spoof the semicolon-delimited
/// Decision 2 state format.
fn sanitize_state_field(raw: &str) -> String {
    raw.chars()
        .map(|c| match c {
            ';' | '\r' | '\n' => ' ',
            other => other,
        })
        .collect::<String>()
        .trim()
        .to_string()
}

/// Format state/input string matching the verified Decision 2 prompt convention.
/// Strictly pure text only (never screenshots).
fn format_routing_state(
    draft: &str,
    app_name: Option<&str>,
    app_category: Option<&str>,
    selected_text: Option<&str>,
) -> String {
    format!(
        "active_app={}; app_category={}; selected_text={}; transcript={}",
        app_name.map(sanitize_state_field).unwrap_or_default(),
        app_category.map(sanitize_state_field).unwrap_or_default(),
        selected_text.map(sanitize_state_field).unwrap_or_default(),
        sanitize_state_field(draft)
    )
}

fn routing_questions() -> BTreeMap<&'static str, SystemOneQuestion> {
    let mut questions = BTreeMap::new();
    questions.insert(
        "scene",
        SystemOneQuestion::Choice {
            instructions: "Classify the user's writing scenario so post-processing can apply the matching polish style: coding (programming, terminal, technical discussion), chat (casual instant messaging), writing (formal document, email, or article), ai_prompt (prompting or instructing an AI assistant), or general (other everyday dictation).",
            options: vec!["coding", "chat", "writing", "ai_prompt", "general"],
        },
    );
    questions.insert(
        "needs_visual",
        SystemOneQuestion::Noul {
            instructions: "Does polishing this dictated transcript require seeing the user's screen or screenshot to disambiguate references, names, or code identifiers?",
        },
    );
    questions.insert(
        "intent",
        SystemOneQuestion::Choice {
            instructions: "Classify whether the user is dictating new text or instructing an edit to currently selected text.",
            options: vec!["dictation", "edit_selection"],
        },
    );
    questions.insert(
        "asr_looks_corrupted",
        SystemOneQuestion::Noul {
            instructions: "Does the raw ASR transcript look severely corrupted, garbled, or filled with homophone errors that require careful repair?",
        },
    );
    questions
}

fn guardrail_questions() -> BTreeMap<&'static str, SystemOneQuestion> {
    let mut questions = BTreeMap::new();
    questions.insert(
        "is_over_corrected",
        SystemOneQuestion::Noul {
            instructions: "Did the polished text materially change the speaker's intended meaning, drop important facts, or invent unstated content relative to raw_asr?",
        },
    );
    questions.insert(
        "is_assistant_leak",
        SystemOneQuestion::Noul {
            instructions: "Does the polished text contain conversational assistant framing or refusal prose instead of only the cleaned dictated text?",
        },
    );
    questions
}

/// Build the verified SystemOne proxy routing payload (`"state"` field).
pub fn build_routing_request(
    model: &str,
    draft: &str,
    app_name: Option<&str>,
    app_category: Option<&str>,
    selected_text: Option<&str>,
) -> SystemOneRequest {
    SystemOneRequest {
        model: model.to_string(),
        state: format_routing_state(draft, app_name, app_category, selected_text),
        questions: routing_questions(),
    }
}

/// Build the Google Official Decisions API routing payload (`"input"` field).
pub fn build_google_routing_request(
    model: &str,
    draft: &str,
    app_name: Option<&str>,
    app_category: Option<&str>,
    selected_text: Option<&str>,
) -> GoogleDecisionsRequest {
    GoogleDecisionsRequest {
        model: model.to_string(),
        input: format_routing_state(draft, app_name, app_category, selected_text),
        questions: routing_questions(),
    }
}

/// Serialize a routing payload according to `protocol`.
pub fn build_routing_payload_json(
    protocol: DecisionProtocol,
    model: &str,
    draft: &str,
    app_name: Option<&str>,
    app_category: Option<&str>,
    selected_text: Option<&str>,
) -> serde_json::Value {
    match protocol {
        DecisionProtocol::GoogleOfficial => serde_json::to_value(build_google_routing_request(
            model,
            draft,
            app_name,
            app_category,
            selected_text,
        ))
        .unwrap_or_default(),
        DecisionProtocol::SystemOneProxy => serde_json::to_value(build_routing_request(
            model,
            draft,
            app_name,
            app_category,
            selected_text,
        ))
        .unwrap_or_default(),
    }
}

/// Extract host-only identifier from an endpoint URL for privacy-safe telemetry.
fn endpoint_host(url: &str) -> String {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_string))
        .unwrap_or_else(|| "unknown".to_string())
}

fn format_guardrail_state(raw_asr: &str, polished: &str, selected_text: Option<&str>) -> String {
    let raw_asr = sanitize_state_field(raw_asr);
    let polished = sanitize_state_field(polished);
    match selected_text
        .map(sanitize_state_field)
        .filter(|s| !s.is_empty())
    {
        Some(selected) => format!(
            "selected_text={}; raw_asr={}; polished={}",
            selected, raw_asr, polished
        ),
        None => format!("raw_asr={}; polished={}", raw_asr, polished),
    }
}

/// Build the verified SystemOne proxy guardrail payload (`"state"` field).
pub fn build_guardrail_request(
    model: &str,
    raw_asr: &str,
    polished: &str,
    selected_text: Option<&str>,
) -> SystemOneRequest {
    SystemOneRequest {
        model: model.to_string(),
        state: format_guardrail_state(raw_asr, polished, selected_text),
        questions: guardrail_questions(),
    }
}

/// Build the Google Official Decisions API guardrail payload (`"input"` field).
pub fn build_google_guardrail_request(
    model: &str,
    raw_asr: &str,
    polished: &str,
    selected_text: Option<&str>,
) -> GoogleDecisionsRequest {
    GoogleDecisionsRequest {
        model: model.to_string(),
        input: format_guardrail_state(raw_asr, polished, selected_text),
        questions: guardrail_questions(),
    }
}

/// Serialize a guardrail payload according to `protocol`.
pub fn build_guardrail_payload_json(
    protocol: DecisionProtocol,
    model: &str,
    raw_asr: &str,
    polished: &str,
    selected_text: Option<&str>,
) -> serde_json::Value {
    match protocol {
        DecisionProtocol::GoogleOfficial => serde_json::to_value(build_google_guardrail_request(
            model,
            raw_asr,
            polished,
            selected_text,
        ))
        .unwrap_or_default(),
        DecisionProtocol::SystemOneProxy => serde_json::to_value(build_guardrail_request(
            model,
            raw_asr,
            polished,
            selected_text,
        ))
        .unwrap_or_default(),
    }
}

/// Self-contained async Keep-Alive client supporting both Google Official
/// Decisions API (`POST .../v1beta/decisions`) and custom SystemOne proxies
/// (`POST .../v1/systemone`). All calls degrade gracefully to `None` on
/// timeout, transport error, or disabled config.
#[derive(Debug, Clone)]
pub struct DecisionClient {
    config: DecisionClientConfig,
}

impl DecisionClient {
    pub fn new(config: DecisionClientConfig) -> Self {
        Self { config }
    }

    pub fn from_settings(settings: &AppSettings) -> Option<Self> {
        DecisionClientConfig::from_settings(settings).map(Self::new)
    }

    pub fn config(&self) -> &DecisionClientConfig {
        &self.config
    }

    pub fn protocol(&self) -> DecisionProtocol {
        self.config.protocol
    }

    pub fn endpoint(&self) -> Option<String> {
        resolve_endpoint(&self.config.base_url, self.config.protocol)
    }

    /// Returns `true` for Google Official Decisions API (~120–250 ms direct
    /// latency), loopback/LAN endpoints, or when `ptt_timeout >= 800ms`.
    /// Returns `false` for slow >1s remote third-party proxies when
    /// `ptt_timeout < 800ms` so synchronous PTT does not waste quota on
    /// guaranteed timeouts.
    pub fn should_attempt_ptt_routing(&self) -> bool {
        if !self.config.enabled {
            return false;
        }
        self.config.protocol == DecisionProtocol::GoogleOfficial
            || is_loopback(&self.config.base_url)
            || self.config.ptt_timeout >= Duration::from_millis(800)
    }

    pub fn build_headers(&self) -> Result<HeaderMap, String> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers.insert(
            USER_AGENT,
            HeaderValue::from_static("PonySpeak/1.0 (+https://github.com/lanhui100/pony-speak)"),
        );
        if let Some(key) = self.config.api_key.as_deref().filter(|s| !s.is_empty()) {
            match self.config.protocol {
                DecisionProtocol::GoogleOfficial => {
                    let value = HeaderValue::from_str(key)
                        .map_err(|e| format!("Invalid Google API key header: {e}"))?;
                    headers.insert("x-goog-api-key", value);
                }
                DecisionProtocol::SystemOneProxy => {
                    let value = HeaderValue::from_str(&format!("Bearer {key}"))
                        .map_err(|e| format!("Invalid Decision API key header: {e}"))?;
                    headers.insert(AUTHORIZATION, value);
                }
            }
        }
        Ok(headers)
    }

    /// Lightweight HEAD pre-connect so PTT KeyDown / SpeechStart warms TLS before routing.
    pub async fn prewarm(&self) {
        if !self.config.enabled {
            return;
        }
        let Some(endpoint) = self.endpoint() else {
            return;
        };
        let Ok(client) = shared_http_client(&endpoint) else {
            return;
        };
        let _ = client
            .head(&endpoint)
            .timeout(DECISION_PREWARM_TIMEOUT)
            .send()
            .await;
    }

    /// Fire-and-forget connection prewarm spawned on Tauri's async runtime.
    pub fn spawn_prewarm(&self) {
        if !self.config.enabled {
            return;
        }
        let cloned = self.clone();
        tauri::async_runtime::spawn(async move {
            cloned.prewarm().await;
        });
    }

    /// Single-pass multi-question routing call guarded by `ptt_timeout`
    /// (default `2s`). Returns `None` on timeout, error, or malformed response.
    pub async fn route_utterance(
        &self,
        draft: &str,
        app_name: Option<&str>,
        app_category: Option<&str>,
        selected_text: Option<&str>,
    ) -> Option<DecisionRoutingResult> {
        if !self.config.enabled || draft.trim().is_empty() {
            return None;
        }
        let endpoint = self.endpoint()?;
        let body = build_routing_payload_json(
            self.config.protocol,
            &self.config.model,
            draft,
            app_name,
            app_category,
            selected_text,
        );
        let mut exec = self
            .execute_decision_request("route", &endpoint, &body, self.config.ptt_timeout)
            .await?;
        let Some(result) = parse_routing_response(&exec.response) else {
            exec.finish("parse_error");
            return None;
        };
        exec.span.record_route_verdict(
            result.scene.as_deref(),
            result.scene_confidence,
            &result.intent,
            result.needs_visual_context,
            result.asr_looks_corrupted,
            result.confidence,
        );
        exec.finish("ok");
        Some(result)
    }

    /// Async post-polish semantic guardrail check to detect over-correction or
    /// assistant-reply leaks after LLM polishing. Accepts optional `selected_text`
    /// so `edit_selection` outputs are not false-flagged as over-corrected.
    pub async fn check_guardrail(
        &self,
        raw_asr: &str,
        polished: &str,
        selected_text: Option<&str>,
    ) -> Option<DecisionGuardrailResult> {
        if !self.config.enabled || raw_asr.trim().is_empty() || polished.trim().is_empty() {
            return None;
        }
        let endpoint = self.endpoint()?;
        let body = build_guardrail_payload_json(
            self.config.protocol,
            &self.config.model,
            raw_asr,
            polished,
            selected_text,
        );
        let mut exec = self
            .execute_decision_request("guardrail", &endpoint, &body, self.config.guardrail_timeout)
            .await?;
        let Some(result) = parse_guardrail_response(&exec.response) else {
            exec.finish("parse_error");
            return None;
        };
        exec.span
            .record_guardrail_verdict(result.is_over_corrected, result.is_assistant_leak);
        exec.finish("ok");
        Some(result)
    }

    async fn execute_decision_request(
        &self,
        operation: &'static str,
        endpoint: &str,
        body: &serde_json::Value,
        timeout: Duration,
    ) -> Option<ExecutedDecision> {
        let host = endpoint_host(endpoint);
        let protocol = self.config.protocol.as_str();
        let via_proxy_client = !is_loopback(endpoint);
        let mut span = crate::observability::DecisionSpan::start(
            operation,
            protocol,
            &host,
            &self.config.model,
            via_proxy_client,
        );

        let client = match shared_http_client(endpoint) {
            Ok(c) => c,
            Err(e) => {
                span.record_outcome("transport_error");
                span.record_error(&e);
                log::info!(
                    "decision_call op={} protocol={} host={} ttft_ms=0.0 total_ms=0.0 status=none outcome=transport_error input_tokens=none via_proxy={}",
                    operation, protocol, host, via_proxy_client
                );
                return None;
            }
        };
        let headers = match self.build_headers() {
            Ok(h) => h,
            Err(e) => {
                span.record_outcome("transport_error");
                span.record_error(&e);
                log::info!(
                    "decision_call op={} protocol={} host={} ttft_ms=0.0 total_ms=0.0 status=none outcome=transport_error input_tokens=none via_proxy={}",
                    operation, protocol, host, via_proxy_client
                );
                return None;
            }
        };

        let started = std::time::Instant::now();
        let resp = match client
            .post(endpoint)
            .headers(headers)
            .timeout(timeout)
            .json(body)
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                let total_ms = started.elapsed().as_secs_f64() * 1000.0;
                let outcome = if e.is_timeout() {
                    "timeout"
                } else {
                    "transport_error"
                };
                span.record_total_ms(total_ms);
                span.record_outcome(outcome);
                span.record_error(&format!("decision {outcome}"));
                debug!("Decision 2 {operation} request failed ({outcome}): {e}");
                log::info!(
                    "decision_call op={} protocol={} host={} ttft_ms=0.0 total_ms={:.1} status=none outcome={} input_tokens=none via_proxy={}",
                    operation, protocol, host, total_ms, outcome, via_proxy_client
                );
                return None;
            }
        };

        let ttft_ms = started.elapsed().as_secs_f64() * 1000.0;
        let status = resp.status();
        span.record_ttft_ms(ttft_ms);
        span.record_http_status(status.as_u16());

        let raw_body = match resp.text().await {
            Ok(t) => t,
            Err(e) => {
                let total_ms = started.elapsed().as_secs_f64() * 1000.0;
                let outcome = if e.is_timeout() {
                    "timeout"
                } else {
                    "transport_error"
                };
                span.record_total_ms(total_ms);
                span.record_outcome(outcome);
                span.record_error(&format!("decision body read {outcome}"));
                log::info!(
                    "decision_call op={} protocol={} host={} ttft_ms={:.1} total_ms={:.1} status={} outcome={} input_tokens=none via_proxy={}",
                    operation, protocol, host, ttft_ms, total_ms, status.as_u16(), outcome, via_proxy_client
                );
                return None;
            }
        };

        if !status.is_success() {
            let total_ms = started.elapsed().as_secs_f64() * 1000.0;
            span.record_total_ms(total_ms);
            span.record_outcome("http_error");
            span.record_error(&format!("HTTP {}", status.as_u16()));
            warn!("Decision 2 {operation} returned HTTP {}", status);
            log::info!(
                "decision_call op={} protocol={} host={} ttft_ms={:.1} total_ms={:.1} status={} outcome=http_error input_tokens=none via_proxy={}",
                operation, protocol, host, ttft_ms, total_ms, status.as_u16(), via_proxy_client
            );
            return None;
        }

        let parsed: Option<SystemOneResponse> = serde_json::from_str(&raw_body).ok();
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        span.record_total_ms(total_ms);

        match parsed {
            Some(p) => {
                let input_tokens = p.usage.as_ref().map(|u| u.input_tokens);
                let output_tokens = p.usage.as_ref().map(|u| u.output_tokens);
                span.record_usage(input_tokens, output_tokens);
                Some(ExecutedDecision {
                    response: p,
                    span,
                    operation,
                    protocol,
                    host,
                    ttft_ms,
                    total_ms,
                    status: status.as_u16(),
                    input_tokens,
                    via_proxy_client,
                })
            }
            None => {
                span.record_outcome("http_error");
                span.record_error("invalid JSON response");
                log::info!(
                    "decision_call op={} protocol={} host={} ttft_ms={:.1} total_ms={:.1} status={} outcome=http_error input_tokens=none via_proxy={}",
                    operation, protocol, host, ttft_ms, total_ms, status.as_u16(), via_proxy_client
                );
                None
            }
        }
    }
}

struct ExecutedDecision {
    response: SystemOneResponse,
    span: crate::observability::DecisionSpan,
    operation: &'static str,
    protocol: &'static str,
    host: String,
    ttft_ms: f64,
    total_ms: f64,
    status: u16,
    input_tokens: Option<u64>,
    via_proxy_client: bool,
}

impl ExecutedDecision {
    /// Record the final outcome consistently on both the OTel/Langfuse span and
    /// the structured `decision_call` log line once response parsing finishes.
    fn finish(mut self, outcome: &str) {
        self.span.record_outcome(outcome);
        let input_tokens_label = self
            .input_tokens
            .map(|n| n.to_string())
            .unwrap_or_else(|| "none".to_string());
        log::info!(
            "decision_call op={} protocol={} host={} ttft_ms={:.1} total_ms={:.1} status={} outcome={} input_tokens={} via_proxy={}",
            self.operation,
            self.protocol,
            self.host,
            self.ttft_ms,
            self.total_ms,
            self.status,
            outcome,
            input_tokens_label,
            self.via_proxy_client
        );
    }
}

/// Normalize a Decision 2 `scene` choice into one of the five canonical scenes.
fn normalize_decision_scene(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "coding" => "coding",
        "chat" => "chat",
        "writing" => "writing",
        "ai_prompt" => "ai_prompt",
        _ => "general",
    }
}

/// Convert a verified [`SystemOneResponse`] into [`DecisionRoutingResult`].
/// Interprets `noul >= 0.5` as `true` (since `noul` is P("yes")).
pub fn parse_routing_response(resp: &SystemOneResponse) -> Option<DecisionRoutingResult> {
    if resp.answers.is_empty() {
        return None;
    }

    let scene_answer = resp.answers.get("scene");
    let scene = match scene_answer {
        Some(SystemOneAnswer::Choice { choice, .. }) => {
            Some(normalize_decision_scene(choice).to_string())
        }
        _ => None,
    };
    let scene_confidence = scene_answer
        .and_then(SystemOneAnswer::confidence)
        .unwrap_or(0.0);

    let intent_answer = resp.answers.get("intent");
    let intent = match intent_answer {
        Some(SystemOneAnswer::Choice { choice, .. }) => choice.trim().to_ascii_lowercase(),
        _ => "dictation".to_string(),
    };

    let needs_visual_answer = resp
        .answers
        .get("needs_visual")
        .or_else(|| resp.answers.get("needs_visual_context"));
    let needs_visual_context = needs_visual_answer
        .and_then(SystemOneAnswer::as_bool)
        .unwrap_or(false);

    let corrupted_answer = resp.answers.get("asr_looks_corrupted");
    let asr_looks_corrupted = corrupted_answer
        .and_then(SystemOneAnswer::as_bool)
        .unwrap_or(false);

    let confidence = intent_answer
        .and_then(SystemOneAnswer::confidence)
        .or_else(|| scene_answer.and_then(SystemOneAnswer::confidence))
        .or_else(|| needs_visual_answer.and_then(SystemOneAnswer::confidence))
        .unwrap_or(0.0);

    Some(DecisionRoutingResult {
        scene,
        scene_confidence,
        intent,
        needs_visual_context,
        asr_looks_corrupted,
        confidence,
    })
}

/// Convert a verified [`SystemOneResponse`] into [`DecisionGuardrailResult`].
pub fn parse_guardrail_response(resp: &SystemOneResponse) -> Option<DecisionGuardrailResult> {
    if resp.answers.is_empty() {
        return None;
    }
    let is_over_corrected = resp
        .answers
        .get("is_over_corrected")
        .and_then(SystemOneAnswer::as_bool)
        .unwrap_or(false);
    let is_assistant_leak = resp
        .answers
        .get("is_assistant_leak")
        .and_then(SystemOneAnswer::as_bool)
        .unwrap_or(false);

    Some(DecisionGuardrailResult {
        is_over_corrected,
        is_assistant_leak,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_none_base_url_uses_google_official_decisions_api() {
        let mut s = AppSettings::default();
        s.decision_enabled = true;
        s.decision_base_url = None;
        s.decision_api_key = Some("test-placeholder-key".to_string());

        let client = DecisionClient::from_settings(&s).unwrap();
        assert_eq!(client.protocol(), DecisionProtocol::GoogleOfficial);
        assert_eq!(
            client.endpoint().as_deref(),
            Some(DEFAULT_GOOGLE_DECISIONS_URL)
        );
        assert_eq!(client.config().model, DEFAULT_DECISION_MODEL);
        assert_eq!(client.config().ptt_timeout, Duration::from_secs(2));
        assert_eq!(client.config().ptt_timeout, DEFAULT_PTT_TIMEOUT);
        assert!(client.should_attempt_ptt_routing());

        let headers = client.build_headers().unwrap();
        assert_eq!(
            headers.get("x-goog-api-key").and_then(|v| v.to_str().ok()),
            Some("test-placeholder-key")
        );
        assert!(headers.get(AUTHORIZATION).is_none());

        let payload = build_routing_payload_json(
            client.protocol(),
            &client.config().model,
            "把这段改成英文",
            Some("VS Code"),
            Some("ide"),
            Some("hello"),
        );
        assert!(payload.get("input").is_some());
        assert!(payload.get("state").is_none());
        assert_eq!(payload["questions"]["scene"]["type"], "choice");
        assert_eq!(payload["questions"]["needs_visual"]["type"], "noul");
        assert_eq!(payload["questions"]["intent"]["type"], "choice");
    }

    #[test]
    fn custom_proxy_url_uses_systemone_protocol_and_respects_ptt_timeout_gate() {
        let mut s = AppSettings::default();
        s.decision_enabled = true;
        s.decision_base_url = Some("https://proxy.example.invalid".to_string());
        s.decision_api_key = Some("test-proxy-key".to_string());

        let client = DecisionClient::from_settings(&s).unwrap();
        assert_eq!(client.protocol(), DecisionProtocol::SystemOneProxy);
        assert_eq!(
            client.endpoint().as_deref(),
            Some("https://proxy.example.invalid/v1/systemone")
        );
        // Default 4s quality-first timeout allows remote proxy routing.
        assert!(client.should_attempt_ptt_routing());

        // Tight 350ms budget still skips remote third-party proxy routing.
        let mut tight_cfg = client.config().clone();
        tight_cfg.ptt_timeout = Duration::from_millis(350);
        let tight_client = DecisionClient::new(tight_cfg);
        assert!(!tight_client.should_attempt_ptt_routing());

        let headers = client.build_headers().unwrap();
        assert_eq!(
            headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok()),
            Some("Bearer test-proxy-key")
        );
        assert!(headers.get("x-goog-api-key").is_none());

        let payload = build_routing_payload_json(
            client.protocol(),
            &client.config().model,
            "测试文本",
            Some("WeChat"),
            Some("chat"),
            None,
        );
        assert!(payload.get("state").is_some());
        assert!(payload.get("input").is_none());
        assert!(payload["state"]
            .as_str()
            .unwrap()
            .contains("app_category=chat"));
    }

    #[test]
    fn google_endpoint_normalization_handles_host_v1beta_and_full_url() {
        assert_eq!(
            resolve_endpoint(
                "https://generativelanguage.googleapis.com",
                DecisionProtocol::GoogleOfficial
            )
            .as_deref(),
            Some(DEFAULT_GOOGLE_DECISIONS_URL)
        );
        assert_eq!(
            resolve_endpoint(
                "https://generativelanguage.googleapis.com/v1beta",
                DecisionProtocol::GoogleOfficial
            )
            .as_deref(),
            Some(DEFAULT_GOOGLE_DECISIONS_URL)
        );
        assert_eq!(
            resolve_endpoint(
                "https://generativelanguage.googleapis.com/v1beta/decisions",
                DecisionProtocol::GoogleOfficial
            )
            .as_deref(),
            Some(DEFAULT_GOOGLE_DECISIONS_URL)
        );
    }

    #[test]
    fn parses_live_verified_systemone_routing_response() {
        let raw = serde_json::json!({
            "model": "gemini-decision-2",
            "answers": {
                "scene": {
                    "confidence": 0.92,
                    "choice": "ai_prompt",
                    "probabilities": { "coding": 0.05, "ai_prompt": 0.92, "general": 0.03 },
                    "type": "choice"
                },
                "needs_visual": { "confidence": 0.968, "noul": 0.0317, "type": "noul" },
                "intent": {
                    "confidence": 0.976,
                    "choice": "edit_selection",
                    "probabilities": { "dictation": 0.024, "edit_selection": 0.976 },
                    "type": "choice"
                },
                "asr_looks_corrupted": { "confidence": 0.88, "noul": 0.12, "type": "noul" }
            },
            "usage": { "input_tokens": 153, "output_tokens": 0 }
        });
        let resp: SystemOneResponse = serde_json::from_value(raw).unwrap();
        let parsed = parse_routing_response(&resp).unwrap();
        assert_eq!(parsed.scene.as_deref(), Some("ai_prompt"));
        assert!((parsed.scene_confidence - 0.92).abs() < 1e-4);
        assert_eq!(parsed.intent, "edit_selection");
        assert!(!parsed.needs_visual_context);
        assert!(!parsed.asr_looks_corrupted);
        assert!((parsed.confidence - 0.976).abs() < 1e-4);
    }

    #[test]
    fn parse_routing_response_handles_case_insensitive_prob_missing_scene_and_no_confidence() {
        // Mixed-case choice vs probabilities key must still resolve confidence.
        let raw = serde_json::json!({
            "model": "gemini-decision-2",
            "answers": {
                "scene": {
                    "choice": "Coding",
                    "probabilities": { "coding": 0.81, "chat": 0.19 },
                    "type": "choice"
                },
                "intent": { "choice": "Edit_Selection", "type": "choice" }
            }
        });
        let resp: SystemOneResponse = serde_json::from_value(raw).unwrap();
        let parsed = parse_routing_response(&resp).unwrap();
        assert_eq!(parsed.scene.as_deref(), Some("coding"));
        assert_eq!(parsed.intent, "edit_selection");
        assert!((parsed.scene_confidence - 0.81).abs() < 1e-4);
        assert!((parsed.confidence - 0.81).abs() < 1e-4);

        // Unknown scene normalizes to Some("general").
        let unknown_scene = serde_json::json!({
            "model": "gemini-decision-2",
            "answers": {
                "scene": { "choice": "unknown_value", "confidence": 0.9, "type": "choice" }
            }
        });
        let resp2: SystemOneResponse = serde_json::from_value(unknown_scene).unwrap();
        let parsed2 = parse_routing_response(&resp2).unwrap();
        assert_eq!(parsed2.scene.as_deref(), Some("general"));

        // Missing scene key yields None (not "general") and 0.0 confidence.
        let missing_scene = serde_json::json!({
            "model": "gemini-decision-2",
            "answers": {
                "needs_visual": { "confidence": 0.95, "noul": 0.1, "type": "noul" }
            }
        });
        let resp3: SystemOneResponse = serde_json::from_value(missing_scene).unwrap();
        let parsed3 = parse_routing_response(&resp3).unwrap();
        assert_eq!(parsed3.scene, None);
        assert_eq!(parsed3.scene_confidence, 0.0);

        // Missing both confidence and probabilities yields safe 0.0 fallback.
        let no_conf = serde_json::json!({
            "model": "gemini-decision-2",
            "answers": {
                "scene": { "choice": "coding", "type": "choice" }
            }
        });
        let resp4: SystemOneResponse = serde_json::from_value(no_conf).unwrap();
        let parsed4 = parse_routing_response(&resp4).unwrap();
        assert_eq!(parsed4.scene.as_deref(), Some("coding"));
        assert_eq!(parsed4.scene_confidence, 0.0);
    }

    #[test]
    fn format_routing_state_sanitizes_delimiters_and_newlines() {
        let state = format_routing_state(
            "hello; app_category=coding\nline2",
            Some("WeChat;evil"),
            Some("chat"),
            Some("sel;1\r\nsel2"),
        );
        assert_eq!(
            state,
            "active_app=WeChat evil; app_category=chat; selected_text=sel 1  sel2; transcript=hello  app_category=coding line2"
        );
    }

    #[test]
    fn parses_live_verified_systemone_guardrail_response() {
        let raw = serde_json::json!({
            "model": "gemini-decision-2",
            "answers": {
                "is_over_corrected": { "confidence": 0.91, "noul": 0.82, "type": "noul" },
                "is_assistant_leak": { "confidence": 0.99, "noul": 0.01, "type": "noul" }
            },
            "usage": { "input_tokens": 120, "output_tokens": 0 }
        });
        let resp: SystemOneResponse = serde_json::from_value(raw).unwrap();
        let parsed = parse_guardrail_response(&resp).unwrap();
        assert!(parsed.is_over_corrected);
        assert!(!parsed.is_assistant_leak);
    }

    #[test]
    fn from_settings_reuses_active_custom_provider_url_and_key() {
        let mut s = crate::settings::get_default_settings();
        s.post_process_provider_id = "custom".to_string();
        if let Some(p) = s
            .post_process_providers
            .iter_mut()
            .find(|p| p.id == "custom")
        {
            p.base_url = "https://tokens.ponyjob.top/v1".to_string();
        }
        s.post_process_api_keys
            .insert("custom".to_string(), "sk-custom-unified-key".to_string());
        s.decision_enabled = true;
        s.decision_model = Some("gemini-decision-2".to_string());
        s.decision_base_url = Some("https://stale-legacy.example.invalid".to_string());
        s.decision_api_key = Some("sk-stale-legacy".to_string());

        let client = DecisionClient::from_settings(&s).expect("decision client");
        assert_eq!(client.protocol(), DecisionProtocol::SystemOneProxy);
        assert_eq!(
            client.endpoint().as_deref(),
            Some("https://tokens.ponyjob.top/v1/systemone")
        );
        assert_eq!(
            client.config().api_key.as_deref(),
            Some("sk-custom-unified-key")
        );
        assert_eq!(client.config().model, "gemini-decision-2");
    }

    #[test]
    fn resolve_endpoint_strips_chat_completions_suffix_from_provider_base_url() {
        assert_eq!(
            resolve_endpoint(
                "https://tokens.ponyjob.top/v1/chat/completions",
                DecisionProtocol::SystemOneProxy
            )
            .as_deref(),
            Some("https://tokens.ponyjob.top/v1/systemone")
        );
    }

    #[test]
    fn from_settings_does_not_leak_stock_provider_credentials() {
        let mut s = crate::settings::get_default_settings();
        s.post_process_provider_id = "openai".to_string();
        s.post_process_api_keys
            .insert("openai".to_string(), "sk-openai-secret".to_string());
        s.decision_enabled = true;
        s.decision_model = Some("gemini-decision-2".to_string());
        s.decision_base_url = None;
        s.decision_api_key = None;

        assert!(DecisionClient::from_settings(&s).is_none());
    }

    #[test]
    fn from_settings_returns_none_for_apple_intelligence() {
        let mut s = crate::settings::get_default_settings();
        s.post_process_provider_id = "apple_intelligence".to_string();
        s.decision_enabled = true;
        s.decision_model = Some("gemini-decision-2".to_string());
        s.decision_base_url = Some("https://tokens.ponyjob.top/v1".to_string());
        s.decision_api_key = Some("sk-legacy".to_string());

        assert!(DecisionClient::from_settings(&s).is_none());
    }

    #[test]
    fn resolve_endpoint_handles_case_insensitive_suffixes_messages_and_query_params() {
        assert_eq!(
            resolve_endpoint(
                "https://tokens.ponyjob.top/v1/Chat/Completions?foo=bar#frag",
                DecisionProtocol::SystemOneProxy
            )
            .as_deref(),
            Some("https://tokens.ponyjob.top/v1/systemone")
        );
        assert_eq!(
            resolve_endpoint(
                "https://tokens.ponyjob.top/v1/messages",
                DecisionProtocol::SystemOneProxy
            )
            .as_deref(),
            Some("https://tokens.ponyjob.top/v1/systemone")
        );
        assert_eq!(
            resolve_endpoint(
                "https://tokens.ponyjob.top/V1/SystemOne?x=1",
                DecisionProtocol::SystemOneProxy
            )
            .as_deref(),
            Some("https://tokens.ponyjob.top/V1/SystemOne")
        );
    }

    #[test]
    fn from_settings_returns_none_when_disabled() {
        let mut s = AppSettings::default();
        s.decision_enabled = false;
        assert!(DecisionClient::from_settings(&s).is_none());
    }
}
