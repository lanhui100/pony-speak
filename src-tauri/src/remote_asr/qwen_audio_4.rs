//! Alibaba Cloud Model Studio `qwen-audio-4-asr-streaming` WebSocket client.
//!
//! Protocol reference (`Qwen-Audio-ASR-Streaming` WebSocket API):
//! 1. Connect to `wss://{WorkspaceId}.{region}.maas.aliyuncs.com/api-ws/v1/inference`
//!    (or `wss://dashscope.aliyuncs.com/api-ws/v1/inference` / custom WS URL)
//!    with `Authorization: Bearer <api_key>` (and optional `X-DashScope-WorkSpace`).
//! 2. Send `run-task` JSON with `model: "qwen-audio-4-asr-streaming"`,
//!    `format: "pcm"`, `sample_rate: 16000`, `intermediate_result_enabled: true`,
//!    optional `parameters.vocabulary` (instant hotwords), and optional
//!    `input.context` (recent utterance context enhancement).
//! 3. Wait for `task-started`, then stream 16 kHz mono PCM16LE binary frames
//!    (~100 ms / 3,200 bytes per frame).
//! 4. Receive `result-generated` events: ignore `heartbeat == true`; update
//!    `tentative` while `sentence_end == false`, commit into `committed` when
//!    `sentence_end == true` (and preview `stash.text` if present).
//! 5. Send `finish-task` when recording stops, and keep reading until
//!    `task-finished` (or `task-failed`).
//! 6. On clean `task-finished`, retain the WebSocket connection for serial reuse
//!    within the idle TTL (< 60s server close); discard on any failure or cancel.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{mpsc as std_mpsc, Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use log::{debug, info, warn};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use uuid::Uuid;

use super::ws::{connect_ws, WsMessage, WsReader, WsWriter};
use super::{
    RemoteStreamSnapshot, RemoteTranscriptionResult, DEFAULT_QWEN_AUDIO_4_MODEL,
    DEFAULT_REMOTE_ASR_REGION,
};

/// 16 kHz mono 16-bit PCM, 100 ms per frame = 1,600 samples * 2 bytes.
pub const SAMPLE_RATE_HZ: u32 = 16_000;
const CHUNK_BYTES: usize = 3_200;
const TASK_STARTED_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_FINISH_TIMEOUT: Duration = Duration::from_secs(15);
const WS_CLOSE_TIMEOUT: Duration = Duration::from_secs(2);

/// Recommended starting weight (1..=5) for DashScope instant hotwords.
pub const DEFAULT_HOTWORD_WEIGHT: u8 = 4;
/// Maximum instant hotword entries accepted per Qwen-Audio-ASR-Streaming request.
pub const MAX_INSTANT_VOCABULARY_TERMS: usize = 2000;
/// Maximum non-ASCII character length (including spaces) for a single hotword.
const MAX_NON_ASCII_HOTWORD_CHARS: usize = 15;
/// Maximum whitespace-separated tokens for an ASCII-only hotword.
const MAX_ASCII_HOTWORD_WORDS: usize = 7;

/// Maximum context turns accepted by Qwen-Audio-ASR-Streaming `input.context`.
pub const MAX_CONTEXT_TURNS: usize = 5;
/// Maximum characters per context turn (`user` + `assistant` combined).
pub const MAX_CONTEXT_CHARS_PER_TURN: usize = 400;
/// Default idle TTL for serial WebSocket reuse (strictly below the ~60s server idle timeout).
pub const DEFAULT_WS_IDLE_TTL: Duration = Duration::from_secs(50);

const DEFAULT_RECENT_UTTERANCE_CAP: usize = 3;
const DEFAULT_RECENT_UTTERANCE_TTL: Duration = Duration::from_secs(300);

#[derive(Clone, Debug)]
pub struct QwenAudio4Config {
    pub api_key: String,
    pub workspace_id: Option<String>,
    pub region: String,
    pub custom_url: Option<String>,
    pub model: String,
    pub language_hint: Option<String>,
    pub disfluency_removal_enabled: bool,
    pub vocabulary: Option<BTreeMap<String, u8>>,
    pub context_utterances: Vec<String>,
    pub idle_reuse_ttl: Duration,
}

impl QwenAudio4Config {
    /// Build config from `AppSettings`, falling back to `DASHSCOPE_*` env vars
    /// when UI fields are blank.
    pub fn from_settings(settings: &crate::settings::AppSettings) -> Result<Self> {
        let api_key = settings
            .remote_asr_api_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                std::env::var("DASHSCOPE_API_KEY")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .ok_or_else(|| {
                anyhow!("Remote ASR API key is not configured (set it in Voice settings or DASHSCOPE_API_KEY)")
            })?;

        let workspace_id = settings
            .remote_asr_workspace_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                std::env::var("DASHSCOPE_WORKSPACE_ID")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            });

        let custom_url = settings
            .remote_asr_custom_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                std::env::var("DASHSCOPE_BASE_URL")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            });

        let region = settings
            .remote_asr_region
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_REMOTE_ASR_REGION)
            .to_lowercase();

        let model = settings
            .remote_asr_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_QWEN_AUDIO_4_MODEL)
            .to_string();

        let language_hint = match settings.selected_language.trim() {
            "" | "auto" => None,
            "zh-Hans" | "zh-Hant" => Some("zh".to_string()),
            other => Some(
                other
                    .split(&['-', '_'][..])
                    .next()
                    .unwrap_or(other)
                    .to_string(),
            ),
        };

        let vocabulary = build_instant_vocabulary(&settings.custom_words);

        Ok(Self {
            api_key,
            workspace_id,
            region,
            custom_url,
            model,
            language_hint,
            disfluency_removal_enabled: settings.remote_asr_disfluency_removal,
            vocabulary,
            context_utterances: Vec::new(),
            idle_reuse_ttl: DEFAULT_WS_IDLE_TTL,
        })
    }

    /// Resolve the WebSocket inference endpoint URL for the configured region/workspace.
    pub fn resolve_ws_url(&self) -> Result<String> {
        if self.region == "custom" {
            let raw = self.custom_url.as_deref().ok_or_else(|| {
                anyhow!(
                    "Custom Remote ASR region selected, but no WebSocket/Base URL is configured"
                )
            })?;
            return normalize_ws_url(raw);
        }

        if let Some(ws_id) = self.workspace_id.as_deref().filter(|s| !s.is_empty()) {
            let host = match self.region.as_str() {
                "beijing" | "cn-beijing" => format!("{ws_id}.cn-beijing.maas.aliyuncs.com"),
                "singapore" | "ap-southeast-1" => {
                    format!("{ws_id}.ap-southeast-1.maas.aliyuncs.com")
                }
                "frankfurt" | "eu-central-1" => format!("{ws_id}.eu-central-1.maas.aliyuncs.com"),
                other => bail!("Unsupported remote ASR region: {other}"),
            };
            return Ok(format!("wss://{host}/api-ws/v1/inference"));
        }

        if let Some(raw) = self.custom_url.as_deref().filter(|s| !s.is_empty()) {
            return normalize_ws_url(raw);
        }

        let host = match self.region.as_str() {
            "beijing" | "cn-beijing" => "dashscope.aliyuncs.com",
            "singapore" | "ap-southeast-1" | "frankfurt" | "eu-central-1" => {
                "dashscope-intl.aliyuncs.com"
            }
            other => bail!("Unsupported remote ASR region: {other}"),
        };
        Ok(format!("wss://{host}/api-ws/v1/inference"))
    }
}

/// Filter and convert `custom_words` into a DashScope `parameters.vocabulary` map
/// following the official Qwen hotword text specification:
/// - Non-ASCII terms: total characters (including spaces) <= 15.
/// - ASCII-only terms: whitespace-separated segments <= 7.
/// - Deduplicated and capped at 2,000 terms with default weight `4`.
pub fn build_instant_vocabulary(custom_words: &[String]) -> Option<BTreeMap<String, u8>> {
    let mut vocab = BTreeMap::new();
    for raw in custom_words {
        let term = raw.trim();
        if term.is_empty() {
            continue;
        }
        let valid = if term.is_ascii() {
            term.split_whitespace().count() <= MAX_ASCII_HOTWORD_WORDS
        } else {
            term.chars().count() <= MAX_NON_ASCII_HOTWORD_CHARS
        };
        if !valid {
            continue;
        }
        if !vocab.contains_key(term) {
            if vocab.len() >= MAX_INSTANT_VOCABULARY_TERMS {
                break;
            }
            vocab.insert(term.to_string(), DEFAULT_HOTWORD_WEIGHT);
        }
    }
    if vocab.is_empty() {
        None
    } else {
        Some(vocab)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextContent {
    #[serde(rename = "type")]
    pub kind: String,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextMessage {
    pub role: String,
    pub content: Vec<ContextContent>,
}

/// Build `input.context` messages from recent utterances, keeping at most
/// `MAX_CONTEXT_TURNS` (5) most recent non-empty entries in chronological order
/// and safely truncating each entry to `MAX_CONTEXT_CHARS_PER_TURN` (400) chars.
pub fn build_context_messages(utterances: &[String]) -> Vec<ContextMessage> {
    let cleaned: Vec<&str> = utterances
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();

    let start = cleaned.len().saturating_sub(MAX_CONTEXT_TURNS);
    cleaned[start..]
        .iter()
        .map(|text| ContextMessage {
            role: "user".to_string(),
            content: vec![ContextContent {
                kind: "input_text".to_string(),
                text: truncate_chars(text, MAX_CONTEXT_CHARS_PER_TURN),
            }],
        })
        .collect()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => s[..byte_idx].to_string(),
        None => s.to_string(),
    }
}

/// Thread-safe bounded ring buffer of recent confirmed utterances with TTL
/// expiry for `input.context` enhancement.
pub struct RecentUtteranceMemory {
    max_items: usize,
    ttl: Duration,
    entries: Mutex<VecDeque<(Instant, String)>>,
}

impl RecentUtteranceMemory {
    pub fn new(max_items: usize, ttl: Duration) -> Self {
        Self {
            max_items,
            ttl,
            entries: Mutex::new(VecDeque::new()),
        }
    }

    pub fn push(&self, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() || self.max_items == 0 {
            return;
        }
        let now = Instant::now();
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        prune_expired(&mut guard, now, self.ttl);
        guard.push_back((now, trimmed.to_string()));
        while guard.len() > self.max_items {
            guard.pop_front();
        }
    }

    pub fn snapshot(&self) -> Vec<String> {
        let now = Instant::now();
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        prune_expired(&mut guard, now, self.ttl);
        guard.iter().map(|(_, text)| text.clone()).collect()
    }

    pub fn clear(&self) {
        let mut guard = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.clear();
    }
}

fn prune_expired(entries: &mut VecDeque<(Instant, String)>, now: Instant, ttl: Duration) {
    while let Some((ts, _)) = entries.front() {
        if now.saturating_duration_since(*ts) >= ttl {
            entries.pop_front();
        } else {
            break;
        }
    }
}

/// Process-local ring buffer of recent confirmed remote ASR utterances (3 turns, 5 min TTL).
pub fn recent_remote_utterance_memory() -> &'static RecentUtteranceMemory {
    static MEMORY: OnceLock<RecentUtteranceMemory> = OnceLock::new();
    MEMORY.get_or_init(|| {
        RecentUtteranceMemory::new(DEFAULT_RECENT_UTTERANCE_CAP, DEFAULT_RECENT_UTTERANCE_TTL)
    })
}

fn normalize_ws_url(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("WebSocket URL is empty");
    }
    let with_scheme = if trimmed.starts_with("wss://") || trimmed.starts_with("ws://") {
        trimmed.to_string()
    } else if let Some(rest) = trimmed.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if let Some(rest) = trimmed.strip_prefix("http://") {
        format!("ws://{rest}")
    } else {
        format!("wss://{trimmed}")
    };

    let scheme_end = with_scheme.find("://").map(|i| i + 3).unwrap_or(0);
    let rest = &with_scheme[scheme_end..];
    if !rest.contains('/') {
        Ok(format!("{with_scheme}/api-ws/v1/inference"))
    } else if rest.ends_with('/') && rest.matches('/').count() == 1 {
        Ok(format!("{with_scheme}api-ws/v1/inference"))
    } else {
        Ok(with_scheme)
    }
}

/// Convert mono 16 kHz `f32` samples (`[-1.0, 1.0]`) to little-endian 16-bit PCM bytes.
pub fn f32_to_pcm16le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        let value = (clamped * i16::MAX as f32).round() as i16;
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// Accumulates committed sentences + live tentative suffix from `result-generated` events.
#[derive(Default, Debug)]
pub struct TranscriptAccumulator {
    committed: String,
    tentative: String,
    detected_language: Option<String>,
}

impl TranscriptAccumulator {
    pub fn apply(&mut self, sentence: &ServerSentence) -> bool {
        if sentence.heartbeat.unwrap_or(false) {
            return false;
        }

        if let Some(lang) = sentence
            .language
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("unknown"))
        {
            self.detected_language = Some(lang.to_string());
        }

        let prev_committed_len = self.committed.len();
        let prev_tentative = self.tentative.clone();

        if sentence.sentence_end.unwrap_or(false) {
            let finalized = sentence.text.trim();
            if !finalized.is_empty() {
                append_segment(&mut self.committed, finalized);
            }
            self.tentative = sentence
                .stash
                .as_ref()
                .map(|s| s.text.trim().to_string())
                .unwrap_or_default();
        } else {
            self.tentative = sentence.text.clone();
        }

        self.committed.len() != prev_committed_len || self.tentative != prev_tentative
    }

    pub fn snapshot(&self) -> RemoteStreamSnapshot {
        RemoteStreamSnapshot {
            committed: self.committed.clone(),
            tentative: self.tentative.clone(),
        }
    }

    pub fn full_text(&self) -> String {
        let mut combined = self.committed.clone();
        let tail = self.tentative.trim();
        if !tail.is_empty() {
            append_segment(&mut combined, tail);
        }
        combined
    }

    pub fn detected_language(&self) -> Option<String> {
        self.detected_language.clone()
    }
}

fn append_segment(dst: &mut String, segment: &str) {
    if segment.is_empty() {
        return;
    }
    if dst.is_empty() {
        dst.push_str(segment);
        return;
    }
    let needs_space = dst
        .chars()
        .last()
        .zip(segment.chars().next())
        .map(|(a, b)| a.is_ascii_alphanumeric() && b.is_ascii_alphanumeric())
        .unwrap_or(false);
    if needs_space {
        dst.push(' ');
    }
    dst.push_str(segment);
}

#[derive(Serialize)]
struct ClientEvent<P> {
    header: ClientHeader,
    payload: P,
}

#[derive(Serialize)]
struct ClientHeader {
    action: &'static str,
    task_id: String,
    streaming: &'static str,
}

#[derive(Serialize)]
struct RunTaskPayload {
    task_group: &'static str,
    task: &'static str,
    function: &'static str,
    model: String,
    parameters: RunTaskParameters,
    input: serde_json::Value,
}

#[derive(Serialize)]
struct RunTaskParameters {
    format: &'static str,
    sample_rate: u32,
    intermediate_result_enabled: bool,
    disfluency_removal_enabled: bool,
    heartbeat: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    language_hints: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vocabulary: Option<BTreeMap<String, u8>>,
}

#[derive(Serialize)]
struct FinishTaskPayload {
    input: serde_json::Value,
}

#[derive(Deserialize, Debug)]
struct ServerEvent {
    header: ServerHeader,
    #[serde(default)]
    payload: Option<ServerPayload>,
}

#[derive(Deserialize, Debug)]
struct ServerHeader {
    event: String,
    #[serde(default)]
    error_code: Option<String>,
    #[serde(default)]
    error_message: Option<String>,
}

#[derive(Deserialize, Debug)]
struct ServerPayload {
    #[serde(default)]
    output: Option<ServerOutput>,
    #[serde(default)]
    usage: Option<ServerUsage>,
}

#[derive(Deserialize, Debug)]
struct ServerOutput {
    #[serde(default)]
    sentence: Option<ServerSentence>,
}

#[derive(Deserialize, Debug, Default)]
pub struct ServerSentence {
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub sentence_end: Option<bool>,
    #[serde(default)]
    pub heartbeat: Option<bool>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub stash: Option<ServerStash>,
}

#[derive(Deserialize, Debug, Default)]
pub struct ServerStash {
    #[serde(default)]
    pub text: String,
}

#[derive(Deserialize, Debug)]
struct ServerUsage {
    #[serde(default)]
    duration: Option<u64>,
}

enum SessionCmd {
    Feed(Vec<f32>),
    Finalize {
        timeout: Duration,
        reply: std_mpsc::Sender<Result<RemoteTranscriptionResult>>,
    },
    Cancel,
}

#[derive(Clone, PartialEq, Eq)]
struct PoolKey {
    ws_url: String,
    api_key: String,
    workspace_id: Option<String>,
}

struct CachedWsConn {
    key: PoolKey,
    sink: WsWriter,
    source: WsReader,
    last_used: Instant,
    ttl: Duration,
}

type EarlyResultSlot = Arc<Mutex<Option<Result<RemoteTranscriptionResult>>>>;

enum WorkerCmd {
    RunSession {
        ws_url: String,
        config: QwenAudio4Config,
        rx: mpsc::UnboundedReceiver<SessionCmd>,
        early_result: EarlyResultSlot,
        on_snapshot: Arc<dyn Fn(RemoteStreamSnapshot) + Send + Sync>,
    },
    ClearPool {
        ack: std_mpsc::Sender<()>,
    },
}

struct QwenWsWorker {
    cmd_tx: mpsc::UnboundedSender<WorkerCmd>,
}

impl QwenWsWorker {
    fn global() -> Result<&'static Self> {
        static WORKER: OnceLock<Result<QwenWsWorker, String>> = OnceLock::new();
        let entry = WORKER.get_or_init(|| Self::spawn().map_err(|e| e.to_string()));
        match entry {
            Ok(worker) => Ok(worker),
            Err(msg) => Err(anyhow!("{msg}")),
        }
    }

    fn spawn() -> Result<Self> {
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<WorkerCmd>();
        std::thread::Builder::new()
            .name("qwen-audio-4-ws-worker".to_string())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        warn!("Qwen-Audio-4: failed to build tokio runtime: {e}");
                        return;
                    }
                };
                rt.block_on(async move {
                    let mut cached: Option<CachedWsConn> = None;
                    loop {
                        let idle_deadline = cached
                            .as_ref()
                            .and_then(|c| c.last_used.checked_add(c.ttl))
                            .map(tokio::time::Instant::from_std);

                        tokio::select! {
                            _ = async {
                                if let Some(deadline) = idle_deadline {
                                    tokio::time::sleep_until(deadline).await;
                                } else {
                                    std::future::pending::<()>().await;
                                }
                            } => {
                                if let Some(mut stale) = cached.take() {
                                    debug!("Qwen-Audio-4: closing idle cached WebSocket connection");
                                    close_ws_with_timeout(&mut stale.sink).await;
                                }
                            }
                            cmd = cmd_rx.recv() => {
                                match cmd {
                                    Some(WorkerCmd::RunSession {
                                        ws_url,
                                        config,
                                        rx,
                                        early_result,
                                        on_snapshot,
                                    }) => {
                                        cached = run_ws_session(
                                            ws_url,
                                            config,
                                            rx,
                                            early_result,
                                            on_snapshot,
                                            cached,
                                        )
                                        .await;
                                    }
                                    Some(WorkerCmd::ClearPool { ack }) => {
                                        if let Some(mut old) = cached.take() {
                                            close_ws_with_timeout(&mut old.sink).await;
                                        }
                                        let _ = ack.send(());
                                    }
                                    None => {
                                        if let Some(mut old) = cached.take() {
                                            close_ws_with_timeout(&mut old.sink).await;
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                    }
                });
            })
            .context("failed to spawn qwen-audio-4-ws worker thread")?;

        Ok(Self { cmd_tx })
    }
}

/// Active background WebSocket session for `qwen-audio-4-asr-streaming`.
pub struct QwenAudio4Session {
    tx: mpsc::UnboundedSender<SessionCmd>,
    early_result: EarlyResultSlot,
}

impl QwenAudio4Session {
    pub fn start<F>(config: QwenAudio4Config, on_snapshot: F) -> Result<Self>
    where
        F: Fn(RemoteStreamSnapshot) + Send + Sync + 'static,
    {
        let ws_url = config.resolve_ws_url()?;
        let worker = QwenWsWorker::global()?;
        let (tx, rx) = mpsc::unbounded_channel();
        let early_result: EarlyResultSlot = Arc::new(Mutex::new(None));
        let on_snapshot: Arc<dyn Fn(RemoteStreamSnapshot) + Send + Sync> = Arc::new(on_snapshot);

        worker
            .cmd_tx
            .send(WorkerCmd::RunSession {
                ws_url,
                config,
                rx,
                early_result: Arc::clone(&early_result),
                on_snapshot,
            })
            .map_err(|_| anyhow!("Qwen-Audio-4 WebSocket worker stopped unexpectedly"))?;

        Ok(Self { tx, early_result })
    }

    /// Synchronously close and clear any cached idle WebSocket connection.
    pub fn clear_connection_pool() {
        if let Ok(worker) = QwenWsWorker::global() {
            let (ack_tx, ack_rx) = std_mpsc::channel();
            if worker
                .cmd_tx
                .send(WorkerCmd::ClearPool { ack: ack_tx })
                .is_ok()
            {
                let _ = ack_rx.recv_timeout(Duration::from_secs(3));
            }
        }
    }

    pub fn feed(&self, pcm_f32: Vec<f32>) {
        let _ = self.tx.send(SessionCmd::Feed(pcm_f32));
    }

    fn take_early_result(&self) -> Option<Result<RemoteTranscriptionResult>> {
        self.early_result
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
    }

    pub fn finish(self, timeout: Duration) -> Result<RemoteTranscriptionResult> {
        if let Some(early) = self.take_early_result() {
            return early;
        }
        let (reply_tx, reply_rx) = std_mpsc::channel();
        if self
            .tx
            .send(SessionCmd::Finalize {
                timeout,
                reply: reply_tx,
            })
            .is_err()
        {
            return self
                .take_early_result()
                .unwrap_or_else(|| Err(anyhow!("Qwen-Audio-4 session ended unexpectedly")));
        }
        match reply_rx.recv_timeout(timeout + Duration::from_secs(5)) {
            Ok(res) => res,
            Err(std_mpsc::RecvTimeoutError::Disconnected) => self
                .take_early_result()
                .unwrap_or_else(|| Err(anyhow!("Qwen-Audio-4 session ended unexpectedly"))),
            Err(std_mpsc::RecvTimeoutError::Timeout) => Err(anyhow!(
                "Timed out waiting for Qwen-Audio-4 transcription finalize"
            )),
        }
    }

    pub fn cancel(self) {
        let _ = self.tx.send(SessionCmd::Cancel);
    }
}

/// Transcribe a complete 16 kHz mono `f32` clip over the same streaming WS API
/// (used for batch fallback, file transcription, or history re-transcription).
pub fn transcribe_batch(
    config: QwenAudio4Config,
    audio: &[f32],
) -> Result<RemoteTranscriptionResult> {
    let session = QwenAudio4Session::start(config, |_| {})?;
    session.feed(audio.to_vec());
    session.finish(DEFAULT_FINISH_TIMEOUT)
}

async fn dial_qwen_ws(ws_url: &str, config: &QwenAudio4Config) -> Result<(WsWriter, WsReader)> {
    let auth_value = format!("Bearer {}", config.api_key);
    let ua_value = format!("pony-speak/{}", env!("CARGO_PKG_VERSION"));
    let mut headers: Vec<(&str, &str)> = vec![
        ("Authorization", auth_value.as_str()),
        ("User-Agent", ua_value.as_str()),
    ];
    if let Some(ws_id) = config.workspace_id.as_deref().filter(|s| !s.is_empty()) {
        headers.push(("X-DashScope-WorkSpace", ws_id));
    }

    match tokio::time::timeout(TASK_STARTED_TIMEOUT, connect_ws(ws_url, &headers)).await {
        Ok(Ok(pair)) => Ok(pair),
        Ok(Err(e)) => Err(anyhow!("Qwen-Audio-4 WebSocket connect failed: {e}")),
        Err(_) => Err(anyhow!("Qwen-Audio-4 WebSocket connect timed out")),
    }
}

fn build_run_task_json(config: &QwenAudio4Config, task_id: &str) -> Result<String> {
    let context_msgs = build_context_messages(&config.context_utterances);
    let input = if context_msgs.is_empty() {
        serde_json::json!({})
    } else {
        serde_json::json!({ "context": context_msgs })
    };

    let run_task = ClientEvent {
        header: ClientHeader {
            action: "run-task",
            task_id: task_id.to_string(),
            streaming: "duplex",
        },
        payload: RunTaskPayload {
            task_group: "audio",
            task: "asr",
            function: "recognition",
            model: config.model.clone(),
            parameters: RunTaskParameters {
                format: "pcm",
                sample_rate: SAMPLE_RATE_HZ,
                intermediate_result_enabled: true,
                disfluency_removal_enabled: config.disfluency_removal_enabled,
                heartbeat: true,
                language_hints: config.language_hint.clone().map(|l| vec![l]),
                vocabulary: config.vocabulary.clone(),
            },
            input,
        },
    };

    serde_json::to_string(&run_task).context("Failed to serialize run-task")
}

enum StartOutcome {
    Started {
        task_id: String,
    },
    /// Cached connection was closed/errored before `task-started`; safe to retry once on a fresh socket.
    StaleSocket(String),
    Cancelled,
    Failed(anyhow::Error),
}

async fn send_run_task_and_await_started(
    ws_sink: &mut WsWriter,
    ws_source: &mut WsReader,
    config: &QwenAudio4Config,
    is_reused: bool,
    rx: &mut mpsc::UnboundedReceiver<SessionCmd>,
    pending_pcm: &mut Vec<u8>,
    finalize_req: &mut Option<(
        Duration,
        std_mpsc::Sender<Result<RemoteTranscriptionResult>>,
    )>,
) -> StartOutcome {
    let task_id = Uuid::new_v4().to_string();
    let run_task_json = match build_run_task_json(config, &task_id) {
        Ok(s) => s,
        Err(e) => return StartOutcome::Failed(e),
    };

    if let Err(e) = ws_sink.send_text(&run_task_json).await {
        if is_reused {
            return StartOutcome::StaleSocket(format!("send run-task on reused WS failed: {e}"));
        }
        return StartOutcome::Failed(anyhow!("Failed to send run-task: {e}"));
    }

    let start_deadline = tokio::time::Instant::now() + TASK_STARTED_TIMEOUT;
    loop {
        tokio::select! {
            _ = tokio::time::sleep_until(start_deadline) => {
                return StartOutcome::Failed(anyhow!("Timed out waiting for Qwen-Audio-4 task-started"));
            }
            cmd = rx.recv() => {
                match cmd {
                    Some(SessionCmd::Feed(pcm)) => {
                        pending_pcm.extend_from_slice(&f32_to_pcm16le(&pcm));
                    }
                    Some(SessionCmd::Finalize { timeout, reply }) => {
                        *finalize_req = Some((timeout, reply));
                    }
                    Some(SessionCmd::Cancel) | None => {
                        return StartOutcome::Cancelled;
                    }
                }
            }
            msg = ws_source.next_message() => {
                match msg {
                    Ok(Some(WsMessage::Text(text))) => {
                        match serde_json::from_str::<ServerEvent>(&text) {
                            Ok(ev) if ev.header.event == "task-started" => {
                                return StartOutcome::Started { task_id };
                            }
                            Ok(ev) if ev.header.event == "task-failed" => {
                                let code = ev.header.error_code.unwrap_or_default();
                                let detail = ev.header.error_message.unwrap_or_else(|| "unknown error".into());
                                return StartOutcome::Failed(anyhow!("Qwen-Audio-4 task-failed ({code}): {detail}"));
                            }
                            Ok(ev) => {
                                debug!("Qwen-Audio-4 event before task-started: {}", ev.header.event);
                            }
                            Err(e) => {
                                warn!("Qwen-Audio-4 malformed JSON before task-started: {e}");
                            }
                        }
                    }
                    Ok(Some(WsMessage::Ping(payload))) => {
                        let _ = ws_sink.send_pong(&payload).await;
                    }
                    Ok(Some(WsMessage::Close)) | Ok(None) => {
                        if is_reused {
                            return StartOutcome::StaleSocket("cached WS closed before task-started".into());
                        }
                        return StartOutcome::Failed(anyhow!("Qwen-Audio-4 WS closed before task-started"));
                    }
                    Err(e) => {
                        if is_reused {
                            return StartOutcome::StaleSocket(format!("cached WS error before task-started: {e}"));
                        }
                        return StartOutcome::Failed(anyhow!("Qwen-Audio-4 WS error before task-started: {e}"));
                    }
                    _ => {}
                }
            }
        }
    }
}

async fn close_ws_with_timeout(sink: &mut WsWriter) {
    let _ = tokio::time::timeout(WS_CLOSE_TIMEOUT, sink.close()).await;
}

async fn run_ws_session(
    ws_url: String,
    config: QwenAudio4Config,
    mut rx: mpsc::UnboundedReceiver<SessionCmd>,
    early_result: EarlyResultSlot,
    on_snapshot: Arc<dyn Fn(RemoteStreamSnapshot) + Send + Sync>,
    mut cached_conn: Option<CachedWsConn>,
) -> Option<CachedWsConn> {
    if rx.is_closed() {
        return cached_conn;
    }

    let session_started = Instant::now();
    let mut pending_pcm: Vec<u8> = Vec::new();
    let mut finalize_req: Option<(
        Duration,
        std_mpsc::Sender<Result<RemoteTranscriptionResult>>,
    )> = None;

    let pool_key = PoolKey {
        ws_url: ws_url.clone(),
        api_key: config.api_key.clone(),
        workspace_id: config.workspace_id.clone(),
    };

    let (mut ws_sink, mut ws_source, mut reused_connection, mut connect_ms) =
        match cached_conn.take() {
            Some(c) if c.key == pool_key && c.last_used.elapsed() < config.idle_reuse_ttl => {
                debug!(
                    "Qwen-Audio-4 reusing cached WS connection (idle={}ms)",
                    c.last_used.elapsed().as_millis()
                );
                (c.sink, c.source, true, 0u64)
            }
            Some(mut old) => {
                close_ws_with_timeout(&mut old.sink).await;
                let dial_started = Instant::now();
                match dial_qwen_ws(&ws_url, &config).await {
                    Ok((sink, source)) => {
                        let ms = dial_started.elapsed().as_millis() as u64;
                        info!(
                            "Qwen-Audio-4 WS connected in {}ms (model='{}', region='{}')",
                            ms, config.model, config.region
                        );
                        (sink, source, false, ms)
                    }
                    Err(e) => {
                        deliver_result(finalize_req, &early_result, Err(e));
                        return None;
                    }
                }
            }
            None => {
                let dial_started = Instant::now();
                match dial_qwen_ws(&ws_url, &config).await {
                    Ok((sink, source)) => {
                        let ms = dial_started.elapsed().as_millis() as u64;
                        info!(
                            "Qwen-Audio-4 WS connected in {}ms (model='{}', region='{}')",
                            ms, config.model, config.region
                        );
                        (sink, source, false, ms)
                    }
                    Err(e) => {
                        deliver_result(finalize_req, &early_result, Err(e));
                        return None;
                    }
                }
            }
        };

    // Phase 1: send `run-task` and wait for `task-started`. If a reused connection
    // was closed by the peer while idle, transparently retry once on a fresh socket.
    let task_id = match send_run_task_and_await_started(
        &mut ws_sink,
        &mut ws_source,
        &config,
        reused_connection,
        &mut rx,
        &mut pending_pcm,
        &mut finalize_req,
    )
    .await
    {
        StartOutcome::Started { task_id } => task_id,
        StartOutcome::StaleSocket(reason) => {
            debug!("Qwen-Audio-4 {reason}; redialing fresh WS connection");
            close_ws_with_timeout(&mut ws_sink).await;
            let dial_started = Instant::now();
            match dial_qwen_ws(&ws_url, &config).await {
                Ok((sink, source)) => {
                    ws_sink = sink;
                    ws_source = source;
                    reused_connection = false;
                    connect_ms = dial_started.elapsed().as_millis() as u64;
                    info!(
                        "Qwen-Audio-4 WS reconnected in {}ms (model='{}', region='{}')",
                        connect_ms, config.model, config.region
                    );
                }
                Err(e) => {
                    deliver_result(finalize_req, &early_result, Err(e));
                    return None;
                }
            }
            match send_run_task_and_await_started(
                &mut ws_sink,
                &mut ws_source,
                &config,
                false,
                &mut rx,
                &mut pending_pcm,
                &mut finalize_req,
            )
            .await
            {
                StartOutcome::Started { task_id } => task_id,
                StartOutcome::Cancelled => {
                    close_ws_with_timeout(&mut ws_sink).await;
                    return None;
                }
                StartOutcome::Failed(e) => {
                    close_ws_with_timeout(&mut ws_sink).await;
                    deliver_result(finalize_req, &early_result, Err(e));
                    return None;
                }
                StartOutcome::StaleSocket(reason) => {
                    close_ws_with_timeout(&mut ws_sink).await;
                    deliver_result(
                        finalize_req,
                        &early_result,
                        Err(anyhow!(
                            "Qwen-Audio-4 fresh WS closed before task-started: {reason}"
                        )),
                    );
                    return None;
                }
            }
        }
        StartOutcome::Cancelled => {
            close_ws_with_timeout(&mut ws_sink).await;
            return None;
        }
        StartOutcome::Failed(e) => {
            close_ws_with_timeout(&mut ws_sink).await;
            deliver_result(finalize_req, &early_result, Err(e));
            return None;
        }
    };

    let mut accumulator = TranscriptAccumulator::default();
    let mut first_audio_sent: Option<Instant> = None;
    let mut first_partial_ms: Option<u64> = None;
    let mut billed_duration_secs: Option<u64> = None;
    let mut finish_sent = false;
    let mut finalize_started: Option<Instant> = None;

    if !pending_pcm.is_empty() {
        if first_audio_sent.is_none() {
            first_audio_sent = Some(Instant::now());
        }
        if let Err(e) = send_pcm_chunks(&mut ws_sink, &mut pending_pcm, false).await {
            close_ws_with_timeout(&mut ws_sink).await;
            deliver_result(
                finalize_req,
                &early_result,
                Err(anyhow!("Failed to send buffered audio: {e}")),
            );
            return None;
        }
    }

    if finalize_req.is_some() {
        if let Err(e) = flush_and_finish(&mut ws_sink, &mut pending_pcm, &task_id).await {
            close_ws_with_timeout(&mut ws_sink).await;
            deliver_result(finalize_req, &early_result, Err(e));
            return None;
        }
        finish_sent = true;
        finalize_started = Some(Instant::now());
    }

    // Phase 2: full-duplex audio streaming & result reading until `task-finished`.
    loop {
        let finish_deadline = finalize_started.and_then(|started| {
            let timeout = finalize_req
                .as_ref()
                .map(|(t, _)| *t)
                .unwrap_or(DEFAULT_FINISH_TIMEOUT);
            started
                .checked_add(timeout)
                .map(tokio::time::Instant::from_std)
        });

        tokio::select! {
            _ = async {
                if let Some(deadline) = finish_deadline {
                    tokio::time::sleep_until(deadline).await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {
                warn!("Qwen-Audio-4 timed out waiting for task-finished; returning accumulated text and discarding connection");
                let result = build_result(
                    &accumulator,
                    reused_connection,
                    connect_ms,
                    first_partial_ms,
                    finalize_started,
                    session_started,
                    billed_duration_secs,
                );
                close_ws_with_timeout(&mut ws_sink).await;
                deliver_result(finalize_req, &early_result, Ok(result));
                return None;
            }
            cmd = rx.recv() => {
                match cmd {
                    Some(SessionCmd::Feed(pcm)) => {
                        if finish_sent {
                            continue;
                        }
                        if first_audio_sent.is_none() && !pcm.is_empty() {
                            first_audio_sent = Some(Instant::now());
                        }
                        pending_pcm.extend_from_slice(&f32_to_pcm16le(&pcm));
                        if let Err(e) = send_pcm_chunks(&mut ws_sink, &mut pending_pcm, false).await {
                            close_ws_with_timeout(&mut ws_sink).await;
                            deliver_result(finalize_req, &early_result, Err(anyhow!("Failed to send audio chunk: {e}")));
                            return None;
                        }
                    }
                    Some(SessionCmd::Finalize { timeout, reply }) => {
                        if finish_sent {
                            continue;
                        }
                        finalize_req = Some((timeout, reply));
                        if let Err(e) = flush_and_finish(&mut ws_sink, &mut pending_pcm, &task_id).await {
                            close_ws_with_timeout(&mut ws_sink).await;
                            deliver_result(finalize_req, &early_result, Err(e));
                            return None;
                        }
                        finish_sent = true;
                        finalize_started = Some(Instant::now());
                    }
                    Some(SessionCmd::Cancel) | None => {
                        close_ws_with_timeout(&mut ws_sink).await;
                        return None;
                    }
                }
            }
            msg = ws_source.next_message() => {
                match msg {
                    Ok(Some(WsMessage::Text(text))) => {
                        let ev: ServerEvent = match serde_json::from_str(&text) {
                            Ok(ev) => ev,
                            Err(e) => {
                                warn!("Qwen-Audio-4 failed to parse server event: {e}");
                                continue;
                            }
                        };
                        if let Some(usage) = ev.payload.as_ref().and_then(|p| p.usage.as_ref()) {
                            if usage.duration.is_some() {
                                billed_duration_secs = usage.duration;
                            }
                        }
                        match ev.header.event.as_str() {
                            "result-generated" => {
                                if let Some(sentence) = ev
                                    .payload
                                    .as_ref()
                                    .and_then(|p| p.output.as_ref())
                                    .and_then(|o| o.sentence.as_ref())
                                {
                                    if accumulator.apply(sentence) {
                                        let snap = accumulator.snapshot();
                                        if first_partial_ms.is_none()
                                            && (!snap.committed.is_empty() || !snap.tentative.is_empty())
                                        {
                                            if let Some(t0) = first_audio_sent {
                                                first_partial_ms = Some(t0.elapsed().as_millis() as u64);
                                            }
                                        }
                                        on_snapshot(snap);
                                    }
                                }
                            }
                            "task-finished" => {
                                let result = build_result(
                                    &accumulator,
                                    reused_connection,
                                    connect_ms,
                                    first_partial_ms,
                                    finalize_started,
                                    session_started,
                                    billed_duration_secs,
                                );
                                info!(
                                    "Qwen-Audio-4 finished: reused_conn={} connect={}ms first_partial={:?}ms finalize={}ms total={}ms billed_s={:?}",
                                    result.reused_connection,
                                    result.connect_ms,
                                    result.first_partial_ms,
                                    result.finalize_ms,
                                    result.total_ms,
                                    result.billed_duration_secs
                                );
                                deliver_result(finalize_req, &early_result, Ok(result));
                                return Some(CachedWsConn {
                                    key: pool_key,
                                    sink: ws_sink,
                                    source: ws_source,
                                    last_used: Instant::now(),
                                    ttl: config.idle_reuse_ttl,
                                });
                            }
                            "task-failed" => {
                                let code = ev.header.error_code.unwrap_or_default();
                                let detail = ev.header.error_message.unwrap_or_else(|| "unknown error".into());
                                close_ws_with_timeout(&mut ws_sink).await;
                                deliver_result(
                                    finalize_req,
                                    &early_result,
                                    Err(anyhow!("Qwen-Audio-4 task-failed ({code}): {detail}")),
                                );
                                return None;
                            }
                            other => {
                                debug!("Qwen-Audio-4 ignored event: {other}");
                            }
                        }
                    }
                    Ok(Some(WsMessage::Ping(payload))) => {
                        let _ = ws_sink.send_pong(&payload).await;
                    }
                    Ok(Some(WsMessage::Close)) | Ok(None) => {
                        let result = build_result(
                            &accumulator,
                            reused_connection,
                            connect_ms,
                            first_partial_ms,
                            finalize_started,
                            session_started,
                            billed_duration_secs,
                        );
                        deliver_result(finalize_req, &early_result, Ok(result));
                        return None;
                    }
                    Err(e) => {
                        close_ws_with_timeout(&mut ws_sink).await;
                        deliver_result(
                            finalize_req,
                            &early_result,
                            Err(anyhow!("Qwen-Audio-4 WS read error: {e}")),
                        );
                        return None;
                    }
                    _ => {}
                }
            }
        }
    }
}

async fn send_pcm_chunks(sink: &mut WsWriter, buf: &mut Vec<u8>, flush_tail: bool) -> Result<()> {
    while buf.len() >= CHUNK_BYTES {
        let chunk: Vec<u8> = buf.drain(..CHUNK_BYTES).collect();
        sink.send_binary(&chunk).await?;
    }
    if flush_tail && !buf.is_empty() {
        let tail = std::mem::take(buf);
        sink.send_binary(&tail).await?;
    }
    Ok(())
}

async fn flush_and_finish(sink: &mut WsWriter, buf: &mut Vec<u8>, task_id: &str) -> Result<()> {
    send_pcm_chunks(sink, buf, true)
        .await
        .context("failed to flush trailing PCM audio")?;
    let finish_task = ClientEvent {
        header: ClientHeader {
            action: "finish-task",
            task_id: task_id.to_string(),
            streaming: "duplex",
        },
        payload: FinishTaskPayload {
            input: serde_json::json!({}),
        },
    };
    let json = serde_json::to_string(&finish_task)?;
    sink.send_text(&json)
        .await
        .context("failed to send finish-task")?;
    Ok(())
}

fn build_result(
    acc: &TranscriptAccumulator,
    reused_connection: bool,
    connect_ms: u64,
    first_partial_ms: Option<u64>,
    finalize_started: Option<Instant>,
    session_started: Instant,
    billed_duration_secs: Option<u64>,
) -> RemoteTranscriptionResult {
    RemoteTranscriptionResult {
        text: acc.full_text(),
        language: acc.detected_language(),
        reused_connection,
        connect_ms,
        first_partial_ms,
        finalize_ms: finalize_started
            .map(|t| t.elapsed().as_millis() as u64)
            .unwrap_or(0),
        total_ms: session_started.elapsed().as_millis() as u64,
        billed_duration_secs,
    }
}

fn deliver_result(
    finalize_req: Option<(
        Duration,
        std_mpsc::Sender<Result<RemoteTranscriptionResult>>,
    )>,
    early_result: &EarlyResultSlot,
    result: Result<RemoteTranscriptionResult>,
) {
    if let Some((_, reply)) = finalize_req {
        let _ = reply.send(result);
        return;
    }
    if let Err(ref err) = result {
        warn!("Qwen-Audio-4 session ended before finalize: {err}");
    }
    let mut slot = early_result
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if slot.is_none() {
        *slot = Some(result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_workspace_and_default_ws_urls() {
        let cfg = QwenAudio4Config {
            api_key: "sk-test".into(),
            workspace_id: Some("ws-123".into()),
            region: "beijing".into(),
            custom_url: None,
            model: DEFAULT_QWEN_AUDIO_4_MODEL.into(),
            language_hint: None,
            disfluency_removal_enabled: false,
            vocabulary: None,
            context_utterances: Vec::new(),
            idle_reuse_ttl: DEFAULT_WS_IDLE_TTL,
        };
        assert_eq!(
            cfg.resolve_ws_url().unwrap(),
            "wss://ws-123.cn-beijing.maas.aliyuncs.com/api-ws/v1/inference"
        );

        let sg = QwenAudio4Config {
            region: "singapore".into(),
            ..cfg.clone()
        };
        assert_eq!(
            sg.resolve_ws_url().unwrap(),
            "wss://ws-123.ap-southeast-1.maas.aliyuncs.com/api-ws/v1/inference"
        );

        let no_ws = QwenAudio4Config {
            workspace_id: None,
            ..cfg.clone()
        };
        assert_eq!(
            no_ws.resolve_ws_url().unwrap(),
            "wss://dashscope.aliyuncs.com/api-ws/v1/inference"
        );

        let custom = QwenAudio4Config {
            region: "custom".into(),
            custom_url: Some("https://proxy.example.com".into()),
            ..cfg
        };
        assert_eq!(
            custom.resolve_ws_url().unwrap(),
            "wss://proxy.example.com/api-ws/v1/inference"
        );
    }

    #[test]
    fn accumulator_handles_partial_final_stash_and_heartbeat() {
        let mut acc = TranscriptAccumulator::default();

        assert!(!acc.apply(&ServerSentence {
            text: String::new(),
            sentence_end: Some(false),
            heartbeat: Some(true),
            language: None,
            stash: None,
        }));

        assert!(acc.apply(&ServerSentence {
            text: "你好".into(),
            sentence_end: Some(false),
            heartbeat: None,
            language: None,
            stash: None,
        }));
        assert_eq!(acc.snapshot().committed, "");
        assert_eq!(acc.snapshot().tentative, "你好");

        assert!(acc.apply(&ServerSentence {
            text: "你好，世界。".into(),
            sentence_end: Some(true),
            heartbeat: None,
            language: Some("zh".into()),
            stash: Some(ServerStash {
                text: "第二句".into(),
            }),
        }));
        assert_eq!(acc.snapshot().committed, "你好，世界。");
        assert_eq!(acc.snapshot().tentative, "第二句");
        assert_eq!(acc.detected_language().as_deref(), Some("zh"));
        assert_eq!(acc.full_text(), "你好，世界。第二句");
    }

    #[test]
    fn pcm16_conversion_clamps_and_encodes_le() {
        let bytes = f32_to_pcm16le(&[-2.0, 0.0, 1.0, 2.0]);
        assert_eq!(bytes.len(), 8);
        let s0 = i16::from_le_bytes([bytes[0], bytes[1]]);
        let s1 = i16::from_le_bytes([bytes[2], bytes[3]]);
        let s2 = i16::from_le_bytes([bytes[4], bytes[5]]);
        let s3 = i16::from_le_bytes([bytes[6], bytes[7]]);
        assert_eq!(s0, -32767);
        assert_eq!(s1, 0);
        assert_eq!(s2, 32767);
        assert_eq!(s3, 32767);
    }
}
