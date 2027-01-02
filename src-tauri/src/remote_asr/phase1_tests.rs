use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{oneshot, Mutex as AsyncMutex};

use crate::remote_asr::qwen_audio_4::{
    build_context_messages, build_instant_vocabulary, QwenAudio4Config, QwenAudio4Session,
    RecentUtteranceMemory, DEFAULT_HOTWORD_WEIGHT, DEFAULT_WS_IDLE_TTL, MAX_CONTEXT_CHARS_PER_TURN,
    MAX_CONTEXT_TURNS, MAX_INSTANT_VOCABULARY_TERMS,
};

/// Serializes WebSocket tests because QwenAudio4Session shares a process-global connection pool.
static WS_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_ws_tests() -> std::sync::MutexGuard<'static, ()> {
    WS_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn base_config(url: String) -> QwenAudio4Config {
    QwenAudio4Config {
        api_key: "test-api-key".to_string(),
        workspace_id: None,
        region: "custom".to_string(),
        custom_url: Some(url),
        model: "qwen-audio-4-asr-streaming".to_string(),
        language_hint: None,
        disfluency_removal_enabled: false,
        vocabulary: None,
        context_utterances: Vec::new(),
        idle_reuse_ttl: DEFAULT_WS_IDLE_TTL,
    }
}

#[derive(Clone, Debug)]
enum TaskOutcome {
    Success {
        text: String,
    },
    SuccessThenClose {
        text: String,
        closed_tx: Arc<AsyncMutex<Option<oneshot::Sender<()>>>>,
    },
    Fail {
        error_code: String,
        error_message: String,
    },
}

struct MockWsServer {
    url: String,
    accepted_conns: Arc<AtomicUsize>,
    run_tasks: Arc<Mutex<Vec<Value>>>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join_handle: Option<std::thread::JoinHandle<()>>,
}

impl MockWsServer {
    fn spawn(outcomes: Vec<TaskOutcome>) -> Self {
        let accepted_conns = Arc::new(AtomicUsize::new(0));
        let run_tasks = Arc::new(Mutex::new(Vec::new()));
        let (addr_tx, addr_rx) = std::sync::mpsc::channel();
        let (shutdown_tx, shutdown_rx) = oneshot::channel();

        let accepted_clone = Arc::clone(&accepted_conns);
        let run_tasks_clone = Arc::clone(&run_tasks);
        let outcomes_queue = Arc::new(AsyncMutex::new(std::collections::VecDeque::from(outcomes)));

        let join_handle = std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("failed to build mock WS tokio runtime");

            rt.block_on(async move {
                let listener = TcpListener::bind("127.0.0.1:0")
                    .await
                    .expect("failed to bind loopback listener");
                let addr = listener.local_addr().expect("failed to get local addr");
                addr_tx.send(addr).expect("failed to send server addr");

                let mut shutdown_rx = shutdown_rx;
                let mut conn_tasks = Vec::new();

                loop {
                    tokio::select! {
                        _ = &mut shutdown_rx => {
                            break;
                        }
                        res = listener.accept() => {
                            let Ok((stream, _)) = res else {
                                break;
                            };
                            accepted_clone.fetch_add(1, Ordering::SeqCst);
                            let run_tasks_conn = Arc::clone(&run_tasks_clone);
                            let outcomes_conn = Arc::clone(&outcomes_queue);
                            conn_tasks.push(tokio::spawn(async move {
                                let _ = handle_ws_connection(stream, run_tasks_conn, outcomes_conn).await;
                            }));
                        }
                    }
                }

                for handle in conn_tasks {
                    handle.abort();
                }
            });
        });

        let addr = addr_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("mock WS server did not report bound address");

        Self {
            url: format!("ws://{addr}/api-ws/v1/inference"),
            accepted_conns,
            run_tasks,
            shutdown_tx: Some(shutdown_tx),
            join_handle: Some(join_handle),
        }
    }

    fn accepted_count(&self) -> usize {
        self.accepted_conns.load(Ordering::SeqCst)
    }

    fn recorded_run_tasks(&self) -> Vec<Value> {
        self.run_tasks
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }
}

impl Drop for MockWsServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

async fn handle_ws_connection(
    mut stream: TcpStream,
    run_tasks: Arc<Mutex<Vec<Value>>>,
    outcomes: Arc<AsyncMutex<std::collections::VecDeque<TaskOutcome>>>,
) -> anyhow::Result<()> {
    // Minimal RFC 6455 server handshake (client checks HTTP 101, not Sec-WebSocket-Accept).
    let mut header_buf = Vec::with_capacity(1024);
    let mut tmp = [0u8; 256];
    let header_end = loop {
        let n = stream.read(&mut tmp).await?;
        if n == 0 {
            return Ok(());
        }
        header_buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = header_buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        if header_buf.len() > 16 * 1024 {
            anyhow::bail!("HTTP upgrade header exceeded limit");
        }
    };
    let mut leftover = header_buf.split_off(header_end);

    stream
        .write_all(
            b"HTTP/1.1 101 Switching Protocols\r\n\
              Upgrade: websocket\r\n\
              Connection: Upgrade\r\n\
              Sec-WebSocket-Accept: dummy\r\n\r\n",
        )
        .await?;
    stream.flush().await?;

    let mut active_task_id: Option<String> = None;
    let mut active_outcome: Option<TaskOutcome> = None;
    let mut frag_buf: Option<Vec<u8>> = None;

    loop {
        let frame = read_ws_frame(&mut stream, &mut leftover).await?;
        let Some((fin, opcode, payload)) = frame else {
            return Ok(());
        };

        let (eff_opcode, eff_payload) = match opcode {
            0x0 => {
                if let Some(mut acc) = frag_buf.take() {
                    acc.extend_from_slice(&payload);
                    if fin {
                        (0x1, acc)
                    } else {
                        frag_buf = Some(acc);
                        continue;
                    }
                } else {
                    continue;
                }
            }
            0x1 if !fin => {
                frag_buf = Some(payload);
                continue;
            }
            0x8 => {
                let _ = write_ws_frame(&mut stream, 0x88, &[]).await;
                let _ = stream.shutdown().await;
                return Ok(());
            }
            0x9 => {
                write_ws_frame(&mut stream, 0x8A, &payload).await?;
                continue;
            }
            0xA | 0x2 => continue,
            other => (other, payload),
        };

        if eff_opcode != 0x1 {
            continue;
        }

        let text = String::from_utf8(eff_payload)?;
        let msg: Value = serde_json::from_str(&text)?;
        let action = msg
            .pointer("/header/action")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let task_id = msg
            .pointer("/header/task_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();

        match action {
            "run-task" => {
                run_tasks
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push(msg.clone());

                let outcome =
                    outcomes
                        .lock()
                        .await
                        .pop_front()
                        .unwrap_or_else(|| TaskOutcome::Success {
                            text: String::new(),
                        });

                match &outcome {
                    TaskOutcome::Fail {
                        error_code,
                        error_message,
                    } => {
                        let failed = json!({
                            "header": {
                                "event": "task-failed",
                                "task_id": task_id,
                                "error_code": error_code,
                                "error_message": error_message
                            },
                            "payload": {}
                        });
                        write_ws_text(&mut stream, &failed).await?;
                        // Intentionally keep TCP connection open to verify client discards failed connections.
                        active_task_id = None;
                        active_outcome = None;
                    }
                    _ => {
                        let started = json!({
                            "header": {
                                "event": "task-started",
                                "task_id": task_id
                            },
                            "payload": {}
                        });
                        write_ws_text(&mut stream, &started).await?;
                        active_task_id = Some(task_id);
                        active_outcome = Some(outcome);
                    }
                }
            }
            "finish-task" => {
                let tid = active_task_id.take().unwrap_or(task_id);
                let Some(outcome) = active_outcome.take() else {
                    continue;
                };

                let (reply_text, close_signal) = match outcome {
                    TaskOutcome::Success { text } => (text, None),
                    TaskOutcome::SuccessThenClose { text, closed_tx } => (text, Some(closed_tx)),
                    TaskOutcome::Fail { .. } => continue,
                };

                let result = json!({
                    "header": {
                        "event": "result-generated",
                        "task_id": tid
                    },
                    "payload": {
                        "output": {
                            "sentence": {
                                "text": reply_text,
                                "sentence_end": true
                            }
                        }
                    }
                });
                write_ws_text(&mut stream, &result).await?;

                let finished = json!({
                    "header": {
                        "event": "task-finished",
                        "task_id": tid
                    },
                    "payload": {
                        "usage": {
                            "duration": 1
                        }
                    }
                });
                write_ws_text(&mut stream, &finished).await?;

                if let Some(closed_tx) = close_signal {
                    let _ = stream.shutdown().await;
                    drop(stream);
                    if let Some(tx) = closed_tx.lock().await.take() {
                        let _ = tx.send(());
                    }
                    return Ok(());
                }
            }
            _ => {}
        }
    }
}

async fn read_exact_buffered(
    stream: &mut TcpStream,
    leftover: &mut Vec<u8>,
    len: usize,
) -> anyhow::Result<Option<Vec<u8>>> {
    while leftover.len() < len {
        let mut buf = [0u8; 512];
        let n = stream.read(&mut buf).await?;
        if n == 0 {
            return Ok(None);
        }
        leftover.extend_from_slice(&buf[..n]);
    }
    let out = leftover.drain(..len).collect();
    Ok(Some(out))
}

async fn read_ws_frame(
    stream: &mut TcpStream,
    leftover: &mut Vec<u8>,
) -> anyhow::Result<Option<(bool, u8, Vec<u8>)>> {
    let Some(hdr) = read_exact_buffered(stream, leftover, 2).await? else {
        return Ok(None);
    };
    let fin = (hdr[0] & 0x80) != 0;
    let opcode = hdr[0] & 0x0F;
    let masked = (hdr[1] & 0x80) != 0;
    let len7 = (hdr[1] & 0x7F) as u64;

    let payload_len = match len7 {
        0..=125 => len7 as usize,
        126 => {
            let Some(ext) = read_exact_buffered(stream, leftover, 2).await? else {
                return Ok(None);
            };
            u16::from_be_bytes([ext[0], ext[1]]) as usize
        }
        _ => {
            let Some(ext) = read_exact_buffered(stream, leftover, 8).await? else {
                return Ok(None);
            };
            u64::from_be_bytes([
                ext[0], ext[1], ext[2], ext[3], ext[4], ext[5], ext[6], ext[7],
            ]) as usize
        }
    };

    let mask = if masked {
        let Some(m) = read_exact_buffered(stream, leftover, 4).await? else {
            return Ok(None);
        };
        Some([m[0], m[1], m[2], m[3]])
    } else {
        None
    };

    let Some(mut payload) = read_exact_buffered(stream, leftover, payload_len).await? else {
        return Ok(None);
    };
    if let Some(m) = mask {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= m[i % 4];
        }
    }

    Ok(Some((fin, opcode, payload)))
}

async fn write_ws_text(stream: &mut TcpStream, value: &Value) -> anyhow::Result<()> {
    let payload = serde_json::to_vec(value)?;
    write_ws_frame(stream, 0x81, &payload).await
}

async fn write_ws_frame(
    stream: &mut TcpStream,
    first_byte: u8,
    payload: &[u8],
) -> anyhow::Result<()> {
    let len = payload.len();
    let mut frame = Vec::with_capacity(len + 10);
    frame.push(first_byte);
    if len < 126 {
        frame.push(len as u8);
    } else if len <= u16::MAX as usize {
        frame.push(126);
        frame.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        frame.push(127);
        frame.extend_from_slice(&(len as u64).to_be_bytes());
    }
    frame.extend_from_slice(payload);
    stream.write_all(&frame).await?;
    stream.flush().await?;
    Ok(())
}

fn run_single_utterance(
    config: QwenAudio4Config,
) -> anyhow::Result<crate::remote_asr::RemoteTranscriptionResult> {
    let session = QwenAudio4Session::start(config, |_| {})?;
    session.feed(vec![0.0_f32; 160]);
    session.finish(Duration::from_secs(2))
}

#[test]
fn hotword_filtering_enforces_ascii_and_non_ascii_limits_and_dedup() {
    assert_eq!(build_instant_vocabulary(&[]), None);
    assert_eq!(
        build_instant_vocabulary(&["".to_string(), "   \t\n  ".to_string()]),
        None
    );

    let exact_15_non_ascii = "中".repeat(15);
    let spaced_15_non_ascii = "测 试".repeat(5); // 5 * 3 = 15 chars including spaces
    let too_long_16_non_ascii = "中".repeat(16);
    let valid_7_word_ascii = "one two three four five six seven".to_string();
    let invalid_8_word_ascii = "one two three four five six seven eight".to_string();

    let inputs = vec![
        "  祺元  ".to_string(),
        "祺元".to_string(),
        "EGFR抑制剂".to_string(),
        exact_15_non_ascii.clone(),
        spaced_15_non_ascii.clone(),
        too_long_16_non_ascii.clone(),
        valid_7_word_ascii.clone(),
        invalid_8_word_ascii.clone(),
        "".to_string(),
        "   ".to_string(),
    ];

    let vocab = build_instant_vocabulary(&inputs).expect("expected non-empty vocabulary");
    assert_eq!(vocab.len(), 5);
    assert_eq!(vocab.get("祺元"), Some(&DEFAULT_HOTWORD_WEIGHT));
    assert_eq!(vocab.get("EGFR抑制剂"), Some(&DEFAULT_HOTWORD_WEIGHT));
    assert_eq!(
        vocab.get(&exact_15_non_ascii),
        Some(&DEFAULT_HOTWORD_WEIGHT)
    );
    assert_eq!(
        vocab.get(&spaced_15_non_ascii),
        Some(&DEFAULT_HOTWORD_WEIGHT)
    );
    assert_eq!(
        vocab.get(&valid_7_word_ascii),
        Some(&DEFAULT_HOTWORD_WEIGHT)
    );
    assert!(!vocab.contains_key(&too_long_16_non_ascii));
    assert!(!vocab.contains_key(&invalid_8_word_ascii));
    assert!(vocab.values().all(|&w| w == 4));
}

#[test]
fn hotword_filtering_caps_at_2000_terms() {
    let inputs: Vec<String> = (0..2100).map(|i| format!("term_{i}")).collect();
    let vocab = build_instant_vocabulary(&inputs).expect("expected non-empty vocabulary");
    assert_eq!(vocab.len(), MAX_INSTANT_VOCABULARY_TERMS);
    assert_eq!(vocab.len(), 2000);
    assert!(vocab.values().all(|&w| w == DEFAULT_HOTWORD_WEIGHT));
}

#[test]
fn context_messages_enforce_turn_limit_and_utf8_char_truncation() {
    let long_zh = "汉".repeat(450);
    let utterances = vec![
        "u1".to_string(),
        "   ".to_string(),
        "u2".to_string(),
        "  u3  ".to_string(),
        "u4".to_string(),
        "".to_string(),
        "u5".to_string(),
        long_zh,
        "u7".to_string(),
    ];

    let msgs = build_context_messages(&utterances);
    assert_eq!(msgs.len(), MAX_CONTEXT_TURNS);
    assert_eq!(msgs.len(), 5);

    let expected_first = ["u3", "u4", "u5"];
    for (idx, exp) in expected_first.iter().enumerate() {
        assert_eq!(msgs[idx].role, "user");
        assert_eq!(msgs[idx].content.len(), 1);
        assert_eq!(msgs[idx].content[0].kind, "input_text");
        assert_eq!(msgs[idx].content[0].text, *exp);
    }

    assert_eq!(msgs[3].role, "user");
    assert_eq!(msgs[3].content.len(), 1);
    assert_eq!(msgs[3].content[0].kind, "input_text");
    assert_eq!(
        msgs[3].content[0].text.chars().count(),
        MAX_CONTEXT_CHARS_PER_TURN
    );
    assert_eq!(msgs[3].content[0].text, "汉".repeat(400));

    assert_eq!(msgs[4].role, "user");
    assert_eq!(msgs[4].content[0].kind, "input_text");
    assert_eq!(msgs[4].content[0].text, "u7");

    let serialized = serde_json::to_value(&msgs).expect("ContextMessage must serialize to JSON");
    assert_eq!(serialized[0]["role"], "user");
    assert_eq!(serialized[0]["content"][0]["type"], "input_text");
    assert!(serialized[0]["content"][0].get("kind").is_none());
}

#[test]
fn recent_utterance_memory_ring_eviction_and_ttl_expiry() {
    let mem = RecentUtteranceMemory::new(3, Duration::from_secs(60));
    mem.push("");
    mem.push("   ");
    mem.push("first");
    mem.push(" second ");
    mem.push("third");
    mem.push("fourth");
    assert_eq!(
        mem.snapshot(),
        vec![
            "second".to_string(),
            "third".to_string(),
            "fourth".to_string()
        ]
    );

    mem.clear();
    assert!(mem.snapshot().is_empty());

    let short_ttl = RecentUtteranceMemory::new(5, Duration::from_millis(40));
    short_ttl.push("ephemeral");
    assert_eq!(short_ttl.snapshot(), vec!["ephemeral".to_string()]);
    std::thread::sleep(Duration::from_millis(60));
    assert!(short_ttl.snapshot().is_empty());
}

#[test]
fn ws_serial_reuse_reuses_single_tcp_connection_and_sends_vocab_and_context() {
    let _guard = lock_ws_tests();
    QwenAudio4Session::clear_connection_pool();

    let server = MockWsServer::spawn(vec![
        TaskOutcome::Success {
            text: "第一句".to_string(),
        },
        TaskOutcome::Success {
            text: "第二句".to_string(),
        },
    ]);

    let mut vocab = BTreeMap::new();
    vocab.insert("祺元".to_string(), DEFAULT_HOTWORD_WEIGHT);

    let mut cfg1 = base_config(server.url.clone());
    cfg1.vocabulary = Some(vocab);
    cfg1.context_utterances = vec!["上文背景".to_string()];

    let res1 = run_single_utterance(cfg1).expect("session 1 should succeed");
    assert!(!res1.reused_connection);
    assert_eq!(res1.text, "第一句");
    assert_eq!(server.accepted_count(), 1);

    let cfg2 = base_config(server.url.clone());
    let res2 = run_single_utterance(cfg2).expect("session 2 should reuse connection");
    assert!(res2.reused_connection);
    assert_eq!(res2.connect_ms, 0);
    assert_eq!(res2.text, "第二句");
    assert_eq!(server.accepted_count(), 1);

    let run_tasks = server.recorded_run_tasks();
    assert_eq!(run_tasks.len(), 2);
    assert_eq!(
        run_tasks[0].pointer("/payload/parameters/vocabulary/祺元"),
        Some(&json!(4))
    );
    assert_eq!(
        run_tasks[0].pointer("/payload/input/context/0/content/0/text"),
        Some(&json!("上文背景"))
    );

    let task_id_1 = run_tasks[0]
        .pointer("/header/task_id")
        .and_then(Value::as_str)
        .expect("session 1 task_id missing");
    let task_id_2 = run_tasks[1]
        .pointer("/header/task_id")
        .and_then(Value::as_str)
        .expect("session 2 task_id missing");
    assert_ne!(task_id_1, task_id_2);
}

#[test]
fn ws_stale_cached_connection_retries_once_transparently() {
    let _guard = lock_ws_tests();
    QwenAudio4Session::clear_connection_pool();

    let (closed_tx, closed_rx) = oneshot::channel();
    let server = MockWsServer::spawn(vec![
        TaskOutcome::SuccessThenClose {
            text: "即将断开".to_string(),
            closed_tx: Arc::new(AsyncMutex::new(Some(closed_tx))),
        },
        TaskOutcome::Success {
            text: "重连成功".to_string(),
        },
    ]);

    let res1 = run_single_utterance(base_config(server.url.clone()))
        .expect("session 1 should succeed before server closes socket");
    assert!(!res1.reused_connection);
    assert_eq!(res1.text, "即将断开");

    let _ = closed_rx.blocking_recv();
    std::thread::sleep(Duration::from_millis(10));

    let res2 = run_single_utterance(base_config(server.url.clone()))
        .expect("session 2 should transparently reconnect and succeed");
    assert!(!res2.reused_connection);
    assert_eq!(res2.text, "重连成功");
    assert_eq!(server.accepted_count(), 2);
}

#[test]
fn ws_failed_task_discards_connection_from_pool() {
    let _guard = lock_ws_tests();
    QwenAudio4Session::clear_connection_pool();

    let server = MockWsServer::spawn(vec![
        TaskOutcome::Fail {
            error_code: "InvalidParameter".to_string(),
            error_message: "simulated failure".to_string(),
        },
        TaskOutcome::Success {
            text: "恢复成功".to_string(),
        },
    ]);

    let err = run_single_utterance(base_config(server.url.clone()))
        .expect_err("session 1 should return error on task-failed");
    assert!(err.to_string().contains("InvalidParameter"));
    assert_eq!(server.accepted_count(), 1);

    let res2 = run_single_utterance(base_config(server.url.clone()))
        .expect("session 2 should open fresh connection and succeed");
    assert!(!res2.reused_connection);
    assert_eq!(res2.text, "恢复成功");
    assert_eq!(server.accepted_count(), 2);
}

#[test]
fn ws_idle_ttl_expiry_opens_fresh_connection() {
    let _guard = lock_ws_tests();
    QwenAudio4Session::clear_connection_pool();

    let server = MockWsServer::spawn(vec![
        TaskOutcome::Success {
            text: "会话一".to_string(),
        },
        TaskOutcome::Success {
            text: "会话二".to_string(),
        },
    ]);

    let mut cfg1 = base_config(server.url.clone());
    cfg1.idle_reuse_ttl = Duration::from_millis(40);
    let res1 = run_single_utterance(cfg1).expect("session 1 should succeed");
    assert!(!res1.reused_connection);
    assert_eq!(server.accepted_count(), 1);

    std::thread::sleep(Duration::from_millis(60));

    let mut cfg2 = base_config(server.url.clone());
    cfg2.idle_reuse_ttl = Duration::from_millis(40);
    let res2 = run_single_utterance(cfg2).expect("session 2 should open fresh connection");
    assert!(!res2.reused_connection);
    assert_eq!(res2.text, "会话二");
    assert_eq!(server.accepted_count(), 2);
}
