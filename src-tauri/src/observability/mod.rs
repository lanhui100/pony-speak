//! Observability façade for optional OTLP trace reporting (Tempo + Langfuse semantic rail).
//!
//! Disabled by default: when `trace_reporting_enabled` is `false`, no `TracerProvider`
//! is created, no spans are allocated, and zero network requests are made.

pub mod config;
pub mod provider;
pub mod span;

pub use config::{resolve_config, OtelConfig};
pub use provider::{init, is_enabled, set_enabled, set_runtime_handle, shutdown};
pub use span::{
    compute_polish_outcome_metrics, gen_ai_system_for_provider, AudioPipelineMetrics,
    ContextMetrics, DecisionSpan, DictationTrace, LlmChatSpan, LlmUsage, NearFieldMetrics,
    PasteCommitSpan, PolishOutcomeMetrics, PreviewMetrics, PreviewSpan, TranscriptionMetadata,
    TranscriptionSpan, TriggerMode, TurnDetectMetrics, TurnDetectSpan, VoiceprintMetrics,
    VoiceprintSpan,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{PostProcessApiFormat, PostProcessProvider};
    use opentelemetry::trace::FutureExt as _;
    use std::sync::{Arc, Mutex, OnceLock};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// Serialize tests that mutate the global OTLP provider slot.
    fn global_test_lock() -> &'static tokio::sync::Mutex<()> {
        static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
    }

    async fn spawn_mock_otlp_server() -> (String, Arc<Mutex<Vec<Vec<u8>>>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let payloads: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let payloads_clone = Arc::clone(&payloads);

        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let payloads_inner = Arc::clone(&payloads_clone);
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    // Read HTTP headers first to find Content-Length.
                    let header_end = loop {
                        let Ok(n) = stream.read(&mut tmp).await else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos + 4;
                        }
                    };
                    let header_str = String::from_utf8_lossy(&buf[..header_end]);
                    let content_length: usize = header_str
                        .lines()
                        .find_map(|line| {
                            let (k, v) = line.split_once(':')?;
                            if k.eq_ignore_ascii_case("content-length") {
                                v.trim().parse().ok()
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);

                    while buf.len() < header_end + content_length {
                        let Ok(n) = stream.read(&mut tmp).await else {
                            break;
                        };
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                    }

                    let body = buf[header_end..].to_vec();
                    if let Ok(mut guard) = payloads_inner.lock() {
                        guard.push(body);
                    }

                    let resp =
                        "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
                    let _ = stream.write_all(resp.as_bytes()).await;
                });
            }
        });

        (format!("http://{addr}/v1/traces"), payloads)
    }

    async fn spawn_mock_llm_server(body: String) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        tokio::spawn(async move {
            if let Ok((mut stream, _)) = listener.accept().await {
                let mut req = [0u8; 4096];
                let _ = stream.read(&mut req).await;
                let _ = stream.write_all(response.as_bytes()).await;
            }
        });
        format!("http://{addr}/v1")
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn enabled_exports_dictation_asr_and_llm_spans_without_secrets_or_transcript() {
        let _guard = global_test_lock().lock().await;
        let (otlp_endpoint, payloads) = spawn_mock_otlp_server().await;

        provider::apply_config(Some(OtelConfig {
            endpoint: otlp_endpoint,
            bearer_token: None,
            is_loopback: true,
            environment: "development".to_string(),
            sample_ratio: 1.0,
        }));
        assert!(is_enabled());

        let llm_body = r#"{
            "choices": [{"message": {"content": "Cleaned output text"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 42, "completion_tokens": 17}
        }"#
        .to_string();
        let llm_base_url = spawn_mock_llm_server(llm_body).await;
        let test_provider = PostProcessProvider {
            id: "openai".to_string(),
            label: "OpenAI".to_string(),
            base_url: llm_base_url,
            allow_base_url_edit: true,
            models_endpoint: None,
            supports_structured_output: false,
            api_format: PostProcessApiFormat::OpenAi,
        };

        let secret_api_key = concat!("sk-", "test-only-fixture-12345");
        let secret_transcript = "TOP_SECRET_DICTATION_TEXT_DO_NOT_LEAK";

        let trace = DictationTrace::start("session-test-001");
        {
            let mut asr_span = TranscriptionSpan::start(trace.context());
            asr_span.record_metadata(&TranscriptionMetadata {
                model: Some("whisper-large-v3-turbo".to_string()),
                backend: Some("vulkan".to_string()),
                device: Some("Test GPU".to_string()),
                on_gpu: Some(true),
                audio_duration_ms: 3200,
                rtf: 0.25,
                language: Some("zh".to_string()),
                chunk_count: Some(1),
                vad_filtered: true,
                live_decode: false,
            });
        }
        {
            let mut preview_span = PreviewSpan::start(trace.context());
            preview_span.record(&PreviewMetrics {
                trigger: "first",
                audio_ms: 1000,
                rtf: 0.3,
                rollback_chars: 0,
                total_chars: 12,
            });
        }
        {
            let mut turn_span = TurnDetectSpan::start(trace.context());
            turn_span.record(&TurnDetectMetrics {
                silence_ms: 600,
                window_ms: 4000,
                complete_prob: 0.92,
                complete: true,
            });
        }
        {
            let mut paste_span = PasteCommitSpan::start(trace.context());
            paste_span.record(Some(true), false);
        }

        let llm_fut = crate::llm_client::send_chat_completion(
            &test_provider,
            secret_api_key.to_string(),
            "gpt-4o-mini",
            secret_transcript.to_string(),
            false,
        );
        let llm_res = if let Some(cx) = trace.context() {
            llm_fut.with_context(cx.clone()).await
        } else {
            llm_fut.await
        };
        assert_eq!(llm_res.unwrap().as_deref(), Some("Cleaned output text"));

        trace.record_near_field(&NearFieldMetrics {
            enabled: true,
            baseline_rms: 0.06,
            energy_ratio_db: Some(-1.5),
            rejected_frames: 4,
            acoustic_penalty_db: 1.2,
            rejection_reason: Some("severe_far_field_energy"),
        });
        trace.record_audio_pipeline(&AudioPipelineMetrics {
            noise_suppression_enabled: true,
            denoiser_requested: "auto",
            denoiser_backend: "rnnoise",
            spectral_suppressor_active: true,
            clean_mic_bypass_active: true,
            near_field_mode: "auto",
            vad_enabled: true,
            vad_backend: "silero",
            voiceprint_enabled: false,
            ambient_regime: "noisy",
            ambient_noise_floor_dbfs: -32.4,
            noise_attenuation_db: Some(12.8),
            denoiser_ms: 9,
            hold_capped_count: 1,
            prefill_trimmed_ms: 320,
        });
        trace.record_outcome("typed", true, false);
        trace.finish();

        provider::force_flush_for_test();
        tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        shutdown();

        let captured = payloads.lock().unwrap();
        assert!(
            !captured.is_empty(),
            "expected at least one OTLP export payload"
        );

        let combined: Vec<u8> = captured.iter().flatten().copied().collect();
        let text_lossy = String::from_utf8_lossy(&combined);

        // Verify resource & span names + Langfuse / GenAI attributes are present in OTLP payload
        assert!(text_lossy.contains("pony-speak"), "missing service name");
        assert!(
            text_lossy.contains("pony.app.name"),
            "missing pony.app.name"
        );
        assert!(
            text_lossy.contains("client.service.name"),
            "missing client.service.name"
        );
        assert!(text_lossy.contains("dictation"), "missing dictation span");
        assert!(
            text_lossy.contains("transcription.local"),
            "missing transcription.local span"
        );
        assert!(
            text_lossy.contains("pony.asr.backend"),
            "missing pony.asr.backend"
        );
        assert!(
            text_lossy.contains("pony.asr.on_gpu"),
            "missing pony.asr.on_gpu"
        );
        assert!(
            text_lossy.contains("transcription.preview"),
            "missing transcription.preview span"
        );
        assert!(
            text_lossy.contains("turn.detect"),
            "missing turn.detect span"
        );
        assert!(
            text_lossy.contains("paste.commit"),
            "missing paste.commit span"
        );
        assert!(text_lossy.contains("llm.chat"), "missing llm.chat span");
        assert!(
            text_lossy.contains("gen_ai.usage.input_tokens"),
            "missing gen_ai.usage.input_tokens"
        );
        assert!(
            text_lossy.contains("gen_ai.usage.output_tokens"),
            "missing gen_ai.usage.output_tokens"
        );
        assert!(
            text_lossy.contains("langfuse.observation.type"),
            "missing langfuse.observation.type"
        );
        assert!(
            text_lossy.contains("pony.llm.screenshot_sent"),
            "missing pony.llm.screenshot_sent"
        );
        for key in [
            "pony.audio.noise_suppression_enabled",
            "pony.audio.denoiser_requested",
            "pony.audio.denoiser_backend",
            "pony.audio.spectral_suppressor_active",
            "pony.audio.clean_mic_bypass_active",
            "pony.audio.near_field_mode",
            "pony.audio.vad_enabled",
            "pony.audio.vad_backend",
            "pony.audio.voiceprint_enabled",
            "pony.audio.ambient_regime",
            "pony.audio.ambient_noise_floor_dbfs",
            "pony.audio.noise_attenuation_db",
            "pony.audio.denoiser_ms",
            "pony.audio.hold_capped_count",
            "pony.audio.prefill_trimmed_ms",
        ] {
            assert!(
                text_lossy.contains(key),
                "missing {key} in exported OTLP payload"
            );
        }
        assert!(
            text_lossy.contains("pony.llm.vision_fallback"),
            "missing pony.llm.vision_fallback"
        );
        assert!(
            text_lossy.contains("pony.near_field.enabled"),
            "missing pony.near_field.enabled"
        );
        assert!(
            text_lossy.contains("pony.near_field.baseline_rms"),
            "missing pony.near_field.baseline_rms"
        );
        assert!(
            text_lossy.contains("pony.near_field.energy_ratio_db"),
            "missing pony.near_field.energy_ratio_db"
        );
        assert!(
            text_lossy.contains("pony.near_field.rejected_frames"),
            "missing pony.near_field.rejected_frames"
        );
        assert!(
            text_lossy.contains("pony.near_field.acoustic_penalty_db"),
            "missing pony.near_field.acoustic_penalty_db"
        );
        assert!(
            text_lossy.contains("pony.near_field.rejection_reason"),
            "missing pony.near_field.rejection_reason"
        );
        assert!(
            text_lossy.contains("severe_far_field_energy"),
            "missing rejection_reason value"
        );

        // Privacy assertions: never leak API keys or dictation text
        assert!(
            !text_lossy.contains(secret_api_key),
            "OTLP payload must never contain API keys"
        );
        assert!(
            !text_lossy.contains(secret_transcript),
            "OTLP payload must never contain dictation transcript text"
        );
        assert!(
            !text_lossy.contains("Cleaned output text"),
            "OTLP payload must never contain LLM output text by default"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn disabled_sends_zero_otlp_requests() {
        let _guard = global_test_lock().lock().await;
        let (_otlp_endpoint, payloads) = spawn_mock_otlp_server().await;

        provider::apply_config(None);
        assert!(!is_enabled());

        let trace = DictationTrace::start("session-disabled");
        assert!(trace.context().is_none());
        let mut asr_span = TranscriptionSpan::start(trace.context());
        asr_span.record_metadata(&TranscriptionMetadata::default());
        drop(asr_span);
        trace.record_outcome("typed", false, false);
        trace.finish();

        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert!(
            payloads.lock().unwrap().is_empty(),
            "disabled observability must send zero requests"
        );
    }

    #[test]
    fn compute_polish_outcome_metrics_captures_edits_and_guard_rejections() {
        let noop = compute_polish_outcome_metrics("今天天气不错", "今天天气不错", "none");
        assert!(!noop.text_changed);
        assert_eq!(noop.edit_distance, 0);
        assert!((noop.normalized_edit_distance - 0.0).abs() < 1e-6);
        assert!((noop.length_ratio - 1.0).abs() < 1e-6);
        assert_eq!(noop.guard_reject_reason, "none");

        // Same char length with homophone fixed -> text_changed = true, edit_distance == 1
        let fixed = compute_polish_outcome_metrics("打开流览器吧", "打开浏览器吧", "none");
        assert!(fixed.text_changed);
        assert_eq!(fixed.output_chars, 6);
        assert_eq!(fixed.edit_distance, 1);
        assert!((fixed.length_ratio - 1.0).abs() < 1e-6);

        // Expansion rejection
        let rejected = compute_polish_outcome_metrics(
            "你好世界",
            "你好世界这是一段很长的扩写",
            "length_too_long",
        );
        assert!(rejected.text_changed);
        assert!(rejected.length_ratio > 2.0);
        assert_eq!(rejected.guard_reject_reason, "length_too_long");

        // Empty / whitespace edge cases
        let both_empty = compute_polish_outcome_metrics("", "   ", "empty_output");
        assert!(!both_empty.text_changed);
        assert_eq!(both_empty.output_chars, 0);
        assert_eq!(both_empty.edit_distance, 0);
        assert!((both_empty.length_ratio - 1.0).abs() < 1e-6);

        let cleared = compute_polish_outcome_metrics("测试文本", "   ", "empty_output");
        assert!(cleared.text_changed);
        assert_eq!(cleared.output_chars, 0);
        assert_eq!(cleared.edit_distance, 4);
        assert!((cleared.length_ratio - 0.0).abs() < 1e-6);

        // Tail-only edit beyond 512 chars still reports exact edit_distance == 1
        let long_prefix = "测".repeat(600);
        let long_draft = format!("{long_prefix}错字");
        let long_out = format!("{long_prefix}正字");
        let tail_edit = compute_polish_outcome_metrics(&long_draft, &long_out, "none");
        assert!(tail_edit.text_changed);
        assert_eq!(tail_edit.edit_distance, 1);
    }
}
