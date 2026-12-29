use crate::observability::config::{resolve_config, OtelConfig};
use crate::observability::span::{
    ATTR_CLIENT_SERVICE_NAME, ATTR_DEPLOYMENT_ENVIRONMENT, ATTR_LANGFUSE_RELEASE,
    ATTR_PONY_APP_NAME, SERVICE_NAME,
};
use async_trait::async_trait;
use flate2::write::GzEncoder;
use flate2::Compression;
use log::{debug, warn};
use opentelemetry::trace::TracerProvider as _;
use opentelemetry::KeyValue;
use opentelemetry_http::{Bytes, HttpClient, HttpError, Request, Response};
use opentelemetry_otlp::{SpanExporter, WithExportConfig, WithHttpConfig};
use opentelemetry_sdk::trace::{
    BatchConfigBuilder, BatchSpanProcessor, Sampler, SdkTracerProvider,
};
use opentelemetry_sdk::Resource;
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, OnceLock, RwLock};
use std::time::Duration;

const EXPORT_TIMEOUT: Duration = Duration::from_secs(5);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(2);
const BATCH_MAX_QUEUE_SIZE: usize = 256;
const BATCH_MAX_EXPORT_SIZE: usize = 32;
const BATCH_SCHEDULED_DELAY: Duration = Duration::from_secs(2);

static ENABLED: AtomicBool = AtomicBool::new(false);

struct ActiveProvider {
    provider: SdkTracerProvider,
    config: OtelConfig,
}

fn provider_slot() -> &'static RwLock<Option<ActiveProvider>> {
    static SLOT: OnceLock<RwLock<Option<ActiveProvider>>> = OnceLock::new();
    SLOT.get_or_init(|| RwLock::new(None))
}

fn runtime_handle_slot() -> &'static RwLock<Option<tokio::runtime::Handle>> {
    static HANDLE: OnceLock<RwLock<Option<tokio::runtime::Handle>>> = OnceLock::new();
    HANDLE.get_or_init(|| RwLock::new(None))
}

/// Inject the host application's Tokio runtime handle so OTLP export reuses
/// the caller's runtime instead of spawning a private runtime inside the library.
pub fn set_runtime_handle(handle: tokio::runtime::Handle) {
    if let Ok(mut slot) = runtime_handle_slot().write() {
        *slot = Some(handle);
    }
}

fn resolve_runtime_handle() -> Option<tokio::runtime::Handle> {
    if let Ok(slot) = runtime_handle_slot().read() {
        if let Some(handle) = slot.as_ref() {
            return Some(handle.clone());
        }
    }
    tokio::runtime::Handle::try_current().ok()
}

#[derive(Debug)]
struct GzipAwareHttpClient {
    client: reqwest::Client,
    compress_gzip: bool,
    runtime_handle: tokio::runtime::Handle,
}

impl GzipAwareHttpClient {
    fn new(is_loopback: bool) -> Result<Self, String> {
        let mut builder = reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(EXPORT_TIMEOUT)
            .pool_idle_timeout(Duration::from_secs(30))
            .user_agent(format!("PonySpeak/{}", env!("CARGO_PKG_VERSION")));
        if is_loopback {
            builder = builder.no_proxy();
        }
        let client = builder
            .build()
            .map_err(|e| format!("Failed to build OTLP HTTP client: {e}"))?;
        let runtime_handle = resolve_runtime_handle().ok_or_else(|| {
            "No Tokio runtime handle available for OTLP HTTP client; call observability::set_runtime_handle first".to_string()
        })?;
        Ok(Self {
            client,
            compress_gzip: !is_loopback,
            runtime_handle,
        })
    }
}

#[async_trait]
impl HttpClient for GzipAwareHttpClient {
    async fn send_bytes(&self, request: Request<Bytes>) -> Result<Response<Bytes>, HttpError> {
        let client = self.client.clone();
        let compress_gzip = self.compress_gzip;
        let fut = async move {
            let (parts, body) = request.into_parts();
            let url = parts.uri.to_string();

            let (payload, is_gzipped) = if compress_gzip && !body.is_empty() {
                let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
                encoder.write_all(&body)?;
                let compressed = encoder.finish()?;
                (Bytes::from(compressed), true)
            } else {
                (body, false)
            };

            let mut req_builder = client.post(&url);
            for (name, value) in &parts.headers {
                req_builder = req_builder.header(name.as_str(), value.as_bytes());
            }
            if is_gzipped {
                req_builder = req_builder.header("content-encoding", "gzip");
            }

            let resp = req_builder.body(payload).send().await?;
            let status = resp.status();
            let resp_headers = resp.headers().clone();
            let resp_bytes = resp.bytes().await?;

            let mut builder = Response::builder().status(status.as_u16());
            for (name, value) in &resp_headers {
                builder = builder.header(name.as_str(), value.as_bytes());
            }
            Ok(builder.body(resp_bytes)?)
        };

        if tokio::runtime::Handle::try_current().is_ok() {
            fut.await
        } else {
            self.runtime_handle
                .spawn(fut)
                .await
                .map_err(|e| Box::new(e) as HttpError)?
        }
    }
}

fn build_provider(config: &OtelConfig) -> Result<SdkTracerProvider, String> {
    let http_client = GzipAwareHttpClient::new(config.is_loopback)?;

    let mut headers = HashMap::new();
    if let Some(auth) = config.authorization_header() {
        headers.insert("authorization".to_string(), auth);
    }

    let exporter = SpanExporter::builder()
        .with_http()
        .with_http_client(http_client)
        .with_endpoint(config.endpoint.clone())
        .with_headers(headers)
        .with_timeout(EXPORT_TIMEOUT)
        .build()
        .map_err(|e| format!("Failed to build OTLP span exporter: {e}"))?;

    let batch_config = BatchConfigBuilder::default()
        .with_max_queue_size(BATCH_MAX_QUEUE_SIZE)
        .with_max_export_batch_size(BATCH_MAX_EXPORT_SIZE)
        .with_scheduled_delay(BATCH_SCHEDULED_DELAY)
        .build();

    let processor = BatchSpanProcessor::builder(exporter)
        .with_batch_config(batch_config)
        .build();

    let version = env!("CARGO_PKG_VERSION").to_string();
    let resource = Resource::builder()
        .with_service_name(SERVICE_NAME)
        .with_attributes([
            KeyValue::new(ATTR_CLIENT_SERVICE_NAME, SERVICE_NAME),
            KeyValue::new(ATTR_PONY_APP_NAME, SERVICE_NAME),
            KeyValue::new("service.version", version.clone()),
            KeyValue::new(ATTR_LANGFUSE_RELEASE, version),
            KeyValue::new(ATTR_DEPLOYMENT_ENVIRONMENT, config.environment.clone()),
        ])
        .build();

    let sampler = if (config.sample_ratio - 1.0).abs() < f64::EPSILON {
        Sampler::AlwaysOn
    } else {
        Sampler::TraceIdRatioBased(config.sample_ratio)
    };

    Ok(SdkTracerProvider::builder()
        .with_span_processor(processor)
        .with_resource(resource)
        .with_sampler(sampler)
        .build())
}

fn shutdown_provider_bounded(provider: SdkTracerProvider) {
    let (tx, rx) = mpsc::channel();
    let spawn_res = std::thread::Builder::new()
        .name("otel-shutdown".into())
        .spawn(move || {
            let _ = provider.shutdown();
            let _ = tx.send(());
        });

    match spawn_res {
        Ok(_) => {
            if rx.recv_timeout(SHUTDOWN_TIMEOUT).is_err() {
                debug!(
                    "OTLP provider flush/shutdown exceeded {:?}; continuing exit",
                    SHUTDOWN_TIMEOUT
                );
            }
        }
        Err(e) => {
            debug!("Failed to spawn OTLP shutdown thread: {e}");
        }
    }
}

/// Fast atomic check indicating whether trace reporting is currently active.
#[inline]
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Initialize observability from the persisted setting (typically at app startup).
pub fn init(trace_reporting_enabled: bool) {
    set_enabled(trace_reporting_enabled);
}

/// Dynamically enable or disable trace reporting at runtime without restarting.
pub fn set_enabled(trace_reporting_enabled: bool) {
    let desired = resolve_config(trace_reporting_enabled);
    apply_config(desired);
}

/// Apply an explicit resolved config (also used by unit tests).
pub(crate) fn apply_config(desired: Option<OtelConfig>) {
    let previous = match desired {
        None => {
            ENABLED.store(false, Ordering::Relaxed);
            let Ok(mut slot) = provider_slot().write() else {
                return;
            };
            slot.take()
        }
        Some(cfg) => {
            if let Ok(slot) = provider_slot().read() {
                if slot.as_ref().is_some_and(|active| active.config == cfg) {
                    ENABLED.store(true, Ordering::Relaxed);
                    return;
                }
            }
            match build_provider(&cfg) {
                Ok(provider) => {
                    debug!(
                        "Initialized OTLP trace provider (loopback={}, env={})",
                        cfg.is_loopback, cfg.environment
                    );
                    let Ok(mut slot) = provider_slot().write() else {
                        let _ = provider.shutdown();
                        return;
                    };
                    let old = slot.replace(ActiveProvider {
                        provider,
                        config: cfg,
                    });
                    ENABLED.store(true, Ordering::Relaxed);
                    old
                }
                Err(e) => {
                    warn!("Failed to initialize OTLP trace provider (silently disabled): {e}");
                    ENABLED.store(false, Ordering::Relaxed);
                    let Ok(mut slot) = provider_slot().write() else {
                        return;
                    };
                    slot.take()
                }
            }
        }
    };

    if let Some(old) = previous {
        std::thread::Builder::new()
            .name("otel-disable-flush".into())
            .spawn(move || {
                let _ = old.provider.shutdown();
            })
            .ok();
    }
}

/// Flush pending spans and shut down the active provider with a hard ≤2s timeout.
pub fn shutdown() {
    ENABLED.store(false, Ordering::Relaxed);
    let active = provider_slot()
        .write()
        .ok()
        .and_then(|mut slot| slot.take());

    if let Some(active) = active {
        shutdown_provider_bounded(active.provider);
    }
}

/// Force-flush the active provider (primarily for tests).
#[cfg(test)]
pub(crate) fn force_flush_for_test() {
    if let Ok(slot) = provider_slot().read() {
        if let Some(active) = slot.as_ref() {
            let _ = active.provider.force_flush();
        }
    }
}

/// Execute `f` with the active OTLP tracer if trace reporting is enabled.
/// Zero lock acquisition and zero allocation when disabled.
pub(crate) fn with_tracer<F, R>(f: F) -> Option<R>
where
    F: FnOnce(opentelemetry_sdk::trace::SdkTracer) -> R,
{
    if !is_enabled() {
        return None;
    }
    let slot = provider_slot().read().ok()?;
    let active = slot.as_ref()?;
    Some(f(active.provider.tracer(SERVICE_NAME)))
}
