//! Release manifest (`latest.json`) fetch for the in-app update check.
//!
//! GitHub serves release assets without `Access-Control-Allow-Origin`, so the
//! webview cannot `fetch()` the manifest directly; the download also has to go
//! through Rust to reuse the updater's endpoint and proxy handling. Transient
//! failures are retried here because a single proxy hiccup used to surface as a
//! user-visible update check error.

use std::time::Duration;

use tauri::AppHandle;

/// Per-attempt timeout covering both the request and the body read.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(8);
/// Total attempts for a manifest fetch.
const MAX_ATTEMPTS: u32 = 3;
/// Base backoff between attempts; grows linearly.
const RETRY_DELAY: Duration = Duration::from_millis(400);

/// Failure carrying an error code the frontend maps onto its update-check
/// error codes, plus whether another attempt could plausibly succeed.
struct FetchFailure {
    code: &'static str,
    detail: String,
    retryable: bool,
}

impl FetchFailure {
    fn into_message(self) -> String {
        format!("{}: {}", self.code, self.detail)
    }
}

fn manifest_endpoints(app: &AppHandle) -> Result<Vec<String>, FetchFailure> {
    let endpoints = app
        .config()
        .plugins
        .0
        .get("updater")
        .and_then(|updater| updater.get("endpoints"))
        .and_then(|endpoints| endpoints.as_array())
        .map(|endpoints| {
            endpoints
                .iter()
                .filter_map(|endpoint| endpoint.as_str())
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    if endpoints.is_empty() {
        return Err(FetchFailure {
            code: "malformed",
            detail: "updater endpoint is not configured".to_string(),
            retryable: false,
        });
    }

    Ok(endpoints)
}

fn classify_status(status: reqwest::StatusCode) -> FetchFailure {
    let code = if status == reqwest::StatusCode::NOT_FOUND {
        "unpublished"
    } else if status == reqwest::StatusCode::FORBIDDEN
        || status == reqwest::StatusCode::TOO_MANY_REQUESTS
    {
        "rate-limited"
    } else {
        "http-error"
    };
    FetchFailure {
        code,
        detail: format!("unexpected status {}", status.as_u16()),
        retryable: status.is_server_error(),
    }
}

fn classify_send_error(error: reqwest::Error) -> FetchFailure {
    if error.is_timeout() {
        FetchFailure {
            code: "timeout",
            detail: error.to_string(),
            retryable: true,
        }
    } else {
        FetchFailure {
            code: "network",
            detail: error.to_string(),
            retryable: true,
        }
    }
}

async fn fetch_once(client: &reqwest::Client, url: &str) -> Result<String, FetchFailure> {
    let response = client
        .get(url)
        .header(reqwest::header::ACCEPT, "application/json")
        .send()
        .await
        .map_err(classify_send_error)?;

    if !response.status().is_success() {
        return Err(classify_status(response.status()));
    }

    response.text().await.map_err(classify_send_error)
}

/// Fetch the raw updater manifest (`latest.json`), trying the configured
/// endpoints in order (mirror first, release host as fallback).
///
/// The body is returned unparsed; the frontend validates it as untrusted input.
/// Errors use the `code: detail` shape, where `code` is one of `unpublished`,
/// `rate-limited`, `http-error`, `timeout`, `network` or `malformed`.
#[tauri::command]
#[specta::specta]
pub async fn fetch_latest_release_manifest(app: AppHandle) -> Result<String, String> {
    let endpoints = manifest_endpoints(&app).map_err(FetchFailure::into_message)?;
    let client = reqwest::Client::builder()
        .connect_timeout(REQUEST_TIMEOUT)
        .timeout(REQUEST_TIMEOUT)
        .build()
        .map_err(|error| {
            FetchFailure {
                code: "network",
                detail: error.to_string(),
                retryable: false,
            }
            .into_message()
        })?;

    let mut last_failure = None;
    for url in &endpoints {
        match fetch_with_retry(&client, url).await {
            Ok(body) => return Ok(body),
            Err(failure) => {
                log::debug!(
                    "update manifest endpoint {} failed ({})",
                    url,
                    failure.detail
                );
                last_failure = Some(failure);
            }
        }
    }

    Err(match last_failure {
        Some(failure) => failure.into_message(),
        None => "malformed: updater endpoint is not configured".to_string(),
    })
}

async fn fetch_with_retry(client: &reqwest::Client, url: &str) -> Result<String, FetchFailure> {
    let mut attempt = 1;
    loop {
        match fetch_once(client, url).await {
            Ok(body) => return Ok(body),
            Err(failure) if failure.retryable && attempt < MAX_ATTEMPTS => {
                let delay = RETRY_DELAY * attempt;
                log::debug!(
                    "update manifest fetch attempt {} failed ({}) - retrying in {:?}",
                    attempt,
                    failure.detail,
                    delay
                );
                tokio::time::sleep(delay).await;
                attempt += 1;
            }
            Err(failure) => return Err(failure),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retries_only_transient_failures() {
        let not_found = classify_status(reqwest::StatusCode::NOT_FOUND);
        assert_eq!(not_found.code, "unpublished");
        assert!(!not_found.retryable);

        let rate_limited = classify_status(reqwest::StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(rate_limited.code, "rate-limited");
        assert!(!rate_limited.retryable);

        let client_error = classify_status(reqwest::StatusCode::BAD_REQUEST);
        assert_eq!(client_error.code, "http-error");
        assert!(!client_error.retryable);

        let server_error = classify_status(reqwest::StatusCode::BAD_GATEWAY);
        assert_eq!(server_error.code, "http-error");
        assert!(server_error.retryable);
    }
}
