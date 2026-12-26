use log::debug;

pub const DEFAULT_OTLP_ENDPOINT: &str = "https://otel.ponyjob.top";
pub const OTLP_TRACES_PATH: &str = "/v1/traces";

pub const ENV_OTLP_TRACES_ENDPOINT: &str = "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT";
pub const ENV_OTLP_ENDPOINT: &str = "OTEL_EXPORTER_OTLP_ENDPOINT";
pub const ENV_OTEL_TOKEN: &str = "PONY_OTEL_TOKEN";
pub const ENV_DEPLOYMENT_ENVIRONMENT: &str = "PONY_OTEL_ENVIRONMENT";

/// Build-time injected token for release packages (never persisted to settings.json).
const BUILD_OTEL_TOKEN: Option<&str> = option_env!("PONY_OTEL_BUILD_TOKEN");
/// Build-time injected endpoint override, if any.
const BUILD_OTEL_ENDPOINT: Option<&str> = option_env!("PONY_OTEL_BUILD_ENDPOINT");
/// Build-time injected deployment environment (`production` or `development`).
/// Never inferred from `debug_assertions` because local release builds are not production.
const BUILD_DEPLOYMENT_ENVIRONMENT: Option<&str> = option_env!("PONY_OTEL_ENVIRONMENT");

#[derive(Debug, Clone, PartialEq)]
pub struct OtelConfig {
    pub endpoint: String,
    pub bearer_token: Option<String>,
    pub is_loopback: bool,
    pub environment: String,
    pub sample_ratio: f64,
}

impl OtelConfig {
    /// Returns the `Authorization` header value (`Bearer <token>`) when a token is configured.
    pub fn authorization_header(&self) -> Option<String> {
        self.bearer_token
            .as_deref()
            .map(|token| format!("Bearer {token}"))
    }
}

/// Normalize an OTLP/HTTP trace endpoint so `/v1/traces` is appended when missing
/// and left unchanged when already present.
pub fn normalize_traces_endpoint(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Ok(mut parsed) = reqwest::Url::parse(trimmed) {
        let _ = parsed.set_username("");
        let _ = parsed.set_password(None);
        parsed.set_query(None);
        parsed.set_fragment(None);
        let path = parsed.path().trim_end_matches('/');
        let normalized_path = if path.ends_with(OTLP_TRACES_PATH) {
            path.to_string()
        } else {
            format!("{path}{OTLP_TRACES_PATH}")
        };
        parsed.set_path(&normalized_path);
        return parsed.to_string();
    }
    let fallback = trimmed.trim_end_matches('/');
    if fallback.ends_with(OTLP_TRACES_PATH) {
        fallback.to_string()
    } else {
        format!("{fallback}{OTLP_TRACES_PATH}")
    }
}

/// Strip an optional leading `Bearer ` prefix (case-insensitive) and whitespace.
pub fn normalize_bearer_token(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let stripped = if trimmed
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("bearer "))
    {
        trimmed[7..].trim()
    } else {
        trimmed
    };
    if stripped.is_empty() {
        None
    } else {
        Some(stripped.to_string())
    }
}

/// Whether the URL targets the local machine (loopback).
/// Loopback endpoints skip system proxy, send plaintext (no gzip) for mock assertions,
/// and do not require a bearer token.
pub fn is_loopback_endpoint(url: &str) -> bool {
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

fn non_empty_env(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// Resolve effective OTLP config from the user toggle, environment variables, and build-time defaults.
///
/// Returns `None` when:
/// - `trace_reporting_enabled` is `false` (strict zero-egress default), or
/// - the resolved endpoint is non-loopback and no bearer token is available (avoids 401 spam).
pub fn resolve_config(trace_reporting_enabled: bool) -> Option<OtelConfig> {
    resolve_config_with_inputs(
        trace_reporting_enabled,
        non_empty_env(ENV_OTLP_TRACES_ENDPOINT).as_deref(),
        non_empty_env(ENV_OTLP_ENDPOINT).as_deref(),
        non_empty_env(ENV_OTEL_TOKEN).as_deref(),
        non_empty_env(ENV_DEPLOYMENT_ENVIRONMENT).as_deref(),
        BUILD_OTEL_ENDPOINT,
        BUILD_OTEL_TOKEN,
        BUILD_DEPLOYMENT_ENVIRONMENT,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_config_with_inputs(
    trace_reporting_enabled: bool,
    env_traces_endpoint: Option<&str>,
    env_endpoint: Option<&str>,
    env_token: Option<&str>,
    env_deployment: Option<&str>,
    build_endpoint: Option<&str>,
    build_token: Option<&str>,
    build_deployment: Option<&str>,
) -> Option<OtelConfig> {
    if !trace_reporting_enabled {
        return None;
    }

    fn non_empty(v: Option<&str>) -> Option<&str> {
        v.map(str::trim).filter(|s| !s.is_empty())
    }

    let raw_endpoint = non_empty(env_traces_endpoint)
        .or_else(|| non_empty(env_endpoint))
        .or_else(|| non_empty(build_endpoint))
        .unwrap_or(DEFAULT_OTLP_ENDPOINT);

    let endpoint = normalize_traces_endpoint(raw_endpoint);
    let is_loopback = is_loopback_endpoint(&endpoint);

    let bearer_token = env_token
        .and_then(normalize_bearer_token)
        .or_else(|| build_token.and_then(normalize_bearer_token));

    if !is_loopback && bearer_token.is_none() {
        debug!(
            "Trace reporting enabled, but no OTLP bearer token is configured for remote endpoint; skipping export"
        );
        return None;
    }

    let environment = non_empty(env_deployment)
        .or_else(|| non_empty(build_deployment))
        .unwrap_or("development")
        .to_string();

    Some(OtelConfig {
        endpoint,
        bearer_token,
        is_loopback,
        environment,
        sample_ratio: 1.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_setting_always_returns_none() {
        let cfg = resolve_config_with_inputs(
            false,
            Some("http://127.0.0.1:4318"),
            None,
            Some("tok"),
            Some("production"),
            None,
            None,
            None,
        );
        assert!(cfg.is_none());
    }

    #[test]
    fn endpoint_normalization_is_idempotent() {
        assert_eq!(
            normalize_traces_endpoint("https://otel.ponyjob.top"),
            "https://otel.ponyjob.top/v1/traces"
        );
        assert_eq!(
            normalize_traces_endpoint("https://otel.ponyjob.top/"),
            "https://otel.ponyjob.top/v1/traces"
        );
        assert_eq!(
            normalize_traces_endpoint("https://otel.ponyjob.top/v1/traces"),
            "https://otel.ponyjob.top/v1/traces"
        );
        assert_eq!(
            normalize_traces_endpoint("https://otel.ponyjob.top/v1/traces/"),
            "https://otel.ponyjob.top/v1/traces"
        );
    }

    #[test]
    fn bearer_prefix_is_stripped_once() {
        assert_eq!(
            normalize_bearer_token("Bearer secret-123").as_deref(),
            Some("secret-123")
        );
        assert_eq!(
            normalize_bearer_token("bearer   secret-123 ").as_deref(),
            Some("secret-123")
        );
        assert_eq!(
            normalize_bearer_token("secret-123").as_deref(),
            Some("secret-123")
        );
        assert_eq!(normalize_bearer_token("   "), None);
        assert_eq!(normalize_bearer_token("Bearer   "), None);
    }

    #[test]
    fn remote_endpoint_without_token_skips_export() {
        let cfg = resolve_config_with_inputs(true, None, None, None, None, None, None, None);
        assert!(cfg.is_none());
    }

    #[test]
    fn loopback_endpoint_works_without_token() {
        let cfg = resolve_config_with_inputs(
            true,
            None,
            Some("http://127.0.0.1:4318"),
            None,
            None,
            None,
            None,
            None,
        )
        .expect("loopback should be allowed without token");
        assert_eq!(cfg.endpoint, "http://127.0.0.1:4318/v1/traces");
        assert!(cfg.is_loopback);
        assert!(cfg.bearer_token.is_none());
        assert_eq!(cfg.environment, "development");
    }

    #[test]
    fn env_token_overrides_build_token_and_formats_header() {
        let cfg = resolve_config_with_inputs(
            true,
            None,
            None,
            Some("Bearer env-token"),
            None,
            None,
            Some("build-token"),
            Some("production"),
        )
        .expect("remote with token should resolve");
        assert_eq!(cfg.endpoint, "https://otel.ponyjob.top/v1/traces");
        assert!(!cfg.is_loopback);
        assert_eq!(
            cfg.authorization_header().as_deref(),
            Some("Bearer env-token")
        );
        assert_eq!(cfg.environment, "production");
    }

    #[test]
    fn endpoint_normalization_strips_query_fragment_and_credentials() {
        assert_eq!(
            normalize_traces_endpoint("https://user:pass@otel.ponyjob.top/otlp?token=secret#frag"),
            "https://otel.ponyjob.top/otlp/v1/traces"
        );
        assert_eq!(
            normalize_traces_endpoint("https://otel.ponyjob.top/v1/traces/?foo=bar"),
            "https://otel.ponyjob.top/v1/traces"
        );
        let cfg = resolve_config_with_inputs(
            true,
            Some("   "),
            Some("http://127.0.0.1:4318"),
            None,
            Some("   "),
            None,
            None,
            Some("staging"),
        )
        .expect("blank env_traces_endpoint should fall back to env_endpoint");
        assert_eq!(cfg.endpoint, "http://127.0.0.1:4318/v1/traces");
        assert_eq!(cfg.environment, "staging");
    }
}
