//! HTTP authentication, GCRA rate limiting, DNS-rebinding Host guard, and structured JSON errors.

use std::{num::NonZeroU32, sync::Arc};

use axum::{
    Json,
    extract::Request,
    http::{HeaderMap, HeaderValue, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use governor::{
    Quota, RateLimiter,
    clock::{Clock, DefaultClock},
    state::{InMemoryState, NotKeyed},
};
use serde_json::json;
use tensa_qwen4::core::ServerConfig;

use super::{
    AppState,
    actor::{ActorError, ActorErrorKind},
};

/// Lock-free GCRA token-bucket rate limiter backed by `governor`.
pub type ApiRateLimiter = RateLimiter<NotKeyed, InMemoryState, DefaultClock>;

/// Builds an optional [`ApiRateLimiter`] from [`ServerConfig::rate_limit_rpm`] and
/// [`ServerConfig::rate_limit_burst`]. Returns `None` when rate limiting is disabled.
#[must_use]
pub fn build_rate_limiter(cfg: &ServerConfig) -> Option<Arc<ApiRateLimiter>> {
    let rpm = cfg.rate_limit_rpm.and_then(NonZeroU32::new)?;
    let burst_val = cfg
        .rate_limit_burst
        .unwrap_or_else(|| (rpm.get() / 6).max(1));
    let burst = NonZeroU32::new(burst_val).unwrap_or(NonZeroU32::MIN);
    let quota = Quota::per_minute(rpm).allow_burst(burst);
    Some(Arc::new(RateLimiter::direct(quota)))
}

/// Structured API error convertible directly into an HTTP JSON error response.
#[derive(Debug)]
pub struct ApiError {
    /// HTTP status code.
    pub status: StatusCode,
    /// Machine-readable error type.
    pub kind: &'static str,
    /// Safe human-readable message.
    pub message: String,
    /// Optional `Retry-After` delay in seconds for `429` responses.
    pub retry_after_secs: Option<u64>,
}

impl ApiError {
    /// `400 Bad Request`.
    #[must_use]
    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            message: msg.into(),
            retry_after_secs: None,
        }
    }

    /// `401 Unauthorized`.
    #[must_use]
    pub fn unauthorized(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            kind: "authentication_error",
            message: msg.into(),
            retry_after_secs: None,
        }
    }

    /// `403 Forbidden`.
    #[must_use]
    pub fn forbidden(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            kind: "permission_error",
            message: msg.into(),
            retry_after_secs: None,
        }
    }

    /// `404 Not Found`.
    #[must_use]
    pub fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            kind: "not_found_error",
            message: msg.into(),
            retry_after_secs: None,
        }
    }

    /// `429 Too Many Requests` / server concurrency overloaded.
    #[must_use]
    pub fn overloaded(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            kind: "overloaded_error",
            message: msg.into(),
            retry_after_secs: Some(1),
        }
    }

    /// `429 Too Many Requests` / rate limit exceeded.
    #[must_use]
    pub fn rate_limited(msg: impl Into<String>, retry_after_secs: u64) -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            kind: "rate_limit_error",
            message: msg.into(),
            retry_after_secs: Some(retry_after_secs.max(1)),
        }
    }

    /// `503 Service Unavailable` (e.g. GPU memory budget temporarily full).
    #[must_use]
    pub fn service_unavailable(msg: impl Into<String>, retry_after_secs: u64) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            kind: "service_unavailable_error",
            message: msg.into(),
            retry_after_secs: Some(retry_after_secs.max(1)),
        }
    }

    /// `500 Internal Server Error`.
    #[must_use]
    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            kind: "internal_error",
            message: msg.into(),
            retry_after_secs: None,
        }
    }
}

impl From<ActorError> for ApiError {
    fn from(err: ActorError) -> Self {
        match err.kind {
            ActorErrorKind::BadRequest => Self::bad_request(err.message),
            ActorErrorKind::NotFound => Self::not_found(err.message),
            ActorErrorKind::Internal => Self::internal(err.message),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({
            "type": "error",
            "error": {
                "type": self.kind,
                "message": self.message,
                "code": self.kind,
            }
        });
        let mut resp = (self.status, Json(body)).into_response();
        if let Some(secs) = self.retry_after_secs
            && let Ok(val) = HeaderValue::from_str(&secs.to_string())
        {
            resp.headers_mut().insert(header::RETRY_AFTER, val);
        }
        resp
    }
}

/// Extracts Bearer token from `Authorization: Bearer <key>` or Anthropic's `x-api-key` header.
fn extract_api_key(headers: &HeaderMap) -> Option<&str> {
    if let Some(auth) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        && let Some(token) = auth.strip_prefix("Bearer ")
    {
        return Some(token.trim());
    }
    headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
}

/// Checks constant-time Bearer / `x-api-key` verification against Qwen4 server config.
///
/// # Errors
///
/// Returns `401 Unauthorized` when an API key is configured and the request header does not match.
pub(crate) fn check_auth(state: &AppState, headers: &HeaderMap) -> Result<(), ApiError> {
    let authorized = {
        let cfg = state.config.load();
        let provided = extract_api_key(headers);
        cfg.verify_api_key(provided)
    };
    if !authorized {
        return Err(ApiError::unauthorized("invalid or missing API key"));
    }
    Ok(())
}

/// Checks optional lock-free GCRA request rate limiting (`rate_limit_rpm`).
///
/// # Errors
///
/// Returns `429 Too Many Requests` when the rate limiter rejects the request.
pub(crate) fn check_rate_limit(state: &AppState) -> Result<(), ApiError> {
    let wait_secs = {
        let limiter_guard = state.rate_limiter.load();
        if let Some(ref limiter) = **limiter_guard
            && let Err(not_until) = limiter.check()
        {
            Some(
                not_until
                    .wait_time_from(DefaultClock::default().now())
                    .as_secs()
                    .saturating_add(1),
            )
        } else {
            None
        }
    };
    if let Some(wait) = wait_secs {
        return Err(ApiError::rate_limited(
            "rate limit exceeded; retry after backoff",
            wait,
        ));
    }
    Ok(())
}

/// Axum middleware enforcing constant-time Bearer / `x-api-key` verification when configured.
pub async fn auth_middleware(
    axum::extract::State(state): axum::extract::State<AppState>,
    req: Request,
    next: Next,
) -> std::result::Result<Response, ApiError> {
    check_auth(&state, req.headers())?;
    Ok(next.run(req).await)
}

/// Axum middleware enforcing optional lock-free GCRA request rate limiting (`rate_limit_rpm`).
pub async fn rate_limit_middleware(
    axum::extract::State(state): axum::extract::State<AppState>,
    req: Request,
    next: Next,
) -> std::result::Result<Response, ApiError> {
    check_rate_limit(&state)?;
    Ok(next.run(req).await)
}

/// Extracts the bare host portion of an HTTP `Host` header (stripping optional `:port` while
/// preserving bracketed IPv6 literals such as `[::1]:8080`).
fn parse_host_without_port(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix('[')
        && let Some(end) = rest.find(']')
    {
        return &rest[..end];
    }
    match trimmed.rsplit_once(':') {
        Some((host, port)) if !host.contains(':') && port.bytes().all(|b| b.is_ascii_digit()) => {
            host
        }
        _ => trimmed,
    }
}

/// Returns `true` when `host` is a local loopback hostname (`localhost`, `127.0.0.1`, `::1`).
fn is_loopback_host(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

/// Axum middleware blocking browser DNS-rebinding attacks against unauthenticated loopback
/// listeners (`clade:REV-57` H5).
///
/// When the server is bound to loopback without an `api_key`, any request carrying a `Host`
/// header whose hostname is not `localhost`, `127.0.0.1`, or `::1` is rejected with `403`.
pub async fn host_validation_middleware(
    axum::extract::State(state): axum::extract::State<AppState>,
    req: Request,
    next: Next,
) -> std::result::Result<Response, ApiError> {
    let should_check = {
        let cfg = state.config.load();
        cfg.api_key.is_none() && cfg.listen_addr.ip().is_loopback()
    };
    if should_check && let Some(raw_host) = req.headers().get(header::HOST) {
        let Ok(host_str) = raw_host.to_str() else {
            return Err(ApiError::forbidden("invalid Host header"));
        };
        let host = parse_host_without_port(host_str);
        if !is_loopback_host(host) {
            return Err(ApiError::forbidden(
                "disallowed Host header for loopback listener",
            ));
        }
    }
    Ok(next.run(req).await)
}
