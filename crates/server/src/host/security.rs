//! Shared host-level authentication and GCRA rate-limiting guards (`clade:DES-522`).
//!
//! Enforces constant-time Bearer / `x-api-key` verification and token-bucket rate limiting before
//! JSON body buffering on protected `/v1/*` routes, acting as the single source of truth across
//! all attached chat and capability backends.

use std::{num::NonZeroU32, sync::Arc};

use axum::{
    Json,
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
};
use governor::{
    Quota, RateLimiter,
    clock::DefaultClock,
    state::{InMemoryState, NotKeyed},
};
use secrecy::{ExposeSecret, SecretString};
use serde_json::json;
use subtle::ConstantTimeEq;

use super::RequestGuard;

type SharedLimiter = Arc<RateLimiter<NotKeyed, InMemoryState, DefaultClock>>;

/// Constant-time API key authentication policy accepting `Authorization: Bearer <key>` or
/// `x-api-key: <key>`.
#[derive(Clone)]
pub struct HostAuthPolicy {
    api_key: SecretString,
}

impl std::fmt::Debug for HostAuthPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostAuthPolicy")
            .field("api_key", &"[REDACTED]")
            .finish()
    }
}

impl HostAuthPolicy {
    /// Creates an authentication policy requiring callers to present `api_key`.
    #[must_use]
    pub fn new(api_key: SecretString) -> Self {
        Self { api_key }
    }

    /// Verifies `candidate` against the configured API key in constant time.
    #[must_use]
    pub fn verify(&self, candidate: Option<&str>) -> bool {
        let Some(candidate) = candidate else {
            return false;
        };
        let expected = self.api_key.expose_secret().as_bytes();
        let provided = candidate.as_bytes();
        if expected.len() != provided.len() {
            return false;
        }
        bool::from(expected.ct_eq(provided))
    }

    /// Extracts an API key from `Authorization: Bearer <token>` or `x-api-key: <token>`.
    #[must_use]
    pub fn extract_token(headers: &HeaderMap) -> Option<&str> {
        if let Some(auth) = headers.get(header::AUTHORIZATION)
            && let Ok(val) = auth.to_str()
            && let Some(token) = val
                .strip_prefix("Bearer ")
                .or_else(|| val.strip_prefix("bearer "))
        {
            return Some(token.trim());
        }
        if let Some(key) = headers.get("x-api-key")
            && let Ok(val) = key.to_str()
        {
            return Some(val.trim());
        }
        None
    }
}

impl RequestGuard for HostAuthPolicy {
    fn check(&self, headers: &HeaderMap) -> Result<(), Response> {
        let candidate = Self::extract_token(headers);
        if self.verify(candidate) {
            Ok(())
        } else {
            Err((
                StatusCode::UNAUTHORIZED,
                Json(json!({
                    "type": "error",
                    "error": {
                        "type": "authentication_error",
                        "message": "missing or invalid API key",
                        "code": "unauthorized",
                    }
                })),
            )
                .into_response())
        }
    }
}

/// Host-wide GCRA token-bucket rate limiter enforced before JSON body parsing.
#[derive(Debug, Clone)]
pub struct HostRateLimitPolicy {
    limiter: SharedLimiter,
}

impl HostRateLimitPolicy {
    /// Creates a rate-limiting policy allowing `rpm` requests per minute with an optional `burst`
    /// capacity (defaults to `rpm` when `None`).
    #[must_use]
    pub fn per_minute(rpm: NonZeroU32, burst: Option<NonZeroU32>) -> Self {
        let mut quota = Quota::per_minute(rpm);
        if let Some(burst) = burst {
            quota = quota.allow_burst(burst);
        }
        Self {
            limiter: Arc::new(RateLimiter::direct(quota)),
        }
    }
}

impl RequestGuard for HostRateLimitPolicy {
    fn check(&self, _headers: &HeaderMap) -> Result<(), Response> {
        if self.limiter.check().is_ok() {
            Ok(())
        } else {
            Err((
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({
                    "type": "error",
                    "error": {
                        "type": "rate_limit_error",
                        "message": "rate limit exceeded",
                        "code": "rate_limit_exceeded",
                    }
                })),
            )
                .into_response())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auth_policy_redacts_debug_and_verifies_bearer_and_header() {
        let policy = HostAuthPolicy::new(SecretString::from("super-secret-token-123"));
        let dbg = format!("{policy:?}");
        assert!(!dbg.contains("super-secret-token-123"));
        assert!(dbg.contains("[REDACTED]"));

        let mut headers = HeaderMap::new();
        assert!(policy.check(&headers).is_err());

        headers.insert(
            header::AUTHORIZATION,
            "Bearer super-secret-token-123"
                .parse()
                .expect("valid header"),
        );
        assert!(policy.check(&headers).is_ok());

        let mut x_key_headers = HeaderMap::new();
        x_key_headers.insert(
            "x-api-key",
            "super-secret-token-123".parse().expect("valid header"),
        );
        assert!(policy.check(&x_key_headers).is_ok());
    }

    #[test]
    fn rate_limit_policy_enforces_burst_then_rejects() {
        let one = NonZeroU32::new(1).expect("non-zero");
        let policy = HostRateLimitPolicy::per_minute(one, Some(one));
        let headers = HeaderMap::new();
        assert!(policy.check(&headers).is_ok());
        let rejected = policy.check(&headers).expect_err("second call limited");
        assert_eq!(rejected.status(), StatusCode::TOO_MANY_REQUESTS);
    }
}
