//! Error types and boundary validation helpers for Studio Phase 4 HTTP APIs.
#![forbid(unsafe_code)]

use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Maximum length in bytes for identifiers (IDs, slots, model names, run IDs).
pub const MAX_ID_BYTES: usize = 128;
/// Maximum length in bytes for short labels and titles.
pub const MAX_LABEL_BYTES: usize = 256;
/// Maximum length in bytes for free-form prompts and outputs.
pub const MAX_TEXT_BYTES: usize = 64 * 1024;
/// Maximum length in bytes for JSON metadata blobs.
pub const MAX_METADATA_BYTES: usize = 16 * 1024;
/// Maximum length in bytes for force-override audit reasons.
pub const MAX_AUDIT_REASON_BYTES: usize = 512;
/// Minimum length in bytes for force-override audit reasons.
pub const MIN_AUDIT_REASON_BYTES: usize = 8;
/// Maximum tags attached to a single flywheel sample.
pub const MAX_TAGS_PER_SAMPLE: usize = 24;
/// Maximum length in bytes of a single tag.
pub const MAX_TAG_BYTES: usize = 48;

/// Structured domain error for Studio Phase 4 API handlers and persistence.
#[derive(Debug, Error)]
pub enum StudioError {
    /// Invalid request parameter or validation failure (`400 Bad Request`).
    #[error("{message}")]
    InvalidInput {
        /// Machine-readable error code.
        code: &'static str,
        /// Human-readable error explanation.
        message: String,
    },
    /// Requested entity was not found (`404 Not Found`).
    #[error("{message}")]
    NotFound {
        /// Machine-readable error code.
        code: &'static str,
        /// Human-readable error explanation.
        message: String,
    },
    /// Resource state conflict (`409 Conflict`).
    #[error("{message}")]
    Conflict {
        /// Machine-readable error code.
        code: &'static str,
        /// Human-readable error explanation.
        message: String,
    },
    /// Semantic policy / gate rejection (`422 Unprocessable Entity`).
    #[error("{message}")]
    UnprocessableEntity {
        /// Machine-readable error code.
        code: &'static str,
        /// Human-readable error explanation.
        message: String,
    },
    /// Unexpected persistence or worker failure (`500 Internal Server Error`).
    #[error("{message}")]
    Internal {
        /// Machine-readable error code.
        code: &'static str,
        /// Human-readable error explanation.
        message: String,
    },
}

impl StudioError {
    /// Builds a `400 Bad Request` error.
    #[must_use]
    pub fn bad_request(code: &'static str, message: impl Into<String>) -> Self {
        Self::InvalidInput {
            code,
            message: message.into(),
        }
    }

    /// Builds a `404 Not Found` error.
    #[must_use]
    pub fn not_found(code: &'static str, message: impl Into<String>) -> Self {
        Self::NotFound {
            code,
            message: message.into(),
        }
    }

    /// Builds a `409 Conflict` error.
    #[must_use]
    pub fn conflict(code: &'static str, message: impl Into<String>) -> Self {
        Self::Conflict {
            code,
            message: message.into(),
        }
    }

    /// Builds a `422 Unprocessable Entity` error.
    #[must_use]
    pub fn unprocessable(code: &'static str, message: impl Into<String>) -> Self {
        Self::UnprocessableEntity {
            code,
            message: message.into(),
        }
    }

    /// Builds a `500 Internal Server Error` error.
    #[must_use]
    pub fn internal(code: &'static str, message: impl Into<String>) -> Self {
        Self::Internal {
            code,
            message: message.into(),
        }
    }
}

impl IntoResponse for StudioError {
    fn into_response(self) -> Response {
        let (status, code, message) = match self {
            Self::InvalidInput { code, message } => (StatusCode::BAD_REQUEST, code, message),
            Self::NotFound { code, message } => (StatusCode::NOT_FOUND, code, message),
            Self::Conflict { code, message } => (StatusCode::CONFLICT, code, message),
            Self::UnprocessableEntity { code, message } => {
                (StatusCode::UNPROCESSABLE_ENTITY, code, message)
            }
            Self::Internal { code, message } => (StatusCode::INTERNAL_SERVER_ERROR, code, message),
        };
        let body = serde_json::json!({
            "code": code,
            "error": {
                "code": code,
                "message": message,
            }
        });
        (status, Json(body)).into_response()
    }
}

/// Returns current Unix timestamp in whole seconds.
#[must_use]
pub fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Returns current Unix timestamp in milliseconds.
#[must_use]
pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// Computes lowercase hex-encoded SHA-256 digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Validates a non-empty UTF-8 string bounded in bytes and free of NUL characters.
pub fn validate_non_empty_bounded(
    raw: &str,
    field: &str,
    max_bytes: usize,
) -> Result<String, StudioError> {
    if raw.contains('\0') {
        return Err(StudioError::bad_request(
            "invalid_input",
            format!("{field} must not contain NUL bytes"),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > max_bytes {
        return Err(StudioError::bad_request(
            "invalid_input",
            format!("{field} must be 1..={max_bytes} bytes"),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validates a bounded optional string (empty strings normalize to `None`).
pub fn validate_optional_bounded(
    raw: Option<String>,
    field: &str,
    max_bytes: usize,
) -> Result<Option<String>, StudioError> {
    let Some(val) = raw else {
        return Ok(None);
    };
    if val.contains('\0') {
        return Err(StudioError::bad_request(
            "invalid_input",
            format!("{field} must not contain NUL bytes"),
        ));
    }
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.len() > max_bytes {
        return Err(StudioError::bad_request(
            "invalid_input",
            format!("{field} exceeds {max_bytes} bytes"),
        ));
    }
    Ok(Some(trimmed.to_owned()))
}

/// Validates an ASCII identifier allowlist (`[a-zA-Z0-9._:/-]`, `1..=max_bytes`, no `..`).
pub fn validate_identifier(
    raw: &str,
    field: &str,
    max_bytes: usize,
) -> Result<String, StudioError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > max_bytes || trimmed.contains("..") {
        return Err(StudioError::bad_request(
            "invalid_identifier",
            format!("{field} must be 1..={max_bytes} bytes without `..`"),
        ));
    }
    let valid = trimmed
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':' | '/'));
    if !valid {
        return Err(StudioError::bad_request(
            "invalid_identifier",
            format!("{field} contains disallowed characters"),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Validates and deduplicates a bounded list of tags.
pub fn validate_tags(tags: Vec<String>) -> Result<Vec<String>, StudioError> {
    if tags.len() > MAX_TAGS_PER_SAMPLE {
        return Err(StudioError::bad_request(
            "too_many_tags",
            format!("tags must contain <= {MAX_TAGS_PER_SAMPLE} items"),
        ));
    }
    let mut out = Vec::with_capacity(tags.len());
    for raw in tags {
        let t = raw.trim().to_ascii_lowercase();
        if t.is_empty() {
            continue;
        }
        if t.len() > MAX_TAG_BYTES
            || !t
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':'))
        {
            return Err(StudioError::bad_request(
                "invalid_tag",
                format!("tag `{t}` must be 1..={MAX_TAG_BYTES} ASCII chars [a-z0-9_.-:]"),
            ));
        }
        if !out.contains(&t) {
            out.push(t);
        }
    }
    Ok(out)
}

/// Validates that a floating-point value is finite and within `[min, max]`.
pub fn validate_finite_range(
    value: f64,
    field: &str,
    min: f64,
    max: f64,
) -> Result<f64, StudioError> {
    if !value.is_finite() || value < min || value > max {
        return Err(StudioError::bad_request(
            "invalid_range",
            format!("{field} must be a finite number in [{min}, {max}]"),
        ));
    }
    Ok(value)
}

/// Validates that a JSON value serializes within `max_bytes`.
pub fn encode_bounded_json(
    value: &serde_json::Value,
    field: &str,
    max_bytes: usize,
) -> Result<String, StudioError> {
    let encoded = serde_json::to_string(value).map_err(|e| {
        StudioError::bad_request("invalid_json", format!("{field} encode failed: {e}"))
    })?;
    if encoded.len() > max_bytes {
        return Err(StudioError::bad_request(
            "payload_too_large",
            format!("{field} exceeds {max_bytes} bytes"),
        ));
    }
    Ok(encoded)
}
