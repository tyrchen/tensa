//! Model-agnostic chat telemetry and error-response helpers shared across adapters
//! (`clade:DES-522`, `clade:DES-566`).

use std::sync::Arc;

use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::json;

use crate::{
    chat_metrics::ChatCounters,
    host::{ChatMetrics, MetricsSource},
};

/// Returns an OpenAI/Anthropic-compatible `400 Bad Request` JSON error response.
#[must_use]
pub fn json_bad_request(message: impl Into<String>) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": message.into(),
                "code": "invalid_request_error",
            }
        })),
    )
        .into_response()
}

/// Lightweight telemetry source wrapping a shared [`ChatCounters`] handle.
#[derive(Debug)]
pub struct CountersMetricsSource {
    checkpoint_id: String,
    family: &'static str,
    standalone: bool,
    counters: Option<Arc<ChatCounters>>,
}

impl CountersMetricsSource {
    /// Creates a managed checkpoint metrics source backed by `counters`.
    #[must_use]
    pub fn managed(
        checkpoint_id: impl Into<String>,
        family: &'static str,
        counters: Arc<ChatCounters>,
    ) -> Self {
        Self {
            checkpoint_id: checkpoint_id.into(),
            family,
            standalone: false,
            counters: Some(counters),
        }
    }

    /// Creates a standalone service metrics source (no [`tensa_runtime::ModelManager`] slot).
    #[must_use]
    pub fn standalone(checkpoint_id: impl Into<String>, family: &'static str) -> Self {
        Self {
            checkpoint_id: checkpoint_id.into(),
            family,
            standalone: true,
            counters: None,
        }
    }
}

impl MetricsSource for CountersMetricsSource {
    fn checkpoint_id(&self) -> &str {
        &self.checkpoint_id
    }

    fn family(&self) -> &str {
        self.family
    }

    fn is_standalone(&self) -> bool {
        self.standalone
    }

    fn chat_metrics(&self) -> Option<ChatMetrics> {
        self.counters.as_ref().map(|c| c.snapshot())
    }
}
