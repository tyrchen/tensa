//! Structured snapshots independent of HTTP and the lifetime of the router.

use std::{collections::BTreeMap, sync::Arc};

use super::{MetricsSource, ModelSnapshot, RouteGroup};
use crate::TensaServerState;

/// Live readings keyed by canonical checkpoint ID. Aliases never add rows.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct MetricsSnapshot {
    /// Managed checkpoints, including custom loaders, and standalone Causal LM services.
    pub checkpoints: BTreeMap<String, CheckpointMetrics>,
}

/// Telemetry for one checkpoint. Missing observations are distinct from zero.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CheckpointMetrics {
    /// Runtime family slug.
    pub family: String,
    /// Residency, allocated bytes, load count and active leases. Absent for standalone services.
    pub runtime: Option<ModelSnapshot>,
    /// Inference counters for built-in Qwen 4 and Gemma 4 checkpoints.
    pub chat: Option<ChatMetrics>,
}

/// Checkpoint-local chat counters since registration, retained across unloads.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct ChatMetrics {
    /// Requests recorded by the engine, including failures and cancellations.
    pub requests_total: u64,
    /// Requests recorded as failed.
    pub requests_failed_total: u64,
    /// Requests recorded as cancelled.
    pub requests_cancelled_total: u64,
    /// Current HTTP inference requests, independent of runtime leases.
    pub in_flight_requests: usize,
    /// Total prompt tokens.
    pub prompt_tokens_total: u64,
    /// Prompt tokens reused from the prefix cache.
    pub cached_prefix_tokens_total: u64,
    /// Generations with a cached prefix.
    pub prefix_cache_hits_total: u64,
    /// Total generated tokens.
    pub generated_tokens_total: u64,
    /// Cumulative time to first token, in microseconds.
    pub ttft_micros_total: u64,
    /// Cumulative decode time, in microseconds.
    pub decode_micros_total: u64,
    /// Generated tokens divided by cumulative decode seconds, zero before decoding.
    pub decode_tokens_per_second: f64,
}

// Retain just the counters. Keeping the routing catalog here would keep standalone
// workers, conversation stores and tokenizer state alive after host shutdown.
#[derive(Debug, Default)]
pub(super) struct Registry {
    #[cfg(any(feature = "qwen4", feature = "gemma4"))]
    chat: BTreeMap<String, Arc<crate::chat_metrics::ChatCounters>>,
    standalone: Vec<String>,
    sources: BTreeMap<String, Arc<dyn MetricsSource>>,
}

impl Registry {
    pub fn record_source(&mut self, source: Arc<dyn MetricsSource>) {
        self.sources
            .insert(source.checkpoint_id().to_owned(), source);
    }

    pub fn record(&mut self, id: &str, group: Option<RouteGroup>, state: &TensaServerState) {
        let _ = state;
        match group {
            #[cfg(feature = "qwen4")]
            Some(RouteGroup::Qwen4) => {
                if let Some(qwen) = &state.chat {
                    self.chat.insert(id.into(), qwen.metrics.counters.clone());
                }
            }
            #[cfg(feature = "gemma4")]
            Some(RouteGroup::Gemma4) => {
                if let Some(gemma) = &state.gemma_chat {
                    self.chat.insert(id.into(), gemma.metrics.counters.clone());
                }
            }
            Some(RouteGroup::CausalLm) => self.standalone.push(id.into()),
            _ => {}
        }
    }

    pub fn snapshot(&self, models: Vec<ModelSnapshot>) -> MetricsSnapshot {
        let mut checkpoints = BTreeMap::new();
        for model in models {
            let id = &model.descriptor.id;
            let source_chat = self.sources.get(id).and_then(|src| src.chat_metrics());
            #[cfg(any(feature = "qwen4", feature = "gemma4"))]
            let chat = source_chat.or_else(|| self.chat.get(id).map(|c| c.snapshot()));
            #[cfg(not(any(feature = "qwen4", feature = "gemma4")))]
            let chat = source_chat;
            checkpoints.insert(
                id.clone(),
                CheckpointMetrics {
                    family: model.descriptor.family.clone(),
                    runtime: Some(model),
                    chat,
                },
            );
        }
        for id in &self.standalone {
            checkpoints.insert(
                id.clone(),
                CheckpointMetrics {
                    family: "causal_lm".into(),
                    runtime: None,
                    chat: None,
                },
            );
        }
        for (id, source) in &self.sources {
            if source.is_standalone() {
                checkpoints
                    .entry(id.clone())
                    .or_insert_with(|| CheckpointMetrics {
                        family: source.family().to_owned(),
                        runtime: None,
                        chat: source.chat_metrics(),
                    });
            }
        }
        MetricsSnapshot { checkpoints }
    }
}
