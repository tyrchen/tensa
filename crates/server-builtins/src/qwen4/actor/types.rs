//! Public and internal command, response, and error types exchanged between HTTP routes and
//! the dedicated `qwen4-gpu` actor thread.
#![forbid(unsafe_code)]

use std::{
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

use serde::Serialize;
use tensa_qwen4::{
    core::{ImageSpanMeta, SamplingParams, StateId},
    engine::{PreparedQwen4Image, SavedSnapshotInfo, StreamGenerationStats},
    tokenizer::GuidanceMatcher,
};
use tokio::sync::{mpsc, oneshot};

/// Categorized error returned by the GPU inference actor so HTTP routes map client errors
/// (`400`/`404`) accurately instead of turning them into `500 Internal Server Error`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActorErrorKind {
    /// Invalid request parameter or continuation context limit exceeded (`400`).
    BadRequest,
    /// Referenced `state_id` / `previous_response_id` was not found or evicted (`404`).
    NotFound,
    /// Unexpected engine / GPU failure (`500`).
    Internal,
}

/// Structured actor error emitted on [`TokenEvent::Error`].
#[derive(Debug, Clone)]
pub struct ActorError {
    /// HTTP-mappable error category.
    pub kind: ActorErrorKind,
    /// Human-readable error message.
    pub message: String,
}

impl ActorError {
    /// Creates a `BadRequest` actor error.
    #[must_use]
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            kind: ActorErrorKind::BadRequest,
            message: message.into(),
        }
    }

    /// Creates a `NotFound` actor error.
    #[must_use]
    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            kind: ActorErrorKind::NotFound,
            message: message.into(),
        }
    }

    /// Creates an `Internal` actor error.
    #[must_use]
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            kind: ActorErrorKind::Internal,
            message: message.into(),
        }
    }
}

/// Streaming event pushed from the GPU actor back to a Tokio HTTP/SSE handler.
#[derive(Debug)]
pub enum TokenEvent {
    /// One generated token ID.
    Token(u32),
    /// Generation finished cleanly with telemetry and optional saved state ID.
    Done {
        /// Generation statistics.
        stats: StreamGenerationStats,
        /// Newly saved `state_id` when `save_state == true`.
        saved_state_id: Option<StateId>,
    },
    /// Fatal error during prefill or decode.
    Error(ActorError),
}

/// Public summary of a resident hybrid state handle returned by `GET /v1/state`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StateSummary {
    /// Handle identifier.
    pub state_id: StateId,
    /// Number of tokens encoded in this hybrid cache.
    pub tokens: usize,
    /// Age in seconds since creation.
    pub age_secs: u64,
}

/// Result of `POST /v1/state/snapshot` or `POST /v1/state/load`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SnapshotResult {
    /// Assigned handle ID.
    pub state_id: StateId,
    /// Number of prefilled/restored tokens.
    pub tokens: usize,
    /// Prefill or load latency in milliseconds.
    pub prefill_ms: f64,
    /// Populated when `save_as` was requested on `POST /v1/state/snapshot`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved: Option<SavedSnapshotInfo>,
}

/// Result of `POST /v1/state/fork`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ForkResult {
    /// Source state handle that was forked.
    pub source_state_id: StateId,
    /// Newly created independent GPU-cloned state handles.
    pub forked_state_ids: Vec<StateId>,
    /// Token count shared by each forked branch.
    pub tokens: usize,
    /// Total fork latency in milliseconds.
    pub fork_ms: f64,
}

/// Structured error returned by explicit `/v1/contexts/*` management operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContextOpError {
    /// Context ID was not found in the prefix cache (`404`).
    NotFound(String),
    /// Invalid request parameter (`400`).
    BadRequest(String),
    /// Pinning would exceed the hard `PIN_MAX_FRAC = 0.50` cap (`400`).
    PinBudgetExceeded(String),
    /// Unexpected engine/IO error (`500`).
    Internal(String),
}

/// Public summary of one resident prefix-cache context returned by `/v1/contexts`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextSummary {
    /// Stable resident context identifier (e.g. `ctx_1`).
    pub id: String,
    /// Classification (`systemHeader`, `preGen`, `conversation`).
    pub kind: &'static str,
    /// Number of tokens cached in this context.
    pub tokens: usize,
    /// Whether this context is currently pinned against LRU eviction.
    pub pinned: bool,
    /// Remaining pin TTL in seconds when pinned with a finite TTL.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pin_ttl_remaining_secs: Option<u64>,
    /// Seconds since this context was inserted.
    pub age_secs: u64,
    /// Seconds since this context was last matched or created.
    pub idle_secs: u64,
}

/// Response payload for `GET /v1/contexts`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextListResponse {
    /// Resident prefix-cache contexts.
    pub contexts: Vec<ContextSummary>,
    /// Total tokens currently occupied across all resident contexts.
    pub total_tokens: usize,
    /// Configured total prefix-cache token budget.
    pub max_tokens: usize,
    /// Total tokens currently pinned.
    pub pinned_tokens: usize,
    /// Hard maximum pinnable tokens (`PIN_MAX_FRAC = 0.50` of `max_tokens`).
    pub max_pinned_tokens: usize,
    /// Configured maximum pin fraction (`0.50`).
    pub pin_max_frac: f64,
}

/// Result payload for `POST /v1/contexts/{id}/offload`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OffloadContextResult {
    /// Always `true` on success.
    pub offloaded: bool,
    /// Evicted resident context identifier.
    pub context_id: String,
    /// Persisted NVMe snapshot metadata.
    pub saved: SavedSnapshotInfo,
}

/// Request payload sent to the GPU actor for streaming generation.
#[derive(Debug)]
pub struct GenerateCommand {
    /// Complete prompt token IDs (or incremental suffix tokens when `base_state_id` is `Some`).
    pub prompt_ids: Vec<u32>,
    /// Absolute token offsets inside `prompt_ids` where mid-prefill prefix-cache checkpoints
    /// should be cloned (e.g., `system+tools` and pre-generation message boundaries). Ignored
    /// when `base_state_id` is `Some`.
    pub checkpoint_offsets: Vec<usize>,
    /// Ordered metadata of expanded `<|image_pad|>` spans inside `prompt_ids` (`clade:DES-508`).
    /// Empty for text-only requests.
    pub image_spans: Vec<ImageSpanMeta>,
    /// Preprocessed images corresponding 1-to-1 to `image_spans` (`clade:DES-508`).
    pub images: Vec<PreparedQwen4Image>,
    /// Optional explicit `/v1/state/*` handle to fork and continue from with zero re-prefill.
    pub base_state_id: Option<StateId>,
    /// When `true`, saves the post-generation `EngineCache` into the state pool.
    pub save_state: bool,
    /// When `true` (`cache: "drop"`), still reads existing prefix-cache hits but skips inserting
    /// this request's checkpoints or post-generation cache into `PrefixCache`.
    pub cache_drop: bool,
    /// Optional explicit [`StateId`] used when `save_state` is `true` (e.g. `resp_<uuid>` for
    /// OpenAI Responses API `previous_response_id` zero-copy continuation).
    pub requested_state_id: Option<StateId>,
    /// Validated sampling parameters.
    pub params: SamplingParams,
    /// Optional compiled `llguidance` structured output matcher.
    pub matcher: Option<GuidanceMatcher>,
    /// Optional trigger token ID (e.g., `</think>`) after which `matcher` activates. When `None`,
    /// `matcher` constrains decoding from token 0.
    pub matcher_activate_after: Option<u32>,
    /// Cooperative cancellation flag tripped on client disconnect or timeout.
    pub cancel: Arc<AtomicBool>,
    /// Streaming channel back to the Tokio HTTP task.
    pub tx: mpsc::UnboundedSender<TokenEvent>,
}

/// Commands accepted by the dedicated GPU actor thread.
#[derive(Debug)]
pub enum ActorCommand {
    /// Run streaming prefill + decode.
    Generate(Box<GenerateCommand>),
    /// Prefill `token_ids` into a new resident state handle without generating.
    Snapshot {
        /// Optional caller-requested state ID (generated randomly if `None`).
        requested_id: Option<StateId>,
        /// Prompt token IDs to prefill.
        token_ids: Vec<u32>,
        /// Also seed the automatic prefix cache with this snapshot.
        share_to_prefix_cache: bool,
        /// Optional persistent NVMe snapshot name to save immediately after prefill.
        save_as: Option<String>,
        /// Whether to overwrite an existing persisted snapshot when `save_as` is set.
        overwrite: bool,
        /// Cancellation flag.
        cancel: Arc<AtomicBool>,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<SnapshotResult, String>>,
    },
    /// Persist a resident state handle atomically to NVMe (`POST /v1/state/{id}/save`).
    SaveSnapshot {
        /// Resident handle to persist.
        state_id: StateId,
        /// Validated persistent snapshot name.
        name: String,
        /// Whether to overwrite an existing snapshot with the same name.
        overwrite: bool,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<SavedSnapshotInfo, String>>,
    },
    /// Load a persisted NVMe KV snapshot into a resident state handle (`POST /v1/state/load`).
    LoadSnapshot {
        /// Validated persistent snapshot name.
        name: String,
        /// Optional caller-requested resident state ID.
        requested_id: Option<StateId>,
        /// Also seed the automatic prefix cache if `tokens.bin` was persisted.
        share_to_prefix_cache: bool,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<SnapshotResult, String>>,
    },
    /// List persisted NVMe KV snapshots with compatibility checked against the loaded model.
    ListSavedSnapshots {
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<Vec<SavedSnapshotInfo>, String>>,
    },
    /// GPU-clone an existing state handle into `count` independent handles.
    Fork {
        /// Source handle to fork.
        source_id: StateId,
        /// Number of forks (`1..=16`).
        count: usize,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<ForkResult, String>>,
    },
    /// List all resident state handles.
    ListStates {
        /// Reply channel.
        reply: oneshot::Sender<Vec<StateSummary>>,
    },
    /// Delete a resident state handle.
    DeleteState {
        /// Handle to remove.
        state_id: StateId,
        /// Reply channel (`true` if existed).
        reply: oneshot::Sender<bool>,
    },
    /// List all resident prefix-cache contexts and pin budget usage (`GET /v1/contexts`).
    ListContexts {
        /// Reply channel.
        reply: oneshot::Sender<ContextListResponse>,
    },
    /// Pin a resident prefix-cache context with optional TTL (`POST /v1/contexts/{id}/pin`).
    PinContext {
        /// Context identifier.
        context_id: String,
        /// Optional finite TTL (`None` = pinned until explicitly unpinned/deleted).
        ttl: Option<Duration>,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<ContextSummary, ContextOpError>>,
    },
    /// Unpin a resident prefix-cache context (`POST /v1/contexts/{id}/unpin`).
    UnpinContext {
        /// Context identifier.
        context_id: String,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<ContextSummary, ContextOpError>>,
    },
    /// Persist a resident prefix-cache context to NVMe and evict from GPU RAM
    /// (`POST /v1/contexts/{id}/offload`).
    OffloadContext {
        /// Context identifier.
        context_id: String,
        /// Validated persistent snapshot name.
        name: String,
        /// Overwrite an existing snapshot with the same name.
        overwrite: bool,
        /// Reply channel.
        reply: oneshot::Sender<std::result::Result<OffloadContextResult, ContextOpError>>,
    },
    /// Evict a resident prefix-cache context immediately (`DELETE /v1/contexts/{id}`).
    DeleteContext {
        /// Context identifier.
        context_id: String,
        /// Reply channel (`true` if existed).
        reply: oneshot::Sender<bool>,
    },
    /// Gracefully stop the GPU actor thread and reclaim all device allocations.
    Shutdown,
}
