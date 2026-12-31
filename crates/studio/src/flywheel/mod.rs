//! Serve-to-Train Closed-Loop Data Flywheel Pipeline (`crates/studio/src/flywheel/`).
//!
//! Provides strongly-typed ingestion & curation of `tensa serve` traffic/feedback samples,
//! deterministic SHA-256 dataset snapshot creation, immutable `snapshot -> job -> artifact`
//! training launch lineage, and an audit-enforced `Candidate -> GatePassed -> Promoted /
//! RolledBack` promotion state machine.
#![forbid(unsafe_code)]

mod lineage;
mod samples;

use serde::{Deserialize, Serialize};

pub use self::{
    lineage::{
        get_lineage, post_bind_eval_gate, post_launch, post_promote_artifact,
        post_rollback_artifact,
    },
    samples::{
        create_snapshot_conn, delete_sample, insert_sample_conn, list_samples, list_snapshots,
        patch_sample, post_sample, post_snapshot,
    },
};
use crate::error::{MAX_AUDIT_REASON_BYTES, MIN_AUDIT_REASON_BYTES, StudioError};

/// Feedback verdict on a captured production inference sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleVerdict {
    /// Model output verified as good / acceptable.
    #[serde(alias = "positive")]
    Good,
    /// Model output flagged as bad / failure / regression.
    #[serde(alias = "negative")]
    Bad,
    /// Operator supplied a corrected ideal reference output.
    #[serde(alias = "corrected")]
    Edited,
}

impl SampleVerdict {
    /// Canonical lowercase storage string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Good => "good",
            Self::Bad => "bad",
            Self::Edited => "edited",
        }
    }

    /// Parses verdict string (including legacy Phase 2 aliases).
    pub fn parse_str(raw: &str) -> Result<Self, StudioError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "good" | "positive" => Ok(Self::Good),
            "bad" | "negative" => Ok(Self::Bad),
            "edited" | "corrected" => Ok(Self::Edited),
            other => Err(StudioError::bad_request(
                "invalid_verdict",
                format!("unsupported verdict `{other}`; expected `good`, `bad`, or `edited`"),
            )),
        }
    }
}

/// Curated dataset snapshot export format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapshotFormat {
    /// Supervised fine-tuning chat messages JSONL.
    Sft,
    /// Direct Preference Optimization (`prompt`, `chosen`, `rejected`) JSONL.
    Dpo,
    /// Deterministic held-out evaluation suite JSONL.
    Eval,
    /// ASR (`audio`, `text`) JSONL.
    Asr,
}

impl SnapshotFormat {
    /// Canonical lowercase storage string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sft => "sft",
            Self::Dpo => "dpo",
            Self::Eval => "eval",
            Self::Asr => "asr",
        }
    }

    /// Parses format string.
    pub fn parse_str(raw: &str) -> Result<Self, StudioError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sft" => Ok(Self::Sft),
            "dpo" => Ok(Self::Dpo),
            "eval" => Ok(Self::Eval),
            "asr" => Ok(Self::Asr),
            other => Err(StudioError::bad_request(
                "invalid_format",
                format!("unsupported format `{other}`; expected `sft`, `dpo`, `eval`, or `asr`"),
            )),
        }
    }
}

/// Training method launched from a curated flywheel dataset snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlywheelTrainMethod {
    /// Parameter-efficient LoRA / QLoRA fine-tuning.
    Lora,
    /// Full-parameter SFT.
    Sft,
    /// Direct Preference Optimization.
    Dpo,
    /// 1 MiB Chunked KL Distillation.
    Distill,
}

impl FlywheelTrainMethod {
    /// Canonical lowercase storage string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lora => "lora",
            Self::Sft => "sft",
            Self::Dpo => "dpo",
            Self::Distill => "distill",
        }
    }

    /// Parses method string.
    pub fn parse_str(raw: &str) -> Result<Self, StudioError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "lora" => Ok(Self::Lora),
            "sft" => Ok(Self::Sft),
            "dpo" => Ok(Self::Dpo),
            "distill" => Ok(Self::Distill),
            other => Err(StudioError::bad_request(
                "invalid_method",
                format!(
                    "unsupported method `{other}`; expected `lora`, `sft`, `dpo`, or `distill`"
                ),
            )),
        }
    }
}

/// Strongly-typed artifact promotion lifecycle state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactLifecycleState {
    /// Newly created artifact awaiting deterministic eval gate verification.
    Candidate,
    /// Deterministic eval gate passed; eligible for standard promotion.
    GatePassed,
    /// Deterministic eval gate failed; promotion blocked without explicit force + audit reason.
    GateFailed,
    /// Actively promoted and ready for hot-mount serving in its slot.
    Promoted,
    /// Previously promoted artifact rolled back in favor of its predecessor.
    RolledBack,
}

impl ArtifactLifecycleState {
    /// Canonical lowercase storage string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Candidate => "candidate",
            Self::GatePassed => "gate_passed",
            Self::GateFailed => "gate_failed",
            Self::Promoted => "promoted",
            Self::RolledBack => "rolled_back",
        }
    }

    /// Parses persisted lifecycle state string.
    pub fn parse_str(raw: &str) -> Result<Self, StudioError> {
        match raw {
            "candidate" => Ok(Self::Candidate),
            "gate_passed" => Ok(Self::GatePassed),
            "gate_failed" => Ok(Self::GateFailed),
            "promoted" => Ok(Self::Promoted),
            "rolled_back" => Ok(Self::RolledBack),
            other => Err(StudioError::internal(
                "corrupt_artifact_state",
                format!("unknown persisted artifact state `{other}`"),
            )),
        }
    }

    /// Deterministic transition after binding an eval gate verdict.
    #[must_use]
    pub const fn after_eval_gate(passed: bool) -> Self {
        if passed {
            Self::GatePassed
        } else {
            Self::GateFailed
        }
    }

    /// Enforces promotion gate policy at the state-machine boundary.
    pub fn validate_promote(
        self,
        force: bool,
        force_audit_reason: Option<&str>,
    ) -> Result<(), StudioError> {
        match self {
            Self::Promoted => Err(StudioError::conflict(
                "already_promoted",
                "artifact is already promoted in its serving slot",
            )),
            Self::GatePassed => Ok(()),
            Self::GateFailed | Self::Candidate | Self::RolledBack => {
                if !force {
                    let code = if self == Self::GateFailed {
                        "eval_gate_failed"
                    } else {
                        "eval_gate_required"
                    };
                    return Err(StudioError::unprocessable(
                        code,
                        format!(
                            "artifact in state `{}` cannot be promoted without passing eval gate \
                             or supplying `force: true` with an explicit `forceAuditReason`",
                            self.as_str()
                        ),
                    ));
                }
                let reason = force_audit_reason.map(str::trim).unwrap_or("");
                if reason.len() < MIN_AUDIT_REASON_BYTES || reason.len() > MAX_AUDIT_REASON_BYTES {
                    return Err(StudioError::unprocessable(
                        "force_audit_reason_required",
                        format!(
                            "`forceAuditReason` must be \
                             {MIN_AUDIT_REASON_BYTES}..={MAX_AUDIT_REASON_BYTES} bytes when \
                             force-promoting a non-GatePassed artifact"
                        ),
                    ));
                }
                Ok(())
            }
        }
    }
}

/// One captured production traffic / feedback sample in the flywheel store.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrafficFeedbackRecord {
    /// Unique sample identifier (`fws_<hex>`).
    pub id: String,
    /// Traffic origin (`serve`, `chat`, `asr`, `decide`, `speech`, `arena`).
    pub source: String,
    /// Serving model or adapter identifier.
    pub model_id: String,
    /// HTTP status code observed during serving (default `200`).
    pub status_code: u16,
    /// End-to-end serving latency in milliseconds.
    pub latency_ms: f64,
    /// Optional automated quality/verifier score (`0.0..=1.0`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    /// Operator verdict (`good`, `bad`, `edited`).
    pub verdict: SampleVerdict,
    /// Structured filter tags.
    pub tags: Vec<String>,
    /// User prompt or input payload.
    pub prompt: String,
    /// Original serving output.
    pub original_output: String,
    /// Optional inline-edited ideal reference output.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ideal_output: Option<String>,
    /// Optional JSON metadata (e.g. `systemPrompt`, `audioPath`, `arenaRunId`).
    pub metadata: serde_json::Value,
    /// Creation timestamp (Unix seconds).
    pub created_at_unix_s: u64,
    /// Last modification timestamp (Unix seconds).
    pub updated_at_unix_s: u64,
}

/// Aggregate flywheel sample readiness counters.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlywheelSampleSummary {
    /// Total captured traffic/feedback samples.
    pub total: usize,
    /// Samples with `good` verdict.
    pub good: usize,
    /// Samples with `bad` verdict.
    pub bad: usize,
    /// Samples with `edited` verdict.
    pub edited: usize,
    /// Samples failing HTTP status (`>= 400`) or low score (`< 0.5`).
    pub low_score_or_error: usize,
    /// Samples ready for SFT export (`good` or `edited` with non-empty target).
    pub sft_ready: usize,
    /// Samples ready for DPO export (`edited` with `ideal_output != original_output`).
    pub dpo_ready: usize,
    /// Distinct model IDs present.
    pub models: Vec<String>,
}

/// Immutable versioned training/eval dataset snapshot curated from flywheel samples.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetSnapshot {
    /// Unique snapshot identifier (`snap_<hex>`).
    pub id: String,
    /// Human-readable snapshot name.
    pub name: String,
    /// Snapshot format (`sft`, `dpo`, `eval`, `asr`).
    pub format: SnapshotFormat,
    /// Ordered IDs of source samples included in this snapshot.
    pub item_ids: Vec<String>,
    /// Number of deduplicated records in `jsonl_content`.
    pub record_count: usize,
    /// Number of duplicate rows skipped during curation.
    pub skipped_duplicates: usize,
    /// Deterministic SHA-256 hex digest of canonical JSONL bytes.
    pub sha256_digest: String,
    /// Inline JSONL preview (full content when <= 512 KiB).
    pub jsonl_preview: String,
    /// Optional filter summary that produced this snapshot.
    pub filter_summary: serde_json::Value,
    /// Creation timestamp (Unix seconds).
    pub created_at_unix_s: u64,
}

/// Flywheel training job linked to an immutable snapshot and candidate artifact.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlywheelJobRecord {
    /// Unique training job identifier (`fwjob_<hex>`).
    pub job_id: String,
    /// Immutable source dataset snapshot ID.
    pub flywheel_snapshot_id: String,
    /// Snapshot SHA-256 digest captured at launch time.
    pub snapshot_sha256: String,
    /// Base model ID / checkpoint identifier.
    pub base_model: String,
    /// Training method (`lora`, `sft`, `dpo`, `distill`).
    pub method: FlywheelTrainMethod,
    /// Serialized training hyperparameters.
    pub hyperparams: serde_json::Value,
    /// Job lifecycle status (`queued`, `running`, `completed`).
    pub status: String,
    /// Linked output artifact identifier (`fwart_<hex>`).
    pub artifact_id: String,
    /// Creation timestamp (Unix seconds).
    pub created_at_unix_s: u64,
    /// Last update timestamp (Unix seconds).
    pub updated_at_unix_s: u64,
}

/// Deterministic Eval Gate result bound to a flywheel artifact.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvalGateResult {
    /// Overall deterministic gate verdict.
    pub passed: bool,
    /// Baseline reference score (`0.0..=1.0`).
    pub baseline_score: f64,
    /// Candidate artifact score (`0.0..=1.0`).
    pub candidate_score: f64,
    /// Computed delta (`candidate_score - baseline_score`).
    pub delta_vs_baseline: f64,
    /// Suite pass rate (`0.0..=1.0`).
    pub pass_rate: f64,
    /// Number of regressed eval cases vs baseline.
    pub regressions: u32,
    /// Evaluator or suite identifier.
    pub evaluator: String,
    /// Optional notes / gate rationale.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    /// Evaluation timestamp (Unix seconds).
    pub evaluated_at_unix_s: u64,
}

/// Flywheel artifact with immutable lineage and gated promotion state machine.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlywheelArtifactRecord {
    /// Unique artifact identifier (`fwart_<hex>`).
    pub artifact_id: String,
    /// Serving hot-mount slot name (e.g. `prod-chat`).
    pub slot: String,
    /// Source curated dataset snapshot ID.
    pub flywheel_snapshot_id: String,
    /// Source training job ID.
    pub training_job_id: String,
    /// Base model ID.
    pub model_id: String,
    /// Current lifecycle state.
    pub state: ArtifactLifecycleState,
    /// Bound deterministic eval gate result, if evaluated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eval_gate: Option<EvalGateResult>,
    /// True when promoted and verified ready for live hot-mount serving.
    pub hot_mount_ready: bool,
    /// Explicit audit reason if force-promoted past a failed/missing eval gate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub force_audit_reason: Option<String>,
    /// Previously promoted artifact ID in the same slot (for one-click rollback).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_promoted_artifact_id: Option<String>,
    /// Creation timestamp (Unix seconds).
    pub created_at_unix_s: u64,
    /// Last update timestamp (Unix seconds).
    pub updated_at_unix_s: u64,
}

/// Audit log record of every state transition on a flywheel artifact.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PromotionAuditEntry {
    /// Monotonic audit entry ID.
    pub id: i64,
    /// Artifact ID.
    pub artifact_id: String,
    /// Serving slot name.
    pub slot: String,
    /// Previous lifecycle state.
    pub from_state: String,
    /// Next lifecycle state.
    pub to_state: String,
    /// Whether this transition forced past a failed/missing eval gate.
    pub forced: bool,
    /// Optional human/system audit reason.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Actor label.
    pub actor: String,
    /// Timestamp (Unix seconds).
    pub created_at_unix_s: u64,
}

/// Request payload for `POST /v1/studio/flywheel/samples`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct IngestSampleRequest {
    /// Traffic source (`serve`, `chat`, `asr`, `decide`, `speech`, `arena`). Defaults to
    /// `"serve"`.
    #[serde(default)]
    pub source: Option<String>,
    /// Model ID that handled the request.
    pub model_id: String,
    /// HTTP status code (100..=599, default 200).
    #[serde(default)]
    pub status_code: Option<u16>,
    /// Latency in milliseconds (default 0.0).
    #[serde(default)]
    pub latency_ms: Option<f64>,
    /// Optional automated score (`0.0..=1.0`).
    #[serde(default)]
    pub score: Option<f64>,
    /// Feedback verdict (`good`, `bad`, `edited`). Defaults to `"good"`.
    #[serde(default)]
    pub verdict: Option<SampleVerdict>,
    /// Optional filter tags.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Input prompt.
    pub prompt: String,
    /// Original model output.
    pub original_output: String,
    /// Optional ideal reference output (required when verdict is `edited`).
    #[serde(default)]
    pub ideal_output: Option<String>,
    /// Optional structured metadata.
    #[serde(default)]
    pub metadata: Option<serde_json::Value>,
}

/// Filter query parameters for `GET /v1/studio/flywheel/samples`.
#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ListSamplesQuery {
    /// Filter by model ID.
    #[serde(default)]
    pub model: Option<String>,
    /// Filter by source.
    #[serde(default)]
    pub source: Option<String>,
    /// Filter by verdict (`good`, `bad`, `edited`).
    #[serde(default)]
    pub verdict: Option<String>,
    /// Filter by exact HTTP status code.
    #[serde(default)]
    pub status_code: Option<u16>,
    /// Minimum automated score.
    #[serde(default)]
    pub min_score: Option<f64>,
    /// Maximum automated score.
    #[serde(default)]
    pub max_score: Option<f64>,
    /// Minimum latency in milliseconds.
    #[serde(default)]
    pub min_latency_ms: Option<f64>,
    /// Maximum latency in milliseconds.
    #[serde(default)]
    pub max_latency_ms: Option<f64>,
    /// Filter by tag membership.
    #[serde(default)]
    pub tag: Option<String>,
    /// Case-insensitive substring search in prompt/output/idealOutput.
    #[serde(default)]
    pub q: Option<String>,
    /// Max records returned (`1..=500`, default `100`).
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Request payload for `PATCH /v1/studio/flywheel/samples/{id}`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct UpdateSampleRequest {
    /// Updated verdict.
    #[serde(default)]
    pub verdict: Option<SampleVerdict>,
    /// Updated ideal reference output (empty string clears).
    #[serde(default)]
    pub ideal_output: Option<String>,
    /// Updated tags list.
    #[serde(default)]
    pub tags: Option<Vec<String>>,
    /// Updated quality score (`0.0..=1.0`).
    #[serde(default)]
    pub score: Option<f64>,
}

/// Request payload for `POST /v1/studio/flywheel/snapshots`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CreateSnapshotRequest {
    /// Snapshot name.
    pub name: String,
    /// Dataset format (`sft`, `dpo`, `eval`, `asr`).
    pub format: SnapshotFormat,
    /// Optional explicit list of sample IDs to include.
    #[serde(default)]
    pub sample_ids: Vec<String>,
    /// Optional filter query when `sample_ids` is empty.
    #[serde(default)]
    pub filter: Option<ListSamplesQuery>,
    /// Maximum curated records (`1..=5000`, default `1000`).
    #[serde(default)]
    pub max_items: Option<usize>,
}

/// Request payload for `POST /v1/studio/flywheel/launch`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LaunchFlywheelJobRequest {
    /// Curated flywheel snapshot ID.
    pub flywheel_snapshot_id: String,
    /// Base model ID / checkpoint identifier.
    pub base_model: String,
    /// Training method (`lora`, `sft`, `dpo`, `distill`).
    pub method: FlywheelTrainMethod,
    /// Optional serving slot name (defaults to `"default"`).
    #[serde(default)]
    pub slot: Option<String>,
    /// Optional LoRA rank (`1..=256`).
    #[serde(default)]
    pub rank: Option<u32>,
    /// Optional epochs (`1..=50`).
    #[serde(default)]
    pub epochs: Option<u32>,
    /// Optional learning rate (`1e-7..=1.0`).
    #[serde(default)]
    pub learning_rate: Option<f64>,
    /// Optional batch size (`1..=256`).
    #[serde(default)]
    pub batch_size: Option<u32>,
}

/// Request payload for `POST /v1/studio/flywheel/artifacts/{id}/eval-gate`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BindEvalGateRequest {
    /// Deterministic gate pass/fail verdict.
    pub passed: bool,
    /// Baseline score (`0.0..=1.0`).
    pub baseline_score: f64,
    /// Candidate artifact score (`0.0..=1.0`).
    pub candidate_score: f64,
    /// Pass rate (`0.0..=1.0`).
    pub pass_rate: f64,
    /// Number of regressions vs baseline.
    #[serde(default)]
    pub regressions: u32,
    /// Evaluator / suite name.
    pub evaluator: String,
    /// Optional evaluation notes.
    #[serde(default)]
    pub notes: Option<String>,
}

/// Request payload for `POST /v1/studio/flywheel/artifacts/{id}/promote`.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PromoteFlywheelArtifactRequest {
    /// Override failed/missing eval gate (requires `forceAuditReason`).
    #[serde(default)]
    pub force: bool,
    /// Mandatory audit reason (`8..=512` bytes) when `force` is `true`.
    #[serde(default)]
    pub force_audit_reason: Option<String>,
    /// Optional operator identifier.
    #[serde(default)]
    pub actor: Option<String>,
}

/// Request payload for `POST /v1/studio/flywheel/artifacts/{id}/rollback`.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RollbackFlywheelArtifactRequest {
    /// Optional rollback reason.
    #[serde(default)]
    pub reason: Option<String>,
    /// Optional operator identifier.
    #[serde(default)]
    pub actor: Option<String>,
}
