//! Extended training control-plane endpoints (`clade:DES-553` §§1,3,5, `clade:PLAN-126` Phase 5):
//! - `POST /v1/train/sessions/{id}/render` — template rendering + cryptographic fingerprints
//! - `POST /v1/train/plan` — SmartTrainAdvisor + ComputeTarget pre-flight bill of materials
//! - `POST /v1/train/trace-import` — production trace ingestion with zero-leakage split
//! - `POST /v1/train/artifacts/verify` — `tensa.artifact/1` security & probe verification
//! - `GET  /v1/train/openapi.json` — OpenAPI 3.1.0 schema for Python & TypeScript SDKs
#![forbid(unsafe_code)]

use std::path::{Component, Path as FsPath, PathBuf};

use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
    response::IntoResponse,
};
use serde::{Deserialize, Serialize};
use tensa_lm_train::{
    ArtifactVerifyOptions, ChatMessage, ChatTemplate, ComputeTarget, DeploymentTarget,
    DetectedDatasetKind, SmartTrainAdvisor, SmartTrainRequest, TraceImportConfig,
    compute_template_digests, encode_text_with_tokenizer_file, import_production_traces,
    resolve_compute_target, sha256_hex_bytes, sha256_hex_file, verify_artifact_dir,
};
use tensa_server::{TensaServerState, routes::api_error};

const MAX_PATH_BYTES: usize = 512;

/// Rejects path traversal (`..`), NUL bytes, oversized paths, symlinks, and escapes outside
/// optional `allowed_roots`.
#[allow(clippy::disallowed_methods)]
pub(crate) fn validate_scoped_path(
    path: &FsPath,
    label: &str,
    allowed_roots: &[PathBuf],
    must_exist: bool,
) -> Result<PathBuf, (StatusCode, &'static str, String)> {
    let raw = path.to_string_lossy();
    if raw.is_empty() || raw.len() > MAX_PATH_BYTES || raw.contains('\0') {
        return Err((
            StatusCode::BAD_REQUEST,
            "invalid_path",
            format!("{label} must be 1..={MAX_PATH_BYTES} bytes without NUL"),
        ));
    }
    for comp in path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err((
                StatusCode::BAD_REQUEST,
                "path_traversal",
                format!("{label} must not contain `..` path traversal"),
            ));
        }
    }
    if must_exist {
        let meta = std::fs::symlink_metadata(path).map_err(|_| {
            (
                StatusCode::BAD_REQUEST,
                "not_found",
                format!("{label} does not exist"),
            )
        })?;
        if meta.file_type().is_symlink() {
            return Err((
                StatusCode::BAD_REQUEST,
                "invalid_path",
                format!("{label} must not be a symlink"),
            ));
        }
    } else if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err((
            StatusCode::BAD_REQUEST,
            "invalid_path",
            format!("{label} must not be a symlink"),
        ));
    }
    if !allowed_roots.is_empty() {
        let canonical = if must_exist {
            std::fs::canonicalize(path).map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    "invalid_path",
                    format!("cannot canonicalize {label}: {e}"),
                )
            })?
        } else {
            // Walk up to the nearest existing ancestor so nested new output directories work
            // safely without bypassing root scoping or symlinks.
            let mut existing = path.to_path_buf();
            let mut tail: Vec<std::ffi::OsString> = Vec::new();
            while !existing.exists() {
                if let Some(name) = existing.file_name() {
                    tail.push(name.to_os_string());
                } else {
                    break;
                }
                match existing.parent() {
                    Some(p) if !p.as_os_str().is_empty() => existing = p.to_path_buf(),
                    _ => {
                        existing = PathBuf::from(".");
                        break;
                    }
                }
            }
            if let Ok(meta) = std::fs::symlink_metadata(&existing)
                && meta.file_type().is_symlink()
            {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "invalid_path",
                    format!("ancestor of {label} must not be a symlink"),
                ));
            }
            let mut resolved = std::fs::canonicalize(&existing).map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    "invalid_path",
                    format!("parent directory for {label} cannot be canonicalized: {e}"),
                )
            })?;
            for seg in tail.into_iter().rev() {
                resolved.push(seg);
            }
            resolved
        };
        let permitted = allowed_roots.iter().any(|root| {
            std::fs::canonicalize(root)
                .map(|r| canonical.starts_with(r))
                .unwrap_or(false)
        });
        if !permitted {
            return Err((
                StatusCode::FORBIDDEN,
                "path_forbidden",
                format!("{label} resolves outside configured allowed root directories"),
            ));
        }
        return Ok(canonical);
    }
    Ok(path.to_path_buf())
}

/// Request body for `POST /v1/train/sessions/{id}/render`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SessionRenderRequest {
    /// Chat messages to render.
    pub messages: Vec<ChatMessage>,
    /// Whether to append the assistant generation prompt (defaults to `true`).
    #[serde(default = "default_true")]
    pub add_generation_prompt: bool,
    /// Optional system prompt override.
    #[serde(default)]
    pub system_prompt: Option<String>,
}

const fn default_true() -> bool {
    true
}

/// Response body for `POST /v1/train/sessions/{id}/render`.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionRenderResponse {
    /// Session identifier.
    pub session_id: String,
    /// Exact rendered prompt text produced by the session's Jinja chat template.
    pub rendered_text: String,
    /// Token IDs produced by the session's tokenizer (when `tokenizer.json` is present).
    pub token_ids: Vec<u32>,
    /// SHA-256 of the raw Jinja template source.
    pub chat_template_source_sha256: String,
    /// SHA-256 binding template source, BOS/EOS, and system prompt.
    pub prompt_sha256: String,
    /// SHA-256 of `rendered_text` UTF-8 bytes.
    pub render_sha256: String,
    /// Optional SHA-256 of `tokenizer.json`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
}

/// Request body for `POST /v1/train/plan`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SmartPlanRequest {
    /// Dataset kind (`sft`, `dpo`, `grpo`, `asr`, `text_corpus`).
    #[serde(default = "default_sft_kind")]
    pub dataset_kind: DetectedDatasetKind,
    /// Number of training rows.
    pub num_examples: usize,
    /// 95th-percentile sequence length.
    #[serde(default = "default_p95")]
    pub p95_seq_len: usize,
    /// Base model parameter count.
    #[serde(default = "default_params")]
    pub model_params: u64,
    /// Local GPU VRAM budget in GiB (0 = auto-probe / CPU).
    #[serde(default)]
    pub local_vram_gib: u64,
    /// Deployment profile (`cloud_bf16`, `adapter`, `edge_q4`, `edge_q8`).
    #[serde(default)]
    pub deployment: DeploymentTarget,
    /// Whether an online teacher model is supplied.
    #[serde(default)]
    pub has_online_teacher: bool,
    /// Whether an offline teacher Top-K cache is supplied.
    #[serde(default)]
    pub has_offline_teacher_cache: bool,
    /// Whether target GPU supports FP8 Tensor Core training.
    #[serde(default)]
    pub supports_fp8: bool,
    /// Requested compute target (`auto`, `local`, `colt[:GPU]`, `ssh:<host>`, `worker:<url>`).
    #[serde(default = "default_compute")]
    pub compute: String,
}

const fn default_sft_kind() -> DetectedDatasetKind {
    DetectedDatasetKind::Sft
}

const fn default_p95() -> usize {
    1024
}

const fn default_params() -> u64 {
    600_000_000
}

fn default_compute() -> String {
    "auto".to_owned()
}

/// Request body for `POST /v1/train/trace-import`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TraceImportHttpRequest {
    /// Path to input OpenAI / `tensa serve` JSONL trace file.
    pub input_path: PathBuf,
    /// Output directory where `train.jsonl` and `eval.jsonl` will be written.
    pub out_dir: PathBuf,
    /// Optional filtering & split configuration.
    #[serde(default)]
    pub config: TraceImportConfig,
}

/// Request body for `POST /v1/train/artifacts/verify`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ArtifactVerifyHttpRequest {
    /// Artifact directory to verify.
    pub artifact_dir: PathBuf,
    /// Optional serving model directory to verify chat template probe & tokenizer match.
    #[serde(default)]
    pub model_dir: Option<PathBuf>,
    /// Require `tensa_artifact.json` (fail on legacy dirs).
    #[serde(default)]
    pub strict: bool,
}

/// `POST /v1/train/sessions/{id}/render`
pub async fn post_session_render(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<SessionRenderRequest>,
) -> impl IntoResponse {
    if req.messages.is_empty() || req.messages.len() > 256 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "messages must contain 1..=256 turns",
        );
    }
    let Some(model_path) = crate::train_manager(&state).session_model_path(&id) else {
        return api_error(
            StatusCode::NOT_FOUND,
            "not_found",
            format!("training session `{id}` not found"),
        );
    };
    let joined = tokio::task::spawn_blocking(move || {
        let model_dir = PathBuf::from(&model_path);
        let mut tmpl = ChatTemplate::load_from_dir(&model_dir);
        if let Some(ref sys) = req.system_prompt {
            tmpl = tmpl.with_system_prompt(Some(sys));
        }
        let rendered_text = tmpl
            .render(&req.messages, req.add_generation_prompt)
            .map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    "template_error",
                    format!("failed to render chat template: {e}"),
                )
            })?;
        let (chat_template_source_sha256, prompt_sha256) = compute_template_digests(&tmpl);
        let render_sha256 = sha256_hex_bytes(rendered_text.as_bytes());
        let tok_path = model_dir.join("tokenizer.json");
        let (token_ids, tokenizer_sha256) = if tok_path.is_file() {
            let (sha, _) = sha256_hex_file(&tok_path).map_err(|e| {
                (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "tokenizer_error",
                    format!("failed to hash tokenizer.json: {e}"),
                )
            })?;
            let ids = encode_text_with_tokenizer_file(&tok_path, &rendered_text).map_err(|e| {
                (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "tokenizer_error",
                    format!("failed to tokenize rendered prompt: {e}"),
                )
            })?;
            (ids, Some(sha))
        } else {
            (Vec::new(), None)
        };
        Ok::<SessionRenderResponse, (StatusCode, &'static str, String)>(SessionRenderResponse {
            session_id: id,
            rendered_text,
            token_ids,
            chat_template_source_sha256,
            prompt_sha256,
            render_sha256,
            tokenizer_sha256,
        })
    })
    .await;

    match joined {
        Ok(Ok(resp)) => (StatusCode::OK, Json(resp)).into_response(),
        Ok(Err((st, code, msg))) => api_error(st, code, msg),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            format!("render worker panicked: {e}"),
        ),
    }
}

/// `POST /v1/train/plan`
pub async fn post_train_plan(Json(req): Json<SmartPlanRequest>) -> impl IntoResponse {
    const GIB: u64 = 1024 * 1024 * 1024;
    let target: ComputeTarget = match req.compute.parse() {
        Ok(t) => t,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, "invalid_request", e.to_string()),
    };
    let rec = SmartTrainAdvisor::recommend(&SmartTrainRequest {
        dataset_kind: req.dataset_kind,
        num_examples: req.num_examples,
        p95_seq_len: req.p95_seq_len,
        model_params: req.model_params,
        local_vram_bytes: req.local_vram_gib.saturating_mul(GIB),
        deployment: req.deployment,
        has_online_teacher: req.has_online_teacher,
        has_offline_teacher_cache: req.has_offline_teacher_cache,
        supports_fp8: req.supports_fp8,
    });
    let worker_env = std::env::var("TENSA_REMOTE_WORKER_URL").ok();
    let compute_plan = resolve_compute_target(&target, &rec, false, worker_env.as_deref());
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "recommendation": rec,
            "computePlan": compute_plan,
        })),
    )
        .into_response()
}

/// `POST /v1/train/trace-import`
pub async fn post_trace_import(
    State(state): State<TensaServerState>,
    Json(req): Json<TraceImportHttpRequest>,
) -> impl IntoResponse {
    let cfg = crate::train_manager(&state).config().clone();
    let out_roots: Vec<PathBuf> = cfg.allowed_output_root.into_iter().collect();
    let in_roots = cfg.allowed_model_roots;
    let joined = tokio::task::spawn_blocking(move || {
        let safe_in = validate_scoped_path(&req.input_path, "inputPath", &in_roots, true)?;
        let safe_out = validate_scoped_path(&req.out_dir, "outDir", &out_roots, false)?;
        import_production_traces(&safe_in, &safe_out, &req.config)
            .map_err(|e| (StatusCode::BAD_REQUEST, "trace_import_error", e.to_string()))
    })
    .await;

    match joined {
        Ok(Ok(report)) => (StatusCode::OK, Json(report)).into_response(),
        Ok(Err((st, code, msg))) => api_error(st, code, msg),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            format!("trace import worker panicked: {e}"),
        ),
    }
}

/// `POST /v1/train/artifacts/verify`
#[allow(clippy::disallowed_methods)]
pub async fn post_verify_artifact(
    State(state): State<TensaServerState>,
    Json(req): Json<ArtifactVerifyHttpRequest>,
) -> impl IntoResponse {
    let cfg = crate::train_manager(&state).config().clone();
    let art_roots: Vec<PathBuf> = cfg.allowed_output_root.into_iter().collect();
    let model_roots = cfg.allowed_model_roots;
    let joined = tokio::task::spawn_blocking(move || {
        let safe_art = validate_scoped_path(&req.artifact_dir, "artifactDir", &art_roots, true)?;
        let mut opts = ArtifactVerifyOptions {
            strict: req.strict,
            ..ArtifactVerifyOptions::default()
        };
        if let Some(ref model_dir) = req.model_dir {
            let safe_model = validate_scoped_path(model_dir, "modelDir", &model_roots, true)?;
            opts.expected_template = Some(ChatTemplate::load_from_dir(&safe_model));
            let tok = safe_model.join("tokenizer.json");
            if tok.is_file()
                && let Ok((sha, _)) = sha256_hex_file(&tok)
            {
                opts.expected_tokenizer_sha256 = Some(sha);
            }
            if let Ok(raw) = std::fs::read_to_string(safe_model.join("config.json"))
                && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
                && let Some(mt) = val.get("model_type").and_then(serde_json::Value::as_str)
            {
                opts.expected_model_type = Some(mt.to_owned());
            }
        }
        verify_artifact_dir(&safe_art, &opts).map_err(|e| {
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                "artifact_verification_failed",
                e.to_string(),
            )
        })
    })
    .await;

    match joined {
        Ok(Ok(report)) => (StatusCode::OK, Json(report)).into_response(),
        Ok(Err((st, code, msg))) => api_error(st, code, msg),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            format!("artifact verify worker panicked: {e}"),
        ),
    }
}

/// `GET /v1/train/openapi.json` — OpenAPI 3.1.0 specification for Tensa Training Control Plane.
pub async fn get_train_openapi(State(state): State<TensaServerState>) -> impl IntoResponse {
    let mut paths = serde_json::Map::new();
    for (route, summary) in [
        (
            "/v1/train/openapi.json",
            ("get", "OpenAPI 3.1.0 specification"),
        ),
        (
            "/v1/train/plan",
            (
                "post",
                "Smart single-GPU method advisor & compute placement plan",
            ),
        ),
        (
            "/v1/train/synth-factory",
            (
                "post",
                "Run inference-driven synthetic data factory (Best-of-N verification, semantic \
                 dedup, SFT+DPO+GRPO+Eval split)",
            ),
        ),
        (
            "/v1/train/eval-gate",
            (
                "post",
                "Run deterministic task-level evaluation & regression promotion gate \
                 (JSON/Regex/Numeric/WER)",
            ),
        ),
        (
            "/v1/train/audio-flywheel",
            (
                "post",
                "Run cross-modal TTS->ASR synthesis filtering or ASR+UTMOS+WeSpeaker->TTS DPO \
                 mining",
            ),
        ),
        (
            "/v1/train/trace-import",
            (
                "post",
                "Import OpenAI/tensa serve production traces into clean zero-leakage datasets",
            ),
        ),
        (
            "/v1/train/artifacts",
            (
                "get",
                "List and cryptographically verify tensa.artifact/1 artifacts, eval gates, and \
                 active promotions",
            ),
        ),
        (
            "/v1/train/artifacts/promote",
            (
                "post",
                "Verify integrity and eval gate, promote/hot-mount artifact, and record revision \
                 history",
            ),
        ),
        (
            "/v1/train/artifacts/rollback",
            (
                "post",
                "Roll back promoted artifact slot to a previous verified revision",
            ),
        ),
        (
            "/v1/train/artifacts/verify",
            (
                "post",
                "Verify tensa.artifact/1 SHA-256 integrity, safety, and chat-template probe",
            ),
        ),
        (
            "/v1/train/workbench/routers/{name}",
            ("delete", "Remove a registered Model Router"),
        ),
        (
            "/v1/train/workbench/cartridge/train",
            ("post", "Enqueue a Context Cartridge training job"),
        ),
        (
            "/v1/train/workbench/router/train",
            (
                "post",
                "Enqueue a truncated-depth Model Router training job",
            ),
        ),
        (
            "/v1/train/sweeps/{id}",
            (
                "get",
                "Inspect per-trial sweep metrics and Pareto-optimal flags",
            ),
        ),
        (
            "/v1/train/script/examples",
            (
                "get",
                "List curated PocketPy training/eval/flywheel script templates",
            ),
        ),
        (
            "/v1/train/script/run",
            (
                "post",
                "Execute a sandboxed PocketPy script with timeout, scratch dir, and VRAM limits",
            ),
        ),
        (
            "/v1/train/sessions/{id}/render",
            (
                "post",
                "Render chat messages and return prompt_sha256 / render_sha256 / token_ids",
            ),
        ),
        (
            "/v1/train/sessions/{id}/agent_rollout",
            (
                "post",
                "Run bounded multi-turn <tool_call> Agent RL episode with assistant-only loss mask",
            ),
        ),
        (
            "/v1/train/sessions/{id}/forward",
            (
                "post",
                "Reference/teacher/current logprob scoring (weights = \
                 current|base|snapshot:<name>)",
            ),
        ),
        (
            "/v1/train/sessions/{id}/forward_backward",
            (
                "post",
                "Differentiable forward+backward (cross_entropy or linear per-token coefficients) \
                 with seq idempotency",
            ),
        ),
        (
            "/v1/train/sessions/{id}/optim_step",
            (
                "post",
                "Execute AdamW / 8-bit AdamW optimizer step (requires lr)",
            ),
        ),
        (
            "/v1/train/sessions/{id}/sample",
            (
                "post",
                "Single-process zero-copy KV-cached rollout sampling returning completions",
            ),
        ),
        (
            "/v1/train/sessions/{id}/snapshot",
            ("post", "Capture in-memory LoRA weight snapshot"),
        ),
        (
            "/v1/train/sessions/{id}/restore",
            ("post", "Restore in-memory LoRA weight snapshot"),
        ),
        (
            "/v1/train/sessions/{id}/save_state",
            (
                "post",
                "Write atomic resumable training state checkpoint (outDir)",
            ),
        ),
        (
            "/v1/train/sessions/{id}/load_state",
            (
                "post",
                "Restore resumable training state checkpoint (checkpointDir)",
            ),
        ),
        (
            "/v1/train/sessions/{id}/export",
            (
                "post",
                "Export PEFT adapter sealed with tensa.artifact/1 manifest",
            ),
        ),
        (
            "/v1/train/sessions/{id}/events",
            ("get", "Server-Sent Events live telemetry stream"),
        ),
        (
            "/v1/train/worker/register",
            ("post", "Register a pull-based single-GPU worker"),
        ),
        (
            "/v1/train/worker/enqueue",
            (
                "post",
                "Enqueue a recipe task onto the pull-based worker queue",
            ),
        ),
        (
            "/v1/train/worker/lease",
            ("post", "Lease the oldest fitting task for a worker"),
        ),
        (
            "/v1/train/worker/heartbeat",
            ("post", "Renew lease and report step/loss telemetry"),
        ),
        (
            "/v1/train/worker/park",
            (
                "post",
                "Gracefully park a preempted task with checkpoint path",
            ),
        ),
        (
            "/v1/train/worker/complete",
            ("post", "Report task completion or failure"),
        ),
        (
            "/v1/train/worker/status",
            ("get", "Inspect registered workers and queued/active tasks"),
        ),
    ] {
        let mut op = serde_json::Map::new();
        op.insert(
            summary.0.to_owned(),
            serde_json::json!({ "summary": summary.1 }),
        );
        paths.insert(route.to_owned(), serde_json::Value::Object(op));
    }
    paths.insert(
        "/v1/train/workbench/routers".to_owned(),
        serde_json::json!({
            "get": { "summary": "List registered Model Routers and candidate models" },
            "post": { "summary": "Register or update a Model Router candidate set" }
        }),
    );
    paths.insert(
        "/v1/train/sweeps".to_owned(),
        serde_json::json!({
            "get": { "summary": "List single-GPU hyperparameter sweeps and Pareto frontiers" },
            "post": { "summary": "Launch a bounded hyperparameter sweep and compute Pareto dominance" }
        }),
    );
    paths.insert(
        "/v1/train/sessions".to_owned(),
        serde_json::json!({
            "get": { "summary": "List active interactive training sessions" },
            "post": { "summary": "Create a new interactive GPU training session" }
        }),
    );
    paths.insert(
        "/v1/train/sessions/{id}".to_owned(),
        serde_json::json!({
            "get": { "summary": "Get session status" },
            "delete": { "summary": "Close session and free GPU VRAM" }
        }),
    );
    paths.insert(
        "/v1/train/jobs".to_owned(),
        serde_json::json!({
            "get": { "summary": "List managed single-GPU training jobs" },
            "post": { "summary": "Launch a managed training job" }
        }),
    );
    let spec = serde_json::json!({
        "openapi": "3.1.0",
        "info": {
            "title": "Tensa Native Single-GPU Training & 7-Primitive Trainer API",
            "version": state.version,
            "description": "Zero-PyTorch single-GPU training control plane: 7-primitive interactive Trainer Sessions (forward, forward_backward, optim_step, sample, snapshot/restore, save_state/load_state, export + render), managed jobs, smart method advisor, production trace import, tensa.artifact/1 registry, Context Cartridge & Model Router workbench, shared-base sweeps, sandboxed PocketPy scripts, and pull-based worker leases."
        },
        "paths": serde_json::Value::Object(paths)
    });
    (StatusCode::OK, Json(spec)).into_response()
}
