//! Wave 3 Single-GPU Foolproof DX HTTP endpoints (`clade:DES-560`, `clade:PLAN-131` Phase 3.4):
//! - `POST /v1/train/inspect-tokens` — Token Loss-Mask Color Microscope
//! - `POST /v1/train/probe` — 2-Step Physical Micro-Probe & Geometric LR Finder
//! - `POST /v1/train/export-gguf` — Pure-Rust Zero-Python GGUF v3 Exporter
//! - `POST /v1/train/curriculum-export` — Auto-Curriculum Failed-Case Exporter
#![forbid(unsafe_code)]

use std::{path::PathBuf, str::FromStr, sync::Arc};

use axum::{Json, extract::State, http::StatusCode, response::IntoResponse};
use serde::Deserialize;
use tensa_core::Backend;
use tensa_lm_train::{
    BaseQuantMode, CausalLmModel, CausalLoraConfig, CausalLoraTrainer, ChatMessage,
    GgufExportConfig, GgufQuantType, PreFlightProbeConfig, TaskEvalCase, TaskEvalGateConfig,
    evaluate_task_gate, export_failed_cases_to_curriculum, export_safetensors_to_gguf,
    inspect_token_loss_mask_from_model_dir, load_sft_dataset, load_task_eval_cases_jsonl,
    run_preflight_probe,
};
use tensa_server::{TensaServerState, routes::api_error};

use crate::{train_extras::validate_scoped_path, train_flywheel::validate_http_verifier_spec};

const MAX_MICROSCOPE_MESSAGES: usize = 64;
const MAX_MESSAGE_BYTES: usize = 64 * 1024;
const MAX_PROBE_SEQ_LEN: usize = 8_192;
const MAX_PROBE_DATA_BYTES: u64 = 64 * 1024 * 1024;
const MAX_CURRICULUM_CASES: usize = 10_000;
const MAX_CASE_FIELD_BYTES: usize = 32 * 1024;
const MAX_CASE_TAGS: usize = 32;

/// Request payload for `POST /v1/train/inspect-tokens`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct InspectTokensRequest {
    /// Local HuggingFace model directory containing `config.json` and `tokenizer.json`.
    pub model_dir: String,
    /// Chat conversation messages to render & inspect.
    pub messages: Vec<ChatMessage>,
    /// Target training `max_seq_len` (`2..=16_384`, defaults to `2048`).
    #[serde(default = "default_max_seq_len")]
    pub max_seq_len: usize,
}

const fn default_max_seq_len() -> usize {
    2048
}

/// `POST /v1/train/inspect-tokens` — returns exact per-token supervised/masked/truncated spans and
/// EOS warnings (`clade:DES-560` §1).
pub async fn post_inspect_tokens(
    State(state): State<TensaServerState>,
    Json(req): Json<InspectTokensRequest>,
) -> impl IntoResponse {
    if req.messages.is_empty() || req.messages.len() > MAX_MICROSCOPE_MESSAGES {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_messages",
            format!("messages must contain 1..={MAX_MICROSCOPE_MESSAGES} turns"),
        )
        .into_response();
    }
    if !(2..=16_384).contains(&req.max_seq_len) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_max_seq_len",
            "maxSeqLen must be in 2..=16384",
        )
        .into_response();
    }
    for m in &req.messages {
        if m.role.is_empty() || m.role.len() > 64 || m.content.len() > MAX_MESSAGE_BYTES {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_message",
                format!(
                    "each message must have role (1..=64 bytes) and content (<= \
                     {MAX_MESSAGE_BYTES} bytes)"
                ),
            )
            .into_response();
        }
    }
    let allowed_roots = crate::train_manager(&state)
        .config()
        .allowed_model_roots
        .clone();
    let raw_model_dir = req.model_dir.trim().to_owned();
    let model_dir =
        match crate::train::resolve_model_path_async(&raw_model_dir, &allowed_roots).await {
            Ok(p) => p,
            Err(e) => return e.into_response(),
        };
    let messages = req.messages;
    let max_seq_len = req.max_seq_len;

    let res = tokio::task::spawn_blocking(move || {
        inspect_token_loss_mask_from_model_dir(&model_dir, &messages, max_seq_len).map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                "inspect_tokens_failed",
                e.to_string(),
            )
        })
    })
    .await;
    match res {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err((st, code, msg))) => api_error(st, code, msg).into_response(),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "worker_join",
            e.to_string(),
        )
        .into_response(),
    }
}

/// Request payload for `POST /v1/train/probe`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PreFlightProbeRequest {
    /// Local model directory or built-in preset slug (e.g. `qwen3-0.6b`).
    pub model_dir: String,
    /// Local SFT JSONL/Parquet dataset path (optional when `inlineData` is provided).
    #[serde(default)]
    pub data_path: Option<String>,
    /// Optional inline dataset content uploaded directly from Studio (capped at 4 MiB).
    #[serde(default)]
    pub inline_data: Option<String>,
    /// Optional format hint for `inlineData` (`jsonl`, `csv`, `tsv`, `md`; defaults to `jsonl`).
    #[serde(default)]
    pub inline_format: Option<String>,
    /// Quantization mode (`"q4"`, `"dynamic_q4"`, `"q8"`, `"bf16"`).
    #[serde(default = "default_quant")]
    pub quant: String,
    /// LoRA rank `r` (`1..=128`, default `16`).
    #[serde(default = "default_rank")]
    pub rank: usize,
    /// Initial micro-batch size (`1..=32`, default `4`).
    #[serde(default = "default_probe_mb")]
    pub micro_batch: usize,
    /// Maximum sequence length (`16..=8192`, default `512`).
    #[serde(default = "default_probe_seq")]
    pub max_seq_len: usize,
    /// Whether to run geometric LR range finder (default `false`).
    #[serde(default)]
    pub run_lr_finder: bool,
}

fn default_quant() -> String {
    "q4".to_owned()
}
const fn default_rank() -> usize {
    16
}
const fn default_probe_mb() -> usize {
    4
}
const fn default_probe_seq() -> usize {
    512
}

/// `POST /v1/train/probe` — executes a real 2-step physical micro-probe & optional LR finder
/// (`clade:DES-560` §2).
#[allow(clippy::disallowed_methods)]
pub async fn post_preflight_probe(
    State(state): State<TensaServerState>,
    Json(req): Json<PreFlightProbeRequest>,
) -> impl IntoResponse {
    if !(1..=128).contains(&req.rank)
        || !(1..=32).contains(&req.micro_batch)
        || !(16..=MAX_PROBE_SEQ_LEN).contains(&req.max_seq_len)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_probe_params",
            "rank must be 1..=128, microBatch 1..=32, maxSeqLen 16..=8192",
        )
        .into_response();
    }
    let quant_mode = match req.quant.trim().to_ascii_lowercase().as_str() {
        "bf16" => BaseQuantMode::Bf16,
        "q8" => BaseQuantMode::Q8 { group_size: 64 },
        "q4" => BaseQuantMode::Q4 { group_size: 64 },
        "dynamic_q4" | "dq4" => BaseQuantMode::DynamicQ4 { group_size: 64 },
        other => {
            return api_error(
                StatusCode::BAD_REQUEST,
                "invalid_quant",
                format!("invalid quant `{other}`: expected `bf16`, `q8`, `q4`, or `dynamic_q4`"),
            )
            .into_response();
        }
    };
    let mgr = crate::train_manager(&state);
    let Some(permit) = mgr.try_acquire_slot() else {
        return api_error(
            StatusCode::TOO_MANY_REQUESTS,
            "gpu_busy",
            "GPU training slot is currently busy; pause or finish the active job first",
        )
        .into_response();
    };
    let allowed_roots = mgr.config().allowed_model_roots.clone();
    let raw_model_dir = req.model_dir.trim().to_owned();
    let model_dir =
        match crate::train::resolve_model_path_async(&raw_model_dir, &allowed_roots).await {
            Ok(p) => p,
            Err(e) => return e.into_response(),
        };
    let raw_data_path = req
        .data_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let inline_data = req.inline_data.filter(|s| !s.trim().is_empty());
    if raw_data_path.is_none() && inline_data.is_none() {
        return api_error(
            StatusCode::BAD_REQUEST,
            "missing_dataset",
            "either `dataPath` or `inlineData` must be provided for preflight probe",
        )
        .into_response();
    }
    if let Some(ref raw) = inline_data
        && raw.len() > 4 * 1024 * 1024
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "dataset_too_large",
            "inlineData exceeds 4 MiB HTTP probe cap",
        )
        .into_response();
    }
    let inline_ext = match req
        .inline_format
        .as_deref()
        .unwrap_or("jsonl")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "csv" => "csv",
        "tsv" => "tsv",
        "md" | "markdown" => "md",
        _ => "jsonl",
    };

    let reclaimed_inference = state.models.unload_all_idle().await;
    if reclaimed_inference > 0 {
        tracing::info!(
            reclaimed_inference,
            "unloaded idle inference models before GPU preflight probe"
        );
    }

    let rank = req.rank;
    let mb = req.micro_batch;
    let max_seq_len = req.max_seq_len;
    let run_lr_finder = req.run_lr_finder;

    let res = tokio::task::spawn_blocking(move || {
        struct TempFileGuard(PathBuf);
        impl Drop for TempFileGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _permit = permit;
        let _temp_guard: Option<TempFileGuard>;
        let data_path = if let Some(ref raw_dp) = raw_data_path {
            _temp_guard = None;
            validate_scoped_path(
                PathBuf::from(raw_dp).as_path(),
                "dataPath",
                &allowed_roots,
                true,
            )?
        } else if let Some(ref raw_inline) = inline_data {
            let p = std::env::temp_dir().join(format!(
                "tensa_probe_{}.{inline_ext}",
                uuid::Uuid::new_v4().simple()
            ));
            std::fs::write(&p, raw_inline).map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "io_error",
                    format!("failed to write inline probe dataset: {e}"),
                )
            })?;
            _temp_guard = Some(TempFileGuard(p.clone()));
            p
        } else {
            return Err((
                StatusCode::BAD_REQUEST,
                "missing_dataset",
                "either `dataPath` or `inlineData` must be provided".to_owned(),
            ));
        };
        if let Ok(meta) = std::fs::metadata(&data_path)
            && meta.is_file()
            && meta.len() > MAX_PROBE_DATA_BYTES
        {
            return Err((
                StatusCode::BAD_REQUEST,
                "dataset_too_large",
                format!(
                    "dataPath exceeds {} MiB HTTP probe cap",
                    MAX_PROBE_DATA_BYTES / (1024 * 1024)
                ),
            ));
        }
        let backend = Arc::new(tensa::DefaultBackend::open().map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "backend_init",
                e.to_string(),
            )
        })?);
        let model = Arc::new(
            CausalLmModel::load_with_quant(backend, &model_dir, quant_mode)
                .map_err(|e| (StatusCode::BAD_REQUEST, "model_load_failed", e.to_string()))?,
        );
        let eos = model.config().eos_token_ids.first().copied();
        let examples = load_sft_dataset(
            &data_path,
            model.tokenizer(),
            model.chat_template(),
            eos,
            max_seq_len,
        )
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                "dataset_load_failed",
                e.to_string(),
            )
        })?;
        let total_tokens: usize = examples.iter().map(|e| e.input_ids.len()).sum();
        let sample_cap = examples.len().min(mb.max(4));
        let mut trainer = CausalLoraTrainer::new(
            model,
            CausalLoraConfig {
                rank,
                alpha: (rank * 2) as f32,
                optimizer_8bit: true,
                ..CausalLoraConfig::default()
            },
        )
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                "trainer_init_failed",
                e.to_string(),
            )
        })?;
        run_preflight_probe(
            &mut trainer,
            &examples[..sample_cap],
            &PreFlightProbeConfig {
                initial_micro_batch: mb,
                probe_steps: 2,
                run_lr_finder,
                total_dataset_tokens: total_tokens,
                ..PreFlightProbeConfig::default()
            },
        )
        .map_err(|e| (StatusCode::BAD_REQUEST, "probe_failed", e.to_string()))
    })
    .await;

    match res {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err((st, code, msg))) => api_error(st, code, msg).into_response(),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "worker_join",
            e.to_string(),
        )
        .into_response(),
    }
}

/// Request payload for `POST /v1/train/export-gguf`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ExportGgufRequest {
    /// Merged HuggingFace checkpoint directory (`config.json` + `*.safetensors`).
    pub model_dir: String,
    /// Destination `.gguf` output file path.
    pub out_file: String,
    /// Target GGUF quantization (`"f16"`, `"q8_0"`, or `"q4_0"`, default `"q8_0"`).
    #[serde(default = "default_gguf_quant")]
    pub quant: String,
    /// Optional model name embedded into `general.name`.
    #[serde(default)]
    pub model_name: Option<String>,
}

fn default_gguf_quant() -> String {
    "q8_0".to_owned()
}

/// `POST /v1/train/export-gguf` — converts a merged HF checkpoint into a 32-byte-aligned GGUF v3
/// file with zero Python (`clade:DES-560` §3).
pub async fn post_export_gguf(
    State(state): State<TensaServerState>,
    Json(req): Json<ExportGgufRequest>,
) -> impl IntoResponse {
    let quant = match GgufQuantType::from_str(&req.quant) {
        Ok(q) => q,
        Err(e) => {
            return api_error(StatusCode::BAD_REQUEST, "invalid_gguf_quant", e.to_string())
                .into_response();
        }
    };
    if let Some(ref name) = req.model_name
        && name.len() > 128
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_model_name",
            "modelName must be <= 128 bytes",
        )
        .into_response();
    }
    let mgr = crate::train_manager(&state);
    let Some(permit) = mgr.try_acquire_slot() else {
        return api_error(
            StatusCode::TOO_MANY_REQUESTS,
            "gpu_busy",
            "training/export concurrency slot is currently busy",
        )
        .into_response();
    };
    let model_roots = mgr.config().allowed_model_roots.clone();
    let out_roots: Vec<PathBuf> = mgr.config().allowed_output_root.iter().cloned().collect();
    let raw_model_dir = req.model_dir.trim().to_owned();
    let raw_out_file = req.out_file.trim().to_owned();
    let model_name = req.model_name;

    let res = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let model_dir = validate_scoped_path(
            PathBuf::from(&raw_model_dir).as_path(),
            "modelDir",
            &model_roots,
            true,
        )?;
        let out_file = validate_scoped_path(
            PathBuf::from(&raw_out_file).as_path(),
            "outFile",
            &out_roots,
            false,
        )?;
        let cfg = GgufExportConfig {
            model_dir,
            out_file,
            quant,
            model_name,
        };
        export_safetensors_to_gguf(&cfg)
            .map_err(|e| (StatusCode::BAD_REQUEST, "export_gguf_failed", e.to_string()))
    })
    .await;
    match res {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err((st, code, msg))) => api_error(st, code, msg).into_response(),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "worker_join",
            e.to_string(),
        )
        .into_response(),
    }
}

/// Request payload for `POST /v1/train/curriculum-export`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CurriculumExportRequest {
    /// Inline evaluated task cases (required unless `suitePath` is provided).
    #[serde(default)]
    pub cases: Vec<TaskEvalCase>,
    /// Optional local JSONL suite path (alternative to inline `cases`).
    #[serde(default)]
    pub suite_path: Option<String>,
    /// Evaluation gate rules used to classify regressions & hard failures.
    #[serde(default)]
    pub config: TaskEvalGateConfig,
    /// Destination JSONL file path for the generated hard-case curriculum.
    pub out_path: String,
    /// Optional cap on exported examples (`0` = unlimited up to `cases.len()`).
    #[serde(default)]
    pub max_cases: usize,
}

fn validate_eval_case_bounds(c: &TaskEvalCase) -> Result<(), (StatusCode, &'static str, String)> {
    if c.id.len() > 128
        || c.prompt.len() > MAX_CASE_FIELD_BYTES
        || c.expected.len() > MAX_CASE_FIELD_BYTES
        || c.base_output.len() > MAX_CASE_FIELD_BYTES
        || c.candidate_output.len() > MAX_CASE_FIELD_BYTES
        || c.tags.len() > MAX_CASE_TAGS
    {
        return Err((
            StatusCode::BAD_REQUEST,
            "case_field_too_large",
            format!(
                "case fields must be <= {MAX_CASE_FIELD_BYTES} bytes and tags <= {MAX_CASE_TAGS}"
            ),
        ));
    }
    if let Some(ref v) = c.verifier {
        validate_http_verifier_spec(v, "case.verifier")?;
    }
    Ok(())
}

/// `POST /v1/train/curriculum-export` — evaluates cases (inline or `suitePath`) and exports
/// `Regressed` + `BothFail` samples into a deduplicated next-round training curriculum JSONL
/// (`clade:DES-560` §4).
pub async fn post_curriculum_export(
    State(state): State<TensaServerState>,
    Json(req): Json<CurriculumExportRequest>,
) -> impl IntoResponse {
    let has_suite = req
        .suite_path
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    if !has_suite && (req.cases.is_empty() || req.cases.len() > MAX_CURRICULUM_CASES) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_cases",
            format!("provide suitePath or 1..={MAX_CURRICULUM_CASES} inline cases"),
        )
        .into_response();
    }
    if let Err((st, code, msg)) =
        validate_http_verifier_spec(&req.config.default_verifier, "config.defaultVerifier")
    {
        return api_error(st, code, msg).into_response();
    }
    for c in &req.cases {
        if let Err((st, code, msg)) = validate_eval_case_bounds(c) {
            return api_error(st, code, msg).into_response();
        }
    }
    let mgr = crate::train_manager(&state);
    let model_roots = mgr.config().allowed_model_roots.clone();
    let out_roots: Vec<PathBuf> = mgr.config().allowed_output_root.iter().cloned().collect();
    let raw_out_path = req.out_path.trim().to_owned();
    let raw_suite_path = req.suite_path.map(|s| s.trim().to_owned());
    let inline_cases = req.cases;
    let cfg = req.config;
    let max_cases = req.max_cases;

    let res = tokio::task::spawn_blocking(move || {
        let out_path = validate_scoped_path(
            PathBuf::from(&raw_out_path).as_path(),
            "outPath",
            &out_roots,
            false,
        )?;
        let cases = if let Some(ref sp) = raw_suite_path
            && !sp.is_empty()
        {
            let suite_p =
                validate_scoped_path(PathBuf::from(sp).as_path(), "suitePath", &model_roots, true)?;
            let loaded = load_task_eval_cases_jsonl(&suite_p)
                .map_err(|e| (StatusCode::BAD_REQUEST, "load_suite_failed", e.to_string()))?;
            if loaded.len() > MAX_CURRICULUM_CASES {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "too_many_cases",
                    format!("suite exceeds {MAX_CURRICULUM_CASES} cases"),
                ));
            }
            for c in &loaded {
                validate_eval_case_bounds(c)?;
            }
            loaded
        } else {
            inline_cases
        };
        let gate = evaluate_task_gate(&cases, &cfg, None)
            .map_err(|e| (StatusCode::BAD_REQUEST, "eval_gate_failed", e.to_string()))?;
        export_failed_cases_to_curriculum(&cases, &gate, &out_path, max_cases).map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                "curriculum_export_failed",
                e.to_string(),
            )
        })
    })
    .await;
    match res {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err((st, code, msg))) => api_error(st, code, msg).into_response(),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "worker_join",
            e.to_string(),
        )
        .into_response(),
    }
}
