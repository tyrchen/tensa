//! Self-evolving flywheel HTTP control plane & unified local Full-FT / QAT / 1 MiB Distillation
//! job executor (`clade:DES-556`, `clade:PLAN-127` Phases 1–5):
//! - `POST /v1/train/synth-factory` — Best-of-N verification + semantic dedup + 4-way split
//! - `POST /v1/train/eval-gate` — deterministic task-level regression & promotion gate
//! - `POST /v1/train/sessions/{id}/agent_rollout` — multi-turn `<tool_call>` rollout + loss mask
//! - `POST /v1/train/audio-flywheel` — cross-modal TTS↔ASR dataset & TTS DPO preference mining
//! - `run_studio_full_or_distill_job` — unified local GPU Full-FT / Group-STE QAT / 1 MiB Distill
#![forbid(unsafe_code)]

use std::{
    collections::{HashMap, HashSet},
    path::{Path as FsPath, PathBuf},
    sync::{Arc, RwLock, atomic::AtomicBool},
    time::Instant,
};

use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
    response::IntoResponse,
};
use serde::{Deserialize, Serialize};
use tensa_audio_train::{
    AudioRewardWeights, SynthesizedAsrCandidate, TtsRewardGroup, TtsToAsrConfig,
    build_asr_dataset_from_tts, mine_tts_preference_dataset, plan_tts_synthesis_jobs,
};
use tensa_core::Backend;
use tensa_lm_train::{
    ArtifactKind, BaseQuantMode, CausalExample, CausalFullConfig, CausalFullTrainer, CausalLmModel,
    ChunkedDistillConfig, DeviceTeacherTopK, Fp8TrainConfig, GroupAdvantageKind, OfflineTopkRecord,
    QatModuleSpec, QatRecipe, RewardVerifier, SealArtifactParams, SftJobReport, SynthFactoryConfig,
    SynthPromptBatch, TaskEvalCase, TaskEvalGateConfig, ToolRegistry, TrainJobEvent,
    VarlenPackConfig, build_assistant_only_loss_mask, compute_group_advantages, evaluate_task_gate,
    load_sft_jsonl_with_template, load_synth_batches_jsonl, load_task_eval_cases_jsonl,
    pack_varlen_sequences, run_multi_turn_episode, run_synth_factory, seal_artifact_dir,
    split_train_val,
};
use tensa_server::{TensaServerState, routes::api_error};
use tokio::sync::broadcast;

use crate::{train::TrainJobInfo, train_extras::validate_scoped_path};

const MAX_AUX_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_HTTP_PROMPT_TOKENS: usize = 262_144;
const MAX_HTTP_TURN_BYTES: usize = 32 * 1024;
const MAX_HTTP_PEER_REWARDS: usize = 128;

/// Rejects host-exec (`cmd:`, `exit-code:`) and arbitrary-file-read (`json-schema:<path>`) specs
/// at the HTTP boundary; remote callers must use pure in-process verifiers or `inlineSchema`.
pub(crate) fn validate_http_verifier_spec(
    spec: &str,
    label: &str,
) -> Result<(), (StatusCode, &'static str, String)> {
    let lower = spec.trim().to_ascii_lowercase();
    if lower.starts_with("cmd:")
        || lower.starts_with("exit-code:")
        || lower.starts_with("json-schema:")
    {
        return Err((
            StatusCode::FORBIDDEN,
            "verifier_forbidden",
            format!(
                "{label} forbids subprocess (`cmd:`, `exit-code:`) and file (`json-schema:`) \
                 verifiers over HTTP; pass `inlineSchema` or an in-process verifier"
            ),
        ));
    }
    Ok(())
}

#[allow(clippy::disallowed_methods)]
fn read_bounded_utf8_file(
    path: &FsPath,
    label: &str,
) -> Result<String, (StatusCode, &'static str, String)> {
    let meta = std::fs::metadata(path).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            "invalid_path",
            format!("failed to stat {label}: {e}"),
        )
    })?;
    if !meta.is_file() || meta.len() > MAX_AUX_FILE_BYTES {
        return Err((
            StatusCode::BAD_REQUEST,
            "file_too_large",
            format!("{label} must be a regular file <= {MAX_AUX_FILE_BYTES} bytes"),
        ));
    }
    std::fs::read_to_string(path).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            "io_error",
            format!("failed to read {label}: {e}"),
        )
    })
}

/// Request body for `POST /v1/train/synth-factory`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SynthFactoryHttpRequest {
    /// Inline prompt/candidate batches (mutually optional with `inputPath`).
    #[serde(default)]
    pub batches: Option<Vec<SynthPromptBatch>>,
    /// Path to JSONL file of `SynthPromptBatch` rows on disk.
    #[serde(default)]
    pub input_path: Option<PathBuf>,
    /// Output directory where `sft.jsonl`, `eval.jsonl`, `dpo.jsonl`, `grpo.jsonl`, and
    /// `manifest.json` will be written.
    pub out_dir: PathBuf,
    /// Verification, semantic dedup, and splitting configuration.
    #[serde(default)]
    pub config: SynthFactoryConfig,
}

/// Request body for `POST /v1/train/eval-gate`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EvalGateHttpRequest {
    /// Inline evaluation cases (mutually optional with `suitePath`).
    #[serde(default)]
    pub cases: Option<Vec<TaskEvalCase>>,
    /// Path to JSONL evaluation suite file on disk.
    #[serde(default)]
    pub suite_path: Option<PathBuf>,
    /// Optional training JSONL path to check for train/eval prompt leakage.
    #[serde(default)]
    pub train_prompts_path: Option<PathBuf>,
    /// Gate thresholds and default verifier.
    #[serde(default)]
    pub config: TaskEvalGateConfig,
}

/// Request body for `POST /v1/train/sessions/{id}/agent_rollout`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AgentRolloutHttpRequest {
    /// Initial agent task prompt.
    pub prompt: String,
    /// Approximate prompt token count for mask alignment (defaults to word count).
    #[serde(default)]
    pub prompt_tokens: Option<usize>,
    /// Ordered assistant turns (including `<tool_call>...</tool_call>` blocks) to execute through
    /// the deterministic tool sandbox.
    pub turns: Vec<String>,
    /// Maximum tool-use turns (`1..=16`, default `6`).
    #[serde(default = "default_max_turns")]
    pub max_turns: usize,
    /// Optional verifier spec (`exact`, `contains`, `json`, `regex:...`) applied to final answer.
    #[serde(default)]
    pub verifier: Option<String>,
    /// Expected answer for `verifier`.
    #[serde(default)]
    pub expected: String,
    /// Optional peer rollout rewards to compute group-relative advantages alongside this episode.
    #[serde(default)]
    pub peer_rewards: Vec<f64>,
    /// Group advantage kind (`grpo`, `rloo`, `dr_grpo`).
    #[serde(default = "default_adv_kind")]
    pub advantage_kind: GroupAdvantageKind,
}

const fn default_max_turns() -> usize {
    6
}
const fn default_adv_kind() -> GroupAdvantageKind {
    GroupAdvantageKind::Grpo
}

/// Tagged request body for `POST /v1/train/audio-flywheel`.
#[derive(Debug, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum AudioFlywheelHttpRequest {
    /// Build a multi-speaker, multi-speed TTS synthesis schedule from domain phrases.
    #[serde(rename_all = "camelCase")]
    PlanTtsSynth {
        /// Domain phrases / vocabulary sentences.
        phrases: Vec<String>,
        /// Target speaker identifiers.
        speakers: Vec<String>,
        /// Optional speech speed multipliers.
        #[serde(default)]
        speeds: Vec<f32>,
        /// Target directory for synthesized WAV paths.
        audio_out_dir: PathBuf,
    },
    /// Filter TTS-synthesized audio by UTMOS & duration and write zero-leakage ASR datasets.
    #[serde(rename_all = "camelCase")]
    TtsToAsr {
        /// Synthesized audio candidates with UTMOS & duration metadata.
        candidates: Vec<SynthesizedAsrCandidate>,
        /// Output directory for `asr_train.jsonl` and `asr_eval.jsonl`.
        out_dir: PathBuf,
        /// Quality gate and split configuration.
        #[serde(default)]
        config: TtsToAsrConfig,
    },
    /// Mine TTS SFT + DPO datasets from multi-objective ASR + UTMOS + WeSpeaker scores.
    #[serde(rename_all = "camelCase")]
    MineTtsDpo {
        /// Candidate groups per script text.
        groups: Vec<TtsRewardGroup>,
        /// Output directory for `tts_sft.jsonl` and `tts_dpo.jsonl`.
        out_dir: PathBuf,
        /// Composite reward weights and thresholds.
        #[serde(default)]
        weights: AudioRewardWeights,
    },
}

/// `POST /v1/train/synth-factory`
pub async fn post_synth_factory(
    State(state): State<TensaServerState>,
    Json(req): Json<SynthFactoryHttpRequest>,
) -> impl IntoResponse {
    if req.config.inline_schema.is_none()
        && let Err((st, code, msg)) =
            validate_http_verifier_spec(&req.config.verifier_spec, "config.verifierSpec")
    {
        return api_error(st, code, msg);
    }
    let cfg = crate::train_manager(&state).config().clone();
    let out_roots: Vec<PathBuf> = cfg.allowed_output_root.into_iter().collect();
    let in_roots = cfg.allowed_model_roots;
    let joined = tokio::task::spawn_blocking(move || {
        let safe_out = validate_scoped_path(&req.out_dir, "outDir", &out_roots, false)?;
        let batches = match (req.batches, req.input_path) {
            (Some(b), _) => b,
            (None, Some(path)) => {
                let safe_in = validate_scoped_path(&path, "inputPath", &in_roots, true)?;
                load_synth_batches_jsonl(&safe_in).map_err(|e| {
                    (
                        StatusCode::BAD_REQUEST,
                        "synth_factory_error",
                        e.to_string(),
                    )
                })?
            }
            (None, None) => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "invalid_request",
                    "either `batches` or `inputPath` must be provided".to_owned(),
                ));
            }
        };
        run_synth_factory(&batches, &safe_out, &req.config).map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                "synth_factory_error",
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
            format!("synth factory worker panicked: {e}"),
        ),
    }
}

/// `POST /v1/train/eval-gate`
#[allow(clippy::disallowed_methods)]
pub async fn post_eval_gate(
    State(state): State<TensaServerState>,
    Json(req): Json<EvalGateHttpRequest>,
) -> impl IntoResponse {
    if let Err((st, code, msg)) =
        validate_http_verifier_spec(&req.config.default_verifier, "config.defaultVerifier")
    {
        return api_error(st, code, msg);
    }
    let cfg = crate::train_manager(&state).config().clone();
    let in_roots = cfg.allowed_model_roots;
    let joined = tokio::task::spawn_blocking(move || {
        let cases = match (req.cases, req.suite_path) {
            (Some(c), _) => c,
            (None, Some(path)) => {
                let safe_in = validate_scoped_path(&path, "suitePath", &in_roots, true)?;
                load_task_eval_cases_jsonl(&safe_in)
                    .map_err(|e| (StatusCode::BAD_REQUEST, "eval_gate_error", e.to_string()))?
            }
            (None, None) => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "invalid_request",
                    "either `cases` or `suitePath` must be provided".to_owned(),
                ));
            }
        };
        for c in &cases {
            if let Some(ref spec) = c.verifier {
                validate_http_verifier_spec(spec, "case.verifier")?;
            }
        }
        let train_prompts: Option<HashSet<String>> = if let Some(tp) = req.train_prompts_path {
            let safe_tp = validate_scoped_path(&tp, "trainPromptsPath", &in_roots, true)?;
            let raw = read_bounded_utf8_file(&safe_tp, "trainPromptsPath")?;
            let mut set = HashSet::new();
            for line in raw.lines() {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(line)
                    && let Some(p) = v.get("prompt").and_then(serde_json::Value::as_str)
                {
                    set.insert(p.trim().to_ascii_lowercase());
                }
            }
            Some(set)
        } else {
            None
        };
        evaluate_task_gate(&cases, &req.config, train_prompts.as_ref())
            .map_err(|e| (StatusCode::BAD_REQUEST, "eval_gate_error", e.to_string()))
    })
    .await;

    match joined {
        Ok(Ok(report)) => (StatusCode::OK, Json(report)).into_response(),
        Ok(Err((st, code, msg))) => api_error(st, code, msg),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            format!("eval gate worker panicked: {e}"),
        ),
    }
}

/// `POST /v1/train/sessions/{id}/agent_rollout`
pub async fn post_session_agent_rollout(
    State(state): State<TensaServerState>,
    Path(id): Path<String>,
    Json(req): Json<AgentRolloutHttpRequest>,
) -> impl IntoResponse {
    if crate::train_manager(&state)
        .session_model_path(&id)
        .is_none()
    {
        return api_error(
            StatusCode::NOT_FOUND,
            "not_found",
            format!("training session `{id}` not found"),
        );
    }
    if req.turns.is_empty() || req.turns.len() > 16 {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "turns must contain 1..=16 assistant responses",
        );
    }
    if req.prompt.len() > MAX_HTTP_TURN_BYTES
        || req.turns.iter().any(|t| t.len() > MAX_HTTP_TURN_BYTES)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            format!("prompt and each turn must be <= {MAX_HTTP_TURN_BYTES} bytes"),
        );
    }
    if req
        .prompt_tokens
        .is_some_and(|n| n == 0 || n > MAX_HTTP_PROMPT_TOKENS)
    {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            format!("promptTokens must be in 1..={MAX_HTTP_PROMPT_TOKENS}"),
        );
    }
    if req.peer_rewards.len() > MAX_HTTP_PEER_REWARDS {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            format!("peerRewards must contain <= {MAX_HTTP_PEER_REWARDS} items"),
        );
    }
    if let Some(ref spec) = req.verifier
        && let Err((st, code, msg)) = validate_http_verifier_spec(spec, "verifier")
    {
        return api_error(st, code, msg);
    }

    let joined = tokio::task::spawn_blocking(move || {
        let reg = ToolRegistry::with_builtins();
        let prompt_tokens = req
            .prompt_tokens
            .unwrap_or_else(|| req.prompt.split_whitespace().count().max(1));
        let mut idx = 0usize;
        let mut ep = run_multi_turn_episode(
            &req.prompt,
            prompt_tokens,
            &reg,
            req.max_turns,
            |_transcript| {
                let text = req.turns.get(idx).cloned().unwrap_or_default();
                idx += 1;
                let tok_cnt = text.split_whitespace().count().max(1);
                Ok((text, tok_cnt))
            },
        )
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                "agent_rollout_error",
                e.to_string(),
            )
        })?;

        if let Some(ref spec) = req.verifier {
            let v = RewardVerifier::from_spec(spec, 5_000)
                .map_err(|e| (StatusCode::BAD_REQUEST, "verifier_error", e.to_string()))?;
            ep.reward = v
                .score(&req.prompt, &ep.final_answer, &req.expected)
                .map_err(|e| (StatusCode::BAD_REQUEST, "verifier_error", e.to_string()))?;
        }
        let assistant_loss_mask = build_assistant_only_loss_mask(&ep.spans);
        let mut all_rewards = vec![ep.reward];
        all_rewards.extend(req.peer_rewards.iter().copied());
        let group_advantages = compute_group_advantages(&all_rewards, req.advantage_kind);
        Ok::<serde_json::Value, (StatusCode, &'static str, String)>(serde_json::json!({
            "sessionId": id,
            "episode": ep,
            "assistantLossMask": assistant_loss_mask,
            "groupAdvantages": group_advantages,
        }))
    })
    .await;

    match joined {
        Ok(Ok(val)) => (StatusCode::OK, Json(val)).into_response(),
        Ok(Err((st, code, msg))) => api_error(st, code, msg),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            format!("agent rollout worker panicked: {e}"),
        ),
    }
}

/// `POST /v1/train/audio-flywheel`
pub async fn post_audio_flywheel(
    State(state): State<TensaServerState>,
    Json(req): Json<AudioFlywheelHttpRequest>,
) -> impl IntoResponse {
    let cfg = crate::train_manager(&state).config().clone();
    let out_roots: Vec<PathBuf> = cfg.allowed_output_root.into_iter().collect();
    let joined = tokio::task::spawn_blocking(move || match req {
        AudioFlywheelHttpRequest::PlanTtsSynth {
            phrases,
            speakers,
            speeds,
            audio_out_dir,
        } => {
            let safe_out = validate_scoped_path(&audio_out_dir, "audioOutDir", &out_roots, false)?;
            let jobs =
                plan_tts_synthesis_jobs(&phrases, &speakers, &speeds, &safe_out).map_err(|e| {
                    (
                        StatusCode::BAD_REQUEST,
                        "audio_flywheel_error",
                        e.to_string(),
                    )
                })?;
            Ok(serde_json::json!({ "jobs": jobs }))
        }
        AudioFlywheelHttpRequest::TtsToAsr {
            candidates,
            out_dir,
            config,
        } => {
            let safe_out = validate_scoped_path(&out_dir, "outDir", &out_roots, false)?;
            let rep = build_asr_dataset_from_tts(&candidates, &safe_out, &config).map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    "audio_flywheel_error",
                    e.to_string(),
                )
            })?;
            serde_json::to_value(rep).map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "serialization_error",
                    e.to_string(),
                )
            })
        }
        AudioFlywheelHttpRequest::MineTtsDpo {
            groups,
            out_dir,
            weights,
        } => {
            let safe_out = validate_scoped_path(&out_dir, "outDir", &out_roots, false)?;
            let rep = mine_tts_preference_dataset(&groups, &safe_out, weights).map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    "audio_flywheel_error",
                    e.to_string(),
                )
            })?;
            serde_json::to_value(rep).map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "serialization_error",
                    e.to_string(),
                )
            })
        }
    })
    .await;

    match joined {
        Ok(Ok(val)) => (StatusCode::OK, Json(val)).into_response(),
        Ok(Err((st, code, msg))) => api_error(st, code, msg),
        Err(e) => api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            format!("audio flywheel worker panicked: {e}"),
        ),
    }
}

/// Unified local execution mode for `POST /v1/train/jobs` (`clade:DES-556` §3).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalUnifiedMethod {
    /// Full-parameter BF16 SFT.
    FullFt,
    /// Full-parameter BF16 + Group-STE QAT (`4` or `8` bits) with optional bit-exact export.
    FullQat {
        /// Quantization bit width (`4` or `8`).
        bits: u32,
        /// Whether to write bit-exact MLX-affine quantized Safetensors alongside BF16.
        export_quantized: bool,
    },
    /// 1 MiB Chunked Online or Offline Top-K KL Distillation.
    Distill {
        /// Optional online teacher model directory.
        teacher_model: Option<PathBuf>,
        /// Optional offline precomputed Top-K cache JSONL path.
        teacher_cache: Option<PathBuf>,
    },
}

/// Executes Full-FT, Group-STE QAT, or 1 MiB Top-K Distillation natively on the local single GPU
/// inside `POST /v1/train/jobs`, streaming live progress events and sealing `tensa.artifact/1`.
#[allow(clippy::too_many_arguments, clippy::disallowed_methods)]
pub(crate) fn run_studio_full_or_distill_job(
    backend: Arc<tensa::DefaultBackend>,
    model_dir: &FsPath,
    data_file: &FsPath,
    eval_file: Option<&FsPath>,
    out_dir: &FsPath,
    method: &LocalUnifiedMethod,
    epochs: usize,
    lr: f32,
    fp8_cfg: Fp8TrainConfig,
    varlen_packing: bool,
    max_seq_len: usize,
    system_prompt: Option<&str>,
    started: Instant,
    state_arc: &Arc<RwLock<TrainJobInfo>>,
    events_tx: &broadcast::Sender<TrainJobEvent>,
    cancel_flag: &AtomicBool,
    pause_ctrl: &crate::train::PauseControl,
) -> Result<SftJobReport, String> {
    if let Ok(mut g) = state_arc.write() {
        g.phase = "loading_model".to_owned();
        g.phase_detail = Some("Loading BF16 base weights for unified local training…".to_owned());
    }
    let model =
        CausalLmModel::load_with_quant(Arc::clone(&backend), model_dir, BaseQuantMode::Bf16)
            .map_err(|e| format!("failed to load BF16 base model for full/QAT/distill: {e}"))?
            .with_system_prompt(system_prompt);
    let model_type = model.config().model_type.clone();
    let chat_template = model.chat_template().clone();
    let eos = model.config().eos_token_ids.first().copied();

    if let Ok(mut g) = state_arc.write() {
        g.phase = "tokenizing".to_owned();
        g.phase_detail =
            Some("Tokenizing dataset for unified local Full-FT / QAT / 1 MiB Distill…".to_owned());
    }
    let all_ds = load_sft_jsonl_with_template(
        data_file,
        model.tokenizer(),
        &chat_template,
        eos,
        max_seq_len,
    )
    .map_err(|e| format!("dataset load failed: {e}"))?;
    if all_ds.is_empty() {
        return Err("dataset produced 0 trainable examples".to_owned());
    }
    let (examples, val_examples) = if let Some(ep) = eval_file {
        let ev =
            load_sft_jsonl_with_template(ep, model.tokenizer(), &chat_template, eos, max_seq_len)
                .map_err(|e| format!("eval dataset load failed: {e}"))?;
        (all_ds, ev)
    } else {
        split_train_val(&all_ds, 0.1, 42)
    };

    let mut full_cfg = CausalFullConfig {
        optimizer_8bit: true,
        fp8: fp8_cfg,
        ..CausalFullConfig::default()
    };
    if let LocalUnifiedMethod::FullQat { bits, .. } = method {
        full_cfg.qat = Some(QatRecipe {
            default_scheme: Some(QatModuleSpec::mlx_affine(*bits, 64)),
            rules: Vec::new(),
            warmup_steps: 0,
            clip_grad_outside_range: false,
        });
    }

    let mut trainer = CausalFullTrainer::new(model, full_cfg)
        .map_err(|e| format!("CausalFullTrainer init failed: {e}"))?;
    let trainable_params = trainer.trainable_param_count() as u64;

    // Optional online teacher or offline cache for 1 MiB distillation.
    let (online_teacher, offline_cache) = match method {
        LocalUnifiedMethod::Distill {
            teacher_model: Some(tdir),
            ..
        } => {
            let t = CausalLmModel::load_with_quant(
                Arc::clone(&backend),
                tdir,
                BaseQuantMode::Q4 { group_size: 64 },
            )
            .map_err(|e| format!("failed to load online teacher `{}`: {e}", tdir.display()))?;
            (Some(t), None)
        }
        LocalUnifiedMethod::Distill {
            teacher_cache: Some(cpath),
            ..
        } => {
            let raw = read_bounded_utf8_file(cpath, "teacherCache").map_err(|(_, _, msg)| msg)?;
            let mut map = HashMap::new();
            for line in raw.lines().filter(|l| !l.trim().is_empty()) {
                let rec: OfflineTopkRecord = serde_json::from_str(line)
                    .map_err(|e| format!("invalid OfflineTopkRecord in teacherCache: {e}"))?;
                map.insert(rec.input_ids.clone(), rec);
            }
            (None, Some(map))
        }
        LocalUnifiedMethod::Distill { .. } => {
            return Err("distill method requires `teacherModel` or `teacherCache`".to_owned());
        }
        _ => (None, None),
    };
    let distill_cfg = ChunkedDistillConfig::default();

    // Optional Varlen BFD packing preserving per-document CausalExample boundaries (so
    // `forward_backward_sft_batch` encodes per-doc PackedSeq & resets RoPE to 0 per document).
    let train_batches: Vec<Vec<CausalExample>> =
        if varlen_packing && !matches!(method, LocalUnifiedMethod::Distill { .. }) {
            let pack_cap = max_seq_len.max(64);
            match pack_varlen_sequences(
                &examples,
                VarlenPackConfig {
                    pack_tokens: pack_cap,
                    ..VarlenPackConfig::default()
                },
            ) {
                Ok(packed) => packed
                    .bins
                    .into_iter()
                    .map(|b| b.to_document_examples())
                    .filter(|docs| !docs.is_empty())
                    .collect(),
                Err(_) => examples.into_iter().map(|ex| vec![ex]).collect(),
            }
        } else {
            examples.into_iter().map(|ex| vec![ex]).collect()
        };

    let total_steps = (train_batches.len() * epochs).max(1);
    let total_train_docs: usize = train_batches.iter().map(Vec::len).sum();
    let _ = events_tx.send(TrainJobEvent::Started {
        model_type: model_type.clone(),
        train_examples: total_train_docs,
        val_examples: val_examples.len(),
        total_steps,
        epochs,
        rank: 0,
    });
    if let Ok(mut g) = state_arc.write() {
        g.phase = "training".to_owned();
        g.total_steps = total_steps;
        g.epochs = epochs;
        g.phase_detail = Some(format!("Running local {method:?} ({total_steps} steps)…"));
    }

    let mut step = 0_u64;
    let mut initial_train_nll = 0.0_f64;
    let mut final_train_nll = 0.0_f64;
    let mut initial_val_nll = None;
    let mut best_val_nll: Option<f64> = None;
    let mut epochs_completed = 0usize;
    let mut cancelled = false;
    let is_qat = matches!(method, LocalUnifiedMethod::FullQat { .. });

    for ep in 1..=epochs {
        for batch_docs in &train_batches {
            if pause_ctrl.wait_if_paused(cancel_flag) {
                cancelled = true;
                break;
            }
            let step_started = Instant::now();
            let batch_tokens: usize = batch_docs.iter().map(CausalExample::seq_len).sum();
            trainer.zero_grad().map_err(|e| e.to_string())?;
            if is_qat {
                // Activate Group-STE fake quantization before forward/backward so QAT gradients
                // flow through the quantized weights rather than plain BF16.
                let _ = trainer
                    .apply_qat_weights_auto()
                    .map_err(|e| format!("apply_qat_weights_auto failed: {e}"))?;
            }
            let doc_refs: Vec<&CausalExample> = batch_docs.iter().collect();
            let nll = if let Some(ref teacher) = online_teacher {
                let topk = trainer
                    .extract_teacher_topk_1mib(
                        teacher,
                        &doc_refs,
                        distill_cfg.top_k,
                        distill_cfg.temperature,
                        distill_cfg.softcap,
                        distill_cfg.renormalize_teacher_topk,
                        None,
                    )
                    .map_err(|e| format!("teacher top-k extraction failed: {e}"))?;
                let st = trainer
                    .forward_backward_distill_batch(
                        &doc_refs,
                        &topk,
                        None,
                        None,
                        &distill_cfg,
                        1.0,
                        true,
                    )
                    .map_err(|e| format!("distill backward failed: {e}"))?;
                st.total_loss
            } else if let Some(ref cache) = offline_cache {
                let ex = doc_refs[0];
                let rec = cache
                    .get(&ex.input_ids)
                    .ok_or_else(|| "offline teacherCache miss for training example".to_owned())?;
                let expected_entries = ex
                    .seq_len()
                    .checked_mul(rec.top_k)
                    .ok_or_else(|| "offline teacherCache size overflow".to_owned())?;
                if rec.top_k == 0
                    || rec.topk_ids.len() != expected_entries
                    || rec.topk_logprobs.len() != expected_entries
                {
                    return Err(format!(
                        "offline teacherCache shape mismatch: expected {expected_entries} entries \
                         (seq_len={} x top_k={}), got ids={} logprobs={}",
                        ex.seq_len(),
                        rec.top_k,
                        rec.topk_ids.len(),
                        rec.topk_logprobs.len()
                    ));
                }
                let topk = DeviceTeacherTopK {
                    topk_ids: backend
                        .device_buffer_from_slice(&rec.topk_ids)
                        .map_err(|e| e.to_string())?,
                    topk_probs: backend
                        .device_buffer_from_slice(
                            &rec.topk_logprobs
                                .iter()
                                .map(|lp| lp.exp())
                                .collect::<Vec<_>>(),
                        )
                        .map_err(|e| e.to_string())?,
                    seq_len: ex.seq_len(),
                    top_k: rec.top_k,
                };
                let st = trainer
                    .forward_backward_distill_batch(
                        &[ex],
                        &topk,
                        None,
                        None,
                        &distill_cfg,
                        1.0,
                        true,
                    )
                    .map_err(|e| format!("offline distill backward failed: {e}"))?;
                st.total_loss
            } else {
                let stats = trainer
                    .forward_backward_sft_batch(&doc_refs, 1.0)
                    .map_err(|e| format!("full/QAT forward_backward failed: {e}"))?;
                let sum: f64 = stats.iter().map(|s| s.mean_nll).sum();
                sum / (stats.len().max(1) as f64)
            };

            let _ = trainer
                .optim_step(lr)
                .map_err(|e| format!("optim_step failed: {e}"))?;
            let step_secs = step_started.elapsed().as_secs_f64().max(1e-6);
            let tok_per_sec = (batch_tokens as f64) / step_secs;
            step += 1;
            if step == 1 {
                initial_train_nll = nll;
            }
            final_train_nll = nll;
            let progress = (step as f64 / total_steps as f64).clamp(0.0, 1.0);
            let sync_fp8 = step == 1 || step.is_multiple_of(5) || step as usize == total_steps;
            let fp8_tel = trainer.fp8_telemetry(sync_fp8);
            if let Ok(mut g) = state_arc.write() {
                g.step = step;
                g.current_epoch = ep;
                g.progress = progress;
                g.train_nll = Some(nll);
                g.tokens_per_sec = Some(tok_per_sec);
                g.elapsed_secs = Some(started.elapsed().as_secs_f64());
                if fp8_tel.is_some() {
                    g.fp8_telemetry = fp8_tel;
                }
            }
            let _ = events_tx.send(TrainJobEvent::Step {
                epoch: ep,
                epochs,
                step,
                total_steps,
                progress,
                lr,
                train_nll: nll,
                grad_norm: 0.0,
                tok_per_sec,
                fp8: fp8_tel,
            });
        }
        if cancelled {
            break;
        }
        epochs_completed = ep;
        if !val_examples.is_empty() {
            let mut v_sum = 0.0_f64;
            let mut v_cnt = 0usize;
            for vex in val_examples.iter().take(16) {
                if let Ok(out) = trainer.forward_logprobs(vex)
                    && out.mean_nll.is_finite()
                {
                    v_sum += out.mean_nll;
                    v_cnt += 1;
                }
            }
            if v_cnt > 0 {
                let val_nll = v_sum / (v_cnt as f64);
                if initial_val_nll.is_none() {
                    initial_val_nll = Some(val_nll);
                }
                let improved = best_val_nll.is_none_or(|b| val_nll < b);
                if improved {
                    best_val_nll = Some(val_nll);
                }
                if let Ok(mut g) = state_arc.write() {
                    g.val_nll = Some(val_nll);
                    g.best_val_nll = best_val_nll;
                }
                let _ = events_tx.send(TrainJobEvent::Eval {
                    epoch: ep,
                    epochs,
                    step,
                    val_nll,
                    best_val_nll: best_val_nll.unwrap_or(val_nll),
                    improved,
                    early_stopped: false,
                });
            }
        }
    }

    if let Ok(mut g) = state_arc.write() {
        g.phase = "exporting".to_owned();
        g.phase_detail = Some("Exporting weights & sealing tensa.artifact/1 manifest…".to_owned());
    }
    std::fs::create_dir_all(out_dir).map_err(|e| format!("failed to create outDir: {e}"))?;
    let artifact_kind = match method {
        LocalUnifiedMethod::FullQat {
            export_quantized: true,
            ..
        } => {
            trainer
                .export_quantized_mlx_safetensors(out_dir, Some(model_dir))
                .map_err(|e| format!("quantized QAT export failed: {e}"))?;
            ArtifactKind::QuantizedQat
        }
        LocalUnifiedMethod::Distill { .. } => {
            trainer
                .export_safetensors_sharded(out_dir, Some(model_dir))
                .map_err(|e| format!("distilled checkpoint export failed: {e}"))?;
            ArtifactKind::DistilledStudent
        }
        _ => {
            trainer
                .export_safetensors_sharded(out_dir, Some(model_dir))
                .map_err(|e| format!("sharded Safetensors export failed: {e}"))?;
            ArtifactKind::FullWeights
        }
    };
    let base_model_id_str = model_dir.display().to_string();
    let tok_json_path = model_dir.join("tokenizer.json");
    seal_artifact_dir(
        out_dir,
        &SealArtifactParams {
            kind: artifact_kind,
            model_type: &model_type,
            base_model_id: Some(&base_model_id_str),
            base_model_revision: None,
            chat_template: &chat_template,
            tokenizer: None,
            tokenizer_json_path: tok_json_path.is_file().then_some(tok_json_path.as_path()),
            step,
            trainable_params: Some(trainable_params),
            eval_summary: None,
        },
    )
    .map_err(|e| format!("failed to seal tensa.artifact/1 manifest: {e}"))?;

    Ok(SftJobReport {
        model_type,
        out_dir: out_dir.display().to_string(),
        train_examples: total_train_docs,
        val_examples: val_examples.len(),
        steps_completed: step,
        epochs_completed,
        early_stopped: false,
        cancelled,
        initial_train_nll,
        final_train_nll,
        initial_val_nll,
        best_val_nll,
        elapsed_secs: started.elapsed().as_secs_f64(),
        comparisons: Vec::new(),
        fp8_telemetry: trainer.fp8_telemetry(true),
    })
}
