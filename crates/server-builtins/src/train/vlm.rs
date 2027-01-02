//! Managed async HTTP training endpoint (`POST /v1/train/vlm/sft`) integrated with
//! [`super::TrainSessionManager`] job lifecycle, pause/cancel coordination, SSE progress events,
//! and `tensa.artifact/1` registry registration.
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use tensa::tensor::Device;
use tensa_core::Backend;
use tensa_lm_train::{
    ArtifactEvalSummary, ChatTemplate, HARD_MAX_IMAGES_PER_EXAMPLE, LlmTrainPolicy,
    ProjectorTrainPolicy, TrainJobEvent, TrainPrecision, VisionArchKind, VisionTrainPolicy,
    VlmModelSpec, VlmSftConfig, VlmSftTrainer, VlmSubmoduleConfig,
    load_vlm_sft_jsonl_for_model_dir, resolve_image_sandbox_root,
};
use tensa_server::TensaServerState;
use tokio::sync::broadcast;
use uuid::Uuid;

use super::{
    manager::{JobHandle, PauseControl},
    types::{
        EVENT_CHANNEL_CAPACITY, MAX_SEQ_LEN, TrainApiError, TrainJobInfo, resolve_model_path_async,
        resolve_output_dir,
    },
};

const MAX_STRING_FIELD_BYTES: usize = 512;
const MAX_VLM_EPOCHS: usize = 100;
const MAX_VLM_PIXELS: usize = 4096 * 4096;

/// `POST /v1/train/vlm/sft` request body.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StartVlmSftJobRequest {
    /// Local VLM checkpoint directory or nano preset (`nano-qwen2.5-vl`, `nano-qwen3-vl`,
    /// `nano-gemma3`, `nano-pixtral`).
    pub model: String,
    /// Multimodal OpenAI/HF JSONL dataset path.
    #[serde(alias = "dataPath")]
    pub dataset: String,
    /// Output directory for the sealed `tensa.artifact/1` VLM bundle.
    #[serde(alias = "outDir")]
    pub output: String,
    /// Optional sandbox root for resolving relative image paths inside `dataset`.
    #[serde(default)]
    pub image_root: Option<String>,
    /// Vision tower policy (`frozen`, `lora`, `full`; defaults to `frozen`).
    #[serde(default)]
    pub vision_policy: Option<String>,
    /// Projector policy (`full`, `lora`, `frozen`; defaults to `full`).
    #[serde(default)]
    pub projector_policy: Option<String>,
    /// Causal LM policy (`lora`, `qlora`, `full`, `fp8`; defaults to `lora`).
    #[serde(default)]
    pub llm_policy: Option<String>,
    /// Training precision (`bf16`, `fp8`, `q4`, `q8`; defaults to `bf16`).
    #[serde(default)]
    pub precision: Option<String>,
    /// Low-rank adapter rank `r` (`1..=512`; defaults to `16`).
    #[serde(default, alias = "rank")]
    pub lora_rank: Option<usize>,
    /// Low-rank adapter scaling alpha (defaults to `2 * loraRank`).
    #[serde(default, alias = "alpha")]
    pub lora_alpha: Option<f32>,
    /// Relative LR multiplier for vision parameters (defaults to `0.1`).
    #[serde(default)]
    pub vision_lr_scale: Option<f32>,
    /// Relative LR multiplier for projector parameters (defaults to `2.0`).
    #[serde(default)]
    pub projector_lr_scale: Option<f32>,
    /// Relative LR multiplier for LLM parameters (defaults to `1.0`).
    #[serde(default)]
    pub llm_lr_scale: Option<f32>,
    /// Optional Group-STE QAT bit-width (`4` or `8`).
    #[serde(default)]
    pub qat_bits: Option<u32>,
    /// Quantization group size (`32`, `64`, or `128`; defaults to `64`).
    #[serde(default)]
    pub group_size: Option<u32>,
    /// Delayed Group-STE QAT start step (defaults to `0`).
    #[serde(default)]
    pub qat_start_step: Option<u64>,
    /// Number of training epochs (`1..=100`; defaults to `3`).
    #[serde(default)]
    pub epochs: Option<usize>,
    /// Gradient accumulation micro-steps per optimizer step (`1..=128`; defaults to `1`).
    #[serde(default)]
    pub grad_accum: Option<usize>,
    /// Optional cap on total optimizer steps.
    #[serde(default)]
    pub max_steps: Option<usize>,
    /// Peak AdamW learning rate (defaults to `1e-4`).
    #[serde(default)]
    pub lr: Option<f32>,
    /// Decoupled AdamW weight decay (defaults to `1e-2`).
    #[serde(default)]
    pub weight_decay: Option<f32>,
    /// Global L2 gradient clip norm (defaults to `1.0`).
    #[serde(default)]
    pub grad_clip: Option<f32>,
    /// Linear LR warmup steps (defaults to `0`).
    #[serde(default)]
    pub warmup_steps: Option<usize>,
    /// Maximum aligned image area in pixels (`64..=16777216`; defaults to `1048576`).
    #[serde(default)]
    pub max_image_pixels: Option<usize>,
    /// Maximum sequence length in tokens (`16..=MAX_SEQ_LEN`; defaults to `2048`).
    #[serde(default)]
    pub max_seq_len: Option<usize>,
    /// Maximum images per training example (`1..=16`; defaults to `8`).
    #[serde(default)]
    pub max_images_per_example: Option<usize>,
    /// Enable 8-bit block-quantized AdamW (defaults to `false`).
    #[serde(default)]
    pub optimizer_8bit: Option<bool>,
    /// Enable per-layer activation gradient checkpointing (defaults to `false`).
    #[serde(default)]
    pub grad_checkpoint: Option<bool>,
    /// Deterministic PRNG seed (defaults to `42`).
    #[serde(default)]
    pub seed: Option<u64>,
}

fn validate_short_field(val: &str, name: &str) -> Result<(), TrainApiError> {
    if val.is_empty() || val.len() > MAX_STRING_FIELD_BYTES {
        return Err(TrainApiError::bad_request(format!(
            "`{name}` must be 1..={MAX_STRING_FIELD_BYTES} bytes"
        )));
    }
    if val.as_bytes().contains(&0) {
        return Err(TrainApiError::bad_request(format!(
            "`{name}` must not contain NUL bytes"
        )));
    }
    Ok(())
}

fn parse_nano_vlm_preset(raw: &str) -> Option<VlmModelSpec> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "nano" | "nano-qwen2.5-vl" | "nano-qwen2_5_vl" => {
            Some(VlmModelSpec::nano(VisionArchKind::Qwen2_5Vl, 256))
        }
        "nano-qwen3-vl" | "nano-qwen3_vl" => Some(VlmModelSpec::nano(VisionArchKind::Qwen3Vl, 256)),
        "nano-gemma3" | "nano-gemma3-siglip" => {
            Some(VlmModelSpec::nano(VisionArchKind::Gemma3Siglip, 256))
        }
        "nano-pixtral" | "nano-llava" => {
            Some(VlmModelSpec::nano(VisionArchKind::PixtralLlava, 256))
        }
        _ => None,
    }
}

/// `POST /v1/train/vlm/sft` — validates multimodal VLM inputs, acquires a single-GPU slot from
/// [`super::TrainSessionManager`], launches the managed async VLM SFT job, and registers the
/// sealed `tensa.artifact/1` output bundle on completion.
#[allow(clippy::disallowed_methods, clippy::too_many_lines)]
pub(super) async fn start_vlm_sft_job(
    State(state): State<TensaServerState>,
    Json(req): Json<StartVlmSftJobRequest>,
) -> Response {
    if let Err(e) = validate_short_field(req.model.trim(), "model") {
        return e.into_response();
    }
    if let Err(e) = validate_short_field(req.dataset.trim(), "dataset") {
        return e.into_response();
    }
    if let Err(e) = validate_short_field(req.output.trim(), "output") {
        return e.into_response();
    }

    let mgr = crate::train_manager(&state);
    let permit = match Arc::clone(&mgr.session_slots).try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            return TrainApiError::capacity(format!(
                "maximum concurrent GPU training slots ({}) reached; wait for an active job or \
                 close a training session first",
                mgr.config.max_sessions
            ))
            .into_response();
        }
    };

    let (spec, model_dir_opt) = if let Some(preset) = parse_nano_vlm_preset(&req.model) {
        (preset, None)
    } else {
        let model_dir =
            match resolve_model_path_async(&req.model, &mgr.config.allowed_model_roots).await {
                Ok(p) => p,
                Err(e) => return e.into_response(),
            };
        match VlmModelSpec::from_model_dir(&model_dir) {
            Ok(s) => (s, Some(model_dir)),
            Err(e) => {
                return TrainApiError::bad_request(format!("invalid VLM model config.json: {e}"))
                    .into_response();
            }
        }
    };

    let allowed_out = mgr.config.allowed_output_root.as_deref();
    let dataset_path = match resolve_output_dir(req.dataset.trim(), "dataset", allowed_out, true) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let out_dir = match resolve_output_dir(req.output.trim(), "output", allowed_out, false) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let image_root = if let Some(ref raw_root) = req.image_root
        && !raw_root.trim().is_empty()
    {
        match resolve_output_dir(raw_root.trim(), "imageRoot", allowed_out, true) {
            Ok(p) => p,
            Err(e) => return e.into_response(),
        }
    } else {
        resolve_image_sandbox_root(&dataset_path, None)
    };

    let lora_rank = req.lora_rank.unwrap_or(16);
    if lora_rank == 0 || lora_rank > 512 {
        return TrainApiError::bad_request("`loraRank` must be in 1..=512".to_owned())
            .into_response();
    }
    let group_size = req.group_size.unwrap_or(64);
    let precision_raw = req.precision.as_deref().unwrap_or("bf16");
    let precision = match TrainPrecision::parse_with_options(precision_raw, group_size, None, None)
    {
        Ok(p) => p,
        Err(e) => return TrainApiError::bad_request(e.to_string()).into_response(),
    };
    let vision_policy = match VisionTrainPolicy::parse_with_lora(
        req.vision_policy.as_deref().unwrap_or("frozen"),
        lora_rank,
        req.lora_alpha,
    ) {
        Ok(p) => p,
        Err(e) => return TrainApiError::bad_request(e.to_string()).into_response(),
    };
    let projector_policy = match ProjectorTrainPolicy::parse_with_lora(
        req.projector_policy.as_deref().unwrap_or("full"),
        lora_rank,
        req.lora_alpha,
    ) {
        Ok(p) => p,
        Err(e) => return TrainApiError::bad_request(e.to_string()).into_response(),
    };
    let qlora_bits = match precision {
        TrainPrecision::Q8 { .. } => 8,
        _ => 4,
    };
    let llm_raw = req.llm_policy.as_deref().unwrap_or("lora");
    let llm_policy = match LlmTrainPolicy::parse_with_options(
        llm_raw,
        lora_rank,
        req.lora_alpha,
        qlora_bits,
        group_size,
    ) {
        Ok(p) => p,
        Err(e) => return TrainApiError::bad_request(e.to_string()).into_response(),
    };

    let epochs = req.epochs.unwrap_or(3);
    if epochs == 0 || epochs > MAX_VLM_EPOCHS {
        return TrainApiError::bad_request(format!("`epochs` must be in 1..={MAX_VLM_EPOCHS}"))
            .into_response();
    }
    let grad_accum = req.grad_accum.unwrap_or(1);
    if grad_accum == 0 || grad_accum > 128 {
        return TrainApiError::bad_request("`gradAccum` must be in 1..=128".to_owned())
            .into_response();
    }
    let lr = req.lr.unwrap_or(1e-4);
    if !lr.is_finite() || lr <= 0.0 || lr > 1.0 {
        return TrainApiError::bad_request("`lr` must be finite in (0, 1]".to_owned())
            .into_response();
    }
    let max_image_pixels = req.max_image_pixels.unwrap_or(1024 * 1024);
    if !(64..=MAX_VLM_PIXELS).contains(&max_image_pixels) {
        return TrainApiError::bad_request(format!(
            "`maxImagePixels` must be in 64..={MAX_VLM_PIXELS}"
        ))
        .into_response();
    }
    let max_seq_len = req.max_seq_len.unwrap_or(2048);
    if !(16..=MAX_SEQ_LEN).contains(&max_seq_len) {
        return TrainApiError::bad_request(format!("`maxSeqLen` must be in 16..={MAX_SEQ_LEN}"))
            .into_response();
    }
    let max_images = req.max_images_per_example.unwrap_or(8);
    if max_images == 0 || max_images > HARD_MAX_IMAGES_PER_EXAMPLE {
        return TrainApiError::bad_request(format!(
            "`maxImagesPerExample` must be in 1..={HARD_MAX_IMAGES_PER_EXAMPLE}"
        ))
        .into_response();
    }

    let train_cfg = VlmSftConfig {
        submodules: VlmSubmoduleConfig {
            vision_policy,
            projector_policy,
            llm_policy,
            vision_lr_scale: req.vision_lr_scale.unwrap_or(0.1),
            projector_lr_scale: req.projector_lr_scale.unwrap_or(2.0),
            llm_lr_scale: req.llm_lr_scale.unwrap_or(1.0),
            qat_bits: req.qat_bits,
            qat_group_size: group_size,
            qat_start_step: req.qat_start_step.unwrap_or(0),
        },
        precision,
        lr,
        weight_decay: req.weight_decay.unwrap_or(1e-2),
        max_grad_norm: req.grad_clip.unwrap_or(1.0),
        epochs,
        grad_accum,
        warmup_steps: req.warmup_steps.unwrap_or(0),
        max_steps: req.max_steps,
        optimizer_8bit: req.optimizer_8bit.unwrap_or(false),
        grad_checkpoint: req.grad_checkpoint.unwrap_or(false),
        log_every: 1,
        seed: req.seed.unwrap_or(42),
        base_model_id: Some(req.model.trim().to_owned()),
    };
    if let Err(e) = train_cfg.validate() {
        return TrainApiError::bad_request(e.to_string()).into_response();
    }

    let job_id = format!("vlm_{}", Uuid::new_v4().simple());
    let created_at_unix_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());

    let rationale = format!(
        "VLM SFT ({}, vision={}, projector={}, llm={}, precision={})",
        spec.arch.as_str(),
        vision_policy.label(),
        projector_policy.label(),
        llm_policy.label(),
        precision.as_str(),
    );
    let initial_info = TrainJobInfo {
        job_id: job_id.clone(),
        status: "running".to_owned(),
        phase: "loading_dataset".to_owned(),
        phase_detail: Some(format!("Loading VLM dataset {}…", dataset_path.display())),
        model: req.model.trim().to_owned(),
        out_dir: out_dir.display().to_string(),
        quant: precision.as_str().to_owned(),
        precision: precision.as_str().to_owned(),
        fp8_telemetry: None,
        rank: lora_rank,
        epochs,
        current_epoch: 0,
        step: 0,
        total_steps: 0,
        progress: 0.0,
        train_nll: None,
        val_nll: None,
        best_val_nll: None,
        tokens_per_sec: None,
        elapsed_secs: Some(0.0),
        eta_secs: None,
        rationale,
        created_at_unix_s,
        report: None,
        error: None,
    };

    let state_arc = Arc::new(RwLock::new(initial_info.clone()));
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let pause_ctrl = Arc::new(PauseControl::default());
    let (events_tx, _) = broadcast::channel::<TrainJobEvent>(EVENT_CHANNEL_CAPACITY);
    let artifact_registry = Arc::clone(&mgr.artifact_registry);

    mgr.jobs.insert(
        job_id.clone(),
        JobHandle {
            state: Arc::clone(&state_arc),
            cancel: Arc::clone(&cancel_flag),
            pause_ctrl: Arc::clone(&pause_ctrl),
            events: events_tx.clone(),
        },
    );

    let spawn_res = thread::Builder::new()
        .name(format!("tensa-vlm-sft-{job_id}"))
        .spawn(move || {
            let _permit = permit;
            let t0 = Instant::now();
            let outcome = run_vlm_sft_worker(
                spec,
                model_dir_opt.as_deref(),
                &dataset_path,
                &image_root,
                &out_dir,
                train_cfg,
                max_image_pixels,
                max_seq_len,
                max_images,
                &state_arc,
                &cancel_flag,
                &pause_ctrl,
                &events_tx,
                t0,
            );
            match outcome {
                Ok(final_loss) => {
                    artifact_registry.record_dir(out_dir.clone());
                    let elapsed = t0.elapsed().as_secs_f64();
                    if let Ok(mut g) = state_arc.write() {
                        g.status = if cancel_flag.load(Ordering::Acquire) {
                            "cancelled".to_owned()
                        } else {
                            "completed".to_owned()
                        };
                        g.phase = "completed".to_owned();
                        g.phase_detail = Some(format!(
                            "Exported sealed tensa.artifact/1 to {}",
                            out_dir.display()
                        ));
                        g.progress = 1.0;
                        g.train_nll = Some(f64::from(final_loss));
                        g.elapsed_secs = Some(elapsed);
                        g.eta_secs = Some(0.0);
                    }
                    let _ = events_tx.send(TrainJobEvent::Completed {
                        out_dir: out_dir.display().to_string(),
                        final_train_nll: f64::from(final_loss),
                        best_val_nll: Some(f64::from(final_loss)),
                        elapsed_secs: elapsed,
                        comparisons: Vec::new(),
                    });
                }
                Err(err_msg) => {
                    if let Ok(mut g) = state_arc.write() {
                        g.status = "failed".to_owned();
                        g.phase = "failed".to_owned();
                        g.phase_detail = Some(err_msg.clone());
                        g.error = Some(err_msg);
                        g.elapsed_secs = Some(t0.elapsed().as_secs_f64());
                    }
                }
            }
        });

    if let Err(e) = spawn_res {
        mgr.jobs.remove(&job_id);
        return TrainApiError::internal(format!("failed to spawn VLM SFT thread: {e}"))
            .into_response();
    }

    (StatusCode::ACCEPTED, Json(initial_info)).into_response()
}

#[allow(clippy::too_many_arguments, clippy::disallowed_methods)]
fn run_vlm_sft_worker(
    spec: VlmModelSpec,
    model_dir: Option<&Path>,
    dataset_path: &Path,
    image_root: &Path,
    out_dir: &Path,
    train_cfg: VlmSftConfig,
    max_image_pixels: usize,
    max_seq_len: usize,
    max_images: usize,
    state_arc: &Arc<RwLock<TrainJobInfo>>,
    cancel_flag: &Arc<AtomicBool>,
    pause_ctrl: &Arc<PauseControl>,
    events_tx: &broadcast::Sender<TrainJobEvent>,
    t0: Instant,
) -> Result<f32, String> {
    let tok_path_opt: Option<PathBuf> = model_dir
        .map(|d| d.join("tokenizer.json"))
        .filter(|p| p.is_file());

    let data_cfg = spec.data_config(max_image_pixels, max_seq_len, max_images);
    let examples = load_vlm_sft_jsonl_for_model_dir(dataset_path, image_root, model_dir, &data_cfg)
        .map_err(|e| format!("failed to load VLM dataset: {e}"))?;

    if let Ok(mut g) = state_arc.write() {
        g.phase = "loading_model".to_owned();
        g.phase_detail = Some(format!(
            "Loaded {} multimodal examples; initializing VLM trainer…",
            examples.len()
        ));
    }

    match tensa::DefaultBackend::open() {
        Ok(b) => run_vlm_sft_on_backend(
            Arc::new(b),
            spec,
            model_dir,
            tok_path_opt.as_deref(),
            &examples,
            out_dir,
            train_cfg,
            state_arc,
            cancel_flag,
            pause_ctrl,
            events_tx,
            t0,
        ),
        Err(tensa_core::BackendError::NoDevice) => run_vlm_sft_on_backend(
            Arc::new(tensa::cpu::CpuContext::new()),
            spec,
            model_dir,
            tok_path_opt.as_deref(),
            &examples,
            out_dir,
            train_cfg,
            state_arc,
            cancel_flag,
            pause_ctrl,
            events_tx,
            t0,
        ),
        Err(e) => Err(format!("failed to initialize compute backend: {e}")),
    }
}

#[allow(clippy::too_many_arguments, clippy::disallowed_methods)]
fn run_vlm_sft_on_backend<B: tensa::tensor::PrimBackend + tensa_ops::TrainBackend + 'static>(
    backend: Arc<B>,
    spec: VlmModelSpec,
    model_dir: Option<&Path>,
    tok_path_opt: Option<&Path>,
    examples: &[tensa_lm_train::VlmSftExample],
    out_dir: &Path,
    train_cfg: VlmSftConfig,
    state_arc: &Arc<RwLock<TrainJobInfo>>,
    cancel_flag: &Arc<AtomicBool>,
    pause_ctrl: &Arc<PauseControl>,
    events_tx: &broadcast::Sender<TrainJobEvent>,
    t0: Instant,
) -> Result<f32, String> {
    let dev = Device::new(Arc::clone(&backend)).map_err(|e| format!("device init failed: {e}"))?;
    let trainer = VlmSftTrainer::new(&dev, spec, train_cfg)
        .map_err(|e| format!("VLM trainer init failed: {e}"))?;
    if let Some(dir) = model_dir {
        let _ = trainer
            .load_safetensors_dir(dir, false)
            .map_err(|e| format!("weight load failed: {e}"))?;
    }

    let report = trainer
        .fit_with_control(
            examples,
            |m| {
                let elapsed = t0.elapsed().as_secs_f64();
                let progress = if m.total_steps > 0 {
                    (m.step as f64 / m.total_steps as f64).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if let Ok(mut g) = state_arc.write() {
                    g.phase = "training".to_owned();
                    g.phase_detail = Some(format!(
                        "Epoch {}/{} · step {}/{} · loss {:.4}",
                        m.epoch, m.total_epochs, m.step, m.total_steps, m.loss
                    ));
                    g.current_epoch = m.epoch;
                    g.step = m.step as u64;
                    g.total_steps = m.total_steps;
                    g.progress = progress;
                    g.train_nll = Some(f64::from(m.loss));
                    g.tokens_per_sec = Some(m.tok_per_sec);
                    g.elapsed_secs = Some(elapsed);
                }
                let _ = events_tx.send(TrainJobEvent::Step {
                    epoch: m.epoch,
                    epochs: m.total_epochs,
                    step: m.step as u64,
                    total_steps: m.total_steps,
                    progress,
                    lr: m.lr,
                    train_nll: f64::from(m.loss),
                    grad_norm: f64::from(m.grad_norm),
                    tok_per_sec: m.tok_per_sec,
                    fp8: None,
                });
            },
            |_| {},
            || pause_ctrl.wait_if_paused(cancel_flag),
        )
        .map_err(|e| format!("VLM training failed: {e}"))?;

    if let Ok(mut g) = state_arc.write() {
        g.phase = "exporting".to_owned();
        g.phase_detail = Some("Sealing tensa.artifact/1 VLM adapter bundle…".to_owned());
    }

    let chat_tpl =
        model_dir.map_or_else(ChatTemplate::fallback_chatml, ChatTemplate::load_from_dir);
    let mut metrics = BTreeMap::new();
    metrics.insert("initial_loss".to_owned(), f64::from(report.initial_loss));
    metrics.insert("final_loss".to_owned(), f64::from(report.final_loss));
    let eval_summary = ArtifactEvalSummary {
        val_nll: Some(f64::from(report.final_loss)),
        before_val_nll: Some(f64::from(report.initial_loss)),
        judge_win_rate: None,
        metrics,
    };
    trainer
        .export_artifact(
            out_dir,
            Some(&chat_tpl),
            tok_path_opt.as_deref(),
            Some(eval_summary),
        )
        .map_err(|e| format!("VLM artifact export failed: {e}"))?;

    Ok(report.final_loss)
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::disallowed_methods)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use tensa_lm_train::{ARTIFACT_MANIFEST_FILE, encode_rgb8_png};
    use tensa_runtime::{ArtifactStore, JobManager, MemoryDriver, ModelManager, RuntimeConfig};
    use tensa_server::TensaServerState;
    use tower::ServiceExt as _;

    use crate::{
        TensaServerStateExt as _,
        train::{TrainManagerConfig, TrainSessionManager, build_train_v1_router},
    };

    #[derive(Debug)]
    struct TestDriver;
    impl MemoryDriver for TestDriver {
        fn device_name(&self) -> String {
            "TestDevice".to_owned()
        }
        fn device_kind(&self) -> tensa_core::DeviceKind {
            tensa_core::DeviceKind::Cpu
        }
        fn metal_tier(&self) -> Option<tensa_core::MetalTier> {
            None
        }
        fn recommended_max_working_set_bytes(&self) -> u64 {
            16 * 1024 * 1024 * 1024
        }
        fn current_allocated_bytes(&self) -> u64 {
            0
        }
        fn reclaim(&self, f: Box<dyn FnOnce() + Send>) {
            f();
        }
    }

    fn test_state(root: &std::path::Path) -> TensaServerState {
        let rt_dir = root.join("_rt");
        std::fs::create_dir_all(&rt_dir).expect("rt dir");
        let models = ModelManager::new(Arc::new(TestDriver), RuntimeConfig::default());
        let jobs = JobManager::new();
        let artifacts = ArtifactStore::open(&rt_dir).expect("artifacts");
        let cfg = TrainManagerConfig {
            allowed_output_root: Some(root.to_path_buf()),
            ..TrainManagerConfig::default()
        };
        TensaServerState::new(models, jobs, artifacts, "test")
            .with_train(TrainSessionManager::new(cfg))
    }

    #[tokio::test]
    async fn test_should_reject_invalid_vlm_sft_request_and_run_async_job() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let state = test_state(tmp.path());
        let app = build_train_v1_router(state);

        // 1. Write real synthetic PNG + multimodal JSONL inside sandbox root.
        let rgb = vec![180_u8; 8 * 8 * 3];
        let png = encode_rgb8_png(8, 8, &rgb).expect("png");
        std::fs::write(tmp.path().join("sample.png"), &png).expect("write png");
        let record = serde_json::json!({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "sample.png"}},
                        {"type": "text", "text": "color?"}
                    ]
                },
                {"role": "assistant", "content": "gray"}
            ]
        });
        std::fs::write(tmp.path().join("vlm.jsonl"), format!("{record}\n")).expect("write jsonl");

        // 2. Reject path traversal in output directory.
        let bad_req = Request::builder()
            .method("POST")
            .uri("/train/vlm/sft")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({
                    "model": "nano-qwen2.5-vl",
                    "dataset": "vlm.jsonl",
                    "output": "../escape"
                })
                .to_string(),
            ))
            .expect("req");
        let bad_resp = app.clone().oneshot(bad_req).await.expect("resp");
        assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);

        // 3. Submit async VLM SFT job and poll `/train/jobs/{id}` to completion.
        let ok_req = Request::builder()
            .method("POST")
            .uri("/train/vlm/sft")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({
                    "model": "nano-qwen2.5-vl",
                    "dataset": "vlm.jsonl",
                    "output": "vlm_out",
                    "visionPolicy": "frozen",
                    "projectorPolicy": "full",
                    "llmPolicy": "lora",
                    "precision": "bf16",
                    "loraRank": 4,
                    "epochs": 1,
                    "lr": 1e-3,
                    "maxImagePixels": 64
                })
                .to_string(),
            ))
            .expect("req");
        let resp = app.clone().oneshot(ok_req).await.expect("resp");
        assert_eq!(resp.status(), StatusCode::ACCEPTED);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .expect("body");
        let info: serde_json::Value = serde_json::from_slice(&body).expect("json");
        let job_id = info["jobId"].as_str().expect("jobId").to_owned();

        let mut final_status = String::new();
        for _ in 0..120 {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let poll = Request::builder()
                .method("GET")
                .uri(format!("/train/jobs/{job_id}"))
                .body(Body::empty())
                .expect("poll");
            let presp = app.clone().oneshot(poll).await.expect("poll resp");
            assert_eq!(presp.status(), StatusCode::OK);
            let pbody = axum::body::to_bytes(presp.into_body(), 1024 * 1024)
                .await
                .expect("pbody");
            let pval: serde_json::Value = serde_json::from_slice(&pbody).expect("pjson");
            final_status = pval["status"].as_str().unwrap_or("").to_owned();
            if matches!(final_status.as_str(), "completed" | "failed") {
                if final_status == "failed" {
                    panic!("VLM SFT job failed: {}", pval["error"]);
                }
                break;
            }
        }
        assert_eq!(final_status, "completed");
        assert!(
            tmp.path()
                .join("vlm_out")
                .join(ARTIFACT_MANIFEST_FILE)
                .is_file()
        );
        assert!(
            tmp.path()
                .join("vlm_out")
                .join("adapter_config.json")
                .is_file()
        );
    }
}
