//! Local single-GPU Studio job runners for multimodal ASR (`AutAsrTrainer`) and bidirectional
//! cross-encoder Reranker (`RerankerTrainer`) tracks (`POST /v1/train/jobs`).
//!
//! Unlocks local single-GPU execution for `method: "asr"` and `method: "reranker"` directly from
//! Tensa Studio without forcing users onto a remote worker queue.
#![forbid(unsafe_code)]

use std::{
    path::Path as FsPath,
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use tensa::tensor::Device;
use tensa_lm_train::{
    AutAsrModelSpec, AutAsrTrainConfig, AutAsrTrainer, BidirectionalRerankerModel, CausalLmConfig,
    MultimodalWrapperConfig, RerankerConfig, RerankerTrainConfig, RerankerTrainer, SftJobReport,
    TrainJobEvent, load_asr_pairs_jsonl, load_asr_samples_for_model_dir,
    load_reranker_jsonl_with_model_dir, parse_submodule_policy,
};
use tokio::sync::broadcast;

use crate::train::{PauseControl, TrainJobInfo};

/// Local single-GPU specialized track method executed inside `POST /v1/train/jobs`.
#[derive(Debug, Clone)]
pub(crate) enum LocalTrackMethod {
    /// Multimodal AuT / Qwen3-ASR fine-tuning via [`AutAsrTrainer`].
    Asr {
        encoder_policy: String,
        projector_policy: String,
        llm_policy: String,
        kl_coef: f32,
        rank: usize,
    },
    /// Bidirectional cross-encoder listwise reranker via [`RerankerTrainer`].
    Reranker {
        num_layers: Option<usize>,
        qat_bits: Option<u32>,
        teacher_kl_weight: f32,
        base_score_weight: f32,
    },
}

/// Runs a local single-GPU ASR or Reranker job inside the Studio job worker thread.
#[allow(
    clippy::disallowed_methods,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss
)]
pub(crate) fn run_studio_local_track_job(
    backend: Arc<tensa::DefaultBackend>,
    model_dir: &FsPath,
    model_spec_raw: &str,
    data_file: &FsPath,
    eval_file: Option<&FsPath>,
    out_dir: &FsPath,
    method: &LocalTrackMethod,
    epochs: usize,
    lr: f32,
    max_seq_len: usize,
    started: Instant,
    state_arc: &Arc<RwLock<TrainJobInfo>>,
    events_tx: &broadcast::Sender<TrainJobEvent>,
    cancel_flag: &AtomicBool,
    pause_ctrl: &PauseControl,
) -> Result<SftJobReport, String> {
    let dev = Device::new(backend).map_err(|e| format!("device init failed: {e}"))?;
    std::fs::create_dir_all(out_dir).map_err(|e| format!("failed to create outDir: {e}"))?;

    match method {
        LocalTrackMethod::Asr {
            encoder_policy,
            projector_policy,
            llm_policy,
            kl_coef,
            rank,
        } => {
            let enc_pol = parse_submodule_policy(encoder_policy).map_err(|e| e.to_string())?;
            let proj_pol = parse_submodule_policy(projector_policy).map_err(|e| e.to_string())?;
            let llm_pol = parse_submodule_policy(llm_policy).map_err(|e| e.to_string())?;
            let spec_input = if model_dir.is_dir() {
                model_dir.display().to_string()
            } else {
                model_spec_raw.to_owned()
            };
            let spec = AutAsrModelSpec::from_model_spec(&spec_input)
                .map_err(|e| format!("invalid ASR model spec: {e}"))?;
            let eff_rank = (*rank).max(1);
            let wrapper = MultimodalWrapperConfig {
                encoder_policy: enc_pol,
                projector_policy: proj_pol,
                llm_policy: llm_pol,
                adapter_rank: eff_rank,
                adapter_alpha: (eff_rank * 2) as f32,
                qat_bits: 4,
                qat_group_size: 64,
                ..MultimodalWrapperConfig::default()
            };
            if let Ok(mut g) = state_arc.write() {
                g.phase = "tokenizing".to_owned();
                g.phase_detail = Some("Loading audio-text pairs & mel features…".to_owned());
            }
            let pairs = load_asr_pairs_jsonl(data_file)
                .map_err(|e| format!("failed to load ASR dataset: {e}"))?;
            let model_dir_opt = model_dir.is_dir().then_some(model_dir);
            let (samples, total_tokens) =
                load_asr_samples_for_model_dir(&dev, &pairs, &spec, model_dir_opt)
                    .map_err(|e| format!("failed to prepare ASR audio samples: {e}"))?;

            let train_cfg = AutAsrTrainConfig {
                wrapper,
                lr,
                weight_decay: 0.01,
                kl_coef: *kl_coef,
                epochs: epochs.max(1),
                max_grad_norm: 1.0,
                init_adapter: None,
                ..AutAsrTrainConfig::default()
            };
            let trainer = AutAsrTrainer::new(&dev, spec, train_cfg)
                .map_err(|e| format!("AutAsrTrainer init failed: {e}"))?;
            if model_dir.is_dir() {
                let _ = trainer
                    .load_safetensors_dir(model_dir, false)
                    .map_err(|e| format!("failed to load ASR checkpoint weights: {e}"))?;
            }

            let total_steps = epochs.max(1);
            let _ = events_tx.send(TrainJobEvent::Started {
                model_type: "aut_asr".to_owned(),
                train_examples: samples.len(),
                val_examples: 0,
                total_steps,
                epochs: total_steps,
                rank: eff_rank,
            });
            if let Ok(mut g) = state_arc.write() {
                g.phase = "training".to_owned();
                g.total_steps = total_steps;
                g.epochs = total_steps;
                g.phase_detail = Some(format!(
                    "Training local AuT ASR ({} samples, {} tokens)…",
                    samples.len(),
                    total_tokens
                ));
            }

            let mut initial_loss = 0.0_f64;
            let mut final_loss = 0.0_f64;
            let history = trainer
                .fit(&samples, |m| {
                    let _ = pause_ctrl.wait_if_paused(cancel_flag);
                    let loss = f64::from(m.total_loss);
                    if m.epoch == 1 {
                        initial_loss = loss;
                    }
                    final_loss = loss;
                    let elapsed = started.elapsed().as_secs_f64();
                    let progress = (m.epoch as f64 / m.total_epochs.max(1) as f64).clamp(0.0, 1.0);
                    let eta = if progress > 0.01 && progress < 1.0 {
                        Some(elapsed * (1.0 - progress) / progress)
                    } else {
                        None
                    };
                    if let Ok(mut g) = state_arc.write() {
                        g.current_epoch = m.epoch;
                        g.step = m.epoch as u64;
                        g.progress = progress;
                        g.train_nll = Some(loss);
                        g.elapsed_secs = Some(elapsed);
                        g.eta_secs = eta;
                        g.phase_detail = Some(format!(
                            "ASR epoch {}/{} · loss={:.4} · ce={:.4} · kl={:.4} · acc={:.1}%",
                            m.epoch,
                            m.total_epochs,
                            m.total_loss,
                            m.ce_loss,
                            m.kl_loss,
                            m.token_accuracy * 100.0
                        ));
                    }
                    let _ = events_tx.send(TrainJobEvent::Step {
                        step: m.epoch as u64,
                        total_steps: m.total_epochs,
                        epoch: m.epoch,
                        epochs: m.total_epochs,
                        progress,
                        train_nll: loss,
                        lr: m.lr,
                        grad_norm: 0.0,
                        tok_per_sec: if elapsed > 0.0 {
                            (total_tokens * m.epoch) as f64 / elapsed
                        } else {
                            0.0
                        },
                        fp8: None,
                    });
                })
                .map_err(|e| format!("ASR training failed: {e}"))?;

            if let Ok(mut g) = state_arc.write() {
                g.phase = "exporting".to_owned();
                g.phase_detail = Some("Exporting AuT ASR safetensors…".to_owned());
            }
            trainer
                .export_safetensors(out_dir)
                .map_err(|e| format!("ASR export failed: {e}"))?;

            let epochs_completed = history.len();
            let elapsed_secs = started.elapsed().as_secs_f64();
            let _ = events_tx.send(TrainJobEvent::Completed {
                out_dir: out_dir.display().to_string(),
                final_train_nll: final_loss,
                best_val_nll: None,
                elapsed_secs,
                comparisons: Vec::new(),
            });
            Ok(SftJobReport {
                model_type: "aut_asr".to_owned(),
                out_dir: out_dir.display().to_string(),
                train_examples: samples.len(),
                val_examples: 0,
                steps_completed: epochs_completed as u64,
                epochs_completed,
                early_stopped: false,
                cancelled: cancel_flag.load(Ordering::Acquire),
                initial_train_nll: initial_loss,
                final_train_nll: final_loss,
                initial_val_nll: None,
                best_val_nll: None,
                elapsed_secs,
                comparisons: Vec::new(),
                fp8_telemetry: None,
            })
        }
        LocalTrackMethod::Reranker {
            num_layers,
            qat_bits,
            teacher_kl_weight,
            base_score_weight,
        } => {
            if let Ok(mut g) = state_arc.write() {
                g.phase = "tokenizing".to_owned();
                g.phase_detail = Some("Preparing listwise reranker candidate groups…".to_owned());
            }
            let cfg_static = CausalLmConfig::from_file(&model_dir.join("config.json"))
                .map_err(|e| format!("failed to load model config.json: {e}"))?;
            let rr_cfg = RerankerConfig::from_causal_lm_config(
                &cfg_static,
                *num_layers,
                max_seq_len.max(64),
                *qat_bits,
                64,
            );
            rr_cfg
                .validate()
                .map_err(|e| format!("invalid reranker config: {e}"))?;

            let train_groups =
                load_reranker_jsonl_with_model_dir(data_file, Some(model_dir), &rr_cfg)
                    .map_err(|e| format!("failed to load reranker dataset: {e}"))?;
            let eval_groups = match eval_file {
                Some(p) => Some(
                    load_reranker_jsonl_with_model_dir(p, Some(model_dir), &rr_cfg)
                        .map_err(|e| format!("failed to load reranker eval dataset: {e}"))?,
                ),
                None => None,
            };

            let model = BidirectionalRerankerModel::new(&dev, rr_cfg.clone())
                .map_err(|e| format!("reranker model init failed: {e}"))?;
            let _ = model
                .load_pretrained_backbone(model_dir)
                .map_err(|e| format!("failed to load pretrained backbone: {e}"))?;

            let total_epochs = epochs.max(1);
            let trainer = RerankerTrainer::new(
                model,
                RerankerTrainConfig {
                    epochs: total_epochs,
                    batch_size: 4,
                    lr,
                    weight_decay: 0.01,
                    max_grad_norm: 1.0,
                    ce_weight: 1.0,
                    teacher_kl_weight: *teacher_kl_weight,
                    teacher_temperature: 2.0,
                    base_score_weight: *base_score_weight,
                    ..RerankerTrainConfig::default()
                },
            )
            .map_err(|e| format!("RerankerTrainer init failed: {e}"))?;

            let val_count = eval_groups.as_ref().map_or(0, Vec::len);
            let _ = events_tx.send(TrainJobEvent::Started {
                model_type: "bidirectional_reranker".to_owned(),
                train_examples: train_groups.len(),
                val_examples: val_count,
                total_steps: total_epochs,
                epochs: total_epochs,
                rank: rr_cfg.num_layers,
            });
            if let Ok(mut g) = state_arc.write() {
                g.phase = "training".to_owned();
                g.total_steps = total_epochs;
                g.epochs = total_epochs;
                g.phase_detail = Some(format!(
                    "Training local {}-layer bidirectional reranker ({} groups)…",
                    rr_cfg.num_layers,
                    train_groups.len()
                ));
            }

            let mut initial_loss = 0.0_f64;
            let mut final_loss = 0.0_f64;
            let mut initial_val = None;
            let mut best_val: Option<f64> = None;

            let history = trainer
                .fit(&train_groups, eval_groups.as_deref(), |m| {
                    let _ = pause_ctrl.wait_if_paused(cancel_flag);
                    let loss = f64::from(m.train_loss);
                    let val_loss = m.val_loss.map(f64::from);
                    if m.epoch == 1 {
                        initial_loss = loss;
                        initial_val = val_loss;
                    }
                    final_loss = loss;
                    if let Some(vl) = val_loss {
                        best_val = Some(best_val.map_or(vl, |cur| cur.min(vl)));
                    }
                    let elapsed = started.elapsed().as_secs_f64();
                    let progress = (m.epoch as f64 / m.total_epochs.max(1) as f64).clamp(0.0, 1.0);
                    let eta = if progress > 0.01 && progress < 1.0 {
                        Some(elapsed * (1.0 - progress) / progress)
                    } else {
                        None
                    };
                    if let Ok(mut g) = state_arc.write() {
                        g.current_epoch = m.epoch;
                        g.step = m.epoch as u64;
                        g.progress = progress;
                        g.train_nll = Some(loss);
                        g.val_nll = val_loss;
                        g.best_val_nll = best_val;
                        g.elapsed_secs = Some(elapsed);
                        g.eta_secs = eta;
                        g.phase_detail = Some(format!(
                            "Reranker epoch {}/{} · loss={:.4} · top1={:.1}% · mrr={:.4}",
                            m.epoch,
                            m.total_epochs,
                            m.train_loss,
                            m.train_top1 * 100.0,
                            m.train_mrr
                        ));
                    }
                    let _ = events_tx.send(TrainJobEvent::Step {
                        step: m.epoch as u64,
                        total_steps: m.total_epochs,
                        epoch: m.epoch,
                        epochs: m.total_epochs,
                        progress,
                        train_nll: loss,
                        lr: m.lr,
                        grad_norm: 0.0,
                        tok_per_sec: if elapsed > 0.0 {
                            (train_groups.len() * m.epoch) as f64 / elapsed
                        } else {
                            0.0
                        },
                        fp8: None,
                    });
                })
                .map_err(|e| format!("reranker training failed: {e}"))?;

            if let Ok(mut g) = state_arc.write() {
                g.phase = "exporting".to_owned();
                g.phase_detail = Some("Exporting bidirectional reranker safetensors…".to_owned());
            }
            trainer
                .model()
                .export_safetensors(out_dir)
                .map_err(|e| format!("reranker export failed: {e}"))?;

            let epochs_completed = history.len();
            let elapsed_secs = started.elapsed().as_secs_f64();
            let _ = events_tx.send(TrainJobEvent::Completed {
                out_dir: out_dir.display().to_string(),
                final_train_nll: final_loss,
                best_val_nll: best_val,
                elapsed_secs,
                comparisons: Vec::new(),
            });
            Ok(SftJobReport {
                model_type: "bidirectional_reranker".to_owned(),
                out_dir: out_dir.display().to_string(),
                train_examples: train_groups.len(),
                val_examples: val_count,
                steps_completed: epochs_completed as u64,
                epochs_completed,
                early_stopped: false,
                cancelled: cancel_flag.load(Ordering::Acquire),
                initial_train_nll: initial_loss,
                final_train_nll: final_loss,
                initial_val_nll: initial_val,
                best_val_nll: best_val,
                elapsed_secs,
                comparisons: Vec::new(),
                fp8_telemetry: None,
            })
        }
    }
}
