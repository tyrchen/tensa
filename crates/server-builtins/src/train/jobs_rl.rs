//! Local single-GPU Studio DPO and GRPO job runners invoked from `POST /v1/train/jobs`.
#![forbid(unsafe_code)]

use std::{
    path::Path as FsPath,
    sync::{Arc, RwLock, atomic::AtomicBool},
    time::Instant,
};

use tensa_lm_train::{
    AdvantageMode, BeforeAfterSample, CausalLmModel, CausalLoraConfig, CausalLoraTrainer,
    CausalSampler, GenerativeGrpoConfig, GenerativeGrpoTrainer, LoraAdapterSnapshot, LoraTarget,
    MetricRecord, MetricsWriter, ModelCardSpec, RewardVerifier, RlCollapseMonitor, SamplingParams,
    SftJobConfig, SftJobReport, SplitMix64, TrainJobEvent, dpo_step_batch_with_ref,
    eval_dpo_dataset_with_ref, load_dpo_dataset, load_grpo_dataset, write_model_card,
};
use tensa_ops::CCE_IGNORE_INDEX;
use tokio::sync::broadcast;

use super::{manager::PauseControl, types::TrainJobInfo};

#[allow(
    clippy::disallowed_methods,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]
pub(super) fn run_studio_dpo_job(
    model: Arc<CausalLmModel<tensa::DefaultBackend>>,
    data_file: &FsPath,
    eval_file: Option<&FsPath>,
    out_dir: &FsPath,
    model_label: &str,
    quant_label: &str,
    cfg: &SftJobConfig,
    max_seq_len: usize,
    eos: Option<u32>,
    started: Instant,
    state_arc: &Arc<RwLock<TrainJobInfo>>,
    events_tx: &broadcast::Sender<TrainJobEvent>,
    cancel_flag: &AtomicBool,
    pause_ctrl: &PauseControl,
) -> Result<SftJobReport, String> {
    let mut pairs = load_dpo_dataset(
        data_file,
        model.tokenizer(),
        model.chat_template(),
        eos,
        max_seq_len,
    )
    .map_err(|e| format!("DPO dataset load failed: {e}"))?;
    let val_pairs = if let Some(ev_path) = eval_file {
        load_dpo_dataset(
            ev_path,
            model.tokenizer(),
            model.chat_template(),
            eos,
            max_seq_len,
        )
        .map_err(|e| format!("DPO eval dataset load failed: {e}"))?
    } else if pairs.len() >= 10 {
        let val_n = (pairs.len() / 10).max(1);
        pairs.split_off(pairs.len() - val_n)
    } else {
        Vec::new()
    };
    let parsed_targets = LoraTarget::parse_spec(&cfg.targets).map_err(|e| e.to_string())?;
    let mut trainer = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: cfg.rank,
            alpha: cfg.alpha,
            targets: parsed_targets,
            weight_decay: cfg.weight_decay,
            lora_plus_b_lr_ratio: cfg.lora_plus,
            optimizer_8bit: cfg.optim_8bit,
            seed: cfg.seed,
            ..CausalLoraConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let mut ref_snap = None;
    if let Some(ref init_dir) = cfg.init_adapter {
        trainer
            .load_peft(init_dir)
            .map_err(|e| format!("failed to load init_adapter: {e}"))?;
        ref_snap = trainer.snapshot().ok();
    }

    let eval_sampling = SamplingParams {
        max_new_tokens: 64,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        stop_token_ids: model.config().eos_token_ids.clone(),
    };
    let compare_src = if !val_pairs.is_empty() {
        &val_pairs
    } else {
        &pairs
    };
    let compare_k = cfg.compare_samples.min(3).min(compare_src.len());
    let mut compare_prompts: Vec<(Vec<u32>, String, String, String)> =
        Vec::with_capacity(compare_k);
    let mut sampler = if compare_k > 0 {
        let max_p = compare_src
            .iter()
            .take(compare_k)
            .map(|p| p.chosen.input_ids.len())
            .max()
            .unwrap_or(64);
        let mut smp = CausalSampler::allocate(
            model.dev.as_ref(),
            model.config(),
            (max_p + eval_sampling.max_new_tokens + 16).max(256),
        )
        .map_err(|e| e.to_string())?;
        let mut base_rng = SplitMix64::new(cfg.seed ^ 0xD00D);
        for pair in compare_src.iter().take(compare_k) {
            if let Some(first_sup) = pair
                .chosen
                .targets
                .iter()
                .position(|&t| t != CCE_IGNORE_INDEX)
            {
                let p_end = (first_sup + 1).min(pair.chosen.input_ids.len());
                let p_ids = pair.chosen.input_ids[..p_end].to_vec();
                let exp_ids: Vec<u32> = pair.chosen.targets[first_sup..]
                    .iter()
                    .copied()
                    .filter(|&t| t != CCE_IGNORE_INDEX)
                    .collect();
                let p_txt = model.tokenizer().decode(&p_ids, true).unwrap_or_default();
                let e_txt = model.tokenizer().decode(&exp_ids, true).unwrap_or_default();
                let base_roll = smp
                    .generate_rollout(&mut trainer, &p_ids, &eval_sampling, false, &mut base_rng)
                    .map_err(|e| e.to_string())?;
                let base_txt = model
                    .tokenizer()
                    .decode(&base_roll.completion_ids, true)
                    .unwrap_or_default();
                compare_prompts.push((p_ids, p_txt, e_txt, base_txt));
            }
        }
        Some(smp)
    } else {
        None
    };

    let batch_size = cfg.batch_size.clamp(1, 4);
    let total_steps = pairs.len().div_ceil(batch_size) * cfg.epochs;
    let metrics_writer = MetricsWriter::create(out_dir).ok();
    let mut watchdog = RlCollapseMonitor::new(0);
    let mut order: Vec<usize> = (0..pairs.len()).collect();
    let mut initial_loss = None;
    let mut last_loss = 0.0_f64;
    let mut initial_val_nll = None;
    let mut best_val_nll: Option<f64> = None;
    let mut best_snap: Option<LoraAdapterSnapshot> = None;
    let mut stale_epochs = 0_usize;
    let mut early_stopped = false;
    let mut cancelled = false;
    let mut epochs_completed = 0_usize;

    let _ = events_tx.send(TrainJobEvent::Started {
        model_type: model.config().model_type.clone(),
        train_examples: pairs.len(),
        val_examples: val_pairs.len(),
        total_steps,
        epochs: cfg.epochs,
        rank: cfg.rank,
    });
    if let Ok(mut g) = state_arc.write() {
        g.phase = "training".to_owned();
        g.phase_detail = Some(format!(
            "DPO alignment: {} train / {} val pairs",
            pairs.len(),
            val_pairs.len()
        ));
    }

    for epoch in 0..cfg.epochs {
        if pause_ctrl.wait_if_paused(cancel_flag) {
            cancelled = true;
            break;
        }
        let mut rng = SplitMix64::new(cfg.seed.wrapping_add(epoch as u64 + 1));
        rng.shuffle(&mut order);
        for chunk in order.chunks(batch_size) {
            if pause_ctrl.wait_if_paused(cancel_flag) {
                cancelled = true;
                break;
            }
            let refs: Vec<_> = chunk.iter().filter_map(|&i| pairs.get(i)).collect();
            let st = dpo_step_batch_with_ref(&mut trainer, &refs, 0.1, cfg.lr, ref_snap.as_ref())
                .map_err(|e| e.to_string())?;
            if initial_loss.is_none() {
                initial_loss = Some(st.mean_loss);
            }
            last_loss = st.mean_loss;
            let warnings = watchdog.check_dpo(st.mean_margin);
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(st.optim.step, epoch + 1, "dpo");
                rec.nll = Some(st.mean_loss);
                rec.lr = Some(st.optim.lr);
                rec.grad_norm = Some(f64::from(st.optim.grad_norm));
                rec.reward_margin = Some(st.mean_margin);
                rec.warnings = warnings;
                let _ = mw.append(&rec);
            }
            let progress = ((st.optim.step as f64) / (total_steps.max(1) as f64)).clamp(0.0, 1.0);
            let elapsed = started.elapsed().as_secs_f64();
            if let Ok(mut g) = state_arc.write() {
                g.current_epoch = epoch + 1;
                g.step = st.optim.step;
                g.total_steps = total_steps;
                g.progress = progress;
                g.train_nll = Some(st.mean_loss);
                g.elapsed_secs = Some(elapsed);
                g.eta_secs = if progress > 0.02 && progress < 1.0 {
                    Some((elapsed * (1.0 - progress) / progress).max(0.0))
                } else {
                    Some(0.0)
                };
            }
            let _ = events_tx.send(TrainJobEvent::Step {
                epoch: epoch + 1,
                epochs: cfg.epochs,
                step: st.optim.step,
                total_steps,
                progress,
                lr: st.optim.lr,
                train_nll: st.mean_loss,
                grad_norm: f64::from(st.optim.grad_norm),
                tok_per_sec: 0.0,
                fp8: None,
            });
        }
        if cancelled {
            break;
        }
        epochs_completed = epoch + 1;

        if !val_pairs.is_empty() {
            let val_st =
                eval_dpo_dataset_with_ref(&mut trainer, &val_pairs, 0.1, ref_snap.as_ref())
                    .map_err(|e| e.to_string())?;
            let val_loss = val_st.mean_loss;
            if initial_val_nll.is_none() {
                initial_val_nll = Some(val_loss);
            }
            let improved = best_val_nll.is_none_or(|b| val_loss + 1e-4 < b);
            if improved {
                best_val_nll = Some(val_loss);
                best_snap = trainer.snapshot().ok();
                stale_epochs = 0;
            } else {
                stale_epochs += 1;
            }
            if cfg.early_stop_patience > 0 && stale_epochs >= cfg.early_stop_patience {
                early_stopped = true;
            }
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(trainer.step(), epoch + 1, "eval");
                rec.nll = Some(val_loss);
                rec.reward_margin = Some(val_st.mean_margin);
                let _ = mw.append(&rec);
            }
            if let Ok(mut g) = state_arc.write() {
                g.val_nll = Some(val_loss);
                g.best_val_nll = best_val_nll;
            }
            let _ = events_tx.send(TrainJobEvent::Eval {
                epoch: epoch + 1,
                epochs: cfg.epochs,
                step: trainer.step(),
                val_nll: val_loss,
                best_val_nll: best_val_nll.unwrap_or(val_loss),
                improved,
                early_stopped,
            });
            if early_stopped {
                break;
            }
        }
    }

    if let Some(ref snap) = best_snap {
        trainer.restore_snapshot(snap).map_err(|e| e.to_string())?;
    }

    let mut comparisons = Vec::with_capacity(compare_prompts.len());
    if let Some(ref mut smp) = sampler {
        if let Ok(mut g) = state_arc.write() {
            g.phase = "evaluating".to_owned();
            g.phase_detail = Some("Generating Before vs After DPO samples…".to_owned());
        }
        let mut eval_rng = SplitMix64::new(cfg.seed ^ 0xBEEF);
        for (p_ids, prompt, expected, base_output) in compare_prompts {
            let tuned_roll = smp
                .generate_rollout(&mut trainer, &p_ids, &eval_sampling, true, &mut eval_rng)
                .map_err(|e| e.to_string())?;
            let tuned_output = model
                .tokenizer()
                .decode(&tuned_roll.completion_ids, true)
                .unwrap_or_default();
            comparisons.push(BeforeAfterSample {
                prompt,
                expected,
                base_output,
                tuned_output,
            });
        }
        if !comparisons.is_empty() {
            let _ = events_tx.send(TrainJobEvent::Comparison {
                samples: comparisons.clone(),
            });
        }
    }

    let saved_metrics = metrics_writer
        .as_ref()
        .and_then(MetricsWriter::snapshot_bytes);
    trainer
        .export_peft(out_dir, "studio-dpo")
        .map_err(|e| e.to_string())?;
    if let (Some(mw), Some(bytes)) = (&metrics_writer, saved_metrics.as_deref()) {
        let _ = mw.restore_bytes(bytes);
    }
    let elapsed_secs = started.elapsed().as_secs_f64();
    let report = SftJobReport {
        model_type: model.config().model_type.clone(),
        out_dir: out_dir.display().to_string(),
        train_examples: pairs.len(),
        val_examples: val_pairs.len(),
        steps_completed: trainer.step(),
        epochs_completed,
        early_stopped,
        cancelled,
        initial_train_nll: initial_loss.unwrap_or(last_loss),
        final_train_nll: last_loss,
        initial_val_nll,
        best_val_nll,
        elapsed_secs,
        comparisons: comparisons.clone(),
        fp8_telemetry: None,
    };
    let _ = std::fs::write(
        out_dir.join("eval_report.json"),
        serde_json::to_vec_pretty(&report).unwrap_or_default(),
    );
    let _ = write_model_card(
        out_dir,
        &ModelCardSpec {
            mode: "dpo".to_owned(),
            base_model: model_label.to_owned(),
            quant: quant_label.to_owned(),
            rank: cfg.rank,
            alpha: cfg.alpha,
            epochs: epochs_completed,
            steps: trainer.step(),
            lr: cfg.lr,
            train_examples: pairs.len(),
            val_examples: val_pairs.len(),
            initial_loss: initial_loss.unwrap_or(last_loss),
            final_loss: last_loss,
            best_val_nll,
            elapsed_secs,
            comparisons: comparisons.clone(),
        },
    );
    let _ = events_tx.send(TrainJobEvent::Completed {
        out_dir: report.out_dir.clone(),
        final_train_nll: last_loss,
        best_val_nll,
        elapsed_secs,
        comparisons,
    });
    Ok(report)
}

#[allow(
    clippy::disallowed_methods,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]
pub(super) fn run_studio_grpo_job(
    model: Arc<CausalLmModel<tensa::DefaultBackend>>,
    data_file: &FsPath,
    eval_file: Option<&FsPath>,
    out_dir: &FsPath,
    model_label: &str,
    quant_label: &str,
    cfg: &SftJobConfig,
    max_seq_len: usize,
    reward_spec: Option<&str>,
    started: Instant,
    state_arc: &Arc<RwLock<TrainJobInfo>>,
    events_tx: &broadcast::Sender<TrainJobEvent>,
    cancel_flag: &AtomicBool,
    pause_ctrl: &PauseControl,
) -> Result<SftJobReport, String> {
    let mut prompts = load_grpo_dataset(
        data_file,
        model.tokenizer(),
        model.chat_template(),
        max_seq_len.min(256),
    )
    .map_err(|e| format!("GRPO dataset load failed: {e}"))?;
    let val_prompts = if let Some(ev_path) = eval_file {
        load_grpo_dataset(
            ev_path,
            model.tokenizer(),
            model.chat_template(),
            max_seq_len.min(256),
        )
        .map_err(|e| format!("GRPO eval dataset load failed: {e}"))?
    } else if prompts.len() >= 10 {
        let val_n = (prompts.len() / 10).max(1);
        prompts.split_off(prompts.len() - val_n)
    } else {
        Vec::new()
    };
    let verifier = RewardVerifier::from_spec(reward_spec.unwrap_or("exact"), 5000)
        .map_err(|e| format!("invalid reward spec: {e}"))?;
    let parsed_targets = LoraTarget::parse_spec(&cfg.targets).map_err(|e| e.to_string())?;
    let mut lora_tr = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: cfg.rank,
            alpha: cfg.alpha,
            targets: parsed_targets,
            weight_decay: cfg.weight_decay,
            lora_plus_b_lr_ratio: cfg.lora_plus,
            optimizer_8bit: cfg.optim_8bit,
            seed: cfg.seed,
            ..CausalLoraConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let mut ref_snap = None;
    if let Some(ref init_dir) = cfg.init_adapter {
        lora_tr
            .load_peft(init_dir)
            .map_err(|e| format!("failed to load init_adapter: {e}"))?;
        ref_snap = lora_tr.snapshot().ok();
    }
    let max_new_tokens = 48_usize;
    let mut grpo = GenerativeGrpoTrainer::new(
        lora_tr,
        GenerativeGrpoConfig {
            group_size: 4,
            advantage_mode: AdvantageMode::Rloo,
            kl_coef: 0.04,
            ppo_epochs: 1,
            sampling: SamplingParams {
                max_new_tokens,
                temperature: 0.9,
                top_k: 0,
                top_p: 0.95,
                stop_token_ids: model.config().eos_token_ids.clone(),
            },
            seed: cfg.seed,
            ..GenerativeGrpoConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    if let Some(snap) = ref_snap {
        grpo.set_ref_snapshot(Some(snap));
    }

    let eval_sampling = SamplingParams {
        max_new_tokens,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        stop_token_ids: model.config().eos_token_ids.clone(),
    };
    let compare_src = if !val_prompts.is_empty() {
        &val_prompts
    } else {
        &prompts
    };
    let compare_k = cfg.compare_samples.min(3).min(compare_src.len());
    let mut compare_prompts: Vec<(Vec<u32>, String, String, String)> =
        Vec::with_capacity(compare_k);
    let mut sampler = if compare_k > 0 {
        let max_p = compare_src
            .iter()
            .take(compare_k)
            .map(|p| p.prompt_ids.len())
            .max()
            .unwrap_or(64);
        let mut smp = CausalSampler::allocate(
            model.dev.as_ref(),
            model.config(),
            (max_p + max_new_tokens + 16).max(256),
        )
        .map_err(|e| e.to_string())?;
        let mut base_rng = SplitMix64::new(cfg.seed ^ 0xD00D);
        for item in compare_src.iter().take(compare_k) {
            let base_roll = smp
                .generate_rollout(
                    grpo.trainer_mut(),
                    &item.prompt_ids,
                    &eval_sampling,
                    false,
                    &mut base_rng,
                )
                .map_err(|e| e.to_string())?;
            let base_txt = model
                .tokenizer()
                .decode(&base_roll.completion_ids, true)
                .unwrap_or_default();
            compare_prompts.push((
                item.prompt_ids.clone(),
                item.prompt.clone(),
                item.answer.clone(),
                base_txt,
            ));
        }
        Some(smp)
    } else {
        None
    };

    let batch_size = cfg.batch_size.clamp(1, 2);
    let total_steps = prompts.len().div_ceil(batch_size) * cfg.epochs;
    let metrics_writer = MetricsWriter::create(out_dir).ok();
    let mut watchdog = RlCollapseMonitor::new(max_new_tokens);
    let mut order: Vec<usize> = (0..prompts.len()).collect();
    let mut initial_loss = None;
    let mut last_loss = 0.0_f64;
    let mut initial_val_err = None;
    let mut best_val_err: Option<f64> = None;
    let mut best_snap: Option<LoraAdapterSnapshot> = None;
    let mut stale_epochs = 0_usize;
    let mut early_stopped = false;
    let mut cancelled = false;
    let mut epochs_completed = 0_usize;

    let _ = events_tx.send(TrainJobEvent::Started {
        model_type: model.config().model_type.clone(),
        train_examples: prompts.len(),
        val_examples: val_prompts.len(),
        total_steps,
        epochs: cfg.epochs,
        rank: cfg.rank,
    });
    if let Ok(mut g) = state_arc.write() {
        g.phase = "training".to_owned();
        g.phase_detail = Some(format!(
            "GRPO/RLOO optimization: {} train / {} val prompts",
            prompts.len(),
            val_prompts.len()
        ));
    }

    for epoch in 0..cfg.epochs {
        if pause_ctrl.wait_if_paused(cancel_flag) {
            cancelled = true;
            break;
        }
        let mut rng = SplitMix64::new(cfg.seed.wrapping_add(epoch as u64 + 1));
        rng.shuffle(&mut order);
        for chunk in order.chunks(batch_size) {
            if pause_ctrl.wait_if_paused(cancel_flag) {
                cancelled = true;
                break;
            }
            let p_slices: Vec<&[u32]> = chunk
                .iter()
                .filter_map(|&i| prompts.get(i))
                .map(|p| p.prompt_ids.as_slice())
                .collect();
            let p_texts: Vec<&str> = chunk
                .iter()
                .filter_map(|&i| prompts.get(i))
                .map(|p| p.prompt.as_str())
                .collect();
            let answers: Vec<&str> = chunk
                .iter()
                .filter_map(|&i| prompts.get(i))
                .map(|p| p.answer.as_str())
                .collect();
            let tok_ref = Arc::clone(&model);
            let st = grpo
                .step_batch(&p_slices, cfg.lr, |pi, comp_ids| {
                    let decoded = tok_ref
                        .tokenizer()
                        .decode(comp_ids, true)
                        .unwrap_or_default();
                    let p_txt = p_texts.get(pi).copied().unwrap_or("");
                    let ans = answers.get(pi).copied().unwrap_or("");
                    verifier.score(p_txt, &decoded, ans).unwrap_or(0.0) as f32
                })
                .map_err(|e| e.to_string())?;
            if initial_loss.is_none() {
                initial_loss = Some(st.mean_loss);
            }
            last_loss = st.mean_loss;
            let warnings = watchdog.check_grpo(st.mean_kl, st.mean_entropy, st.mean_completion_len);
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(st.optim.step, epoch + 1, "grpo");
                rec.nll = Some(st.mean_loss);
                rec.lr = Some(st.optim.lr);
                rec.grad_norm = Some(f64::from(st.optim.grad_norm));
                rec.reward_mean = Some(st.mean_reward);
                rec.kl = Some(st.mean_kl);
                rec.entropy = Some(st.mean_entropy);
                rec.mean_gen_len = Some(st.mean_completion_len);
                rec.warnings = warnings;
                let _ = mw.append(&rec);
            }
            let progress = ((st.optim.step as f64) / (total_steps.max(1) as f64)).clamp(0.0, 1.0);
            let elapsed = started.elapsed().as_secs_f64();
            if let Ok(mut g) = state_arc.write() {
                g.current_epoch = epoch + 1;
                g.step = st.optim.step;
                g.total_steps = total_steps;
                g.progress = progress;
                g.train_nll = Some(st.mean_loss);
                g.elapsed_secs = Some(elapsed);
                g.eta_secs = if progress > 0.02 && progress < 1.0 {
                    Some((elapsed * (1.0 - progress) / progress).max(0.0))
                } else {
                    Some(0.0)
                };
            }
            let _ = events_tx.send(TrainJobEvent::Step {
                epoch: epoch + 1,
                epochs: cfg.epochs,
                step: st.optim.step,
                total_steps,
                progress,
                lr: st.optim.lr,
                train_nll: st.mean_loss,
                grad_norm: f64::from(st.optim.grad_norm),
                tok_per_sec: 0.0,
                fp8: None,
            });
        }
        if cancelled {
            break;
        }
        epochs_completed = epoch + 1;

        if !val_prompts.is_empty() {
            let vp_slices: Vec<&[u32]> = val_prompts
                .iter()
                .map(|p| p.prompt_ids.as_slice())
                .collect();
            let tok_ref = Arc::clone(&model);
            let ev = grpo
                .eval_prompts(&vp_slices, |pi, comp_ids| {
                    let decoded = tok_ref
                        .tokenizer()
                        .decode(comp_ids, true)
                        .unwrap_or_default();
                    let p_txt = val_prompts.get(pi).map_or("", |p| p.prompt.as_str());
                    let ans = val_prompts.get(pi).map_or("", |p| p.answer.as_str());
                    verifier.score(p_txt, &decoded, ans).unwrap_or(0.0) as f32
                })
                .map_err(|e| e.to_string())?;
            // Track `1 - mean_reward` (lower is better) so Studio's validation error chart &
            // plain-English diagnosis work identically for SFT, DPO, and GRPO.
            let val_err = (1.0 - ev.mean_reward).max(0.0);
            if initial_val_err.is_none() {
                initial_val_err = Some(val_err);
            }
            let improved = best_val_err.is_none_or(|b| val_err + 1e-4 < b);
            if improved {
                best_val_err = Some(val_err);
                best_snap = grpo.trainer().snapshot().ok();
                stale_epochs = 0;
            } else {
                stale_epochs += 1;
            }
            if cfg.early_stop_patience > 0 && stale_epochs >= cfg.early_stop_patience {
                early_stopped = true;
            }
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(grpo.trainer().step(), epoch + 1, "eval");
                rec.nll = Some(val_err);
                rec.reward_mean = Some(ev.mean_reward);
                let _ = mw.append(&rec);
            }
            if let Ok(mut g) = state_arc.write() {
                g.val_nll = Some(val_err);
                g.best_val_nll = best_val_err;
            }
            let _ = events_tx.send(TrainJobEvent::Eval {
                epoch: epoch + 1,
                epochs: cfg.epochs,
                step: grpo.trainer().step(),
                val_nll: val_err,
                best_val_nll: best_val_err.unwrap_or(val_err),
                improved,
                early_stopped,
            });
            if early_stopped {
                break;
            }
        }
    }

    if let Some(ref snap) = best_snap {
        grpo.trainer_mut()
            .restore_snapshot(snap)
            .map_err(|e| e.to_string())?;
    }

    let mut comparisons = Vec::with_capacity(compare_prompts.len());
    if let Some(ref mut smp) = sampler {
        if let Ok(mut g) = state_arc.write() {
            g.phase = "evaluating".to_owned();
            g.phase_detail = Some("Generating Before vs After GRPO samples…".to_owned());
        }
        let mut eval_rng = SplitMix64::new(cfg.seed ^ 0xBEEF);
        for (p_ids, prompt, expected, base_output) in compare_prompts {
            let tuned_roll = smp
                .generate_rollout(
                    grpo.trainer_mut(),
                    &p_ids,
                    &eval_sampling,
                    true,
                    &mut eval_rng,
                )
                .map_err(|e| e.to_string())?;
            let tuned_output = model
                .tokenizer()
                .decode(&tuned_roll.completion_ids, true)
                .unwrap_or_default();
            comparisons.push(BeforeAfterSample {
                prompt,
                expected,
                base_output,
                tuned_output,
            });
        }
        if !comparisons.is_empty() {
            let _ = events_tx.send(TrainJobEvent::Comparison {
                samples: comparisons.clone(),
            });
        }
    }

    let saved_metrics = metrics_writer
        .as_ref()
        .and_then(MetricsWriter::snapshot_bytes);
    grpo.trainer()
        .export_peft(out_dir, "studio-grpo")
        .map_err(|e| e.to_string())?;
    if let (Some(mw), Some(bytes)) = (&metrics_writer, saved_metrics.as_deref()) {
        let _ = mw.restore_bytes(bytes);
    }
    let elapsed_secs = started.elapsed().as_secs_f64();
    let report = SftJobReport {
        model_type: model.config().model_type.clone(),
        out_dir: out_dir.display().to_string(),
        train_examples: prompts.len(),
        val_examples: val_prompts.len(),
        steps_completed: grpo.trainer().step(),
        epochs_completed,
        early_stopped,
        cancelled,
        initial_train_nll: initial_loss.unwrap_or(last_loss),
        final_train_nll: last_loss,
        initial_val_nll: initial_val_err,
        best_val_nll: best_val_err,
        elapsed_secs,
        comparisons: comparisons.clone(),
        fp8_telemetry: None,
    };
    let _ = std::fs::write(
        out_dir.join("eval_report.json"),
        serde_json::to_vec_pretty(&report).unwrap_or_default(),
    );
    let _ = write_model_card(
        out_dir,
        &ModelCardSpec {
            mode: "grpo".to_owned(),
            base_model: model_label.to_owned(),
            quant: quant_label.to_owned(),
            rank: cfg.rank,
            alpha: cfg.alpha,
            epochs: epochs_completed,
            steps: grpo.trainer().step(),
            lr: cfg.lr,
            train_examples: prompts.len(),
            val_examples: val_prompts.len(),
            initial_loss: initial_loss.unwrap_or(last_loss),
            final_loss: last_loss,
            best_val_nll: best_val_err,
            elapsed_secs,
            comparisons: comparisons.clone(),
        },
    );
    let _ = events_tx.send(TrainJobEvent::Completed {
        out_dir: report.out_dir.clone(),
        final_train_nll: last_loss,
        best_val_nll: best_val_err,
        elapsed_secs,
        comparisons,
    });
    Ok(report)
}
