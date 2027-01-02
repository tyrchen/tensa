//! Causal LM full fine-tuning, Group-STE QAT, and Zero-Init DUS CLI runners.
#![forbid(unsafe_code)]
#[allow(unused_imports)]
use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};

#[allow(unused_imports)]
use anyhow::{Context, Result, bail};
#[allow(unused_imports)]
use clap::{Args, Subcommand};
#[allow(unused_imports)]
use tensa_core::Backend;
#[allow(unused_imports)]
use tensa_lm_train::{
    self, AdvantageMode as LmAdvantageMode, BaseQuantMode as LmQuantMode,
    LoraTarget as LmLoraTarget, *,
};

#[allow(unused_imports)]
use super::super::*;
#[allow(unused_imports)]
use crate::{
    hf_hub_io::{PushHubOptions, push_to_hf_hub_blocking, require_hf_token, resolve_dataset_input},
    hub::DEFAULT_HF_ENDPOINT,
    train_ops::{TrainRunGuard, TrainRunStore, probe_local_vram_budget_bytes},
};

fn parse_qat_scheme(raw: &str) -> Result<QatSchemeConfig> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mlx_affine" | "mlx-affine" | "affine" => Ok(QatSchemeConfig::MlxAffine),
        "symmetric" | "sym" => Ok(QatSchemeConfig::Symmetric),
        other => bail!("invalid `--qat-scheme {other}`: expected `mlx_affine` or `symmetric`"),
    }
}

pub(in crate::train) fn run_train_full(args: TrainFullArgs) -> Result<()> {
    run_train_full_with_overrides(args, None, Vec::new(), None)
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub(in crate::train) fn run_train_full_with_overrides(
    args: TrainFullArgs,
    qat_override: Option<QatRecipe>,
    param_groups: Vec<ParamGroupRule>,
    log_z_anchor: Option<(f32, f32)>,
) -> Result<()> {
    if args.epochs == 0 || args.batch == 0 {
        bail!("--epochs and --batch must be >= 1");
    }
    if !args.lr.is_finite() || args.lr <= 0.0 {
        bail!("--lr must be finite and > 0");
    }
    let raw_prec = args.precision.trim().to_ascii_lowercase();
    let (precision_mode, fp8_cfg, precision_label) = match raw_prec.as_str() {
        "fp8" | "fp8_delayed" | "fp8-delayed" | "fp8_e4m3" | "fp8-e4m3" => {
            let cfg = Fp8TrainConfig {
                enabled: true,
                amax_history_len: args.fp8_amax_history,
                margin: args.fp8_margin,
                ..Fp8TrainConfig::enabled_default()
            };
            cfg.validate()?;
            (BlockPrecisionMode::Bf16, cfg, "fp8")
        }
        _ => {
            let pm: BlockPrecisionMode = args.precision.parse()?;
            (pm, Fp8TrainConfig::default(), pm.as_str())
        }
    };
    let checkpointing_mode: CheckpointingMode = args.checkpointing.parse()?;

    let qat = if let Some(recipe) = qat_override {
        recipe.validate()?;
        Some(recipe)
    } else if let Some(bits) = args.qat_bits {
        let scheme = parse_qat_scheme(&args.qat_scheme)?;
        let default_spec = QatModuleSpec {
            scheme,
            bits: u32::from(bits),
            group_size: args.qat_group_size as u32,
        };
        let rules = args
            .qat_exclude
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|pat| QatModuleRule {
                pattern: format!("*{pat}*"),
                action: QatRuleAction::Skip,
            })
            .collect();
        let recipe = QatRecipe {
            default_scheme: Some(default_spec),
            rules,
            ..QatRecipe::default()
        };
        recipe.validate()?;
        Some(recipe)
    } else {
        None
    };

    if args.export_quantized && qat.is_none() {
        bail!("--export-quantized requires QAT to be configured (e.g. --qat-bits 4)");
    }
    if (precision_mode != BlockPrecisionMode::Bf16 || fp8_cfg.enabled) && qat.is_some() {
        bail!(
            "--precision {precision_label} cannot be combined with QAT (--qat-bits / recipe qat)"
        );
    }

    let data_path = resolve_dataset_input(&args.data.to_string_lossy())?;
    let eval_path = match &args.eval_data {
        Some(p) => Some(resolve_dataset_input(&p.to_string_lossy())?),
        None => None,
    };
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let init_mb = if args.micro_batch == 0 {
        args.batch
    } else {
        args.micro_batch
    }
    .min(args.batch);
    let req = TrainPlanRequest {
        mode: TrainPlanMode::Sft,
        quant: LmQuantMode::Bf16,
        rank: 0,
        targets: LmLoraTarget::all(),
        layer_range: None,
        optim_8bit: args.optim_8bit,
        epochs: args.epochs,
        batch_size: args.batch,
        micro_batch: init_mb,
        max_seq_len: args.max_seq_len,
        num_examples: args.max_examples,
        group_size: 1,
        cartridge_slots: 0,
        router_layers: 0,
        local_vram_budget_bytes: 0,
    };
    if maybe_print_plan(&model_dir, &data_path, &req, args.plan, args.plan_json)? {
        return Ok(());
    }

    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "full",
                "local",
                &args.model,
                precision_label,
                0,
                &args.out,
                &serde_json::json!({
                    "checkpointing": checkpointing_mode.to_string(),
                    "optim_8bit": args.optim_8bit,
                }),
            )
        },
    );

    let t_start = Instant::now();
    let mut out = io::stdout().lock();
    let backend = Arc::new(
        tensa::DefaultBackend::open()
            .context("failed to initialize default GPU backend for Full-FT / QAT")?,
    );
    let model = CausalLmModel::load_with_quant(Arc::clone(&backend), &model_dir, LmQuantMode::Bf16)
        .with_context(|| format!("failed to load Causal LM from `{}`", model_dir.display()))?
        .with_system_prompt(args.system.as_deref());

    let eos = model.config().eos_token_ids.first().copied();
    let tok_hash = compute_tokenizer_fingerprint(&model_dir);
    let (tok_ds, _cache_path, _cache_hit) = load_or_build_tokenized_dataset(
        &data_path,
        &default_tok_cache_dir(),
        model.tokenizer(),
        &tok_hash,
        model.chat_template(),
        &tok_hash,
        eos,
        args.max_seq_len,
    )?;
    let train_count = if args.max_examples > 0 {
        args.max_examples.min(tok_ds.len())
    } else {
        tok_ds.len()
    };
    if train_count == 0 {
        bail!("no trainable examples found in `{}`", data_path.display());
    }
    let examples: Vec<CausalExample> = (0..train_count).filter_map(|i| tok_ds.get(i)).collect();
    let eval_ex = match &eval_path {
        Some(p) => Some(load_sft_jsonl_with_template(
            p,
            model.tokenizer(),
            model.chat_template(),
            eos,
            args.max_seq_len,
        )?),
        None => None,
    };

    let (log_z_target, log_z_weight) = log_z_anchor.unwrap_or((0.0, 0.0));
    let full_cfg = CausalFullConfig {
        weight_decay: args.weight_decay,
        grad_clip_norm: args.grad_clip,
        optimizer_8bit: args.optim_8bit,
        freeze_embeddings: args.freeze_embeddings,
        qat: qat.clone(),
        param_groups,
        checkpointing: checkpointing_mode,
        precision_mode,
        stochastic_rounding: args.stochastic_rounding,
        log_z_target,
        log_z_weight,
        cuda_graph: !args.no_cuda_graph,
        fp8: fp8_cfg,
        ..CausalFullConfig::default()
    };
    let mut trainer = CausalFullTrainer::new(model, full_cfg)?;
    let mut start_epoch = 0usize;
    let mut start_cursor = 0usize;
    let mut rng = SplitMix64::new(args.seed);
    if let Some(ref resume_dir) = args.resume {
        let meta = trainer.load_state(resume_dir)?;
        start_epoch = meta.epoch;
        start_cursor = meta.data_cursor;
        rng = SplitMix64::from_state(meta.rng_state);
        writeln!(
            out,
            "Resumed Full-FT checkpoint `{}` at step {} (epoch {}, cursor {})",
            resume_dir.display(),
            meta.step,
            meta.epoch,
            meta.data_cursor,
        )?;
    }

    let num_batches = examples.len().div_ceil(args.batch);
    let total_steps = args.epochs.saturating_mul(num_batches).max(1);
    let warmup_steps = (total_steps / 10).min(50);
    let mut indices: Vec<usize> = (0..examples.len()).collect();
    let mut effective_mb = init_mb.max(1);
    let metrics_writer = MetricsWriter::create(&args.out).ok();
    let mut initial_train_nll: Option<f64> = None;
    let mut last_loss: Option<f64> = None;
    let mut best_val_nll: Option<f64> = None;
    let mut best_snap = None;
    let mut stale_evals = 0_usize;
    let mut early_stopped = false;
    let mut last_eval_step = 0_u64;
    let mut epochs_completed = 0_usize;
    let ckpt_dir = args.checkpoint_dir.as_deref().or(args.resume.as_deref());
    let trainable_params = trainer.trainable_param_count();

    writeln!(
        out,
        "Full-FT v2 ({}, params={}, precision={}, 8bit_opt={}, ckpt={} (resolved={}), qat={}): {} \
         examples, {} epochs, batch={}, micro_batch={}, pack_tokens={}",
        backend.device_name(),
        trainable_params,
        precision_label,
        args.optim_8bit,
        checkpointing_mode,
        trainer.resolved_checkpointing(),
        qat.as_ref().and_then(|q| q.default_scheme).map_or_else(
            || "off".to_owned(),
            |s| format!("Q{}-g{}", s.bits, s.group_size)
        ),
        examples.len(),
        args.epochs,
        args.batch,
        effective_mb,
        args.pack_tokens,
    )?;

    if let Some(ref evals) = eval_ex {
        let mut nll_sum = 0.0_f64;
        let mut tok_sum = 0_usize;
        for ex in evals {
            let f = trainer.forward_logprobs(ex)?;
            nll_sum += f.mean_nll * (f.supervised_tokens as f64);
            tok_sum += f.supervised_tokens;
        }
        let mean_nll = nll_sum / (tok_sum.max(1) as f64);
        best_val_nll = Some(mean_nll);
        best_snap = Some(trainer.snapshot()?);
        writeln!(
            out,
            "  initial eval ({} ex, {tok_sum} tok): nll={mean_nll:.4} ppl={:.2}",
            evals.len(),
            mean_nll.exp(),
        )?;
    }

    // Prime cached ops once outside SyncAuditGuard so lazy kernel loads never confuse audit.
    trainer.zero_grad()?;
    let mut steady_toks = 0_usize;
    let mut steady_steps = 0_usize;
    let mut steady_elapsed = std::time::Duration::ZERO;
    let mut train_loop_steps = 0_usize;
    for epoch in start_epoch..args.epochs {
        rng.shuffle(&mut indices);
        let t_ep = Instant::now();
        let skip = if epoch == start_epoch {
            start_cursor
        } else {
            0
        };
        let mut cursor = skip;
        let mut ep_nll_sum = 0.0_f64;
        let mut ep_sup_toks = 0_usize;
        let mut ep_total_toks = 0_usize;

        for chunk in indices
            .iter()
            .skip(skip)
            .copied()
            .collect::<Vec<_>>()
            .chunks(args.batch)
        {
            let batch_owned: Vec<CausalExample> =
                chunk.iter().map(|&idx| examples[idx].clone()).collect();
            let batch_refs: Vec<&CausalExample> = batch_owned.iter().collect();
            let local_indices: Vec<usize> = (0..batch_owned.len()).collect();
            let total_sup: usize = batch_owned
                .iter()
                .map(CausalExample::supervised_tokens)
                .sum();
            let lr = cosine_lr(trainer.step() as usize, total_steps, warmup_steps, args.lr);
            let next_step = trainer.step() + 1;
            let is_epoch_last = cursor + chunk.len() >= examples.len();
            let is_log_step = if args.sync_audit {
                is_epoch_last
            } else {
                next_step == 1 || next_step.is_multiple_of(5) || is_epoch_last
            };
            if train_loop_steps == 2 {
                let _ = backend.synchronize_device();
            }
            let t_step = Instant::now();
            let mut attempt = 0_usize;
            let ((step_nll, step_sup, step_toks), used_mb) = run_with_oom_backoff(
                effective_mb.min(batch_owned.len().max(1)),
                |mb| {
                    if attempt > 0 {
                        trainer.zero_grad()?;
                    }
                    attempt += 1;

                    let run_step_inner = |t: &mut CausalFullTrainer<_>| -> tensa_lm_train::Result<(f64, usize, usize)> {
                        if precision_mode != BlockPrecisionMode::Bf16 {
                            let _ = t.apply_block_precision_weights_auto()?;
                        } else {
                            t.apply_qat_weights_auto()?;
                        }
                        let mut nll_acc = 0.0_f64;
                        let mut sup_acc = 0_usize;
                        let mut tok_acc = 0_usize;
                        let sub_batches: Vec<Vec<&CausalExample>> = if args.pack_tokens > 0 {
                            pack_indices_by_token_budget(
                                &local_indices,
                                &batch_owned,
                                args.pack_tokens,
                                mb,
                            )
                            .into_iter()
                            .map(|pack| {
                                pack.into_iter()
                                    .filter_map(|i| batch_owned.get(i))
                                    .collect()
                            })
                            .collect()
                        } else {
                            batch_refs.chunks(mb).map(|c| c.to_vec()).collect()
                        };
                        let n_subs = sub_batches.len();
                        for sub in sub_batches {
                            if sub.is_empty() {
                                continue;
                            }
                            let sub_sup: usize =
                                sub.iter().map(|e| e.supervised_tokens()).sum();
                            let scale = if n_subs == 1 || total_sup == 0 {
                                1.0_f32
                            } else {
                                (sub_sup as f32) / (total_sup as f32)
                            };
                            if is_log_step {
                                let stats = t.forward_backward_sft_batch(&sub, scale)?;
                                for (ex, st) in sub.iter().zip(stats) {
                                    nll_acc += st.mean_nll * (st.supervised_tokens as f64);
                                    sup_acc += st.supervised_tokens;
                                    tok_acc += ex.seq_len();
                                }
                            } else {
                                t.forward_backward_sft_batch_zero_sync(&sub, scale)?;
                                for ex in &sub {
                                    tok_acc += ex.seq_len();
                                }
                            }
                        }
                        t.optim_step_zero_sync_auto(lr)?;
                        Ok((nll_acc, sup_acc, tok_acc))
                    };

                    if args.sync_audit && !is_log_step {
                        let audit =
                            tensa_core::SyncAuditGuard::enter(tensa_core::SyncAuditMode::Error);
                        let res = run_step_inner(&mut trainer)?;
                        audit.assert_zero_syncs().map_err(|e| {
                            tensa_lm_train::LmTrainError::Config(format!("sync audit failed: {e}"))
                        })?;
                        Ok(res)
                    } else {
                        run_step_inner(&mut trainer)
                    }
                },
            )?;

            effective_mb = effective_mb.min(used_mb);
            train_loop_steps += 1;
            if train_loop_steps > 2 {
                steady_elapsed += t_step.elapsed();
                steady_toks += step_toks;
                steady_steps += 1;
            }
            ep_nll_sum += step_nll;
            ep_sup_toks += step_sup;
            ep_total_toks += step_toks;
            cursor += chunk.len();

            let cur_step = trainer.step();
            let elapsed = t_ep.elapsed().as_secs_f64().max(1e-6);
            let mean_nll = ep_nll_sum / (ep_sup_toks.max(1) as f64);
            let tps = ep_total_toks as f64 / elapsed;
            let achieved_tflops = 6.0 * (trainable_params as f64) * tps / 1e12;
            let rem_steps = total_steps.saturating_sub(cur_step as usize);
            let sec_per_step = t_start.elapsed().as_secs_f64() / (cur_step.max(1) as f64);
            let eta_s = sec_per_step * (rem_steps as f64);
            if initial_train_nll.is_none() && step_sup > 0 {
                initial_train_nll = Some(mean_nll);
            }
            if step_sup > 0 {
                last_loss = Some(mean_nll);
            }
            let fp8_tel = if is_log_step {
                trainer.fp8_telemetry(true)
            } else {
                None
            };
            if let Some(ref mw) = metrics_writer
                && is_log_step
            {
                let hw_env = HardwareComputeEnvelope::from_backend(backend.as_ref());
                let seg_lens: Vec<usize> = batch_owned.iter().map(CausalExample::seq_len).collect();
                let sg = trainer.step_graph_stats();
                let alloc_toks = if sg.enabled {
                    bucket_token_len(step_toks)
                } else {
                    step_toks
                };
                let compute_tel = estimate_step_compute_telemetry(
                    trainer.model().config(),
                    &seg_lens,
                    alloc_toks,
                    t_step.elapsed().as_secs_f64().max(1e-6),
                    hw_env,
                    false,
                    trainable_params,
                    trainer.model().memory_bytes(),
                    trainer.resolved_checkpointing() != CheckpointingMode::Off,
                );
                let mut rec = MetricRecord::new(cur_step, epoch + 1, "train");
                rec.nll = Some(mean_nll);
                rec.lr = Some(lr);
                rec.tok_per_sec = Some(tps);
                rec.effective_token_ratio = Some(compute_tel.effective_token_ratio);
                rec.estimated_mfu_pct = Some(compute_tel.estimated_mfu_pct);
                rec.estimated_hbm_bw_pct = Some(compute_tel.estimated_hbm_bw_pct);
                rec.cuda_graph_captures = Some(sg.captures);
                rec.cuda_graph_replays = Some(sg.replays());
                if let Some(tel) = fp8_tel {
                    rec.apply_fp8_telemetry(tel);
                }
                let _ = mw.append(&rec);
            }
            if is_log_step {
                if fp8_tel.is_some() || std::env::var_os("COLT_JOB_ID").is_some() {
                    writeln!(
                        out,
                        "{}",
                        format_colt_metric_line_with_fp8(
                            "train",
                            cur_step as usize,
                            total_steps,
                            Some(mean_nll as f32),
                            Some(lr),
                            best_val_nll,
                            fp8_tel,
                        )
                    )?;
                }
                writeln!(
                    out,
                    "  [epoch {}/{} step {cur_step}/{total_steps}] lr={lr:.2e} nll={mean_nll:.4} \
                     ppl={:.2} | {tps:.0} tok/s ({achieved_tflops:.2} TF/s) | eta={eta_s:.0}s | \
                     gpu={:.2} GiB",
                    epoch + 1,
                    args.epochs,
                    mean_nll.exp(),
                    backend.current_allocated_bytes() as f64 / GIB_F64,
                )?;
                out.flush()?;
            }
            if args.save_every > 0
                && cur_step.is_multiple_of(args.save_every)
                && let Some(dir) = ckpt_dir
            {
                trainer.save_state(dir, epoch, cursor, rng.state())?;
            }
            if args.eval_every_steps > 0
                && cur_step.is_multiple_of(args.eval_every_steps as u64)
                && let Some(ref evals) = eval_ex
            {
                let mut nll_sum = 0.0_f64;
                let mut tok_sum = 0_usize;
                for ex in evals {
                    let f = trainer.forward_logprobs(ex)?;
                    nll_sum += f.mean_nll * (f.supervised_tokens as f64);
                    tok_sum += f.supervised_tokens;
                }
                let val_nll = nll_sum / (tok_sum.max(1) as f64);
                last_eval_step = cur_step;
                let improved = best_val_nll.is_none_or(|b| val_nll < b - 1e-4);
                if improved {
                    best_val_nll = Some(val_nll);
                    best_snap = Some(trainer.snapshot()?);
                    stale_evals = 0;
                } else {
                    stale_evals += 1;
                }
                if let Some(ref mw) = metrics_writer {
                    let mut rec = MetricRecord::new(cur_step, epoch + 1, "eval");
                    rec.nll = Some(val_nll);
                    let _ = mw.append(&rec);
                }
                writeln!(
                    out,
                    "  [eval epoch {}/{} step {cur_step}] val_nll={val_nll:.4} ppl={:.2} \
                     best={:.4} ({})",
                    epoch + 1,
                    args.epochs,
                    val_nll.exp(),
                    best_val_nll.unwrap_or(val_nll),
                    if improved { "best" } else { "plateau" },
                )?;
                out.flush()?;
                if args.early_stop_patience > 0 && stale_evals >= args.early_stop_patience {
                    early_stopped = true;
                    break;
                }
            }
        }
        epochs_completed = epoch + 1;
        if early_stopped {
            break;
        }

        if let Some(ref evals) = eval_ex
            && trainer.step() != last_eval_step
        {
            let mut nll_sum = 0.0_f64;
            let mut tok_sum = 0_usize;
            for ex in evals {
                let f = trainer.forward_logprobs(ex)?;
                nll_sum += f.mean_nll * (f.supervised_tokens as f64);
                tok_sum += f.supervised_tokens;
            }
            let val_nll = nll_sum / (tok_sum.max(1) as f64);
            let improved = best_val_nll.is_none_or(|b| val_nll < b - 1e-4);
            if improved {
                best_val_nll = Some(val_nll);
                best_snap = Some(trainer.snapshot()?);
                stale_evals = 0;
            } else {
                stale_evals += 1;
            }
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(trainer.step(), epoch + 1, "eval");
                rec.nll = Some(val_nll);
                let _ = mw.append(&rec);
            }
            writeln!(
                out,
                "  [val epoch {}/{}] nll={val_nll:.4} ppl={:.2} (best={:.4}{})",
                epoch + 1,
                args.epochs,
                val_nll.exp(),
                best_val_nll.unwrap_or(val_nll),
                if improved { ", best" } else { "" },
            )?;
            if args.early_stop_patience > 0 && stale_evals >= args.early_stop_patience {
                writeln!(
                    out,
                    "  early stopping triggered after {stale_evals} non-improving eval epoch(s); \
                     restoring best snapshot"
                )?;
                break;
            }
        }
        writeln!(
            out,
            "  epoch {}/{}: step={} loss={:.4}",
            epoch + 1,
            args.epochs,
            trainer.step(),
            last_loss.unwrap_or(0.0)
        )?;
        if let Some(dir) = ckpt_dir {
            trainer.save_state(dir, epoch + 1, 0, rng.state())?;
        }
    }
    if let Some(ref snap) = best_snap {
        trainer.restore_snapshot(snap)?;
    }

    let sg = trainer.step_graph_stats();
    if steady_steps > 0 && steady_toks > 0 {
        let ss_sec = steady_elapsed.as_secs_f64().max(1e-6);
        writeln!(
            out,
            "  steady-state: {:.1} tok/s ({steady_toks} tok / {steady_steps} steps in \
             {ss_sec:.2}s, {:.1} ms/step) | cuda_graph(enabled={}, captures={}, hits={}, \
             fallbacks={})",
            steady_toks as f64 / ss_sec,
            ss_sec * 1e3 / (steady_steps as f64),
            sg.enabled,
            sg.captures,
            sg.hits,
            sg.fallbacks,
        )?;
    }

    let saved_metrics = metrics_writer
        .as_ref()
        .and_then(MetricsWriter::snapshot_bytes);
    if args.export_quantized {
        let q_mods = trainer.export_quantized_mlx_safetensors(&args.out, Some(&model_dir))?;
        writeln!(
            out,
            "Exported bit-exact MLX-affine quantized checkpoint ({q_mods} quantized modules) to \
             `{}` in {:.2}s.",
            args.out.display(),
            t_start.elapsed().as_secs_f64()
        )?;
    } else {
        trainer.export_safetensors_sharded(&args.out, Some(&model_dir))?;
        writeln!(
            out,
            "Exported sharded Full-FT Safetensors checkpoint to `{}` in {:.2}s.",
            args.out.display(),
            t_start.elapsed().as_secs_f64()
        )?;
    }
    if let (Some(mw), Some(bytes)) = (&metrics_writer, saved_metrics.as_deref()) {
        let _ = mw.restore_bytes(bytes);
    }
    let elapsed_s = t_start.elapsed().as_secs_f64();
    let final_loss = last_loss.unwrap_or(0.0);
    run_guard.succeed(&serde_json::json!({
        "steps": trainer.step(),
        "epochs": epochs_completed,
        "initial_train_nll": initial_train_nll,
        "final_train_nll": final_loss,
        "best_val_nll": best_val_nll,
        "elapsed_secs": elapsed_s,
    }));
    Ok(())
}

pub(in crate::train) fn run_train_dus(args: TrainDusArgs) -> Result<()> {
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let cfg = CausalLmConfig::from_file(&model_dir.join("config.json"))?;
    let mut spec = DusSpec::interleaved_zero_init(cfg.num_hidden_layers, args.target_layers)?;
    spec.layer_prefix = args.layer_prefix;
    spec.verify_step0_identity = args.verify_step0_identity;

    let t0 = Instant::now();
    let report = apply_dus_to_safetensors(&model_dir, &args.out, &spec)?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "Applied Zero-Init DUS ({} -> {} layers, {} zero-init residual layers) into `{}` in {:.2}s",
        report.src_num_layers,
        report.dst_num_layers,
        report.zero_init_layers,
        args.out.display(),
        t0.elapsed().as_secs_f64(),
    )?;

    if args.verify_step0_identity {
        let backend = Arc::new(
            tensa::DefaultBackend::open()
                .context("failed to open GPU backend for DUS Step-0 identity check")?,
        );
        let probe_ids: [u32; 4] = [1, 2, 3, 4];
        let max_diff = verify_dus_step0_identity(
            Arc::clone(&backend),
            &model_dir,
            &args.out,
            &probe_ids,
            args.max_identity_diff,
        )?;
        writeln!(
            out,
            "  Step-0 identity verified: max_abs_logprob_diff={max_diff:.6} (<= {:.6})",
            args.max_identity_diff
        )?;
    }
    Ok(())
}
