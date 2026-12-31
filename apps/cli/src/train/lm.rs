//! Causal LM SFT, Full Fine-Tuning, Group-STE QAT, and Zero-Init DUS CLI runners.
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
use super::*;
#[allow(unused_imports)]
use crate::{
    hf_hub_io::{PushHubOptions, push_to_hf_hub_blocking, require_hf_token, resolve_dataset_input},
    hub::DEFAULT_HF_ENDPOINT,
    train_ops::{TrainRunGuard, TrainRunStore, probe_local_vram_budget_bytes},
};

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub(super) fn run_train_sft(args: TrainSftArgs) -> Result<()> {
    if args.epochs == 0 || args.batch == 0 || args.micro_batch == 0 {
        bail!("--epochs, --batch, and --micro-batch must be >= 1");
    }
    if !args.lr.is_finite() || args.lr <= 0.0 {
        bail!("--lr must be finite and > 0");
    }
    let quant_mode = parse_lm_quant(&args.quant, args.group_size)?;
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let data_path = resolve_dataset_input(&args.data.to_string_lossy())?;
    let eval_path = match &args.eval_data {
        Some(p) => Some(resolve_dataset_input(&p.to_string_lossy())?),
        None => None,
    };

    let plan_req = TrainPlanRequest {
        mode: TrainPlanMode::Sft,
        quant: quant_mode,
        rank: args.rank,
        targets: LmLoraTarget::all(),
        layer_range: None,
        optim_8bit: args.optim_8bit,
        num_examples: args.max_examples.unwrap_or(0),
        epochs: args.epochs,
        batch_size: args.batch,
        micro_batch: args.micro_batch,
        max_seq_len: args.max_seq_len,
        group_size: 1,
        cartridge_slots: 0,
        router_layers: 0,
        local_vram_budget_bytes: 0,
    };
    if maybe_print_plan(&model_dir, &data_path, &plan_req, args.plan, args.plan_json)? {
        return Ok(());
    }

    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "sft",
                "local",
                &args.model,
                &args.quant,
                args.rank,
                &args.out,
                &serde_json::json!({}),
            )
        },
    );

    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for SFT")?,
    );
    let mut out = io::stdout().lock();

    let t_load = Instant::now();
    let model = Arc::new(
        CausalLmModel::load_with_quant(Arc::clone(&backend), &model_dir, quant_mode)?
            .with_system_prompt(args.system.as_deref()),
    );
    let cfg = model.config();
    let eos = cfg.eos_token_ids.first().copied();

    writeln!(
        out,
        "tensa train sft | device={} | family={:?} ({}L D={} V={}) | quant={quant_mode:?} | \
         base={:.2} GiB (linear={:.2} GiB) | loaded in {:.2}s",
        backend.device_name(),
        cfg.family,
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.vocab_size,
        model.memory_bytes() as f64 / GIB_F64,
        model.linear_memory_bytes() as f64 / GIB_F64,
        t_load.elapsed().as_secs_f64(),
    )?;

    let tok_hash = compute_tokenizer_fingerprint(&model_dir);
    let fallback_tpl = ChatTemplate::fallback_chatml();
    let active_tpl = if args.raw_prompt {
        &fallback_tpl
    } else {
        model.chat_template()
    };
    let tpl_hash = if args.raw_prompt {
        format!("{tok_hash}_raw")
    } else {
        tok_hash.clone()
    };
    let (tok_ds, cache_path, cache_hit) = load_or_build_tokenized_dataset(
        &data_path,
        &default_tok_cache_dir(),
        model.tokenizer(),
        &tok_hash,
        active_tpl,
        &tpl_hash,
        eos,
        args.max_seq_len,
    )?;
    let meta = tok_ds.meta();
    writeln!(
        out,
        "  tok_cache ({}) : {} examples | {} tok (p50={} p95={} max={}) | {}",
        if cache_hit { "mmap hit" } else { "built+mmap" },
        meta.num_examples,
        meta.total_tokens,
        meta.p50_len,
        meta.p95_len,
        meta.max_len,
        cache_path.display(),
    )?;
    let train_count = args
        .max_examples
        .filter(|&c| c > 0)
        .map_or(tok_ds.len(), |c| c.min(tok_ds.len()));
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

    let alpha = args.alpha.unwrap_or((args.rank * 2) as f32);
    let parsed_targets = LmLoraTarget::parse_spec(&args.targets)?;
    let sft_ckpt: CheckpointingMode = args.checkpointing.parse()?;
    let lora_cfg = CausalLoraConfig {
        rank: args.rank,
        alpha,
        targets: parsed_targets,
        weight_decay: args.weight_decay,
        lora_plus_b_lr_ratio: args.lora_plus,
        optimizer_8bit: args.optim_8bit,
        seed: args.seed,
        neftune_noise_alpha: args.neftune,
        checkpointing: sft_ckpt,
        cuda_graph: !args.no_cuda_graph,
        ..CausalLoraConfig::default()
    };
    let mut trainer = CausalLoraTrainer::new(Arc::clone(&model), lora_cfg)?;
    let mut start_epoch = 0_usize;
    let mut start_cursor = 0_usize;
    let mut rng = SplitMix64::new(args.seed);

    if let Some(ref resume_dir) = args.resume {
        let meta = trainer.load_state(resume_dir)?;
        start_epoch = meta.epoch;
        start_cursor = meta.data_cursor;
        rng = SplitMix64::from_state(meta.rng_state);
        writeln!(
            out,
            "  resumed atomic state from `{}` (step={} epoch={} cursor={})",
            resume_dir.display(),
            meta.step,
            meta.epoch,
            meta.data_cursor,
        )?;
    } else if let Some(ref init_dir) = args.init_adapter {
        trainer.load_peft(init_dir)?;
        writeln!(
            out,
            "  warm-started LoRA weights from `--init-adapter {}`",
            init_dir.display()
        )?;
    }

    writeln!(
        out,
        "  examples={} (streaming mmap) | rank={} alpha={} | lora_plus={:.1}x | optim={} | \
         trainable={:.2}M | trainer_mem={:.1} MiB (CCE={:.2} MiB)",
        train_count,
        args.rank,
        alpha,
        args.lora_plus,
        if args.optim_8bit {
            "AdamW-8bit"
        } else {
            "AdamW-FP32"
        },
        trainer.trainable_param_count() as f64 / 1e6,
        trainer.trainer_memory_bytes() as f64 / MIB_F64,
        trainer.cce_memory_bytes() as f64 / MIB_F64,
    )?;

    let mut best_val_nll: Option<f64> = None;
    let mut best_snap = None;
    if let Some(ref evals) = eval_ex {
        let mut nll_sum = 0.0_f64;
        let mut tok_sum = 0_usize;
        for ex in evals {
            let f = trainer.forward_logprobs(ex, true)?;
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

    let steps_per_epoch = train_count.div_ceil(args.batch);
    let total_steps = steps_per_epoch * args.epochs;
    let warmup_steps = (total_steps / 10).max(1);
    let mut order: Vec<usize> = (0..train_count).collect();
    let t_start = Instant::now();
    let mut effective_mb = args.micro_batch.min(args.batch);
    let metrics_writer = MetricsWriter::create(&args.out).ok();
    let mut initial_train_nll: Option<f64> = None;
    let mut last_train_nll = 0.0_f64;
    let mut stale_eval_epochs = 0_usize;
    let mut early_stopped = false;
    let mut last_eval_step = 0_u64;
    let mut epochs_completed = 0_usize;
    let mut train_loop_steps = 0_usize;
    let mut steady_toks = 0_usize;
    let mut steady_steps = 0_usize;
    let mut steady_elapsed = std::time::Duration::ZERO;
    trainer.zero_grad()?;

    for epoch in start_epoch..args.epochs {
        let mut ep_rng = SplitMix64::new(args.seed.wrapping_add(epoch as u64 + 1));
        ep_rng.shuffle(&mut order);
        let t_ep = Instant::now();
        let mut ep_nll_sum = 0.0_f64;
        let mut ep_sup_toks = 0_usize;
        let mut ep_total_toks = 0_usize;
        let mut cursor = if epoch == start_epoch {
            start_cursor.min(order.len())
        } else {
            0
        };

        while cursor < order.len() {
            let end = (cursor + args.batch).min(order.len());
            let slice = &order[cursor..end];
            // Stream ONLY this mini-batch from `mmap` into host memory.
            let batch_owned: Vec<CausalExample> = slice
                .iter()
                .filter_map(|&idx| tok_ds.get_example(idx))
                .collect();
            let batch_refs: Vec<&CausalExample> = batch_owned.iter().collect();
            let local_indices: Vec<usize> = (0..batch_owned.len()).collect();
            let total_sup: usize = batch_owned
                .iter()
                .map(CausalExample::supervised_tokens)
                .sum();
            let inv_sup = 1.0_f32 / (total_sup.max(1) as f32);
            let step_idx = usize::try_from(trainer.step()).unwrap_or(usize::MAX);
            let next_step = trainer.step() + 1;
            let is_log_step = next_step == 1 || next_step.is_multiple_of(5) || end >= order.len();
            let lr = cosine_lr(step_idx, total_steps, warmup_steps, args.lr);

            let mut attempt = 0_usize;
            if train_loop_steps == 2 {
                let _ = backend.synchronize_device();
            }
            let t_step = Instant::now();
            let ((step_nll, step_sup, step_toks, opt_gnorm), used_mb) =
                run_with_oom_backoff(effective_mb.min(batch_owned.len().max(1)), |mb| {
                    if attempt > 0 {
                        trainer.zero_grad()?;
                    }
                    attempt += 1;
                    let mut nll_acc = 0.0_f64;
                    let mut sup_acc = 0_usize;
                    let mut tok_acc = 0_usize;
                    if args.pack_tokens > 0 {
                        let packs = pack_indices_by_token_budget(
                            &local_indices,
                            &batch_owned,
                            args.pack_tokens,
                            mb,
                        );
                        for pack in packs {
                            let pack_refs: Vec<&CausalExample> =
                                pack.iter().filter_map(|&i| batch_owned.get(i)).collect();
                            if is_log_step {
                                let stats =
                                    trainer.forward_backward_sft_batch(&pack_refs, inv_sup)?;
                                for (ex, st) in pack_refs.iter().zip(stats) {
                                    nll_acc += st.mean_nll * (st.supervised_tokens as f64);
                                    sup_acc += st.supervised_tokens;
                                    tok_acc += ex.seq_len();
                                }
                            } else {
                                trainer
                                    .forward_backward_sft_batch_zero_sync(&pack_refs, inv_sup)?;
                                for ex in &pack_refs {
                                    tok_acc += ex.seq_len();
                                }
                            }
                        }
                    } else {
                        for chunk in batch_refs.chunks(mb) {
                            if is_log_step {
                                let stats = trainer.forward_backward_sft_batch(chunk, inv_sup)?;
                                for (ex, st) in chunk.iter().zip(stats) {
                                    nll_acc += st.mean_nll * (st.supervised_tokens as f64);
                                    sup_acc += st.supervised_tokens;
                                    tok_acc += ex.seq_len();
                                }
                            } else {
                                trainer.forward_backward_sft_batch_zero_sync(chunk, inv_sup)?;
                                for ex in chunk {
                                    tok_acc += ex.seq_len();
                                }
                            }
                        }
                    }
                    let gnorm = if is_log_step {
                        Some(trainer.optim_step(lr)?.grad_norm)
                    } else {
                        let _ = trainer.optim_step_zero_sync_auto(lr)?;
                        None
                    };
                    Ok((nll_acc, sup_acc, tok_acc, gnorm))
                })?;

            effective_mb = effective_mb.min(used_mb);
            cursor = end;
            ep_nll_sum += step_nll;
            ep_sup_toks += step_sup;
            ep_total_toks += step_toks;
            let _ = rng.next_u64();

            let cur_step = trainer.step();
            train_loop_steps += 1;
            if train_loop_steps > 2 {
                steady_elapsed += t_step.elapsed();
                steady_toks += step_toks;
                steady_steps += 1;
            }
            let elapsed = t_ep.elapsed().as_secs_f64().max(1e-6);
            let mean_nll = ep_nll_sum / (ep_sup_toks.max(1) as f64);
            let tps = ep_total_toks as f64 / elapsed;
            if initial_train_nll.is_none() && step_sup > 0 {
                initial_train_nll = Some(mean_nll);
            }
            if step_sup > 0 {
                last_train_nll = mean_nll;
            }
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
                    model.config(),
                    &seg_lens,
                    alloc_toks,
                    t_step.elapsed().as_secs_f64().max(1e-6),
                    hw_env,
                    true,
                    trainer.trainable_param_count(),
                    model.memory_bytes(),
                    trainer.resolved_checkpointing() != CheckpointingMode::Off,
                );
                let mut rec = MetricRecord::new(cur_step, epoch + 1, "train");
                rec.nll = Some(mean_nll);
                rec.lr = Some(lr);
                rec.grad_norm = opt_gnorm.map(f64::from);
                rec.tok_per_sec = Some(tps);
                rec.effective_token_ratio = Some(compute_tel.effective_token_ratio);
                rec.estimated_mfu_pct = Some(compute_tel.estimated_mfu_pct);
                rec.estimated_hbm_bw_pct = Some(compute_tel.estimated_hbm_bw_pct);
                rec.cuda_graph_captures = Some(sg.captures);
                rec.cuda_graph_replays = Some(sg.replays());
                let _ = mw.append(&rec);
            }
            if is_log_step {
                writeln!(
                    out,
                    "  [epoch {}/{} step {cur_step}] lr={lr:.2e} nll={mean_nll:.4} ppl={:.2} \
                     gnorm={:.3} | {tps:.0} tok/s | gpu={:.2} GiB",
                    epoch + 1,
                    args.epochs,
                    mean_nll.exp(),
                    opt_gnorm.unwrap_or(0.0),
                    backend.current_allocated_bytes() as f64 / GIB_F64,
                )?;
                out.flush()?;
            }
            if args.save_every > 0
                && cur_step.is_multiple_of(args.save_every)
                && let Some(ref ckpt_dir) = args.checkpoint_dir
            {
                let _ = trainer.save_state(ckpt_dir, epoch, cursor, rng.state())?;
            }
            if args.eval_every_steps > 0
                && cur_step.is_multiple_of(args.eval_every_steps as u64)
                && let Some(ref evals) = eval_ex
            {
                let mut nll_sum = 0.0_f64;
                let mut tok_sum = 0_usize;
                for ex in evals {
                    let f = trainer.forward_logprobs(ex, true)?;
                    nll_sum += f.mean_nll * (f.supervised_tokens as f64);
                    tok_sum += f.supervised_tokens;
                }
                let val_nll = nll_sum / (tok_sum.max(1) as f64);
                last_eval_step = cur_step;
                let improved = best_val_nll.is_none_or(|b| val_nll < b - 1e-4);
                if improved {
                    best_val_nll = Some(val_nll);
                    best_snap = Some(trainer.snapshot()?);
                    stale_eval_epochs = 0;
                } else {
                    stale_eval_epochs += 1;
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
                if args.early_stop_patience > 0 && stale_eval_epochs >= args.early_stop_patience {
                    early_stopped = true;
                    break;
                }
            }
        }
        if early_stopped {
            epochs_completed = epoch + 1;
            break;
        }
        epochs_completed = epoch + 1;

        if let Some(ref evals) = eval_ex
            && trainer.step() != last_eval_step
        {
            let mut nll_sum = 0.0_f64;
            let mut tok_sum = 0_usize;
            for ex in evals {
                let f = trainer.forward_logprobs(ex, true)?;
                nll_sum += f.mean_nll * (f.supervised_tokens as f64);
                tok_sum += f.supervised_tokens;
            }
            let val_nll = nll_sum / (tok_sum.max(1) as f64);
            let improved = best_val_nll.is_none_or(|b| val_nll < b - 1e-4);
            if improved {
                best_val_nll = Some(val_nll);
                best_snap = Some(trainer.snapshot()?);
                stale_eval_epochs = 0;
            } else {
                stale_eval_epochs += 1;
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
            if args.early_stop_patience > 0 && stale_eval_epochs >= args.early_stop_patience {
                writeln!(
                    out,
                    "  early stopping triggered after {} non-improving eval epoch(s); restoring \
                     best snapshot",
                    stale_eval_epochs
                )?;
                break;
            }
        }
    }

    if let Some(ref snap) = best_snap {
        trainer.restore_snapshot(snap)?;
    }

    if let Some(ref ckpt_dir) = args.checkpoint_dir {
        let _ = trainer.save_state(ckpt_dir, epochs_completed, 0, rng.state())?;
        writeln!(out, "  saved atomic full state to `{}`", ckpt_dir.display())?;
    }

    let digest = blake3::hash(args.data.to_string_lossy().as_bytes())
        .to_hex()
        .to_string();
    let saved_metrics = metrics_writer
        .as_ref()
        .and_then(MetricsWriter::snapshot_bytes);
    trainer.export_peft(&args.out, &digest)?;
    if let (Some(mw), Some(bytes)) = (&metrics_writer, saved_metrics.as_deref()) {
        let _ = mw.restore_bytes(bytes);
    }
    let elapsed_s = t_start.elapsed().as_secs_f64();
    let _ = write_model_card(
        &args.out,
        &ModelCardSpec {
            mode: "sft".to_owned(),
            base_model: args.model.clone(),
            quant: args.quant.clone(),
            rank: args.rank,
            alpha,
            epochs: epochs_completed,
            steps: trainer.step(),
            lr: args.lr,
            train_examples: train_count,
            val_examples: eval_ex.as_ref().map_or(0, Vec::len),
            initial_loss: initial_train_nll.unwrap_or(last_train_nll),
            final_loss: last_train_nll,
            best_val_nll,
            elapsed_secs: elapsed_s,
            comparisons: Vec::new(),
        },
    );
    run_guard.succeed(&serde_json::json!({
        "steps": trainer.step(),
        "best_val_nll": best_val_nll,
        "final_train_nll": last_train_nll,
        "elapsed_secs": elapsed_s,
    }));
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
    writeln!(
        out,
        "\nExported Causal LM PEFT adapter to `{}` in {elapsed_s:.2}s total.",
        args.out.display(),
    )?;
    Ok(())
}

fn parse_qat_scheme(raw: &str) -> Result<QatSchemeConfig> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mlx_affine" | "mlx-affine" | "affine" => Ok(QatSchemeConfig::MlxAffine),
        "symmetric" | "sym" => Ok(QatSchemeConfig::Symmetric),
        other => bail!("invalid `--qat-scheme {other}`: expected `mlx_affine` or `symmetric`"),
    }
}

pub(super) fn run_train_full(args: TrainFullArgs) -> Result<()> {
    run_train_full_with_overrides(args, None, Vec::new(), None)
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub(super) fn run_train_full_with_overrides(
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
    let precision_mode: BlockPrecisionMode = args.precision.parse()?;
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
    if precision_mode != BlockPrecisionMode::Bf16 && qat.is_some() {
        bail!(
            "--precision {} cannot be combined with QAT (--qat-bits / recipe qat)",
            precision_mode.as_str()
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
                precision_mode.as_str(),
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
        precision_mode.as_str(),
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
                let _ = mw.append(&rec);
            }
            if is_log_step {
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

pub(super) fn run_train_dus(args: TrainDusArgs) -> Result<()> {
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
