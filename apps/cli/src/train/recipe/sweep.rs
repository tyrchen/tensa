//! Recipe hyperparameter sweep (`tensa train sweep`) and run history (`tensa train runs`).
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

#[allow(clippy::disallowed_methods, clippy::too_many_lines)]
pub(in crate::train) fn run_train_sweep(args: TrainSweepArgs) -> Result<()> {
    let cfg = TrainRecipeConfig::from_file(&args.config)?;
    let mode = cfg.mode.trim().to_ascii_lowercase();
    if !matches!(mode.as_str(), "auto" | "sft") {
        bail!(
            "tensa train sweep currently supports SFT recipes (`mode: auto` or `mode: sft`), got \
             `mode: {mode}`"
        );
    }
    let trials = cfg.expand_sweep_trials(args.max_trials)?;
    let chosen_model = cfg.model.clone().unwrap_or_else(|| "qwen3-1.7b".to_owned());

    if args.dry_run {
        let mut out = io::stdout().lock();
        if args.json {
            writeln!(out, "{}", serde_json::to_string_pretty(&trials)?)?;
        } else {
            writeln!(
                out,
                "tensa train sweep (dry-run) | model={chosen_model} | data={} | trials={}",
                cfg.data,
                trials.len()
            )?;
            writeln!(
                out,
                "  {:<28} {:>4} {:>9} {:>3} {:>5}  OUT_DIR",
                "TRIAL", "r", "LR", "EP", "L+"
            )?;
            for t in &trials {
                writeln!(
                    out,
                    "  {:<28} {:>4} {:>9.2e} {:>3} {:>5.1}  {}",
                    t.name,
                    t.rank,
                    t.lr,
                    t.epochs,
                    t.lora_plus,
                    t.out_dir.display()
                )?;
            }
        }
        return Ok(());
    }

    let data_path = resolve_dataset_input(&cfg.data)?;
    let eval_path = match cfg.eval_data {
        Some(ref ev) => Some(resolve_dataset_input(ev)?),
        None => None,
    };
    let model_dir = resolve_causal_lm_dir(&chosen_model)?;
    let quant_mode = parse_lm_quant(&cfg.quant, cfg.group_size)?;

    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "sweep",
                "local",
                &chosen_model,
                &cfg.quant,
                cfg.rank,
                &cfg.out,
                &serde_json::json!({ "trials": trials.len(), "data": cfg.data }),
            )
        },
    );

    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for sweep")?,
    );
    {
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "tensa train sweep | device={} | model={chosen_model} | quant={quant_mode:?} | \
             trials={} (shared frozen base model + mmap cache)",
            backend.device_name(),
            trials.len(),
        )?;
    }
    let model = Arc::new(
        CausalLmModel::load_with_quant(backend, &model_dir, quant_mode)?
            .with_system_prompt(cfg.system.as_deref()),
    );
    let eos = model.config().eos_token_ids.first().copied();
    let tok_hash = compute_tokenizer_fingerprint(&model_dir);
    let (tok_ds, cache_path, cache_hit) = load_or_build_tokenized_dataset(
        &data_path,
        &default_tok_cache_dir(),
        model.tokenizer(),
        &tok_hash,
        model.chat_template(),
        &tok_hash,
        eos,
        cfg.max_seq_len,
    )?;
    let eval_examples = match eval_path {
        Some(ref ep) => Some(load_sft_jsonl_with_template(
            ep,
            model.tokenizer(),
            model.chat_template(),
            eos,
            cfg.max_seq_len,
        )?),
        None => None,
    };
    {
        let meta = tok_ds.meta();
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "  tok_cache ({}) : {} examples | {} tok | {}",
            if cache_hit { "mmap hit" } else { "built+mmap" },
            meta.num_examples,
            meta.total_tokens,
            cache_path.display(),
        )?;
    }

    let capped_slice: Option<Vec<CausalExample>> = cfg.max_examples.and_then(|cap| {
        if cap > 0 && cap < tok_ds.len() {
            Some((0..cap).filter_map(|i| tok_ds.get(i)).collect())
        } else {
            None
        }
    });

    let cancel = AtomicBool::new(false);
    let mut outcomes = Vec::with_capacity(trials.len());

    for trial in &trials {
        {
            let mut out = io::stdout().lock();
            writeln!(
                out,
                "\n==> [{}/{}] {} (r={}, lr={:.2e}, epochs={}, lora_plus={:.1})",
                trial.index,
                trials.len(),
                trial.name,
                trial.rank,
                trial.lr,
                trial.epochs,
                trial.lora_plus,
            )?;
        }
        let job_cfg = SftJobConfig {
            out_dir: trial.out_dir.clone(),
            rank: trial.rank,
            alpha: trial.alpha,
            lora_plus: trial.lora_plus,
            optim_8bit: cfg.optim_8bit,
            lr: trial.lr,
            weight_decay: cfg.weight_decay,
            epochs: trial.epochs,
            batch_size: cfg.batch,
            micro_batch: cfg.micro_batch,
            pack_tokens: cfg.pack_tokens,
            checkpointing: tensa_lm_train::CheckpointingMode::Auto,
            cuda_graph: true,
            val_ratio: if eval_examples.is_some() { 0.0 } else { 0.1 },
            early_stop_patience: cfg.early_stop_patience,
            compare_samples: 0,
            compare_max_new_tokens: 0,
            seed: cfg.seed,
            init_adapter: cfg.init_adapter.clone(),
            checkpoint_dir: None,
            resume: None,
            targets: cfg.targets.clone(),
            neftune_alpha: cfg.neftune_alpha,
            eval_every_steps: cfg.eval_every_steps,
            save_every_steps: 0,
            fp8: cfg.resolved_fp8_config()?,
        };
        let on_event = |ev: TrainJobEvent| {
            if let TrainJobEvent::Eval {
                epoch,
                epochs,
                step,
                val_nll,
                best_val_nll,
                early_stopped,
                ..
            } = ev
            {
                let mut out = io::stdout().lock();
                let _ = writeln!(
                    out,
                    "    [val {epoch}/{epochs} step {step}] val_nll={val_nll:.4} \
                     (best={best_val_nll:.4}{})",
                    if early_stopped { ", early stop" } else { "" }
                );
            }
        };
        let rep = if let Some(ref slice) = capped_slice {
            run_sft_job_dataset(
                Arc::clone(&model),
                slice.as_slice(),
                eval_examples.as_deref(),
                &job_cfg,
                &cancel,
                on_event,
            )?
        } else {
            run_sft_job_dataset(
                Arc::clone(&model),
                &tok_ds,
                eval_examples.as_deref(),
                &job_cfg,
                &cancel,
                on_event,
            )?
        };
        outcomes.push(SweepTrialOutcome {
            index: trial.index,
            name: trial.name.clone(),
            lr: trial.lr,
            rank: trial.rank,
            epochs: trial.epochs,
            lora_plus: trial.lora_plus,
            out_dir: trial.out_dir.clone(),
            initial_train_nll: rep.initial_train_nll,
            final_train_nll: rep.final_train_nll,
            best_val_nll: rep.best_val_nll,
            early_stopped: rep.early_stopped,
            elapsed_secs: rep.elapsed_secs,
        });
    }

    let sweep_report = SweepReport::from_outcomes(chosen_model.clone(), cfg.data.clone(), outcomes);
    std::fs::create_dir_all(&cfg.out)?;
    let report_path = cfg.out.join("sweep_report.json");
    std::fs::write(&report_path, serde_json::to_vec_pretty(&sweep_report)?)?;

    let total_sweep_secs: f64 = sweep_report.trials.iter().map(|t| t.elapsed_secs).sum();
    let best_trial = sweep_report.trials.first();
    run_guard.succeed(&serde_json::json!({
        "trials": sweep_report.trials.len(),
        "winner": sweep_report.winner,
        "best_val_nll": best_trial.and_then(|t| t.best_val_nll),
        "final_train_nll": best_trial.map(|t| t.final_train_nll),
        "elapsed_secs": total_sweep_secs,
        "report_path": report_path,
    }));

    let mut out = io::stdout().lock();
    if args.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&sweep_report)?)?;
    } else {
        writeln!(out)?;
        write!(out, "{}", sweep_report.format_leaderboard())?;
        writeln!(out, "\nSaved sweep report -> {}", report_path.display())?;
        if let Some(ref win_dir) = sweep_report.winner_out_dir {
            let eval_target = cfg.eval_data.as_deref().unwrap_or(&cfg.data);
            writeln!(
                out,
                "Evaluate winner:\n  tensa eval --model {chosen_model} --data {eval_target} \
                 --adapter winner={}",
                win_dir.display(),
            )?;
        }
    }
    Ok(())
}

pub(in crate::train) fn run_train_runs(args: TrainRunsArgs) -> Result<()> {
    let store = TrainRunStore::open_default()?;
    let runs = store.list_recent(args.limit)?;
    let mut out = io::stdout().lock();
    if args.json {
        writeln!(out, "{}", serde_json::to_string_pretty(&runs)?)?;
        return Ok(());
    }
    if runs.is_empty() {
        writeln!(out, "No training runs recorded yet.")?;
        return Ok(());
    }
    writeln!(
        out,
        "{:<16} {:<10} {:<10} {:<6} {:<18} {:>9} {:>9} {:>7}  OUT_DIR",
        "RUN_ID", "MODE", "STATUS", "QUANT", "MODEL", "VAL_NLL", "TRAIN_NLL", "TIME"
    )?;
    for r in runs {
        let m: serde_json::Value =
            serde_json::from_str(&r.metrics_json).unwrap_or(serde_json::Value::Null);
        let val_s = m
            .get("best_val_nll")
            .or_else(|| m.get("bestValNll"))
            .and_then(serde_json::Value::as_f64)
            .map_or_else(|| "—".to_owned(), |v| format!("{v:.4}"));
        let train_s = m
            .get("final_train_nll")
            .or_else(|| m.get("finalTrainNll"))
            .or_else(|| m.get("final_loss"))
            .and_then(serde_json::Value::as_f64)
            .map_or_else(|| "—".to_owned(), |v| format!("{v:.4}"));
        let time_s = m
            .get("elapsed_secs")
            .or_else(|| m.get("elapsedSecs"))
            .and_then(serde_json::Value::as_f64)
            .map_or_else(|| "—".to_owned(), |v| format!("{v:.1}s"));
        writeln!(
            out,
            "{:<16} {:<10} {:<10} {:<6} {:<18} {:>9} {:>9} {:>7}  {}",
            r.run_id, r.mode, r.status, r.quant, r.model, val_s, train_s, time_s, r.out_dir,
        )?;
    }
    Ok(())
}
