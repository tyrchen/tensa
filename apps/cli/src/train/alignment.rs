//! Preference alignment & RL post-training CLI runners (`dpo`, `grpo`, `simpo`, `orpo`, `kto`).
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

pub(super) fn score_grpo_completion(decoded: &str, expected_answer: &str) -> f32 {
    let ans = expected_answer.trim();
    if ans.is_empty() {
        return 0.0;
    }
    let text = decoded.trim();
    if text.eq_ignore_ascii_case(ans) || text.contains(ans) {
        1.0
    } else if text
        .to_ascii_lowercase()
        .contains(&ans.to_ascii_lowercase())
    {
        0.75
    } else {
        0.0
    }
}

#[allow(clippy::cast_precision_loss)]
pub(super) fn run_train_dpo(args: TrainDpoArgs) -> Result<()> {
    if args.epochs == 0 || args.batch == 0 {
        bail!("--epochs and --batch must be >= 1");
    }
    let quant_mode = parse_lm_quant(&args.quant, args.group_size)?;
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let data_path = resolve_dataset_input(&args.data.to_string_lossy())?;
    let plan_req = TrainPlanRequest {
        mode: TrainPlanMode::Dpo,
        quant: quant_mode,
        rank: args.rank,
        targets: LmLoraTarget::all(),
        layer_range: None,
        optim_8bit: args.optim_8bit,
        num_examples: args.max_examples.unwrap_or(0),
        epochs: args.epochs,
        batch_size: args.batch,
        micro_batch: 1,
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
                "dpo",
                "local",
                &args.model,
                &args.quant,
                args.rank,
                &args.out,
                &serde_json::json!({ "beta": args.beta }),
            )
        },
    );
    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for DPO")?,
    );
    let mut out = io::stdout().lock();

    let model = Arc::new(
        CausalLmModel::load_with_quant(Arc::clone(&backend), &model_dir, quant_mode)?
            .with_system_prompt(args.system.as_deref()),
    );
    let eos = model.config().eos_token_ids.first().copied();
    let mut pairs = load_dpo_dataset(
        &data_path,
        model.tokenizer(),
        model.chat_template(),
        eos,
        args.max_seq_len,
    )?;
    if let Some(cap) = args.max_examples
        && cap > 0
        && cap < pairs.len()
    {
        pairs.truncate(cap);
    }

    let alpha = args.alpha.unwrap_or((args.rank * 2) as f32);
    let parsed_targets = LmLoraTarget::parse_spec(&args.targets)?;
    let mut trainer = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: args.rank,
            alpha,
            targets: parsed_targets,
            weight_decay: args.weight_decay,
            lora_plus_b_lr_ratio: args.lora_plus,
            optimizer_8bit: args.optim_8bit,
            seed: args.seed,
            ..CausalLoraConfig::default()
        },
    )?;
    let mut start_epoch = 0_usize;
    let mut ref_snap = None;
    if let Some(ref resume_dir) = args.resume {
        let meta = trainer.load_state(resume_dir)?;
        start_epoch = meta.epoch;
        writeln!(
            out,
            "  resumed DPO state from step={} epoch={}",
            meta.step, meta.epoch
        )?;
    } else if let Some(ref init_dir) = args.init_adapter {
        trainer.load_peft(init_dir)?;
        ref_snap = Some(trainer.snapshot()?);
        writeln!(
            out,
            "  warm-started DPO LoRA from `--init-adapter {}` (reference anchored to SFT \
             snapshot, 0 extra VRAM)",
            init_dir.display()
        )?;
    }

    let eval_pairs = if let Some(ref ev) = args.eval_data {
        let ev_path = resolve_dataset_input(&ev.to_string_lossy())?;
        load_dpo_dataset(
            &ev_path,
            model.tokenizer(),
            model.chat_template(),
            eos,
            args.max_seq_len,
        )?
    } else if pairs.len() >= 10 {
        let val_n = (pairs.len() / 10).max(1);
        pairs.split_off(pairs.len() - val_n)
    } else {
        Vec::new()
    };

    writeln!(
        out,
        "tensa train dpo | device={} | train_pairs={} val_pairs={} | beta={:.3} | \
         quant={quant_mode:?} | optim={}",
        backend.device_name(),
        pairs.len(),
        eval_pairs.len(),
        args.beta,
        if args.optim_8bit {
            "AdamW-8bit"
        } else {
            "AdamW-FP32"
        },
    )?;

    let total_steps = pairs.len().div_ceil(args.batch) * args.epochs;
    let warmup_steps = (total_steps / 10).max(1);
    let mut order: Vec<usize> = (0..pairs.len()).collect();
    let t_start = Instant::now();
    let metrics_writer = MetricsWriter::create(&args.out).ok();
    let mut watchdog = RlCollapseMonitor::new(0);
    let mut initial_loss: Option<f64> = None;
    let mut last_loss = 0.0_f64;
    let mut best_val_loss: Option<f64> = None;
    let mut best_val_acc: Option<f64> = None;
    let mut best_snap = None;
    let mut stale_epochs = 0_usize;

    for epoch in start_epoch..args.epochs {
        let mut rng = SplitMix64::new(args.seed.wrapping_add(epoch as u64 + 1));
        rng.shuffle(&mut order);
        for chunk in order.chunks(args.batch) {
            let batch_refs: Vec<_> = chunk.iter().filter_map(|&i| pairs.get(i)).collect();
            let step_idx = usize::try_from(trainer.step()).unwrap_or(usize::MAX);
            let lr = cosine_lr(step_idx, total_steps, warmup_steps, args.lr);
            let st = dpo_step_batch_with_ref(
                &mut trainer,
                &batch_refs,
                args.beta,
                lr,
                ref_snap.as_ref(),
            )?;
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
                rec.warnings = warnings.clone();
                let _ = mw.append(&rec);
            }
            writeln!(
                out,
                "  [epoch {}/{} step {}] lr={:.2e} loss={:.4} margin={:+.3} reward_acc={:.1}% \
                 gnorm={:.3}",
                epoch + 1,
                args.epochs,
                st.optim.step,
                st.optim.lr,
                st.mean_loss,
                st.mean_margin,
                st.reward_accuracy * 100.0,
                st.optim.grad_norm,
            )?;
            for w in &warnings {
                writeln!(out, "  [watchdog] {w}")?;
            }
            out.flush()?;
        }

        if !eval_pairs.is_empty() {
            let ev =
                eval_dpo_dataset_with_ref(&mut trainer, &eval_pairs, args.beta, ref_snap.as_ref())?;
            let improved = best_val_loss.is_none_or(|b| ev.mean_loss < b - 1e-4);
            if improved {
                best_val_loss = Some(ev.mean_loss);
                best_val_acc = Some(ev.accuracy);
                best_snap = Some(trainer.snapshot()?);
                stale_epochs = 0;
            } else {
                stale_epochs += 1;
            }
            let early_stop =
                args.early_stop_patience > 0 && stale_epochs >= args.early_stop_patience;
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(trainer.step(), epoch + 1, "eval");
                rec.nll = Some(ev.mean_loss);
                rec.reward_margin = Some(ev.mean_margin);
                let _ = mw.append(&rec);
            }
            writeln!(
                out,
                "  [val epoch {}/{}] dpo_loss={:.4} pref_acc={:.1}% margin={:+.3} ({}{})",
                epoch + 1,
                args.epochs,
                ev.mean_loss,
                ev.accuracy * 100.0,
                ev.mean_margin,
                if improved { "best" } else { "plateau" },
                if early_stop { ", early stop" } else { "" },
            )?;
            out.flush()?;
            if early_stop {
                break;
            }
        }
    }

    if let Some(ref snap) = best_snap {
        trainer.restore_snapshot(snap)?;
    }

    if let Some(ref ckpt_dir) = args.checkpoint_dir {
        let _ = trainer.save_state(ckpt_dir, args.epochs, 0, args.seed)?;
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
            mode: "dpo".to_owned(),
            base_model: args.model.clone(),
            quant: args.quant.clone(),
            rank: args.rank,
            alpha,
            epochs: args.epochs,
            steps: trainer.step(),
            lr: args.lr,
            train_examples: pairs.len(),
            val_examples: eval_pairs.len(),
            initial_loss: initial_loss.unwrap_or(last_loss),
            final_loss: last_loss,
            best_val_nll: best_val_loss,
            elapsed_secs: elapsed_s,
            comparisons: Vec::new(),
        },
    );
    run_guard.succeed(&serde_json::json!({
        "steps": trainer.step(),
        "final_loss": last_loss,
        "best_val_nll": best_val_loss,
        "val_pref_acc": best_val_acc,
        "elapsed_secs": elapsed_s,
    }));
    writeln!(
        out,
        "\nExported DPO PEFT adapter to `{}` in {elapsed_s:.2}s total.",
        args.out.display(),
    )?;
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
pub(super) fn run_train_grpo(args: TrainGrpoArgs) -> Result<()> {
    if args.epochs == 0 || args.batch == 0 {
        bail!("--epochs and --batch must be >= 1");
    }
    let quant_mode = parse_lm_quant(&args.quant, args.group_size_quant)?;
    let adv_mode = parse_lm_advantage(&args.algo)?;
    let model_dir = resolve_causal_lm_dir(&args.model)?;
    let data_path = resolve_dataset_input(&args.data.to_string_lossy())?;
    let plan_req = TrainPlanRequest {
        mode: TrainPlanMode::Grpo,
        quant: quant_mode,
        rank: args.rank,
        targets: LmLoraTarget::all(),
        layer_range: None,
        optim_8bit: args.optim_8bit,
        num_examples: args.max_examples.unwrap_or(0),
        epochs: args.epochs,
        batch_size: args.batch,
        micro_batch: 1,
        max_seq_len: args.max_prompt_len.saturating_add(args.max_new_tokens),
        group_size: args.group_size,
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
                "grpo",
                "local",
                &args.model,
                &args.quant,
                args.rank,
                &args.out,
                &serde_json::json!({ "algo": args.algo, "groupSize": args.group_size }),
            )
        },
    );
    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for GRPO")?,
    );
    let mut out = io::stdout().lock();

    let model = Arc::new(
        CausalLmModel::load_with_quant(Arc::clone(&backend), &model_dir, quant_mode)?
            .with_system_prompt(args.system.as_deref()),
    );
    let mut prompts = load_grpo_dataset(
        &data_path,
        model.tokenizer(),
        model.chat_template(),
        args.max_prompt_len,
    )?;
    if let Some(cap) = args.max_examples
        && cap > 0
        && cap < prompts.len()
    {
        prompts.truncate(cap);
    }

    let alpha = args.alpha.unwrap_or((args.rank * 2) as f32);
    let parsed_targets = LmLoraTarget::parse_spec(&args.targets)?;
    let mut lora_tr = CausalLoraTrainer::new(
        Arc::clone(&model),
        CausalLoraConfig {
            rank: args.rank,
            alpha,
            targets: parsed_targets,
            weight_decay: args.weight_decay,
            lora_plus_b_lr_ratio: args.lora_plus,
            optimizer_8bit: args.optim_8bit,
            seed: args.seed,
            ..CausalLoraConfig::default()
        },
    )?;
    let mut start_epoch = 0_usize;
    let mut ref_snap = None;
    if let Some(ref resume_dir) = args.resume {
        let meta = lora_tr.load_state(resume_dir)?;
        start_epoch = meta.epoch;
        writeln!(
            out,
            "  resumed GRPO state from step={} epoch={}",
            meta.step, meta.epoch
        )?;
    } else if let Some(ref init_dir) = args.init_adapter {
        lora_tr.load_peft(init_dir)?;
        ref_snap = Some(lora_tr.snapshot()?);
        writeln!(
            out,
            "  warm-started GRPO LoRA from `--init-adapter {}` (KL reference anchored to SFT \
             snapshot, 0 extra VRAM)",
            init_dir.display()
        )?;
    }

    let policy_loss = match args.policy_loss.trim().to_ascii_lowercase().as_str() {
        "grpo" => PolicyLossKind::Grpo,
        "gspo" => PolicyLossKind::Gspo,
        "cispo" => PolicyLossKind::Cispo,
        other => bail!("invalid --policy-loss `{other}`: expected `grpo`, `gspo`, or `cispo`"),
    };
    let mut grpo_cfg = if args.dapo {
        GenerativeGrpoConfig::dapo_default(args.max_new_tokens)
    } else {
        GenerativeGrpoConfig::default()
    };
    grpo_cfg.group_size = args.group_size;
    grpo_cfg.kl_coef = if args.dapo && (args.kl_coef - 0.04).abs() < 1e-6 {
        0.0
    } else {
        args.kl_coef
    };
    grpo_cfg.ppo_epochs = args.ppo_epochs;
    grpo_cfg.advantage_mode = adv_mode;
    grpo_cfg.policy_loss = policy_loss;
    if let Some(lo) = args.clip_eps_low {
        if !lo.is_finite() || lo <= 0.0 || lo >= 1.0 {
            bail!("--clip-eps-low must be finite and in (0, 1), got {lo}");
        }
        grpo_cfg.clip_eps_low = lo;
    }
    if let Some(hi) = args.clip_eps_high {
        if !hi.is_finite() || hi <= 0.0 || hi >= 10.0 {
            bail!("--clip-eps-high must be finite and in (0, 10), got {hi}");
        }
        grpo_cfg.clip_eps_high = hi;
    }
    if args.dynamic_sampling {
        grpo_cfg.dynamic_sampling = true;
    }
    if args.overlong_buffer > 0 {
        grpo_cfg.overlong_shaping = OverlongShapingConfig {
            buffer_tokens: args.overlong_buffer,
            max_penalty: 1.0,
        };
    }
    grpo_cfg.sampling = SamplingParams {
        max_new_tokens: args.max_new_tokens,
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        stop_token_ids: model.config().eos_token_ids.clone(),
    };
    grpo_cfg.seed = args.seed;
    let effective_policy_loss = grpo_cfg.policy_loss;
    let effective_kl_coef = grpo_cfg.kl_coef;

    enum GrpoRunner<B: Backend> {
        Sampler(Box<GenerativeGrpoTrainer<B>>),
        Shared(Box<SharedGrpoTrainer<B>>),
    }
    impl<B: Backend> GrpoRunner<B> {
        fn trainer(&self) -> Result<&CausalLoraTrainer<B>> {
            match self {
                Self::Sampler(g) => Ok(g.trainer()),
                Self::Shared(g) => Ok(g.trainer()?),
            }
        }
        fn trainer_mut(&mut self) -> Result<&mut CausalLoraTrainer<B>> {
            match self {
                Self::Sampler(g) => Ok(g.trainer_mut()),
                Self::Shared(g) => Ok(g.trainer_mut()?),
            }
        }
        fn set_ref_snapshot(&mut self, snap: Option<LoraAdapterSnapshot>) {
            match self {
                Self::Sampler(g) => g.set_ref_snapshot(snap),
                Self::Shared(g) => g.set_ref_snapshot(snap),
            }
        }
        fn shared_memory_report(&self) -> Option<SharedBridgeMemoryReport> {
            match self {
                Self::Sampler(_) => None,
                Self::Shared(g) => g.memory_report().ok(),
            }
        }
    }

    let mut grpo = if args.shared_bridge {
        let max_model_len = args
            .max_prompt_len
            .saturating_add(args.max_new_tokens)
            .saturating_add(16);
        let max_num_seqs = args.batch.saturating_mul(args.group_size).clamp(2, 256);
        let batch_cfg = ContinuousBatchConfig {
            max_num_seqs,
            max_num_batched_tokens: max_model_len.saturating_mul(max_num_seqs).min(4096),
            max_model_len,
            enable_prefix_cache: true,
            explicit_num_blocks: args.kv_blocks,
            ..ContinuousBatchConfig::default()
        };
        let rollout_engine = ContinuousBatchEngine::new(Arc::clone(&model), batch_cfg)?;
        let bridge = SharedBaseModelBridge::from_parts(lora_tr, rollout_engine)?;
        GrpoRunner::Shared(Box::new(SharedGrpoTrainer::from_bridge(bridge, grpo_cfg)?))
    } else {
        GrpoRunner::Sampler(Box::new(GenerativeGrpoTrainer::new(lora_tr, grpo_cfg)?))
    };
    if let Some(snap) = ref_snap {
        grpo.set_ref_snapshot(Some(snap));
    }

    let eval_prompts = if let Some(ref ev) = args.eval_data {
        let ev_path = resolve_dataset_input(&ev.to_string_lossy())?;
        load_grpo_dataset(
            &ev_path,
            model.tokenizer(),
            model.chat_template(),
            args.max_prompt_len,
        )?
    } else if prompts.len() >= 10 {
        let val_n = (prompts.len() / 10).max(1);
        prompts.split_off(prompts.len() - val_n)
    } else {
        Vec::new()
    };

    let bridge_tag = if let Some(rep) = grpo.shared_memory_report() {
        format!(
            " | shared_bridge=on vram_saved={:.1}MiB",
            rep.shared_base_vram_saved_mb()
        )
    } else {
        String::new()
    };
    writeln!(
        out,
        "tensa train grpo | device={} | train_prompts={} val_prompts={} | algo={adv_mode:?} \
         policy={:?} dapo={} G={} max_new={} kl={:.3} | quant={quant_mode:?} | \
         optim={}{bridge_tag}",
        backend.device_name(),
        prompts.len(),
        eval_prompts.len(),
        effective_policy_loss,
        args.dapo,
        args.group_size,
        args.max_new_tokens,
        effective_kl_coef,
        if args.optim_8bit {
            "AdamW-8bit"
        } else {
            "AdamW-FP32"
        },
    )?;

    let reward_verifier = match (&args.reward, &args.reward_cmd) {
        (Some(spec), _) => Some(RewardVerifier::from_spec(spec, args.reward_timeout_ms)?),
        (None, Some(cmd)) => Some(RewardVerifier::External(ExternalRewardVerifier::parse(
            cmd,
            args.reward_timeout_ms,
        )?)),
        (None, None) => None,
    };
    let total_steps = prompts.len().div_ceil(args.batch) * args.epochs;
    let warmup_steps = (total_steps / 10).max(1);
    let mut order: Vec<usize> = (0..prompts.len()).collect();
    let t_start = Instant::now();
    let metrics_writer = MetricsWriter::create(&args.out).ok();
    let mut watchdog = RlCollapseMonitor::new(args.max_new_tokens);
    let mut initial_loss: Option<f64> = None;
    let mut last_loss = 0.0_f64;
    let mut best_val_reward: Option<f64> = None;
    let mut best_snap = None;
    let mut stale_epochs = 0_usize;

    for epoch in start_epoch..args.epochs {
        let mut rng = SplitMix64::new(args.seed.wrapping_add(epoch as u64 + 1));
        rng.shuffle(&mut order);
        for chunk in order.chunks(args.batch) {
            let prompt_slices: Vec<&[u32]> = chunk
                .iter()
                .filter_map(|&i| prompts.get(i))
                .map(|p| p.prompt_ids.as_slice())
                .collect();
            let prompt_texts: Vec<&str> = chunk
                .iter()
                .filter_map(|&i| prompts.get(i))
                .map(|p| p.prompt.as_str())
                .collect();
            let answers: Vec<&str> = chunk
                .iter()
                .filter_map(|&i| prompts.get(i))
                .map(|p| p.answer.as_str())
                .collect();
            let step_idx = usize::try_from(grpo.trainer()?.step()).unwrap_or(usize::MAX);
            let lr = cosine_lr(step_idx, total_steps, warmup_steps, args.lr);
            let tok_ref = Arc::clone(&model);
            let verifier_ref = reward_verifier.as_ref();
            let mut score_cb = |pi: usize, comp_ids: &[u32]| {
                let decoded = tok_ref
                    .tokenizer()
                    .decode(comp_ids, true)
                    .unwrap_or_default();
                let ans = answers.get(pi).copied().unwrap_or("");
                if let Some(v) = verifier_ref {
                    let p_txt = prompt_texts.get(pi).copied().unwrap_or("");
                    #[allow(clippy::cast_possible_truncation)]
                    match v.score(p_txt, &decoded, ans) {
                        Ok(r) => r as f32,
                        Err(err) => {
                            tracing::warn!(error = %err, "external reward verifier failed; using 0.0");
                            0.0
                        }
                    }
                } else {
                    score_grpo_completion(&decoded, ans)
                }
            };
            let (st, shared_tel) = match &mut grpo {
                GrpoRunner::Sampler(g) => (g.step_batch(&prompt_slices, lr, &mut score_cb)?, None),
                GrpoRunner::Shared(g) => {
                    let ss = g.step_batch(&prompt_slices, lr, &mut score_cb)?;
                    (
                        ss.grpo,
                        Some((
                            ss.shared_base_vram_saved_mb,
                            ss.kv_invalidations,
                            ss.rollout_train_cycles,
                        )),
                    )
                }
            };
            if initial_loss.is_none() && st.skipped_zero_variance_groups < prompt_slices.len() {
                initial_loss = Some(st.mean_loss);
            }
            if st.skipped_zero_variance_groups < prompt_slices.len() {
                last_loss = st.mean_loss;
            }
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
                if let Some((saved_mb, kv_inv, cycles)) = shared_tel {
                    rec.shared_base_vram_saved_mb = Some(saved_mb);
                    rec.kv_invalidations = Some(kv_inv);
                    rec.rollout_train_cycles = Some(cycles);
                }
                rec.warnings = warnings.clone();
                let _ = mw.append(&rec);
            }
            let skip_tag = if st.skipped_zero_variance_groups > 0 {
                format!(" skipped={}", st.skipped_zero_variance_groups)
            } else {
                String::new()
            };
            let shared_tag = if let Some((saved_mb, kv_inv, cycles)) = shared_tel {
                format!(" saved={saved_mb:.1}MiB kv_inv={kv_inv} cycles={cycles}")
            } else {
                String::new()
            };
            writeln!(
                out,
                "  [epoch {}/{} step {}] lr={:.2e} reward={:.3} len={:.1} loss={:.4} kl={:.4} \
                 ent={:.2} clip={:.1}% drift={:.5} gnorm={:.3}{skip_tag}{shared_tag}",
                epoch + 1,
                args.epochs,
                st.optim.step,
                st.optim.lr,
                st.mean_reward,
                st.mean_completion_len,
                st.mean_loss,
                st.mean_kl,
                st.mean_entropy,
                st.clip_fraction * 100.0,
                st.max_sample_train_diff,
                st.optim.grad_norm,
            )?;
            for w in &warnings {
                writeln!(out, "  [watchdog] {w}")?;
            }
            out.flush()?;
        }

        if !eval_prompts.is_empty() {
            let ev_slices: Vec<&[u32]> = eval_prompts
                .iter()
                .map(|p| p.prompt_ids.as_slice())
                .collect();
            let tok_ref = Arc::clone(&model);
            let verifier_ref = reward_verifier.as_ref();
            let mut eval_cb = |pi: usize, comp_ids: &[u32]| {
                let decoded = tok_ref
                    .tokenizer()
                    .decode(comp_ids, true)
                    .unwrap_or_default();
                let ans = eval_prompts.get(pi).map_or("", |p| p.answer.as_str());
                if let Some(v) = verifier_ref {
                    let p_txt = eval_prompts.get(pi).map_or("", |p| p.prompt.as_str());
                    let score_f64 = v.score(p_txt, &decoded, ans).unwrap_or(0.0);
                    #[allow(clippy::cast_possible_truncation)]
                    let score_f32 = score_f64 as f32;
                    score_f32
                } else {
                    score_grpo_completion(&decoded, ans)
                }
            };
            let ev = match &mut grpo {
                GrpoRunner::Sampler(g) => g.eval_prompts(&ev_slices, &mut eval_cb)?,
                GrpoRunner::Shared(g) => g.eval_prompts(&ev_slices, &mut eval_cb)?,
            };
            let improved = best_val_reward.is_none_or(|b| ev.mean_reward > b + 1e-4);
            if improved {
                best_val_reward = Some(ev.mean_reward);
                best_snap = Some(grpo.trainer()?.snapshot()?);
                stale_epochs = 0;
            } else {
                stale_epochs += 1;
            }
            let early_stop =
                args.early_stop_patience > 0 && stale_epochs >= args.early_stop_patience;
            if let Some(ref mw) = metrics_writer {
                let mut rec = MetricRecord::new(grpo.trainer()?.step(), epoch + 1, "eval");
                rec.reward_mean = Some(ev.mean_reward);
                let _ = mw.append(&rec);
            }
            writeln!(
                out,
                "  [val epoch {}/{}] val_reward={:.3} pass_rate={:.1}% ({}{})",
                epoch + 1,
                args.epochs,
                ev.mean_reward,
                ev.pass_rate * 100.0,
                if improved { "best" } else { "plateau" },
                if early_stop { ", early stop" } else { "" },
            )?;
            out.flush()?;
            if early_stop {
                break;
            }
        }
    }

    if let Some(ref snap) = best_snap {
        grpo.trainer_mut()?.restore_snapshot(snap)?;
    }

    if let Some(ref ckpt_dir) = args.checkpoint_dir {
        let _ = grpo
            .trainer()?
            .save_state(ckpt_dir, args.epochs, 0, args.seed)?;
    }
    let digest = blake3::hash(args.data.to_string_lossy().as_bytes())
        .to_hex()
        .to_string();
    let saved_metrics = metrics_writer
        .as_ref()
        .and_then(MetricsWriter::snapshot_bytes);
    grpo.trainer()?.export_peft(&args.out, &digest)?;
    if let (Some(mw), Some(bytes)) = (&metrics_writer, saved_metrics.as_deref()) {
        let _ = mw.restore_bytes(bytes);
    }
    let elapsed_s = t_start.elapsed().as_secs_f64();
    let _ = write_model_card(
        &args.out,
        &ModelCardSpec {
            mode: "grpo".to_owned(),
            base_model: args.model.clone(),
            quant: args.quant.clone(),
            rank: args.rank,
            alpha,
            epochs: args.epochs,
            steps: grpo.trainer()?.step(),
            lr: args.lr,
            train_examples: prompts.len(),
            val_examples: eval_prompts.len(),
            initial_loss: initial_loss.unwrap_or(last_loss),
            final_loss: last_loss,
            best_val_nll: None,
            elapsed_secs: elapsed_s,
            comparisons: Vec::new(),
        },
    );
    let mut guard_meta = serde_json::json!({
        "steps": grpo.trainer()?.step(),
        "elapsedSec": elapsed_s,
    });
    if let Some(rep) = grpo.shared_memory_report() {
        guard_meta["sharedBaseVramSavedMb"] = serde_json::json!(rep.shared_base_vram_saved_mb());
        guard_meta["kvInvalidations"] = serde_json::json!(rep.kv_invalidations);
        guard_meta["rolloutTrainCycles"] = serde_json::json!(rep.rollout_train_cycles);
    }
    run_guard.succeed(&guard_meta);
    writeln!(
        out,
        "\nExported generative GRPO PEFT adapter to `{}` in {elapsed_s:.2}s total.",
        args.out.display(),
    )?;
    Ok(())
}

// ===========================================================================
// Stage C: Lightweight Recipes (`router`, `cartridge`) & SQLite Run History
// ===========================================================================
