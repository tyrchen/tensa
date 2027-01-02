//! Zero-config `tensa train auto` CLI runner.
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

#[allow(clippy::disallowed_methods, clippy::too_many_lines)]
pub(super) fn run_train_auto(args: TrainAutoArgs) -> Result<()> {
    let data_path = resolve_dataset_input(&args.data.to_string_lossy())?;
    let kind = detect_dataset_kind(&data_path)?;
    let vram_budget = probe_local_vram_budget_bytes();
    let approx_rows = count_jsonl_examples(&data_path).unwrap_or(32).max(1);
    let mut plan = derive_auto_sft_config(approx_rows, vram_budget, 0);
    if let Some(ep) = args.epochs {
        plan.epochs = ep.max(1);
    }
    if let Some(r) = args.rank {
        plan.rank = r.clamp(1, 1024);
        #[allow(clippy::cast_precision_loss)]
        {
            plan.alpha = (plan.rank * 2) as f32;
        }
    }
    if let Some(msl) = args.max_seq_len {
        plan.max_seq_len = msl.max(16);
    }
    let chosen_model = args.model.clone().unwrap_or_else(|| match kind {
        DetectedDatasetKind::Asr => "nano".to_owned(),
        _ => plan.recommended_model.clone(),
    });
    /// Parse `--micro-batch auto | <N>` for `tensa train auto`.
    fn parse_auto_usize(raw: &str, flag: &str, allow_zero: bool) -> Result<Option<usize>> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            return Ok(None);
        }
        let val = trimmed.parse::<usize>().with_context(|| {
            format!("invalid `{flag} {raw}`: expected `auto` or non-negative integer")
        })?;
        if !allow_zero && val == 0 {
            bail!("invalid `{flag} 0`: must be `auto` or >= 1");
        }
        Ok(Some(val))
    }

    fn detect_local_supports_fp8() -> bool {
        let Ok(backend) = tensa::DefaultBackend::open() else {
            return false;
        };
        let caps = backend.caps();
        caps.kind == tensa_core::DeviceKind::Cuda
            && caps
                .compute_capability
                .is_some_and(|(maj, min)| maj > 8 || (maj == 8 && min >= 9))
    }

    fn estimate_model_params(chosen_model: &str) -> u64 {
        // Prefer exact parameter count directly from local `config.json` whenever resolvable.
        if let Ok(model_dir) = resolve_causal_lm_dir(chosen_model)
            && let Ok(exact) = count_model_params_from_config_json(&model_dir.join("config.json"))
        {
            return exact;
        }
        let lower = chosen_model.to_ascii_lowercase();
        if lower.contains("3b") || lower.contains("4b") {
            3_000_000_000_u64
        } else if lower.contains("7b") || lower.contains("8b") {
            7_000_000_000_u64
        } else if lower.contains("1.7b") || lower.contains("1.5b") {
            1_700_000_000_u64
        } else {
            600_000_000_u64
        }
    }

    let requested_precision = args
        .precision
        .as_deref()
        .map(|raw| TrainPrecision::parse_with_options(raw, 64, None, None))
        .transpose()?;
    let checkpointing: CheckpointingMode = args.checkpointing.parse()?;
    let micro_batch_override = parse_auto_usize(&args.micro_batch, "--micro-batch", false)?;
    let pack_tokens_override = parse_auto_usize(&args.pack_tokens, "--pack-tokens", true)?;
    let deployment = super::dispatch::parse_deployment_target(&args.deployment)?;
    let approx_params = estimate_model_params(&chosen_model);
    let supports_fp8 = detect_local_supports_fp8();
    let (smart_rec, compute_plan) = super::dispatch::plan_auto_compute(
        &SmartTrainRequest {
            dataset_kind: kind,
            num_examples: approx_rows,
            p95_seq_len: plan.max_seq_len,
            model_params: approx_params,
            local_vram_bytes: vram_budget as u64,
            deployment,
            has_online_teacher: args.teacher.is_some(),
            has_offline_teacher_cache: args.teacher_cache.is_some(),
            supports_fp8,
        },
        &args.compute,
    )?;

    {
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "tensa train auto | detected={kind:?} | method={:?} | compute={:?} | \
             model={chosen_model} | data={}",
            smart_rec.method,
            compute_plan.target,
            data_path.display()
        )?;
        writeln!(out, "  advisor: {}", smart_rec.rationale)?;
        writeln!(out, "  compute: {}", compute_plan.rationale)?;
        writeln!(out, "  plan   : {}", plan.rationale)?;
    }

    if args.dry_run {
        return Ok(());
    }

    if !matches!(compute_plan.target, ComputeTarget::Local) {
        let method_tag = match smart_rec.method {
            RecommendedMethod::FullBf16 => "full_ft",
            RecommendedMethod::FullQatQ4 | RecommendedMethod::FullQatQ8 => "full_qat",
            RecommendedMethod::Distill1MibOnline | RecommendedMethod::Distill1MibOffline => {
                "distill"
            }
            RecommendedMethod::Dpo => "dpo",
            RecommendedMethod::Grpo => "grpo",
            RecommendedMethod::Asr => "asr",
            RecommendedMethod::Reranker => "reranker",
            _ => "sft_lora",
        };
        return super::dispatch::dispatch_remote_training(
            &compute_plan,
            &chosen_model,
            &data_path,
            &args.out,
            method_tag,
            smart_rec.epochs,
            smart_rec.lr,
        );
    }

    if matches!(
        smart_rec.method,
        RecommendedMethod::Distill1MibOnline | RecommendedMethod::Distill1MibOffline
    ) {
        return super::dispatch::run_train_distill_cli(super::dispatch::TrainDistillArgs {
            model: chosen_model,
            teacher: args.teacher,
            teacher_quant: None,
            teacher_group_size: None,
            teacher_cache: args.teacher_cache,
            data: data_path,
            out: args.out,
            top_k: 32,
            temperature: 2.0,
            alpha: 0.5,
            ce_weight: None,
            log_z_target: 0.0,
            log_z_weight: 0.0,
            epochs: args.epochs.unwrap_or(smart_rec.epochs),
            batch: smart_rec.batch_size,
            lr: smart_rec.lr,
            max_seq_len: args.max_seq_len.unwrap_or(smart_rec.max_seq_len),
            qat_bits: smart_rec.qat_bits,
            qat_group_size: 64,
            export_quantized: smart_rec.qat_bits.is_some(),
            fp8: smart_rec.fp8,
            seed: args.seed,
        });
    }

    if matches!(
        smart_rec.method,
        RecommendedMethod::FullBf16 | RecommendedMethod::FullQatQ4 | RecommendedMethod::FullQatQ8
    ) {
        let qat_bits = smart_rec.qat_bits.and_then(|b| u8::try_from(b).ok());
        run_train_full(TrainFullArgs {
            model: chosen_model.clone(),
            data: data_path,
            eval_data: args.eval_data,
            out: args.out.clone(),
            checkpoint_dir: args.checkpoint_dir,
            resume: args.resume,
            save_every: args.save_every_steps as u64,
            optim_8bit: smart_rec.optim_8bit,
            freeze_embeddings: false,
            epochs: args.epochs.unwrap_or(smart_rec.epochs),
            batch: smart_rec.batch_size,
            micro_batch: micro_batch_override.unwrap_or(smart_rec.micro_batch),
            pack_tokens: pack_tokens_override.unwrap_or(0),
            checkpointing: checkpointing.to_string(),
            no_cuda_graph: args.no_cuda_graph,
            early_stop_patience: 2,
            eval_every_steps: args.eval_every_steps.unwrap_or(0),
            max_seq_len: args.max_seq_len.unwrap_or(smart_rec.max_seq_len),
            system: args.system,
            lr: smart_rec.lr,
            weight_decay: 0.01,
            grad_clip: 1.0,
            precision: if let Some(p) = requested_precision {
                p.as_str().to_owned()
            } else if smart_rec.fp8 {
                "fp8".to_owned()
            } else {
                "bf16".to_owned()
            },
            fp8_amax_history: 16,
            fp8_margin: 0,
            stochastic_rounding: false,
            max_examples: 0,
            qat_bits,
            qat_group_size: 64,
            qat_scheme: "mlx_affine".to_owned(),
            qat_exclude: "embed_tokens,lm_head".to_owned(),
            export_quantized: qat_bits.is_some(),
            sync_audit: false,
            seed: args.seed,
            plan: false,
            plan_json: false,
        })?;
        return maybe_push_to_hub(
            args.push_to_hub.as_deref(),
            &args.out,
            false,
            args.private,
            &format!("Upload tensa Full-FT/QAT model ({chosen_model})"),
        );
    }

    let push_repo = args.push_to_hub.clone();
    let push_private = args.private;
    let out_dir_for_push = args.out.clone();

    match kind {
        DetectedDatasetKind::Asr => {
            let teacher_model = args.teacher.as_ref().map(PathBuf::from);
            let kd_kl_coef = if teacher_model.is_some() { 0.5 } else { 0.0 };
            run_train_asr(TrainAsrArgs {
                model: chosen_model.clone(),
                arch: "auto".to_owned(),
                data: data_path,
                out: args.out,
                language: "en".to_owned(),
                mode: "verbatim".to_owned(),
                precision: "bf16".to_owned(),
                encoder_policy: "lora".to_owned(),
                projector_policy: "full".to_owned(),
                llm_policy: "lora".to_owned(),
                qat_bits: 4,
                encoder_qat_bits: None,
                embed_qat_bits: None,
                llm_qat_bits: None,
                qat_group_size: 64,
                qat_start_step: 0,
                encoder_lr_scale: 1.0,
                projector_lr_scale: 2.0,
                llm_lr_scale: 1.0,
                teacher_model,
                teacher_lora: None,
                kd_kl_coef,
                kd_topk: 64,
                kd_temp: 2.0,
                init_adapter: args.init_adapter,
                rank: args.rank.unwrap_or(16),
                alpha: None,
                kl_coef: 0.1,
                export_dtype: "f16".to_owned(),
                epochs: args.epochs.unwrap_or(30),
                batch_size: 1,
                grad_accum: 1,
                grad_checkpoint: true,
                no_grad_checkpoint: false,
                adamw_8bit: true,
                no_adamw_8bit: false,
                max_steps: None,
                warmup_steps: 0,
                log_every: 10,
                lr: 3e-3,
                weight_decay: 1e-2,
                grad_clip: 1.0,
                seed: args.seed,
                plan: false,
                plan_json: false,
                dry_run: false,
            })?;
            return maybe_push_to_hub(
                push_repo.as_deref(),
                &out_dir_for_push,
                false,
                push_private,
                &format!("Upload tensa ASR LoRA adapter ({chosen_model})"),
            );
        }
        DetectedDatasetKind::Reranker => {
            run_train_reranker(TrainRerankerArgs {
                model: chosen_model.clone(),
                data: data_path,
                eval_data: args.eval_data,
                out: args.out,
                num_layers: None,
                max_seq_len: plan.max_seq_len,
                epochs: args.epochs.unwrap_or(3),
                batch: plan.batch_size,
                lr: smart_rec.lr,
                weight_decay: 1e-2,
                grad_clip: 1.0,
                ce_weight: 1.0,
                teacher_kl_coef: 0.0,
                teacher_temperature: 1.0,
                teacher: None,
                teacher_quant: "q4".to_owned(),
                teacher_cache: None,
                teacher_base_blend: 0.0,
                base_score_weight: 0.0,
                head_lr_mult: 1.0,
                qat_start_frac: 0.0,
                warmup_frac: 0.05,
                qat_bits: smart_rec.qat_bits,
                qat_group_size: 64,
                seed: args.seed,
                plan: false,
                plan_json: false,
                dry_run: false,
            })?;
            return maybe_push_to_hub(
                push_repo.as_deref(),
                &out_dir_for_push,
                false,
                push_private,
                &format!("Upload tensa Reranker model ({chosen_model})"),
            );
        }
        DetectedDatasetKind::Dpo => {
            run_train_dpo(TrainDpoArgs {
                model: chosen_model.clone(),
                data: data_path,
                eval_data: args.eval_data,
                out: args.out,
                quant: "q4".to_owned(),
                group_size: 64,
                rank: plan.rank,
                alpha: Some(plan.alpha),
                lora_plus: plan.lora_plus,
                targets: args.targets,
                early_stop_patience: 2,
                optim_8bit: plan.optim_8bit,
                beta: 0.1,
                epochs: plan.epochs,
                batch: plan.batch_size,
                max_seq_len: plan.max_seq_len,
                lr: plan.lr,
                weight_decay: 1e-2,
                max_examples: None,
                seed: args.seed,
                checkpoint_dir: args.checkpoint_dir,
                resume: args.resume,
                init_adapter: args.init_adapter,
                system: args.system,
                plan: false,
                plan_json: false,
            })?;
            return maybe_push_to_hub(
                push_repo.as_deref(),
                &out_dir_for_push,
                false,
                push_private,
                &format!("Upload tensa DPO adapter ({chosen_model})"),
            );
        }
        DetectedDatasetKind::Grpo => {
            run_train_grpo(TrainGrpoArgs {
                model: chosen_model.clone(),
                data: data_path,
                eval_data: args.eval_data,
                out: args.out,
                quant: "q4".to_owned(),
                group_size: 4,
                group_size_quant: 64,
                rank: plan.rank,
                alpha: Some(plan.alpha),
                lora_plus: plan.lora_plus,
                targets: args.targets,
                early_stop_patience: 2,
                optim_8bit: plan.optim_8bit,
                algo: "rloo".to_owned(),
                policy_loss: "grpo".to_owned(),
                dapo: true,
                clip_eps_low: None,
                clip_eps_high: None,
                dynamic_sampling: true,
                overlong_buffer: 0,
                max_new_tokens: 64,
                max_prompt_len: 256,
                temperature: 0.9,
                top_k: 0,
                top_p: 0.95,
                kl_coef: 0.04,
                ppo_epochs: 1,
                epochs: plan.epochs,
                batch: plan.batch_size.min(2),
                lr: 1.5e-4,
                weight_decay: 1e-2,
                max_examples: None,
                reward: Some(args.reward.unwrap_or_else(|| "exact".to_owned())),
                reward_cmd: None,
                reward_timeout_ms: 5000,
                shared_bridge: true,
                kv_blocks: None,
                seed: args.seed,
                checkpoint_dir: args.checkpoint_dir,
                resume: args.resume,
                init_adapter: args.init_adapter,
                system: args.system,
                plan: false,
                plan_json: false,
            })?;
            return maybe_push_to_hub(
                push_repo.as_deref(),
                &out_dir_for_push,
                false,
                push_private,
                &format!("Upload tensa GRPO adapter ({chosen_model})"),
            );
        }
        DetectedDatasetKind::TextCorpus if is_markdown_docs_dir(&data_path) => {
            run_train_cartridge(TrainCartridgeArgs {
                model: chosen_model.clone(),
                data: data_path,
                out: args.out,
                slots: 16,
                quant: "q4".to_owned(),
                group_size: 64,
                epochs: plan.epochs.max(4),
                batch: plan.batch_size,
                max_seq_len: plan.max_seq_len,
                lr: 2e-2,
                seed: args.seed,
                plan: false,
                plan_json: false,
            })?;
            return maybe_push_to_hub(
                push_repo.as_deref(),
                &out_dir_for_push,
                false,
                push_private,
                &format!("Upload tensa Context Cartridge ({chosen_model})"),
            );
        }
        DetectedDatasetKind::Sft | DetectedDatasetKind::TextCorpus => {}
    }

    let model_dir = resolve_causal_lm_dir(&chosen_model)?;
    let cfg_peek = CausalLmConfig::from_file(&model_dir.join("config.json"))?;
    let mut refined = derive_auto_sft_config(approx_rows, vram_budget, cfg_peek.hidden_size);
    if let Some(ep) = args.epochs {
        refined.epochs = ep.max(1);
    }
    if let Some(r) = args.rank {
        refined.rank = r.clamp(1, 1024);
        #[allow(clippy::cast_precision_loss)]
        {
            refined.alpha = (refined.rank * 2) as f32;
        }
    }
    if let Some(msl) = args.max_seq_len {
        refined.max_seq_len = msl.max(16);
    } else if let Some((auto_msl, p95)) =
        estimate_auto_max_seq_len(&data_path, &model_dir, vram_budget)
    {
        refined.max_seq_len = auto_msl;
        let mut out = io::stdout().lock();
        let _ = writeln!(
            out,
            "  auto max_seq_len={auto_msl} (sampled dataset p95={p95} tok)"
        );
    }

    if let Some(p) = requested_precision {
        refined.quant = p.base_quant_mode();
    }
    let auto_fp8_cfg = requested_precision
        .map(|p| p.fp8_config())
        .unwrap_or_default();
    let quant_str = if auto_fp8_cfg.enabled {
        "fp8"
    } else {
        match refined.quant {
            LmQuantMode::Bf16 => "bf16",
            LmQuantMode::Q8 { .. } => "q8",
            LmQuantMode::Q4 { .. } => "q4",
            LmQuantMode::DynamicQ4 { .. } => "dynamic_q4",
        }
    };
    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "auto_sft",
                "local",
                &chosen_model,
                quant_str,
                refined.rank,
                &args.out,
                &serde_json::json!({ "rationale": refined.rationale }),
            )
        },
    );

    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize GPU backend for auto SFT")?,
    );
    let model = Arc::new(
        CausalLmModel::load_with_quant(Arc::clone(&backend), &model_dir, refined.quant)?
            .with_system_prompt(args.system.as_deref()),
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
        refined.max_seq_len,
    )?;
    {
        let meta = tok_ds.meta();
        let mut out = io::stdout().lock();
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
    }
    let eval_examples = match args.eval_data {
        Some(ref ev) => {
            let ev_path = resolve_dataset_input(&ev.to_string_lossy())?;
            Some(load_sft_jsonl_with_template(
                &ev_path,
                model.tokenizer(),
                model.chat_template(),
                eos,
                refined.max_seq_len,
            )?)
        }
        None => None,
    };
    let mut job_cfg = SftJobConfig::from_auto_plan(&refined, args.out.clone());
    job_cfg.seed = args.seed;
    job_cfg.init_adapter = args.init_adapter;
    job_cfg.checkpoint_dir = args.checkpoint_dir;
    job_cfg.resume = args.resume;
    job_cfg.targets = args.targets;
    job_cfg.neftune_alpha = args.neftune;
    job_cfg.checkpointing = checkpointing;
    job_cfg.cuda_graph = !args.no_cuda_graph;
    job_cfg.fp8 = auto_fp8_cfg;
    if let Some(ev_steps) = args.eval_every_steps {
        job_cfg.eval_every_steps = ev_steps;
    }
    job_cfg.save_every_steps = args.save_every_steps;
    if eval_examples.is_some() {
        job_cfg.val_ratio = 0.0;
    }

    // Physical pre-flight probe & auto-tuning when `--micro-batch auto` or `--pack-tokens auto`.
    if micro_batch_override.is_none() || pack_tokens_override.is_none() {
        let sample_n = tok_ds.len().min(job_cfg.batch_size.max(4)).min(8);
        let probe_examples: Vec<CausalExample> = (0..sample_n)
            .filter_map(|i| tok_ds.get_example(i))
            .collect();
        if !probe_examples.is_empty() {
            let parsed_targets = LmLoraTarget::parse_spec(&job_cfg.targets)?;
            let probe_lora_cfg = CausalLoraConfig {
                rank: job_cfg.rank,
                alpha: job_cfg.alpha,
                targets: parsed_targets,
                weight_decay: job_cfg.weight_decay,
                lora_plus_b_lr_ratio: job_cfg.lora_plus,
                optimizer_8bit: job_cfg.optim_8bit,
                seed: job_cfg.seed,
                checkpointing,
                ..CausalLoraConfig::default()
            };
            if let Ok(mut probe_trainer) =
                CausalLoraTrainer::new(Arc::clone(&model), probe_lora_cfg)
            {
                let probe_cfg = PreFlightProbeConfig {
                    initial_micro_batch: job_cfg.micro_batch.max(1).min(probe_examples.len()),
                    probe_steps: 2,
                    run_lr_finder: false,
                    total_dataset_tokens: tok_ds.meta().total_tokens,
                    ..PreFlightProbeConfig::default()
                };
                if let Ok(rep) =
                    run_preflight_probe(&mut probe_trainer, &probe_examples, &probe_cfg)
                {
                    if micro_batch_override.is_none() {
                        job_cfg.micro_batch = rep.recommended_micro_batch.min(job_cfg.batch_size);
                    }
                    if pack_tokens_override.is_none() {
                        job_cfg.pack_tokens =
                            (refined.max_seq_len * job_cfg.micro_batch).clamp(512, 4096);
                    }
                    let mut out = io::stdout().lock();
                    let _ = writeln!(
                        out,
                        "  preflight      : micro_batch={} pack_tokens={} checkpointing={} \
                         (resolved={}) | {:.0} tok/s (est epoch {:.1}s, oom_backoffs={})",
                        job_cfg.micro_batch,
                        job_cfg.pack_tokens,
                        checkpointing,
                        probe_trainer.resolved_checkpointing(),
                        rep.measured_tok_per_sec,
                        rep.estimated_epoch_secs,
                        rep.oom_backoffs,
                    );
                }
            }
        }
    }
    if let Some(mb) = micro_batch_override {
        job_cfg.micro_batch = mb.min(job_cfg.batch_size.max(1));
    }
    if let Some(pt) = pack_tokens_override {
        job_cfg.pack_tokens = pt;
    }

    let cancel = AtomicBool::new(false);

    let report = run_sft_job_dataset(
        model,
        &tok_ds,
        eval_examples.as_deref(),
        &job_cfg,
        &cancel,
        |ev| {
            let mut out = io::stdout().lock();
            match ev {
                TrainJobEvent::Started {
                    model_type,
                    train_examples,
                    val_examples,
                    total_steps,
                    epochs,
                    rank,
                } => {
                    let _ = writeln!(
                        out,
                        "Started SFT ({model_type}, r={rank}): {train_examples} train / \
                         {val_examples} val examples, {epochs} epochs ({total_steps} steps)"
                    );
                }
                TrainJobEvent::Step {
                    epoch,
                    epochs,
                    step,
                    total_steps,
                    lr,
                    train_nll,
                    grad_norm,
                    tok_per_sec,
                    fp8,
                    ..
                } => {
                    let fp8_str = fp8.map_or_else(String::new, |t| {
                        format!(
                            " fp8({:?} hw={} emul={} ovf={} amax={})",
                            t.active_path,
                            t.fp8_gemms,
                            t.fp8_emulated_gemms,
                            t.fp8_overflow_count,
                            t.fp8_amax_max
                                .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.3}"))
                        )
                    });
                    let _ = writeln!(
                        out,
                        "  [epoch {epoch}/{epochs} step {step}/{total_steps}] lr={lr:.2e} \
                         nll={train_nll:.4} gnorm={grad_norm:.3} {tok_per_sec:.0} tok/s{fp8_str}"
                    );
                    if fp8.is_some() || std::env::var_os("COLT_JOB_ID").is_some() {
                        #[allow(clippy::cast_possible_truncation)]
                        let _ = writeln!(
                            out,
                            "{}",
                            format_colt_metric_line_with_fp8(
                                "train",
                                step as usize,
                                total_steps,
                                Some(train_nll as f32),
                                Some(lr),
                                None,
                                fp8,
                            )
                        );
                    }
                }
                TrainJobEvent::Eval {
                    epoch,
                    epochs,
                    step,
                    val_nll,
                    best_val_nll,
                    improved,
                    early_stopped,
                } => {
                    let tag = if improved { "best" } else { "plateau" };
                    let _ = writeln!(
                        out,
                        "  [val epoch {epoch}/{epochs} step {step}] val_nll={val_nll:.4} \
                         (best={best_val_nll:.4}, {tag}{})",
                        if early_stopped { ", early stop" } else { "" }
                    );
                }
                TrainJobEvent::Comparison { .. }
                | TrainJobEvent::Paused
                | TrainJobEvent::Resumed
                | TrainJobEvent::Completed { .. } => {}
            }
        },
    )?;

    run_guard.succeed(&serde_json::json!({
        "train_examples": report.train_examples,
        "val_examples": report.val_examples,
        "initial_train_nll": report.initial_train_nll,
        "final_train_nll": report.final_train_nll,
        "best_val_nll": report.best_val_nll,
        "early_stopped": report.early_stopped,
        "elapsed_secs": report.elapsed_secs,
    }));

    let mut out = io::stdout().lock();
    writeln!(
        out,
        "\nDone in {:.1}s | train_nll: {:.4} -> {:.4} | best_val_nll: {} | saved to {}",
        report.elapsed_secs,
        report.initial_train_nll,
        report.final_train_nll,
        report
            .best_val_nll
            .map_or_else(|| "n/a".to_owned(), |v| format!("{v:.4}")),
        args.out.display(),
    )?;
    if let (Some(init_v), Some(best_v)) = (report.initial_val_nll, report.best_val_nll)
        && init_v > 0.0
    {
        let drop_pct = ((init_v - best_v) / init_v) * 100.0;
        let summary = if drop_pct >= 15.0 {
            if report.early_stopped {
                format!(
                    "Verdict: Held-out error dropped {drop_pct:.0}% ({init_v:.2} -> {best_v:.2}); \
                     stopped early & restored best weights to prevent overfitting."
                )
            } else {
                format!(
                    "Verdict: Held-out error dropped {drop_pct:.0}% ({init_v:.2} -> {best_v:.2}) \
                     with clean generalization — ready to test!"
                )
            }
        } else if drop_pct > 0.0 {
            format!(
                "Verdict: Modest held-out improvement ({drop_pct:.0}%); consider adding 20+ more \
                 examples or increasing --epochs."
            )
        } else {
            "Verdict: Held-out error did not drop — inspect dataset consistency or add more \
             examples."
                .to_owned()
        };
        writeln!(out, "{summary}")?;
    }
    if !report.comparisons.is_empty() {
        writeln!(out, "\nBefore vs After (held-out validation samples):")?;
        for (idx, c) in report.comparisons.iter().enumerate() {
            writeln!(out, "  --- Sample {} ---", idx + 1)?;
            writeln!(out, "  Prompt   : {}", truncate_preview(&c.prompt, 140))?;
            writeln!(out, "  Expected : {}", truncate_preview(&c.expected, 140))?;
            writeln!(
                out,
                "  Base     : {}",
                truncate_preview(&c.base_output, 140)
            )?;
            writeln!(
                out,
                "  Tuned    : {}",
                truncate_preview(&c.tuned_output, 140)
            )?;
        }
    }
    writeln!(
        out,
        "\nTry it immediately:\n  tensa chat --adapter {}\n  tensa serve --lm-model \
         {chosen_model} --lm-adapter tuned={}",
        args.out.display(),
        args.out.display(),
    )?;
    drop(out);

    maybe_push_to_hub(
        push_repo.as_deref(),
        &out_dir_for_push,
        false,
        push_private,
        &format!("Upload tensa SFT PEFT adapter ({chosen_model})"),
    )?;
    Ok(())
}
