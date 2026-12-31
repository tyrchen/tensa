//! Training recipe v1/v2 (`init`, `run`, `sweep`, `runs`) CLI runners.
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

#[allow(clippy::disallowed_methods)]
pub(super) fn run_train_init(args: TrainInitArgs) -> Result<()> {
    if args.out.exists() && !args.force {
        bail!(
            "`{}` already exists (pass --force to overwrite)",
            args.out.display()
        );
    }
    if let Some(parent) = args.out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.out, TrainRecipeConfig::sample_yaml())?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "Wrote starter training recipe -> {}\nEdit as needed and run:\n  tensa train run --config \
         {}",
        args.out.display(),
        args.out.display(),
    )?;
    Ok(())
}

pub(super) fn run_train_from_config(args: TrainRunConfigArgs) -> Result<()> {
    let recipe = TrainRecipeV2::load_from_path(&args.config)?;
    let push_repo = recipe.train.push_to_hub.clone();
    let push_private = recipe.train.private;
    let out_dir = recipe.train.out.clone();
    let chosen_model = recipe.model.path.clone();
    let optim_8bit = recipe.optimizer.kind.eq_ignore_ascii_case("adamw_8bit");
    let sync_audit = recipe.profile.sync_audit.eq_ignore_ascii_case("error");

    if args.plan_json {
        let mut out = io::stdout().lock();
        writeln!(out, "{}", serde_json::to_string_pretty(&recipe)?)?;
        return Ok(());
    }

    if args.dry_run
        && matches!(
            recipe.method,
            TrainMethodV2::FullFt
                | TrainMethodV2::FullQat
                | TrainMethodV2::Distill
                | TrainMethodV2::Simpo
                | TrainMethodV2::Orpo
                | TrainMethodV2::Kto
                | TrainMethodV2::Ppo
                | TrainMethodV2::Vlm
                | TrainMethodV2::Diffusion
                | TrainMethodV2::AudioCfm
        )
    {
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "Dry-run TrainRecipeV2 (schemaVersion={}): method={:?}, model={}, dtype={}, \
             optimizer={} (lr={}), epochs={}, batch={}, out={}",
            recipe.schema_version,
            recipe.method,
            recipe.model.path,
            recipe.precision.dtype,
            recipe.optimizer.kind,
            recipe.optimizer.lr,
            recipe.train.epochs,
            recipe.train.batch,
            recipe.train.out.display(),
        )?;
        return Ok(());
    }

    let no_cuda_graph = matches!(
        recipe.graph.cuda_graph.trim().to_ascii_lowercase().as_str(),
        "off" | "false" | "0" | "disabled"
    );

    match recipe.method {
        TrainMethodV2::Auto => run_train_auto(TrainAutoArgs {
            data: PathBuf::from(recipe.data.train_path),
            out: recipe.train.out,
            model: (!chosen_model.eq_ignore_ascii_case("auto") && !chosen_model.is_empty())
                .then_some(chosen_model),
            eval_data: recipe.data.eval_path.map(PathBuf::from),
            init_adapter: recipe.model.init_adapter,
            system: recipe.data.system,
            checkpoint_dir: recipe.train.checkpoint_dir,
            resume: recipe.train.resume,
            reward: recipe.train.rl_reward,
            epochs: Some(recipe.train.epochs),
            rank: Some(recipe.model.rank),
            max_seq_len: Some(recipe.data.max_seq_len),
            micro_batch: if recipe.train.micro_batch > 0 {
                recipe.train.micro_batch.to_string()
            } else {
                "auto".to_owned()
            },
            pack_tokens: if recipe.data.pack_tokens > 0 {
                recipe.data.pack_tokens.to_string()
            } else {
                "auto".to_owned()
            },
            checkpointing: "auto".to_owned(),
            no_cuda_graph,
            targets: recipe.model.targets,
            neftune: recipe.train.neftune_alpha,
            eval_every_steps: (recipe.train.eval_every_steps > 0)
                .then_some(recipe.train.eval_every_steps),
            save_every_steps: recipe.train.save_every_steps,
            push_to_hub: recipe.train.push_to_hub,
            private: recipe.train.private,
            deployment: if recipe.precision.qat.is_some() {
                "edge_q4".to_owned()
            } else {
                "cloud_bf16".to_owned()
            },
            teacher: recipe
                .teacher
                .as_ref()
                .filter(|t| !t.offline_cache)
                .map(|t| t.source.clone()),
            teacher_cache: recipe
                .teacher
                .as_ref()
                .filter(|t| t.offline_cache)
                .map(|t| PathBuf::from(&t.source)),
            compute: "auto".to_owned(),
            dry_run: args.dry_run,
            seed: recipe.train.seed,
        }),
        TrainMethodV2::SftLora => {
            run_train_sft(TrainSftArgs {
                model: chosen_model.clone(),
                data: PathBuf::from(recipe.data.train_path),
                eval_data: recipe.data.eval_path.map(PathBuf::from),
                out: recipe.train.out,
                checkpoint_dir: recipe.train.checkpoint_dir,
                save_every: recipe.train.save_every_steps as u64,
                resume: recipe.train.resume,
                init_adapter: recipe.model.init_adapter,
                quant: recipe.model.quant,
                group_size: recipe.model.group_size,
                rank: recipe.model.rank,
                alpha: recipe.model.alpha,
                lora_plus: recipe.model.lora_plus,
                targets: recipe.model.targets,
                neftune: recipe.train.neftune_alpha,
                optim_8bit,
                epochs: recipe.train.epochs,
                batch: recipe.train.batch,
                micro_batch: recipe.train.micro_batch,
                pack_tokens: recipe.data.pack_tokens,
                checkpointing: "auto".to_owned(),
                no_cuda_graph,
                max_seq_len: recipe.data.max_seq_len,
                raw_prompt: false,
                system: recipe.data.system,
                lr: recipe.optimizer.lr,
                weight_decay: recipe.optimizer.weight_decay,
                max_examples: recipe.data.max_examples,
                early_stop_patience: recipe.train.early_stop_patience,
                eval_every_steps: recipe.train.eval_every_steps,
                reward_cmd: None,
                reward_timeout_ms: 5000,
                seed: recipe.train.seed,
                plan: args.dry_run,
                plan_json: false,
            })?;
            if !args.dry_run {
                maybe_push_to_hub(
                    push_repo.as_deref(),
                    &out_dir,
                    false,
                    push_private,
                    &format!("Upload tensa SFT adapter ({chosen_model})"),
                )?;
            }
            Ok(())
        }
        TrainMethodV2::FullFt | TrainMethodV2::FullQat => {
            let effective_model = if let Some(ref dus_spec) = recipe.model.dus {
                let base_dir = resolve_causal_lm_dir(&chosen_model)?;
                let expanded_dir = out_dir.join("_dus_init");
                let _ = apply_dus_to_safetensors(&base_dir, &expanded_dir, dus_spec)?;
                expanded_dir.to_string_lossy().into_owned()
            } else {
                chosen_model.clone()
            };
            run_train_full_with_overrides(
                TrainFullArgs {
                    model: effective_model,
                    data: PathBuf::from(recipe.data.train_path),
                    eval_data: recipe.data.eval_path.map(PathBuf::from),
                    out: recipe.train.out,
                    checkpoint_dir: recipe.train.checkpoint_dir,
                    resume: recipe.train.resume,
                    save_every: recipe.train.save_every_steps as u64,
                    optim_8bit,
                    freeze_embeddings: false,
                    epochs: recipe.train.epochs,
                    batch: recipe.train.batch,
                    micro_batch: recipe.train.micro_batch,
                    pack_tokens: recipe.data.pack_tokens,
                    checkpointing: "auto".to_owned(),
                    no_cuda_graph,
                    early_stop_patience: recipe.train.early_stop_patience,
                    eval_every_steps: recipe.train.eval_every_steps,
                    max_seq_len: recipe.data.max_seq_len,
                    system: recipe.data.system,
                    lr: recipe.optimizer.lr,
                    weight_decay: recipe.optimizer.weight_decay,
                    grad_clip: recipe.optimizer.grad_clip_norm,
                    precision: match recipe.precision.dtype.trim().to_ascii_lowercase().as_str() {
                        "fp8_e4m3" | "mxfp8" | "fp8" => "mxfp8".to_owned(),
                        "nvfp4" | "fp4" => "nvfp4".to_owned(),
                        _ => "bf16".to_owned(),
                    },
                    stochastic_rounding: false,
                    max_examples: recipe.data.max_examples.unwrap_or(0),
                    qat_bits: None,
                    qat_group_size: 64,
                    qat_scheme: "mlx_affine".to_owned(),
                    qat_exclude: String::new(),
                    export_quantized: recipe.train.export_quantized,
                    sync_audit,
                    seed: recipe.train.seed,
                    plan: args.dry_run,
                    plan_json: false,
                },
                recipe.precision.qat,
                recipe.optimizer.param_groups,
                recipe.losses.iter().find_map(|l| match l {
                    LossTermSpecV2::LogZAnchor { target, weight } if *weight > 0.0 => {
                        Some((*target, *weight))
                    }
                    _ => None,
                }),
            )?;
            if !args.dry_run {
                maybe_push_to_hub(
                    push_repo.as_deref(),
                    &out_dir,
                    false,
                    push_private,
                    &format!("Upload tensa Full-FT checkpoint ({chosen_model})"),
                )?;
            }
            Ok(())
        }
        TrainMethodV2::Dpo => {
            let beta = recipe
                .losses
                .iter()
                .find_map(|l| match l {
                    LossTermSpecV2::WeightedDpo { beta, .. } => Some(*beta),
                    _ => None,
                })
                .unwrap_or(0.1);
            run_train_dpo(TrainDpoArgs {
                model: chosen_model.clone(),
                data: PathBuf::from(recipe.data.train_path),
                eval_data: recipe.data.eval_path.map(PathBuf::from),
                out: recipe.train.out,
                checkpoint_dir: recipe.train.checkpoint_dir,
                resume: recipe.train.resume,
                init_adapter: recipe.model.init_adapter,
                system: recipe.data.system,
                beta,
                quant: recipe.model.quant,
                group_size: recipe.model.group_size,
                rank: recipe.model.rank,
                alpha: recipe.model.alpha,
                lora_plus: recipe.model.lora_plus,
                targets: recipe.model.targets,
                early_stop_patience: recipe.train.early_stop_patience,
                optim_8bit,
                epochs: recipe.train.epochs,
                batch: recipe.train.batch,
                max_seq_len: recipe.data.max_seq_len,
                lr: recipe.optimizer.lr,
                weight_decay: recipe.optimizer.weight_decay,
                max_examples: recipe.data.max_examples,
                seed: recipe.train.seed,
                plan: args.dry_run,
                plan_json: false,
            })?;
            if !args.dry_run {
                maybe_push_to_hub(
                    push_repo.as_deref(),
                    &out_dir,
                    false,
                    push_private,
                    &format!("Upload tensa DPO adapter ({chosen_model})"),
                )?;
            }
            Ok(())
        }
        TrainMethodV2::Grpo => {
            run_train_grpo(TrainGrpoArgs {
                model: chosen_model.clone(),
                data: PathBuf::from(recipe.data.train_path),
                eval_data: recipe.data.eval_path.map(PathBuf::from),
                out: recipe.train.out,
                checkpoint_dir: recipe.train.checkpoint_dir,
                resume: recipe.train.resume,
                init_adapter: recipe.model.init_adapter,
                system: recipe.data.system,
                algo: recipe.train.rl_algo,
                policy_loss: "grpo".to_owned(),
                dapo: false,
                clip_eps_low: None,
                clip_eps_high: None,
                dynamic_sampling: false,
                overlong_buffer: 0,
                group_size: recipe.train.rl_group_size,
                max_new_tokens: recipe.train.rl_max_new_tokens,
                temperature: 0.9,
                top_k: 0,
                top_p: 0.95,
                kl_coef: recipe.train.rl_kl_coef,
                ppo_epochs: 1,
                quant: recipe.model.quant,
                group_size_quant: recipe.model.group_size,
                rank: recipe.model.rank,
                alpha: recipe.model.alpha,
                lora_plus: recipe.model.lora_plus,
                targets: recipe.model.targets,
                early_stop_patience: recipe.train.early_stop_patience,
                optim_8bit,
                epochs: recipe.train.epochs,
                batch: recipe.train.batch,
                max_prompt_len: recipe.data.max_seq_len,
                lr: recipe.optimizer.lr,
                weight_decay: recipe.optimizer.weight_decay,
                max_examples: recipe.data.max_examples,
                reward: recipe.train.rl_reward,
                reward_cmd: None,
                reward_timeout_ms: 5000,
                shared_bridge: true,
                kv_blocks: None,
                seed: recipe.train.seed,
                plan: args.dry_run,
                plan_json: false,
            })?;
            if !args.dry_run {
                maybe_push_to_hub(
                    push_repo.as_deref(),
                    &out_dir,
                    false,
                    push_private,
                    &format!("Upload tensa GRPO adapter ({chosen_model})"),
                )?;
            }
            Ok(())
        }
        TrainMethodV2::Cartridge => {
            run_train_cartridge(TrainCartridgeArgs {
                model: chosen_model.clone(),
                data: PathBuf::from(recipe.data.train_path),
                out: recipe.train.out,
                slots: recipe.train.cartridge_slots,
                quant: recipe.model.quant,
                group_size: recipe.model.group_size,
                epochs: recipe.train.epochs,
                batch: recipe.train.batch,
                max_seq_len: recipe.data.max_seq_len,
                lr: recipe.optimizer.lr,
                seed: recipe.train.seed,
                plan: args.dry_run,
                plan_json: false,
            })?;
            if !args.dry_run {
                maybe_push_to_hub(
                    push_repo.as_deref(),
                    &out_dir,
                    false,
                    push_private,
                    &format!("Upload tensa Context Cartridge ({chosen_model})"),
                )?;
            }
            Ok(())
        }
        TrainMethodV2::Distill => run_train_distill_v2(&recipe, args.dry_run),
        TrainMethodV2::Asr => {
            let mm_cfg = MultimodalWrapperConfig::from_submodules_map(
                &recipe.model.submodules,
                recipe.model.rank,
                recipe.model.alpha,
            );
            let policy_str = |p: SubmodulePolicy| match p {
                SubmodulePolicy::Freeze => "freeze",
                SubmodulePolicy::Lora => "lora",
                SubmodulePolicy::Dora => "dora",
                SubmodulePolicy::Qat => "qat",
                SubmodulePolicy::Full => "full",
            };
            let kl_coef = recipe
                .losses
                .iter()
                .find_map(|l| match l {
                    LossTermSpecV2::AnchorSelfKl { weight, .. } => Some(*weight),
                    _ => None,
                })
                .unwrap_or(0.1);
            run_train_asr(TrainAsrArgs {
                model: chosen_model.clone(),
                arch: recipe.model.family,
                data: PathBuf::from(recipe.data.train_path),
                out: recipe.train.out,
                language: "auto".to_owned(),
                mode: "verbatim".to_owned(),
                precision: recipe.model.quant,
                encoder_policy: policy_str(mm_cfg.encoder_policy).to_owned(),
                projector_policy: policy_str(mm_cfg.projector_policy).to_owned(),
                llm_policy: policy_str(mm_cfg.llm_policy).to_owned(),
                init_adapter: recipe.model.init_adapter,
                rank: recipe.model.rank,
                alpha: recipe.model.alpha,
                kl_coef,
                epochs: recipe.train.epochs,
                lr: recipe.optimizer.lr,
                weight_decay: recipe.optimizer.weight_decay,
                seed: recipe.train.seed,
                plan: args.dry_run,
                plan_json: false,
                dry_run: args.dry_run,
            })?;
            if !args.dry_run {
                maybe_push_to_hub(
                    push_repo.as_deref(),
                    &out_dir,
                    false,
                    push_private,
                    &format!("Upload tensa ASR adapter ({chosen_model})"),
                )?;
            }
            Ok(())
        }
        TrainMethodV2::Reranker => {
            let (teacher_kl_coef, teacher_temperature, base_score_weight) = recipe
                .losses
                .iter()
                .find_map(|l| match l {
                    LossTermSpecV2::ListwiseRerank {
                        teacher_kl_weight,
                        temperature,
                        base_score_weight,
                        ..
                    } => Some((*teacher_kl_weight, *temperature, *base_score_weight)),
                    _ => None,
                })
                .unwrap_or((0.0, 1.0, 0.0));
            let (qat_bits, qat_group_size) = recipe
                .precision
                .qat
                .as_ref()
                .and_then(|q| q.default_scheme.as_ref())
                .map_or((None, 64), |s| (Some(s.bits), s.group_size));
            run_train_reranker(TrainRerankerArgs {
                model: chosen_model.clone(),
                data: PathBuf::from(recipe.data.train_path),
                eval_data: recipe.data.eval_path.map(PathBuf::from),
                out: recipe.train.out,
                num_layers: recipe.model.num_layers,
                max_seq_len: recipe.data.max_seq_len,
                epochs: recipe.train.epochs,
                batch: recipe.train.batch,
                lr: recipe.optimizer.lr,
                weight_decay: recipe.optimizer.weight_decay,
                grad_clip: recipe.optimizer.grad_clip_norm,
                ce_weight: 1.0,
                teacher_kl_coef,
                teacher_temperature,
                teacher: None,
                teacher_quant: "q4".to_owned(),
                teacher_cache: None,
                teacher_base_blend: 0.0,
                base_score_weight,
                head_lr_mult: 1.0,
                qat_start_frac: 0.0,
                warmup_frac: 0.05,
                qat_bits,
                qat_group_size,
                seed: recipe.train.seed,
                plan: args.dry_run,
                plan_json: false,
                dry_run: args.dry_run,
            })?;
            if !args.dry_run {
                maybe_push_to_hub(
                    push_repo.as_deref(),
                    &out_dir,
                    false,
                    push_private,
                    &format!("Upload tensa Reranker model ({chosen_model})"),
                )?;
            }
            Ok(())
        }
        TrainMethodV2::Vlm => {
            let mm_cfg = MultimodalWrapperConfig::from_submodules_map(
                &recipe.model.submodules,
                recipe.model.rank,
                recipe.model.alpha,
            );
            if !matches!(mm_cfg.encoder_policy, SubmodulePolicy::Freeze) {
                bail!(
                    "TrainMethodV2::Vlm with trainable vision encoder policy `{:?}` requires the \
                     Phase 5/7 VisionTower + multimodal dataset pipeline (use `--dry-run` or set \
                     `encoder: freeze` for text-backbone VLM fine-tuning)",
                    mm_cfg.encoder_policy
                );
            }
            run_train_full_with_overrides(
                TrainFullArgs {
                    model: chosen_model,
                    data: PathBuf::from(recipe.data.train_path),
                    eval_data: recipe.data.eval_path.map(PathBuf::from),
                    out: recipe.train.out,
                    checkpoint_dir: recipe.train.checkpoint_dir,
                    save_every: recipe.train.save_every_steps as u64,
                    resume: recipe.train.resume,
                    optim_8bit,
                    freeze_embeddings: matches!(mm_cfg.llm_policy, SubmodulePolicy::Freeze),
                    epochs: recipe.train.epochs,
                    batch: recipe.train.batch,
                    micro_batch: recipe.train.micro_batch,
                    pack_tokens: recipe.data.pack_tokens,
                    checkpointing: "auto".to_owned(),
                    no_cuda_graph,
                    early_stop_patience: recipe.train.early_stop_patience,
                    eval_every_steps: recipe.train.eval_every_steps,
                    max_seq_len: recipe.data.max_seq_len,
                    system: recipe.data.system,
                    lr: recipe.optimizer.lr,
                    weight_decay: recipe.optimizer.weight_decay,
                    grad_clip: recipe.optimizer.grad_clip_norm,
                    precision: match recipe.precision.dtype.trim().to_ascii_lowercase().as_str() {
                        "fp8_e4m3" | "mxfp8" | "fp8" => "mxfp8".to_owned(),
                        "nvfp4" | "fp4" => "nvfp4".to_owned(),
                        _ => "bf16".to_owned(),
                    },
                    stochastic_rounding: false,
                    max_examples: recipe.data.max_examples.unwrap_or(0),
                    qat_bits: None,
                    qat_group_size: 64,
                    qat_scheme: "mlx_affine".to_owned(),
                    qat_exclude: String::new(),
                    export_quantized: recipe.train.export_quantized,
                    sync_audit,
                    seed: recipe.train.seed,
                    plan: args.dry_run,
                    plan_json: false,
                },
                recipe.precision.qat,
                recipe.optimizer.param_groups,
                recipe.losses.iter().find_map(|l| match l {
                    LossTermSpecV2::LogZAnchor { target, weight } if *weight > 0.0 => {
                        Some((*target, *weight))
                    }
                    _ => None,
                }),
            )
        }
        other => bail!(
            "recipe method `{other:?}` validated under TrainRecipeV2; CLI execution for \
             `{other:?}` is wired in Phase 5+ (use `--dry-run` or `--plan-json` to inspect the \
             resolved recipe)"
        ),
    }
}

#[allow(clippy::disallowed_methods, clippy::too_many_lines)]
pub(super) fn run_train_sweep(args: TrainSweepArgs) -> Result<()> {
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

pub(super) fn run_train_runs(args: TrainRunsArgs) -> Result<()> {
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

#[cfg(test)]
#[allow(clippy::disallowed_methods)]
mod v2_cli_tests {
    use clap::Parser;

    use super::*;

    #[derive(Debug, Parser)]
    struct TestCli {
        #[command(flatten)]
        train: TrainArgs,
    }

    #[test]
    fn test_should_parse_phase2_cli_subcommands_full_dus_merge_and_run_v2() {
        let cli_full = TestCli::try_parse_from([
            "tensa",
            "full",
            "--model",
            "qwen3-0.6b",
            "--data",
            "train.jsonl",
            "--out",
            "out_full",
            "--qat-bits",
            "4",
            "--qat-group-size",
            "64",
            "--export-quantized",
            "--sync-audit",
        ])
        .expect("parse full");
        match cli_full.train.mode {
            TrainMode::Full(a) => {
                assert_eq!(a.qat_bits, Some(4));
                assert_eq!(a.qat_group_size, 64);
                assert!(a.export_quantized);
                assert!(a.sync_audit);
            }
            other => panic!("expected Full, got {other:?}"),
        }

        let cli_dus = TestCli::try_parse_from([
            "tensa",
            "dus",
            "--model",
            "qwen3-0.6b",
            "--target-layers",
            "32",
            "--out",
            "out_dus",
            "--verify-step0-identity",
        ])
        .expect("parse dus");
        match cli_dus.train.mode {
            TrainMode::Dus(a) => {
                assert_eq!(a.target_layers, 32);
                assert!(a.verify_step0_identity);
            }
            other => panic!("expected Dus, got {other:?}"),
        }

        let cli_merge = TestCli::try_parse_from([
            "tensa",
            "merge",
            "--method",
            "ties",
            "--model",
            "base_dir",
            "--inputs",
            "ckpt_a,ckpt_b",
            "--weights",
            "0.5,0.5",
            "--density",
            "0.2",
            "--out",
            "merged_out",
        ])
        .expect("parse merge ties");
        match cli_merge.train.mode {
            TrainMode::Merge(a) => {
                assert_eq!(a.method, "ties");
                assert_eq!(a.inputs.len(), 2);
                assert_eq!(a.weights, vec![0.5, 0.5]);
            }
            other => panic!("expected Merge, got {other:?}"),
        }

        // Silent V1 -> V2 dry-run & plan-json via `run_train_from_config`
        let tmp = tempfile::tempdir().expect("tmp");
        let v2_path = tmp.path().join("v2.yaml");
        std::fs::write(
            &v2_path,
            "schemaVersion: 2\nmethod: full_qat\nmodel:\n  path: qwen3-0.6b\nprecision:\n  dtype: \
             bf16\n  qat:\n    defaultScheme:\n      bits: 4\n      groupSize: 64\n      scheme: \
             mlxAffine\ndata:\n  trainPath: train.jsonl\ntrain:\n  out: ./out\n  epochs: 1\n  \
             batch: 2\n",
        )
        .expect("write v2");
        run_train_from_config(TrainRunConfigArgs {
            config: v2_path.clone(),
            dry_run: true,
            plan_json: false,
        })
        .expect("v2 dry_run");
        run_train_from_config(TrainRunConfigArgs {
            config: v2_path,
            dry_run: false,
            plan_json: true,
        })
        .expect("v2 plan_json");
    }

    #[test]
    fn test_should_parse_asr_and_reranker_cli_and_studio_v2_recipes_dry_run() {
        let cli_asr = TestCli::try_parse_from([
            "tensa",
            "asr",
            "--model",
            "Qwen/Qwen3-ASR-0.6B",
            "--arch",
            "aut-asr",
            "--data",
            "asr.jsonl",
            "--out",
            "out_asr",
            "--encoder-policy",
            "lora",
            "--projector-policy",
            "full",
            "--llm-policy",
            "dora",
            "--kl-coef",
            "0.15",
            "--dry-run",
        ])
        .expect("parse asr");
        match cli_asr.train.mode {
            TrainMode::Asr(a) => {
                assert_eq!(a.arch, "aut-asr");
                assert_eq!(a.encoder_policy, "lora");
                assert_eq!(a.projector_policy, "full");
                assert_eq!(a.llm_policy, "dora");
                assert!((a.kl_coef - 0.15).abs() < 1e-6);
                assert!(a.dry_run);
            }
            other => panic!("expected Asr, got {other:?}"),
        }

        let cli_rr = TestCli::try_parse_from([
            "tensa",
            "reranker",
            "--model",
            "qwen3-0.6b",
            "--data",
            "rerank.jsonl",
            "--out",
            "out_rr",
            "--num-layers",
            "6",
            "--teacher-kl-coef",
            "0.25",
            "--base-score-weight",
            "0.1",
            "--qat-bits",
            "4",
            "--dry-run",
        ])
        .expect("parse reranker");
        match cli_rr.train.mode {
            TrainMode::Reranker(a) => {
                assert_eq!(a.num_layers, Some(6));
                assert_eq!(a.qat_bits, Some(4));
                assert!((a.teacher_kl_coef - 0.25).abs() < 1e-6);
                assert!((a.base_score_weight - 0.1).abs() < 1e-6);
                assert!(a.dry_run);
            }
            other => panic!("expected Reranker, got {other:?}"),
        }

        // Exact JSON shape emitted by Studio `buildTrainRecipeV2` for `asr` and `reranker`.
        let tmp = tempfile::tempdir().expect("tmp");
        let asr_data = tmp.path().join("asr.jsonl");
        std::fs::write(&asr_data, "{\"audio\":\"a.wav\",\"text\":\"hi\"}\n").expect("write");
        let asr_recipe = tmp.path().join("studio_asr.json");
        std::fs::write(
            &asr_recipe,
            serde_json::json!({
                "schemaVersion": 2,
                "method": "asr",
                "model": {
                    "path": "Qwen/Qwen3-ASR-0.6B",
                    "family": "aut-asr",
                    "rank": 16,
                    "submodules": {
                        "audio_tower": "lora",
                        "projector": "full",
                        "llm": "dora"
                    }
                },
                "precision": { "dtype": "bf16" },
                "losses": [
                    { "kind": "anchorSelfKl", "weight": 0.1, "temperature": 1.0 }
                ],
                "data": {
                    "trainPath": asr_data.display().to_string(),
                    "format": "audio"
                },
                "train": {
                    "out": tmp.path().join("out_asr").display().to_string(),
                    "epochs": 2,
                    "exportQuantized": false
                }
            })
            .to_string(),
        )
        .expect("write asr recipe");
        run_train_from_config(TrainRunConfigArgs {
            config: asr_recipe,
            dry_run: true,
            plan_json: false,
        })
        .expect("studio asr recipe dry_run");

        let rr_data = tmp.path().join("rerank.jsonl");
        std::fs::write(
            &rr_data,
            "{\"context\":\"c\",\"query\":\"q\",\"candidates\":[\"a\",\"b\"],\"gold_idx\":0}\n",
        )
        .expect("write");
        let rr_recipe = tmp.path().join("studio_reranker.json");
        std::fs::write(
            &rr_recipe,
            serde_json::json!({
                "schemaVersion": 2,
                "method": "reranker",
                "model": {
                    "path": "qwen3-0.6b",
                    "numLayers": 6
                },
                "precision": {
                    "dtype": "bf16",
                    "qat": {
                        "defaultScheme": { "scheme": "mlxAffine", "bits": 4, "groupSize": 64 },
                        "rules": [],
                        "warmupSteps": 0,
                        "clipGradOutsideRange": false
                    }
                },
                "losses": [
                    {
                        "kind": "listwiseRerank",
                        "weight": 1.0,
                        "teacherKlWeight": 0.2,
                        "temperature": 1.5,
                        "baseScoreWeight": 0.1
                    }
                ],
                "data": {
                    "trainPath": rr_data.display().to_string(),
                    "maxSeqLen": 256
                },
                "train": {
                    "out": tmp.path().join("out_rr").display().to_string(),
                    "epochs": 2,
                    "exportQuantized": false
                }
            })
            .to_string(),
        )
        .expect("write rr recipe");
        run_train_from_config(TrainRunConfigArgs {
            config: rr_recipe,
            dry_run: true,
            plan_json: false,
        })
        .expect("studio reranker recipe dry_run");
    }
}
