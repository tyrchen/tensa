//! Recipe initialization (`tensa train init`) and execution (`tensa train run`).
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

#[allow(clippy::disallowed_methods)]
pub(in crate::train) fn run_train_init(args: TrainInitArgs) -> Result<()> {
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

pub(in crate::train) fn run_train_from_config(args: TrainRunConfigArgs) -> Result<()> {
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

    let resolved_fp8 = recipe.precision.resolve_fp8_config()?;
    let recipe_precision_opt = if resolved_fp8.enabled {
        Some("fp8".to_owned())
    } else {
        None
    };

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
            precision: recipe_precision_opt,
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
                precision: recipe_precision_opt,
                fp8_amax_history: resolved_fp8.amax_history_len,
                fp8_margin: resolved_fp8.margin,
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
                        "fp8" | "fp8_e4m3" | "fp8_delayed" => "fp8".to_owned(),
                        "mxfp8" => "mxfp8".to_owned(),
                        "nvfp4" | "fp4" => "nvfp4".to_owned(),
                        _ if resolved_fp8.enabled => "fp8".to_owned(),
                        _ => "bf16".to_owned(),
                    },
                    fp8_amax_history: resolved_fp8.amax_history_len,
                    fp8_margin: resolved_fp8.margin,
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
            let (kd_kl_coef, kd_topk, kd_temp) = recipe
                .losses
                .iter()
                .find_map(|l| match l {
                    LossTermSpecV2::ChunkedTopkKd {
                        weight,
                        temperature,
                        top_k,
                    } => Some((*weight, *top_k, *temperature)),
                    _ => None,
                })
                .unwrap_or_else(|| {
                    recipe
                        .teacher
                        .as_ref()
                        .map_or((0.0, 64, 2.0), |t| (0.5, t.top_k, t.temperature))
                });
            let (qat_bits, qat_group_size, qat_start_step, enc_qb, emb_qb, llm_qb) = recipe
                .precision
                .qat
                .as_ref()
                .map_or((4, 64, 0, None, None, None), |q| {
                    let (b, gs) = q
                        .default_scheme
                        .as_ref()
                        .map_or((4, 64), |s| (s.bits, s.group_size));
                    let step = q.warmup_steps;
                    let enc_b = q
                        .resolve_for_param(
                            "audio_tower.layers.0.self_attn.q_proj.weight",
                            2,
                            1024,
                            step,
                        )
                        .map(|s| s.bits);
                    let emb_b = q
                        .resolve_for_param("model.embed_tokens.weight", 2, 1024, step)
                        .map(|s| s.bits);
                    let llm_b = q
                        .resolve_for_param("model.layers.0.self_attn.q_proj.weight", 2, 1024, step)
                        .map(|s| s.bits);
                    (b, gs, step, enc_b, emb_b, llm_b)
                });
            let teacher_model = recipe
                .teacher
                .as_ref()
                .filter(|t| !t.offline_cache)
                .map(|t| PathBuf::from(&t.source));
            let micro_batch = recipe.train.micro_batch.max(1);
            let grad_accum = recipe.train.batch.max(1).div_ceil(micro_batch);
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
                qat_bits,
                encoder_qat_bits: enc_qb,
                embed_qat_bits: emb_qb,
                llm_qat_bits: llm_qb,
                qat_group_size,
                qat_start_step,
                encoder_lr_scale: mm_cfg.encoder_lr_scale,
                projector_lr_scale: mm_cfg.projector_lr_scale,
                llm_lr_scale: mm_cfg.llm_lr_scale,
                teacher_model,
                teacher_lora: None,
                kd_kl_coef,
                kd_topk,
                kd_temp,
                init_adapter: recipe.model.init_adapter,
                rank: recipe.model.rank,
                alpha: recipe.model.alpha,
                kl_coef,
                export_dtype: "f16".to_owned(),
                epochs: recipe.train.epochs,
                batch_size: micro_batch,
                grad_accum,
                grad_checkpoint: recipe.graph.grad_checkpoint,
                no_grad_checkpoint: !recipe.graph.grad_checkpoint,
                adamw_8bit: recipe.optimizer.kind.eq_ignore_ascii_case("adamw_8bit"),
                no_adamw_8bit: !recipe.optimizer.kind.eq_ignore_ascii_case("adamw_8bit"),
                max_steps: None,
                warmup_steps: recipe.optimizer.warmup_steps,
                log_every: 10,
                lr: recipe.optimizer.lr,
                weight_decay: recipe.optimizer.weight_decay,
                grad_clip: recipe.optimizer.grad_clip_norm,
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
                        "fp8" | "fp8_e4m3" | "fp8_delayed" => "fp8".to_owned(),
                        "mxfp8" => "mxfp8".to_owned(),
                        "nvfp4" | "fp4" => "nvfp4".to_owned(),
                        _ if resolved_fp8.enabled => "fp8".to_owned(),
                        _ => "bf16".to_owned(),
                    },
                    fp8_amax_history: resolved_fp8.amax_history_len,
                    fp8_margin: resolved_fp8.margin,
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
