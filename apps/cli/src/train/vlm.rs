//! CLI runner for `tensa train vlm-sft` (Generic Multimodal Vision-Language Model SFT).
#![forbid(unsafe_code)]

use std::{
    io::{self, Write},
    path::Path,
    sync::Arc,
};

use anyhow::{Context, Result};
use tensa::tensor::Device;
use tensa_core::Backend;
use tensa_lm_train::{
    ArtifactEvalSummary, ChatTemplate, LlmTrainPolicy, ProjectorTrainPolicy, TrainPrecision,
    VisionArchKind, VisionTrainPolicy, VlmModelSpec, VlmSftConfig, VlmSftTrainer,
    VlmSubmoduleConfig, format_vlm_colt_metric_line, load_vlm_sft_jsonl_for_model_dir,
    resolve_image_sandbox_root,
};

use super::TrainVlmSftArgs;
use crate::train_ops::{TrainRunGuard, TrainRunStore};

/// Executes `tensa train vlm-sft` end-to-end and exports a sealed `tensa.artifact/1` bundle.
#[allow(clippy::disallowed_methods)]
pub(super) fn run_train_vlm_sft(args: TrainVlmSftArgs) -> Result<()> {
    let vision_policy =
        VisionTrainPolicy::parse_with_lora(&args.vision_policy, args.lora_rank, args.lora_alpha)?;
    let projector_policy = ProjectorTrainPolicy::parse_with_lora(
        &args.projector_policy,
        args.lora_rank,
        args.lora_alpha,
    )?;
    let precision =
        TrainPrecision::parse_with_options(&args.precision, args.group_size, None, None)?;
    let qlora_bits = match precision {
        TrainPrecision::Q8 { .. } => 8,
        _ => 4,
    };
    let llm_policy = if matches!(
        precision,
        TrainPrecision::Q4 { .. } | TrainPrecision::Q8 { .. } | TrainPrecision::DynamicQ4 { .. }
    ) && args.llm_policy.eq_ignore_ascii_case("lora")
    {
        LlmTrainPolicy::parse_with_options(
            "qlora",
            args.lora_rank,
            args.lora_alpha,
            qlora_bits,
            args.group_size,
        )?
    } else if precision.is_fp8() && args.llm_policy.eq_ignore_ascii_case("full") {
        LlmTrainPolicy::parse_with_options(
            "fp8_delayed",
            args.lora_rank,
            args.lora_alpha,
            qlora_bits,
            args.group_size,
        )?
    } else {
        LlmTrainPolicy::parse_with_options(
            &args.llm_policy,
            args.lora_rank,
            args.lora_alpha,
            qlora_bits,
            args.group_size,
        )?
    };

    let (spec, model_dir_opt) = resolve_vlm_model_spec(&args.model)?;
    let sandbox_root = resolve_image_sandbox_root(&args.dataset, args.image_root.as_deref());
    let tok_path_opt = model_dir_opt
        .as_deref()
        .map(|d| d.join("tokenizer.json"))
        .filter(|p| p.is_file());

    let data_cfg = spec.data_config(
        args.max_image_pixels,
        args.max_seq_len,
        args.max_images_per_example,
    );
    let examples = load_vlm_sft_jsonl_for_model_dir(
        &args.dataset,
        &sandbox_root,
        model_dir_opt.as_deref(),
        &data_cfg,
    )?;

    let train_cfg = VlmSftConfig {
        submodules: VlmSubmoduleConfig {
            vision_policy,
            projector_policy,
            llm_policy,
            vision_lr_scale: args.vision_lr_scale,
            projector_lr_scale: args.projector_lr_scale,
            llm_lr_scale: args.llm_lr_scale,
            qat_bits: args.qat_bits,
            qat_group_size: args.group_size,
            qat_start_step: args.qat_start_step,
        },
        precision,
        lr: args.lr,
        weight_decay: args.weight_decay,
        max_grad_norm: args.grad_clip,
        epochs: args.epochs,
        grad_accum: args.grad_accum,
        warmup_steps: args.warmup_steps,
        max_steps: args.max_steps,
        optimizer_8bit: args.optim_8bit,
        grad_checkpoint: args.grad_checkpoint,
        log_every: args.log_every.max(1),
        seed: args.seed,
        base_model_id: Some(args.model.clone()),
    };

    let run_guard = TrainRunStore::open_default().map_or_else(
        |_| TrainRunGuard::noop(),
        |s| {
            s.start_guarded(
                "vlm_sft",
                "local",
                &args.model,
                precision.as_str(),
                args.lora_rank,
                &args.output,
                &serde_json::json!({
                    "arch": spec.arch.as_str(),
                    "visionPolicy": vision_policy.label(),
                    "projectorPolicy": projector_policy.label(),
                    "llmPolicy": llm_policy.label(),
                    "precision": precision.as_str(),
                    "epochs": args.epochs,
                    "lr": args.lr,
                    "maxImagePixels": args.max_image_pixels,
                    "examples": examples.len(),
                }),
            )
        },
    );

    let backend = Arc::new(
        tensa::DefaultBackend::open().context("failed to initialize compute backend for VLM")?,
    );
    let dev =
        Device::new(Arc::clone(&backend)).map_err(|e| anyhow::anyhow!("device init error: {e}"))?;
    let trainer = VlmSftTrainer::new(&dev, spec, train_cfg)?;
    if let Some(ref dir) = model_dir_opt {
        let _ = trainer.load_safetensors_dir(dir, false)?;
    }

    let emit_colt = args.metric_colt;
    let report = trainer.fit_with_control(
        &examples,
        |m| {
            if emit_colt {
                let mut out = io::stdout().lock();
                let _ = writeln!(out, "{}", format_vlm_colt_metric_line("vlm_sft", m));
                let _ = out.flush();
            }
        },
        |_| {},
        || false,
    )?;

    let chat_tpl = model_dir_opt
        .as_deref()
        .map_or_else(ChatTemplate::fallback_chatml, ChatTemplate::load_from_dir);
    let mut metrics_map = std::collections::BTreeMap::new();
    metrics_map.insert("initial_loss".to_owned(), f64::from(report.initial_loss));
    metrics_map.insert("final_loss".to_owned(), f64::from(report.final_loss));
    let eval_summary = ArtifactEvalSummary {
        val_nll: Some(f64::from(report.final_loss)),
        before_val_nll: Some(f64::from(report.initial_loss)),
        judge_win_rate: None,
        metrics: metrics_map,
    };
    let export = trainer.export_artifact(
        &args.output,
        Some(&chat_tpl),
        tok_path_opt.as_deref(),
        Some(eval_summary),
    )?;

    run_guard.succeed(&serde_json::json!({
        "arch": report.arch.as_str(),
        "steps": report.steps_completed,
        "initialLoss": report.initial_loss,
        "finalLoss": report.final_loss,
        "trainableParams": report.trainable_params,
        "weightsFile": export.weights_file,
        "manifestSchema": export.manifest_schema,
    }));

    let mut out = io::stdout().lock();
    writeln!(
        out,
        "VLM SFT complete ({}, vision={}, projector={}, llm={}, precision={}): {} steps, loss \
         {:.4} -> {:.4}, {} trainable params",
        report.arch.as_str(),
        report.vision_policy,
        report.projector_policy,
        report.llm_policy,
        report.precision,
        report.steps_completed,
        report.initial_loss,
        report.final_loss,
        report.trainable_params,
    )?;
    writeln!(
        out,
        "Exported sealed {} ({}, {} tensors) to {}",
        export.manifest_schema,
        export.weights_file,
        export.tensor_count,
        export.out_dir.display(),
    )?;
    Ok(())
}

fn resolve_vlm_model_spec(raw: &str) -> Result<(VlmModelSpec, Option<std::path::PathBuf>)> {
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "nano" | "nano-qwen2.5-vl" | "nano-qwen2_5_vl" => {
            return Ok((VlmModelSpec::nano(VisionArchKind::Qwen2_5Vl, 256), None));
        }
        "nano-qwen3-vl" | "nano-qwen3_vl" => {
            return Ok((VlmModelSpec::nano(VisionArchKind::Qwen3Vl, 256), None));
        }
        "nano-gemma3" | "nano-gemma3-siglip" => {
            return Ok((VlmModelSpec::nano(VisionArchKind::Gemma3Siglip, 256), None));
        }
        "nano-pixtral" | "nano-llava" => {
            return Ok((VlmModelSpec::nano(VisionArchKind::PixtralLlava, 256), None));
        }
        _ => {}
    }
    let dir = Path::new(trimmed);
    if dir.is_dir() && dir.join("config.json").is_file() {
        let spec = VlmModelSpec::from_model_dir(dir)?;
        return Ok((spec, Some(dir.to_path_buf())));
    }
    anyhow::bail!(
        "VLM model `{trimmed}` is neither a local VLM checkpoint directory with `config.json` nor \
         a nano preset (`nano-qwen2.5-vl`, `nano-qwen3-vl`, `nano-gemma3`, `nano-pixtral`)"
    )
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use clap::Parser;

    use crate::train::{TrainArgs, TrainMode};

    #[derive(Debug, Parser)]
    struct TestCli {
        #[command(flatten)]
        train: TrainArgs,
    }

    #[test]
    fn test_should_parse_vlm_sft_cli_flags() {
        let parsed = TestCli::try_parse_from([
            "tensa-train",
            "vlm-sft",
            "--model",
            "nano-qwen2.5-vl",
            "--dataset",
            "train.jsonl",
            "--output",
            "out_vlm",
            "--vision-policy",
            "lora",
            "--projector-policy",
            "full",
            "--precision",
            "fp8",
            "--lora-rank",
            "8",
            "--epochs",
            "2",
            "--lr",
            "1e-4",
            "--max-image-pixels",
            "65536",
            "--metric-colt",
        ])
        .expect("parse vlm-sft");

        match parsed.train.mode {
            TrainMode::VlmSft(args) => {
                assert_eq!(args.model, "nano-qwen2.5-vl");
                assert_eq!(args.vision_policy, "lora");
                assert_eq!(args.projector_policy, "full");
                assert_eq!(args.precision, "fp8");
                assert_eq!(args.lora_rank, 8);
                assert_eq!(args.epochs, 2);
                assert_eq!(args.max_image_pixels, 65_536);
                assert!(args.metric_colt);
            }
            other => panic!("expected VlmSft, got {other:?}"),
        }
    }
}
