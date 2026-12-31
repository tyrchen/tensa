//! Offline zero-VRAM PEFT LoRA/DoRA and Model Soup / TIES / DARE / Nullspace-Graft merge CLI
//! runner.
#![forbid(unsafe_code)]

use std::{
    io::{self, Write},
    time::Instant,
};

use anyhow::{Result, bail};
use tensa_lm_train::{
    DareConfig, NullspaceGraftConfig, TiesConfig, merge_dare, merge_model_soup,
    merge_nullspace_graft, merge_peft_to_safetensors, merge_ties,
};

use super::{MIB_F64, TrainMergeArgs, resolve_causal_lm_dir};

pub(super) fn run_train_merge(args: TrainMergeArgs) -> Result<()> {
    let method = args.method.trim().to_ascii_lowercase();
    let t0 = Instant::now();
    let mut out = io::stdout().lock();

    match method.as_str() {
        "peft" | "lora" | "dora" => {
            let model_spec = args
                .model
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("`--model` is required for `--method peft`"))?;
            let adapter = args
                .adapter
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("`--adapter` is required for `--method peft`"))?;
            let base_dir = resolve_causal_lm_dir(model_spec)?;
            let report = merge_peft_to_safetensors(&base_dir, adapter, &args.out)?;
            let elapsed_s = t0.elapsed().as_secs_f64();
            writeln!(
                out,
                "Merged PEFT adapter into `{}` in {elapsed_s:.2}s:",
                args.out.display()
            )?;
            writeln!(out, "  shards      : {}", report.shards_written)?;
            writeln!(
                out,
                "  projections : {} fused (rank={}, scale={:.3})",
                report.fused_projections, report.rank, report.scale
            )?;
            writeln!(
                out,
                "  tensors     : {} ({:.2} MiB written)",
                report.total_tensors,
                report.total_bytes as f64 / MIB_F64
            )?;
        }
        "soup" => {
            if args.inputs.is_empty() {
                bail!("`--inputs` requires at least one checkpoint directory for `--method soup`");
            }
            let weights = resolve_merge_weights(args.inputs.len(), &args.weights)?;
            let inputs: Vec<_> = args
                .inputs
                .iter()
                .map(std::path::PathBuf::as_path)
                .collect();
            let report = merge_model_soup(&inputs, &weights, true, &args.out)?;
            print_ensemble_report(&mut out, &report, &args.out, t0.elapsed().as_secs_f64())?;
        }
        "ties" => {
            let base_spec = args.model.as_deref().ok_or_else(|| {
                anyhow::anyhow!("`--model` (base) is required for `--method ties`")
            })?;
            if args.inputs.is_empty() {
                bail!("`--inputs` requires at least one fine-tuned checkpoint for `--method ties`");
            }
            let base_dir = resolve_causal_lm_dir(base_spec)?;
            let weights = resolve_merge_weights(args.inputs.len(), &args.weights)?;
            let inputs: Vec<_> = args
                .inputs
                .iter()
                .map(std::path::PathBuf::as_path)
                .collect();
            let cfg = TiesConfig {
                density: args.density,
                weights,
                lambda: args.lambda,
            };
            let report = merge_ties(&base_dir, &inputs, &cfg, &args.out)?;
            print_ensemble_report(&mut out, &report, &args.out, t0.elapsed().as_secs_f64())?;
        }
        "dare" => {
            let base_spec = args.model.as_deref().ok_or_else(|| {
                anyhow::anyhow!("`--model` (base) is required for `--method dare`")
            })?;
            if args.inputs.is_empty() {
                bail!("`--inputs` requires at least one fine-tuned checkpoint for `--method dare`");
            }
            let base_dir = resolve_causal_lm_dir(base_spec)?;
            let weights = resolve_merge_weights(args.inputs.len(), &args.weights)?;
            let inputs: Vec<_> = args
                .inputs
                .iter()
                .map(std::path::PathBuf::as_path)
                .collect();
            let cfg = DareConfig {
                drop_rate: args.drop_rate,
                weights,
                seed: args.seed,
            };
            let report = merge_dare(&base_dir, &inputs, &cfg, &args.out)?;
            print_ensemble_report(&mut out, &report, &args.out, t0.elapsed().as_secs_f64())?;
        }
        "nullspace-graft" | "nullspace" | "graft" => {
            let base_spec = args.model.as_deref().ok_or_else(|| {
                anyhow::anyhow!("`--model` (base) is required for `--method nullspace-graft`")
            })?;
            if args.inputs.len() != 2 {
                bail!(
                    "`--inputs` requires exactly 2 checkpoints (`primary,secondary`) for \
                     `--method nullspace-graft`, got {}",
                    args.inputs.len()
                );
            }
            let base_dir = resolve_causal_lm_dir(base_spec)?;
            let (primary_scale, secondary_scale) = if args.weights.is_empty() {
                (1.0_f32, 1.0_f32)
            } else if args.weights.len() == 2 {
                (args.weights[0], args.weights[1])
            } else {
                bail!(
                    "`--weights` for `--method nullspace-graft` must be empty or have length 2 \
                     (`primary_scale,secondary_scale`), got {}",
                    args.weights.len()
                );
            };
            let cfg = NullspaceGraftConfig {
                rank_k: args.rank_k,
                primary_scale,
                secondary_scale,
                bus_ema_weight: args.bus_ema_weight,
                seed: args.seed,
                ..NullspaceGraftConfig::default()
            };
            let report = merge_nullspace_graft(
                &base_dir,
                &args.inputs[0],
                &args.inputs[1],
                &cfg,
                &args.out,
            )?;
            print_ensemble_report(&mut out, &report, &args.out, t0.elapsed().as_secs_f64())?;
        }
        other => bail!(
            "invalid `--method {other}`: expected `peft`, `soup`, `ties`, `dare`, or \
             `nullspace-graft`"
        ),
    }
    Ok(())
}

fn resolve_merge_weights(n: usize, raw: &[f32]) -> Result<Vec<f32>> {
    if raw.is_empty() {
        return Ok(vec![1.0 / (n as f32); n]);
    }
    if raw.len() != n {
        bail!(
            "`--weights` length ({}) must match `--inputs` length ({n})",
            raw.len()
        );
    }
    Ok(raw.to_vec())
}

fn print_ensemble_report(
    out: &mut impl Write,
    report: &tensa_lm_train::EnsembleMergeReport,
    out_dir: &std::path::Path,
    elapsed_s: f64,
) -> Result<()> {
    writeln!(
        out,
        "Merged {} checkpoints via `{}` into `{}` in {elapsed_s:.2}s:",
        report.checkpoints_merged,
        report.method,
        out_dir.display()
    )?;
    writeln!(out, "  shards  : {}", report.shards_written)?;
    writeln!(
        out,
        "  tensors : {} ({:.2} MiB written)",
        report.total_tensors,
        report.total_bytes as f64 / MIB_F64
    )?;
    Ok(())
}
