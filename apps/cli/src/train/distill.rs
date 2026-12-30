//! 1 MiB Chunked Online & Offline Top-K KL Distillation CLI runner for `train.yaml v2`
//! (`method: distill`, supporting optional Zero-Init DUS expansion, per-module Group-STE QAT,
//! `AnchorSelfKl`, `VocabIndexMap`, `SubspaceWeightTable`, and quantized export)
//! (`clade:DES-545` §2.3 #2, §4.1; `clade:PLAN-125` PR-4.1).
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    io::{self, Write},
    path::PathBuf,
    sync::Arc,
};

use anyhow::{Context, Result, bail};
use tensa_core::{Backend, SyncAuditGuard, SyncAuditMode};
use tensa_lm_train::{
    BaseQuantMode as LmQuantMode, CausalExample, CausalFullConfig, CausalFullTrainer,
    CausalLmModel, ChunkedDistillConfig, DeviceTeacherTopK, LossTermSpecV2, OfflineTopkRecord,
    SubspaceWeightTable, TeacherForwardScratch, TrainRecipeV2, VocabIndexMap,
    apply_dus_to_safetensors, load_sft_dataset,
};

use super::*;
use crate::hf_hub_io::resolve_dataset_input;

#[allow(clippy::disallowed_methods)]
pub(super) fn load_offline_topk_map(
    path: &std::path::Path,
) -> Result<HashMap<Vec<u32>, OfflineTopkRecord>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read offline teacher cache `{}`", path.display()))?;
    let mut map = HashMap::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: OfflineTopkRecord = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "invalid offline teacher cache JSONL line {} in `{}`",
                idx + 1,
                path.display()
            )
        })?;
        map.insert(rec.input_ids.clone(), rec);
    }
    Ok(map)
}

pub(super) fn pack_offline_teacher_batch<B: Backend>(
    dev: &B,
    cache: &HashMap<Vec<u32>, OfflineTopkRecord>,
    examples: &[&CausalExample],
    top_k: usize,
    vocab_map: Option<&VocabIndexMap>,
) -> Result<DeviceTeacherTopK<B>> {
    let t2s = vocab_map.map(VocabIndexMap::to_teacher_to_student_u32);
    let mut total_s = 0_usize;
    let mut ids_u32 = Vec::new();
    let mut probs_f32 = Vec::new();
    for &ex in examples {
        let rec = cache.get(&ex.input_ids).ok_or_else(|| {
            anyhow::anyhow!(
                "offline teacher cache miss for example of length {}",
                ex.seq_len()
            )
        })?;
        let s = ex.seq_len();
        if rec.top_k == 0 || rec.topk_ids.len() != s * rec.top_k {
            bail!(
                "offline teacher cache shape mismatch for seq_len={s}, rec.top_k={}",
                rec.top_k
            );
        }
        for r in 0..s {
            for m in 0..top_k {
                if m < rec.top_k {
                    let raw_id = rec.topk_ids[r * rec.top_k + m];
                    let mapped = if raw_id == u32::MAX {
                        u32::MAX
                    } else if rec.topk_ids_in_student_vocab {
                        raw_id
                    } else {
                        match &t2s {
                            Some(tbl) => tbl.get(raw_id as usize).copied().unwrap_or(u32::MAX),
                            None => raw_id,
                        }
                    };
                    ids_u32.push(mapped);
                    probs_f32.push(if mapped == u32::MAX {
                        0.0
                    } else {
                        rec.topk_logprobs[r * rec.top_k + m].exp()
                    });
                } else {
                    ids_u32.push(u32::MAX);
                    probs_f32.push(0.0);
                }
            }
        }
        total_s += s;
    }
    Ok(DeviceTeacherTopK {
        topk_ids: dev.device_buffer_from_slice(&ids_u32)?,
        topk_probs: dev.device_buffer_from_slice(&probs_f32)?,
        seq_len: total_s,
        top_k,
    })
}

/// Runs `method: distill` from a validated [`TrainRecipeV2`], supporting online 1 MiB chunked
/// teachers, offline JSONL Top-K caches, optional Zero-Init DUS expansion, per-module Group-STE
/// QAT, `AnchorSelfKl`, `VocabIndexMap`, `SubspaceWeightTable`, and zero-sync audit.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub(super) fn run_train_distill_v2(recipe: &TrainRecipeV2, dry_run: bool) -> Result<()> {
    let teacher_spec = recipe.teacher.as_ref().ok_or_else(|| {
        anyhow::anyhow!("method: distill requires a `teacher:` section in TrainRecipeV2")
    })?;
    let mut distill_cfg = ChunkedDistillConfig {
        top_k: teacher_spec.top_k,
        temperature: teacher_spec.temperature,
        ..ChunkedDistillConfig::default()
    };
    for loss in &recipe.losses {
        match loss {
            LossTermSpecV2::ChunkedTopkKd {
                weight,
                temperature,
                top_k,
                ..
            } => {
                distill_cfg.kl_weight = *weight;
                distill_cfg.temperature = *temperature;
                distill_cfg.top_k = *top_k;
            }
            LossTermSpecV2::SftCce {
                weight, softcap, ..
            } => {
                distill_cfg.sft_weight = *weight;
                if *softcap > 0.0 {
                    distill_cfg.softcap = *softcap;
                }
            }
            LossTermSpecV2::AnchorSelfKl {
                weight,
                temperature,
            } => {
                distill_cfg.anchor_self_kl_weight = *weight;
                if *temperature > 0.0 {
                    distill_cfg.anchor_temperature = *temperature;
                }
            }
            LossTermSpecV2::LogZAnchor { weight, target } => {
                distill_cfg.log_z_weight = *weight;
                distill_cfg.log_z_target = *target;
            }
            _ => {}
        }
    }
    distill_cfg.validate()?;

    let teacher_quant_str = teacher_spec
        .quant
        .as_deref()
        .unwrap_or(recipe.model.quant.as_str());
    let teacher_group_size = teacher_spec.group_size.unwrap_or(recipe.model.group_size);
    let teacher_quant = parse_lm_quant(teacher_quant_str, teacher_group_size)?;

    if dry_run {
        let mut out = io::stdout().lock();
        writeln!(
            out,
            "Dry-run 1 MiB Chunked KD: student={} (quant={}) | teacher={} (offline={}, quant={}, \
             g={}) | dus={} | qat={} | top_k={} | T={} | kl_w={} | sft_w={} | anchor_w={} \
             (T_a={}) | log_z_w={} (c={}) | out={}",
            recipe.model.path,
            recipe.model.quant,
            teacher_spec.source,
            teacher_spec.offline_cache,
            teacher_quant_str,
            teacher_group_size,
            recipe.model.dus.is_some(),
            recipe.precision.qat.is_some(),
            distill_cfg.top_k,
            distill_cfg.temperature,
            distill_cfg.kl_weight,
            distill_cfg.sft_weight,
            distill_cfg.anchor_self_kl_weight,
            distill_cfg.anchor_temperature,
            distill_cfg.log_z_weight,
            distill_cfg.log_z_target,
            recipe.train.out.display(),
        )?;
        return Ok(());
    }

    // Optional Zero-Init Depth Up-Scaling (DUS) pre-step before loading student weights
    let base_student_dir = resolve_causal_lm_dir(&recipe.model.path)?;
    let student_dir = if let Some(ref dus_spec) = recipe.model.dus {
        let expanded_dir = recipe.train.out.with_extension("dus-expanded");
        apply_dus_to_safetensors(&base_student_dir, &expanded_dir, dus_spec)?;
        expanded_dir
    } else {
        base_student_dir
    };

    let data_path = resolve_dataset_input(&recipe.data.train_path)?;
    let vocab_map = teacher_spec
        .vocab_map_path
        .as_deref()
        .map(VocabIndexMap::load_json)
        .transpose()?;
    let subspace_table = teacher_spec
        .subspace_weights_path
        .as_deref()
        .map(SubspaceWeightTable::load_json)
        .transpose()?;

    let dev = Arc::new(
        tensa::DefaultBackend::open()
            .context("failed to initialize default GPU backend for 1 MiB Online KD")?,
    );
    let student_model = CausalLmModel::load(Arc::clone(&dev), &student_dir)?
        .with_system_prompt(recipe.data.system.as_deref());
    let eos = student_model.config().eos_token_ids.first().copied();
    let mut examples = load_sft_dataset(
        &data_path,
        student_model.tokenizer(),
        student_model.chat_template(),
        eos,
        recipe.data.max_seq_len,
    )?;
    if let Some(limit) = recipe.data.max_examples
        && limit > 0
        && examples.len() > limit
    {
        examples.truncate(limit);
    }
    if examples.is_empty() {
        bail!(
            "distillation dataset `{}` produced 0 examples",
            data_path.display()
        );
    }

    let (online_teacher, mut teacher_scratch, offline_cache) = if teacher_spec.offline_cache {
        let cache_path = PathBuf::from(&teacher_spec.source);
        (None, None, Some(load_offline_topk_map(&cache_path)?))
    } else {
        let teacher_dir = resolve_causal_lm_dir(&teacher_spec.source)?;
        let tm = CausalLmModel::load_with_quant(Arc::clone(&dev), &teacher_dir, teacher_quant)?;
        let ts = TeacherForwardScratch::allocate(dev.as_ref(), tm.config(), 256)?;
        (Some(tm), Some(ts), None)
    };

    // Frozen student initialization model for 1 MiB Anchor Self-KL when requested
    let (anchor_model, mut anchor_scratch) = if distill_cfg.anchor_self_kl_weight > 0.0 {
        let am = CausalLmModel::load_with_quant(Arc::clone(&dev), &student_dir, LmQuantMode::Bf16)?;
        let a_sc = TeacherForwardScratch::allocate(dev.as_ref(), am.config(), 256)?;
        (Some(am), Some(a_sc))
    } else {
        (None, None)
    };

    let has_qat = recipe.precision.qat.is_some();
    let sync_audit = recipe.profile.sync_audit.eq_ignore_ascii_case("error");
    let full_cfg = CausalFullConfig {
        weight_decay: recipe.optimizer.weight_decay,
        grad_clip_norm: recipe.optimizer.grad_clip_norm,
        optimizer_8bit: recipe.optimizer.kind.eq_ignore_ascii_case("adamw_8bit"),
        qat: recipe.precision.qat.clone(),
        param_groups: recipe.optimizer.param_groups.clone(),
        ..CausalFullConfig::default()
    };
    let mut trainer = CausalFullTrainer::new(student_model, full_cfg)?;
    trainer.ensure_distill_ops()?;
    if has_qat {
        trainer.apply_qat_weights_auto()?;
    }

    let micro = recipe.train.micro_batch.max(1);
    let accum = recipe.train.batch.max(1);
    let mut step = 0_usize;

    for epoch in 0..recipe.train.epochs.max(1) {
        let mut cursor = 0_usize;
        while cursor < examples.len() {
            let remaining = examples.len() - cursor;
            let actual_batches = remaining.div_ceil(micro).min(accum);
            let log_this_step = step == 0 || (step + 1).is_multiple_of(10);
            let readback = log_this_step || !sync_audit;

            trainer.zero_grad()?;
            let mut acc_loss = 0.0_f64;
            for _ in 0..actual_batches {
                let end = (cursor + micro).min(examples.len());
                let slice: Vec<&CausalExample> = examples[cursor..end].iter().collect();

                let teacher_topk = if let (Some(tm), Some(ts)) =
                    (online_teacher.as_ref(), teacher_scratch.as_mut())
                {
                    trainer.extract_teacher_topk_with_scratch_1mib(
                        tm,
                        ts,
                        &slice,
                        distill_cfg.top_k,
                        distill_cfg.temperature,
                        distill_cfg.softcap,
                        distill_cfg.renormalize_teacher_topk,
                        vocab_map.as_ref(),
                    )?
                } else if let Some(ref cache) = offline_cache {
                    pack_offline_teacher_batch(
                        dev.as_ref(),
                        cache,
                        &slice,
                        distill_cfg.top_k,
                        vocab_map.as_ref(),
                    )?
                } else {
                    bail!("neither online teacher nor offline cache initialized");
                };

                let anchor_topk = if let (Some(am), Some(a_sc)) =
                    (anchor_model.as_ref(), anchor_scratch.as_mut())
                {
                    Some(trainer.extract_teacher_topk_with_scratch_1mib(
                        am,
                        a_sc,
                        &slice,
                        distill_cfg.top_k,
                        distill_cfg.anchor_temperature,
                        distill_cfg.softcap,
                        true,
                        None,
                    )?)
                } else {
                    None
                };

                let audit =
                    (sync_audit && !readback).then(|| SyncAuditGuard::enter(SyncAuditMode::Error));
                let stats = trainer.forward_backward_distill_batch(
                    &slice,
                    &teacher_topk,
                    anchor_topk.as_ref(),
                    subspace_table.as_ref(),
                    &distill_cfg,
                    1.0 / (actual_batches as f32),
                    readback,
                )?;
                if let Some(a) = audit {
                    a.assert_zero_syncs()?;
                }
                acc_loss += stats.total_loss;
                cursor = end;
            }

            if has_qat || sync_audit {
                let audit =
                    (sync_audit && !readback).then(|| SyncAuditGuard::enter(SyncAuditMode::Error));
                trainer.optim_step_zero_sync_auto(recipe.optimizer.lr)?;
                if has_qat {
                    trainer.apply_qat_weights_auto()?;
                }
                if let Some(a) = audit {
                    a.assert_zero_syncs()?;
                }
            } else {
                let _opt = trainer.optim_step(recipe.optimizer.lr)?;
            }
            step += 1;
            if log_this_step {
                let mut out = io::stdout().lock();
                writeln!(
                    out,
                    "[distill] epoch={} step={} loss={:.4}",
                    epoch + 1,
                    step,
                    acc_loss
                )?;
            }
        }
    }

    if recipe.train.export_quantized {
        trainer.export_quantized_mlx_safetensors(&recipe.train.out, Some(&student_dir))?;
    } else {
        trainer.export_safetensors(&recipe.train.out)?;
    }
    Ok(())
}
