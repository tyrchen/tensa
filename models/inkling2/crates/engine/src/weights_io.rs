//! Shape- and dtype-validated safetensors loading helpers for
//! [`crate::weights::OfficialMixedWeights`] (`clade:DES-525` Failure Modes F4/F6), delegating
//! candidate resolution, shape/dtype validation, and typed uploads to
//! `tensa_model_kit::weight_loader`.

use half::bf16;
use safetensors::Dtype as StDtype;
use tensa_core::{Backend, DeviceBuffer, SafetensorsRepo, ShardTensorMeta};
use tensa_model_kit::{ModelKitError, WeightLoaderRef, weight_loader};

use crate::{
    config::Inkling2TextConfig,
    error::{Inkling2Error, Result},
    weights::ExpertWeights,
};

fn map_kit_err(fallback_name: &str, err: ModelKitError) -> Inkling2Error {
    match err {
        ModelKitError::Backend(b) => Inkling2Error::Backend(b),
        ModelKitError::MissingTensor { name } => Inkling2Error::WeightFormat {
            name,
            reason: "tensor not found in safetensors repository".to_owned(),
        },
        ModelKitError::ShapeMismatch {
            name,
            expected,
            actual,
        } => Inkling2Error::WeightFormat {
            name,
            reason: format!("unexpected shape {actual:?} (expected {expected:?})"),
        },
        ModelKitError::UnsupportedDtype { name, dtype } => Inkling2Error::WeightFormat {
            name,
            reason: format!("unexpected dtype {dtype}"),
        },
        ModelKitError::ByteSizeMismatch {
            name,
            expected,
            actual,
        } => Inkling2Error::WeightFormat {
            name,
            reason: format!("byte size mismatch: expected {expected}, actual {actual}"),
        },
        other => Inkling2Error::WeightFormat {
            name: fallback_name.to_owned(),
            reason: other.to_string(),
        },
    }
}

pub(crate) fn resolve_name<'a>(repo: &SafetensorsRepo, candidates: &[&'a str]) -> Result<&'a str> {
    weight_loader::resolve_candidate(repo, candidates)
        .map_err(|e| map_kit_err(&candidates.join(" | "), e))
}

pub(crate) fn require_meta<'a>(
    repo: &'a SafetensorsRepo,
    name: &str,
) -> Result<&'a ShardTensorMeta> {
    weight_loader::require_meta(repo, name).map_err(|e| map_kit_err(name, e))
}

pub(crate) fn validate_shape_any<'a>(
    repo: &'a SafetensorsRepo,
    name: &str,
    allowed: &[&[usize]],
) -> Result<&'a ShardTensorMeta> {
    weight_loader::validate_shape_any(repo, name, allowed).map_err(|e| map_kit_err(name, e))
}

pub(crate) fn load_raw_shaped<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
    expected_dtype: StDtype,
    expected_shape: &[usize],
) -> Result<B::Buffer> {
    WeightLoaderRef::new(dev, repo)
        .load_raw(name, expected_dtype, expected_shape)
        .map_err(|e| map_kit_err(name, e))
}

pub(crate) fn load_f32_shaped<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    candidates: &[&str],
    allowed_shapes: &[&[usize]],
) -> Result<B::Buffer> {
    WeightLoaderRef::new(dev, repo)
        .load_f32_any(candidates, allowed_shapes)
        .map_err(|e| map_kit_err(&candidates.join(" | "), e))
}

/// Loads a tensor as BF16 after validating exact allowed shapes.
///
/// Note: Official `thinkingmachines/Inkling-2-Mini` checkpoints store non-expert weights (router,
/// SConv, MessageGate projections) in BF16 on disk; HF exports that keep them in FP32 are
/// converted to BF16 to match the engine's unified BF16 linear kernel interface.
pub(crate) fn load_bf16_shaped<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    candidates: &[&str],
    allowed_shapes: &[&[usize]],
) -> Result<B::Buffer> {
    WeightLoaderRef::new(dev, repo)
        .load_bf16_any(candidates, allowed_shapes)
        .map_err(|e| map_kit_err(&candidates.join(" | "), e))
}

/// Loads and transposes `rel_logits_proj.proj` (`[d_rel, src_extent] -> [active_extent, d_rel]`).
///
/// Accepts `src_extent == active_extent` (standard HF SWA/Full layout) or `src_extent ==
/// cfg.rel_extent` when `active_extent < cfg.rel_extent` (slicing the active distance prefix
/// `0..active_extent`, which is mathematically lossless for SWA where `dist >= window` is masked).
pub(crate) fn load_rel_proj_transposed_bf16<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    candidates: &[&str],
    d_rel: usize,
    active_extent: usize,
    fallback_extent: usize,
) -> Result<B::Buffer> {
    let name = resolve_name(repo, candidates)?;
    let meta = require_meta(repo, name)?;
    let src_extent = if meta.shape.as_slice() == [d_rel, active_extent] {
        active_extent
    } else if fallback_extent >= active_extent && meta.shape.as_slice() == [d_rel, fallback_extent]
    {
        fallback_extent
    } else {
        return Err(Inkling2Error::WeightFormat {
            name: name.to_owned(),
            reason: format!(
                "unexpected rel_logits_proj shape {:?} (expected [{d_rel}, {active_extent}] or \
                 [{d_rel}, {fallback_extent}])",
                meta.shape
            ),
        });
    };

    let expected_len =
        d_rel
            .checked_mul(src_extent)
            .ok_or_else(|| Inkling2Error::WeightFormat {
                name: name.to_owned(),
                reason: "rel_logits_proj size overflow".to_owned(),
            })?;
    let vals =
        weight_loader::read_f32_vec(repo, name, expected_len).map_err(|e| map_kit_err(name, e))?;

    // Transpose [d_rel, src_extent] -> [active_extent, d_rel] for contiguous distance lookups.
    let mut out = vec![bf16::ZERO; active_extent * d_rel];
    for r in 0..d_rel {
        for dist in 0..active_extent {
            if let (Some(&v), Some(dst)) = (
                vals.get(r * src_extent + dist),
                out.get_mut(dist * d_rel + r),
            ) {
                *dst = bf16::from_f32(v);
            }
        }
    }
    Ok(dev.device_buffer_from_slice(&out)?)
}

pub(crate) fn load_message_queries<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    cfg: &Inkling2TextConfig,
) -> Result<(Vec<B::Buffer>, u64)> {
    let core_len = cfg.loop_config.core_end - cfg.loop_config.core_start;
    let d = cfg.hidden_size;
    let mut out = Vec::with_capacity(core_len);
    let mut bytes = 0u64;

    // 1. Unified [core_len, 4, D] format (HF transformers & synthetic golden)
    if let Ok(name) = resolve_name(
        repo,
        &["model.llm.message_input.query", "model.message_input.query"],
    ) {
        validate_shape_any(repo, name, &[&[core_len, 4, d]])?;
        let all = repo.load_f32_vec(name)?;
        for r in 0..core_len {
            let start = r * 4 * d;
            let slice =
                all.get(start..start + 4 * d)
                    .ok_or_else(|| Inkling2Error::WeightFormat {
                        name: name.to_owned(),
                        reason: "truncated unified message_input.query".to_owned(),
                    })?;
            let buf = dev.device_buffer_from_slice(slice)?;
            bytes = bytes.saturating_add(buf.len_bytes() as u64);
            out.push(buf);
        }
        return Ok((out, bytes));
    }

    // 2. Official Inkling-2-Mini split format: middle_cycle_cross_pass_queries    [2 * core_len, D]
    //    -> (q, mlp) middle_cycle_cross_pass_kv_queries [2 * core_len, D] -> (k, v)
    let q_mlp_name = resolve_name(repo, &["model.llm.middle_cycle_cross_pass_queries"])?;
    let k_v_name = resolve_name(repo, &["model.llm.middle_cycle_cross_pass_kv_queries"])?;
    validate_shape_any(repo, q_mlp_name, &[&[2 * core_len, d], &[core_len, 2, d]])?;
    validate_shape_any(repo, k_v_name, &[&[2 * core_len, d], &[core_len, 2, d]])?;
    let q_mlp = repo.load_f32_vec(q_mlp_name)?;
    let k_v = repo.load_f32_vec(k_v_name)?;
    for r in 0..core_len {
        let mut packed = Vec::with_capacity(4 * d);
        let q_row =
            q_mlp
                .get((2 * r) * d..(2 * r + 1) * d)
                .ok_or_else(|| Inkling2Error::WeightFormat {
                    name: q_mlp_name.to_owned(),
                    reason: "truncated q row in middle_cycle_cross_pass_queries".to_owned(),
                })?;
        let k_row =
            k_v.get((2 * r) * d..(2 * r + 1) * d)
                .ok_or_else(|| Inkling2Error::WeightFormat {
                    name: k_v_name.to_owned(),
                    reason: "truncated k row in middle_cycle_cross_pass_kv_queries".to_owned(),
                })?;
        let v_row = k_v.get((2 * r + 1) * d..(2 * r + 2) * d).ok_or_else(|| {
            Inkling2Error::WeightFormat {
                name: k_v_name.to_owned(),
                reason: "truncated v row in middle_cycle_cross_pass_kv_queries".to_owned(),
            }
        })?;
        let mlp_row = q_mlp.get((2 * r + 1) * d..(2 * r + 2) * d).ok_or_else(|| {
            Inkling2Error::WeightFormat {
                name: q_mlp_name.to_owned(),
                reason: "truncated mlp row in middle_cycle_cross_pass_queries".to_owned(),
            }
        })?;
        packed.extend_from_slice(q_row);
        packed.extend_from_slice(k_row);
        packed.extend_from_slice(v_row);
        packed.extend_from_slice(mlp_row);
        let buf = dev.device_buffer_from_slice(&packed)?;
        bytes = bytes.saturating_add(buf.len_bytes() as u64);
        out.push(buf);
    }
    Ok((out, bytes))
}

pub(crate) fn load_positive_f32_scalar(repo: &SafetensorsRepo, name: &str) -> Result<f32> {
    let val = weight_loader::read_scalar_f32(repo, name).map_err(|e| map_kit_err(name, e))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(Inkling2Error::WeightFormat {
            name: name.to_owned(),
            reason: format!("expected finite positive scalar, got {val}"),
        });
    }
    Ok(val)
}

pub(crate) fn load_layer_experts<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    cfg: &Inkling2TextConfig,
    layer_idx: usize,
) -> Result<(ExpertWeights<B>, u64)> {
    let p = format!("model.llm.layers.{layer_idx}.mlp.experts");
    let w13_name = format!("{p}.w13_weight");
    let w2_name = format!("{p}.w2_weight");
    let w13_meta = require_meta(repo, &w13_name)?;

    let e = cfg.n_routed_experts;
    let d = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let inter2 = 2 * inter;

    let mut bytes = 0u64;
    let mut track = |buf: B::Buffer| -> B::Buffer {
        bytes = bytes.saturating_add(buf.len_bytes() as u64);
        buf
    };

    let experts = match w13_meta.dtype {
        StDtype::U8 => {
            // NVFP4 [1, 16]: U8 packed + F8_E4M3 block scales + per-expert F32 amax + >0 scalar
            let w13 = track(load_raw_shaped(
                dev,
                repo,
                &w13_name,
                StDtype::U8,
                &[e, inter2, d / 2],
            )?);
            let ws13 = track(load_raw_shaped(
                dev,
                repo,
                &format!("{p}.w13_weight_scale"),
                StDtype::F8_E4M3,
                &[e, inter2, d / 16],
            )?);
            let amax13 = track(load_f32_shaped(
                dev,
                repo,
                &[&format!("{p}.w13_weight_amax")],
                &[&[e]],
            )?);
            let denom13 =
                load_positive_f32_scalar(repo, &format!("{p}.w13_weight_outer_scale_denominator"))?;

            let w2 = track(load_raw_shaped(
                dev,
                repo,
                &w2_name,
                StDtype::U8,
                &[e, d, inter / 2],
            )?);
            let ws2 = track(load_raw_shaped(
                dev,
                repo,
                &format!("{p}.w2_weight_scale"),
                StDtype::F8_E4M3,
                &[e, d, inter / 16],
            )?);
            let amax2 = track(load_f32_shaped(
                dev,
                repo,
                &[&format!("{p}.w2_weight_amax")],
                &[&[e]],
            )?);
            let denom2 =
                load_positive_f32_scalar(repo, &format!("{p}.w2_weight_outer_scale_denominator"))?;
            ExpertWeights::Nvfp4 {
                w13,
                ws13,
                amax13,
                denom13,
                w2,
                ws2,
                amax2,
                denom2,
            }
        }
        StDtype::F8_E4M3 => {
            // MXFP8 [1, 32]: F8_E4M3 weights + U8 UE8M0 block scales
            let w13 = track(load_raw_shaped(
                dev,
                repo,
                &w13_name,
                StDtype::F8_E4M3,
                &[e, inter2, d],
            )?);
            let ws13 = track(load_raw_shaped(
                dev,
                repo,
                &format!("{p}.w13_weight_scale"),
                StDtype::U8,
                &[e, inter2, d / 32],
            )?);
            let w2 = track(load_raw_shaped(
                dev,
                repo,
                &w2_name,
                StDtype::F8_E4M3,
                &[e, d, inter],
            )?);
            let ws2 = track(load_raw_shaped(
                dev,
                repo,
                &format!("{p}.w2_weight_scale"),
                StDtype::U8,
                &[e, d, inter / 32],
            )?);
            ExpertWeights::Mxfp8 { w13, ws13, w2, ws2 }
        }
        other => {
            return Err(Inkling2Error::WeightFormat {
                name: w13_name,
                reason: format!(
                    "unsupported expert weight dtype {other:?} (expected U8 NVFP4 or F8_E4M3 \
                     MXFP8)"
                ),
            });
        }
    };
    Ok((experts, bytes))
}
