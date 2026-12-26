//! Safetensors loading helpers for [`crate::weights::OfficialMixedWeights`].

use half::bf16;
use safetensors::Dtype as StDtype;
use tensa_core::{Backend, DeviceBuffer, SafetensorsRepo};

use crate::{
    config::Inkling2TextConfig,
    error::{Inkling2Error, Result},
    weights::ExpertWeights,
};

pub(crate) fn resolve_name<'a>(repo: &SafetensorsRepo, candidates: &[&'a str]) -> Result<&'a str> {
    for &name in candidates {
        if repo.meta(name).is_some() {
            return Ok(name);
        }
    }
    Err(Inkling2Error::WeightFormat {
        name: candidates.join(" | "),
        reason: "tensor not found in safetensors repository".to_owned(),
    })
}

pub(crate) fn load_raw_bytes<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    name: &str,
) -> Result<B::Buffer> {
    let (_, buf) = repo.load_buffer(dev, name)?;
    Ok(buf)
}

pub(crate) fn load_f32_buf<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    candidates: &[&str],
) -> Result<B::Buffer> {
    let name = resolve_name(repo, candidates)?;
    Ok(repo.load_f32_buffer(dev, name)?)
}

pub(crate) fn load_bf16_buf<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    candidates: &[&str],
) -> Result<B::Buffer> {
    let name = resolve_name(repo, candidates)?;
    Ok(repo.load_bf16_converting(dev, name)?)
}

pub(crate) fn load_rel_proj_transposed_bf16<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    candidates: &[&str],
    d_rel: usize,
    rel_extent: usize,
) -> Result<B::Buffer> {
    let name = resolve_name(repo, candidates)?;
    let vals = repo.load_f32_vec(name)?;
    if vals.len() != d_rel * rel_extent {
        return Err(Inkling2Error::WeightFormat {
            name: name.to_owned(),
            reason: format!(
                "expected {} elements ({d_rel}x{rel_extent}), got {}",
                d_rel * rel_extent,
                vals.len()
            ),
        });
    }
    // Transpose [d_rel, rel_extent] -> [rel_extent, d_rel] for contiguous distance lookups.
    let mut out = vec![bf16::ZERO; d_rel * rel_extent];
    for r in 0..d_rel {
        for d in 0..rel_extent {
            if let (Some(&v), Some(dst)) =
                (vals.get(r * rel_extent + d), out.get_mut(d * d_rel + r))
            {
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
        let all = repo.load_f32_vec(name)?;
        if all.len() != core_len * 4 * d {
            return Err(Inkling2Error::WeightFormat {
                name: name.to_owned(),
                reason: format!("expected {} floats, got {}", core_len * 4 * d, all.len()),
            });
        }
        for r in 0..core_len {
            let slice = &all[r * 4 * d..(r + 1) * 4 * d];
            let buf = dev.device_buffer_from_slice(slice)?;
            bytes = bytes.saturating_add(buf.len_bytes() as u64);
            out.push(buf);
        }
        return Ok((out, bytes));
    }

    // 2. Official Inkling-2-Mini split format: middle_cycle_cross_pass_queries    [2 * core_len, D]
    //    -> (q, mlp) middle_cycle_cross_pass_kv_queries [2 * core_len, D] -> (k, v)
    let q_mlp = repo.load_f32_vec("model.llm.middle_cycle_cross_pass_queries")?;
    let k_v = repo.load_f32_vec("model.llm.middle_cycle_cross_pass_kv_queries")?;
    if q_mlp.len() != 2 * core_len * d || k_v.len() != 2 * core_len * d {
        return Err(Inkling2Error::WeightFormat {
            name: "model.llm.middle_cycle_cross_pass_*_queries".to_owned(),
            reason: format!(
                "unexpected lengths q_mlp={}, k_v={} (expected {})",
                q_mlp.len(),
                k_v.len(),
                2 * core_len * d
            ),
        });
    }
    for r in 0..core_len {
        let mut packed = Vec::with_capacity(4 * d);
        packed.extend_from_slice(&q_mlp[(2 * r) * d..(2 * r + 1) * d]); // q
        packed.extend_from_slice(&k_v[(2 * r) * d..(2 * r + 1) * d]); // k
        packed.extend_from_slice(&k_v[(2 * r + 1) * d..(2 * r + 2) * d]); // v
        packed.extend_from_slice(&q_mlp[(2 * r + 1) * d..(2 * r + 2) * d]); // mlp
        let buf = dev.device_buffer_from_slice(&packed)?;
        bytes = bytes.saturating_add(buf.len_bytes() as u64);
        out.push(buf);
    }
    Ok((out, bytes))
}

pub(crate) fn load_layer_experts<B: Backend>(
    dev: &B,
    repo: &SafetensorsRepo,
    layer_idx: usize,
) -> Result<(ExpertWeights<B>, u64)> {
    let p = format!("model.llm.layers.{layer_idx}.mlp.experts");
    let w13_name = format!("{p}.w13_weight");
    let w2_name = format!("{p}.w2_weight");
    let w13_meta = repo
        .meta(&w13_name)
        .ok_or_else(|| Inkling2Error::WeightFormat {
            name: w13_name.clone(),
            reason: "missing expert w13_weight".to_owned(),
        })?;

    let mut bytes = 0u64;
    let mut track = |buf: B::Buffer| -> B::Buffer {
        bytes = bytes.saturating_add(buf.len_bytes() as u64);
        buf
    };

    let experts = match w13_meta.dtype {
        StDtype::U8 => {
            // NVFP4 [1, 16] with F8_E4M3 block scales + per-expert F32 amax + scalar denominator
            let w13 = track(load_raw_bytes(dev, repo, &w13_name)?);
            let ws13 = track(load_raw_bytes(dev, repo, &format!("{p}.w13_weight_scale"))?);
            let amax13 = track(load_f32_buf(dev, repo, &[&format!("{p}.w13_weight_amax")])?);
            let denom13 =
                repo.load_f32_scalar(&format!("{p}.w13_weight_outer_scale_denominator"))?;
            let w2 = track(load_raw_bytes(dev, repo, &w2_name)?);
            let ws2 = track(load_raw_bytes(dev, repo, &format!("{p}.w2_weight_scale"))?);
            let amax2 = track(load_f32_buf(dev, repo, &[&format!("{p}.w2_weight_amax")])?);
            let denom2 = repo.load_f32_scalar(&format!("{p}.w2_weight_outer_scale_denominator"))?;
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
            // MXFP8 [1, 32] with UE8M0 block scales
            let w13 = track(load_raw_bytes(dev, repo, &w13_name)?);
            let ws13 = track(load_raw_bytes(dev, repo, &format!("{p}.w13_weight_scale"))?);
            let w2 = track(load_raw_bytes(dev, repo, &w2_name)?);
            let ws2 = track(load_raw_bytes(dev, repo, &format!("{p}.w2_weight_scale"))?);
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
