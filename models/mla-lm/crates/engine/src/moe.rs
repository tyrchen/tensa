//! Dense SwiGLU and DeepSeekMoE (Softmax & Sigmoid + bias routing, stacked BF16 / 3D GGUF /
//! per-expert Block-FP8) forward helpers for [`crate::MlaLmModel`] (`clade:RFC-176`,
//! `clade:DES-604`).
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{MoeFusedRouterParams, MoeSigmoidRouterParams, SwiGluMoeParams};

use crate::{
    config::{MlaLmConfig, ScoringFunc},
    error::{MlaLmError, Result},
    model::MlaScratch,
    ops::MlaLmOps,
    weights::{DenseSwiGlu, MlaLinear, MlaRoutedExperts},
};

pub(crate) fn encode_dense_swiglu<B: Backend>(
    ops: &MlaLmOps<B>,
    scratch: &MlaScratch<B>,
    batch: &mut B::Batch,
    mlp: &DenseSwiGlu<B>,
    out: B::View<'_>,
    t: usize,
    inter: usize,
) -> Result<()> {
    mlp.gate_proj
        .encode_matmul(ops, batch, scratch.norm.view(), scratch.mlp_gate.view(), t)?;
    mlp.up_proj
        .encode_matmul(ops, batch, scratch.norm.view(), scratch.mlp_up.view(), t)?;
    batch.barrier()?;
    ops.bf16.swiglu_bf16(
        batch,
        scratch.mlp_gate.view(),
        scratch.mlp_up.view(),
        scratch.mlp_act.view(),
        t * inter,
    )?;
    batch.barrier()?;
    mlp.down_proj
        .encode_matmul(ops, batch, scratch.mlp_act.view(), out, t)?;
    batch.barrier()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_layer<B: Backend>(
    dev: &B,
    ops: &MlaLmOps<B>,
    cfg: &MlaLmConfig,
    scratch: &mut MlaScratch<B>,
    mut batch: B::Batch,
    router_weight: &MlaLinear<B>,
    bias: Option<&B::Buffer>,
    routed: &MlaRoutedExperts<B>,
    shared: Option<&DenseSwiGlu<B>>,
    t: usize,
) -> Result<B::Batch> {
    let d = cfg.hidden_size;
    let e_cnt = cfg.n_routed_experts;
    let top_k = cfg.num_experts_per_tok;
    let moe_inter = cfg.moe_intermediate_size;
    let shared_inter = cfg.effective_shared_intermediate_size();

    if let Some(sh) = shared {
        encode_dense_swiglu(
            ops,
            scratch,
            &mut batch,
            sh,
            scratch.shared_out.view(),
            t,
            shared_inter,
        )?;
    }

    let mut host_routing: Option<(Vec<u32>, Vec<f32>)> = None;
    match cfg.scoring_func {
        ScoringFunc::Sigmoid => {
            if let Some(gate_w_bf16) = router_weight.as_bf16_buffer() {
                ops.router.linear_sigmoid_bias_topk_bf16(
                    &mut batch,
                    scratch.norm.view(),
                    gate_w_bf16.view(),
                    bias.map(DeviceBuffer::view),
                    scratch.moe_topk_idx.view(),
                    scratch.moe_topk_w.view(),
                    MoeFusedRouterParams {
                        num_tokens: t as u32,
                        hidden_dim: d as u32,
                        num_experts: e_cnt as u32,
                        top_k: top_k as u32,
                        n_group: cfg.n_group as u32,
                        topk_group: cfg.topk_group as u32,
                        has_bias: u32::from(bias.is_some()),
                        norm_topk_prob: u32::from(cfg.norm_topk_prob),
                        route_scale: cfg.routed_scaling_factor,
                        norm_eps: 1e-20,
                        pad0: 0,
                        pad1: 0,
                    },
                )?;
            } else {
                router_weight.encode_matmul(
                    ops,
                    &mut batch,
                    scratch.norm.view(),
                    scratch.moe_router_logits.view(),
                    t,
                )?;
                batch.barrier()?;
                ops.router.sigmoid_bias_topk_bf16(
                    &mut batch,
                    scratch.moe_router_logits.view(),
                    bias.map(DeviceBuffer::view),
                    scratch.moe_topk_idx.view(),
                    scratch.moe_topk_w.view(),
                    MoeSigmoidRouterParams {
                        num_tokens: t as u32,
                        num_experts: e_cnt as u32,
                        top_k: top_k as u32,
                        n_group: cfg.n_group as u32,
                        topk_group: cfg.topk_group as u32,
                        has_bias: u32::from(bias.is_some()),
                        norm_topk_prob: u32::from(cfg.norm_topk_prob),
                        route_scale: cfg.routed_scaling_factor,
                        norm_eps: 1e-20,
                        pad0: 0,
                        pad1: 0,
                        pad2: 0,
                    },
                )?;
            }
            batch.barrier()?;
        }
        ScoringFunc::Softmax => {
            router_weight.encode_matmul(
                ops,
                &mut batch,
                scratch.norm.view(),
                scratch.moe_router_logits.view(),
                t,
            )?;
            batch.commit_and_wait()?;

            let logits_bf16 = read_device_bf16s(dev, &scratch.moe_router_logits, t * e_cnt)?;
            let bias_vals = match bias {
                Some(b_buf) => Some(read_device_f32s(dev, b_buf, e_cnt)?),
                None => None,
            };
            let (idx, wt) = route_softmax_topk(
                &logits_bf16,
                bias_vals.as_deref(),
                t,
                e_cnt,
                top_k,
                cfg.n_group,
                cfg.topk_group,
                cfg.norm_topk_prob,
                cfg.routed_scaling_factor,
            );
            dev.write_device_slice(&mut scratch.moe_topk_idx, &idx)?;
            dev.write_device_slice(&mut scratch.moe_topk_w, &wt)?;
            host_routing = Some((idx, wt));
            batch = dev.begin_batch()?;
        }
    }

    match routed {
        MlaRoutedExperts::StackedBf16 {
            w_gate,
            w_up,
            w_down,
        } => {
            let moe_p = SwiGluMoeParams {
                num_tokens: t as u32,
                hidden_dim: d as u32,
                inter_dim: moe_inter as u32,
                num_experts: e_cnt as u32,
                top_k: top_k as u32,
                group_size: 64,
                add_shared: u32::from(shared.is_some()),
                pad0: 0,
            };
            ops.swiglu_moe.forward_bf16(
                &mut batch,
                scratch.norm.view(),
                scratch.moe_topk_idx.view(),
                scratch.moe_topk_w.view(),
                w_gate.view(),
                w_up.view(),
                w_down.view(),
                scratch.moe_act.view(),
                shared.map(|_| scratch.shared_out.view()),
                scratch.ffn_out.view(),
                moe_p,
            )?;
            batch.barrier()?;
            ops.bf16.add_scaled_bf16(
                &mut batch,
                scratch.hidden.view(),
                scratch.ffn_out.view(),
                scratch.hidden.view(),
                1.0,
                t * d,
            )?;
            batch.barrier()?;
        }
        MlaRoutedExperts::Gguf3d {
            w_gate,
            w_up,
            w_down,
        } => {
            ops.gguf_moe.moe_gate_up_swiglu_bf16(
                &mut batch,
                scratch.norm.view(),
                scratch.moe_topk_idx.view(),
                w_gate.as_view(),
                w_up.as_view(),
                scratch.moe_act.view(),
                t,
                top_k,
            )?;
            batch.barrier()?;
            ops.gguf_moe.moe_down_weighted_sum_bf16(
                &mut batch,
                scratch.moe_act.view(),
                scratch.moe_topk_idx.view(),
                scratch.moe_topk_w.view(),
                w_down.as_view(),
                scratch.ffn_out.view(),
                t,
                top_k,
            )?;
            batch.barrier()?;
            if shared.is_some() {
                ops.bf16.add_scaled_bf16(
                    &mut batch,
                    scratch.ffn_out.view(),
                    scratch.shared_out.view(),
                    scratch.ffn_out.view(),
                    1.0,
                    t * d,
                )?;
                batch.barrier()?;
            }
            ops.bf16.add_scaled_bf16(
                &mut batch,
                scratch.hidden.view(),
                scratch.ffn_out.view(),
                scratch.hidden.view(),
                1.0,
                t * d,
            )?;
            batch.barrier()?;
        }
        MlaRoutedExperts::PerExpert(experts) => {
            let (topk_idx, topk_w) = match host_routing {
                Some(pair) => pair,
                None => {
                    batch.commit_and_wait()?;
                    let idx = read_device_u32s(dev, &scratch.moe_topk_idx, t * top_k)?;
                    let wt = read_device_f32s(dev, &scratch.moe_topk_w, t * top_k)?;
                    batch = dev.begin_batch()?;
                    (idx, wt)
                }
            };
            let row_bytes = d
                .checked_mul(2)
                .ok_or_else(|| MlaLmError::InvalidInput("row byte size overflow".into()))?;
            for ti in 0..t {
                let off = ti
                    .checked_mul(row_bytes)
                    .ok_or_else(|| MlaLmError::InvalidInput("row offset overflow".into()))?;
                for ks in 0..top_k {
                    let e_id = topk_idx[ti * top_k + ks] as usize;
                    let wt = topk_w[ti * top_k + ks];
                    if e_id >= experts.len() || wt == 0.0 {
                        continue;
                    }
                    let exp = &experts[e_id];
                    let x_tok = scratch.norm.slice(off, row_bytes)?;
                    exp.gate_proj.encode_matmul(
                        ops,
                        &mut batch,
                        x_tok,
                        scratch.mlp_gate.view(),
                        1,
                    )?;
                    let x_tok_up = scratch.norm.slice(off, row_bytes)?;
                    exp.up_proj.encode_matmul(
                        ops,
                        &mut batch,
                        x_tok_up,
                        scratch.mlp_up.view(),
                        1,
                    )?;
                    batch.barrier()?;
                    ops.bf16.swiglu_bf16(
                        &mut batch,
                        scratch.mlp_gate.view(),
                        scratch.mlp_up.view(),
                        scratch.mlp_act.view(),
                        moe_inter,
                    )?;
                    batch.barrier()?;
                    exp.down_proj.encode_matmul(
                        ops,
                        &mut batch,
                        scratch.mlp_act.view(),
                        scratch.ffn_out.view(),
                        1,
                    )?;
                    batch.barrier()?;
                    let h_tok_in = scratch.hidden.slice(off, row_bytes)?;
                    let h_tok_out = scratch.hidden.slice(off, row_bytes)?;
                    ops.bf16.add_scaled_bf16(
                        &mut batch,
                        h_tok_in,
                        scratch.ffn_out.view(),
                        h_tok_out,
                        wt,
                        d,
                    )?;
                    batch.barrier()?;
                }
            }
            if shared.is_some() {
                ops.bf16.add_scaled_bf16(
                    &mut batch,
                    scratch.hidden.view(),
                    scratch.shared_out.view(),
                    scratch.hidden.view(),
                    1.0,
                    t * d,
                )?;
                batch.barrier()?;
            }
        }
    }
    Ok(batch)
}

pub(crate) fn read_device_f32s<B: Backend>(
    dev: &B,
    buf: &B::Buffer,
    count: usize,
) -> Result<Vec<f32>> {
    let byte_len = count
        .checked_mul(4)
        .ok_or_else(|| MlaLmError::InvalidInput("f32 readback length overflow".to_owned()))?;
    let mut raw = vec![0_u8; byte_len];
    dev.read_device_bytes_at(buf, 0, &mut raw)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

pub(crate) fn read_device_u32s<B: Backend>(
    dev: &B,
    buf: &B::Buffer,
    count: usize,
) -> Result<Vec<u32>> {
    let byte_len = count
        .checked_mul(4)
        .ok_or_else(|| MlaLmError::InvalidInput("u32 readback length overflow".to_owned()))?;
    let mut raw = vec![0_u8; byte_len];
    dev.read_device_bytes_at(buf, 0, &mut raw)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect())
}

pub(crate) fn read_device_bf16s<B: Backend>(
    dev: &B,
    buf: &B::Buffer,
    count: usize,
) -> Result<Vec<bf16>> {
    let byte_len = count
        .checked_mul(2)
        .ok_or_else(|| MlaLmError::InvalidInput("bf16 readback length overflow".to_owned()))?;
    let mut raw = vec![0_u8; byte_len];
    dev.read_device_bytes_at(buf, 0, &mut raw)?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c))
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn route_softmax_topk(
    logits_bf16: &[bf16],
    bias: Option<&[f32]>,
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
) -> (Vec<u32>, Vec<f32>) {
    let mut topk_idx = vec![0_u32; num_tokens * top_k];
    let mut topk_w = vec![0.0_f32; num_tokens * top_k];

    for t in 0..num_tokens {
        let row = &logits_bf16[t * num_experts..(t + 1) * num_experts];
        let mut mx = f32::NEG_INFINITY;
        let mut raw = vec![0.0_f32; num_experts];
        for (i, &v) in row.iter().enumerate() {
            let f = f32::from_bits(u32::from(v.to_bits()) << 16);
            raw[i] = f;
            mx = mx.max(f);
        }
        let mut probs = vec![0.0_f32; num_experts];
        let mut sum = 0.0_f32;
        for i in 0..num_experts {
            let ex = (raw[i] - mx).exp();
            probs[i] = ex;
            sum += ex;
        }
        let inv_sum = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        let mut scores = vec![0.0_f32; num_experts];
        for i in 0..num_experts {
            probs[i] *= inv_sum;
            scores[i] = bias.map_or(probs[i], |b| probs[i] + b[i]);
        }

        if n_group > 1 && topk_group < n_group {
            let g_size = num_experts / n_group;
            let mut g_scores = vec![f32::NEG_INFINITY; n_group];
            for (g, gs) in g_scores.iter_mut().enumerate() {
                let mut m = f32::NEG_INFINITY;
                for &v in &scores[g * g_size..(g + 1) * g_size] {
                    m = m.max(v);
                }
                *gs = m;
            }
            let mut allowed = vec![false; n_group];
            for _ in 0..topk_group {
                let mut best_g = None;
                let mut best_v = f32::NEG_INFINITY;
                for (g, &v) in g_scores.iter().enumerate() {
                    if !allowed[g] && v > best_v {
                        best_v = v;
                        best_g = Some(g);
                    }
                }
                if let Some(g) = best_g {
                    allowed[g] = true;
                }
            }
            for (e, s) in scores.iter_mut().enumerate() {
                if !allowed[e / g_size] {
                    *s = f32::NEG_INFINITY;
                }
            }
        }

        let mut w_sum = 0.0_f32;
        for slot in 0..top_k {
            let mut best_e = 0_usize;
            let mut best_v = f32::NEG_INFINITY;
            for (e, &v) in scores.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_e = e;
                }
            }
            topk_idx[t * top_k + slot] = best_e as u32;
            topk_w[t * top_k + slot] = probs[best_e];
            w_sum += probs[best_e];
            scores[best_e] = f32::NEG_INFINITY;
        }

        let mult = if norm_topk_prob && w_sum > 0.0 {
            routed_scaling_factor / (w_sum + 1e-20)
        } else {
            routed_scaling_factor
        };
        for slot in 0..top_k {
            topk_w[t * top_k + slot] *= mult;
        }
    }

    (topk_idx, topk_w)
}
