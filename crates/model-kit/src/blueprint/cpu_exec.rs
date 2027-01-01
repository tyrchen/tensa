//! Safe CPU reference execution for [`super::BlueprintDecoderModel`] over [`UnifiedKvCache<B>`]
//! matching the BF16 GPU datapath (`exec.rs`) when `B` is `DeviceKind::Cpu`.
#![forbid(unsafe_code)]

use tensa_core::Backend;
use tensa_ops::{RuntimeLoraOverlay, SharedLinearWeight};

use super::{
    exec::host_softmax_topk,
    lora::{BlueprintLoraOverlay, LayerLoraOverlay},
    spec::{ChannelMixerSpec, DecoderBlueprint, MoeRouterSpec, PosEncodingSpec},
    weights::{BlueprintWeights, ChannelWeights, DenseFfnWeights, ProjWeight},
};
use crate::{
    cpu_ref::{
        add_residual_bf16_inplace, apply_gated_act_bf16_inplace, apply_rope_1d_bf16,
        f32_to_bf16_bytes, linear_bf16_cpu, matmul_nt_f32, matvec_nt_f32, read_bf16,
        rmsnorm_device_bf16, round_bf16, sdpa_head_bf16,
    },
    error::{ModelKitError, Result},
    kv_cache::UnifiedKvCache,
    transformer::NormPlacement,
};

fn linear_proj_cpu<B: Backend>(
    dev: &B,
    proj: &ProjWeight<B>,
    lora: Option<&RuntimeLoraOverlay<B>>,
    x: &[f32],
    m: usize,
) -> Result<Vec<f32>> {
    let (out_dim, in_dim) = proj.weight.dims();
    let mut y = linear_bf16_cpu(dev, &proj.weight, proj.bias.as_ref(), x, m, "blueprint")?;
    if let Some(ov) = lora
        && ov.scale != 0.0
    {
        let a = read_bf16(dev, &ov.lora_a, ov.rank * in_dim)?;
        let b = read_bf16(dev, &ov.lora_b, out_dim * ov.rank)?;
        let mut low = matmul_nt_f32(x, &a, None, m, in_dim, ov.rank, false);
        for v in &mut low {
            *v *= ov.scale;
        }
        let delta = matmul_nt_f32(&low, &b, None, m, ov.rank, out_dim, false);
        add_residual_bf16_inplace(&mut y, &delta);
    }
    Ok(y)
}

fn dense_ffn_cpu<B: Backend>(
    dev: &B,
    ffn: &DenseFfnWeights<B>,
    layer_lora: Option<&LayerLoraOverlay<B>>,
    x: &[f32],
    m: usize,
    is_geglu: bool,
) -> Result<Vec<f32>> {
    let mut g = linear_proj_cpu(
        dev,
        &ffn.gate_proj,
        layer_lora.and_then(|l| l.gate_proj.as_ref()),
        x,
        m,
    )?;
    let u = linear_proj_cpu(
        dev,
        &ffn.up_proj,
        layer_lora.and_then(|l| l.up_proj.as_ref()),
        x,
        m,
    )?;
    apply_gated_act_bf16_inplace(&mut g, &u, is_geglu);
    linear_proj_cpu(
        dev,
        &ffn.down_proj,
        layer_lora.and_then(|l| l.down_proj.as_ref()),
        &g,
        m,
    )
}

/// Runs prefill or single-token decode on a CPU backend, mutating `kv_cache` in-place and
/// returning the final-position FP32 logits `[vocab_size]`.
pub(crate) fn forward_cpu<B: Backend>(
    dev: &B,
    bp: &DecoderBlueprint,
    weights: &BlueprintWeights<B>,
    lora: Option<&BlueprintLoraOverlay<B>>,
    kv_cache: &mut UnifiedKvCache<B>,
    tokens: &[u32],
    start_pos: usize,
) -> Result<Vec<f32>> {
    let m = tokens.len();
    let d = bp.hidden_size;
    let v_size = bp.vocab_size;

    let embed_tbl = read_bf16(dev, &weights.embed_tokens, v_size * d)?;
    let mut state = vec![0.0_f32; m * d];
    for (t, &tok) in tokens.iter().enumerate() {
        let tid = (tok as usize).min(v_size.saturating_sub(1));
        for c in 0..d {
            state[t * d + c] = round_bf16(embed_tbl[tid * d + c] * bp.embed_scale);
        }
    }

    for (l_idx, (layer_bp, lw)) in bp.layers.iter().zip(&weights.layers).enumerate() {
        let eps = layer_bp.norm.eps();
        let normed = rmsnorm_device_bf16(dev, &state, &lw.input_norm, m, d, eps)?;

        let n_heads = layer_bp.token_mixer.num_heads();
        let n_kv = layer_bp.token_mixer.num_kv_heads();
        let hd = layer_bp.token_mixer.head_dim();
        let kv_dim = n_kv * hd;
        let gqa_ratio = n_heads / n_kv;

        let layer_lora = lora.and_then(|lo| lo.layer(l_idx));
        let mut q = linear_proj_cpu(
            dev,
            &lw.attn.q_proj,
            layer_lora.and_then(|l| l.q_proj.as_ref()),
            &normed,
            m,
        )?;
        let mut k = linear_proj_cpu(
            dev,
            &lw.attn.k_proj,
            layer_lora.and_then(|l| l.k_proj.as_ref()),
            &normed,
            m,
        )?;
        let v = linear_proj_cpu(
            dev,
            &lw.attn.v_proj,
            layer_lora.and_then(|l| l.v_proj.as_ref()),
            &normed,
            m,
        )?;

        if let (Some(qn_buf), Some(kn_buf)) = (&lw.attn.q_norm, &lw.attn.k_norm) {
            q = rmsnorm_device_bf16(dev, &q, qn_buf, m * n_heads, hd, eps)?;
            k = rmsnorm_device_bf16(dev, &k, kn_buf, m * n_kv, hd, eps)?;
        }

        let PosEncodingSpec::Rope {
            theta, interleaved, ..
        } = layer_bp.pos_encoding;
        let rot_pairs = layer_bp.pos_encoding.rotary_pairs(hd);
        apply_rope_1d_bf16(
            &mut q,
            m,
            start_pos,
            n_heads,
            hd,
            rot_pairs,
            theta,
            interleaved,
        );
        apply_rope_1d_bf16(
            &mut k,
            m,
            start_pos,
            n_kv,
            hd,
            rot_pairs,
            theta,
            interleaved,
        );

        for t in 0..m {
            let k_bytes = f32_to_bf16_bytes(&k[t * kv_dim..(t + 1) * kv_dim]);
            let v_bytes = f32_to_bf16_bytes(&v[t * kv_dim..(t + 1) * kv_dim]);
            kv_cache.write_row_bytes(dev, l_idx, start_pos + t, &k_bytes, &v_bytes)?;
        }

        let cap = kv_cache.layer_capacity(l_idx)?;
        let k_all = read_bf16(dev, kv_cache.layer_k(l_idx)?, cap * kv_dim)?;
        let v_all = read_bf16(dev, kv_cache.layer_v(l_idx)?, cap * kv_dim)?;
        let scale = layer_bp.token_mixer.attn_scale();

        let mut attn_out = vec![0.0_f32; m * n_heads * hd];
        let mut slots = Vec::new();
        for t in 0..m {
            let pos = start_pos + t;
            let lo = match layer_bp.token_mixer.window_size() {
                Some(win) => pos.saturating_add(1).saturating_sub(win),
                None => 0,
            };
            slots.clear();
            for s_pos in lo..=pos {
                slots.push(kv_cache.slot_for_pos(l_idx, s_pos)?);
            }
            for h in 0..n_heads {
                let qb = (t * n_heads + h) * hd;
                sdpa_head_bf16(
                    &q[qb..qb + hd],
                    &k_all,
                    &v_all,
                    kv_dim,
                    (h / gqa_ratio) * hd,
                    &slots,
                    scale,
                    &mut attn_out[qb..qb + hd],
                );
            }
        }

        let mut o_out = linear_proj_cpu(
            dev,
            &lw.attn.o_proj,
            layer_lora.and_then(|l| l.o_proj.as_ref()),
            &attn_out,
            m,
        )?;
        if layer_bp.norm_placement == NormPlacement::PreAndPostNorm
            && let Some(ref pan_buf) = lw.post_attn_norm
        {
            o_out = rmsnorm_device_bf16(dev, &o_out, pan_buf, m, d, eps)?;
        }
        add_residual_bf16_inplace(&mut state, &o_out);

        let ffn_in = rmsnorm_device_bf16(dev, &state, &lw.pre_ffn_norm, m, d, eps)?;

        let mut ffn_out = match (&layer_bp.channel_mixer, &lw.channel) {
            (ChannelMixerSpec::DenseSwiGlu { .. }, ChannelWeights::Dense(ffn)) => {
                dense_ffn_cpu(dev, ffn, layer_lora, &ffn_in, m, false)?
            }
            (ChannelMixerSpec::DenseGeGlu { .. }, ChannelWeights::Dense(ffn)) => {
                dense_ffn_cpu(dev, ffn, layer_lora, &ffn_in, m, true)?
            }
            (
                ChannelMixerSpec::SparseMoe {
                    num_experts,
                    top_k,
                    expert_intermediate_size,
                    router,
                    ..
                },
                ChannelWeights::SparseMoe(moe_w),
            ) => {
                let (e, k, ie) = (*num_experts, *top_k, *expert_intermediate_size);
                let rg = read_bf16(dev, &moe_w.router_gate, e * d)?;
                let r_logits = matmul_nt_f32(&ffn_in, &rg, None, m, d, e, true);
                let (topk_idx, topk_w) = match *router {
                    MoeRouterSpec::Softmax { norm_topk_prob } => {
                        host_softmax_topk(&r_logits, m, e, k, norm_topk_prob)
                    }
                    MoeRouterSpec::Sigmoid {
                        norm_topk_prob,
                        route_scale,
                        ..
                    } => {
                        let mut idxs = Vec::with_capacity(m * k);
                        let mut ws = Vec::with_capacity(m * k);
                        for t in 0..m {
                            let mut scored: Vec<(usize, f32)> = (0..e)
                                .map(|ex| (ex, 1.0 / (1.0 + (-r_logits[t * e + ex]).exp())))
                                .collect();
                            scored.sort_by(|(a, pa), (b, pb)| {
                                pb.total_cmp(pa).then_with(|| a.cmp(b))
                            });
                            let sum: f32 = scored[..k].iter().map(|(_, p)| *p).sum();
                            let mult = if norm_topk_prob && sum > 0.0 {
                                route_scale / sum
                            } else {
                                route_scale
                            };
                            for &(ex, p) in &scored[..k] {
                                idxs.push(u32::try_from(ex).unwrap_or(0));
                                ws.push(p * mult);
                            }
                        }
                        (idxs, ws)
                    }
                };

                let w_gate = read_bf16(dev, &moe_w.w_gate_bank, e * ie * d)?;
                let w_up = read_bf16(dev, &moe_w.w_up_bank, e * ie * d)?;
                let w_down = read_bf16(dev, &moe_w.w_down_bank, e * d * ie)?;

                let mut out = if let Some(ref sh) = moe_w.shared_expert {
                    dense_ffn_cpu(dev, sh, None, &ffn_in, m, false)?
                } else {
                    vec![0.0_f32; m * d]
                };

                for t in 0..m {
                    let xt = &ffn_in[t * d..(t + 1) * d];
                    let mut acc = vec![0.0_f32; d];
                    for slot in 0..k {
                        let ex = topk_idx[t * k + slot] as usize;
                        let wt = topk_w[t * k + slot];
                        let (g_off, d_off) = (ex * ie * d, ex * d * ie);
                        let mut act = matvec_nt_f32(xt, &w_gate[g_off..g_off + ie * d], d, ie);
                        let up = matvec_nt_f32(xt, &w_up[g_off..g_off + ie * d], d, ie);
                        apply_gated_act_bf16_inplace(&mut act, &up, false);
                        let down = matvec_nt_f32(&act, &w_down[d_off..d_off + d * ie], ie, d);
                        for (a, &dv) in acc.iter_mut().zip(&down) {
                            *a += wt * dv;
                        }
                    }
                    add_residual_bf16_inplace(&mut out[t * d..(t + 1) * d], &acc);
                }
                out
            }
            _ => {
                return Err(ModelKitError::InvalidConfig(
                    "channel mixer spec mismatch".to_owned(),
                ));
            }
        };

        if layer_bp.norm_placement == NormPlacement::PreAndPostNorm
            && let Some(ref pfn_buf) = lw.post_ffn_norm
        {
            ffn_out = rmsnorm_device_bf16(dev, &ffn_out, pfn_buf, m, d, eps)?;
        }
        add_residual_bf16_inplace(&mut state, &ffn_out);
    }

    let last_row = &state[(m - 1) * d..m * d];
    let normed_last = rmsnorm_device_bf16(
        dev,
        last_row,
        &weights.final_norm,
        1,
        d,
        bp.final_norm.eps(),
    )?;

    let head_w = match &weights.lm_head {
        Some(SharedLinearWeight::Bf16 { buf, .. }) => read_bf16(dev, buf, v_size * d)?,
        Some(_) => {
            return Err(ModelKitError::InvalidInput(
                "CPU blueprint path expects BF16 lm_head".to_owned(),
            ));
        }
        None => embed_tbl,
    };
    let mut logits = matmul_nt_f32(&normed_last, &head_w, None, 1, d, v_size, true);
    if let Some(cap) = bp.final_logit_softcap {
        for val in &mut logits {
            *val = round_bf16(cap * (*val / cap).tanh());
        }
    }
    Ok(logits)
}
