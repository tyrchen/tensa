//! Safe CPU reference execution for [`super::BlueprintDecoderModel`] over [`UnifiedKvCache<B>`]
//! matching the BF16 GPU datapath (`exec.rs`) when `B` is `DeviceKind::Cpu`.
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::Backend;
use tensa_ops::{RuntimeLoraOverlay, SharedLinearWeight};

use super::{
    exec::host_softmax_topk,
    lora::{BlueprintLoraOverlay, LayerLoraOverlay},
    spec::{ChannelMixerSpec, DecoderBlueprint, MoeRouterSpec, PosEncodingSpec},
    weights::{BlueprintWeights, ChannelWeights, DenseFfnWeights, ProjWeight},
};
use crate::{
    error::{ModelKitError, Result},
    kv_cache::UnifiedKvCache,
    transformer::NormPlacement,
};

#[inline]
fn round_bf16(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

#[inline]
fn silu(x: f32) -> f32 {
    if x >= -80.0 {
        x / (1.0 + (-x).exp())
    } else {
        0.0
    }
}

#[inline]
fn gelu_tanh(g: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const K: f32 = 0.044_715;
    let inner = K.mul_add(g * g * g, g) * SQRT_2_OVER_PI;
    0.5 * g * (1.0 + inner.clamp(-15.0, 15.0).tanh())
}

fn read_bf16<B: Backend>(dev: &B, buf: &B::Buffer, elems: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0_u8; elems.saturating_mul(2)];
    dev.read_device_bytes_at(buf, 0, &mut raw)?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect())
}

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn rmsnorm_rows(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * dim];
    #[allow(clippy::cast_precision_loss)]
    let inv_d = 1.0 / (dim as f32);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mean_sq = xr.iter().map(|&v| v * v).sum::<f32>() * inv_d;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for c in 0..dim {
            out[r * dim + c] = round_bf16(xr[c] * inv * w[c]);
        }
    }
    out
}

fn linear_proj_cpu<B: Backend>(
    dev: &B,
    proj: &ProjWeight<B>,
    lora: Option<&RuntimeLoraOverlay<B>>,
    x: &[f32],
    m: usize,
) -> Result<Vec<f32>> {
    let (out_dim, in_dim) = proj.weight.dims();
    let w = match &proj.weight {
        SharedLinearWeight::Bf16 { buf, .. } => read_bf16(dev, buf, out_dim * in_dim)?,
        SharedLinearWeight::Quant(_)
        | SharedLinearWeight::Marlin(_)
        | SharedLinearWeight::BlockFp8 { .. }
        | SharedLinearWeight::NvFp4 { .. }
        | SharedLinearWeight::Gguf { .. } => {
            return Err(ModelKitError::InvalidInput(
                "CPU blueprint path expects BF16 weights (LoadTimeQuantBits::None)".to_owned(),
            ));
        }
    };
    let bias = match &proj.bias {
        Some(buf) => Some(read_bf16(dev, buf, out_dim)?),
        None => None,
    };
    let mut y = vec![0.0_f32; m * out_dim];
    for r in 0..m {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        for c in 0..out_dim {
            let wr = &w[c * in_dim..(c + 1) * in_dim];
            let mut sum = bias.as_ref().map_or(0.0, |b| b[c]);
            for (&xv, &wv) in xr.iter().zip(wr) {
                sum += xv * wv;
            }
            y[r * out_dim + c] = round_bf16(sum);
        }
    }
    if let Some(ov) = lora
        && ov.scale != 0.0
    {
        let a = read_bf16(dev, &ov.lora_a, ov.rank * in_dim)?;
        let b = read_bf16(dev, &ov.lora_b, out_dim * ov.rank)?;
        let mut low = vec![0.0_f32; m * ov.rank];
        for r in 0..m {
            let xr = &x[r * in_dim..(r + 1) * in_dim];
            for k in 0..ov.rank {
                let ar = &a[k * in_dim..(k + 1) * in_dim];
                let mut acc = 0.0_f32;
                for (&xv, &av) in xr.iter().zip(ar) {
                    acc += xv * av;
                }
                low[r * ov.rank + k] = acc * ov.scale;
            }
        }
        for r in 0..m {
            let lr = &low[r * ov.rank..(r + 1) * ov.rank];
            for c in 0..out_dim {
                let br = &b[c * ov.rank..(c + 1) * ov.rank];
                let mut delta = 0.0_f32;
                for (&lv, &bv) in lr.iter().zip(br) {
                    delta += lv * bv;
                }
                y[r * out_dim + c] = round_bf16(y[r * out_dim + c] + delta);
            }
        }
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
    for (gv, &uv) in g.iter_mut().zip(&u) {
        let act = if is_geglu { gelu_tanh(*gv) } else { silu(*gv) };
        *gv = round_bf16(act * uv);
    }
    linear_proj_cpu(
        dev,
        &ffn.down_proj,
        layer_lora.and_then(|l| l.down_proj.as_ref()),
        &g,
        m,
    )
}

#[allow(clippy::too_many_arguments)]
fn apply_rope_cpu(
    x: &mut [f32],
    m: usize,
    start_pos: usize,
    n_heads: usize,
    head_dim: usize,
    pos_spec: PosEncodingSpec,
) {
    let PosEncodingSpec::Rope {
        theta, interleaved, ..
    } = pos_spec;
    let rot_pairs = pos_spec.rotary_pairs(head_dim);
    let rot_dim = rot_pairs * 2;
    for t in 0..m {
        #[allow(clippy::cast_precision_loss)]
        let pos = (start_pos + t) as f32;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for p in 0..rot_pairs {
                #[allow(clippy::cast_precision_loss)]
                let freq = theta.powf(-((2 * p) as f32) / (rot_dim as f32));
                let (s, c) = (pos * freq).sin_cos();
                let (i0, i1) = if interleaved {
                    (base + 2 * p, base + 2 * p + 1)
                } else {
                    (base + p, base + rot_pairs + p)
                };
                let x0 = x[i0];
                let x1 = x[i1];
                x[i0] = round_bf16(x0 * c - x1 * s);
                x[i1] = round_bf16(x0 * s + x1 * c);
            }
        }
    }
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
        let in_norm_w = read_bf16(dev, &lw.input_norm, d)?;
        let normed = rmsnorm_rows(&state, &in_norm_w, m, d, eps);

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
            let qnw = read_bf16(dev, qn_buf, hd)?;
            let knw = read_bf16(dev, kn_buf, hd)?;
            q = rmsnorm_rows(&q, &qnw, m * n_heads, hd, eps);
            k = rmsnorm_rows(&k, &knw, m * n_kv, hd, eps);
        }

        apply_rope_cpu(&mut q, m, start_pos, n_heads, hd, layer_bp.pos_encoding);
        apply_rope_cpu(&mut k, m, start_pos, n_kv, hd, layer_bp.pos_encoding);

        // Write K/V rows into `UnifiedKvCache`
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
        for t in 0..m {
            let pos = start_pos + t;
            let lo = match layer_bp.token_mixer.window_size() {
                Some(win) => pos.saturating_add(1).saturating_sub(win),
                None => 0,
            };
            for h in 0..n_heads {
                let kvh = h / gqa_ratio;
                let q_base = (t * n_heads + h) * hd;
                let mut scores = Vec::with_capacity(pos - lo + 1);
                let mut max_s = f32::NEG_INFINITY;
                for s_pos in lo..=pos {
                    let slot = kv_cache.slot_for_pos(l_idx, s_pos)?;
                    let k_base = (slot * n_kv + kvh) * hd;
                    let mut dot = 0.0_f32;
                    for j in 0..hd {
                        dot += q[q_base + j] * k_all[k_base + j];
                    }
                    let sc = dot * scale;
                    max_s = max_s.max(sc);
                    scores.push((slot, sc));
                }
                let mut denom = 0.0_f32;
                for (_, sc) in &mut scores {
                    *sc = (*sc - max_s).exp();
                    denom += *sc;
                }
                let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                for j in 0..hd {
                    let mut acc = 0.0_f32;
                    for &(slot, w_s) in &scores {
                        let v_base = (slot * n_kv + kvh) * hd;
                        acc += w_s * inv * v_all[v_base + j];
                    }
                    attn_out[q_base + j] = round_bf16(acc);
                }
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
            let pan_w = read_bf16(dev, pan_buf, d)?;
            o_out = rmsnorm_rows(&o_out, &pan_w, m, d, eps);
        }
        for (s, o) in state.iter_mut().zip(&o_out) {
            *s = round_bf16(*s + *o);
        }

        let pre_ffn_w = read_bf16(dev, &lw.pre_ffn_norm, d)?;
        let ffn_in = rmsnorm_rows(&state, &pre_ffn_w, m, d, eps);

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
                let e = *num_experts;
                let k = *top_k;
                let ie = *expert_intermediate_size;
                let rg = read_bf16(dev, &moe_w.router_gate, e * d)?;
                let mut r_logits = vec![0.0_f32; m * e];
                for t in 0..m {
                    for ex in 0..e {
                        let mut sum = 0.0_f32;
                        for j in 0..d {
                            sum += ffn_in[t * d + j] * rg[ex * d + j];
                        }
                        r_logits[t * e + ex] = round_bf16(sum);
                    }
                }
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
                                .map(|ex| {
                                    let s = 1.0 / (1.0 + (-r_logits[t * e + ex]).exp());
                                    (ex, s)
                                })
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
                        let mut act = vec![0.0_f32; ie];
                        for (r, act_slot) in act.iter_mut().enumerate().take(ie) {
                            let gb = (ex * ie + r) * d;
                            let mut gs = 0.0_f32;
                            let mut us = 0.0_f32;
                            for j in 0..d {
                                gs += xt[j] * w_gate[gb + j];
                                us += xt[j] * w_up[gb + j];
                            }
                            *act_slot = round_bf16(silu(gs) * us);
                        }
                        for (c, acc_slot) in acc.iter_mut().enumerate().take(d) {
                            let db = (ex * d + c) * ie;
                            let mut ds = 0.0_f32;
                            for (r, &av) in act.iter().enumerate().take(ie) {
                                ds += av * w_down[db + r];
                            }
                            *acc_slot += wt * ds;
                        }
                    }
                    for c in 0..d {
                        out[t * d + c] = round_bf16(out[t * d + c] + acc[c]);
                    }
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
            let pfn_w = read_bf16(dev, pfn_buf, d)?;
            ffn_out = rmsnorm_rows(&ffn_out, &pfn_w, m, d, eps);
        }
        for (s, f) in state.iter_mut().zip(&ffn_out) {
            *s = round_bf16(*s + *f);
        }
    }

    let final_norm_w = read_bf16(dev, &weights.final_norm, d)?;
    let last_row = &state[(m - 1) * d..m * d];
    let normed_last = rmsnorm_rows(last_row, &final_norm_w, 1, d, bp.final_norm.eps());

    let head_w = match &weights.lm_head {
        Some(SharedLinearWeight::Bf16 { buf, .. }) => read_bf16(dev, buf, v_size * d)?,
        Some(_) => {
            return Err(ModelKitError::InvalidInput(
                "CPU blueprint path expects BF16 lm_head".to_owned(),
            ));
        }
        None => embed_tbl,
    };
    let mut logits = vec![0.0_f32; v_size];
    for c in 0..v_size {
        let wr = &head_w[c * d..(c + 1) * d];
        let mut sum = 0.0_f32;
        for (&xv, &wv) in normed_last.iter().zip(wr) {
            sum += xv * wv;
        }
        let mut val = round_bf16(sum);
        if let Some(cap) = bp.final_logit_softcap {
            val = round_bf16(cap * (val / cap).tanh());
        }
        logits[c] = val;
    }
    Ok(logits)
}
