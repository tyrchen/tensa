//! Safe CPU reference execution, pooling, and cross-encoder classification head evaluation for
//! [`super::BidirectionalEncoder`].
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::Backend;
use tensa_ops::SharedLinearWeight;

use super::{
    config::{
        CrossEncoderScore, EncoderAttentionKind, EncoderConfig, EncoderMlpSpec,
        EncoderNormPlacement, PoolingMode, sigmoid,
    },
    weights::{
        CrossEncoderHeadWeights, EncoderMlpWeights, EncoderNormWeights, EncoderWeights,
        HeadActivation, LinearWithBias,
    },
};
use crate::error::{ModelKitError, Result};

/// Pure safe CPU reference execution over `B::Buffer` weights when `B` is a CPU backend.
pub(crate) fn forward_hidden_cpu<B: Backend>(
    dev: &B,
    cfg: &EncoderConfig,
    weights: &EncoderWeights<B>,
    token_ids: &[u32],
) -> Result<Vec<f32>> {
    let seq_len = token_ids.len();
    let h = cfg.hidden_size;
    let is_rms = cfg.norm.is_rmsnorm();
    let eps = cfg.norm.eps();

    let word_emb = read_bf16_buf(dev, &weights.word_embeddings, cfg.vocab_size * h)?;
    let mut state = vec![0.0_f32; seq_len * h];
    for (t, &tok) in token_ids.iter().enumerate() {
        let tid = (tok as usize).min(cfg.vocab_size.saturating_sub(1));
        state[t * h..(t + 1) * h].copy_from_slice(&word_emb[tid * h..(tid + 1) * h]);
    }
    if let Some(ref pos_buf) = weights.position_embeddings {
        let pos_emb = read_bf16_buf(dev, pos_buf, cfg.max_position_embeddings * h)?;
        let pos_ids = cfg.position_ids_for_tokens(token_ids);
        for (t, &pid) in pos_ids.iter().enumerate() {
            let p = (pid as usize).min(cfg.max_position_embeddings.saturating_sub(1));
            for d in 0..h {
                state[t * h + d] = round_bf16(state[t * h + d] + pos_emb[p * h + d]);
            }
        }
    }
    if let Some(ref tt_buf) = weights.token_type_zero {
        let tt0 = read_bf16_buf(dev, tt_buf, h)?;
        for t in 0..seq_len {
            for d in 0..h {
                state[t * h + d] = round_bf16(state[t * h + d] + tt0[d]);
            }
        }
    }
    if let Some(ref norm) = weights.embed_norm {
        apply_norm_cpu(dev, &mut state, seq_len, h, norm, is_rms, eps)?;
    }

    for (layer_cfg, lw) in cfg.layers.iter().zip(&weights.layers) {
        let mut attn_in = state.clone();
        if cfg.norm_placement == EncoderNormPlacement::PreNorm
            && let Some(ref norm) = lw.attn_norm
        {
            apply_norm_cpu(dev, &mut attn_in, seq_len, h, norm, is_rms, eps)?;
        }

        let mut q = linear_cpu(dev, &lw.q_proj, &attn_in, seq_len)?;
        let mut k = linear_cpu(dev, &lw.k_proj, &attn_in, seq_len)?;
        let v = linear_cpu(dev, &lw.v_proj, &attn_in, seq_len)?;

        if let Some(theta) = layer_cfg.rope_theta {
            apply_rope_1d_cpu(
                &mut q,
                seq_len,
                cfg.num_attention_heads,
                cfg.head_dim,
                theta,
            );
            apply_rope_1d_cpu(
                &mut k,
                seq_len,
                cfg.num_attention_heads,
                cfg.head_dim,
                theta,
            );
        }

        let attn_out = bidir_attn_cpu(
            &q,
            &k,
            &v,
            seq_len,
            cfg.num_attention_heads,
            cfg.head_dim,
            layer_cfg.attention_kind,
        );
        let proj = linear_cpu(dev, &lw.o_proj, &attn_out, seq_len)?;
        for (s, p) in state.iter_mut().zip(&proj) {
            *s = round_bf16(*s + *p);
        }
        if cfg.norm_placement == EncoderNormPlacement::PostNorm
            && let Some(ref norm) = lw.attn_norm
        {
            apply_norm_cpu(dev, &mut state, seq_len, h, norm, is_rms, eps)?;
        }

        let mut mlp_in = state.clone();
        if cfg.norm_placement == EncoderNormPlacement::PreNorm {
            apply_norm_cpu(dev, &mut mlp_in, seq_len, h, &lw.mlp_norm, is_rms, eps)?;
        }
        let mlp_out = match &lw.mlp {
            EncoderMlpWeights::Gelu { up_proj, down_proj } => {
                let mut mid = linear_cpu(dev, up_proj, &mlp_in, seq_len)?;
                for x in &mut mid {
                    *x = round_bf16(gelu_tanh(*x));
                }
                linear_cpu(dev, down_proj, &mid, seq_len)?
            }
            EncoderMlpWeights::Gated {
                gate_proj,
                up_proj,
                down_proj,
            } => {
                let mut g = linear_cpu(dev, gate_proj, &mlp_in, seq_len)?;
                let u = linear_cpu(dev, up_proj, &mlp_in, seq_len)?;
                for (gv, &uv) in g.iter_mut().zip(&u) {
                    let act = match cfg.mlp {
                        EncoderMlpSpec::GeGlu | EncoderMlpSpec::Gelu => gelu_tanh(*gv),
                        EncoderMlpSpec::SwiGlu => silu(*gv),
                    };
                    *gv = round_bf16(act * uv);
                }
                linear_cpu(dev, down_proj, &g, seq_len)?
            }
        };
        for (s, m) in state.iter_mut().zip(&mlp_out) {
            *s = round_bf16(*s + *m);
        }
        if cfg.norm_placement == EncoderNormPlacement::PostNorm {
            apply_norm_cpu(dev, &mut state, seq_len, h, &lw.mlp_norm, is_rms, eps)?;
        }
    }

    if let Some(ref final_norm) = weights.final_norm {
        apply_norm_cpu(dev, &mut state, seq_len, h, final_norm, is_rms, eps)?;
    }

    Ok(state)
}

/// Pools `[seq_len, hidden_size]` hidden states into a single `[hidden_size]` vector and
/// optionally L2-normalizes it.
pub(crate) fn pool_and_normalize(
    hidden: &[f32],
    seq_len: usize,
    hidden_size: usize,
    pooling: PoolingMode,
    l2_normalize: bool,
) -> Result<Vec<f32>> {
    if seq_len == 0 || hidden.len() < seq_len.saturating_mul(hidden_size) {
        return Err(ModelKitError::InvalidInput(
            "invalid hidden state slice for pooling".to_owned(),
        ));
    }
    let mut pooled = match pooling {
        PoolingMode::Cls => hidden[..hidden_size].to_vec(),
        PoolingMode::LastToken => {
            let start = (seq_len - 1) * hidden_size;
            hidden[start..start + hidden_size].to_vec()
        }
        PoolingMode::Mean => {
            let mut acc = vec![0.0_f32; hidden_size];
            for t in 0..seq_len {
                let row = &hidden[t * hidden_size..(t + 1) * hidden_size];
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a += v;
                }
            }
            #[allow(clippy::cast_precision_loss)]
            let inv = 1.0 / (seq_len as f32);
            for a in &mut acc {
                *a *= inv;
            }
            acc
        }
    };
    if l2_normalize {
        let norm_sq: f64 = pooled.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let norm = norm_sq.sqrt();
        if norm > 1e-12 {
            #[allow(clippy::cast_possible_truncation)]
            let inv = (1.0 / norm) as f32;
            for v in &mut pooled {
                *v *= inv;
            }
        }
    }
    Ok(pooled)
}

/// Evaluates the optional cross-encoder classification head on the pooled `[H]` vector.
pub(crate) fn eval_classifier_head(
    head: &CrossEncoderHeadWeights,
    pooled: &[f32],
) -> Result<CrossEncoderScore> {
    let h = head.hidden_size;
    if pooled.len() != h {
        return Err(ModelKitError::InvalidInput(format!(
            "pooled vector length {} != head hidden_size {h}",
            pooled.len()
        )));
    }
    let feat = if let Some(ref dw) = head.dense_weight {
        let mut out = vec![0.0_f32; h];
        for r in 0..h {
            let row = &dw[r * h..(r + 1) * h];
            let mut sum = head.dense_bias.as_ref().map_or(0.0, |b| b[r]);
            for (&w, &x) in row.iter().zip(pooled) {
                sum += w * x;
            }
            out[r] = match head.dense_act {
                HeadActivation::Tanh => sum.tanh(),
                HeadActivation::Gelu => gelu_tanh(sum),
            };
        }
        if let Some(ref nw) = head.head_norm_weight {
            let nb = head.head_norm_bias.as_deref();
            norm_row_inplace(&mut out, nw, nb, head.head_norm_is_rms, head.head_norm_eps);
        }
        out
    } else {
        pooled.to_vec()
    };

    let mut logits = vec![0.0_f32; head.num_labels];
    for c in 0..head.num_labels {
        let row = &head.out_weight[c * h..(c + 1) * h];
        let mut sum = head.out_bias.get(c).copied().unwrap_or(0.0);
        for (&w, &x) in row.iter().zip(&feat) {
            sum += w * x;
        }
        logits[c] = sum;
    }

    let raw_logit = if head.num_labels == 1 {
        logits[0]
    } else if head.num_labels >= 2 {
        logits[1] - logits[0]
    } else {
        return Err(ModelKitError::InvalidConfig(
            "cross-encoder classifier head has 0 labels".to_owned(),
        ));
    };
    Ok(CrossEncoderScore {
        raw_logit,
        sigmoid: sigmoid(raw_logit),
    })
}

pub(crate) fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c).to_f32())
        .collect()
}

#[inline]
fn round_bf16(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

#[inline]
fn gelu_tanh(g: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const K: f32 = 0.044_715;
    let inner = K.mul_add(g * g * g, g) * SQRT_2_OVER_PI;
    0.5 * g * (1.0 + inner.clamp(-15.0, 15.0).tanh())
}

#[inline]
fn silu(x: f32) -> f32 {
    if x >= -80.0 {
        x / (1.0 + (-x).exp())
    } else {
        0.0
    }
}

fn read_bf16_buf<B: Backend>(dev: &B, buf: &B::Buffer, elems: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0_u8; elems.saturating_mul(2)];
    dev.read_device_bytes_at(buf, 0, &mut raw)?;
    Ok(bf16_bytes_to_f32(&raw))
}

fn norm_row_inplace(row: &mut [f32], w: &[f32], b: Option<&[f32]>, is_rms: bool, eps: f32) {
    #[allow(clippy::cast_precision_loss)]
    let n = row.len() as f32;
    if is_rms {
        let mean_sq = row.iter().map(|&v| v * v).sum::<f32>() / n;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for (i, v) in row.iter_mut().enumerate() {
            let bias = b.map_or(0.0, |bv| bv[i]);
            *v = *v * inv * w[i] + bias;
        }
    } else {
        let mean = row.iter().sum::<f32>() / n;
        let var = row
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / n;
        let inv = 1.0 / (var + eps).sqrt();
        for (i, v) in row.iter_mut().enumerate() {
            let bias = b.map_or(0.0, |bv| bv[i]);
            *v = (*v - mean) * inv * w[i] + bias;
        }
    }
}

fn apply_norm_cpu<B: Backend>(
    dev: &B,
    state: &mut [f32],
    seq_len: usize,
    h: usize,
    norm: &EncoderNormWeights<B>,
    is_rms: bool,
    eps: f32,
) -> Result<()> {
    let w = read_bf16_buf(dev, &norm.weight, h)?;
    let b = read_bf16_buf(dev, &norm.bias, h)?;
    for t in 0..seq_len {
        let row = &mut state[t * h..(t + 1) * h];
        norm_row_inplace(row, &w, Some(&b), is_rms, eps);
        for v in row.iter_mut() {
            *v = round_bf16(*v);
        }
    }
    Ok(())
}

fn linear_cpu<B: Backend>(
    dev: &B,
    proj: &LinearWithBias<B>,
    x: &[f32],
    m: usize,
) -> Result<Vec<f32>> {
    let (out_dim, in_dim) = proj.weight.dims();
    let w = match &proj.weight {
        SharedLinearWeight::Bf16 { buf, .. } => read_bf16_buf(dev, buf, out_dim * in_dim)?,
        SharedLinearWeight::Quant(_)
        | SharedLinearWeight::Marlin(_)
        | SharedLinearWeight::BlockFp8 { .. }
        | SharedLinearWeight::NvFp4 { .. }
        | SharedLinearWeight::Gguf { .. } => {
            return Err(ModelKitError::InvalidInput(
                "CPU reference encoder expects BF16 weights (LoadTimeQuantBits::None)".to_owned(),
            ));
        }
    };
    let bias = match &proj.bias {
        Some(buf) => Some(read_bf16_buf(dev, buf, out_dim)?),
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
    Ok(y)
}

fn apply_rope_1d_cpu(x: &mut [f32], seq_len: usize, n_heads: usize, head_dim: usize, theta: f32) {
    let half = head_dim / 2;
    for t in 0..seq_len {
        #[allow(clippy::cast_precision_loss)]
        let pos = t as f32;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for p in 0..half {
                #[allow(clippy::cast_precision_loss)]
                let freq = theta.powf(-((2 * p) as f32) / (head_dim as f32));
                let (s, c) = (pos * freq).sin_cos();
                let x0 = x[base + p];
                let x1 = x[base + half + p];
                x[base + p] = round_bf16(x0 * c - x1 * s);
                x[base + half + p] = round_bf16(x0 * s + x1 * c);
            }
        }
    }
}

fn bidir_attn_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    kind: EncoderAttentionKind,
) -> Vec<f32> {
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0 / (head_dim as f32).sqrt();
    let h_total = n_heads * head_dim;
    let mut out = vec![0.0_f32; seq_len * h_total];
    for t in 0..seq_len {
        let (lo, hi) = match kind {
            EncoderAttentionKind::Global => (0, seq_len - 1),
            EncoderAttentionKind::SlidingWindow { window_size } => {
                let r = window_size / 2;
                (t.saturating_sub(r), t.saturating_add(r).min(seq_len - 1))
            }
        };
        for head in 0..n_heads {
            let q_base = (t * n_heads + head) * head_dim;
            let mut max_s = f32::NEG_INFINITY;
            let mut scores = Vec::with_capacity(hi - lo + 1);
            for s in lo..=hi {
                let k_base = (s * n_heads + head) * head_dim;
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot += q[q_base + d] * k[k_base + d];
                }
                let sc = dot * scale;
                max_s = max_s.max(sc);
                scores.push(sc);
            }
            let mut denom = 0.0_f32;
            for sc in &mut scores {
                *sc = (*sc - max_s).exp();
                denom += *sc;
            }
            let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            for d in 0..head_dim {
                let mut acc = 0.0_f32;
                for (idx, s) in (lo..=hi).enumerate() {
                    let v_base = (s * n_heads + head) * head_dim;
                    acc += scores[idx] * inv * v[v_base + d];
                }
                out[q_base + d] = round_bf16(acc);
            }
        }
    }
    out
}
