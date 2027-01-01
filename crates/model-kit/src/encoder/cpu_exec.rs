//! Safe CPU reference execution, pooling, and cross-encoder classification head evaluation for
//! [`super::BidirectionalEncoder`].
#![forbid(unsafe_code)]

use tensa_core::Backend;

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
pub(crate) use crate::cpu_ref::bf16_bytes_to_f32;
use crate::{
    cpu_ref::{
        add_residual_bf16_inplace, apply_device_norm_bf16, apply_gated_act_bf16_inplace,
        apply_rope_1d_bf16, gelu_bf16_inplace, gelu_tanh, linear_bf16_cpu, matmul_nt_f32,
        norm_row_inplace, read_bf16, sdpa_head_bf16,
    },
    error::{ModelKitError, Result},
};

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

    let word_emb = read_bf16(dev, &weights.word_embeddings, cfg.vocab_size * h)?;
    let mut state = vec![0.0_f32; seq_len * h];
    for (t, &tok) in token_ids.iter().enumerate() {
        let tid = (tok as usize).min(cfg.vocab_size.saturating_sub(1));
        state[t * h..(t + 1) * h].copy_from_slice(&word_emb[tid * h..(tid + 1) * h]);
    }
    if let Some(ref pos_buf) = weights.position_embeddings {
        let pos_emb = read_bf16(dev, pos_buf, cfg.max_position_embeddings * h)?;
        let pos_ids = cfg.position_ids_for_tokens(token_ids);
        for (t, &pid) in pos_ids.iter().enumerate() {
            let p = (pid as usize).min(cfg.max_position_embeddings.saturating_sub(1));
            add_residual_bf16_inplace(&mut state[t * h..(t + 1) * h], &pos_emb[p * h..(p + 1) * h]);
        }
    }
    if let Some(ref tt_buf) = weights.token_type_zero {
        let tt0 = read_bf16(dev, tt_buf, h)?;
        for t in 0..seq_len {
            add_residual_bf16_inplace(&mut state[t * h..(t + 1) * h], &tt0);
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
            let half = cfg.head_dim / 2;
            apply_rope_1d_bf16(
                &mut q,
                seq_len,
                0,
                cfg.num_attention_heads,
                cfg.head_dim,
                half,
                theta,
                false,
            );
            apply_rope_1d_bf16(
                &mut k,
                seq_len,
                0,
                cfg.num_attention_heads,
                cfg.head_dim,
                half,
                theta,
                false,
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
        add_residual_bf16_inplace(&mut state, &proj);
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
                gelu_bf16_inplace(&mut mid);
                linear_cpu(dev, down_proj, &mid, seq_len)?
            }
            EncoderMlpWeights::Gated {
                gate_proj,
                up_proj,
                down_proj,
            } => {
                let mut g = linear_cpu(dev, gate_proj, &mlp_in, seq_len)?;
                let u = linear_cpu(dev, up_proj, &mlp_in, seq_len)?;
                let is_geglu = !matches!(cfg.mlp, EncoderMlpSpec::SwiGlu);
                apply_gated_act_bf16_inplace(&mut g, &u, is_geglu);
                linear_cpu(dev, down_proj, &g, seq_len)?
            }
        };
        add_residual_bf16_inplace(&mut state, &mlp_out);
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
                for (a, &v) in acc
                    .iter_mut()
                    .zip(&hidden[t * hidden_size..(t + 1) * hidden_size])
                {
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
        let norm = pooled
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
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
        let mut out = matmul_nt_f32(pooled, dw, head.dense_bias.as_deref(), 1, h, h, false);
        for v in &mut out {
            *v = match head.dense_act {
                HeadActivation::Tanh => v.tanh(),
                HeadActivation::Gelu => gelu_tanh(*v),
            };
        }
        if let Some(ref nw) = head.head_norm_weight {
            norm_row_inplace(
                &mut out,
                nw,
                head.head_norm_bias.as_deref(),
                head.head_norm_is_rms,
                head.head_norm_eps,
            );
        }
        out
    } else {
        pooled.to_vec()
    };

    let logits = matmul_nt_f32(
        &feat,
        &head.out_weight,
        Some(&head.out_bias),
        1,
        h,
        head.num_labels,
        false,
    );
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

fn apply_norm_cpu<B: Backend>(
    dev: &B,
    state: &mut [f32],
    seq_len: usize,
    h: usize,
    norm: &EncoderNormWeights<B>,
    is_rms: bool,
    eps: f32,
) -> Result<()> {
    apply_device_norm_bf16(
        dev,
        state,
        seq_len,
        h,
        &norm.weight,
        Some(&norm.bias),
        is_rms,
        eps,
    )
}

fn linear_cpu<B: Backend>(
    dev: &B,
    proj: &LinearWithBias<B>,
    x: &[f32],
    m: usize,
) -> Result<Vec<f32>> {
    linear_bf16_cpu(
        dev,
        &proj.weight,
        proj.bias.as_ref(),
        x,
        m,
        "reference encoder",
    )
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
    let mut slots = Vec::with_capacity(seq_len);
    for t in 0..seq_len {
        let (lo, hi) = match kind {
            EncoderAttentionKind::Global => (0, seq_len - 1),
            EncoderAttentionKind::SlidingWindow { window_size } => {
                let r = window_size / 2;
                (t.saturating_sub(r), t.saturating_add(r).min(seq_len - 1))
            }
        };
        slots.clear();
        slots.extend(lo..=hi);
        for head in 0..n_heads {
            let qb = (t * n_heads + head) * head_dim;
            sdpa_head_bf16(
                &q[qb..qb + head_dim],
                k,
                v,
                h_total,
                head * head_dim,
                &slots,
                scale,
                &mut out[qb..qb + head_dim],
            );
        }
    }
    out
}
