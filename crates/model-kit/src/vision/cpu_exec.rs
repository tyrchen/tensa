//! Pure-Rust safe CPU reference execution and 2D bilinear positional embedding interpolation
//! shared by [`super::VisionTower`] and [`super::VisionProjector`].
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::Backend;
use tensa_ops::{
    MRoPeParams, MRoPeSectionSpec, SharedLinearWeight, build_vit_2d_positions, mrope_bf16_cpu,
};

use super::{
    config::{VisionArchitecture, VisionNormKind, VisionProjectorActivation, VisionTowerConfig},
    preprocess::PreprocessedImages,
    weights::{
        PosEmbedTable, VisionLinear, VisionMlpWeights, VisionNormWeights, VisionProjectorWeights,
        VisionTowerWeights,
    },
};
use crate::error::{ModelKitError, Result};

/// Computes 4-tap bilinear (`align_corners=True`, border clamp) interpolation of a learned
/// `[base_side, base_side, hidden_size]` positional embedding table onto a packed batch of
/// `grid_thw` grids (matching SigLIP2 / Qwen3-VL conventions).
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub(crate) fn interpolate_pos_embed_bf16(
    table: &PosEmbedTable<impl Backend>,
    grid_thw: &[[usize; 3]],
    spatial_merge_size: usize,
    block_major: bool,
) -> Result<Vec<bf16>> {
    let side = table.base_side;
    let h_dim = table.hidden_size;
    let side_minus_1 = side.saturating_sub(1) as f32;
    let side_max = (side.saturating_sub(1)) as isize;
    let merge = spatial_merge_size.max(1);

    let axis_taps = |idx: usize, size: usize| -> ([usize; 2], [f32; 2]) {
        if size <= 1 || side <= 1 {
            return ([0, 0], [1.0, 0.0]);
        }
        let denom = (size - 1) as f32;
        let src = (idx as f32) * side_minus_1 / denom;
        let fl = src.floor();
        let fl_i = fl as isize;
        let t0 = fl_i.clamp(0, side_max) as usize;
        let t1 = (fl_i + 1).clamp(0, side_max) as usize;
        let w1 = (src - fl).clamp(0.0, 1.0);
        let w0 = 1.0 - w1;
        ([t0, t1], [w0, w1])
    };

    let mut total_patches = 0_usize;
    for &[t, gh, gw] in grid_thw {
        total_patches = total_patches
            .checked_add(t.saturating_mul(gh).saturating_mul(gw))
            .ok_or_else(|| ModelKitError::InvalidInput("pos_embed patch count overflow".into()))?;
    }
    let mut out = vec![bf16::ZERO; total_patches.saturating_mul(h_dim)];
    let mut cursor = 0_usize;

    let mut write_point = |row: usize, col: usize, gh: usize, gw: usize| {
        let (ht, hw) = axis_taps(row, gh);
        let (wt, ww) = axis_taps(col, gw);
        let idx00 = (ht[0] * side + wt[0]) * h_dim;
        let idx01 = (ht[0] * side + wt[1]) * h_dim;
        let idx10 = (ht[1] * side + wt[0]) * h_dim;
        let idx11 = (ht[1] * side + wt[1]) * h_dim;
        let w00 = hw[0] * ww[0];
        let w01 = hw[0] * ww[1];
        let w10 = hw[1] * ww[0];
        let w11 = hw[1] * ww[1];
        let dst = &mut out[cursor * h_dim..(cursor + 1) * h_dim];
        for d in 0..h_dim {
            let v = table.host_f32[idx00 + d] * w00
                + table.host_f32[idx01 + d] * w01
                + table.host_f32[idx10 + d] * w10
                + table.host_f32[idx11 + d] * w11;
            dst[d] = bf16::from_f32(v);
        }
        cursor += 1;
    };

    for &[t, gh, gw] in grid_thw {
        for _ in 0..t {
            if block_major && merge > 1 {
                let bh = gh / merge;
                let bw = gw / merge;
                for br in 0..bh {
                    for bc in 0..bw {
                        for ir in 0..merge {
                            for ic in 0..merge {
                                write_point(br * merge + ir, bc * merge + ic, gh, gw);
                            }
                        }
                    }
                }
            } else {
                for r in 0..gh {
                    for c in 0..gw {
                        write_point(r, c, gh, gw);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Pure-Rust CPU execution of a [`super::VisionTower`] forward pass over `PreprocessedImages`,
/// returning `[total_patches, hidden_size]` BF16 hidden states.
pub(crate) fn forward_vision_cpu<B: Backend>(
    dev: &B,
    cfg: &VisionTowerConfig,
    weights: &VisionTowerWeights<B>,
    input: &PreprocessedImages,
) -> Result<Vec<bf16>> {
    let n = input.total_patches;
    let h = cfg.hidden_size;
    let is_rms = cfg.norm.is_rmsnorm();
    let eps = cfg.norm.eps();

    let patch_in: Vec<f32> = input.patches_f32.iter().map(|&v| round_bf16(v)).collect();
    let mut state = linear_cpu(dev, &weights.patch_embed, &patch_in, n)?;

    if let Some(ref pe) = weights.pos_embed {
        let block_major =
            cfg.architecture == VisionArchitecture::QwenNaViT && cfg.spatial_merge_size > 1;
        let pe_bf16 =
            interpolate_pos_embed_bf16(pe, &input.grid_thw, cfg.spatial_merge_size, block_major)?;
        for (s, &p) in state.iter_mut().zip(&pe_bf16) {
            *s = round_bf16(*s + p.to_f32());
        }
    }

    if let Some(ref pn) = weights.pre_norm {
        apply_norm_cpu(dev, &mut state, n, h, pn, is_rms, eps)?;
    }

    let rope_info = if let Some(theta) = cfg.rope_theta {
        let (spec, merge) = match cfg.architecture {
            VisionArchitecture::QwenNaViT => (
                MRoPeSectionSpec::vit_2d(cfg.head_dim, theta),
                cfg.spatial_merge_size,
            ),
            VisionArchitecture::PixtralVit => {
                (MRoPeSectionSpec::pixtral_2d(cfg.head_dim, theta), 1)
            }
            VisionArchitecture::Siglip2 => (MRoPeSectionSpec::vit_2d(cfg.head_dim, theta), 1),
        };
        let pos_ids = build_vit_2d_positions(&input.grid_thw, merge)?;
        Some((spec, pos_ids))
    } else {
        None
    };

    for blk in &weights.blocks {
        let mut attn_in = state.clone();
        apply_norm_cpu(dev, &mut attn_in, n, h, &blk.norm1, is_rms, eps)?;

        let mut q = linear_cpu(dev, &blk.q_proj, &attn_in, n)?;
        let mut k = linear_cpu(dev, &blk.k_proj, &attn_in, n)?;
        let v = linear_cpu(dev, &blk.v_proj, &attn_in, n)?;

        if let Some((spec, ref pos_ids)) = rope_info {
            apply_mrope_cpu(
                &mut q,
                pos_ids,
                n,
                cfg.num_attention_heads,
                cfg.head_dim,
                spec,
            )?;
            apply_mrope_cpu(
                &mut k,
                pos_ids,
                n,
                cfg.num_attention_heads,
                cfg.head_dim,
                spec,
            )?;
        }

        let attn_out = varlen_bidir_attn_cpu(
            &q,
            &k,
            &v,
            &input.cu_seqlens,
            cfg.num_attention_heads,
            cfg.head_dim,
        );
        let proj = linear_cpu(dev, &blk.o_proj, &attn_out, n)?;
        for (s, p) in state.iter_mut().zip(&proj) {
            *s = round_bf16(*s + *p);
        }

        let mut mlp_in = state.clone();
        apply_norm_cpu(dev, &mut mlp_in, n, h, &blk.norm2, is_rms, eps)?;
        let mlp_out = match &blk.mlp {
            VisionMlpWeights::Gelu { fc1, fc2 } => {
                let mut mid = linear_cpu(dev, fc1, &mlp_in, n)?;
                for v in &mut mid {
                    *v = round_bf16(gelu_tanh(*v));
                }
                linear_cpu(dev, fc2, &mid, n)?
            }
            VisionMlpWeights::SwiGlu {
                gate_proj,
                up_proj,
                down_proj,
            } => {
                let mut g = linear_cpu(dev, gate_proj, &mlp_in, n)?;
                let u = linear_cpu(dev, up_proj, &mlp_in, n)?;
                for (gv, &uv) in g.iter_mut().zip(&u) {
                    *gv = round_bf16(silu(*gv) * uv);
                }
                linear_cpu(dev, down_proj, &g, n)?
            }
        };
        for (s, m) in state.iter_mut().zip(&mlp_out) {
            *s = round_bf16(*s + *m);
        }
    }

    if let Some(ref pn) = weights.post_norm {
        apply_norm_cpu(dev, &mut state, n, h, pn, is_rms, eps)?;
    }

    Ok(state.into_iter().map(bf16::from_f32).collect())
}

/// Pure-Rust CPU execution of [`super::VisionProjector`] mapping `[num_tokens, in_hidden]` BF16
/// vision features into `[out_tokens, out_hidden]` BF16 LLM embeddings.
pub(crate) fn forward_projector_cpu<B: Backend>(
    dev: &B,
    weights: &VisionProjectorWeights<B>,
    input_bf16: &[bf16],
    num_tokens: usize,
) -> Result<(Vec<bf16>, usize)> {
    let mut x: Vec<f32> = input_bf16.iter().map(|v| v.to_f32()).collect();
    let (out_f32, out_tokens) = match weights {
        VisionProjectorWeights::Linear { proj } => {
            (linear_cpu(dev, proj, &x, num_tokens)?, num_tokens)
        }
        VisionProjectorWeights::Mlp2Layer {
            fc1,
            fc2,
            activation,
        } => {
            let mut mid = linear_cpu(dev, fc1, &x, num_tokens)?;
            apply_proj_act_cpu(&mut mid, *activation);
            (linear_cpu(dev, fc2, &mid, num_tokens)?, num_tokens)
        }
        VisionProjectorWeights::SpatialMergeMlp {
            norm,
            norm_kind,
            post_shuffle_norm,
            fc1,
            fc2,
            spatial_merge_size,
            activation,
        } => {
            let m2 = spatial_merge_size * spatial_merge_size;
            if !num_tokens.is_multiple_of(m2) {
                return Err(ModelKitError::InvalidInput(format!(
                    "SpatialMergeMlp input tokens ({num_tokens}) not divisible by merge^2 ({m2})"
                )));
            }
            let merged_tokens = num_tokens / m2;
            let in_dim = fc1.weight.dims().1 / m2;
            if let Some(n) = norm {
                let is_rms = matches!(norm_kind, VisionNormKind::RmsNorm { .. });
                let eps = norm_kind.eps();
                if *post_shuffle_norm {
                    apply_norm_cpu(dev, &mut x, merged_tokens, in_dim * m2, n, is_rms, eps)?;
                } else {
                    apply_norm_cpu(dev, &mut x, num_tokens, in_dim, n, is_rms, eps)?;
                }
            }
            // Input patches are already in merge x merge block-major order, so [N, H] is
            // contiguous [N / m^2, H * m^2].
            let mut mid = linear_cpu(dev, fc1, &x, merged_tokens)?;
            apply_proj_act_cpu(&mut mid, *activation);
            (linear_cpu(dev, fc2, &mid, merged_tokens)?, merged_tokens)
        }
    };
    Ok((
        out_f32.into_iter().map(bf16::from_f32).collect(),
        out_tokens,
    ))
}

fn apply_proj_act_cpu(v: &mut [f32], act: VisionProjectorActivation) {
    match act {
        VisionProjectorActivation::Gelu => {
            for x in v {
                *x = round_bf16(gelu_tanh(*x));
            }
        }
        VisionProjectorActivation::Silu => {
            for x in v {
                *x = round_bf16(silu(*x));
            }
        }
    }
}

fn apply_mrope_cpu(
    x: &mut [f32],
    pos_ids: &[i32],
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    spec: MRoPeSectionSpec,
) -> Result<()> {
    let x_bf16: Vec<bf16> = x.iter().map(|&v| bf16::from_f32(v)).collect();
    let mut y_bf16 = vec![bf16::ZERO; x_bf16.len()];
    let params = MRoPeParams {
        num_tokens: u32::try_from(num_tokens)
            .map_err(|_| ModelKitError::InvalidInput("num_tokens exceeds u32".into()))?,
        num_heads: u32::try_from(num_heads)
            .map_err(|_| ModelKitError::InvalidConfig("num_heads exceeds u32".into()))?,
        head_dim: u32::try_from(head_dim)
            .map_err(|_| ModelKitError::InvalidConfig("head_dim exceeds u32".into()))?,
        section: [
            u32::try_from(spec.mrope_section[0]).unwrap_or(0),
            u32::try_from(spec.mrope_section[1]).unwrap_or(0),
            u32::try_from(spec.mrope_section[2]).unwrap_or(0),
        ],
        mode: spec.mode as u32,
        theta: spec.theta,
    };
    mrope_bf16_cpu(&x_bf16, pos_ids, &mut y_bf16, &params)?;
    for (dst, src) in x.iter_mut().zip(&y_bf16) {
        *dst = src.to_f32();
    }
    Ok(())
}

fn varlen_bidir_attn_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    cu_seqlens: &[u32],
    n_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let total_tokens = cu_seqlens.last().copied().unwrap_or(0) as usize;
    let hidden = n_heads * head_dim;
    let mut out = vec![0.0_f32; total_tokens * hidden];
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0_f32 / (head_dim as f32).sqrt();

    for win in cu_seqlens.windows(2) {
        let start = win[0] as usize;
        let end = win[1] as usize;
        let seg_len = end.saturating_sub(start);
        if seg_len == 0 {
            continue;
        }
        for head in 0..n_heads {
            let h_off = head * head_dim;
            let mut scores = vec![0.0_f32; seg_len];
            for qi in 0..seg_len {
                let q_row =
                    &q[(start + qi) * hidden + h_off..(start + qi) * hidden + h_off + head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for (ki, score) in scores.iter_mut().enumerate() {
                    let k_row =
                        &k[(start + ki) * hidden + h_off..(start + ki) * hidden + h_off + head_dim];
                    let mut dot = 0.0_f32;
                    for d in 0..head_dim {
                        dot = q_row[d].mul_add(k_row[d], dot);
                    }
                    let s = dot * scale;
                    *score = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                let inv_sum = 1.0 / sum_exp;
                let out_row = &mut out
                    [(start + qi) * hidden + h_off..(start + qi) * hidden + h_off + head_dim];
                for (ki, &w) in scores.iter().enumerate() {
                    let p = w * inv_sum;
                    let v_row =
                        &v[(start + ki) * hidden + h_off..(start + ki) * hidden + h_off + head_dim];
                    for d in 0..head_dim {
                        out_row[d] = p.mul_add(v_row[d], out_row[d]);
                    }
                }
                for val in out_row {
                    *val = round_bf16(*val);
                }
            }
        }
    }
    out
}

fn apply_norm_cpu<B: Backend>(
    dev: &B,
    state: &mut [f32],
    rows: usize,
    dim: usize,
    norm: &VisionNormWeights<B>,
    is_rmsnorm: bool,
    eps: f32,
) -> Result<()> {
    let w = read_bf16_buf(dev, &norm.weight, dim)?;
    let b = if norm.has_bias {
        Some(read_bf16_buf(dev, &norm.bias, dim)?)
    } else {
        None
    };
    #[allow(clippy::cast_precision_loss)]
    let d_f = dim as f32;
    for r in 0..rows {
        let row = &mut state[r * dim..(r + 1) * dim];
        let (mean, inv_std) = if is_rmsnorm {
            let mut sq = 0.0_f32;
            for &x in row.iter() {
                sq = x.mul_add(x, sq);
            }
            (0.0_f32, 1.0 / (sq / d_f + eps).sqrt())
        } else {
            let sum: f32 = row.iter().copied().sum();
            let mean = sum / d_f;
            let mut var = 0.0_f32;
            for &x in row.iter() {
                let d = x - mean;
                var = d.mul_add(d, var);
            }
            (mean, 1.0 / (var / d_f + eps).sqrt())
        };
        for j in 0..dim {
            let mut v = (row[j] - mean) * inv_std * w[j];
            if let Some(ref bias) = b {
                v += bias[j];
            }
            row[j] = round_bf16(v);
        }
    }
    Ok(())
}

fn linear_cpu<B: Backend>(
    dev: &B,
    proj: &VisionLinear<B>,
    x: &[f32],
    rows: usize,
) -> Result<Vec<f32>> {
    let (out_dim, in_dim) = proj.weight.dims();
    let w = read_linear_weight_f32(dev, &proj.weight)?;
    let bias = match &proj.bias {
        Some(b) => Some(read_bf16_buf(dev, b, out_dim)?),
        None => None,
    };
    let mut y = vec![0.0_f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let yr = &mut y[r * out_dim..(r + 1) * out_dim];
        for o in 0..out_dim {
            let wr = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0.0_f32;
            for k in 0..in_dim {
                acc = xr[k].mul_add(wr[k], acc);
            }
            if let Some(ref b) = bias {
                acc += b[o];
            }
            yr[o] = round_bf16(acc);
        }
    }
    Ok(y)
}

fn read_linear_weight_f32<B: Backend>(dev: &B, w: &SharedLinearWeight<B>) -> Result<Vec<f32>> {
    let (out_dim, in_dim) = w.dims();
    match w {
        SharedLinearWeight::Bf16 { buf, .. } => read_bf16_buf(dev, buf, out_dim * in_dim),
        _ => Err(ModelKitError::InvalidConfig(
            "CPU VisionTower reference path currently supports dense BF16 weights".to_owned(),
        )),
    }
}

pub(crate) fn read_bf16_buf<B: Backend>(
    dev: &B,
    buf: &B::Buffer,
    elems: usize,
) -> Result<Vec<f32>> {
    let mut bytes = vec![0_u8; elems.saturating_mul(2)];
    dev.read_device_bytes_at(buf, 0, &mut bytes)?;
    Ok(bf16_bytes_to_f32(&bytes))
}

pub(crate) fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    let (chunks, _) = bytes.as_chunks::<2>();
    let mut out = Vec::with_capacity(chunks.len());
    for &chunk in chunks {
        let bits = u16::from_le_bytes(chunk);
        out.push(bf16::from_bits(bits).to_f32());
    }
    out
}

#[inline]
fn round_bf16(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

#[inline]
fn gelu_tanh(g: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const K: f32 = 0.044_715;
    let inner = (K.mul_add(g * g * g, g) * SQRT_2_OVER_PI).clamp(-15.0, 15.0);
    0.5 * g * (1.0 + inner.tanh())
}

#[inline]
fn silu(g: f32) -> f32 {
    g / (1.0 + (-g).exp())
}
