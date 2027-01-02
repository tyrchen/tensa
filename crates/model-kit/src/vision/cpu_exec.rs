//! Pure-Rust safe CPU reference execution and 2D bilinear positional embedding interpolation
//! shared by [`super::VisionTower`] and [`super::VisionProjector`].
#![forbid(unsafe_code)]

use half::bf16;
use tensa_core::Backend;
use tensa_ops::{MRoPeParams, MRoPeSectionSpec, build_vit_2d_positions, mrope_bf16_cpu};

use super::{
    config::{VisionArchitecture, VisionNormKind, VisionProjectorActivation, VisionTowerConfig},
    preprocess::PreprocessedImages,
    weights::{
        PosEmbedTable, VisionLinear, VisionMlpWeights, VisionNormWeights, VisionProjectorWeights,
        VisionTowerWeights,
    },
};
pub(crate) use crate::cpu_ref::read_bf16 as read_bf16_buf;
use crate::{
    cpu_ref::{
        add_residual_bf16_inplace, apply_device_norm_bf16, apply_gated_act_bf16_inplace,
        gelu_bf16_inplace, gelu_tanh, linear_bf16_cpu, round_bf16, sdpa_head_bf16, silu,
    },
    error::{ModelKitError, Result},
};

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
        let src = (idx as f32) * side_minus_1 / ((size - 1) as f32);
        let fl = src.floor();
        let fl_i = fl as isize;
        let t0 = fl_i.clamp(0, side_max) as usize;
        let t1 = (fl_i + 1).clamp(0, side_max) as usize;
        let w1 = (src - fl).clamp(0.0, 1.0);
        ([t0, t1], [1.0 - w1, w1])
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
        let (w00, w01, w10, w11) = (hw[0] * ww[0], hw[0] * ww[1], hw[1] * ww[0], hw[1] * ww[1]);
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
                for br in 0..(gh / merge) {
                    for bc in 0..(gw / merge) {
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
        add_residual_bf16_inplace(&mut state, &proj);

        let mut mlp_in = state.clone();
        apply_norm_cpu(dev, &mut mlp_in, n, h, &blk.norm2, is_rms, eps)?;
        let mlp_out = match &blk.mlp {
            VisionMlpWeights::Gelu { fc1, fc2 } => {
                let mut mid = linear_cpu(dev, fc1, &mlp_in, n)?;
                gelu_bf16_inplace(&mut mid);
                linear_cpu(dev, fc2, &mid, n)?
            }
            VisionMlpWeights::SwiGlu {
                gate_proj,
                up_proj,
                down_proj,
            } => {
                let mut g = linear_cpu(dev, gate_proj, &mlp_in, n)?;
                let u = linear_cpu(dev, up_proj, &mlp_in, n)?;
                apply_gated_act_bf16_inplace(&mut g, &u, false);
                linear_cpu(dev, down_proj, &g, n)?
            }
        };
        add_residual_bf16_inplace(&mut state, &mlp_out);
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
                let (rows, dim) = if *post_shuffle_norm {
                    (merged_tokens, in_dim * m2)
                } else {
                    (num_tokens, in_dim)
                };
                apply_norm_cpu(dev, &mut x, rows, dim, n, is_rms, eps)?;
            }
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
    let f = match act {
        VisionProjectorActivation::Gelu => gelu_tanh,
        VisionProjectorActivation::Silu => silu,
    };
    for x in v {
        *x = round_bf16(f(*x));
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
    let mut slots = Vec::new();
    for win in cu_seqlens.windows(2) {
        let (start, end) = (win[0] as usize, win[1] as usize);
        if end <= start {
            continue;
        }
        slots.clear();
        slots.extend(start..end);
        for qi in start..end {
            for head in 0..n_heads {
                let qb = qi * hidden + head * head_dim;
                sdpa_head_bf16(
                    &q[qb..qb + head_dim],
                    k,
                    v,
                    hidden,
                    head * head_dim,
                    &slots,
                    scale,
                    &mut out[qb..qb + head_dim],
                );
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
    apply_device_norm_bf16(
        dev,
        state,
        rows,
        dim,
        &norm.weight,
        norm.has_bias.then_some(&norm.bias),
        is_rmsnorm,
        eps,
    )
}

fn linear_cpu<B: Backend>(
    dev: &B,
    proj: &VisionLinear<B>,
    x: &[f32],
    rows: usize,
) -> Result<Vec<f32>> {
    linear_bf16_cpu(
        dev,
        &proj.weight,
        proj.bias.as_ref(),
        x,
        rows,
        "VisionTower",
    )
}
