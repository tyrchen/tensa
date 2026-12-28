//! Zero-Sync Differentiable Super-Op Bridges for Gemma 4, Nemotron-H (Mamba-2), and Qwen4
//! (Gated DeltaNet / Hyper-Connections / QSA) (`clade:DES-545` §2.3 #7, §4.4; `clade:PLAN-125`
//! PR-5.1 & PR-5.2).
#![forbid(unsafe_code)]

use std::sync::Arc;

use tensa_core::{CommandList, DType};
use tensa_ops::{
    AxialRope2dParams, ClampActParams, GdnTrainParams, HcMixTrainParams, MAMBA2_BWD_CHUNK_MAX,
    Mamba2ConvTrainParams, Mamba2GatedNormTrainParams, Mamba2SsdTrainParams, PartialRopeParams,
    QsaSparseAttnParams, SharedGdnBwdOps, SharedGemma4BwdOps, SharedMamba2BwdOps, TrainBackend,
};
use tensa_tensor::{Device, Layout, PrimBackend, Tensor};

use crate::{
    context::is_grad_enabled,
    error::{AutogradError, Result},
    variable::{GradNode, Variable},
};

fn alloc_zeroed<B: PrimBackend>(
    dev: &Device<B>,
    dims: &[usize],
    dtype: DType,
) -> Result<Tensor<B>> {
    let numel: usize = dims.iter().product();
    let pb = Arc::new(
        dev.allocator()
            .alloc_zeroed(numel * dtype.byte_size(), dev.placement())?,
    );
    Ok(Tensor::from_storage(
        dev.clone(),
        pb,
        Layout::contiguous(dims.to_vec()),
        dtype,
    )?)
}

fn cast_var<B: PrimBackend>(t: Tensor<B>, target: DType) -> Result<Variable<B>> {
    Ok(Variable::constant(if t.dtype() == target {
        t
    } else {
        t.to_dtype(target)?
    }))
}

// ================================================================================================
// Gemma 4: Partial RoPE (head_dim <= 512), 2D Axial RoPE, Clamped Activation
// ================================================================================================

/// Applies Gemma 4 proportional Partial RoPE to `x: [B, H, S, D]` (`D <= 512`).
///
/// # Errors
/// Propagates shape or backend execution errors.
#[allow(clippy::cast_possible_truncation)]
pub fn partial_rope<B: PrimBackend + TrainBackend>(
    ops: Arc<SharedGemma4BwdOps<B>>,
    x: &Variable<B>,
    rotary_dim: usize,
    pos_offset: usize,
    rope_theta: f32,
) -> Result<Variable<B>> {
    if x.rank() != 4 {
        return Err(AutogradError::InvalidGrad(
            "partial_rope expects 4D tensor [B, H, S, D]".to_owned(),
        ));
    }
    let dims = x.dims();
    let (bs, nh, s, d) = (dims[0], dims[1], dims[2], dims[3]);
    let p = PartialRopeParams {
        num_seqs: bs as u32,
        num_heads: nh as u32,
        seq_len: s as u32,
        head_dim: d as u32,
        rotary_dim: rotary_dim as u32,
        pos_offset: pos_offset as u32,
        rope_theta,
        _pad0: 0,
    };
    let dev = x.device();
    let x_dt = x.dtype();
    let x_f32 = x.data().to_dtype(DType::F32)?.contiguous()?;
    let y_f32 = alloc_zeroed(dev, dims, DType::F32)?;

    let ops_f = Arc::clone(&ops);
    dev.enqueue_custom(&[&x_f32], &[&y_f32], move |batch, r, w| {
        ops_f.partial_rope_fwd(batch, r[0], w[0], p)?;
        Ok(())
    })?;

    let out = if x_dt == DType::F32 {
        y_f32
    } else {
        y_f32.to_dtype(x_dt)?
    };
    let gnode = (is_grad_enabled() && x.requires_grad()).then(|| {
        let dims_vec = dims.to_vec();
        Arc::new(GradNode::new(
            "Gemma4PartialRope",
            vec![x.clone()],
            move |g: &Variable<B>| {
                let gd = g.device();
                let dy = g.data().to_dtype(DType::F32)?.contiguous()?;
                let dx = alloc_zeroed(gd, &dims_vec, DType::F32)?;
                let ops_b = Arc::clone(&ops);
                gd.enqueue_custom(&[&dy], &[&dx], move |batch, r, w| {
                    ops_b.partial_rope_bwd(batch, r[0], w[0], p)?;
                    Ok(())
                })?;
                Ok(vec![Some(cast_var(dx, x_dt)?)])
            },
        ))
    });
    Ok(Variable::from_op(out, gnode))
}

/// Applies Gemma 4 VisionTower 2D Axial RoPE to `x: [B, H, N, D]` using `pos_x, pos_y: [N]`.
///
/// # Errors
/// Propagates shape or backend execution errors.
#[allow(clippy::cast_possible_truncation)]
pub fn axial_rope_2d<B: PrimBackend + TrainBackend>(
    ops: Arc<SharedGemma4BwdOps<B>>,
    x: &Variable<B>,
    pos_x: &Tensor<B>,
    pos_y: &Tensor<B>,
    rope_theta: f32,
) -> Result<Variable<B>> {
    if x.rank() != 4 || pos_x.rank() != 1 || pos_y.rank() != 1 {
        return Err(AutogradError::InvalidGrad(
            "axial_rope_2d expects x [B, H, N, D] and 1D pos_x/pos_y [N]".to_owned(),
        ));
    }
    let dims = x.dims();
    let (bs, nh, np, d) = (dims[0], dims[1], dims[2], dims[3]);
    if pos_x.dims()[0] != np || pos_y.dims()[0] != np {
        return Err(AutogradError::InvalidGrad(
            "axial_rope_2d pos_x/pos_y length must match num_patches".to_owned(),
        ));
    }
    let p = AxialRope2dParams {
        batch: bs as u32,
        num_heads: nh as u32,
        num_patches: np as u32,
        head_dim: d as u32,
        rope_theta,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let dev = x.device();
    let x_dt = x.dtype();
    let x_f32 = x.data().to_dtype(DType::F32)?.contiguous()?;
    let px_f32 = pos_x.to_dtype(DType::F32)?.contiguous()?;
    let py_f32 = pos_y.to_dtype(DType::F32)?.contiguous()?;
    let y_f32 = alloc_zeroed(dev, dims, DType::F32)?;

    let ops_f = Arc::clone(&ops);
    dev.enqueue_custom(
        &[&x_f32, &px_f32, &py_f32],
        &[&y_f32],
        move |batch, r, w| {
            ops_f.axial_rope_2d_fwd(batch, r[0], r[1], r[2], w[0], p)?;
            Ok(())
        },
    )?;

    let out = if x_dt == DType::F32 {
        y_f32
    } else {
        y_f32.to_dtype(x_dt)?
    };
    let gnode = (is_grad_enabled() && x.requires_grad()).then(|| {
        let dims_vec = dims.to_vec();
        Arc::new(GradNode::new(
            "Gemma4AxialRope2d",
            vec![x.clone()],
            move |g: &Variable<B>| {
                let gd = g.device();
                let dy = g.data().to_dtype(DType::F32)?.contiguous()?;
                let dx = alloc_zeroed(gd, &dims_vec, DType::F32)?;
                let ops_b = Arc::clone(&ops);
                gd.enqueue_custom(&[&dy, &px_f32, &py_f32], &[&dx], move |batch, r, w| {
                    ops_b.axial_rope_2d_bwd(batch, r[0], r[1], r[2], w[0], p)?;
                    Ok(())
                })?;
                Ok(vec![Some(cast_var(dx, x_dt)?)])
            },
        ))
    });
    Ok(Variable::from_op(out, gnode))
}

/// Differentiable range clamp `y = clamp(x, min_val, max_val)` for Gemma 4 VisionTower Clipped
/// Linear layers.
///
/// # Errors
/// Propagates execution errors.
#[allow(clippy::cast_possible_truncation)]
pub fn clamp_act<B: PrimBackend + TrainBackend>(
    ops: Arc<SharedGemma4BwdOps<B>>,
    x: &Variable<B>,
    min_val: f32,
    max_val: f32,
) -> Result<Variable<B>> {
    if !min_val.is_finite() || !max_val.is_finite() || min_val > max_val {
        return Err(AutogradError::InvalidGrad(format!(
            "clamp_act invalid bounds [{min_val}, {max_val}]"
        )));
    }
    let dev = x.device();
    let x_dt = x.dtype();
    let dims = x.dims().to_vec();
    let x_f32 = x.data().to_dtype(DType::F32)?.contiguous()?;
    let y_f32 = alloc_zeroed(dev, &dims, DType::F32)?;
    let p = ClampActParams {
        count: x.numel() as u32,
        min_val,
        max_val,
        _pad0: 0,
    };
    let ops_f = Arc::clone(&ops);
    dev.enqueue_custom(&[&x_f32], &[&y_f32], move |batch, r, w| {
        ops_f.clamp_act_fwd(batch, r[0], w[0], p)?;
        Ok(())
    })?;
    let out = if x_dt == DType::F32 {
        y_f32
    } else {
        y_f32.to_dtype(x_dt)?
    };
    let gnode = (is_grad_enabled() && x.requires_grad()).then(|| {
        Arc::new(GradNode::new(
            "Gemma4ClampAct",
            vec![x.clone()],
            move |g: &Variable<B>| {
                let gd = g.device();
                let dy = g.data().to_dtype(DType::F32)?.contiguous()?;
                let dx = alloc_zeroed(gd, &dims, DType::F32)?;
                let ops_b = Arc::clone(&ops);
                gd.enqueue_custom(&[&x_f32, &dy], &[&dx], move |batch, r, w| {
                    ops_b.clamp_act_bwd(batch, r[0], r[1], w[0], p)?;
                    Ok(())
                })?;
                Ok(vec![Some(cast_var(dx, x_dt)?)])
            },
        ))
    });
    Ok(Variable::from_op(out, gnode))
}

// ================================================================================================
// Nemotron-H / Mamba-2: Causal Depthwise Conv1d+SiLU, Chunked SSD, Grouped RMSNorm Gated
// ================================================================================================

/// Differentiable Mamba-2 causal depthwise Conv1d + optional bias + SiLU.
///
/// Shapes: `x: [B, T, C]`, `w: [C, K]`, `bias: Option<[C]>`.
///
/// # Errors
/// Propagates shape or execution errors.
#[allow(clippy::cast_possible_truncation)]
pub fn mamba2_conv1d_silu<B: PrimBackend + TrainBackend>(
    ops: Arc<SharedMamba2BwdOps<B>>,
    x: &Variable<B>,
    w: &Variable<B>,
    bias: Option<&Variable<B>>,
) -> Result<Variable<B>> {
    if x.rank() != 3 || w.rank() != 2 || w.dims()[0] != x.dims()[2] {
        return Err(AutogradError::InvalidGrad(
            "mamba2_conv1d_silu expects x [B, T, C] and w [C, K]".to_owned(),
        ));
    }
    let (bs, t_len, ch, k_sz) = (x.dims()[0], x.dims()[1], x.dims()[2], w.dims()[1]);
    if let Some(b_var) = bias
        && b_var.dims() != [ch]
    {
        return Err(AutogradError::InvalidGrad(format!(
            "mamba2_conv1d_silu bias shape {:?} != [{ch}]",
            b_var.dims()
        )));
    }
    let p = Mamba2ConvTrainParams {
        batch: bs as u32,
        seq_len: t_len as u32,
        channels: ch as u32,
        kernel_size: k_sz as u32,
        has_bias: u32::from(bias.is_some()),
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    let dev = x.device();
    let x_dt = x.dtype();
    let w_dt = w.dtype();
    let b_dt = bias.map(Variable::dtype);

    let x_f32 = x.data().to_dtype(DType::F32)?.contiguous()?;
    let w_f32 = w.data().to_dtype(DType::F32)?.contiguous()?;
    let b_f32 = match bias {
        Some(bv) => bv.data().to_dtype(DType::F32)?.contiguous()?,
        None => alloc_zeroed(dev, &[1], DType::F32)?,
    };
    let pre_silu = alloc_zeroed(dev, &[bs, t_len, ch], DType::F32)?;
    let out_f32 = alloc_zeroed(dev, &[bs, t_len, ch], DType::F32)?;

    let ops_f = Arc::clone(&ops);
    dev.enqueue_custom(
        &[&x_f32, &w_f32, &b_f32],
        &[&pre_silu, &out_f32],
        move |batch, r, ww| {
            ops_f.conv1d_silu_fwd(batch, r[0], r[1], r[2], ww[0], ww[1], p)?;
            Ok(())
        },
    )?;

    let out = if x_dt == DType::F32 {
        out_f32
    } else {
        out_f32.to_dtype(x_dt)?
    };
    let needs_grad = is_grad_enabled()
        && (x.requires_grad() || w.requires_grad() || bias.is_some_and(Variable::requires_grad));
    let gnode = needs_grad.then(|| {
        let mut parents = vec![x.clone(), w.clone()];
        if let Some(bv) = bias {
            parents.push(bv.clone());
        }
        Arc::new(GradNode::new(
            "Mamba2Conv1dSilu",
            parents,
            move |g: &Variable<B>| {
                let gd = g.device();
                let dy = g.data().to_dtype(DType::F32)?.contiguous()?;
                let d_pre = alloc_zeroed(gd, &[bs, t_len, ch], DType::F32)?;
                let dx = alloc_zeroed(gd, &[bs, t_len, ch], DType::F32)?;
                let dw = alloc_zeroed(gd, &[ch, k_sz], DType::F32)?;
                let db = alloc_zeroed(gd, &[if b_dt.is_some() { ch } else { 1 }], DType::F32)?;
                let ops_b = Arc::clone(&ops);
                gd.enqueue_custom(
                    &[&pre_silu, &dy, &x_f32, &w_f32],
                    &[&d_pre, &dx, &dw, &db],
                    move |batch, r, ww| {
                        ops_b.conv1d_silu_bwd_pre(batch, r[0], r[1], ww[0], p)?;
                        batch.barrier()?;
                        ops_b.conv1d_silu_bwd_scatter(
                            batch, ww[0], r[2], r[3], ww[1], ww[2], ww[3], p,
                        )?;
                        Ok(())
                    },
                )?;
                let mut grads = vec![Some(cast_var(dx, x_dt)?), Some(cast_var(dw, w_dt)?)];
                if let Some(dt) = b_dt {
                    grads.push(Some(cast_var(db, dt)?));
                }
                Ok(grads)
            },
        ))
    });
    Ok(Variable::from_op(out, gnode))
}

/// Differentiable chunked checkpointed Mamba-2 Selective State Space (`SSD`).
///
/// Shapes:
/// - `u`: `[B, T, H, P]`
/// - `dt`: `[B, T, H]`
/// - `a_neg`: `[H, N]`
/// - `b_mat`: `[B, T, G, N]`
/// - `c_mat`: `[B, T, G, N]`
/// - `d_skip`: `[H]`
///
/// # Errors
/// Propagates shape or execution errors.
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
pub fn mamba2_chunked_ssd<B: PrimBackend + TrainBackend>(
    ops: Arc<SharedMamba2BwdOps<B>>,
    u: &Variable<B>,
    dt: &Variable<B>,
    a_neg: &Variable<B>,
    b_mat: &Variable<B>,
    c_mat: &Variable<B>,
    d_skip: &Variable<B>,
    chunk_size: usize,
) -> Result<Variable<B>> {
    if u.rank() != 4
        || dt.rank() != 3
        || a_neg.rank() != 2
        || b_mat.rank() != 4
        || c_mat.rank() != 4
        || d_skip.rank() != 1
    {
        return Err(AutogradError::InvalidGrad(
            "mamba2_chunked_ssd expects u[B,T,H,P], dt[B,T,H], a_neg[H,N], b/c[B,T,G,N], d_skip[H]"
                .to_owned(),
        ));
    }
    let (bs, t_len, nh, hd) = (u.dims()[0], u.dims()[1], u.dims()[2], u.dims()[3]);
    let ng = b_mat.dims()[2];
    let ns = a_neg.dims()[1];
    if dt.dims() != [bs, t_len, nh]
        || a_neg.dims() != [nh, ns]
        || b_mat.dims() != [bs, t_len, ng, ns]
        || c_mat.dims() != [bs, t_len, ng, ns]
        || d_skip.dims() != [nh]
        || ng == 0
        || !nh.is_multiple_of(ng)
    {
        return Err(AutogradError::InvalidGrad(
            "mamba2_chunked_ssd dimension mismatch".to_owned(),
        ));
    }
    let csz = chunk_size.clamp(1, MAMBA2_BWD_CHUNK_MAX);
    let nc = t_len.div_ceil(csz).max(1);
    let p = Mamba2SsdTrainParams {
        batch: bs as u32,
        seq_len: t_len as u32,
        num_heads: nh as u32,
        head_dim: hd as u32,
        n_groups: ng as u32,
        n_state: ns as u32,
        chunk_size: csz as u32,
        num_chunks: nc as u32,
    };

    let dev = u.device();
    let dts = [
        u.dtype(),
        dt.dtype(),
        a_neg.dtype(),
        b_mat.dtype(),
        c_mat.dtype(),
        d_skip.dtype(),
    ];
    let u_f = u.data().to_dtype(DType::F32)?.contiguous()?;
    let dt_f = dt.data().to_dtype(DType::F32)?.contiguous()?;
    let a_f = a_neg.data().to_dtype(DType::F32)?.contiguous()?;
    let b_f = b_mat.data().to_dtype(DType::F32)?.contiguous()?;
    let c_f = c_mat.data().to_dtype(DType::F32)?.contiguous()?;
    let d_f = d_skip.data().to_dtype(DType::F32)?.contiguous()?;

    let chunk_states = alloc_zeroed(dev, &[bs, nc, nh, hd, ns], DType::F32)?;
    let y_out = alloc_zeroed(dev, &[bs, t_len, nh, hd], DType::F32)?;

    let ops_f = Arc::clone(&ops);
    dev.enqueue_custom(
        &[&u_f, &dt_f, &a_f, &b_f, &c_f, &d_f],
        &[&chunk_states, &y_out],
        move |batch, r, w| {
            ops_f.chunked_ssd_fwd(batch, r[0], r[1], r[2], r[3], r[4], r[5], w[0], w[1], p)?;
            Ok(())
        },
    )?;

    let out = if dts[0] == DType::F32 {
        y_out
    } else {
        y_out.to_dtype(dts[0])?
    };
    let needs_grad = is_grad_enabled()
        && (u.requires_grad()
            || dt.requires_grad()
            || a_neg.requires_grad()
            || b_mat.requires_grad()
            || c_mat.requires_grad()
            || d_skip.requires_grad());
    let gnode = needs_grad.then(|| {
        Arc::new(GradNode::new(
            "Mamba2ChunkedSsd",
            vec![
                u.clone(),
                dt.clone(),
                a_neg.clone(),
                b_mat.clone(),
                c_mat.clone(),
                d_skip.clone(),
            ],
            move |g: &Variable<B>| {
                let gd = g.device();
                let dy = g.data().to_dtype(DType::F32)?.contiguous()?;
                let du = alloc_zeroed(gd, &[bs, t_len, nh, hd], DType::F32)?;
                let ddt = alloc_zeroed(gd, &[bs, t_len, nh], DType::F32)?;
                let da = alloc_zeroed(gd, &[nh, ns], DType::F32)?;
                let db = alloc_zeroed(gd, &[bs, t_len, ng, ns], DType::F32)?;
                let dc = alloc_zeroed(gd, &[bs, t_len, ng, ns], DType::F32)?;
                let dd = alloc_zeroed(gd, &[nh], DType::F32)?;
                let ops_b = Arc::clone(&ops);
                gd.enqueue_custom(
                    &[&u_f, &dt_f, &a_f, &b_f, &c_f, &d_f, &chunk_states, &dy],
                    &[&du, &ddt, &da, &db, &dc, &dd],
                    move |batch, r, w| {
                        ops_b.chunked_ssd_bwd(
                            batch, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], w[0], w[1],
                            w[2], w[3], w[4], w[5], p,
                        )?;
                        Ok(())
                    },
                )?;
                Ok(vec![
                    Some(cast_var(du, dts[0])?),
                    Some(cast_var(ddt, dts[1])?),
                    Some(cast_var(da, dts[2])?),
                    Some(cast_var(db, dts[3])?),
                    Some(cast_var(dc, dts[4])?),
                    Some(cast_var(dd, dts[5])?),
                ])
            },
        ))
    });
    Ok(Variable::from_op(out, gnode))
}

/// Differentiable `MambaRMSNormGated(x, z, w) = RMSNorm_grouped(x * silu(z)) * w`.
///
/// Shapes: `x: [..., D]`, `z: [..., D]`, `w: [D]`.
///
/// # Errors
/// Propagates shape or execution errors.
#[allow(clippy::cast_possible_truncation)]
pub fn mamba2_grouped_rmsnorm_gated<B: PrimBackend + TrainBackend>(
    ops: Arc<SharedMamba2BwdOps<B>>,
    x: &Variable<B>,
    z: &Variable<B>,
    w: &Variable<B>,
    n_groups: usize,
    eps: f32,
) -> Result<Variable<B>> {
    if x.dims() != z.dims() || x.rank() < 1 || w.rank() != 1 {
        return Err(AutogradError::InvalidGrad(
            "mamba2_grouped_rmsnorm_gated expects matching x, z [..., D] and w [D]".to_owned(),
        ));
    }
    let dims = x.dims().to_vec();
    let d_inner = *dims.last().unwrap_or(&0);
    if d_inner == 0 || w.dims()[0] != d_inner || n_groups == 0 || !d_inner.is_multiple_of(n_groups)
    {
        return Err(AutogradError::InvalidGrad(
            "mamba2_grouped_rmsnorm_gated invalid d_inner/n_groups".to_owned(),
        ));
    }
    let rows = x.numel() / d_inner;
    let p = Mamba2GatedNormTrainParams {
        rows: rows as u32,
        d_inner: d_inner as u32,
        n_groups: n_groups as u32,
        eps,
    };
    let dev = x.device();
    let (x_dt, z_dt, w_dt) = (x.dtype(), z.dtype(), w.dtype());
    let x_f = x.data().to_dtype(DType::F32)?.contiguous()?;
    let z_f = z.data().to_dtype(DType::F32)?.contiguous()?;
    let w_f = w.data().to_dtype(DType::F32)?.contiguous()?;
    let inv_rms = alloc_zeroed(dev, &[rows, n_groups], DType::F32)?;
    let y_f = alloc_zeroed(dev, &dims, DType::F32)?;

    let ops_f = Arc::clone(&ops);
    dev.enqueue_custom(
        &[&x_f, &z_f, &w_f],
        &[&inv_rms, &y_f],
        move |batch, r, ww| {
            ops_f.grouped_rmsnorm_gated_fwd(batch, r[0], r[1], r[2], ww[0], ww[1], p)?;
            Ok(())
        },
    )?;

    let out = if x_dt == DType::F32 {
        y_f
    } else {
        y_f.to_dtype(x_dt)?
    };
    let needs_grad =
        is_grad_enabled() && (x.requires_grad() || z.requires_grad() || w.requires_grad());
    let gnode = needs_grad.then(|| {
        Arc::new(GradNode::new(
            "Mamba2GroupedRmsNormGated",
            vec![x.clone(), z.clone(), w.clone()],
            move |g: &Variable<B>| {
                let gd = g.device();
                let dy = g.data().to_dtype(DType::F32)?.contiguous()?;
                let dx = alloc_zeroed(gd, &dims, DType::F32)?;
                let dz = alloc_zeroed(gd, &dims, DType::F32)?;
                let dw = alloc_zeroed(gd, &[d_inner], DType::F32)?;
                let ops_b = Arc::clone(&ops);
                gd.enqueue_custom(
                    &[&x_f, &z_f, &w_f, &inv_rms, &dy],
                    &[&dx, &dz, &dw],
                    move |batch, r, ww| {
                        ops_b.grouped_rmsnorm_gated_bwd(
                            batch, r[0], r[1], r[2], r[3], r[4], ww[0], ww[1], ww[2], p,
                        )?;
                        Ok(())
                    },
                )?;
                Ok(vec![
                    Some(cast_var(dx, x_dt)?),
                    Some(cast_var(dz, z_dt)?),
                    Some(cast_var(dw, w_dt)?),
                ])
            },
        ))
    });
    Ok(Variable::from_op(out, gnode))
}

// ================================================================================================
// Qwen4: Gated DeltaNet (GDN), Hyper-Connections (HC), QSA Sparse Block Causal Attention
// ================================================================================================

/// Differentiable chunked checkpointed Qwen4 Gated DeltaNet recurrence.
///
/// Shapes: `q, k: [B, T, Hk, Dk]`, `v: [B, T, Hv, Dv]`, `g, beta: [B, T, Hv]`.
///
/// # Errors
/// Propagates shape or execution errors.
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
pub fn gdn_chunked<B: PrimBackend + TrainBackend>(
    ops: Arc<SharedGdnBwdOps<B>>,
    q: &Variable<B>,
    k: &Variable<B>,
    v: &Variable<B>,
    g: &Variable<B>,
    beta: &Variable<B>,
    chunk_size: usize,
) -> Result<Variable<B>> {
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 || g.rank() != 3 || beta.rank() != 3 {
        return Err(AutogradError::InvalidGrad(
            "gdn_chunked expects q/k[B,T,Hk,Dk], v[B,T,Hv,Dv], g/beta[B,T,Hv]".to_owned(),
        ));
    }
    let (bs, t_len, hk, dk) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let (hv, dv) = (v.dims()[2], v.dims()[3]);
    if k.dims() != [bs, t_len, hk, dk]
        || v.dims() != [bs, t_len, hv, dv]
        || g.dims() != [bs, t_len, hv]
        || beta.dims() != [bs, t_len, hv]
        || hk == 0
        || !hv.is_multiple_of(hk)
    {
        return Err(AutogradError::InvalidGrad(
            "gdn_chunked dimension mismatch".to_owned(),
        ));
    }
    let csz = chunk_size.max(1);
    let nc = t_len.div_ceil(csz).max(1);
    let p = GdnTrainParams {
        batch: bs as u32,
        seq_len: t_len as u32,
        hk: hk as u32,
        hv: hv as u32,
        dk: dk as u32,
        dv: dv as u32,
        chunk_size: csz as u32,
        num_chunks: nc as u32,
    };

    let dev = q.device();
    let dts = [q.dtype(), k.dtype(), v.dtype(), g.dtype(), beta.dtype()];
    let q_f = q.data().to_dtype(DType::F32)?.contiguous()?;
    let k_f = k.data().to_dtype(DType::F32)?.contiguous()?;
    let v_f = v.data().to_dtype(DType::F32)?.contiguous()?;
    let g_f = g.data().to_dtype(DType::F32)?.contiguous()?;
    let b_f = beta.data().to_dtype(DType::F32)?.contiguous()?;
    let chunk_states = alloc_zeroed(dev, &[bs, nc, hv, dv, dk], DType::F32)?;
    let out_f = alloc_zeroed(dev, &[bs, t_len, hv, dv], DType::F32)?;

    let ops_f = Arc::clone(&ops);
    dev.enqueue_custom(
        &[&q_f, &k_f, &v_f, &g_f, &b_f],
        &[&chunk_states, &out_f],
        move |batch, r, w| {
            ops_f.gdn_chunked_fwd(batch, r[0], r[1], r[2], r[3], r[4], w[0], w[1], p)?;
            Ok(())
        },
    )?;

    let out = if dts[2] == DType::F32 {
        out_f
    } else {
        out_f.to_dtype(dts[2])?
    };
    let needs_grad = is_grad_enabled()
        && (q.requires_grad()
            || k.requires_grad()
            || v.requires_grad()
            || g.requires_grad()
            || beta.requires_grad());
    let gnode = needs_grad.then(|| {
        Arc::new(GradNode::new(
            "Qwen4GdnChunked",
            vec![q.clone(), k.clone(), v.clone(), g.clone(), beta.clone()],
            move |grad_o: &Variable<B>| {
                let gd = grad_o.device();
                let dout = grad_o.data().to_dtype(DType::F32)?.contiguous()?;
                let scratch = alloc_zeroed(gd, &[bs * hv * dv, csz, dk], DType::F32)?;
                let dq = alloc_zeroed(gd, &[bs, t_len, hk, dk], DType::F32)?;
                let dk_t = alloc_zeroed(gd, &[bs, t_len, hk, dk], DType::F32)?;
                let dv_t = alloc_zeroed(gd, &[bs, t_len, hv, dv], DType::F32)?;
                let dg = alloc_zeroed(gd, &[bs, t_len, hv], DType::F32)?;
                let db = alloc_zeroed(gd, &[bs, t_len, hv], DType::F32)?;
                let ops_b = Arc::clone(&ops);
                gd.enqueue_custom(
                    &[&q_f, &k_f, &v_f, &g_f, &b_f, &chunk_states, &dout],
                    &[&scratch, &dq, &dk_t, &dv_t, &dg, &db],
                    move |batch, r, w| {
                        ops_b.gdn_chunked_bwd(
                            batch, r[0], r[1], r[2], r[3], r[4], r[5], r[6], w[0], w[1], w[2],
                            w[3], w[4], w[5], p,
                        )?;
                        Ok(())
                    },
                )?;
                Ok(vec![
                    Some(cast_var(dq, dts[0])?),
                    Some(cast_var(dk_t, dts[1])?),
                    Some(cast_var(dv_t, dts[2])?),
                    Some(cast_var(dg, dts[3])?),
                    Some(cast_var(db, dts[4])?),
                ])
            },
        ))
    });
    Ok(Variable::from_op(out, gnode))
}

/// Differentiable Qwen4 Hyper-Connections multi-stream residual mix:
/// `out[n, i, d] = sum_j alpha[n, i, j] * x[n, j, d] + beta[n, i] * branch[n, d]`.
///
/// Shapes: `x: [N, HC, D]`, `branch: [N, D]`, `alpha: [N, HC, HC]`, `beta: [N, HC]`.
///
/// # Errors
/// Propagates shape or execution errors.
#[allow(clippy::cast_possible_truncation)]
pub fn hc_mix<B: PrimBackend + TrainBackend>(
    ops: Arc<SharedGdnBwdOps<B>>,
    x: &Variable<B>,
    branch: &Variable<B>,
    alpha: &Variable<B>,
    beta: &Variable<B>,
) -> Result<Variable<B>> {
    if x.rank() != 3 || branch.rank() != 2 || alpha.rank() != 3 || beta.rank() != 2 {
        return Err(AutogradError::InvalidGrad(
            "hc_mix expects x[N,HC,D], branch[N,D], alpha[N,HC,HC], beta[N,HC]".to_owned(),
        ));
    }
    let (nt, hc, hd) = (x.dims()[0], x.dims()[1], x.dims()[2]);
    if branch.dims() != [nt, hd] || alpha.dims() != [nt, hc, hc] || beta.dims() != [nt, hc] {
        return Err(AutogradError::InvalidGrad(
            "hc_mix dimension mismatch".to_owned(),
        ));
    }
    let p = HcMixTrainParams {
        num_tokens: nt as u32,
        hc: hc as u32,
        hidden_dim: hd as u32,
        _pad0: 0,
    };
    let dev = x.device();
    let dts = [x.dtype(), branch.dtype(), alpha.dtype(), beta.dtype()];
    let x_f = x.data().to_dtype(DType::F32)?.contiguous()?;
    let br_f = branch.data().to_dtype(DType::F32)?.contiguous()?;
    let a_f = alpha.data().to_dtype(DType::F32)?.contiguous()?;
    let b_f = beta.data().to_dtype(DType::F32)?.contiguous()?;
    let out_f = alloc_zeroed(dev, &[nt, hc, hd], DType::F32)?;

    let ops_f = Arc::clone(&ops);
    dev.enqueue_custom(&[&x_f, &br_f, &a_f, &b_f], &[&out_f], move |batch, r, w| {
        ops_f.hc_mix_fwd(batch, r[0], r[1], r[2], r[3], w[0], p)?;
        Ok(())
    })?;

    let out = if dts[0] == DType::F32 {
        out_f
    } else {
        out_f.to_dtype(dts[0])?
    };
    let needs_grad = is_grad_enabled()
        && (x.requires_grad()
            || branch.requires_grad()
            || alpha.requires_grad()
            || beta.requires_grad());
    let gnode = needs_grad.then(|| {
        Arc::new(GradNode::new(
            "Qwen4HcMix",
            vec![x.clone(), branch.clone(), alpha.clone(), beta.clone()],
            move |g: &Variable<B>| {
                let gd = g.device();
                let dy = g.data().to_dtype(DType::F32)?.contiguous()?;
                let dx = alloc_zeroed(gd, &[nt, hc, hd], DType::F32)?;
                let dbr = alloc_zeroed(gd, &[nt, hd], DType::F32)?;
                let da = alloc_zeroed(gd, &[nt, hc, hc], DType::F32)?;
                let db = alloc_zeroed(gd, &[nt, hc], DType::F32)?;
                let ops_b = Arc::clone(&ops);
                gd.enqueue_custom(
                    &[&x_f, &br_f, &a_f, &b_f, &dy],
                    &[&dx, &dbr, &da, &db],
                    move |batch, r, w| {
                        ops_b.hc_mix_bwd(
                            batch, r[0], r[1], r[2], r[3], r[4], w[0], w[1], w[2], w[3], p,
                        )?;
                        Ok(())
                    },
                )?;
                Ok(vec![
                    Some(cast_var(dx, dts[0])?),
                    Some(cast_var(dbr, dts[1])?),
                    Some(cast_var(da, dts[2])?),
                    Some(cast_var(db, dts[3])?),
                ])
            },
        ))
    });
    Ok(Variable::from_op(out, gnode))
}

/// Differentiable Qwen4 QSA block-sparse causal attention.
///
/// Shapes: `q: [B, Hq, S, D]`, `k, v: [B, Hkv, S, D]`, `block_indices: [B, S, top_b]` (`U32`).
///
/// # Errors
/// Propagates shape or execution errors.
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
pub fn qsa_sparse_attn<B: PrimBackend + TrainBackend>(
    ops: Arc<SharedGdnBwdOps<B>>,
    q: &Variable<B>,
    k: &Variable<B>,
    v: &Variable<B>,
    block_indices: &Tensor<B>,
    block_size: usize,
    scale: f32,
) -> Result<Variable<B>> {
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 || block_indices.rank() != 3 {
        return Err(AutogradError::InvalidGrad(
            "qsa_sparse_attn expects q[B,Hq,S,D], k/v[B,Hkv,S,D], block_indices[B,S,top_b]"
                .to_owned(),
        ));
    }
    let (bs, hq, s, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let hkv = k.dims()[1];
    let top_b = block_indices.dims()[2];
    if k.dims() != [bs, hkv, s, d]
        || v.dims() != [bs, hkv, s, d]
        || block_indices.dims() != [bs, s, top_b]
        || block_size == 0
        || hkv == 0
        || !hq.is_multiple_of(hkv)
    {
        return Err(AutogradError::InvalidGrad(
            "qsa_sparse_attn dimension mismatch".to_owned(),
        ));
    }
    let p = QsaSparseAttnParams {
        batch: bs as u32,
        hq: hq as u32,
        hkv: hkv as u32,
        seq_len: s as u32,
        head_dim: d as u32,
        block_size: block_size as u32,
        top_b: top_b as u32,
        scale,
    };
    let dev = q.device();
    let dts = [q.dtype(), k.dtype(), v.dtype()];
    let q_f = q.data().to_dtype(DType::F32)?.contiguous()?;
    let k_f = k.data().to_dtype(DType::F32)?.contiguous()?;
    let v_f = v.data().to_dtype(DType::F32)?.contiguous()?;
    if block_indices.dtype() != DType::I32 && block_indices.dtype() != DType::U32 {
        return Err(AutogradError::InvalidGrad(format!(
            "qsa_sparse_attn block_indices must be I32 or U32, got {:?}",
            block_indices.dtype()
        )));
    }
    let blks = block_indices.contiguous()?;
    let out_f = alloc_zeroed(dev, &[bs, hq, s, d], DType::F32)?;
    let lse = alloc_zeroed(dev, &[bs, hq, s], DType::F32)?;

    let ops_f = Arc::clone(&ops);
    dev.enqueue_custom(
        &[&q_f, &k_f, &v_f, &blks],
        &[&out_f, &lse],
        move |batch, r, w| {
            ops_f.qsa_sparse_attn_fwd(batch, r[0], r[1], r[2], r[3], w[0], w[1], p)?;
            Ok(())
        },
    )?;

    let out = if dts[0] == DType::F32 {
        out_f.clone()
    } else {
        out_f.to_dtype(dts[0])?
    };
    let needs_grad =
        is_grad_enabled() && (q.requires_grad() || k.requires_grad() || v.requires_grad());
    let gnode = needs_grad.then(|| {
        Arc::new(GradNode::new(
            "Qwen4QsaSparseAttn",
            vec![q.clone(), k.clone(), v.clone()],
            move |g: &Variable<B>| {
                let gd = g.device();
                let dout = g.data().to_dtype(DType::F32)?.contiguous()?;
                let dq = alloc_zeroed(gd, &[bs, hq, s, d], DType::F32)?;
                let dk = alloc_zeroed(gd, &[bs, hkv, s, d], DType::F32)?;
                let dv = alloc_zeroed(gd, &[bs, hkv, s, d], DType::F32)?;
                let ops_b = Arc::clone(&ops);
                gd.enqueue_custom(
                    &[&q_f, &k_f, &v_f, &blks, &out_f, &lse, &dout],
                    &[&dq, &dk, &dv],
                    move |batch, r, w| {
                        ops_b.qsa_sparse_attn_bwd(
                            batch, r[0], r[1], r[2], r[3], r[4], r[5], r[6], w[0], w[1], w[2], p,
                        )?;
                        Ok(())
                    },
                )?;
                Ok(vec![
                    Some(cast_var(dq, dts[0])?),
                    Some(cast_var(dk, dts[1])?),
                    Some(cast_var(dv, dts[2])?),
                ])
            },
        ))
    });
    Ok(Variable::from_op(out, gnode))
}
