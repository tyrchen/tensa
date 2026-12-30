//! Differentiable fused Conformer/Zipformer/Zapformer sequence-block super-ops backed by
//! [`tensa_ops::SharedSeqBlockOps`] across CPU, Apple Metal, and NVIDIA CUDA.
//!
//! Provides:
//! - [`FusedDepthwiseConv1dFn`] / [`depthwise_conv1d_btc`]: channels-last `[B, T, C]` depthwise 1D
//!   convolution with causal (`left_pad = k - 1`) or symmetric (`left_pad = k / 2`) padding.
//! - [`FusedSwooshFn`] / [`swoosh_r`] / [`swoosh_l`] / [`swash`]: single-kernel Zipformer/Zapformer
//!   activations.
//! - [`FusedBiasNormFn`] / [`bias_norm`]: single-kernel Zipformer `BiasNorm`.
//! - [`FusedRelPosSdpaFn`] / [`rel_pos_sdpa`]: $O(T)$-memory relative-position chunked-causal
//!   FlashAttention with atomic-free 3-pass analytical backward.
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use tensa_core::{Backend, DType};
use tensa_ops::{
    BiasNormParams, DepthwiseConv1dParams, RelPosSdpaParams, SharedSeqBlockOps, SwooshMode,
    SwooshParams, TrainBackend,
};
use tensa_tensor::{Device, Layout, PrimBackend, Tensor};

use crate::{
    custom::{CustomFunction, FunctionCtx, apply_custom},
    error::{AutogradError, Result},
    variable::Variable,
};

fn alloc_f32<B: PrimBackend>(dev: &Device<B>, dims: &[usize]) -> Result<Tensor<B>> {
    let numel: usize = dims.iter().product();
    let pb = Arc::new(
        dev.allocator()
            .alloc_zeroed((numel * 4).max(4), dev.placement())?,
    );
    Ok(Tensor::from_storage(
        dev.clone(),
        pb,
        Layout::contiguous(dims.to_vec()),
        DType::F32,
    )?)
}

fn dtype_tag(dt: DType) -> u64 {
    match dt {
        DType::BF16 => 1,
        DType::F16 => 2,
        _ => 0,
    }
}

fn tag_dtype(tag: u64) -> DType {
    match tag {
        1 => DType::BF16,
        2 => DType::F16,
        _ => DType::F32,
    }
}

fn to_f32_contig<B: PrimBackend>(t: &Tensor<B>) -> Result<Tensor<B>> {
    if t.dtype() == DType::F32 {
        Ok(t.contiguous()?)
    } else {
        Ok(t.to_dtype(DType::F32)?.contiguous()?)
    }
}

fn restore_dtype<B: PrimBackend>(v: Variable<B>, target: DType) -> Result<Variable<B>> {
    if v.dtype() == target {
        Ok(v)
    } else {
        Ok(v.to_dtype(target)?)
    }
}

// ============================================================================
// 1. FusedDepthwiseConv1dFn (`[B, T, C]` channels-last)
// ============================================================================

/// Differentiable channels-last `[B, T, C]` depthwise 1D convolution super-op.
pub struct FusedDepthwiseConv1dFn<B: Backend> {
    ops: Arc<SharedSeqBlockOps<B>>,
    left_pad: usize,
    has_bias: bool,
    weight_rank3: bool,
}

impl<B: Backend> fmt::Debug for FusedDepthwiseConv1dFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedDepthwiseConv1dFn")
            .field("left_pad", &self.left_pad)
            .field("has_bias", &self.has_bias)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedDepthwiseConv1dFn<B> {
    /// Applies fused channels-last depthwise 1D convolution on `x: [B, T, C]` with `weight: [C, K]`
    /// (or `[C, 1, K]`) and optional `bias: [C]`.
    ///
    /// # Errors
    /// Propagates shape, validation, or backend execution errors.
    #[track_caller]
    pub fn apply(
        ops: Arc<SharedSeqBlockOps<B>>,
        x: &Variable<B>,
        weight: &Variable<B>,
        bias: Option<&Variable<B>>,
        left_pad: usize,
    ) -> Result<Variable<B>> {
        let weight_rank3 = weight.dims().len() == 3;
        let func = Self {
            ops,
            left_pad,
            has_bias: bias.is_some(),
            weight_rank3,
        };
        if let Some(b) = bias {
            apply_custom(func, &[x, weight, b])
        } else {
            apply_custom(func, &[x, weight])
        }
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedDepthwiseConv1dFn<B> {
    fn name(&self) -> &'static str {
        "FusedDepthwiseConv1d"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        let x_orig = &inputs[0];
        let w_orig = &inputs[1];
        if x_orig.rank() != 3 {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedDepthwiseConv1d expects 3D x [B, T, C], got {:?}",
                x_orig.dims()
            )));
        }
        let (b, t, c) = (x_orig.dims()[0], x_orig.dims()[1], x_orig.dims()[2]);
        let k = match w_orig.dims() {
            [wc, wk] if *wc == c => *wk,
            [wc, 1, wk] if *wc == c => *wk,
            other => {
                return Err(AutogradError::InvalidGrad(format!(
                    "FusedDepthwiseConv1d weight must be [{c}, K] or [{c}, 1, K], got {other:?}"
                )));
            }
        };
        let dev = x_orig.device();
        let x_f32 = to_f32_contig(x_orig)?;
        let w_f32 = to_f32_contig(w_orig)?.reshape([c, k])?;
        let bias_f32 = if self.has_bias {
            to_f32_contig(&inputs[2])?
        } else {
            alloc_f32(dev, &[1])?
        };
        let y_f32 = alloc_f32(dev, &[b, t, c])?;

        let params = DepthwiseConv1dParams {
            batch: b as u32,
            seq_len: t as u32,
            channels: c as u32,
            kernel_size: k as u32,
            left_pad: self.left_pad as u32,
            has_bias: u32::from(self.has_bias),
            _pad0: 0,
            _pad1: 0,
        };
        let ops = Arc::clone(&self.ops);
        dev.enqueue_custom(
            &[&x_f32, &w_f32, &bias_f32],
            &[&y_f32],
            move |batch, r, w| {
                ops.depthwise_conv1d_fwd_f32(batch, r[0], r[1], r[2], w[0], params)?;
                Ok(())
            },
        )?;

        ctx.save_for_backward(vec![x_f32, w_f32]);
        ctx.push_u64(dtype_tag(x_orig.dtype()));
        ctx.push_u64(dtype_tag(w_orig.dtype()));
        if self.has_bias {
            ctx.push_u64(dtype_tag(inputs[2].dtype()));
        }

        if x_orig.dtype() == DType::F32 {
            Ok(y_f32)
        } else {
            Ok(y_f32.to_dtype(x_orig.dtype())?)
        }
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let x_f32 = &saved[0];
        let w_f32 = &saved[1];
        let (b, t, c) = (x_f32.dims()[0], x_f32.dims()[1], x_f32.dims()[2]);
        let k = w_f32.dims()[1];
        let dev = x_f32.device();

        let dy_f32 = to_f32_contig(grad_output.data())?;
        let dx_f32 = alloc_f32(dev, &[b, t, c])?;
        let dw_f32 = alloc_f32(dev, &[c, k])?;
        let db_f32 = alloc_f32(dev, &[if self.has_bias { c } else { 1 }])?;

        let params = DepthwiseConv1dParams {
            batch: b as u32,
            seq_len: t as u32,
            channels: c as u32,
            kernel_size: k as u32,
            left_pad: self.left_pad as u32,
            has_bias: u32::from(self.has_bias),
            _pad0: 0,
            _pad1: 0,
        };
        let ops = Arc::clone(&self.ops);
        dev.enqueue_custom(
            &[&dy_f32, x_f32, w_f32],
            &[&dx_f32, &dw_f32, &db_f32],
            move |batch, r, w| {
                ops.depthwise_conv1d_bwd_f32(batch, r[0], r[1], r[2], w[0], w[1], w[2], params)?;
                Ok(())
            },
        )?;

        let x_dt = tag_dtype(ctx.saved_u64().first().copied().unwrap_or(0));
        let w_dt = tag_dtype(ctx.saved_u64().get(1).copied().unwrap_or(0));
        let dx_v = restore_dtype(Variable::constant(dx_f32), x_dt)?;
        let dw_t = if self.weight_rank3 {
            dw_f32.reshape([c, 1, k])?
        } else {
            dw_f32
        };
        let dw_v = restore_dtype(Variable::constant(dw_t), w_dt)?;

        if self.has_bias {
            let b_dt = tag_dtype(ctx.saved_u64().get(2).copied().unwrap_or(0));
            let db_v = restore_dtype(Variable::constant(db_f32), b_dt)?;
            Ok(vec![Some(dx_v), Some(dw_v), Some(db_v)])
        } else {
            Ok(vec![Some(dx_v), Some(dw_v)])
        }
    }
}

/// Convenience helper for fused channels-last `[B, T, C]` depthwise 1D convolution.
///
/// # Errors
/// Propagates kernel loading, validation, or execution errors.
#[track_caller]
pub fn depthwise_conv1d_btc<B: PrimBackend + TrainBackend>(
    x: &Variable<B>,
    weight: &Variable<B>,
    bias: Option<&Variable<B>>,
    left_pad: usize,
) -> Result<Variable<B>> {
    let ops = Arc::new(x.device().backend().load_seq_block_ops()?);
    FusedDepthwiseConv1dFn::apply(ops, x, weight, bias, left_pad)
}

// ============================================================================
// 2. FusedSwooshFn (`SwooshR` / `SwooshL` / `Swash`)
// ============================================================================

/// Differentiable single-kernel `SwooshR` / `SwooshL` / `Swash` activation super-op.
pub struct FusedSwooshFn<B: Backend> {
    ops: Arc<SharedSeqBlockOps<B>>,
    mode: SwooshMode,
}

impl<B: Backend> fmt::Debug for FusedSwooshFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedSwooshFn")
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedSwooshFn<B> {
    /// Applies fused `SwooshR`, `SwooshL`, or `Swash` elementwise over `x`.
    ///
    /// # Errors
    /// Propagates execution errors.
    #[track_caller]
    pub fn apply(
        ops: Arc<SharedSeqBlockOps<B>>,
        x: &Variable<B>,
        mode: SwooshMode,
    ) -> Result<Variable<B>> {
        apply_custom(Self { ops, mode }, &[x])
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedSwooshFn<B> {
    fn name(&self) -> &'static str {
        "FusedSwoosh"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        let x_orig = &inputs[0];
        let x_f32 = to_f32_contig(x_orig)?;
        let y_f32 = alloc_f32(x_orig.device(), x_orig.dims())?;
        let params = SwooshParams {
            count: x_f32.numel() as u32,
            mode: self.mode as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let ops = Arc::clone(&self.ops);
        x_orig
            .device()
            .enqueue_custom(&[&x_f32], &[&y_f32], move |batch, r, w| {
                ops.swoosh_fwd_f32(batch, r[0], w[0], params)?;
                Ok(())
            })?;
        ctx.save_for_backward(vec![x_f32]);
        ctx.push_u64(dtype_tag(x_orig.dtype()));
        if x_orig.dtype() == DType::F32 {
            Ok(y_f32)
        } else {
            Ok(y_f32.to_dtype(x_orig.dtype())?)
        }
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let x_f32 = &ctx.saved_tensors()[0];
        let dy_f32 = to_f32_contig(grad_output.data())?;
        let dx_f32 = alloc_f32(x_f32.device(), x_f32.dims())?;
        let params = SwooshParams {
            count: x_f32.numel() as u32,
            mode: self.mode as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let ops = Arc::clone(&self.ops);
        x_f32
            .device()
            .enqueue_custom(&[&dy_f32, x_f32], &[&dx_f32], move |batch, r, w| {
                ops.swoosh_bwd_f32(batch, r[0], r[1], w[0], params)?;
                Ok(())
            })?;
        let dt = tag_dtype(ctx.saved_u64().first().copied().unwrap_or(0));
        Ok(vec![Some(restore_dtype(Variable::constant(dx_f32), dt)?)])
    }
}

/// Fused Zipformer2 `SwooshR(x) = softplus(x - 1) - 0.08 * x - 0.3132617`.
///
/// # Errors
/// Propagates kernel loading or execution errors.
#[track_caller]
pub fn swoosh_r<B: PrimBackend + TrainBackend>(x: &Variable<B>) -> Result<Variable<B>> {
    let ops = Arc::new(x.device().backend().load_seq_block_ops()?);
    FusedSwooshFn::apply(ops, x, SwooshMode::SwooshR)
}

/// Fused Zipformer2 `SwooshL(x) = softplus(x - 4) - 0.08 * x - 0.035`.
///
/// # Errors
/// Propagates kernel loading or execution errors.
#[track_caller]
pub fn swoosh_l<B: PrimBackend + TrainBackend>(x: &Variable<B>) -> Result<Variable<B>> {
    let ops = Arc::new(x.device().backend().load_seq_block_ops()?);
    FusedSwooshFn::apply(ops, x, SwooshMode::SwooshL)
}

/// Fused Zapformer `Swash(x) = x * sigmoid(x - 1)`.
///
/// # Errors
/// Propagates kernel loading or execution errors.
#[track_caller]
pub fn swash<B: PrimBackend + TrainBackend>(x: &Variable<B>) -> Result<Variable<B>> {
    let ops = Arc::new(x.device().backend().load_seq_block_ops()?);
    FusedSwooshFn::apply(ops, x, SwooshMode::Swash)
}

// ============================================================================
// 3. FusedBiasNormFn
// ============================================================================

/// Differentiable single-kernel Zipformer `BiasNorm` super-op.
pub struct FusedBiasNormFn<B: Backend> {
    ops: Arc<SharedSeqBlockOps<B>>,
    eps: f32,
}

impl<B: Backend> fmt::Debug for FusedBiasNormFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedBiasNormFn")
            .field("eps", &self.eps)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedBiasNormFn<B> {
    /// Applies fused `BiasNorm` over `x: [..., D]` with `bias: [D]` and `log_scale: [1]`.
    ///
    /// # Errors
    /// Propagates shape or execution errors.
    #[track_caller]
    pub fn apply(
        ops: Arc<SharedSeqBlockOps<B>>,
        x: &Variable<B>,
        bias: &Variable<B>,
        log_scale: &Variable<B>,
        eps: f32,
    ) -> Result<Variable<B>> {
        apply_custom(Self { ops, eps }, &[x, bias, log_scale])
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedBiasNormFn<B> {
    fn name(&self) -> &'static str {
        "FusedBiasNorm"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        let x_orig = &inputs[0];
        let b_orig = &inputs[1];
        let ls_orig = &inputs[2];
        if x_orig.rank() == 0 {
            return Err(AutogradError::InvalidGrad(
                "FusedBiasNorm requires x.rank() >= 1".to_owned(),
            ));
        }
        let dim = *x_orig.dims().last().unwrap_or(&0);
        let rows = x_orig.numel() / dim.max(1);
        if b_orig.dims() != [dim] {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedBiasNorm bias shape {:?} != [{dim}]",
                b_orig.dims()
            )));
        }
        if ls_orig.numel() != 1 {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedBiasNorm log_scale must have 1 element, got {}",
                ls_orig.numel()
            )));
        }
        let dev = x_orig.device();
        let x_f32 = to_f32_contig(x_orig)?;
        let b_f32 = to_f32_contig(b_orig)?;
        let ls_f32 = to_f32_contig(ls_orig)?;
        let y_f32 = alloc_f32(dev, x_orig.dims())?;
        let inv_rms = alloc_f32(dev, &[rows])?;

        let params = BiasNormParams {
            rows: rows as u32,
            dim: dim as u32,
            eps: self.eps.max(1e-12),
            _pad0: 0,
        };
        let ops = Arc::clone(&self.ops);
        dev.enqueue_custom(
            &[&x_f32, &b_f32, &ls_f32],
            &[&y_f32, &inv_rms],
            move |batch, r, w| {
                ops.bias_norm_fwd_f32(batch, r[0], r[1], r[2], w[0], w[1], params)?;
                Ok(())
            },
        )?;

        ctx.save_for_backward(vec![x_f32, b_f32, ls_f32, inv_rms]);
        ctx.push_u64(dtype_tag(x_orig.dtype()));
        ctx.push_u64(dtype_tag(b_orig.dtype()));
        ctx.push_u64(dtype_tag(ls_orig.dtype()));
        ctx.push_u64(u64::from(ls_orig.rank() == 0));

        if x_orig.dtype() == DType::F32 {
            Ok(y_f32)
        } else {
            Ok(y_f32.to_dtype(x_orig.dtype())?)
        }
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let (x_f32, b_f32, ls_f32, inv_rms) = (&saved[0], &saved[1], &saved[2], &saved[3]);
        let dim = b_f32.numel();
        let rows = inv_rms.numel();
        let dev = x_f32.device();

        let dy_f32 = to_f32_contig(grad_output.data())?;
        let dx_f32 = alloc_f32(dev, x_f32.dims())?;
        let db_f32 = alloc_f32(dev, &[dim])?;
        let dls_f32 = alloc_f32(dev, &[1])?;
        let row_scratch = alloc_f32(dev, &[2, rows])?;

        let params = BiasNormParams {
            rows: rows as u32,
            dim: dim as u32,
            eps: self.eps.max(1e-12),
            _pad0: 0,
        };
        let ops = Arc::clone(&self.ops);
        dev.enqueue_custom(
            &[&dy_f32, x_f32, b_f32, ls_f32, inv_rms],
            &[&dx_f32, &db_f32, &dls_f32, &row_scratch],
            move |batch, r, w| {
                ops.bias_norm_bwd_f32(
                    batch, r[0], r[1], r[2], r[3], r[4], w[0], w[1], w[2], w[3], params,
                )?;
                Ok(())
            },
        )?;

        let x_dt = tag_dtype(ctx.saved_u64().first().copied().unwrap_or(0));
        let b_dt = tag_dtype(ctx.saved_u64().get(1).copied().unwrap_or(0));
        let ls_dt = tag_dtype(ctx.saved_u64().get(2).copied().unwrap_or(0));
        let ls_scalar = ctx.saved_u64().get(3).copied().unwrap_or(0) != 0;
        let dls_t = if ls_scalar {
            dls_f32.reshape([])?
        } else {
            dls_f32
        };
        Ok(vec![
            Some(restore_dtype(Variable::constant(dx_f32), x_dt)?),
            Some(restore_dtype(Variable::constant(db_f32), b_dt)?),
            Some(restore_dtype(Variable::constant(dls_t), ls_dt)?),
        ])
    }
}

/// Convenience helper for fused Zipformer `BiasNorm`.
///
/// # Errors
/// Propagates kernel loading, validation, or execution errors.
#[track_caller]
pub fn bias_norm<B: PrimBackend + TrainBackend>(
    x: &Variable<B>,
    bias: &Variable<B>,
    log_scale: &Variable<B>,
    eps: f32,
) -> Result<Variable<B>> {
    let ops = Arc::new(x.device().backend().load_seq_block_ops()?);
    FusedBiasNormFn::apply(ops, x, bias, log_scale, eps)
}

// ============================================================================
// 4. FusedRelPosSdpaFn ($O(T)$-memory Relative-Position FlashAttention)
// ============================================================================

/// Configuration for [`FusedRelPosSdpaFn`] / [`rel_pos_sdpa`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RelPosSdpaConfig {
    /// Query-key dot-product scaling factor (`0.0` defaults to `1 / sqrt(q_dim)`).
    pub scale: f32,
    /// Streaming causal chunk size (`0` = full bidirectional attention).
    pub chunk_size: usize,
    /// Maximum left-context chunks when `chunk_size > 0` (`0` = unlimited left history).
    pub left_chunks: usize,
}

impl Default for RelPosSdpaConfig {
    fn default() -> Self {
        Self {
            scale: 0.0,
            chunk_size: 0,
            left_chunks: 0,
        }
    }
}

impl RelPosSdpaConfig {
    /// Full bidirectional attention with default `1 / sqrt(q_dim)` scale.
    #[must_use]
    pub const fn full() -> Self {
        Self {
            scale: 0.0,
            chunk_size: 0,
            left_chunks: 0,
        }
    }

    /// Chunked causal attention with streaming window `chunk_size` and `left_chunks` history.
    #[must_use]
    pub const fn chunked(chunk_size: usize, left_chunks: usize) -> Self {
        Self {
            scale: 0.0,
            chunk_size,
            left_chunks,
        }
    }

    /// Overrides the query-key scaling factor.
    #[must_use]
    pub const fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }
}

/// Differentiable $O(T)$-memory fused relative-position chunked-causal FlashAttention super-op.
pub struct FusedRelPosSdpaFn<B: Backend> {
    ops: Arc<SharedSeqBlockOps<B>>,
    cfg: RelPosSdpaConfig,
    has_rel_pos: bool,
}

impl<B: Backend> fmt::Debug for FusedRelPosSdpaFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedRelPosSdpaFn")
            .field("cfg", &self.cfg)
            .field("has_rel_pos", &self.has_rel_pos)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedRelPosSdpaFn<B> {
    /// Applies $O(T)$-memory relative-position FlashAttention on `q: [B, H, T, D_q]`,
    /// `k: [B, H, T, D_q]`, `v: [B, H, T, D_v]`, and optional `p: [B, H, T, D_p]` +
    /// `r_proj: [H, 2*T - 1, D_p]`.
    ///
    /// # Errors
    /// Propagates shape, validation, or execution errors.
    #[track_caller]
    pub fn apply(
        ops: Arc<SharedSeqBlockOps<B>>,
        q: &Variable<B>,
        k: &Variable<B>,
        v: &Variable<B>,
        p: Option<&Variable<B>>,
        r_proj: Option<&Variable<B>>,
        cfg: RelPosSdpaConfig,
    ) -> Result<Variable<B>> {
        match (p, r_proj) {
            (Some(pv), Some(rv)) => apply_custom(
                Self {
                    ops,
                    cfg,
                    has_rel_pos: true,
                },
                &[q, k, v, pv, rv],
            ),
            (None, None) => apply_custom(
                Self {
                    ops,
                    cfg,
                    has_rel_pos: false,
                },
                &[q, k, v],
            ),
            _ => Err(AutogradError::InvalidGrad(
                "FusedRelPosSdpa requires both `p` and `r_proj`, or neither".to_owned(),
            )),
        }
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedRelPosSdpaFn<B> {
    fn name(&self) -> &'static str {
        "FusedRelPosSdpa"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        let (q_orig, k_orig, v_orig) = (&inputs[0], &inputs[1], &inputs[2]);
        if q_orig.rank() != 4 || k_orig.rank() != 4 || v_orig.rank() != 4 {
            return Err(AutogradError::InvalidGrad(
                "FusedRelPosSdpa expects 4D q/k/v [B, H, T, D]".to_owned(),
            ));
        }
        let (b, h, t, dq) = (
            q_orig.dims()[0],
            q_orig.dims()[1],
            q_orig.dims()[2],
            q_orig.dims()[3],
        );
        let dv = v_orig.dims()[3];
        if k_orig.dims() != [b, h, t, dq] || v_orig.dims()[..3] != [b, h, t] {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedRelPosSdpa q/k/v shape mismatch: q={:?}, k={:?}, v={:?}",
                q_orig.dims(),
                k_orig.dims(),
                v_orig.dims()
            )));
        }
        let dev = q_orig.device();
        let q_f32 = to_f32_contig(q_orig)?;
        let k_f32 = to_f32_contig(k_orig)?;
        let v_f32 = to_f32_contig(v_orig)?;

        let (p_f32, r_f32, dp) = if self.has_rel_pos {
            let p_orig = &inputs[3];
            let r_orig = &inputs[4];
            if p_orig.rank() != 4 || p_orig.dims()[..3] != [b, h, t] {
                return Err(AutogradError::InvalidGrad(format!(
                    "FusedRelPosSdpa p shape mismatch: {:?}",
                    p_orig.dims()
                )));
            }
            let dp = p_orig.dims()[3];
            if r_orig.dims() != [h, 2 * t - 1, dp] {
                return Err(AutogradError::InvalidGrad(format!(
                    "FusedRelPosSdpa r_proj must be [{h}, {}, {dp}], got {:?}",
                    2 * t - 1,
                    r_orig.dims()
                )));
            }
            (to_f32_contig(p_orig)?, to_f32_contig(r_orig)?, dp)
        } else {
            (alloc_f32(dev, &[1])?, alloc_f32(dev, &[1])?, 0usize)
        };

        let out_f32 = alloc_f32(dev, &[b, h, t, dv])?;
        let lse_f32 = alloc_f32(dev, &[b, h, t])?;
        let eff_scale = if self.cfg.scale == 0.0 {
            1.0 / (dq as f32).sqrt()
        } else {
            self.cfg.scale
        };

        let params = RelPosSdpaParams {
            batch: b as u32,
            heads: h as u32,
            seq_len: t as u32,
            q_dim: dq as u32,
            v_dim: dv as u32,
            p_dim: dp as u32,
            chunk_size: self.cfg.chunk_size as u32,
            left_chunks: self.cfg.left_chunks as u32,
            scale: eff_scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let ops = Arc::clone(&self.ops);
        dev.enqueue_custom(
            &[&q_f32, &k_f32, &v_f32, &p_f32, &r_f32],
            &[&out_f32, &lse_f32],
            move |batch, r, w| {
                ops.rel_pos_sdpa_fwd_f32(batch, r[0], r[1], r[2], r[3], r[4], w[0], w[1], params)?;
                Ok(())
            },
        )?;

        ctx.save_for_backward(vec![
            q_f32,
            k_f32,
            v_f32,
            p_f32,
            r_f32,
            out_f32.clone(),
            lse_f32,
        ]);
        ctx.push_f32(eff_scale);
        ctx.push_u64(dp as u64);
        ctx.push_u64(dtype_tag(q_orig.dtype()));
        ctx.push_u64(dtype_tag(k_orig.dtype()));
        ctx.push_u64(dtype_tag(v_orig.dtype()));
        if self.has_rel_pos {
            ctx.push_u64(dtype_tag(inputs[3].dtype()));
            ctx.push_u64(dtype_tag(inputs[4].dtype()));
        }

        if q_orig.dtype() == DType::F32 {
            Ok(out_f32)
        } else {
            Ok(out_f32.to_dtype(q_orig.dtype())?)
        }
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let (q_f32, k_f32, v_f32, p_f32, r_f32, out_f32, lse_f32) = (
            &saved[0], &saved[1], &saved[2], &saved[3], &saved[4], &saved[5], &saved[6],
        );
        let (b, h, t, dq) = (
            q_f32.dims()[0],
            q_f32.dims()[1],
            q_f32.dims()[2],
            q_f32.dims()[3],
        );
        let dv = v_f32.dims()[3];
        let dp = ctx.saved_u64().first().copied().unwrap_or(0) as usize;
        let eff_scale = ctx.saved_f32().first().copied().unwrap_or(1.0);
        let dev = q_f32.device();

        let d_out = to_f32_contig(grad_output.data())?;
        let delta = alloc_f32(dev, &[b, h, t])?;
        let d_q = alloc_f32(dev, &[b, h, t, dq])?;
        let d_k = alloc_f32(dev, &[b, h, t, dq])?;
        let d_v = alloc_f32(dev, &[b, h, t, dv])?;
        let d_p = if dp > 0 {
            alloc_f32(dev, &[b, h, t, dp])?
        } else {
            alloc_f32(dev, &[1])?
        };
        let d_r = if dp > 0 {
            alloc_f32(dev, &[h, 2 * t - 1, dp])?
        } else {
            alloc_f32(dev, &[1])?
        };

        let params = RelPosSdpaParams {
            batch: b as u32,
            heads: h as u32,
            seq_len: t as u32,
            q_dim: dq as u32,
            v_dim: dv as u32,
            p_dim: dp as u32,
            chunk_size: self.cfg.chunk_size as u32,
            left_chunks: self.cfg.left_chunks as u32,
            scale: eff_scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let ops = Arc::clone(&self.ops);
        dev.enqueue_custom(
            &[q_f32, k_f32, v_f32, p_f32, r_f32, out_f32, lse_f32, &d_out],
            &[&delta, &d_q, &d_k, &d_v, &d_p, &d_r],
            move |batch, r, w| {
                ops.rel_pos_sdpa_bwd_f32(
                    batch, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], w[0], w[1], w[2], w[3],
                    w[4], w[5], params,
                )?;
                Ok(())
            },
        )?;

        let q_dt = tag_dtype(ctx.saved_u64().get(1).copied().unwrap_or(0));
        let k_dt = tag_dtype(ctx.saved_u64().get(2).copied().unwrap_or(0));
        let v_dt = tag_dtype(ctx.saved_u64().get(3).copied().unwrap_or(0));
        let mut grads = vec![
            Some(restore_dtype(Variable::constant(d_q), q_dt)?),
            Some(restore_dtype(Variable::constant(d_k), k_dt)?),
            Some(restore_dtype(Variable::constant(d_v), v_dt)?),
        ];
        if self.has_rel_pos {
            let p_dt = tag_dtype(ctx.saved_u64().get(4).copied().unwrap_or(0));
            let r_dt = tag_dtype(ctx.saved_u64().get(5).copied().unwrap_or(0));
            grads.push(Some(restore_dtype(Variable::constant(d_p), p_dt)?));
            grads.push(Some(restore_dtype(Variable::constant(d_r), r_dt)?));
        }
        Ok(grads)
    }
}

/// Convenience helper for $O(T)$-memory fused relative-position chunked-causal FlashAttention.
///
/// # Errors
/// Propagates kernel loading, validation, or execution errors.
#[track_caller]
pub fn rel_pos_sdpa<B: PrimBackend + TrainBackend>(
    q: &Variable<B>,
    k: &Variable<B>,
    v: &Variable<B>,
    p: Option<&Variable<B>>,
    r_proj: Option<&Variable<B>>,
    cfg: RelPosSdpaConfig,
) -> Result<Variable<B>> {
    let ops = Arc::new(q.device().backend().load_seq_block_ops()?);
    FusedRelPosSdpaFn::apply(ops, q, k, v, p, r_proj, cfg)
}
