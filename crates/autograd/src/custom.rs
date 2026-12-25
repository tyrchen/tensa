//! Extensible [`CustomFunction`] trait and built-in fused `tensa-ops` super-op autograd bridges
//! (`clade:DES-497`, M1-PR2).
//!
//! Allows hand-tuned fused GPU/CPU kernels (Apple 1.00 MiB Cut Cross-Entropy, FlashAttention-2 /
//! Metal 4 NAX SDPA, fused RMSNorm, fused SwiGLU/GeGLU, QLoRA QMM) to participate as first-class
//! differentiable nodes inside dynamic [`Variable`] graphs without breaking fusion or leaking
//! intermediate HBM allocations.
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use tensa_core::{Backend, CommandList, DType};
use tensa_ops::{
    CceParams, CceScratch, ReadoutLossMode, SdpaBwdParams, SdpaFwdParams, SdpaMaskMode,
    SharedTrainOps, TrainBackend,
};
use tensa_tensor::{Layout, PrimBackend, Tensor};

use crate::{
    context::is_grad_enabled,
    error::{AutogradError, Result},
    variable::{GradNode, Variable},
};

/// Saved tensor & metadata context passed between [`CustomFunction::forward`] and
/// [`CustomFunction::backward`].
#[derive(Debug)]
pub struct FunctionCtx<B: Backend> {
    saved_tensors: Vec<Tensor<B>>,
    saved_u64: Vec<u64>,
    saved_f32: Vec<f32>,
}

impl<B: Backend> Default for FunctionCtx<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B: Backend> FunctionCtx<B> {
    /// Creates an empty [`FunctionCtx`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            saved_tensors: Vec::new(),
            saved_u64: Vec::new(),
            saved_f32: Vec::new(),
        }
    }

    /// Saves tensors produced/consumed during forward for backward use.
    pub fn save_for_backward(&mut self, tensors: Vec<Tensor<B>>) {
        self.saved_tensors = tensors;
    }

    /// Previously saved tensors.
    #[must_use]
    pub fn saved_tensors(&self) -> &[Tensor<B>] {
        &self.saved_tensors
    }

    /// Saves an integer metadata value.
    pub fn push_u64(&mut self, v: u64) {
        self.saved_u64.push(v);
    }

    /// Previously saved integer metadata.
    #[must_use]
    pub fn saved_u64(&self) -> &[u64] {
        &self.saved_u64
    }

    /// Saves a float metadata value.
    pub fn push_f32(&mut self, v: f32) {
        self.saved_f32.push(v);
    }

    /// Previously saved float metadata.
    #[must_use]
    pub fn saved_f32(&self) -> &[f32] {
        &self.saved_f32
    }
}

/// User- or runtime-defined differentiable super-op plugging custom fused kernels directly into
/// the dynamic autograd tape (equivalent to `torch.autograd.Function`).
pub trait CustomFunction<B: PrimBackend>: Send + Sync + fmt::Debug + 'static {
    /// Human-readable operation name shown in graph diagnostics.
    fn name(&self) -> &'static str;

    /// Executes the forward pass on raw [`Tensor`] inputs, saving any backward state into `ctx`.
    ///
    /// # Errors
    /// Propagates tensor or backend errors.
    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>>;

    /// Computes input gradients given upstream `grad_output` and the saved `ctx`.
    ///
    /// # Errors
    /// Propagates tensor or backend errors.
    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>>;
}

/// Executes a [`CustomFunction`] on `inputs` and attaches its backward closure to the autograd
/// graph whenever gradient recording is active and any input requires gradients.
///
/// # Errors
/// Propagates forward execution errors.
pub fn apply_custom<B, F>(func: F, inputs: &[&Variable<B>]) -> Result<Variable<B>>
where
    B: PrimBackend,
    F: CustomFunction<B>,
{
    let raw_inputs: Vec<Tensor<B>> = inputs.iter().map(|v| v.data().clone()).collect();
    let mut ctx = FunctionCtx::new();
    let out = func.forward(&mut ctx, &raw_inputs)?;

    let needs_grad = is_grad_enabled() && inputs.iter().any(|v| v.requires_grad());
    let gnode = needs_grad.then(|| {
        let owned_inputs: Vec<Variable<B>> = inputs.iter().map(|&v| v.clone()).collect();
        let func = Arc::new(func);
        let ctx = Arc::new(ctx);
        let op_name = func.name();
        Arc::new(GradNode::new(op_name, owned_inputs, move |g| {
            func.backward(&ctx, g)
        }))
    });
    Ok(Variable::from_op(out, gnode))
}

// ================================================================================================
// Built-in Fused `tensa-ops` Super-Op Bridges
// ================================================================================================

/// Helper allocating a contiguous [`Tensor`] from the device's [`CachingAllocator`] for direct
/// fused kernel output writes.
fn alloc_tensor_buf<B: PrimBackend>(
    device: &tensa_tensor::Device<B>,
    dims: &[usize],
    dtype: DType,
) -> Result<Tensor<B>> {
    let elem_bytes = dtype.byte_size();
    let numel: usize = dims.iter().product();
    let pb = Arc::new(
        device
            .allocator()
            .alloc_zeroed(numel * elem_bytes, device.placement())?,
    );
    Ok(Tensor::from_storage(
        device.clone(),
        pb,
        Layout::contiguous(dims.to_vec()),
        dtype,
    )?)
}

/// Fused BF16 RMSNorm [`CustomFunction`] wrapping `SharedTrainOps::rmsnorm_bf16`,
/// `rmsnorm_inv_rms_bf16`, `rmsnorm_bwd_bf16`, and zero-atomic `rmsnorm_bwd_dw_bf16`.
///
/// Inputs: `[x: [..., D], weight: [D]]`.
pub struct FusedRmsNormFn<B: Backend> {
    train_ops: Arc<SharedTrainOps<B>>,
    eps: f32,
}

impl<B: Backend> fmt::Debug for FusedRmsNormFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedRmsNormFn")
            .field("eps", &self.eps)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedRmsNormFn<B> {
    /// Creates a fused RMSNorm super-op bound to `train_ops`.
    #[must_use]
    pub const fn new(train_ops: Arc<SharedTrainOps<B>>, eps: f32) -> Self {
        Self { train_ops, eps }
    }

    /// Applies fused RMSNorm to `(x, weight)` inside the autograd graph.
    ///
    /// # Errors
    /// Propagates shape or backend execution errors.
    pub fn apply(
        train_ops: Arc<SharedTrainOps<B>>,
        x: &Variable<B>,
        weight: &Variable<B>,
        eps: f32,
    ) -> Result<Variable<B>> {
        apply_custom(Self::new(train_ops, eps), &[x, weight])
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedRmsNormFn<B> {
    fn name(&self) -> &'static str {
        "FusedRmsNorm"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        if inputs.len() != 2 {
            return Err(AutogradError::InvalidGrad(
                "FusedRmsNorm expects 2 inputs (x, weight)".to_owned(),
            ));
        }
        let x_orig = &inputs[0];
        let w_orig = &inputs[1];
        if x_orig.rank() < 1 || w_orig.rank() != 1 {
            return Err(AutogradError::InvalidGrad(
                "FusedRmsNorm expects x rank >= 1 and 1D weight".to_owned(),
            ));
        }
        let d = *x_orig.dims().last().unwrap_or(&0);
        if w_orig.dims()[0] != d {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedRmsNorm weight len {} != x last dim {d}",
                w_orig.dims()[0]
            )));
        }
        let rows = x_orig.numel() / d.max(1);
        let x_bf16 = x_orig.to_dtype(DType::BF16)?.contiguous()?;
        let w_bf16 = w_orig.to_dtype(DType::BF16)?.contiguous()?;
        let y_bf16 = alloc_tensor_buf(x_orig.device(), x_orig.dims(), DType::BF16)?;

        x_orig.device().flush()?;
        let backend = x_orig.device().backend();
        let mut batch = backend.begin_batch()?;
        self.train_ops.rmsnorm_bf16(
            &mut batch,
            x_bf16.storage().view()?,
            w_bf16.storage().view()?,
            y_bf16.storage().view()?,
            rows,
            d,
            self.eps,
        )?;
        batch.commit_and_wait()?;

        ctx.save_for_backward(vec![x_bf16, w_bf16]);
        ctx.push_u64(u64::from(x_orig.dtype() == DType::F32));
        ctx.push_u64(u64::from(w_orig.dtype() == DType::F32));

        if x_orig.dtype() == DType::BF16 {
            Ok(y_bf16)
        } else {
            Ok(y_bf16.to_dtype(x_orig.dtype())?)
        }
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let x_bf16 = &ctx.saved_tensors()[0];
        let w_bf16 = &ctx.saved_tensors()[1];
        let x_was_f32 = ctx.saved_u64()[0] != 0;
        let w_was_f32 = ctx.saved_u64()[1] != 0;
        let d = *x_bf16.dims().last().unwrap_or(&0);
        let rows = x_bf16.numel() / d.max(1);
        let dev = x_bf16.device();
        let backend = dev.backend();

        let dy_bf16 = grad_output.data().to_dtype(DType::BF16)?.contiguous()?;
        let dx_bf16 = alloc_tensor_buf(dev, x_bf16.dims(), DType::BF16)?;
        let inv_rms = alloc_tensor_buf(dev, &[rows], DType::F32)?;
        let dw_f32 = alloc_tensor_buf(dev, &[d], DType::F32)?;

        dev.flush()?;
        let mut batch = backend.begin_batch()?;
        self.train_ops.rmsnorm_bwd_bf16(
            &mut batch,
            x_bf16.storage().view()?,
            w_bf16.storage().view()?,
            dy_bf16.storage().view()?,
            dx_bf16.storage().view()?,
            rows,
            d,
            true,
            self.eps,
            0.0,
        )?;
        self.train_ops.rmsnorm_inv_rms_bf16(
            &mut batch,
            x_bf16.storage().view()?,
            inv_rms.storage().view()?,
            rows,
            d,
            self.eps,
        )?;
        batch.barrier()?;
        self.train_ops.rmsnorm_bwd_dw_bf16(
            &mut batch,
            x_bf16.storage().view()?,
            dy_bf16.storage().view()?,
            inv_rms.storage().view()?,
            dw_f32.storage().view()?,
            rows,
            d,
            self.eps,
            0.0,
        )?;
        batch.commit_and_wait()?;

        let dx = if x_was_f32 {
            dx_bf16.to_dtype(DType::F32)?
        } else {
            dx_bf16
        };
        let dw = if w_was_f32 {
            dw_f32
        } else {
            dw_f32.to_dtype(DType::BF16)?
        };
        Ok(vec![
            Some(Variable::constant(dx)),
            Some(Variable::constant(dw)),
        ])
    }
}

/// Fused BF16 SwiGLU (`silu(gate) * up`) [`CustomFunction`] wrapping `SharedTrainOps::swiglu_bf16`
/// and `swiglu_bwd_bf16`.
pub struct FusedSwiGluFn<B: Backend> {
    train_ops: Arc<SharedTrainOps<B>>,
}

impl<B: Backend> fmt::Debug for FusedSwiGluFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedSwiGluFn").finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedSwiGluFn<B> {
    /// Applies fused SwiGLU to `(gate, up)` inside the autograd graph.
    ///
    /// # Errors
    /// Propagates shape or backend execution errors.
    pub fn apply(
        train_ops: Arc<SharedTrainOps<B>>,
        gate: &Variable<B>,
        up: &Variable<B>,
    ) -> Result<Variable<B>> {
        apply_custom(Self { train_ops }, &[gate, up])
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedSwiGluFn<B> {
    fn name(&self) -> &'static str {
        "FusedSwiGlu"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        if inputs.len() != 2 || inputs[0].dims() != inputs[1].dims() {
            return Err(AutogradError::InvalidGrad(
                "FusedSwiGlu expects 2 equal-shaped inputs (gate, up)".to_owned(),
            ));
        }
        let g_orig = &inputs[0];
        let u_orig = &inputs[1];
        let dev = g_orig.device();
        let g_bf16 = g_orig.to_dtype(DType::BF16)?.contiguous()?;
        let u_bf16 = u_orig.to_dtype(DType::BF16)?.contiguous()?;
        let out_bf16 = alloc_tensor_buf(dev, g_orig.dims(), DType::BF16)?;

        dev.flush()?;
        let mut batch = dev.backend().begin_batch()?;
        self.train_ops.swiglu_bf16(
            &mut batch,
            g_bf16.storage().view()?,
            u_bf16.storage().view()?,
            out_bf16.storage().view()?,
            g_bf16.numel(),
        )?;
        batch.commit_and_wait()?;

        ctx.save_for_backward(vec![g_bf16, u_bf16]);
        ctx.push_u64(u64::from(g_orig.dtype() == DType::F32));
        if g_orig.dtype() == DType::BF16 {
            Ok(out_bf16)
        } else {
            Ok(out_bf16.to_dtype(g_orig.dtype())?)
        }
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let g_bf16 = &ctx.saved_tensors()[0];
        let u_bf16 = &ctx.saved_tensors()[1];
        let was_f32 = ctx.saved_u64()[0] != 0;
        let dev = g_bf16.device();
        let dy_bf16 = grad_output.data().to_dtype(DType::BF16)?.contiguous()?;
        let dg_bf16 = alloc_tensor_buf(dev, g_bf16.dims(), DType::BF16)?;
        let du_bf16 = alloc_tensor_buf(dev, u_bf16.dims(), DType::BF16)?;

        dev.flush()?;
        let mut batch = dev.backend().begin_batch()?;
        self.train_ops.swiglu_bwd_bf16(
            &mut batch,
            g_bf16.storage().view()?,
            u_bf16.storage().view()?,
            dy_bf16.storage().view()?,
            dg_bf16.storage().view()?,
            du_bf16.storage().view()?,
            g_bf16.numel(),
        )?;
        batch.commit_and_wait()?;

        let (dg, du) = if was_f32 {
            (dg_bf16.to_dtype(DType::F32)?, du_bf16.to_dtype(DType::F32)?)
        } else {
            (dg_bf16, du_bf16)
        };
        Ok(vec![
            Some(Variable::constant(dg)),
            Some(Variable::constant(du)),
        ])
    }
}

/// Fused Apple 1.00 MiB Cut Cross-Entropy (CCE) [`CustomFunction`] wrapping
/// `SharedTrainOps::chunked_ce_bwd_bf16` — computes exact mean cross-entropy loss AND exact
/// `d_hidden` + `d_lm_head` without ever materializing `[S, V]` logits in HBM.
///
/// Inputs: `[hidden: [S, D], lm_head_w: [V, D]]`.
pub struct FusedAppleCceFn<B: Backend> {
    train_ops: Arc<SharedTrainOps<B>>,
    targets: Tensor<B>,
    softcap: f32,
    temperature: f32,
}

impl<B: Backend> fmt::Debug for FusedAppleCceFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedAppleCceFn")
            .field("softcap", &self.softcap)
            .field("temperature", &self.temperature)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedAppleCceFn<B> {
    /// Applies Apple Cut Cross-Entropy (1.00 MiB logit workspace) directly to `(hidden, lm_head_w)`
    /// inside the dynamic autograd graph.
    ///
    /// # Errors
    /// Propagates shape, dtype, or backend execution errors.
    pub fn apply(
        train_ops: Arc<SharedTrainOps<B>>,
        hidden: &Variable<B>,
        lm_head_w: &Variable<B>,
        targets: &Tensor<B>,
        softcap: f32,
        temperature: f32,
    ) -> Result<Variable<B>> {
        apply_custom(
            Self {
                train_ops,
                targets: targets.clone(),
                softcap,
                temperature,
            },
            &[hidden, lm_head_w],
        )
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedAppleCceFn<B> {
    fn name(&self) -> &'static str {
        "FusedAppleCCE"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        if inputs.len() != 2 || inputs[0].rank() != 2 || inputs[1].rank() != 2 {
            return Err(AutogradError::InvalidGrad(
                "FusedAppleCCE expects hidden [S, D] and lm_head_w [V, D]".to_owned(),
            ));
        }
        let h_orig = &inputs[0];
        let w_orig = &inputs[1];
        let s = h_orig.dims()[0];
        let d = h_orig.dims()[1];
        let v = w_orig.dims()[0];
        if w_orig.dims()[1] != d || self.targets.dims() != [s] {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedAppleCCE shape mismatch: hidden={:?}, lm_head={:?}, targets={:?}",
                h_orig.dims(),
                w_orig.dims(),
                self.targets.dims()
            )));
        }
        let dev = h_orig.device();
        let backend = dev.backend();
        let h_bf16 = h_orig.to_dtype(DType::BF16)?.contiguous()?;
        let w_bf16 = w_orig.to_dtype(DType::BF16)?.contiguous()?;
        let tgt_c = self.targets.contiguous()?;

        let inv_s = 1.0_f32 / (s.max(1) as f32);
        let row_weights = Tensor::full(dev, [s], inv_s)?;
        let d_hidden_bf16 = alloc_tensor_buf(dev, &[s, d], DType::BF16)?;
        let d_lm_head_f32 = alloc_tensor_buf(dev, &[v, d], DType::F32)?;
        let loss_out = alloc_tensor_buf(dev, &[s], DType::F32)?;
        let logprob_out = alloc_tensor_buf(dev, &[s], DType::F32)?;
        let scratch = CceScratch::with_defaults(backend.as_ref())?;

        let params = CceParams {
            seq_len: s,
            vocab: v,
            hidden_dim: d,
            mode: ReadoutLossMode::CrossEntropy,
            softcap: self.softcap,
            temperature: self.temperature,
        };
        dev.flush()?;
        let mut batch = backend.begin_batch()?;
        self.train_ops.chunked_ce_bwd_bf16(
            &mut batch,
            h_bf16.storage().buffer(),
            w_bf16.storage().buffer(),
            tgt_c.storage().buffer(),
            row_weights.storage().buffer(),
            d_hidden_bf16.storage().buffer(),
            Some(d_lm_head_f32.storage().buffer()),
            loss_out.storage().buffer(),
            logprob_out.storage().buffer(),
            &scratch,
            &params,
        )?;
        batch.commit_and_wait()?;

        let d_hidden = if h_orig.dtype() == DType::F32 {
            d_hidden_bf16.to_dtype(DType::F32)?
        } else {
            d_hidden_bf16
        };
        let d_lm_head = if w_orig.dtype() == DType::F32 {
            d_lm_head_f32
        } else {
            d_lm_head_f32.to_dtype(w_orig.dtype())?
        };
        ctx.save_for_backward(vec![d_hidden, d_lm_head]);
        Ok(loss_out.sum_all()?)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let dh = Variable::constant(ctx.saved_tensors()[0].clone());
        let dw = Variable::constant(ctx.saved_tensors()[1].clone());
        Ok(vec![Some(dh.mul(grad_output)?), Some(dw.mul(grad_output)?)])
    }
}

/// Fused FlashAttention-2 / Metal 4 NAX Causal GQA SDPA [`CustomFunction`] wrapping
/// `SharedTrainOps::sdpa_fwd_causal_bf16`, `sdpa_bwd_dq_lse_bf16`, and zero-atomic
/// `sdpa_bwd_dkv_bf16`.
///
/// Inputs: `[q: [S, H_q, D], k: [S, H_kv, D], v: [S, H_kv, D]]`.
pub struct FusedCausalSdpaFn<B: Backend> {
    train_ops: Arc<SharedTrainOps<B>>,
    scale: f32,
}

impl<B: Backend> fmt::Debug for FusedCausalSdpaFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedCausalSdpaFn")
            .field("scale", &self.scale)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedCausalSdpaFn<B> {
    /// Applies fused causal GQA SDPA to `(q, k, v)` (`[S, H, D]`) inside the autograd graph.
    ///
    /// # Errors
    /// Propagates shape or backend execution errors.
    pub fn apply(
        train_ops: Arc<SharedTrainOps<B>>,
        q: &Variable<B>,
        k: &Variable<B>,
        v: &Variable<B>,
        scale: Option<f32>,
    ) -> Result<Variable<B>> {
        let d = *q.dims().last().unwrap_or(&1);
        let sc = scale.unwrap_or_else(|| 1.0 / (d as f32).sqrt());
        apply_custom(
            Self {
                train_ops,
                scale: sc,
            },
            &[q, k, v],
        )
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedCausalSdpaFn<B> {
    fn name(&self) -> &'static str {
        "FusedCausalSDPA"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        if inputs.len() != 3
            || inputs[0].rank() != 3
            || inputs[1].rank() != 3
            || inputs[2].rank() != 3
        {
            return Err(AutogradError::InvalidGrad(
                "FusedCausalSDPA expects 3D q/k/v [S, H, D]".to_owned(),
            ));
        }
        let (q_o, k_o, v_o) = (&inputs[0], &inputs[1], &inputs[2]);
        let s = q_o.dims()[0];
        let n_heads = q_o.dims()[1];
        let head_dim = q_o.dims()[2];
        let kv_len = k_o.dims()[0];
        let kv_heads = k_o.dims()[1];
        let dev = q_o.device();

        let q_bf16 = q_o.to_dtype(DType::BF16)?.contiguous()?;
        let k_bf16 = k_o.to_dtype(DType::BF16)?.contiguous()?;
        let v_bf16 = v_o.to_dtype(DType::BF16)?.contiguous()?;
        let o_bf16 = alloc_tensor_buf(dev, &[s, n_heads, head_dim], DType::BF16)?;
        let lse_f32 = alloc_tensor_buf(dev, &[s, n_heads], DType::F32)?;

        let fwd_p = SdpaFwdParams {
            q_len: s as u32,
            kv_len: kv_len as u32,
            n_heads: n_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: head_dim as u32,
            q_pos_offset: 0,
            scale: self.scale,
            _pad: 0,
        };
        dev.flush()?;
        let mut batch = dev.backend().begin_batch()?;
        self.train_ops.sdpa_fwd_causal_bf16(
            &mut batch,
            q_bf16.storage().view()?,
            k_bf16.storage().view()?,
            v_bf16.storage().view()?,
            o_bf16.storage().view()?,
            lse_f32.storage().view()?,
            &fwd_p,
        )?;
        batch.commit_and_wait()?;

        ctx.save_for_backward(vec![q_bf16, k_bf16, v_bf16, o_bf16.clone()]);
        ctx.push_u64(u64::from(q_o.dtype() == DType::F32));
        if q_o.dtype() == DType::BF16 {
            Ok(o_bf16)
        } else {
            Ok(o_bf16.to_dtype(q_o.dtype())?)
        }
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let q = &ctx.saved_tensors()[0];
        let k = &ctx.saved_tensors()[1];
        let v = &ctx.saved_tensors()[2];
        let o = &ctx.saved_tensors()[3];
        let was_f32 = ctx.saved_u64()[0] != 0;
        let s = q.dims()[0];
        let n_heads = q.dims()[1];
        let head_dim = q.dims()[2];
        let kv_len = k.dims()[0];
        let kv_heads = k.dims()[1];
        let dev = q.device();

        let do_bf16 = grad_output.data().to_dtype(DType::BF16)?.contiguous()?;
        let dq_bf16 = alloc_tensor_buf(dev, q.dims(), DType::BF16)?;
        let lse_f32 = alloc_tensor_buf(dev, &[s, n_heads], DType::F32)?;
        let delta_f32 = alloc_tensor_buf(dev, &[s, n_heads], DType::F32)?;
        let dk_f32 = alloc_tensor_buf(dev, k.dims(), DType::F32)?;
        let dv_f32 = alloc_tensor_buf(dev, v.dims(), DType::F32)?;

        let bwd_p = SdpaBwdParams {
            q_len: s as u32,
            kv_len: kv_len as u32,
            n_heads: n_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: head_dim as u32,
            mask_mode: SdpaMaskMode::Causal as u32,
            split_or_window: 0,
            accumulate_kv: 0,
            scale: self.scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        dev.flush()?;
        let mut batch = dev.backend().begin_batch()?;
        self.train_ops.sdpa_bwd_dq_lse_bf16(
            &mut batch,
            q.storage().view()?,
            k.storage().view()?,
            v.storage().view()?,
            o.storage().view()?,
            do_bf16.storage().view()?,
            dq_bf16.storage().view()?,
            lse_f32.storage().view()?,
            delta_f32.storage().view()?,
            &bwd_p,
        )?;
        batch.barrier()?;
        self.train_ops.sdpa_bwd_dkv_bf16(
            &mut batch,
            q.storage().view()?,
            k.storage().view()?,
            v.storage().view()?,
            do_bf16.storage().view()?,
            lse_f32.storage().view()?,
            delta_f32.storage().view()?,
            dk_f32.storage().view()?,
            dv_f32.storage().view()?,
            &bwd_p,
        )?;
        batch.commit_and_wait()?;

        let (dq, dk, dv) = if was_f32 {
            (dq_bf16.to_dtype(DType::F32)?, dk_f32, dv_f32)
        } else {
            (
                dq_bf16,
                dk_f32.to_dtype(DType::BF16)?,
                dv_f32.to_dtype(DType::BF16)?,
            )
        };
        Ok(vec![
            Some(Variable::constant(dq)),
            Some(Variable::constant(dk)),
            Some(Variable::constant(dv)),
        ])
    }
}
