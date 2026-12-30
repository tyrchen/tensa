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
    #[track_caller]
    pub fn save_for_backward(&mut self, tensors: Vec<Tensor<B>>) {
        self.saved_tensors = tensors;
    }

    /// Previously saved tensors.
    #[must_use]
    #[track_caller]
    pub fn saved_tensors(&self) -> &[Tensor<B>] {
        &self.saved_tensors
    }

    /// Saves an integer metadata value.
    #[track_caller]
    pub fn push_u64(&mut self, v: u64) {
        self.saved_u64.push(v);
    }

    /// Previously saved integer metadata.
    #[must_use]
    #[track_caller]
    pub fn saved_u64(&self) -> &[u64] {
        &self.saved_u64
    }

    /// Saves a float metadata value.
    #[track_caller]
    pub fn push_f32(&mut self, v: f32) {
        self.saved_f32.push(v);
    }

    /// Previously saved float metadata.
    #[must_use]
    #[track_caller]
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
#[track_caller]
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
    #[track_caller]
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

        let train_ops = Arc::clone(&self.train_ops);
        let eps = self.eps;
        x_orig
            .device()
            .enqueue_custom(&[&x_bf16, &w_bf16], &[&y_bf16], move |batch, r, w| {
                train_ops.rmsnorm_bf16(batch, r[0], r[1], w[0], rows, d, eps)?;
                Ok(())
            })?;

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

        let dy_bf16 = grad_output.data().to_dtype(DType::BF16)?.contiguous()?;
        let dx_bf16 = alloc_tensor_buf(dev, x_bf16.dims(), DType::BF16)?;
        let inv_rms = alloc_tensor_buf(dev, &[rows], DType::F32)?;
        let dw_f32 = alloc_tensor_buf(dev, &[d], DType::F32)?;

        let train_ops = Arc::clone(&self.train_ops);
        let eps = self.eps;
        dev.enqueue_custom(
            &[x_bf16, w_bf16, &dy_bf16],
            &[&dx_bf16, &inv_rms, &dw_f32],
            move |batch, r, w| {
                train_ops
                    .rmsnorm_bwd_bf16(batch, r[0], r[1], r[2], w[0], rows, d, true, eps, 0.0)?;
                train_ops.rmsnorm_inv_rms_bf16(batch, r[0], w[1], rows, d, eps)?;
                batch.barrier()?;
                train_ops.rmsnorm_bwd_dw_bf16(batch, r[0], r[2], w[1], w[2], rows, d, eps, 0.0)?;
                Ok(())
            },
        )?;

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
    #[track_caller]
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

        let train_ops = Arc::clone(&self.train_ops);
        let count = g_bf16.numel();
        dev.enqueue_custom(&[&g_bf16, &u_bf16], &[&out_bf16], move |batch, r, w| {
            train_ops.swiglu_bf16(batch, r[0], r[1], w[0], count)?;
            Ok(())
        })?;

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

        let train_ops = Arc::clone(&self.train_ops);
        let count = g_bf16.numel();
        dev.enqueue_custom(
            &[g_bf16, u_bf16, &dy_bf16],
            &[&dg_bf16, &du_bf16],
            move |batch, r, w| {
                train_ops.swiglu_bwd_bf16(batch, r[0], r[1], r[2], w[0], w[1], count)?;
                Ok(())
            },
        )?;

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

/// Extended configuration options for [`FusedAppleCceFn::apply_with_options`].
#[derive(Debug, Clone, Copy)]
pub struct FusedAppleCceOptions<'a, B: Backend> {
    /// Optional logit softcap (`<= 0.0` disables softcapping).
    pub softcap: f32,
    /// Softmax temperature divisor (`> 0.0`, default `1.0`).
    pub temperature: f32,
    /// Label smoothing factor in `[0.0, 1.0)` (`0.0` disables).
    pub label_smoothing: f32,
    /// Optional differentiable output projection bias `[V]`.
    pub bias: Option<&'a Variable<B>>,
    /// Optional per-position loss/mask weights `[S]`.
    ///
    /// When `None`, every position receives uniform weight `1.0 / S` (mean cross-entropy over
    /// `S`). When `Some(w)`, the scalar loss is `sum_r w[r] * ce_r` (so passing `mask /
    /// mask.sum()` yields masked mean and `mask` yields masked sum without extra passes).
    pub token_weights: Option<&'a Tensor<B>>,
}

impl<B: Backend> Default for FusedAppleCceOptions<'_, B> {
    fn default() -> Self {
        Self {
            softcap: 0.0,
            temperature: 1.0,
            label_smoothing: 0.0,
            bias: None,
            token_weights: None,
        }
    }
}

/// Fused Apple 1.00 MiB Cut Cross-Entropy (CCE) [`CustomFunction`] wrapping
/// `SharedTrainOps::chunked_ce_bwd_bf16_full` — computes exact cross-entropy loss AND exact
/// `d_hidden` + `d_lm_head` (+ optional `d_bias`) without ever materializing `[S, V]` logits in
/// HBM, with optional `label_smoothing`, output `bias`, and per-token `token_weights`.
///
/// Inputs: `[hidden: [S, D], lm_head_w: [V, D]]` (or `[hidden, lm_head_w, bias: [V]]`).
pub struct FusedAppleCceFn<B: Backend> {
    train_ops: Arc<SharedTrainOps<B>>,
    targets: Tensor<B>,
    token_weights: Option<Tensor<B>>,
    softcap: f32,
    temperature: f32,
    label_smoothing: f32,
}

impl<B: Backend> fmt::Debug for FusedAppleCceFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedAppleCceFn")
            .field("softcap", &self.softcap)
            .field("temperature", &self.temperature)
            .field("label_smoothing", &self.label_smoothing)
            .field("has_token_weights", &self.token_weights.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedAppleCceFn<B> {
    /// Applies Apple Cut Cross-Entropy (1.00 MiB logit workspace) directly to `(hidden, lm_head_w)`
    /// inside the dynamic autograd graph.
    ///
    /// # Errors
    /// Propagates shape, dtype, or backend execution errors.
    #[track_caller]
    pub fn apply(
        train_ops: Arc<SharedTrainOps<B>>,
        hidden: &Variable<B>,
        lm_head_w: &Variable<B>,
        targets: &Tensor<B>,
        softcap: f32,
        temperature: f32,
    ) -> Result<Variable<B>> {
        Self::apply_with_options(
            train_ops,
            hidden,
            lm_head_w,
            targets,
            FusedAppleCceOptions {
                softcap,
                temperature,
                ..FusedAppleCceOptions::default()
            },
        )
    }

    /// Applies extended Apple Cut Cross-Entropy supporting optional `label_smoothing`,
    /// differentiable output `bias: [V]`, and per-token `token_weights: [S]` inside a single ~1 MiB
    /// tiled pass without materializing `[S, V]` logits.
    ///
    /// # Errors
    /// Propagates shape, dtype, parameter validation, or backend execution errors.
    #[track_caller]
    pub fn apply_with_options(
        train_ops: Arc<SharedTrainOps<B>>,
        hidden: &Variable<B>,
        lm_head_w: &Variable<B>,
        targets: &Tensor<B>,
        opts: FusedAppleCceOptions<'_, B>,
    ) -> Result<Variable<B>> {
        if !opts.label_smoothing.is_finite() || !(0.0..1.0).contains(&opts.label_smoothing) {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedAppleCCE label_smoothing must be finite in [0.0, 1.0), got {}",
                opts.label_smoothing
            )));
        }
        let func = Self {
            train_ops,
            targets: targets.clone(),
            token_weights: opts.token_weights.cloned(),
            softcap: opts.softcap,
            temperature: opts.temperature,
            label_smoothing: opts.label_smoothing,
        };
        match opts.bias {
            Some(bias) => apply_custom(func, &[hidden, lm_head_w, bias]),
            None => apply_custom(func, &[hidden, lm_head_w]),
        }
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedAppleCceFn<B> {
    fn name(&self) -> &'static str {
        "FusedAppleCCE"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        if (inputs.len() != 2 && inputs.len() != 3)
            || inputs[0].rank() != 2
            || inputs[1].rank() != 2
        {
            return Err(AutogradError::InvalidGrad(
                "FusedAppleCCE expects hidden [S, D], lm_head_w [V, D], and optional bias [V]"
                    .to_owned(),
            ));
        }
        let h_orig = &inputs[0];
        let w_orig = &inputs[1];
        let b_orig = inputs.get(2);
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
        if !matches!(self.targets.dtype(), DType::U32 | DType::I32) {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedAppleCCE expects U32 or I32 targets, got {:?}",
                self.targets.dtype()
            )));
        }
        if let Some(b) = b_orig
            && b.dims() != [v]
        {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedAppleCCE bias shape mismatch: expected [{v}], got {:?}",
                b.dims()
            )));
        }
        if let Some(tw) = &self.token_weights
            && tw.dims() != [s]
        {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedAppleCCE token_weights shape mismatch: expected [{s}], got {:?}",
                tw.dims()
            )));
        }
        let dev = h_orig.device();
        let backend = dev.backend();
        let h_bf16 = h_orig.to_dtype(DType::BF16)?.contiguous()?;
        let w_bf16 = w_orig.to_dtype(DType::BF16)?.contiguous()?;
        let b_bf16 = match b_orig {
            Some(b) => Some(b.to_dtype(DType::BF16)?.contiguous()?),
            None => None,
        };
        let tgt_c = self.targets.contiguous()?;

        let row_weights = match &self.token_weights {
            Some(tw) => {
                if tw.dtype() == DType::F32 {
                    tw.contiguous()?
                } else {
                    tw.to_dtype(DType::F32)?.contiguous()?
                }
            }
            None => {
                let inv_s = 1.0_f32 / (s.max(1) as f32);
                Tensor::full(dev, [s], inv_s)?
            }
        };
        let d_hidden_bf16 = alloc_tensor_buf(dev, &[s, d], DType::BF16)?;
        let d_lm_head_f32 = alloc_tensor_buf(dev, &[v, d], DType::F32)?;
        let d_bias_f32 = match b_orig {
            Some(_) => Some(alloc_tensor_buf(dev, &[v], DType::F32)?),
            None => None,
        };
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
        self.train_ops.chunked_ce_bwd_bf16_full(
            &mut batch,
            h_bf16.storage().buffer(),
            w_bf16.storage().buffer(),
            b_bf16.as_ref().map(|b| b.storage().buffer()),
            tgt_c.storage().buffer(),
            row_weights.storage().buffer(),
            d_hidden_bf16.storage().buffer(),
            Some(d_lm_head_f32.storage().buffer()),
            d_bias_f32.as_ref().map(|db| db.storage().buffer()),
            loss_out.storage().buffer(),
            logprob_out.storage().buffer(),
            &scratch,
            &params,
            false,
            0.0,
            0.0,
            self.label_smoothing,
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
        let mut saved = vec![d_hidden, d_lm_head];
        if let (Some(b), Some(db_f32)) = (b_orig, d_bias_f32) {
            let d_bias = if b.dtype() == DType::F32 {
                db_f32
            } else {
                db_f32.to_dtype(b.dtype())?
            };
            saved.push(d_bias);
        }
        ctx.save_for_backward(saved);
        Ok(loss_out.sum_all()?)
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let dh = Variable::constant(saved[0].clone());
        let dw = Variable::constant(saved[1].clone());
        let mut grads = vec![Some(dh.mul(grad_output)?), Some(dw.mul(grad_output)?)];
        if let Some(db_t) = saved.get(2) {
            let db = Variable::constant(db_t.clone());
            grads.push(Some(db.mul(grad_output)?));
        }
        Ok(grads)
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
    #[track_caller]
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
        let train_ops = Arc::clone(&self.train_ops);
        dev.enqueue_custom(
            &[&q_bf16, &k_bf16, &v_bf16],
            &[&o_bf16, &lse_f32],
            move |batch, r, w| {
                train_ops.sdpa_fwd_causal_bf16(batch, r[0], r[1], r[2], w[0], w[1], &fwd_p)?;
                Ok(())
            },
        )?;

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
        let train_ops = Arc::clone(&self.train_ops);
        dev.enqueue_custom(
            &[q, k, v, o, &do_bf16],
            &[&dq_bf16, &lse_f32, &delta_f32, &dk_f32, &dv_f32],
            move |batch, r, w| {
                train_ops.sdpa_bwd_dq_lse_bf16(
                    batch, r[0], r[1], r[2], r[3], r[4], w[0], w[1], w[2], &bwd_p,
                )?;
                batch.barrier()?;
                train_ops.sdpa_bwd_dkv_bf16(
                    batch, r[0], r[1], r[2], r[4], w[1], w[2], w[3], w[4], &bwd_p,
                )?;
                Ok(())
            },
        )?;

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
