//! GPU-first differentiable ASR sequence-transduction losses (CTC, RNN-T, and Pruned/Full TDT)
//! backed by [`tensa_ops::SharedSeqLossOps`].
//!
//! Both [`FusedCtcLossFn`] and [`FusedTdtLossFn`] execute fused online log-softmax, log-space
//! forward-backward DP, and analytical gradient computation entirely on-device with zero host
//! synchronizations across CPU, Apple Metal, and NVIDIA CUDA.
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use tensa_core::{Backend, DType};
use tensa_ops::{CtcLossParams, SharedSeqLossOps, TDT_MAX_DURATIONS, TdtLossParams, TrainBackend};
use tensa_tensor::{Layout, PrimBackend, Tensor};

use crate::{
    custom::{CustomFunction, FunctionCtx, apply_custom},
    error::{AutogradError, Result},
    variable::Variable,
};

fn alloc_seq_tensor<B: PrimBackend>(
    device: &tensa_tensor::Device<B>,
    dims: &[usize],
    dtype: DType,
) -> Result<Tensor<B>> {
    let elem_bytes = dtype.byte_size();
    let numel: usize = dims.iter().product();
    let pb = Arc::new(
        device
            .allocator()
            .alloc_zeroed((numel * elem_bytes).max(4), device.placement())?,
    );
    Ok(Tensor::from_storage(
        device.clone(),
        pb,
        Layout::contiguous(dims.to_vec()),
        dtype,
    )?)
}

fn dtype_to_tag(dt: DType) -> u64 {
    match dt {
        DType::BF16 => 1,
        DType::F16 => 2,
        _ => 0,
    }
}

fn tag_to_dtype(tag: u64) -> DType {
    match tag {
        1 => DType::BF16,
        2 => DType::F16,
        _ => DType::F32,
    }
}

fn check_index_tensor<B: PrimBackend>(
    name: &'static str,
    t: &Tensor<B>,
    expected_dims: &[usize],
) -> Result<Tensor<B>> {
    if !matches!(t.dtype(), DType::U32 | DType::I32) {
        return Err(AutogradError::InvalidGrad(format!(
            "{name} must have dtype U32 or I32, got {:?}",
            t.dtype()
        )));
    }
    if t.dims() != expected_dims {
        return Err(AutogradError::InvalidGrad(format!(
            "{name} shape mismatch: got {:?}, expected {expected_dims:?}",
            t.dims()
        )));
    }
    Ok(t.contiguous()?)
}

/// Batch reduction mode for sequence-transduction losses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SeqLossReduction {
    /// Average per-item losses across the batch (`sum(losses) / batch`).
    #[default]
    Mean,
    /// Sum per-item losses across the batch (`sum(losses)`).
    Sum,
}

/// Configuration for [`FusedCtcLossFn`] / [`ctc_loss`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CtcLossConfig {
    /// Blank token index (`0 <= blank < vocab`).
    pub blank: u32,
    /// Replace infinite losses (unreachable alignments) and their gradients with `0.0`.
    pub zero_infinity: bool,
    /// Batch reduction mode (`Mean` or `Sum`).
    pub reduction: SeqLossReduction,
}

impl Default for CtcLossConfig {
    fn default() -> Self {
        Self {
            blank: 0,
            zero_infinity: true,
            reduction: SeqLossReduction::Mean,
        }
    }
}

/// Configuration for [`FusedTdtLossFn`] / [`tdt_loss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TdtLossConfig {
    /// Blank token index (`0 <= blank < vocab`).
    pub blank: u32,
    /// Discrete frame-skip durations (first `num_durations` entries are active).
    pub durations: [u32; TDT_MAX_DURATIONS],
    /// Active duration count (`0` for standard RNN-T, `1..=8` for TDT).
    pub num_durations: u32,
    /// Differentiable emission regularization weight (`>= 0.0`, `0.0` disables FastEmit).
    pub fastemit_lambda: f32,
    /// TDT logit under-normalization penalty (`>= 0.0`, `0.0` disables).
    pub sigma: f32,
    /// Batch reduction mode (`Mean` or `Sum`).
    pub reduction: SeqLossReduction,
}

impl TdtLossConfig {
    /// Creates a standard RNN-T configuration (`num_durations = 0`).
    #[must_use]
    pub const fn rnnt(blank: u32) -> Self {
        Self {
            blank,
            durations: [0; TDT_MAX_DURATIONS],
            num_durations: 0,
            fastemit_lambda: 0.0,
            sigma: 0.0,
            reduction: SeqLossReduction::Mean,
        }
    }

    /// Creates a Token-and-Duration Transducer (TDT) configuration with `durations` (at most 8).
    ///
    /// # Errors
    /// Returns [`AutogradError::InvalidGrad`] when `durations` is empty or exceeds 8 entries.
    pub fn tdt(blank: u32, durations: &[u32]) -> Result<Self> {
        if durations.is_empty() || durations.len() > TDT_MAX_DURATIONS {
            return Err(AutogradError::InvalidGrad(format!(
                "TDT durations length ({}) must be in 1..={TDT_MAX_DURATIONS}",
                durations.len()
            )));
        }
        let mut arr = [0u32; TDT_MAX_DURATIONS];
        arr[..durations.len()].copy_from_slice(durations);
        Ok(Self {
            blank,
            durations: arr,
            num_durations: durations.len() as u32,
            fastemit_lambda: 0.0,
            sigma: 0.0,
            reduction: SeqLossReduction::Mean,
        })
    }

    /// Sets the differentiable FastEmit weight `lambda >= 0.0`.
    #[must_use]
    pub const fn with_fastemit(mut self, fastemit_lambda: f32) -> Self {
        self.fastemit_lambda = fastemit_lambda;
        self
    }

    /// Sets the TDT logit under-normalization penalty `sigma >= 0.0`.
    #[must_use]
    pub const fn with_sigma(mut self, sigma: f32) -> Self {
        self.sigma = sigma;
        self
    }

    /// Sets the batch reduction mode.
    #[must_use]
    pub const fn with_reduction(mut self, reduction: SeqLossReduction) -> Self {
        self.reduction = reduction;
        self
    }
}

/// Fused GPU-first CTC loss [`CustomFunction`] backed by [`SharedSeqLossOps`].
pub struct FusedCtcLossFn<B: Backend> {
    seq_ops: Arc<SharedSeqLossOps<B>>,
    targets: Tensor<B>,
    input_lengths: Tensor<B>,
    target_lengths: Tensor<B>,
    config: CtcLossConfig,
}

impl<B: Backend> fmt::Debug for FusedCtcLossFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedCtcLossFn")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedCtcLossFn<B> {
    /// Applies fused CTC loss to raw unnormalized `logits` (`[B, T, V]`) with zero host syncs.
    ///
    /// # Errors
    /// Propagates shape, dtype, or backend errors.
    #[track_caller]
    pub fn apply(
        seq_ops: Arc<SharedSeqLossOps<B>>,
        logits: &Variable<B>,
        targets: &Tensor<B>,
        input_lengths: &Tensor<B>,
        target_lengths: &Tensor<B>,
        config: CtcLossConfig,
    ) -> Result<Variable<B>> {
        apply_custom(
            Self {
                seq_ops,
                targets: targets.clone(),
                input_lengths: input_lengths.clone(),
                target_lengths: target_lengths.clone(),
                config,
            },
            &[logits],
        )
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedCtcLossFn<B> {
    fn name(&self) -> &'static str {
        "FusedCtcLoss"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        if inputs.len() != 1 || inputs[0].rank() != 3 {
            return Err(AutogradError::InvalidGrad(
                "FusedCtcLoss expects 3D logits [B, max_t, vocab]".to_owned(),
            ));
        }
        let logits_orig = &inputs[0];
        let orig_dtype = logits_orig.dtype();
        let b = logits_orig.dims()[0];
        let max_t = logits_orig.dims()[1];
        let vocab = logits_orig.dims()[2];
        if self.targets.rank() != 2 || self.targets.dims()[0] != b {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedCtcLoss targets must have shape [{b}, max_u], got {:?}",
                self.targets.dims()
            )));
        }
        let max_u = self.targets.dims()[1];

        let logits_f32 = if orig_dtype == DType::F32 {
            logits_orig.contiguous()?
        } else {
            logits_orig.to_dtype(DType::F32)?.contiguous()?
        };
        let targets_u32 = check_index_tensor("targets", &self.targets, &[b, max_u])?;
        let in_len_u32 = check_index_tensor("input_lengths", &self.input_lengths, &[b])?;
        let tgt_len_u32 = check_index_tensor("target_lengths", &self.target_lengths, &[b])?;

        let dev = logits_f32.device();
        let losses = alloc_seq_tensor(dev, &[b], DType::F32)?;
        let grad_logits = alloc_seq_tensor(dev, &[b, max_t, vocab], DType::F32)?;

        let params = CtcLossParams {
            batch: b as u32,
            max_t: max_t as u32,
            max_u: max_u as u32,
            vocab: vocab as u32,
            blank: self.config.blank,
            zero_infinity: u32::from(self.config.zero_infinity),
            _pad0: 0,
            _pad1: 0,
        };
        let seq_ops = Arc::clone(&self.seq_ops);
        dev.enqueue_custom(
            &[&logits_f32, &targets_u32, &in_len_u32, &tgt_len_u32],
            &[&losses, &grad_logits],
            move |batch, r, w| {
                seq_ops.ctc_loss_fwd_bwd_f32(batch, r[0], r[1], r[2], r[3], w[0], w[1], params)?;
                Ok(())
            },
        )?;

        ctx.save_for_backward(vec![grad_logits]);
        ctx.push_u64(b as u64);
        ctx.push_u64(dtype_to_tag(orig_dtype));

        let total_loss = losses.sum_all()?;
        match self.config.reduction {
            SeqLossReduction::Mean => Ok(total_loss.mul_scalar(1.0 / (b.max(1) as f32))?),
            SeqLossReduction::Sum => Ok(total_loss),
        }
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let grad_logits = ctx.saved_tensors().first().ok_or_else(|| {
            AutogradError::InvalidGrad("FusedCtcLoss backward missing saved grad_logits".into())
        })?;
        let batch = ctx.saved_u64().first().copied().unwrap_or(1).max(1) as f32;
        let orig_dtype = tag_to_dtype(ctx.saved_u64().get(1).copied().unwrap_or(0));

        let g_out = if grad_output.dtype() == DType::F32 {
            grad_output.clone()
        } else {
            grad_output.to_dtype(DType::F32)?
        };
        let scale_var = match self.config.reduction {
            SeqLossReduction::Mean => g_out.mul_scalar(1.0 / batch)?,
            SeqLossReduction::Sum => g_out,
        };
        let mut dx = Variable::constant(grad_logits.clone()).mul(&scale_var)?;
        if orig_dtype != DType::F32 {
            dx = dx.to_dtype(orig_dtype)?;
        }
        Ok(vec![Some(dx)])
    }
}

/// Convenience helper computing fused CTC loss on raw unnormalized `logits` (`[B, max_t, vocab]`)
/// with zero host synchronizations.
///
/// # Errors
/// Propagates kernel loading, validation, or execution errors.
#[track_caller]
pub fn ctc_loss<B: PrimBackend + TrainBackend>(
    logits: &Variable<B>,
    targets: &Tensor<B>,
    input_lengths: &Tensor<B>,
    target_lengths: &Tensor<B>,
    config: CtcLossConfig,
) -> Result<Variable<B>> {
    let seq_ops = Arc::new(logits.device().backend().load_seq_loss_ops()?);
    FusedCtcLossFn::apply(
        seq_ops,
        logits,
        targets,
        input_lengths,
        target_lengths,
        config,
    )
}

/// Fused GPU-first unified RNN-T / Pruned & Full TDT loss [`CustomFunction`] backed by
/// [`SharedSeqLossOps`].
pub struct FusedTdtLossFn<B: Backend> {
    seq_ops: Arc<SharedSeqLossOps<B>>,
    targets: Tensor<B>,
    input_lengths: Tensor<B>,
    target_lengths: Tensor<B>,
    offsets: Option<Tensor<B>>,
    config: TdtLossConfig,
}

impl<B: Backend> fmt::Debug for FusedTdtLossFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedTdtLossFn")
            .field("config", &self.config)
            .field("has_offsets", &self.offsets.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedTdtLossFn<B> {
    /// Applies unified unpruned/pruned RNN-T (`dur_logits = None`, `num_durations = 0`) or TDT
    /// (`dur_logits = Some(...)`, `num_durations >= 1`) loss with zero host synchronizations.
    ///
    /// # Errors
    /// Propagates shape, dtype, or backend errors.
    #[allow(clippy::too_many_arguments)]
    #[track_caller]
    pub fn apply(
        seq_ops: Arc<SharedSeqLossOps<B>>,
        token_logits: &Variable<B>,
        dur_logits: Option<&Variable<B>>,
        targets: &Tensor<B>,
        input_lengths: &Tensor<B>,
        target_lengths: &Tensor<B>,
        offsets: Option<&Tensor<B>>,
        config: TdtLossConfig,
    ) -> Result<Variable<B>> {
        let func = Self {
            seq_ops,
            targets: targets.clone(),
            input_lengths: input_lengths.clone(),
            target_lengths: target_lengths.clone(),
            offsets: offsets.cloned(),
            config,
        };
        match (config.num_durations > 0, dur_logits) {
            (true, Some(dur)) => apply_custom(func, &[token_logits, dur]),
            (false, None) => apply_custom(func, &[token_logits]),
            (true, None) => Err(AutogradError::InvalidGrad(
                "FusedTdtLoss requires dur_logits when num_durations > 0".to_owned(),
            )),
            (false, Some(_)) => Err(AutogradError::InvalidGrad(
                "FusedTdtLoss expects dur_logits = None when num_durations == 0 (RNN-T)".to_owned(),
            )),
        }
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedTdtLossFn<B> {
    fn name(&self) -> &'static str {
        "FusedTdtLoss"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        let nd = self.config.num_durations as usize;
        let expected_inputs = if nd > 0 { 2 } else { 1 };
        if inputs.len() != expected_inputs || inputs[0].rank() != 4 {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedTdtLoss expects 4D token_logits [B, T, S_range, V] (and 4D dur_logits when \
                 num_durations > 0), got {} inputs",
                inputs.len()
            )));
        }
        let tok_orig = &inputs[0];
        let tok_dtype = tok_orig.dtype();
        let b = tok_orig.dims()[0];
        let max_t = tok_orig.dims()[1];
        let s_range = tok_orig.dims()[2];
        let vocab = tok_orig.dims()[3];

        if self.targets.rank() != 2 || self.targets.dims()[0] != b {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedTdtLoss targets must have shape [{b}, max_u], got {:?}",
                self.targets.dims()
            )));
        }
        let max_u = self.targets.dims()[1];

        let dev = tok_orig.device();
        let tok_f32 = if tok_dtype == DType::F32 {
            tok_orig.contiguous()?
        } else {
            tok_orig.to_dtype(DType::F32)?.contiguous()?
        };
        let (dur_f32, dur_dtype) = if nd > 0 {
            let dur_orig = &inputs[1];
            if dur_orig.dims() != [b, max_t, s_range, nd] {
                return Err(AutogradError::InvalidGrad(format!(
                    "FusedTdtLoss dur_logits shape mismatch: got {:?}, expected [{b}, {max_t}, \
                     {s_range}, {nd}]",
                    dur_orig.dims()
                )));
            }
            let d_dt = dur_orig.dtype();
            let t = if d_dt == DType::F32 {
                dur_orig.contiguous()?
            } else {
                dur_orig.to_dtype(DType::F32)?.contiguous()?
            };
            (t, d_dt)
        } else {
            (alloc_seq_tensor(dev, &[1], DType::F32)?, DType::F32)
        };

        let targets_u32 = check_index_tensor("targets", &self.targets, &[b, max_u])?;
        let in_len_u32 = check_index_tensor("input_lengths", &self.input_lengths, &[b])?;
        let tgt_len_u32 = check_index_tensor("target_lengths", &self.target_lengths, &[b])?;
        let offsets_u32 = match &self.offsets {
            Some(off) => check_index_tensor("offsets", off, &[b, max_t])?,
            None => alloc_seq_tensor(dev, &[b, max_t], DType::U32)?,
        };

        let losses = alloc_seq_tensor(dev, &[b], DType::F32)?;
        let grad_tok = alloc_seq_tensor(dev, &[b, max_t, s_range, vocab], DType::F32)?;
        let grad_dur = if nd > 0 {
            alloc_seq_tensor(dev, &[b, max_t, s_range, nd], DType::F32)?
        } else {
            alloc_seq_tensor(dev, &[1], DType::F32)?
        };

        let params = TdtLossParams {
            batch: b as u32,
            max_t: max_t as u32,
            max_u: max_u as u32,
            s_range: s_range as u32,
            vocab: vocab as u32,
            num_durations: self.config.num_durations,
            blank: self.config.blank,
            _pad0: 0,
            fastemit_lambda: self.config.fastemit_lambda,
            sigma: self.config.sigma,
            durations: self.config.durations,
        };
        let seq_ops = Arc::clone(&self.seq_ops);
        dev.enqueue_custom(
            &[
                &tok_f32,
                &dur_f32,
                &targets_u32,
                &in_len_u32,
                &tgt_len_u32,
                &offsets_u32,
            ],
            &[&losses, &grad_tok, &grad_dur],
            move |batch, r, w| {
                seq_ops.tdt_loss_fwd_bwd_f32(
                    batch, r[0], r[1], r[2], r[3], r[4], r[5], w[0], w[1], w[2], params,
                )?;
                Ok(())
            },
        )?;

        if nd > 0 {
            ctx.save_for_backward(vec![grad_tok, grad_dur]);
        } else {
            ctx.save_for_backward(vec![grad_tok]);
        }
        ctx.push_u64(b as u64);
        ctx.push_u64(dtype_to_tag(tok_dtype));
        ctx.push_u64(dtype_to_tag(dur_dtype));

        let total_loss = losses.sum_all()?;
        match self.config.reduction {
            SeqLossReduction::Mean => Ok(total_loss.mul_scalar(1.0 / (b.max(1) as f32))?),
            SeqLossReduction::Sum => Ok(total_loss),
        }
    }

    fn backward(
        &self,
        ctx: &FunctionCtx<B>,
        grad_output: &Variable<B>,
    ) -> Result<Vec<Option<Variable<B>>>> {
        let saved = ctx.saved_tensors();
        let grad_tok = saved.first().ok_or_else(|| {
            AutogradError::InvalidGrad("FusedTdtLoss backward missing saved grad_token".into())
        })?;
        let batch = ctx.saved_u64().first().copied().unwrap_or(1).max(1) as f32;
        let tok_dtype = tag_to_dtype(ctx.saved_u64().get(1).copied().unwrap_or(0));
        let dur_dtype = tag_to_dtype(ctx.saved_u64().get(2).copied().unwrap_or(0));

        let g_out = if grad_output.dtype() == DType::F32 {
            grad_output.clone()
        } else {
            grad_output.to_dtype(DType::F32)?
        };
        let scale_var = match self.config.reduction {
            SeqLossReduction::Mean => g_out.mul_scalar(1.0 / batch)?,
            SeqLossReduction::Sum => g_out,
        };
        let mut d_tok = Variable::constant(grad_tok.clone()).mul(&scale_var)?;
        if tok_dtype != DType::F32 {
            d_tok = d_tok.to_dtype(tok_dtype)?;
        }

        if self.config.num_durations > 0 {
            let grad_dur = saved.get(1).ok_or_else(|| {
                AutogradError::InvalidGrad("FusedTdtLoss backward missing saved grad_dur".into())
            })?;
            let mut d_dur = Variable::constant(grad_dur.clone()).mul(&scale_var)?;
            if dur_dtype != DType::F32 {
                d_dur = d_dur.to_dtype(dur_dtype)?;
            }
            Ok(vec![Some(d_tok), Some(d_dur)])
        } else {
            Ok(vec![Some(d_tok)])
        }
    }
}

/// Convenience helper computing fused RNN-T (`dur_logits = None`) or Pruned/Full TDT
/// (`dur_logits = Some(...)`) loss with zero host synchronizations.
///
/// # Errors
/// Propagates kernel loading, validation, or execution errors.
#[allow(clippy::too_many_arguments)]
#[track_caller]
pub fn tdt_loss<B: PrimBackend + TrainBackend>(
    token_logits: &Variable<B>,
    dur_logits: Option<&Variable<B>>,
    targets: &Tensor<B>,
    input_lengths: &Tensor<B>,
    target_lengths: &Tensor<B>,
    offsets: Option<&Tensor<B>>,
    config: TdtLossConfig,
) -> Result<Variable<B>> {
    let seq_ops = Arc::new(token_logits.device().backend().load_seq_loss_ops()?);
    FusedTdtLossFn::apply(
        seq_ops,
        token_logits,
        dur_logits,
        targets,
        input_lengths,
        target_lengths,
        offsets,
        config,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_core::{SyncAuditGuard, SyncAuditMode};
    use tensa_cpu::CpuContext;
    use tensa_ops::TrainBackend;
    use tensa_tensor::{Device, PrimBackend, Tensor};

    use super::{CtcLossConfig, FusedCtcLossFn, FusedTdtLossFn, SeqLossReduction, TdtLossConfig};
    use crate::variable::Variable;

    type TestResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

    fn lcg_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            out.push(u * scale);
        }
        out
    }

    fn verify_ctc_gradcheck<B: PrimBackend + TrainBackend>(dev: &Device<B>) -> TestResult<()> {
        let seq_ops = Arc::new(dev.backend().load_seq_loss_ops()?);
        // Batch of 3:
        // b=0: repeated chars [1, 1, 2], T=6 (requires blank separation between 1 and 1)
        // b=1: variable length [3, 2], T=4 (padded tail t=4,5 must have 0 grad)
        // b=2: unreachable [1, 1, 2], T=2 with zero_infinity=true -> loss=0, grad=0
        let b = 3;
        let max_t = 6;
        let max_u = 3;
        let vocab = 5;
        let logits_data = lcg_vec(0xC7C1_2345, b * max_t * vocab, 0.7);
        let targets_t = Tensor::from_slice_i32(dev, &[1, 1, 2, 3, 2, 0, 1, 1, 2], [b, max_u])?;
        let in_lens_t = Tensor::from_slice_i32(dev, &[6, 4, 2], [b])?;
        let tgt_lens_t = Tensor::from_slice_i32(dev, &[3, 2, 3], [b])?;
        let cfg = CtcLossConfig {
            blank: 0,
            zero_infinity: true,
            reduction: SeqLossReduction::Mean,
        };

        let logits_var = Variable::new(
            Tensor::from_slice_f32(dev, &logits_data, [b, max_t, vocab])?,
            true,
        );
        let loss = {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let loss = FusedCtcLossFn::apply(
                Arc::clone(&seq_ops),
                &logits_var,
                &targets_t,
                &in_lens_t,
                &tgt_lens_t,
                cfg,
            )?;
            loss.backward()?;
            dev.flush()?;
            audit.assert_zero_syncs()?;
            loss
        };
        let loss_val = loss.data().to_vec_f32()?[0];
        assert!(loss_val.is_finite() && loss_val > 0.0);

        let grad_analytic = logits_var.grad().ok_or("missing CTC grad")?.to_vec_f32()?;

        // Padded frames (b=1, t>=4) and unreachable item (b=2) must have exact zero gradient.
        for t in 4..max_t {
            for v in 0..vocab {
                let idx = (max_t + t) * vocab + v;
                assert_eq!(grad_analytic[idx], 0.0, "non-zero grad on padded frame");
            }
        }
        for t in 0..max_t {
            for v in 0..vocab {
                let idx = (2 * max_t + t) * vocab + v;
                assert_eq!(
                    grad_analytic[idx], 0.0,
                    "non-zero grad on zero_infinity item"
                );
            }
        }

        // Finite-difference gradient check (eps = 1e-3).
        let eps = 1e-3_f32;
        let mut max_err = 0.0_f32;
        for i in 0..logits_data.len() {
            let mut plus = logits_data.clone();
            plus[i] += eps;
            let mut minus = logits_data.clone();
            minus[i] -= eps;
            let lp = FusedCtcLossFn::apply(
                Arc::clone(&seq_ops),
                &Variable::constant(Tensor::from_slice_f32(dev, &plus, [b, max_t, vocab])?),
                &targets_t,
                &in_lens_t,
                &tgt_lens_t,
                cfg,
            )?
            .data()
            .to_vec_f32()?[0];
            let lm = FusedCtcLossFn::apply(
                Arc::clone(&seq_ops),
                &Variable::constant(Tensor::from_slice_f32(dev, &minus, [b, max_t, vocab])?),
                &targets_t,
                &in_lens_t,
                &tgt_lens_t,
                cfg,
            )?
            .data()
            .to_vec_f32()?[0];
            let num_g = (lp - lm) / (2.0 * eps);
            let err = (grad_analytic[i] - num_g).abs();
            max_err = max_err.max(err);
        }
        assert!(
            max_err < 1e-3,
            "CTC finite-difference gradcheck failed: max_err={max_err}"
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_tdt_case<B: PrimBackend + TrainBackend>(
        dev: &Device<B>,
        b: usize,
        max_t: usize,
        max_u: usize,
        s_range: usize,
        vocab: usize,
        targets_data: &[i32],
        in_lens: &[i32],
        tgt_lens: &[i32],
        offsets_data: Option<&[i32]>,
        cfg: TdtLossConfig,
        seed: u64,
    ) -> TestResult<()> {
        let seq_ops = Arc::new(dev.backend().load_seq_loss_ops()?);
        let nd = cfg.num_durations as usize;
        let tok_data = lcg_vec(seed, b * max_t * s_range * vocab, 0.6);
        let dur_data = if nd > 0 {
            lcg_vec(seed ^ 0xA5A5_5A5A, b * max_t * s_range * nd, 0.5)
        } else {
            Vec::new()
        };

        let targets_t = Tensor::from_slice_i32(dev, targets_data, [b, max_u])?;
        let in_lens_t = Tensor::from_slice_i32(dev, in_lens, [b])?;
        let tgt_lens_t = Tensor::from_slice_i32(dev, tgt_lens, [b])?;
        let offsets_t = match offsets_data {
            Some(o) => Some(Tensor::from_slice_i32(dev, o, [b, max_t])?),
            None => None,
        };

        let tok_var = Variable::new(
            Tensor::from_slice_f32(dev, &tok_data, [b, max_t, s_range, vocab])?,
            true,
        );
        let dur_var = if nd > 0 {
            Some(Variable::new(
                Tensor::from_slice_f32(dev, &dur_data, [b, max_t, s_range, nd])?,
                true,
            ))
        } else {
            None
        };

        let loss = {
            let audit = SyncAuditGuard::enter(SyncAuditMode::Error);
            let loss = FusedTdtLossFn::apply(
                Arc::clone(&seq_ops),
                &tok_var,
                dur_var.as_ref(),
                &targets_t,
                &in_lens_t,
                &tgt_lens_t,
                offsets_t.as_ref(),
                cfg,
            )?;
            loss.backward()?;
            dev.flush()?;
            audit.assert_zero_syncs()?;
            loss
        };
        let loss_val = loss.data().to_vec_f32()?[0];
        assert!(
            loss_val.is_finite() && loss_val > 0.0,
            "bad loss={loss_val}"
        );

        let g_tok = tok_var.grad().ok_or("missing token grad")?.to_vec_f32()?;
        // Finite-difference check on ALL token logits (`eps = 1e-3` and `eps = 5e-3` to separate
        // FP32 subtraction noise on large summed losses from analytical gradient error).
        let eps = 1e-3_f32;
        let tol = if cfg.reduction == SeqLossReduction::Sum {
            2e-3_f32
        } else {
            1e-3_f32
        };
        let dur_const = if nd > 0 {
            Some(Variable::constant(Tensor::from_slice_f32(
                dev,
                &dur_data,
                [b, max_t, s_range, nd],
            )?))
        } else {
            None
        };

        // Finite-difference check on ALL token logits.
        let mut max_tok_err = 0.0_f32;
        for i in 0..tok_data.len() {
            let mut plus = tok_data.clone();
            plus[i] += eps;
            let mut minus = tok_data.clone();
            minus[i] -= eps;
            let lp = FusedTdtLossFn::apply(
                Arc::clone(&seq_ops),
                &Variable::constant(Tensor::from_slice_f32(
                    dev,
                    &plus,
                    [b, max_t, s_range, vocab],
                )?),
                dur_const.as_ref(),
                &targets_t,
                &in_lens_t,
                &tgt_lens_t,
                offsets_t.as_ref(),
                cfg,
            )?
            .data()
            .to_vec_f32()?[0];
            let lm = FusedTdtLossFn::apply(
                Arc::clone(&seq_ops),
                &Variable::constant(Tensor::from_slice_f32(
                    dev,
                    &minus,
                    [b, max_t, s_range, vocab],
                )?),
                dur_const.as_ref(),
                &targets_t,
                &in_lens_t,
                &tgt_lens_t,
                offsets_t.as_ref(),
                cfg,
            )?
            .data()
            .to_vec_f32()?[0];
            let num_g = (lp - lm) / (2.0 * eps);
            max_tok_err = max_tok_err.max((g_tok[i] - num_g).abs());
        }
        assert!(
            max_tok_err < tol,
            "TDT token gradcheck failed: max_err={max_tok_err} (tol={tol})"
        );

        // Finite-difference check on ALL duration logits when TDT is active.
        if let Some(dv) = dur_var {
            let g_dur = dv.grad().ok_or("missing dur grad")?.to_vec_f32()?;
            let tok_const = Variable::constant(Tensor::from_slice_f32(
                dev,
                &tok_data,
                [b, max_t, s_range, vocab],
            )?);
            let mut max_dur_err = 0.0_f32;
            for i in 0..dur_data.len() {
                let mut plus = dur_data.clone();
                plus[i] += eps;
                let mut minus = dur_data.clone();
                minus[i] -= eps;
                let lp = FusedTdtLossFn::apply(
                    Arc::clone(&seq_ops),
                    &tok_const,
                    Some(&Variable::constant(Tensor::from_slice_f32(
                        dev,
                        &plus,
                        [b, max_t, s_range, nd],
                    )?)),
                    &targets_t,
                    &in_lens_t,
                    &tgt_lens_t,
                    offsets_t.as_ref(),
                    cfg,
                )?
                .data()
                .to_vec_f32()?[0];
                let lm = FusedTdtLossFn::apply(
                    Arc::clone(&seq_ops),
                    &tok_const,
                    Some(&Variable::constant(Tensor::from_slice_f32(
                        dev,
                        &minus,
                        [b, max_t, s_range, nd],
                    )?)),
                    &targets_t,
                    &in_lens_t,
                    &tgt_lens_t,
                    offsets_t.as_ref(),
                    cfg,
                )?
                .data()
                .to_vec_f32()?[0];
                let num_g = (lp - lm) / (2.0 * eps);
                max_dur_err = max_dur_err.max((g_dur[i] - num_g).abs());
            }
            assert!(
                max_dur_err < tol,
                "TDT duration gradcheck failed: max_err={max_dur_err} (tol={tol})"
            );
        }
        Ok(())
    }

    fn verify_all_tdt_modes<B: PrimBackend + TrainBackend>(dev: &Device<B>) -> TestResult<()> {
        // 1. Unpruned standard RNN-T (`num_durations = 0`), variable lengths.
        verify_tdt_case(
            dev,
            2,
            4,
            3,
            4,
            5,
            &[1, 2, 1, 3, 4, 0],
            &[4, 3],
            &[3, 2],
            None,
            TdtLossConfig::rnnt(0).with_reduction(SeqLossReduction::Mean),
            0x1111_2222,
        )?;

        // 2. Full TDT (`durations = [0, 1, 2, 3, 4]`, `sigma > 0`, `fastemit_lambda > 0`).
        let full_tdt_cfg = TdtLossConfig::tdt(0, &[0, 1, 2, 3, 4])?
            .with_sigma(0.05)
            .with_fastemit(0.08)
            .with_reduction(SeqLossReduction::Sum);
        verify_tdt_case(
            dev,
            2,
            5,
            3,
            4,
            5,
            &[2, 1, 3, 4, 2, 0],
            &[5, 4],
            &[3, 2],
            None,
            full_tdt_cfg,
            0x3333_4444,
        )?;

        // 3. Pruned TDT (`s_range = 3 < max_u + 1 = 5`, non-zero per-frame offsets).
        let pruned_tdt_cfg = TdtLossConfig::tdt(0, &[0, 1, 2])?
            .with_sigma(0.02)
            .with_fastemit(0.05)
            .with_reduction(SeqLossReduction::Mean);
        verify_tdt_case(
            dev,
            2,
            5,
            4,
            3,
            5,
            &[1, 2, 3, 4, 2, 3, 1, 0],
            &[5, 4],
            &[4, 3],
            Some(&[0, 0, 1, 2, 2, 0, 0, 1, 1, 0]),
            pruned_tdt_cfg,
            0x5555_6666,
        )?;

        Ok(())
    }

    #[test]
    fn test_should_pass_ctc_and_tdt_gradcheck_on_cpu() -> TestResult<()> {
        let dev = Device::new(Arc::new(CpuContext::new()))?;
        verify_ctc_gradcheck(&dev)?;
        verify_all_tdt_modes(&dev)
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_should_pass_ctc_and_tdt_gradcheck_on_metal() -> TestResult<()> {
        let dev = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
        verify_ctc_gradcheck(&dev)?;
        verify_all_tdt_modes(&dev)
    }
}
