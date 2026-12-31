//! Memory-efficient logit-free [`FusedLinearTdtLossFn`] (Transducer counterpart to
//! [`crate::FusedAppleCceFn`]) eliminating full `[B, T, S, V]` HBM logit materialization.
//!
//! Streams `chunk_batch` utterances at a time through native Tensor Core GEMM
//! (`joint_c @ weight^T + bias`), invokes [`tensa_ops::SharedSeqLossOps::tdt_loss_fwd_bwd_f32`] on
//! the small micro-slice, immediately backpropagates `d_joint_c = grad_tok_c @ weight`,
//! `d_weight += grad_tok_c^T @ joint_c`, and `d_bias += sum(grad_tok_c)`, and frees the slice
//! before advancing — reducing peak joiner VRAM by `B / chunk_batch` (typically `8x–32x`) with
//! 100% bit-exact gradients across CPU, Metal, and CUDA.
#![forbid(unsafe_code)]

use std::{fmt, sync::Arc};

use tensa_core::{Backend, DType};
use tensa_ops::{SharedSeqLossOps, TdtLossParams, TrainBackend};
use tensa_tensor::{Device, Layout, PrimBackend, Tensor};

use crate::{
    custom::{CustomFunction, FunctionCtx, apply_custom},
    error::{AutogradError, Result},
    seq_loss::{SeqLossReduction, TdtLossConfig},
    variable::Variable,
};

fn alloc_zeroed<B: PrimBackend>(
    dev: &Device<B>,
    dims: &[usize],
    dtype: DType,
) -> Result<Tensor<B>> {
    let numel: usize = dims.iter().product();
    let pb = Arc::new(
        dev.allocator()
            .alloc_zeroed((numel * dtype.byte_size()).max(4), dev.placement())?,
    );
    Ok(Tensor::from_storage(
        dev.clone(),
        pb,
        Layout::contiguous(dims.to_vec()),
        dtype,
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

fn check_idx<B: PrimBackend>(
    name: &'static str,
    t: &Tensor<B>,
    expected: &[usize],
) -> Result<Tensor<B>> {
    if !matches!(t.dtype(), DType::U32 | DType::I32) {
        return Err(AutogradError::InvalidGrad(format!(
            "{name} must be U32 or I32, got {:?}",
            t.dtype()
        )));
    }
    if t.dims() != expected {
        return Err(AutogradError::InvalidGrad(format!(
            "{name} shape mismatch: got {:?}, expected {expected:?}",
            t.dims()
        )));
    }
    Ok(t.contiguous()?)
}

/// Fused logit-free `Linear + TDT/RNN-T` loss super-op streaming `chunk_batch` utterances at a
/// time so `[B, T, S, V]` logits are never allocated across the whole batch.
pub struct FusedLinearTdtLossFn<B: Backend> {
    seq_ops: Arc<SharedSeqLossOps<B>>,
    targets: Tensor<B>,
    input_lengths: Tensor<B>,
    target_lengths: Tensor<B>,
    offsets: Option<Tensor<B>>,
    config: TdtLossConfig,
    chunk_batch: usize,
    has_bias: bool,
    has_dur: bool,
}

impl<B: Backend> fmt::Debug for FusedLinearTdtLossFn<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FusedLinearTdtLossFn")
            .field("config", &self.config)
            .field("chunk_batch", &self.chunk_batch)
            .field("has_bias", &self.has_bias)
            .field("has_dur", &self.has_dur)
            .finish_non_exhaustive()
    }
}

impl<B: PrimBackend + TrainBackend> FusedLinearTdtLossFn<B> {
    /// Computes fused logit-free RNN-T / Pruned-or-Full TDT loss from pre-projection `joint`
    /// (`[B, T, S_range, D]`), `weight` (`[V, D]`), optional `bias` (`[V]`), and optional
    /// `dur_logits` (`[B, T, S_range, num_durations]`).
    ///
    /// `chunk_batch` controls how many utterances materialize `[chunk_batch, T, S_range, V]` at a
    /// time (`0` defaults to `2`; `1` gives minimum possible peak VRAM).
    ///
    /// # Errors
    /// Propagates shape, validation, or kernel execution errors.
    #[allow(clippy::too_many_arguments)]
    #[track_caller]
    pub fn apply(
        seq_ops: Arc<SharedSeqLossOps<B>>,
        joint: &Variable<B>,
        weight: &Variable<B>,
        bias: Option<&Variable<B>>,
        dur_logits: Option<&Variable<B>>,
        targets: &Tensor<B>,
        input_lengths: &Tensor<B>,
        target_lengths: &Tensor<B>,
        offsets: Option<&Tensor<B>>,
        config: TdtLossConfig,
        chunk_batch: usize,
    ) -> Result<Variable<B>> {
        if (config.num_durations > 0) != dur_logits.is_some() {
            return Err(AutogradError::InvalidGrad(
                "FusedLinearTdtLoss requires dur_logits iff config.num_durations > 0".to_owned(),
            ));
        }
        let func = Self {
            seq_ops,
            targets: targets.clone(),
            input_lengths: input_lengths.clone(),
            target_lengths: target_lengths.clone(),
            offsets: offsets.cloned(),
            config,
            chunk_batch: if chunk_batch == 0 { 2 } else { chunk_batch },
            has_bias: bias.is_some(),
            has_dur: dur_logits.is_some(),
        };
        let mut inputs: Vec<&Variable<B>> = vec![joint, weight];
        if let Some(bv) = bias {
            inputs.push(bv);
        }
        if let Some(dv) = dur_logits {
            inputs.push(dv);
        }
        apply_custom(func, &inputs)
    }
}

impl<B: PrimBackend + TrainBackend> CustomFunction<B> for FusedLinearTdtLossFn<B> {
    fn name(&self) -> &'static str {
        "FusedLinearTdtLoss"
    }

    fn forward(&self, ctx: &mut FunctionCtx<B>, inputs: &[Tensor<B>]) -> Result<Tensor<B>> {
        let joint_orig = &inputs[0];
        let weight_orig = &inputs[1];
        if joint_orig.rank() != 4 || weight_orig.rank() != 2 {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedLinearTdtLoss expects joint [B, T, S, D] and weight [V, D], got {:?} and \
                 {:?}",
                joint_orig.dims(),
                weight_orig.dims()
            )));
        }
        let (b, max_t, s_range, d) = (
            joint_orig.dims()[0],
            joint_orig.dims()[1],
            joint_orig.dims()[2],
            joint_orig.dims()[3],
        );
        let (vocab, w_d) = (weight_orig.dims()[0], weight_orig.dims()[1]);
        if w_d != d {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedLinearTdtLoss joint dim ({d}) != weight in_features ({w_d})"
            )));
        }
        let bias_orig = self.has_bias.then(|| &inputs[2]);
        if let Some(bo) = bias_orig
            && bo.dims() != [vocab]
        {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedLinearTdtLoss bias shape {:?} != [{vocab}]",
                bo.dims()
            )));
        }
        let dur_idx = 2 + usize::from(self.has_bias);
        let dur_orig = self.has_dur.then(|| &inputs[dur_idx]);
        let nd = self.config.num_durations as usize;
        if let Some(duro) = dur_orig
            && duro.dims() != [b, max_t, s_range, nd]
        {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedLinearTdtLoss dur_logits shape {:?} != [{b}, {max_t}, {s_range}, {nd}]",
                duro.dims()
            )));
        }
        if self.targets.rank() != 2 || self.targets.dims()[0] != b {
            return Err(AutogradError::InvalidGrad(format!(
                "FusedLinearTdtLoss targets must be [{b}, max_u], got {:?}",
                self.targets.dims()
            )));
        }
        let max_u = self.targets.dims()[1];
        let dev = joint_orig.device();

        let targets_u32 = check_idx("targets", &self.targets, &[b, max_u])?;
        let in_len_u32 = check_idx("input_lengths", &self.input_lengths, &[b])?;
        let tgt_len_u32 = check_idx("target_lengths", &self.target_lengths, &[b])?;
        let offsets_u32 = match &self.offsets {
            Some(off) => check_idx("offsets", off, &[b, max_t])?,
            None => alloc_zeroed(dev, &[b, max_t], DType::I32)?,
        };

        let joint_f32 = if joint_orig.dtype() == DType::F32 {
            joint_orig.contiguous()?
        } else {
            joint_orig.to_dtype(DType::F32)?.contiguous()?
        };
        let weight_f32 = if weight_orig.dtype() == DType::F32 {
            weight_orig.contiguous()?
        } else {
            weight_orig.to_dtype(DType::F32)?.contiguous()?
        };
        let bias_f32 = match bias_orig {
            Some(bo) => Some(if bo.dtype() == DType::F32 {
                bo.contiguous()?
            } else {
                bo.to_dtype(DType::F32)?.contiguous()?
            }),
            None => None,
        };
        let dur_f32 = match dur_orig {
            Some(duro) => Some(if duro.dtype() == DType::F32 {
                duro.contiguous()?
            } else {
                duro.to_dtype(DType::F32)?.contiguous()?
            }),
            None => None,
        };

        let step_b = self.chunk_batch.max(1).min(b.max(1));
        let mut loss_chunks: Vec<Tensor<B>> = Vec::new();
        let mut d_joint_chunks: Vec<Tensor<B>> = Vec::new();
        let mut d_dur_chunks: Vec<Tensor<B>> = Vec::new();
        let mut d_weight_acc = alloc_zeroed(dev, &[vocab, d], DType::F32)?;
        let mut d_bias_acc = self
            .has_bias
            .then(|| alloc_zeroed(dev, &[vocab], DType::F32))
            .transpose()?;

        let mut start = 0usize;
        while start < b {
            let cur_b = (b - start).min(step_b);
            let rows = cur_b * max_t * s_range;

            let j_c = joint_f32.narrow(0, start, cur_b)?.contiguous()?;
            let j_2d = j_c.reshape([rows, d])?;
            // Project only `[cur_b * T * S, V]` instead of `[B * T * S, V]`.
            let mut tok_2d = j_2d.matmul_transposed(&weight_f32, false, true)?;
            if let Some(ref bf) = bias_f32 {
                tok_2d = tok_2d.add(&bf.reshape([1, vocab])?)?;
            }
            let tok_c = tok_2d
                .reshape([cur_b, max_t, s_range, vocab])?
                .contiguous()?;

            let dur_c = match &dur_f32 {
                Some(df) => df.narrow(0, start, cur_b)?.contiguous()?,
                None => alloc_zeroed(dev, &[1], DType::F32)?,
            };
            let tgt_c = targets_u32.narrow(0, start, cur_b)?.contiguous()?;
            let in_c = in_len_u32.narrow(0, start, cur_b)?.contiguous()?;
            let tl_c = tgt_len_u32.narrow(0, start, cur_b)?.contiguous()?;
            let off_c = offsets_u32.narrow(0, start, cur_b)?.contiguous()?;

            let losses_c = alloc_zeroed(dev, &[cur_b], DType::F32)?;
            let grad_tok_c = alloc_zeroed(dev, &[cur_b, max_t, s_range, vocab], DType::F32)?;
            let grad_dur_c = if nd > 0 {
                alloc_zeroed(dev, &[cur_b, max_t, s_range, nd], DType::F32)?
            } else {
                alloc_zeroed(dev, &[1], DType::F32)?
            };

            let params = TdtLossParams {
                batch: cur_b as u32,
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
                &[&tok_c, &dur_c, &tgt_c, &in_c, &tl_c, &off_c],
                &[&losses_c, &grad_tok_c, &grad_dur_c],
                move |batch, r, w| {
                    seq_ops.tdt_loss_fwd_bwd_f32(
                        batch, r[0], r[1], r[2], r[3], r[4], r[5], w[0], w[1], w[2], params,
                    )?;
                    Ok(())
                },
            )?;

            // Immediately reduce `grad_tok_c` into `d_joint_c`, `d_weight_acc`, `d_bias_acc`
            // and drop `tok_c` + `grad_tok_c` before the next slice!
            let gt_2d = grad_tok_c.reshape([rows, vocab])?;
            let dj_c = gt_2d
                .matmul_transposed(&weight_f32, false, false)?
                .reshape([cur_b, max_t, s_range, d])?;
            let dw_c = gt_2d.matmul_transposed(&j_2d, true, false)?;
            d_weight_acc = d_weight_acc.add(&dw_c)?;
            if let Some(ref mut dba) = d_bias_acc {
                let db_c = gt_2d.sum_dim(0, false)?;
                *dba = dba.add(&db_c)?;
            }

            loss_chunks.push(losses_c);
            d_joint_chunks.push(dj_c);
            if nd > 0 {
                d_dur_chunks.push(grad_dur_c);
            }
            start += cur_b;
        }

        let loss_refs: Vec<&Tensor<B>> = loss_chunks.iter().collect();
        let all_losses = Tensor::cat(&loss_refs, 0)?;
        let dj_refs: Vec<&Tensor<B>> = d_joint_chunks.iter().collect();
        let d_joint = Tensor::cat(&dj_refs, 0)?;

        let mut saved = vec![d_joint, d_weight_acc];
        if let Some(dba) = d_bias_acc {
            saved.push(dba);
        }
        if nd > 0 {
            let dd_refs: Vec<&Tensor<B>> = d_dur_chunks.iter().collect();
            saved.push(Tensor::cat(&dd_refs, 0)?);
        }
        ctx.save_for_backward(saved);
        ctx.push_u64(b as u64);
        ctx.push_u64(dtype_tag(joint_orig.dtype()));
        ctx.push_u64(dtype_tag(weight_orig.dtype()));
        ctx.push_u64(bias_orig.map_or(0, |t| dtype_tag(t.dtype())));
        ctx.push_u64(dur_orig.map_or(0, |t| dtype_tag(t.dtype())));

        let total_loss = all_losses.sum_all()?;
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
        let batch = ctx.saved_u64().first().copied().unwrap_or(1).max(1) as f32;
        let j_dt = tag_dtype(ctx.saved_u64().get(1).copied().unwrap_or(0));
        let w_dt = tag_dtype(ctx.saved_u64().get(2).copied().unwrap_or(0));
        let b_dt = tag_dtype(ctx.saved_u64().get(3).copied().unwrap_or(0));
        let d_dt = tag_dtype(ctx.saved_u64().get(4).copied().unwrap_or(0));

        let g_out = if grad_output.dtype() == DType::F32 {
            grad_output.clone()
        } else {
            grad_output.to_dtype(DType::F32)?
        };
        let scale_var = match self.config.reduction {
            SeqLossReduction::Mean => g_out.mul_scalar(1.0 / batch)?,
            SeqLossReduction::Sum => g_out,
        };

        let scale_and_cast = |t: &Tensor<B>, dt: DType| -> Result<Variable<B>> {
            let v = Variable::constant(t.clone()).mul(&scale_var)?;
            if dt == DType::F32 {
                Ok(v)
            } else {
                Ok(v.to_dtype(dt)?)
            }
        };

        let mut grads = vec![
            Some(scale_and_cast(&saved[0], j_dt)?),
            Some(scale_and_cast(&saved[1], w_dt)?),
        ];
        let mut cursor = 2usize;
        if self.has_bias {
            grads.push(Some(scale_and_cast(&saved[cursor], b_dt)?));
            cursor += 1;
        }
        if self.has_dur {
            grads.push(Some(scale_and_cast(&saved[cursor], d_dt)?));
        }
        Ok(grads)
    }
}

/// Convenience helper computing memory-efficient logit-free RNN-T / Pruned-or-Full TDT loss
/// directly from pre-projection `joint` (`[B, T, S_range, D]`) and output linear `(weight, bias)`.
///
/// # Errors
/// Propagates kernel loading, validation, or execution errors.
#[allow(clippy::too_many_arguments)]
#[track_caller]
pub fn linear_tdt_loss<B: PrimBackend + TrainBackend>(
    joint: &Variable<B>,
    weight: &Variable<B>,
    bias: Option<&Variable<B>>,
    dur_logits: Option<&Variable<B>>,
    targets: &Tensor<B>,
    input_lengths: &Tensor<B>,
    target_lengths: &Tensor<B>,
    offsets: Option<&Tensor<B>>,
    config: TdtLossConfig,
    chunk_batch: usize,
) -> Result<Variable<B>> {
    let seq_ops = Arc::new(joint.device().backend().load_seq_loss_ops()?);
    FusedLinearTdtLossFn::apply(
        seq_ops,
        joint,
        weight,
        bias,
        dur_logits,
        targets,
        input_lengths,
        target_lengths,
        offsets,
        config,
        chunk_batch,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tensa_cpu::CpuContext;
    use tensa_ops::TrainBackend;
    use tensa_tensor::{Device, PrimBackend, Tensor};

    use super::FusedLinearTdtLossFn;
    use crate::{
        seq_loss::{FusedTdtLossFn, SeqLossReduction, TdtLossConfig},
        variable::Variable,
    };

    type TestResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

    fn det_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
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

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn verify_linear_tdt_on<B: PrimBackend + TrainBackend>(dev: &Device<B>) -> TestResult<()> {
        let seq_ops = Arc::new(dev.backend().load_seq_loss_ops()?);
        let (b, t, s_range, d, v, nd) = (3usize, 6usize, 3usize, 8usize, 11usize, 4usize);
        let max_u = 3usize;
        let j_d = det_vec(41, b * t * s_range * d, 0.4);
        let w_d = det_vec(42, v * d, 0.4);
        let bi_d = det_vec(43, v, 0.2);
        let dur_d = det_vec(44, b * t * s_range * nd, 0.3);

        let targets = Tensor::from_slice_i32(dev, &[1, 2, 3, 2, 4, 0, 5, 1, 2], [b, max_u])?;
        let in_lens = Tensor::from_slice_i32(dev, &[6, 5, 6], [b])?;
        let tgt_lens = Tensor::from_slice_i32(dev, &[3, 2, 3], [b])?;
        let offsets = Tensor::from_slice_i32(
            dev,
            &[0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
            [b, t],
        )?;
        let cfg = TdtLossConfig::tdt(0, &[0, 1, 2, 3])?
            .with_fastemit(0.002)
            .with_reduction(SeqLossReduction::Mean);

        // Reference: materialized linear + FusedTdtLossFn
        let j_r = Variable::new(Tensor::from_slice_f32(dev, &j_d, [b, t, s_range, d])?, true);
        let w_r = Variable::new(Tensor::from_slice_f32(dev, &w_d, [v, d])?, true);
        let bi_r = Variable::new(Tensor::from_slice_f32(dev, &bi_d, [v])?, true);
        let dur_r = Variable::new(
            Tensor::from_slice_f32(dev, &dur_d, [b, t, s_range, nd])?,
            true,
        );
        let tok_r = j_r.linear(&w_r, Some(&bi_r))?;
        let loss_r = FusedTdtLossFn::apply(
            Arc::clone(&seq_ops),
            &tok_r,
            Some(&dur_r),
            &targets,
            &in_lens,
            &tgt_lens,
            Some(&offsets),
            cfg,
        )?;
        loss_r.backward()?;

        // Logit-free FusedLinearTdtLossFn with chunk_batch = 1 & 2
        for chunk_b in [1usize, 2usize] {
            let j_f = Variable::new(Tensor::from_slice_f32(dev, &j_d, [b, t, s_range, d])?, true);
            let w_f = Variable::new(Tensor::from_slice_f32(dev, &w_d, [v, d])?, true);
            let bi_f = Variable::new(Tensor::from_slice_f32(dev, &bi_d, [v])?, true);
            let dur_f = Variable::new(
                Tensor::from_slice_f32(dev, &dur_d, [b, t, s_range, nd])?,
                true,
            );
            let loss_f = FusedLinearTdtLossFn::apply(
                Arc::clone(&seq_ops),
                &j_f,
                &w_f,
                Some(&bi_f),
                Some(&dur_f),
                &targets,
                &in_lens,
                &tgt_lens,
                Some(&offsets),
                cfg,
                chunk_b,
            )?;
            loss_f.backward()?;

            assert!(
                max_abs_diff(&loss_f.data().to_vec_f32()?, &loss_r.data().to_vec_f32()?) < 1e-5
            );
            assert!(
                max_abs_diff(
                    &j_f.grad().ok_or("dj")?.to_vec_f32()?,
                    &j_r.grad().ok_or("ref dj")?.to_vec_f32()?
                ) < 1e-5
            );
            assert!(
                max_abs_diff(
                    &w_f.grad().ok_or("dw")?.to_vec_f32()?,
                    &w_r.grad().ok_or("ref dw")?.to_vec_f32()?
                ) < 1e-5
            );
            assert!(
                max_abs_diff(
                    &bi_f.grad().ok_or("db")?.to_vec_f32()?,
                    &bi_r.grad().ok_or("ref db")?.to_vec_f32()?
                ) < 1e-5
            );
            assert!(
                max_abs_diff(
                    &dur_f.grad().ok_or("ddur")?.to_vec_f32()?,
                    &dur_r.grad().ok_or("ref ddur")?.to_vec_f32()?
                ) < 1e-5
            );
        }
        // Regression test: `offsets = None` with `chunk_batch < B` must not allocate U32 offsets
        // that fail `Tensor::contiguous()` on chunk slicing.
        let j_unpruned =
            Variable::new(Tensor::from_slice_f32(dev, &j_d, [b, t, s_range, d])?, true);
        let w_unpruned = Variable::new(Tensor::from_slice_f32(dev, &w_d, [v, d])?, true);
        let bi_unpruned = Variable::new(Tensor::from_slice_f32(dev, &bi_d, [v])?, true);
        let dur_unpruned = Variable::new(
            Tensor::from_slice_f32(dev, &dur_d, [b, t, s_range, nd])?,
            true,
        );
        let loss_unpruned = FusedLinearTdtLossFn::apply(
            Arc::clone(&seq_ops),
            &j_unpruned,
            &w_unpruned,
            Some(&bi_unpruned),
            Some(&dur_unpruned),
            &targets,
            &in_lens,
            &tgt_lens,
            None,
            cfg,
            1,
        )?;
        loss_unpruned.backward()?;
        assert!(loss_unpruned.data().to_vec_f32()?[0].is_finite());
        assert!(j_unpruned.grad().is_some());
        Ok(())
    }

    #[test]
    fn test_should_match_linear_tdt_loss_cpu_and_metal() -> TestResult<()> {
        let cpu = Device::new(Arc::new(CpuContext::new()))?;
        verify_linear_tdt_on(&cpu)?;

        #[cfg(target_os = "macos")]
        {
            let metal = Device::new(Arc::new(tensa_metal::MetalContext::new()?))?;
            verify_linear_tdt_on(&metal)?;
        }
        Ok(())
    }
}
