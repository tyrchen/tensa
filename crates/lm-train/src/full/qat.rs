//! Per-module Group-STE QAT forward weight quantization and optional outside-range STE gradient
//! masking for [`CausalFullTrainer`] (`clade:DES-545` §4.2, `clade:PLAN-125` PR-2.1).
#![forbid(unsafe_code)]

use tensa_core::{Backend, CommandList, DeviceBuffer};
use tensa_ops::{SharedQatOps, TrainBackend};

use super::CausalFullTrainer;
use crate::error::{LmTrainError, Result};

impl<B: Backend + TrainBackend> CausalFullTrainer<B> {
    /// Applies per-module Group-STE fake quantization (`self.config.qat`) in-place onto the
    /// active BF16 model weight buffers directly from each parameter's FP32 master weights, with
    /// strictly **zero** D2H host syncs (`clade:DES-545` §4.2, `clade:PLAN-125` PR-2.1).
    ///
    /// When `recipe.clip_grad_outside_range` is enabled, records per-element 1-bit in-range masks
    /// into each matched parameter's device `qat_mask` buffer so [`Self::apply_qat_grad_masks`]
    /// zeros out-of-range gradients prior to the optimizer update.
    ///
    /// # Errors
    /// Propagates kernel load or GPU dispatch errors.
    pub fn apply_qat_weights(&mut self, qat_ops: &SharedQatOps<B>) -> Result<usize> {
        let Some(ref recipe) = self.config.qat else {
            return Ok(0);
        };
        if self.step < recipe.warmup_steps {
            return Ok(0);
        }
        let dev = self.model.dev.as_ref();
        let ops = &self.model.ops;
        let step = self.step;
        let clip_grad = recipe.clip_grad_outside_range;
        let mut quantized_count = 0usize;
        let mut err: Option<LmTrainError> = None;

        let mut batch = dev.begin_batch()?;
        self.visit_params(|p, bf16_buf| {
            if err.is_some() {
                return;
            }
            let last_dim = p.shape.last().copied().unwrap_or(0);
            let Some(spec) = recipe.resolve_for_param(&p.name, p.shape.len(), last_dim, step)
            else {
                return;
            };
            // Sync clean master FP32 -> BF16 first, then apply bit-exact group-STE fake quant.
            if let Err(e) =
                ops.f32_to_bf16(&mut batch, p.param_f32.view(), bf16_buf.view(), p.count)
            {
                err = Some(e.into());
                return;
            }
            if let Err(e) = batch.barrier() {
                err = Some(e.into());
                return;
            }
            let (mask_view, write_mask) = if clip_grad && let Some(ref mask_buf) = p.qat_mask {
                (mask_buf.view(), true)
            } else {
                (self.scratch.qat_dummy_mask.view(), false)
            };
            if let Err(e) = qat_ops.fake_quantize_group_ste_fwd_bf16(
                &mut batch,
                bf16_buf.view(),
                bf16_buf.view(),
                mask_view,
                p.count,
                spec.bits,
                spec.group_size,
                spec.scheme.into(),
                write_mask,
            ) {
                err = Some(e.into());
                return;
            }
            quantized_count += 1;
        });
        if let Some(e) = err {
            return Err(e);
        }
        batch.commit_and_wait()?;
        Ok(quantized_count)
    }

    /// Encodes in-place STE outside-range gradient masking (`grad_f32 *= mask`) into `batch` for
    /// every parameter matched by `config.qat` when `clip_grad_outside_range == true`.
    pub(in crate::full) fn encode_qat_grad_masks(
        &self,
        batch: &mut B::Batch,
        qat_ops: &SharedQatOps<B>,
    ) -> Result<()> {
        let Some(ref recipe) = self.config.qat else {
            return Ok(());
        };
        if !recipe.clip_grad_outside_range || self.step < recipe.warmup_steps {
            return Ok(());
        }
        let step = self.step;
        let mut err: Option<LmTrainError> = None;
        self.visit_params(|p, _| {
            if err.is_some() || p.frozen {
                return;
            }
            let Some(ref mask_buf) = p.qat_mask else {
                return;
            };
            let last_dim = p.shape.last().copied().unwrap_or(0);
            if recipe
                .resolve_for_param(&p.name, p.shape.len(), last_dim, step)
                .is_none()
            {
                return;
            }
            if let Err(e) = qat_ops.fake_quantize_ste_bwd_f32(
                batch,
                p.grad_f32.view(),
                mask_buf.view(),
                p.grad_f32.view(),
                p.count,
                false,
            ) {
                err = Some(e.into());
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        batch.barrier()?;
        Ok(())
    }
}
