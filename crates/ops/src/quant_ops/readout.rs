//! Fused GeGLU, quantized embedding lookup, and 2-pass LM-head argmax readout kernels on
//! [`SharedQuantOps`].

use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, DeviceView, KernelEncoder, QuantView, Result,
};

use super::{LM_HEAD_ARGMAX_MAX_TGS, SharedQuantOps};

impl<B: Backend> SharedQuantOps<B> {
    fn packed_geglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        mul: Option<B::View<'_>>,
        out: B::View<'_>,
    ) -> Result<()> {
        let n = if mul.is_some() {
            w.out_dim
        } else {
            w.out_dim / 2
        };
        batch.set_kernel(&self.qmv_geglu_packed)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        let external = u32::from(mul.is_some());
        if let Some(input) = mul {
            batch.set_buffer(4, input)?;
        } else {
            batch.set_buffer(4, self.dummy_buf.view())?;
        }
        batch.set_buffer(5, out)?;
        batch.set_bytes(6, &w.in_dim)?;
        batch.set_bytes(7, &n)?;
        batch.set_bytes(8, &w.group_size)?;
        batch.set_bytes(9, &w.bits)?;
        batch.set_bytes(10, &external)?;
        batch.dispatch_threadgroups(((n as usize).div_ceil(4), 1, 1), (128, 1, 1))
    }

    /// Encodes fused single-token (`M == 1`) affine-quantized gate+up projection + GeGLU:
    /// `out[inter] = gelu_tanh(bf16(gate[inter])) * bf16(up[inter])`, where `w` holds stacked
    /// `[gate; up]` with `w.out_dim == 2 * inter`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if `w.out_dim` is odd, unsupported bit width/group
    /// size, or buffer bounds are insufficient.
    pub fn qmv_geglu_quantized(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        out: B::View<'_>,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::qmv_geglu_quantized";
        Self::validate_quant_weight(KERNEL, w)?;
        if !w.out_dim.is_multiple_of(2) {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!("fused gate_up out_dim must be even, got {}", w.out_dim),
            });
        }
        let inter = w.out_dim / 2;
        if x.len_bytes() < (w.in_dim as usize) * 2 || out.len_bytes() < (inter as usize) * 2 {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "activation buffer smaller than required BF16 shape".to_owned(),
            });
        }

        if matches!(w.bits, 5 | 6) {
            return self.packed_geglu(batch, x, w, None, out);
        }
        let pso = if w.bits == 8 {
            &self.qmv_geglu_8b
        } else {
            &self.qmv_geglu_4b
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, out)?;
        batch.set_bytes(5, &w.in_dim)?;
        batch.set_bytes(6, &inter)?;
        batch.set_bytes(7, &w.group_size)?;
        batch.dispatch_threadgroups(((inter as usize).div_ceil(8), 1, 1), (128, 1, 1))
    }

    /// Encodes fused single-token (`M == 1`) affine-quantized projection + GeGLU elementwise
    /// multiply: `out[n] = gelu_tanh(bf16(dot(x, W[n]))) * bf16(mul_in[n])` (`NR = 1`, 4 rows/TG).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported bit width, group size, or buffer
    /// bounds.
    pub fn qmv_geglu_mul_quantized(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        mul_in: B::View<'_>,
        out: B::View<'_>,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::qmv_geglu_mul_quantized";
        Self::validate_quant_weight(KERNEL, w)?;
        let n_s = w.out_dim as usize;
        if x.len_bytes() < (w.in_dim as usize) * 2
            || mul_in.len_bytes() < n_s * 2
            || out.len_bytes() < n_s * 2
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "activation buffer smaller than required BF16 shape".to_owned(),
            });
        }
        if matches!(w.bits, 5 | 6) {
            return self.packed_geglu(batch, x, w, Some(mul_in), out);
        }
        let pso = if w.bits == 8 {
            &self.qmv_geglu_mul_8b
        } else {
            &self.qmv_geglu_mul_4b
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, mul_in)?;
        batch.set_buffer(5, out)?;
        batch.set_bytes(6, &w.in_dim)?;
        batch.set_bytes(7, &w.out_dim)?;
        batch.set_bytes(8, &w.group_size)?;
        batch.dispatch_threadgroups((n_s.div_ceil(4), 1, 1), (128, 1, 1))
    }

    /// Encodes affine-quantized (`Q4`/`Q5`/`Q6`/`Q8`) embedding lookup `out[seq_len, D] =
    /// dequant(table[ids])
    /// * scale`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid weight geometry or buffer bounds.
    pub fn embed_lookup_affine_quantized(
        &self,
        batch: &mut B::Batch,
        ids: B::View<'_>,
        w: QuantView<'_, B>,
        out: B::View<'_>,
        seq_len: u32,
        scale: f32,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::embed_lookup_affine_quantized";
        if seq_len == 0 {
            return Ok(());
        }
        Self::validate_quant_weight(KERNEL, w)?;
        let out_need = (seq_len as usize)
            .checked_mul(w.in_dim as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "output byte size overflow".to_owned(),
            })?;
        if ids.len_bytes() < (seq_len as usize) * 4 || out.len_bytes() < out_need {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "ids or output buffer smaller than required shape".to_owned(),
            });
        }

        let packed = matches!(w.bits, 5 | 6);
        let pso = if packed {
            &self.embed_lookup_packed
        } else if w.bits == 8 {
            &self.embed_lookup_q8
        } else {
            &self.embed_lookup_q4
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, ids)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, out)?;
        batch.set_bytes(5, &seq_len)?;
        batch.set_bytes(6, &w.in_dim)?;
        batch.set_bytes(7, &w.out_dim)?;
        batch.set_bytes(8, &w.group_size)?;
        batch.set_bytes(9, &scale)?;
        if packed {
            batch.set_bytes(10, &w.bits)?;
        }
        batch.dispatch_threads((w.in_dim as usize, seq_len as usize, 1), (256, 1, 1))
    }

    /// Encodes 2-pass fused BF16 LM-head matvec + argmax directly into `out_idx[0]` (`u32`),
    /// avoiding materialization of `[vocab]` logits in VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on empty dimensions or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_bf16(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
        vocab: u32,
        k: u32,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::lm_head_argmax_bf16";
        if vocab == 0 || k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!("vocab and k must be positive, got vocab={vocab}, k={k}"),
            });
        }
        let w_need = (vocab as usize)
            .checked_mul(k as usize)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "weight byte size overflow".to_owned(),
            })?;
        let num_tgs = (vocab as usize)
            .div_ceil(64)
            .clamp(1, LM_HEAD_ARGMAX_MAX_TGS);
        let num_tgs_u32 = u32::try_from(num_tgs).map_err(|_| BackendError::InvalidArgs {
            kernel: KERNEL,
            reason: "num_tgs exceeds u32".to_owned(),
        })?;
        if x.len_bytes() < (k as usize) * 2
            || w.len_bytes() < w_need
            || partial_vals.len_bytes() < num_tgs * 4
            || partial_idxs.len_bytes() < num_tgs * 4
            || out_idx.len_bytes() < 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "buffer smaller than required LM-head argmax shape".to_owned(),
            });
        }

        batch.set_kernel(&self.qmv_lm_head_argmax_bf16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, B::reborrow(partial_vals))?;
        batch.set_buffer(3, B::reborrow(partial_idxs))?;
        batch.set_bytes(4, &k)?;
        batch.set_bytes(5, &vocab)?;
        batch.set_bytes(6, &num_tgs_u32)?;
        batch.dispatch_threadgroups((num_tgs, 1, 1), (128, 1, 1))?;

        batch.barrier()?;
        self.encode_argmax_reduce(batch, partial_vals, partial_idxs, out_idx, num_tgs_u32)
    }

    /// Encodes 2-pass fused affine-quantized (`Q4`/`Q5`/`Q6`/`Q8`) LM-head matvec + argmax directly
    /// into `out_idx[0]` (`u32`), avoiding materialization of `[vocab]` logits in VRAM.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported quantization spec or undersized
    /// buffers.
    pub fn lm_head_argmax_quantized(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::lm_head_argmax_quantized";
        Self::validate_quant_weight(KERNEL, w)?;
        let num_tgs = (w.out_dim as usize)
            .div_ceil(64)
            .clamp(1, LM_HEAD_ARGMAX_MAX_TGS);
        let num_tgs_u32 = u32::try_from(num_tgs).map_err(|_| BackendError::InvalidArgs {
            kernel: KERNEL,
            reason: "num_tgs exceeds u32".to_owned(),
        })?;
        if x.len_bytes() < (w.in_dim as usize) * 2
            || partial_vals.len_bytes() < num_tgs * 4
            || partial_idxs.len_bytes() < num_tgs * 4
            || out_idx.len_bytes() < 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "buffer smaller than required LM-head argmax shape".to_owned(),
            });
        }

        let packed = matches!(w.bits, 5 | 6);
        let pso = if packed {
            &self.qmv_lm_head_argmax_packed
        } else if w.bits == 8 {
            &self.qmv_lm_head_argmax_8b
        } else {
            &self.qmv_lm_head_argmax_4b
        };
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, B::reborrow(partial_vals))?;
        batch.set_buffer(5, B::reborrow(partial_idxs))?;
        batch.set_bytes(6, &w.in_dim)?;
        batch.set_bytes(7, &w.out_dim)?;
        batch.set_bytes(8, &w.group_size)?;
        batch.set_bytes(9, &num_tgs_u32)?;
        if packed {
            batch.set_bytes(10, &w.bits)?;
        }
        batch.dispatch_threadgroups((num_tgs, 1, 1), (128, 1, 1))?;

        batch.barrier()?;
        self.encode_argmax_reduce(batch, partial_vals, partial_idxs, out_idx, num_tgs_u32)
    }

    /// Returns `true` when fused `allow_mask` sparse LM-head argmax kernels are available for the
    /// requested weight format (`bits = None` for BF16, `Some(4)` or `Some(8)` for affine Q4/Q8).
    #[must_use]
    pub const fn has_masked_lm_head_argmax(&self, bits: Option<u32>) -> bool {
        match bits {
            None => self.qmv_lm_head_argmax_bf16_masked.is_some(),
            Some(8) => self.qmv_lm_head_argmax_8b_masked.is_some(),
            Some(4) => self.qmv_lm_head_argmax_4b_masked.is_some(),
            _ => false,
        }
    }

    /// Encodes 2-pass fused BF16 LM-head matvec + argmax with sparse `allow_mask` bit-skipping
    /// (`clade:DES-541` #I8), skipping all HBM weight loads for disallowed vocabulary rows.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if unavailable or buffers are undersized.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_bf16_masked(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: B::View<'_>,
        allow_mask: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
        vocab: u32,
        k: u32,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::lm_head_argmax_bf16_masked";
        let Some(ref pso) = self.qmv_lm_head_argmax_bf16_masked else {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "masked BF16 LM-head argmax unavailable on this backend".to_owned(),
            });
        };
        let mask_bytes = (vocab as usize).div_ceil(32) * 4;
        let num_tgs = (vocab as usize)
            .div_ceil(64)
            .clamp(1, LM_HEAD_ARGMAX_MAX_TGS);
        let num_tgs_u32 = u32::try_from(num_tgs).map_err(|_| BackendError::InvalidArgs {
            kernel: KERNEL,
            reason: "num_tgs exceeds u32".to_owned(),
        })?;
        if vocab == 0
            || k == 0
            || allow_mask.len_bytes() < mask_bytes
            || partial_vals.len_bytes() < num_tgs * 4
            || partial_idxs.len_bytes() < num_tgs * 4
            || out_idx.len_bytes() < 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "buffer smaller than required masked LM-head argmax shape".to_owned(),
            });
        }
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w)?;
        batch.set_buffer(2, allow_mask)?;
        batch.set_buffer(3, B::reborrow(partial_vals))?;
        batch.set_buffer(4, B::reborrow(partial_idxs))?;
        batch.set_bytes(5, &k)?;
        batch.set_bytes(6, &vocab)?;
        batch.set_bytes(7, &num_tgs_u32)?;
        batch.dispatch_threadgroups((num_tgs, 1, 1), (128, 1, 1))?;
        batch.barrier()?;
        self.encode_argmax_reduce(batch, partial_vals, partial_idxs, out_idx, num_tgs_u32)
    }

    /// Encodes 2-pass fused Q4/Q8 LM-head matvec + argmax with sparse `allow_mask` bit-skipping
    /// (`clade:DES-541` #I8), skipping entire CTAs and weight rows denied by `tensa-guidance`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] if unavailable or buffers are undersized.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_argmax_quantized_masked(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: QuantView<'_, B>,
        allow_mask: B::View<'_>,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
    ) -> Result<()> {
        const KERNEL: &str = "SharedQuantOps::lm_head_argmax_quantized_masked";
        Self::validate_quant_weight(KERNEL, w)?;
        let pso = match w.bits {
            8 => self.qmv_lm_head_argmax_8b_masked.as_ref(),
            4 => self.qmv_lm_head_argmax_4b_masked.as_ref(),
            _ => None,
        };
        let Some(pso) = pso else {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: format!(
                    "masked Q{} LM-head argmax unavailable on this backend",
                    w.bits
                ),
            });
        };
        let mask_bytes = (w.out_dim as usize).div_ceil(32) * 4;
        let num_tgs = (w.out_dim as usize)
            .div_ceil(64)
            .clamp(1, LM_HEAD_ARGMAX_MAX_TGS);
        let num_tgs_u32 = u32::try_from(num_tgs).map_err(|_| BackendError::InvalidArgs {
            kernel: KERNEL,
            reason: "num_tgs exceeds u32".to_owned(),
        })?;
        if x.len_bytes() < (w.in_dim as usize) * 2
            || allow_mask.len_bytes() < mask_bytes
            || partial_vals.len_bytes() < num_tgs * 4
            || partial_idxs.len_bytes() < num_tgs * 4
            || out_idx.len_bytes() < 4
        {
            return Err(BackendError::InvalidArgs {
                kernel: KERNEL,
                reason: "buffer smaller than required masked LM-head argmax shape".to_owned(),
            });
        }
        batch.set_kernel(pso)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_q)?;
        batch.set_buffer(2, w.scales)?;
        batch.set_buffer(3, w.biases)?;
        batch.set_buffer(4, allow_mask)?;
        batch.set_buffer(5, B::reborrow(partial_vals))?;
        batch.set_buffer(6, B::reborrow(partial_idxs))?;
        batch.set_bytes(7, &w.in_dim)?;
        batch.set_bytes(8, &w.out_dim)?;
        batch.set_bytes(9, &w.group_size)?;
        batch.set_bytes(10, &num_tgs_u32)?;
        batch.dispatch_threadgroups((num_tgs, 1, 1), (128, 1, 1))?;
        batch.barrier()?;
        self.encode_argmax_reduce(batch, partial_vals, partial_idxs, out_idx, num_tgs_u32)
    }

    fn encode_argmax_reduce(
        &self,
        batch: &mut B::Batch,
        partial_vals: B::View<'_>,
        partial_idxs: B::View<'_>,
        out_idx: B::View<'_>,
        count: u32,
    ) -> Result<()> {
        batch.set_kernel(&self.argmax_reduce_partials_f32)?;
        batch.set_buffer(0, partial_vals)?;
        batch.set_buffer(1, partial_idxs)?;
        batch.set_buffer(2, out_idx)?;
        batch.set_bytes(3, &count)?;
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }
}
