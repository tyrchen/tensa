//! Standalone ReLU² activations and fused post-MoE residual-add + RMSNorm kernels for
//! [`SharedRelu2MoeOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, Result};

use super::{
    Add3RmsNormParams, Relu2ElemParams, SharedRelu2MoeOps, align_up_256, check_len, checked_bytes,
};

impl<B: Backend> SharedRelu2MoeOps<B> {
    /// Encodes fused `out_bf16[i] = bf16(a_f32[i] + f32(b_bf16[i]))`.
    ///
    /// Eliminates an intermediate `f32_to_bf16` conversion and barrier when merging routed MoE
    /// FP32 output with shared-expert BF16 output.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero/overflow count or undersized buffers.
    pub fn add_f32_bf16_to_bf16(
        &self,
        enc: &mut B::Batch,
        a_f32: B::View<'_>,
        b_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::add_f32_bf16_to_bf16";
        if count == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "count must be non-zero".to_owned(),
            });
        }
        check_len(
            K,
            "a_f32",
            a_f32.len_bytes(),
            checked_bytes(K, &[count], 4)?,
        )?;
        check_len(
            K,
            "b_bf16",
            b_bf16.len_bytes(),
            checked_bytes(K, &[count], 2)?,
        )?;
        check_len(
            K,
            "out_bf16",
            out_bf16.len_bytes(),
            checked_bytes(K, &[count], 2)?,
        )?;
        let p = Relu2ElemParams {
            count: u32::try_from(count).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "count overflow".to_owned(),
            })?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let quads = count.div_ceil(4);
        enc.set_kernel(&self.add_f32_bf16_to_bf16)?;
        enc.set_buffer(0, a_f32)?;
        enc.set_buffer(1, b_bf16)?;
        enc.set_buffer(2, out_bf16)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((quads.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Encodes fused 3-way residual add (`hidden += routed_f32 [+ shared_bf16]`) + next pre-RMSNorm
    /// in a single pass, eliminating `add_f32_bf16_to_bf16` + 1 barrier per MoE layer.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn add3_f32_bf16_rmsnorm_bf16(
        &self,
        enc: &mut B::Batch,
        hidden_bf16: B::View<'_>,
        routed_f32: B::View<'_>,
        shared_bf16: Option<B::View<'_>>,
        norm_w_bf16: B::View<'_>,
        norm_out_bf16: B::View<'_>,
        num_tokens: usize,
        hidden_dim: usize,
        eps: f32,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::add3_f32_bf16_rmsnorm_bf16";
        if num_tokens == 0 || hidden_dim == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens, hidden_dim must be non-zero and eps > 0".to_owned(),
            });
        }
        let bf16_need = checked_bytes(K, &[num_tokens, hidden_dim], 2)?;
        let f32_need = checked_bytes(K, &[num_tokens, hidden_dim], 4)?;
        let w_need = checked_bytes(K, &[hidden_dim], 2)?;
        check_len(K, "hidden_bf16", hidden_bf16.len_bytes(), bf16_need)?;
        check_len(K, "routed_f32", routed_f32.len_bytes(), f32_need)?;
        check_len(K, "norm_w_bf16", norm_w_bf16.len_bytes(), w_need)?;
        check_len(K, "norm_out_bf16", norm_out_bf16.len_bytes(), bf16_need)?;
        if let Some(ref s) = shared_bf16 {
            check_len(K, "shared_bf16", s.len_bytes(), bf16_need)?;
        }
        let p = Add3RmsNormParams {
            num_tokens: u32::try_from(num_tokens).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "num_tokens overflow".to_owned(),
            })?,
            hidden_dim: u32::try_from(hidden_dim).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "hidden_dim overflow".to_owned(),
            })?,
            eps,
            has_shared: u32::from(shared_bf16.is_some()),
        };
        enc.set_kernel(&self.add3_f32_bf16_rmsnorm_bf16)?;
        enc.set_buffer(0, B::reborrow(hidden_bf16))?;
        enc.set_buffer(1, routed_f32)?;
        match shared_bf16 {
            Some(s) => enc.set_buffer(2, s)?,
            None => enc.set_buffer(2, hidden_bf16)?,
        }
        enc.set_buffer(3, norm_w_bf16)?;
        enc.set_buffer(4, norm_out_bf16)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((num_tokens, 1, 1), (256, 1, 1))
    }

    /// Fused 3-way residual add + next pre-RMSNorm + optional SM120a NVFP4 dynamic per-row
    /// quantization directly into `fp4_out` (`[pk | sf | row_scale]`).
    ///
    /// Returns `Ok(true)` when `fp4_out` was populated in the fused pass, or `Ok(false)` when it
    /// fell back to BF16-only [`Self::add3_f32_bf16_rmsnorm_bf16`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn add3_f32_bf16_rmsnorm_opt_fp4_bf16(
        &self,
        enc: &mut B::Batch,
        hidden_bf16: B::View<'_>,
        routed_f32: B::View<'_>,
        shared_bf16: Option<B::View<'_>>,
        norm_w_bf16: B::View<'_>,
        norm_out_bf16: B::View<'_>,
        fp4_out: Option<B::View<'_>>,
        num_tokens: usize,
        hidden_dim: usize,
        eps: f32,
    ) -> Result<bool> {
        const K: &str = "SharedRelu2MoeOps::add3_f32_bf16_rmsnorm_opt_fp4_bf16";
        let pk_len = align_up_256(num_tokens.saturating_mul(hidden_dim / 2));
        let sf_len = align_up_256(num_tokens.saturating_mul(hidden_dim / 16));
        let rs_len = align_up_256(num_tokens.saturating_mul(4));
        let fp4_need = pk_len + sf_len + rs_len;
        if let (Some(k_fp4), Some(fp4_buf)) = (&self.add3_f32_bf16_rmsnorm_fp4_bf16, fp4_out)
            && num_tokens > 0
            && hidden_dim > 0
            && hidden_dim <= 4096
            && hidden_dim.is_multiple_of(64)
            && eps.is_finite()
            && eps > 0.0
            && fp4_buf.len_bytes() >= fp4_need
        {
            let bf16_need = checked_bytes(K, &[num_tokens, hidden_dim], 2)?;
            let f32_need = checked_bytes(K, &[num_tokens, hidden_dim], 4)?;
            let w_need = checked_bytes(K, &[hidden_dim], 2)?;
            check_len(K, "hidden_bf16", hidden_bf16.len_bytes(), bf16_need)?;
            check_len(K, "routed_f32", routed_f32.len_bytes(), f32_need)?;
            check_len(K, "norm_w_bf16", norm_w_bf16.len_bytes(), w_need)?;
            check_len(K, "norm_out_bf16", norm_out_bf16.len_bytes(), bf16_need)?;
            if let Some(ref s) = shared_bf16 {
                check_len(K, "shared_bf16", s.len_bytes(), bf16_need)?;
            }
            let out_pk = fp4_buf.subslice(0, pk_len)?;
            let out_sf = fp4_buf.subslice(pk_len, sf_len)?;
            let out_rs = fp4_buf.subslice(pk_len + sf_len, rs_len)?;
            let p = Add3RmsNormParams {
                num_tokens: u32::try_from(num_tokens).map_err(|_| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "num_tokens overflow".to_owned(),
                })?,
                hidden_dim: u32::try_from(hidden_dim).map_err(|_| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "hidden_dim overflow".to_owned(),
                })?,
                eps,
                has_shared: u32::from(shared_bf16.is_some()),
            };
            enc.set_kernel(k_fp4)?;
            enc.set_buffer(0, B::reborrow(hidden_bf16))?;
            enc.set_buffer(1, routed_f32)?;
            match shared_bf16 {
                Some(s) => enc.set_buffer(2, s)?,
                None => enc.set_buffer(2, hidden_bf16)?,
            }
            enc.set_buffer(3, norm_w_bf16)?;
            enc.set_buffer(4, norm_out_bf16)?;
            enc.set_buffer(5, out_pk)?;
            enc.set_buffer(6, out_sf)?;
            enc.set_buffer(7, out_rs)?;
            enc.set_bytes(8, &p)?;
            enc.dispatch_threadgroups((num_tokens, 1, 1), (256, 1, 1))?;
            return Ok(true);
        }
        self.add3_f32_bf16_rmsnorm_bf16(
            enc,
            hidden_bf16,
            routed_f32,
            shared_bf16,
            norm_w_bf16,
            norm_out_bf16,
            num_tokens,
            hidden_dim,
            eps,
        )?;
        Ok(false)
    }

    /// Encodes elementwise `y = max(0, x)^2` on BF16 (supports in-place `x == y`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero/overflow count or undersized buffers.
    pub fn relu2_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        y_bf16: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::relu2_bf16";
        if count == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "count must be non-zero".to_owned(),
            });
        }
        let need = checked_bytes(K, &[count], 2)?;
        check_len(K, "x_bf16", x_bf16.len_bytes(), need)?;
        check_len(K, "y_bf16", y_bf16.len_bytes(), need)?;
        let p = Relu2ElemParams {
            count: u32::try_from(count).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "count overflow".to_owned(),
            })?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.relu2_bf16)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, y_bf16)?;
        enc.set_bytes(2, &p)?;
        enc.dispatch_threadgroups((count.div_ceil(256), 1, 1), (256, 1, 1))
    }

    /// Encodes elementwise `y = max(0, x)^2` on FP32 (supports in-place `x == y`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero/overflow count or undersized buffers.
    pub fn relu2_f32(
        &self,
        enc: &mut B::Batch,
        x_f32: B::View<'_>,
        y_f32: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::relu2_f32";
        if count == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "count must be non-zero".to_owned(),
            });
        }
        let need = checked_bytes(K, &[count], 4)?;
        check_len(K, "x_f32", x_f32.len_bytes(), need)?;
        check_len(K, "y_f32", y_f32.len_bytes(), need)?;
        let p = Relu2ElemParams {
            count: u32::try_from(count).map_err(|_| BackendError::InvalidArgs {
                kernel: K,
                reason: "count overflow".to_owned(),
            })?,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.relu2_f32)?;
        enc.set_buffer(0, x_f32)?;
        enc.set_buffer(1, y_f32)?;
        enc.set_bytes(2, &p)?;
        enc.dispatch_threadgroups((count.div_ceil(256), 1, 1), (256, 1, 1))
    }
}
