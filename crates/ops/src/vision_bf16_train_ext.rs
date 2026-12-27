//! Wave 4 Roofline extensions on [`SharedVisionBf16TrainOps`]:
//! - Horizontal dual-branch LoRA Implicit GEMM 3×3 Conv2d (`fwd_dual` & `bwd_dx_dual`)
//! - Device-side full-step zero-sync grad-norm clip + fused AdamW/EMA/BF16-sync optimizer
//! - Generic Hopper/Ada dynamic FP8 (`E4M3` / `E5M2`) quantization + `cuBLASLt` FP8 Tensor Core
//!   GEMM
#![forbid(unsafe_code)]

use std::sync::OnceLock;

use tensa_core::{Backend, DType, GemmDescriptor, GemmLayout, KernelEncoder, Result};

use super::SharedVisionBf16TrainOps;
use crate::vision::Conv2dSpec;

/// Returns whether opt-in Hopper/Ada FP8 Tensor Core GEMM (`TENSA_CUDA_FP8=1`) is enabled.
/// Defaults to `false` (BF16 default for strict diffusion fidelity).
#[must_use]
pub fn cuda_fp8_train_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("TENSA_CUDA_FP8").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Vbf16DualConvParams {
    batch: u32,
    c_in: u32,
    c_out: u32,
    rank: u32,
    h: u32,
    w: u32,
    has_bias: u32,
    beta_dx: f32,
}

impl<B: Backend> SharedVisionBf16TrainOps<B> {
    /// Whether device-side zero-sync full-step optimizer kernels are bound.
    #[must_use]
    pub const fn has_dev_ctrl_optimizer(&self) -> bool {
        self.reduce_grad_norm_clip.is_some() && self.adamw_ema_sync_dev_ctrl.is_some()
    }

    /// Whether dynamic FP8 quantization kernels are bound (SM89+/SM90).
    #[must_use]
    pub const fn has_fp8_quantize(&self) -> bool {
        self.amax_reduce.is_some() && self.quantize_fp8.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_implicit_3x3_fwd_dual<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        weight: B::View<'_>,
        bias: Option<B::View<'_>>,
        lora_a: B::View<'_>,
        y_out: B::View<'_>,
        h_out: B::View<'_>,
        spec: Conv2dSpec,
        rank: usize,
    ) -> Result<()> {
        let Some(kern) = &self.implicit_conv3x3_fwd_dual else {
            return Ok(());
        };
        let params = Vbf16DualConvParams {
            batch: spec.batch as u32,
            c_in: spec.c_in as u32,
            c_out: spec.c_out as u32,
            rank: rank as u32,
            h: spec.h_in as u32,
            w: spec.w_in as u32,
            has_bias: u32::from(bias.is_some()),
            beta_dx: 0.0,
        };
        enc.set_kernel(kern)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, weight)?;
        self.set_opt_buf(enc, 2, bias)?;
        enc.set_buffer(3, lora_a)?;
        enc.set_buffer(4, y_out)?;
        enc.set_buffer(5, h_out)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups(
            (
                spec.c_out.div_ceil(64),
                spec.w_in.div_ceil(8),
                spec.batch * spec.h_in.div_ceil(8),
            ),
            (128, 1, 1),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_implicit_3x3_bwd_dx_dual<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        dy: B::View<'_>,
        weight: B::View<'_>,
        dh: B::View<'_>,
        lora_a: B::View<'_>,
        dx: B::View<'_>,
        spec: Conv2dSpec,
        rank: usize,
        beta_dx: f32,
    ) -> Result<()> {
        let Some(kern) = &self.implicit_conv3x3_bwd_dx_dual else {
            return Ok(());
        };
        let params = Vbf16DualConvParams {
            batch: spec.batch as u32,
            c_in: spec.c_in as u32,
            c_out: spec.c_out as u32,
            rank: rank as u32,
            h: spec.h_in as u32,
            w: spec.w_in as u32,
            has_bias: 0,
            beta_dx,
        };
        enc.set_kernel(kern)?;
        enc.set_buffer(0, dy)?;
        enc.set_buffer(1, weight)?;
        enc.set_buffer(2, dh)?;
        enc.set_buffer(3, lora_a)?;
        enc.set_buffer(4, dx)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups(
            (
                spec.c_in.div_ceil(64),
                spec.w_in.div_ceil(8),
                spec.batch * spec.h_in.div_ceil(8),
            ),
            (128, 1, 1),
        )
    }

    /// Reduces `partial_sq[0..blocks]` on GPU and writes `[raw_gnorm, eff_grad_scale]` into
    /// `step_ctrl_f32[8..10]` without any CPU-GPU synchronization.
    ///
    /// `step_ctrl_f32` layout (10 floats):
    /// `[0]=lr, [1]=weight_decay, [2]=bc1, [3]=bc2, [4]=max_grad_norm, [5]=inv_grad_accum,
    ///  [6]=ema_decay, [7]=0.0, [8]=out_gnorm, [9]=out_eff_scale`.
    ///
    /// # Errors
    ///
    /// Returns an error on kernel dispatch failure.
    pub fn reduce_grad_norm_clip<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        partial_sq: B::View<'_>,
        step_ctrl_f32: B::View<'_>,
        blocks: usize,
    ) -> Result<()> {
        let Some(kern) = &self.reduce_grad_norm_clip else {
            return Ok(());
        };
        enc.set_kernel(kern)?;
        enc.set_buffer(0, partial_sq)?;
        enc.set_buffer(1, step_ctrl_f32)?;
        enc.set_bytes(2, &(blocks as u32))?;
        enc.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Single-launch fused FP32 AdamW + EMA + zero_grad + BF16 shadow sync reading dynamic
    /// step hyperparameters & clipped gradient scale from `step_ctrl_f32` on GPU.
    ///
    /// # Errors
    ///
    /// Returns an error on kernel dispatch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_ema_sync_bf16_dev_ctrl<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        params_f32: B::View<'_>,
        grads_f32: B::View<'_>,
        m_f32: B::View<'_>,
        v_f32: B::View<'_>,
        ema_f32: B::View<'_>,
        params_bf16: B::View<'_>,
        step_ctrl_f32: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        let Some(kern) = &self.adamw_ema_sync_dev_ctrl else {
            return Ok(());
        };
        enc.set_kernel(kern)?;
        enc.set_buffer(0, params_f32)?;
        enc.set_buffer(1, grads_f32)?;
        enc.set_buffer(2, m_f32)?;
        enc.set_buffer(3, v_f32)?;
        enc.set_buffer(4, ema_f32)?;
        enc.set_buffer(5, params_bf16)?;
        enc.set_buffer(6, step_ctrl_f32)?;
        enc.set_bytes(7, &(count as u32))?;
        enc.dispatch_threads((count, 1, 1), (256, 1, 1))
    }

    /// Dynamically quantizes a BF16 tensor `[count]` to FP8 (`E4M3` when `is_e5m2 == false`,
    /// `E5M2` when `is_e5m2 == true`) on GPU, writing the per-tensor dequantization scale
    /// `max(amax, 1e-6) / fp8_max` into `scale_out[0]`.
    ///
    /// # Errors
    ///
    /// Returns an error on kernel dispatch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn quantize_bf16_to_fp8<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_bf16: B::View<'_>,
        amax_u32_scratch: B::View<'_>,
        scale_f32_out: B::View<'_>,
        y_fp8_out: B::View<'_>,
        count: usize,
        is_e5m2: bool,
    ) -> Result<()> {
        let (Some(amax_k), Some(q_k)) = (&self.amax_reduce, &self.quantize_fp8) else {
            return Ok(());
        };
        self.zero_f32(enc, B::reborrow(amax_u32_scratch), 1)?;
        let blocks = count.div_ceil(256).clamp(1, 256);
        enc.set_kernel(amax_k)?;
        enc.set_buffer(0, B::reborrow(x_bf16))?;
        enc.set_buffer(1, B::reborrow(amax_u32_scratch))?;
        enc.set_bytes(2, &(count as u32))?;
        enc.dispatch_threadgroups((blocks, 1, 1), (256, 1, 1))?;

        enc.set_kernel(q_k)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, amax_u32_scratch)?;
        enc.set_buffer(2, scale_f32_out)?;
        enc.set_buffer(3, y_fp8_out)?;
        enc.set_bytes(4, &(count as u32))?;
        enc.set_bytes(5, &u32::from(is_e5m2))?;
        enc.dispatch_threads((count.div_ceil(2), 1, 1), (256, 1, 1))
    }

    /// Computes `Y_bf16[M, N] = beta * Y + alpha * X_bf16[M, K] @ W[N, K]^T + bias`, routing to
    /// Hopper/Ada native FP8 (`E4M3` × `E4M3` -> `BF16`) via `cuBLASLt` when `TENSA_CUDA_FP8=1`
    /// and pre-quantized `(w_fp8, w_scale)` are supplied, or BF16 Tensor Cores otherwise.
    ///
    /// # Errors
    ///
    /// Returns an error on kernel or `cuBLASLt` encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nt_bf16_or_fp8<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x_bf16: B::View<'_>,
        w_bf16: B::View<'_>,
        w_fp8_opt: Option<(B::View<'_>, B::View<'_>)>,
        x_fp8_scratch: B::View<'_>,
        x_amax_scratch: B::View<'_>,
        x_scale_scratch: B::View<'_>,
        bias: Option<B::View<'_>>,
        y_bf16: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if cuda_fp8_train_enabled()
            && self.has_fp8_quantize()
            && m >= 64
            && n >= 64
            && k >= 64
            && m.is_multiple_of(16)
            && n.is_multiple_of(16)
            && k.is_multiple_of(16)
            && let Some((w_fp8, w_scale)) = w_fp8_opt
        {
            self.quantize_bf16_to_fp8(
                enc,
                B::reborrow(x_bf16),
                x_amax_scratch,
                B::reborrow(x_scale_scratch),
                B::reborrow(x_fp8_scratch),
                m * k,
                false,
            )?;
            if enc.try_encode_fp8_gemm(
                x_fp8_scratch,
                w_fp8,
                x_scale_scratch,
                w_scale,
                bias.as_ref().map(|b| B::reborrow(*b)),
                B::reborrow(y_bf16),
                GemmDescriptor {
                    layout: GemmLayout::Nt,
                    in_dtype: DType::F8E4M3,
                    out_dtype: DType::BF16,
                    m,
                    n,
                    k,
                    alpha,
                    beta,
                },
            )? {
                return Ok(());
            }
        }
        self.gemm_nt_bf16(enc, x_bf16, w_bf16, bias, y_bf16, m, k, n, alpha, beta)
    }
}
