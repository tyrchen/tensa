//! Wave 4 Roofline extensions on [`SharedVisionBf16TrainOps`]:
//! - Horizontal dual-branch LoRA Implicit GEMM 3×3 Conv2d (`fwd_dual` & `bwd_dx_dual`)
//! - Device-side full-step zero-sync grad-norm clip + fused AdamW/EMA/BF16-sync optimizer
//! - Generic Hopper/Ada dynamic FP8 (`E4M3` / `E5M2`) quantization + `cuBLASLt` FP8 Tensor Core
//!   GEMM
#![forbid(unsafe_code)]

use std::sync::OnceLock;

use tensa_core::{Backend, DType, GemmDescriptor, GemmLayout, KernelEncoder, Result};

use super::{
    SharedVisionBf16TrainOps, Vbf16GroupNormAddBiasParams, Vbf16ImplicitConvParams,
    Vbf16MultiSplitParams,
};
use crate::vision::{ChannelModMode, Conv2dSpec, VisionActivation};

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
        let Some(kern) = self
            .implicit_conv3x3_fwd_dual_sm90a
            .as_ref()
            .or(self.implicit_conv3x3_fwd_dual.as_ref())
        else {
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
        let Some(kern) = self
            .implicit_conv3x3_bwd_dx_dual_sm90a
            .as_ref()
            .or(self.implicit_conv3x3_bwd_dx_dual.as_ref())
        else {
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

    /// Fused NHWC BF16 `act(GroupNorm(x + add_bias[b, c]))` forward with FP32 stats.
    ///
    /// Eliminates the separate `channel_modulate(Add)` pass and intermediate `h_pre_gn` buffer.
    ///
    /// # Errors
    ///
    /// Returns an error on kernel dispatch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_add_bias_nhwc_bf16_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        add_bias: B::View<'_>,
        weight_f32: Option<B::View<'_>>,
        bias_f32: Option<B::View<'_>>,
        y: B::View<'_>,
        mean_f32: B::View<'_>,
        rstd_f32: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
        act: VisionActivation,
    ) -> Result<()> {
        let params = Vbf16GroupNormAddBiasParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            num_groups: num_groups as u32,
            eps,
            has_affine: u32::from(weight_f32.is_some()),
            act_mode: act as u32,
            beta_x: 0.0,
            beta_p: 0.0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.group_norm_add_bias_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, add_bias)?;
        self.set_opt_buf(enc, 2, weight_f32)?;
        self.set_opt_buf(enc, 3, bias_f32)?;
        enc.set_buffer(4, y)?;
        enc.set_buffer(5, mean_f32)?;
        enc.set_buffer(6, rstd_f32)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups((num_groups, batch, 1), (256, 1, 1))
    }

    /// Fused NHWC BF16 `act(GroupNorm(x + add_bias[b, c]))` backward producing BOTH `dx` AND
    /// `d_add_bias[b, c]` in a single pass.
    ///
    /// # Errors
    ///
    /// Returns an error on kernel dispatch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_add_bias_nhwc_bf16_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        add_bias: B::View<'_>,
        dy: B::View<'_>,
        mean_f32: B::View<'_>,
        rstd_f32: B::View<'_>,
        weight_f32: Option<B::View<'_>>,
        bias_f32: Option<B::View<'_>>,
        dx: B::View<'_>,
        d_add_bias: B::View<'_>,
        batch: usize,
        channels: usize,
        hw: usize,
        num_groups: usize,
        eps: f32,
        act: VisionActivation,
        beta_x: f32,
        beta_p: f32,
    ) -> Result<()> {
        if channels / num_groups > 64 {
            // Unfused fallback for unusually large `c_per_g > 64`.
            self.group_norm_nhwc_bf16_bwd(
                enc,
                B::reborrow(x),
                B::reborrow(dy),
                mean_f32,
                rstd_f32,
                weight_f32,
                bias_f32,
                B::reborrow(dx),
                batch,
                channels,
                hw,
                num_groups,
                eps,
                act,
                beta_x,
            )?;
            return self.channel_modulate_nhwc_bf16_bwd(
                enc,
                x,
                add_bias,
                B::reborrow(dx),
                dx,
                d_add_bias,
                batch,
                channels,
                hw,
                ChannelModMode::AddBias,
                0.0,
                beta_p,
            );
        }
        let params = Vbf16GroupNormAddBiasParams {
            batch: batch as u32,
            channels: channels as u32,
            hw: hw as u32,
            num_groups: num_groups as u32,
            eps,
            has_affine: u32::from(weight_f32.is_some()),
            act_mode: act as u32,
            beta_x,
            beta_p,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.set_kernel(&self.group_norm_add_bias_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, add_bias)?;
        enc.set_buffer(2, dy)?;
        enc.set_buffer(3, mean_f32)?;
        enc.set_buffer(4, rstd_f32)?;
        self.set_opt_buf(enc, 5, weight_f32)?;
        self.set_opt_buf(enc, 6, bias_f32)?;
        enc.set_buffer(7, dx)?;
        enc.set_buffer(8, d_add_bias)?;
        enc.set_bytes(9, &params)?;
        enc.dispatch_threadgroups((num_groups, batch, 1), (256, 1, 1))
    }

    /// Native NHWC BF16 LoRA-wrapped Conv2d backward reusing pre-saved `saved_h = Conv(X, A)`
    /// from forward (eliminates redundant backward `H` recomputation!).
    ///
    /// # Errors
    ///
    /// Returns an error on invalid geometry or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_conv2d_nhwc_bf16_bwd_with_h<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        saved_h: B::View<'_>,
        dy: B::View<'_>,
        weight: B::View<'_>,
        lora_a: B::View<'_>,
        lora_b: B::View<'_>,
        dx: B::View<'_>,
        d_lora_a_f32: B::View<'_>,
        d_lora_b_f32: B::View<'_>,
        col_scratch: B::View<'_>,
        dcol_scratch: B::View<'_>,
        lora_dh_scratch: B::View<'_>,
        spec: Conv2dSpec,
        rank: usize,
        scale: f32,
        beta_dx: f32,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        let m = spec.batch * h_out * w_out;
        let is_1x1 = spec.kh == 1
            && spec.kw == 1
            && spec.sh == 1
            && spec.sw == 1
            && spec.ph == 0
            && spec.pw == 0;
        let lora_spec = Conv2dSpec {
            c_out: rank,
            ..spec
        };
        if is_1x1 {
            self.gemm_tn_bf16_to_f32(
                enc,
                B::reborrow(dy),
                saved_h,
                d_lora_b_f32,
                spec.c_out,
                m,
                rank,
                scale,
                1.0,
            )?;
            self.gemm_nn_bf16(
                enc,
                B::reborrow(dy),
                lora_b,
                B::reborrow(lora_dh_scratch),
                m,
                spec.c_out,
                rank,
                scale,
                0.0,
            )?;
            self.gemm_tn_bf16_to_f32(
                enc,
                B::reborrow(lora_dh_scratch),
                x,
                d_lora_a_f32,
                rank,
                m,
                spec.c_in,
                1.0,
                1.0,
            )?;
            self.gemm_nn_bf16(
                enc,
                dy,
                weight,
                B::reborrow(dx),
                m,
                spec.c_out,
                spec.c_in,
                1.0,
                beta_dx,
            )?;
            return self.gemm_nn_bf16(
                enc,
                lora_dh_scratch,
                lora_a,
                dx,
                m,
                rank,
                spec.c_in,
                1.0,
                1.0,
            );
        }
        if self.can_use_implicit_3x3(spec)
            && self.can_use_implicit_3x3(lora_spec)
            && spec.c_out.is_multiple_of(16)
            && rank.is_multiple_of(16)
            && (self.implicit_conv3x3_bwd_dw_sm90a.is_some()
                || self.implicit_conv3x3_bwd_dw.is_some())
        {
            // 1. `dB_f32 += scale * dY^T @ saved_h` (zero H recompute!)
            self.gemm_tn_bf16_to_f32(
                enc,
                B::reborrow(dy),
                saved_h,
                d_lora_b_f32,
                spec.c_out,
                m,
                rank,
                scale,
                1.0,
            )?;
            // 2. `dh = scale * dY @ B`
            self.gemm_nn_bf16(
                enc,
                B::reborrow(dy),
                lora_b,
                B::reborrow(lora_dh_scratch),
                m,
                spec.c_out,
                rank,
                scale,
                0.0,
            )?;
            // 3. `dA_f32 += ImplicitBwdDw(dh, x)` (Hopper Split-P WGMMA when available)
            let dw_params = Vbf16ImplicitConvParams {
                batch: spec.batch as u32,
                c_in: spec.c_in as u32,
                c_out: rank as u32,
                h: spec.h_in as u32,
                w: spec.w_in as u32,
                has_bias: 0,
                act_mode: 0,
                alpha: 1.0,
                beta: 1.0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            if let Some(dw_sm90a) = &self.implicit_conv3x3_bwd_dw_sm90a {
                let hw = spec.h_in * spec.w_in;
                let split_p: u32 = if hw >= 4096 {
                    4
                } else if hw >= 1024 {
                    2
                } else {
                    1
                };
                enc.set_kernel(dw_sm90a)?;
                enc.set_buffer(0, B::reborrow(lora_dh_scratch))?;
                enc.set_buffer(1, x)?;
                enc.set_buffer(2, d_lora_a_f32)?;
                enc.set_bytes(3, &dw_params)?;
                enc.set_bytes(4, &split_p)?;
                enc.dispatch_threadgroups(
                    (
                        spec.c_in.div_ceil(64),
                        9 * rank.div_ceil(64),
                        spec.batch * split_p as usize,
                    ),
                    (128, 1, 1),
                )?;
            } else if let Some(dw_kern) = &self.implicit_conv3x3_bwd_dw {
                enc.set_kernel(dw_kern)?;
                enc.set_buffer(0, B::reborrow(lora_dh_scratch))?;
                enc.set_buffer(1, x)?;
                enc.set_buffer(2, d_lora_a_f32)?;
                enc.set_bytes(3, &dw_params)?;
                enc.dispatch_threadgroups(
                    (spec.c_in.div_ceil(64), 9 * rank.div_ceil(64), spec.batch),
                    (128, 1, 1),
                )?;
            }
            // 4. `dX = beta_dx * dX + ImplicitBwdDx(dY, W) + ImplicitBwdDx(dh, A)`
            if self.implicit_conv3x3_bwd_dx_dual_sm90a.is_some()
                || self.implicit_conv3x3_bwd_dx_dual.is_some()
            {
                return self.dispatch_implicit_3x3_bwd_dx_dual(
                    enc,
                    dy,
                    weight,
                    lora_dh_scratch,
                    lora_a,
                    dx,
                    spec,
                    rank,
                    beta_dx,
                );
            }
            self.conv2d_nhwc_bf16_bwd_dx(
                enc,
                dy,
                weight,
                B::reborrow(dx),
                B::reborrow(dcol_scratch),
                spec,
                1.0,
                beta_dx,
            )?;
            return self.conv2d_nhwc_bf16_bwd_dx(
                enc,
                lora_dh_scratch,
                lora_a,
                dx,
                dcol_scratch,
                lora_spec,
                1.0,
                1.0,
            );
        }
        // General strided / non-3x3 path reusing `saved_h` for `dB`.
        let k = spec.c_in * spec.kh * spec.kw;
        self.im2col_nhwc_bf16(enc, x, B::reborrow(col_scratch), spec)?;
        self.gemm_tn_bf16_to_f32(
            enc,
            B::reborrow(dy),
            saved_h,
            d_lora_b_f32,
            spec.c_out,
            m,
            rank,
            scale,
            1.0,
        )?;
        self.gemm_nn_bf16(
            enc,
            B::reborrow(dy),
            lora_b,
            B::reborrow(lora_dh_scratch),
            m,
            spec.c_out,
            rank,
            scale,
            0.0,
        )?;
        self.gemm_tn_bf16_to_f32(
            enc,
            B::reborrow(lora_dh_scratch),
            col_scratch,
            d_lora_a_f32,
            rank,
            m,
            k,
            1.0,
            1.0,
        )?;
        self.gemm_nn_bf16(
            enc,
            dy,
            weight,
            B::reborrow(dcol_scratch),
            m,
            spec.c_out,
            k,
            1.0,
            0.0,
        )?;
        self.gemm_nn_bf16(
            enc,
            lora_dh_scratch,
            lora_a,
            B::reborrow(dcol_scratch),
            m,
            rank,
            k,
            1.0,
            1.0,
        )?;
        self.col2im_nhwc_bf16(enc, dcol_scratch, dx, spec, beta_dx)
    }

    /// Native BF16 LoRA-wrapped Linear backward reusing pre-saved `saved_h = X @ A^T` from
    /// forward (eliminates redundant backward `H` GEMM!).
    ///
    /// # Errors
    ///
    /// Returns an error on command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn lora_linear_bf16_bwd_with_h<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        saved_h: B::View<'_>,
        dy: B::View<'_>,
        weight: B::View<'_>,
        lora_a: B::View<'_>,
        lora_b: B::View<'_>,
        dx: B::View<'_>,
        d_lora_a_f32: B::View<'_>,
        d_lora_b_f32: B::View<'_>,
        lora_dh_scratch: B::View<'_>,
        m: usize,
        k: usize,
        n: usize,
        rank: usize,
        scale: f32,
        beta_dx: f32,
    ) -> Result<()> {
        self.gemm_tn_bf16_to_f32(
            enc,
            B::reborrow(dy),
            saved_h,
            d_lora_b_f32,
            n,
            m,
            rank,
            scale,
            1.0,
        )?;
        self.gemm_nn_bf16(
            enc,
            B::reborrow(dy),
            lora_b,
            B::reborrow(lora_dh_scratch),
            m,
            n,
            rank,
            scale,
            0.0,
        )?;
        self.gemm_tn_bf16_to_f32(
            enc,
            B::reborrow(lora_dh_scratch),
            x,
            d_lora_a_f32,
            rank,
            m,
            k,
            1.0,
            1.0,
        )?;
        self.gemm_nn_bf16(enc, dy, weight, B::reborrow(dx), m, n, k, 1.0, beta_dx)?;
        self.gemm_nn_bf16(enc, lora_dh_scratch, lora_a, dx, m, rank, k, 1.0, 1.0)
    }

    /// Vectorized `uint4` split of `[rows, ways * dim]` BF16 -> 2 or 3 contiguous `[rows, dim]`
    /// buffers (for fused QKV / KV projections). Requires `dim % 8 == 0` and `ways` in `2..=3`.
    ///
    /// # Errors
    ///
    /// Returns an error on kernel dispatch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src: B::View<'_>,
        dst0: B::View<'_>,
        dst1: B::View<'_>,
        dst2: Option<B::View<'_>>,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        let ways = if dst2.is_some() { 3u32 } else { 2u32 };
        let params = Vbf16MultiSplitParams {
            rows: rows as u32,
            dim: dim as u32,
            ways,
            _pad0: 0,
        };
        enc.set_kernel(&self.split_qkv_vec8)?;
        enc.set_buffer(0, src)?;
        enc.set_buffer(1, dst0)?;
        enc.set_buffer(2, dst1)?;
        self.set_opt_buf(enc, 3, dst2)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((dim / 8, rows, 1), (32, 8, 1))
    }

    /// Vectorized `uint4` concat of 2 or 3 contiguous `[rows, dim]` BF16 buffers ->
    /// `[rows, ways * dim]` (backward partner of [`Self::split_qkv_bf16`]).
    ///
    /// # Errors
    ///
    /// Returns an error on kernel dispatch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn concat_qkv_bf16<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        src0: B::View<'_>,
        src1: B::View<'_>,
        src2: Option<B::View<'_>>,
        dst: B::View<'_>,
        rows: usize,
        dim: usize,
    ) -> Result<()> {
        let ways = if src2.is_some() { 3u32 } else { 2u32 };
        let params = Vbf16MultiSplitParams {
            rows: rows as u32,
            dim: dim as u32,
            ways,
            _pad0: 0,
        };
        enc.set_kernel(&self.concat_qkv_vec8)?;
        enc.set_buffer(0, src0)?;
        enc.set_buffer(1, src1)?;
        self.set_opt_buf(enc, 2, src2)?;
        enc.set_buffer(3, dst)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threads((dim / 8, rows, 1), (32, 8, 1))
    }

    /// Native NHWC BF16 Conv2d weight gradient (`dW_f32[C_out, K] = alpha * dY^T @ im2col(X) +
    /// beta_dw * dW_f32`) routed through Tensor Core `cuBLASLt` / Metal NAX `gemm_tn_bf16_to_f32`
    /// (`clade:DES-545` §2.3 #4, `clade:PLAN-125` PR-4.2).
    ///
    /// - For `1x1, stride=1, pad=0` pointwise convolutions, bypasses `im2col` completely and runs a
    ///   single Tensor Core TN GEMM directly on `(dy, x)`.
    /// - For general `kh x kw` (including `3x3 stride=2 pad=1` in `AudioTower` CNNs), unfolds `x`
    ///   via vectorized `im2col_nhwc_bf16` into `col_scratch[B*Hout*Wout, kh*kw*Cin]` followed by
    ///   Tensor Core `gemm_tn_bf16_to_f32` accumulating directly into FP32 `dw_f32`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError`] on invalid convolution geometry or command encoding failure.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_nhwc_bf16_bwd_dw<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        dy: B::View<'_>,
        dw_f32: B::View<'_>,
        col_scratch: B::View<'_>,
        spec: Conv2dSpec,
        alpha: f32,
        beta_dw: f32,
    ) -> Result<()> {
        let (h_out, w_out) = spec.output_hw()?;
        let m = spec.batch * h_out * w_out;
        let is_1x1 = spec.kh == 1
            && spec.kw == 1
            && spec.sh == 1
            && spec.sw == 1
            && spec.ph == 0
            && spec.pw == 0;
        if is_1x1 {
            return self
                .gemm_tn_bf16_to_f32(enc, dy, x, dw_f32, spec.c_out, m, spec.c_in, alpha, beta_dw);
        }
        let k = spec.c_in * spec.kh * spec.kw;
        self.im2col_nhwc_bf16(enc, x, B::reborrow(col_scratch), spec)?;
        self.gemm_tn_bf16_to_f32(
            enc,
            dy,
            col_scratch,
            dw_f32,
            spec.c_out,
            m,
            k,
            alpha,
            beta_dw,
        )
    }
}
