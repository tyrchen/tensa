//! Forward (`E4M3 × E4M3`) and backward (`E5M2 × E4M3` for `dX` and FP32-accumulated `dW`)
//! single-batch command-list encoders for [`Fp8DelayedState`].
#![forbid(unsafe_code)]

use std::sync::atomic::Ordering;

use tensa_core::{
    Backend, CommandList, DType, DeviceBuffer, Fp8GemmDescriptor, GemmDescriptor, GemmLayout,
    KernelEncoder,
};
use tensa_ops::{Fp8Format, SharedTrainOps};

use super::{Fp8DelayedState, Fp8DeviceSlot, Fp8ProjKind, LayerFp8Forward};
use crate::{error::Result, model::LinearWeight};

/// Minimum MACs (`m * n * k`) required by `cuBLASLt` FP8 Tensor Core dispatch (`crates/cuda`).
const CUBLASLT_FP8_MIN_MACS: u64 = 32_768;

#[inline]
const fn hw_fp8_shape_eligible(supports_hw_fp8: bool, m: usize, n: usize, k: usize) -> bool {
    supports_hw_fp8
        && m >= 16
        && n >= 16
        && k >= 16
        && m.is_multiple_of(16)
        && n.is_multiple_of(16)
        && k.is_multiple_of(16)
        && (m as u64).saturating_mul(n as u64).saturating_mul(k as u64) >= CUBLASLT_FP8_MIN_MACS
}

impl<B: Backend> LayerFp8Forward<'_, B> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_forward_proj<'a>(
        &self,
        train_ops: &SharedTrainOps<B>,
        batch: &mut B::Batch,
        kind: Fp8ProjKind,
        weight: &LinearWeight<B>,
        x: B::View<'_>,
        bias: Option<B::View<'a>>,
        dummy_bias: B::View<'a>,
        out: B::View<'_>,
        dequant_w_scratch: Option<B::View<'_>>,
        m: usize,
        n: usize,
        k: usize,
        is_cuda: bool,
    ) -> Result<()> {
        self.state.encode_forward_proj(
            train_ops,
            batch,
            self.layer,
            kind,
            weight,
            x,
            bias,
            dummy_bias,
            out,
            dequant_w_scratch,
            m,
            n,
            k,
            is_cuda,
            self.update_scales,
        )
    }
}

impl<B: Backend> Fp8DelayedState<B> {
    fn encode_update_slot(&self, batch: &mut B::Batch, slot: &Fp8DeviceSlot<B>) -> Result<()> {
        self.ops.update_delayed_scale_f32(
            batch,
            slot.amax_cur_bits.slice(0, 4)?,
            slot.amax_history.slice(0, slot.history_len * 4)?,
            slot.scale_buf.slice(0, 8)?,
            slot.state_u32.slice(0, 16)?,
            slot.update_params(),
        )?;
        Ok(())
    }

    /// Encodes forward linear projection `out[m, n] = x[m, k] @ W[n, k]^T (+ bias)` using
    /// Delayed-Scaling FP8 (`E4M3 × E4M3`) on BF16 weights with zero D2H syncs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_forward_proj<'a>(
        &self,
        train_ops: &SharedTrainOps<B>,
        batch: &mut B::Batch,
        layer: usize,
        kind: Fp8ProjKind,
        weight: &LinearWeight<B>,
        x: B::View<'_>,
        bias: Option<B::View<'a>>,
        dummy_bias: B::View<'a>,
        out: B::View<'_>,
        dequant_w_scratch: Option<B::View<'_>>,
        m: usize,
        n: usize,
        k: usize,
        is_cuda: bool,
        update_scales: bool,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let proj = &self.layers[layer][kind as usize];
        let LinearWeight::Bf16(w_buf) = weight else {
            weight.forward_with_scratch(
                train_ops,
                batch,
                x,
                bias,
                dummy_bias,
                out,
                dequant_w_scratch,
                m,
                n,
                k,
                is_cuda,
            )?;
            batch.barrier()?;
            return Ok(());
        };
        if proj.is_fallen_back() {
            self.bf16_fallback_calls.fetch_add(1, Ordering::Relaxed);
            train_ops.bf16_gemm_nt(
                batch,
                x,
                w_buf.view(),
                bias,
                dummy_bias,
                out,
                m,
                n,
                k,
                is_cuda,
            )?;
            batch.barrier()?;
            return Ok(());
        }

        let x_elems = m * k;
        let w_elems = n * k;
        let x_amax = if update_scales {
            proj.x_slot.amax_cur_bits.slice(0, 4)?
        } else {
            self.scratch.scratch_amax.slice(0, 4)?
        };
        let w_amax = if update_scales {
            proj.w_slot.amax_cur_bits.slice(0, 4)?
        } else {
            self.scratch.scratch_amax.slice(0, 4)?
        };

        self.ops.quant_amax_bf16(
            batch,
            B::reborrow(x),
            self.scratch.act_fp8_a.slice(0, x_elems)?,
            proj.x_slot.scale_buf.slice(0, 4)?,
            x_amax,
            x_elems,
            Fp8Format::E4m3,
        )?;
        self.ops.quant_amax_bf16(
            batch,
            w_buf.view(),
            self.scratch.weight_fp8.slice(0, w_elems)?,
            proj.w_slot.scale_buf.slice(0, 4)?,
            w_amax,
            w_elems,
            Fp8Format::E4m3,
        )?;
        batch.barrier()?;

        let mut hw_encoded = false;
        if hw_fp8_shape_eligible(self.supports_hw_fp8, m, n, k) {
            let desc = Fp8GemmDescriptor {
                base: GemmDescriptor {
                    layout: GemmLayout::Nt,
                    in_dtype: DType::F8E4M3,
                    out_dtype: DType::BF16,
                    m,
                    n,
                    k,
                    alpha: 1.0,
                    beta: 0.0,
                },
                b_dtype: Some(DType::F8E4M3),
                fast_accum: self.cfg.fast_accum,
            };
            hw_encoded = batch.try_encode_fp8_gemm_ex(
                self.scratch.act_fp8_a.slice(0, x_elems)?,
                self.scratch.weight_fp8.slice(0, w_elems)?,
                proj.x_slot.scale_buf.slice(4, 4)?,
                proj.w_slot.scale_buf.slice(4, 4)?,
                bias.map(B::reborrow),
                B::reborrow(out),
                None,
                desc,
            )?;
            if hw_encoded {
                self.hw_fp8_gemms.fetch_add(1, Ordering::Relaxed);
            }
        }
        if !hw_encoded {
            if let Some(ref dq) = self.scratch.dequant {
                self.ops.dequant_to_bf16(
                    batch,
                    self.scratch.act_fp8_a.slice(0, x_elems)?,
                    dq.act_dq_bf16_a.slice(0, x_elems * 2)?,
                    proj.x_slot.scale_buf.slice(4, 4)?,
                    x_elems,
                    Fp8Format::E4m3,
                )?;
                self.ops.dequant_to_bf16(
                    batch,
                    self.scratch.weight_fp8.slice(0, w_elems)?,
                    dq.weight_dq_bf16.slice(0, w_elems * 2)?,
                    proj.w_slot.scale_buf.slice(4, 4)?,
                    w_elems,
                    Fp8Format::E4m3,
                )?;
                batch.barrier()?;
                train_ops.bf16_gemm_nt(
                    batch,
                    dq.act_dq_bf16_a.slice(0, x_elems * 2)?,
                    dq.weight_dq_bf16.slice(0, w_elems * 2)?,
                    bias,
                    dummy_bias,
                    out,
                    m,
                    n,
                    k,
                    is_cuda,
                )?;
                self.emulated_fp8_gemms.fetch_add(1, Ordering::Relaxed);
            } else {
                train_ops.bf16_gemm_nt(
                    batch,
                    x,
                    w_buf.view(),
                    bias,
                    dummy_bias,
                    out,
                    m,
                    n,
                    k,
                    is_cuda,
                )?;
                self.bf16_fallback_calls.fetch_add(1, Ordering::Relaxed);
            }
        }
        batch.barrier()?;

        if update_scales {
            self.encode_update_slot(batch, &proj.x_slot)?;
            self.encode_update_slot(batch, &proj.w_slot)?;
            batch.barrier()?;
        }
        Ok(())
    }

    /// Encodes backward `dX[m, k] = dx_beta * dX + dY[m, n] @ W[n, k]` and optional
    /// FP32-accumulated `dW[n, k] += dY[m, n]^T @ X[m, k]` using mixed Delayed-Scaling FP8 (`E5M2 ×
    /// E4M3`) with zero D2H syncs.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn encode_backward_proj(
        &self,
        train_ops: &SharedTrainOps<B>,
        batch: &mut B::Batch,
        layer: usize,
        kind: Fp8ProjKind,
        weight: &LinearWeight<B>,
        dy: B::View<'_>,
        x_opt: Option<B::View<'_>>,
        dw_f32: Option<B::View<'_>>,
        dx_bf16: B::View<'_>,
        dequant_w_scratch: Option<B::View<'_>>,
        m: usize,
        n: usize,
        k: usize,
        dx_beta: f32,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let proj = &self.layers[layer][kind as usize];
        let LinearWeight::Bf16(w_buf) = weight else {
            weight.backward_dx_with_scratch(
                train_ops,
                batch,
                dy,
                dx_bf16,
                dequant_w_scratch,
                m,
                n,
                k,
                dx_beta,
            )?;
            batch.barrier()?;
            return Ok(());
        };
        if proj.is_fallen_back() {
            self.bf16_fallback_calls.fetch_add(1, Ordering::Relaxed);
            if let (Some(x_v), Some(dw_v)) = (x_opt, dw_f32) {
                train_ops.bf16_gemm_tn_f32(
                    batch,
                    B::reborrow(dy),
                    x_v,
                    dw_v,
                    n,
                    m,
                    k,
                    1.0,
                    1.0,
                    false,
                )?;
            }
            train_ops.bf16_gemm_nn(
                batch,
                dy,
                w_buf.view(),
                dx_bf16,
                m,
                n,
                k,
                1.0,
                dx_beta,
                false,
            )?;
            batch.barrier()?;
            return Ok(());
        }

        let dy_elems = m * n;
        let w_elems = n * k;
        let x_elems = m * k;
        let need_dw = x_opt.is_some() && dw_f32.is_some();

        if hw_fp8_shape_eligible(self.supports_hw_fp8, m, k, n) {
            self.ops.quant_amax_bf16(
                batch,
                B::reborrow(dy),
                self.scratch.act_fp8_a.slice(0, dy_elems)?,
                proj.dy_slot.scale_buf.slice(0, 4)?,
                proj.dy_slot.amax_cur_bits.slice(0, 4)?,
                dy_elems,
                Fp8Format::E5m2,
            )?;
            self.ops.quant_transpose_amax_bf16(
                batch,
                w_buf.view(),
                self.scratch.weight_fp8.slice(0, w_elems)?,
                proj.w_slot.scale_buf.slice(0, 4)?,
                self.scratch.scratch_amax.slice(0, 4)?,
                n,
                k,
                Fp8Format::E4m3,
            )?;
            if need_dw && let Some(ref x_v) = x_opt {
                self.ops.quant_transpose_amax_bf16(
                    batch,
                    B::reborrow(dy),
                    self.scratch.act_fp8_b.slice(0, dy_elems)?,
                    proj.dy_slot.scale_buf.slice(0, 4)?,
                    self.scratch.scratch_amax.slice(0, 4)?,
                    m,
                    n,
                    Fp8Format::E5m2,
                )?;
                self.ops.quant_transpose_amax_bf16(
                    batch,
                    B::reborrow(*x_v),
                    self.scratch.act_fp8_c.slice(0, x_elems)?,
                    proj.x_slot.scale_buf.slice(0, 4)?,
                    self.scratch.scratch_amax.slice(0, 4)?,
                    m,
                    k,
                    Fp8Format::E4m3,
                )?;
            }
            batch.barrier()?;

            let desc_dx = Fp8GemmDescriptor {
                base: GemmDescriptor {
                    layout: GemmLayout::Nt,
                    in_dtype: DType::F8E5M2,
                    out_dtype: DType::BF16,
                    m,
                    n: k,
                    k: n,
                    alpha: 1.0,
                    beta: dx_beta,
                },
                b_dtype: Some(DType::F8E4M3),
                fast_accum: self.cfg.fast_accum,
            };
            let dx_hw = batch.try_encode_fp8_gemm_ex(
                self.scratch.act_fp8_a.slice(0, dy_elems)?,
                self.scratch.weight_fp8.slice(0, w_elems)?,
                proj.dy_slot.scale_buf.slice(4, 4)?,
                proj.w_slot.scale_buf.slice(4, 4)?,
                None,
                B::reborrow(dx_bf16),
                None,
                desc_dx,
            )?;
            if dx_hw {
                self.hw_fp8_gemms.fetch_add(1, Ordering::Relaxed);
            } else {
                train_ops.bf16_gemm_nn(
                    batch,
                    B::reborrow(dy),
                    w_buf.view(),
                    dx_bf16,
                    m,
                    n,
                    k,
                    1.0,
                    dx_beta,
                    false,
                )?;
                self.bf16_fallback_calls.fetch_add(1, Ordering::Relaxed);
            }

            if let (Some(x_v), Some(dw_v)) = (x_opt, dw_f32) {
                let desc_dw = Fp8GemmDescriptor {
                    base: GemmDescriptor {
                        layout: GemmLayout::Nt,
                        in_dtype: DType::F8E5M2,
                        out_dtype: DType::F32,
                        m: n,
                        n: k,
                        k: m,
                        alpha: 1.0,
                        beta: 1.0,
                    },
                    b_dtype: Some(DType::F8E4M3),
                    fast_accum: self.cfg.fast_accum,
                };
                let dw_hw = batch.try_encode_fp8_gemm_ex(
                    self.scratch.act_fp8_b.slice(0, dy_elems)?,
                    self.scratch.act_fp8_c.slice(0, x_elems)?,
                    proj.dy_slot.scale_buf.slice(4, 4)?,
                    proj.x_slot.scale_buf.slice(4, 4)?,
                    None,
                    B::reborrow(dw_v),
                    None,
                    desc_dw,
                )?;
                if dw_hw {
                    self.hw_fp8_gemms.fetch_add(1, Ordering::Relaxed);
                } else {
                    train_ops.bf16_gemm_tn_f32(batch, dy, x_v, dw_v, n, m, k, 1.0, 1.0, false)?;
                    self.bf16_fallback_calls.fetch_add(1, Ordering::Relaxed);
                }
            }
            batch.barrier()?;
            self.encode_update_slot(batch, &proj.dy_slot)?;
            batch.barrier()?;
            return Ok(());
        }

        // Portable path (CUDA SM80 A100 / Apple Metal / CPU / small shapes).
        self.ops.quant_amax_bf16(
            batch,
            B::reborrow(dy),
            self.scratch.act_fp8_a.slice(0, dy_elems)?,
            proj.dy_slot.scale_buf.slice(0, 4)?,
            proj.dy_slot.amax_cur_bits.slice(0, 4)?,
            dy_elems,
            Fp8Format::E5m2,
        )?;
        self.ops.quant_amax_bf16(
            batch,
            w_buf.view(),
            self.scratch.weight_fp8.slice(0, w_elems)?,
            proj.w_slot.scale_buf.slice(0, 4)?,
            self.scratch.scratch_amax.slice(0, 4)?,
            w_elems,
            Fp8Format::E4m3,
        )?;
        if need_dw && let Some(ref x_v) = x_opt {
            self.ops.quant_amax_bf16(
                batch,
                B::reborrow(*x_v),
                self.scratch.act_fp8_c.slice(0, x_elems)?,
                proj.x_slot.scale_buf.slice(0, 4)?,
                self.scratch.scratch_amax.slice(0, 4)?,
                x_elems,
                Fp8Format::E4m3,
            )?;
        }
        batch.barrier()?;

        if let Some(ref dq) = self.scratch.dequant {
            self.ops.dequant_to_bf16(
                batch,
                self.scratch.act_fp8_a.slice(0, dy_elems)?,
                dq.act_dq_bf16_a.slice(0, dy_elems * 2)?,
                proj.dy_slot.scale_buf.slice(4, 4)?,
                dy_elems,
                Fp8Format::E5m2,
            )?;
            self.ops.dequant_to_bf16(
                batch,
                self.scratch.weight_fp8.slice(0, w_elems)?,
                dq.weight_dq_bf16.slice(0, w_elems * 2)?,
                proj.w_slot.scale_buf.slice(4, 4)?,
                w_elems,
                Fp8Format::E4m3,
            )?;
            if need_dw {
                self.ops.dequant_to_bf16(
                    batch,
                    self.scratch.act_fp8_c.slice(0, x_elems)?,
                    dq.act_dq_bf16_c.slice(0, x_elems * 2)?,
                    proj.x_slot.scale_buf.slice(4, 4)?,
                    x_elems,
                    Fp8Format::E4m3,
                )?;
            }
            batch.barrier()?;
            if let Some(dw_v) = dw_f32 {
                train_ops.bf16_gemm_tn_f32(
                    batch,
                    dq.act_dq_bf16_a.slice(0, dy_elems * 2)?,
                    dq.act_dq_bf16_c.slice(0, x_elems * 2)?,
                    dw_v,
                    n,
                    m,
                    k,
                    1.0,
                    1.0,
                    false,
                )?;
                self.emulated_fp8_gemms.fetch_add(1, Ordering::Relaxed);
            }
            train_ops.bf16_gemm_nn(
                batch,
                dq.act_dq_bf16_a.slice(0, dy_elems * 2)?,
                dq.weight_dq_bf16.slice(0, w_elems * 2)?,
                dx_bf16,
                m,
                n,
                k,
                1.0,
                dx_beta,
                false,
            )?;
            self.emulated_fp8_gemms.fetch_add(1, Ordering::Relaxed);
        } else {
            if let (Some(x_v), Some(dw_v)) = (x_opt, dw_f32) {
                train_ops.bf16_gemm_tn_f32(
                    batch,
                    B::reborrow(dy),
                    x_v,
                    dw_v,
                    n,
                    m,
                    k,
                    1.0,
                    1.0,
                    false,
                )?;
                self.bf16_fallback_calls.fetch_add(1, Ordering::Relaxed);
            }
            train_ops.bf16_gemm_nn(
                batch,
                dy,
                w_buf.view(),
                dx_bf16,
                m,
                n,
                k,
                1.0,
                dx_beta,
                false,
            )?;
            self.bf16_fallback_calls.fetch_add(1, Ordering::Relaxed);
        }
        batch.barrier()?;
        self.encode_update_slot(batch, &proj.dy_slot)?;
        batch.barrier()?;
        Ok(())
    }
}
