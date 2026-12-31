//! Blackwell SM120a native hardware block-scaled FP4 (W4A4) dense GEMM dispatchers on
//! [`SharedNvfpOps`].

use tensa_core::{Backend, BackendError, CommandList, DeviceView, KernelEncoder, Result};

use super::{
    Nvfp4MatParams, Nvfp4View, Nvfp4W4a4MatParams, SharedNvfpOps, nvfp4_dense_preq_scratch_bytes,
    params::{align_up_256, check_len, checked_mul2, checked_mul3, to_u32},
};
use crate::moe_relu2::Nvfp4QuantRowsParams;

impl<B: Backend> SharedNvfpOps<B> {
    /// Encodes `C[M, N] = quant_nvfp4(A_bf16[M, K]; input_scale) @ W_nvfp4[N, K]^T` on Blackwell
    /// SM120a native hardware FP4 Tensor Cores (`m16n8k64.kind::mxf4nvf4.block_scale`) when
    /// `M >= 17`, `K % 64 == 0`, and `has_sm120_w4a4()` is true; otherwise seamlessly delegates
    /// to [`Self::linear_nvfp4`] (W4A16).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes, scales, or buffer sizes.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_nvfp4_w4a4(
        &self,
        enc: &mut B::Batch,
        a_bf16: B::View<'_>,
        w: Nvfp4View<'_, B>,
        input_scale: f32,
        out: B::View<'_>,
        m: usize,
        out_f32: bool,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::linear_nvfp4_w4a4";
        if !self.has_sm120_w4a4
            || m <= 4
            || !w.in_dim.is_multiple_of(64)
            || !input_scale.is_finite()
            || input_scale <= 0.0
        {
            return self.linear_nvfp4(enc, a_bf16, w, out, m, out_f32);
        }
        if w.out_dim == 0 || w.in_dim == 0 || !w.outer_scale.is_finite() {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: format!(
                    "invalid shape or outer_scale: m={m}, n={}, k={}, outer={}",
                    w.out_dim, w.in_dim, w.outer_scale
                ),
            });
        }
        let a_need = checked_mul3(K_NAME, m, w.in_dim, 2)?;
        let pk_need = checked_mul2(K_NAME, w.out_dim, w.in_dim / 2)?;
        let sc_need = checked_mul2(K_NAME, w.out_dim, w.in_dim / 16)?;
        let out_elem = if out_f32 { 4 } else { 2 };
        let out_need = checked_mul3(K_NAME, m, w.out_dim, out_elem)?;
        check_len(K_NAME, "a_bf16", a_bf16.len_bytes(), a_need)?;
        check_len(K_NAME, "w.packed", w.packed.len_bytes(), pk_need)?;
        check_len(K_NAME, "w.scales", w.scales.len_bytes(), sc_need)?;
        check_len(K_NAME, "out", out.len_bytes(), out_need)?;

        let params = Nvfp4W4a4MatParams {
            m: to_u32(K_NAME, m)?,
            n: to_u32(K_NAME, w.out_dim)?,
            k: to_u32(K_NAME, w.in_dim)?,
            outer_scale: w.outer_scale,
            inv_input_scale: 1.0 / input_scale,
            output_scale: w.outer_scale * input_scale,
            pad0: 0,
            pad1: 0,
        };
        if m <= 16 {
            return self.linear_nvfp4(enc, a_bf16, w, out, m, out_f32);
        }
        let use_128 = m >= 128 && w.out_dim >= 128;
        if use_128
            && let Some(kernel) = if out_f32 {
                self.nvfp4_w4a4_tc_128x128_f32.as_ref()
            } else {
                self.nvfp4_w4a4_tc_128x128_bf16.as_ref()
            }
        {
            enc.set_kernel(kernel)?;
            enc.set_buffer(0, a_bf16)?;
            enc.set_buffer(1, w.packed)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            return enc
                .dispatch_threadgroups((w.out_dim.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1));
        }
        if let Some(kernel) = if out_f32 {
            self.nvfp4_w4a4_tc_64x64_f32.as_ref()
        } else {
            self.nvfp4_w4a4_tc_64x64_bf16.as_ref()
        } {
            enc.set_kernel(kernel)?;
            enc.set_buffer(0, a_bf16)?;
            enc.set_buffer(1, w.packed)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            return enc
                .dispatch_threadgroups((w.out_dim.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1));
        }
        self.linear_nvfp4(enc, a_bf16, w, out, m, out_f32)
    }

    /// Pre-quantized Blackwell SM120a native FP4 (W4A4) dense GEMM: quantizes `a_bf16[m, K]` ONCE
    /// into `preq_buf` with dynamic per-row scales (`nvfp4_quant_rows_bf16`), then launches a
    /// pure-`cp.async` FP4 Tensor Core GEMM (`16x16_k128_preq`, `64x64_preq`, or `128x128_preq`)
    /// with 32B full-sector coalesced scale prefetch.
    ///
    /// Falls back transparently to [`Self::linear_nvfp4_w4a4`] when `preq_buf` is `None`,
    /// undersized, `m <= 4`, or SM120a preq pipelines are unavailable.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes, scales, or buffer sizes.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_nvfp4_w4a4_preq(
        &self,
        enc: &mut B::Batch,
        a_bf16: B::View<'_>,
        w: Nvfp4View<'_, B>,
        input_scale: f32,
        out: B::View<'_>,
        preq_buf: Option<B::View<'_>>,
        m: usize,
        out_f32: bool,
    ) -> Result<()> {
        let _ = self.linear_nvfp4_w4a4_preq_ext(
            enc,
            a_bf16,
            w,
            input_scale,
            out,
            preq_buf,
            false,
            false,
            m,
            out_f32,
        )?;
        Ok(())
    }

    /// Extended pre-quantized Blackwell SM120a W4A4 dense GEMM supporting:
    /// - `preq_ready = true`: consumes already-quantized `(pk, sf, row_scale)` from `preq_buf`
    ///   without re-running `nvfp4_quant_rows_bf16` (e.g. produced by fused RMSNorm/GatedNorm).
    /// - `apply_relu2 = true`: fuses `max(0, y)^2` directly into the BF16 GEMM epilogue.
    ///
    /// Returns `Ok(true)` if `relu2` was fused into the epilogue, or `Ok(false)` if the caller
    /// still needs to apply `relu2` (for example on fallback paths).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes, scales, or buffer sizes.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_nvfp4_w4a4_preq_ext(
        &self,
        enc: &mut B::Batch,
        a_bf16: B::View<'_>,
        w: Nvfp4View<'_, B>,
        input_scale: f32,
        out: B::View<'_>,
        preq_buf: Option<B::View<'_>>,
        preq_ready: bool,
        apply_relu2: bool,
        m: usize,
        out_f32: bool,
    ) -> Result<bool> {
        const K_NAME: &str = "SharedNvfpOps::linear_nvfp4_w4a4_preq_ext";
        let Some(preq) = preq_buf else {
            self.linear_nvfp4_w4a4(enc, a_bf16, w, input_scale, out, m, out_f32)?;
            return Ok(false);
        };
        let preq_need = nvfp4_dense_preq_scratch_bytes(m, w.in_dim);
        if !self.has_sm120_w4a4
            || m <= 4
            || !w.in_dim.is_multiple_of(64)
            || preq.len_bytes() < preq_need
            || (!preq_ready && self.nvfp4_quant_rows_bf16.is_none())
        {
            self.linear_nvfp4_w4a4(enc, a_bf16, w, input_scale, out, m, out_f32)?;
            return Ok(false);
        }
        if w.out_dim == 0 || w.in_dim == 0 || !w.outer_scale.is_finite() {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: format!(
                    "invalid shape or outer_scale: m={m}, n={}, k={}, outer={}",
                    w.out_dim, w.in_dim, w.outer_scale
                ),
            });
        }
        let pk_need = checked_mul2(K_NAME, w.out_dim, w.in_dim / 2)?;
        let sc_need = checked_mul2(K_NAME, w.out_dim, w.in_dim / 16)?;
        let out_elem = if out_f32 { 4 } else { 2 };
        let out_need = checked_mul3(K_NAME, m, w.out_dim, out_elem)?;
        if !preq_ready {
            let a_need = checked_mul3(K_NAME, m, w.in_dim, 2)?;
            check_len(K_NAME, "a_bf16", a_bf16.len_bytes(), a_need)?;
        }
        check_len(K_NAME, "w.packed", w.packed.len_bytes(), pk_need)?;
        check_len(K_NAME, "w.scales", w.scales.len_bytes(), sc_need)?;
        check_len(K_NAME, "out", out.len_bytes(), out_need)?;

        let want_relu2 = apply_relu2 && !out_f32;
        let mut fused_relu2 = false;
        let chosen = if m <= 32 && w.in_dim.is_multiple_of(128) {
            let wide = if w.out_dim >= 4096 && !want_relu2 {
                let k = if out_f32 {
                    self.nvfp4_w4a4_tc_16x32_k128_preq_f32.as_ref()
                } else {
                    self.nvfp4_w4a4_tc_16x32_k128_preq_bf16.as_ref()
                };
                k.map(|kern| {
                    (
                        kern,
                        (w.out_dim.div_ceil(32), m.div_ceil(16), 1),
                        (128, 1, 1),
                    )
                })
            } else {
                None
            };
            wide.or_else(|| {
                let k = if want_relu2 {
                    self.nvfp4_w4a4_tc_16x16_k128_preq_relu2_bf16
                        .as_ref()
                        .inspect(|_| fused_relu2 = true)
                        .or(self.nvfp4_w4a4_tc_16x16_k128_preq_bf16.as_ref())
                } else if out_f32 {
                    self.nvfp4_w4a4_tc_16x16_k128_preq_f32.as_ref()
                } else {
                    self.nvfp4_w4a4_tc_16x16_k128_preq_bf16.as_ref()
                };
                k.map(|kern| {
                    (
                        kern,
                        (w.out_dim.div_ceil(16), m.div_ceil(16), 1),
                        (128, 1, 1),
                    )
                })
            })
        } else if m <= 8 {
            None
        } else if m >= 128 && w.out_dim >= 128 {
            let k = if want_relu2 {
                self.nvfp4_w4a4_tc_128x128_preq_relu2_bf16
                    .as_ref()
                    .inspect(|_| fused_relu2 = true)
                    .or(self.nvfp4_w4a4_tc_128x128_preq_bf16.as_ref())
            } else if out_f32 {
                self.nvfp4_w4a4_tc_128x128_preq_f32.as_ref()
            } else {
                self.nvfp4_w4a4_tc_128x128_preq_bf16.as_ref()
            };
            k.map(|kern| {
                (
                    kern,
                    (w.out_dim.div_ceil(128), m.div_ceil(128), 1),
                    (256, 1, 1),
                )
            })
        } else {
            let k = if want_relu2 {
                self.nvfp4_w4a4_tc_64x64_preq_relu2_bf16
                    .as_ref()
                    .inspect(|_| fused_relu2 = true)
                    .or(self.nvfp4_w4a4_tc_64x64_preq_bf16.as_ref())
            } else if out_f32 {
                self.nvfp4_w4a4_tc_64x64_preq_f32.as_ref()
            } else {
                self.nvfp4_w4a4_tc_64x64_preq_bf16.as_ref()
            };
            k.map(|kern| {
                (
                    kern,
                    (w.out_dim.div_ceil(64), m.div_ceil(64), 1),
                    (128, 1, 1),
                )
            })
        };

        let Some((gemm_kern, grid, block)) = chosen else {
            self.linear_nvfp4_w4a4(enc, a_bf16, w, input_scale, out, m, out_f32)?;
            return Ok(false);
        };

        let pk_bytes = align_up_256(m * (w.in_dim / 2));
        let sf_bytes = align_up_256(m * (w.in_dim / 16));
        let rs_bytes = align_up_256(m * 4);
        let a_pk = preq.subslice(0, pk_bytes)?;
        let a_sf = preq.subslice(pk_bytes, sf_bytes)?;
        let a_rs = preq.subslice(pk_bytes + sf_bytes, rs_bytes)?;

        if !preq_ready {
            let Some(q_kern) = self.nvfp4_quant_rows_bf16.as_ref() else {
                self.linear_nvfp4_w4a4(enc, a_bf16, w, input_scale, out, m, out_f32)?;
                return Ok(false);
            };
            let qp = Nvfp4QuantRowsParams {
                num_rows: to_u32(K_NAME, m)?,
                k_dim: to_u32(K_NAME, w.in_dim)?,
                pad0: 0,
                pad1: 0,
            };
            enc.set_kernel(q_kern)?;
            enc.set_buffer(0, a_bf16)?;
            enc.set_buffer(1, B::reborrow(a_pk))?;
            enc.set_buffer(2, B::reborrow(a_sf))?;
            enc.set_buffer(3, B::reborrow(a_rs))?;
            enc.set_bytes(4, &qp)?;
            enc.dispatch_threadgroups((m, 1, 1), (128, 1, 1))?;
            enc.barrier()?;
        }

        let mp = Nvfp4MatParams {
            m: to_u32(K_NAME, m)?,
            n: to_u32(K_NAME, w.out_dim)?,
            k: to_u32(K_NAME, w.in_dim)?,
            outer_scale: w.outer_scale,
        };
        enc.set_kernel(gemm_kern)?;
        enc.set_buffer(0, a_pk)?;
        enc.set_buffer(1, a_sf)?;
        enc.set_buffer(2, a_rs)?;
        enc.set_buffer(3, w.packed)?;
        enc.set_buffer(4, w.scales)?;
        enc.set_buffer(5, out)?;
        enc.set_bytes(6, &mp)?;
        enc.dispatch_threadgroups(grid, block)?;
        Ok(fused_relu2)
    }

    /// Encodes SM120a pre-quantized W4A4 linear with fused `ReLU² -> NVFP4` epilogue writing
    /// directly into `out_preq_buf` (`[pk | sf | row_scale]`) using static `next_input_scale`,
    /// eliminating `relu2_bf16`, `nvfp4_quant_rows_bf16`, and intermediate BF16 round-trips.
    ///
    /// Returns `Ok(true)` when dispatched, or `Ok(false)` when callers should fall back to BF16.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_nvfp4_w4a4_preq_relu2_to_fp4(
        &self,
        enc: &mut B::Batch,
        x_preq_buf: B::View<'_>,
        w: Nvfp4View<'_, B>,
        next_input_scale: f32,
        out_preq_buf: B::View<'_>,
        m: usize,
    ) -> Result<bool> {
        const K_NAME: &str = "SharedNvfpOps::linear_nvfp4_w4a4_preq_relu2_to_fp4";
        if m == 0 {
            return Ok(true);
        }
        if !self.has_sm120_w4a4
            || !w.in_dim.is_multiple_of(64)
            || !w.out_dim.is_multiple_of(16)
            || !w.outer_scale.is_finite()
            || !next_input_scale.is_finite()
        {
            return Ok(false);
        }
        let in_pk_len = align_up_256(m * (w.in_dim / 2));
        let in_sf_len = align_up_256(m * (w.in_dim / 16));
        let in_rs_len = align_up_256(m * 4);
        let out_pk_len = align_up_256(m * (w.out_dim / 2));
        let out_sf_len = align_up_256(m * (w.out_dim / 16));
        let out_rs_len = align_up_256(m * 4);
        if x_preq_buf.len_bytes() < in_pk_len + in_sf_len + in_rs_len
            || out_preq_buf.len_bytes() < out_pk_len + out_sf_len + out_rs_len
        {
            return Ok(false);
        }

        let chosen = if m <= 32 && w.in_dim.is_multiple_of(128) {
            self.nvfp4_w4a4_tc_16x16_k128_preq_relu2_fp4
                .as_ref()
                .map(|k| (k, (w.out_dim.div_ceil(16), m.div_ceil(16), 1), (128, 1, 1)))
        } else if m <= 8 {
            None
        } else if m >= 128 && w.out_dim >= 128 {
            self.nvfp4_w4a4_tc_128x128_preq_relu2_fp4.as_ref().map(|k| {
                (
                    k,
                    (w.out_dim.div_ceil(128), m.div_ceil(128), 1),
                    (256, 1, 1),
                )
            })
        } else {
            self.nvfp4_w4a4_tc_64x64_preq_relu2_fp4
                .as_ref()
                .map(|k| (k, (w.out_dim.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1)))
        };
        let Some((kern, grid, block)) = chosen else {
            return Ok(false);
        };

        let pk_need = checked_mul2(K_NAME, w.out_dim, w.in_dim / 2)?;
        let sc_need = checked_mul2(K_NAME, w.out_dim, w.in_dim / 16)?;
        check_len(K_NAME, "w.packed", w.packed.len_bytes(), pk_need)?;
        check_len(K_NAME, "w.scales", w.scales.len_bytes(), sc_need)?;

        let a_pk = x_preq_buf.subslice(0, in_pk_len)?;
        let a_sf = x_preq_buf.subslice(in_pk_len, in_sf_len)?;
        let a_rs = x_preq_buf.subslice(in_pk_len + in_sf_len, in_rs_len)?;
        let o_pk = out_preq_buf.subslice(0, out_pk_len)?;
        let o_sf = out_preq_buf.subslice(out_pk_len, out_sf_len)?;
        let o_rs = out_preq_buf.subslice(out_pk_len + out_sf_len, out_rs_len)?;
        let mp = Nvfp4MatParams {
            m: to_u32(K_NAME, m)?,
            n: to_u32(K_NAME, w.out_dim)?,
            k: to_u32(K_NAME, w.in_dim)?,
            outer_scale: w.outer_scale,
        };
        let eff_in_sc = if next_input_scale > 0.0 {
            next_input_scale
        } else {
            1.0
        };
        enc.set_kernel(kern)?;
        enc.set_buffer(0, a_pk)?;
        enc.set_buffer(1, a_sf)?;
        enc.set_buffer(2, a_rs)?;
        enc.set_buffer(3, w.packed)?;
        enc.set_buffer(4, w.scales)?;
        enc.set_buffer(5, o_pk)?;
        enc.set_buffer(6, o_sf)?;
        enc.set_buffer(7, o_rs)?;
        enc.set_bytes(8, &eff_in_sc)?;
        enc.set_bytes(9, &mp)?;
        enc.dispatch_threadgroups(grid, block)?;
        Ok(true)
    }
}
