//! Dense NVFP4 (Marlin and row-major W4A16) and OCP MXFP8 linear projection dispatchers on
//! [`SharedNvfpOps`].

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, Result};

use super::{
    Mxfp8MatParams, Mxfp8View, NVFP_NAX_MIN_M, Nvfp4MatParams, Nvfp4View, SharedNvfpOps,
    params::{check_len, checked_mul2, checked_mul3, to_u32},
};

impl<B: Backend> SharedNvfpOps<B> {
    /// Encodes `C[M, N] = A_bf16[M, K] @ dequant(W_marlin)^T` for weights repacked via
    /// [`super::repack_nvfp4_marlin_2d`] (`out_dim % 16 == 0`, `in_dim % 64 == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported device, invalid shapes, or buffer
    /// sizes.
    pub fn linear_nvfp4_marlin(
        &self,
        enc: &mut B::Batch,
        a_bf16: B::View<'_>,
        w: Nvfp4View<'_, B>,
        out: B::View<'_>,
        m: usize,
        out_f32: bool,
    ) -> Result<()> {
        let _ = self.linear_nvfp4_marlin_ext(enc, a_bf16, w, out, m, out_f32, false)?;
        Ok(())
    }

    /// Encodes Marlin tile-repacked NVFP4 linear with optional fused `ReLU²` epilogue (returns
    /// `Ok(true)` when `apply_relu2` was fused in-kernel, `Ok(false)` when caller must apply
    /// `relu2_bf16` separately).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported device, invalid shapes, or buffer
    /// sizes.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_nvfp4_marlin_ext(
        &self,
        enc: &mut B::Batch,
        a_bf16: B::View<'_>,
        w: Nvfp4View<'_, B>,
        out: B::View<'_>,
        m: usize,
        out_f32: bool,
        apply_relu2: bool,
    ) -> Result<bool> {
        const K_NAME: &str = "SharedNvfpOps::linear_nvfp4_marlin";
        if m == 0
            || w.out_dim == 0
            || w.in_dim == 0
            || !w.out_dim.is_multiple_of(16)
            || !w.in_dim.is_multiple_of(64)
            || !w.outer_scale.is_finite()
        {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: format!(
                    "invalid Marlin NVFP4 shape m={m}, n={}, k={}",
                    w.out_dim, w.in_dim
                ),
            });
        }
        let a_need = checked_mul3(K_NAME, m, w.in_dim, 2)?;
        let pk_need = checked_mul2(K_NAME, w.out_dim, w.in_dim / 2)?;
        let sc_need = checked_mul2(K_NAME, w.out_dim, w.in_dim / 16)?;
        let out_need = checked_mul3(K_NAME, m, w.out_dim, if out_f32 { 4 } else { 2 })?;
        check_len(K_NAME, "a_bf16", a_bf16.len_bytes(), a_need)?;
        check_len(K_NAME, "w.packed", w.packed.len_bytes(), pk_need)?;
        check_len(K_NAME, "w.scales", w.scales.len_bytes(), sc_need)?;
        check_len(K_NAME, "out", out.len_bytes(), out_need)?;

        let params = Nvfp4MatParams {
            m: to_u32(K_NAME, m)?,
            n: to_u32(K_NAME, w.out_dim)?,
            k: to_u32(K_NAME, w.in_dim)?,
            outer_scale: w.outer_scale,
        };
        let want_relu2 = apply_relu2 && !out_f32;
        fn pick<'a, K>(
            want_relu2: bool,
            out_f32: bool,
            f32_k: Option<&'a K>,
            bf16_k: Option<&'a K>,
            relu2_k: Option<&'a K>,
        ) -> Option<(&'a K, bool)> {
            if want_relu2 && let Some(k) = relu2_k {
                return Some((k, true));
            }
            if out_f32 {
                f32_k.map(|k| (k, false))
            } else {
                bf16_k.map(|k| (k, false))
            }
        }

        let use_64x128 = m >= 65 && m.div_ceil(64) * w.out_dim.div_ceil(128) >= 24;
        let selected = if m == 1 {
            pick(
                want_relu2,
                out_f32,
                self.nvfp4_marlin_qmv_b1_f32.as_ref(),
                self.nvfp4_marlin_qmv_b1_bf16.as_ref(),
                self.nvfp4_marlin_qmv_b1_relu2_bf16.as_ref(),
            )
            .map(|(k, fused)| (k, fused, (w.out_dim / 16, 1, 1), (256, 1, 1)))
        } else if use_64x128 {
            pick(
                want_relu2,
                out_f32,
                self.nvfp4_marlin_64x128_tc_f32.as_ref(),
                self.nvfp4_marlin_64x128_tc_bf16.as_ref(),
                self.nvfp4_marlin_64x128_tc_relu2_bf16.as_ref(),
            )
            .map(|(k, fused)| {
                (
                    k,
                    fused,
                    (w.out_dim.div_ceil(128), m.div_ceil(64), 1),
                    (128, 1, 1),
                )
            })
        } else if m <= 8 && w.out_dim >= 4_096 {
            pick(
                want_relu2,
                out_f32,
                self.nvfp4_marlin_m8n32_tc_f32.as_ref(),
                self.nvfp4_marlin_m8n32_tc_bf16.as_ref(),
                self.nvfp4_marlin_m8n32_tc_relu2_bf16.as_ref(),
            )
            .map(|(k, fused)| (k, fused, (w.out_dim.div_ceil(32), 1, 1), (128, 1, 1)))
        } else if m <= 8 {
            pick(
                want_relu2,
                out_f32,
                self.nvfp4_marlin_m8_tc_f32.as_ref(),
                self.nvfp4_marlin_m8_tc_bf16.as_ref(),
                self.nvfp4_marlin_m8_tc_relu2_bf16.as_ref(),
            )
            .map(|(k, fused)| (k, fused, (w.out_dim / 16, 1, 1), (128, 1, 1)))
        } else if w.out_dim >= 4_096 {
            pick(
                want_relu2,
                out_f32,
                self.nvfp4_marlin_m16n32_tc_f32.as_ref(),
                self.nvfp4_marlin_m16n32_tc_bf16.as_ref(),
                self.nvfp4_marlin_m16n32_tc_relu2_bf16.as_ref(),
            )
            .map(|(k, fused)| {
                (
                    k,
                    fused,
                    (w.out_dim.div_ceil(32), m.div_ceil(16), 1),
                    (128, 1, 1),
                )
            })
        } else {
            None
        };

        let (kern, fused, grid, block) = match selected {
            Some(s) => s,
            None => {
                let (k, fused) = pick(
                    want_relu2,
                    out_f32,
                    self.nvfp4_marlin_m16_tc_f32.as_ref(),
                    self.nvfp4_marlin_m16_tc_bf16.as_ref(),
                    self.nvfp4_marlin_m16_tc_relu2_bf16.as_ref(),
                )
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K_NAME,
                    reason: "Marlin NVFP4 CUDA kernels unavailable on this device".to_owned(),
                })?;
                (k, fused, (w.out_dim / 16, m.div_ceil(16), 1), (128, 1, 1))
            }
        };
        enc.set_kernel(kern)?;
        enc.set_buffer(0, a_bf16)?;
        enc.set_buffer(1, w.packed)?;
        enc.set_buffer(2, w.scales)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups(grid, block)?;
        Ok(fused)
    }

    /// Encodes `C[M, N] = A_bf16[M, K] @ dequant(W_nvfp4[N, K])^T` into `out` (`f32` or `bf16`).
    ///
    /// Automatically dispatches SIMT QMV for `M < 8` and Metal 4.0+ TG-dequant NAX for `M >= 8`
    /// when `K` is a multiple of `32` (`clade:RES-290`).
    ///
    /// Note: the Metal 4.0+ NAX fast path converts BF16 activations into FP16 inside threadgroup
    /// SRAM (`|a| <= 65504.0`). Callers with out-of-FP16-range activations should clamp or scale
    /// inputs before dispatch.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on mismatched dimensions, alignment, or buffer sizes.
    pub fn linear_nvfp4(
        &self,
        enc: &mut B::Batch,
        a_bf16: B::View<'_>,
        w: Nvfp4View<'_, B>,
        out: B::View<'_>,
        m: usize,
        out_f32: bool,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::linear_nvfp4";
        if m == 0 || w.out_dim == 0 || w.in_dim == 0 || !w.in_dim.is_multiple_of(16) {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: format!("invalid shape m={m}, n={}, k={}", w.out_dim, w.in_dim),
            });
        }
        if !w.outer_scale.is_finite() {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: format!("non-finite outer_scale {}", w.outer_scale),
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

        let params = Nvfp4MatParams {
            m: to_u32(K_NAME, m)?,
            n: to_u32(K_NAME, w.out_dim)?,
            k: to_u32(K_NAME, w.in_dim)?,
            outer_scale: w.outer_scale,
        };
        // On SM80+ CUDA GPUs, `M = 4..=127` launches lean 16x32x64 3-stage `cp.async` W4A16 TC.
        if self.is_cuda
            && (4..=127).contains(&m)
            && w.in_dim.is_multiple_of(64)
            && w.out_dim >= 1024
            && let Some(kernel) = if out_f32 {
                self.nvfp4_w4a16_m16_tc_f32.as_ref()
            } else {
                self.nvfp4_w4a16_m16_tc_bf16.as_ref()
            }
        {
            enc.set_kernel(kernel)?;
            enc.set_buffer(0, a_bf16)?;
            enc.set_buffer(1, w.packed)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            return enc
                .dispatch_threadgroups((w.out_dim.div_ceil(32), m.div_ceil(16), 1), (128, 1, 1));
        }
        // On high-SM CUDA GPUs (e.g. 188-SM Blackwell), `64x64` TC tiles under-fill SMs at
        // `M = 2..=16` (only `N/64` blocks = 42 blocks for `N=2688`), while register-tiled SIMT
        // (`ceil(N/4)` blocks = 672 blocks, 1x weight load across `M` rows) saturates 100% of SMs
        // and stays memory-bandwidth bound up to `M = 16`.
        let smallm_nr2 = if self.is_cuda && (2..=4).contains(&m) && w.out_dim >= 512 {
            if out_f32 {
                self.nvfp4_simt_smallm_nr2_f32.as_ref()
            } else {
                self.nvfp4_simt_smallm_nr2_bf16.as_ref()
            }
        } else {
            None
        };
        let smallm = if smallm_nr2.is_some() {
            None
        } else if self.is_cuda && (2..=8).contains(&m) {
            if out_f32 {
                self.nvfp4_simt_smallm_f32.as_ref()
            } else {
                self.nvfp4_simt_smallm_bf16.as_ref()
            }
        } else if self.is_cuda && (9..=16).contains(&m) {
            if out_f32 {
                self.nvfp4_simt_medm_f32.as_ref()
            } else {
                self.nvfp4_simt_medm_bf16.as_ref()
            }
        } else if !self.is_cuda && (2..=7).contains(&m) {
            if out_f32 {
                self.nvfp4_simt_smallm_f32.as_ref()
            } else {
                self.nvfp4_simt_smallm_bf16.as_ref()
            }
        } else {
            None
        };
        let nax_128 = if self.is_cuda && m >= 256 && w.out_dim >= 128 && w.in_dim.is_multiple_of(32)
        {
            if out_f32 {
                self.nvfp4_nax_128x128_f32.as_ref()
            } else {
                self.nvfp4_nax_128x128_bf16.as_ref()
            }
        } else {
            None
        };
        let nax = if nax_128.is_none()
            && smallm_nr2.is_none()
            && smallm.is_none()
            && m >= NVFP_NAX_MIN_M
            && w.in_dim.is_multiple_of(32)
        {
            if out_f32 {
                self.nvfp4_nax_64x64_f32.as_ref()
            } else {
                self.nvfp4_nax_64x64_bf16.as_ref()
            }
        } else {
            None
        };
        let qmv_nr2 = if self.is_cuda && m == 1 && w.out_dim >= 1536 {
            if out_f32 {
                self.nvfp4_simt_qmv_nr2_f32.as_ref()
            } else {
                self.nvfp4_simt_qmv_nr2_bf16.as_ref()
            }
        } else {
            None
        };
        if let Some(kernel) = nax_128 {
            enc.set_kernel(kernel)?;
            enc.set_buffer(0, a_bf16)?;
            enc.set_buffer(1, w.packed)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            enc.dispatch_threadgroups((w.out_dim.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1))
        } else if let Some(kernel) = nax {
            enc.set_kernel(kernel)?;
            enc.set_buffer(0, a_bf16)?;
            enc.set_buffer(1, w.packed)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            enc.dispatch_threadgroups((w.out_dim.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))
        } else if let Some(kernel) = smallm_nr2 {
            enc.set_kernel(kernel)?;
            enc.set_buffer(0, a_bf16)?;
            enc.set_buffer(1, w.packed)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            enc.dispatch_threadgroups((w.out_dim.div_ceil(8), 1, 1), (128, 1, 1))
        } else if let Some(kernel) = smallm {
            enc.set_kernel(kernel)?;
            enc.set_buffer(0, a_bf16)?;
            enc.set_buffer(1, w.packed)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            enc.dispatch_threadgroups((w.out_dim.div_ceil(4), 1, 1), (128, 1, 1))
        } else if let Some(kernel) = qmv_nr2 {
            enc.set_kernel(kernel)?;
            enc.set_buffer(0, a_bf16)?;
            enc.set_buffer(1, w.packed)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            enc.dispatch_threadgroups((w.out_dim.div_ceil(8), 1, 1), (128, 1, 1))
        } else {
            let kernel = if out_f32 {
                &self.nvfp4_simt_qmv_f32
            } else {
                &self.nvfp4_simt_qmv_bf16
            };
            enc.set_kernel(kernel)?;
            enc.set_buffer(0, a_bf16)?;
            enc.set_buffer(1, w.packed)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            enc.dispatch_threadgroups((w.out_dim.div_ceil(4), m, 1), (128, 1, 1))
        }
    }

    /// Encodes `C[M, N] = A_bf16[M, K] @ dequant(W_mxfp8[N, K])^T` into `out` (`f32` or `bf16`).
    ///
    /// Automatically dispatches SIMT QMV for `M < 8` and Metal 4.1 hardware multi-plane NAX for
    /// `M >= 8` when `K` is a multiple of `64` (`clade:RES-290`).
    ///
    /// Note: the Metal 4.1 NAX fast path converts BF16 activations into FP16 inside threadgroup
    /// SRAM (`|a| <= 65504.0`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on mismatched dimensions, alignment, or buffer sizes.
    pub fn linear_mxfp8(
        &self,
        enc: &mut B::Batch,
        a_bf16: B::View<'_>,
        w: Mxfp8View<'_, B>,
        out: B::View<'_>,
        m: usize,
        out_f32: bool,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::linear_mxfp8";
        if m == 0 || w.out_dim == 0 || w.in_dim == 0 || !w.in_dim.is_multiple_of(32) {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: format!("invalid shape m={m}, n={}, k={}", w.out_dim, w.in_dim),
            });
        }
        let a_need = checked_mul3(K_NAME, m, w.in_dim, 2)?;
        let w_need = checked_mul2(K_NAME, w.out_dim, w.in_dim)?;
        let sc_need = checked_mul2(K_NAME, w.out_dim, w.in_dim / 32)?;
        let out_elem = if out_f32 { 4 } else { 2 };
        let out_need = checked_mul3(K_NAME, m, w.out_dim, out_elem)?;
        check_len(K_NAME, "a_bf16", a_bf16.len_bytes(), a_need)?;
        check_len(K_NAME, "w.weights", w.weights.len_bytes(), w_need)?;
        check_len(K_NAME, "w.scales", w.scales.len_bytes(), sc_need)?;
        check_len(K_NAME, "out", out.len_bytes(), out_need)?;

        let params = Mxfp8MatParams {
            m: to_u32(K_NAME, m)?,
            n: to_u32(K_NAME, w.out_dim)?,
            k: to_u32(K_NAME, w.in_dim)?,
            pad: 0,
        };
        let smallm = if self.is_cuda && (2..=8).contains(&m) {
            if out_f32 {
                self.mxfp8_simt_smallm_f32.as_ref()
            } else {
                self.mxfp8_simt_smallm_bf16.as_ref()
            }
        } else if self.is_cuda && (9..=16).contains(&m) {
            if out_f32 {
                self.mxfp8_simt_medm_f32.as_ref()
            } else {
                self.mxfp8_simt_medm_bf16.as_ref()
            }
        } else {
            None
        };
        let nax_128 = if self.is_cuda && m >= 64 && w.out_dim >= 64 && w.in_dim.is_multiple_of(64) {
            if out_f32 {
                self.mxfp8_nax_128x128_f32.as_ref()
            } else {
                self.mxfp8_nax_128x128_bf16.as_ref()
            }
        } else {
            None
        };
        let nax = if nax_128.is_none()
            && smallm.is_none()
            && m >= NVFP_NAX_MIN_M
            && w.in_dim.is_multiple_of(64)
        {
            if out_f32 {
                self.mxfp8_nax_64x64_f32.as_ref()
            } else {
                self.mxfp8_nax_64x64_bf16.as_ref()
            }
        } else {
            None
        };
        if let Some(kernel) = nax_128 {
            enc.set_kernel(kernel)?;
            enc.set_buffer(0, a_bf16)?;
            enc.set_buffer(1, w.weights)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            enc.dispatch_threadgroups((w.out_dim.div_ceil(128), m.div_ceil(128), 1), (256, 1, 1))
        } else if let Some(kernel) = nax {
            enc.set_kernel(kernel)?;
            enc.set_buffer(0, a_bf16)?;
            enc.set_buffer(1, w.weights)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            enc.dispatch_threadgroups((w.out_dim.div_ceil(64), m.div_ceil(64), 1), (128, 1, 1))
        } else if let Some(kernel) = smallm {
            enc.set_kernel(kernel)?;
            enc.set_buffer(0, a_bf16)?;
            enc.set_buffer(1, w.weights)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            enc.dispatch_threadgroups((w.out_dim.div_ceil(4), 1, 1), (128, 1, 1))
        } else {
            let kernel = if out_f32 {
                &self.mxfp8_simt_qmv_f32
            } else {
                &self.mxfp8_simt_qmv_bf16
            };
            enc.set_kernel(kernel)?;
            enc.set_buffer(0, a_bf16)?;
            enc.set_buffer(1, w.weights)?;
            enc.set_buffer(2, w.scales)?;
            enc.set_buffer(3, out)?;
            enc.set_bytes(4, &params)?;
            enc.dispatch_threadgroups((w.out_dim.div_ceil(4), m, 1), (128, 1, 1))
        }
    }
}
