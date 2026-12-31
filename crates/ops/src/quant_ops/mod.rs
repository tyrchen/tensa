//! Backend-generic dense BF16, MLX affine Q4/Q5/Q6/Q8, fused GeGLU, and fused LM-head argmax
//! compute kernels over [`tensa_core::Backend`] (`clade:DES-479`).
//!
//! Works uniformly across Apple Metal (Metal 2.4 / 3.1 / 4.0 / 4.1 NAX) and NVIDIA CUDA (SM80+
//! Tensor Cores) without backend-specific `#[cfg]` branches in downstream model crates.

mod linear;
mod marlin_repack;
mod readout;

use std::fmt;

pub use marlin_repack::{
    MarlinAffineParams, MarlinAffineView, MarlinAffineWeight, RepackedMarlinAffine,
    marlin_affine_matmul_cpu, quantize_bf16_to_affine_parts, repack_affine_marlin_2d,
    repack_affine_marlin_3d, should_repack_affine_marlin,
};
use tensa_core::{
    Backend, BackendError, DeviceKind, DeviceView, KernelLibrary, Placement, QuantView, Result,
};

/// Maximum number of threadgroups launched by fused LM-head argmax pass 1.
///
/// Callers allocating scratch partial buffers should allocate `LM_HEAD_ARGMAX_MAX_TGS * 4` bytes
/// each for `partial_vals` (`f32`) and `partial_idxs` (`u32`).
pub const LM_HEAD_ARGMAX_MAX_TGS: usize = 512;

/// Compiled backend-generic `tensa-ops` forward quantized & fused readout kernels.
pub struct SharedQuantOps<B: Backend> {
    is_cuda: bool,
    qmv_affine_packed: B::Kernel,
    qmm_affine_5b: B::Kernel,
    qmm_affine_6b: B::Kernel,
    qmv_geglu_packed: B::Kernel,
    embed_lookup_packed: B::Kernel,
    qmv_lm_head_argmax_packed: B::Kernel,
    qmv_affine_8b: B::Kernel,
    qmv_affine_4b: B::Kernel,
    qmv_affine_4b_nr2: Option<B::Kernel>,
    qmv_lm_head_logits_4b: Option<B::Kernel>,
    qmv_affine_8b_smallm: B::Kernel,
    qmv_affine_4b_smallm: B::Kernel,
    qmv_affine_4b_medm: Option<B::Kernel>,
    qmm_affine_4b_m16_tc: Option<B::Kernel>,
    qmm_affine_8b: B::Kernel,
    qmm_affine_4b: B::Kernel,
    qmm_nax_8b: Option<B::Kernel>,
    qmm_nax_4b: Option<B::Kernel>,
    qmm_nax_4b_bn64: Option<B::Kernel>,
    embed_lookup_q8: B::Kernel,
    embed_lookup_q4: B::Kernel,
    qmv_geglu_8b: B::Kernel,
    qmv_geglu_4b: B::Kernel,
    qmv_geglu_mul_8b: B::Kernel,
    qmv_geglu_mul_4b: B::Kernel,
    qmv_lm_head_argmax_bf16: B::Kernel,
    qmv_lm_head_argmax_8b: B::Kernel,
    qmv_lm_head_argmax_4b: B::Kernel,
    qmv_lm_head_argmax_bf16_masked: Option<B::Kernel>,
    qmv_lm_head_argmax_8b_masked: Option<B::Kernel>,
    qmv_lm_head_argmax_4b_masked: Option<B::Kernel>,
    argmax_reduce_partials_f32: B::Kernel,
    // Shared zero-cold-start dense BF16 GEMV / Tensor Core GEMM pipelines
    // (`dense_bf16.{cu,metal}`).
    bf16_gemv: B::Kernel,
    bf16_gemv_nr2: Option<B::Kernel>,
    bf16_gemv_smallm: B::Kernel,
    bf16_gemv_medm: Option<B::Kernel>,
    bf16_gemm_m16_tc: Option<B::Kernel>,
    bf16_gemm_m16n16_tc: Option<B::Kernel>,
    bf16_gemm_m16n8_tc: Option<B::Kernel>,
    bf16_gemm: B::Kernel,
    bf16_gemm_nax: Option<B::Kernel>,
    // Unified Marlin affine Q4/Q8 kernels (`dense_bf16.{cu,metal}`).
    marlin_q4_gemv_b1: Option<B::Kernel>,
    marlin_q8_gemv_b1: Option<B::Kernel>,
    marlin_q4_m16_tc: Option<B::Kernel>,
    marlin_q8_m16_tc: Option<B::Kernel>,
    marlin_q4_32x64_tc: Option<B::Kernel>,
    marlin_q8_32x64_tc: Option<B::Kernel>,
    marlin_q4_64x64_tc: Option<B::Kernel>,
    marlin_q8_64x64_tc: Option<B::Kernel>,
    marlin_q4_64x128_tc: Option<B::Kernel>,
    marlin_q8_64x128_tc: Option<B::Kernel>,
    marlin_q4_metal: Option<B::Kernel>,
    marlin_q8_metal: Option<B::Kernel>,
    dummy_buf: B::Buffer,
}

impl<B: Backend> fmt::Debug for SharedQuantOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedQuantOps")
            .field("is_cuda", &self.is_cuda)
            .field("has_qmm_nax_8b", &self.qmm_nax_8b.is_some())
            .field("has_qmm_nax_4b", &self.qmm_nax_4b.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedQuantOps<B> {
    /// Loads and caches all shared quantized/fused kernels from the already-loaded `tensa-ops`
    /// library bound to `dev`.
    ///
    /// # Errors
    ///
    /// Propagates kernel lookup or dummy buffer allocation errors.
    pub fn from_library(dev: &B, lib: &B::Library) -> Result<Self> {
        let caps = dev.caps();
        let is_cuda = caps.kind == DeviceKind::Cuda;
        let has_matrix_units = caps.has_matrix_units;
        Ok(Self {
            is_cuda,
            qmv_affine_packed: lib.kernel("qmv_affine_packed")?,
            qmm_affine_5b: lib.kernel("qmm_affine_5b")?,
            qmm_affine_6b: lib.kernel("qmm_affine_6b")?,
            qmv_geglu_packed: lib.kernel("qmv_geglu_packed")?,
            embed_lookup_packed: lib.kernel("embed_lookup_packed")?,
            qmv_lm_head_argmax_packed: lib.kernel("qmv_lm_head_argmax_packed")?,
            qmv_affine_8b: lib.kernel("qmv_affine_8b")?,
            qmv_affine_4b: lib.kernel("qmv_affine_4b")?,
            qmv_affine_4b_nr2: lib.kernel("qmv_affine_4b_nr2").ok(),
            qmv_lm_head_logits_4b: lib.kernel("qmv_lm_head_logits_4b").ok(),
            qmv_affine_8b_smallm: lib.kernel("qmv_affine_8b_smallm")?,
            qmv_affine_4b_smallm: lib.kernel("qmv_affine_4b_smallm")?,
            qmv_affine_4b_medm: lib.kernel("qmv_affine_4b_medm").ok(),
            qmm_affine_4b_m16_tc: (is_cuda && has_matrix_units)
                .then(|| lib.kernel("qmm_affine_4b_m16_tc").ok())
                .flatten(),
            qmm_affine_8b: lib.kernel("qmm_affine_8b")?,
            qmm_affine_4b: lib.kernel("qmm_affine_4b")?,
            qmm_nax_8b: has_matrix_units
                .then(|| lib.kernel("qmm_nax_8b").ok())
                .flatten(),
            qmm_nax_4b: has_matrix_units
                .then(|| lib.kernel("qmm_nax_4b").ok())
                .flatten(),
            qmm_nax_4b_bn64: has_matrix_units
                .then(|| lib.kernel("qmm_nax_4b_bn64").ok())
                .flatten(),
            embed_lookup_q8: lib.kernel("embed_lookup_q8")?,
            embed_lookup_q4: lib.kernel("embed_lookup_q4")?,
            qmv_geglu_8b: lib.kernel("qmv_geglu_8b")?,
            qmv_geglu_4b: lib.kernel("qmv_geglu_4b")?,
            qmv_geglu_mul_8b: lib.kernel("qmv_geglu_mul_8b")?,
            qmv_geglu_mul_4b: lib.kernel("qmv_geglu_mul_4b")?,
            qmv_lm_head_argmax_bf16: lib.kernel("qmv_lm_head_argmax_bf16")?,
            qmv_lm_head_argmax_8b: lib.kernel("qmv_lm_head_argmax_8b")?,
            qmv_lm_head_argmax_4b: lib.kernel("qmv_lm_head_argmax_4b")?,
            qmv_lm_head_argmax_bf16_masked: lib.kernel("qmv_lm_head_argmax_bf16_masked").ok(),
            qmv_lm_head_argmax_8b_masked: lib.kernel("qmv_lm_head_argmax_8b_masked").ok(),
            qmv_lm_head_argmax_4b_masked: lib.kernel("qmv_lm_head_argmax_4b_masked").ok(),
            argmax_reduce_partials_f32: lib.kernel("argmax_reduce_partials_f32")?,
            bf16_gemv: lib.kernel("bf16_gemv")?,
            bf16_gemv_nr2: is_cuda.then(|| lib.kernel("bf16_gemv_nr2").ok()).flatten(),
            bf16_gemv_smallm: lib.kernel("bf16_gemv_smallm")?,
            bf16_gemv_medm: is_cuda.then(|| lib.kernel("bf16_gemv_medm").ok()).flatten(),
            bf16_gemm_m16_tc: (is_cuda && has_matrix_units)
                .then(|| lib.kernel("bf16_gemm_m16_tc").ok())
                .flatten(),
            bf16_gemm_m16n16_tc: (is_cuda && has_matrix_units)
                .then(|| lib.kernel("bf16_gemm_m16n16_tc").ok())
                .flatten(),
            bf16_gemm_m16n8_tc: (is_cuda && has_matrix_units)
                .then(|| lib.kernel("bf16_gemm_m16n8_tc").ok())
                .flatten(),
            bf16_gemm: lib.kernel("bf16_gemm")?,
            bf16_gemm_nax: has_matrix_units
                .then(|| lib.kernel("bf16_gemm_nax").ok())
                .flatten(),
            marlin_q4_gemv_b1: is_cuda
                .then(|| lib.kernel("marlin_affine_q4_gemv_b1").ok())
                .flatten(),
            marlin_q8_gemv_b1: is_cuda
                .then(|| lib.kernel("marlin_affine_q8_gemv_b1").ok())
                .flatten(),
            marlin_q4_m16_tc: is_cuda
                .then(|| lib.kernel("marlin_affine_q4_m16_tc").ok())
                .flatten(),
            marlin_q8_m16_tc: is_cuda
                .then(|| lib.kernel("marlin_affine_q8_m16_tc").ok())
                .flatten(),
            marlin_q4_32x64_tc: is_cuda
                .then(|| lib.kernel("marlin_affine_q4_32x64_tc").ok())
                .flatten(),
            marlin_q8_32x64_tc: is_cuda
                .then(|| lib.kernel("marlin_affine_q8_32x64_tc").ok())
                .flatten(),
            marlin_q4_64x64_tc: is_cuda
                .then(|| lib.kernel("marlin_affine_q4_64x64_tc").ok())
                .flatten(),
            marlin_q8_64x64_tc: is_cuda
                .then(|| lib.kernel("marlin_affine_q8_64x64_tc").ok())
                .flatten(),
            marlin_q4_64x128_tc: is_cuda
                .then(|| lib.kernel("marlin_affine_q4_64x128_tc").ok())
                .flatten(),
            marlin_q8_64x128_tc: is_cuda
                .then(|| lib.kernel("marlin_affine_q8_64x128_tc").ok())
                .flatten(),
            marlin_q4_metal: (!is_cuda)
                .then(|| lib.kernel("marlin_affine_q4_gemm_bf16").ok())
                .flatten(),
            marlin_q8_metal: (!is_cuda)
                .then(|| lib.kernel("marlin_affine_q8_gemm_bf16").ok())
                .flatten(),
            dummy_buf: dev.alloc_buffer(64, Placement::Device)?,
        })
    }

    /// Validates an affine Q4/Q5/Q6/Q8 weight view against input/output dimensions and buffer
    /// sizes.
    fn validate_quant_weight(kernel: &'static str, w: QuantView<'_, B>) -> Result<()> {
        if !matches!(w.bits, 4..=6 | 8) {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: format!(
                    "unsupported affine bit width {} (expected 4, 5, 6 or 8)",
                    w.bits
                ),
            });
        }
        if !matches!(w.group_size, 32 | 64 | 128)
            || w.out_dim == 0
            || w.in_dim == 0
            || !w.in_dim.is_multiple_of(w.group_size)
        {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: format!(
                    "invalid quant geometry: out_dim={}, in_dim={}, group_size={}",
                    w.out_dim, w.in_dim, w.group_size
                ),
            });
        }
        let groups = (w.in_dim / w.group_size) as usize;
        let w_need = (w.out_dim as usize)
            .checked_mul(w.in_dim as usize)
            .and_then(|v| v.checked_mul(w.bits as usize))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "weight byte size overflow".to_owned(),
            })?
            / 8;
        let sb_need = (w.out_dim as usize)
            .checked_mul(groups)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "scales/biases byte size overflow".to_owned(),
            })?;
        if w.w_q.len_bytes() < w_need
            || w.scales.len_bytes() < sb_need
            || w.biases.len_bytes() < sb_need
        {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: "quantized weight buffer smaller than declared dimensions".to_owned(),
            });
        }
        Ok(())
    }
}
