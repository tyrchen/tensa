//! Backend-generic NVIDIA NVFP4 `[1, 16]` (`E2M1` + `F8_E4M3` + `amax/outer_scale_denominator`),
//! OCP MXFP8 `[1, 32]` (`F8_E4M3` + `UE8M0`), fused sparse MoE (`SiTU-GLU`), `Softcap`, and
//! per-head `QK L2-Clip + Log-Scale` compute kernels over [`tensa_core::Backend`]
//! (`clade:DES-525`, `clade:RES-290`).
//!
//! Dispatches automatically across Apple Metal (Metal 2.4 / 3.1 / 4.0 / 4.1 NAX) and NVIDIA CUDA
//! (SM80+) without backend-specific `#[cfg]` branches in model crates.

mod linear;
mod moe_elem;
mod params;
mod w4a4;

use std::fmt;

pub use params::{
    Mxfp8MatParams, Mxfp8View, NVFP_NAX_MIN_M, Nvfp4MatParams, Nvfp4View, Nvfp4W4a4MatParams,
    NvfpMoeParams, QkL2ClipLogScaleParams, SituGluParams, SoftcapParams,
    nvfp4_dense_preq_scratch_bytes, repack_nvfp4_marlin_2d,
};
pub(crate) use params::{checked_mul2, checked_mul3, validate_moe_params};
use tensa_core::{Backend, DeviceKind, KernelLibrary, Placement, Result};

/// Pre-compiled backend-generic NVFP4, MXFP8, SiTU-GLU, Softcap, and QK L2-Clip kernels loaded
/// from `tensa-ops` (`clade:DES-525`).
pub struct SharedNvfpOps<B: Backend> {
    is_cuda: bool,
    has_sm120_w4a4: bool,
    nvfp4_simt_qmv_f32: B::Kernel,
    nvfp4_simt_qmv_bf16: B::Kernel,
    nvfp4_simt_qmv_nr2_f32: Option<B::Kernel>,
    nvfp4_simt_qmv_nr2_bf16: Option<B::Kernel>,
    nvfp4_simt_smallm_nr2_f32: Option<B::Kernel>,
    nvfp4_simt_smallm_nr2_bf16: Option<B::Kernel>,
    nvfp4_simt_smallm_f32: Option<B::Kernel>,
    nvfp4_simt_smallm_bf16: Option<B::Kernel>,
    nvfp4_simt_medm_f32: Option<B::Kernel>,
    nvfp4_simt_medm_bf16: Option<B::Kernel>,
    nvfp4_nax_64x64_f32: Option<B::Kernel>,
    nvfp4_nax_64x64_bf16: Option<B::Kernel>,
    nvfp4_nax_128x128_f32: Option<B::Kernel>,
    nvfp4_nax_128x128_bf16: Option<B::Kernel>,
    nvfp4_w4a16_m16_tc_f32: Option<B::Kernel>,
    nvfp4_w4a16_m16_tc_bf16: Option<B::Kernel>,
    nvfp4_marlin_qmv_b1_f32: Option<B::Kernel>,
    nvfp4_marlin_qmv_b1_bf16: Option<B::Kernel>,
    nvfp4_marlin_m8_tc_f32: Option<B::Kernel>,
    nvfp4_marlin_m8_tc_bf16: Option<B::Kernel>,
    nvfp4_marlin_m8n32_tc_f32: Option<B::Kernel>,
    nvfp4_marlin_m8n32_tc_bf16: Option<B::Kernel>,
    nvfp4_marlin_m16_tc_f32: Option<B::Kernel>,
    nvfp4_marlin_m16_tc_bf16: Option<B::Kernel>,
    nvfp4_marlin_m16n32_tc_f32: Option<B::Kernel>,
    nvfp4_marlin_m16n32_tc_bf16: Option<B::Kernel>,
    nvfp4_marlin_64x128_tc_f32: Option<B::Kernel>,
    nvfp4_marlin_64x128_tc_bf16: Option<B::Kernel>,
    nvfp4_marlin_qmv_b1_relu2_bf16: Option<B::Kernel>,
    nvfp4_marlin_m8_tc_relu2_bf16: Option<B::Kernel>,
    nvfp4_marlin_m8n32_tc_relu2_bf16: Option<B::Kernel>,
    nvfp4_marlin_m16_tc_relu2_bf16: Option<B::Kernel>,
    nvfp4_marlin_m16n32_tc_relu2_bf16: Option<B::Kernel>,
    nvfp4_marlin_64x128_tc_relu2_bf16: Option<B::Kernel>,
    nvfp4_w4a4_tc_64x64_f32: Option<B::Kernel>,
    nvfp4_w4a4_tc_64x64_bf16: Option<B::Kernel>,
    nvfp4_w4a4_tc_128x128_f32: Option<B::Kernel>,
    nvfp4_w4a4_tc_128x128_bf16: Option<B::Kernel>,
    nvfp4_quant_rows_bf16: Option<B::Kernel>,
    nvfp4_w4a4_tc_16x16_k128_preq_f32: Option<B::Kernel>,
    nvfp4_w4a4_tc_16x16_k128_preq_bf16: Option<B::Kernel>,
    nvfp4_w4a4_tc_16x32_k128_preq_f32: Option<B::Kernel>,
    nvfp4_w4a4_tc_16x32_k128_preq_bf16: Option<B::Kernel>,
    nvfp4_w4a4_tc_64x64_preq_f32: Option<B::Kernel>,
    nvfp4_w4a4_tc_64x64_preq_bf16: Option<B::Kernel>,
    nvfp4_w4a4_tc_128x128_preq_f32: Option<B::Kernel>,
    nvfp4_w4a4_tc_128x128_preq_bf16: Option<B::Kernel>,
    nvfp4_w4a4_tc_16x16_k128_preq_relu2_bf16: Option<B::Kernel>,
    nvfp4_w4a4_tc_64x64_preq_relu2_bf16: Option<B::Kernel>,
    nvfp4_w4a4_tc_128x128_preq_relu2_bf16: Option<B::Kernel>,
    nvfp4_w4a4_tc_16x16_k128_preq_relu2_fp4: Option<B::Kernel>,
    nvfp4_w4a4_tc_64x64_preq_relu2_fp4: Option<B::Kernel>,
    nvfp4_w4a4_tc_128x128_preq_relu2_fp4: Option<B::Kernel>,
    mxfp8_simt_qmv_f32: B::Kernel,
    mxfp8_simt_qmv_bf16: B::Kernel,
    mxfp8_simt_smallm_f32: Option<B::Kernel>,
    mxfp8_simt_smallm_bf16: Option<B::Kernel>,
    mxfp8_simt_medm_f32: Option<B::Kernel>,
    mxfp8_simt_medm_bf16: Option<B::Kernel>,
    mxfp8_nax_64x64_f32: Option<B::Kernel>,
    mxfp8_nax_64x64_bf16: Option<B::Kernel>,
    mxfp8_nax_128x128_f32: Option<B::Kernel>,
    mxfp8_nax_128x128_bf16: Option<B::Kernel>,
    nvfp4_moe_gate_up_situ_bf16: B::Kernel,
    nvfp4_moe_down_combine_f32: B::Kernel,
    nvfp4_moe_down_combine_nr2_f32: Option<B::Kernel>,
    mxfp8_moe_gate_up_situ_bf16: B::Kernel,
    mxfp8_moe_down_combine_f32: B::Kernel,
    pub(crate) grouped_moe: crate::nvfp_moe_grouped::GroupedMoeKernels<B>,
    situ_glu_f32: B::Kernel,
    situ_glu_bf16: B::Kernel,
    softcap_f32: B::Kernel,
    softcap_bf16: B::Kernel,
    qk_l2_clip_log_scale_f32: B::Kernel,
    qk_l2_clip_log_scale_bf16: B::Kernel,
    dummy_buf: B::Buffer,
}

impl<B: Backend> fmt::Debug for SharedNvfpOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedNvfpOps")
            .field("has_nvfp4_nax", &self.nvfp4_nax_64x64_f32.is_some())
            .field("has_mxfp8_hw_nax", &self.mxfp8_nax_64x64_f32.is_some())
            .finish_non_exhaustive()
    }
}

impl<B: Backend> SharedNvfpOps<B> {
    /// Loads and caches all NVFP4 / MXFP8 / SiTU / Softcap / QK-Clip kernels from `lib`.
    ///
    /// Optional Metal 4.0/4.1 NAX pipelines load opportunistically when supported by `dev` and
    /// fall back cleanly to SIMT on Metal 2/3 and CUDA.
    ///
    /// # Errors
    ///
    /// Propagates kernel lookup or dummy buffer allocation errors.
    pub fn from_library(dev: &B, lib: &B::Library) -> Result<Self> {
        let caps = dev.caps();
        let is_cuda = caps.kind == DeviceKind::Cuda;
        let has_matrix = caps.has_matrix_units;
        let w4a4_env_enabled = !std::env::var("TENSA_NVFP4_W4A4")
            .is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false"));
        let sm120_w4a4 =
            is_cuda && has_matrix && caps.compute_capability >= Some((12, 0)) && w4a4_env_enabled;
        let nvfp4_w4a4_tc_64x64_f32 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_64x64_f32").ok())
            .flatten();
        let nvfp4_w4a4_tc_64x64_bf16 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_64x64_bf16").ok())
            .flatten();
        let nvfp4_w4a4_tc_128x128_f32 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_128x128_f32").ok())
            .flatten();
        let nvfp4_w4a4_tc_128x128_bf16 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_128x128_bf16").ok())
            .flatten();
        let nvfp4_quant_rows_bf16 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_quant_rows_bf16").ok())
            .flatten();
        let nvfp4_w4a4_tc_16x16_k128_preq_f32 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_16x16_k128_preq_f32").ok())
            .flatten();
        let nvfp4_w4a4_tc_16x16_k128_preq_bf16 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_16x16_k128_preq_bf16").ok())
            .flatten();
        let nvfp4_w4a4_tc_16x32_k128_preq_f32 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_16x32_k128_preq_f32").ok())
            .flatten();
        let nvfp4_w4a4_tc_16x32_k128_preq_bf16 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_16x32_k128_preq_bf16").ok())
            .flatten();
        let nvfp4_w4a4_tc_64x64_preq_f32 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_64x64_preq_f32").ok())
            .flatten();
        let nvfp4_w4a4_tc_64x64_preq_bf16 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_64x64_preq_bf16").ok())
            .flatten();
        let nvfp4_w4a4_tc_128x128_preq_f32 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_128x128_preq_f32").ok())
            .flatten();
        let nvfp4_w4a4_tc_128x128_preq_bf16 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_128x128_preq_bf16").ok())
            .flatten();
        let nvfp4_w4a4_tc_16x16_k128_preq_relu2_bf16 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_16x16_k128_preq_relu2_bf16").ok())
            .flatten();
        let nvfp4_w4a4_tc_64x64_preq_relu2_bf16 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_64x64_preq_relu2_bf16").ok())
            .flatten();
        let nvfp4_w4a4_tc_128x128_preq_relu2_bf16 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_128x128_preq_relu2_bf16").ok())
            .flatten();
        let nvfp4_w4a4_tc_16x16_k128_preq_relu2_fp4 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_16x16_k128_preq_relu2_fp4").ok())
            .flatten();
        let nvfp4_w4a4_tc_64x64_preq_relu2_fp4 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_64x64_preq_relu2_fp4").ok())
            .flatten();
        let nvfp4_w4a4_tc_128x128_preq_relu2_fp4 = sm120_w4a4
            .then(|| lib.kernel("nvfp4_w4a4_tc_128x128_preq_relu2_fp4").ok())
            .flatten();
        let has_sm120_w4a4 = sm120_w4a4
            && nvfp4_w4a4_tc_64x64_bf16.is_some()
            && nvfp4_w4a4_tc_128x128_bf16.is_some();
        let nvfp4_w4a16_m16_tc_f32 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_w4a16_m16_tc_f32").ok())
            .flatten();
        let nvfp4_w4a16_m16_tc_bf16 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_w4a16_m16_tc_bf16").ok())
            .flatten();
        let nvfp4_marlin_qmv_b1_f32 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_qmv_b1_f32").ok())
            .flatten();
        let nvfp4_marlin_qmv_b1_bf16 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_qmv_b1_bf16").ok())
            .flatten();
        let nvfp4_marlin_m8_tc_f32 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_m8_tc_f32").ok())
            .flatten();
        let nvfp4_marlin_m8_tc_bf16 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_m8_tc_bf16").ok())
            .flatten();
        let nvfp4_marlin_m8n32_tc_f32 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_m8n32_tc_f32").ok())
            .flatten();
        let nvfp4_marlin_m8n32_tc_bf16 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_m8n32_tc_bf16").ok())
            .flatten();
        let nvfp4_marlin_m16_tc_f32 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_m16_tc_f32").ok())
            .flatten();
        let nvfp4_marlin_m16_tc_bf16 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_m16_tc_bf16").ok())
            .flatten();
        let nvfp4_marlin_m16n32_tc_f32 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_m16n32_tc_f32").ok())
            .flatten();
        let nvfp4_marlin_m16n32_tc_bf16 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_m16n32_tc_bf16").ok())
            .flatten();
        let nvfp4_marlin_64x128_tc_f32 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_64x128_tc_f32").ok())
            .flatten();
        let nvfp4_marlin_64x128_tc_bf16 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_64x128_tc_bf16").ok())
            .flatten();
        let nvfp4_marlin_qmv_b1_relu2_bf16 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_qmv_b1_relu2_bf16").ok())
            .flatten();
        let nvfp4_marlin_m8_tc_relu2_bf16 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_m8_tc_relu2_bf16").ok())
            .flatten();
        let nvfp4_marlin_m8n32_tc_relu2_bf16 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_m8n32_tc_relu2_bf16").ok())
            .flatten();
        let nvfp4_marlin_m16_tc_relu2_bf16 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_m16_tc_relu2_bf16").ok())
            .flatten();
        let nvfp4_marlin_m16n32_tc_relu2_bf16 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_m16n32_tc_relu2_bf16").ok())
            .flatten();
        let nvfp4_marlin_64x128_tc_relu2_bf16 = (is_cuda && has_matrix)
            .then(|| lib.kernel("nvfp4_marlin_64x128_tc_relu2_bf16").ok())
            .flatten();
        Ok(Self {
            is_cuda,
            has_sm120_w4a4,
            nvfp4_simt_qmv_f32: lib.kernel("nvfp4_simt_qmv_f32")?,
            nvfp4_simt_qmv_bf16: lib.kernel("nvfp4_simt_qmv_bf16")?,
            nvfp4_simt_qmv_nr2_f32: lib.kernel("nvfp4_simt_qmv_nr2_f32").ok(),
            nvfp4_simt_qmv_nr2_bf16: lib.kernel("nvfp4_simt_qmv_nr2_bf16").ok(),
            nvfp4_simt_smallm_nr2_f32: lib.kernel("nvfp4_simt_smallm_nr2_f32").ok(),
            nvfp4_simt_smallm_nr2_bf16: lib.kernel("nvfp4_simt_smallm_nr2_bf16").ok(),
            nvfp4_simt_smallm_f32: lib.kernel("nvfp4_simt_smallm_f32").ok(),
            nvfp4_simt_smallm_bf16: lib.kernel("nvfp4_simt_smallm_bf16").ok(),
            nvfp4_simt_medm_f32: lib.kernel("nvfp4_simt_medm_f32").ok(),
            nvfp4_simt_medm_bf16: lib.kernel("nvfp4_simt_medm_bf16").ok(),
            nvfp4_nax_64x64_f32: has_matrix
                .then(|| lib.kernel("nvfp4_nax_64x64_f32").ok())
                .flatten(),
            nvfp4_nax_64x64_bf16: has_matrix
                .then(|| lib.kernel("nvfp4_nax_64x64_bf16").ok())
                .flatten(),
            nvfp4_nax_128x128_f32: (is_cuda && has_matrix)
                .then(|| lib.kernel("nvfp4_nax_128x128_f32").ok())
                .flatten(),
            nvfp4_nax_128x128_bf16: (is_cuda && has_matrix)
                .then(|| lib.kernel("nvfp4_nax_128x128_bf16").ok())
                .flatten(),
            nvfp4_w4a16_m16_tc_f32,
            nvfp4_w4a16_m16_tc_bf16,
            nvfp4_marlin_qmv_b1_f32,
            nvfp4_marlin_qmv_b1_bf16,
            nvfp4_marlin_m8_tc_f32,
            nvfp4_marlin_m8_tc_bf16,
            nvfp4_marlin_m8n32_tc_f32,
            nvfp4_marlin_m8n32_tc_bf16,
            nvfp4_marlin_m16_tc_f32,
            nvfp4_marlin_m16_tc_bf16,
            nvfp4_marlin_m16n32_tc_f32,
            nvfp4_marlin_m16n32_tc_bf16,
            nvfp4_marlin_64x128_tc_f32,
            nvfp4_marlin_64x128_tc_bf16,
            nvfp4_marlin_qmv_b1_relu2_bf16,
            nvfp4_marlin_m8_tc_relu2_bf16,
            nvfp4_marlin_m8n32_tc_relu2_bf16,
            nvfp4_marlin_m16_tc_relu2_bf16,
            nvfp4_marlin_m16n32_tc_relu2_bf16,
            nvfp4_marlin_64x128_tc_relu2_bf16,
            nvfp4_w4a4_tc_64x64_f32,
            nvfp4_w4a4_tc_64x64_bf16,
            nvfp4_w4a4_tc_128x128_f32,
            nvfp4_w4a4_tc_128x128_bf16,
            nvfp4_quant_rows_bf16,
            nvfp4_w4a4_tc_16x16_k128_preq_f32,
            nvfp4_w4a4_tc_16x16_k128_preq_bf16,
            nvfp4_w4a4_tc_16x32_k128_preq_f32,
            nvfp4_w4a4_tc_16x32_k128_preq_bf16,
            nvfp4_w4a4_tc_64x64_preq_f32,
            nvfp4_w4a4_tc_64x64_preq_bf16,
            nvfp4_w4a4_tc_128x128_preq_f32,
            nvfp4_w4a4_tc_128x128_preq_bf16,
            nvfp4_w4a4_tc_16x16_k128_preq_relu2_bf16,
            nvfp4_w4a4_tc_64x64_preq_relu2_bf16,
            nvfp4_w4a4_tc_128x128_preq_relu2_bf16,
            nvfp4_w4a4_tc_16x16_k128_preq_relu2_fp4,
            nvfp4_w4a4_tc_64x64_preq_relu2_fp4,
            nvfp4_w4a4_tc_128x128_preq_relu2_fp4,
            mxfp8_simt_qmv_f32: lib.kernel("mxfp8_simt_qmv_f32")?,
            mxfp8_simt_qmv_bf16: lib.kernel("mxfp8_simt_qmv_bf16")?,
            mxfp8_simt_smallm_f32: lib.kernel("mxfp8_simt_smallm_f32").ok(),
            mxfp8_simt_smallm_bf16: lib.kernel("mxfp8_simt_smallm_bf16").ok(),
            mxfp8_simt_medm_f32: lib.kernel("mxfp8_simt_medm_f32").ok(),
            mxfp8_simt_medm_bf16: lib.kernel("mxfp8_simt_medm_bf16").ok(),
            mxfp8_nax_64x64_f32: has_matrix
                .then(|| lib.kernel("mxfp8_nax_64x64_f32").ok())
                .flatten(),
            mxfp8_nax_64x64_bf16: has_matrix
                .then(|| lib.kernel("mxfp8_nax_64x64_bf16").ok())
                .flatten(),
            mxfp8_nax_128x128_f32: (is_cuda && has_matrix)
                .then(|| lib.kernel("mxfp8_nax_128x128_f32").ok())
                .flatten(),
            mxfp8_nax_128x128_bf16: (is_cuda && has_matrix)
                .then(|| lib.kernel("mxfp8_nax_128x128_bf16").ok())
                .flatten(),
            nvfp4_moe_gate_up_situ_bf16: lib.kernel("nvfp4_moe_gate_up_situ_bf16")?,
            nvfp4_moe_down_combine_f32: lib.kernel("nvfp4_moe_down_combine_f32")?,
            nvfp4_moe_down_combine_nr2_f32: is_cuda
                .then(|| lib.kernel("nvfp4_moe_down_combine_nr2_f32").ok())
                .flatten(),
            mxfp8_moe_gate_up_situ_bf16: lib.kernel("mxfp8_moe_gate_up_situ_bf16")?,
            mxfp8_moe_down_combine_f32: lib.kernel("mxfp8_moe_down_combine_f32")?,
            grouped_moe: crate::nvfp_moe_grouped::GroupedMoeKernels::from_library(lib)?,
            situ_glu_f32: lib.kernel("situ_glu_f32")?,
            situ_glu_bf16: lib.kernel("situ_glu_bf16")?,
            softcap_f32: lib.kernel("softcap_f32")?,
            softcap_bf16: lib.kernel("softcap_bf16")?,
            qk_l2_clip_log_scale_f32: lib.kernel("qk_l2_clip_log_scale_f32")?,
            qk_l2_clip_log_scale_bf16: lib.kernel("qk_l2_clip_log_scale_bf16")?,
            dummy_buf: dev.alloc_zeroed_buffer(64, Placement::Device)?,
        })
    }

    /// Returns `true` when Blackwell SM120a native hardware block-scaled FP4 (W4A4) Tensor Core
    /// kernels are active (and not disabled via `TENSA_NVFP4_W4A4=0`).
    #[must_use]
    pub const fn has_sm120_w4a4(&self) -> bool {
        self.has_sm120_w4a4
    }

    /// Returns `true` when Metal 4.0+ TG-dequant NVFP4 NAX GEMM is available.
    #[must_use]
    pub const fn has_nvfp4_nax(&self) -> bool {
        self.nvfp4_nax_64x64_f32.is_some()
    }

    /// Returns `true` when Metal 4.1 hardware multi-plane MXFP8 NAX GEMM is available.
    #[must_use]
    pub const fn has_mxfp8_hw_nax(&self) -> bool {
        self.mxfp8_nax_64x64_f32.is_some()
    }
}
