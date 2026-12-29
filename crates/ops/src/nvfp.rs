//! Backend-generic NVIDIA NVFP4 `[1, 16]` (`E2M1` + `F8_E4M3` + `amax/outer_scale_denominator`),
//! OCP MXFP8 `[1, 32]` (`F8_E4M3` + `UE8M0`), fused sparse MoE (`SiTU-GLU`), `Softcap`, and
//! per-head `QK L2-Clip + Log-Scale` compute kernels over [`tensa_core::Backend`]
//! (`clade:DES-525`, `clade:RES-290`).
//!
//! Dispatches automatically across Apple Metal (Metal 2.4 / 3.1 / 4.0 / 4.1 NAX) and NVIDIA CUDA
//! (SM80+) without backend-specific `#[cfg]` branches in model crates.

use std::fmt;

use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, DeviceKind, DeviceView, KernelEncoder,
    KernelLibrary, Placement, Result,
};

use crate::moe_relu2::Nvfp4QuantRowsParams;

const fn align_up_256(n: usize) -> usize {
    (n + 255) & !255
}

/// Minimum scratch buffer size in bytes required by [`SharedNvfpOps::linear_nvfp4_w4a4_preq`] to
/// store pre-quantized NVFP4 activations (`pk + sf + row_scale`, 256-byte aligned).
#[must_use]
pub const fn nvfp4_dense_preq_scratch_bytes(max_m: usize, max_k: usize) -> usize {
    align_up_256(max_m.saturating_mul(max_k / 2))
        + align_up_256(max_m.saturating_mul(max_k / 16))
        + align_up_256(max_m.saturating_mul(4))
}

/// Minimum batch size `M` at which Metal 4.0/4.1 NAX GEMM overtakes SIMT QMV on NVFP4 / MXFP8
/// (`clade:RES-290` empirically measured `2.2x–2.7x` speedup already at `M = 8`).
pub const NVFP_NAX_MIN_M: usize = 8;

/// Uniform parameters for NVFP4 `[1, 16]` dense GEMV/GEMM (`nvfp4_{simt,nax}_*`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nvfp4MatParams {
    /// Batch / sequence rows `M`.
    pub m: u32,
    /// Output feature dimension `N`.
    pub n: u32,
    /// Input feature dimension `K` (multiple of `16`).
    pub k: u32,
    /// Global outer scale (`amax / outer_scale_denominator`).
    pub outer_scale: f32,
}

/// Uniform parameters for Blackwell SM120a native hardware block-scaled FP4 (W4A4) Tensor Core
/// GEMMs (`nvfp4_w4a4_tc_{128x128,64x64}_{bf16,f32}`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Nvfp4W4a4MatParams {
    /// Batch / sequence rows `M`.
    pub m: u32,
    /// Output feature dimension `N`.
    pub n: u32,
    /// Input feature dimension `K` (multiple of `64`).
    pub k: u32,
    /// Global weight outer scale (`weight_scale_2`).
    pub outer_scale: f32,
    /// Reciprocal of activation quantization scale (`1.0 / input_scale`).
    pub inv_input_scale: f32,
    /// Combined epilogue output multiplier (`outer_scale * input_scale`).
    pub output_scale: f32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
}

/// Uniform parameters for MXFP8 `[1, 32]` dense GEMV/GEMM (`mxfp8_{simt,nax}_*`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mxfp8MatParams {
    /// Batch / sequence rows `M`.
    pub m: u32,
    /// Output feature dimension `N`.
    pub n: u32,
    /// Input feature dimension `K` (multiple of `32`).
    pub k: u32,
    /// Alignment padding (`0`).
    pub pad: u32,
}

/// Uniform parameters for fused NVFP4 / MXFP8 sparse MoE (`gate_up_situ` and `down_combine`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NvfpMoeParams {
    /// Number of routed tokens `T`.
    pub num_tokens: u32,
    /// Active experts per token (`top_k`).
    pub top_k: u32,
    /// Model hidden width `D`.
    pub hidden_dim: u32,
    /// Per-expert FFN intermediate width `I`.
    pub inter_dim: u32,
    /// Softcap beta applied inside `SiTU(gate; beta)`.
    pub gate_softcap: f32,
    /// Softcap beta applied to `Softcap(up; beta)`.
    pub up_softcap: f32,
    /// Shared NVFP4 `outer_scale_denominator` (ignored by MXFP8 kernels).
    pub outer_denom: f32,
    /// Total number of experts `E` (bounds-checked on GPU and host against weight/amax buffers).
    pub num_experts: u32,
}

/// Uniform parameters for standalone `SiTU-GLU` (`SiTU(gate; gate_beta) * Softcap(up; up_beta)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SituGluParams {
    /// Number of rows `T`.
    pub num_rows: u32,
    /// Half-width `I` (`GateUp` has `2 * inter_dim` columns).
    pub inter_dim: u32,
    /// Softcap beta for `SiTU(gate)`.
    pub gate_beta: f32,
    /// Softcap beta for `Softcap(up)`.
    pub up_beta: f32,
}

/// Uniform parameters for elementwise `Softcap(x; beta) = beta * tanh(x / beta)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftcapParams {
    /// Total scalar element count.
    pub count: u32,
    /// Softcap ceiling `beta > 0`.
    pub beta: f32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
}

/// Uniform parameters for per-head `Scaled L2-Clip + optional Log-Scale`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QkL2ClipLogScaleParams {
    /// Number of token rows `T`.
    pub num_tokens: u32,
    /// Number of attention heads `H`.
    pub n_heads: u32,
    /// Per-head dimension `D_h`.
    pub head_dim: u32,
    /// Non-zero when a learned per-head `[H, D_h]` scale is applied prior to clipping.
    pub has_scale: u32,
    /// Non-zero when full-attention position log-scaling `tau(pos)` is applied.
    pub has_log_scale: u32,
    /// Maximum L2 norm threshold (`22.627417` for Q/K, `8.0` for Rel).
    pub threshold: f32,
    /// Stabilizing epsilon added to L2 norm (`1e-6`).
    pub eps: f32,
    /// Position floor `n_floor` for log scaling (`8192.0`).
    pub log_floor: f32,
    /// Log-scaling slope `alpha` (`0.1`).
    pub log_alpha: f32,
    /// Alignment padding (`0`).
    pub pad: u32,
}

/// Non-owning view into an NVFP4 `[1, 16]` quantized weight matrix (`[out_dim, in_dim]`).
#[derive(Clone, Copy)]
pub struct Nvfp4View<'a, B: Backend> {
    /// Packed `E2M1` bytes (`[out_dim, in_dim / 2]`).
    pub packed: B::View<'a>,
    /// Per-16-element `F8_E4M3` block scales (`[out_dim, in_dim / 16]`).
    pub scales: B::View<'a>,
    /// Global outer scale (`amax / outer_scale_denominator`).
    pub outer_scale: f32,
    /// Output feature dimension `N`.
    pub out_dim: usize,
    /// Input feature dimension `K` (multiple of `16`).
    pub in_dim: usize,
}

impl<B: Backend> fmt::Debug for Nvfp4View<'_, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Nvfp4View")
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .field("outer_scale", &self.outer_scale)
            .finish_non_exhaustive()
    }
}

/// Non-owning view into an OCP MXFP8 `[1, 32]` quantized weight matrix (`[out_dim, in_dim]`).
#[derive(Clone, Copy)]
pub struct Mxfp8View<'a, B: Backend> {
    /// Raw `F8_E4M3` weight bytes (`[out_dim, in_dim]`).
    pub weights: B::View<'a>,
    /// Per-32-element `UE8M0` scale bytes (`[out_dim, in_dim / 32]`).
    pub scales: B::View<'a>,
    /// Output feature dimension `N`.
    pub out_dim: usize,
    /// Input feature dimension `K` (multiple of `32`).
    pub in_dim: usize,
}

impl<B: Backend> fmt::Debug for Mxfp8View<'_, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Mxfp8View")
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .finish_non_exhaustive()
    }
}

/// Repacks a row-major ModelOpt NVFP4 weight matrix (`W[N, K/2]`, `WS[N, K/16]`) into the
/// SM80+ Marlin tile-contiguous layout (`W_marlin[N/16, K/64, 32] x uint4`,
/// `WS_marlin[N/16, K/64, 8] x uint2`) with identical byte size (`0` extra VRAM).
///
/// Each lane `(gid = lane >> 2, tid4 = lane & 3)` owns one contiguous `uint4` (`16 B`) holding
/// `N=16 x K=64` nibbles pre-interleaved for `tensa_e2m1_u32_to_f16x2_x4` -> `mma.m16n8k16.f16`
/// (512B sequential HBM bursts, zero `sWq` SMEM, zero `__byte_perm` on weights, zero XU/F2F).
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] if `out_dim` is not a multiple of 16, `in_dim` is not a
/// multiple of 64, or input slice lengths do not match.
pub fn repack_nvfp4_marlin_2d(
    w_raw: &[u8],
    ws_raw: &[u8],
    out_dim: usize,
    in_dim: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    const K: &str = "repack_nvfp4_marlin_2d";
    if out_dim == 0 || in_dim == 0 || !out_dim.is_multiple_of(16) || !in_dim.is_multiple_of(64) {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!(
                "Marlin NVFP4 repack requires out_dim%16==0 and in_dim%64==0, got ({out_dim}, \
                 {in_dim})"
            ),
        });
    }
    let pk_cols = in_dim / 2;
    let sc_cols = in_dim / 16;
    let w_need = checked_mul2(K, out_dim, pk_cols)?;
    let ws_need = checked_mul2(K, out_dim, sc_cols)?;
    check_len(K, "w_raw", w_raw.len(), w_need)?;
    check_len(K, "ws_raw", ws_raw.len(), ws_need)?;

    let num_nt = out_dim / 16;
    let num_kt = in_dim / 64;
    let mut w_out = vec![0u8; w_need];
    let mut ws_out = vec![0u8; ws_need];

    // Encodes an unsigned FP8 E4M3FN block scale (`0x00..=0x7E`, value in `{0} U [2^-9, 448]`)
    // into 1-byte Marlin BF16 fast-scale format:
    //   - `0x00` for zero or `< 2^-7` (< 1.3e-5 of 448 max)
    //   - `0x80 | ((exp + 7) << 3) | m3` for `val >= 2^-7` (`exp in -7..=8`, `exp+7 in 0..=15`)
    // Runtime decode `(m - (m >> 3)) | ((s & 0x7F007F00) >> 4)` produces exact BF16 `val * 2^104`
    // in 3 single-cycle INT instructions; combined with raw E2M1 shift (`E2M1 * 2^-126`), every
    // weight product is `E2M1 * val * 2^-22` (centered in normal IEEE-754 range) and compensated
    // once in epilogue by `2^22 = 4194304.0f`.
    let encode_scale = |b: u8| -> u8 {
        let e4 = (b >> 3) & 0x0F;
        let m3 = b & 0x07;
        if e4 >= 1 {
            let m_clamped = if e4 == 15 && m3 == 7 { 6 } else { m3 };
            0x80 | (e4 << 3) | m_clamped
        } else if m3 >= 4 {
            0x80 | ((m3 - 4) << 1)
        } else {
            0
        }
    };

    // Packs 8 E2M1 nibbles (w0..w7) for 2-instruction Marlin BF16 shift-dequant (`q <<= 4` per
    // pair):   low-lane  [15:12]=w0, [11:8]=w2, [7:4]=w4, [3:0]=w6
    //   high-lane [31:28]=w1, [27:24]=w3, [23:20]=w5, [19:16]=w7
    let pack_k32 = |row: usize, k0: usize, tid4: usize| -> u32 {
        let base = row * pk_cols + (k0 / 2);
        let b0 = w_raw[base + tid4];
        let b1 = w_raw[base + 4 + tid4];
        let b2 = w_raw[base + 8 + tid4];
        let b3 = w_raw[base + 12 + tid4];
        let lo = (u32::from(b0 & 0x0F) << 12)
            | (u32::from(b1 & 0x0F) << 8)
            | (u32::from(b2 & 0x0F) << 4)
            | u32::from(b3 & 0x0F);
        let hi = (u32::from(b0 >> 4) << 28)
            | (u32::from(b1 >> 4) << 24)
            | (u32::from(b2 >> 4) << 20)
            | (u32::from(b3 >> 4) << 16);
        lo | hi
    };

    for nt in 0..num_nt {
        for kt in 0..num_kt {
            let tile_idx = nt * num_kt + kt;
            let k_base = kt * 64;
            let s_base = kt * 4;
            for gid in 0..8 {
                let r0 = nt * 16 + gid;
                let r1 = r0 + 8;
                let sc_dst = (tile_idx * 8 + gid) * 8;
                let s0_off = r0 * sc_cols + s_base;
                let s1_off = r1 * sc_cols + s_base;
                for j in 0..4 {
                    ws_out[sc_dst + j] = encode_scale(ws_raw[s0_off + j]);
                    ws_out[sc_dst + 4 + j] = encode_scale(ws_raw[s1_off + j]);
                }
                for tid4 in 0..4 {
                    let lane = (gid << 2) | tid4;
                    let dst = (tile_idx * 32 + lane) * 16;
                    let qx = pack_k32(r0, k_base, tid4);
                    let qy = pack_k32(r0, k_base + 32, tid4);
                    let qz = pack_k32(r1, k_base, tid4);
                    let qw = pack_k32(r1, k_base + 32, tid4);
                    w_out[dst..dst + 4].copy_from_slice(&qx.to_le_bytes());
                    w_out[dst + 4..dst + 8].copy_from_slice(&qy.to_le_bytes());
                    w_out[dst + 8..dst + 12].copy_from_slice(&qz.to_le_bytes());
                    w_out[dst + 12..dst + 16].copy_from_slice(&qw.to_le_bytes());
                }
            }
        }
    }
    Ok((w_out, ws_out))
}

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

    /// Encodes `C[M, N] = A_bf16[M, K] @ dequant(W_marlin)^T` for weights repacked via
    /// [`repack_nvfp4_marlin_2d`] (`out_dim % 16 == 0`, `in_dim % 64 == 0`).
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

    /// Encodes fused NVFP4 sparse MoE gate+up projection with `SiTU(gate) * Softcap(up)`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes, non-positive softcaps/denom, or
    /// undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_gate_up_situ_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w13: B::View<'_>,
        ws13: B::View<'_>,
        amax: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        inter_bf16: B::View<'_>,
        params: NvfpMoeParams,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::nvfp4_moe_gate_up_situ_bf16";
        validate_moe_params(K_NAME, &params, 16, true)?;
        let pairs = checked_mul2(K_NAME, params.num_tokens as usize, params.top_k as usize)?;
        let _ = to_u32(K_NAME, pairs)?;
        let e = params.num_experts as usize;
        let rows_w13 = checked_mul3(K_NAME, e, 2, params.inter_dim as usize)?;
        check_len(
            K_NAME,
            "w13",
            w13.len_bytes(),
            checked_mul2(K_NAME, rows_w13, (params.hidden_dim as usize) / 2)?,
        )?;
        check_len(
            K_NAME,
            "ws13",
            ws13.len_bytes(),
            checked_mul2(K_NAME, rows_w13, (params.hidden_dim as usize) / 16)?,
        )?;
        check_len(
            K_NAME,
            "amax",
            amax.len_bytes(),
            checked_mul2(K_NAME, e, 4)?,
        )?;
        check_len(
            K_NAME,
            "x_bf16",
            x_bf16.len_bytes(),
            checked_mul3(
                K_NAME,
                params.num_tokens as usize,
                params.hidden_dim as usize,
                2,
            )?,
        )?;
        check_len(
            K_NAME,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_mul2(K_NAME, pairs, 4)?,
        )?;
        check_len(
            K_NAME,
            "inter_bf16",
            inter_bf16.len_bytes(),
            checked_mul3(K_NAME, pairs, params.inter_dim as usize, 2)?,
        )?;
        enc.set_kernel(&self.nvfp4_moe_gate_up_situ_bf16)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w13)?;
        enc.set_buffer(2, ws13)?;
        enc.set_buffer(3, amax)?;
        enc.set_buffer(4, topk_idx_u32)?;
        enc.set_buffer(5, inter_bf16)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups(
            ((params.inter_dim as usize).div_ceil(8), pairs, 1),
            (128, 1, 1),
        )
    }

    /// Encodes fused NVFP4 sparse MoE down projection and FP32 router-weighted accumulation.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_down_combine_f32(
        &self,
        enc: &mut B::Batch,
        inter_bf16: B::View<'_>,
        w2: B::View<'_>,
        ws2: B::View<'_>,
        amax: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        out_f32: B::View<'_>,
        params: NvfpMoeParams,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::nvfp4_moe_down_combine_f32";
        validate_moe_params(K_NAME, &params, 16, true)?;
        let pairs = checked_mul2(K_NAME, params.num_tokens as usize, params.top_k as usize)?;
        let _ = to_u32(K_NAME, pairs)?;
        let e = params.num_experts as usize;
        let rows_w2 = checked_mul2(K_NAME, e, params.hidden_dim as usize)?;
        check_len(
            K_NAME,
            "w2",
            w2.len_bytes(),
            checked_mul2(K_NAME, rows_w2, (params.inter_dim as usize) / 2)?,
        )?;
        check_len(
            K_NAME,
            "ws2",
            ws2.len_bytes(),
            checked_mul2(K_NAME, rows_w2, (params.inter_dim as usize) / 16)?,
        )?;
        check_len(
            K_NAME,
            "amax",
            amax.len_bytes(),
            checked_mul2(K_NAME, e, 4)?,
        )?;
        check_len(
            K_NAME,
            "inter_bf16",
            inter_bf16.len_bytes(),
            checked_mul3(K_NAME, pairs, params.inter_dim as usize, 2)?,
        )?;
        check_len(
            K_NAME,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_mul2(K_NAME, pairs, 4)?,
        )?;
        check_len(
            K_NAME,
            "topk_w",
            topk_w_f32.len_bytes(),
            checked_mul2(K_NAME, pairs, 4)?,
        )?;
        check_len(
            K_NAME,
            "out_f32",
            out_f32.len_bytes(),
            checked_mul3(
                K_NAME,
                params.num_tokens as usize,
                params.hidden_dim as usize,
                4,
            )?,
        )?;
        if let Some(ref nr2) = self.nvfp4_moe_down_combine_nr2_f32
            && (1..=4).contains(&params.num_tokens)
            && (params.hidden_dim as usize) >= 512
        {
            enc.set_kernel(nr2)?;
            enc.set_buffer(0, inter_bf16)?;
            enc.set_buffer(1, w2)?;
            enc.set_buffer(2, ws2)?;
            enc.set_buffer(3, amax)?;
            enc.set_buffer(4, topk_idx_u32)?;
            enc.set_buffer(5, topk_w_f32)?;
            enc.set_buffer(6, out_f32)?;
            enc.set_bytes(7, &params)?;
            return enc.dispatch_threadgroups(
                (
                    (params.hidden_dim as usize).div_ceil(8),
                    params.num_tokens as usize,
                    1,
                ),
                (128, 1, 1),
            );
        }
        enc.set_kernel(&self.nvfp4_moe_down_combine_f32)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2)?;
        enc.set_buffer(2, ws2)?;
        enc.set_buffer(3, amax)?;
        enc.set_buffer(4, topk_idx_u32)?;
        enc.set_buffer(5, topk_w_f32)?;
        enc.set_buffer(6, out_f32)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threadgroups(
            (
                (params.hidden_dim as usize).div_ceil(4),
                params.num_tokens as usize,
                1,
            ),
            (128, 1, 1),
        )
    }

    /// Encodes fused MXFP8 `[1, 32]` sparse MoE gate+up projection with `SiTU(gate) * Softcap(up)`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_moe_gate_up_situ_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w13: B::View<'_>,
        ws13: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        inter_bf16: B::View<'_>,
        params: NvfpMoeParams,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::mxfp8_moe_gate_up_situ_bf16";
        validate_moe_params(K_NAME, &params, 32, false)?;
        let pairs = checked_mul2(K_NAME, params.num_tokens as usize, params.top_k as usize)?;
        let _ = to_u32(K_NAME, pairs)?;
        let e = params.num_experts as usize;
        let rows_w13 = checked_mul3(K_NAME, e, 2, params.inter_dim as usize)?;
        check_len(
            K_NAME,
            "w13",
            w13.len_bytes(),
            checked_mul2(K_NAME, rows_w13, params.hidden_dim as usize)?,
        )?;
        check_len(
            K_NAME,
            "ws13",
            ws13.len_bytes(),
            checked_mul2(K_NAME, rows_w13, (params.hidden_dim as usize) / 32)?,
        )?;
        check_len(
            K_NAME,
            "x_bf16",
            x_bf16.len_bytes(),
            checked_mul3(
                K_NAME,
                params.num_tokens as usize,
                params.hidden_dim as usize,
                2,
            )?,
        )?;
        check_len(
            K_NAME,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_mul2(K_NAME, pairs, 4)?,
        )?;
        check_len(
            K_NAME,
            "inter_bf16",
            inter_bf16.len_bytes(),
            checked_mul3(K_NAME, pairs, params.inter_dim as usize, 2)?,
        )?;
        enc.set_kernel(&self.mxfp8_moe_gate_up_situ_bf16)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, w13)?;
        enc.set_buffer(2, ws13)?;
        enc.set_buffer(3, topk_idx_u32)?;
        enc.set_buffer(4, inter_bf16)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threadgroups(
            ((params.inter_dim as usize).div_ceil(16), pairs, 1),
            (128, 1, 1),
        )
    }

    /// Encodes fused MXFP8 `[1, 32]` sparse MoE down projection and FP32 router-weighted
    /// accumulation.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_moe_down_combine_f32(
        &self,
        enc: &mut B::Batch,
        inter_bf16: B::View<'_>,
        w2: B::View<'_>,
        ws2: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        out_f32: B::View<'_>,
        params: NvfpMoeParams,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::mxfp8_moe_down_combine_f32";
        validate_moe_params(K_NAME, &params, 32, false)?;
        let pairs = checked_mul2(K_NAME, params.num_tokens as usize, params.top_k as usize)?;
        let _ = to_u32(K_NAME, pairs)?;
        let e = params.num_experts as usize;
        let rows_w2 = checked_mul2(K_NAME, e, params.hidden_dim as usize)?;
        check_len(
            K_NAME,
            "w2",
            w2.len_bytes(),
            checked_mul2(K_NAME, rows_w2, params.inter_dim as usize)?,
        )?;
        check_len(
            K_NAME,
            "ws2",
            ws2.len_bytes(),
            checked_mul2(K_NAME, rows_w2, (params.inter_dim as usize) / 32)?,
        )?;
        check_len(
            K_NAME,
            "inter_bf16",
            inter_bf16.len_bytes(),
            checked_mul3(K_NAME, pairs, params.inter_dim as usize, 2)?,
        )?;
        check_len(
            K_NAME,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_mul2(K_NAME, pairs, 4)?,
        )?;
        check_len(
            K_NAME,
            "topk_w",
            topk_w_f32.len_bytes(),
            checked_mul2(K_NAME, pairs, 4)?,
        )?;
        check_len(
            K_NAME,
            "out_f32",
            out_f32.len_bytes(),
            checked_mul3(
                K_NAME,
                params.num_tokens as usize,
                params.hidden_dim as usize,
                4,
            )?,
        )?;
        enc.set_kernel(&self.mxfp8_moe_down_combine_f32)?;
        enc.set_buffer(0, inter_bf16)?;
        enc.set_buffer(1, w2)?;
        enc.set_buffer(2, ws2)?;
        enc.set_buffer(3, topk_idx_u32)?;
        enc.set_buffer(4, topk_w_f32)?;
        enc.set_buffer(5, out_f32)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threadgroups(
            (
                (params.hidden_dim as usize).div_ceil(4),
                params.num_tokens as usize,
                1,
            ),
            (128, 1, 1),
        )
    }

    /// Encodes `SiTU-GLU`: `out[r, c] = SiTU(gate[r, c]; gate_beta) * Softcap(up[r, c]; up_beta)`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes, non-positive betas, or undersized
    /// buffers.
    pub fn situ_glu(
        &self,
        enc: &mut B::Batch,
        gate_up: B::View<'_>,
        out: B::View<'_>,
        params: SituGluParams,
        is_f32: bool,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::situ_glu";
        if params.num_rows == 0
            || params.inter_dim == 0
            || !params.gate_beta.is_finite()
            || params.gate_beta <= 0.0
            || !params.up_beta.is_finite()
            || params.up_beta <= 0.0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: format!("invalid SituGluParams {params:?}"),
            });
        }
        let elem = if is_f32 { 4 } else { 2 };
        let out_need = checked_mul3(
            K_NAME,
            params.num_rows as usize,
            params.inter_dim as usize,
            elem,
        )?;
        let in_need = checked_mul2(K_NAME, out_need, 2)?;
        check_len(K_NAME, "gate_up", gate_up.len_bytes(), in_need)?;
        check_len(K_NAME, "out", out.len_bytes(), out_need)?;
        let kernel = if is_f32 {
            &self.situ_glu_f32
        } else {
            &self.situ_glu_bf16
        };
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, gate_up)?;
        enc.set_buffer(1, out)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads(
            (params.inter_dim as usize, params.num_rows as usize, 1),
            (64.min(params.inter_dim as usize), 1, 1),
        )
    }

    /// Encodes elementwise `y = beta * tanh(x / beta)`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on zero count, non-positive beta, or undersized
    /// buffers.
    pub fn softcap(
        &self,
        enc: &mut B::Batch,
        x: B::View<'_>,
        y: B::View<'_>,
        count: usize,
        beta: f32,
        is_f32: bool,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::softcap";
        if count == 0 || !beta.is_finite() || beta <= 0.0 {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: format!("invalid count={count}, beta={beta}"),
            });
        }
        let elem = if is_f32 { 4 } else { 2 };
        let need = checked_mul2(K_NAME, count, elem)?;
        check_len(K_NAME, "x", x.len_bytes(), need)?;
        check_len(K_NAME, "y", y.len_bytes(), need)?;
        let params = SoftcapParams {
            count: to_u32(K_NAME, count)?,
            beta,
            pad0: 0,
            pad1: 0,
        };
        let kernel = if is_f32 {
            &self.softcap_f32
        } else {
            &self.softcap_bf16
        };
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threads((count, 1, 1), (256.min(count), 1, 1))
    }

    /// Encodes per-head `Scaled L2-Clip + optional Log-Scale` over `[T, H, D_h]`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions, non-positive thresholds/floor,
    /// or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_l2_clip_log_scale(
        &self,
        enc: &mut B::Batch,
        x: B::View<'_>,
        scale: Option<B::View<'_>>,
        pos_ids_u32: Option<B::View<'_>>,
        y: B::View<'_>,
        params: QkL2ClipLogScaleParams,
        is_f32: bool,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::qk_l2_clip_log_scale";
        if params.num_tokens == 0
            || params.n_heads == 0
            || params.head_dim == 0
            || !params.threshold.is_finite()
            || params.threshold <= 0.0
            || !params.eps.is_finite()
            || params.eps <= 0.0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: format!("invalid QkL2ClipLogScaleParams {params:?}"),
            });
        }
        if (params.has_scale != 0) != scale.is_some() {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: "has_scale flag must match scale Option".to_owned(),
            });
        }
        if (params.has_log_scale != 0) != pos_ids_u32.is_some() {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: "has_log_scale flag must match pos_ids_u32 Option".to_owned(),
            });
        }
        if params.has_log_scale != 0
            && (!params.log_floor.is_finite()
                || params.log_floor <= 0.0
                || !params.log_alpha.is_finite()
                || params.log_alpha < 0.0)
        {
            return Err(BackendError::InvalidArgs {
                kernel: K_NAME,
                reason: format!(
                    "invalid log scaling floor={}, alpha={}",
                    params.log_floor, params.log_alpha
                ),
            });
        }
        let elem = if is_f32 { 4 } else { 2 };
        let head_elems = checked_mul2(K_NAME, params.n_heads as usize, params.head_dim as usize)?;
        let need_xy = checked_mul3(K_NAME, params.num_tokens as usize, head_elems, elem)?;
        check_len(K_NAME, "x", x.len_bytes(), need_xy)?;
        check_len(K_NAME, "y", y.len_bytes(), need_xy)?;
        if let Some(s) = scale {
            check_len(
                K_NAME,
                "scale",
                s.len_bytes(),
                checked_mul2(K_NAME, head_elems, elem)?,
            )?;
        }
        if let Some(p) = pos_ids_u32 {
            check_len(
                K_NAME,
                "pos_ids_u32",
                p.len_bytes(),
                checked_mul2(K_NAME, params.num_tokens as usize, 4)?,
            )?;
        }

        let kernel = if is_f32 {
            &self.qk_l2_clip_log_scale_f32
        } else {
            &self.qk_l2_clip_log_scale_bf16
        };
        let scale_view = match scale {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_buf.view()),
        };
        let pos_view = match pos_ids_u32 {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_buf.view()),
        };
        enc.set_kernel(kernel)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, scale_view)?;
        enc.set_buffer(2, pos_view)?;
        enc.set_buffer(3, y)?;
        enc.set_bytes(4, &params)?;
        enc.dispatch_threadgroups(
            (params.n_heads as usize, params.num_tokens as usize, 1),
            (32, 1, 1),
        )
    }
}

pub(crate) fn validate_moe_params(
    kernel: &'static str,
    p: &NvfpMoeParams,
    k_align: u32,
    check_denom: bool,
) -> Result<()> {
    if p.num_tokens == 0
        || p.top_k == 0
        || p.num_experts == 0
        || p.hidden_dim == 0
        || p.inter_dim == 0
        || !p.hidden_dim.is_multiple_of(k_align)
        || !p.inter_dim.is_multiple_of(k_align)
        || !p.gate_softcap.is_finite()
        || p.gate_softcap <= 0.0
        || !p.up_softcap.is_finite()
        || p.up_softcap <= 0.0
    {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("invalid NvfpMoeParams {p:?} (k_align={k_align})"),
        });
    }
    if check_denom && (!p.outer_denom.is_finite() || p.outer_denom <= 0.0) {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("invalid outer_denom {}", p.outer_denom),
        });
    }
    Ok(())
}

pub(crate) fn checked_mul2(kernel: &'static str, a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| BackendError::InvalidArgs {
        kernel,
        reason: format!("size overflow {a} * {b}"),
    })
}

pub(crate) fn checked_mul3(kernel: &'static str, a: usize, b: usize, c: usize) -> Result<usize> {
    checked_mul2(kernel, a, b)?
        .checked_mul(c)
        .ok_or_else(|| BackendError::InvalidArgs {
            kernel,
            reason: format!("size overflow {a} * {b} * {c}"),
        })
}

fn check_len(kernel: &'static str, name: &str, got: usize, need: usize) -> Result<()> {
    if got < need {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` too small: {got} < {need} bytes"),
        });
    }
    Ok(())
}

fn to_u32(kernel: &'static str, v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| BackendError::InvalidArgs {
        kernel,
        reason: format!("dimension {v} exceeds u32::MAX"),
    })
}

#[cfg(test)]
mod abi_tests {
    use std::mem::{align_of, offset_of, size_of};

    use super::*;

    #[test]
    fn test_should_pin_repr_c_uniform_struct_abi_layouts() {
        assert_eq!(size_of::<Nvfp4MatParams>(), 16);
        assert_eq!(align_of::<Nvfp4MatParams>(), 4);
        assert_eq!(offset_of!(Nvfp4MatParams, outer_scale), 12);

        assert_eq!(size_of::<Mxfp8MatParams>(), 16);
        assert_eq!(align_of::<Mxfp8MatParams>(), 4);
        assert_eq!(offset_of!(Mxfp8MatParams, pad), 12);

        assert_eq!(size_of::<NvfpMoeParams>(), 32);
        assert_eq!(align_of::<NvfpMoeParams>(), 4);
        assert_eq!(offset_of!(NvfpMoeParams, outer_denom), 24);
        assert_eq!(offset_of!(NvfpMoeParams, num_experts), 28);

        assert_eq!(size_of::<SituGluParams>(), 16);
        assert_eq!(align_of::<SituGluParams>(), 4);
        assert_eq!(offset_of!(SituGluParams, up_beta), 12);

        assert_eq!(size_of::<SoftcapParams>(), 16);
        assert_eq!(align_of::<SoftcapParams>(), 4);
        assert_eq!(offset_of!(SoftcapParams, beta), 4);

        assert_eq!(size_of::<QkL2ClipLogScaleParams>(), 40);
        assert_eq!(align_of::<QkL2ClipLogScaleParams>(), 4);
        assert_eq!(offset_of!(QkL2ClipLogScaleParams, log_alpha), 32);
        assert_eq!(offset_of!(QkL2ClipLogScaleParams, pad), 36);
    }
}
