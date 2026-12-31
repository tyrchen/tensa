//! Uniform ABI parameter structs, weight views, Marlin NVFP4 repacking, and validation helpers
//! for [`super::SharedNvfpOps`].

use std::fmt;

use tensa_core::{Backend, BackendError, Result};

pub(super) const fn align_up_256(n: usize) -> usize {
    (n + 255) & !255
}

/// Minimum scratch buffer size in bytes required by
/// [`super::SharedNvfpOps::linear_nvfp4_w4a4_preq`] to store pre-quantized NVFP4 activations (`pk +
/// sf + row_scale`, 256-byte aligned).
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

pub(super) fn check_len(kernel: &'static str, name: &str, got: usize, need: usize) -> Result<()> {
    if got < need {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` too small: {got} < {need} bytes"),
        });
    }
    Ok(())
}

pub(super) fn to_u32(kernel: &'static str, v: usize) -> Result<u32> {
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
