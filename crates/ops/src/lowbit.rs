//! Shared cross-model Block-Hadamard orthogonal rotation (`block_hadamard_ortho_rot`) and
//! open-source Apache-2.0 2-bit / ternary + EoRA low-bit GPU kernels and CPU quantizer
//! (`clade:DES-525` §5.2, `clade:PLAN-121` Phase 4.2).
#![forbid(unsafe_code)]

use std::fmt;

use half::{bf16, f16};
use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, DeviceView, KernelEncoder, KernelLibrary,
    Placement, Result,
};

use crate::kv_rot::fwht_f32_inplace;

/// Valid Block-Hadamard block sizes (power of two in `16..=256`).
#[inline]
#[must_use]
pub const fn is_valid_hadamard_block_size(block_size: usize) -> bool {
    block_size >= 16 && block_size <= 256 && block_size.is_power_of_two()
}

/// 2-bit open-source quantization lattice mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LowBitMode {
    /// Asymmetric 4-level 2-bit (`q in {0, 1, 2, 3}`, `w = q * scale + zero`).
    Q2Asymmetric,
    /// Symmetric 3-level ternary (`{-s, 0, +s}` encoded as `q in {0, 1, 2}` with `zero = -s`).
    Ternary,
}

/// `#[repr(C)]` parameters for `tensa_block_hadamard_ortho_rot_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockHadamardParams {
    /// Number of rows to transform.
    pub num_rows: u32,
    /// Row width `dim` (multiple of `block_size`).
    pub dim: u32,
    /// Hadamard block size (`16 | 32 | 64 | 128 | 256`).
    pub block_size: u32,
    /// Rademacher diagonal sign seed (`0` = plain FWHT; non-zero = seeded orthogonal `H * D`).
    pub sign_seed: u32,
    /// Direction (`0` = forward `H * (D * x)`, `1` = inverse `D * (H * x)`).
    pub inverse: u32,
    /// Alignment padding.
    pub pad0: u32,
    /// Alignment padding.
    pub pad1: u32,
    /// Alignment padding.
    pub pad2: u32,
}

/// `#[repr(C)]` parameters for `tensa_eora_proj_a_bf16` and `tensa_q2_eora_mat_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Q2EoraMatParams {
    /// Batch rows `M`.
    pub m: u32,
    /// Output features `N`.
    pub n: u32,
    /// Input features `K` (multiple of `group_size`).
    pub k: u32,
    /// Group size for `(scale, zero)` FP16 metadata (`>= 4`, multiple of `4`).
    pub group_size: u32,
    /// Optional EoRA low-rank adapter rank (`0` disables EoRA).
    pub eora_rank: u32,
    /// Output dtype (`0` = BF16, `1` = FP32).
    pub out_is_f32: u32,
    /// Alignment padding.
    pub pad0: u32,
    /// Alignment padding.
    pub pad1: u32,
}

/// `#[repr(C)]` parameters for `tensa_moe_eora_proj_a_bf16`, `tensa_moe_q2_eora_gate_up_bf16`,
/// and `tensa_moe_q2_eora_down_f32`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Q2EoraMoeParams {
    /// Token count `T`.
    pub num_tokens: u32,
    /// Active experts per token `top_k`.
    pub top_k: u32,
    /// Total routed experts `E`.
    pub num_experts: u32,
    /// Output width (`inter_dim` for gate_up; `hidden_dim` for down).
    pub out_dim: u32,
    /// Input width (`hidden_dim` for gate_up; `inter_dim` for down).
    pub in_dim: u32,
    /// Quantization group size (`>= 4`, multiple of `4`, divides `in_dim`).
    pub group_size: u32,
    /// Optional EoRA low-rank adapter rank (`0` disables EoRA).
    pub eora_rank: u32,
    /// Mode (`0` = gate_up, `1` = down).
    pub mode: u32,
    /// SiTU gate softcap ceiling (`4.0` in Inkling-2; `<= 0` disables softcap).
    pub gate_softcap: f32,
    /// Up softcap ceiling (`25.0` in Inkling-2; `<= 0` disables softcap).
    pub up_softcap: f32,
    /// Alignment padding.
    pub pad0: u32,
    /// Alignment padding.
    pub pad1: u32,
}

fn check_len<V: DeviceView>(
    kernel: &'static str,
    name: &'static str,
    view: &V,
    min_bytes: usize,
) -> Result<()> {
    let actual = view.len_bytes();
    if actual < min_bytes {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` too small: {actual} < required {min_bytes} bytes"),
        });
    }
    Ok(())
}

fn checked_bytes(kernel: &'static str, elems: &[usize], elem_bytes: usize) -> Result<usize> {
    let mut acc = elem_bytes;
    for &e in elems {
        acc = acc
            .checked_mul(e)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: "buffer byte length overflow".to_owned(),
            })?;
    }
    Ok(acc)
}

/// Pre-compiled shared Block-Hadamard + 2-bit/ternary EoRA compute pipelines.
pub struct SharedLowBitOps<B: Backend> {
    block_hadamard_ortho_rot_bf16: B::Kernel,
    eora_proj_a_bf16: B::Kernel,
    q2_eora_mat_bf16: B::Kernel,
    moe_eora_proj_a_bf16: B::Kernel,
    moe_q2_eora_gate_up_bf16: B::Kernel,
    moe_q2_eora_down_f32: B::Kernel,
    dummy_buf: B::Buffer,
}

impl<B: Backend> fmt::Debug for SharedLowBitOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedLowBitOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedLowBitOps<B> {
    /// Looks up all Block-Hadamard & 2-bit/EoRA kernels from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates missing-kernel or dummy allocation errors.
    pub fn from_library(dev: &B, lib: &B::Library) -> Result<Self> {
        Ok(Self {
            block_hadamard_ortho_rot_bf16: lib.kernel("tensa_block_hadamard_ortho_rot_bf16")?,
            eora_proj_a_bf16: lib.kernel("tensa_eora_proj_a_bf16")?,
            q2_eora_mat_bf16: lib.kernel("tensa_q2_eora_mat_bf16")?,
            moe_eora_proj_a_bf16: lib.kernel("tensa_moe_eora_proj_a_bf16")?,
            moe_q2_eora_gate_up_bf16: lib.kernel("tensa_moe_q2_eora_gate_up_bf16")?,
            moe_q2_eora_down_f32: lib.kernel("tensa_moe_q2_eora_down_f32")?,
            dummy_buf: dev.alloc_zeroed_buffer(64, Placement::Device)?,
        })
    }

    /// Encodes seeded Block-Hadamard orthogonal rotation on `[num_rows, dim]` BF16 tensors.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions or undersized buffers.
    pub fn block_hadamard_ortho_rot_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        y_bf16: B::View<'_>,
        params: BlockHadamardParams,
    ) -> Result<()> {
        const K: &str = "SharedLowBitOps::block_hadamard_ortho_rot_bf16";
        let rows = params.num_rows as usize;
        let dim = params.dim as usize;
        let bs = params.block_size as usize;
        if rows == 0 || dim == 0 || !is_valid_hadamard_block_size(bs) || !dim.is_multiple_of(bs) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid block_hadamard params: rows={rows}, dim={dim}, B={bs}"),
            });
        }
        let bytes = checked_bytes(K, &[rows, dim], 2)?;
        check_len(K, "x_bf16", &x_bf16, bytes)?;
        check_len(K, "y_bf16", &y_bf16, bytes)?;
        let num_blocks = dim / bs;
        enc.set_kernel(&self.block_hadamard_ortho_rot_bf16)?;
        enc.set_buffer(0, x_bf16)?;
        enc.set_buffer(1, y_bf16)?;
        enc.set_bytes(2, &params)?;
        enc.dispatch_threadgroups((num_blocks, rows, 1), (32, 1, 1))
    }

    /// Encodes dense 2-bit/ternary + optional EoRA matrix multiply (`[M, K] BF16 -> [M, N]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn q2_eora_mat_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w_q2: B::View<'_>,
        w_scales_f16: B::View<'_>,
        w_zeros_f16: B::View<'_>,
        eora_a_bf16: Option<B::View<'_>>,
        eora_b_bf16: Option<B::View<'_>>,
        eora_tmp_f32: Option<B::View<'_>>,
        out_buf: B::View<'_>,
        params: Q2EoraMatParams,
    ) -> Result<()> {
        const K: &str = "SharedLowBitOps::q2_eora_mat_bf16";
        let (m, n, k, gs, r) = (
            params.m as usize,
            params.n as usize,
            params.k as usize,
            params.group_size as usize,
            params.eora_rank as usize,
        );
        if m == 0 || n == 0 || k == 0 || gs < 4 || !gs.is_multiple_of(4) || !k.is_multiple_of(gs) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid q2_eora_mat params: M={m}, N={n}, K={k}, gs={gs}"),
            });
        }
        let num_groups = k / gs;
        check_len(K, "x_bf16", &x_bf16, checked_bytes(K, &[m, k], 2)?)?;
        check_len(K, "w_q2", &w_q2, checked_bytes(K, &[n, k / 4], 1)?)?;
        check_len(
            K,
            "w_scales_f16",
            &w_scales_f16,
            checked_bytes(K, &[n, num_groups], 2)?,
        )?;
        check_len(
            K,
            "w_zeros_f16",
            &w_zeros_f16,
            checked_bytes(K, &[n, num_groups], 2)?,
        )?;
        let out_elem = if params.out_is_f32 != 0 { 4 } else { 2 };
        check_len(K, "out_buf", &out_buf, checked_bytes(K, &[m, n], out_elem)?)?;

        if r > 0 {
            let a = eora_a_bf16.ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "eora_rank > 0 requires eora_a_bf16".to_owned(),
            })?;
            let b = eora_b_bf16.ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "eora_rank > 0 requires eora_b_bf16".to_owned(),
            })?;
            let tmp = eora_tmp_f32.ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "eora_rank > 0 requires eora_tmp_f32".to_owned(),
            })?;
            check_len(K, "eora_a_bf16", &a, checked_bytes(K, &[r, k], 2)?)?;
            check_len(K, "eora_b_bf16", &b, checked_bytes(K, &[n, r], 2)?)?;
            check_len(K, "eora_tmp_f32", &tmp, checked_bytes(K, &[m, r], 4)?)?;
            enc.set_kernel(&self.eora_proj_a_bf16)?;
            enc.set_buffer(0, B::reborrow(x_bf16))?;
            enc.set_buffer(1, a)?;
            enc.set_buffer(2, B::reborrow(tmp))?;
            enc.set_bytes(3, &params)?;
            enc.dispatch_threadgroups((r, m, 1), (32, 1, 1))?;

            enc.set_kernel(&self.q2_eora_mat_bf16)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_q2)?;
            enc.set_buffer(2, w_scales_f16)?;
            enc.set_buffer(3, w_zeros_f16)?;
            enc.set_buffer(4, tmp)?;
            enc.set_buffer(5, b)?;
        } else {
            enc.set_kernel(&self.q2_eora_mat_bf16)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w_q2)?;
            enc.set_buffer(2, w_scales_f16)?;
            enc.set_buffer(3, w_zeros_f16)?;
            enc.set_buffer(4, self.dummy_buf.view())?;
            enc.set_buffer(5, self.dummy_buf.view())?;
        }
        if params.out_is_f32 != 0 {
            enc.set_buffer(6, self.dummy_buf.view())?;
            enc.set_buffer(7, out_buf)?;
        } else {
            enc.set_buffer(6, out_buf)?;
            enc.set_buffer(7, self.dummy_buf.view())?;
        }
        enc.set_bytes(8, &params)?;
        enc.dispatch_threadgroups((n, m, 1), (32, 1, 1))
    }

    /// Encodes fused 2-bit/ternary + optional EoRA MoE `gate_up + SiTU-GLU` (`[T, D] -> [T, K,
    /// I]`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_q2_eora_gate_up_bf16(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        w13_q2: B::View<'_>,
        w13_scales_f16: B::View<'_>,
        w13_zeros_f16: B::View<'_>,
        eora_a_bf16: Option<B::View<'_>>,
        eora_b_bf16: Option<B::View<'_>>,
        eora_tmp_f32: Option<B::View<'_>>,
        inter_bf16: B::View<'_>,
        mut params: Q2EoraMoeParams,
    ) -> Result<()> {
        const K: &str = "SharedLowBitOps::moe_q2_eora_gate_up_bf16";
        params.mode = 0;
        let (t, tk, ne, inter, d, gs, r) = (
            params.num_tokens as usize,
            params.top_k as usize,
            params.num_experts as usize,
            params.out_dim as usize,
            params.in_dim as usize,
            params.group_size as usize,
            params.eora_rank as usize,
        );
        if t == 0
            || tk == 0
            || ne == 0
            || inter == 0
            || d == 0
            || gs < 4
            || !gs.is_multiple_of(4)
            || !d.is_multiple_of(gs)
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "invalid moe gate_up params: T={t}, tk={tk}, E={ne}, I={inter}, D={d}, gs={gs}"
                ),
            });
        }
        let two_inter = inter
            .checked_mul(2)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "2 * inter_dim overflow".to_owned(),
            })?;
        let ng = d / gs;
        check_len(K, "x_bf16", &x_bf16, checked_bytes(K, &[t, d], 2)?)?;
        check_len(
            K,
            "topk_idx_u32",
            &topk_idx_u32,
            checked_bytes(K, &[t, tk], 4)?,
        )?;
        check_len(
            K,
            "w13_q2",
            &w13_q2,
            checked_bytes(K, &[ne, two_inter, d / 4], 1)?,
        )?;
        check_len(
            K,
            "w13_scales_f16",
            &w13_scales_f16,
            checked_bytes(K, &[ne, two_inter, ng], 2)?,
        )?;
        check_len(
            K,
            "w13_zeros_f16",
            &w13_zeros_f16,
            checked_bytes(K, &[ne, two_inter, ng], 2)?,
        )?;
        check_len(
            K,
            "inter_bf16",
            &inter_bf16,
            checked_bytes(K, &[t, tk, inter], 2)?,
        )?;

        if r > 0 {
            let a = eora_a_bf16.ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "eora_rank > 0 requires eora_a_bf16".to_owned(),
            })?;
            let b = eora_b_bf16.ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "eora_rank > 0 requires eora_b_bf16".to_owned(),
            })?;
            let tmp = eora_tmp_f32.ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "eora_rank > 0 requires eora_tmp_f32".to_owned(),
            })?;
            check_len(K, "eora_a_bf16", &a, checked_bytes(K, &[ne, r, d], 2)?)?;
            check_len(
                K,
                "eora_b_bf16",
                &b,
                checked_bytes(K, &[ne, two_inter, r], 2)?,
            )?;
            check_len(K, "eora_tmp_f32", &tmp, checked_bytes(K, &[t, tk, r], 4)?)?;
            enc.set_kernel(&self.moe_eora_proj_a_bf16)?;
            enc.set_buffer(0, B::reborrow(x_bf16))?;
            enc.set_buffer(1, B::reborrow(topk_idx_u32))?;
            enc.set_buffer(2, a)?;
            enc.set_buffer(3, B::reborrow(tmp))?;
            enc.set_bytes(4, &params)?;
            enc.dispatch_threadgroups((r, tk, t), (32, 1, 1))?;
            enc.barrier()?;

            enc.set_kernel(&self.moe_q2_eora_gate_up_bf16)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, topk_idx_u32)?;
            enc.set_buffer(2, w13_q2)?;
            enc.set_buffer(3, w13_scales_f16)?;
            enc.set_buffer(4, w13_zeros_f16)?;
            enc.set_buffer(5, tmp)?;
            enc.set_buffer(6, b)?;
        } else {
            enc.set_kernel(&self.moe_q2_eora_gate_up_bf16)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, topk_idx_u32)?;
            enc.set_buffer(2, w13_q2)?;
            enc.set_buffer(3, w13_scales_f16)?;
            enc.set_buffer(4, w13_zeros_f16)?;
            enc.set_buffer(5, self.dummy_buf.view())?;
            enc.set_buffer(6, self.dummy_buf.view())?;
        }
        enc.set_buffer(7, inter_bf16)?;
        enc.set_bytes(8, &params)?;
        enc.dispatch_threadgroups((inter, tk, t), (32, 1, 1))
    }

    /// Encodes fused 2-bit/ternary + optional EoRA MoE `down + weighted combine` (`[T, K, I] -> [T,
    /// D] F32`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid dimensions or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_q2_eora_down_f32(
        &self,
        enc: &mut B::Batch,
        inter_bf16: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        w2_q2: B::View<'_>,
        w2_scales_f16: B::View<'_>,
        w2_zeros_f16: B::View<'_>,
        eora_a_bf16: Option<B::View<'_>>,
        eora_b_bf16: Option<B::View<'_>>,
        eora_tmp_f32: Option<B::View<'_>>,
        out_f32: B::View<'_>,
        mut params: Q2EoraMoeParams,
    ) -> Result<()> {
        const K: &str = "SharedLowBitOps::moe_q2_eora_down_f32";
        params.mode = 1;
        let (t, tk, ne, d, inter, gs, r) = (
            params.num_tokens as usize,
            params.top_k as usize,
            params.num_experts as usize,
            params.out_dim as usize,
            params.in_dim as usize,
            params.group_size as usize,
            params.eora_rank as usize,
        );
        if t == 0
            || tk == 0
            || ne == 0
            || d == 0
            || inter == 0
            || gs < 4
            || !gs.is_multiple_of(4)
            || !inter.is_multiple_of(gs)
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "invalid moe down params: T={t}, tk={tk}, E={ne}, D={d}, I={inter}, gs={gs}"
                ),
            });
        }
        let ng = inter / gs;
        check_len(
            K,
            "inter_bf16",
            &inter_bf16,
            checked_bytes(K, &[t, tk, inter], 2)?,
        )?;
        check_len(
            K,
            "topk_idx_u32",
            &topk_idx_u32,
            checked_bytes(K, &[t, tk], 4)?,
        )?;
        check_len(K, "topk_w_f32", &topk_w_f32, checked_bytes(K, &[t, tk], 4)?)?;
        check_len(
            K,
            "w2_q2",
            &w2_q2,
            checked_bytes(K, &[ne, d, inter / 4], 1)?,
        )?;
        check_len(
            K,
            "w2_scales_f16",
            &w2_scales_f16,
            checked_bytes(K, &[ne, d, ng], 2)?,
        )?;
        check_len(
            K,
            "w2_zeros_f16",
            &w2_zeros_f16,
            checked_bytes(K, &[ne, d, ng], 2)?,
        )?;
        check_len(K, "out_f32", &out_f32, checked_bytes(K, &[t, d], 4)?)?;

        if r > 0 {
            let a = eora_a_bf16.ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "eora_rank > 0 requires eora_a_bf16".to_owned(),
            })?;
            let b = eora_b_bf16.ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "eora_rank > 0 requires eora_b_bf16".to_owned(),
            })?;
            let tmp = eora_tmp_f32.ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "eora_rank > 0 requires eora_tmp_f32".to_owned(),
            })?;
            check_len(K, "eora_a_bf16", &a, checked_bytes(K, &[ne, r, inter], 2)?)?;
            check_len(K, "eora_b_bf16", &b, checked_bytes(K, &[ne, d, r], 2)?)?;
            check_len(K, "eora_tmp_f32", &tmp, checked_bytes(K, &[t, tk, r], 4)?)?;
            enc.set_kernel(&self.moe_eora_proj_a_bf16)?;
            enc.set_buffer(0, B::reborrow(inter_bf16))?;
            enc.set_buffer(1, B::reborrow(topk_idx_u32))?;
            enc.set_buffer(2, a)?;
            enc.set_buffer(3, B::reborrow(tmp))?;
            enc.set_bytes(4, &params)?;
            enc.dispatch_threadgroups((r, tk, t), (32, 1, 1))?;
            enc.barrier()?;

            enc.set_kernel(&self.moe_q2_eora_down_f32)?;
            enc.set_buffer(0, inter_bf16)?;
            enc.set_buffer(1, topk_idx_u32)?;
            enc.set_buffer(2, topk_w_f32)?;
            enc.set_buffer(3, w2_q2)?;
            enc.set_buffer(4, w2_scales_f16)?;
            enc.set_buffer(5, w2_zeros_f16)?;
            enc.set_buffer(6, tmp)?;
            enc.set_buffer(7, b)?;
        } else {
            enc.set_kernel(&self.moe_q2_eora_down_f32)?;
            enc.set_buffer(0, inter_bf16)?;
            enc.set_buffer(1, topk_idx_u32)?;
            enc.set_buffer(2, topk_w_f32)?;
            enc.set_buffer(3, w2_q2)?;
            enc.set_buffer(4, w2_scales_f16)?;
            enc.set_buffer(5, w2_zeros_f16)?;
            enc.set_buffer(6, self.dummy_buf.view())?;
            enc.set_buffer(7, self.dummy_buf.view())?;
        }
        enc.set_buffer(8, out_f32)?;
        enc.set_bytes(9, &params)?;
        enc.dispatch_threadgroups((d, t, 1), (32, 1, 1))
    }
}

// ============================================================================
// Pure-Rust CPU Reference Rotation, 2-bit / Ternary Quantizer & EoRA Solver
// ============================================================================

/// Deterministic splitmix32 Rademacher sign matching `lowbit_rademacher_sign` on Metal & CUDA.
#[inline]
#[must_use]
pub fn rademacher_sign(seed: u32, blk: u32, idx: u32) -> f32 {
    let mut x = seed ^ blk.wrapping_mul(0x9E37_79B9) ^ idx.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    if (x & 1) == 0 { 1.0 } else { -1.0 }
}

/// In-place CPU Block-Hadamard orthogonal rotation (`forward`: `H * (D * x)`, `inverse`: `D * (H *
/// x)`).
pub fn block_hadamard_ortho_rot_f32_inplace(
    row: &mut [f32],
    block_size: usize,
    sign_seed: u32,
    inverse: bool,
) {
    if !is_valid_hadamard_block_size(block_size) || !row.len().is_multiple_of(block_size) {
        return;
    }
    let num_blocks = row.len() / block_size;
    for blk in 0..num_blocks {
        let base = blk * block_size;
        let Some(slice) = row.get_mut(base..base + block_size) else {
            continue;
        };
        if sign_seed != 0 && !inverse {
            for (d, v) in slice.iter_mut().enumerate() {
                *v *= rademacher_sign(sign_seed, blk as u32, d as u32);
            }
        }
        fwht_f32_inplace(slice);
        if sign_seed != 0 && inverse {
            for (d, v) in slice.iter_mut().enumerate() {
                *v *= rademacher_sign(sign_seed, blk as u32, d as u32);
            }
        }
    }
}

/// CPU quantized 2-bit/ternary weight matrix with optional EoRA low-rank residual factors.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Q2EoraQuantizedMatrix {
    /// Packed 2-bit codes (`[N, K / 4]`).
    pub w_q2: Vec<u8>,
    /// FP16 raw bits scales (`[N, K / group_size]`).
    pub w_scales_f16: Vec<u16>,
    /// FP16 raw bits zeros (`[N, K / group_size]`).
    pub w_zeros_f16: Vec<u16>,
    /// Optional BF16 raw bits EoRA A factor (`[rank, K]`).
    pub eora_a_bf16: Vec<u16>,
    /// Optional BF16 raw bits EoRA B factor (`[N, rank]`).
    pub eora_b_bf16: Vec<u16>,
    /// Output rows `N`.
    pub n: usize,
    /// Input cols `K`.
    pub k: usize,
    /// Group size.
    pub group_size: usize,
    /// Effective EoRA rank (`<= min(n, k)`).
    pub eora_rank: usize,
}

/// Quantizes an FP32 row-major weight matrix `W[N, K]` using optional Block-Hadamard orthogonal
/// rotation + 2-bit asymmetric or symmetric ternary quantization + deterministic randomized
/// subspace EoRA rank-`r` residual approximation (`#![forbid(unsafe_code)]`).
///
/// # Errors
///
/// Returns [`BackendError::InvalidArgs`] on mismatched dimensions or invalid group/block sizes.
#[allow(clippy::too_many_arguments)]
pub fn quantize_matrix_q2_eora_cpu(
    weights_f32: &[f32],
    n: usize,
    k: usize,
    mode: LowBitMode,
    group_size: usize,
    hadamard_block_size: usize,
    hadamard_seed: u32,
    eora_rank: usize,
) -> Result<Q2EoraQuantizedMatrix> {
    const K: &str = "quantize_matrix_q2_eora_cpu";
    if n == 0
        || k == 0
        || group_size < 4
        || !group_size.is_multiple_of(4)
        || !k.is_multiple_of(group_size)
        || weights_f32.len() != n.saturating_mul(k)
    {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!(
                "invalid quantize shape: N={n}, K={k}, gs={group_size}, len={}",
                weights_f32.len()
            ),
        });
    }
    if hadamard_block_size > 0
        && (!is_valid_hadamard_block_size(hadamard_block_size)
            || !k.is_multiple_of(hadamard_block_size))
    {
        return Err(BackendError::InvalidArgs {
            kernel: K,
            reason: format!("invalid hadamard_block_size={hadamard_block_size} for K={k}"),
        });
    }

    let num_groups = k / group_size;
    let k_bytes = k / 4;
    let mut w_q2 = vec![0_u8; n * k_bytes];
    let mut w_scales_f16 = vec![0_u16; n * num_groups];
    let mut w_zeros_f16 = vec![0_u16; n * num_groups];
    let eff_rank = eora_rank.min(n).min(k);
    let mut residual = if eff_rank > 0 {
        vec![0.0_f32; n * k]
    } else {
        Vec::new()
    };

    let mut row_buf = vec![0.0_f32; k];
    for r_idx in 0..n {
        if let Some(src) = weights_f32.get(r_idx * k..(r_idx + 1) * k) {
            row_buf.copy_from_slice(src);
        }
        if hadamard_block_size > 0 {
            block_hadamard_ortho_rot_f32_inplace(
                &mut row_buf,
                hadamard_block_size,
                hadamard_seed,
                false,
            );
        }
        for g in 0..num_groups {
            let g_start = g * group_size;
            let Some(grp) = row_buf.get(g_start..g_start + group_size) else {
                continue;
            };
            let (sc_f16, zp_f16, max_code) = match mode {
                LowBitMode::Q2Asymmetric => {
                    let mut lo = f32::INFINITY;
                    let mut hi = f32::NEG_INFINITY;
                    for &v in grp {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                    let sc = f16::from_f32((hi - lo) / 3.0);
                    let zp = f16::from_f32(lo);
                    (sc, zp, 3.0_f32)
                }
                LowBitMode::Ternary => {
                    // Absmean threshold (BitNet b1.58): {-alpha, 0, +alpha} encoded as q in {0,1,2}
                    // with scale = alpha, zero = -alpha.
                    let sum_abs: f32 = grp.iter().map(|v| v.abs()).sum();
                    let alpha = (sum_abs / group_size as f32).max(1e-7);
                    let sc = f16::from_f32(alpha);
                    let zp = f16::from_f32(-sc.to_f32());
                    (sc, zp, 2.0_f32)
                }
            };
            let sc = sc_f16.to_f32();
            let zp = zp_f16.to_f32();
            let inv_sc = if sc > 1e-12 { 1.0 / sc } else { 0.0 };
            if let Some(dst_s) = w_scales_f16.get_mut(r_idx * num_groups + g) {
                *dst_s = sc_f16.to_bits();
            }
            if let Some(dst_z) = w_zeros_f16.get_mut(r_idx * num_groups + g) {
                *dst_z = zp_f16.to_bits();
            }

            let gs_bytes = group_size / 4;
            for b_i in 0..gs_bytes {
                let mut packed = 0_u8;
                for sub in 0..4 {
                    let col = g_start + b_i * 4 + sub;
                    let val = row_buf.get(col).copied().unwrap_or(0.0);
                    let q = ((val - zp) * inv_sc).round().clamp(0.0, max_code) as u8;
                    packed |= (q & 3) << (sub * 2);
                    if eff_rank > 0
                        && let Some(res_slot) = residual.get_mut(r_idx * k + col)
                    {
                        *res_slot = val - (f32::from(q) * sc + zp);
                    }
                }
                if let Some(dst_b) = w_q2.get_mut(r_idx * k_bytes + g * gs_bytes + b_i) {
                    *dst_b = packed;
                }
            }
        }
    }

    let (eora_a_bf16, eora_b_bf16) = if eff_rank > 0 {
        fit_eora_subspace(&residual, n, k, eff_rank)
    } else {
        (Vec::new(), Vec::new())
    };

    Ok(Q2EoraQuantizedMatrix {
        w_q2,
        w_scales_f16,
        w_zeros_f16,
        eora_a_bf16,
        eora_b_bf16,
        n,
        k,
        group_size,
        eora_rank: eff_rank,
    })
}

/// Deterministic 2-step randomized subspace iteration computing `B[N, r] @ A[r, K] ≈ R[N, K]`.
fn fit_eora_subspace(residual: &[f32], n: usize, k: usize, r: usize) -> (Vec<u16>, Vec<u16>) {
    // 1. Initialize orthonormal basis A[r, K] via deterministic Rademacher sketch Q = orth(R^T @
    //    Omega)
    let mut omega = vec![0.0_f32; n * r];
    for i in 0..n {
        for j in 0..r {
            if let Some(slot) = omega.get_mut(i * r + j) {
                *slot = rademacher_sign(0xE0A0_0032, i as u32, j as u32);
            }
        }
    }
    // A[r, K] = Omega^T [r, N] @ R [N, K]
    let mut a = vec![0.0_f32; r * k];
    for i in 0..n {
        let Some(r_row) = residual.get(i * k..(i + 1) * k) else {
            continue;
        };
        for j in 0..r {
            let w = omega.get(i * r + j).copied().unwrap_or(0.0);
            if let Some(a_row) = a.get_mut(j * k..(j + 1) * k) {
                for (dst, &rv) in a_row.iter_mut().zip(r_row.iter()) {
                    *dst += w * rv;
                }
            }
        }
    }
    orthonormalize_rows(&mut a, r, k);

    // 2. One power-iteration refinement: B = R @ A^T [N, r], then A = orth(B^T @ R) [r, K]
    let mut b = vec![0.0_f32; n * r];
    for i in 0..n {
        let Some(r_row) = residual.get(i * k..(i + 1) * k) else {
            continue;
        };
        for j in 0..r {
            let Some(a_row) = a.get(j * k..(j + 1) * k) else {
                continue;
            };
            let dot: f32 = r_row.iter().zip(a_row.iter()).map(|(x, y)| x * y).sum();
            if let Some(slot) = b.get_mut(i * r + j) {
                *slot = dot;
            }
        }
    }
    a.fill(0.0);
    for i in 0..n {
        let Some(r_row) = residual.get(i * k..(i + 1) * k) else {
            continue;
        };
        for j in 0..r {
            let bv = b.get(i * r + j).copied().unwrap_or(0.0);
            if let Some(a_row) = a.get_mut(j * k..(j + 1) * k) {
                for (dst, &rv) in a_row.iter_mut().zip(r_row.iter()) {
                    *dst += bv * rv;
                }
            }
        }
    }
    orthonormalize_rows(&mut a, r, k);

    // 3. Final exact least-squares projection onto orthonormal rows of A: B = R @ A^T
    for i in 0..n {
        let Some(r_row) = residual.get(i * k..(i + 1) * k) else {
            continue;
        };
        for j in 0..r {
            let Some(a_row) = a.get(j * k..(j + 1) * k) else {
                continue;
            };
            let dot: f32 = r_row.iter().zip(a_row.iter()).map(|(x, y)| x * y).sum();
            if let Some(slot) = b.get_mut(i * r + j) {
                *slot = dot;
            }
        }
    }

    let a_bf16: Vec<u16> = a.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    let b_bf16: Vec<u16> = b.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    (a_bf16, b_bf16)
}

fn orthonormalize_rows(mat: &mut [f32], rows: usize, cols: usize) {
    for i in 0..rows {
        for prev in 0..i {
            let mut dot = 0.0_f32;
            for c in 0..cols {
                let vi = mat.get(i * cols + c).copied().unwrap_or(0.0);
                let vp = mat.get(prev * cols + c).copied().unwrap_or(0.0);
                dot += vi * vp;
            }
            for c in 0..cols {
                let vp = mat.get(prev * cols + c).copied().unwrap_or(0.0);
                if let Some(slot) = mat.get_mut(i * cols + c) {
                    *slot -= dot * vp;
                }
            }
        }
        let mut norm_sq = 0.0_f32;
        for c in 0..cols {
            let vi = mat.get(i * cols + c).copied().unwrap_or(0.0);
            norm_sq += vi * vi;
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for c in 0..cols {
                if let Some(slot) = mat.get_mut(i * cols + c) {
                    *slot *= inv;
                }
            }
        } else {
            for c in 0..cols {
                if let Some(slot) = mat.get_mut(i * cols + c) {
                    *slot = 0.0;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::mem::{align_of, size_of};

    use super::*;

    #[test]
    fn test_should_pin_lowbit_abi_and_ortho_rotation_invariance() {
        assert_eq!(size_of::<BlockHadamardParams>(), 32);
        assert_eq!(align_of::<BlockHadamardParams>(), 4);
        assert_eq!(size_of::<Q2EoraMatParams>(), 32);
        assert_eq!(align_of::<Q2EoraMatParams>(), 4);
        assert_eq!(size_of::<Q2EoraMoeParams>(), 48);
        assert_eq!(align_of::<Q2EoraMoeParams>(), 4);

        let orig: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.13).sin() * 3.0).collect();
        let mut x = orig.clone();
        block_hadamard_ortho_rot_f32_inplace(&mut x, 64, 0xCAFE_BABE, false);
        // Norm preservation
        let n0: f32 = orig.iter().map(|v| v * v).sum();
        let n1: f32 = x.iter().map(|v| v * v).sum();
        assert!((n0 - n1).abs() < 1e-3);
        // Exact inverse
        block_hadamard_ortho_rot_f32_inplace(&mut x, 64, 0xCAFE_BABE, true);
        let max_err = orig
            .iter()
            .zip(x.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-5, "inverse block hadamard error {max_err}");
    }
}
