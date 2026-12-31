//! SM80+ Marlin-style Zero-SMEM Register-Direct Quantized Tensor Core kernels (`marlin_ops.cu`):
//!
//! - GPU-side load-time weight repacking (~50 ms total for 35B on A100, zero extra VRAM)
//! - Dense Marlin GEMM (`qmm_marlin{16,32}_{4,8}b`, `BN=64, BK=64`, `cp.async` double-buffered
//!   `sA`, zero `sB` SMEM, deterministic Split-K)
//! - Fused `shared_gate_up + SwiGLU` Marlin (`qmm_marlin_swiglu{16,32}_{4,8}b`)
//! - Fused `hc_scale_silu + hc.up + hc_post_mix + inject` Marlin
//!   (`hc_up_post_mix_marlin{16,32}_{4,8}b`)
//! - Dynamic non-empty `BM=16` task queue + persistent Marlin MoE (`moe_build_marlin_tasks_native`,
//!   `moe_marlin_gate_up_swiglu_4b`, `moe_marlin_down_4b`).

mod dense;
mod moe;
mod repack;

use std::fmt;

use tensa_core::{Backend, DeviceBuffer, KernelLibrary, Placement, Result};

use crate::qwen4_backend::LaunchTuning;

/// Maximum number of `(tile_id, split)` FP32 accumulators backed by `marlin_partial`
/// (`2048 * 32 * 64 * 4 = 16 MiB`).
const MARLIN_SPLIT_K_MAX_TILE_SPLITS: usize = 2048;
/// Maximum number of output tiles tracked by `marlin_done` (`512` tiles, covering `S <= 192`).
const MARLIN_SPLIT_K_MAX_TILES: usize = 512;
/// Maximum number of MoE tasks stored in `moe_tasks` (`[0..1024]` TC tasks + `[1024..2048]`
/// small GEMV tasks -> `16 KiB` covering up to `S = 1024`).
const MARLIN_MOE_MAX_TASKS: usize = 2048;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MarlinRepackParams {
    n: u32,
    k: u32,
    g: u32,
    e: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MarlinGemmParams {
    m: u32,
    n: u32,
    k: u32,
    split_k: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MarlinHcUpParams {
    s: u32,
    hc: u32,
    d: u32,
    lowrank: u32,
    down_dim: u32,
    emit_inject: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MarlinMoeParams {
    s: u32,
    d: u32,
    i: u32,
    e: u32,
    top_k: u32,
    grid_x: u32,
}

/// Owned Marlin-repacked 4-bit or 8-bit linear (or 3-D expert) weight in device memory.
///
/// Layout:
/// - `w_marlin`: `[E, ceil(N / tile_n), K / 64, 32 lanes]` of `uint4` (`4-bit`) or `2 * uint4`
///   (`8-bit`), where `tile_n = 16` for standard linear / MoE down and `tile_n = 8` paired
///   `(gate[8], up[8])` for fused `gate_up`.
/// - `sb_marlin`: `[E, ceil(N / tile_n), K / 64, 16]` of `u32` packing `(scale_bf16 | bias_bf16 <<
///   16)`.
#[derive(Debug)]
pub struct MarlinWeight<B: Backend> {
    /// Repacked quantized weight tiles (`128-bit` aligned per lane).
    pub w_marlin: B::Buffer,
    /// Repacked interleaved `(scale_bf16, bias_bf16)` `u32` pairs.
    pub sb_marlin: B::Buffer,
    /// Logical output rows `N` (or `I` per half for paired `gate_up`).
    pub out_dim: u32,
    /// Input columns `K` (multiple of 64).
    pub in_dim: u32,
    /// Quantization bit-width (`4` or `8`).
    pub bits: u32,
    /// Number of experts (`1` for dense projections, `E` for MoE stacks).
    pub num_experts: u32,
}

/// Borrowed view of a [`MarlinWeight`] for kernel dispatch.
pub struct MarlinView<'a, B: Backend> {
    /// Repacked quantized weight tiles.
    pub w_marlin: B::View<'a>,
    /// Repacked interleaved `(scale, bias)` pairs.
    pub sb_marlin: B::View<'a>,
    /// Logical output rows `N` (or `I` for paired `gate_up`).
    pub out_dim: u32,
    /// Input columns `K`.
    pub in_dim: u32,
    /// Quantization bit-width (`4` or `8`).
    pub bits: u32,
}

impl<B: Backend> Clone for MarlinView<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for MarlinView<'_, B> {}

impl<B: Backend> fmt::Debug for MarlinView<'_, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MarlinView")
            .field("out_dim", &self.out_dim)
            .field("in_dim", &self.in_dim)
            .field("bits", &self.bits)
            .finish_non_exhaustive()
    }
}

impl<B: Backend> MarlinWeight<B> {
    /// Borrows this repacked weight as a zero-cost [`MarlinView`].
    #[must_use]
    pub fn as_view(&self) -> MarlinView<'_, B> {
        MarlinView {
            w_marlin: self.w_marlin.view(),
            sb_marlin: self.sb_marlin.view(),
            out_dim: self.out_dim,
            in_dim: self.in_dim,
            bits: self.bits,
        }
    }
}

/// SM80+ Marlin kernel bundle and shared Split-K / MoE task-queue scratch buffers.
#[derive(Debug)]
pub(crate) struct MarlinKernels<B: Backend> {
    repack_4b: B::Kernel,
    repack_6b_to_8b: B::Kernel,
    repack_8b: B::Kernel,
    repack_gu_4b: B::Kernel,
    repack_gu_8b: B::Kernel,
    gemm16_4b: B::Kernel,
    gemm32_4b: B::Kernel,
    gemm48_4b: B::Kernel,
    gemm16_8b: B::Kernel,
    gemm32_8b: B::Kernel,
    gemm_bn32_16_4b: B::Kernel,
    gemm_bn32_32_4b: B::Kernel,
    gemm_bn32_16_8b: B::Kernel,
    gemm_bn32_32_8b: B::Kernel,
    gemm_bn16_k4_4b: B::Kernel,
    gemm_bn16_k4_8b: B::Kernel,
    qmv_4b: B::Kernel,
    qmv_8b: B::Kernel,
    qmv_swiglu_4b: B::Kernel,
    qmv_swiglu_8b: B::Kernel,
    swiglu16_4b: B::Kernel,
    swiglu32_4b: B::Kernel,
    swiglu16_8b: B::Kernel,
    swiglu32_8b: B::Kernel,
    hc_up16_4b: B::Kernel,
    hc_up32_4b: B::Kernel,
    hc_up16_8b: B::Kernel,
    hc_up32_8b: B::Kernel,
    hc_up_gemv_4b: B::Kernel,
    hc_up_gemv_8b: B::Kernel,
    hc_inject_norm_down_4b: B::Kernel,
    hc_inject_norm_down_8b: B::Kernel,
    moe_build_tasks: B::Kernel,
    moe_gate_up_4b: B::Kernel,
    moe_gate_up_small_4b: B::Kernel,
    moe_down_4b: B::Kernel,
    moe_down_f32_4b: B::Kernel,
    moe_down_small_f32_4b: B::Kernel,
    moe_seed_accum_f32: B::Kernel,
    moe_gemv_gate_up_4b: B::Kernel,
    moe_gemv_down_combine_4b: B::Kernel,
    partial: B::Buffer,
    done: B::Buffer,
    moe_tasks: B::Buffer,
    moe_tasks_meta: B::Buffer,
    sm_count: u32,
}

impl<B: Backend> MarlinKernels<B> {
    /// Loads all Marlin kernels and allocates the reusable Split-K & MoE task buffers when
    /// `tuning.marlin_sm80` is enabled.
    ///
    /// # Errors
    ///
    /// Propagates kernel lookup or allocation failures.
    pub(crate) fn load(dev: &B, lib: &B::Library, tuning: LaunchTuning) -> Result<Option<Self>> {
        if !tuning.marlin_sm80 {
            return Ok(None);
        }
        let partial = dev.alloc_zeroed_buffer(
            MARLIN_SPLIT_K_MAX_TILE_SPLITS * 32 * 64 * 4,
            Placement::Device,
        )?;
        let done = dev.alloc_zeroed_buffer(MARLIN_SPLIT_K_MAX_TILES * 4, Placement::Device)?;
        let moe_tasks = dev.alloc_zeroed_buffer(MARLIN_MOE_MAX_TASKS * 8, Placement::Device)?;
        let moe_tasks_meta = dev.alloc_zeroed_buffer(16, Placement::Device)?;
        Ok(Some(Self {
            repack_4b: lib.kernel("marlin_repack_4b")?,
            repack_6b_to_8b: lib.kernel("marlin_repack_6b_to_8b")?,
            repack_8b: lib.kernel("marlin_repack_8b")?,
            repack_gu_4b: lib.kernel("marlin_repack_gate_up_4b")?,
            repack_gu_8b: lib.kernel("marlin_repack_gate_up_8b")?,
            gemm16_4b: lib.kernel("qmm_marlin16_4b")?,
            gemm32_4b: lib.kernel("qmm_marlin32_4b")?,
            gemm48_4b: lib.kernel("qmm_marlin48_4b")?,
            gemm16_8b: lib.kernel("qmm_marlin16_8b")?,
            gemm32_8b: lib.kernel("qmm_marlin32_8b")?,
            gemm_bn32_16_4b: lib.kernel("qmm_marlin_bn32_16_4b")?,
            gemm_bn32_32_4b: lib.kernel("qmm_marlin_bn32_32_4b")?,
            gemm_bn32_16_8b: lib.kernel("qmm_marlin_bn32_16_8b")?,
            gemm_bn32_32_8b: lib.kernel("qmm_marlin_bn32_32_8b")?,
            gemm_bn16_k4_4b: lib.kernel("qmm_marlin_bn16_k4_4b")?,
            gemm_bn16_k4_8b: lib.kernel("qmm_marlin_bn16_k4_8b")?,
            qmv_4b: lib.kernel("qmv_marlin_4b")?,
            qmv_8b: lib.kernel("qmv_marlin_8b")?,
            qmv_swiglu_4b: lib.kernel("qmv_marlin_swiglu_4b")?,
            qmv_swiglu_8b: lib.kernel("qmv_marlin_swiglu_8b")?,
            swiglu16_4b: lib.kernel("qmm_marlin_swiglu16_4b")?,
            swiglu32_4b: lib.kernel("qmm_marlin_swiglu32_4b")?,
            swiglu16_8b: lib.kernel("qmm_marlin_swiglu16_8b")?,
            swiglu32_8b: lib.kernel("qmm_marlin_swiglu32_8b")?,
            hc_up16_4b: lib.kernel("hc_up_post_mix_marlin16_4b")?,
            hc_up32_4b: lib.kernel("hc_up_post_mix_marlin32_4b")?,
            hc_up16_8b: lib.kernel("hc_up_post_mix_marlin16_8b")?,
            hc_up32_8b: lib.kernel("hc_up_post_mix_marlin32_8b")?,
            hc_up_gemv_4b: lib.kernel("hc_up_post_mix_marlin_gemv_4b")?,
            hc_up_gemv_8b: lib.kernel("hc_up_post_mix_marlin_gemv_8b")?,
            hc_inject_norm_down_4b: lib.kernel("hc_inject_norm_down_marlin_4b")?,
            hc_inject_norm_down_8b: lib.kernel("hc_inject_norm_down_marlin_8b")?,
            moe_build_tasks: lib.kernel("moe_build_marlin_tasks_native")?,
            moe_gate_up_4b: lib.kernel("moe_marlin_gate_up_swiglu_4b")?,
            moe_gate_up_small_4b: lib.kernel("moe_marlin_gate_up_small_4b")?,
            moe_down_4b: lib.kernel("moe_marlin_down_4b")?,
            moe_down_f32_4b: lib.kernel("moe_marlin_down_f32_4b")?,
            moe_down_small_f32_4b: lib.kernel("moe_marlin_down_small_f32_4b")?,
            moe_seed_accum_f32: lib.kernel("moe_seed_accum_f32_native")?,
            moe_gemv_gate_up_4b: lib.kernel("moe_marlin_gemv_gate_up_swiglu_4b")?,
            moe_gemv_down_combine_4b: lib.kernel("moe_marlin_gemv_down_combine_4b")?,
            partial,
            done,
            moe_tasks,
            moe_tasks_meta,
            sm_count: tuning.sm_count.max(32),
        }))
    }

    fn choose_split_k(&self, total_tiles: usize, k_tiles: usize) -> u32 {
        if total_tiles == 0 || total_tiles > MARLIN_SPLIT_K_MAX_TILES || k_tiles < 4 {
            return 1;
        }
        // Pick an exact integer split_k (not restricted to powers of 2!) targeting 1–2 full waves
        // of `sm_count` (e.g. `hc.down` 9 tiles * 12 = 108 CTAs -> zero wave-tail!).
        let target_blocks = (self.sm_count as usize).max(108);
        // Avoid Split-K writeback/barrier overhead once the grid already fills >=80% of SMs
        // (e.g. 96 CTAs on 108 SMs for `out_proj` at `M=96, BM=32`).
        if total_tiles.saturating_mul(5) >= target_blocks.saturating_mul(4) {
            return 1;
        }
        // Round up when `total_tiles` is below `sm_count` (e.g. 64 CTAs on 108 SMs -> split_k=2
        // instead of integer-floor 108/64=1 leaving 44 SMs idle! `clade:RFC-131`).
        let desired = target_blocks.div_ceil(total_tiles).max(1);
        let max_by_k = k_tiles / 2;
        let max_by_buf = MARLIN_SPLIT_K_MAX_TILE_SPLITS / total_tiles;
        u32::try_from(desired.min(max_by_k).min(max_by_buf).clamp(1, 32)).unwrap_or(1)
    }

    fn choose_qmv_split_k(&self, n_tiles: usize, k_tiles: usize) -> u32 {
        if n_tiles == 0 || n_tiles > MARLIN_SPLIT_K_MAX_TILES || k_tiles < 16 {
            return 1;
        }
        let target_blocks = (self.sm_count as usize).max(108);
        // Avoid Split-K writeback/reduce overhead once `n_tiles` already fills >=80% of SMs;
        // otherwise round UP (`div_ceil`) so wide GPUs like 188-SM Blackwell never leave 60+ SMs
        // idle on `N = 2048` (`128` tiles -> `split_k = 2`).
        if n_tiles.saturating_mul(5) >= target_blocks.saturating_mul(4) {
            return 1;
        }
        let desired = target_blocks.div_ceil(n_tiles).max(1);
        let max_by_k = k_tiles / 8;
        let max_by_buf = MARLIN_SPLIT_K_MAX_TILE_SPLITS / n_tiles;
        u32::try_from(desired.min(max_by_k).min(max_by_buf).clamp(1, 16)).unwrap_or(1)
    }
}
