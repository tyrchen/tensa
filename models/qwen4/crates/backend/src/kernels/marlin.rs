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

use std::fmt;

use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, KernelEncoder, KernelLibrary, Placement,
    QuantWeight, Result,
};

use crate::{params::MoeParams, qwen4_backend::LaunchTuning};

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

    /// Repacks a standard 2-D affine quantized weight `[N, K]` (`bits in {4, 8}`, `K % 64 == 0`,
    /// `G in {64, 128}`) on GPU into [`MarlinWeight`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported specs or allocation failure.
    pub(crate) fn repack_linear(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        w: &QuantWeight<B>,
    ) -> Result<MarlinWeight<B>> {
        self.repack_3d(
            dev,
            batch,
            w.w_q.view(),
            w.scales.view(),
            w.biases.view(),
            1,
            w.out_dim,
            w.in_dim,
            w.bits,
            w.group_size,
        )
    }

    /// Repacks a 3-D affine quantized stack `[E, N, K]` (`bits in {4, 8}`, `K % 64 == 0`,
    /// `G in {64, 128}`) on GPU into [`MarlinWeight`].
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported specs or allocation failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn repack_3d(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        w_q: B::View<'_>,
        scales: B::View<'_>,
        biases: B::View<'_>,
        e: u32,
        n: u32,
        k: u32,
        bits: u32,
        g: u32,
    ) -> Result<MarlinWeight<B>> {
        if !matches!(bits, 4 | 6 | 8) || !matches!(g, 64 | 128) || k == 0 || !k.is_multiple_of(64) {
            return Err(BackendError::InvalidArgs {
                kernel: "marlin_repack",
                reason: format!("unsupported spec: E={e}, N={n}, K={k}, bits={bits}, G={g}"),
            });
        }
        let n_tiles = (n as usize).div_ceil(16);
        let k_tiles = (k as usize) / 64;
        let total_tiles = (e as usize)
            .checked_mul(n_tiles)
            .and_then(|v| v.checked_mul(k_tiles))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "marlin_repack",
                reason: "tile count overflow".to_owned(),
            })?;
        // 6-bit weights unpack losslessly into 8-bit Marlin tiles (exact same integer values and
        // scales/biases, zero quantization drift).
        let stored_bits = if bits == 4 { 4 } else { 8 };
        let w_tile_bytes: usize = if stored_bits == 4 { 512 } else { 1024 };
        let w_marlin = dev.alloc_buffer(total_tiles * w_tile_bytes, Placement::Device)?;
        let sb_marlin = dev.alloc_buffer(total_tiles * 64, Placement::Device)?;
        let params = MarlinRepackParams { n, k, g, e };
        let kernel = match bits {
            4 => &self.repack_4b,
            6 => &self.repack_6b_to_8b,
            _ => &self.repack_8b,
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, w_q)?;
        batch.set_buffer(1, scales)?;
        batch.set_buffer(2, biases)?;
        batch.set_buffer(3, w_marlin.view())?;
        batch.set_buffer(4, sb_marlin.view())?;
        batch.set_bytes(5, &params)?;
        batch.dispatch_threadgroups((n_tiles, k_tiles, e as usize), (32, 1, 1))?;
        Ok(MarlinWeight {
            w_marlin,
            sb_marlin,
            out_dim: n,
            in_dim: k,
            bits: stored_bits,
            num_experts: e,
        })
    }

    /// Repacks paired `(gate[E, I, K], up[E, I, K])` affine quantized weights into one fused
    /// Marlin gate+up weight where each lane's `uint4` loads 8 gate rows and 8 up rows together.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on unsupported specs or allocation failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn repack_gate_up(
        &self,
        dev: &B,
        batch: &mut B::Batch,
        gate_w: B::View<'_>,
        gate_s: B::View<'_>,
        gate_b: B::View<'_>,
        up_w: B::View<'_>,
        up_s: B::View<'_>,
        up_b: B::View<'_>,
        e: u32,
        i: u32,
        k: u32,
        bits: u32,
        g: u32,
    ) -> Result<MarlinWeight<B>> {
        if !matches!(bits, 4 | 8)
            || !matches!(g, 64 | 128)
            || i == 0
            || !i.is_multiple_of(8)
            || k == 0
            || !k.is_multiple_of(64)
        {
            return Err(BackendError::InvalidArgs {
                kernel: "marlin_repack_gate_up",
                reason: format!("unsupported spec: E={e}, I={i}, K={k}, bits={bits}, G={g}"),
            });
        }
        let pair_tiles = (i as usize) / 8;
        let k_tiles = (k as usize) / 64;
        let total_tiles = (e as usize)
            .checked_mul(pair_tiles)
            .and_then(|v| v.checked_mul(k_tiles))
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: "marlin_repack_gate_up",
                reason: "tile count overflow".to_owned(),
            })?;
        let w_tile_bytes: usize = if bits == 4 { 512 } else { 1024 };
        let w_marlin = dev.alloc_buffer(total_tiles * w_tile_bytes, Placement::Device)?;
        let sb_marlin = dev.alloc_buffer(total_tiles * 64, Placement::Device)?;
        let params = MarlinRepackParams { n: i, k, g, e };
        let kernel = if bits == 4 {
            &self.repack_gu_4b
        } else {
            &self.repack_gu_8b
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, gate_w)?;
        batch.set_buffer(1, gate_s)?;
        batch.set_buffer(2, gate_b)?;
        batch.set_buffer(3, up_w)?;
        batch.set_buffer(4, up_s)?;
        batch.set_buffer(5, up_b)?;
        batch.set_buffer(6, w_marlin.view())?;
        batch.set_buffer(7, sb_marlin.view())?;
        batch.set_bytes(8, &params)?;
        batch.dispatch_threadgroups((pair_tiles, k_tiles, e as usize), (32, 1, 1))?;
        Ok(MarlinWeight {
            w_marlin,
            sb_marlin,
            out_dim: i,
            in_dim: k,
            bits,
            num_experts: e,
        })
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

    /// Encodes `y [M, N] = x [M, K] @ dequant(W)^T` using direct Marlin GEMV (`M <= 4`),
    /// narrow-N `BN=32` 2-warp Marlin Tensor Core GEMM (`M >= 5 && N <= 512`), or standard `BN=64`
    /// 3-stage `cp.async` Marlin Tensor Core GEMM.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub(crate) fn qmm_marlin(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: MarlinView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        let k_tiles = (w.in_dim as usize) / 64;
        if m <= 2 {
            let kernel = match w.bits {
                4 => &self.qmv_4b,
                8 => &self.qmv_8b,
                _ => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "qmv_marlin",
                        reason: format!("unsupported Marlin bit-width {}", w.bits),
                    });
                }
            };
            let n_tiles = (w.out_dim as usize).div_ceil(16);
            let split_k = self.choose_qmv_split_k(n_tiles, k_tiles);
            let params = MarlinGemmParams {
                m,
                n: w.out_dim,
                k: w.in_dim,
                split_k,
            };
            batch.set_kernel(kernel)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_marlin)?;
            batch.set_buffer(2, w.sb_marlin)?;
            batch.set_buffer(3, y)?;
            batch.set_buffer(4, self.partial.view())?;
            batch.set_buffer(5, self.done.view())?;
            batch.set_bytes(6, &params)?;
            return batch.dispatch_threadgroups((n_tiles, 1, split_k as usize), (32, 4, 1));
        }

        if w.out_dim <= 512 {
            // Zero-Split-K narrow-N path (`clade:RFC-132` P2): for `M >= 48` (e.g. `hc.down`
            // `N=260, K=8192` at `M=64/96/128`), `BN=16, BM=16` spawns 68/102/136 CTAs with 8
            // warps (4-bit) / 4 warps (8-bit) splitting `K` inside SMEM — eliminating global
            // `partial` writes, `__threadfence()`, `atomicAdd(done)`, and K-loop CTA barriers!
            if m >= 48 && k_tiles >= 4 && matches!(w.bits, 4 | 8) {
                let (kernel, warps) = if w.bits == 4 {
                    (&self.gemm_bn16_k4_4b, 8_usize)
                } else {
                    (&self.gemm_bn16_k4_8b, 4_usize)
                };
                let tg_x = (w.out_dim as usize).div_ceil(16);
                let tg_y = (m as usize).div_ceil(16);
                let params = MarlinGemmParams {
                    m,
                    n: w.out_dim,
                    k: w.in_dim,
                    split_k: 1,
                };
                batch.set_kernel(kernel)?;
                batch.set_buffer(0, x)?;
                batch.set_buffer(1, w.w_marlin)?;
                batch.set_buffer(2, w.sb_marlin)?;
                batch.set_buffer(3, y)?;
                batch.set_buffer(4, self.partial.view())?;
                batch.set_buffer(5, self.done.view())?;
                batch.set_bytes(6, &params)?;
                return batch.dispatch_threadgroups((tg_x, tg_y, 1), (32, warps, 1));
            }
            // Keep BM=16 up to M<=32 (`clade:RFC-131` M1): for narrow-N projections such as
            // `hc.down` (`N=260, K=8192`) at `M=32`, BM=16 doubles `tg_y` (1->2) so `split_k`
            // halves (12->6) with higher SM occupancy (8 vs 6 CTAs/SM); at `M in 33..47`, BM=32
            // halves sA staging traffic.
            let (bm, kernel) = match (m <= 32, w.bits) {
                (true, 4) => (16_usize, &self.gemm_bn32_16_4b),
                (false, 4) => (32_usize, &self.gemm_bn32_32_4b),
                (true, 8) => (16_usize, &self.gemm_bn32_16_8b),
                (false, 8) => (32_usize, &self.gemm_bn32_32_8b),
                _ => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "qmm_marlin_bn32",
                        reason: format!("unsupported Marlin bit-width {}", w.bits),
                    });
                }
            };
            let tg_x = (w.out_dim as usize).div_ceil(32);
            let tg_y = (m as usize).div_ceil(bm);
            let total_tiles = tg_x.saturating_mul(tg_y);
            let split_k = self.choose_split_k(total_tiles, k_tiles);
            let params = MarlinGemmParams {
                m,
                n: w.out_dim,
                k: w.in_dim,
                split_k,
            };
            batch.set_kernel(kernel)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_marlin)?;
            batch.set_buffer(2, w.sb_marlin)?;
            batch.set_buffer(3, y)?;
            batch.set_buffer(4, self.partial.view())?;
            batch.set_buffer(5, self.done.view())?;
            batch.set_bytes(6, &params)?;
            return batch.dispatch_threadgroups((tg_x, tg_y, split_k as usize), (32, 2, 1));
        }

        let tg_x = (w.out_dim as usize).div_ceil(64);
        let sm_target = (self.sm_count as usize).max(108);
        // For 4-bit wide projections at `M >= 48` where `BM=48` already fills >=80% of SMs
        // (`gdn.in_proj`, `qsa.in_proj`, `lm_head` at `M=96`), use `BM=48` with `split_k=1` to
        // cut weight-dequant ALU by 33% and pair with `(tg_y, tg_x)` L2 weight reuse
        // (`clade:RFC-132`).
        let use_bm48 = w.bits == 4
            && m >= 48
            && tg_x
                .saturating_mul((m as usize).div_ceil(48))
                .saturating_mul(5)
                >= sm_target.saturating_mul(4);
        let (bm, kernel, split_k) = if use_bm48 {
            (48_usize, &self.gemm48_4b, 1_u32)
        } else {
            // Prefer lower-register BM=16 (`61` regs -> 6 CTAs/SM, zero split-K atomic overhead!)
            // when BM=32 would leave >20% of SMs idle (`clade:RFC-131`, `clade:RFC-132`).
            let use_bm16 = m <= 16
                || (m <= 96
                    && tg_x
                        .saturating_mul((m as usize).div_ceil(32))
                        .saturating_mul(5)
                        < sm_target.saturating_mul(4));
            let (bm, kernel) = match (use_bm16, w.bits) {
                (true, 4) => (16_usize, &self.gemm16_4b),
                (false, 4) => (32_usize, &self.gemm32_4b),
                (true, 8) => (16_usize, &self.gemm16_8b),
                (false, 8) => (32_usize, &self.gemm32_8b),
                _ => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "qmm_marlin",
                        reason: format!("unsupported Marlin bit-width {}", w.bits),
                    });
                }
            };
            let tg_y = (m as usize).div_ceil(bm);
            let total_tiles = tg_x.saturating_mul(tg_y);
            let split_k = self.choose_split_k(total_tiles, k_tiles);
            (bm, kernel, split_k)
        };
        let tg_y = (m as usize).div_ceil(bm);
        let params = MarlinGemmParams {
            m,
            n: w.out_dim,
            k: w.in_dim,
            split_k,
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_marlin)?;
        batch.set_buffer(2, w.sb_marlin)?;
        batch.set_buffer(3, y)?;
        batch.set_buffer(4, self.partial.view())?;
        batch.set_buffer(5, self.done.view())?;
        batch.set_bytes(6, &params)?;
        // Dispatch `(tg_y, tg_x, split_k)` so all M-tiles sharing one `n_block` co-schedule
        // back-to-back on neighboring SMs for 100% L2 cache reuse on `w_marlin` (`clade:RFC-132`).
        batch.dispatch_threadgroups((tg_y, tg_x, split_k as usize), (32, 4, 1))
    }

    /// Encodes fused `y [M, I] = silu(x @ W_gate^T) * (x @ W_up^T)` using paired Marlin weights.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    pub(crate) fn qmm_marlin_swiglu(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        w: MarlinView<'_, B>,
        y: B::View<'_>,
        m: u32,
    ) -> Result<()> {
        let k_tiles = (w.in_dim as usize) / 64;
        if m <= 2 {
            let kernel = match w.bits {
                4 => &self.qmv_swiglu_4b,
                8 => &self.qmv_swiglu_8b,
                _ => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "qmv_marlin_swiglu",
                        reason: format!("unsupported Marlin bit-width {}", w.bits),
                    });
                }
            };
            let pair_tiles = (w.out_dim as usize).div_ceil(8);
            let split_k = self.choose_qmv_split_k(pair_tiles, k_tiles);
            let params = MarlinGemmParams {
                m,
                n: w.out_dim,
                k: w.in_dim,
                split_k,
            };
            batch.set_kernel(kernel)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, w.w_marlin)?;
            batch.set_buffer(2, w.sb_marlin)?;
            batch.set_buffer(3, y)?;
            batch.set_buffer(4, self.partial.view())?;
            batch.set_buffer(5, self.done.view())?;
            batch.set_bytes(6, &params)?;
            return batch.dispatch_threadgroups((pair_tiles, 1, split_k as usize), (32, 4, 1));
        }
        let (bm, kernel) = match (m <= 16, w.bits) {
            (true, 4) => (16_usize, &self.swiglu16_4b),
            (false, 4) => (32_usize, &self.swiglu32_4b),
            (true, 8) => (16_usize, &self.swiglu16_8b),
            (false, 8) => (32_usize, &self.swiglu32_8b),
            _ => {
                return Err(BackendError::InvalidArgs {
                    kernel: "qmm_marlin_swiglu",
                    reason: format!("unsupported Marlin bit-width {}", w.bits),
                });
            }
        };
        let tg_x = (w.out_dim as usize).div_ceil(32);
        let tg_y = (m as usize).div_ceil(bm);
        let total_tiles = tg_x.saturating_mul(tg_y);
        let split_k = self.choose_split_k(total_tiles, k_tiles);
        let params = MarlinGemmParams {
            m,
            n: w.out_dim,
            k: w.in_dim,
            split_k,
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, w.w_marlin)?;
        batch.set_buffer(2, w.sb_marlin)?;
        batch.set_buffer(3, y)?;
        batch.set_buffer(4, self.partial.view())?;
        batch.set_buffer(5, self.done.view())?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threadgroups((tg_x, tg_y, split_k as usize), (32, 4, 1))
    }

    /// Encodes fused `hc_scale_silu + hc.up (Marlin) + hc_post_mix + inject` for any `S >= 1`
    /// (`HC == 4`, `D % 16 == 0`, `lowrank % 64 == 0`). Uses direct Marlin GEMV for `S <= 4` and
    /// low-SMEM `BM=16` (`256` CTAs at `B=32`, zero wave-tail!) for `S >= 5`.
    ///
    /// # Errors
    ///
    /// Propagates validation or encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hc_up_post_mix_marlin(
        &self,
        batch: &mut B::Batch,
        down: B::View<'_>,
        normed: B::View<'_>,
        up: MarlinView<'_, B>,
        mixed_out: B::View<'_>,
        inject_out: B::View<'_>,
        s: u32,
        hc: u32,
        d: u32,
        lowrank: u32,
        down_dim: u32,
        emit_inject: bool,
    ) -> Result<()> {
        let params = MarlinHcUpParams {
            s,
            hc,
            d,
            lowrank,
            down_dim,
            emit_inject: u32::from(emit_inject),
        };
        let tg_x = (d as usize).div_ceil(16);
        if s <= 2 {
            let kernel = match up.bits {
                4 => &self.hc_up_gemv_4b,
                8 => &self.hc_up_gemv_8b,
                _ => {
                    return Err(BackendError::InvalidArgs {
                        kernel: "hc_up_post_mix_marlin_gemv",
                        reason: format!("unsupported Marlin bit-width {}", up.bits),
                    });
                }
            };
            batch.set_kernel(kernel)?;
            batch.set_buffer(0, down)?;
            batch.set_buffer(1, normed)?;
            batch.set_buffer(2, up.w_marlin)?;
            batch.set_buffer(3, up.sb_marlin)?;
            batch.set_buffer(4, mixed_out)?;
            batch.set_buffer(5, inject_out)?;
            batch.set_bytes(6, &params)?;
            return batch.dispatch_threadgroups((tg_x, 1, 1), (32, 4, 1));
        }
        // Use BM=16 (`hc_up16_*`, 4 CTAs/SM -> 432 CTAs/wave) through `S<=32` (`clade:RFC-131` M1):
        // at `S=32` (`256` CTAs), BM=16 finishes in ONE wave (0 wave tail!) and the second M-tile
        // hits A100's 40 MB L2 cache for `hc.up` (`2.16 MB`), whereas BM=32 (`128` CTAs on 108 SMs)
        // suffers a 1.18-wave tail across all 81 HC layers! For `S>=33` (`S=64, 96`), BM=32 with
        // 4 CTAs/SM launches `256`/`384` CTAs in a single wave.
        let (bm, kernel) = match (s <= 32, up.bits) {
            (true, 4) => (16_usize, &self.hc_up16_4b),
            (false, 4) => (32_usize, &self.hc_up32_4b),
            (true, 8) => (16_usize, &self.hc_up16_8b),
            (false, 8) => (32_usize, &self.hc_up32_8b),
            _ => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_up_post_mix_marlin",
                    reason: format!("unsupported Marlin bit-width {}", up.bits),
                });
            }
        };
        let tg_y = (s as usize).div_ceil(bm);
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, down)?;
        batch.set_buffer(1, normed)?;
        batch.set_buffer(2, up.w_marlin)?;
        batch.set_buffer(3, up.sb_marlin)?;
        batch.set_buffer(4, mixed_out)?;
        batch.set_buffer(5, inject_out)?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threadgroups((tg_x, tg_y, 1), (32, 4, 1))
    }

    /// Step 1 of Dynamic Marlin MoE: bucket-sorts `top_idx` into `expert_offsets` + `sorted_slots`
    /// and emits the flat compacted `BM=16` non-empty task queue into internal `moe_tasks`.
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    pub(crate) fn moe_build_tasks(
        &self,
        batch: &mut B::Batch,
        top_idx: B::View<'_>,
        expert_offsets: B::View<'_>,
        sorted_slots: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let mp = MarlinMoeParams {
            s: params.s,
            d: params.d,
            i: params.i,
            e: params.e,
            top_k: params.top_k,
            grid_x: 1,
        };
        batch.set_kernel(&self.moe_build_tasks)?;
        batch.set_buffer(0, top_idx)?;
        batch.set_buffer(1, expert_offsets)?;
        batch.set_buffer(2, sorted_slots)?;
        batch.set_buffer(3, self.moe_tasks.view())?;
        batch.set_buffer(4, self.moe_tasks_meta.view())?;
        batch.set_bytes(5, &mp)?;
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1))
    }

    /// Step 2 of Dynamic Marlin MoE: persistent `8 * sm_count` 2-warp CTA grid executing paired
    /// `gate_up_swiglu` over compacted non-empty tasks (`BN_OUT=16`, 3-stage `cp.async`, zero empty
    /// blocks).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_gate_up_swiglu_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        sorted_slots: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        inter_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let max_tasks = (params.s as usize)
            .saturating_mul(params.top_k as usize)
            .min(MARLIN_MOE_MAX_TASKS / 2);
        let n_blocks = (params.i as usize).div_ceil(64);
        let max_work = max_tasks.saturating_mul(n_blocks);
        let persistent = (self.sm_count as usize).saturating_mul(6);
        let grid_x = max_work.min(persistent).max(1);
        let mp = MarlinMoeParams {
            s: params.s,
            d: params.d,
            i: params.i,
            e: params.e,
            top_k: params.top_k,
            grid_x: u32::try_from(grid_x).unwrap_or(u32::MAX),
        };
        batch.set_kernel(&self.moe_gate_up_4b)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, sorted_slots)?;
        batch.set_buffer(2, self.moe_tasks.view())?;
        batch.set_buffer(3, self.moe_tasks_meta.view())?;
        batch.set_buffer(4, gu_marlin.w_marlin)?;
        batch.set_buffer(5, gu_marlin.sb_marlin)?;
        batch.set_buffer(6, inter_out)?;
        batch.set_bytes(7, &mp)?;
        batch.dispatch_threadgroups((grid_x, 1, 1), (32, 4, 1))
    }

    /// Step 3 of Dynamic Marlin MoE: persistent `8 * sm_count` 2-warp CTA grid executing weighted
    /// `down_proj` over compacted non-empty tasks (`BN=32`, 3-stage `cp.async`, zero empty blocks).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_down_4b(
        &self,
        batch: &mut B::Batch,
        inter: B::View<'_>,
        sorted_slots: B::View<'_>,
        top_weights: B::View<'_>,
        down_marlin: MarlinView<'_, B>,
        expert_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let max_tasks = (params.s as usize)
            .saturating_mul(params.top_k as usize)
            .min(MARLIN_MOE_MAX_TASKS / 2);
        let n_blocks = (params.d as usize).div_ceil(128);
        let max_work = max_tasks.saturating_mul(n_blocks);
        let persistent = (self.sm_count as usize).saturating_mul(6);
        let grid_x = max_work.min(persistent).max(1);
        let mp = MarlinMoeParams {
            s: params.s,
            d: params.d,
            i: params.i,
            e: params.e,
            top_k: params.top_k,
            grid_x: u32::try_from(grid_x).unwrap_or(u32::MAX),
        };
        batch.set_kernel(&self.moe_down_4b)?;
        batch.set_buffer(0, inter)?;
        batch.set_buffer(1, sorted_slots)?;
        batch.set_buffer(2, top_weights)?;
        batch.set_buffer(3, self.moe_tasks.view())?;
        batch.set_buffer(4, self.moe_tasks_meta.view())?;
        batch.set_buffer(5, down_marlin.w_marlin)?;
        batch.set_buffer(6, down_marlin.sb_marlin)?;
        batch.set_buffer(7, expert_out)?;
        batch.set_bytes(8, &mp)?;
        batch.dispatch_threadgroups((grid_x, 1, 1), (32, 4, 1))
    }

    /// Fused SM80+ HC `[none | bf16 | f32 inject] + grouped RMSNorm -> normed_out + Marlin
    /// down_proj` (`S <= 4`, `HC == 4`, `D <= 2048 && D % 128 == 0`, `bits in {4, 8}`,
    /// `clade:RFC-129` M1 Fusion A).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hc_inject_norm_down_marlin(
        &self,
        batch: &mut B::Batch,
        h_in: B::View<'_>,
        h_out: B::View<'_>,
        prev_x: B::View<'_>,
        inject: B::View<'_>,
        w_norm: B::View<'_>,
        normed_out: B::View<'_>,
        down_marlin: MarlinView<'_, B>,
        down_out: B::View<'_>,
        s: u32,
        hc: u32,
        d: u32,
        inject_mode: u32,
        eps: f32,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MarlinHcInjectNormDownParams {
            s: u32,
            hc: u32,
            d: u32,
            n: u32,
            inject_mode: u32,
            eps: f32,
        }
        let kernel = match down_marlin.bits {
            4 => &self.hc_inject_norm_down_4b,
            8 => &self.hc_inject_norm_down_8b,
            other => {
                return Err(BackendError::InvalidArgs {
                    kernel: "hc_inject_norm_down_marlin",
                    reason: format!("unsupported bits={other}"),
                });
            }
        };
        let p = MarlinHcInjectNormDownParams {
            s,
            hc,
            d,
            n: down_marlin.out_dim,
            inject_mode,
            eps,
        };
        batch.set_kernel(kernel)?;
        batch.set_buffer(0, h_in)?;
        batch.set_buffer(1, h_out)?;
        batch.set_buffer(2, prev_x)?;
        batch.set_buffer(3, inject)?;
        batch.set_buffer(4, w_norm)?;
        batch.set_buffer(5, normed_out)?;
        batch.set_buffer(6, down_marlin.w_marlin)?;
        batch.set_buffer(7, down_marlin.sb_marlin)?;
        batch.set_buffer(8, down_out)?;
        batch.set_bytes(9, &p)?;
        let n_tiles = (down_marlin.out_dim as usize).div_ceil(16);
        batch.dispatch_threadgroups((n_tiles, s as usize, 1), (32, 8, 1))
    }

    /// Seeds the L2-hot FP32 MoE accumulator `accum_f32 [S, D]` with
    /// `sigmoid(shared_gate_logit) * shared_out` (`clade:RFC-129` M1 Branch 1 tail).
    pub(crate) fn moe_seed_accum_f32(
        &self,
        batch: &mut B::Batch,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        accum_f32: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let seed_p = MarlinMoeParams {
            s: params.s,
            d: params.d,
            i: params.i,
            e: params.e,
            top_k: params.top_k,
            grid_x: 1,
        };
        batch.set_kernel(&self.moe_seed_accum_f32)?;
        batch.set_buffer(0, shared_out)?;
        batch.set_buffer(1, shared_gate_logit)?;
        batch.set_buffer(2, accum_f32)?;
        batch.set_bytes(3, &seed_p)?;
        let d4 = (params.d as usize) / 4;
        batch.dispatch_threads((d4, params.s as usize, 1), (32, 4, 1))
    }

    /// Split-queue hybrid persistent Marlin MoE Gate+Up+SwiGLU (`moe_gate_up_small_4b` ||
    /// `moe_gate_up_4b`, `clade:RFC-129` M1 Branch 0 tail).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_gate_up_f32_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        sorted_slots: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        inter_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let max_tasks = (params.s as usize)
            .saturating_mul(params.top_k as usize)
            .min(MARLIN_MOE_MAX_TASKS / 2);

        if params.s < 16 {
            let small_gu_warps = max_tasks.saturating_mul((params.i as usize).div_ceil(8));
            let small_gu_grid = small_gu_warps
                .div_ceil(4)
                .min((self.sm_count as usize).saturating_mul(8))
                .max(1);
            let small_gu_p = MarlinMoeParams {
                s: params.s,
                d: params.d,
                i: params.i,
                e: params.e,
                top_k: params.top_k,
                grid_x: u32::try_from(small_gu_grid).unwrap_or(u32::MAX),
            };
            batch.set_kernel(&self.moe_gate_up_small_4b)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, sorted_slots)?;
            batch.set_buffer(2, self.moe_tasks.view())?;
            batch.set_buffer(3, self.moe_tasks_meta.view())?;
            batch.set_buffer(4, gu_marlin.w_marlin)?;
            batch.set_buffer(5, gu_marlin.sb_marlin)?;
            batch.set_buffer(6, inter_out)?;
            batch.set_bytes(7, &small_gu_p)?;
            batch.dispatch_threadgroups((small_gu_grid, 1, 1), (32, 4, 1))?;
        }

        let tc_gu_blocks = (params.i as usize).div_ceil(64);
        let tc_gu_grid = max_tasks
            .saturating_mul(tc_gu_blocks)
            .min((self.sm_count as usize).saturating_mul(6))
            .max(1);
        let tc_gu_p = MarlinMoeParams {
            s: params.s,
            d: params.d,
            i: params.i,
            e: params.e,
            top_k: params.top_k,
            grid_x: u32::try_from(tc_gu_grid).unwrap_or(u32::MAX),
        };
        batch.set_kernel(&self.moe_gate_up_4b)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, sorted_slots)?;
        batch.set_buffer(2, self.moe_tasks.view())?;
        batch.set_buffer(3, self.moe_tasks_meta.view())?;
        batch.set_buffer(4, gu_marlin.w_marlin)?;
        batch.set_buffer(5, gu_marlin.sb_marlin)?;
        batch.set_buffer(6, inter_out)?;
        batch.set_bytes(7, &tc_gu_p)?;
        batch.dispatch_threadgroups((tc_gu_grid, 1, 1), (32, 4, 1))
    }

    /// Split-queue hybrid persistent Marlin MoE Down + L2-hot FP32 `atomicAdd` into pre-seeded
    /// `accum_f32` (`moe_down_small_f32_4b` || `moe_down_f32_4b`, `clade:RFC-129` M1 post-join).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_down_f32_4b(
        &self,
        batch: &mut B::Batch,
        inter_out: B::View<'_>,
        sorted_slots: B::View<'_>,
        top_weights: B::View<'_>,
        down_marlin: MarlinView<'_, B>,
        accum_f32: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let max_tasks = (params.s as usize)
            .saturating_mul(params.top_k as usize)
            .min(MARLIN_MOE_MAX_TASKS / 2);

        if params.s < 16 {
            let small_dn_warps = max_tasks.saturating_mul((params.d as usize).div_ceil(16));
            let small_dn_grid = small_dn_warps
                .div_ceil(4)
                .min((self.sm_count as usize).saturating_mul(8))
                .max(1);
            let small_dn_p = MarlinMoeParams {
                s: params.s,
                d: params.d,
                i: params.i,
                e: params.e,
                top_k: params.top_k,
                grid_x: u32::try_from(small_dn_grid).unwrap_or(u32::MAX),
            };
            batch.set_kernel(&self.moe_down_small_f32_4b)?;
            batch.set_buffer(0, inter_out)?;
            batch.set_buffer(1, sorted_slots)?;
            batch.set_buffer(2, top_weights)?;
            batch.set_buffer(3, self.moe_tasks.view())?;
            batch.set_buffer(4, self.moe_tasks_meta.view())?;
            batch.set_buffer(5, down_marlin.w_marlin)?;
            batch.set_buffer(6, down_marlin.sb_marlin)?;
            batch.set_buffer(7, accum_f32)?;
            batch.set_bytes(8, &small_dn_p)?;
            batch.dispatch_threadgroups((small_dn_grid, 1, 1), (32, 4, 1))?;
        }

        let tc_dn_blocks = (params.d as usize).div_ceil(64);
        let tc_dn_grid = max_tasks
            .saturating_mul(tc_dn_blocks)
            .min((self.sm_count as usize).saturating_mul(6))
            .max(1);
        let tc_dn_p = MarlinMoeParams {
            s: params.s,
            d: params.d,
            i: params.i,
            e: params.e,
            top_k: params.top_k,
            grid_x: u32::try_from(tc_dn_grid).unwrap_or(u32::MAX),
        };
        batch.set_kernel(&self.moe_down_f32_4b)?;
        batch.set_buffer(0, inter_out)?;
        batch.set_buffer(1, sorted_slots)?;
        batch.set_buffer(2, top_weights)?;
        batch.set_buffer(3, self.moe_tasks.view())?;
        batch.set_buffer(4, self.moe_tasks_meta.view())?;
        batch.set_buffer(5, down_marlin.w_marlin)?;
        batch.set_buffer(6, down_marlin.sb_marlin)?;
        batch.set_buffer(7, accum_f32)?;
        batch.set_bytes(8, &tc_dn_p)?;
        batch.dispatch_threadgroups((tc_dn_grid, 1, 1), (32, 4, 1))
    }

    /// Split-queue hybrid persistent Marlin MoE with L2-hot FP32 `atomicAdd` accumulation:
    /// - Stage A (concurrent): `moe_seed_accum_f32` || `moe_gate_up_small_4b` || `moe_gate_up_4b`
    /// - Barrier
    /// - Stage B (concurrent): `moe_down_small_f32_4b` || `moe_down_f32_4b` -> `accum_f32 [S, D]`
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_exec_f32_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        sorted_slots: B::View<'_>,
        top_weights: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        down_marlin: MarlinView<'_, B>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        inter_out: B::View<'_>,
        accum_f32: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        self.moe_seed_accum_f32(batch, shared_out, shared_gate_logit, accum_f32, params)?;
        self.moe_gate_up_f32_4b(batch, x, sorted_slots, gu_marlin, inter_out, params)?;
        batch.barrier()?;
        self.moe_down_f32_4b(
            batch,
            inter_out,
            sorted_slots,
            top_weights,
            down_marlin,
            accum_f32,
            params,
        )
    }

    /// Small-S (`S <= 2`) direct Marlin MoE Gate+Up+SwiGLU GEMV (`(I/8, top_k, S)` CTAs, zero task
    /// queue).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_gemv_gate_up_swiglu_4b(
        &self,
        batch: &mut B::Batch,
        x: B::View<'_>,
        top_idx: B::View<'_>,
        gu_marlin: MarlinView<'_, B>,
        inter_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let pair_tiles = (params.i as usize).div_ceil(8);
        let mp = MarlinMoeParams {
            s: params.s,
            d: params.d,
            i: params.i,
            e: params.e,
            top_k: params.top_k,
            grid_x: u32::try_from(pair_tiles).unwrap_or(u32::MAX),
        };
        batch.set_kernel(&self.moe_gemv_gate_up_4b)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, top_idx)?;
        batch.set_buffer(2, gu_marlin.w_marlin)?;
        batch.set_buffer(3, gu_marlin.sb_marlin)?;
        batch.set_buffer(4, inter_out)?;
        batch.set_bytes(5, &mp)?;
        batch.dispatch_threadgroups(
            (pair_tiles, params.top_k as usize, params.s as usize),
            (32, 4, 1),
        )
    }

    /// Small-S (`S <= 2`) fused Marlin MoE Down + Weighted Sum + Shared Combine GEMV (zero
    /// `expert_out` DRAM round-trip, zero `moe_combine_shared` launch).
    ///
    /// # Errors
    ///
    /// Propagates encoder errors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_gemv_down_combine_4b(
        &self,
        batch: &mut B::Batch,
        inter: B::View<'_>,
        top_idx: B::View<'_>,
        top_weights: B::View<'_>,
        down_marlin: MarlinView<'_, B>,
        shared_out: B::View<'_>,
        shared_gate_logit: B::View<'_>,
        block_out: B::View<'_>,
        params: MoeParams,
    ) -> Result<()> {
        let n_tiles = (params.d as usize).div_ceil(16);
        let mp = MarlinMoeParams {
            s: params.s,
            d: params.d,
            i: params.i,
            e: params.e,
            top_k: params.top_k,
            grid_x: u32::try_from(n_tiles).unwrap_or(u32::MAX),
        };
        batch.set_kernel(&self.moe_gemv_down_combine_4b)?;
        batch.set_buffer(0, inter)?;
        batch.set_buffer(1, top_idx)?;
        batch.set_buffer(2, top_weights)?;
        batch.set_buffer(3, down_marlin.w_marlin)?;
        batch.set_buffer(4, down_marlin.sb_marlin)?;
        batch.set_buffer(5, shared_out)?;
        batch.set_buffer(6, shared_gate_logit)?;
        batch.set_buffer(7, block_out)?;
        batch.set_bytes(8, &mp)?;
        batch.dispatch_threadgroups((n_tiles, params.s as usize, 1), (32, 4, 1))
    }
}
