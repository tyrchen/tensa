//! Zero-Sync GPU Grouped-MoE Forward & Backward Operators (`clade:DES-545` §2.3 #3,
//! `clade:PLAN-125` PR-5.1).
//!
//! Supports up to `256` experts, `top_k <= 16`, both SwiGLU and Nemotron-H `ReLU^2` expert MLPs,
//! GPU-constructed homogeneous expert tile work-tables (zero host synchronization, zero warp
//! divergence across experts), Switch Aux Load-Balance Loss, and Router Z-Loss.
#![forbid(unsafe_code)]

use std::fmt;

use tensa_core::{Backend, BackendError, DeviceView, KernelEncoder, KernelLibrary, Result};

fn check_bytes(
    kernel: &'static str,
    name: &'static str,
    actual: usize,
    dims: &[usize],
    elem_bytes: usize,
) -> Result<()> {
    let mut req = elem_bytes;
    for &d in dims {
        req = req
            .checked_mul(d)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel,
                reason: format!("buffer `{name}` byte size overflow"),
            })?;
    }
    if actual < req {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` too small: {actual} < {req} bytes"),
        });
    }
    Ok(())
}

fn check_f32_bufs(kernel: &'static str, specs: &[(&'static str, usize, usize)]) -> Result<()> {
    for &(name, actual, elems) in specs {
        check_bytes(kernel, name, actual, &[elems], 4)?;
    }
    Ok(())
}

fn check_count_u32(kernel: &'static str, count: usize) -> Result<u32> {
    u32::try_from(count).map_err(|_| BackendError::InvalidArgs {
        kernel,
        reason: format!("count={count} exceeds u32::MAX"),
    })
}

/// Maximum experts supported by [`SharedMoeTrainOps`].
pub const MOE_TRAIN_MAX_EXPERTS: usize = 256;

/// Maximum `top_k` per token supported by [`SharedMoeTrainOps`].
pub const MOE_TRAIN_MAX_TOP_K: usize = 16;

/// Row tile size for GPU homogeneous expert work-table tiles.
pub const MOE_TRAIN_TILE_M: usize = 16;

/// Column tile size for grouped expert GEMM kernels.
pub const MOE_TRAIN_TILE_N: usize = 16;

/// `#[repr(C)]` parameters shared 1:1 across Rust, Metal (`moe_train.metal`), and CUDA
/// (`moe_train.cu`) for router forward, prefix-sum/tile builder, and router backward.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeRouterTrainParams {
    /// Total tokens `N`.
    pub num_tokens: u32,
    /// Number of experts `E` (`1..=256`).
    pub num_experts: u32,
    /// Active experts per token `K` (`1..=16`, `<= E`).
    pub top_k: u32,
    /// Non-zero to renormalize selected Top-K weights to sum to `1.0`.
    pub norm_topk_prob: u32,
    /// Switch Aux Load-Balance Loss coefficient.
    pub aux_loss_coef: f32,
    /// Router Z-Loss coefficient.
    pub z_loss_coef: f32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
}

/// `#[repr(C)]` parameters for token permutation, unpermutation, and combine kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoePermuteParams {
    /// Total tokens `N`.
    pub num_tokens: u32,
    /// Token hidden dimension `D`.
    pub hidden_dim: u32,
    /// Active experts per token `K`.
    pub top_k: u32,
    /// Number of experts `E`.
    pub num_experts: u32,
    /// Total permuted token slots (`N * K`).
    pub total_slots: u32,
    /// Alignment padding.
    pub _pad0: u32,
    /// Alignment padding.
    pub _pad1: u32,
    /// Alignment padding.
    pub _pad2: u32,
}

/// `#[repr(C)]` parameters for grouped expert GEMM forward, `dX`, and `dW`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeGroupedGemmParams {
    /// Total permuted slots (`N * K`).
    pub total_slots: u32,
    /// Input feature dimension.
    pub in_dim: u32,
    /// Output feature dimension.
    pub out_dim: u32,
    /// Number of experts `E`.
    pub num_experts: u32,
    /// Tile M height (`16`).
    pub tile_m: u32,
    /// Upper bound on tile work-table entries (`ceil(N * K / tile_m) + E`).
    pub max_tiles: u32,
    /// For `bwd_dx`: `1` accumulates into `d_x`, `0` overwrites.
    pub act_mode: u32,
    /// Alignment padding.
    pub _pad0: u32,
}

/// Upper bound on homogeneous expert tiles for `(num_tokens, top_k, num_experts)`.
#[must_use]
pub const fn moe_max_tiles(num_tokens: usize, top_k: usize, num_experts: usize) -> usize {
    let total_slots = num_tokens * top_k;
    total_slots.div_ceil(MOE_TRAIN_TILE_M) + num_experts
}

/// Pre-compiled zero-sync GPU Grouped-MoE training kernels bound to a [`Backend`].
pub struct SharedMoeTrainOps<B: Backend> {
    is_cuda: bool,
    router_topk_softmax_fwd: B::Kernel,
    expert_prefix_tiles: B::Kernel,
    permute_tokens: B::Kernel,
    grouped_gemm_fwd: B::Kernel,
    grouped_gemm_bwd_dx: B::Kernel,
    grouped_gemm_bwd_dw: B::Kernel,
    unpermute_combine_fwd: B::Kernel,
    unpermute_combine_bwd: B::Kernel,
    unpermute_dx: B::Kernel,
    router_bwd: B::Kernel,
    router_loss_bwd: B::Kernel,
    relu2_act_fwd: B::Kernel,
    relu2_act_bwd: B::Kernel,
    silu_act_fwd: B::Kernel,
    silu_act_bwd: B::Kernel,
    swiglu_act_fwd: B::Kernel,
    swiglu_act_bwd: B::Kernel,
}

impl<B: Backend> fmt::Debug for SharedMoeTrainOps<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedMoeTrainOps").finish_non_exhaustive()
    }
}

impl<B: Backend> SharedMoeTrainOps<B> {
    /// Looks up all Grouped-MoE training kernels from a compiled `tensa-ops` library.
    ///
    /// # Errors
    /// Returns [`BackendError`] if any kernel symbol is missing.
    pub fn from_library(library: &B::Library) -> Result<Self> {
        Self::from_library_for_device(library, false)
    }

    /// Looks up all Grouped-MoE training kernels with backend-specific CTA geometry (`is_cuda`).
    ///
    /// # Errors
    /// Returns [`BackendError`] if any kernel symbol is missing.
    pub fn from_library_for_device(library: &B::Library, is_cuda: bool) -> Result<Self> {
        Ok(Self {
            is_cuda,
            router_topk_softmax_fwd: library.kernel("moe_router_topk_softmax_fwd_f32")?,
            expert_prefix_tiles: library.kernel("moe_expert_prefix_tiles_u32")?,
            permute_tokens: library.kernel("moe_permute_tokens_f32")?,
            grouped_gemm_fwd: library.kernel("moe_grouped_gemm_fwd_f32")?,
            grouped_gemm_bwd_dx: library.kernel("moe_grouped_gemm_bwd_dx_f32")?,
            grouped_gemm_bwd_dw: library.kernel("moe_grouped_gemm_bwd_dw_f32")?,
            unpermute_combine_fwd: library.kernel("moe_unpermute_combine_fwd_f32")?,
            unpermute_combine_bwd: library.kernel("moe_unpermute_combine_bwd_f32")?,
            unpermute_dx: library.kernel("moe_unpermute_dx_f32")?,
            router_bwd: library.kernel("moe_router_bwd_f32")?,
            router_loss_bwd: library.kernel("moe_router_loss_bwd_f32")?,
            relu2_act_fwd: library.kernel("moe_relu2_act_fwd_f32")?,
            relu2_act_bwd: library.kernel("moe_relu2_act_bwd_f32")?,
            silu_act_fwd: library.kernel("moe_silu_act_fwd_f32")?,
            silu_act_bwd: library.kernel("moe_silu_act_bwd_f32")?,
            swiglu_act_fwd: library.kernel("moe_swiglu_act_fwd_f32")?,
            swiglu_act_bwd: library.kernel("moe_swiglu_act_bwd_f32")?,
        })
    }

    fn validate_router(p: &MoeRouterTrainParams) -> Result<()> {
        if p.num_experts == 0 || (p.num_experts as usize) > MOE_TRAIN_MAX_EXPERTS {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedMoeTrainOps",
                reason: format!(
                    "num_experts={} out of range 1..={MOE_TRAIN_MAX_EXPERTS}",
                    p.num_experts
                ),
            });
        }
        if p.top_k == 0 || (p.top_k as usize) > MOE_TRAIN_MAX_TOP_K || p.top_k > p.num_experts {
            return Err(BackendError::InvalidArgs {
                kernel: "SharedMoeTrainOps",
                reason: format!(
                    "top_k={} invalid for num_experts={}",
                    p.top_k, p.num_experts
                ),
            });
        }
        Ok(())
    }

    /// Device-side softmax + Top-K routing + histogram counts + probability sums + Z-loss accum.
    ///
    /// Note: callers MUST zero `expert_counts`, `expert_prob_sum`, and `z_loss_accum` beforehand.
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn router_topk_softmax_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        router_logits: B::View<'_>,
        softmax_probs: B::View<'_>,
        lse_out: B::View<'_>,
        topk_ids: B::View<'_>,
        topk_weights: B::View<'_>,
        expert_counts: B::View<'_>,
        expert_prob_sum: B::View<'_>,
        z_loss_accum: B::View<'_>,
        params: MoeRouterTrainParams,
    ) -> Result<()> {
        Self::validate_router(&params)?;
        let (n, e, k) = (
            params.num_tokens as usize,
            params.num_experts as usize,
            params.top_k as usize,
        );
        check_f32_bufs(
            "moe_router_topk_softmax_fwd",
            &[
                ("router_logits", router_logits.len_bytes(), n * e),
                ("softmax_probs", softmax_probs.len_bytes(), n * e),
                ("lse_out", lse_out.len_bytes(), n),
                ("topk_ids", topk_ids.len_bytes(), n * k),
                ("topk_weights", topk_weights.len_bytes(), n * k),
                ("expert_counts", expert_counts.len_bytes(), e),
                ("expert_prob_sum", expert_prob_sum.len_bytes(), e),
                ("z_loss_accum", z_loss_accum.len_bytes(), 1),
            ],
        )?;
        if n == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.router_topk_softmax_fwd)?;
        enc.set_buffer(0, router_logits)?;
        enc.set_buffer(1, softmax_probs)?;
        enc.set_buffer(2, lse_out)?;
        enc.set_buffer(3, topk_ids)?;
        enc.set_buffer(4, topk_weights)?;
        enc.set_buffer(5, expert_counts)?;
        enc.set_buffer(6, expert_prob_sum)?;
        enc.set_buffer(7, z_loss_accum)?;
        enc.set_bytes(8, &params)?;
        if self.is_cuda {
            enc.dispatch_threadgroups((n.div_ceil(256), 1, 1), (256, 1, 1))
        } else {
            enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
        }
    }

    /// Builds `expert_offsets[E+1]`, zeros `expert_cursor[E]`, builds homogeneous GPU expert tile
    /// work-tables (`tile_expert`, `tile_start`, `tile_rows`, `tile_count_out`), and writes
    /// `losses_out = [aux_loss, z_loss]` with zero host sync.
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn expert_prefix_tiles<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        expert_counts: B::View<'_>,
        expert_prob_sum: B::View<'_>,
        z_loss_accum: B::View<'_>,
        expert_offsets: B::View<'_>,
        expert_cursor: B::View<'_>,
        tile_expert: B::View<'_>,
        tile_start: B::View<'_>,
        tile_rows: B::View<'_>,
        tile_count_out: B::View<'_>,
        losses_out: B::View<'_>,
        params: MoeRouterTrainParams,
    ) -> Result<()> {
        Self::validate_router(&params)?;
        let (n, e, k) = (
            params.num_tokens as usize,
            params.num_experts as usize,
            params.top_k as usize,
        );
        let max_t = moe_max_tiles(n, k, e);
        check_f32_bufs(
            "moe_expert_prefix_tiles",
            &[
                ("expert_counts", expert_counts.len_bytes(), e),
                ("expert_prob_sum", expert_prob_sum.len_bytes(), e),
                ("z_loss_accum", z_loss_accum.len_bytes(), 1),
                ("expert_offsets", expert_offsets.len_bytes(), e + 1),
                ("expert_cursor", expert_cursor.len_bytes(), e),
                ("tile_expert", tile_expert.len_bytes(), max_t),
                ("tile_start", tile_start.len_bytes(), max_t),
                ("tile_rows", tile_rows.len_bytes(), max_t),
                ("tile_count_out", tile_count_out.len_bytes(), 1),
                ("losses_out", losses_out.len_bytes(), 2),
            ],
        )?;
        enc.set_kernel(&self.expert_prefix_tiles)?;
        enc.set_buffer(0, expert_counts)?;
        enc.set_buffer(1, expert_prob_sum)?;
        enc.set_buffer(2, z_loss_accum)?;
        enc.set_buffer(3, expert_offsets)?;
        enc.set_buffer(4, expert_cursor)?;
        enc.set_buffer(5, tile_expert)?;
        enc.set_buffer(6, tile_start)?;
        enc.set_buffer(7, tile_rows)?;
        enc.set_buffer(8, tile_count_out)?;
        enc.set_buffer(9, losses_out)?;
        enc.set_bytes(10, &params)?;
        enc.dispatch_threads((1, 1, 1), (1, 1, 1))
    }

    /// Permutes tokens `x[N, D]` into expert-contiguous `perm_x[N*K, D]` on GPU.
    ///
    /// # Errors
    /// Propagates encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn permute_tokens<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        topk_ids: B::View<'_>,
        expert_offsets: B::View<'_>,
        expert_cursor: B::View<'_>,
        perm_x: B::View<'_>,
        tok_k_to_slot: B::View<'_>,
        perm_to_tok: B::View<'_>,
        params: MoePermuteParams,
    ) -> Result<()> {
        if params.top_k == 0 || params.num_experts == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_permute_tokens",
                reason: "top_k and num_experts must be > 0".to_owned(),
            });
        }
        let (n, d, e, slots) = (
            params.num_tokens as usize,
            params.hidden_dim as usize,
            params.num_experts as usize,
            params.total_slots as usize,
        );
        check_f32_bufs(
            "moe_permute_tokens",
            &[
                ("x", x.len_bytes(), n * d),
                ("topk_ids", topk_ids.len_bytes(), slots),
                ("expert_offsets", expert_offsets.len_bytes(), e + 1),
                ("expert_cursor", expert_cursor.len_bytes(), e),
                ("perm_x", perm_x.len_bytes(), slots * d),
                ("tok_k_to_slot", tok_k_to_slot.len_bytes(), slots),
                ("perm_to_tok", perm_to_tok.len_bytes(), slots),
            ],
        )?;
        if slots == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.permute_tokens)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, topk_ids)?;
        enc.set_buffer(2, expert_offsets)?;
        enc.set_buffer(3, expert_cursor)?;
        enc.set_buffer(4, perm_x)?;
        enc.set_buffer(5, tok_k_to_slot)?;
        enc.set_buffer(6, perm_to_tok)?;
        enc.set_bytes(7, &params)?;
        if self.is_cuda {
            enc.dispatch_threadgroups((slots, 1, 1), (128, 1, 1))
        } else {
            enc.dispatch_threads((slots, 1, 1), (slots.min(256), 1, 1))
        }
    }

    /// Homogeneous expert-tiled grouped GEMM forward (`perm_x[S, in] @ W[e, out, in]^T`).
    ///
    /// # Errors
    /// Propagates encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_gemm_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        perm_x: B::View<'_>,
        expert_w: B::View<'_>,
        tile_expert: B::View<'_>,
        tile_start: B::View<'_>,
        tile_rows: B::View<'_>,
        tile_count: B::View<'_>,
        out_y: B::View<'_>,
        params: MoeGroupedGemmParams,
    ) -> Result<()> {
        let (slots, in_d, out_d, e, max_t) = (
            params.total_slots as usize,
            params.in_dim as usize,
            params.out_dim as usize,
            params.num_experts as usize,
            params.max_tiles as usize,
        );
        check_f32_bufs(
            "moe_grouped_gemm_fwd",
            &[
                ("perm_x", perm_x.len_bytes(), slots * in_d),
                ("expert_w", expert_w.len_bytes(), e * out_d * in_d),
                ("tile_expert", tile_expert.len_bytes(), max_t),
                ("tile_start", tile_start.len_bytes(), max_t),
                ("tile_rows", tile_rows.len_bytes(), max_t),
                ("tile_count", tile_count.len_bytes(), 1),
                ("out_y", out_y.len_bytes(), slots * out_d),
            ],
        )?;
        if slots == 0 || max_t == 0 || out_d == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.grouped_gemm_fwd)?;
        enc.set_buffer(0, perm_x)?;
        enc.set_buffer(1, expert_w)?;
        enc.set_buffer(2, tile_expert)?;
        enc.set_buffer(3, tile_start)?;
        enc.set_buffer(4, tile_rows)?;
        enc.set_buffer(5, tile_count)?;
        enc.set_buffer(6, out_y)?;
        enc.set_bytes(7, &params)?;
        if self.is_cuda {
            let gx = out_d.div_ceil(64);
            let gy = (slots.div_ceil(64) + e).min(max_t);
            enc.dispatch_threadgroups((gx, gy, 1), (128, 1, 1))
        } else {
            let gx = out_d.div_ceil(MOE_TRAIN_TILE_N);
            let gy = max_t;
            enc.dispatch_threadgroups((gx, gy, 1), (MOE_TRAIN_TILE_N, MOE_TRAIN_TILE_M, 1))
        }
    }

    /// Homogeneous expert-tiled grouped GEMM backward `dX` (`d_y[S, out] @ W[e, out, in]`).
    ///
    /// Set `params.act_mode = 1` to accumulate into `d_x`, or `0` to overwrite.
    ///
    /// # Errors
    /// Propagates encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_gemm_bwd_dx<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_y: B::View<'_>,
        expert_w: B::View<'_>,
        tile_expert: B::View<'_>,
        tile_start: B::View<'_>,
        tile_rows: B::View<'_>,
        tile_count: B::View<'_>,
        d_x: B::View<'_>,
        params: MoeGroupedGemmParams,
    ) -> Result<()> {
        let (slots, in_d, out_d, e, max_t) = (
            params.total_slots as usize,
            params.in_dim as usize,
            params.out_dim as usize,
            params.num_experts as usize,
            params.max_tiles as usize,
        );
        check_f32_bufs(
            "moe_grouped_gemm_bwd_dx",
            &[
                ("d_y", d_y.len_bytes(), slots * out_d),
                ("expert_w", expert_w.len_bytes(), e * out_d * in_d),
                ("tile_expert", tile_expert.len_bytes(), max_t),
                ("tile_start", tile_start.len_bytes(), max_t),
                ("tile_rows", tile_rows.len_bytes(), max_t),
                ("tile_count", tile_count.len_bytes(), 1),
                ("d_x", d_x.len_bytes(), slots * in_d),
            ],
        )?;
        if slots == 0 || max_t == 0 || in_d == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.grouped_gemm_bwd_dx)?;
        enc.set_buffer(0, d_y)?;
        enc.set_buffer(1, expert_w)?;
        enc.set_buffer(2, tile_expert)?;
        enc.set_buffer(3, tile_start)?;
        enc.set_buffer(4, tile_rows)?;
        enc.set_buffer(5, tile_count)?;
        enc.set_buffer(6, d_x)?;
        enc.set_bytes(7, &params)?;
        if self.is_cuda {
            let gx = in_d.div_ceil(64);
            let gy = (slots.div_ceil(64) + e).min(max_t);
            enc.dispatch_threadgroups((gx, gy, 1), (128, 1, 1))
        } else {
            let gx = in_d.div_ceil(MOE_TRAIN_TILE_N);
            let gy = max_t;
            enc.dispatch_threadgroups((gx, gy, 1), (MOE_TRAIN_TILE_N, MOE_TRAIN_TILE_M, 1))
        }
    }

    /// Homogeneous expert-tiled grouped GEMM backward `dW` (`d_w[e] += d_y[e]^T @ perm_x[e]`).
    ///
    /// # Errors
    /// Propagates encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_gemm_bwd_dw<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_y: B::View<'_>,
        perm_x: B::View<'_>,
        tile_expert: B::View<'_>,
        tile_start: B::View<'_>,
        tile_rows: B::View<'_>,
        tile_count: B::View<'_>,
        d_w: B::View<'_>,
        params: MoeGroupedGemmParams,
    ) -> Result<()> {
        let (slots, in_d, out_d, e, max_t) = (
            params.total_slots as usize,
            params.in_dim as usize,
            params.out_dim as usize,
            params.num_experts as usize,
            params.max_tiles as usize,
        );
        check_f32_bufs(
            "moe_grouped_gemm_bwd_dw",
            &[
                ("d_y", d_y.len_bytes(), slots * out_d),
                ("perm_x", perm_x.len_bytes(), slots * in_d),
                ("tile_expert", tile_expert.len_bytes(), max_t),
                ("tile_start", tile_start.len_bytes(), max_t),
                ("tile_rows", tile_rows.len_bytes(), max_t),
                ("tile_count", tile_count.len_bytes(), 1),
                ("d_w", d_w.len_bytes(), e * out_d * in_d),
            ],
        )?;
        if slots == 0 || max_t == 0 || in_d == 0 || out_d == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.grouped_gemm_bwd_dw)?;
        enc.set_buffer(0, d_y)?;
        enc.set_buffer(1, perm_x)?;
        enc.set_buffer(2, tile_expert)?;
        enc.set_buffer(3, tile_start)?;
        enc.set_buffer(4, tile_rows)?;
        enc.set_buffer(5, tile_count)?;
        enc.set_buffer(6, d_w)?;
        enc.set_bytes(7, &params)?;
        if self.is_cuda {
            let gx = in_d.div_ceil(64);
            let gy = out_d.div_ceil(64);
            let gz = (slots.div_ceil(64) + e).min(max_t);
            enc.dispatch_threadgroups((gx, gy, gz), (128, 1, 1))
        } else {
            let gx = in_d.div_ceil(MOE_TRAIN_TILE_N);
            let gy = out_d.div_ceil(MOE_TRAIN_TILE_M);
            let gz = max_t;
            enc.dispatch_threadgroups((gx, gy, gz), (MOE_TRAIN_TILE_N, MOE_TRAIN_TILE_M, 1))
        }
    }

    /// Weighted unpermutation & combine forward (`y[t] = sum_k w[t,k] * expert_out[slot]`).
    ///
    /// # Errors
    /// Propagates encoding errors.
    pub fn unpermute_combine_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        expert_out: B::View<'_>,
        tok_k_to_slot: B::View<'_>,
        topk_weights: B::View<'_>,
        y_out: B::View<'_>,
        params: MoePermuteParams,
    ) -> Result<()> {
        if params.top_k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_unpermute_combine_fwd",
                reason: "top_k must be > 0".to_owned(),
            });
        }
        let (n, d, slots) = (
            params.num_tokens as usize,
            params.hidden_dim as usize,
            params.total_slots as usize,
        );
        check_f32_bufs(
            "moe_unpermute_combine_fwd",
            &[
                ("expert_out", expert_out.len_bytes(), slots * d),
                ("tok_k_to_slot", tok_k_to_slot.len_bytes(), slots),
                ("topk_weights", topk_weights.len_bytes(), slots),
                ("y_out", y_out.len_bytes(), n * d),
            ],
        )?;
        if n == 0 || d == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.unpermute_combine_fwd)?;
        enc.set_buffer(0, expert_out)?;
        enc.set_buffer(1, tok_k_to_slot)?;
        enc.set_buffer(2, topk_weights)?;
        enc.set_buffer(3, y_out)?;
        enc.set_bytes(4, &params)?;
        if self.is_cuda {
            let gx = d.div_ceil(4).div_ceil(256);
            enc.dispatch_threadgroups((gx, n, 1), (256, 1, 1))
        } else {
            enc.dispatch_threads((d, n, 1), (d.min(16), n.min(16), 1))
        }
    }

    /// Weighted unpermutation & combine backward (`d_expert_out` + `d_topk_weights`).
    ///
    /// # Errors
    /// Propagates encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn unpermute_combine_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_y: B::View<'_>,
        expert_out: B::View<'_>,
        tok_k_to_slot: B::View<'_>,
        topk_weights: B::View<'_>,
        d_expert_out: B::View<'_>,
        d_topk_weights: B::View<'_>,
        params: MoePermuteParams,
    ) -> Result<()> {
        if params.top_k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_unpermute_combine_bwd",
                reason: "top_k must be > 0".to_owned(),
            });
        }
        let (n, d, slots) = (
            params.num_tokens as usize,
            params.hidden_dim as usize,
            params.total_slots as usize,
        );
        check_f32_bufs(
            "moe_unpermute_combine_bwd",
            &[
                ("d_y", d_y.len_bytes(), n * d),
                ("expert_out", expert_out.len_bytes(), slots * d),
                ("tok_k_to_slot", tok_k_to_slot.len_bytes(), slots),
                ("topk_weights", topk_weights.len_bytes(), slots),
                ("d_expert_out", d_expert_out.len_bytes(), slots * d),
                ("d_topk_weights", d_topk_weights.len_bytes(), slots),
            ],
        )?;
        if slots == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.unpermute_combine_bwd)?;
        enc.set_buffer(0, d_y)?;
        enc.set_buffer(1, expert_out)?;
        enc.set_buffer(2, tok_k_to_slot)?;
        enc.set_buffer(3, topk_weights)?;
        enc.set_buffer(4, d_expert_out)?;
        enc.set_buffer(5, d_topk_weights)?;
        enc.set_bytes(6, &params)?;
        if self.is_cuda {
            enc.dispatch_threadgroups((slots, 1, 1), (128, 1, 1))
        } else {
            enc.dispatch_threads((slots, 1, 1), (slots.min(256), 1, 1))
        }
    }

    /// Accumulates permuted `d_perm_x[slot, d]` back into `d_x[t, d]`.
    ///
    /// # Errors
    /// Propagates encoding errors.
    pub fn unpermute_dx<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        d_perm_x: B::View<'_>,
        tok_k_to_slot: B::View<'_>,
        d_x: B::View<'_>,
        params: MoePermuteParams,
    ) -> Result<()> {
        if params.top_k == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: "moe_unpermute_dx",
                reason: "top_k must be > 0".to_owned(),
            });
        }
        let (n, d, slots) = (
            params.num_tokens as usize,
            params.hidden_dim as usize,
            params.total_slots as usize,
        );
        check_f32_bufs(
            "moe_unpermute_dx",
            &[
                ("d_perm_x", d_perm_x.len_bytes(), slots * d),
                ("tok_k_to_slot", tok_k_to_slot.len_bytes(), slots),
                ("d_x", d_x.len_bytes(), n * d),
            ],
        )?;
        if n == 0 || d == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.unpermute_dx)?;
        enc.set_buffer(0, d_perm_x)?;
        enc.set_buffer(1, tok_k_to_slot)?;
        enc.set_buffer(2, d_x)?;
        enc.set_bytes(3, &params)?;
        if self.is_cuda {
            let gx = d.div_ceil(4).div_ceil(256);
            enc.dispatch_threadgroups((gx, n, 1), (256, 1, 1))
        } else {
            enc.dispatch_threads((d, n, 1), (d.min(16), n.min(16), 1))
        }
    }

    /// Exact router backward (softmax + top-K renorm + Switch Aux Loss + Router Z-Loss).
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn router_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        softmax_probs: B::View<'_>,
        lse_in: B::View<'_>,
        topk_ids: B::View<'_>,
        topk_weights: B::View<'_>,
        d_topk_weights: B::View<'_>,
        expert_counts: B::View<'_>,
        d_router_logits: B::View<'_>,
        params: MoeRouterTrainParams,
    ) -> Result<()> {
        Self::validate_router(&params)?;
        let (n, e, k) = (
            params.num_tokens as usize,
            params.num_experts as usize,
            params.top_k as usize,
        );
        check_f32_bufs(
            "moe_router_bwd",
            &[
                ("softmax_probs", softmax_probs.len_bytes(), n * e),
                ("lse_in", lse_in.len_bytes(), n),
                ("topk_ids", topk_ids.len_bytes(), n * k),
                ("topk_weights", topk_weights.len_bytes(), n * k),
                ("d_topk_weights", d_topk_weights.len_bytes(), n * k),
                ("expert_counts", expert_counts.len_bytes(), e),
                ("d_router_logits", d_router_logits.len_bytes(), n * e),
            ],
        )?;
        if n == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.router_bwd)?;
        enc.set_buffer(0, softmax_probs)?;
        enc.set_buffer(1, lse_in)?;
        enc.set_buffer(2, topk_ids)?;
        enc.set_buffer(3, topk_weights)?;
        enc.set_buffer(4, d_topk_weights)?;
        enc.set_buffer(5, expert_counts)?;
        enc.set_buffer(6, d_router_logits)?;
        enc.set_bytes(7, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }

    /// Elementwise `ReLU^2` forward (`max(x, 0)^2`, Nemotron-H MoE).
    ///
    /// # Errors
    /// Propagates encoding errors.
    pub fn relu2_act_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        let n_u32 = check_count_u32("moe_relu2_act_fwd", count)?;
        check_f32_bufs(
            "moe_relu2_act_fwd",
            &[("x", x.len_bytes(), count), ("y", y.len_bytes(), count)],
        )?;
        if count == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.relu2_act_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &n_u32)?;
        let work = if self.is_cuda {
            count.div_ceil(4)
        } else {
            count
        };
        enc.dispatch_threads((work, 1, 1), (work.min(256), 1, 1))
    }

    /// Elementwise `ReLU^2` backward (`2 * max(x, 0) * d_y`, Nemotron-H MoE).
    ///
    /// # Errors
    /// Propagates encoding errors.
    pub fn relu2_act_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        d_y: B::View<'_>,
        d_x: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        let n_u32 = check_count_u32("moe_relu2_act_bwd", count)?;
        check_f32_bufs(
            "moe_relu2_act_bwd",
            &[
                ("x", x.len_bytes(), count),
                ("d_y", d_y.len_bytes(), count),
                ("d_x", d_x.len_bytes(), count),
            ],
        )?;
        if count == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.relu2_act_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, d_y)?;
        enc.set_buffer(2, d_x)?;
        enc.set_bytes(3, &n_u32)?;
        let work = if self.is_cuda {
            count.div_ceil(4)
        } else {
            count
        };
        enc.dispatch_threads((work, 1, 1), (work.min(256), 1, 1))
    }

    /// Elementwise `SiLU` forward (`x * sigmoid(x)`).
    ///
    /// # Errors
    /// Propagates encoding errors.
    pub fn silu_act_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        y: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        let n_u32 = check_count_u32("moe_silu_act_fwd", count)?;
        check_f32_bufs(
            "moe_silu_act_fwd",
            &[("x", x.len_bytes(), count), ("y", y.len_bytes(), count)],
        )?;
        if count == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.silu_act_fwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, y)?;
        enc.set_bytes(2, &n_u32)?;
        let work = if self.is_cuda {
            count.div_ceil(4)
        } else {
            count
        };
        enc.dispatch_threads((work, 1, 1), (work.min(256), 1, 1))
    }

    /// Elementwise `SiLU` backward.
    ///
    /// # Errors
    /// Propagates encoding errors.
    pub fn silu_act_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        x: B::View<'_>,
        d_y: B::View<'_>,
        d_x: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        let n_u32 = check_count_u32("moe_silu_act_bwd", count)?;
        check_f32_bufs(
            "moe_silu_act_bwd",
            &[
                ("x", x.len_bytes(), count),
                ("d_y", d_y.len_bytes(), count),
                ("d_x", d_x.len_bytes(), count),
            ],
        )?;
        if count == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.silu_act_bwd)?;
        enc.set_buffer(0, x)?;
        enc.set_buffer(1, d_y)?;
        enc.set_buffer(2, d_x)?;
        enc.set_bytes(3, &n_u32)?;
        let work = if self.is_cuda {
            count.div_ceil(4)
        } else {
            count
        };
        enc.dispatch_threads((work, 1, 1), (work.min(256), 1, 1))
    }

    /// Elementwise `SwiGLU` forward (`silu(gate) * up`).
    ///
    /// # Errors
    /// Propagates encoding errors.
    pub fn swiglu_act_fwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate: B::View<'_>,
        up: B::View<'_>,
        out: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        let n_u32 = check_count_u32("moe_swiglu_act_fwd", count)?;
        check_f32_bufs(
            "moe_swiglu_act_fwd",
            &[
                ("gate", gate.len_bytes(), count),
                ("up", up.len_bytes(), count),
                ("out", out.len_bytes(), count),
            ],
        )?;
        if count == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.swiglu_act_fwd)?;
        enc.set_buffer(0, gate)?;
        enc.set_buffer(1, up)?;
        enc.set_buffer(2, out)?;
        enc.set_bytes(3, &n_u32)?;
        let work = if self.is_cuda {
            count.div_ceil(4)
        } else {
            count
        };
        enc.dispatch_threads((work, 1, 1), (work.min(256), 1, 1))
    }

    /// Elementwise `SwiGLU` backward (`d_gate`, `d_up`).
    ///
    /// # Errors
    /// Propagates encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_act_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        gate: B::View<'_>,
        up: B::View<'_>,
        d_out: B::View<'_>,
        d_gate: B::View<'_>,
        d_up: B::View<'_>,
        count: usize,
    ) -> Result<()> {
        let n_u32 = check_count_u32("moe_swiglu_act_bwd", count)?;
        check_f32_bufs(
            "moe_swiglu_act_bwd",
            &[
                ("gate", gate.len_bytes(), count),
                ("up", up.len_bytes(), count),
                ("d_out", d_out.len_bytes(), count),
                ("d_gate", d_gate.len_bytes(), count),
                ("d_up", d_up.len_bytes(), count),
            ],
        )?;
        if count == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.swiglu_act_bwd)?;
        enc.set_buffer(0, gate)?;
        enc.set_buffer(1, up)?;
        enc.set_buffer(2, d_out)?;
        enc.set_buffer(3, d_gate)?;
        enc.set_buffer(4, d_up)?;
        enc.set_bytes(5, &n_u32)?;
        let work = if self.is_cuda {
            count.div_ceil(4)
        } else {
            count
        };
        enc.dispatch_threads((work, 1, 1), (work.min(256), 1, 1))
    }

    /// Zero-sync device-scalar backward for Switch Aux Loss and Router Z-Loss into
    /// `d_router_logits`.
    ///
    /// # Errors
    /// Propagates validation or encoding errors.
    #[allow(clippy::too_many_arguments)]
    pub fn router_loss_bwd<E: KernelEncoder<B>>(
        &self,
        enc: &mut E,
        softmax_probs: B::View<'_>,
        lse_in: B::View<'_>,
        expert_counts: B::View<'_>,
        d_aux_scalar: B::View<'_>,
        d_z_scalar: B::View<'_>,
        d_router_logits: B::View<'_>,
        params: MoeRouterTrainParams,
    ) -> Result<()> {
        Self::validate_router(&params)?;
        let (n, e) = (params.num_tokens as usize, params.num_experts as usize);
        check_f32_bufs(
            "moe_router_loss_bwd",
            &[
                ("softmax_probs", softmax_probs.len_bytes(), n * e),
                ("lse_in", lse_in.len_bytes(), n),
                ("expert_counts", expert_counts.len_bytes(), e),
                ("d_aux_scalar", d_aux_scalar.len_bytes(), 1),
                ("d_z_scalar", d_z_scalar.len_bytes(), 1),
                ("d_router_logits", d_router_logits.len_bytes(), n * e),
            ],
        )?;
        if n == 0 {
            return Ok(());
        }
        enc.set_kernel(&self.router_loss_bwd)?;
        enc.set_buffer(0, softmax_probs)?;
        enc.set_buffer(1, lse_in)?;
        enc.set_buffer(2, expert_counts)?;
        enc.set_buffer(3, d_aux_scalar)?;
        enc.set_buffer(4, d_z_scalar)?;
        enc.set_buffer(5, d_router_logits)?;
        enc.set_bytes(6, &params)?;
        enc.dispatch_threads((n, 1, 1), (n.min(256), 1, 1))
    }
}
