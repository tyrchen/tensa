//! Multi-token expert-grouped NVFP4 `[1, 16]` and MXFP8 `[1, 32]` sparse MoE dispatchers
//! (`T >= 2`, up to 4 tokens sharing each active expert weight read).
//!
//! Keeps `crates/ops/src/nvfp.rs` concise while exposing zero-CPU-sync GPU route grouping
//! (`nvfp_moe_build_tiles_u32` -> `*_moe_gate_up_grouped_bf16` -> `*_moe_down_grouped_f32` ->
//! `nvfp_moe_reduce_pairs_f32`).

use tensa_core::{
    Backend, BackendError, CommandList, DeviceView, KernelEncoder, KernelLibrary, Result,
};

use crate::nvfp::{NvfpMoeParams, SharedNvfpOps, checked_mul2, checked_mul3, validate_moe_params};

/// Byte size of one `NvfpMoeTile` struct (`(2 + 8) * u32 = 40` bytes) in GPU work-tile scratch.
pub const NVFP_MOE_TILE_BYTES: usize = 40;

/// Maximum `num_experts` supported by the shared-memory route-grouping kernel.
pub const NVFP_MOE_GROUPED_MAX_EXPERTS: usize = 256;

/// Compiled multi-token expert-grouped NVFP4 / MXFP8 MoE kernels.
pub(crate) struct GroupedMoeKernels<B: Backend> {
    pub(crate) build_tiles: B::Kernel,
    pub(crate) nvfp4_gate_up: B::Kernel,
    pub(crate) nvfp4_down: B::Kernel,
    pub(crate) mxfp8_gate_up: B::Kernel,
    pub(crate) mxfp8_down: B::Kernel,
    pub(crate) nvfp4_gate_up_simt: Option<B::Kernel>,
    pub(crate) nvfp4_down_simt: Option<B::Kernel>,
    pub(crate) mxfp8_gate_up_simt: Option<B::Kernel>,
    pub(crate) mxfp8_down_simt: Option<B::Kernel>,
    pub(crate) nvfp4_gate_up_nax: Option<B::Kernel>,
    pub(crate) nvfp4_down_nax: Option<B::Kernel>,
    pub(crate) mxfp8_gate_up_nax: Option<B::Kernel>,
    pub(crate) mxfp8_down_nax: Option<B::Kernel>,
    pub(crate) reduce_pairs: B::Kernel,
}

impl<B: Backend> GroupedMoeKernels<B> {
    pub(crate) fn from_library(lib: &B::Library) -> Result<Self> {
        Ok(Self {
            build_tiles: lib.kernel("nvfp_moe_build_tiles_u32")?,
            nvfp4_gate_up: lib.kernel("nvfp4_moe_gate_up_grouped_bf16")?,
            nvfp4_down: lib.kernel("nvfp4_moe_down_grouped_f32")?,
            mxfp8_gate_up: lib.kernel("mxfp8_moe_gate_up_grouped_bf16")?,
            mxfp8_down: lib.kernel("mxfp8_moe_down_grouped_f32")?,
            nvfp4_gate_up_simt: lib.kernel("nvfp4_moe_gate_up_grouped_simt_bf16").ok(),
            nvfp4_down_simt: lib.kernel("nvfp4_moe_down_grouped_simt_f32").ok(),
            mxfp8_gate_up_simt: lib.kernel("mxfp8_moe_gate_up_grouped_simt_bf16").ok(),
            mxfp8_down_simt: lib.kernel("mxfp8_moe_down_grouped_simt_f32").ok(),
            nvfp4_gate_up_nax: lib.kernel("nvfp4_moe_gate_up_grouped_nax_bf16").ok(),
            nvfp4_down_nax: lib.kernel("nvfp4_moe_down_grouped_nax_f32").ok(),
            mxfp8_gate_up_nax: lib.kernel("mxfp8_moe_gate_up_grouped_nax_bf16").ok(),
            mxfp8_down_nax: lib.kernel("mxfp8_moe_down_grouped_nax_f32").ok(),
            reduce_pairs: lib.kernel("nvfp_moe_reduce_pairs_f32")?,
        })
    }
}

fn check_len(kernel: &'static str, name: &'static str, actual: usize, min: usize) -> Result<()> {
    if actual < min {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` too small: {actual} < required {min} bytes"),
        });
    }
    Ok(())
}

impl<B: Backend> SharedNvfpOps<B> {
    /// Encodes full multi-token expert-grouped NVFP4 `[1, 16]` sparse MoE (`Gate+Up+SiTU` +
    /// `Down+Combine`), grouping up to 4 tokens per active expert on GPU so each expert weight
    /// row is read once per 4 routed tokens.
    ///
    /// Automatically falls back to the optimal `T = 1` ungrouped path when `num_tokens == 1` or
    /// `num_experts > 256`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_forward_grouped_f32(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w13: B::View<'_>,
        ws13: B::View<'_>,
        amax13: B::View<'_>,
        w2: B::View<'_>,
        ws2: B::View<'_>,
        amax2: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        tiles_buf: B::View<'_>,
        tile_count_buf: B::View<'_>,
        partial_out_f32: B::View<'_>,
        p13: NvfpMoeParams,
        p2: NvfpMoeParams,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::nvfp4_moe_forward_grouped_f32";
        if p13.num_tokens <= 1 || (p13.num_experts as usize) > NVFP_MOE_GROUPED_MAX_EXPERTS {
            self.nvfp4_moe_gate_up_situ_bf16(
                enc,
                x_bf16,
                w13,
                ws13,
                amax13,
                B::reborrow(topk_idx_u32),
                B::reborrow(inter_bf16),
                p13,
            )?;
            enc.barrier()?;
            return self.nvfp4_moe_down_combine_f32(
                enc,
                inter_bf16,
                w2,
                ws2,
                amax2,
                topk_idx_u32,
                topk_w_f32,
                out_f32,
                p2,
            );
        }

        validate_moe_params(K_NAME, &p13, 16, true)?;
        validate_moe_params(K_NAME, &p2, 16, true)?;
        let pairs = checked_mul2(K_NAME, p13.num_tokens as usize, p13.top_k as usize)?;
        let e = p13.num_experts as usize;
        let d = p13.hidden_dim as usize;
        let inter = p13.inter_dim as usize;
        let rows_w13 = checked_mul3(K_NAME, e, 2, inter)?;
        let rows_w2 = checked_mul2(K_NAME, e, d)?;

        check_len(
            K_NAME,
            "x_bf16",
            x_bf16.len_bytes(),
            checked_mul3(K_NAME, p13.num_tokens as usize, d, 2)?,
        )?;
        check_len(
            K_NAME,
            "w13",
            w13.len_bytes(),
            checked_mul2(K_NAME, rows_w13, d / 2)?,
        )?;
        check_len(
            K_NAME,
            "ws13",
            ws13.len_bytes(),
            checked_mul2(K_NAME, rows_w13, d / 16)?,
        )?;
        check_len(
            K_NAME,
            "amax13",
            amax13.len_bytes(),
            checked_mul2(K_NAME, e, 4)?,
        )?;
        check_len(
            K_NAME,
            "w2",
            w2.len_bytes(),
            checked_mul2(K_NAME, rows_w2, inter / 2)?,
        )?;
        check_len(
            K_NAME,
            "ws2",
            ws2.len_bytes(),
            checked_mul2(K_NAME, rows_w2, inter / 16)?,
        )?;
        check_len(
            K_NAME,
            "amax2",
            amax2.len_bytes(),
            checked_mul2(K_NAME, e, 4)?,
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
            "inter_bf16",
            inter_bf16.len_bytes(),
            checked_mul3(K_NAME, pairs, inter, 2)?,
        )?;
        check_len(
            K_NAME,
            "out_f32",
            out_f32.len_bytes(),
            checked_mul3(K_NAME, p13.num_tokens as usize, d, 4)?,
        )?;
        check_len(
            K_NAME,
            "tiles_buf",
            tiles_buf.len_bytes(),
            checked_mul2(K_NAME, pairs, NVFP_MOE_TILE_BYTES)?,
        )?;
        check_len(K_NAME, "tile_count_buf", tile_count_buf.len_bytes(), 12)?;
        check_len(
            K_NAME,
            "partial_out_f32",
            partial_out_f32.len_bytes(),
            checked_mul3(K_NAME, pairs, d, 4)?,
        )?;

        // Exact tile upper bounds matching `nvfp_moe_build_tiles_u32`:
        // - SIMT remainder tiles (`cnt <= 2` on Metal, `<= 3` on CUDA): at most 1 per expert,
        //   bounded by `min(e, pairs)`.
        // - NAX / Tensor-Core tiles (`cnt >= 3` on Metal, `>= 4` on CUDA): each consumes >= 3 pairs
        //   on Metal (`<= pairs / 3`) and at most `floor(c_e / 8) + 1` per expert (`<= pairs / 8 +
        //   e`).
        // - Generic fallback (`TileCount[2] = simt_cnt + nax_cnt`): at most `ceil(c_e / 8)` per
        //   expert (`<= min(pairs, pairs / 8 + e)`).
        let simt_tile_bound = e.min(pairs).max(1);
        let max_nax_tiles = (pairs / 3).min(pairs / 8 + e).max(1);
        let total_tile_bound = pairs.min(pairs / 8 + e).max(1);
        // Metal's tile builder promotes any expert with `>= 3` routed pairs to NAX.
        let may_have_nax_tiles = pairs >= 3;

        // Pass 0: Partition active-expert 8-token tiles on GPU (`[0..simt)` + `[simt..total)`)
        enc.set_kernel(&self.grouped_moe.build_tiles)?;
        enc.set_buffer(0, B::reborrow(topk_idx_u32))?;
        enc.set_buffer(1, B::reborrow(tiles_buf))?;
        enc.set_buffer(2, B::reborrow(tile_count_buf))?;
        enc.set_bytes(3, &p13)?;
        enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1))?;
        enc.barrier()?;

        // Pass 1: Grouped NVFP4 Gate+Up+SiTU (zero-spill dual SIMT + Metal 4 NAX concurrent!)
        if d.is_multiple_of(32)
            && let (Some(k_simt), Some(k_nax)) = (
                &self.grouped_moe.nvfp4_gate_up_simt,
                &self.grouped_moe.nvfp4_gate_up_nax,
            )
        {
            enc.set_kernel(k_simt)?;
            enc.set_buffer(0, B::reborrow(x_bf16))?;
            enc.set_buffer(1, B::reborrow(w13))?;
            enc.set_buffer(2, B::reborrow(ws13))?;
            enc.set_buffer(3, B::reborrow(amax13))?;
            enc.set_buffer(4, B::reborrow(tiles_buf))?;
            enc.set_buffer(5, B::reborrow(tile_count_buf))?;
            enc.set_buffer(6, B::reborrow(inter_bf16))?;
            enc.set_bytes(7, &p13)?;
            enc.dispatch_threadgroups((inter.div_ceil(16), simt_tile_bound, 1), (128, 1, 1))?;

            if may_have_nax_tiles {
                enc.set_kernel(k_nax)?;
                enc.set_buffer(0, x_bf16)?;
                enc.set_buffer(1, w13)?;
                enc.set_buffer(2, ws13)?;
                enc.set_buffer(3, amax13)?;
                enc.set_buffer(4, B::reborrow(tiles_buf))?;
                enc.set_buffer(5, B::reborrow(tile_count_buf))?;
                enc.set_buffer(6, B::reborrow(inter_bf16))?;
                enc.set_bytes(7, &p13)?;
                enc.dispatch_threadgroups((inter.div_ceil(16), max_nax_tiles, 1), (128, 1, 1))?;
            }
        } else {
            enc.set_kernel(&self.grouped_moe.nvfp4_gate_up)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w13)?;
            enc.set_buffer(2, ws13)?;
            enc.set_buffer(3, amax13)?;
            enc.set_buffer(4, B::reborrow(tiles_buf))?;
            enc.set_buffer(5, B::reborrow(tile_count_buf))?;
            enc.set_buffer(6, B::reborrow(inter_bf16))?;
            enc.set_bytes(7, &p13)?;
            enc.dispatch_threadgroups((inter.div_ceil(16), total_tile_bound, 1), (128, 1, 1))?;
        }
        enc.barrier()?;

        // Pass 2: Grouped NVFP4 Down projection (zero-spill dual SIMT + Metal 4 NAX concurrent!)
        if inter.is_multiple_of(32)
            && let (Some(k_simt), Some(k_nax)) = (
                &self.grouped_moe.nvfp4_down_simt,
                &self.grouped_moe.nvfp4_down_nax,
            )
        {
            enc.set_kernel(k_simt)?;
            enc.set_buffer(0, B::reborrow(inter_bf16))?;
            enc.set_buffer(1, B::reborrow(w2))?;
            enc.set_buffer(2, B::reborrow(ws2))?;
            enc.set_buffer(3, B::reborrow(amax2))?;
            enc.set_buffer(4, B::reborrow(topk_w_f32))?;
            enc.set_buffer(5, B::reborrow(tiles_buf))?;
            enc.set_buffer(6, B::reborrow(tile_count_buf))?;
            enc.set_buffer(7, B::reborrow(partial_out_f32))?;
            enc.set_bytes(8, &p2)?;
            enc.dispatch_threadgroups((d.div_ceil(16), simt_tile_bound, 1), (128, 1, 1))?;

            if may_have_nax_tiles {
                enc.set_kernel(k_nax)?;
                enc.set_buffer(0, inter_bf16)?;
                enc.set_buffer(1, w2)?;
                enc.set_buffer(2, ws2)?;
                enc.set_buffer(3, amax2)?;
                enc.set_buffer(4, topk_w_f32)?;
                enc.set_buffer(5, tiles_buf)?;
                enc.set_buffer(6, tile_count_buf)?;
                enc.set_buffer(7, B::reborrow(partial_out_f32))?;
                enc.set_bytes(8, &p2)?;
                enc.dispatch_threadgroups((d.div_ceil(32), max_nax_tiles, 1), (128, 1, 1))?;
            }
        } else {
            enc.set_kernel(&self.grouped_moe.nvfp4_down)?;
            enc.set_buffer(0, inter_bf16)?;
            enc.set_buffer(1, w2)?;
            enc.set_buffer(2, ws2)?;
            enc.set_buffer(3, amax2)?;
            enc.set_buffer(4, topk_w_f32)?;
            enc.set_buffer(5, tiles_buf)?;
            enc.set_buffer(6, tile_count_buf)?;
            enc.set_buffer(7, B::reborrow(partial_out_f32))?;
            enc.set_bytes(8, &p2)?;
            enc.dispatch_threadgroups((d.div_ceil(16), total_tile_bound, 1), (128, 1, 1))?;
        }
        enc.barrier()?;

        // Pass 3: Deterministic top_k reduction -> Out[T, D]
        enc.set_kernel(&self.grouped_moe.reduce_pairs)?;
        enc.set_buffer(0, partial_out_f32)?;
        enc.set_buffer(1, topk_idx_u32)?;
        enc.set_buffer(2, out_f32)?;
        enc.set_bytes(3, &p2)?;
        enc.dispatch_threadgroups((d.div_ceil(128), p2.num_tokens as usize, 1), (128, 1, 1))
    }

    /// Encodes full multi-token expert-grouped MXFP8 `[1, 32]` sparse MoE (`Gate+Up+SiTU` +
    /// `Down+Combine`), grouping up to 4 tokens per active expert on GPU.
    ///
    /// Automatically falls back to the optimal `T = 1` ungrouped path when `num_tokens == 1` or
    /// `num_experts > 256`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid shapes or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_moe_forward_grouped_f32(
        &self,
        enc: &mut B::Batch,
        x_bf16: B::View<'_>,
        w13: B::View<'_>,
        ws13: B::View<'_>,
        w2: B::View<'_>,
        ws2: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        tiles_buf: B::View<'_>,
        tile_count_buf: B::View<'_>,
        partial_out_f32: B::View<'_>,
        params: NvfpMoeParams,
    ) -> Result<()> {
        const K_NAME: &str = "SharedNvfpOps::mxfp8_moe_forward_grouped_f32";
        if params.num_tokens <= 1 || (params.num_experts as usize) > NVFP_MOE_GROUPED_MAX_EXPERTS {
            self.mxfp8_moe_gate_up_situ_bf16(
                enc,
                x_bf16,
                w13,
                ws13,
                B::reborrow(topk_idx_u32),
                B::reborrow(inter_bf16),
                params,
            )?;
            enc.barrier()?;
            return self.mxfp8_moe_down_combine_f32(
                enc,
                inter_bf16,
                w2,
                ws2,
                topk_idx_u32,
                topk_w_f32,
                out_f32,
                params,
            );
        }

        validate_moe_params(K_NAME, &params, 32, false)?;
        let pairs = checked_mul2(K_NAME, params.num_tokens as usize, params.top_k as usize)?;
        let e = params.num_experts as usize;
        let d = params.hidden_dim as usize;
        let inter = params.inter_dim as usize;
        let rows_w13 = checked_mul3(K_NAME, e, 2, inter)?;
        let rows_w2 = checked_mul2(K_NAME, e, d)?;

        check_len(
            K_NAME,
            "x_bf16",
            x_bf16.len_bytes(),
            checked_mul3(K_NAME, params.num_tokens as usize, d, 2)?,
        )?;
        check_len(
            K_NAME,
            "w13",
            w13.len_bytes(),
            checked_mul2(K_NAME, rows_w13, d)?,
        )?;
        check_len(
            K_NAME,
            "ws13",
            ws13.len_bytes(),
            checked_mul2(K_NAME, rows_w13, d / 32)?,
        )?;
        check_len(
            K_NAME,
            "w2",
            w2.len_bytes(),
            checked_mul2(K_NAME, rows_w2, inter)?,
        )?;
        check_len(
            K_NAME,
            "ws2",
            ws2.len_bytes(),
            checked_mul2(K_NAME, rows_w2, inter / 32)?,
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
            "inter_bf16",
            inter_bf16.len_bytes(),
            checked_mul3(K_NAME, pairs, inter, 2)?,
        )?;
        check_len(
            K_NAME,
            "out_f32",
            out_f32.len_bytes(),
            checked_mul3(K_NAME, params.num_tokens as usize, d, 4)?,
        )?;
        check_len(
            K_NAME,
            "tiles_buf",
            tiles_buf.len_bytes(),
            checked_mul2(K_NAME, pairs, NVFP_MOE_TILE_BYTES)?,
        )?;
        check_len(K_NAME, "tile_count_buf", tile_count_buf.len_bytes(), 12)?;
        check_len(
            K_NAME,
            "partial_out_f32",
            partial_out_f32.len_bytes(),
            checked_mul3(K_NAME, pairs, d, 4)?,
        )?;

        let simt_tile_bound = e.min(pairs).max(1);
        let max_nax_tiles = (pairs / 3).min(pairs / 8 + e).max(1);
        let total_tile_bound = pairs.min(pairs / 8 + e).max(1);
        let may_have_nax_tiles = pairs >= 3;

        enc.set_kernel(&self.grouped_moe.build_tiles)?;
        enc.set_buffer(0, B::reborrow(topk_idx_u32))?;
        enc.set_buffer(1, B::reborrow(tiles_buf))?;
        enc.set_buffer(2, B::reborrow(tile_count_buf))?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1))?;
        enc.barrier()?;

        if d.is_multiple_of(64)
            && let (Some(k_simt), Some(k_nax)) = (
                &self.grouped_moe.mxfp8_gate_up_simt,
                &self.grouped_moe.mxfp8_gate_up_nax,
            )
        {
            enc.set_kernel(k_simt)?;
            enc.set_buffer(0, B::reborrow(x_bf16))?;
            enc.set_buffer(1, B::reborrow(w13))?;
            enc.set_buffer(2, B::reborrow(ws13))?;
            enc.set_buffer(3, B::reborrow(tiles_buf))?;
            enc.set_buffer(4, B::reborrow(tile_count_buf))?;
            enc.set_buffer(5, B::reborrow(inter_bf16))?;
            enc.set_bytes(6, &params)?;
            enc.dispatch_threadgroups((inter.div_ceil(16), simt_tile_bound, 1), (128, 1, 1))?;

            if may_have_nax_tiles {
                enc.set_kernel(k_nax)?;
                enc.set_buffer(0, x_bf16)?;
                enc.set_buffer(1, w13)?;
                enc.set_buffer(2, ws13)?;
                enc.set_buffer(3, B::reborrow(tiles_buf))?;
                enc.set_buffer(4, B::reborrow(tile_count_buf))?;
                enc.set_buffer(5, B::reborrow(inter_bf16))?;
                enc.set_bytes(6, &params)?;
                enc.dispatch_threadgroups((inter.div_ceil(32), max_nax_tiles, 1), (128, 1, 1))?;
            }
        } else {
            enc.set_kernel(&self.grouped_moe.mxfp8_gate_up)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w13)?;
            enc.set_buffer(2, ws13)?;
            enc.set_buffer(3, B::reborrow(tiles_buf))?;
            enc.set_buffer(4, B::reborrow(tile_count_buf))?;
            enc.set_buffer(5, B::reborrow(inter_bf16))?;
            enc.set_bytes(6, &params)?;
            enc.dispatch_threadgroups((inter.div_ceil(16), total_tile_bound, 1), (128, 1, 1))?;
        }
        enc.barrier()?;

        if inter.is_multiple_of(64)
            && let (Some(k_simt), Some(k_nax)) = (
                &self.grouped_moe.mxfp8_down_simt,
                &self.grouped_moe.mxfp8_down_nax,
            )
        {
            enc.set_kernel(k_simt)?;
            enc.set_buffer(0, B::reborrow(inter_bf16))?;
            enc.set_buffer(1, B::reborrow(w2))?;
            enc.set_buffer(2, B::reborrow(ws2))?;
            enc.set_buffer(3, B::reborrow(topk_w_f32))?;
            enc.set_buffer(4, B::reborrow(tiles_buf))?;
            enc.set_buffer(5, B::reborrow(tile_count_buf))?;
            enc.set_buffer(6, B::reborrow(partial_out_f32))?;
            enc.set_bytes(7, &params)?;
            enc.dispatch_threadgroups((d.div_ceil(16), simt_tile_bound, 1), (128, 1, 1))?;

            if may_have_nax_tiles {
                enc.set_kernel(k_nax)?;
                enc.set_buffer(0, inter_bf16)?;
                enc.set_buffer(1, w2)?;
                enc.set_buffer(2, ws2)?;
                enc.set_buffer(3, topk_w_f32)?;
                enc.set_buffer(4, tiles_buf)?;
                enc.set_buffer(5, tile_count_buf)?;
                enc.set_buffer(6, B::reborrow(partial_out_f32))?;
                enc.set_bytes(7, &params)?;
                enc.dispatch_threadgroups((d.div_ceil(64), max_nax_tiles, 1), (128, 1, 1))?;
            }
        } else {
            enc.set_kernel(&self.grouped_moe.mxfp8_down)?;
            enc.set_buffer(0, inter_bf16)?;
            enc.set_buffer(1, w2)?;
            enc.set_buffer(2, ws2)?;
            enc.set_buffer(3, topk_w_f32)?;
            enc.set_buffer(4, tiles_buf)?;
            enc.set_buffer(5, tile_count_buf)?;
            enc.set_buffer(6, B::reborrow(partial_out_f32))?;
            enc.set_bytes(7, &params)?;
            enc.dispatch_threadgroups((d.div_ceil(16), total_tile_bound, 1), (128, 1, 1))?;
        }
        enc.barrier()?;

        enc.set_kernel(&self.grouped_moe.reduce_pairs)?;
        enc.set_buffer(0, partial_out_f32)?;
        enc.set_buffer(1, topk_idx_u32)?;
        enc.set_buffer(2, out_f32)?;
        enc.set_bytes(3, &params)?;
        enc.dispatch_threadgroups(
            (d.div_ceil(128), params.num_tokens as usize, 1),
            (128, 1, 1),
        )
    }
}
