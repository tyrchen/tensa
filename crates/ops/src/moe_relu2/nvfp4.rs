//! NVFP4 `[1, 16]` 2-matrix ReLU² sparse MoE dispatch paths (SIMT, W4A16 TC, and SM120a
//! W4A4 PreQ TC) for [`SharedRelu2MoeOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, CommandList, DeviceView, KernelEncoder, Result};

use super::{
    Nvfp4QuantRowsParams, Relu2MoeParams, SharedRelu2MoeOps, align_up_256, check_len,
    checked_bytes, nvfp4_moe_preq_scratch_bytes, validate_moe_basic,
};
use crate::{
    nvfp::{NvfpMoeParams, SharedNvfpOps},
    nvfp_moe_grouped::{NVFP_MOE_GROUPED_MAX_EXPERTS, NVFP_MOE_TILE_BYTES},
};

impl<B: Backend> SharedRelu2MoeOps<B> {
    /// Encodes NVFP4 `[1, 16]` 2-matrix ReLU² MoE (`up_relu2` + `down_combine`), automatically
    /// using expert-grouped multi-token execution when `T >= 2` and optional tile scratch is
    /// supplied.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_relu2_forward_f32(
        &self,
        enc: &mut B::Batch,
        nvfp_ops: &SharedNvfpOps<B>,
        x_bf16: B::View<'_>,
        w1: B::View<'_>,
        ws1: B::View<'_>,
        amax1: B::View<'_>,
        w2: B::View<'_>,
        ws2: B::View<'_>,
        amax2: B::View<'_>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        self.nvfp4_moe_relu2_forward_w4a4_f32(
            enc,
            nvfp_ops,
            x_bf16,
            w1,
            ws1,
            amax1,
            w2,
            ws2,
            amax2,
            None,
            topk_idx_u32,
            topk_w_f32,
            inter_bf16,
            out_f32,
            grouped_scratch,
            p,
        )
    }

    /// Encodes NVFP4 `[1, 16]` 2-matrix ReLU² MoE with optional per-expert activation input
    /// scales `(in_scale1, in_scale2)` enabling Blackwell SM120a native hardware FP4 (W4A4)
    /// grouped Tensor Core execution when `nvfp_ops.has_sm120_w4a4()` is true.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_relu2_forward_w4a4_f32(
        &self,
        enc: &mut B::Batch,
        nvfp_ops: &SharedNvfpOps<B>,
        x_bf16: B::View<'_>,
        w1: B::View<'_>,
        ws1: B::View<'_>,
        amax1: B::View<'_>,
        w2: B::View<'_>,
        ws2: B::View<'_>,
        amax2: B::View<'_>,
        in_scales: Option<(B::View<'_>, B::View<'_>)>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        self.nvfp4_moe_relu2_forward_w4a4_preq_f32(
            enc,
            nvfp_ops,
            x_bf16,
            w1,
            ws1,
            amax1,
            w2,
            ws2,
            amax2,
            in_scales,
            topk_idx_u32,
            topk_w_f32,
            inter_bf16,
            out_f32,
            grouped_scratch,
            None,
            p,
        )
    }

    /// Encodes NVFP4 `[1, 16]` 2-matrix ReLU² MoE with optional pre-quantized activation scratch
    /// (`preq_buf`, sized by [`nvfp4_moe_preq_scratch_bytes`]) so Blackwell SM120a W4A4 grouped
    /// Tensor Core prefill (`T >= 17`) quantizes `X` and `Inter` ONCE per layer instead of inside
    /// every N-tile CTA, while batched decode (`2 <= T <= 16`) runs in a single zero-spill SIMT
    /// pass up to `cnt <= 8`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_relu2_forward_w4a4_preq_f32(
        &self,
        enc: &mut B::Batch,
        nvfp_ops: &SharedNvfpOps<B>,
        x_bf16: B::View<'_>,
        w1: B::View<'_>,
        ws1: B::View<'_>,
        amax1: B::View<'_>,
        w2: B::View<'_>,
        ws2: B::View<'_>,
        amax2: B::View<'_>,
        in_scales: Option<(B::View<'_>, B::View<'_>)>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        preq_buf: Option<B::View<'_>>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        self.nvfp4_moe_relu2_forward_w4a4_preq_a_f32(
            enc,
            nvfp_ops,
            x_bf16,
            w1,
            ws1,
            amax1,
            w2,
            ws2,
            amax2,
            in_scales,
            topk_idx_u32,
            topk_w_f32,
            inter_bf16,
            out_f32,
            grouped_scratch,
            preq_buf,
            None,
            p,
        )
    }

    /// Variant of [`Self::nvfp4_moe_relu2_forward_w4a4_preq_f32`] accepting an optional
    /// already-quantized input buffer `x_preq_ready` (`[pk | sf | row_scale]` for `x_bf16`) so
    /// the Up pass skips `nvfp4_quant_rows_bf16(x_bf16)` when fused RMSNorm already produced it.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_relu2_forward_w4a4_preq_a_f32(
        &self,
        enc: &mut B::Batch,
        nvfp_ops: &SharedNvfpOps<B>,
        x_bf16: B::View<'_>,
        w1: B::View<'_>,
        ws1: B::View<'_>,
        amax1: B::View<'_>,
        w2: B::View<'_>,
        ws2: B::View<'_>,
        amax2: B::View<'_>,
        in_scales: Option<(B::View<'_>, B::View<'_>)>,
        topk_idx_u32: B::View<'_>,
        topk_w_f32: B::View<'_>,
        inter_bf16: B::View<'_>,
        out_f32: B::View<'_>,
        grouped_scratch: Option<(B::View<'_>, B::View<'_>, B::View<'_>)>,
        preq_buf: Option<B::View<'_>>,
        x_preq_ready: Option<B::View<'_>>,
        p: Relu2MoeParams,
    ) -> Result<()> {
        const K: &str = "SharedRelu2MoeOps::nvfp4_moe_relu2_forward_f32";
        validate_moe_basic(K, &p)?;
        let t = p.num_tokens as usize;
        let k = p.top_k as usize;
        let d = p.hidden_dim as usize;
        let inter = p.inter_dim as usize;
        let e = p.num_experts as usize;
        if !d.is_multiple_of(16)
            || !inter.is_multiple_of(16)
            || !p.outer_denom.is_finite()
            || p.outer_denom <= 0.0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "NVFP4 MoE requires hidden_dim & inter_dim multiples of 16 and \
                         outer_denom > 0"
                    .to_owned(),
            });
        }
        let pairs = t * k;
        check_len(K, "x", x_bf16.len_bytes(), checked_bytes(K, &[t, d], 2)?)?;
        check_len(
            K,
            "w1",
            w1.len_bytes(),
            checked_bytes(K, &[e, inter, d / 2], 1)?,
        )?;
        check_len(
            K,
            "ws1",
            ws1.len_bytes(),
            checked_bytes(K, &[e, inter, d / 16], 1)?,
        )?;
        check_len(K, "amax1", amax1.len_bytes(), checked_bytes(K, &[e], 4)?)?;
        check_len(
            K,
            "w2",
            w2.len_bytes(),
            checked_bytes(K, &[e, d, inter / 2], 1)?,
        )?;
        check_len(
            K,
            "ws2",
            ws2.len_bytes(),
            checked_bytes(K, &[e, d, inter / 16], 1)?,
        )?;
        check_len(K, "amax2", amax2.len_bytes(), checked_bytes(K, &[e], 4)?)?;
        check_len(
            K,
            "topk_idx",
            topk_idx_u32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "topk_w",
            topk_w_f32.len_bytes(),
            checked_bytes(K, &[pairs], 4)?,
        )?;
        check_len(
            K,
            "inter",
            inter_bf16.len_bytes(),
            checked_bytes(K, &[pairs, inter], 2)?,
        )?;
        check_len(K, "out", out_f32.len_bytes(), checked_bytes(K, &[t, d], 4)?)?;

        let nvfp_p = NvfpMoeParams {
            num_tokens: p.num_tokens,
            top_k: p.top_k,
            hidden_dim: p.hidden_dim,
            inter_dim: p.inter_dim,
            gate_softcap: 1.0,
            up_softcap: 1.0,
            outer_denom: p.outer_denom,
            num_experts: p.num_experts,
        };

        if t >= 2
            && e <= NVFP_MOE_GROUPED_MAX_EXPERTS
            && let Some((tiles_buf, tile_count_buf, partial_out_f32)) = grouped_scratch
        {
            check_len(
                K,
                "tiles",
                tiles_buf.len_bytes(),
                checked_bytes(K, &[pairs], NVFP_MOE_TILE_BYTES)?,
            )?;
            check_len(K, "tile_count", tile_count_buf.len_bytes(), 12)?;
            check_len(
                K,
                "partial_out",
                partial_out_f32.len_bytes(),
                checked_bytes(K, &[pairs, d], 4)?,
            )?;

            // Dual-zone CSR SIMT + SM80+/SM120a Tensor Core grouped NVFP4 path:
            //   - Batched decode (`2 <= T <= 16`): `simt_max = 8` routes nearly all active experts
            //     to the zero-spill 128-bit vectorized SIMT pass with 4x weight reuse in registers.
            //   - Prefill (`T >= 17`): `simt_max = 4` + pre-quantized 3-stage `cp.async` SM120a
            //     W4A4 Tensor Core kernels (`nvfp4_quant_rows_bf16` overlapped with tile build /
            //     SIMT down) eliminates 29x/42x redundant activation quantization across N-tiles.
            if d.is_multiple_of(32)
                && inter.is_multiple_of(32)
                && let (Some(csr_up), Some(csr_down), Some(tc_up), Some(tc_down)) = (
                    &self.nvfp4_up_relu2_csr,
                    &self.nvfp4_down_csr,
                    &self.nvfp4_up_relu2_grouped_nax,
                    &self.nvfp4_down_grouped_nax,
                )
            {
                let preq_need = nvfp4_moe_preq_scratch_bytes(t, pairs, d, inter);
                let has_w4a4_preq = t >= 8
                    && nvfp_ops.has_sm120_w4a4()
                    && d.is_multiple_of(64)
                    && inter.is_multiple_of(64)
                    && self.nvfp4_quant_rows.is_some()
                    && preq_buf
                        .as_ref()
                        .is_some_and(|b| b.len_bytes() >= preq_need);
                let use_preq_128x64 = has_w4a4_preq
                    && t >= 1024
                    && self.nvfp4_up_relu2_csr_w4a4_preq_128x64.is_some()
                    && self.nvfp4_down_csr_w4a4_preq_128x64.is_some();
                let use_preq_64x128 = has_w4a4_preq
                    && !use_preq_128x64
                    && t >= 256
                    && self.nvfp4_up_relu2_csr_w4a4_preq_64x128.is_some()
                    && self.nvfp4_down_csr_w4a4_preq_64x128.is_some();
                let use_preq_16x32 = has_w4a4_preq
                    && !use_preq_128x64
                    && !use_preq_64x128
                    && self.nvfp4_up_relu2_csr_w4a4_preq_16x32.is_some()
                    && self.nvfp4_down_csr_w4a4_preq_16x32.is_some();
                let use_any_preq = use_preq_128x64 || use_preq_64x128 || use_preq_16x32;
                let has_w4a16_tc = !use_any_preq
                    && d.is_multiple_of(64)
                    && inter.is_multiple_of(64)
                    && self.moe_zero_f32.is_some();
                let use_w4a16_128x128 = has_w4a16_tc
                    && pairs >= e * 24
                    && self.nvfp4_up_relu2_csr_w4a16_128x128.is_some()
                    && self.nvfp4_down_csr_w4a16_128x128_atomic.is_some();
                let use_w4a16_16x64 = has_w4a16_tc
                    && !use_w4a16_128x128
                    && t >= 4
                    && self.nvfp4_up_relu2_csr_w4a16_16x64.is_some()
                    && self.nvfp4_down_csr_w4a16_16x64_atomic.is_some();
                let use_any_w4a16 = use_w4a16_128x128 || use_w4a16_16x64;

                // Mode selection:
                //   - SM120a (`use_any_preq`): native W4A4 PreQ TC (`128x64`, `64x128`, `16x32`).
                //   - SM80+/SM89/SM90 (`use_any_w4a16`): Marlin W4A16 TC (`128x128x32` when avg
                //     tokens/expert >= 24 for long prefill, `16x64x64` FP16 TC for decode/warm)
                //     + direct L2-cached `red.global.add.f32` Down (eliminates 54k-CTA SIMT and
                //     `PartialOut` HBM roundtrip!).
                let (pad0_mode, run_simt, tc_tile_m): (u32, bool, usize) =
                    if use_preq_128x64 || use_w4a16_128x128 {
                        (128, false, 128)
                    } else if use_preq_64x128 {
                        (64, false, 64)
                    } else if use_preq_16x32 || use_w4a16_16x64 {
                        (160, false, 16)
                    } else if t <= 16 {
                        (16, true, 32)
                    } else {
                        (4, true, 32)
                    };
                let mut p_grouped = p;
                p_grouped.pad0 = pad0_mode;
                let tiles_bytes = pairs * 16;
                let sorted_bytes = pairs * 4;
                let tiles_v = tiles_buf.subslice(0, tiles_bytes)?;
                let sorted_v = tiles_buf.subslice(tiles_bytes, sorted_bytes)?;

                let simt_tile_bound = if run_simt { e.min(pairs).max(1) } else { 0 };
                let nax_tile_bound = if !run_simt {
                    pairs.min(pairs / tc_tile_m + e).max(1)
                } else if t <= 16 {
                    0
                } else {
                    (pairs / 5).min(pairs / 32 + e)
                };

                let use_atomic_down = !run_simt
                    && self.moe_zero_f32.is_some()
                    && (use_any_w4a16
                        || (use_preq_128x64
                            && self.nvfp4_down_csr_w4a4_preq_128x64_atomic.is_some())
                        || (use_preq_64x128
                            && self.nvfp4_down_csr_w4a4_preq_64x128_atomic.is_some())
                        || (use_preq_16x32
                            && self.nvfp4_down_csr_w4a4_preq_16x32_atomic.is_some()));
                let use_simt_atomic_down = run_simt
                    && nax_tile_bound == 0
                    && self.moe_zero_f32.is_some()
                    && self.nvfp4_down_csr_atomic.is_some();

                let use_w4a4_preq = use_any_preq && nax_tile_bound > 0;
                if let Some((_, is2)) = in_scales
                    && use_w4a4_preq
                {
                    check_len(K, "in_scale2", is2.len_bytes(), checked_bytes(K, &[e], 4)?)?;
                }

                enc.set_kernel(&self.mlx_build_tiles)?;
                enc.set_buffer(0, B::reborrow(topk_idx_u32))?;
                enc.set_buffer(1, B::reborrow(tiles_v))?;
                enc.set_buffer(2, B::reborrow(sorted_v))?;
                enc.set_buffer(3, B::reborrow(tile_count_buf))?;
                enc.set_bytes(4, &p_grouped)?;
                enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1))?;

                if (use_atomic_down || use_simt_atomic_down)
                    && let Some(ref k_zero) = self.moe_zero_f32
                {
                    let count_u32 =
                        u32::try_from(t * d).map_err(|_| BackendError::InvalidArgs {
                            kernel: K,
                            reason: "moe_zero_f32 count overflow".to_owned(),
                        })?;
                    enc.set_kernel(k_zero)?;
                    enc.set_buffer(0, B::reborrow(out_f32))?;
                    enc.set_bytes(1, &count_u32)?;
                    enc.dispatch_threadgroups(
                        ((t * d).div_ceil(4).div_ceil(256), 1, 1),
                        (256, 1, 1),
                    )?;
                }

                let x_pk_len = align_up_256(t * (d / 2));
                let x_sf_len = align_up_256(t * (d / 16));
                let x_sc_len = align_up_256(t * 4);
                let x_preq_need = x_pk_len + x_sf_len + x_sc_len;
                let x_preq_supplied = x_preq_ready
                    .as_ref()
                    .filter(|b| b.len_bytes() >= x_preq_need)
                    .copied();

                if use_w4a4_preq
                    && x_preq_supplied.is_none()
                    && let (Some(k_quant), Some(pbuf)) = (&self.nvfp4_quant_rows, preq_buf.as_ref())
                {
                    let x_pk = pbuf.subslice(0, x_pk_len)?;
                    let x_sf = pbuf.subslice(x_pk_len, x_sf_len)?;
                    let x_sc = pbuf.subslice(x_pk_len + x_sf_len, x_sc_len)?;
                    let qp = Nvfp4QuantRowsParams {
                        num_rows: t as u32,
                        k_dim: d as u32,
                        pad0: 0,
                        pad1: 0,
                    };
                    enc.set_kernel(k_quant)?;
                    enc.set_buffer(0, B::reborrow(x_bf16))?;
                    enc.set_buffer(1, x_pk)?;
                    enc.set_buffer(2, x_sf)?;
                    enc.set_buffer(3, x_sc)?;
                    enc.set_bytes(4, &qp)?;
                    enc.dispatch_threadgroups((t, 1, 1), (128, 1, 1))?;
                }
                enc.barrier()?;

                if simt_tile_bound > 0 {
                    enc.set_kernel(csr_up)?;
                    enc.set_buffer(0, B::reborrow(x_bf16))?;
                    enc.set_buffer(1, B::reborrow(w1))?;
                    enc.set_buffer(2, B::reborrow(ws1))?;
                    enc.set_buffer(3, B::reborrow(amax1))?;
                    enc.set_buffer(4, B::reborrow(tiles_v))?;
                    enc.set_buffer(5, B::reborrow(sorted_v))?;
                    enc.set_buffer(6, B::reborrow(tile_count_buf))?;
                    enc.set_buffer(7, B::reborrow(inter_bf16))?;
                    enc.set_bytes(8, &p_grouped)?;
                    enc.dispatch_threadgroups(
                        (inter.div_ceil(8), simt_tile_bound, 1),
                        (128, 1, 1),
                    )?;
                }

                let up_preq_src = x_preq_supplied
                    .map(B::reborrow)
                    .or_else(|| preq_buf.map(B::reborrow));
                let mut inter_preq_ready = false;
                let fused_up_fp4_kern = if use_preq_128x64 {
                    self.nvfp4_up_relu2_fp4_csr_w4a4_preq_128x64.as_ref()
                } else if use_preq_64x128 {
                    self.nvfp4_up_relu2_fp4_csr_w4a4_preq_64x128.as_ref()
                } else if use_preq_16x32 {
                    self.nvfp4_up_relu2_fp4_csr_w4a4_preq_16x32.as_ref()
                } else {
                    None
                };
                if nax_tile_bound > 0 {
                    if let (Some(w4_fp4_up), Some(xbuf), Some(ibuf), Some((_, is2))) = (
                        fused_up_fp4_kern,
                        x_preq_supplied.as_ref(),
                        preq_buf.as_ref(),
                        in_scales,
                    ) {
                        let x_pk = xbuf.subslice(0, x_pk_len)?;
                        let x_sf = xbuf.subslice(x_pk_len, x_sf_len)?;
                        let x_sc = xbuf.subslice(x_pk_len + x_sf_len, x_sc_len)?;
                        let i_pk_len = align_up_256(pairs * (inter / 2));
                        let i_sf_len = align_up_256(pairs * (inter / 16));
                        let i_sc_len = align_up_256(pairs * 4);
                        let i_pk = ibuf.subslice(0, i_pk_len)?;
                        let i_sf = ibuf.subslice(i_pk_len, i_sf_len)?;
                        let i_sc = ibuf.subslice(i_pk_len + i_sf_len, i_sc_len)?;
                        let (bn, threads) = if use_preq_128x64 {
                            (64usize, 256usize)
                        } else if use_preq_64x128 {
                            (128usize, 256usize)
                        } else {
                            (32usize, 128usize)
                        };
                        enc.set_kernel(w4_fp4_up)?;
                        enc.set_buffer(0, x_pk)?;
                        enc.set_buffer(1, x_sf)?;
                        enc.set_buffer(2, x_sc)?;
                        enc.set_buffer(3, w1)?;
                        enc.set_buffer(4, ws1)?;
                        enc.set_buffer(5, amax1)?;
                        enc.set_buffer(6, is2)?;
                        enc.set_buffer(7, B::reborrow(tiles_v))?;
                        enc.set_buffer(8, B::reborrow(sorted_v))?;
                        enc.set_buffer(9, B::reborrow(tile_count_buf))?;
                        enc.set_buffer(10, i_pk)?;
                        enc.set_buffer(11, i_sf)?;
                        enc.set_buffer(12, i_sc)?;
                        enc.set_bytes(13, &p_grouped)?;
                        enc.dispatch_threadgroups(
                            (inter.div_ceil(bn), nax_tile_bound, 1),
                            (threads, 1, 1),
                        )?;
                        inter_preq_ready = true;
                    } else if let (Some(w4_preq_up), Some(pbuf)) = (
                        if use_preq_128x64 {
                            self.nvfp4_up_relu2_csr_w4a4_preq_128x64.as_ref()
                        } else if use_preq_64x128 {
                            self.nvfp4_up_relu2_csr_w4a4_preq_64x128.as_ref()
                        } else if use_preq_16x32 {
                            self.nvfp4_up_relu2_csr_w4a4_preq_16x32.as_ref()
                        } else {
                            None
                        },
                        up_preq_src.as_ref(),
                    ) {
                        let x_pk = pbuf.subslice(0, x_pk_len)?;
                        let x_sf = pbuf.subslice(x_pk_len, x_sf_len)?;
                        let x_sc = pbuf.subslice(x_pk_len + x_sf_len, x_sc_len)?;
                        let (bn, threads) = if use_preq_128x64 {
                            (64usize, 256usize)
                        } else if use_preq_64x128 {
                            (128usize, 256usize)
                        } else {
                            (32usize, 128usize)
                        };
                        enc.set_kernel(w4_preq_up)?;
                        enc.set_buffer(0, x_pk)?;
                        enc.set_buffer(1, x_sf)?;
                        enc.set_buffer(2, x_sc)?;
                        enc.set_buffer(3, w1)?;
                        enc.set_buffer(4, ws1)?;
                        enc.set_buffer(5, amax1)?;
                        enc.set_buffer(6, B::reborrow(tiles_v))?;
                        enc.set_buffer(7, B::reborrow(sorted_v))?;
                        enc.set_buffer(8, B::reborrow(tile_count_buf))?;
                        enc.set_buffer(9, B::reborrow(inter_bf16))?;
                        enc.set_bytes(10, &p_grouped)?;
                        enc.dispatch_threadgroups(
                            (inter.div_ceil(bn), nax_tile_bound, 1),
                            (threads, 1, 1),
                        )?;
                    } else if let Some((w4a16_up, bn, threads, max_ctas)) = if use_w4a16_128x128 {
                        self.nvfp4_up_relu2_csr_w4a16_128x128
                            .as_ref()
                            .map(|k| (k, 128usize, 256usize, 216usize))
                    } else if use_w4a16_16x64 {
                        self.nvfp4_up_relu2_csr_w4a16_16x64
                            .as_ref()
                            .map(|k| (k, 64usize, 128usize, 864usize))
                    } else {
                        None
                    } {
                        enc.set_kernel(w4a16_up)?;
                        enc.set_buffer(0, x_bf16)?;
                        enc.set_buffer(1, w1)?;
                        enc.set_buffer(2, ws1)?;
                        enc.set_buffer(3, amax1)?;
                        enc.set_buffer(4, B::reborrow(tiles_v))?;
                        enc.set_buffer(5, B::reborrow(sorted_v))?;
                        enc.set_buffer(6, B::reborrow(tile_count_buf))?;
                        enc.set_buffer(7, B::reborrow(inter_bf16))?;
                        enc.set_bytes(8, &p_grouped)?;
                        let persistent_ctas = (inter.div_ceil(bn) * nax_tile_bound).min(max_ctas);
                        enc.dispatch_threadgroups((persistent_ctas, 1, 1), (threads, 1, 1))?;
                    } else {
                        enc.set_kernel(tc_up)?;
                        enc.set_buffer(0, x_bf16)?;
                        enc.set_buffer(1, w1)?;
                        enc.set_buffer(2, ws1)?;
                        enc.set_buffer(3, amax1)?;
                        enc.set_buffer(4, B::reborrow(tiles_v))?;
                        enc.set_buffer(5, B::reborrow(sorted_v))?;
                        enc.set_buffer(6, B::reborrow(tile_count_buf))?;
                        enc.set_buffer(7, B::reborrow(inter_bf16))?;
                        enc.set_bytes(8, &p_grouped)?;
                        enc.dispatch_threadgroups(
                            (inter.div_ceil(64), nax_tile_bound, 1),
                            (128, 1, 1),
                        )?;
                    }
                }
                enc.barrier()?;

                if simt_tile_bound > 0 {
                    if use_simt_atomic_down
                        && let Some(ref csr_down_atomic) = self.nvfp4_down_csr_atomic
                    {
                        enc.set_kernel(csr_down_atomic)?;
                        enc.set_buffer(0, B::reborrow(inter_bf16))?;
                        enc.set_buffer(1, B::reborrow(w2))?;
                        enc.set_buffer(2, B::reborrow(ws2))?;
                        enc.set_buffer(3, B::reborrow(amax2))?;
                        enc.set_buffer(4, B::reborrow(tiles_v))?;
                        enc.set_buffer(5, B::reborrow(sorted_v))?;
                        enc.set_buffer(6, B::reborrow(tile_count_buf))?;
                        enc.set_buffer(7, B::reborrow(topk_w_f32))?;
                        enc.set_buffer(8, B::reborrow(out_f32))?;
                        enc.set_bytes(9, &p_grouped)?;
                        enc.dispatch_threadgroups(
                            (d.div_ceil(8), simt_tile_bound, 1),
                            (128, 1, 1),
                        )?;
                        return Ok(());
                    }
                    enc.set_kernel(csr_down)?;
                    enc.set_buffer(0, B::reborrow(inter_bf16))?;
                    enc.set_buffer(1, B::reborrow(w2))?;
                    enc.set_buffer(2, B::reborrow(ws2))?;
                    enc.set_buffer(3, B::reborrow(amax2))?;
                    enc.set_buffer(4, B::reborrow(tiles_v))?;
                    enc.set_buffer(5, B::reborrow(sorted_v))?;
                    enc.set_buffer(6, B::reborrow(tile_count_buf))?;
                    enc.set_buffer(7, B::reborrow(topk_w_f32))?;
                    enc.set_buffer(8, B::reborrow(partial_out_f32))?;
                    enc.set_bytes(9, &p_grouped)?;
                    enc.dispatch_threadgroups((d.div_ceil(8), simt_tile_bound, 1), (128, 1, 1))?;
                }

                if nax_tile_bound > 0 {
                    if let (Some(k_quant), Some(w4_preq_dn), Some(pbuf)) = (
                        self.nvfp4_quant_rows.as_ref(),
                        if use_preq_128x64 {
                            if use_atomic_down {
                                self.nvfp4_down_csr_w4a4_preq_128x64_atomic.as_ref()
                            } else {
                                self.nvfp4_down_csr_w4a4_preq_128x64.as_ref()
                            }
                        } else if use_preq_64x128 {
                            if use_atomic_down {
                                self.nvfp4_down_csr_w4a4_preq_64x128_atomic.as_ref()
                            } else {
                                self.nvfp4_down_csr_w4a4_preq_64x128.as_ref()
                            }
                        } else if use_preq_16x32 {
                            if use_atomic_down {
                                self.nvfp4_down_csr_w4a4_preq_16x32_atomic.as_ref()
                            } else {
                                self.nvfp4_down_csr_w4a4_preq_16x32.as_ref()
                            }
                        } else {
                            None
                        },
                        preq_buf.as_ref(),
                    ) {
                        let i_pk_len = align_up_256(pairs * (inter / 2));
                        let i_sf_len = align_up_256(pairs * (inter / 16));
                        let i_sc_len = align_up_256(pairs * 4);
                        let i_pk = pbuf.subslice(0, i_pk_len)?;
                        let i_sf = pbuf.subslice(i_pk_len, i_sf_len)?;
                        let i_sc = pbuf.subslice(i_pk_len + i_sf_len, i_sc_len)?;
                        if !inter_preq_ready {
                            let qp = Nvfp4QuantRowsParams {
                                num_rows: pairs as u32,
                                k_dim: inter as u32,
                                pad0: 0,
                                pad1: 0,
                            };
                            enc.set_kernel(k_quant)?;
                            enc.set_buffer(0, inter_bf16)?;
                            enc.set_buffer(1, B::reborrow(i_pk))?;
                            enc.set_buffer(2, B::reborrow(i_sf))?;
                            enc.set_buffer(3, B::reborrow(i_sc))?;
                            enc.set_bytes(4, &qp)?;
                            enc.dispatch_threadgroups((pairs, 1, 1), (128, 1, 1))?;
                            enc.barrier()?;
                        }

                        let (bn, threads) = if use_preq_128x64 {
                            (64usize, 256usize)
                        } else if use_preq_64x128 {
                            (128usize, 256usize)
                        } else {
                            (32usize, 128usize)
                        };
                        enc.set_kernel(w4_preq_dn)?;
                        enc.set_buffer(0, i_pk)?;
                        enc.set_buffer(1, i_sf)?;
                        enc.set_buffer(2, i_sc)?;
                        enc.set_buffer(3, w2)?;
                        enc.set_buffer(4, ws2)?;
                        enc.set_buffer(5, amax2)?;
                        enc.set_buffer(6, tiles_v)?;
                        enc.set_buffer(7, sorted_v)?;
                        enc.set_buffer(8, tile_count_buf)?;
                        enc.set_buffer(9, topk_w_f32)?;
                        if use_atomic_down {
                            enc.set_buffer(10, B::reborrow(out_f32))?;
                        } else {
                            enc.set_buffer(10, B::reborrow(partial_out_f32))?;
                        }
                        enc.set_bytes(11, &p_grouped)?;
                        enc.dispatch_threadgroups(
                            (d.div_ceil(bn), nax_tile_bound, 1),
                            (threads, 1, 1),
                        )?;
                        if use_atomic_down {
                            return Ok(());
                        }
                    } else if let Some((w4a16_dn, bn, threads, max_ctas)) = if use_w4a16_128x128 {
                        self.nvfp4_down_csr_w4a16_128x128_atomic
                            .as_ref()
                            .map(|k| (k, 128usize, 256usize, 216usize))
                    } else if use_w4a16_16x64 {
                        self.nvfp4_down_csr_w4a16_16x64_atomic
                            .as_ref()
                            .map(|k| (k, 64usize, 128usize, 864usize))
                    } else {
                        None
                    } {
                        enc.set_kernel(w4a16_dn)?;
                        enc.set_buffer(0, inter_bf16)?;
                        enc.set_buffer(1, w2)?;
                        enc.set_buffer(2, ws2)?;
                        enc.set_buffer(3, amax2)?;
                        enc.set_buffer(4, tiles_v)?;
                        enc.set_buffer(5, sorted_v)?;
                        enc.set_buffer(6, tile_count_buf)?;
                        enc.set_buffer(7, topk_w_f32)?;
                        enc.set_buffer(8, B::reborrow(out_f32))?;
                        enc.set_bytes(9, &p_grouped)?;
                        let persistent_ctas = (d.div_ceil(bn) * nax_tile_bound).min(max_ctas);
                        enc.dispatch_threadgroups((persistent_ctas, 1, 1), (threads, 1, 1))?;
                        return Ok(());
                    } else {
                        enc.set_kernel(tc_down)?;
                        enc.set_buffer(0, inter_bf16)?;
                        enc.set_buffer(1, w2)?;
                        enc.set_buffer(2, ws2)?;
                        enc.set_buffer(3, amax2)?;
                        enc.set_buffer(4, tiles_v)?;
                        enc.set_buffer(5, sorted_v)?;
                        enc.set_buffer(6, tile_count_buf)?;
                        enc.set_buffer(7, topk_w_f32)?;
                        enc.set_buffer(8, B::reborrow(partial_out_f32))?;
                        enc.set_bytes(9, &p_grouped)?;
                        enc.dispatch_threadgroups(
                            (d.div_ceil(64), nax_tile_bound, 1),
                            (128, 1, 1),
                        )?;
                    }
                }
                enc.barrier()?;

                enc.set_kernel(&self.reduce_pairs)?;
                enc.set_buffer(0, partial_out_f32)?;
                enc.set_buffer(1, topk_idx_u32)?;
                enc.set_buffer(2, out_f32)?;
                enc.set_bytes(3, &nvfp_p)?;
                return enc.dispatch_threadgroups((d.div_ceil(256), t, 1), (256, 1, 1));
            }

            enc.set_kernel(&self.build_tiles)?;
            enc.set_buffer(0, B::reborrow(topk_idx_u32))?;
            enc.set_buffer(1, B::reborrow(tiles_buf))?;
            enc.set_buffer(2, B::reborrow(tile_count_buf))?;
            enc.set_bytes(3, &nvfp_p)?;
            enc.dispatch_threadgroups((1, 1, 1), (128, 1, 1))?;
            enc.barrier()?;

            enc.set_kernel(&self.nvfp4_up_relu2_grouped)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w1)?;
            enc.set_buffer(2, ws1)?;
            enc.set_buffer(3, amax1)?;
            enc.set_buffer(4, B::reborrow(tiles_buf))?;
            enc.set_buffer(5, B::reborrow(tile_count_buf))?;
            enc.set_buffer(6, B::reborrow(inter_bf16))?;
            enc.set_bytes(7, &p)?;
            enc.dispatch_threadgroups((inter.div_ceil(4), pairs, 1), (128, 1, 1))?;
            enc.barrier()?;

            enc.set_kernel(&self.nvfp4_down_grouped)?;
            enc.set_buffer(0, inter_bf16)?;
            enc.set_buffer(1, w2)?;
            enc.set_buffer(2, ws2)?;
            enc.set_buffer(3, amax2)?;
            enc.set_buffer(4, topk_w_f32)?;
            enc.set_buffer(5, tiles_buf)?;
            enc.set_buffer(6, tile_count_buf)?;
            enc.set_buffer(7, B::reborrow(partial_out_f32))?;
            enc.set_bytes(8, &nvfp_p)?;
            enc.dispatch_threadgroups((d.div_ceil(16), pairs, 1), (128, 1, 1))?;
            enc.barrier()?;

            enc.set_kernel(&self.reduce_pairs)?;
            enc.set_buffer(0, partial_out_f32)?;
            enc.set_buffer(1, topk_idx_u32)?;
            enc.set_buffer(2, out_f32)?;
            enc.set_bytes(3, &nvfp_p)?;
            return enc.dispatch_threadgroups((d.div_ceil(256), t, 1), (256, 1, 1));
        }

        if let Some(ref nr2) = self.nvfp4_up_relu2_nr2
            && (1..=4).contains(&t)
            && inter >= 512
        {
            enc.set_kernel(nr2)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w1)?;
            enc.set_buffer(2, ws1)?;
            enc.set_buffer(3, amax1)?;
            enc.set_buffer(4, B::reborrow(topk_idx_u32))?;
            enc.set_buffer(5, B::reborrow(inter_bf16))?;
            enc.set_bytes(6, &p)?;
            enc.dispatch_threadgroups((inter.div_ceil(8), pairs, 1), (128, 1, 1))?;
        } else {
            enc.set_kernel(&self.nvfp4_up_relu2)?;
            enc.set_buffer(0, x_bf16)?;
            enc.set_buffer(1, w1)?;
            enc.set_buffer(2, ws1)?;
            enc.set_buffer(3, amax1)?;
            enc.set_buffer(4, B::reborrow(topk_idx_u32))?;
            enc.set_buffer(5, B::reborrow(inter_bf16))?;
            enc.set_bytes(6, &p)?;
            enc.dispatch_threadgroups((inter.div_ceil(4), pairs, 1), (128, 1, 1))?;
        }
        enc.barrier()?;

        nvfp_ops.nvfp4_moe_down_combine_f32(
            enc,
            inter_bf16,
            w2,
            ws2,
            amax2,
            topk_idx_u32,
            topk_w_f32,
            out_f32,
            nvfp_p,
        )
    }
}
