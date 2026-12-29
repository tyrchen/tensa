//! High-performance fused RelBias + 0-Sink FlashAttention & Ring/Paged KV launchers for
//! `tensa-inkling2` (`clade:DES-525`, `clade:RES-291`, `clade:PLAN-121` Phase 3.1 & 3.2).

use std::fmt;

use tensa_core::{
    Backend, BackendError, CommandList, DeviceBuffer, DeviceView, KernelEncoder, KernelLibrary,
    Placement, Result as CoreResult,
};

/// Maximum Split-KV parallel partition count for Decode FlashAttention.
pub const MAX_FA_SPLITS: usize = 32;

/// Uniform parameters for `inkling2_kv_append_ring_paged_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InkKvAppendPagedParams {
    /// New tokens `T`.
    pub num_tokens: u32,
    /// KV head count.
    pub n_kv_heads: u32,
    /// Per-head dimension.
    pub head_dim: u32,
    /// Logical starting token position.
    pub start_pos: u32,
    /// Ring slot count (`page_size == 0`) or physical pool slot count (`page_size > 0`).
    pub capacity: u32,
    /// `0` for ring/contiguous mode; `> 0` for paged mode via `page_table`.
    pub page_size: u32,
    /// Number of entries in `page_table`.
    pub num_pages: u32,
    /// Padding (`0`).
    pub pad: u32,
}

/// Uniform parameters for fused `inkling2_relbias_fa_{prefill,decode_split,q4_*}`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InkRelBiasFaParams {
    /// Query length `T`.
    pub q_len: u32,
    /// Valid logical KV length including current tokens.
    pub kv_len: u32,
    /// Absolute logical position of query `0`.
    pub q_offset: u32,
    /// Query head count.
    pub n_heads: u32,
    /// KV head count.
    pub n_kv_heads: u32,
    /// Per-head dimension (`1..=256`).
    pub head_dim: u32,
    /// Relative position projection dimension `d_rel`.
    pub d_rel: u32,
    /// Active relative position extent for this layer.
    pub rel_extent: u32,
    /// Sliding window size (`0` for Full attention).
    pub swa_window: u32,
    /// Physical KV slot capacity.
    pub kv_capacity: u32,
    /// `0` for ring SWA; `> 0` for paged Full KV.
    pub page_size: u32,
    /// Length of `page_table` in pages.
    pub num_pages: u32,
    /// Split-KV partition count (`1..=MAX_FA_SPLITS`).
    pub num_splits: u32,
    /// 4-bit quantization group size (`0` for BF16 kernels).
    pub group_size: u32,
    /// `1 / sqrt(head_dim)`.
    pub scale: f32,
    /// Padding (`0`).
    pub pad: u32,
}

/// Uniform parameters for `inkling2_relbias_fa_reduce_bf16`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InkFaReduceParams {
    /// Query head count.
    pub n_heads: u32,
    /// Per-head dimension (`1..=256`).
    pub head_dim: u32,
    /// Split-KV partition count (`1..=MAX_FA_SPLITS`).
    pub num_splits: u32,
    /// Padding (`0`).
    pub pad: u32,
}

fn check_len<V: DeviceView>(
    kernel: &'static str,
    name: &'static str,
    view: &V,
    min_bytes: usize,
) -> CoreResult<()> {
    let actual = view.len_bytes();
    if actual < min_bytes {
        return Err(BackendError::InvalidArgs {
            kernel,
            reason: format!("buffer `{name}` too small: {actual} < required {min_bytes} bytes"),
        });
    }
    Ok(())
}

fn checked_bytes(kernel: &'static str, elems: &[usize], elem_bytes: usize) -> CoreResult<usize> {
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

/// Selects the Split-KV partition count for single-token Decode given effective attended length.
#[must_use]
pub const fn choose_decode_splits(effective_kv_len: usize) -> usize {
    if effective_kv_len <= 128 {
        1
    } else if effective_kv_len <= 512 {
        4
    } else if effective_kv_len <= 2048 {
        8
    } else if effective_kv_len <= 8192 {
        16
    } else {
        MAX_FA_SPLITS
    }
}

/// Pre-compiled high-performance FlashAttention & Ring/Paged KV kernel handles.
pub struct Inkling2FaKernels<B: Backend> {
    kv_append_ring_paged_bf16: B::Kernel,
    relbias_fa_prefill_bf16: B::Kernel,
    relbias_fa_prefill_gqa3_bf16: B::Kernel,
    relbias_fa_decode_split_bf16: B::Kernel,
    relbias_fa_decode_split_gqa3_bf16: B::Kernel,
    relbias_fa_reduce_bf16: B::Kernel,
    relbias_fa_prefill_tc_d128_bf16: Option<B::Kernel>,
    relbias_fa_q4_prefill: B::Kernel,
    relbias_fa_q4_decode_split: B::Kernel,
    dummy_buf: B::Buffer,
}

impl<B: Backend> fmt::Debug for Inkling2FaKernels<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Inkling2FaKernels").finish_non_exhaustive()
    }
}

impl<B: Backend> Inkling2FaKernels<B> {
    /// Resolves all Phase 3 FA & Ring/Paged KV kernels from `lib`.
    ///
    /// # Errors
    ///
    /// Propagates kernel lookup or dummy allocation errors.
    pub fn from_library(dev: &B, lib: &B::Library) -> CoreResult<Self> {
        Ok(Self {
            kv_append_ring_paged_bf16: lib.kernel("inkling2_kv_append_ring_paged_bf16")?,
            relbias_fa_prefill_bf16: lib.kernel("inkling2_relbias_fa_prefill_bf16")?,
            relbias_fa_prefill_gqa3_bf16: lib.kernel("inkling2_relbias_fa_prefill_gqa3_bf16")?,
            relbias_fa_decode_split_bf16: lib.kernel("inkling2_relbias_fa_decode_split_bf16")?,
            relbias_fa_decode_split_gqa3_bf16: lib
                .kernel("inkling2_relbias_fa_decode_split_gqa3_bf16")?,
            relbias_fa_reduce_bf16: lib.kernel("inkling2_relbias_fa_reduce_bf16")?,
            relbias_fa_prefill_tc_d128_bf16: dev
                .caps()
                .has_matrix_units
                .then(|| lib.kernel("inkling2_relbias_fa_prefill_tc_d128_bf16").ok())
                .flatten(),
            relbias_fa_q4_prefill: lib.kernel("inkling2_relbias_fa_q4_prefill")?,
            relbias_fa_q4_decode_split: lib.kernel("inkling2_relbias_fa_q4_decode_split")?,
            dummy_buf: dev.alloc_zeroed_buffer(64, Placement::Device)?,
        })
    }

    /// Appends BF16 K/V into either a ring SWA slot (`page_size == 0`) or a paged Full slot.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on dimension/buffer mismatches.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_ring_paged_bf16(
        &self,
        enc: &mut B::Batch,
        k_in: B::View<'_>,
        v_in: B::View<'_>,
        page_table: Option<B::View<'_>>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        params: InkKvAppendPagedParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2FaKernels::kv_append_ring_paged_bf16";
        let t = params.num_tokens as usize;
        let stride = (params.n_kv_heads as usize)
            .checked_mul(params.head_dim as usize)
            .ok_or_else(|| BackendError::InvalidArgs {
                kernel: K,
                reason: "kv stride overflow".to_owned(),
            })?;
        let cap = params.capacity as usize;
        let ps = params.page_size as usize;
        let np = params.num_pages as usize;
        if t == 0 || stride == 0 || cap == 0 || ((ps > 0) != page_table.is_some()) {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!(
                    "invalid append params: T={t}, stride={stride}, cap={cap}, ps={ps}"
                ),
            });
        }
        let end_pos = (params.start_pos as usize).checked_add(t).ok_or_else(|| {
            BackendError::InvalidArgs {
                kernel: K,
                reason: "start_pos + num_tokens overflow".to_owned(),
            }
        })?;
        if let Some(ref pt) = page_table {
            let paged_cap = np
                .checked_mul(ps)
                .ok_or_else(|| BackendError::InvalidArgs {
                    kernel: K,
                    reason: "num_pages * page_size overflow".to_owned(),
                })?;
            if np == 0 || end_pos > paged_cap {
                return Err(BackendError::InvalidArgs {
                    kernel: K,
                    reason: format!(
                        "paged append end_pos={end_pos} exceeds mapped capacity {paged_cap}"
                    ),
                });
            }
            check_len(K, "page_table", pt, checked_bytes(K, &[np], 4)?)?;
        }
        let in_bytes = checked_bytes(K, &[t, stride], 2)?;
        let cap_bytes = checked_bytes(K, &[cap, stride], 2)?;
        check_len(K, "k_in", &k_in, in_bytes)?;
        check_len(K, "v_in", &v_in, in_bytes)?;
        check_len(K, "k_cache", &k_cache, cap_bytes)?;
        check_len(K, "v_cache", &v_cache, cap_bytes)?;

        let pt_view = match page_table {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_buf.view()),
        };
        enc.set_kernel(&self.kv_append_ring_paged_bf16)?;
        enc.set_buffer(0, k_in)?;
        enc.set_buffer(1, v_in)?;
        enc.set_buffer(2, pt_view)?;
        enc.set_buffer(3, k_cache)?;
        enc.set_buffer(4, v_cache)?;
        enc.set_bytes(5, &params)?;
        enc.dispatch_threads((stride, t, 1), (256.min(stride), 1, 1))
    }

    fn validate_fa_common(
        kernel: &'static str,
        params: &InkRelBiasFaParams,
        page_table: &Option<B::View<'_>>,
    ) -> CoreResult<()> {
        let q = params.q_len as usize;
        let kv = params.kv_len as usize;
        let nh = params.n_heads as usize;
        let nkv = params.n_kv_heads as usize;
        let hd = params.head_dim as usize;
        let dr = params.d_rel as usize;
        let ext = params.rel_extent as usize;
        let cap = params.kv_capacity as usize;
        let ps = params.page_size as usize;
        let np = params.num_pages as usize;
        let sp = params.num_splits as usize;
        if q == 0
            || kv == 0
            || nh == 0
            || nkv == 0
            || !nh.is_multiple_of(nkv)
            || !(1..=256).contains(&hd)
            || dr == 0
            || ext == 0
            || cap == 0
            || !(1..=MAX_FA_SPLITS).contains(&sp)
            || ((ps > 0) != page_table.is_some())
        {
            return Err(BackendError::InvalidArgs {
                kernel,
                reason: format!(
                    "invalid FA params: q={q}, kv={kv}, nh={nh}, nkv={nkv}, hd={hd}, cap={cap}, \
                     ps={ps}, splits={sp}"
                ),
            });
        }
        if let Some(pt) = page_table {
            if np == 0 {
                return Err(BackendError::InvalidArgs {
                    kernel,
                    reason: "num_pages must be > 0 in paged mode".to_owned(),
                });
            }
            check_len(kernel, "page_table", pt, checked_bytes(kernel, &[np], 4)?)?;
        }
        Ok(())
    }

    /// Encodes tiled Prefill fused RelBias + 0-Sink BF16 attention (Ring SWA & Paged Full).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn relbias_fa_prefill_bf16(
        &self,
        enc: &mut B::Batch,
        q: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        k_in: B::View<'_>,
        v_in: B::View<'_>,
        page_table: Option<B::View<'_>>,
        r: B::View<'_>,
        p_rel_t: B::View<'_>,
        sink_f32: B::View<'_>,
        out: B::View<'_>,
        params: InkRelBiasFaParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2FaKernels::relbias_fa_prefill_bf16";
        Self::validate_fa_common(K, &params, &page_table)?;
        let (ql, nh, nkv, hd, dr, ext, cap) = (
            params.q_len as usize,
            params.n_heads as usize,
            params.n_kv_heads as usize,
            params.head_dim as usize,
            params.d_rel as usize,
            params.rel_extent as usize,
            params.kv_capacity as usize,
        );
        check_len(K, "q", &q, checked_bytes(K, &[ql, nh, hd], 2)?)?;
        check_len(
            K,
            "k_cache",
            &k_cache,
            checked_bytes(K, &[cap, nkv, hd], 2)?,
        )?;
        check_len(
            K,
            "v_cache",
            &v_cache,
            checked_bytes(K, &[cap, nkv, hd], 2)?,
        )?;
        check_len(K, "k_in", &k_in, checked_bytes(K, &[ql, nkv, hd], 2)?)?;
        check_len(K, "v_in", &v_in, checked_bytes(K, &[ql, nkv, hd], 2)?)?;
        check_len(K, "r", &r, checked_bytes(K, &[ql, nh, dr], 2)?)?;
        check_len(K, "p_rel_t", &p_rel_t, checked_bytes(K, &[ext, dr], 2)?)?;
        check_len(K, "sink_f32", &sink_f32, checked_bytes(K, &[ql, nh], 4)?)?;
        check_len(K, "out", &out, checked_bytes(K, &[ql, nh, hd], 2)?)?;
        let pt_view = match page_table {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_buf.view()),
        };
        if ql >= 16
            && hd == 128
            && dr <= 64
            && let Some(ref tc) = self.relbias_fa_prefill_tc_d128_bf16
        {
            enc.set_kernel(tc)?;
            enc.set_buffer(0, q)?;
            enc.set_buffer(1, k_cache)?;
            enc.set_buffer(2, v_cache)?;
            enc.set_buffer(3, k_in)?;
            enc.set_buffer(4, v_in)?;
            enc.set_buffer(5, pt_view)?;
            enc.set_buffer(6, r)?;
            enc.set_buffer(7, p_rel_t)?;
            enc.set_buffer(8, sink_f32)?;
            enc.set_buffer(9, out)?;
            enc.set_bytes(10, &params)?;
            return enc.dispatch_threadgroups((nh, ql.div_ceil(64), 1), (128, 1, 1));
        }
        let use_gqa3 = hd == 128 && dr <= 32 && nh == 3 * nkv;
        if use_gqa3 {
            enc.set_kernel(&self.relbias_fa_prefill_gqa3_bf16)?;
        } else {
            enc.set_kernel(&self.relbias_fa_prefill_bf16)?;
        }
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k_cache)?;
        enc.set_buffer(2, v_cache)?;
        enc.set_buffer(3, k_in)?;
        enc.set_buffer(4, v_in)?;
        enc.set_buffer(5, pt_view)?;
        enc.set_buffer(6, r)?;
        enc.set_buffer(7, p_rel_t)?;
        enc.set_buffer(8, sink_f32)?;
        enc.set_buffer(9, out)?;
        enc.set_bytes(10, &params)?;
        if use_gqa3 {
            enc.dispatch_threadgroups((nkv, ql.div_ceil(2), 1), (192, 1, 1))
        } else {
            enc.dispatch_threadgroups((nh, ql.div_ceil(4), 1), (128, 1, 1))
        }
    }

    /// Encodes Split-KV Decode fused RelBias BF16 attention + 0-sink reduction (`q_len == 1`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn relbias_fa_decode_bf16(
        &self,
        enc: &mut B::Batch,
        q: B::View<'_>,
        k_cache: B::View<'_>,
        v_cache: B::View<'_>,
        page_table: Option<B::View<'_>>,
        r: B::View<'_>,
        p_rel_t: B::View<'_>,
        sink_f32: B::View<'_>,
        partial_o: B::View<'_>,
        partial_m: B::View<'_>,
        partial_l: B::View<'_>,
        out: B::View<'_>,
        params: InkRelBiasFaParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2FaKernels::relbias_fa_decode_bf16";
        if params.q_len != 1 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("decode FA requires q_len == 1, got {}", params.q_len),
            });
        }
        Self::validate_fa_common(K, &params, &page_table)?;
        let (nh, nkv, hd, dr, ext, cap, sp) = (
            params.n_heads as usize,
            params.n_kv_heads as usize,
            params.head_dim as usize,
            params.d_rel as usize,
            params.rel_extent as usize,
            params.kv_capacity as usize,
            params.num_splits as usize,
        );
        check_len(K, "q", &q, checked_bytes(K, &[nh, hd], 2)?)?;
        check_len(
            K,
            "k_cache",
            &k_cache,
            checked_bytes(K, &[cap, nkv, hd], 2)?,
        )?;
        check_len(
            K,
            "v_cache",
            &v_cache,
            checked_bytes(K, &[cap, nkv, hd], 2)?,
        )?;
        check_len(K, "r", &r, checked_bytes(K, &[nh, dr], 2)?)?;
        check_len(K, "p_rel_t", &p_rel_t, checked_bytes(K, &[ext, dr], 2)?)?;
        check_len(K, "sink_f32", &sink_f32, checked_bytes(K, &[nh], 4)?)?;
        check_len(
            K,
            "partial_o",
            &partial_o,
            checked_bytes(K, &[nh, sp, hd], 4)?,
        )?;
        check_len(K, "partial_m", &partial_m, checked_bytes(K, &[nh, sp], 4)?)?;
        check_len(K, "partial_l", &partial_l, checked_bytes(K, &[nh, sp], 4)?)?;
        check_len(K, "out", &out, checked_bytes(K, &[nh, hd], 2)?)?;

        let pt_view = match page_table {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_buf.view()),
        };
        let use_gqa3 = hd == 128 && dr <= 32 && nh == 3 * nkv;
        if use_gqa3 {
            enc.set_kernel(&self.relbias_fa_decode_split_gqa3_bf16)?;
        } else {
            enc.set_kernel(&self.relbias_fa_decode_split_bf16)?;
        }
        enc.set_buffer(0, q)?;
        enc.set_buffer(1, k_cache)?;
        enc.set_buffer(2, v_cache)?;
        enc.set_buffer(3, pt_view)?;
        enc.set_buffer(4, r)?;
        enc.set_buffer(5, p_rel_t)?;
        enc.set_buffer(6, sink_f32)?;
        enc.set_buffer(7, B::reborrow(partial_o))?;
        enc.set_buffer(8, B::reborrow(partial_m))?;
        enc.set_buffer(9, B::reborrow(partial_l))?;
        enc.set_bytes(10, &params)?;
        if use_gqa3 {
            enc.dispatch_threadgroups((nkv, sp, 1), (96, 1, 1))?;
        } else {
            enc.dispatch_threadgroups((nh, sp, 1), (32, 1, 1))?;
        }
        enc.barrier()?;

        let red = InkFaReduceParams {
            n_heads: params.n_heads,
            head_dim: params.head_dim,
            num_splits: params.num_splits,
            pad: 0,
        };
        enc.set_kernel(&self.relbias_fa_reduce_bf16)?;
        enc.set_buffer(0, partial_o)?;
        enc.set_buffer(1, partial_m)?;
        enc.set_buffer(2, partial_l)?;
        enc.set_buffer(3, out)?;
        enc.set_bytes(4, &red)?;
        enc.dispatch_threadgroups((nh, 1, 1), (32, 1, 1))
    }

    /// Encodes fused 4-bit Hadamard-rotated KV Prefill attention (`QRot = H_D Q`, writes `H_D O`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn relbias_fa_q4_prefill(
        &self,
        enc: &mut B::Batch,
        q_rot: B::View<'_>,
        k_packed: B::View<'_>,
        k_meta: B::View<'_>,
        v_packed: B::View<'_>,
        v_meta: B::View<'_>,
        page_table: Option<B::View<'_>>,
        r: B::View<'_>,
        p_rel_t: B::View<'_>,
        sink_f32: B::View<'_>,
        out_rot: B::View<'_>,
        params: InkRelBiasFaParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2FaKernels::relbias_fa_q4_prefill";
        Self::validate_fa_common(K, &params, &page_table)?;
        let (ql, nh, nkv, hd, dr, ext, cap, gs) = (
            params.q_len as usize,
            params.n_heads as usize,
            params.n_kv_heads as usize,
            params.head_dim as usize,
            params.d_rel as usize,
            params.rel_extent as usize,
            params.kv_capacity as usize,
            params.group_size as usize,
        );
        if !tensa_ops::is_valid_kv_rot_head_dim(hd)
            || gs < 2
            || !gs.is_multiple_of(2)
            || !hd.is_multiple_of(gs)
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid Q4 head_dim={hd} / group_size={gs}"),
            });
        }
        let ng = hd / gs;
        let pk_bytes = checked_bytes(K, &[cap, nkv, hd / 2], 1)?;
        let mt_bytes = checked_bytes(K, &[cap, nkv, ng, 2], 2)?;
        check_len(K, "q_rot", &q_rot, checked_bytes(K, &[ql, nh, hd], 2)?)?;
        check_len(K, "k_packed", &k_packed, pk_bytes)?;
        check_len(K, "k_meta", &k_meta, mt_bytes)?;
        check_len(K, "v_packed", &v_packed, pk_bytes)?;
        check_len(K, "v_meta", &v_meta, mt_bytes)?;
        check_len(K, "r", &r, checked_bytes(K, &[ql, nh, dr], 2)?)?;
        check_len(K, "p_rel_t", &p_rel_t, checked_bytes(K, &[ext, dr], 2)?)?;
        check_len(K, "sink_f32", &sink_f32, checked_bytes(K, &[ql, nh], 4)?)?;
        check_len(K, "out_rot", &out_rot, checked_bytes(K, &[ql, nh, hd], 2)?)?;
        let pt_view = match page_table {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_buf.view()),
        };
        enc.set_kernel(&self.relbias_fa_q4_prefill)?;
        enc.set_buffer(0, q_rot)?;
        enc.set_buffer(1, k_packed)?;
        enc.set_buffer(2, k_meta)?;
        enc.set_buffer(3, v_packed)?;
        enc.set_buffer(4, v_meta)?;
        enc.set_buffer(5, pt_view)?;
        enc.set_buffer(6, r)?;
        enc.set_buffer(7, p_rel_t)?;
        enc.set_buffer(8, sink_f32)?;
        enc.set_buffer(9, out_rot)?;
        enc.set_bytes(10, &params)?;
        enc.dispatch_threadgroups((nh, ql.div_ceil(4), 1), (128, 1, 1))
    }

    /// Encodes fused 4-bit Hadamard-rotated Split-KV Decode attention + 0-sink reduction.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid parameters or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn relbias_fa_q4_decode(
        &self,
        enc: &mut B::Batch,
        q_rot: B::View<'_>,
        k_packed: B::View<'_>,
        k_meta: B::View<'_>,
        v_packed: B::View<'_>,
        v_meta: B::View<'_>,
        page_table: Option<B::View<'_>>,
        r: B::View<'_>,
        p_rel_t: B::View<'_>,
        sink_f32: B::View<'_>,
        partial_o: B::View<'_>,
        partial_m: B::View<'_>,
        partial_l: B::View<'_>,
        out_rot: B::View<'_>,
        params: InkRelBiasFaParams,
    ) -> CoreResult<()> {
        const K: &str = "Inkling2FaKernels::relbias_fa_q4_decode";
        if params.q_len != 1 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("decode Q4 FA requires q_len == 1, got {}", params.q_len),
            });
        }
        Self::validate_fa_common(K, &params, &page_table)?;
        let (nh, nkv, hd, dr, ext, cap, sp, gs) = (
            params.n_heads as usize,
            params.n_kv_heads as usize,
            params.head_dim as usize,
            params.d_rel as usize,
            params.rel_extent as usize,
            params.kv_capacity as usize,
            params.num_splits as usize,
            params.group_size as usize,
        );
        if !tensa_ops::is_valid_kv_rot_head_dim(hd)
            || gs < 2
            || !gs.is_multiple_of(2)
            || !hd.is_multiple_of(gs)
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid Q4 head_dim={hd} / group_size={gs}"),
            });
        }
        let ng = hd / gs;
        let pk_bytes = checked_bytes(K, &[cap, nkv, hd / 2], 1)?;
        let mt_bytes = checked_bytes(K, &[cap, nkv, ng, 2], 2)?;
        check_len(K, "q_rot", &q_rot, checked_bytes(K, &[nh, hd], 2)?)?;
        check_len(K, "k_packed", &k_packed, pk_bytes)?;
        check_len(K, "k_meta", &k_meta, mt_bytes)?;
        check_len(K, "v_packed", &v_packed, pk_bytes)?;
        check_len(K, "v_meta", &v_meta, mt_bytes)?;
        check_len(K, "r", &r, checked_bytes(K, &[nh, dr], 2)?)?;
        check_len(K, "p_rel_t", &p_rel_t, checked_bytes(K, &[ext, dr], 2)?)?;
        check_len(K, "sink_f32", &sink_f32, checked_bytes(K, &[nh], 4)?)?;
        check_len(
            K,
            "partial_o",
            &partial_o,
            checked_bytes(K, &[nh, sp, hd], 4)?,
        )?;
        check_len(K, "partial_m", &partial_m, checked_bytes(K, &[nh, sp], 4)?)?;
        check_len(K, "partial_l", &partial_l, checked_bytes(K, &[nh, sp], 4)?)?;
        check_len(K, "out_rot", &out_rot, checked_bytes(K, &[nh, hd], 2)?)?;

        let pt_view = match page_table {
            Some(v) => B::reborrow(v),
            None => B::reborrow(self.dummy_buf.view()),
        };
        enc.set_kernel(&self.relbias_fa_q4_decode_split)?;
        enc.set_buffer(0, q_rot)?;
        enc.set_buffer(1, k_packed)?;
        enc.set_buffer(2, k_meta)?;
        enc.set_buffer(3, v_packed)?;
        enc.set_buffer(4, v_meta)?;
        enc.set_buffer(5, pt_view)?;
        enc.set_buffer(6, r)?;
        enc.set_buffer(7, p_rel_t)?;
        enc.set_buffer(8, sink_f32)?;
        enc.set_buffer(9, B::reborrow(partial_o))?;
        enc.set_buffer(10, B::reborrow(partial_m))?;
        enc.set_buffer(11, B::reborrow(partial_l))?;
        enc.set_bytes(12, &params)?;
        enc.dispatch_threadgroups((nh, sp, 1), (32, 1, 1))?;
        enc.barrier()?;

        let red = InkFaReduceParams {
            n_heads: params.n_heads,
            head_dim: params.head_dim,
            num_splits: params.num_splits,
            pad: 0,
        };
        enc.set_kernel(&self.relbias_fa_reduce_bf16)?;
        enc.set_buffer(0, partial_o)?;
        enc.set_buffer(1, partial_m)?;
        enc.set_buffer(2, partial_l)?;
        enc.set_buffer(3, out_rot)?;
        enc.set_bytes(4, &red)?;
        enc.dispatch_threadgroups((nh, 1, 1), (32, 1, 1))
    }
}

#[cfg(test)]
mod abi_tests {
    use std::mem::{align_of, offset_of, size_of};

    use super::*;

    #[test]
    fn test_should_pin_fa_uniform_abi_layouts() {
        assert_eq!(size_of::<InkKvAppendPagedParams>(), 32);
        assert_eq!(align_of::<InkKvAppendPagedParams>(), 4);
        assert_eq!(size_of::<InkRelBiasFaParams>(), 64);
        assert_eq!(offset_of!(InkRelBiasFaParams, scale), 56);
        assert_eq!(size_of::<InkFaReduceParams>(), 16);
    }
}
