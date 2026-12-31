//! Single-sequence BF16 KV append, FlashAttention, and Split-KV FlashDecoding on
//! [`SharedNopeAttnOps`].
#![forbid(unsafe_code)]

use tensa_core::{Backend, BackendError, CommandList, DeviceView, KernelEncoder, Result};

use super::{
    NOPE_ATTN_MAX_HEAD_DIM, NopeAttnParams, NopeKvAppendParams, SharedNopeAttnOps, check_len,
    checked_bytes, validate_attn_params,
};

impl<B: Backend> SharedNopeAttnOps<B> {
    /// Appends a single token (`T == 1`) into contiguous BF16 KV caches at device-resident
    /// `start_pos_dev[0]` so graph node parameters remain 100% invariant across decode steps.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_devpos_bf16(
        &self,
        enc: &mut B::Batch,
        k_in_bf16: B::View<'_>,
        v_in_bf16: B::View<'_>,
        k_cache_bf16: B::View<'_>,
        v_cache_bf16: B::View<'_>,
        start_pos_dev: B::View<'_>,
        n_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
    ) -> Result<()> {
        const K: &str = "SharedNopeAttnOps::kv_append_devpos_bf16";
        if n_kv_heads == 0 || head_dim == 0 || capacity == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "n_kv_heads, head_dim, and capacity must be non-zero".to_owned(),
            });
        }
        let in_need = checked_bytes(K, &[n_kv_heads, head_dim], 2)?;
        let cache_need = checked_bytes(K, &[capacity, n_kv_heads, head_dim], 2)?;
        check_len(K, "k_in", k_in_bf16.len_bytes(), in_need)?;
        check_len(K, "v_in", v_in_bf16.len_bytes(), in_need)?;
        check_len(K, "k_cache", k_cache_bf16.len_bytes(), cache_need)?;
        check_len(K, "v_cache", v_cache_bf16.len_bytes(), cache_need)?;
        check_len(K, "start_pos_dev", start_pos_dev.len_bytes(), 4)?;

        let p = NopeKvAppendParams {
            num_tokens: 1,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            start_pos: 0,
            capacity: capacity as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.kv_append_devpos_bf16)?;
        enc.set_buffer(0, k_in_bf16)?;
        enc.set_buffer(1, v_in_bf16)?;
        enc.set_buffer(2, k_cache_bf16)?;
        enc.set_buffer(3, v_cache_bf16)?;
        enc.set_buffer(4, start_pos_dev)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups(((n_kv_heads * head_dim).div_ceil(64), 1, 1), (64, 1, 1))
    }

    /// Encodes graph-invariant single-sequence (`q_len == 1`) Split-KV FlashDecoding reading
    /// `kv_len` from device-resident `kv_len_dev[0]` (Pass 1 + barrier + Pass 2).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_splitkv_devlen_bf16(
        &self,
        enc: &mut B::Batch,
        q_bf16: B::View<'_>,
        k_cache_bf16: B::View<'_>,
        v_cache_bf16: B::View<'_>,
        partial_o_f32: B::View<'_>,
        partial_lse_f32: B::View<'_>,
        kv_len_dev: B::View<'_>,
        out_bf16: B::View<'_>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        num_splits: usize,
        scale: f32,
    ) -> Result<()> {
        const K: &str = "SharedNopeAttnOps::gqa_decode_splitkv_devlen_bf16";
        if n_heads == 0
            || n_kv_heads == 0
            || head_dim == 0
            || head_dim > NOPE_ATTN_MAX_HEAD_DIM
            || !n_heads.is_multiple_of(n_kv_heads)
            || num_splits == 0
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "invalid devlen split-KV parameters".to_owned(),
            });
        }
        check_len(
            K,
            "q",
            q_bf16.len_bytes(),
            checked_bytes(K, &[n_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "out",
            out_bf16.len_bytes(),
            checked_bytes(K, &[n_heads, head_dim], 2)?,
        )?;
        check_len(
            K,
            "partial_o",
            partial_o_f32.len_bytes(),
            checked_bytes(K, &[n_heads, num_splits, head_dim], 4)?,
        )?;
        check_len(
            K,
            "partial_lse",
            partial_lse_f32.len_bytes(),
            checked_bytes(K, &[n_heads, num_splits, 2], 4)?,
        )?;
        check_len(K, "kv_len_dev", kv_len_dev.len_bytes(), 4)?;

        let p = NopeAttnParams {
            q_len: 1,
            kv_len: 1,
            start_pos: 0,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: head_dim as u32,
            num_splits: num_splits as u32,
            group_size: 0,
            scale,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        enc.set_kernel(&self.splitkv_devlen_pass1_bf16)?;
        enc.set_buffer(0, q_bf16)?;
        enc.set_buffer(1, k_cache_bf16)?;
        enc.set_buffer(2, v_cache_bf16)?;
        enc.set_buffer(3, B::reborrow(partial_o_f32))?;
        enc.set_buffer(4, B::reborrow(partial_lse_f32))?;
        enc.set_buffer(5, kv_len_dev)?;
        enc.set_bytes(6, &p)?;
        enc.dispatch_threadgroups((n_heads, num_splits, 1), (32, 1, 1))?;
        enc.barrier()?;
        self.gqa_decode_splitkv_pass2(enc, partial_o_f32, partial_lse_f32, out_bf16, p)
    }

    /// Appends `KIn`/`VIn` (`[T, H_kv, head_dim]`) into contiguous BF16 KV caches at `start_pos`.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on out-of-bounds positions or undersized buffers.
    pub fn kv_append_bf16(
        &self,
        enc: &mut B::Batch,
        k_in_bf16: B::View<'_>,
        v_in_bf16: B::View<'_>,
        k_cache_bf16: B::View<'_>,
        v_cache_bf16: B::View<'_>,
        p: NopeKvAppendParams,
    ) -> Result<()> {
        const K: &str = "SharedNopeAttnOps::kv_append_bf16";
        let t = p.num_tokens as usize;
        let hkv = p.n_kv_heads as usize;
        let hd = p.head_dim as usize;
        let end = (p.start_pos as usize).saturating_add(t);
        if t == 0 || hkv == 0 || hd == 0 || end > p.capacity as usize {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: format!("invalid kv_append params: {p:?}"),
            });
        }
        let in_need = checked_bytes(K, &[t, hkv, hd], 2)?;
        let cache_need = checked_bytes(K, &[p.capacity as usize, hkv, hd], 2)?;
        check_len(K, "k_in", k_in_bf16.len_bytes(), in_need)?;
        check_len(K, "v_in", v_in_bf16.len_bytes(), in_need)?;
        check_len(K, "k_cache", k_cache_bf16.len_bytes(), cache_need)?;
        check_len(K, "v_cache", v_cache_bf16.len_bytes(), cache_need)?;

        enc.set_kernel(&self.kv_append_bf16)?;
        enc.set_buffer(0, k_in_bf16)?;
        enc.set_buffer(1, v_in_bf16)?;
        enc.set_buffer(2, k_cache_bf16)?;
        enc.set_buffer(3, v_cache_bf16)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups(((hkv * hd).div_ceil(64), t, 1), (64, 1, 1))
    }

    /// Encodes causal NoPE GQA FlashAttention over BF16 KV cache (`q_len >= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    pub fn gqa_attn_bf16(
        &self,
        enc: &mut B::Batch,
        q_bf16: B::View<'_>,
        k_cache_bf16: B::View<'_>,
        v_cache_bf16: B::View<'_>,
        out_bf16: B::View<'_>,
        p: NopeAttnParams,
    ) -> Result<()> {
        const K: &str = "SharedNopeAttnOps::gqa_attn_bf16";
        validate_attn_params(K, &p)?;
        let ql = p.q_len as usize;
        let kvl = p.kv_len as usize;
        let hq = p.n_heads as usize;
        let hkv = p.n_kv_heads as usize;
        let hd = p.head_dim as usize;

        check_len(
            K,
            "q",
            q_bf16.len_bytes(),
            checked_bytes(K, &[ql, hq, hd], 2)?,
        )?;
        check_len(
            K,
            "k_cache",
            k_cache_bf16.len_bytes(),
            checked_bytes(K, &[kvl, hkv, hd], 2)?,
        )?;
        check_len(
            K,
            "v_cache",
            v_cache_bf16.len_bytes(),
            checked_bytes(K, &[kvl, hkv, hd], 2)?,
        )?;
        check_len(
            K,
            "out",
            out_bf16.len_bytes(),
            checked_bytes(K, &[ql, hq, hd], 2)?,
        )?;

        if (ql >= 16 || (ql >= 2 && kvl >= 128))
            && hd <= 128
            && let Some(ref fa2_tc) = self.gqa_attn_fa2_tc_bf16
        {
            enc.set_kernel(fa2_tc)?;
            enc.set_buffer(0, q_bf16)?;
            enc.set_buffer(1, k_cache_bf16)?;
            enc.set_buffer(2, v_cache_bf16)?;
            enc.set_buffer(3, out_bf16)?;
            enc.set_bytes(4, &p)?;
            return enc.dispatch_threadgroups((1, ql.div_ceil(64), hq), (128, 1, 1));
        }

        let gqa = hq / hkv;
        let g_blocks = gqa.div_ceil(16);
        enc.set_kernel(&self.gqa_attn_bf16)?;
        enc.set_buffer(0, q_bf16)?;
        enc.set_buffer(1, k_cache_bf16)?;
        enc.set_buffer(2, v_cache_bf16)?;
        enc.set_buffer(3, out_bf16)?;
        enc.set_bytes(4, &p)?;
        enc.dispatch_threadgroups((hkv * g_blocks, ql, 1), (128, 1, 1))
    }

    /// Encodes Split-KV FlashDecoding Pass 1 (`q_len == 1`) over BF16 KV cache without a trailing
    /// barrier, enabling multi-slot continuous batching to overlap all `B` slots' Pass 1 waves
    /// before issuing a single shared barrier and Pass 2 wave.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_splitkv_bf16_pass1(
        &self,
        enc: &mut B::Batch,
        q_bf16: B::View<'_>,
        k_cache_bf16: B::View<'_>,
        v_cache_bf16: B::View<'_>,
        partial_o_f32: B::View<'_>,
        partial_lse_f32: B::View<'_>,
        p: NopeAttnParams,
    ) -> Result<()> {
        const K: &str = "SharedNopeAttnOps::gqa_decode_splitkv_bf16_pass1";
        validate_attn_params(K, &p)?;
        if p.q_len != 1 || p.num_splits == 0 {
            return Err(BackendError::InvalidArgs {
                kernel: K,
                reason: "split-KV decode requires q_len == 1 and num_splits >= 1".to_owned(),
            });
        }
        let kvl = p.kv_len as usize;
        let hq = p.n_heads as usize;
        let hkv = p.n_kv_heads as usize;
        let hd = p.head_dim as usize;
        let sp = p.num_splits as usize;

        check_len(K, "q", q_bf16.len_bytes(), checked_bytes(K, &[hq, hd], 2)?)?;
        check_len(
            K,
            "k_cache",
            k_cache_bf16.len_bytes(),
            checked_bytes(K, &[kvl, hkv, hd], 2)?,
        )?;
        check_len(
            K,
            "v_cache",
            v_cache_bf16.len_bytes(),
            checked_bytes(K, &[kvl, hkv, hd], 2)?,
        )?;
        check_len(
            K,
            "partial_o",
            partial_o_f32.len_bytes(),
            checked_bytes(K, &[hq, sp, hd], 4)?,
        )?;
        check_len(
            K,
            "partial_lse",
            partial_lse_f32.len_bytes(),
            checked_bytes(K, &[hq, sp, 2], 4)?,
        )?;

        enc.set_kernel(&self.splitkv_pass1_bf16)?;
        enc.set_buffer(0, q_bf16)?;
        enc.set_buffer(1, k_cache_bf16)?;
        enc.set_buffer(2, v_cache_bf16)?;
        enc.set_buffer(3, partial_o_f32)?;
        enc.set_buffer(4, partial_lse_f32)?;
        enc.set_bytes(5, &p)?;
        enc.dispatch_threadgroups((hq, sp, 1), (32, 1, 1))
    }

    /// Encodes Split-KV FlashDecoding Pass 2 reduction (shared by BF16 and RotQ4 Pass 1).
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    pub fn gqa_decode_splitkv_pass2(
        &self,
        enc: &mut B::Batch,
        partial_o_f32: B::View<'_>,
        partial_lse_f32: B::View<'_>,
        out_bf16: B::View<'_>,
        p: NopeAttnParams,
    ) -> Result<()> {
        const K: &str = "SharedNopeAttnOps::gqa_decode_splitkv_pass2";
        let hq = p.n_heads as usize;
        let hd = p.head_dim as usize;
        let sp = p.num_splits as usize;
        check_len(
            K,
            "partial_o",
            partial_o_f32.len_bytes(),
            checked_bytes(K, &[hq, sp, hd], 4)?,
        )?;
        check_len(
            K,
            "partial_lse",
            partial_lse_f32.len_bytes(),
            checked_bytes(K, &[hq, sp, 2], 4)?,
        )?;
        check_len(
            K,
            "out",
            out_bf16.len_bytes(),
            checked_bytes(K, &[hq, hd], 2)?,
        )?;

        enc.set_kernel(&self.splitkv_pass2_bf16)?;
        enc.set_buffer(0, partial_o_f32)?;
        enc.set_buffer(1, partial_lse_f32)?;
        enc.set_buffer(2, out_bf16)?;
        enc.set_bytes(3, &p)?;
        enc.dispatch_threadgroups((hq, 1, 1), (32, 1, 1))
    }

    /// Encodes Split-KV FlashDecoding (`q_len == 1`) over BF16 KV cache.
    ///
    /// # Errors
    ///
    /// Returns [`BackendError::InvalidArgs`] on invalid geometry or undersized buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_splitkv_bf16(
        &self,
        enc: &mut B::Batch,
        q_bf16: B::View<'_>,
        k_cache_bf16: B::View<'_>,
        v_cache_bf16: B::View<'_>,
        partial_o_f32: B::View<'_>,
        partial_lse_f32: B::View<'_>,
        out_bf16: B::View<'_>,
        p: NopeAttnParams,
    ) -> Result<()> {
        self.gqa_decode_splitkv_bf16_pass1(
            enc,
            q_bf16,
            k_cache_bf16,
            v_cache_bf16,
            B::reborrow(partial_o_f32),
            B::reborrow(partial_lse_f32),
            p,
        )?;
        enc.barrier()?;
        self.gqa_decode_splitkv_pass2(enc, partial_o_f32, partial_lse_f32, out_bf16, p)
    }
}
