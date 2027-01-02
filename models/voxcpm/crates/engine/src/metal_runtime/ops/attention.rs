//! RoPE, KV-cache, and causal/bidirectional GQA SDPA dispatchers for [`MetalOps`].

use tensa_ops::{InferCausalAttnParams, NopeAttnParams, NopeKvAppendParams};

use super::{
    MetalOps, SPLITKV_MAX_HEAD_DIM, SPLITKV_MAX_HEADS, SPLITKV_NUM_SPLITS, check_bf16_bounds,
    checked_add, checked_bf16_bytes, checked_mul, dispatch_kernel, to_u32, to_u32s,
};
use crate::metal_runtime::{
    MetalError,
    context::{BufferSlice, CommandBatch, MetalBuffer},
};

fn check_even_head_dim(label: &str, head_dim: usize) -> Result<(), MetalError> {
    if !head_dim.is_multiple_of(2) || head_dim == 0 {
        return Err(MetalError::Shape(format!(
            "{label} head_dim must be non-zero even, got {head_dim}"
        )));
    }
    Ok(())
}

fn check_sdpa_dims(
    label: &str,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    max_heads: Option<usize>,
    max_dim: usize,
) -> Result<(usize, usize), MetalError> {
    if head_dim == 0
        || head_dim > max_dim
        || max_heads.is_some_and(|lim| num_heads > lim)
        || num_kv_heads == 0
        || !num_heads.is_multiple_of(num_kv_heads)
    {
        return Err(MetalError::Shape(format!(
            "invalid {label} heads/dim: H={num_heads}, H_kv={num_kv_heads}, D={head_dim}"
        )));
    }
    Ok((
        checked_mul(label, num_heads, head_dim)?,
        checked_mul(label, num_kv_heads, head_dim)?,
    ))
}

fn check_pair_buf_bytes(
    label: &str,
    a: &MetalBuffer,
    b: &MetalBuffer,
    need: usize,
) -> Result<(), MetalError> {
    if a.byte_len() < need || b.byte_len() < need {
        return Err(MetalError::Shape(format!(
            "{label} too small (a={}, b={}, need={need})",
            a.byte_len(),
            b.byte_len()
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn nope_attn_params(
    q_len: u32,
    kv_len: u32,
    start_pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
    num_splits: u32,
) -> NopeAttnParams {
    NopeAttnParams {
        q_len,
        kv_len,
        start_pos,
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
        num_splits,
        group_size: 0,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    }
}

impl MetalOps {
    fn resolve_rope_bufs<'a>(
        &'a self,
        rope: Option<(&'a MetalBuffer, &'a MetalBuffer)>,
    ) -> (&'a MetalBuffer, &'a MetalBuffer, u32) {
        match rope {
            Some((c, s)) => (c, s, 1),
            None => (&self.dummy_f32_buf, &self.dummy_f32_buf, 0),
        }
    }

    /// Applies precomputed LongRoPE `(cos_table, sin_table)` in-place to `x[batch, seq_len,
    /// num_heads, head_dim]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch or odd `head_dim`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_rope_bf16(
        &self,
        batch_enc: &CommandBatch,
        x: BufferSlice<'_>,
        cos_table: &MetalBuffer,
        sin_table: &MetalBuffer,
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
        pos_offset: usize,
    ) -> Result<(), MetalError> {
        check_even_head_dim("apply_rope", head_dim)?;
        let bl = checked_mul("apply_rope.bl", batch, seq_len)?;
        let hd = checked_mul("apply_rope.hd", num_heads, head_dim)?;
        check_bf16_bounds("apply_rope.x", x, bl, hd)?;
        if bl == 0 || num_heads == 0 {
            return Ok(());
        }
        let table_rows = checked_add("apply_rope.table_rows", pos_offset, seq_len)?;
        let table_elems = checked_mul("apply_rope.table_elems", table_rows, head_dim)?;
        let need_table_bytes = checked_mul("apply_rope.table_bytes", table_elems, 4)?;
        check_pair_buf_bytes(
            "apply_rope cos/sin table",
            cos_table,
            sin_table,
            need_table_bytes,
        )?;

        let [l_u, h_u, d_u, off_u] = to_u32s("rope", [seq_len, num_heads, head_dim, pos_offset])?;
        dispatch_kernel!(
            threads batch_enc, &self.apply_rope_bf16, (head_dim / 2, num_heads, bl), (32, 4, 1) =>
            slice(x), buf(cos_table), buf(sin_table), val(l_u), val(h_u), val(d_u), val(off_u)
        );
        Ok(())
    }

    /// Writes `k_in[seq_len, kv_stride]` and `v_in[seq_len, kv_stride]` into `k_cache`/`v_cache`
    /// starting at `pos_offset`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_write_bf16(
        &self,
        batch: &CommandBatch,
        k_in: BufferSlice<'_>,
        v_in: BufferSlice<'_>,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        seq_len: usize,
        kv_stride: usize,
        pos_offset: usize,
    ) -> Result<(), MetalError> {
        check_bf16_bounds("kv_write.k_in", k_in, seq_len, kv_stride)?;
        check_bf16_bounds("kv_write.v_in", v_in, seq_len, kv_stride)?;
        let end_rows = checked_add("kv_write.pos_offset", pos_offset, seq_len)?;
        let need_cache = checked_bf16_bytes("kv_write.cache", end_rows, kv_stride)?;
        check_pair_buf_bytes("KV cache capacity", k_cache, v_cache, need_cache)?;
        if seq_len == 0 || kv_stride == 0 {
            return Ok(());
        }
        let [head_dim, num_tokens, start_pos, capacity] =
            to_u32s("kv_write", [kv_stride, seq_len, pos_offset, end_rows])?;
        let params = NopeKvAppendParams {
            n_kv_heads: 1,
            head_dim,
            num_tokens,
            start_pos,
            capacity,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        dispatch_kernel!(
            threads batch, &self.kv_append_bf16, (kv_stride, seq_len, 1), (64, 4, 1) =>
            slice(k_in), slice(v_in), buf(k_cache), buf(v_cache), val(params)
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_split_qkv(
        label: &str,
        qkv: BufferSlice<'_>,
        q_out: BufferSlice<'_>,
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<(usize, usize), MetalError> {
        check_even_head_dim(label, head_dim)?;
        let bl = checked_mul(label, batch, seq_len)?;
        let total_heads = num_heads + 2 * num_kv_heads;
        check_bf16_bounds(label, qkv, bl, total_heads * head_dim)?;
        check_bf16_bounds(label, q_out, bl, num_heads * head_dim)?;
        Ok((bl, total_heads))
    }

    /// Splits fused `qkv[batch * seq_len, (num_heads + 2*num_kv_heads) * head_dim]` into `q_out`,
    /// `k_dst[kv_pos_offset..]`, and `v_dst[kv_pos_offset..]`, optionally applying LongRoPE to
    /// `Q` and `K` in the same kernel.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch or odd `head_dim`.
    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv_rope_bf16(
        &self,
        batch_enc: &CommandBatch,
        qkv: BufferSlice<'_>,
        q_out: BufferSlice<'_>,
        k_dst: BufferSlice<'_>,
        v_dst: BufferSlice<'_>,
        rope: Option<(&MetalBuffer, &MetalBuffer, usize)>,
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        kv_pos_offset: usize,
    ) -> Result<(), MetalError> {
        let (bl, total_heads) = Self::validate_split_qkv(
            "split_qkv_rope",
            qkv,
            q_out,
            batch,
            seq_len,
            num_heads,
            num_kv_heads,
            head_dim,
        )?;
        let kv_rows = kv_pos_offset + bl;
        check_bf16_bounds("split_qkv.k", k_dst, kv_rows, num_kv_heads * head_dim)?;
        check_bf16_bounds("split_qkv.v", v_dst, kv_rows, num_kv_heads * head_dim)?;
        if bl == 0 || total_heads == 0 {
            return Ok(());
        }
        let (cos_buf, sin_buf, apply_rope) = self.resolve_rope_bufs(rope.map(|(c, s, _)| (c, s)));
        let rope_off = rope.map_or(0, |(_, _, off)| off);
        let [l_u, h_u, kh_u, d_u, ro_u, kvo_u] = to_u32s(
            "split_qkv",
            [
                seq_len,
                num_heads,
                num_kv_heads,
                head_dim,
                rope_off,
                kv_pos_offset,
            ],
        )?;
        dispatch_kernel!(
            threads batch_enc, &self.split_qkv_rope_bf16, (head_dim / 2, total_heads, bl), (32, 4, 1) =>
            slice(qkv), slice(q_out), slice(k_dst), slice(v_dst), buf(cos_buf), buf(sin_buf),
            val(l_u), val(h_u), val(kh_u), val(d_u), val(ro_u), val(kvo_u), val(apply_rope)
        );
        Ok(())
    }

    /// Graph-invariant fused QKV split + LongRoPE + KV cache write reading `pos_offset` from
    /// device buffer `pos_dev[0]` (zero scalar param updates per decode step).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] on bounds mismatch or odd `head_dim`.
    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv_rope_devpos_bf16(
        &self,
        batch_enc: &CommandBatch,
        qkv: BufferSlice<'_>,
        q_out: BufferSlice<'_>,
        k_dst: BufferSlice<'_>,
        v_dst: BufferSlice<'_>,
        rope: Option<(&MetalBuffer, &MetalBuffer)>,
        pos_dev: &MetalBuffer,
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<(), MetalError> {
        let (bl, total_heads) = Self::validate_split_qkv(
            "split_qkv_rope_devpos",
            qkv,
            q_out,
            batch,
            seq_len,
            num_heads,
            num_kv_heads,
            head_dim,
        )?;
        if bl == 0 || total_heads == 0 {
            return Ok(());
        }
        let (cos_buf, sin_buf, apply_rope) = self.resolve_rope_bufs(rope);
        let [l_u, h_u, kh_u, d_u] = to_u32s(
            "split_qkv_devpos",
            [seq_len, num_heads, num_kv_heads, head_dim],
        )?;
        dispatch_kernel!(
            threads batch_enc, &self.split_qkv_rope_devpos_bf16, (head_dim / 2, total_heads, bl), (32, 4, 1) =>
            slice(qkv), slice(q_out), slice(k_dst), slice(v_dst), buf(cos_buf), buf(sin_buf),
            val(l_u), val(h_u), val(kh_u), val(d_u), buf(pos_dev), val(apply_rope)
        );
        Ok(())
    }

    /// Encodes causal GQA SDPA (`B == 1`) against pre-allocated KV caches.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions or buffer sizes are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_causal_gqa_bf16(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out: BufferSlice<'_>,
        l_q: usize,
        total_kv_len: usize,
        q_offset: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<(), MetalError> {
        let (q_stride, kv_stride) =
            check_sdpa_dims("SDPA", num_heads, num_kv_heads, head_dim, None, 256)?;
        check_bf16_bounds("sdpa_causal.q", q, l_q, q_stride)?;
        check_bf16_bounds("sdpa_causal.out", out, l_q, q_stride)?;
        let kv_need = checked_bf16_bytes("sdpa_causal.kv", total_kv_len, kv_stride)?;
        check_pair_buf_bytes("sdpa_causal KV cache", k_cache, v_cache, kv_need)?;
        if l_q == 0 || total_kv_len == 0 {
            return Ok(());
        }
        let [m_u, nh_u, nkv_u, hd_u, off_u] =
            to_u32s("sdpa", [l_q, num_heads, num_kv_heads, head_dim, q_offset])?;
        if q_offset
            .checked_add(l_q)
            .is_some_and(|end| end <= total_kv_len)
            && head_dim <= 128
            && head_dim.is_multiple_of(4)
        {
            let params = InferCausalAttnParams {
                m: m_u,
                n_heads: nh_u,
                n_kv: nkv_u,
                head_dim: hd_u,
                start_pos: off_u,
                scale,
            };
            dispatch_kernel!(
                groups batch, &self.infer_causal_gqa_attn_bf16, (num_heads, l_q, 1), (128, 1, 1) =>
                slice(q), buf(k_cache), buf(v_cache), slice(out), val(params)
            );
        } else {
            let params = nope_attn_params(
                m_u,
                to_u32("sdpa.total_kv_len", total_kv_len)?,
                off_u,
                nh_u,
                nkv_u,
                hd_u,
                scale,
                1,
            );
            let g_blocks = (num_heads / num_kv_heads).div_ceil(16);
            dispatch_kernel!(
                groups batch, &self.nope_gqa_attn_bf16, (num_kv_heads * g_blocks, l_q, 1), (128, 1, 1) =>
                slice(q), buf(k_cache), buf(v_cache), slice(out), val(params)
            );
        }
        Ok(())
    }

    /// Graph-invariant causal GQA SDPA (`B == 1`, `l_q == 1`) reading `total_kv_len` from device
    /// buffer `kv_len_dev[0]` via 8-way Split-KV FlashDecoding (zero scalar param updates per
    /// step).
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions or buffer sizes are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_causal_gqa_devlen_bf16(
        &self,
        batch: &CommandBatch,
        q: BufferSlice<'_>,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out: BufferSlice<'_>,
        kv_len_dev: &MetalBuffer,
        _pos_dev: &MetalBuffer,
        l_q: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<(), MetalError> {
        let (q_stride, _) = check_sdpa_dims(
            "SDPA devlen",
            num_heads,
            num_kv_heads,
            head_dim,
            Some(SPLITKV_MAX_HEADS),
            SPLITKV_MAX_HEAD_DIM,
        )?;
        check_bf16_bounds("sdpa_causal_devlen.q", q, l_q, q_stride)?;
        check_bf16_bounds("sdpa_causal_devlen.out", out, l_q, q_stride)?;
        if l_q == 0 {
            return Ok(());
        }
        if l_q != 1 {
            return Err(MetalError::Shape(format!(
                "sdpa_causal_gqa_devlen_bf16 requires l_q == 1, got {l_q}"
            )));
        }
        let [nh_u, nkv_u, hd_u] = to_u32s("sdpa_devlen", [num_heads, num_kv_heads, head_dim])?;
        let params = nope_attn_params(1, 0, 0, nh_u, nkv_u, hd_u, scale, SPLITKV_NUM_SPLITS as u32);
        dispatch_kernel!(
            groups batch, &self.nope_splitkv_devlen_pass1_bf16,
            (num_heads, SPLITKV_NUM_SPLITS, 1), (32, 1, 1) =>
            slice(q), buf(k_cache), buf(v_cache),
            buf(&self.splitkv_partial_o), buf(&self.splitkv_partial_lse),
            buf(kv_len_dev), val(params)
        );
        dispatch_kernel!(
            groups batch, &self.nope_splitkv_pass2_bf16, (num_heads, 1, 1), (32, 1, 1) =>
            buf(&self.splitkv_partial_o), buf(&self.splitkv_partial_lse), slice(out), val(params)
        );
        Ok(())
    }

    /// Encodes non-causal bidirectional GQA/MHA SDPA for batched `[batch, seq_len, H, D]`.
    ///
    /// # Errors
    /// Returns [`MetalError::Shape`] if dimensions or buffer sizes are invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_full_bf16(
        &self,
        batch_enc: &CommandBatch,
        q: BufferSlice<'_>,
        k: BufferSlice<'_>,
        v: BufferSlice<'_>,
        out: BufferSlice<'_>,
        batch: usize,
        seq_len: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<(), MetalError> {
        let (q_stride, kv_stride) =
            check_sdpa_dims("sdpa_full", num_heads, num_kv_heads, head_dim, None, 256)?;
        let bl = checked_mul("sdpa_full.bl", batch, seq_len)?;
        check_bf16_bounds("sdpa_full.q", q, bl, q_stride)?;
        check_bf16_bounds("sdpa_full.k", k, bl, kv_stride)?;
        check_bf16_bounds("sdpa_full.v", v, bl, kv_stride)?;
        check_bf16_bounds("sdpa_full.out", out, bl, q_stride)?;
        if bl == 0 {
            return Ok(());
        }
        let [b_u, l_u, nh_u, nkv_u, hd_u] = to_u32s(
            "sdpa_full",
            [batch, seq_len, num_heads, num_kv_heads, head_dim],
        )?;
        dispatch_kernel!(
            groups batch_enc, &self.sdpa_full_bf16, (num_heads, seq_len, batch), (32, 1, 1) =>
            slice(q), slice(k), slice(v), slice(out),
            val(b_u), val(l_u), val(nh_u), val(nkv_u), val(hd_u), val(scale)
        );
        Ok(())
    }
}
