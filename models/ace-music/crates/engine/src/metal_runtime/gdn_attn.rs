//! Safe Metal dispatch wrappers for GDN, causal depthwise Conv1d + `SiLU`, Partial `NeoX` `RoPE`,
//! KV Cache writes, and GQA `FlashAttention` (`clade:DES-438`).

use crate::metal_runtime::{
    MetalError, MetalResult,
    context::{BufferSlice, CommandBatch, MetalContext},
};

fn checked_u32(val: usize, name: &str) -> MetalResult<u32> {
    u32::try_from(val).map_err(|_| MetalError::Shape(format!("{name}={val} exceeds u32::MAX")))
}

fn check_slice_bytes(slice: BufferSlice<'_>, min_bytes: usize, name: &str) -> MetalResult<()> {
    check_aligned(slice, min_bytes, 2, name)
}

fn check_aligned(
    slice: BufferSlice<'_>,
    min_bytes: usize,
    align: usize,
    name: &str,
) -> MetalResult<()> {
    if !slice.offset().is_multiple_of(align) {
        return Err(MetalError::Shape(format!(
            "{name} offset {} is not {align}-byte aligned",
            slice.offset()
        )));
    }
    if slice.byte_len() < min_bytes {
        return Err(MetalError::Shape(format!(
            "{name} buffer too small: have {}B, need {min_bytes}B",
            slice.byte_len()
        )));
    }
    Ok(())
}

/// Parameters for [`encode_causal_conv1d_silu_bf16`].
#[derive(Debug, Clone, Copy)]
pub struct CausalConv1dParams {
    /// Sequence length `T`.
    pub seq_len: usize,
    /// Number of depthwise channels `C` (e.g. `6144`).
    pub channels: usize,
    /// Kernel size `K` (`1..=8`, `4` for Qwen3.5).
    pub kernel_size: usize,
    /// Whether `conv_state` holds valid prior `K-1` rows.
    pub has_state: bool,
    /// Whether to write back the final `K-1` pre-conv rows into `conv_state`.
    pub update_state: bool,
    /// Reverse scan order for `DiT` odd-indexed GDN layers.
    pub reverse: bool,
}

/// Dispatches causal depthwise Conv1d + `SiLU` on `input[T, C]` (BF16).
///
/// # Errors
/// Returns [`MetalError`] if kernel size exceeds 8 or buffer sizes mismatch.
pub fn encode_causal_conv1d_silu_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: BufferSlice<'_>,
    weight: BufferSlice<'_>,
    conv_state: BufferSlice<'_>,
    output: BufferSlice<'_>,
    params: CausalConv1dParams,
) -> MetalResult<()> {
    if params.seq_len == 0 || params.channels == 0 {
        return Ok(());
    }
    if params.kernel_size == 0 || params.kernel_size > 8 {
        return Err(MetalError::Shape(format!(
            "causal conv1d kernel_size={} must be in 1..=8",
            params.kernel_size
        )));
    }
    let io_bytes = params
        .seq_len
        .saturating_mul(params.channels)
        .saturating_mul(2);
    check_slice_bytes(input, io_bytes, "input")?;
    check_slice_bytes(output, io_bytes, "output")?;
    check_slice_bytes(
        weight,
        params
            .channels
            .saturating_mul(params.kernel_size)
            .saturating_mul(2),
        "weight",
    )?;
    if params.has_state || params.update_state {
        check_slice_bytes(
            conv_state,
            (params.kernel_size - 1)
                .saturating_mul(params.channels)
                .saturating_mul(2),
            "conv_state",
        )?;
    }

    let seq_u32 = checked_u32(params.seq_len, "seq_len")?;
    let ch_u32 = checked_u32(params.channels, "channels")?;
    let k_u32 = checked_u32(params.kernel_size, "kernel_size")?;
    let has_s: u32 = u32::from(params.has_state);
    let upd_s: u32 = u32::from(params.update_state);
    let rev: u32 = u32::from(params.reverse);

    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    if !params.has_state && !params.update_state && params.seq_len >= 16 {
        let pso = ctx.pipeline("causal_depthwise_conv1d_silu_parallel_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_slice(0, input);
        batch.set_slice(1, weight);
        batch.set_slice(2, output);
        batch.set_bytes(3, &seq_u32);
        batch.set_bytes(4, &ch_u32);
        batch.set_bytes(5, &k_u32);
        batch.set_bytes(6, &rev);
        batch.dispatch_threads(
            (params.channels, params.seq_len, 1),
            (params.channels.min(64), params.seq_len.min(4), 1),
        );
        return Ok(());
    }

    let pso = ctx.pipeline("causal_depthwise_conv1d_silu_bf16")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, input);
    batch.set_slice(1, weight);
    batch.set_slice(2, conv_state);
    batch.set_slice(3, output);
    batch.set_bytes(4, &seq_u32);
    batch.set_bytes(5, &ch_u32);
    batch.set_bytes(6, &k_u32);
    batch.set_bytes(7, &has_s);
    batch.set_bytes(8, &upd_s);
    batch.set_bytes(9, &rev);
    batch.dispatch_threads((params.channels, 1, 1), (params.channels.min(256), 1, 1));
    Ok(())
}

/// Parameters for [`encode_gdn_recurrent_scan_f32`].
#[derive(Debug, Clone, Copy)]
pub struct GdnScanParams {
    /// Total tokens processed in this scan (`T`).
    pub seq_len: usize,
    /// Number of leading tokens whose recurrent state is persisted back to `state`
    /// (`0..=seq_len`).
    pub commit_len: usize,
    /// Number of key/query heads (`16`).
    pub num_k_heads: usize,
    /// Number of value heads (`16`, multiple of `num_k_heads`).
    pub num_v_heads: usize,
    /// Key/query head dimension (`<= 128`).
    pub head_k_dim: usize,
    /// Value head dimension (multiple of `32`).
    pub head_v_dim: usize,
}

/// Dispatches strict-FP32 Gated Delta Net (GDN) recurrent scan (`clade:RES-186`).
///
/// # Errors
/// Returns [`MetalError`] if dimensions are unsupported or buffers are undersized.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_recurrent_scan_f32(
    ctx: &MetalContext,
    batch: &CommandBatch,
    mixed_bf16: BufferSlice<'_>,
    b_raw_bf16: BufferSlice<'_>,
    a_raw_bf16: BufferSlice<'_>,
    a_log_f32: BufferSlice<'_>,
    dt_bias_f32: BufferSlice<'_>,
    state_f32: BufferSlice<'_>,
    out_f32: BufferSlice<'_>,
    params: GdnScanParams,
) -> MetalResult<()> {
    if params.seq_len == 0 {
        return Ok(());
    }
    if params.head_k_dim == 0 || params.head_k_dim > 128 {
        return Err(MetalError::Shape(format!(
            "GDN head_k_dim={} must be in 1..=128",
            params.head_k_dim
        )));
    }
    if params.head_v_dim == 0 || !params.head_v_dim.is_multiple_of(32) {
        return Err(MetalError::Shape(format!(
            "GDN head_v_dim={} must be a positive multiple of 32",
            params.head_v_dim
        )));
    }
    if params.num_k_heads == 0 || !params.num_v_heads.is_multiple_of(params.num_k_heads) {
        return Err(MetalError::Shape(format!(
            "GDN num_v_heads={} must be a multiple of num_k_heads={}",
            params.num_v_heads, params.num_k_heads
        )));
    }
    if params.commit_len > params.seq_len {
        return Err(MetalError::Shape(format!(
            "GDN commit_len={} > seq_len={}",
            params.commit_len, params.seq_len
        )));
    }

    let conv_dim = params
        .num_k_heads
        .saturating_mul(params.head_k_dim)
        .saturating_mul(2)
        .saturating_add(params.num_v_heads.saturating_mul(params.head_v_dim));
    check_slice_bytes(
        mixed_bf16,
        params.seq_len.saturating_mul(conv_dim).saturating_mul(2),
        "mixed_bf16",
    )?;
    let gate_bytes = params
        .seq_len
        .saturating_mul(params.num_v_heads)
        .saturating_mul(2);
    check_slice_bytes(b_raw_bf16, gate_bytes, "b_raw_bf16")?;
    check_slice_bytes(a_raw_bf16, gate_bytes, "a_raw_bf16")?;
    check_aligned(
        a_log_f32,
        params.num_v_heads.saturating_mul(4),
        4,
        "a_log_f32",
    )?;
    check_aligned(
        dt_bias_f32,
        params.num_v_heads.saturating_mul(4),
        4,
        "dt_bias_f32",
    )?;
    check_aligned(
        state_f32,
        params
            .num_v_heads
            .saturating_mul(params.head_k_dim)
            .saturating_mul(params.head_v_dim)
            .saturating_mul(4),
        4,
        "state_f32",
    )?;
    check_aligned(
        out_f32,
        params
            .seq_len
            .saturating_mul(params.num_v_heads)
            .saturating_mul(params.head_v_dim)
            .saturating_mul(4),
        4,
        "out_f32",
    )?;

    let pso = ctx.pipeline("gdn_recurrent_scan_fast_f32")?;
    let seq_u32 = checked_u32(params.seq_len, "seq_len")?;
    let commit_u32 = checked_u32(params.commit_len, "commit_len")?;
    let key_heads_u32 = checked_u32(params.num_k_heads, "num_k_heads")?;
    let val_heads_u32 = checked_u32(params.num_v_heads, "num_v_heads")?;
    let key_dim_u32 = checked_u32(params.head_k_dim, "head_k_dim")?;
    let val_dim_u32 = checked_u32(params.head_v_dim, "head_v_dim")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, mixed_bf16);
    batch.set_slice(1, b_raw_bf16);
    batch.set_slice(2, a_raw_bf16);
    batch.set_slice(3, a_log_f32);
    batch.set_slice(4, dt_bias_f32);
    batch.set_slice(5, state_f32);
    batch.set_slice(6, out_f32);
    batch.set_bytes(7, &seq_u32);
    batch.set_bytes(8, &commit_u32);
    batch.set_bytes(9, &key_heads_u32);
    batch.set_bytes(10, &val_heads_u32);
    batch.set_bytes(11, &key_dim_u32);
    batch.set_bytes(12, &val_dim_u32);
    batch.dispatch_threadgroups((params.head_v_dim / 32, params.num_v_heads, 1), (128, 1, 1));
    Ok(())
}

/// Returns the scratch buffer size in bytes required by [`encode_gdn_chunkwise_wy_f32`] for a
/// chunk size of `C = 32`.
#[must_use]
pub const fn gdn_wy_scratch_bytes(
    seq_len: usize,
    num_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
) -> usize {
    const CHUNK: usize = 32;
    let num_chunks = seq_len.div_ceil(CHUNK);
    let chunk_elems = CHUNK
        .saturating_mul(
            3usize
                .saturating_mul(head_k_dim)
                .saturating_add(head_v_dim)
                .saturating_add(CHUNK),
        )
        .saturating_add(1);
    num_v_heads
        .saturating_mul(num_chunks)
        .saturating_mul(chunk_elems)
        .saturating_mul(4)
}

/// Dispatches Chunkwise Parallel WY Gated Delta Net (`C = 32`, strict FP32) when `seq_len >= 32`
/// and `commit_len` is `0` or `seq_len`, otherwise delegating cleanly to
/// [`encode_gdn_recurrent_scan_f32`].
///
/// # Errors
/// Returns [`MetalError`] if dimensions are unsupported or buffers/scratch are undersized.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_chunkwise_wy_f32(
    ctx: &MetalContext,
    batch: &CommandBatch,
    mixed_bf16: BufferSlice<'_>,
    b_raw_bf16: BufferSlice<'_>,
    a_raw_bf16: BufferSlice<'_>,
    a_log_f32: BufferSlice<'_>,
    dt_bias_f32: BufferSlice<'_>,
    state_f32: BufferSlice<'_>,
    out_f32: BufferSlice<'_>,
    wy_scratch_f32: Option<BufferSlice<'_>>,
    params: GdnScanParams,
) -> MetalResult<()> {
    if params.seq_len == 0 {
        return Ok(());
    }
    let need_scratch = gdn_wy_scratch_bytes(
        params.seq_len,
        params.num_v_heads,
        params.head_k_dim,
        params.head_v_dim,
    );
    let can_use_wy = params.seq_len >= 32
        && (params.commit_len == 0 || params.commit_len == params.seq_len)
        && params.head_k_dim.is_multiple_of(4)
        && wy_scratch_f32
            .is_some_and(|s| s.offset().is_multiple_of(16) && s.byte_len() >= need_scratch);

    let Some(scratch) = wy_scratch_f32.filter(|_| can_use_wy) else {
        return encode_gdn_recurrent_scan_f32(
            ctx,
            batch,
            mixed_bf16,
            b_raw_bf16,
            a_raw_bf16,
            a_log_f32,
            dt_bias_f32,
            state_f32,
            out_f32,
            params,
        );
    };

    if params.head_k_dim == 0 || params.head_k_dim > 128 {
        return Err(MetalError::Shape(format!(
            "GDN head_k_dim={} must be in 1..=128",
            params.head_k_dim
        )));
    }
    if params.head_v_dim == 0 || !params.head_v_dim.is_multiple_of(32) {
        return Err(MetalError::Shape(format!(
            "GDN head_v_dim={} must be a positive multiple of 32",
            params.head_v_dim
        )));
    }
    if params.num_k_heads == 0 || !params.num_v_heads.is_multiple_of(params.num_k_heads) {
        return Err(MetalError::Shape(format!(
            "GDN num_v_heads={} must be a multiple of num_k_heads={}",
            params.num_v_heads, params.num_k_heads
        )));
    }

    let conv_dim = params
        .num_k_heads
        .saturating_mul(params.head_k_dim)
        .saturating_mul(2)
        .saturating_add(params.num_v_heads.saturating_mul(params.head_v_dim));
    check_slice_bytes(
        mixed_bf16,
        params.seq_len.saturating_mul(conv_dim).saturating_mul(2),
        "mixed_bf16",
    )?;
    let gate_bytes = params
        .seq_len
        .saturating_mul(params.num_v_heads)
        .saturating_mul(2);
    check_slice_bytes(b_raw_bf16, gate_bytes, "b_raw_bf16")?;
    check_slice_bytes(a_raw_bf16, gate_bytes, "a_raw_bf16")?;
    check_aligned(
        a_log_f32,
        params.num_v_heads.saturating_mul(4),
        4,
        "a_log_f32",
    )?;
    check_aligned(
        dt_bias_f32,
        params.num_v_heads.saturating_mul(4),
        4,
        "dt_bias_f32",
    )?;
    check_aligned(
        state_f32,
        params
            .num_v_heads
            .saturating_mul(params.head_k_dim)
            .saturating_mul(params.head_v_dim)
            .saturating_mul(4),
        4,
        "state_f32",
    )?;
    check_aligned(
        out_f32,
        params
            .seq_len
            .saturating_mul(params.num_v_heads)
            .saturating_mul(params.head_v_dim)
            .saturating_mul(4),
        4,
        "out_f32",
    )?;
    check_aligned(scratch, need_scratch, 16, "wy_scratch_f32")?;

    let num_chunks = params.seq_len.div_ceil(32);
    let seq_u32 = checked_u32(params.seq_len, "seq_len")?;
    let commit_u32 = checked_u32(params.commit_len, "commit_len")?;
    let key_heads_u32 = checked_u32(params.num_k_heads, "num_k_heads")?;
    let val_heads_u32 = checked_u32(params.num_v_heads, "num_v_heads")?;
    let key_dim_u32 = checked_u32(params.head_k_dim, "head_k_dim")?;
    let val_dim_u32 = checked_u32(params.head_v_dim, "head_v_dim")?;

    let pso_prep = ctx.pipeline("gdn_wy_prep_f32")?;
    batch.set_pipeline(&pso_prep);
    batch.set_slice(0, mixed_bf16);
    batch.set_slice(1, b_raw_bf16);
    batch.set_slice(2, a_raw_bf16);
    batch.set_slice(3, a_log_f32);
    batch.set_slice(4, dt_bias_f32);
    batch.set_slice(5, scratch);
    batch.set_bytes(6, &seq_u32);
    batch.set_bytes(7, &key_heads_u32);
    batch.set_bytes(8, &val_heads_u32);
    batch.set_bytes(9, &key_dim_u32);
    batch.set_bytes(10, &val_dim_u32);
    batch.dispatch_threadgroups((num_chunks, params.num_v_heads, 1), (128, 1, 1));

    let pso_scan = ctx.pipeline("gdn_wy_scan_f32")?;
    batch.set_pipeline(&pso_scan);
    batch.set_slice(0, scratch);
    batch.set_slice(1, state_f32);
    batch.set_slice(2, out_f32);
    batch.set_bytes(3, &seq_u32);
    batch.set_bytes(4, &commit_u32);
    batch.set_bytes(5, &val_heads_u32);
    batch.set_bytes(6, &key_dim_u32);
    batch.set_bytes(7, &val_dim_u32);
    batch.dispatch_threadgroups((params.head_v_dim / 32, params.num_v_heads, 1), (128, 1, 1));
    Ok(())
}

/// Dispatches in-place Partial `NeoX` `RoPE` on `tensor[seq_len, num_heads, head_dim]` (BF16).
///
/// # Errors
/// Returns [`MetalError`] on invalid dimensions or undersized buffer.
#[allow(clippy::too_many_arguments)]
pub fn encode_partial_rope_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    tensor: BufferSlice<'_>,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos_offset: usize,
    rope_theta: f32,
) -> MetalResult<()> {
    if seq_len == 0 || rotary_dim == 0 {
        return Ok(());
    }
    if !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
        return Err(MetalError::Shape(format!(
            "invalid rotary_dim={rotary_dim} for head_dim={head_dim}"
        )));
    }
    check_slice_bytes(
        tensor,
        seq_len
            .saturating_mul(num_heads)
            .saturating_mul(head_dim)
            .saturating_mul(2),
        "tensor",
    )?;

    let pso = ctx.pipeline("partial_rope_bf16")?;
    let s_u32 = checked_u32(seq_len, "seq_len")?;
    let h_u32 = checked_u32(num_heads, "num_heads")?;
    let d_u32 = checked_u32(head_dim, "head_dim")?;
    let r_u32 = checked_u32(rotary_dim, "rotary_dim")?;
    let p_u32 = checked_u32(pos_offset, "pos_offset")?;
    let half_r = rotary_dim / 2;

    batch.set_pipeline(&pso);
    batch.set_slice(0, tensor);
    batch.set_bytes(1, &s_u32);
    batch.set_bytes(2, &h_u32);
    batch.set_bytes(3, &d_u32);
    batch.set_bytes(4, &r_u32);
    batch.set_bytes(5, &p_u32);
    batch.set_bytes(6, &rope_theta);
    batch.dispatch_threads((half_r, num_heads, seq_len), (half_r.min(64), 1, 1));
    Ok(())
}

/// Graph-invariant Partial `NeoX` `RoPE` reading `pos_offset` from device buffer `pos_dev[0]`.
///
/// # Errors
/// Returns [`MetalError`] on invalid dimensions or undersized buffer.
#[allow(clippy::too_many_arguments)]
pub fn encode_partial_rope_devpos_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    tensor: BufferSlice<'_>,
    pos_dev: BufferSlice<'_>,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
) -> MetalResult<()> {
    if seq_len == 0 || rotary_dim == 0 {
        return Ok(());
    }
    if !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
        return Err(MetalError::Shape(format!(
            "invalid rotary_dim={rotary_dim} for head_dim={head_dim}"
        )));
    }
    check_slice_bytes(
        tensor,
        seq_len
            .saturating_mul(num_heads)
            .saturating_mul(head_dim)
            .saturating_mul(2),
        "tensor",
    )?;
    check_slice_bytes(pos_dev, 4, "pos_dev")?;

    let pso = ctx.pipeline("partial_rope_devpos_bf16")?;
    let s_u32 = checked_u32(seq_len, "seq_len")?;
    let h_u32 = checked_u32(num_heads, "num_heads")?;
    let d_u32 = checked_u32(head_dim, "head_dim")?;
    let r_u32 = checked_u32(rotary_dim, "rotary_dim")?;
    let half_r = rotary_dim / 2;

    batch.set_pipeline(&pso);
    batch.set_slice(0, tensor);
    batch.set_bytes(1, &s_u32);
    batch.set_bytes(2, &h_u32);
    batch.set_bytes(3, &d_u32);
    batch.set_bytes(4, &r_u32);
    batch.set_slice(5, pos_dev);
    batch.set_bytes(6, &rope_theta);
    batch.dispatch_threads((half_r, num_heads, seq_len), (half_r.min(64), 1, 1));
    Ok(())
}

/// Dispatches KV-cache append write at `[pos_offset..pos_offset + seq_len)`.
///
/// # Errors
/// Returns [`MetalError`] if out of bounds.
#[allow(clippy::too_many_arguments)]
pub fn encode_kv_cache_write_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    src: BufferSlice<'_>,
    cache: BufferSlice<'_>,
    seq_len: usize,
    row_elems: usize,
    pos_offset: usize,
    max_seq: usize,
) -> MetalResult<()> {
    if seq_len == 0 {
        return Ok(());
    }
    if pos_offset.saturating_add(seq_len) > max_seq {
        return Err(MetalError::Shape(format!(
            "KV cache overflow: pos_offset={pos_offset} + seq_len={seq_len} > max_seq={max_seq}"
        )));
    }
    check_slice_bytes(
        src,
        seq_len.saturating_mul(row_elems).saturating_mul(2),
        "src",
    )?;
    check_slice_bytes(
        cache,
        max_seq.saturating_mul(row_elems).saturating_mul(2),
        "cache",
    )?;

    let pso = ctx.pipeline("kv_cache_write_bf16")?;
    let s_u32 = checked_u32(seq_len, "seq_len")?;
    let r_u32 = checked_u32(row_elems, "row_elems")?;
    let p_u32 = checked_u32(pos_offset, "pos_offset")?;
    let m_u32 = checked_u32(max_seq, "max_seq")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, src);
    batch.set_slice(1, cache);
    batch.set_bytes(2, &s_u32);
    batch.set_bytes(3, &r_u32);
    batch.set_bytes(4, &p_u32);
    batch.set_bytes(5, &m_u32);
    batch.dispatch_threads((row_elems, seq_len, 1), (row_elems.min(256), 1, 1));
    Ok(())
}

/// Graph-invariant KV-cache write reading `pos_offset` from device buffer `pos_dev[0]`.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized.
#[allow(clippy::too_many_arguments)]
pub fn encode_kv_cache_write_devpos_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    src: BufferSlice<'_>,
    cache: BufferSlice<'_>,
    pos_dev: BufferSlice<'_>,
    seq_len: usize,
    row_elems: usize,
    max_seq: usize,
) -> MetalResult<()> {
    if seq_len == 0 {
        return Ok(());
    }
    check_slice_bytes(
        src,
        seq_len.saturating_mul(row_elems).saturating_mul(2),
        "src",
    )?;
    check_slice_bytes(
        cache,
        max_seq.saturating_mul(row_elems).saturating_mul(2),
        "cache",
    )?;
    check_slice_bytes(pos_dev, 4, "pos_dev")?;

    let pso = ctx.pipeline("kv_cache_write_devpos_bf16")?;
    let s_u32 = checked_u32(seq_len, "seq_len")?;
    let r_u32 = checked_u32(row_elems, "row_elems")?;
    let m_u32 = checked_u32(max_seq, "max_seq")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, src);
    batch.set_slice(1, cache);
    batch.set_bytes(2, &s_u32);
    batch.set_bytes(3, &r_u32);
    batch.set_slice(4, pos_dev);
    batch.set_bytes(5, &m_u32);
    batch.dispatch_threads((row_elems, seq_len, 1), (row_elems.min(256), 1, 1));
    Ok(())
}

/// Parameters for [`encode_sdpa_gqa_gated_bf16`].
#[derive(Debug, Clone, Copy)]
pub struct SdpaParams {
    /// Query sequence length `L_q`.
    pub l_q: usize,
    /// Key/Value sequence length `L_k`.
    pub l_k: usize,
    /// Query head count (`8` for Qwen3.5).
    pub num_q_heads: usize,
    /// Key/Value head count (`2` for Qwen3.5).
    pub num_kv_heads: usize,
    /// Head dimension (`<= 256`, `256` for Qwen3.5).
    pub head_dim: usize,
    /// Attention scale (`head_dim^-0.5`).
    pub scale: f32,
    /// Whether causal masking applies (`k_pos <= q_offset + q_pos`).
    pub is_causal: bool,
    /// Starting position of the first query token for causal masking.
    pub q_offset: usize,
}

/// Dispatches GQA online-softmax `FlashAttention` with optional Qwen3.5 sigmoid output gate.
///
/// # Errors
/// Returns [`MetalError`] if dimensions are invalid or buffers are undersized.
#[allow(clippy::too_many_arguments)]
pub fn encode_sdpa_gqa_gated_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    query: BufferSlice<'_>,
    key: BufferSlice<'_>,
    value: BufferSlice<'_>,
    gate: Option<BufferSlice<'_>>,
    output: BufferSlice<'_>,
    params: SdpaParams,
) -> MetalResult<()> {
    if params.l_q == 0 || params.l_k == 0 {
        return Ok(());
    }
    if params.head_dim == 0 || params.head_dim > 256 {
        return Err(MetalError::Shape(format!(
            "SDPA head_dim={} must be in 1..=256",
            params.head_dim
        )));
    }
    if params.num_kv_heads == 0 || !params.num_q_heads.is_multiple_of(params.num_kv_heads) {
        return Err(MetalError::Shape(format!(
            "SDPA num_q_heads={} not divisible by num_kv_heads={}",
            params.num_q_heads, params.num_kv_heads
        )));
    }

    let q_bytes = params
        .l_q
        .saturating_mul(params.num_q_heads)
        .saturating_mul(params.head_dim)
        .saturating_mul(2);
    let kv_bytes = params
        .l_k
        .saturating_mul(params.num_kv_heads)
        .saturating_mul(params.head_dim)
        .saturating_mul(2);
    check_slice_bytes(query, q_bytes, "query")?;
    check_slice_bytes(key, kv_bytes, "key")?;
    check_slice_bytes(value, kv_bytes, "value")?;
    check_slice_bytes(output, q_bytes, "output")?;
    if let Some(g) = gate {
        check_slice_bytes(g, q_bytes, "gate")?;
    }

    let query_len_u32 = checked_u32(params.l_q, "l_q")?;
    let key_len_u32 = checked_u32(params.l_k, "l_k")?;
    let hq_u32 = checked_u32(params.num_q_heads, "num_q_heads")?;
    let hkv_u32 = checked_u32(params.num_kv_heads, "num_kv_heads")?;
    let d_u32 = checked_u32(params.head_dim, "head_dim")?;
    let causal_u32: u32 = u32::from(params.is_causal);
    let qoff_u32 = checked_u32(params.q_offset, "q_offset")?;
    let has_gate: u32 = u32::from(gate.is_some());
    let gate_slice = gate.unwrap_or(query);

    // 1) Decode / speculative verify fast path (`l_q <= 16`): 4-warp Split-KV with vectorized
    //    bfloat4 loads for head_dim == 256 (works for both causal verify and bidirectional draft).
    if params.l_q <= 16
        && params.l_k >= 16
        && (params.head_dim != 256
            || (query.offset().is_multiple_of(8)
                && key.offset().is_multiple_of(8)
                && value.offset().is_multiple_of(8)
                && output.offset().is_multiple_of(8)
                && gate_slice.offset().is_multiple_of(8)))
    {
        let pso = ctx.pipeline("sdpa_gqa_gated_decode_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_slice(0, query);
        batch.set_slice(1, key);
        batch.set_slice(2, value);
        batch.set_slice(3, gate_slice);
        batch.set_slice(4, output);
        batch.set_bytes(5, &query_len_u32);
        batch.set_bytes(6, &key_len_u32);
        batch.set_bytes(7, &hq_u32);
        batch.set_bytes(8, &hkv_u32);
        batch.set_bytes(9, &d_u32);
        batch.set_bytes(10, &params.scale);
        batch.set_bytes(11, &causal_u32);
        batch.set_bytes(12, &qoff_u32);
        batch.set_bytes(13, &has_gate);
        batch.dispatch_threadgroups((params.num_q_heads, params.l_q, 1), (128, 1, 1));
        return Ok(());
    }

    // 2) Prefill / DiT FlashAttention-2 (Metal 4 NAX or CUDA SM80 Tensor Cores)
    #[cfg(feature = "cuda")]
    if params.l_q >= 32 && params.head_dim.is_multiple_of(16) {
        let pso = ctx.pipeline("sdpa_gqa_gated_fa2_bf16")?;
        batch.set_pipeline(&pso);
        batch.set_slice(0, query);
        batch.set_slice(1, key);
        batch.set_slice(2, value);
        batch.set_slice(3, gate_slice);
        batch.set_slice(4, output);
        batch.set_bytes(5, &query_len_u32);
        batch.set_bytes(6, &key_len_u32);
        batch.set_bytes(7, &hq_u32);
        batch.set_bytes(8, &hkv_u32);
        batch.set_bytes(9, &d_u32);
        batch.set_bytes(10, &params.scale);
        batch.set_bytes(11, &causal_u32);
        batch.set_bytes(12, &qoff_u32);
        batch.set_bytes(13, &has_gate);
        batch.dispatch_threadgroups(
            (params.num_q_heads, params.l_q.div_ceil(64), 1),
            (128, 1, 1),
        );
        return Ok(());
    }

    #[cfg(not(feature = "cuda"))]
    if ctx.supports_nax() && params.l_q >= 32 && matches!(params.head_dim, 128 | 256) {
        let kernel = if params.head_dim == 128 {
            "sdpa_gqa_gated_nax_d128_bf16"
        } else {
            "sdpa_gqa_gated_nax_d256_bf16"
        };
        let pso = ctx.pipeline(kernel)?;
        batch.set_pipeline(&pso);
        batch.set_slice(0, query);
        batch.set_slice(1, key);
        batch.set_slice(2, value);
        batch.set_slice(3, gate_slice);
        batch.set_slice(4, output);
        batch.set_bytes(5, &query_len_u32);
        batch.set_bytes(6, &key_len_u32);
        batch.set_bytes(7, &hq_u32);
        batch.set_bytes(8, &hkv_u32);
        batch.set_bytes(9, &params.scale);
        batch.set_bytes(10, &causal_u32);
        batch.set_bytes(11, &qoff_u32);
        batch.set_bytes(12, &has_gate);
        batch.dispatch_threadgroups(
            (params.num_q_heads, params.l_q.div_ceil(32), 1),
            (128, 1, 1),
        );
        return Ok(());
    }

    let pso = ctx.pipeline("sdpa_gqa_gated_bf16")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, query);
    batch.set_slice(1, key);
    batch.set_slice(2, value);
    batch.set_slice(3, gate_slice);
    batch.set_slice(4, output);
    batch.set_bytes(5, &query_len_u32);
    batch.set_bytes(6, &key_len_u32);
    batch.set_bytes(7, &hq_u32);
    batch.set_bytes(8, &hkv_u32);
    batch.set_bytes(9, &d_u32);
    batch.set_bytes(10, &params.scale);
    batch.set_bytes(11, &causal_u32);
    batch.set_bytes(12, &qoff_u32);
    batch.set_bytes(13, &has_gate);
    batch.dispatch_threadgroups((params.num_q_heads, params.l_q, 1), (32, 1, 1));
    Ok(())
}

/// Graph-invariant 4-warp Split-KV GQA `FlashAttention` with optional sigmoid gate reading `l_k`
/// and `q_offset` from device buffers `kv_len_dev[0]` and `pos_dev[0]` (zero scalar param updates
/// across decode steps).
///
/// # Errors
/// Returns [`MetalError`] if dimensions are invalid or buffers are undersized.
#[allow(clippy::too_many_arguments)]
pub fn encode_sdpa_gqa_gated_devlen_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    query: BufferSlice<'_>,
    key: BufferSlice<'_>,
    value: BufferSlice<'_>,
    gate: Option<BufferSlice<'_>>,
    output: BufferSlice<'_>,
    kv_len_dev: BufferSlice<'_>,
    pos_dev: BufferSlice<'_>,
    l_q: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    is_causal: bool,
) -> MetalResult<()> {
    if l_q == 0 {
        return Ok(());
    }
    if head_dim == 0 || head_dim > 256 {
        return Err(MetalError::Shape(format!(
            "SDPA devlen head_dim={head_dim} must be in 1..=256"
        )));
    }
    if num_kv_heads == 0 || !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(MetalError::Shape(format!(
            "SDPA devlen num_q_heads={num_q_heads} not divisible by num_kv_heads={num_kv_heads}"
        )));
    }
    let q_bytes = l_q
        .saturating_mul(num_q_heads)
        .saturating_mul(head_dim)
        .saturating_mul(2);
    check_slice_bytes(query, q_bytes, "query")?;
    check_slice_bytes(output, q_bytes, "output")?;
    check_slice_bytes(kv_len_dev, 4, "kv_len_dev")?;
    check_slice_bytes(pos_dev, 4, "pos_dev")?;
    if let Some(g) = gate {
        check_slice_bytes(g, q_bytes, "gate")?;
    }

    let query_len_u32 = checked_u32(l_q, "l_q")?;
    let hq_u32 = checked_u32(num_q_heads, "num_q_heads")?;
    let hkv_u32 = checked_u32(num_kv_heads, "num_kv_heads")?;
    let d_u32 = checked_u32(head_dim, "head_dim")?;
    let causal_u32: u32 = u32::from(is_causal);
    let has_gate: u32 = u32::from(gate.is_some());
    let gate_slice = gate.unwrap_or(query);

    let pso = ctx.pipeline("sdpa_gqa_gated_devlen_bf16")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, query);
    batch.set_slice(1, key);
    batch.set_slice(2, value);
    batch.set_slice(3, gate_slice);
    batch.set_slice(4, output);
    batch.set_bytes(5, &query_len_u32);
    batch.set_slice(6, kv_len_dev);
    batch.set_bytes(7, &hq_u32);
    batch.set_bytes(8, &hkv_u32);
    batch.set_bytes(9, &d_u32);
    batch.set_bytes(10, &scale);
    batch.set_bytes(11, &causal_u32);
    batch.set_slice(12, pos_dev);
    batch.set_bytes(13, &has_gate);
    batch.dispatch_threadgroups((num_q_heads, l_q, 1), (128, 1, 1));
    Ok(())
}

/// Splits interleaved `[seq_len, num_q_heads, 2 * head_dim]` into `q_out` and `gate_out`.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized.
#[allow(clippy::too_many_arguments)]
pub fn encode_split_q_gate_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    q_gate: BufferSlice<'_>,
    q_out: BufferSlice<'_>,
    gate_out: BufferSlice<'_>,
    seq_len: usize,
    num_q_heads: usize,
    head_dim: usize,
) -> MetalResult<()> {
    if seq_len == 0 {
        return Ok(());
    }
    let half_bytes = seq_len
        .saturating_mul(num_q_heads)
        .saturating_mul(head_dim)
        .saturating_mul(2);
    check_slice_bytes(q_gate, half_bytes.saturating_mul(2), "q_gate")?;
    check_slice_bytes(q_out, half_bytes, "q_out")?;
    check_slice_bytes(gate_out, half_bytes, "gate_out")?;

    let pso = ctx.pipeline("split_q_gate_bf16")?;
    let s_u32 = checked_u32(seq_len, "seq_len")?;
    let h_u32 = checked_u32(num_q_heads, "num_q_heads")?;
    let d_u32 = checked_u32(head_dim, "head_dim")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, q_gate);
    batch.set_slice(1, q_out);
    batch.set_slice(2, gate_out);
    batch.set_bytes(3, &s_u32);
    batch.set_bytes(4, &h_u32);
    batch.set_bytes(5, &d_u32);
    batch.dispatch_threads((head_dim, num_q_heads, seq_len), (head_dim.min(64), 1, 1));
    Ok(())
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::indexing_slicing,
    clippy::similar_names,
    clippy::too_many_lines
)]
mod tests {
    use half::bf16;

    use super::*;

    #[test]
    fn test_should_match_cpu_f64_for_gdn_recurrent_scan_and_state_persistence() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            let seq_len = 12usize;
            let num_k_heads = 2usize;
            let num_v_heads = 4usize;
            let head_k_dim = 32usize;
            let head_v_dim = 32usize;
            let conv_dim = num_k_heads * head_k_dim * 2 + num_v_heads * head_v_dim;

            let mixed: Vec<bf16> = (0..seq_len * conv_dim)
                .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.1))
                .collect();
            let b_raw: Vec<bf16> = (0..seq_len * num_v_heads)
                .map(|i| bf16::from_f32(((i % 7) as f32 - 3.0) * 0.25))
                .collect();
            let a_raw: Vec<bf16> = (0..seq_len * num_v_heads)
                .map(|i| bf16::from_f32(((i % 5) as f32 - 2.0) * 0.2))
                .collect();
            let a_log: Vec<f32> = (0..num_v_heads).map(|h| -1.5 + 0.2 * h as f32).collect();
            let dt_bias: Vec<f32> = (0..num_v_heads).map(|h| 0.3 + 0.1 * h as f32).collect();

            // CPU f64 reference
            let mut state_ref = vec![0.0f64; num_v_heads * head_k_dim * head_v_dim];
            let mut out_ref = vec![0.0f64; seq_len * num_v_heads * head_v_dim];
            let q_total = num_k_heads * head_k_dim;
            let q_scale = 1.0 / (head_k_dim as f64).sqrt();

            for t in 0..seq_len {
                for hv in 0..num_v_heads {
                    let hk = hv / (num_v_heads / num_k_heads);
                    let row_base = t * conv_dim;
                    let q_slice =
                        &mixed[row_base + hk * head_k_dim..row_base + (hk + 1) * head_k_dim];
                    let k_slice = &mixed[row_base + q_total + hk * head_k_dim
                        ..row_base + q_total + (hk + 1) * head_k_dim];
                    let v_slice = &mixed[row_base + 2 * q_total + hv * head_v_dim
                        ..row_base + 2 * q_total + (hv + 1) * head_v_dim];

                    let q_sq: f64 = q_slice.iter().map(|v| f64::from(v.to_f32()).powi(2)).sum();
                    let k_sq: f64 = k_slice.iter().map(|v| f64::from(v.to_f32()).powi(2)).sum();
                    let q_hat: Vec<f64> = q_slice
                        .iter()
                        .map(|v| f64::from(v.to_f32()) / (q_sq + 1e-6).sqrt() * q_scale)
                        .collect();
                    let k_hat: Vec<f64> = k_slice
                        .iter()
                        .map(|v| f64::from(v.to_f32()) / (k_sq + 1e-6).sqrt())
                        .collect();

                    let b = f64::from(b_raw[t * num_v_heads + hv].to_f32());
                    let a = f64::from(a_raw[t * num_v_heads + hv].to_f32());
                    let beta = 1.0 / (1.0 + (-b).exp());
                    let sp_in = a + f64::from(dt_bias[hv]);
                    let sp = if sp_in > 20.0 {
                        sp_in
                    } else {
                        (1.0 + sp_in.exp()).ln()
                    };
                    let gamma = (-f64::from(a_log[hv]).exp() * sp).exp();

                    let s_off = hv * head_k_dim * head_v_dim;
                    for dv in 0..head_v_dim {
                        let mut kv_dot = 0.0f64;
                        for dk in 0..head_k_dim {
                            kv_dot += state_ref[s_off + dk * head_v_dim + dv] * k_hat[dk];
                        }
                        let delta = beta * (f64::from(v_slice[dv].to_f32()) - gamma * kv_dot);
                        let mut y = 0.0f64;
                        for dk in 0..head_k_dim {
                            let idx = s_off + dk * head_v_dim + dv;
                            state_ref[idx] = gamma * state_ref[idx] + k_hat[dk] * delta;
                            y += state_ref[idx] * q_hat[dk];
                        }
                        out_ref[(t * num_v_heads + hv) * head_v_dim + dv] = y;
                    }
                }
            }

            if let (
                Ok(mixed_buf),
                Ok(b_buf),
                Ok(a_buf),
                Ok(alog_buf),
                Ok(dt_buf),
                Ok(state_buf),
                Ok(out_buf),
            ) = (
                ctx.buffer_from_slice(&mixed),
                ctx.buffer_from_slice(&b_raw),
                ctx.buffer_from_slice(&a_raw),
                ctx.buffer_from_slice(&a_log),
                ctx.buffer_from_slice(&dt_bias),
                ctx.buffer_from_slice(&vec![0.0f32; num_v_heads * head_k_dim * head_v_dim]),
                ctx.alloc_buffer(seq_len * num_v_heads * head_v_dim * 4),
            ) {
                let batch = ctx.begin_batch();
                assert!(batch.is_ok());
                if let Ok(batch) = batch {
                    assert!(
                        encode_gdn_recurrent_scan_f32(
                            &ctx,
                            &batch,
                            mixed_buf.as_slice(),
                            b_buf.as_slice(),
                            a_buf.as_slice(),
                            alog_buf.as_slice(),
                            dt_buf.as_slice(),
                            state_buf.as_slice(),
                            out_buf.as_slice(),
                            GdnScanParams {
                                seq_len,
                                commit_len: seq_len,
                                num_k_heads,
                                num_v_heads,
                                head_k_dim,
                                head_v_dim,
                            },
                        )
                        .is_ok()
                    );
                    assert!(batch.commit_and_wait().is_ok());
                }
                if let (Ok(got_out), Ok(got_state)) = (
                    out_buf.read_vec::<f32>(0, out_ref.len()),
                    state_buf.read_vec::<f32>(0, state_ref.len()),
                ) {
                    let max_out_err = got_out
                        .iter()
                        .zip(out_ref.iter())
                        .map(|(&g, &r)| (f64::from(g) - r).abs())
                        .fold(0.0f64, f64::max);
                    let max_state_err = got_state
                        .iter()
                        .zip(state_ref.iter())
                        .map(|(&g, &r)| (f64::from(g) - r).abs())
                        .fold(0.0f64, f64::max);
                    assert!(max_out_err < 1e-4, "GDN out err={max_out_err}");
                    assert!(max_state_err < 1e-4, "GDN state err={max_state_err}");
                }
            }
        }
    }

    #[test]
    fn test_should_match_cpu_f64_for_causal_conv1d_silu_and_sdpa_gated() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            // 1) Causal depthwise conv1d + SiLU (prefill + streaming single-token step equivalence)
            let t_len = 5usize;
            let ch = 16usize;
            let k_sz = 4usize;
            let x_vals: Vec<bf16> = (0..t_len * ch)
                .map(|i| bf16::from_f32(((i % 11) as f32 - 5.0) * 0.15))
                .collect();
            let w_vals: Vec<bf16> = (0..ch * k_sz)
                .map(|i| bf16::from_f32(((i % 7) as f32 - 3.0) * 0.1))
                .collect();

            if let (Ok(x_buf), Ok(w_buf), Ok(st_all), Ok(out_all), Ok(st_step), Ok(out_step)) = (
                ctx.buffer_from_slice(&x_vals),
                ctx.buffer_from_slice(&w_vals),
                ctx.buffer_from_slice(&vec![bf16::ZERO; (k_sz - 1) * ch]),
                ctx.alloc_buffer(t_len * ch * 2),
                ctx.buffer_from_slice(&vec![bf16::ZERO; (k_sz - 1) * ch]),
                ctx.alloc_buffer(t_len * ch * 2),
            ) {
                // Full prefill
                if let Ok(batch) = ctx.begin_batch() {
                    assert!(
                        encode_causal_conv1d_silu_bf16(
                            &ctx,
                            &batch,
                            x_buf.as_slice(),
                            w_buf.as_slice(),
                            st_all.as_slice(),
                            out_all.as_slice(),
                            CausalConv1dParams {
                                seq_len: t_len,
                                channels: ch,
                                kernel_size: k_sz,
                                has_state: false,
                                update_state: true,
                                reverse: false,
                            },
                        )
                        .is_ok()
                    );
                    assert!(batch.commit_and_wait().is_ok());
                }

                // Token-by-token decode using persisted conv_state
                for step in 0..t_len {
                    if let (Ok(batch), Ok(x_s), Ok(o_s)) = (
                        ctx.begin_batch(),
                        x_buf.subslice(step * ch * 2, ch * 2),
                        out_step.subslice(step * ch * 2, ch * 2),
                    ) {
                        assert!(
                            encode_causal_conv1d_silu_bf16(
                                &ctx,
                                &batch,
                                x_s,
                                w_buf.as_slice(),
                                st_step.as_slice(),
                                o_s,
                                CausalConv1dParams {
                                    seq_len: 1,
                                    channels: ch,
                                    kernel_size: k_sz,
                                    has_state: step > 0,
                                    update_state: true,
                                    reverse: false,
                                },
                            )
                            .is_ok()
                        );
                        assert!(batch.commit_and_wait().is_ok());
                    }
                }

                if let (Ok(a), Ok(b)) = (
                    out_all.read_vec::<bf16>(0, t_len * ch),
                    out_step.read_vec::<bf16>(0, t_len * ch),
                ) {
                    assert_eq!(a, b, "streaming conv1d must match prefill bit-for-bit");
                }
            }

            // 2) Causal GQA SDPA + sigmoid output gate
            let l_q = 4usize;
            let l_k = 4usize;
            let h_q = 4usize;
            let h_kv = 2usize;
            let hd = 64usize;
            let scale = 1.0f32 / (hd as f32).sqrt();
            let q_vals: Vec<bf16> = (0..l_q * h_q * hd)
                .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.1))
                .collect();
            let k_vals: Vec<bf16> = (0..l_k * h_kv * hd)
                .map(|i| bf16::from_f32(((i % 9) as f32 - 4.0) * 0.1))
                .collect();
            let v_vals: Vec<bf16> = (0..l_k * h_kv * hd)
                .map(|i| bf16::from_f32(((i % 15) as f32 - 7.0) * 0.1))
                .collect();
            let g_vals: Vec<bf16> = (0..l_q * h_q * hd)
                .map(|i| bf16::from_f32(((i % 5) as f32 - 2.0) * 0.4))
                .collect();

            let mut expected = vec![0.0f64; l_q * h_q * hd];
            for qp in 0..l_q {
                for h in 0..h_q {
                    let kvh = h / (h_q / h_kv);
                    let mut scores = Vec::with_capacity(qp + 1);
                    for kp in 0..=qp {
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += f64::from(q_vals[(qp * h_q + h) * hd + d].to_f32())
                                * f64::from(k_vals[(kp * h_kv + kvh) * hd + d].to_f32());
                        }
                        scores.push(dot * f64::from(scale));
                    }
                    let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
                    let sum_e: f64 = exps.iter().sum();
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for (kp, &e) in exps.iter().enumerate() {
                            acc += (e / sum_e)
                                * f64::from(v_vals[(kp * h_kv + kvh) * hd + d].to_f32());
                        }
                        let g = f64::from(g_vals[(qp * h_q + h) * hd + d].to_f32());
                        let sig = 1.0 / (1.0 + (-g).exp());
                        expected[(qp * h_q + h) * hd + d] = acc * sig;
                    }
                }
            }

            if let (Ok(qb), Ok(kb), Ok(vb), Ok(gb), Ok(ob)) = (
                ctx.buffer_from_slice(&q_vals),
                ctx.buffer_from_slice(&k_vals),
                ctx.buffer_from_slice(&v_vals),
                ctx.buffer_from_slice(&g_vals),
                ctx.alloc_buffer(l_q * h_q * hd * 2),
            ) {
                if let Ok(batch) = ctx.begin_batch() {
                    assert!(
                        encode_sdpa_gqa_gated_bf16(
                            &ctx,
                            &batch,
                            qb.as_slice(),
                            kb.as_slice(),
                            vb.as_slice(),
                            Some(gb.as_slice()),
                            ob.as_slice(),
                            SdpaParams {
                                l_q,
                                l_k,
                                num_q_heads: h_q,
                                num_kv_heads: h_kv,
                                head_dim: hd,
                                scale,
                                is_causal: true,
                                q_offset: 0,
                            },
                        )
                        .is_ok()
                    );
                    assert!(batch.commit_and_wait().is_ok());
                }
                if let Ok(got) = ob.read_vec::<bf16>(0, expected.len()) {
                    let max_err = got
                        .iter()
                        .zip(expected.iter())
                        .map(|(x, &y)| (f64::from(x.to_f32()) - y).abs())
                        .fold(0.0f64, f64::max);
                    assert!(max_err < 1e-2, "SDPA gated err={max_err}");
                }
            }
        }
    }

    #[test]
    fn test_should_match_recurrent_scan_for_gdn_chunkwise_wy() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            let seq_len = 75usize;
            let num_k_heads = 2usize;
            let num_v_heads = 4usize;
            let head_k_dim = 128usize;
            let head_v_dim = 128usize;
            let conv_dim = num_k_heads * head_k_dim * 2 + num_v_heads * head_v_dim;

            let mixed: Vec<bf16> = (0..seq_len * conv_dim)
                .map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.09))
                .collect();
            let b_raw: Vec<bf16> = (0..seq_len * num_v_heads)
                .map(|i| bf16::from_f32(((i % 9) as f32 - 4.0) * 0.35))
                .collect();
            let a_raw: Vec<bf16> = (0..seq_len * num_v_heads)
                .map(|i| bf16::from_f32(((i % 7) as f32 - 3.0) * 0.5))
                .collect();
            // Include one strongly decaying head (a_log = 2.0) to stress exp(G) stability
            let a_log: Vec<f32> = vec![-1.5, -0.5, 0.2, 2.0];
            let dt_bias: Vec<f32> = vec![0.3, 0.5, 0.7, 1.2];
            let init_state: Vec<f32> = (0..num_v_heads * head_k_dim * head_v_dim)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.02)
                .collect();

            let scratch_bytes = gdn_wy_scratch_bytes(seq_len, num_v_heads, head_k_dim, head_v_dim);
            if let (
                Ok(mixed_buf),
                Ok(b_buf),
                Ok(a_buf),
                Ok(alog_buf),
                Ok(dt_buf),
                Ok(mut st_rec),
                Ok(mut st_wy),
                Ok(out_rec),
                Ok(out_wy),
                Ok(scratch_buf),
            ) = (
                ctx.buffer_from_slice(&mixed),
                ctx.buffer_from_slice(&b_raw),
                ctx.buffer_from_slice(&a_raw),
                ctx.buffer_from_slice(&a_log),
                ctx.buffer_from_slice(&dt_bias),
                ctx.buffer_from_slice(&init_state),
                ctx.buffer_from_slice(&init_state),
                ctx.alloc_buffer(seq_len * num_v_heads * head_v_dim * 4),
                ctx.alloc_buffer(seq_len * num_v_heads * head_v_dim * 4),
                ctx.alloc_buffer(scratch_bytes),
            ) {
                for commit_len in [0usize, seq_len] {
                    assert!(st_rec.write_slice(0, &init_state).is_ok());
                    assert!(st_wy.write_slice(0, &init_state).is_ok());
                    let params = GdnScanParams {
                        seq_len,
                        commit_len,
                        num_k_heads,
                        num_v_heads,
                        head_k_dim,
                        head_v_dim,
                    };
                    if let Ok(batch) = ctx.begin_batch() {
                        assert!(
                            encode_gdn_recurrent_scan_f32(
                                &ctx,
                                &batch,
                                mixed_buf.as_slice(),
                                b_buf.as_slice(),
                                a_buf.as_slice(),
                                alog_buf.as_slice(),
                                dt_buf.as_slice(),
                                st_rec.as_slice(),
                                out_rec.as_slice(),
                                params,
                            )
                            .is_ok()
                        );
                        assert!(
                            encode_gdn_chunkwise_wy_f32(
                                &ctx,
                                &batch,
                                mixed_buf.as_slice(),
                                b_buf.as_slice(),
                                a_buf.as_slice(),
                                alog_buf.as_slice(),
                                dt_buf.as_slice(),
                                st_wy.as_slice(),
                                out_wy.as_slice(),
                                Some(scratch_buf.as_slice()),
                                params,
                            )
                            .is_ok()
                        );
                        assert!(batch.commit_and_wait().is_ok());
                    }
                    if let (Ok(o_r), Ok(o_w), Ok(s_r), Ok(s_w)) = (
                        out_rec.read_vec::<f32>(0, seq_len * num_v_heads * head_v_dim),
                        out_wy.read_vec::<f32>(0, seq_len * num_v_heads * head_v_dim),
                        st_rec.read_vec::<f32>(0, init_state.len()),
                        st_wy.read_vec::<f32>(0, init_state.len()),
                    ) {
                        assert!(
                            o_w.iter().all(|v| v.is_finite()),
                            "WY output must be finite"
                        );
                        assert!(s_w.iter().all(|v| v.is_finite()), "WY state must be finite");
                        let max_out_err = o_r
                            .iter()
                            .zip(o_w.iter())
                            .map(|(&a, &b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        let max_st_err = s_r
                            .iter()
                            .zip(s_w.iter())
                            .map(|(&a, &b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_out_err < 1e-4,
                            "WY commit={commit_len} max_out_err={max_out_err}"
                        );
                        assert!(
                            max_st_err < 1e-4,
                            "WY commit={commit_len} max_st_err={max_st_err}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_should_match_cpu_f64_for_sdpa_decode_splitkv_and_nax_d256() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            // Test both decode (l_q=1, l_k=67, D=256) and NAX/FA2 prefill (l_q=45, l_k=45, D=256)
            for (l_q, l_k, is_causal, q_offset) in [
                (1usize, 67usize, true, 66usize),
                (45usize, 45usize, true, 0usize),
                (45usize, 45usize, false, 0usize),
            ] {
                let h_q = 4usize;
                let h_kv = 2usize;
                let hd = 256usize;
                let scale = 1.0f32 / (hd as f32).sqrt();
                let q_vals: Vec<bf16> = (0..l_q * h_q * hd)
                    .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.08))
                    .collect();
                let k_vals: Vec<bf16> = (0..l_k * h_kv * hd)
                    .map(|i| bf16::from_f32(((i % 11) as f32 - 5.0) * 0.08))
                    .collect();
                let v_vals: Vec<bf16> = (0..l_k * h_kv * hd)
                    .map(|i| bf16::from_f32(((i % 15) as f32 - 7.0) * 0.08))
                    .collect();
                let g_vals: Vec<bf16> = (0..l_q * h_q * hd)
                    .map(|i| bf16::from_f32(((i % 7) as f32 - 3.0) * 0.35))
                    .collect();

                let mut expected = vec![0.0f64; l_q * h_q * hd];
                for qp in 0..l_q {
                    let k_lim = if is_causal {
                        l_k.min(q_offset + qp + 1)
                    } else {
                        l_k
                    };
                    for h in 0..h_q {
                        let kvh = h / (h_q / h_kv);
                        let mut scores = Vec::with_capacity(k_lim);
                        for kp in 0..k_lim {
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                dot += f64::from(q_vals[(qp * h_q + h) * hd + d].to_f32())
                                    * f64::from(k_vals[(kp * h_kv + kvh) * hd + d].to_f32());
                            }
                            scores.push(dot * f64::from(scale));
                        }
                        let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let exps: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
                        let sum_e: f64 = exps.iter().sum();
                        for d in 0..hd {
                            let mut acc = 0.0f64;
                            for (kp, &e) in exps.iter().enumerate() {
                                acc += (e / sum_e)
                                    * f64::from(v_vals[(kp * h_kv + kvh) * hd + d].to_f32());
                            }
                            let g = f64::from(g_vals[(qp * h_q + h) * hd + d].to_f32());
                            let sig = 1.0 / (1.0 + (-g).exp());
                            expected[(qp * h_q + h) * hd + d] = acc * sig;
                        }
                    }
                }

                if let (Ok(qb), Ok(kb), Ok(vb), Ok(gb), Ok(ob)) = (
                    ctx.buffer_from_slice(&q_vals),
                    ctx.buffer_from_slice(&k_vals),
                    ctx.buffer_from_slice(&v_vals),
                    ctx.buffer_from_slice(&g_vals),
                    ctx.alloc_buffer(l_q * h_q * hd * 2),
                ) {
                    if let Ok(batch) = ctx.begin_batch() {
                        assert!(
                            encode_sdpa_gqa_gated_bf16(
                                &ctx,
                                &batch,
                                qb.as_slice(),
                                kb.as_slice(),
                                vb.as_slice(),
                                Some(gb.as_slice()),
                                ob.as_slice(),
                                SdpaParams {
                                    l_q,
                                    l_k,
                                    num_q_heads: h_q,
                                    num_kv_heads: h_kv,
                                    head_dim: hd,
                                    scale,
                                    is_causal,
                                    q_offset,
                                },
                            )
                            .is_ok()
                        );
                        assert!(batch.commit_and_wait().is_ok());
                    }
                    if let Ok(got) = ob.read_vec::<bf16>(0, expected.len()) {
                        let max_err = got
                            .iter()
                            .zip(expected.iter())
                            .map(|(x, &y)| (f64::from(x.to_f32()) - y).abs())
                            .fold(0.0f64, f64::max);
                        assert!(
                            max_err < 1.5e-2,
                            "SDPA l_q={l_q} l_k={l_k} causal={is_causal} err={max_err}"
                        );
                    }
                }
            }
        }
    }
}
