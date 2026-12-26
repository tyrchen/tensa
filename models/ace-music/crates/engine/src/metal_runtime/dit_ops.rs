//! Safe Metal dispatch wrappers for 2B Flow-Matching `DiT` kernels (`clade:DES-438`).

use crate::metal_runtime::{
    MetalError, MetalResult,
    context::{BufferSlice, CommandBatch, MetalContext},
};

fn checked_u32(val: usize, name: &str) -> MetalResult<u32> {
    u32::try_from(val).map_err(|_| MetalError::Shape(format!("{name}={val} exceeds u32::MAX")))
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

/// Reverses time axis rows of `src[seq_len, dim]` (BF16) into `dst[seq_len, dim]`.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
pub fn encode_dit_reverse_rows_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    src: BufferSlice<'_>,
    dst: BufferSlice<'_>,
    seq_len: usize,
    dim: usize,
) -> MetalResult<()> {
    if seq_len == 0 || dim == 0 {
        return Ok(());
    }
    let bytes = seq_len.saturating_mul(dim).saturating_mul(2);
    check_aligned(src, bytes, 2, "src")?;
    check_aligned(dst, bytes, 2, "dst")?;

    let pso = ctx.pipeline("dit_reverse_rows_bf16")?;
    let s_u32 = checked_u32(seq_len, "seq_len")?;
    let d_u32 = checked_u32(dim, "dim")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, src);
    batch.set_slice(1, dst);
    batch.set_bytes(2, &s_u32);
    batch.set_bytes(3, &d_u32);
    batch.dispatch_threads((dim, seq_len, 1), (dim.min(256), 1, 1));
    Ok(())
}

/// Reverses time axis rows of `src[seq_len, dim]` (FP32) into `dst[seq_len, dim]`.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
pub fn encode_dit_reverse_rows_f32(
    ctx: &MetalContext,
    batch: &CommandBatch,
    src: BufferSlice<'_>,
    dst: BufferSlice<'_>,
    seq_len: usize,
    dim: usize,
) -> MetalResult<()> {
    if seq_len == 0 || dim == 0 {
        return Ok(());
    }
    let bytes = seq_len.saturating_mul(dim).saturating_mul(4);
    check_aligned(src, bytes, 4, "src")?;
    check_aligned(dst, bytes, 4, "dst")?;

    let pso = ctx.pipeline("dit_reverse_rows_f32")?;
    let s_u32 = checked_u32(seq_len, "seq_len")?;
    let d_u32 = checked_u32(dim, "dim")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, src);
    batch.set_slice(1, dst);
    batch.set_bytes(2, &s_u32);
    batch.set_bytes(3, &d_u32);
    batch.dispatch_threads((dim, seq_len, 1), (dim.min(256), 1, 1));
    Ok(())
}

/// Adds scaled Audio Refiner delta to `mixed[audio_start..audio_start + audio_frames]` in-place.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or `refiner_scale` is non-finite.
#[allow(clippy::too_many_arguments)]
pub fn encode_dit_refiner_add_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    mixed: BufferSlice<'_>,
    delta: BufferSlice<'_>,
    audio_start: usize,
    audio_frames: usize,
    dim: usize,
    refiner_scale: f32,
) -> MetalResult<()> {
    if audio_frames == 0 || dim == 0 {
        return Ok(());
    }
    if !refiner_scale.is_finite() {
        return Err(MetalError::Shape(format!(
            "refiner_scale must be finite, got {refiner_scale}"
        )));
    }
    let total_rows = audio_start.saturating_add(audio_frames);
    check_aligned(
        mixed,
        total_rows.saturating_mul(dim).saturating_mul(2),
        2,
        "mixed",
    )?;
    check_aligned(
        delta,
        audio_frames.saturating_mul(dim).saturating_mul(2),
        2,
        "delta",
    )?;

    let pso = ctx.pipeline("dit_refiner_add_bf16")?;
    let start_u32 = checked_u32(audio_start, "audio_start")?;
    let frames_u32 = checked_u32(audio_frames, "audio_frames")?;
    let d_u32 = checked_u32(dim, "dim")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, mixed);
    batch.set_slice(1, delta);
    batch.set_bytes(2, &start_u32);
    batch.set_bytes(3, &frames_u32);
    batch.set_bytes(4, &d_u32);
    batch.set_bytes(5, &refiner_scale);
    batch.dispatch_threads((dim, audio_frames, 1), (dim.min(256), 1, 1));
    Ok(())
}

/// Extracts pre-L2-norm GDN audio queries `[audio_frames, q_dim]` from `mixed[seq_len, conv_dim]`
/// (un-reversing when `reverse == true`) for `DiT` Layers 18–23 Audio Refiner (`clade:RES-186`).
///
/// # Errors
/// Returns [`MetalError`] on out-of-bounds audio slice or undersized buffers.
#[allow(clippy::too_many_arguments)]
pub fn encode_dit_extract_gdn_audio_q_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    mixed: BufferSlice<'_>,
    audio_q: BufferSlice<'_>,
    seq_len: usize,
    conv_dim: usize,
    q_dim: usize,
    audio_start: usize,
    audio_frames: usize,
    reverse: bool,
) -> MetalResult<()> {
    if audio_frames == 0 || q_dim == 0 {
        return Ok(());
    }
    if audio_start.saturating_add(audio_frames) > seq_len || q_dim > conv_dim {
        return Err(MetalError::Shape(format!(
            "invalid GDN audio query extract: start={audio_start} frames={audio_frames} \
             seq={seq_len} q_dim={q_dim} conv_dim={conv_dim}"
        )));
    }
    check_aligned(
        mixed,
        seq_len.saturating_mul(conv_dim).saturating_mul(2),
        2,
        "mixed",
    )?;
    check_aligned(
        audio_q,
        audio_frames.saturating_mul(q_dim).saturating_mul(2),
        2,
        "audio_q",
    )?;

    let pso = ctx.pipeline("dit_extract_gdn_audio_q_bf16")?;
    let seq_u32 = checked_u32(seq_len, "seq_len")?;
    let c_u32 = checked_u32(conv_dim, "conv_dim")?;
    let q_u32 = checked_u32(q_dim, "q_dim")?;
    let start_u32 = checked_u32(audio_start, "audio_start")?;
    let frames_u32 = checked_u32(audio_frames, "audio_frames")?;
    let rev_u32: u32 = u32::from(reverse);

    batch.set_pipeline(&pso);
    batch.set_slice(0, mixed);
    batch.set_slice(1, audio_q);
    batch.set_bytes(2, &seq_u32);
    batch.set_bytes(3, &c_u32);
    batch.set_bytes(4, &q_u32);
    batch.set_bytes(5, &start_u32);
    batch.set_bytes(6, &frames_u32);
    batch.set_bytes(7, &rev_u32);
    batch.dispatch_threads((q_dim, audio_frames, 1), (q_dim.min(256), 1, 1));
    Ok(())
}

/// Concatenates four `[frames, hidden]` BF16 tensors into `[frames, 4 * hidden]`.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized or unaligned.
#[allow(clippy::too_many_arguments)]
pub fn encode_dit_concat4_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    a: BufferSlice<'_>,
    b: BufferSlice<'_>,
    c: BufferSlice<'_>,
    d: BufferSlice<'_>,
    out: BufferSlice<'_>,
    frames: usize,
    hidden: usize,
) -> MetalResult<()> {
    if frames == 0 || hidden == 0 {
        return Ok(());
    }
    let part_bytes = frames.saturating_mul(hidden).saturating_mul(2);
    check_aligned(a, part_bytes, 2, "a")?;
    check_aligned(b, part_bytes, 2, "b")?;
    check_aligned(c, part_bytes, 2, "c")?;
    check_aligned(d, part_bytes, 2, "d")?;
    check_aligned(out, part_bytes.saturating_mul(4), 2, "out")?;

    let pso = ctx.pipeline("dit_concat4_bf16")?;
    let f_u32 = checked_u32(frames, "frames")?;
    let h_u32 = checked_u32(hidden, "hidden")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, a);
    batch.set_slice(1, b);
    batch.set_slice(2, c);
    batch.set_slice(3, d);
    batch.set_slice(4, out);
    batch.set_bytes(5, &f_u32);
    batch.set_bytes(6, &h_u32);
    batch.dispatch_threads((hidden, frames, 1), (hidden.min(256), 1, 1));
    Ok(())
}
