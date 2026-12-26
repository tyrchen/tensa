#include <metal_stdlib>
using namespace metal;

// ============================================================================
// 2B Flow-Matching DiT Kernels (`clade:DES-438`, `clade:RES-186` §4):
// - Reverse row permutation (for odd-indexed DiT GDN layers)
// - Audio Refiner scaled residual add on audio slice `[audio_start..)`
// - 4-way audio input concatenation `[target, src, mask, time]` -> `[L, 4*H]`
// ============================================================================

/// Copies rows `0..seq_len` of `src[seq_len, dim]` (BF16) into `dst[seq_len, dim]` in reversed
/// time order (`dst[t] = src[seq_len - 1 - t]`). `src` and `dst` must not alias.
/// Grid: `(dim, seq_len, 1)`.
kernel void dit_reverse_rows_bf16(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= dim || t >= seq_len) return;
    uint rev_t = seq_len - 1u - t;
    dst[(ulong)t * (ulong)dim + (ulong)d] = src[(ulong)rev_t * (ulong)dim + (ulong)d];
}

/// Copies rows `0..seq_len` of `src[seq_len, dim]` (FP32) into `dst[seq_len, dim]` in reversed
/// time order (`dst[t] = src[seq_len - 1 - t]`). Used to un-reverse odd GDN layer FP32 outputs.
/// Grid: `(dim, seq_len, 1)`.
kernel void dit_reverse_rows_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= dim || t >= seq_len) return;
    uint rev_t = seq_len - 1u - t;
    dst[(ulong)t * (ulong)dim + (ulong)d] = src[(ulong)rev_t * (ulong)dim + (ulong)d];
}

/// Adds Audio Refiner delta into the audio slice of a layer's mixer output in-place:
/// `mixed[audio_start + t, d] = bfloat(float(mixed[audio_start + t, d]) + refiner_scale * float(delta[t, d]))`
/// Leaves prefix rows `[0..audio_start)` untouched (`clade:RES-186` §4.1).
/// Grid: `(dim, audio_frames, 1)`.
kernel void dit_refiner_add_bf16(
    device bfloat* mixed [[buffer(0)]],
    device const bfloat* delta [[buffer(1)]],
    constant uint& audio_start [[buffer(2)]],
    constant uint& audio_frames [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant float& refiner_scale [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= dim || t >= audio_frames) return;
    ulong dst_idx = (ulong)(audio_start + t) * (ulong)dim + (ulong)d;
    ulong src_idx = (ulong)t * (ulong)dim + (ulong)d;
    mixed[dst_idx] = bfloat(fma(refiner_scale, float(delta[src_idx]), float(mixed[dst_idx])));
}

/// Extracts the leading query slice `[seq_len, q_dim]` from GDN post-conv `mixed[seq_len, conv_dim]`
/// (for DiT Layers 18..23 Audio Refiner, which taps GDN query BEFORE L2 normalization!).
/// When `reverse != 0` (odd GDN layers), un-reverses time back into forward song order.
/// Grid: `(q_dim, audio_frames, 1)`.
kernel void dit_extract_gdn_audio_q_bf16(
    device const bfloat* mixed [[buffer(0)]],
    device bfloat* audio_q [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    constant uint& conv_dim [[buffer(3)]],
    constant uint& q_dim [[buffer(4)]],
    constant uint& audio_start [[buffer(5)]],
    constant uint& audio_frames [[buffer(6)]],
    constant uint& reverse [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= q_dim || t >= audio_frames) return;
    uint forward_row = audio_start + t;
    uint scan_row = (reverse != 0u) ? (seq_len - 1u - forward_row) : forward_row;
    audio_q[(ulong)t * (ulong)q_dim + (ulong)d] = mixed[(ulong)scan_row * (ulong)conv_dim + (ulong)d];
}

/// Concatenates four `[frames, hidden]` BF16 tensors along the last dimension into `[frames, 4*hidden]`.
/// Grid: `(hidden, frames, 1)`.
kernel void dit_concat4_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device const bfloat* c [[buffer(2)]],
    device const bfloat* d_in [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint& frames [[buffer(5)]],
    constant uint& hidden [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint t = gid.y;
    if (col >= hidden || t >= frames) return;
    ulong src_idx = (ulong)t * (ulong)hidden + (ulong)col;
    ulong dst_base = (ulong)t * (ulong)(4u * hidden);
    out[dst_base + col] = a[src_idx];
    out[dst_base + hidden + col] = b[src_idx];
    out[dst_base + 2u * hidden + col] = c[src_idx];
    out[dst_base + 3u * hidden + col] = d_in[src_idx];
}
