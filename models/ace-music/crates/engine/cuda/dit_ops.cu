#include "common.cuh"

// ============================================================================
// ACE-Music 2B Flow-Matching DiT CUDA Kernels (mirrors shaders/dit_ops.metal)
// ============================================================================

// Reverses time axis rows of src[seq_len, dim] (BF16) into dst[seq_len, dim].
// Grid: (dim, seq_len, 1).
TENSA_KERNEL dit_reverse_rows_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* dst,
    uint seq_len,
    uint dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= dim || t >= seq_len) return;
    const uint rev_t = seq_len - 1u - t;
    dst[static_cast<ulong>(t) * static_cast<ulong>(dim) + static_cast<ulong>(d)] =
        src[static_cast<ulong>(rev_t) * static_cast<ulong>(dim) + static_cast<ulong>(d)];
}

// Reverses time axis rows of src[seq_len, dim] (FP32) into dst[seq_len, dim].
// Grid: (dim, seq_len, 1).
TENSA_KERNEL dit_reverse_rows_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    uint seq_len,
    uint dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= dim || t >= seq_len) return;
    const uint rev_t = seq_len - 1u - t;
    dst[static_cast<ulong>(t) * static_cast<ulong>(dim) + static_cast<ulong>(d)] =
        src[static_cast<ulong>(rev_t) * static_cast<ulong>(dim) + static_cast<ulong>(d)];
}

// Adds Audio Refiner delta into mixed[audio_start..audio_start + audio_frames] in-place.
// Grid: (dim, audio_frames, 1).
TENSA_KERNEL dit_refiner_add_bf16(
    TENSA_GRID_PARAM,
    bf16_t* mixed,
    const bf16_t* delta,
    uint audio_start,
    uint audio_frames,
    uint dim,
    float refiner_scale
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= dim || t >= audio_frames) return;
    const ulong dst_idx = static_cast<ulong>(audio_start + t) * static_cast<ulong>(dim) + static_cast<ulong>(d);
    const ulong src_idx = static_cast<ulong>(t) * static_cast<ulong>(dim) + static_cast<ulong>(d);
    mixed[dst_idx] = f32_to_bf16(fmaf(refiner_scale, bf16_to_f32(delta[src_idx]), bf16_to_f32(mixed[dst_idx])));
}

// Extracts leading query slice [audio_frames, q_dim] from GDN post-conv mixed[seq_len, conv_dim].
// Grid: (q_dim, audio_frames, 1).
TENSA_KERNEL dit_extract_gdn_audio_q_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* mixed,
    bf16_t* audio_q,
    uint seq_len,
    uint conv_dim,
    uint q_dim,
    uint audio_start,
    uint audio_frames,
    uint reverse
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= q_dim || t >= audio_frames) return;
    const uint forward_row = audio_start + t;
    const uint scan_row = (reverse != 0u) ? (seq_len - 1u - forward_row) : forward_row;
    audio_q[static_cast<ulong>(t) * static_cast<ulong>(q_dim) + static_cast<ulong>(d)] =
        mixed[static_cast<ulong>(scan_row) * static_cast<ulong>(conv_dim) + static_cast<ulong>(d)];
}

// Concatenates four [frames, hidden] BF16 tensors along the last dimension into [frames, 4*hidden].
// Grid: (hidden, frames, 1).
TENSA_KERNEL dit_concat4_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    const bf16_t* c,
    const bf16_t* d_in,
    bf16_t* out,
    uint frames,
    uint hidden
) {
    const uint3 gid = thread_position_in_grid();
    const uint col = gid.x;
    const uint t = gid.y;
    if (col >= hidden || t >= frames) return;
    const ulong src_idx = static_cast<ulong>(t) * static_cast<ulong>(hidden) + static_cast<ulong>(col);
    const ulong dst_base = static_cast<ulong>(t) * static_cast<ulong>(4u * hidden);
    out[dst_base + col] = a[src_idx];
    out[dst_base + hidden + col] = b[src_idx];
    out[dst_base + 2u * hidden + col] = c[src_idx];
    out[dst_base + 3u * hidden + col] = d_in[src_idx];
}
