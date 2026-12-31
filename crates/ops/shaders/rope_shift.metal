// Shared backend-generic RoPE Delta KV Reindex Metal kernels (half-split & interleaved)
// for infinite-horizon sliding-window / anchor+recent KV caches (`clade:RFC-175`, `clade:DES-598`).

#include "tensa_bf16_compat.h"

struct RopeShiftParams {
    uint count;        // number of cached token rows to copy + rotate
    uint n_kv_heads;
    uint head_dim;
    uint src_start;
    uint dst_start;
    int delta_pos;     // integer position delta applied to K rotation (may be negative)
    uint interleaved;  // 0: half-split (x[i], x[half+i]), 1: interleaved (x[2i], x[2i+1])
    float rope_theta;
};

// Rotates cached K rows from KSrc[src_start..src_start+count] by `delta_pos` in FP32 and writes
// into KDst[dst_start..dst_start+count], while copying matching V rows into VDst.
// Caller supplies non-overlapping KSrc/KDst (e.g. via scratch buffer) for race-free parallelism.
// Grid: (ceil(n_kv_heads * (head_dim / 2) / 64), count, 1), TG: (64, 1, 1)
kernel void rope_shift_kv_bf16(
    const device bf16_t* KSrc [[buffer(0)]],  // [src_cap, n_kv_heads, head_dim]
    const device bf16_t* VSrc [[buffer(1)]],  // [src_cap, n_kv_heads, head_dim]
    device bf16_t* KDst [[buffer(2)]],        // [dst_cap, n_kv_heads, head_dim]
    device bf16_t* VDst [[buffer(3)]],        // [dst_cap, n_kv_heads, head_dim]
    constant RopeShiftParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim >> 1u;
    uint total_pairs = p.n_kv_heads * half_d;
    uint pair_idx = gid.x;
    uint row = gid.y;
    if (pair_idx >= total_pairs || row >= p.count) return;

    uint h = pair_idx / half_d;
    uint i = pair_idx - h * half_d;

    ulong src_base = (ulong(p.src_start + row) * p.n_kv_heads + h) * p.head_dim;
    ulong dst_base = (ulong(p.dst_start + row) * p.n_kv_heads + h) * p.head_dim;

    float inv_freq = pow(p.rope_theta, -float(2u * i) / float(p.head_dim));
    float ang = float(p.delta_pos) * inv_freq;
    float c = cos(ang);
    float s = sin(ang);

    if (p.interleaved != 0u) {
        ulong p0 = 2u * i;
        ulong p1 = p0 + 1u;
        float k0 = bf16_to_f32(KSrc[src_base + p0]);
        float k1 = bf16_to_f32(KSrc[src_base + p1]);
        KDst[dst_base + p0] = f32_to_bf16(k0 * c - k1 * s);
        KDst[dst_base + p1] = f32_to_bf16(k1 * c + k0 * s);
        VDst[dst_base + p0] = VSrc[src_base + p0];
        VDst[dst_base + p1] = VSrc[src_base + p1];
    } else {
        ulong p0 = i;
        ulong p1 = half_d + i;
        float k0 = bf16_to_f32(KSrc[src_base + p0]);
        float k1 = bf16_to_f32(KSrc[src_base + p1]);
        KDst[dst_base + p0] = f32_to_bf16(k0 * c - k1 * s);
        KDst[dst_base + p1] = f32_to_bf16(k1 * c + k0 * s);
        VDst[dst_base + p0] = VSrc[src_base + p0];
        VDst[dst_base + p1] = VSrc[src_base + p1];
    }
}
