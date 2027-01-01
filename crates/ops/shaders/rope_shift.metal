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

struct MRoPeParams {
    uint num_tokens;
    uint num_heads;
    uint head_dim;
    uint section_t;
    uint section_h;
    uint section_w;
    uint mode;   // 0: Contiguous3d, 1: Interleaved3d, 2: Vit2dLocalFreq, 3: Vit2dPixtral
    float theta;
};

// Universal 2D/3D Multimodal Rotary Position Embedding over `[T, H, D]` BF16 tensors with
// `[T, 3]` i32 `(t, h, w)` coordinates and global NeoX half-split `(pair, pair + half_rot)`.
// Tail channels `[2 * half_rot .. head_dim)` pass through unmodified. Safe for in-place `y == x`.
// Grid: (ceil(H * (D / 2) / 64), T, 1), TG: (64, 1, 1).
kernel void mrope_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const int* pos_ids [[buffer(1)]],
    device bf16_t* y [[buffer(2)]],
    constant MRoPeParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim >> 1u;
    uint total_pairs = p.num_heads * half_d;
    uint pair_idx = gid.x;
    uint tok = gid.y;
    if (pair_idx >= total_pairs || tok >= p.num_tokens) return;

    uint h = pair_idx / half_d;
    uint pair = pair_idx - h * half_d;
    ulong base = (ulong(tok) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim);

    uint s0 = p.section_t;
    uint s1 = p.section_h;
    uint s2 = p.section_w;
    uint half_rot = s0 + s1 + s2;

    if (pair >= half_rot) {
        ulong c0 = base + ulong(2u * pair);
        ulong c1 = c0 + 1ul;
        y[c0] = x[c0];
        y[c1] = x[c1];
        return;
    }

    uint axis = 0u;
    float inv_freq = 1.0f;
    if (p.mode == 0u) {
        // Contiguous3d (Qwen2.5-VL)
        axis = (pair < s0) ? 0u : ((pair < s0 + s1) ? 1u : 2u);
        inv_freq = pow(p.theta, -float(pair) / float(half_rot));
    } else if (p.mode == 1u) {
        // Interleaved3d (Qwen3-VL / Qwen4)
        uint r = pair % 3u;
        if (r == 1u && pair < s1 * 3u) {
            axis = 1u;
        } else if (r == 2u && pair < s2 * 3u) {
            axis = 2u;
        } else {
            axis = 0u;
        }
        inv_freq = pow(p.theta, -float(pair) / float(half_rot));
    } else if (p.mode == 2u) {
        // Vit2dLocalFreq (Qwen2.5-VL / Qwen3-VL ViT)
        if (pair < s1) {
            axis = 1u;
            inv_freq = pow(p.theta, -float(pair) / float(max(s1, 1u)));
        } else {
            axis = 2u;
            inv_freq = pow(p.theta, -float(pair - s1) / float(max(s2, 1u)));
        }
    } else {
        // Vit2dPixtral (Pixtral-ViT)
        uint freq_idx;
        if (pair < s1) {
            axis = 1u;
            freq_idx = 2u * pair;
        } else {
            axis = 2u;
            freq_idx = 2u * (pair - s1) + 1u;
        }
        inv_freq = pow(p.theta, -float(freq_idx) / float(half_rot));
    }

    int pos = pos_ids[ulong(tok) * 3ul + ulong(axis)];
    float ang = float(pos) * inv_freq;
    float c = cos(ang);
    float s = sin(ang);

    ulong p0 = base + ulong(pair);
    ulong p1 = base + ulong(half_rot + pair);
    float x0 = bf16_to_f32(x[p0]);
    float x1 = bf16_to_f32(x[p1]);
    y[p0] = f32_to_bf16(x0 * c - x1 * s);
    y[p1] = f32_to_bf16(x0 * s + x1 * c);
}
