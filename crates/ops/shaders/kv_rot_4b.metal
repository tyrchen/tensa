// Shared cross-model 4-bit Walsh-Hadamard rotated KV cache kernels (`clade:DES-525`,
// `clade:PLAN-121` Phase 3.2).
//
// Compiles cleanly on Metal 2.4 / 3.1 / 4.0 / 4.1 via `tensa_bf16_compat.h`.
// Orthogonal FWHT satisfies (H q)·(H k) = q·k and H(sum_i p_i H v_i) = sum_i p_i v_i,
// eliminating per-KV-token inverse rotation during attention.

#include "tensa_bf16_compat.h"

struct KvHadamardParams {
    uint num_rows;     // T * n_heads
    uint head_dim;     // Power of two in {16, 32, 64, 128, 256}
    uint pad0;
    uint pad1;
};

struct KvRotQuant4bParams {
    uint num_tokens;
    uint n_kv_heads;
    uint head_dim;     // Power of two in {16, 32, 64, 128, 256}
    uint group_size;   // min(32, head_dim)
    uint start_pos;
    uint capacity;     // Ring capacity (contiguous mode) or total physical slots (paged mode)
    uint page_size;    // 0 = contiguous/ring mode; >0 = paged mode via PageTable
    uint num_pages;    // Length of PageTable (paged mode)
};

struct KvRotDequant4bParams {
    uint num_rows;     // Physical slots * n_kv_heads
    uint head_dim;     // Power of two in {16, 32, 64, 128, 256}
    uint group_size;   // min(32, head_dim)
    uint unrotate;     // Non-zero to apply inverse (self-inverse) FWHT after dequantization
};

inline void fwht_inplace_tg(threadgroup float* tg, uint D, uint lane) {
    uint half_d = D >> 1u;
    for (uint len = 1u; len < D; len <<= 1u) {
        uint stride = len << 1u;
        for (uint pair = lane; pair < half_d; pair += 32u) {
            uint grp = pair / len;
            uint off = pair - grp * len;
            uint i0 = grp * stride + off;
            uint i1 = i0 + len;
            float a = tg[i0];
            float b = tg[i1];
            tg[i0] = a + b;
            tg[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sqrt = rsqrt(float(D));
    for (uint d = lane; d < D; d += 32u) {
        tg[d] *= inv_sqrt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Self-inverse normalized FWHT on [num_rows, head_dim] BF16 (supports in-place X == Y).
// Grid: (num_rows, 1, 1), TG: (32, 1, 1)
kernel void tensa_kv_hadamard_rot_bf16(
    const device bf16_t* X [[buffer(0)]],
    device bf16_t* Y [[buffer(1)]],
    constant KvHadamardParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg[256];
    uint row = tgid;
    uint D = p.head_dim;
    if (row >= p.num_rows || D < 16u || D > 256u || (D & (D - 1u)) != 0u) return;

    const device bf16_t* src = X + ulong(row) * D;
    for (uint d = lane; d < D; d += 32u) {
        tg[d] = bf16_to_f32(src[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    fwht_inplace_tg(tg, D, lane);

    device bf16_t* dst = Y + ulong(row) * D;
    for (uint d = lane; d < D; d += 32u) {
        dst[d] = f32_to_bf16(tg[d]);
    }
}

// Applies normalized FWHT then asymmetric 4-bit group quantization into contiguous/ring or paged KV.
// Grid: (n_kv_heads, num_tokens, 1), TG: (32, 1, 1)
kernel void tensa_kv_rot_quant_4b_bf16(
    const device bf16_t* In [[buffer(0)]],       // [T, n_kv_heads, D]
    const device uint* PageTable [[buffer(1)]],  // [num_pages] (ignored when page_size == 0)
    device uchar* PackedOut [[buffer(2)]],       // [capacity, n_kv_heads, D / 2]
    device half* MetaOut [[buffer(3)]],          // [capacity, n_kv_heads, num_groups, 2]
    constant KvRotQuant4bParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg[256];
    uint kv_h = tgid.x;
    uint t = tgid.y;
    uint D = p.head_dim;
    uint gs = p.group_size;
    if (kv_h >= p.n_kv_heads || t >= p.num_tokens || D < 16u || D > 256u || (D & (D - 1u)) != 0u
        || gs == 0u || (D % gs) != 0u || p.capacity == 0u) {
        return;
    }

    uint logical_pos = p.start_pos + t;
    uint phys_slot = 0u;
    if (p.page_size > 0u) {
        uint page_idx = logical_pos / p.page_size;
        uint page_off = logical_pos - page_idx * p.page_size;
        if (page_idx >= p.num_pages) return;
        phys_slot = PageTable[page_idx] * p.page_size + page_off;
        if (phys_slot >= p.capacity) return;
    } else {
        phys_slot = logical_pos % p.capacity;
    }

    const device bf16_t* src = In + (ulong(t) * p.n_kv_heads + kv_h) * D;
    for (uint d = lane; d < D; d += 32u) {
        tg[d] = bf16_to_f32(src[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    fwht_inplace_tg(tg, D, lane);

    uint num_groups = D / gs;
    ulong packed_base = (ulong(phys_slot) * p.n_kv_heads + kv_h) * (D >> 1u);
    ulong meta_base = (ulong(phys_slot) * p.n_kv_heads + kv_h) * (num_groups * 2u);

    for (uint g = 0u; g < num_groups; ++g) {
        uint g_off = g * gs;
        float lo_v = INFINITY;
        float hi_v = -INFINITY;
        for (uint j = lane; j < gs; j += 32u) {
            float v = tg[g_off + j];
            lo_v = min(lo_v, v);
            hi_v = max(hi_v, v);
        }
        float min_v = simd_min(lo_v);
        float max_v = simd_max(hi_v);
        float scale = (max_v - min_v) * (1.0f / 15.0f);
        // Round scale and min_v to stored FP16 precision before quantizing for lower rounding bias.
        half h_scale = half(scale);
        half h_min = half(min_v);
        float q_scale = float(h_scale);
        float q_min = float(h_min);
        float inv_scale = (q_scale > 1e-12f) ? (1.0f / q_scale) : 0.0f;

        if (lane == 0u) {
            MetaOut[meta_base + g * 2u] = h_scale;
            MetaOut[meta_base + g * 2u + 1u] = h_min;
        }
        uint half_gs = gs >> 1u;
        for (uint p_i = lane; p_i < half_gs; p_i += 32u) {
            float v0 = tg[g_off + p_i * 2u];
            float v1 = tg[g_off + p_i * 2u + 1u];
            uint q0 = uint(clamp(rint((v0 - q_min) * inv_scale), 0.0f, 15.0f));
            uint q1 = uint(clamp(rint((v1 - q_min) * inv_scale), 0.0f, 15.0f));
            PackedOut[packed_base + (g_off >> 1u) + p_i] = uchar((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4u));
        }
    }
}

// Dequantizes 4-bit rotated KV rows back to BF16 (with optional inverse FWHT).
// Grid: (num_rows, 1, 1), TG: (32, 1, 1)
kernel void tensa_kv_rot_dequant_4b_bf16(
    const device uchar* Packed [[buffer(0)]],    // [num_rows, D / 2]
    const device half* Meta [[buffer(1)]],       // [num_rows, num_groups, 2]
    device bf16_t* Out [[buffer(2)]],            // [num_rows, D]
    constant KvRotDequant4bParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg[256];
    uint row = tgid;
    uint D = p.head_dim;
    uint gs = p.group_size;
    if (row >= p.num_rows || D < 16u || D > 256u || (D & (D - 1u)) != 0u
        || gs == 0u || (D % gs) != 0u) {
        return;
    }

    uint num_groups = D / gs;
    const device uchar* pk = Packed + ulong(row) * (D >> 1u);
    const device half* mt = Meta + ulong(row) * (num_groups * 2u);
    for (uint d = lane; d < D; d += 32u) {
        uint g = d / gs;
        float sc = float(mt[g * 2u]);
        float mn = float(mt[g * 2u + 1u]);
        uchar byte = pk[d >> 1u];
        uint q = ((d & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
        tg[d] = fma(float(q), sc, mn);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.unrotate != 0u) {
        fwht_inplace_tg(tg, D, lane);
    }

    device bf16_t* dst = Out + ulong(row) * D;
    for (uint d = lane; d < D; d += 32u) {
        dst[d] = f32_to_bf16(tg[d]);
    }
}
