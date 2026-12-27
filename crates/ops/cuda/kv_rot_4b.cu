// Shared cross-model 4-bit Walsh-Hadamard rotated KV cache CUDA kernels (`clade:DES-525`,
// `clade:PLAN-121` Phase 3.2). Exact ABI & numerical parity with `shaders/kv_rot_4b.metal`.

#include "common.cuh"

struct KvHadamardParams {
    uint num_rows;
    uint head_dim;
    uint pad0;
    uint pad1;
};

struct KvRotQuant4bParams {
    uint num_tokens;
    uint n_kv_heads;
    uint head_dim;
    uint group_size;
    uint start_pos;
    uint capacity;
    uint page_size;
    uint num_pages;
};

struct KvRotDequant4bParams {
    uint num_rows;
    uint head_dim;
    uint group_size;
    uint unrotate;
};

__device__ __forceinline__ float warp_min_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ void fwht_inplace_smem(float* tg, uint D, uint lane) {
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
        __syncthreads();
    }
    float inv_sqrt = rsqrtf(static_cast<float>(D));
    for (uint d = lane; d < D; d += 32u) {
        tg[d] *= inv_sqrt;
    }
    __syncthreads();
}

TENSA_KERNEL tensa_kv_hadamard_rot_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    bf16_t* Y,
    KvHadamardParams p
) {
    __shared__ float tg[256];
    uint row = threadgroup_position_in_grid().x;
    uint lane = threadIdx.x & 31u;
    uint D = p.head_dim;
    if (row >= p.num_rows || D < 16u || D > 256u || (D & (D - 1u)) != 0u) return;

    const bf16_t* src = X + static_cast<ulong>(row) * D;
    for (uint d = lane; d < D; d += 32u) {
        tg[d] = bf16_to_f32(src[d]);
    }
    __syncthreads();

    fwht_inplace_smem(tg, D, lane);

    bf16_t* dst = Y + static_cast<ulong>(row) * D;
    for (uint d = lane; d < D; d += 32u) {
        dst[d] = f32_to_bf16(tg[d]);
    }
}

TENSA_KERNEL tensa_kv_rot_quant_4b_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* In,
    const uint* PageTable,
    unsigned char* PackedOut,
    ushort* MetaOut,
    KvRotQuant4bParams p
) {
    __shared__ float tg[256];
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint kv_h = tgid.x;
    uint t = tgid.y;
    uint D = p.head_dim;
    uint gs = p.group_size;
    if (kv_h >= p.n_kv_heads || t >= p.num_tokens || D < 16u || D > 256u || (D & (D - 1u)) != 0u
        || gs < 2u || (gs & 1u) != 0u || (D % gs) != 0u || p.capacity == 0u) {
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

    const bf16_t* src = In + (static_cast<ulong>(t) * p.n_kv_heads + kv_h) * D;
    for (uint d = lane; d < D; d += 32u) {
        tg[d] = bf16_to_f32(src[d]);
    }
    __syncthreads();

    fwht_inplace_smem(tg, D, lane);

    uint num_groups = D / gs;
    ulong packed_base = (static_cast<ulong>(phys_slot) * p.n_kv_heads + kv_h) * (D >> 1u);
    ulong meta_base = (static_cast<ulong>(phys_slot) * p.n_kv_heads + kv_h) * (num_groups * 2u);

    for (uint g = 0u; g < num_groups; ++g) {
        uint g_off = g * gs;
        float lo_v = INFINITY;
        float hi_v = -INFINITY;
        for (uint j = lane; j < gs; j += 32u) {
            float v = tg[g_off + j];
            lo_v = fminf(lo_v, v);
            hi_v = fmaxf(hi_v, v);
        }
        float min_v = warp_min_f32(lo_v);
        float max_v = warp_max_f32(hi_v);
        ushort h_scale = f32_to_f16((max_v - min_v) * (1.0f / 15.0f));
        ushort h_min = f32_to_f16(min_v);
        float q_scale = f16_to_f32(h_scale);
        float q_min = f16_to_f32(h_min);
        float inv_scale = (q_scale > 1e-12f) ? (1.0f / q_scale) : 0.0f;

        if (lane == 0u) {
            MetaOut[meta_base + g * 2u] = h_scale;
            MetaOut[meta_base + g * 2u + 1u] = h_min;
        }
        uint half_gs = gs >> 1u;
        for (uint p_i = lane; p_i < half_gs; p_i += 32u) {
            float v0 = tg[g_off + p_i * 2u];
            float v1 = tg[g_off + p_i * 2u + 1u];
            uint q0 = static_cast<uint>(fminf(fmaxf(rintf((v0 - q_min) * inv_scale), 0.0f), 15.0f));
            uint q1 = static_cast<uint>(fminf(fmaxf(rintf((v1 - q_min) * inv_scale), 0.0f), 15.0f));
            PackedOut[packed_base + (g_off >> 1u) + p_i] =
                static_cast<unsigned char>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4u));
        }
    }
}

TENSA_KERNEL tensa_kv_rot_dequant_4b_bf16(
    TENSA_GRID_PARAM,
    const unsigned char* Packed,
    const ushort* Meta,
    bf16_t* Out,
    KvRotDequant4bParams p
) {
    __shared__ float tg[256];
    uint row = threadgroup_position_in_grid().x;
    uint lane = threadIdx.x & 31u;
    uint D = p.head_dim;
    uint gs = p.group_size;
    if (row >= p.num_rows || D < 16u || D > 256u || (D & (D - 1u)) != 0u
        || gs < 2u || (gs & 1u) != 0u || (D % gs) != 0u) {
        return;
    }

    uint num_groups = D / gs;
    const unsigned char* pk = Packed + static_cast<ulong>(row) * (D >> 1u);
    const ushort* mt = Meta + static_cast<ulong>(row) * (num_groups * 2u);
    for (uint d = lane; d < D; d += 32u) {
        uint g = d / gs;
        float sc = f16_to_f32(mt[g * 2u]);
        float mn = f16_to_f32(mt[g * 2u + 1u]);
        unsigned char byte = pk[d >> 1u];
        uint q = ((d & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
        tg[d] = fmaf(static_cast<float>(q), sc, mn);
    }
    __syncthreads();

    if (p.unrotate != 0u) {
        fwht_inplace_smem(tg, D, lane);
    }

    bf16_t* dst = Out + static_cast<ulong>(row) * D;
    for (uint d = lane; d < D; d += 32u) {
        dst[d] = f32_to_bf16(tg[d]);
    }
}
