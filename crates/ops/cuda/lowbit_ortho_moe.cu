// Shared cross-model Block-Hadamard orthogonal rotation and 2-bit/ternary + EoRA low-bit
// CUDA compute kernels (`clade:DES-525`, `clade:PLAN-121` Phase 4.2).
//
// Uses `common.cuh` (`ushort` + `f16_to_f32` / `f32_to_bf16`) for zero-header NVRTC compatibility.

#include "common.cuh"

struct BlockHadamardParams {
    uint num_rows;
    uint dim;
    uint block_size;
    uint sign_seed;
    uint inverse;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct Q2EoraMatParams {
    uint m;
    uint n;
    uint k;
    uint group_size;
    uint eora_rank;
    uint out_is_f32;
    uint pad0;
    uint pad1;
};

struct Q2EoraMoeParams {
    uint num_tokens;
    uint top_k;
    uint num_experts;
    uint out_dim;
    uint in_dim;
    uint group_size;
    uint eora_rank;
    uint mode;
    float gate_softcap;
    float up_softcap;
    uint pad0;
    uint pad1;
};

__device__ __forceinline__ float lowbit_rademacher_sign(uint seed, uint blk, uint idx) {
    uint x = seed ^ (blk * 0x9E3779B9u) ^ (idx * 0x85EBCA6Bu);
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return ((x & 1u) == 0u) ? 1.0f : -1.0f;
}

__device__ __forceinline__ void lowbit_fwht_inplace_smem(float* tg, uint B, uint lane) {
    uint half_b = B >> 1u;
    for (uint len = 1u; len < B; len <<= 1u) {
        uint stride = len << 1u;
        for (uint pair = lane; pair < half_b; pair += 32u) {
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
    float inv_sqrt = rsqrtf(static_cast<float>(B));
    for (uint d = lane; d < B; d += 32u) {
        tg[d] *= inv_sqrt;
    }
    __syncthreads();
}

__device__ __forceinline__ float lowbit_softcap(float x, float beta) {
    if (beta <= 0.0f) return x;
    float z = x / beta;
    if (z > 20.0f) return beta;
    if (z < -20.0f) return -beta;
    return beta * tanhf(z);
}

__device__ __forceinline__ float lowbit_situ(float x, float beta) {
    float sig = (x >= -80.0f) ? (1.0f / (1.0f + expf(-x))) : 0.0f;
    return lowbit_softcap(x, beta) * sig;
}

TENSA_KERNEL tensa_block_hadamard_ortho_rot_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    bf16_t* Y,
    BlockHadamardParams p
) {
    __shared__ float tg[256];
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint blk = tgid.x;
    uint row = tgid.y;
    uint B = p.block_size;
    if (row >= p.num_rows || B < 16u || B > 256u || (B & (B - 1u)) != 0u
        || p.dim == 0u || (p.dim % B) != 0u) {
        return;
    }
    uint num_blocks = p.dim / B;
    if (blk >= num_blocks) return;

    ulong base = static_cast<ulong>(row) * p.dim + static_cast<ulong>(blk) * B;
    for (uint d = lane; d < B; d += 32u) {
        float v = bf16_to_f32(X[base + d]);
        if (p.sign_seed != 0u && p.inverse == 0u) {
            v *= lowbit_rademacher_sign(p.sign_seed, blk, d);
        }
        tg[d] = v;
    }
    __syncthreads();

    lowbit_fwht_inplace_smem(tg, B, lane);

    for (uint d = lane; d < B; d += 32u) {
        float v = tg[d];
        if (p.sign_seed != 0u && p.inverse != 0u) {
            v *= lowbit_rademacher_sign(p.sign_seed, blk, d);
        }
        Y[base + d] = f32_to_bf16(v);
    }
}

TENSA_KERNEL tensa_eora_proj_a_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* A,
    float* Tmp,
    Q2EoraMatParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint ri = tgid.x;
    uint m = tgid.y;
    if (m >= p.m || ri >= p.eora_rank) return;
    const bf16_t* x_row = X + static_cast<ulong>(m) * p.k;
    const bf16_t* a_row = A + static_cast<ulong>(ri) * p.k;
    float acc = 0.0f;
    for (uint k = lane; k < p.k; k += 32u) {
        acc = fmaf(bf16_to_f32(x_row[k]), bf16_to_f32(a_row[k]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        Tmp[static_cast<ulong>(m) * p.eora_rank + ri] = acc;
    }
}

TENSA_KERNEL tensa_q2_eora_mat_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* WQ2,
    const ushort* WScales,
    const ushort* WZeros,
    const float* EoraTmp,
    const bf16_t* EoraB,
    bf16_t* OutBf16,
    float* OutF32,
    Q2EoraMatParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint n = tgid.x;
    uint m = tgid.y;
    if (m >= p.m || n >= p.n || p.k == 0u || p.group_size < 4u || (p.group_size & 3u) != 0u
        || (p.k % p.group_size) != 0u) {
        return;
    }
    uint k_bytes = p.k >> 2u;
    uint num_groups = p.k / p.group_size;
    uint gs_bytes = p.group_size >> 2u;

    const bf16_t* x_row = X + static_cast<ulong>(m) * p.k;
    const uchar* w_row = WQ2 + static_cast<ulong>(n) * k_bytes;
    const ushort* s_row = WScales + static_cast<ulong>(n) * num_groups;
    const ushort* z_row = WZeros + static_cast<ulong>(n) * num_groups;

    float acc = 0.0f;
    for (uint kb = lane; kb < k_bytes; kb += 32u) {
        uint g = kb / gs_bytes;
        float sc = f16_to_f32(s_row[g]);
        float zp = f16_to_f32(z_row[g]);
        uchar packed = w_row[kb];
        uint k0 = kb << 2u;
        float w0 = fmaf(static_cast<float>(packed & 3u), sc, zp);
        float w1 = fmaf(static_cast<float>((packed >> 2u) & 3u), sc, zp);
        float w2 = fmaf(static_cast<float>((packed >> 4u) & 3u), sc, zp);
        float w3 = fmaf(static_cast<float>((packed >> 6u) & 3u), sc, zp);
        acc = fmaf(bf16_to_f32(x_row[k0]), w0, acc);
        acc = fmaf(bf16_to_f32(x_row[k0 + 1u]), w1, acc);
        acc = fmaf(bf16_to_f32(x_row[k0 + 2u]), w2, acc);
        acc = fmaf(bf16_to_f32(x_row[k0 + 3u]), w3, acc);
    }
    if (p.eora_rank > 0u) {
        const float* t_row = EoraTmp + static_cast<ulong>(m) * p.eora_rank;
        const bf16_t* b_row = EoraB + static_cast<ulong>(n) * p.eora_rank;
        for (uint ri = lane; ri < p.eora_rank; ri += 32u) {
            acc = fmaf(t_row[ri], bf16_to_f32(b_row[ri]), acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        ulong out_idx = static_cast<ulong>(m) * p.n + n;
        if (p.out_is_f32 != 0u) {
            OutF32[out_idx] = acc;
        } else {
            OutBf16[out_idx] = f32_to_bf16(acc);
        }
    }
}

TENSA_KERNEL tensa_moe_eora_proj_a_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uint* TopkIdx,
    const bf16_t* EoraA,
    float* EoraTmp,
    Q2EoraMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint ri = tgid.x;
    uint slot = tgid.y;
    uint t = tgid.z;
    if (t >= p.num_tokens || slot >= p.top_k || ri >= p.eora_rank) return;
    uint e = TopkIdx[static_cast<ulong>(t) * p.top_k + slot];
    if (e >= p.num_experts) {
        if (lane == 0u) {
            EoraTmp[(static_cast<ulong>(t) * p.top_k + slot) * p.eora_rank + ri] = 0.0f;
        }
        return;
    }

    ulong x_row_idx = (p.mode == 0u) ? static_cast<ulong>(t)
                                     : (static_cast<ulong>(t) * p.top_k + slot);
    const bf16_t* x_row = X + x_row_idx * p.in_dim;
    const bf16_t* a_row = EoraA + (static_cast<ulong>(e) * p.eora_rank + ri) * p.in_dim;
    float acc = 0.0f;
    for (uint k = lane; k < p.in_dim; k += 32u) {
        acc = fmaf(bf16_to_f32(x_row[k]), bf16_to_f32(a_row[k]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        EoraTmp[(static_cast<ulong>(t) * p.top_k + slot) * p.eora_rank + ri] = acc;
    }
}

TENSA_KERNEL tensa_moe_q2_eora_gate_up_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uint* TopkIdx,
    const uchar* WQ2,
    const ushort* WScales,
    const ushort* WZeros,
    const float* EoraTmp,
    const bf16_t* EoraB,
    bf16_t* InterOut,
    Q2EoraMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint j = tgid.x;
    uint slot = tgid.y;
    uint t = tgid.z;
    if (t >= p.num_tokens || slot >= p.top_k || j >= p.out_dim
        || p.in_dim == 0u || p.group_size < 4u || (p.group_size & 3u) != 0u
        || (p.in_dim % p.group_size) != 0u) {
        return;
    }
    uint e = TopkIdx[static_cast<ulong>(t) * p.top_k + slot];
    if (e >= p.num_experts) {
        if (lane == 0u) {
            InterOut[(static_cast<ulong>(t) * p.top_k + slot) * p.out_dim + j] = f32_to_bf16(0.0f);
        }
        return;
    }

    ulong two_inter = static_cast<ulong>(p.out_dim) * 2ull;
    uint k_bytes = p.in_dim >> 2u;
    uint num_groups = p.in_dim / p.group_size;
    uint gs_bytes = p.group_size >> 2u;

    ulong gate_row = static_cast<ulong>(e) * two_inter + static_cast<ulong>(j) * 2ul;
    ulong up_row = gate_row + 1ul;

    const bf16_t* x_row = X + static_cast<ulong>(t) * p.in_dim;
    const uchar* wg = WQ2 + gate_row * k_bytes;
    const ushort* sg = WScales + gate_row * num_groups;
    const ushort* zg = WZeros + gate_row * num_groups;
    const uchar* wu = WQ2 + up_row * k_bytes;
    const ushort* su = WScales + up_row * num_groups;
    const ushort* zu = WZeros + up_row * num_groups;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint kb = lane; kb < k_bytes; kb += 32u) {
        uint g = kb / gs_bytes;
        uint k0 = kb << 2u;
        float x0 = bf16_to_f32(x_row[k0]);
        float x1 = bf16_to_f32(x_row[k0 + 1u]);
        float x2 = bf16_to_f32(x_row[k0 + 2u]);
        float x3 = bf16_to_f32(x_row[k0 + 3u]);

        float sc_g = f16_to_f32(sg[g]);
        float zp_g = f16_to_f32(zg[g]);
        uchar pg = wg[kb];
        g_acc = fmaf(x0, fmaf(static_cast<float>(pg & 3u), sc_g, zp_g), g_acc);
        g_acc = fmaf(x1, fmaf(static_cast<float>((pg >> 2u) & 3u), sc_g, zp_g), g_acc);
        g_acc = fmaf(x2, fmaf(static_cast<float>((pg >> 4u) & 3u), sc_g, zp_g), g_acc);
        g_acc = fmaf(x3, fmaf(static_cast<float>((pg >> 6u) & 3u), sc_g, zp_g), g_acc);

        float sc_u = f16_to_f32(su[g]);
        float zp_u = f16_to_f32(zu[g]);
        uchar pu = wu[kb];
        u_acc = fmaf(x0, fmaf(static_cast<float>(pu & 3u), sc_u, zp_u), u_acc);
        u_acc = fmaf(x1, fmaf(static_cast<float>((pu >> 2u) & 3u), sc_u, zp_u), u_acc);
        u_acc = fmaf(x2, fmaf(static_cast<float>((pu >> 4u) & 3u), sc_u, zp_u), u_acc);
        u_acc = fmaf(x3, fmaf(static_cast<float>((pu >> 6u) & 3u), sc_u, zp_u), u_acc);
    }

    if (p.eora_rank > 0u) {
        const float* t_row = EoraTmp + (static_cast<ulong>(t) * p.top_k + slot) * p.eora_rank;
        const bf16_t* bg = EoraB + gate_row * p.eora_rank;
        const bf16_t* bu = EoraB + up_row * p.eora_rank;
        for (uint ri = lane; ri < p.eora_rank; ri += 32u) {
            float tr = t_row[ri];
            g_acc = fmaf(tr, bf16_to_f32(bg[ri]), g_acc);
            u_acc = fmaf(tr, bf16_to_f32(bu[ri]), u_acc);
        }
    }

    g_acc = simd_sum(g_acc);
    u_acc = simd_sum(u_acc);
    if (lane == 0u) {
        float y = lowbit_situ(g_acc, p.gate_softcap) * lowbit_softcap(u_acc, p.up_softcap);
        InterOut[(static_cast<ulong>(t) * p.top_k + slot) * p.out_dim + j] = f32_to_bf16(y);
    }
}

TENSA_KERNEL tensa_moe_q2_eora_down_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uint* TopkIdx,
    const float* TopkW,
    const uchar* WQ2,
    const ushort* WScales,
    const ushort* WZeros,
    const float* EoraTmp,
    const bf16_t* EoraB,
    float* OutF32,
    Q2EoraMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint t = tgid.y;
    if (t >= p.num_tokens || h >= p.out_dim
        || p.in_dim == 0u || p.group_size < 4u || (p.group_size & 3u) != 0u
        || (p.in_dim % p.group_size) != 0u) {
        return;
    }
    uint k_bytes = p.in_dim >> 2u;
    uint num_groups = p.in_dim / p.group_size;
    uint gs_bytes = p.group_size >> 2u;

    float total = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        uint e = TopkIdx[static_cast<ulong>(t) * p.top_k + slot];
        if (e >= p.num_experts) continue;
        float weight = TopkW[static_cast<ulong>(t) * p.top_k + slot];
        ulong row = static_cast<ulong>(e) * p.out_dim + h;

        const bf16_t* x_row = Inter + (static_cast<ulong>(t) * p.top_k + slot) * p.in_dim;
        const uchar* w_row = WQ2 + row * k_bytes;
        const ushort* s_row = WScales + row * num_groups;
        const ushort* z_row = WZeros + row * num_groups;

        float acc = 0.0f;
        for (uint kb = lane; kb < k_bytes; kb += 32u) {
            uint g = kb / gs_bytes;
            float sc = f16_to_f32(s_row[g]);
            float zp = f16_to_f32(z_row[g]);
            uchar packed = w_row[kb];
            uint k0 = kb << 2u;
            acc = fmaf(bf16_to_f32(x_row[k0]), fmaf(static_cast<float>(packed & 3u), sc, zp), acc);
            acc = fmaf(bf16_to_f32(x_row[k0 + 1u]), fmaf(static_cast<float>((packed >> 2u) & 3u), sc, zp), acc);
            acc = fmaf(bf16_to_f32(x_row[k0 + 2u]), fmaf(static_cast<float>((packed >> 4u) & 3u), sc, zp), acc);
            acc = fmaf(bf16_to_f32(x_row[k0 + 3u]), fmaf(static_cast<float>((packed >> 6u) & 3u), sc, zp), acc);
        }
        if (p.eora_rank > 0u) {
            const float* t_row = EoraTmp + (static_cast<ulong>(t) * p.top_k + slot) * p.eora_rank;
            const bf16_t* b_row = EoraB + row * p.eora_rank;
            for (uint ri = lane; ri < p.eora_rank; ri += 32u) {
                acc = fmaf(t_row[ri], bf16_to_f32(b_row[ri]), acc);
            }
        }
        total = fmaf(weight, simd_sum(acc), total);
    }
    if (lane == 0u) {
        OutF32[static_cast<ulong>(t) * p.out_dim + h] = total;
    }
}
