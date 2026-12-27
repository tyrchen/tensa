// Shared cross-model Block-Hadamard orthogonal rotation and 2-bit/ternary + EoRA low-bit
// Metal 2.4 / 3.1 / 4.0 / 4.1 compute kernels (`clade:DES-525`, `clade:PLAN-121` Phase 4.2).
//
// Exact ABI and numerical parity with `cuda/lowbit_ortho_moe.cu`.

#include "tensa_bf16_compat.h"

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

inline float lowbit_rademacher_sign(uint seed, uint blk, uint idx) {
    uint x = seed ^ (blk * 0x9E3779B9u) ^ (idx * 0x85EBCA6Bu);
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return ((x & 1u) == 0u) ? 1.0f : -1.0f;
}

inline void lowbit_fwht_inplace_tg(threadgroup float* tg, uint B, uint lane) {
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sqrt = rsqrt(float(B));
    for (uint d = lane; d < B; d += 32u) {
        tg[d] *= inv_sqrt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline float lowbit_softcap(float x, float beta) {
    if (beta <= 0.0f) return x;
    float z = x / beta;
    if (z > 20.0f) return beta;
    if (z < -20.0f) return -beta;
    return beta * tanh(z);
}

inline float lowbit_situ(float x, float beta) {
    float sig = (x >= -80.0f) ? (1.0f / (1.0f + precise::exp(-x))) : 0.0f;
    return lowbit_softcap(x, beta) * sig;
}

// ---------------------------------------------------------------------------
// 1. Block-Hadamard Seeded Orthogonal Rotation:
//    forward (inverse == 0): y = H_B * (D_s * x)
//    inverse (inverse != 0): y = D_s * (H_B * x)
// Grid: (dim / block_size, num_rows, 1), TG: (32, 1, 1)
// ---------------------------------------------------------------------------
kernel void tensa_block_hadamard_ortho_rot_bf16(
    const device bf16_t* X [[buffer(0)]],
    device bf16_t* Y [[buffer(1)]],
    constant BlockHadamardParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg[256];
    uint blk = tgid.x;
    uint row = tgid.y;
    uint B = p.block_size;
    if (row >= p.num_rows || B < 16u || B > 256u || (B & (B - 1u)) != 0u
        || p.dim == 0u || (p.dim % B) != 0u) {
        return;
    }
    uint num_blocks = p.dim / B;
    if (blk >= num_blocks) return;

    ulong base = ulong(row) * p.dim + ulong(blk) * B;
    for (uint d = lane; d < B; d += 32u) {
        float v = bf16_to_f32(X[base + d]);
        if (p.sign_seed != 0u && p.inverse == 0u) {
            v *= lowbit_rademacher_sign(p.sign_seed, blk, d);
        }
        tg[d] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    lowbit_fwht_inplace_tg(tg, B, lane);

    for (uint d = lane; d < B; d += 32u) {
        float v = tg[d];
        if (p.sign_seed != 0u && p.inverse != 0u) {
            v *= lowbit_rademacher_sign(p.sign_seed, blk, d);
        }
        Y[base + d] = f32_to_bf16(v);
    }
}

// ---------------------------------------------------------------------------
// 2. Dense EoRA A projection: Tmp[m, ri] = dot(X[m], A[ri])
// Grid: (eora_rank, m, 1), TG: (32, 1, 1)
// ---------------------------------------------------------------------------
kernel void tensa_eora_proj_a_bf16(
    const device bf16_t* X [[buffer(0)]],
    const device bf16_t* A [[buffer(1)]],
    device float* Tmp [[buffer(2)]],
    constant Q2EoraMatParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint ri = tgid.x;
    uint m = tgid.y;
    if (m >= p.m || ri >= p.eora_rank) return;
    const device bf16_t* x_row = X + ulong(m) * p.k;
    const device bf16_t* a_row = A + ulong(ri) * p.k;
    float acc = 0.0f;
    for (uint k = lane; k < p.k; k += 32u) {
        acc = fma(bf16_to_f32(x_row[k]), bf16_to_f32(a_row[k]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        Tmp[ulong(m) * p.eora_rank + ri] = acc;
    }
}

// ---------------------------------------------------------------------------
// 3. Dense 2-bit/Ternary + EoRA MatMul:
//    Out[m, n] = dot(X[m], dequant2b(W[n])) + (eora_rank > 0 ? dot(Tmp[m], B[n]) : 0)
// Grid: (n, m, 1), TG: (32, 1, 1)
// ---------------------------------------------------------------------------
kernel void tensa_q2_eora_mat_bf16(
    const device bf16_t* X [[buffer(0)]],
    const device uchar* WQ2 [[buffer(1)]],
    const device half* WScales [[buffer(2)]],
    const device half* WZeros [[buffer(3)]],
    const device float* EoraTmp [[buffer(4)]],
    const device bf16_t* EoraB [[buffer(5)]],
    device bf16_t* OutBf16 [[buffer(6)]],
    device float* OutF32 [[buffer(7)]],
    constant Q2EoraMatParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n = tgid.x;
    uint m = tgid.y;
    if (m >= p.m || n >= p.n || p.k == 0u || p.group_size < 4u || (p.group_size & 3u) != 0u
        || (p.k % p.group_size) != 0u) {
        return;
    }
    uint k_bytes = p.k >> 2u;
    uint num_groups = p.k / p.group_size;
    uint gs_bytes = p.group_size >> 2u;

    const device bf16_t* x_row = X + ulong(m) * p.k;
    const device uchar* w_row = WQ2 + ulong(n) * k_bytes;
    const device half* s_row = WScales + ulong(n) * num_groups;
    const device half* z_row = WZeros + ulong(n) * num_groups;

    float acc = 0.0f;
    for (uint kb = lane; kb < k_bytes; kb += 32u) {
        uint g = kb / gs_bytes;
        float sc = float(s_row[g]);
        float zp = float(z_row[g]);
        uchar packed = w_row[kb];
        uint k0 = kb << 2u;
        float w0 = fma(float(packed & 3u), sc, zp);
        float w1 = fma(float((packed >> 2u) & 3u), sc, zp);
        float w2 = fma(float((packed >> 4u) & 3u), sc, zp);
        float w3 = fma(float((packed >> 6u) & 3u), sc, zp);
        acc = fma(bf16_to_f32(x_row[k0]), w0, acc);
        acc = fma(bf16_to_f32(x_row[k0 + 1u]), w1, acc);
        acc = fma(bf16_to_f32(x_row[k0 + 2u]), w2, acc);
        acc = fma(bf16_to_f32(x_row[k0 + 3u]), w3, acc);
    }
    if (p.eora_rank > 0u) {
        const device float* t_row = EoraTmp + ulong(m) * p.eora_rank;
        const device bf16_t* b_row = EoraB + ulong(n) * p.eora_rank;
        for (uint ri = lane; ri < p.eora_rank; ri += 32u) {
            acc = fma(t_row[ri], bf16_to_f32(b_row[ri]), acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        ulong out_idx = ulong(m) * p.n + n;
        if (p.out_is_f32 != 0u) {
            OutF32[out_idx] = acc;
        } else {
            OutBf16[out_idx] = f32_to_bf16(acc);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Sparse MoE EoRA A projection:
//    mode 0 (gate_up): Tmp[(t*top_k + slot)*r + ri] = dot(X[t], A[e, ri])
//    mode 1 (down):    Tmp[(t*top_k + slot)*r + ri] = dot(X[t*top_k + slot], A[e, ri])
// Grid: (eora_rank, top_k, num_tokens), TG: (32, 1, 1)
// ---------------------------------------------------------------------------
kernel void tensa_moe_eora_proj_a_bf16(
    const device bf16_t* X [[buffer(0)]],
    const device uint* TopkIdx [[buffer(1)]],
    const device bf16_t* EoraA [[buffer(2)]],
    device float* EoraTmp [[buffer(3)]],
    constant Q2EoraMoeParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint ri = tgid.x;
    uint slot = tgid.y;
    uint t = tgid.z;
    if (t >= p.num_tokens || slot >= p.top_k || ri >= p.eora_rank) return;
    uint e = TopkIdx[ulong(t) * p.top_k + slot];
    if (e >= p.num_experts) {
        if (lane == 0u) {
            EoraTmp[(ulong(t) * p.top_k + slot) * p.eora_rank + ri] = 0.0f;
        }
        return;
    }

    ulong x_row_idx = (p.mode == 0u) ? ulong(t) : (ulong(t) * p.top_k + slot);
    const device bf16_t* x_row = X + x_row_idx * p.in_dim;
    const device bf16_t* a_row = EoraA + (ulong(e) * p.eora_rank + ri) * p.in_dim;
    float acc = 0.0f;
    for (uint k = lane; k < p.in_dim; k += 32u) {
        acc = fma(bf16_to_f32(x_row[k]), bf16_to_f32(a_row[k]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        EoraTmp[(ulong(t) * p.top_k + slot) * p.eora_rank + ri] = acc;
    }
}

// ---------------------------------------------------------------------------
// 5. Fused 2-bit/Ternary + EoRA Sparse MoE Gate+Up + SiTU-GLU:
//    InterOut[(t*top_k + slot)*inter + j] = SiTU(gate; gate_sc) * Softcap(up; up_sc)
// Grid: (inter_dim, top_k, num_tokens), TG: (32, 1, 1)
// ---------------------------------------------------------------------------
kernel void tensa_moe_q2_eora_gate_up_bf16(
    const device bf16_t* X [[buffer(0)]],
    const device uint* TopkIdx [[buffer(1)]],
    const device uchar* WQ2 [[buffer(2)]],
    const device half* WScales [[buffer(3)]],
    const device half* WZeros [[buffer(4)]],
    const device float* EoraTmp [[buffer(5)]],
    const device bf16_t* EoraB [[buffer(6)]],
    device bf16_t* InterOut [[buffer(7)]],
    constant Q2EoraMoeParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint j = tgid.x;
    uint slot = tgid.y;
    uint t = tgid.z;
    if (t >= p.num_tokens || slot >= p.top_k || j >= p.out_dim
        || p.in_dim == 0u || p.group_size < 4u || (p.group_size & 3u) != 0u
        || (p.in_dim % p.group_size) != 0u) {
        return;
    }
    uint e = TopkIdx[ulong(t) * p.top_k + slot];
    if (e >= p.num_experts) {
        if (lane == 0u) {
            InterOut[(ulong(t) * p.top_k + slot) * p.out_dim + j] = f32_to_bf16(0.0f);
        }
        return;
    }

    ulong two_inter = ulong(p.out_dim) * 2ul;
    uint k_bytes = p.in_dim >> 2u;
    uint num_groups = p.in_dim / p.group_size;
    uint gs_bytes = p.group_size >> 2u;

    ulong gate_row = ulong(e) * two_inter + ulong(j) * 2ul;
    ulong up_row = gate_row + 1ul;

    const device bf16_t* x_row = X + ulong(t) * p.in_dim;
    const device uchar* wg = WQ2 + gate_row * k_bytes;
    const device half* sg = WScales + gate_row * num_groups;
    const device half* zg = WZeros + gate_row * num_groups;
    const device uchar* wu = WQ2 + up_row * k_bytes;
    const device half* su = WScales + up_row * num_groups;
    const device half* zu = WZeros + up_row * num_groups;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint kb = lane; kb < k_bytes; kb += 32u) {
        uint g = kb / gs_bytes;
        uint k0 = kb << 2u;
        float x0 = bf16_to_f32(x_row[k0]);
        float x1 = bf16_to_f32(x_row[k0 + 1u]);
        float x2 = bf16_to_f32(x_row[k0 + 2u]);
        float x3 = bf16_to_f32(x_row[k0 + 3u]);

        float sc_g = float(sg[g]);
        float zp_g = float(zg[g]);
        uchar pg = wg[kb];
        g_acc = fma(x0, fma(float(pg & 3u), sc_g, zp_g), g_acc);
        g_acc = fma(x1, fma(float((pg >> 2u) & 3u), sc_g, zp_g), g_acc);
        g_acc = fma(x2, fma(float((pg >> 4u) & 3u), sc_g, zp_g), g_acc);
        g_acc = fma(x3, fma(float((pg >> 6u) & 3u), sc_g, zp_g), g_acc);

        float sc_u = float(su[g]);
        float zp_u = float(zu[g]);
        uchar pu = wu[kb];
        u_acc = fma(x0, fma(float(pu & 3u), sc_u, zp_u), u_acc);
        u_acc = fma(x1, fma(float((pu >> 2u) & 3u), sc_u, zp_u), u_acc);
        u_acc = fma(x2, fma(float((pu >> 4u) & 3u), sc_u, zp_u), u_acc);
        u_acc = fma(x3, fma(float((pu >> 6u) & 3u), sc_u, zp_u), u_acc);
    }

    if (p.eora_rank > 0u) {
        const device float* t_row = EoraTmp + (ulong(t) * p.top_k + slot) * p.eora_rank;
        const device bf16_t* bg = EoraB + gate_row * p.eora_rank;
        const device bf16_t* bu = EoraB + up_row * p.eora_rank;
        for (uint ri = lane; ri < p.eora_rank; ri += 32u) {
            float tr = t_row[ri];
            g_acc = fma(tr, bf16_to_f32(bg[ri]), g_acc);
            u_acc = fma(tr, bf16_to_f32(bu[ri]), u_acc);
        }
    }

    g_acc = simd_sum(g_acc);
    u_acc = simd_sum(u_acc);
    if (lane == 0u) {
        float y = lowbit_situ(g_acc, p.gate_softcap) * lowbit_softcap(u_acc, p.up_softcap);
        InterOut[(ulong(t) * p.top_k + slot) * p.out_dim + j] = f32_to_bf16(y);
    }
}

// ---------------------------------------------------------------------------
// 6. Fused 2-bit/Ternary + EoRA Sparse MoE Down + Weighted Combine -> FP32:
//    OutF32[t, h] = sum_{slot=0..top_k} TopkW[t, slot] * (dot(Inter[t,slot], W2[e,h]) + eora)
// Grid: (hidden_dim, num_tokens, 1), TG: (32, 1, 1)
// ---------------------------------------------------------------------------
kernel void tensa_moe_q2_eora_down_f32(
    const device bf16_t* Inter [[buffer(0)]],
    const device uint* TopkIdx [[buffer(1)]],
    const device float* TopkW [[buffer(2)]],
    const device uchar* WQ2 [[buffer(3)]],
    const device half* WScales [[buffer(4)]],
    const device half* WZeros [[buffer(5)]],
    const device float* EoraTmp [[buffer(6)]],
    const device bf16_t* EoraB [[buffer(7)]],
    device float* OutF32 [[buffer(8)]],
    constant Q2EoraMoeParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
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
        uint e = TopkIdx[ulong(t) * p.top_k + slot];
        if (e >= p.num_experts) continue;
        float weight = TopkW[ulong(t) * p.top_k + slot];
        ulong row = ulong(e) * p.out_dim + h;

        const device bf16_t* x_row = Inter + (ulong(t) * p.top_k + slot) * p.in_dim;
        const device uchar* w_row = WQ2 + row * k_bytes;
        const device half* s_row = WScales + row * num_groups;
        const device half* z_row = WZeros + row * num_groups;

        float acc = 0.0f;
        for (uint kb = lane; kb < k_bytes; kb += 32u) {
            uint g = kb / gs_bytes;
            float sc = float(s_row[g]);
            float zp = float(z_row[g]);
            uchar packed = w_row[kb];
            uint k0 = kb << 2u;
            acc = fma(bf16_to_f32(x_row[k0]), fma(float(packed & 3u), sc, zp), acc);
            acc = fma(bf16_to_f32(x_row[k0 + 1u]), fma(float((packed >> 2u) & 3u), sc, zp), acc);
            acc = fma(bf16_to_f32(x_row[k0 + 2u]), fma(float((packed >> 4u) & 3u), sc, zp), acc);
            acc = fma(bf16_to_f32(x_row[k0 + 3u]), fma(float((packed >> 6u) & 3u), sc, zp), acc);
        }
        if (p.eora_rank > 0u) {
            const device float* t_row = EoraTmp + (ulong(t) * p.top_k + slot) * p.eora_rank;
            const device bf16_t* b_row = EoraB + row * p.eora_rank;
            for (uint ri = lane; ri < p.eora_rank; ri += 32u) {
                acc = fma(t_row[ri], bf16_to_f32(b_row[ri]), acc);
            }
        }
        total = fma(weight, simd_sum(acc), total);
    }
    if (lane == 0u) {
        OutF32[ulong(t) * p.out_dim + h] = total;
    }
}
