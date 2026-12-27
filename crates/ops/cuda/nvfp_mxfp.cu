// Shared NVIDIA NVFP4 [1,16] + OCP MXFP8 [1,32] GEMV/MoE + SiTU-GLU / Softcap / QK L2-Clip
// & Log-Scale CUDA compute kernels for `tensa-ops` (`clade:DES-525`, `clade:RES-290`).
//
// Exact kernel-name & ABI parity with `crates/ops/shaders/nvfp_mxfp.metal`.

#include "common.cuh"

struct Nvfp4MatParams {
    uint M;
    uint N;
    uint K;
    float outer_scale;
};

struct Mxfp8MatParams {
    uint M;
    uint N;
    uint K;
    uint pad;
};

struct NvfpMoeParams {
    uint num_tokens;
    uint top_k;
    uint hidden_dim;
    uint inter_dim;
    float gate_softcap;
    float up_softcap;
    float outer_denom;
    uint num_experts;
};

struct SituGluParams {
    uint num_rows;
    uint inter_dim;
    float gate_beta;
    float up_beta;
};

struct SoftcapParams {
    uint count;
    float beta;
    uint pad0;
    uint pad1;
};

struct QkL2ClipLogScaleParams {
    uint num_tokens;
    uint n_heads;
    uint head_dim;
    uint has_scale;
    uint has_log_scale;
    float threshold;
    float eps;
    float log_floor;
    float log_alpha;
    uint pad;
};

__device__ __constant__ float kNvfpFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float nvfp_decode_fp4_nibble(uint nib) {
    return kNvfpFp4Lut[nib & 15u];
}

__device__ __forceinline__ float4 nvfp_decode_fp4_u16(ushort pk) {
    return make_float4(
        nvfp_decode_fp4_nibble(pk),
        nvfp_decode_fp4_nibble(pk >> 4),
        nvfp_decode_fp4_nibble(pk >> 8),
        nvfp_decode_fp4_nibble(pk >> 12)
    );
}

__device__ __forceinline__ float nvfp_decode_f8e4m3(uchar bits) {
    uint sign = (static_cast<uint>(bits >> 7)) << 31;
    uint exp = (bits >> 3) & 0x0Fu;
    uint mant = bits & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return __uint_as_float(sign | 0x7FC00000u); // OCP quiet NaN
    }
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return (sign != 0u) ? -v : v;
    }
    uint f32_exp = (exp + 120u) << 23;
    uint f32_mant = mant << 20;
    return __uint_as_float(sign | f32_exp | f32_mant);
}

__device__ __forceinline__ float4 nvfp_decode_fp8_u32(uint pk) {
    return make_float4(
        nvfp_decode_f8e4m3(static_cast<uchar>(pk & 255u)),
        nvfp_decode_f8e4m3(static_cast<uchar>((pk >> 8) & 255u)),
        nvfp_decode_f8e4m3(static_cast<uchar>((pk >> 16) & 255u)),
        nvfp_decode_f8e4m3(static_cast<uchar>(pk >> 24))
    );
}

__device__ __forceinline__ float nvfp_ue8m0_to_float(uchar e) {
    if (e == 0u) return __uint_as_float(0x00400000u);
    if (e == 255u) return __uint_as_float(0x7FC00000u);
    return __uint_as_float(static_cast<uint>(e) << 23);
}

__device__ __forceinline__ float nvfp_sub8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float nvfp_sub16_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float nvfp_softcap_f32(float x, float beta) {
    float z = x / beta;
    if (z > 20.0f) return beta;
    if (z < -20.0f) return -beta;
    return beta * tanhf(z);
}

__device__ __forceinline__ float nvfp_situ_f32(float x, float beta) {
    float sig = (x >= -80.0f) ? tensa_sigmoid_f32(x) : 0.0f;
    return nvfp_softcap_f32(x, beta) * sig;
}

__device__ __forceinline__ float nvfp4_simt_dot_row(
    const bf16_t* a_row,
    const ushort* w_row,
    const uchar* s_row,
    uint K,
    uint lane
) {
    float acc = 0.0f;
    uint num_blocks = K >> 4;
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        float sc = nvfp_decode_f8e4m3(s_row[blk]);
        uint k0 = blk << 4;
        const ushort* wp = w_row + (blk << 2);
        float4 w0 = nvfp_decode_fp4_u16(wp[0]);
        float4 w1 = nvfp_decode_fp4_u16(wp[1]);
        float4 w2 = nvfp_decode_fp4_u16(wp[2]);
        float4 w3 = nvfp_decode_fp4_u16(wp[3]);

        float4 a0 = bf16x4_to_f32x4(a_row + k0);
        float4 a1 = bf16x4_to_f32x4(a_row + k0 + 4u);
        float4 a2 = bf16x4_to_f32x4(a_row + k0 + 8u);
        float4 a3 = bf16x4_to_f32x4(a_row + k0 + 12u);

        float bdot = tensa_dot4(a0, w0) + tensa_dot4(a1, w1)
                   + tensa_dot4(a2, w2) + tensa_dot4(a3, w3);
        acc = fmaf(bdot, sc, acc);
    }
    return simd_sum(acc);
}

__device__ __forceinline__ float mxfp8_simt_dot_row(
    const bf16_t* a_row,
    const uint* w_row,
    const uchar* s_row,
    uint K,
    uint lane
) {
    float acc = 0.0f;
    uint num_blocks = K >> 5;
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        float sc = nvfp_ue8m0_to_float(s_row[blk]);
        uint k0 = blk << 5;
        float bdot = 0.0f;
        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
            float4 wv = nvfp_decode_fp8_u32(w_row[(blk << 3) + sub]);
            float4 av = bf16x4_to_f32x4(a_row + k0 + (sub << 2));
            bdot += tensa_dot4(av, wv);
        }
        acc = fmaf(bdot, sc, acc);
    }
    return simd_sum(acc);
}

TENSA_KERNEL nvfp4_simt_qmv_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* C,
    Nvfp4MatParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint n = tgid.x * 4u + sgitg;
    uint m = tgid.y;
    if (m >= p.M || n >= p.N) return;

    float total = nvfp4_simt_dot_row(
        A + static_cast<ulong>(m) * p.K,
        reinterpret_cast<const ushort*>(W + static_cast<ulong>(n) * (p.K >> 1)),
        WS + static_cast<ulong>(n) * (p.K >> 4),
        p.K,
        lane
    ) * p.outer_scale;
    if (lane == 0u) {
        C[static_cast<ulong>(m) * p.N + n] = total;
    }
}

TENSA_KERNEL nvfp4_simt_qmv_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Nvfp4MatParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint n = tgid.x * 4u + sgitg;
    uint m = tgid.y;
    if (m >= p.M || n >= p.N) return;

    float total = nvfp4_simt_dot_row(
        A + static_cast<ulong>(m) * p.K,
        reinterpret_cast<const ushort*>(W + static_cast<ulong>(n) * (p.K >> 1)),
        WS + static_cast<ulong>(n) * (p.K >> 4),
        p.K,
        lane
    ) * p.outer_scale;
    if (lane == 0u) {
        C[static_cast<ulong>(m) * p.N + n] = f32_to_bf16(total);
    }
}

TENSA_KERNEL mxfp8_simt_qmv_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* C,
    Mxfp8MatParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint n = tgid.x * 4u + sgitg;
    uint m = tgid.y;
    if (m >= p.M || n >= p.N) return;

    float total = mxfp8_simt_dot_row(
        A + static_cast<ulong>(m) * p.K,
        reinterpret_cast<const uint*>(W + static_cast<ulong>(n) * p.K),
        WS + static_cast<ulong>(n) * (p.K >> 5),
        p.K,
        lane
    );
    if (lane == 0u) {
        C[static_cast<ulong>(m) * p.N + n] = total;
    }
}

TENSA_KERNEL mxfp8_simt_qmv_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Mxfp8MatParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint n = tgid.x * 4u + sgitg;
    uint m = tgid.y;
    if (m >= p.M || n >= p.N) return;

    float total = mxfp8_simt_dot_row(
        A + static_cast<ulong>(m) * p.K,
        reinterpret_cast<const uint*>(W + static_cast<ulong>(n) * p.K),
        WS + static_cast<ulong>(n) * (p.K >> 5),
        p.K,
        lane
    );
    if (lane == 0u) {
        C[static_cast<ulong>(m) * p.N + n] = f32_to_bf16(total);
    }
}

TENSA_KERNEL nvfp4_moe_gate_up_situ_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W13,
    const uchar* WS13,
    const float* Amax,
    const uint* TopKIdx,
    bf16_t* Inter,
    NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint half_id = lane >> 4;
    uint h_lane = lane & 15u;
    uint inter_row = tgid.x * 8u + sgitg * 2u + half_id;
    uint pair_idx = tgid.y;
    if (pair_idx >= p.num_tokens * p.top_k) return;
    bool valid_row = inter_row < p.inter_dim;

    uint tok = pair_idx / p.top_k;
    uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (valid_row && h_lane == 0u) {
            Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(0.0f);
        }
        return;
    }
    float outer_scale = Amax[exp_id] / p.outer_denom;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (valid_row) {
        ulong row_w_bytes = static_cast<ulong>(p.hidden_dim >> 1);
        ulong row_s_bytes = static_cast<ulong>(p.hidden_dim >> 4);
        ulong exp_rows = static_cast<ulong>(p.inter_dim) * 2ull;
        ulong gate_row_idx = static_cast<ulong>(exp_id) * exp_rows + static_cast<ulong>(inter_row) * 2ull;
        ulong up_row_idx = gate_row_idx + 1ull;

        const bf16_t* x_row = X + static_cast<ulong>(tok) * p.hidden_dim;
        const ushort* wg_row = reinterpret_cast<const ushort*>(W13 + gate_row_idx * row_w_bytes);
        const uchar* sg_row = WS13 + gate_row_idx * row_s_bytes;
        const ushort* wu_row = reinterpret_cast<const ushort*>(W13 + up_row_idx * row_w_bytes);
        const uchar* su_row = WS13 + up_row_idx * row_s_bytes;

        uint num_blocks = p.hidden_dim >> 4;
        for (uint blk = h_lane; blk < num_blocks; blk += 16u) {
            uint k0 = blk << 4;
            float4 a0 = bf16x4_to_f32x4(x_row + k0);
            float4 a1 = bf16x4_to_f32x4(x_row + k0 + 4u);
            float4 a2 = bf16x4_to_f32x4(x_row + k0 + 8u);
            float4 a3 = bf16x4_to_f32x4(x_row + k0 + 12u);

            const ushort* wgp = wg_row + (blk << 2);
            float gdot = dot(a0, nvfp_decode_fp4_u16(wgp[0]))
                       + dot(a1, nvfp_decode_fp4_u16(wgp[1]))
                       + dot(a2, nvfp_decode_fp4_u16(wgp[2]))
                       + dot(a3, nvfp_decode_fp4_u16(wgp[3]));
            acc_g = fmaf(gdot, nvfp_decode_f8e4m3(sg_row[blk]), acc_g);

            const ushort* wup = wu_row + (blk << 2);
            float udot = dot(a0, nvfp_decode_fp4_u16(wup[0]))
                       + dot(a1, nvfp_decode_fp4_u16(wup[1]))
                       + dot(a2, nvfp_decode_fp4_u16(wup[2]))
                       + dot(a3, nvfp_decode_fp4_u16(wup[3]));
            acc_u = fmaf(udot, nvfp_decode_f8e4m3(su_row[blk]), acc_u);
        }
    }
    float gate_val = nvfp_sub16_sum(acc_g) * outer_scale;
    float up_val = nvfp_sub16_sum(acc_u) * outer_scale;

    if (valid_row && h_lane == 0u) {
        float act = nvfp_situ_f32(gate_val, p.gate_softcap) * nvfp_softcap_f32(up_val, p.up_softcap);
        Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(act);
    }
}

TENSA_KERNEL nvfp4_moe_down_combine_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uchar* W2,
    const uchar* WS2,
    const float* Amax,
    const uint* TopKIdx,
    const float* TopKW,
    float* Out,
    NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint out_row = tgid.x * 4u + sgitg;
    uint tok = tgid.y;
    if (out_row >= p.hidden_dim || tok >= p.num_tokens) return;

    uint sub = lane >> 3;
    uint sub_lane = lane & 7u;
    ulong row_w_bytes = static_cast<ulong>(p.inter_dim >> 1);
    ulong row_s_bytes = static_cast<ulong>(p.inter_dim >> 4);
    uint num_blocks = p.inter_dim >> 4;
    float acc = 0.0f;
    for (uint k = sub; k < p.top_k; k += 4u) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw_scale = (Amax[exp_id] / p.outer_denom) * TopKW[pair_idx];
        ulong w_row_idx = static_cast<ulong>(exp_id) * p.hidden_dim + out_row;
        const bf16_t* a_row = Inter + static_cast<ulong>(pair_idx) * p.inter_dim;
        const ushort* w_row = reinterpret_cast<const ushort*>(W2 + w_row_idx * row_w_bytes);
        const uchar* s_row = WS2 + w_row_idx * row_s_bytes;
        float k_acc = 0.0f;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            float sc = nvfp_decode_f8e4m3(s_row[blk]);
            uint k0 = blk << 4;
            const ushort* wp = w_row + (blk << 2);
            float bdot = dot(bf16x4_to_f32x4(a_row + k0),       nvfp_decode_fp4_u16(wp[0]))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 4u),  nvfp_decode_fp4_u16(wp[1]))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 8u),  nvfp_decode_fp4_u16(wp[2]))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 12u), nvfp_decode_fp4_u16(wp[3]));
            k_acc = fmaf(bdot, sc, k_acc);
        }
        acc = fmaf(k_acc, rw_scale, acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        Out[static_cast<ulong>(tok) * p.hidden_dim + out_row] = total;
    }
}

TENSA_KERNEL mxfp8_moe_gate_up_situ_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W13,
    const uchar* WS13,
    const uint* TopKIdx,
    bf16_t* Inter,
    NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint sub = lane >> 3;
    uint sub_lane = lane & 7u;
    uint inter_row = tgid.x * 16u + sgitg * 4u + sub;
    uint pair_idx = tgid.y;
    if (pair_idx >= p.num_tokens * p.top_k) return;
    bool valid_row = inter_row < p.inter_dim;

    uint tok = pair_idx / p.top_k;
    uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (valid_row && sub_lane == 0u) {
            Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(0.0f);
        }
        return;
    }

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (valid_row) {
        ulong row_w_bytes = static_cast<ulong>(p.hidden_dim);
        ulong row_s_bytes = static_cast<ulong>(p.hidden_dim >> 5);
        ulong exp_rows = static_cast<ulong>(p.inter_dim) * 2ull;
        ulong gate_row_idx = static_cast<ulong>(exp_id) * exp_rows + static_cast<ulong>(inter_row) * 2ull;
        ulong up_row_idx = gate_row_idx + 1ull;

        const bf16_t* x_row = X + static_cast<ulong>(tok) * p.hidden_dim;
        const uint* wg_row = reinterpret_cast<const uint*>(W13 + gate_row_idx * row_w_bytes);
        const uchar* sg_row = WS13 + gate_row_idx * row_s_bytes;
        const uint* wu_row = reinterpret_cast<const uint*>(W13 + up_row_idx * row_w_bytes);
        const uchar* su_row = WS13 + up_row_idx * row_s_bytes;

        uint num_blocks = p.hidden_dim >> 5;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            uint k0 = blk << 5;
            float4 a0 = bf16x4_to_f32x4(x_row + k0);
            float4 a1 = bf16x4_to_f32x4(x_row + k0 + 4u);
            float4 a2 = bf16x4_to_f32x4(x_row + k0 + 8u);
            float4 a3 = bf16x4_to_f32x4(x_row + k0 + 12u);
            float4 a4 = bf16x4_to_f32x4(x_row + k0 + 16u);
            float4 a5 = bf16x4_to_f32x4(x_row + k0 + 20u);
            float4 a6 = bf16x4_to_f32x4(x_row + k0 + 24u);
            float4 a7 = bf16x4_to_f32x4(x_row + k0 + 28u);

            const uint* wg = wg_row + (blk << 3);
            float gdot = dot(a0, nvfp_decode_fp8_u32(wg[0]))
                       + dot(a1, nvfp_decode_fp8_u32(wg[1]))
                       + dot(a2, nvfp_decode_fp8_u32(wg[2]))
                       + dot(a3, nvfp_decode_fp8_u32(wg[3]))
                       + dot(a4, nvfp_decode_fp8_u32(wg[4]))
                       + dot(a5, nvfp_decode_fp8_u32(wg[5]))
                       + dot(a6, nvfp_decode_fp8_u32(wg[6]))
                       + dot(a7, nvfp_decode_fp8_u32(wg[7]));
            acc_g = fmaf(gdot, nvfp_ue8m0_to_float(sg_row[blk]), acc_g);

            const uint* wu = wu_row + (blk << 3);
            float udot = dot(a0, nvfp_decode_fp8_u32(wu[0]))
                       + dot(a1, nvfp_decode_fp8_u32(wu[1]))
                       + dot(a2, nvfp_decode_fp8_u32(wu[2]))
                       + dot(a3, nvfp_decode_fp8_u32(wu[3]))
                       + dot(a4, nvfp_decode_fp8_u32(wu[4]))
                       + dot(a5, nvfp_decode_fp8_u32(wu[5]))
                       + dot(a6, nvfp_decode_fp8_u32(wu[6]))
                       + dot(a7, nvfp_decode_fp8_u32(wu[7]));
            acc_u = fmaf(udot, nvfp_ue8m0_to_float(su_row[blk]), acc_u);
        }
    }
    float gate_val = nvfp_sub8_sum(acc_g);
    float up_val = nvfp_sub8_sum(acc_u);

    if (valid_row && sub_lane == 0u) {
        float act = nvfp_situ_f32(gate_val, p.gate_softcap) * nvfp_softcap_f32(up_val, p.up_softcap);
        Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(act);
    }
}

TENSA_KERNEL mxfp8_moe_down_combine_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uchar* W2,
    const uchar* WS2,
    const uint* TopKIdx,
    const float* TopKW,
    float* Out,
    NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint out_row = tgid.x * 4u + sgitg;
    uint tok = tgid.y;
    if (out_row >= p.hidden_dim || tok >= p.num_tokens) return;

    uint sub = lane >> 3;
    uint sub_lane = lane & 7u;
    ulong row_w_bytes = static_cast<ulong>(p.inter_dim);
    ulong row_s_bytes = static_cast<ulong>(p.inter_dim >> 5);
    uint num_blocks = p.inter_dim >> 5;
    float acc = 0.0f;
    for (uint k = sub; k < p.top_k; k += 4u) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw = TopKW[pair_idx];
        ulong w_row_idx = static_cast<ulong>(exp_id) * p.hidden_dim + out_row;
        const bf16_t* a_row = Inter + static_cast<ulong>(pair_idx) * p.inter_dim;
        const uint* w_row = reinterpret_cast<const uint*>(W2 + w_row_idx * row_w_bytes);
        const uchar* s_row = WS2 + w_row_idx * row_s_bytes;
        float k_acc = 0.0f;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            float sc = nvfp_ue8m0_to_float(s_row[blk]);
            uint k0 = blk << 5;
            const uint* wp = w_row + (blk << 3);
            float bdot = dot(bf16x4_to_f32x4(a_row + k0),       nvfp_decode_fp8_u32(wp[0]))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 4u),  nvfp_decode_fp8_u32(wp[1]))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 8u),  nvfp_decode_fp8_u32(wp[2]))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 12u), nvfp_decode_fp8_u32(wp[3]))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 16u), nvfp_decode_fp8_u32(wp[4]))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 20u), nvfp_decode_fp8_u32(wp[5]))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 24u), nvfp_decode_fp8_u32(wp[6]))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 28u), nvfp_decode_fp8_u32(wp[7]));
            k_acc = fmaf(bdot, sc, k_acc);
        }
        acc = fmaf(k_acc, rw, acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        Out[static_cast<ulong>(tok) * p.hidden_dim + out_row] = total;
    }
}

TENSA_KERNEL situ_glu_f32(
    TENSA_GRID_PARAM,
    const float* GateUp,
    float* Out,
    SituGluParams p
) {
    uint3 gid = thread_position_in_grid();
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.inter_dim || row >= p.num_rows) return;
    ulong base = static_cast<ulong>(row) * p.inter_dim * 2ull;
    float g = GateUp[base + col];
    float u = GateUp[base + p.inter_dim + col];
    Out[static_cast<ulong>(row) * p.inter_dim + col] =
        nvfp_situ_f32(g, p.gate_beta) * nvfp_softcap_f32(u, p.up_beta);
}

TENSA_KERNEL situ_glu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* GateUp,
    bf16_t* Out,
    SituGluParams p
) {
    uint3 gid = thread_position_in_grid();
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.inter_dim || row >= p.num_rows) return;
    ulong base = static_cast<ulong>(row) * p.inter_dim * 2ull;
    float g = bf16_to_f32(GateUp[base + col]);
    float u = bf16_to_f32(GateUp[base + p.inter_dim + col]);
    float act = nvfp_situ_f32(g, p.gate_beta) * nvfp_softcap_f32(u, p.up_beta);
    Out[static_cast<ulong>(row) * p.inter_dim + col] = f32_to_bf16(act);
}

TENSA_KERNEL softcap_f32(
    TENSA_GRID_PARAM,
    const float* X,
    float* Y,
    SoftcapParams p
) {
    uint3 gid = thread_position_in_grid();
    if (gid.x >= p.count) return;
    Y[gid.x] = nvfp_softcap_f32(X[gid.x], p.beta);
}

TENSA_KERNEL softcap_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    bf16_t* Y,
    SoftcapParams p
) {
    uint3 gid = thread_position_in_grid();
    if (gid.x >= p.count) return;
    Y[gid.x] = f32_to_bf16(nvfp_softcap_f32(bf16_to_f32(X[gid.x]), p.beta));
}

TENSA_KERNEL qk_l2_clip_log_scale_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* Scale,
    const uint* PosIds,
    bf16_t* Y,
    QkL2ClipLogScaleParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.num_tokens) return;

    ulong base = (static_cast<ulong>(t) * p.n_heads + h) * p.head_dim;
    ulong s_base = static_cast<ulong>(h) * p.head_dim;
    float sum_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = bf16_to_f32(X[base + d]);
        if (p.has_scale != 0u) {
            v *= bf16_to_f32(Scale[s_base + d]);
        }
        sum_sq = fmaf(v, v, sum_sq);
    }
    float norm = sqrtf(simd_sum(sum_sq));
    float clip_mult = fminf(1.0f, p.threshold / (norm + p.eps));
    float tau = 1.0f;
    if (p.has_log_scale != 0u) {
        float ratio = fmaxf(1.0f, (static_cast<float>(PosIds[t]) + 1.0f) / p.log_floor);
        tau = 1.0f + p.log_alpha * logf(ratio);
    }
    float total_mult = clip_mult * tau;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = bf16_to_f32(X[base + d]);
        if (p.has_scale != 0u) {
            v *= bf16_to_f32(Scale[s_base + d]);
        }
        Y[base + d] = f32_to_bf16(v * total_mult);
    }
}

TENSA_KERNEL qk_l2_clip_log_scale_f32(
    TENSA_GRID_PARAM,
    const float* X,
    const float* Scale,
    const uint* PosIds,
    float* Y,
    QkL2ClipLogScaleParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.num_tokens) return;

    ulong base = (static_cast<ulong>(t) * p.n_heads + h) * p.head_dim;
    ulong s_base = static_cast<ulong>(h) * p.head_dim;
    float sum_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = X[base + d];
        if (p.has_scale != 0u) {
            v *= Scale[s_base + d];
        }
        sum_sq = fmaf(v, v, sum_sq);
    }
    float norm = sqrtf(simd_sum(sum_sq));
    float clip_mult = fminf(1.0f, p.threshold / (norm + p.eps));
    float tau = 1.0f;
    if (p.has_log_scale != 0u) {
        float ratio = fmaxf(1.0f, (static_cast<float>(PosIds[t]) + 1.0f) / p.log_floor);
        tau = 1.0f + p.log_alpha * logf(ratio);
    }
    float total_mult = clip_mult * tau;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = X[base + d];
        if (p.has_scale != 0u) {
            v *= Scale[s_base + d];
        }
        Y[base + d] = v * total_mult;
    }
}

// ============================================================================
// Multi-Token Expert-Grouped NVFP4 / MXFP8 Sparse MoE Kernels (T >= 2)
// ============================================================================

struct NvfpMoeTile {
    uint exp_id;
    uint cnt;
    uint p0;
    uint p1;
    uint p2;
    uint p3;
};

TENSA_KERNEL nvfp_moe_build_tiles_u32(
    TENSA_GRID_PARAM,
    const uint* TopKIdx,
    NvfpMoeTile* Tiles,
    uint* TileCount,
    NvfpMoeParams p
) {
    __shared__ uint tg_cnt[256];
    __shared__ uint tg_tile_off[256];
    __shared__ uint tg_cursor[256];
    uint tid = threadIdx.x;

    tg_cnt[tid] = 0u;
    tg_cnt[tid + 128u] = 0u;
    tg_cursor[tid] = 0u;
    tg_cursor[tid + 128u] = 0u;
    __syncthreads();

    uint pairs = p.num_tokens * p.top_k;
    for (uint pair = tid; pair < pairs; pair += 128u) {
        uint e = TopKIdx[pair];
        if (e < p.num_experts) {
            atomicAdd(&tg_cnt[e], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint running = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            tg_tile_off[e] = running;
            running += (tg_cnt[e] + 3u) >> 2;
        }
        TileCount[0] = running;
    }
    __syncthreads();

    for (uint pair = tid; pair < pairs; pair += 128u) {
        uint e = TopKIdx[pair];
        if (e >= p.num_experts) continue;
        uint slot = atomicAdd(&tg_cursor[e], 1u);
        uint tile_idx = tg_tile_off[e] + (slot >> 2);
        uint lane4 = slot & 3u;
        if (lane4 == 0u) {
            uint rem = tg_cnt[e] - (slot & ~3u);
            Tiles[tile_idx].exp_id = e;
            Tiles[tile_idx].cnt = (rem < 4u) ? rem : 4u;
            Tiles[tile_idx].p0 = pair;
        } else if (lane4 == 1u) {
            Tiles[tile_idx].p1 = pair;
        } else if (lane4 == 2u) {
            Tiles[tile_idx].p2 = pair;
        } else {
            Tiles[tile_idx].p3 = pair;
        }
    }
}

TENSA_KERNEL nvfp4_moe_gate_up_grouped_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W13,
    const uchar* WS13,
    const float* Amax,
    const NvfpMoeTile* Tiles,
    const uint* TileCount,
    bf16_t* Inter,
    NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    if (tgid.y >= TileCount[0]) return;
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint half_id = lane >> 4;
    uint h_lane = lane & 15u;
    uint inter_row = tgid.x * 8u + sgitg * 2u + half_id;
    bool valid_row = inter_row < p.inter_dim;

    NvfpMoeTile tile = Tiles[tgid.y];
    uint exp_id = tile.exp_id;
    uint cnt = tile.cnt;
    uint p0 = tile.p0;
    uint p1 = (cnt > 1u) ? tile.p1 : p0;
    uint p2 = (cnt > 2u) ? tile.p2 : p0;
    uint p3 = (cnt > 3u) ? tile.p3 : p0;
    float outer_scale = Amax[exp_id] / p.outer_denom;

    float g0 = 0.0f, u0 = 0.0f;
    float g1 = 0.0f, u1 = 0.0f;
    float g2 = 0.0f, u2 = 0.0f;
    float g3 = 0.0f, u3 = 0.0f;
    if (valid_row) {
        ulong row_w_bytes = static_cast<ulong>(p.hidden_dim >> 1);
        ulong row_s_bytes = static_cast<ulong>(p.hidden_dim >> 4);
        ulong exp_rows = static_cast<ulong>(p.inter_dim) * 2ull;
        ulong gate_row_idx = static_cast<ulong>(exp_id) * exp_rows + static_cast<ulong>(inter_row) * 2ull;
        ulong up_row_idx = gate_row_idx + 1ull;

        const ushort* wg_row = reinterpret_cast<const ushort*>(W13 + gate_row_idx * row_w_bytes);
        const uchar* sg_row = WS13 + gate_row_idx * row_s_bytes;
        const ushort* wu_row = reinterpret_cast<const ushort*>(W13 + up_row_idx * row_w_bytes);
        const uchar* su_row = WS13 + up_row_idx * row_s_bytes;

        const bf16_t* x0 = X + static_cast<ulong>(p0 / p.top_k) * p.hidden_dim;
        const bf16_t* x1 = X + static_cast<ulong>(p1 / p.top_k) * p.hidden_dim;
        const bf16_t* x2 = X + static_cast<ulong>(p2 / p.top_k) * p.hidden_dim;
        const bf16_t* x3 = X + static_cast<ulong>(p3 / p.top_k) * p.hidden_dim;

        uint num_blocks = p.hidden_dim >> 4;
        for (uint blk = h_lane; blk < num_blocks; blk += 16u) {
            uint k0 = blk << 4;
            const ushort* wgp = wg_row + (blk << 2);
            float sg = nvfp_decode_f8e4m3(sg_row[blk]);
            float4 wg0 = nvfp_decode_fp4_u16(wgp[0]);
            float4 wg1 = nvfp_decode_fp4_u16(wgp[1]);
            float4 wg2 = nvfp_decode_fp4_u16(wgp[2]);
            float4 wg3 = nvfp_decode_fp4_u16(wgp[3]);

            const ushort* wup = wu_row + (blk << 2);
            float su = nvfp_decode_f8e4m3(su_row[blk]);
            float4 wu0 = nvfp_decode_fp4_u16(wup[0]);
            float4 wu1 = nvfp_decode_fp4_u16(wup[1]);
            float4 wu2 = nvfp_decode_fp4_u16(wup[2]);
            float4 wu3 = nvfp_decode_fp4_u16(wup[3]);

            float4 a0 = bf16x4_to_f32x4(x0 + k0);
            float4 a1 = bf16x4_to_f32x4(x0 + k0 + 4u);
            float4 a2 = bf16x4_to_f32x4(x0 + k0 + 8u);
            float4 a3 = bf16x4_to_f32x4(x0 + k0 + 12u);
            g0 = fmaf(dot(a0, wg0) + dot(a1, wg1) + dot(a2, wg2) + dot(a3, wg3), sg, g0);
            u0 = fmaf(dot(a0, wu0) + dot(a1, wu1) + dot(a2, wu2) + dot(a3, wu3), su, u0);

            if (cnt > 1u) {
                float4 b0 = bf16x4_to_f32x4(x1 + k0);
                float4 b1 = bf16x4_to_f32x4(x1 + k0 + 4u);
                float4 b2 = bf16x4_to_f32x4(x1 + k0 + 8u);
                float4 b3 = bf16x4_to_f32x4(x1 + k0 + 12u);
                g1 = fmaf(dot(b0, wg0) + dot(b1, wg1) + dot(b2, wg2) + dot(b3, wg3), sg, g1);
                u1 = fmaf(dot(b0, wu0) + dot(b1, wu1) + dot(b2, wu2) + dot(b3, wu3), su, u1);
            }
            if (cnt > 2u) {
                float4 c0 = bf16x4_to_f32x4(x2 + k0);
                float4 c1 = bf16x4_to_f32x4(x2 + k0 + 4u);
                float4 c2 = bf16x4_to_f32x4(x2 + k0 + 8u);
                float4 c3 = bf16x4_to_f32x4(x2 + k0 + 12u);
                g2 = fmaf(dot(c0, wg0) + dot(c1, wg1) + dot(c2, wg2) + dot(c3, wg3), sg, g2);
                u2 = fmaf(dot(c0, wu0) + dot(c1, wu1) + dot(c2, wu2) + dot(c3, wu3), su, u2);
            }
            if (cnt > 3u) {
                float4 d0 = bf16x4_to_f32x4(x3 + k0);
                float4 d1 = bf16x4_to_f32x4(x3 + k0 + 4u);
                float4 d2 = bf16x4_to_f32x4(x3 + k0 + 8u);
                float4 d3 = bf16x4_to_f32x4(x3 + k0 + 12u);
                g3 = fmaf(dot(d0, wg0) + dot(d1, wg1) + dot(d2, wg2) + dot(d3, wg3), sg, g3);
                u3 = fmaf(dot(d0, wu0) + dot(d1, wu1) + dot(d2, wu2) + dot(d3, wu3), su, u3);
            }
        }
    }

    float sg0 = nvfp_sub16_sum(g0) * outer_scale;
    float su0 = nvfp_sub16_sum(u0) * outer_scale;
    if (valid_row && h_lane == 0u) {
        Inter[static_cast<ulong>(p0) * p.inter_dim + inter_row] =
            f32_to_bf16(nvfp_situ_f32(sg0, p.gate_softcap) * nvfp_softcap_f32(su0, p.up_softcap));
    }
    if (cnt > 1u) {
        float sg1 = nvfp_sub16_sum(g1) * outer_scale;
        float su1 = nvfp_sub16_sum(u1) * outer_scale;
        if (valid_row && h_lane == 0u) {
            Inter[static_cast<ulong>(p1) * p.inter_dim + inter_row] =
                f32_to_bf16(nvfp_situ_f32(sg1, p.gate_softcap) * nvfp_softcap_f32(su1, p.up_softcap));
        }
    }
    if (cnt > 2u) {
        float sg2 = nvfp_sub16_sum(g2) * outer_scale;
        float su2 = nvfp_sub16_sum(u2) * outer_scale;
        if (valid_row && h_lane == 0u) {
            Inter[static_cast<ulong>(p2) * p.inter_dim + inter_row] =
                f32_to_bf16(nvfp_situ_f32(sg2, p.gate_softcap) * nvfp_softcap_f32(su2, p.up_softcap));
        }
    }
    if (cnt > 3u) {
        float sg3 = nvfp_sub16_sum(g3) * outer_scale;
        float su3 = nvfp_sub16_sum(u3) * outer_scale;
        if (valid_row && h_lane == 0u) {
            Inter[static_cast<ulong>(p3) * p.inter_dim + inter_row] =
                f32_to_bf16(nvfp_situ_f32(sg3, p.gate_softcap) * nvfp_softcap_f32(su3, p.up_softcap));
        }
    }
}

TENSA_KERNEL nvfp4_moe_down_grouped_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uchar* W2,
    const uchar* WS2,
    const float* Amax,
    const float* TopKW,
    const NvfpMoeTile* Tiles,
    const uint* TileCount,
    float* PartialOut,
    NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    if (tgid.y >= TileCount[0]) return;
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint sub = lane >> 3;
    uint sub_lane = lane & 7u;
    uint out_row = tgid.x * 16u + sgitg * 4u + sub;
    bool valid_row = out_row < p.hidden_dim;

    NvfpMoeTile tile = Tiles[tgid.y];
    uint exp_id = tile.exp_id;
    uint cnt = tile.cnt;
    uint p0 = tile.p0;
    uint p1 = (cnt > 1u) ? tile.p1 : p0;
    uint p2 = (cnt > 2u) ? tile.p2 : p0;
    uint p3 = (cnt > 3u) ? tile.p3 : p0;
    float outer_scale = Amax[exp_id] / p.outer_denom;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    if (valid_row) {
        ulong row_w_bytes = static_cast<ulong>(p.inter_dim >> 1);
        ulong row_s_bytes = static_cast<ulong>(p.inter_dim >> 4);
        ulong w_row_idx = static_cast<ulong>(exp_id) * p.hidden_dim + out_row;
        const ushort* w_row = reinterpret_cast<const ushort*>(W2 + w_row_idx * row_w_bytes);
        const uchar* s_row = WS2 + w_row_idx * row_s_bytes;

        const bf16_t* i0 = Inter + static_cast<ulong>(p0) * p.inter_dim;
        const bf16_t* i1 = Inter + static_cast<ulong>(p1) * p.inter_dim;
        const bf16_t* i2 = Inter + static_cast<ulong>(p2) * p.inter_dim;
        const bf16_t* i3 = Inter + static_cast<ulong>(p3) * p.inter_dim;

        uint num_blocks = p.inter_dim >> 4;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            float sc = nvfp_decode_f8e4m3(s_row[blk]);
            uint k0 = blk << 4;
            const ushort* wp = w_row + (blk << 2);
            float4 w0 = nvfp_decode_fp4_u16(wp[0]);
            float4 w1 = nvfp_decode_fp4_u16(wp[1]);
            float4 w2 = nvfp_decode_fp4_u16(wp[2]);
            float4 w3 = nvfp_decode_fp4_u16(wp[3]);

            c0 = fmaf(dot(bf16x4_to_f32x4(i0 + k0), w0) + dot(bf16x4_to_f32x4(i0 + k0 + 4u), w1)
                    + dot(bf16x4_to_f32x4(i0 + k0 + 8u), w2) + dot(bf16x4_to_f32x4(i0 + k0 + 12u), w3), sc, c0);
            if (cnt > 1u) {
                c1 = fmaf(dot(bf16x4_to_f32x4(i1 + k0), w0) + dot(bf16x4_to_f32x4(i1 + k0 + 4u), w1)
                        + dot(bf16x4_to_f32x4(i1 + k0 + 8u), w2) + dot(bf16x4_to_f32x4(i1 + k0 + 12u), w3), sc, c1);
            }
            if (cnt > 2u) {
                c2 = fmaf(dot(bf16x4_to_f32x4(i2 + k0), w0) + dot(bf16x4_to_f32x4(i2 + k0 + 4u), w1)
                        + dot(bf16x4_to_f32x4(i2 + k0 + 8u), w2) + dot(bf16x4_to_f32x4(i2 + k0 + 12u), w3), sc, c2);
            }
            if (cnt > 3u) {
                c3 = fmaf(dot(bf16x4_to_f32x4(i3 + k0), w0) + dot(bf16x4_to_f32x4(i3 + k0 + 4u), w1)
                        + dot(bf16x4_to_f32x4(i3 + k0 + 8u), w2) + dot(bf16x4_to_f32x4(i3 + k0 + 12u), w3), sc, c3);
            }
        }
    }

    float r0 = nvfp_sub8_sum(c0);
    if (valid_row && sub_lane == 0u) {
        PartialOut[static_cast<ulong>(p0) * p.hidden_dim + out_row] = r0 * (outer_scale * TopKW[p0]);
    }
    if (cnt > 1u) {
        float r1 = nvfp_sub8_sum(c1);
        if (valid_row && sub_lane == 0u) {
            PartialOut[static_cast<ulong>(p1) * p.hidden_dim + out_row] = r1 * (outer_scale * TopKW[p1]);
        }
    }
    if (cnt > 2u) {
        float r2 = nvfp_sub8_sum(c2);
        if (valid_row && sub_lane == 0u) {
            PartialOut[static_cast<ulong>(p2) * p.hidden_dim + out_row] = r2 * (outer_scale * TopKW[p2]);
        }
    }
    if (cnt > 3u) {
        float r3 = nvfp_sub8_sum(c3);
        if (valid_row && sub_lane == 0u) {
            PartialOut[static_cast<ulong>(p3) * p.hidden_dim + out_row] = r3 * (outer_scale * TopKW[p3]);
        }
    }
}

TENSA_KERNEL mxfp8_moe_gate_up_grouped_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W13,
    const uchar* WS13,
    const NvfpMoeTile* Tiles,
    const uint* TileCount,
    bf16_t* Inter,
    NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    if (tgid.y >= TileCount[0]) return;
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint sub = lane >> 3;
    uint sub_lane = lane & 7u;
    uint inter_row = tgid.x * 16u + sgitg * 4u + sub;
    bool valid_row = inter_row < p.inter_dim;

    NvfpMoeTile tile = Tiles[tgid.y];
    uint exp_id = tile.exp_id;
    uint cnt = tile.cnt;
    uint p0 = tile.p0;
    uint p1 = (cnt > 1u) ? tile.p1 : p0;
    uint p2 = (cnt > 2u) ? tile.p2 : p0;
    uint p3 = (cnt > 3u) ? tile.p3 : p0;

    float g0 = 0.0f, u0 = 0.0f;
    float g1 = 0.0f, u1 = 0.0f;
    float g2 = 0.0f, u2 = 0.0f;
    float g3 = 0.0f, u3 = 0.0f;
    if (valid_row) {
        ulong row_w_bytes = static_cast<ulong>(p.hidden_dim);
        ulong row_s_bytes = static_cast<ulong>(p.hidden_dim >> 5);
        ulong exp_rows = static_cast<ulong>(p.inter_dim) * 2ull;
        ulong gate_row_idx = static_cast<ulong>(exp_id) * exp_rows + static_cast<ulong>(inter_row) * 2ull;
        ulong up_row_idx = gate_row_idx + 1ull;

        const uint* wg_row = reinterpret_cast<const uint*>(W13 + gate_row_idx * row_w_bytes);
        const uchar* sg_row = WS13 + gate_row_idx * row_s_bytes;
        const uint* wu_row = reinterpret_cast<const uint*>(W13 + up_row_idx * row_w_bytes);
        const uchar* su_row = WS13 + up_row_idx * row_s_bytes;

        const bf16_t* x0 = X + static_cast<ulong>(p0 / p.top_k) * p.hidden_dim;
        const bf16_t* x1 = X + static_cast<ulong>(p1 / p.top_k) * p.hidden_dim;
        const bf16_t* x2 = X + static_cast<ulong>(p2 / p.top_k) * p.hidden_dim;
        const bf16_t* x3 = X + static_cast<ulong>(p3 / p.top_k) * p.hidden_dim;

        uint num_blocks = p.hidden_dim >> 5;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            uint k0 = blk << 5;
            float sg = nvfp_ue8m0_to_float(sg_row[blk]);
            const uint* wg = wg_row + (blk << 3);
            float4 fg0 = nvfp_decode_fp8_u32(wg[0]);
            float4 fg1 = nvfp_decode_fp8_u32(wg[1]);
            float4 fg2 = nvfp_decode_fp8_u32(wg[2]);
            float4 fg3 = nvfp_decode_fp8_u32(wg[3]);
            float4 fg4 = nvfp_decode_fp8_u32(wg[4]);
            float4 fg5 = nvfp_decode_fp8_u32(wg[5]);
            float4 fg6 = nvfp_decode_fp8_u32(wg[6]);
            float4 fg7 = nvfp_decode_fp8_u32(wg[7]);

            float su = nvfp_ue8m0_to_float(su_row[blk]);
            const uint* wu = wu_row + (blk << 3);
            float4 fu0 = nvfp_decode_fp8_u32(wu[0]);
            float4 fu1 = nvfp_decode_fp8_u32(wu[1]);
            float4 fu2 = nvfp_decode_fp8_u32(wu[2]);
            float4 fu3 = nvfp_decode_fp8_u32(wu[3]);
            float4 fu4 = nvfp_decode_fp8_u32(wu[4]);
            float4 fu5 = nvfp_decode_fp8_u32(wu[5]);
            float4 fu6 = nvfp_decode_fp8_u32(wu[6]);
            float4 fu7 = nvfp_decode_fp8_u32(wu[7]);

            float4 a0 = bf16x4_to_f32x4(x0 + k0);
            float4 a1 = bf16x4_to_f32x4(x0 + k0 + 4u);
            float4 a2 = bf16x4_to_f32x4(x0 + k0 + 8u);
            float4 a3 = bf16x4_to_f32x4(x0 + k0 + 12u);
            float4 a4 = bf16x4_to_f32x4(x0 + k0 + 16u);
            float4 a5 = bf16x4_to_f32x4(x0 + k0 + 20u);
            float4 a6 = bf16x4_to_f32x4(x0 + k0 + 24u);
            float4 a7 = bf16x4_to_f32x4(x0 + k0 + 28u);
            g0 = fmaf(dot(a0, fg0) + dot(a1, fg1) + dot(a2, fg2) + dot(a3, fg3)
                    + dot(a4, fg4) + dot(a5, fg5) + dot(a6, fg6) + dot(a7, fg7), sg, g0);
            u0 = fmaf(dot(a0, fu0) + dot(a1, fu1) + dot(a2, fu2) + dot(a3, fu3)
                    + dot(a4, fu4) + dot(a5, fu5) + dot(a6, fu6) + dot(a7, fu7), su, u0);

            if (cnt > 1u) {
                float4 b0 = bf16x4_to_f32x4(x1 + k0);
                float4 b1 = bf16x4_to_f32x4(x1 + k0 + 4u);
                float4 b2 = bf16x4_to_f32x4(x1 + k0 + 8u);
                float4 b3 = bf16x4_to_f32x4(x1 + k0 + 12u);
                float4 b4 = bf16x4_to_f32x4(x1 + k0 + 16u);
                float4 b5 = bf16x4_to_f32x4(x1 + k0 + 20u);
                float4 b6 = bf16x4_to_f32x4(x1 + k0 + 24u);
                float4 b7 = bf16x4_to_f32x4(x1 + k0 + 28u);
                g1 = fmaf(dot(b0, fg0) + dot(b1, fg1) + dot(b2, fg2) + dot(b3, fg3)
                        + dot(b4, fg4) + dot(b5, fg5) + dot(b6, fg6) + dot(b7, fg7), sg, g1);
                u1 = fmaf(dot(b0, fu0) + dot(b1, fu1) + dot(b2, fu2) + dot(b3, fu3)
                        + dot(b4, fu4) + dot(b5, fu5) + dot(b6, fu6) + dot(b7, fu7), su, u1);
            }
            if (cnt > 2u) {
                float4 c0 = bf16x4_to_f32x4(x2 + k0);
                float4 c1 = bf16x4_to_f32x4(x2 + k0 + 4u);
                float4 c2 = bf16x4_to_f32x4(x2 + k0 + 8u);
                float4 c3 = bf16x4_to_f32x4(x2 + k0 + 12u);
                float4 c4 = bf16x4_to_f32x4(x2 + k0 + 16u);
                float4 c5 = bf16x4_to_f32x4(x2 + k0 + 20u);
                float4 c6 = bf16x4_to_f32x4(x2 + k0 + 24u);
                float4 c7 = bf16x4_to_f32x4(x2 + k0 + 28u);
                g2 = fmaf(dot(c0, fg0) + dot(c1, fg1) + dot(c2, fg2) + dot(c3, fg3)
                        + dot(c4, fg4) + dot(c5, fg5) + dot(c6, fg6) + dot(c7, fg7), sg, g2);
                u2 = fmaf(dot(c0, fu0) + dot(c1, fu1) + dot(c2, fu2) + dot(c3, fu3)
                        + dot(c4, fu4) + dot(c5, fu5) + dot(c6, fu6) + dot(c7, fu7), su, u2);
            }
            if (cnt > 3u) {
                float4 d0 = bf16x4_to_f32x4(x3 + k0);
                float4 d1 = bf16x4_to_f32x4(x3 + k0 + 4u);
                float4 d2 = bf16x4_to_f32x4(x3 + k0 + 8u);
                float4 d3 = bf16x4_to_f32x4(x3 + k0 + 12u);
                float4 d4 = bf16x4_to_f32x4(x3 + k0 + 16u);
                float4 d5 = bf16x4_to_f32x4(x3 + k0 + 20u);
                float4 d6 = bf16x4_to_f32x4(x3 + k0 + 24u);
                float4 d7 = bf16x4_to_f32x4(x3 + k0 + 28u);
                g3 = fmaf(dot(d0, fg0) + dot(d1, fg1) + dot(d2, fg2) + dot(d3, fg3)
                        + dot(d4, fg4) + dot(d5, fg5) + dot(d6, fg6) + dot(d7, fg7), sg, g3);
                u3 = fmaf(dot(d0, fu0) + dot(d1, fu1) + dot(d2, fu2) + dot(d3, fu3)
                        + dot(d4, fu4) + dot(d5, fu5) + dot(d6, fu6) + dot(d7, fu7), su, u3);
            }
        }
    }

    float sg0 = nvfp_sub8_sum(g0);
    float su0 = nvfp_sub8_sum(u0);
    if (valid_row && sub_lane == 0u) {
        Inter[static_cast<ulong>(p0) * p.inter_dim + inter_row] =
            f32_to_bf16(nvfp_situ_f32(sg0, p.gate_softcap) * nvfp_softcap_f32(su0, p.up_softcap));
    }
    if (cnt > 1u) {
        float sg1 = nvfp_sub8_sum(g1);
        float su1 = nvfp_sub8_sum(u1);
        if (valid_row && sub_lane == 0u) {
            Inter[static_cast<ulong>(p1) * p.inter_dim + inter_row] =
                f32_to_bf16(nvfp_situ_f32(sg1, p.gate_softcap) * nvfp_softcap_f32(su1, p.up_softcap));
        }
    }
    if (cnt > 2u) {
        float sg2 = nvfp_sub8_sum(g2);
        float su2 = nvfp_sub8_sum(u2);
        if (valid_row && sub_lane == 0u) {
            Inter[static_cast<ulong>(p2) * p.inter_dim + inter_row] =
                f32_to_bf16(nvfp_situ_f32(sg2, p.gate_softcap) * nvfp_softcap_f32(su2, p.up_softcap));
        }
    }
    if (cnt > 3u) {
        float sg3 = nvfp_sub8_sum(g3);
        float su3 = nvfp_sub8_sum(u3);
        if (valid_row && sub_lane == 0u) {
            Inter[static_cast<ulong>(p3) * p.inter_dim + inter_row] =
                f32_to_bf16(nvfp_situ_f32(sg3, p.gate_softcap) * nvfp_softcap_f32(su3, p.up_softcap));
        }
    }
}

TENSA_KERNEL mxfp8_moe_down_grouped_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uchar* W2,
    const uchar* WS2,
    const float* TopKW,
    const NvfpMoeTile* Tiles,
    const uint* TileCount,
    float* PartialOut,
    NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    if (tgid.y >= TileCount[0]) return;
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint sub = lane >> 3;
    uint sub_lane = lane & 7u;
    uint out_row = tgid.x * 16u + sgitg * 4u + sub;
    bool valid_row = out_row < p.hidden_dim;

    NvfpMoeTile tile = Tiles[tgid.y];
    uint exp_id = tile.exp_id;
    uint cnt = tile.cnt;
    uint p0 = tile.p0;
    uint p1 = (cnt > 1u) ? tile.p1 : p0;
    uint p2 = (cnt > 2u) ? tile.p2 : p0;
    uint p3 = (cnt > 3u) ? tile.p3 : p0;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    if (valid_row) {
        ulong row_w_bytes = static_cast<ulong>(p.inter_dim);
        ulong row_s_bytes = static_cast<ulong>(p.inter_dim >> 5);
        ulong w_row_idx = static_cast<ulong>(exp_id) * p.hidden_dim + out_row;
        const uint* w_row = reinterpret_cast<const uint*>(W2 + w_row_idx * row_w_bytes);
        const uchar* s_row = WS2 + w_row_idx * row_s_bytes;

        const bf16_t* i0 = Inter + static_cast<ulong>(p0) * p.inter_dim;
        const bf16_t* i1 = Inter + static_cast<ulong>(p1) * p.inter_dim;
        const bf16_t* i2 = Inter + static_cast<ulong>(p2) * p.inter_dim;
        const bf16_t* i3 = Inter + static_cast<ulong>(p3) * p.inter_dim;

        uint num_blocks = p.inter_dim >> 5;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            float sc = nvfp_ue8m0_to_float(s_row[blk]);
            uint k0 = blk << 5;
            const uint* wp = w_row + (blk << 3);
            float4 w0 = nvfp_decode_fp8_u32(wp[0]);
            float4 w1 = nvfp_decode_fp8_u32(wp[1]);
            float4 w2 = nvfp_decode_fp8_u32(wp[2]);
            float4 w3 = nvfp_decode_fp8_u32(wp[3]);
            float4 w4 = nvfp_decode_fp8_u32(wp[4]);
            float4 w5 = nvfp_decode_fp8_u32(wp[5]);
            float4 w6 = nvfp_decode_fp8_u32(wp[6]);
            float4 w7 = nvfp_decode_fp8_u32(wp[7]);

            c0 = fmaf(dot(bf16x4_to_f32x4(i0 + k0), w0) + dot(bf16x4_to_f32x4(i0 + k0 + 4u), w1)
                    + dot(bf16x4_to_f32x4(i0 + k0 + 8u), w2) + dot(bf16x4_to_f32x4(i0 + k0 + 12u), w3)
                    + dot(bf16x4_to_f32x4(i0 + k0 + 16u), w4) + dot(bf16x4_to_f32x4(i0 + k0 + 20u), w5)
                    + dot(bf16x4_to_f32x4(i0 + k0 + 24u), w6) + dot(bf16x4_to_f32x4(i0 + k0 + 28u), w7), sc, c0);
            if (cnt > 1u) {
                c1 = fmaf(dot(bf16x4_to_f32x4(i1 + k0), w0) + dot(bf16x4_to_f32x4(i1 + k0 + 4u), w1)
                        + dot(bf16x4_to_f32x4(i1 + k0 + 8u), w2) + dot(bf16x4_to_f32x4(i1 + k0 + 12u), w3)
                        + dot(bf16x4_to_f32x4(i1 + k0 + 16u), w4) + dot(bf16x4_to_f32x4(i1 + k0 + 20u), w5)
                        + dot(bf16x4_to_f32x4(i1 + k0 + 24u), w6) + dot(bf16x4_to_f32x4(i1 + k0 + 28u), w7), sc, c1);
            }
            if (cnt > 2u) {
                c2 = fmaf(dot(bf16x4_to_f32x4(i2 + k0), w0) + dot(bf16x4_to_f32x4(i2 + k0 + 4u), w1)
                        + dot(bf16x4_to_f32x4(i2 + k0 + 8u), w2) + dot(bf16x4_to_f32x4(i2 + k0 + 12u), w3)
                        + dot(bf16x4_to_f32x4(i2 + k0 + 16u), w4) + dot(bf16x4_to_f32x4(i2 + k0 + 20u), w5)
                        + dot(bf16x4_to_f32x4(i2 + k0 + 24u), w6) + dot(bf16x4_to_f32x4(i2 + k0 + 28u), w7), sc, c2);
            }
            if (cnt > 3u) {
                c3 = fmaf(dot(bf16x4_to_f32x4(i3 + k0), w0) + dot(bf16x4_to_f32x4(i3 + k0 + 4u), w1)
                        + dot(bf16x4_to_f32x4(i3 + k0 + 8u), w2) + dot(bf16x4_to_f32x4(i3 + k0 + 12u), w3)
                        + dot(bf16x4_to_f32x4(i3 + k0 + 16u), w4) + dot(bf16x4_to_f32x4(i3 + k0 + 20u), w5)
                        + dot(bf16x4_to_f32x4(i3 + k0 + 24u), w6) + dot(bf16x4_to_f32x4(i3 + k0 + 28u), w7), sc, c3);
            }
        }
    }

    float r0 = nvfp_sub8_sum(c0);
    if (valid_row && sub_lane == 0u) {
        PartialOut[static_cast<ulong>(p0) * p.hidden_dim + out_row] = r0 * TopKW[p0];
    }
    if (cnt > 1u) {
        float r1 = nvfp_sub8_sum(c1);
        if (valid_row && sub_lane == 0u) {
            PartialOut[static_cast<ulong>(p1) * p.hidden_dim + out_row] = r1 * TopKW[p1];
        }
    }
    if (cnt > 2u) {
        float r2 = nvfp_sub8_sum(c2);
        if (valid_row && sub_lane == 0u) {
            PartialOut[static_cast<ulong>(p2) * p.hidden_dim + out_row] = r2 * TopKW[p2];
        }
    }
    if (cnt > 3u) {
        float r3 = nvfp_sub8_sum(c3);
        if (valid_row && sub_lane == 0u) {
            PartialOut[static_cast<ulong>(p3) * p.hidden_dim + out_row] = r3 * TopKW[p3];
        }
    }
}

TENSA_KERNEL nvfp_moe_reduce_pairs_f32(
    TENSA_GRID_PARAM,
    const float* PartialOut,
    const uint* TopKIdx,
    float* Out,
    NvfpMoeParams p
) {
    uint3 gid = thread_position_in_grid();
    uint col = gid.x;
    uint tok = gid.y;
    if (col >= p.hidden_dim || tok >= p.num_tokens) return;
    float acc = 0.0f;
    uint base_pair = tok * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint pair_idx = base_pair + k;
        if (TopKIdx[pair_idx] < p.num_experts) {
            acc += PartialOut[static_cast<ulong>(pair_idx) * p.hidden_dim + col];
        }
    }
    Out[static_cast<ulong>(tok) * p.hidden_dim + col] = acc;
}
