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
