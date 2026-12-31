// Shared NVIDIA CUDA BF16 / FP32 training backward & optimizer kernels for `tensa-ops`
// (`clade:DES-466`, Phase 1).
//
// 1:1 ABI and mathematical parity with `crates/ops/shaders/train_bf16.metal`.

#include "common.cuh"

struct GemmTrainParams {
    uint m;
    uint k;
    uint n;
    float alpha;
    float beta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct RmsNormBwdParams {
    uint s;
    uint d;
    uint has_weight;
    float eps;
    float beta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct RopeBwdParams {
    uint s;
    uint heads;
    uint head_dim;
    uint _pad;
};

struct GatedSplitBwdParams {
    uint m;
    uint inter;
    uint _pad0;
    uint _pad1;
};

struct SdpaBwdParams {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint mask_mode;
    uint split_or_window;
    uint accumulate_kv;
    float scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct ReadoutCeBwdParams {
    uint rows;
    uint vocab;
    uint mode;
    float softcap;
    float temperature;
    float emd_weight;
    uint _pad0;
    uint _pad1;
};

struct AdamWStepParams {
    uint count;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    float grad_scale;
    float bc1;
    float bc2;
    uint zero_grad;
    uint sync_bf16;
    uint _pad;
};

struct QuantTrainParams {
    uint m;
    uint n;
    uint k;
    uint group_size;
    float alpha;
    float beta;
    uint _pad0;
    uint _pad1;
};

struct CceTileParams {
    uint rows;
    uint chunk_v;
    uint v_offset;
    uint mode;
    float softcap;
    float temperature;
    uint is_first;
    uint _pad;
    float log_z_target;
    float log_z_scale;
    float label_smoothing;
    uint total_vocab;
};

struct SdpaFwdParams {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint q_pos_offset;
    float scale;
    uint _pad;
};

struct SdpaVarlenParams {
    uint total_tokens;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint num_seqs;
    uint max_seqlen;
    float scale;
    uint accumulate_kv;
};

struct SampleTopKTopPParams {
    uint batch;
    uint vocab;
    uint top_k;
    uint _pad0;
    float temperature;
    float top_p;
    uint _pad1;
    uint _pad2;
};

struct CopyRowsParams {
    uint rows;
    uint cols;
    uint src_row_off;
    uint dst_row_off;
};

// ============================================================================
// 1. General-Transpose BF16 GEMM (`NN` for dX, `TN -> F32` for dA / dB)
// ============================================================================

TENSA_KERNEL bf16_gemm_nn(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* y,
    const GemmTrainParams p
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 16u;
    __shared__ float sA[BM][BK + 1u];
    __shared__ float sB[BK][BN + 1u];

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    const uint tr = threadIdx.y;
    const uint tc = threadIdx.x;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        for (uint dr = 0u; dr < 2u; ++dr) {
            uint lr = tr * 2u + dr;
            uint gr = row0 + lr;
            uint gk = k0 + tc;
            sA[lr][tc] = (gr < p.m && gk < p.k)
                ? bf16_to_f32(__ldg(a + static_cast<ulong>(gr) * p.k + gk))
                : 0.0f;
        }
        for (uint dc = 0u; dc < 2u; ++dc) {
            uint lc = tc * 2u + dc;
            uint gk = k0 + tr;
            uint gc = col0 + lc;
            sB[tr][lc] = (gk < p.k && gc < p.n)
                ? bf16_to_f32(__ldg(b + static_cast<ulong>(gk) * p.n + gc))
                : 0.0f;
        }
        __syncthreads();

        uint r0 = tr * 2u;
        uint c0 = tc * 2u;
#pragma unroll
        for (uint kk = 0u; kk < BK; ++kk) {
            float a0 = sA[r0][kk];
            float a1 = sA[r0 + 1u][kk];
            float b0 = sB[kk][c0];
            float b1 = sB[kk][c0 + 1u];
            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
        }
        __syncthreads();
    }

    float vals[2][2] = {{c00, c01}, {c10, c11}};
    for (uint dr = 0u; dr < 2u; ++dr) {
        uint gr = row0 + tr * 2u + dr;
        if (gr >= p.m) continue;
        for (uint dc = 0u; dc < 2u; ++dc) {
            uint gc = col0 + tc * 2u + dc;
            if (gc >= p.n) continue;
            ulong idx = static_cast<ulong>(gr) * p.n + gc;
            float out = p.alpha * vals[dr][dc];
            if (p.beta != 0.0f) {
                out = fmaf(p.beta, bf16_to_f32(y[idx]), out);
            }
            y[idx] = f32_to_bf16(out);
        }
    }
}

TENSA_KERNEL bf16_gemm_tn_f32(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    float* c,
    const GemmTrainParams p
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 16u;
    __shared__ float sA[BK][BM + 1u];
    __shared__ float sB[BK][BN + 1u];

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    const uint tr = threadIdx.y;
    const uint tc = threadIdx.x;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        uint gk = k0 + tr;
        for (uint dm = 0u; dm < 2u; ++dm) {
            uint lm = tc * 2u + dm;
            uint gm = row0 + lm;
            sA[tr][lm] = (gk < p.k && gm < p.m)
                ? bf16_to_f32(__ldg(a + static_cast<ulong>(gk) * p.m + gm))
                : 0.0f;
        }
        for (uint dn = 0u; dn < 2u; ++dn) {
            uint ln = tc * 2u + dn;
            uint gn = col0 + ln;
            sB[tr][ln] = (gk < p.k && gn < p.n)
                ? bf16_to_f32(__ldg(b + static_cast<ulong>(gk) * p.n + gn))
                : 0.0f;
        }
        __syncthreads();

        uint r0 = tr * 2u;
        uint c0 = tc * 2u;
#pragma unroll
        for (uint kk = 0u; kk < BK; ++kk) {
            float a0 = sA[kk][r0];
            float a1 = sA[kk][r0 + 1u];
            float b0 = sB[kk][c0];
            float b1 = sB[kk][c0 + 1u];
            c00 = fmaf(a0, b0, c00);
            c01 = fmaf(a0, b1, c01);
            c10 = fmaf(a1, b0, c10);
            c11 = fmaf(a1, b1, c11);
        }
        __syncthreads();
    }

    float vals[2][2] = {{c00, c01}, {c10, c11}};
    for (uint dr = 0u; dr < 2u; ++dr) {
        uint gm = row0 + tr * 2u + dr;
        if (gm >= p.m) continue;
        for (uint dc = 0u; dc < 2u; ++dc) {
            uint gn = col0 + tc * 2u + dc;
            if (gn >= p.n) continue;
            ulong idx = static_cast<ulong>(gm) * p.n + gn;
            float out = p.alpha * vals[dr][dc];
            if (p.beta != 0.0f) {
                out = fmaf(p.beta, c[idx], out);
            }
            c[idx] = out;
        }
    }
}

// ============================================================================
// 2. RMSNorm Backward (FP32 Reductions)
// ============================================================================

TENSA_KERNEL_BOUNDS(256, 4) rmsnorm_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ w,
    const bf16_t* dy,
    bf16_t* dx,
    const RmsNormBwdParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint s = tgid.y;
    if (s >= p.s) return;
    const uint tid = thread_index_in_threadgroup();
    const ulong base = static_cast<ulong>(s) * p.d;
    const bool vec8 = ((p.d & 7u) == 0u)
        && ((reinterpret_cast<unsigned long long>(x + base) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(dy + base) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(dx + base) & 15ull) == 0ull)
        && (p.has_weight == 0u || ((reinterpret_cast<unsigned long long>(w) & 15ull) == 0ull));

    __shared__ float sg_sq[8];
    __shared__ float sg_dot[8];
    __shared__ float inv_rms_s;
    __shared__ float coeff_s;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;

    // Single-pass register-cached 128-bit `uint4` fast path for `p.d <= 2048` (zero 2nd read!).
    const uint d8 = p.d >> 3;
    if (vec8 && d8 <= 256u) {
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        float x4 = 0.0f, x5 = 0.0f, x6 = 0.0f, x7 = 0.0f;
        float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
        float dw4 = 0.0f, dw5 = 0.0f, dw6 = 0.0f, dw7 = 0.0f;
        float sq = 0.0f;
        float dot_dy_w_x = 0.0f;
        if (tid < d8) {
            const uint4 xp = __ldg(reinterpret_cast<const uint4*>(x + base) + tid);
            const uint4 dp = __ldg(reinterpret_cast<const uint4*>(dy + base) + tid);
            const uint4 wp = (p.has_weight != 0u)
                ? __ldg(reinterpret_cast<const uint4*>(w) + tid)
                : make_uint4(0x3F803F80u, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u);
            x0 = bf16_to_f32(static_cast<ushort>(xp.x & 0xFFFFu));
            x1 = bf16_to_f32(static_cast<ushort>(xp.x >> 16));
            x2 = bf16_to_f32(static_cast<ushort>(xp.y & 0xFFFFu));
            x3 = bf16_to_f32(static_cast<ushort>(xp.y >> 16));
            x4 = bf16_to_f32(static_cast<ushort>(xp.z & 0xFFFFu));
            x5 = bf16_to_f32(static_cast<ushort>(xp.z >> 16));
            x6 = bf16_to_f32(static_cast<ushort>(xp.w & 0xFFFFu));
            x7 = bf16_to_f32(static_cast<ushort>(xp.w >> 16));
            dw0 = bf16_to_f32(static_cast<ushort>(dp.x & 0xFFFFu)) * ((p.has_weight != 0u) ? bf16_to_f32(static_cast<ushort>(wp.x & 0xFFFFu)) : 1.0f);
            dw1 = bf16_to_f32(static_cast<ushort>(dp.x >> 16))     * ((p.has_weight != 0u) ? bf16_to_f32(static_cast<ushort>(wp.x >> 16))     : 1.0f);
            dw2 = bf16_to_f32(static_cast<ushort>(dp.y & 0xFFFFu)) * ((p.has_weight != 0u) ? bf16_to_f32(static_cast<ushort>(wp.y & 0xFFFFu)) : 1.0f);
            dw3 = bf16_to_f32(static_cast<ushort>(dp.y >> 16))     * ((p.has_weight != 0u) ? bf16_to_f32(static_cast<ushort>(wp.y >> 16))     : 1.0f);
            dw4 = bf16_to_f32(static_cast<ushort>(dp.z & 0xFFFFu)) * ((p.has_weight != 0u) ? bf16_to_f32(static_cast<ushort>(wp.z & 0xFFFFu)) : 1.0f);
            dw5 = bf16_to_f32(static_cast<ushort>(dp.z >> 16))     * ((p.has_weight != 0u) ? bf16_to_f32(static_cast<ushort>(wp.z >> 16))     : 1.0f);
            dw6 = bf16_to_f32(static_cast<ushort>(dp.w & 0xFFFFu)) * ((p.has_weight != 0u) ? bf16_to_f32(static_cast<ushort>(wp.w & 0xFFFFu)) : 1.0f);
            dw7 = bf16_to_f32(static_cast<ushort>(dp.w >> 16))     * ((p.has_weight != 0u) ? bf16_to_f32(static_cast<ushort>(wp.w >> 16))     : 1.0f);
            sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3,
                 fmaf(x4, x4, fmaf(x5, x5, fmaf(x6, x6, x7 * x7)))))));
            dot_dy_w_x = fmaf(dw0, x0, fmaf(dw1, x1, fmaf(dw2, x2, fmaf(dw3, x3,
                         fmaf(dw4, x4, fmaf(dw5, x5, fmaf(dw6, x6, dw7 * x7)))))));
        }
        float s_sq = simd_sum(sq);
        float s_dot = simd_sum(dot_dy_w_x);
        if (lane == 0u) {
            sg_sq[sg] = s_sq;
            sg_dot[sg] = s_dot;
        }
        __syncthreads();
        if (sg == 0u) {
            float tot_sq = simd_sum((lane < 8u) ? sg_sq[lane] : 0.0f);
            float tot_dot = simd_sum((lane < 8u) ? sg_dot[lane] : 0.0f);
            if (lane == 0u) {
                float ir = rsqrtf(tot_sq / static_cast<float>(p.d) + p.eps);
                inv_rms_s = ir;
                coeff_s = (tot_dot / static_cast<float>(p.d)) * ir * ir;
            }
        }
        __syncthreads();
        if (tid < d8) {
            const float ir = inv_rms_s;
            const float coeff = coeff_s;
            float o0 = ir * (dw0 - coeff * x0);
            float o1 = ir * (dw1 - coeff * x1);
            float o2 = ir * (dw2 - coeff * x2);
            float o3 = ir * (dw3 - coeff * x3);
            float o4 = ir * (dw4 - coeff * x4);
            float o5 = ir * (dw5 - coeff * x5);
            float o6 = ir * (dw6 - coeff * x6);
            float o7 = ir * (dw7 - coeff * x7);
            uint4* dx8 = reinterpret_cast<uint4*>(dx + base);
            if (p.beta != 0.0f) {
                const uint4 prev = dx8[tid];
                o0 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(prev.x & 0xFFFFu)), o0);
                o1 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(prev.x >> 16)),     o1);
                o2 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(prev.y & 0xFFFFu)), o2);
                o3 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(prev.y >> 16)),     o3);
                o4 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(prev.z & 0xFFFFu)), o4);
                o5 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(prev.z >> 16)),     o5);
                o6 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(prev.w & 0xFFFFu)), o6);
                o7 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(prev.w >> 16)),     o7);
            }
            uint4 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            out.x = tensa_f32x2_to_bf16x2(o0, o1);
            out.y = tensa_f32x2_to_bf16x2(o2, o3);
            out.z = tensa_f32x2_to_bf16x2(o4, o5);
            out.w = tensa_f32x2_to_bf16x2(o6, o7);
#else
            out.x = tensa_pack_bf16x2(f32_to_bf16(o0), f32_to_bf16(o1));
            out.y = tensa_pack_bf16x2(f32_to_bf16(o2), f32_to_bf16(o3));
            out.z = tensa_pack_bf16x2(f32_to_bf16(o4), f32_to_bf16(o5));
            out.w = tensa_pack_bf16x2(f32_to_bf16(o6), f32_to_bf16(o7));
#endif
            dx8[tid] = out;
        }
        return;
    }

    const bool vec4 = ((p.d & 3u) == 0u)
        && ((reinterpret_cast<unsigned long long>(x + base) & 7ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(dy + base) & 7ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(dx + base) & 7ull) == 0ull)
        && (p.has_weight == 0u || ((reinterpret_cast<unsigned long long>(w) & 7ull) == 0ull));

    float sq = 0.0f;
    float dot_dy_w_x = 0.0f;
    if (vec4) {
        const uint d4 = p.d >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(x + base);
        const uint2* dy4 = reinterpret_cast<const uint2*>(dy + base);
        const uint2* w4 = reinterpret_cast<const uint2*>(w);
        for (uint i = tid; i < d4; i += 256u) {
            uint2 xp = __ldg(x4 + i);
            uint2 dp = __ldg(dy4 + i);
            uint2 wp = (p.has_weight != 0u) ? __ldg(w4 + i) : make_uint2(0x3F803F80u, 0x3F803F80u);
            float x0 = bf16_to_f32(static_cast<ushort>(xp.x & 0xFFFFu));
            float x1 = bf16_to_f32(static_cast<ushort>(xp.x >> 16));
            float x2 = bf16_to_f32(static_cast<ushort>(xp.y & 0xFFFFu));
            float x3 = bf16_to_f32(static_cast<ushort>(xp.y >> 16));
            float d0 = bf16_to_f32(static_cast<ushort>(dp.x & 0xFFFFu));
            float d1 = bf16_to_f32(static_cast<ushort>(dp.x >> 16));
            float d2 = bf16_to_f32(static_cast<ushort>(dp.y & 0xFFFFu));
            float d3 = bf16_to_f32(static_cast<ushort>(dp.y >> 16));
            float w0 = (p.has_weight != 0u) ? bf16_to_f32(static_cast<ushort>(wp.x & 0xFFFFu)) : 1.0f;
            float w1 = (p.has_weight != 0u) ? bf16_to_f32(static_cast<ushort>(wp.x >> 16)) : 1.0f;
            float w2 = (p.has_weight != 0u) ? bf16_to_f32(static_cast<ushort>(wp.y & 0xFFFFu)) : 1.0f;
            float w3 = (p.has_weight != 0u) ? bf16_to_f32(static_cast<ushort>(wp.y >> 16)) : 1.0f;
            sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, sq))));
            dot_dy_w_x = fmaf(d0 * w0, x0, fmaf(d1 * w1, x1, fmaf(d2 * w2, x2, fmaf(d3 * w3, x3, dot_dy_w_x))));
        }
    } else {
        for (uint i = tid; i < p.d; i += 256u) {
            float xv = bf16_to_f32(__ldg(x + base + i));
            float dyv = bf16_to_f32(__ldg(dy + base + i));
            float wv = (p.has_weight != 0u) ? bf16_to_f32(__ldg(w + i)) : 1.0f;
            sq = fmaf(xv, xv, sq);
            dot_dy_w_x = fmaf(dyv * wv, xv, dot_dy_w_x);
        }
    }

    float s_sq = simd_sum(sq);
    float s_dot = simd_sum(dot_dy_w_x);
    if (lane == 0u) {
        sg_sq[sg] = s_sq;
        sg_dot[sg] = s_dot;
    }
    __syncthreads();

    if (sg == 0u) {
        float tot_sq = simd_sum((lane < 8u) ? sg_sq[lane] : 0.0f);
        float tot_dot = simd_sum((lane < 8u) ? sg_dot[lane] : 0.0f);
        if (lane == 0u) {
            float ir = rsqrtf(tot_sq / static_cast<float>(p.d) + p.eps);
            inv_rms_s = ir;
            coeff_s = (tot_dot / static_cast<float>(p.d)) * ir * ir;
        }
    }
    __syncthreads();

    const float ir = inv_rms_s;
    const float coeff = coeff_s;
    if (vec4 && p.beta == 0.0f) {
        const uint d4 = p.d >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(x + base);
        const uint2* dy4 = reinterpret_cast<const uint2*>(dy + base);
        const uint2* w4 = reinterpret_cast<const uint2*>(w);
        uint2* dx4 = reinterpret_cast<uint2*>(dx + base);
        for (uint i = tid; i < d4; i += 256u) {
            uint2 xp = __ldg(x4 + i);
            uint2 dp = __ldg(dy4 + i);
            uint2 wp = (p.has_weight != 0u) ? __ldg(w4 + i) : make_uint2(0x3F803F80u, 0x3F803F80u);
            float x0 = bf16_to_f32(static_cast<ushort>(xp.x & 0xFFFFu));
            float x1 = bf16_to_f32(static_cast<ushort>(xp.x >> 16));
            float x2 = bf16_to_f32(static_cast<ushort>(xp.y & 0xFFFFu));
            float x3 = bf16_to_f32(static_cast<ushort>(xp.y >> 16));
            float d0 = bf16_to_f32(static_cast<ushort>(dp.x & 0xFFFFu));
            float d1 = bf16_to_f32(static_cast<ushort>(dp.x >> 16));
            float d2 = bf16_to_f32(static_cast<ushort>(dp.y & 0xFFFFu));
            float d3 = bf16_to_f32(static_cast<ushort>(dp.y >> 16));
            float w0 = (p.has_weight != 0u) ? bf16_to_f32(static_cast<ushort>(wp.x & 0xFFFFu)) : 1.0f;
            float w1 = (p.has_weight != 0u) ? bf16_to_f32(static_cast<ushort>(wp.x >> 16)) : 1.0f;
            float w2 = (p.has_weight != 0u) ? bf16_to_f32(static_cast<ushort>(wp.y & 0xFFFFu)) : 1.0f;
            float w3 = (p.has_weight != 0u) ? bf16_to_f32(static_cast<ushort>(wp.y >> 16)) : 1.0f;
            float o0 = ir * (d0 * w0 - coeff * x0);
            float o1 = ir * (d1 * w1 - coeff * x1);
            float o2 = ir * (d2 * w2 - coeff * x2);
            float o3 = ir * (d3 * w3 - coeff * x3);
            uint2 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            out.x = tensa_f32x2_to_bf16x2(o0, o1);
            out.y = tensa_f32x2_to_bf16x2(o2, o3);
#else
            out.x = tensa_pack_bf16x2(f32_to_bf16(o0), f32_to_bf16(o1));
            out.y = tensa_pack_bf16x2(f32_to_bf16(o2), f32_to_bf16(o3));
#endif
            dx4[i] = out;
        }
    } else {
        for (uint i = tid; i < p.d; i += 256u) {
            float xv = bf16_to_f32(__ldg(x + base + i));
            float dyv = bf16_to_f32(__ldg(dy + base + i));
            float wv = (p.has_weight != 0u) ? bf16_to_f32(__ldg(w + i)) : 1.0f;
            float out = ir * (dyv * wv - coeff * xv);
            if (p.beta != 0.0f) {
                out = fmaf(p.beta, bf16_to_f32(dx[base + i]), out);
            }
            dx[base + i] = f32_to_bf16(out);
        }
    }
}

// ============================================================================
// 3. Inverse Half-Split RoPE Backward
// ============================================================================

TENSA_KERNEL rope_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    const uint* pos_ids,
    const float* cos_tbl,
    const float* sin_tbl,
    bf16_t* dx,
    const RopeBwdParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_d = p.head_dim >> 1;
    const uint i = gid.x;
    const uint h = gid.y;
    const uint s = gid.z;
    if (i >= half_d || h >= p.heads || s >= p.s) return;

    const uint pos = pos_ids[s];
    const float c = cos_tbl[static_cast<ulong>(pos) * half_d + i];
    const float sn = sin_tbl[static_cast<ulong>(pos) * half_d + i];
    const ulong base = (static_cast<ulong>(s) * p.heads + h) * p.head_dim;
    const float dy0 = bf16_to_f32(dy[base + i]);
    const float dy1 = bf16_to_f32(dy[base + half_d + i]);
    dx[base + i] = f32_to_bf16(fmaf(dy0, c, dy1 * sn));
    dx[base + half_d + i] = f32_to_bf16(fmaf(dy1, c, -dy0 * sn));
}

// ============================================================================
// 4. Split-GeGLU & Split-SwiGLU Backward
// ============================================================================

TENSA_KERNEL geglu_split_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* gate_up,
    const bf16_t* dy,
    bf16_t* d_gate_up,
    const GatedSplitBwdParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint i = gid.x;
    const uint m = gid.y;
    if (i >= p.inter || m >= p.m) return;

    const ulong row2 = static_cast<ulong>(m) * p.inter * 2u;
    const float g = bf16_to_f32(gate_up[row2 + i]);
    const float u = bf16_to_f32(gate_up[row2 + p.inter + i]);
    const float dyv = bf16_to_f32(dy[static_cast<ulong>(m) * p.inter + i]);

    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float K = 0.044715f;
    const float g2 = g * g;
    const float inner_raw = fmaf(K, g2 * g, g) * SQRT_2_OVER_PI;
    const float inner = fminf(fmaxf(inner_raw, -15.0f), 15.0f);
    const float t = tanhf(inner);
    const float gelu_val = 0.5f * g * (1.0f + t);
    const float sech2 = (inner_raw > -15.0f && inner_raw < 15.0f) ? (1.0f - t * t) : 0.0f;
    const float d_inner = SQRT_2_OVER_PI * fmaf(3.0f * K, g2, 1.0f);
    const float gelu_grad = 0.5f * (1.0f + t) + 0.5f * g * sech2 * d_inner;

    d_gate_up[row2 + i] = f32_to_bf16(dyv * u * gelu_grad);
    d_gate_up[row2 + p.inter + i] = f32_to_bf16(dyv * gelu_val);
}

TENSA_KERNEL_BOUNDS(256, 4) swiglu_split_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ gate_up,
    const bf16_t* __restrict__ dy,
    bf16_t* __restrict__ d_gate_up,
    const GatedSplitBwdParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint i = gid.x;
    const uint m = gid.y;
    if (i >= p.inter || m >= p.m) return;

    const ulong row2 = static_cast<ulong>(m) * p.inter * 2u;
    const float g = bf16_to_f32(__ldg(gate_up + row2 + i));
    const float u = bf16_to_f32(__ldg(gate_up + row2 + p.inter + i));
    const float dyv = bf16_to_f32(__ldg(dy + static_cast<ulong>(m) * p.inter + i));

    const float sig = (g >= -80.0f) ? (1.0f / (1.0f + __expf(-g))) : 0.0f;
    const float silu_val = g * sig;
    const float silu_grad = sig * (1.0f + g * (1.0f - sig));

    d_gate_up[row2 + i] = f32_to_bf16(dyv * u * silu_grad);
    d_gate_up[row2 + p.inter + i] = f32_to_bf16(dyv * silu_val);
}

// 64-bit `uint2` (4 BF16s/thread) vectorized split SwiGLU backward for CUDA training.
TENSA_KERNEL_BOUNDS(256, 4) swiglu_split_bwd_vec4_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ gate_up,
    const bf16_t* __restrict__ dy,
    bf16_t* __restrict__ d_gate_up,
    const GatedSplitBwdParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c4 = gid.x;
    const uint m = gid.y;
    const uint inter4 = p.inter >> 2;
    if (c4 >= inter4 || m >= p.m) return;

    const ulong row2 = static_cast<ulong>(m) * static_cast<ulong>(p.inter * 2u);
    const ulong dy_row = static_cast<ulong>(m) * static_cast<ulong>(p.inter);
    const uint2 gpk = __ldg(reinterpret_cast<const uint2*>(gate_up + row2) + c4);
    const uint2 upk = __ldg(reinterpret_cast<const uint2*>(gate_up + row2 + p.inter) + c4);
    const uint2 dpk = __ldg(reinterpret_cast<const uint2*>(dy + dy_row) + c4);

    auto calc = [](ushort gb, ushort ub, ushort db, float& dg_out, float& du_out) {
        const float g = bf16_to_f32(gb);
        const float u = bf16_to_f32(ub);
        const float dv = bf16_to_f32(db);
        const float sig = (g >= -80.0f) ? (1.0f / (1.0f + __expf(-g))) : 0.0f;
        const float silu_val = g * sig;
        const float silu_grad = sig * (1.0f + g * (1.0f - sig));
        dg_out = dv * u * silu_grad;
        du_out = dv * silu_val;
    };

    float dg0, du0, dg1, du1, dg2, du2, dg3, du3;
    calc(static_cast<ushort>(gpk.x & 0xFFFFu), static_cast<ushort>(upk.x & 0xFFFFu), static_cast<ushort>(dpk.x & 0xFFFFu), dg0, du0);
    calc(static_cast<ushort>(gpk.x >> 16),     static_cast<ushort>(upk.x >> 16),     static_cast<ushort>(dpk.x >> 16),     dg1, du1);
    calc(static_cast<ushort>(gpk.y & 0xFFFFu), static_cast<ushort>(upk.y & 0xFFFFu), static_cast<ushort>(dpk.y & 0xFFFFu), dg2, du2);
    calc(static_cast<ushort>(gpk.y >> 16),     static_cast<ushort>(upk.y >> 16),     static_cast<ushort>(dpk.y >> 16),     dg3, du3);

    uint2 dg_res, du_res;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    dg_res.x = tensa_f32x2_to_bf16x2(dg0, dg1);
    dg_res.y = tensa_f32x2_to_bf16x2(dg2, dg3);
    du_res.x = tensa_f32x2_to_bf16x2(du0, du1);
    du_res.y = tensa_f32x2_to_bf16x2(du2, du3);
#else
    dg_res.x = tensa_pack_bf16x2(f32_to_bf16(dg0), f32_to_bf16(dg1));
    dg_res.y = tensa_pack_bf16x2(f32_to_bf16(dg2), f32_to_bf16(dg3));
    du_res.x = tensa_pack_bf16x2(f32_to_bf16(du0), f32_to_bf16(du1));
    du_res.y = tensa_pack_bf16x2(f32_to_bf16(du2), f32_to_bf16(du3));
#endif
    reinterpret_cast<uint2*>(d_gate_up + row2)[c4] = dg_res;
    reinterpret_cast<uint2*>(d_gate_up + row2 + p.inter)[c4] = du_res;
}

// ============================================================================
// 5. Two-Pass Atomic-Free FP32-Accumulated SDPA Backward
// ============================================================================

__device__ __forceinline__ uint2 tensa_sdpa_k_range(uint qi, const SdpaBwdParams& p) {
    if (p.mask_mode == 1u) {
        return make_uint2(0u, min(qi + 1u, p.kv_len));
    }
    if (p.mask_mode == 2u) {
        uint w = max(p.split_or_window, 1u);
        uint start = (qi + 1u > w) ? (qi + 1u - w) : 0u;
        return make_uint2(start, min(qi + 1u, p.kv_len));
    }
    if (p.mask_mode == 3u) {
        uint end = (p.split_or_window > 0u && qi < p.split_or_window)
            ? min(p.split_or_window, p.kv_len)
            : p.kv_len;
        return make_uint2(0u, end);
    }
    return make_uint2(0u, p.kv_len);
}

__device__ __forceinline__ uint2 tensa_sdpa_q_range(uint kj, const SdpaBwdParams& p) {
    if (p.mask_mode == 1u) {
        return make_uint2(min(kj, p.q_len), p.q_len);
    }
    if (p.mask_mode == 2u) {
        uint w = max(p.split_or_window, 1u);
        return make_uint2(min(kj, p.q_len), min(kj + w, p.q_len));
    }
    if (p.mask_mode == 3u) {
        uint start = (p.split_or_window > 0u && kj >= p.split_or_window)
            ? min(p.split_or_window, p.q_len)
            : 0u;
        return make_uint2(start, p.q_len);
    }
    return make_uint2(0u, p.q_len);
}

TENSA_KERNEL sdpa_bwd_dq_lse_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* o,
    const bf16_t* do_in,
    bf16_t* dq,
    float* lse_out,
    float* delta_out,
    const SdpaBwdParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint qi = tgid.y;
    const uint h = tgid.z;
    if (qi >= p.q_len || h >= p.n_heads) return;

    const uint tid = thread_index_in_threadgroup();
    const uint hd = p.head_dim;
    const uint gqa_ratio = p.n_heads / p.kv_heads;
    const uint kvh = h / gqa_ratio;
    const ulong q_off = (static_cast<ulong>(qi) * p.n_heads + h) * hd;

    __shared__ float q_s[512];
    __shared__ float do_s[512];
    __shared__ float dq_s[512];
    __shared__ float sg_buf[8];
    __shared__ float sg_dp[8];
    __shared__ float shared_scalar;

    const uint lane = tid & 31u;
    const uint sg = tid >> 5;

    float d_dot = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        float qv = bf16_to_f32(q[q_off + i]);
        float ov = bf16_to_f32(o[q_off + i]);
        float dov = bf16_to_f32(do_in[q_off + i]);
        q_s[i] = qv;
        do_s[i] = dov;
        dq_s[i] = 0.0f;
        d_dot = fmaf(dov, ov, d_dot);
    }
    float s_d = simd_sum(d_dot);
    if (lane == 0u) sg_buf[sg] = s_d;
    __syncthreads();
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) shared_scalar = tot;
    }
    __syncthreads();
    const float delta_val = shared_scalar;

    const uint2 kr = tensa_sdpa_k_range(qi, p);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint kj = kr.x; kj < kr.y; ++kj) {
        const ulong kv_off = (static_cast<ulong>(kj) * p.kv_heads + kvh) * hd;
        float dot_qk = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            dot_qk = fmaf(q_s[i], bf16_to_f32(k[kv_off + i]), dot_qk);
        }
        float sq = simd_sum(dot_qk);
        if (lane == 0u) sg_buf[sg] = sq;
        __syncthreads();
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
            if (lane == 0u) shared_scalar = tot * p.scale;
        }
        __syncthreads();
        float score = shared_scalar;
        float m_new = (kj == kr.x) ? score : fmaxf(m_max, score);
        float alpha = (kj == kr.x) ? 0.0f : expf(m_max - m_new);
        l_sum = fmaf(l_sum, alpha, expf(score - m_new));
        m_max = m_new;
    }

    const float lse_val = (kr.y > kr.x) ? (m_max + logf(l_sum)) : 0.0f;
    if (tid == 0u) {
        const ulong stat_idx = static_cast<ulong>(qi) * p.n_heads + h;
        lse_out[stat_idx] = lse_val;
        delta_out[stat_idx] = delta_val;
    }

    for (uint kj = kr.x; kj < kr.y; ++kj) {
        const ulong kv_off = (static_cast<ulong>(kj) * p.kv_heads + kvh) * hd;
        float dot_qk = 0.0f;
        float dot_dov = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            dot_qk = fmaf(q_s[i], bf16_to_f32(k[kv_off + i]), dot_qk);
            dot_dov = fmaf(do_s[i], bf16_to_f32(v[kv_off + i]), dot_dov);
        }
        float s1 = simd_sum(dot_qk);
        float s2 = simd_sum(dot_dov);
        if (lane == 0u) {
            sg_buf[sg] = s1;
            sg_dp[sg] = s2;
        }
        __syncthreads();
        if (sg == 0u) {
            float tot_qk = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
            float tot_dp = simd_sum((lane < 8u) ? sg_dp[lane] : 0.0f);
            if (lane == 0u) {
                float prob = expf(tot_qk * p.scale - lse_val);
                shared_scalar = prob * (tot_dp - delta_val) * p.scale;
            }
        }
        __syncthreads();
        const float ds = shared_scalar;
        for (uint i = tid; i < hd; i += 256u) {
            dq_s[i] = fmaf(ds, bf16_to_f32(k[kv_off + i]), dq_s[i]);
        }
    }

    for (uint i = tid; i < hd; i += 256u) {
        dq[q_off + i] = f32_to_bf16(dq_s[i]);
    }
}

TENSA_KERNEL sdpa_bwd_dkv_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* do_in,
    const float* lse_in,
    const float* delta_in,
    float* dk_f32,
    float* dv_f32,
    const SdpaBwdParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint kj = tgid.y;
    const uint kvh = tgid.z;
    if (kj >= p.kv_len || kvh >= p.kv_heads) return;

    const uint tid = thread_index_in_threadgroup();
    const uint hd = p.head_dim;
    const uint gqa_ratio = p.n_heads / p.kv_heads;
    const uint h_start = kvh * gqa_ratio;
    const uint h_end = h_start + gqa_ratio;
    const ulong kv_off = (static_cast<ulong>(kj) * p.kv_heads + kvh) * hd;

    __shared__ float k_s[512];
    __shared__ float v_s[512];
    __shared__ float dk_s[512];
    __shared__ float dv_s[512];
    __shared__ float sg_qk[8];
    __shared__ float sg_dp[8];
    __shared__ float prob_s;
    __shared__ float ds_s;

    const uint lane = tid & 31u;
    const uint sg = tid >> 5;

    for (uint i = tid; i < hd; i += 256u) {
        k_s[i] = bf16_to_f32(k[kv_off + i]);
        v_s[i] = bf16_to_f32(v[kv_off + i]);
        dk_s[i] = 0.0f;
        dv_s[i] = 0.0f;
    }
    __syncthreads();

    const uint2 qr = tensa_sdpa_q_range(kj, p);
    for (uint h = h_start; h < h_end; ++h) {
        for (uint qi = qr.x; qi < qr.y; ++qi) {
            const ulong q_off = (static_cast<ulong>(qi) * p.n_heads + h) * hd;
            float dot_qk = 0.0f;
            float dot_dov = 0.0f;
            for (uint i = tid; i < hd; i += 256u) {
                dot_qk = fmaf(bf16_to_f32(q[q_off + i]), k_s[i], dot_qk);
                dot_dov = fmaf(bf16_to_f32(do_in[q_off + i]), v_s[i], dot_dov);
            }
            float s1 = simd_sum(dot_qk);
            float s2 = simd_sum(dot_dov);
            if (lane == 0u) {
                sg_qk[sg] = s1;
                sg_dp[sg] = s2;
            }
            __syncthreads();
            if (sg == 0u) {
                float tot_qk = simd_sum((lane < 8u) ? sg_qk[lane] : 0.0f);
                float tot_dp = simd_sum((lane < 8u) ? sg_dp[lane] : 0.0f);
                if (lane == 0u) {
                    const ulong stat_idx = static_cast<ulong>(qi) * p.n_heads + h;
                    float prob = expf(tot_qk * p.scale - lse_in[stat_idx]);
                    prob_s = prob;
                    ds_s = prob * (tot_dp - delta_in[stat_idx]) * p.scale;
                }
            }
            __syncthreads();
            const float prob = prob_s;
            const float ds = ds_s;
            for (uint i = tid; i < hd; i += 256u) {
                dv_s[i] = fmaf(prob, bf16_to_f32(do_in[q_off + i]), dv_s[i]);
                dk_s[i] = fmaf(ds, bf16_to_f32(q[q_off + i]), dk_s[i]);
            }
        }
    }

    for (uint i = tid; i < hd; i += 256u) {
        if (p.accumulate_kv != 0u) {
            dk_f32[kv_off + i] += dk_s[i];
            dv_f32[kv_off + i] += dv_s[i];
        } else {
            dk_f32[kv_off + i] = dk_s[i];
            dv_f32[kv_off + i] = dv_s[i];
        }
    }
}

// ============================================================================
// 6. Fused Softcapped Readout / CE / Linear / Score(CE+EMD^2) Backward
// ============================================================================

__device__ __forceinline__ float tensa_apply_softcap(float z, float c) {
    return (c > 0.0f) ? (tanhf(z / c) * c) : z;
}

__device__ __forceinline__ float tensa_softcap_deriv(float z, float c) {
    if (c <= 0.0f) return 1.0f;
    float t = tanhf(z / c);
    return 1.0f - t * t;
}

TENSA_KERNEL readout_ce_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* logits_raw,
    const uint* targets,
    const float* row_weights,
    bf16_t* d_logits_raw,
    float* loss_out,
    float* logprob_out,
    float* entropy_out,
    const ReadoutCeBwdParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint r = tgid.y;
    if (r >= p.rows) return;

    const uint tid = thread_index_in_threadgroup();
    const ulong base = static_cast<ulong>(r) * p.vocab;
    const uint target = targets[r];
    if (target == 0xFFFFFFFFu || target >= p.vocab) {
        if (tid == 0u) {
            loss_out[r] = 0.0f;
            logprob_out[r] = 0.0f;
            entropy_out[r] = 0.0f;
        }
        for (uint j = tid; j < p.vocab; j += 256u) {
            d_logits_raw[base + j] = f32_to_bf16(0.0f);
        }
        return;
    }
    const float rw = row_weights[r];
    const float inv_t = 1.0f / p.temperature;

    __shared__ float sg_buf[8];
    __shared__ float sg_ent[8];
    __shared__ float row_max_s;
    __shared__ float row_sum_s;
    __shared__ float row_ent_s;

    const uint lane = tid & 31u;
    const uint sg = tid >> 5;

    float local_max = -1e30f;
    for (uint j = tid; j < p.vocab; j += 256u) {
        float s = tensa_apply_softcap(bf16_to_f32(logits_raw[base + j]), p.softcap) * inv_t;
        local_max = fmaxf(local_max, s);
    }
    float sm = simd_max(local_max);
    if (lane == 0u) sg_buf[sg] = sm;
    __syncthreads();
    if (sg == 0u) {
        float m = simd_max((lane < 8u) ? sg_buf[lane] : -1e30f);
        if (lane == 0u) row_max_s = m;
    }
    __syncthreads();
    const float rmax = row_max_s;

    float local_sum = 0.0f;
    float local_s_exp = 0.0f;
    for (uint j = tid; j < p.vocab; j += 256u) {
        float s = tensa_apply_softcap(bf16_to_f32(logits_raw[base + j]), p.softcap) * inv_t;
        float e = expf(s - rmax);
        local_sum += e;
        local_s_exp = fmaf(e, s - rmax, local_s_exp);
    }
    float ss = simd_sum(local_sum);
    float se = simd_sum(local_s_exp);
    if (lane == 0u) {
        sg_buf[sg] = ss;
        sg_ent[sg] = se;
    }
    __syncthreads();
    if (sg == 0u) {
        float tot_s = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        float tot_e = simd_sum((lane < 8u) ? sg_ent[lane] : 0.0f);
        if (lane == 0u) {
            row_sum_s = tot_s;
            row_ent_s = logf(tot_s) - tot_e / tot_s;
        }
    }
    __syncthreads();
    const float inv_sum = 1.0f / row_sum_s;
    const float lse = rmax + logf(row_sum_s);

    if (p.mode == 2u && p.vocab <= 256u) {
        __shared__ float probs_s[256];
        __shared__ float suffix_s[256];
        __shared__ float dot_ps_s;
        __shared__ float emd_loss_s;

        if (tid < p.vocab) {
            float s = tensa_apply_softcap(bf16_to_f32(logits_raw[base + tid]), p.softcap) * inv_t;
            probs_s[tid] = expf(s - rmax) * inv_sum;
        }
        __syncthreads();

        if (tid == 0u) {
            float cdf = 0.0f;
            float emd_sq = 0.0f;
            float g_cdf[256];
            for (uint j = 0u; j < p.vocab; ++j) {
                cdf += probs_s[j];
                float truth = (j >= target) ? 1.0f : 0.0f;
                float diff = cdf - truth;
                emd_sq += diff * diff;
                g_cdf[j] = (2.0f * p.emd_weight / static_cast<float>(p.vocab)) * diff;
            }
            float acc = 0.0f;
            float dot_ps = 0.0f;
            for (int j = static_cast<int>(p.vocab) - 1; j >= 0; --j) {
                acc += g_cdf[j];
                suffix_s[j] = acc;
                dot_ps = fmaf(probs_s[j], acc, dot_ps);
            }
            dot_ps_s = dot_ps;
            emd_loss_s = p.emd_weight * (emd_sq / static_cast<float>(p.vocab));
            float z_t = tensa_apply_softcap(bf16_to_f32(logits_raw[base + target]), p.softcap) * inv_t;
            float lp = z_t - lse;
            logprob_out[r] = lp;
            entropy_out[r] = row_ent_s;
            loss_out[r] = rw * (-lp + emd_loss_s);
        }
        __syncthreads();

        if (tid < p.vocab) {
            float z_raw = bf16_to_f32(logits_raw[base + tid]);
            float ind = (tid == target) ? 1.0f : 0.0f;
            float d_s = (probs_s[tid] - ind) + probs_s[tid] * (suffix_s[tid] - dot_ps_s);
            float d_z = rw * d_s * inv_t * tensa_softcap_deriv(z_raw, p.softcap);
            d_logits_raw[base + tid] = f32_to_bf16(d_z);
        }
        return;
    }

    const float sign = (p.mode == 1u) ? -1.0f : 1.0f;
    if (tid == 0u) {
        float z_t = tensa_apply_softcap(bf16_to_f32(logits_raw[base + target]), p.softcap) * inv_t;
        float lp = z_t - lse;
        logprob_out[r] = lp;
        entropy_out[r] = row_ent_s;
        loss_out[r] = (p.mode == 1u) ? (rw * lp) : (rw * (-lp));
    }

    for (uint j = tid; j < p.vocab; j += 256u) {
        float z_raw = bf16_to_f32(logits_raw[base + j]);
        float s = tensa_apply_softcap(z_raw, p.softcap) * inv_t;
        float prob = expf(s - rmax) * inv_sum;
        float ind = (j == target) ? 1.0f : 0.0f;
        float d_s = sign * rw * (prob - ind);
        float d_z = d_s * inv_t * tensa_softcap_deriv(z_raw, p.softcap);
        d_logits_raw[base + j] = f32_to_bf16(d_z);
    }
}

// ============================================================================
// 7. Fused FP32 AdamW Step (+ Optional Zero-Grad & BF16 Sync) + Grad Norm Sq
// ============================================================================

TENSA_KERNEL adamw_step_f32(
    TENSA_GRID_PARAM,
    float* param_f32,
    float* grad_f32,
    float* m_f32,
    float* v_f32,
    bf16_t* param_bf16,
    const AdamWStepParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    const float g = grad_f32[gid] * p.grad_scale;
    const float mi = fmaf(p.beta1, m_f32[gid], (1.0f - p.beta1) * g);
    const float vi = fmaf(p.beta2, v_f32[gid], (1.0f - p.beta2) * g * g);
    m_f32[gid] = mi;
    v_f32[gid] = vi;

    const float m_hat = mi / p.bc1;
    const float v_hat = vi / p.bc2;
    float w = param_f32[gid];
    if (p.weight_decay > 0.0f) {
        w -= p.lr * p.weight_decay * w;
    }
    w -= p.lr * m_hat / (sqrtf(v_hat) + p.eps);
    param_f32[gid] = w;

    if (p.zero_grad != 0u) {
        grad_f32[gid] = 0.0f;
    }
    if (p.sync_bf16 != 0u) {
        param_bf16[gid] = f32_to_bf16(w);
    }
}

// Block-wise 8-bit quantized AdamW step (`BLOCK_SIZE = 256`, `clade:RES-233` P3):
// 3.94x optimizer state memory compression (`i8` for `m`, `u8` for `sqrt(v)` + per-256 FP32 scales).
TENSA_KERNEL adamw_step_q8_f32(
    TENSA_GRID_PARAM,
    float* param_f32,
    float* grad_f32,
    signed char* m_q8,
    float* m_absmax,
    uchar* v_q8,
    float* v_absmax,
    bf16_t* param_bf16,
    const AdamWStepParams p
) {
    const uint tid = thread_index_in_threadgroup();
    const uint tgid = threadgroup_position_in_grid().x;
    const uint idx = tgid * 256u + tid;
    const float m_sc_old = m_absmax[tgid] * (1.0f / 127.0f);
    const float v_sc_old = v_absmax[tgid] * (1.0f / 255.0f);

    float mi = 0.0f;
    float svi = 0.0f;
    if (idx < p.count) {
        const float m_prev = static_cast<float>(m_q8[idx]) * m_sc_old;
        const float sv_prev = static_cast<float>(v_q8[idx]) * v_sc_old;
        const float v_prev = sv_prev * sv_prev;

        const float g = grad_f32[idx] * p.grad_scale;
        mi = fmaf(p.beta1, m_prev, (1.0f - p.beta1) * g);
        const float vi = fmaf(p.beta2, v_prev, (1.0f - p.beta2) * g * g);
        svi = sqrtf(fmaxf(vi, 0.0f));

        const float m_hat = mi / p.bc1;
        const float v_hat = vi / p.bc2;
        float w = param_f32[idx];
        if (p.weight_decay > 0.0f) {
            w -= p.lr * p.weight_decay * w;
        }
        w -= p.lr * m_hat / (sqrtf(v_hat) + p.eps);
        param_f32[idx] = w;

        if (p.zero_grad != 0u) {
            grad_f32[idx] = 0.0f;
        }
        if (p.sync_bf16 != 0u) {
            param_bf16[idx] = f32_to_bf16(w);
        }
    }

    __shared__ float sg_m[8];
    __shared__ float sg_v[8];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const float wm = simd_max(fabsf(mi));
    const float wv = simd_max(svi);
    if (lane == 0u) {
        sg_m[sg] = wm;
        sg_v[sg] = wv;
    }
    __syncthreads();
    if (sg == 0u) {
        const float bm = simd_max((lane < 8u) ? sg_m[lane] : 0.0f);
        const float bv = simd_max((lane < 8u) ? sg_v[lane] : 0.0f);
        if (lane == 0u) {
            sg_m[0] = bm;
            sg_v[0] = bv;
            m_absmax[tgid] = bm;
            v_absmax[tgid] = bv;
        }
    }
    __syncthreads();

    if (idx < p.count) {
        const float m_max = sg_m[0];
        const float v_max = sg_v[0];
        int mq = (m_max > 0.0f) ? __float2int_rn(mi * (127.0f / m_max)) : 0;
        mq = max(-127, min(127, mq));
        int vq = (v_max > 0.0f) ? __float2int_rn(svi * (255.0f / v_max)) : 0;
        vq = max(0, min(255, vq));
        m_q8[idx] = static_cast<signed char>(mq);
        v_q8[idx] = static_cast<uchar>(vq);
    }
}

TENSA_KERNEL grad_norm_sq_f32(
    TENSA_GRID_PARAM,
    const float* grad_f32,
    float* partial_sq,
    const uint count
) {
    const uint tid = thread_index_in_threadgroup();
    const uint tgid = threadgroup_position_in_grid().x;
    const uint num_tgs = gridDim.x;
    float acc = 0.0f;
    const uint stride = num_tgs * 256u;
    for (uint i = tgid * 256u + tid; i < count; i += stride) {
        float g = grad_f32[i];
        acc = fmaf(g, g, acc);
    }
    __shared__ float sg_buf[8];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    float s = simd_sum(acc);
    if (lane == 0u) sg_buf[sg] = s;
    __syncthreads();
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) partial_sq[tgid] = tot;
    }
}

// ============================================================================
// 8. Coalesced `M == 1` Vectorized GEMV NN (SM75+ & SM80+)
// ============================================================================

__device__ __forceinline__ uint2 train_f32x4_to_bf16x4(float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return make_uint2(tensa_f32x2_to_bf16x2(v.x, v.y), tensa_f32x2_to_bf16x2(v.z, v.w));
#else
    return make_uint2(
        static_cast<uint>(f32_to_bf16(v.x)) | (static_cast<uint>(f32_to_bf16(v.y)) << 16),
        static_cast<uint>(f32_to_bf16(v.z)) | (static_cast<uint>(f32_to_bf16(v.w)) << 16)
    );
#endif
}

// Split-K `bf16x4` GEMV NN for `M == 1` (`N % 4 == 0`, `K > 64`).
// Block: (8, 32, 1), Grid: (ceil(N / 32), 1, 1).
TENSA_KERNEL bf16_gemv_nn_vec4(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* y,
    const GemmTrainParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tx = threadIdx.x;
    const uint ty = threadIdx.y;
    const uint col4 = tgid.x * 8u + tx;
    const uint n4 = p.n >> 2;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (col4 < n4) {
        const ulong n4_ul = static_cast<ulong>(n4);
        const uint2* b4 = reinterpret_cast<const uint2*>(b);
        uint k = ty;
        for (; k + 96u < p.k; k += 128u) {
            float a0 = bf16_to_f32(__ldg(a + k));
            float a1 = bf16_to_f32(__ldg(a + k + 32u));
            float a2 = bf16_to_f32(__ldg(a + k + 64u));
            float a3 = bf16_to_f32(__ldg(a + k + 96u));
            float4 v0 = bf16x4_to_f32x4(reinterpret_cast<const bf16_t*>(b4 + static_cast<ulong>(k) * n4_ul + col4));
            float4 v1 = bf16x4_to_f32x4(reinterpret_cast<const bf16_t*>(b4 + static_cast<ulong>(k + 32u) * n4_ul + col4));
            float4 v2 = bf16x4_to_f32x4(reinterpret_cast<const bf16_t*>(b4 + static_cast<ulong>(k + 64u) * n4_ul + col4));
            float4 v3 = bf16x4_to_f32x4(reinterpret_cast<const bf16_t*>(b4 + static_cast<ulong>(k + 96u) * n4_ul + col4));
            acc.x = fmaf(a0, v0.x, fmaf(a1, v1.x, fmaf(a2, v2.x, fmaf(a3, v3.x, acc.x))));
            acc.y = fmaf(a0, v0.y, fmaf(a1, v1.y, fmaf(a2, v2.y, fmaf(a3, v3.y, acc.y))));
            acc.z = fmaf(a0, v0.z, fmaf(a1, v1.z, fmaf(a2, v2.z, fmaf(a3, v3.z, acc.z))));
            acc.w = fmaf(a0, v0.w, fmaf(a1, v1.w, fmaf(a2, v2.w, fmaf(a3, v3.w, acc.w))));
        }
        for (; k < p.k; k += 32u) {
            float av = bf16_to_f32(__ldg(a + k));
            float4 v = bf16x4_to_f32x4(reinterpret_cast<const bf16_t*>(b4 + static_cast<ulong>(k) * n4_ul + col4));
            acc.x = fmaf(av, v.x, acc.x);
            acc.y = fmaf(av, v.y, acc.y);
            acc.z = fmaf(av, v.z, acc.z);
            acc.w = fmaf(av, v.w, acc.w);
        }
    }

    __shared__ float4 sAcc[32][8];
    sAcc[ty][tx] = acc;
    __syncthreads();

    if (ty == 0u && col4 < n4) {
        float4 tot = sAcc[0][tx];
#pragma unroll
        for (uint r = 1u; r < 32u; ++r) {
            float4 s = sAcc[r][tx];
            tot.x += s.x;
            tot.y += s.y;
            tot.z += s.z;
            tot.w += s.w;
        }
        float4 out = make_float4(tot.x * p.alpha, tot.y * p.alpha, tot.z * p.alpha, tot.w * p.alpha);
        uint2* y4 = reinterpret_cast<uint2*>(y);
        if (p.beta != 0.0f) {
            float4 prev = bf16x4_to_f32x4(reinterpret_cast<const bf16_t*>(y4 + col4));
            out.x = fmaf(p.beta, prev.x, out.x);
            out.y = fmaf(p.beta, prev.y, out.y);
            out.z = fmaf(p.beta, prev.z, out.z);
            out.w = fmaf(p.beta, prev.w, out.w);
        }
        y4[col4] = train_f32x4_to_bf16x4(out);
    }
}

// Zero-barrier `bf16x4` GEMV NN for `M == 1`, `K <= 64`, `N % 4 == 0`.
TENSA_KERNEL bf16_gemv_nn_smallk_vec4(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* y,
    const GemmTrainParams p
) {
    const uint gid = thread_position_in_grid().x;
    const uint n4 = p.n >> 2;
    if (gid >= n4) return;
    const ulong n4_ul = static_cast<ulong>(n4);
    const uint2* b4 = reinterpret_cast<const uint2*>(b);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint k = 0u; k < p.k; ++k) {
        float av = bf16_to_f32(__ldg(a + k));
        float4 v = bf16x4_to_f32x4(reinterpret_cast<const bf16_t*>(b4 + static_cast<ulong>(k) * n4_ul + gid));
        acc.x = fmaf(av, v.x, acc.x);
        acc.y = fmaf(av, v.y, acc.y);
        acc.z = fmaf(av, v.z, acc.z);
        acc.w = fmaf(av, v.w, acc.w);
    }
    float4 out = make_float4(acc.x * p.alpha, acc.y * p.alpha, acc.z * p.alpha, acc.w * p.alpha);
    uint2* y4 = reinterpret_cast<uint2*>(y);
    if (p.beta != 0.0f) {
        float4 prev = bf16x4_to_f32x4(reinterpret_cast<const bf16_t*>(y4 + gid));
        out.x = fmaf(p.beta, prev.x, out.x);
        out.y = fmaf(p.beta, prev.y, out.y);
        out.z = fmaf(p.beta, prev.z, out.z);
        out.w = fmaf(p.beta, prev.w, out.w);
    }
    y4[gid] = train_f32x4_to_bf16x4(out);
}

// ============================================================================
// 9. SM75+ Tensor Core (`m16n8k16` BF16 on SM80+ / `m16n8k8` FP16 on SM75) Backward GEMM & SDPA
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750

// Generic SM75+ Tensor Core MMA core for `sA[BM][BK_PAD]` and `sB_T[BN][BK_PAD]` (both row-major
// in K, storing BF16 on SM80+ or clamped FP16 on SM75, padded to eliminate SMEM bank conflicts).
// 4 warps = 2x2 warp layout, each warp computing `(M_TILES * 16) x 32` across `BK = 32`.
template <int M_TILES, uint BK_PAD>
__device__ __forceinline__ void train_mma_warp_k32(
    const bf16_t* sA,
    const bf16_t* sB_T,
    uint wm_row,
    uint wn_row,
    uint gid,
    uint tid4,
    float (&c)[M_TILES][4][4]
) {
#pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 16u) {
        uint c0 = kk + tid4 * 2u;
        uint c1 = c0 + 8u;
        uint a_frag[M_TILES][4];
#pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            uint r0 = wm_row + static_cast<uint>(mi) * 16u + gid;
            uint r1 = r0 + 8u;
            const bf16_t* ap0 = sA + r0 * BK_PAD;
            const bf16_t* ap1 = sA + r1 * BK_PAD;
            a_frag[mi][0] = tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]);
            a_frag[mi][1] = tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]);
            a_frag[mi][2] = tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]);
            a_frag[mi][3] = tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]);
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            uint nr = wn_row + static_cast<uint>(ni) * 8u + gid;
            const bf16_t* bp = sB_T + nr * BK_PAD;
            uint b_frag[2];
            b_frag[0] = tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]);
            b_frag[1] = tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]);
#pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                tensa_mma_m16n8k16_tc(c[mi][ni], a_frag[mi], b_frag, c[mi][ni]);
            }
        }
    }
}

// SM80+ Tensor Core `Y[M, N] = beta * Y + alpha * A[M, K] @ B[K, N]` (`BM=32, BN=64, BK=32`).
// Grid: (ceil(N / 64), ceil(M / 32), 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) bf16_gemm_nn_nax(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* y,
    const GemmTrainParams p
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint BK_PAD = 36u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint wm_row = (warp_id >> 1) * 16u;
    const uint wn_row = (warp_id & 1u) * 32u;

    __shared__ bf16_t sA[BM * BK_PAD];
    __shared__ bf16_t sB_T[BN * BK_PAD];
#if __CUDA_ARCH__ < 800
    __shared__ float sWMax[4];
#endif

    float c[1][4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int r = 0; r < 4; ++r)
            c[0][ni][r] = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
#if __CUDA_ARCH__ < 800
        float av[8];
        float lmax = 0.0f;
#pragma unroll
        for (uint t = 0u; t < 8u; ++t) {
            uint idx = tid + t * 128u;
            uint lr = idx >> 5;
            uint lk = idx & 31u;
            uint gr = row0 + lr;
            uint gk = k0 + lk;
            float v = (gr < p.m && gk < p.k)
                ? bf16_to_f32(__ldg(a + static_cast<ulong>(gr) * p.k + gk))
                : 0.0f;
            av[t] = v;
            lmax = fmaxf(lmax, fabsf(v));
        }
        float bmax = tensa_sm75_block_max4(lmax, warp_id, lane, sWMax);
        float sc_a, inv_sc_a;
        tensa_sm75_pow2_scale(bmax, sc_a, inv_sc_a);
#pragma unroll
        for (uint t = 0u; t < 8u; ++t) {
            uint idx = tid + t * 128u;
            uint lr = idx >> 5;
            uint lk = idx & 31u;
            sA[lr * BK_PAD + lk] = tensa_f32_to_tc_smem(av[t] * sc_a);
        }
#else
        // Load A[32, 32] (1024 elems -> 8 elems/thread)
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            uint lr = idx >> 5;
            uint lk = idx & 31u;
            uint gr = row0 + lr;
            uint gk = k0 + lk;
            sA[lr * BK_PAD + lk] = (gr < p.m && gk < p.k)
                ? tensa_bf16_to_tc_smem(__ldg(a + static_cast<ulong>(gr) * p.k + gk))
                : static_cast<bf16_t>(0u);
        }
#endif
        // Load B[32, 64] transposed into sB_T[64, 32] (2048 elems -> 16 elems/thread)
        for (uint idx = tid; idx < BK * BN; idx += 128u) {
            uint lk = idx >> 6;
            uint ln = idx & 63u;
            uint gk = k0 + lk;
            uint gn = col0 + ln;
            sB_T[ln * BK_PAD + lk] = (gk < p.k && gn < p.n)
                ? tensa_bf16_to_tc_smem(__ldg(b + static_cast<ulong>(gk) * p.n + gn))
                : static_cast<bf16_t>(0u);
        }
        __syncthreads();

#if __CUDA_ARCH__ < 800
        float ct[1][4][4] = {{{0.0f}}};
        train_mma_warp_k32<1, BK_PAD>(sA, sB_T, wm_row, wn_row, gid, tid4, ct);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r)
                c[0][ni][r] = fmaf(ct[0][ni][r], inv_sc_a, c[0][ni][r]);
#else
        train_mma_warp_k32<1, BK_PAD>(sA, sB_T, wm_row, wn_row, gid, tid4, c);
#endif
        __syncthreads();
    }

    const uint gr0 = row0 + wm_row + gid;
    const uint gr1 = gr0 + 8u;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint gc0 = col0 + wn_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
        const uint gc1 = gc0 + 1u;
        if (gr0 < p.m) {
            ulong base = static_cast<ulong>(gr0) * p.n;
            if (gc0 < p.n) {
                float v = p.alpha * c[0][ni][0];
                if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(y[base + gc0]), v);
                y[base + gc0] = f32_to_bf16(v);
            }
            if (gc1 < p.n) {
                float v = p.alpha * c[0][ni][1];
                if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(y[base + gc1]), v);
                y[base + gc1] = f32_to_bf16(v);
            }
        }
        if (gr1 < p.m) {
            ulong base = static_cast<ulong>(gr1) * p.n;
            if (gc0 < p.n) {
                float v = p.alpha * c[0][ni][2];
                if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(y[base + gc0]), v);
                y[base + gc0] = f32_to_bf16(v);
            }
            if (gc1 < p.n) {
                float v = p.alpha * c[0][ni][3];
                if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(y[base + gc1]), v);
                y[base + gc1] = f32_to_bf16(v);
            }
        }
    }
}

// SM80+ Tensor Core `BM=64, BN=64, BK=32` GEMM NN (`2x` arithmetic intensity for large M).
// Grid: (ceil(N / 64), ceil(M / 64), 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) bf16_gemm_nn_nax_bm64(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* y,
    const GemmTrainParams p
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint BK_PAD = 36u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint wm_row = (warp_id >> 1) * 32u;
    const uint wn_row = (warp_id & 1u) * 32u;

    __shared__ bf16_t sA[BM * BK_PAD];
    __shared__ bf16_t sB_T[BN * BK_PAD];
#if __CUDA_ARCH__ < 800
    __shared__ float sWMax[4];
#endif

    float c[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r)
                c[mi][ni][r] = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
#if __CUDA_ARCH__ < 800
        float av[16];
        float lmax = 0.0f;
#pragma unroll
        for (uint t = 0u; t < 16u; ++t) {
            uint idx = tid + t * 128u;
            uint lr = idx >> 5;
            uint lk = idx & 31u;
            uint gr = row0 + lr;
            uint gk = k0 + lk;
            float v = (gr < p.m && gk < p.k)
                ? bf16_to_f32(__ldg(a + static_cast<ulong>(gr) * p.k + gk))
                : 0.0f;
            av[t] = v;
            lmax = fmaxf(lmax, fabsf(v));
        }
        float bmax = tensa_sm75_block_max4(lmax, warp_id, lane, sWMax);
        float sc_a, inv_sc_a;
        tensa_sm75_pow2_scale(bmax, sc_a, inv_sc_a);
#pragma unroll
        for (uint t = 0u; t < 16u; ++t) {
            uint idx = tid + t * 128u;
            uint lr = idx >> 5;
            uint lk = idx & 31u;
            sA[lr * BK_PAD + lk] = tensa_f32_to_tc_smem(av[t] * sc_a);
        }
#else
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            uint lr = idx >> 5;
            uint lk = idx & 31u;
            uint gr = row0 + lr;
            uint gk = k0 + lk;
            sA[lr * BK_PAD + lk] = (gr < p.m && gk < p.k)
                ? tensa_bf16_to_tc_smem(__ldg(a + static_cast<ulong>(gr) * p.k + gk))
                : static_cast<bf16_t>(0u);
        }
#endif
        for (uint idx = tid; idx < BK * BN; idx += 128u) {
            uint lk = idx >> 6;
            uint ln = idx & 63u;
            uint gk = k0 + lk;
            uint gn = col0 + ln;
            sB_T[ln * BK_PAD + lk] = (gk < p.k && gn < p.n)
                ? tensa_bf16_to_tc_smem(__ldg(b + static_cast<ulong>(gk) * p.n + gn))
                : static_cast<bf16_t>(0u);
        }
        __syncthreads();

#if __CUDA_ARCH__ < 800
        float ct[2][4][4] = {{{0.0f}}};
        train_mma_warp_k32<2, BK_PAD>(sA, sB_T, wm_row, wn_row, gid, tid4, ct);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    c[mi][ni][r] = fmaf(ct[mi][ni][r], inv_sc_a, c[mi][ni][r]);
#else
        train_mma_warp_k32<2, BK_PAD>(sA, sB_T, wm_row, wn_row, gid, tid4, c);
#endif
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint gr0 = row0 + wm_row + static_cast<uint>(mi) * 16u + gid;
        const uint gr1 = gr0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint gc0 = col0 + wn_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint gc1 = gc0 + 1u;
            if (gr0 < p.m) {
                ulong base = static_cast<ulong>(gr0) * p.n;
                if (gc0 < p.n) {
                    float v = p.alpha * c[mi][ni][0];
                    if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(y[base + gc0]), v);
                    y[base + gc0] = f32_to_bf16(v);
                }
                if (gc1 < p.n) {
                    float v = p.alpha * c[mi][ni][1];
                    if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(y[base + gc1]), v);
                    y[base + gc1] = f32_to_bf16(v);
                }
            }
            if (gr1 < p.m) {
                ulong base = static_cast<ulong>(gr1) * p.n;
                if (gc0 < p.n) {
                    float v = p.alpha * c[mi][ni][2];
                    if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(y[base + gc0]), v);
                    y[base + gc0] = f32_to_bf16(v);
                }
                if (gc1 < p.n) {
                    float v = p.alpha * c[mi][ni][3];
                    if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(y[base + gc1]), v);
                    y[base + gc1] = f32_to_bf16(v);
                }
            }
        }
    }
}

// SM80+ Tensor Core `C_f32[M, N] = beta * C_f32 + alpha * A[K, M]^T @ B[K, N]` (`BM=32, BN=64`).
// Grid: (ceil(N / 64), ceil(M / 32), 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) bf16_gemm_tn_f32_nax(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    float* c_out,
    const GemmTrainParams p
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint BK_PAD = 36u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint wm_row = (warp_id >> 1) * 16u;
    const uint wn_row = (warp_id & 1u) * 32u;

    __shared__ bf16_t sA_T[BM * BK_PAD];
    __shared__ bf16_t sB_T[BN * BK_PAD];
#if __CUDA_ARCH__ < 800
    __shared__ float sWMax[4];
#endif

    float c[1][4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int r = 0; r < 4; ++r)
            c[0][ni][r] = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
#if __CUDA_ARCH__ < 800
        float av[8];
        float lmax = 0.0f;
#pragma unroll
        for (uint t = 0u; t < 8u; ++t) {
            uint idx = tid + t * 128u;
            uint lk = idx >> 5;
            uint lm = idx & 31u;
            uint gk = k0 + lk;
            uint gm = row0 + lm;
            float v = (gk < p.k && gm < p.m)
                ? bf16_to_f32(__ldg(a + static_cast<ulong>(gk) * p.m + gm))
                : 0.0f;
            av[t] = v;
            lmax = fmaxf(lmax, fabsf(v));
        }
        float bmax = tensa_sm75_block_max4(lmax, warp_id, lane, sWMax);
        float sc_a, inv_sc_a;
        tensa_sm75_pow2_scale(bmax, sc_a, inv_sc_a);
#pragma unroll
        for (uint t = 0u; t < 8u; ++t) {
            uint idx = tid + t * 128u;
            uint lk = idx >> 5;
            uint lm = idx & 31u;
            sA_T[lm * BK_PAD + lk] = tensa_f32_to_tc_smem(av[t] * sc_a);
        }
#else
        // Load A[K, M] slice [k0..+32, row0..+32] transposed into sA_T[32, 32]
        for (uint idx = tid; idx < BK * BM; idx += 128u) {
            uint lk = idx >> 5;
            uint lm = idx & 31u;
            uint gk = k0 + lk;
            uint gm = row0 + lm;
            sA_T[lm * BK_PAD + lk] = (gk < p.k && gm < p.m)
                ? tensa_bf16_to_tc_smem(__ldg(a + static_cast<ulong>(gk) * p.m + gm))
                : static_cast<bf16_t>(0u);
        }
#endif
        // Load B[K, N] slice [k0..+32, col0..+64] transposed into sB_T[64, 32]
        for (uint idx = tid; idx < BK * BN; idx += 128u) {
            uint lk = idx >> 6;
            uint ln = idx & 63u;
            uint gk = k0 + lk;
            uint gn = col0 + ln;
            sB_T[ln * BK_PAD + lk] = (gk < p.k && gn < p.n)
                ? tensa_bf16_to_tc_smem(__ldg(b + static_cast<ulong>(gk) * p.n + gn))
                : static_cast<bf16_t>(0u);
        }
        __syncthreads();

#if __CUDA_ARCH__ < 800
        float ct[1][4][4] = {{{0.0f}}};
        train_mma_warp_k32<1, BK_PAD>(sA_T, sB_T, wm_row, wn_row, gid, tid4, ct);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r)
                c[0][ni][r] = fmaf(ct[0][ni][r], inv_sc_a, c[0][ni][r]);
#else
        train_mma_warp_k32<1, BK_PAD>(sA_T, sB_T, wm_row, wn_row, gid, tid4, c);
#endif
        __syncthreads();
    }

    const uint gm0 = row0 + wm_row + gid;
    const uint gm1 = gm0 + 8u;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint gn0 = col0 + wn_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
        const uint gn1 = gn0 + 1u;
        if (gm0 < p.m) {
            ulong base = static_cast<ulong>(gm0) * p.n;
            if (gn0 < p.n) {
                float v = p.alpha * c[0][ni][0];
                if (p.beta != 0.0f) v = fmaf(p.beta, c_out[base + gn0], v);
                c_out[base + gn0] = v;
            }
            if (gn1 < p.n) {
                float v = p.alpha * c[0][ni][1];
                if (p.beta != 0.0f) v = fmaf(p.beta, c_out[base + gn1], v);
                c_out[base + gn1] = v;
            }
        }
        if (gm1 < p.m) {
            ulong base = static_cast<ulong>(gm1) * p.n;
            if (gn0 < p.n) {
                float v = p.alpha * c[0][ni][2];
                if (p.beta != 0.0f) v = fmaf(p.beta, c_out[base + gn0], v);
                c_out[base + gn0] = v;
            }
            if (gn1 < p.n) {
                float v = p.alpha * c[0][ni][3];
                if (p.beta != 0.0f) v = fmaf(p.beta, c_out[base + gn1], v);
                c_out[base + gn1] = v;
            }
        }
    }
}

// SM80+ Tensor Core FlashAttention-2 SDPA Backward Pass A: computes `dQ`, `lse`, `delta`.
// Grid: (ceil(head_dim / 256), ceil(q_len / 32), n_heads), Block: (128, 1, 1).
// Static SMEM: ~20.8 KiB (fits 2+ CTAs/SM on L4/A100/H100).
TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_dq_lse_nax_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* o,
    const bf16_t* do_in,
    bf16_t* dq,
    float* lse_out,
    float* delta_out,
    const SdpaBwdParams p
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint D_STEP = 64u;
    constexpr uint D_PAD = 68u;
    constexpr uint K_PAD = 36u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint d_start = tgid.x * 256u;
    const uint q_start = tgid.y * BQ;
    const uint h = tgid.z;
    if (q_start >= p.q_len || h >= p.n_heads || d_start >= p.head_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    const uint hd = p.head_dim;
    const uint d_chunk = min(256u, hd - d_start);
    const uint gqa = p.n_heads / p.kv_heads;
    const uint kvh = h / gqa;
    const ulong q_stride = static_cast<ulong>(p.n_heads) * hd;
    const ulong kv_stride = static_cast<ulong>(p.kv_heads) * hd;

    __shared__ bf16_t sA[BQ * D_PAD];     // 4,352 B (Q or dO slice [32, 64])
    __shared__ bf16_t sB[BK * D_PAD];     // 4,352 B (K or V slice [32, 64])
    __shared__ bf16_t sK_T[128 * K_PAD];  // 9,216 B (K transposed [128, 32] per half of d_chunk)
    __shared__ bf16_t sDS[BQ * K_PAD];    // 2,304 B (dS [32, 32])
    __shared__ float sS[BQ * K_PAD];      // 4,608 B (S [32, 32] for online LSE)
    __shared__ float sLse[BQ];
    __shared__ float sDelta[BQ];
    __shared__ float sRowMax[BQ];
    __shared__ float sRowSum[BQ];
#if __CUDA_ARCH__ < 800
    __shared__ float sWMax[4];
#endif

    // 1. Compute delta[r] = dot(O[r], dO[r]) and find K-loop union across the 32 queries
    for (uint r = warp_id; r < BQ; r += 4u) {
        uint qi = q_start + r;
        float acc = 0.0f;
        if (qi < p.q_len) {
            const bf16_t* o_row = o + static_cast<ulong>(qi) * q_stride + static_cast<ulong>(h) * hd;
            const bf16_t* do_row = do_in + static_cast<ulong>(qi) * q_stride + static_cast<ulong>(h) * hd;
            for (uint d = lane; d < hd; d += 32u) {
                acc = fmaf(bf16_to_f32(__ldg(o_row + d)), bf16_to_f32(__ldg(do_row + d)), acc);
            }
        }
        float sum = simd_sum(acc);
        if (lane == 0u) {
            sDelta[r] = sum;
            sRowMax[r] = -INFINITY;
            sRowSum[r] = 0.0f;
            if (tgid.x == 0u && qi < p.q_len) {
                delta_out[static_cast<ulong>(qi) * p.n_heads + h] = sum;
            }
        }
    }
    __syncthreads();

    uint k_lo_blk = p.kv_len;
    uint k_hi_blk = 0u;
    for (uint r = 0u; r < BQ; ++r) {
        uint qi = q_start + r;
        if (qi < p.q_len) {
            uint2 kr = tensa_sdpa_k_range(qi, p);
            k_lo_blk = min(k_lo_blk, kr.x);
            k_hi_blk = max(k_hi_blk, kr.y);
        }
    }
    uint k_begin = (k_lo_blk / BK) * BK;

    const uint wm_s = (warp_id >> 1) * 16u;
    const uint wn_s = (warp_id & 1u) * 16u;

    // 2. Pass 1: exact online LSE across all valid K blocks via Tensor Core S = Q @ K^T
    for (uint k0 = k_begin; k0 < k_hi_blk; k0 += BK) {
        float s_acc[2][4];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r)
                s_acc[ni][r] = 0.0f;

        for (uint dd = 0u; dd < hd; dd += D_STEP) {
            for (uint idx = tid; idx < BQ * D_STEP; idx += 128u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                uint qi = q_start + r;
                sA[r * D_PAD + c] = (qi < p.q_len && dd + c < hd)
                    ? tensa_bf16_to_tc_smem(__ldg(q + static_cast<ulong>(qi) * q_stride + static_cast<ulong>(h) * hd + dd + c))
                    : static_cast<bf16_t>(0u);
            }
            for (uint idx = tid; idx < BK * D_STEP; idx += 128u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                uint kj = k0 + r;
                sB[r * D_PAD + c] = (kj < p.kv_len && dd + c < hd)
                    ? tensa_bf16_to_tc_smem(__ldg(k + static_cast<ulong>(kj) * kv_stride + static_cast<ulong>(kvh) * hd + dd + c))
                    : static_cast<bf16_t>(0u);
            }
            __syncthreads();

#pragma unroll
            for (uint kk = 0u; kk < D_STEP; kk += 16u) {
                uint c0 = kk + tid4 * 2u;
                uint c1 = c0 + 8u;
                const bf16_t* ap0 = sA + (wm_s + gid) * D_PAD;
                const bf16_t* ap1 = sA + (wm_s + gid + 8u) * D_PAD;
                uint af[4] = {
                    tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                    tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                    tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                    tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                };
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const bf16_t* bp = sB + (wn_s + static_cast<uint>(ni) * 8u + gid) * D_PAD;
                    uint bf[2] = {
                        tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                        tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                    };
                    tensa_mma_m16n8k16_tc(s_acc[ni], af, bf, s_acc[ni]);
                }
            }
            __syncthreads();
        }

        // Write S[32, 32] to SMEM
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            uint r0 = wm_s + gid;
            uint r1 = r0 + 8u;
            uint c0 = wn_s + static_cast<uint>(ni) * 8u + tid4 * 2u;
            sS[r0 * K_PAD + c0] = s_acc[ni][0] * p.scale;
            sS[r0 * K_PAD + c0 + 1u] = s_acc[ni][1] * p.scale;
            sS[r1 * K_PAD + c0] = s_acc[ni][2] * p.scale;
            sS[r1 * K_PAD + c0 + 1u] = s_acc[ni][3] * p.scale;
        }
        __syncthreads();

        // Update online row max & sum (1 thread per Q row)
        if (tid < BQ) {
            uint qi = q_start + tid;
            if (qi < p.q_len) {
                uint2 kr = tensa_sdpa_k_range(qi, p);
                float m_cur = sRowMax[tid];
                float l_cur = sRowSum[tid];
                float m_blk = m_cur;
                for (uint c = 0u; c < BK; ++c) {
                    uint kj = k0 + c;
                    if (kj >= kr.x && kj < kr.y) {
                        m_blk = fmaxf(m_blk, sS[tid * K_PAD + c]);
                    }
                }
                if (m_blk > -INFINITY) {
                    float resc = (m_cur > -INFINITY) ? expf(m_cur - m_blk) : 0.0f;
                    l_cur *= resc;
                    for (uint c = 0u; c < BK; ++c) {
                        uint kj = k0 + c;
                        if (kj >= kr.x && kj < kr.y) {
                            l_cur += expf(sS[tid * K_PAD + c] - m_blk);
                        }
                    }
                    sRowMax[tid] = m_blk;
                    sRowSum[tid] = l_cur;
                }
            }
        }
        __syncthreads();
    }

    if (tid < BQ) {
        uint qi = q_start + tid;
        float lse = (sRowSum[tid] > 0.0f) ? (sRowMax[tid] + logf(sRowSum[tid])) : -INFINITY;
        sLse[tid] = lse;
        if (tgid.x == 0u && qi < p.q_len) {
            lse_out[static_cast<ulong>(qi) * p.n_heads + h] = lse;
        }
    }
    __syncthreads();

    // 3. Pass 2: accumulate dQ[32, d_chunk] in FP32 registers across all valid K blocks
    // 4 warps = 2 (M: 16 rows each) x 2 (D: 128 cols each = 16 m16n8k16 tiles)
    float dq_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt)
#pragma unroll
        for (int r = 0; r < 4; ++r)
            dq_acc[nt][r] = 0.0f;

    const uint wn_d = (warp_id & 1u) * 128u;

    for (uint k0 = k_begin; k0 < k_hi_blk; k0 += BK) {
        float s_acc[2][4];
        float dp_acc[2][4];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s_acc[ni][r] = 0.0f;
                dp_acc[ni][r] = 0.0f;
            }

        for (uint dd = 0u; dd < hd; dd += D_STEP) {
            // S += Q @ K^T
            for (uint idx = tid; idx < BQ * D_STEP; idx += 128u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                uint qi = q_start + r;
                sA[r * D_PAD + c] = (qi < p.q_len && dd + c < hd)
                    ? tensa_bf16_to_tc_smem(__ldg(q + static_cast<ulong>(qi) * q_stride + static_cast<ulong>(h) * hd + dd + c))
                    : static_cast<bf16_t>(0u);
            }
            for (uint idx = tid; idx < BK * D_STEP; idx += 128u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                uint kj = k0 + r;
                sB[r * D_PAD + c] = (kj < p.kv_len && dd + c < hd)
                    ? tensa_bf16_to_tc_smem(__ldg(k + static_cast<ulong>(kj) * kv_stride + static_cast<ulong>(kvh) * hd + dd + c))
                    : static_cast<bf16_t>(0u);
            }
            __syncthreads();

#pragma unroll
            for (uint kk = 0u; kk < D_STEP; kk += 16u) {
                uint c0 = kk + tid4 * 2u;
                uint c1 = c0 + 8u;
                const bf16_t* ap0 = sA + (wm_s + gid) * D_PAD;
                const bf16_t* ap1 = sA + (wm_s + gid + 8u) * D_PAD;
                uint af[4] = {
                    tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                    tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                    tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                    tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                };
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const bf16_t* bp = sB + (wn_s + static_cast<uint>(ni) * 8u + gid) * D_PAD;
                    uint bf[2] = {
                        tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                        tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                    };
                    tensa_mma_m16n8k16_tc(s_acc[ni], af, bf, s_acc[ni]);
                }
            }
            __syncthreads();

            // dP += dO @ V^T
            for (uint idx = tid; idx < BQ * D_STEP; idx += 128u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                uint qi = q_start + r;
                sA[r * D_PAD + c] = (qi < p.q_len && dd + c < hd)
                    ? tensa_bf16_to_tc_smem(__ldg(do_in + static_cast<ulong>(qi) * q_stride + static_cast<ulong>(h) * hd + dd + c))
                    : static_cast<bf16_t>(0u);
            }
            for (uint idx = tid; idx < BK * D_STEP; idx += 128u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                uint kj = k0 + r;
                sB[r * D_PAD + c] = (kj < p.kv_len && dd + c < hd)
                    ? tensa_bf16_to_tc_smem(__ldg(v + static_cast<ulong>(kj) * kv_stride + static_cast<ulong>(kvh) * hd + dd + c))
                    : static_cast<bf16_t>(0u);
            }
            __syncthreads();

#pragma unroll
            for (uint kk = 0u; kk < D_STEP; kk += 16u) {
                uint c0 = kk + tid4 * 2u;
                uint c1 = c0 + 8u;
                const bf16_t* ap0 = sA + (wm_s + gid) * D_PAD;
                const bf16_t* ap1 = sA + (wm_s + gid + 8u) * D_PAD;
                uint af[4] = {
                    tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                    tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                    tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                    tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                };
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const bf16_t* bp = sB + (wn_s + static_cast<uint>(ni) * 8u + gid) * D_PAD;
                    uint bf[2] = {
                        tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                        tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                    };
                    tensa_mma_m16n8k16_tc(dp_acc[ni], af, bf, dp_acc[ni]);
                }
            }
            __syncthreads();
        }

        // Convert (S, dP) -> TC-SMEM dS[32, 32] in sDS
        uint r0 = wm_s + gid;
        uint r1 = r0 + 8u;
        uint qi0 = q_start + r0;
        uint qi1 = q_start + r1;
        uint2 kr0 = (qi0 < p.q_len) ? tensa_sdpa_k_range(qi0, p) : make_uint2(0u, 0u);
        uint2 kr1 = (qi1 < p.q_len) ? tensa_sdpa_k_range(qi1, p) : make_uint2(0u, 0u);
        float lse0 = sLse[r0], del0 = sDelta[r0];
        float lse1 = sLse[r1], del1 = sDelta[r1];
#if __CUDA_ARCH__ < 800
        float ds_vals[2][4];
        float ds_lmax = 0.0f;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            uint c0 = wn_s + static_cast<uint>(ni) * 8u + tid4 * 2u;
            uint kj0 = k0 + c0;
            uint kj1 = kj0 + 1u;
            ds_vals[ni][0] = (kj0 >= kr0.x && kj0 < kr0.y) ? expf(s_acc[ni][0] * p.scale - lse0) * (dp_acc[ni][0] - del0) * p.scale : 0.0f;
            ds_vals[ni][1] = (kj1 >= kr0.x && kj1 < kr0.y) ? expf(s_acc[ni][1] * p.scale - lse0) * (dp_acc[ni][1] - del0) * p.scale : 0.0f;
            ds_vals[ni][2] = (kj0 >= kr1.x && kj0 < kr1.y) ? expf(s_acc[ni][2] * p.scale - lse1) * (dp_acc[ni][2] - del1) * p.scale : 0.0f;
            ds_vals[ni][3] = (kj1 >= kr1.x && kj1 < kr1.y) ? expf(s_acc[ni][3] * p.scale - lse1) * (dp_acc[ni][3] - del1) * p.scale : 0.0f;
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) ds_lmax = fmaxf(ds_lmax, fabsf(ds_vals[ni][rr]));
        }
        float ds_bmax = tensa_sm75_block_max4(ds_lmax, warp_id, lane, sWMax);
        float sc_ds, inv_sc_ds;
        tensa_sm75_pow2_scale(ds_bmax, sc_ds, inv_sc_ds);
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            uint c0 = wn_s + static_cast<uint>(ni) * 8u + tid4 * 2u;
            sDS[r0 * K_PAD + c0] = tensa_f32_to_tc_smem(ds_vals[ni][0] * sc_ds);
            sDS[r0 * K_PAD + c0 + 1u] = tensa_f32_to_tc_smem(ds_vals[ni][1] * sc_ds);
            sDS[r1 * K_PAD + c0] = tensa_f32_to_tc_smem(ds_vals[ni][2] * sc_ds);
            sDS[r1 * K_PAD + c0 + 1u] = tensa_f32_to_tc_smem(ds_vals[ni][3] * sc_ds);
        }
#else
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            uint c0 = wn_s + static_cast<uint>(ni) * 8u + tid4 * 2u;
            uint kj0 = k0 + c0;
            uint kj1 = kj0 + 1u;
            float ds00 = (kj0 >= kr0.x && kj0 < kr0.y) ? expf(s_acc[ni][0] * p.scale - lse0) * (dp_acc[ni][0] - del0) * p.scale : 0.0f;
            float ds01 = (kj1 >= kr0.x && kj1 < kr0.y) ? expf(s_acc[ni][1] * p.scale - lse0) * (dp_acc[ni][1] - del0) * p.scale : 0.0f;
            float ds10 = (kj0 >= kr1.x && kj0 < kr1.y) ? expf(s_acc[ni][2] * p.scale - lse1) * (dp_acc[ni][2] - del1) * p.scale : 0.0f;
            float ds11 = (kj1 >= kr1.x && kj1 < kr1.y) ? expf(s_acc[ni][3] * p.scale - lse1) * (dp_acc[ni][3] - del1) * p.scale : 0.0f;
            sDS[r0 * K_PAD + c0] = tensa_f32_to_tc_smem(ds00);
            sDS[r0 * K_PAD + c0 + 1u] = tensa_f32_to_tc_smem(ds01);
            sDS[r1 * K_PAD + c0] = tensa_f32_to_tc_smem(ds10);
            sDS[r1 * K_PAD + c0 + 1u] = tensa_f32_to_tc_smem(ds11);
        }
#endif
        __syncthreads();

        // Accumulate dQ += dS[32, 32] @ K[32, d_chunk] in two 128-col halves (zero extra SMEM)
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            uint d_half_off = half_idx * 128u;
            if (d_half_off >= d_chunk) break;
            for (uint idx = tid; idx < BK * 128u; idx += 128u) {
                uint lk = idx >> 7;
                uint ld = idx & 127u;
                uint kj = k0 + lk;
                uint gd = d_start + d_half_off + ld;
                sK_T[ld * K_PAD + lk] = (kj < p.kv_len && gd < hd)
                    ? tensa_bf16_to_tc_smem(__ldg(k + static_cast<ulong>(kj) * kv_stride + static_cast<ulong>(kvh) * hd + gd))
                    : static_cast<bf16_t>(0u);
            }
            __syncthreads();

            if (wn_d == d_half_off) {
#if __CUDA_ARCH__ < 800
                float dq_k[16][4];
#pragma unroll
                for (int nt = 0; nt < 16; ++nt)
#pragma unroll
                    for (int rr = 0; rr < 4; ++rr)
                        dq_k[nt][rr] = 0.0f;
#endif
#pragma unroll
                for (uint kk = 0u; kk < BK; kk += 16u) {
                    uint c0 = kk + tid4 * 2u;
                    uint c1 = c0 + 8u;
                    const bf16_t* ap0 = sDS + (wm_s + gid) * K_PAD;
                    const bf16_t* ap1 = sDS + (wm_s + gid + 8u) * K_PAD;
                    uint af[4] = {
                        tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                        tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                        tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                        tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                    };
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        const bf16_t* bp = sK_T + (static_cast<uint>(nt) * 8u + gid) * K_PAD;
                        uint bf[2] = {
                            tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                            tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                        };
#if __CUDA_ARCH__ < 800
                        tensa_mma_m16n8k16_tc(dq_k[nt], af, bf, dq_k[nt]);
#else
                        tensa_mma_m16n8k16_tc(dq_acc[nt], af, bf, dq_acc[nt]);
#endif
                    }
                }
#if __CUDA_ARCH__ < 800
#pragma unroll
                for (int nt = 0; nt < 16; ++nt)
#pragma unroll
                    for (int rr = 0; rr < 4; ++rr)
                        dq_acc[nt][rr] = fmaf(dq_k[nt][rr], inv_sc_ds, dq_acc[nt][rr]);
#endif
            }
            __syncthreads();
        }
    }

    // 4. Write BF16 dQ[32, d_chunk]
    const uint gr0 = q_start + wm_s + gid;
    const uint gr1 = gr0 + 8u;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const uint gd0 = d_start + wn_d + static_cast<uint>(nt) * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < p.q_len) {
            ulong base = static_cast<ulong>(gr0) * q_stride + static_cast<ulong>(h) * hd;
            if (gd0 < hd) dq[base + gd0] = f32_to_bf16(dq_acc[nt][0]);
            if (gd1 < hd) dq[base + gd1] = f32_to_bf16(dq_acc[nt][1]);
        }
        if (gr1 < p.q_len) {
            ulong base = static_cast<ulong>(gr1) * q_stride + static_cast<ulong>(h) * hd;
            if (gd0 < hd) dq[base + gd0] = f32_to_bf16(dq_acc[nt][2]);
            if (gd1 < hd) dq[base + gd1] = f32_to_bf16(dq_acc[nt][3]);
        }
    }
}

// SM80+ Tensor Core FlashAttention-2 SDPA Backward Pass B: computes FP32 `dK` and `dV`
// (`[kv_len, kv_heads, head_dim]`) with zero atomics and optional `accumulate_kv`.
// Grid: (ceil(head_dim / 256), ceil(kv_len / 16), kv_heads), Block: (128, 1, 1).
// Static SMEM: ~27.6 KiB (fits 2 CTAs/SM on L4/A100/H100).
TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_dkv_nax_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* do_in,
    const float* lse_in,
    const float* delta_in,
    float* dk_f32,
    float* dv_f32,
    const SdpaBwdParams p
) {
    constexpr uint BK = 16u;
    constexpr uint BQ = 32u;
    constexpr uint D_STEP = 64u;
    constexpr uint D_PAD = 68u;
    constexpr uint Q_PAD = 36u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint d_start = tgid.x * 256u;
    const uint k_start = tgid.y * BK;
    const uint kvh = tgid.z;
    if (k_start >= p.kv_len || kvh >= p.kv_heads || d_start >= p.head_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    const uint hd = p.head_dim;
    const uint d_chunk = min(256u, hd - d_start);
    const uint gqa = p.n_heads / p.kv_heads;
    const ulong q_stride = static_cast<ulong>(p.n_heads) * hd;
    const ulong kv_stride = static_cast<ulong>(p.kv_heads) * hd;

    __shared__ bf16_t sKV[BK * D_PAD];     // 2,176 B (K or V [16, 64])
    __shared__ bf16_t sQ[BQ * D_PAD];      // 4,352 B (Q or dO [32, 64])
    __shared__ bf16_t sB_T[256 * Q_PAD];   // 18,432 B (dO or Q transposed [256, 32])
    __shared__ bf16_t sP_T[BK * Q_PAD];    // 1,152 B (P^T [16, 32])
    __shared__ bf16_t sDS_T[BK * Q_PAD];   // 1,152 B (dS^T [16, 32])
#if __CUDA_ARCH__ < 800
    __shared__ float sWMax[4];
#endif

    // 4 warps split D_CHUNK (256): each warp owns 16 KV rows x 64 D-cols = 8 m16n8k16 tiles
    float dk_acc[8][4];
    float dv_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            dk_acc[nt][r] = 0.0f;
            dv_acc[nt][r] = 0.0f;
        }

    uint q_lo_blk = p.q_len;
    uint q_hi_blk = 0u;
    for (uint r = 0u; r < BK; ++r) {
        uint kj = k_start + r;
        if (kj < p.kv_len) {
            uint2 qr = tensa_sdpa_q_range(kj, p);
            q_lo_blk = min(q_lo_blk, qr.x);
            q_hi_blk = max(q_hi_blk, qr.y);
        }
    }
    uint q_begin = (q_lo_blk / BQ) * BQ;

    for (uint h = kvh * gqa; h < (kvh + 1u) * gqa; ++h) {
        for (uint q0 = q_begin; q0 < q_hi_blk; q0 += BQ) {
            // Each warp owns 16 KV rows x 8 Q cols (1 m16n8k16 tile) of S^T and dP^T
            float st_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dpt_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint q_warp_off = warp_id * 8u;

            for (uint dd = 0u; dd < hd; dd += D_STEP) {
                // S^T += K[16, 64] @ Q[32, 64]^T
                for (uint idx = tid; idx < BK * D_STEP; idx += 128u) {
                    uint r = idx >> 6;
                    uint c = idx & 63u;
                    uint kj = k_start + r;
                    sKV[r * D_PAD + c] = (kj < p.kv_len && dd + c < hd)
                        ? tensa_bf16_to_tc_smem(__ldg(k + static_cast<ulong>(kj) * kv_stride + static_cast<ulong>(kvh) * hd + dd + c))
                        : static_cast<bf16_t>(0u);
                }
                for (uint idx = tid; idx < BQ * D_STEP; idx += 128u) {
                    uint r = idx >> 6;
                    uint c = idx & 63u;
                    uint qi = q0 + r;
                    sQ[r * D_PAD + c] = (qi < p.q_len && dd + c < hd)
                        ? tensa_bf16_to_tc_smem(__ldg(q + static_cast<ulong>(qi) * q_stride + static_cast<ulong>(h) * hd + dd + c))
                        : static_cast<bf16_t>(0u);
                }
                __syncthreads();

#pragma unroll
                for (uint kk = 0u; kk < D_STEP; kk += 16u) {
                    uint c0 = kk + tid4 * 2u;
                    uint c1 = c0 + 8u;
                    const bf16_t* ap0 = sKV + gid * D_PAD;
                    const bf16_t* ap1 = sKV + (gid + 8u) * D_PAD;
                    uint af[4] = {
                        tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                        tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                        tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                        tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                    };
                    const bf16_t* bp = sQ + (q_warp_off + gid) * D_PAD;
                    uint bf[2] = {
                        tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                        tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                    };
                    tensa_mma_m16n8k16_tc(st_acc, af, bf, st_acc);
                }
                __syncthreads();

                // dP^T += V[16, 64] @ dO[32, 64]^T
                for (uint idx = tid; idx < BK * D_STEP; idx += 128u) {
                    uint r = idx >> 6;
                    uint c = idx & 63u;
                    uint kj = k_start + r;
                    sKV[r * D_PAD + c] = (kj < p.kv_len && dd + c < hd)
                        ? tensa_bf16_to_tc_smem(__ldg(v + static_cast<ulong>(kj) * kv_stride + static_cast<ulong>(kvh) * hd + dd + c))
                        : static_cast<bf16_t>(0u);
                }
                for (uint idx = tid; idx < BQ * D_STEP; idx += 128u) {
                    uint r = idx >> 6;
                    uint c = idx & 63u;
                    uint qi = q0 + r;
                    sQ[r * D_PAD + c] = (qi < p.q_len && dd + c < hd)
                        ? tensa_bf16_to_tc_smem(__ldg(do_in + static_cast<ulong>(qi) * q_stride + static_cast<ulong>(h) * hd + dd + c))
                        : static_cast<bf16_t>(0u);
                }
                __syncthreads();

#pragma unroll
                for (uint kk = 0u; kk < D_STEP; kk += 16u) {
                    uint c0 = kk + tid4 * 2u;
                    uint c1 = c0 + 8u;
                    const bf16_t* ap0 = sKV + gid * D_PAD;
                    const bf16_t* ap1 = sKV + (gid + 8u) * D_PAD;
                    uint af[4] = {
                        tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                        tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                        tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                        tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                    };
                    const bf16_t* bp = sQ + (q_warp_off + gid) * D_PAD;
                    uint bf[2] = {
                        tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                        tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                    };
                    tensa_mma_m16n8k16_tc(dpt_acc, af, bf, dpt_acc);
                }
                __syncthreads();
            }

            // Convert (S^T, dP^T) -> TC-SMEM P^T[16, 32] and dS^T[16, 32]
            const uint kr0 = gid;
            const uint kr1 = gid + 8u;
            const uint kj0 = k_start + kr0;
            const uint kj1 = k_start + kr1;
            const uint qc0 = q_warp_off + tid4 * 2u;
            const uint qc1 = qc0 + 1u;
            const uint qi0 = q0 + qc0;
            const uint qi1 = q0 + qc1;
            uint2 qr0 = (kj0 < p.kv_len) ? tensa_sdpa_q_range(kj0, p) : make_uint2(0u, 0u);
            uint2 qr1 = (kj1 < p.kv_len) ? tensa_sdpa_q_range(kj1, p) : make_uint2(0u, 0u);
            float lse_q0 = (qi0 < p.q_len) ? lse_in[static_cast<ulong>(qi0) * p.n_heads + h] : 0.0f;
            float del_q0 = (qi0 < p.q_len) ? delta_in[static_cast<ulong>(qi0) * p.n_heads + h] : 0.0f;
            float lse_q1 = (qi1 < p.q_len) ? lse_in[static_cast<ulong>(qi1) * p.n_heads + h] : 0.0f;
            float del_q1 = (qi1 < p.q_len) ? delta_in[static_cast<ulong>(qi1) * p.n_heads + h] : 0.0f;

            float p00 = (qi0 >= qr0.x && qi0 < qr0.y) ? expf(st_acc[0] * p.scale - lse_q0) : 0.0f;
            float p01 = (qi1 >= qr0.x && qi1 < qr0.y) ? expf(st_acc[1] * p.scale - lse_q1) : 0.0f;
            float p10 = (qi0 >= qr1.x && qi0 < qr1.y) ? expf(st_acc[2] * p.scale - lse_q0) : 0.0f;
            float p11 = (qi1 >= qr1.x && qi1 < qr1.y) ? expf(st_acc[3] * p.scale - lse_q1) : 0.0f;

            float ds00 = p00 * (dpt_acc[0] - del_q0) * p.scale;
            float ds01 = p01 * (dpt_acc[1] - del_q1) * p.scale;
            float ds10 = p10 * (dpt_acc[2] - del_q0) * p.scale;
            float ds11 = p11 * (dpt_acc[3] - del_q1) * p.scale;

            sP_T[kr0 * Q_PAD + qc0] = tensa_f32_to_tc_smem(p00);
            sP_T[kr0 * Q_PAD + qc1] = tensa_f32_to_tc_smem(p01);
            sP_T[kr1 * Q_PAD + qc0] = tensa_f32_to_tc_smem(p10);
            sP_T[kr1 * Q_PAD + qc1] = tensa_f32_to_tc_smem(p11);
#if __CUDA_ARCH__ < 800
            float ds_lmax = fmaxf(fmaxf(fabsf(ds00), fabsf(ds01)), fmaxf(fabsf(ds10), fabsf(ds11)));
            float ds_bmax = tensa_sm75_block_max4(ds_lmax, warp_id, lane, sWMax);
            float sc_ds, inv_sc_ds;
            tensa_sm75_pow2_scale(ds_bmax, sc_ds, inv_sc_ds);
            sDS_T[kr0 * Q_PAD + qc0] = tensa_f32_to_tc_smem(ds00 * sc_ds);
            sDS_T[kr0 * Q_PAD + qc1] = tensa_f32_to_tc_smem(ds01 * sc_ds);
            sDS_T[kr1 * Q_PAD + qc0] = tensa_f32_to_tc_smem(ds10 * sc_ds);
            sDS_T[kr1 * Q_PAD + qc1] = tensa_f32_to_tc_smem(ds11 * sc_ds);
#else
            sDS_T[kr0 * Q_PAD + qc0] = tensa_f32_to_tc_smem(ds00);
            sDS_T[kr0 * Q_PAD + qc1] = tensa_f32_to_tc_smem(ds01);
            sDS_T[kr1 * Q_PAD + qc0] = tensa_f32_to_tc_smem(ds10);
            sDS_T[kr1 * Q_PAD + qc1] = tensa_f32_to_tc_smem(ds11);
#endif
            __syncthreads();

            // dV += P^T[16, 32] @ dO[32, d_chunk]
            for (uint idx = tid; idx < BQ * d_chunk; idx += 128u) {
                uint lq = idx / d_chunk;
                uint ld = idx % d_chunk;
                uint qi = q0 + lq;
                sB_T[ld * Q_PAD + lq] = (qi < p.q_len)
                    ? tensa_bf16_to_tc_smem(__ldg(do_in + static_cast<ulong>(qi) * q_stride + static_cast<ulong>(h) * hd + d_start + ld))
                    : static_cast<bf16_t>(0u);
            }
            __syncthreads();

            const uint w_d0 = warp_id * 64u;
            if (w_d0 < d_chunk) {
#pragma unroll
                for (uint kk = 0u; kk < BQ; kk += 16u) {
                    uint c0 = kk + tid4 * 2u;
                    uint c1 = c0 + 8u;
                    const bf16_t* ap0 = sP_T + gid * Q_PAD;
                    const bf16_t* ap1 = sP_T + (gid + 8u) * Q_PAD;
                    uint af[4] = {
                        tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                        tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                        tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                        tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                    };
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        uint ld = w_d0 + static_cast<uint>(nt) * 8u + gid;
                        const bf16_t* bp = sB_T + min(ld, d_chunk - 1u) * Q_PAD;
                        uint bf[2] = {
                            tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                            tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                        };
                        tensa_mma_m16n8k16_tc(dv_acc[nt], af, bf, dv_acc[nt]);
                    }
                }
            }
            __syncthreads();

            // dK += dS^T[16, 32] @ Q[32, d_chunk]
            for (uint idx = tid; idx < BQ * d_chunk; idx += 128u) {
                uint lq = idx / d_chunk;
                uint ld = idx % d_chunk;
                uint qi = q0 + lq;
                sB_T[ld * Q_PAD + lq] = (qi < p.q_len)
                    ? tensa_bf16_to_tc_smem(__ldg(q + static_cast<ulong>(qi) * q_stride + static_cast<ulong>(h) * hd + d_start + ld))
                    : static_cast<bf16_t>(0u);
            }
            __syncthreads();

            if (w_d0 < d_chunk) {
#if __CUDA_ARCH__ < 800
                float dk_k[8][4];
#pragma unroll
                for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                    for (int rr = 0; rr < 4; ++rr)
                        dk_k[nt][rr] = 0.0f;
#endif
#pragma unroll
                for (uint kk = 0u; kk < BQ; kk += 16u) {
                    uint c0 = kk + tid4 * 2u;
                    uint c1 = c0 + 8u;
                    const bf16_t* ap0 = sDS_T + gid * Q_PAD;
                    const bf16_t* ap1 = sDS_T + (gid + 8u) * Q_PAD;
                    uint af[4] = {
                        tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                        tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                        tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                        tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                    };
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        uint ld = w_d0 + static_cast<uint>(nt) * 8u + gid;
                        const bf16_t* bp = sB_T + min(ld, d_chunk - 1u) * Q_PAD;
                        uint bf[2] = {
                            tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                            tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                        };
#if __CUDA_ARCH__ < 800
                        tensa_mma_m16n8k16_tc(dk_k[nt], af, bf, dk_k[nt]);
#else
                        tensa_mma_m16n8k16_tc(dk_acc[nt], af, bf, dk_acc[nt]);
#endif
                    }
                }
#if __CUDA_ARCH__ < 800
#pragma unroll
                for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                    for (int rr = 0; rr < 4; ++rr)
                        dk_acc[nt][rr] = fmaf(dk_k[nt][rr], inv_sc_ds, dk_acc[nt][rr]);
#endif
            }
            __syncthreads();
        }
    }

    // Write FP32 dK and dV
    const uint gk0 = k_start + gid;
    const uint gk1 = gk0 + 8u;
    const uint w_d0 = warp_id * 64u;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const uint gd0 = d_start + w_d0 + static_cast<uint>(nt) * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gk0 < p.kv_len) {
            ulong base = static_cast<ulong>(gk0) * kv_stride + static_cast<ulong>(kvh) * hd;
            if (gd0 < hd) {
                dk_f32[base + gd0] = (p.accumulate_kv != 0u) ? (dk_f32[base + gd0] + dk_acc[nt][0]) : dk_acc[nt][0];
                dv_f32[base + gd0] = (p.accumulate_kv != 0u) ? (dv_f32[base + gd0] + dv_acc[nt][0]) : dv_acc[nt][0];
            }
            if (gd1 < hd) {
                dk_f32[base + gd1] = (p.accumulate_kv != 0u) ? (dk_f32[base + gd1] + dk_acc[nt][1]) : dk_acc[nt][1];
                dv_f32[base + gd1] = (p.accumulate_kv != 0u) ? (dv_f32[base + gd1] + dv_acc[nt][1]) : dv_acc[nt][1];
            }
        }
        if (gk1 < p.kv_len) {
            ulong base = static_cast<ulong>(gk1) * kv_stride + static_cast<ulong>(kvh) * hd;
            if (gd0 < hd) {
                dk_f32[base + gd0] = (p.accumulate_kv != 0u) ? (dk_f32[base + gd0] + dk_acc[nt][2]) : dk_acc[nt][2];
                dv_f32[base + gd0] = (p.accumulate_kv != 0u) ? (dv_f32[base + gd0] + dv_acc[nt][2]) : dv_acc[nt][2];
            }
            if (gd1 < hd) {
                dk_f32[base + gd1] = (p.accumulate_kv != 0u) ? (dk_f32[base + gd1] + dk_acc[nt][3]) : dk_acc[nt][3];
                dv_f32[base + gd1] = (p.accumulate_kv != 0u) ? (dv_f32[base + gd1] + dv_acc[nt][3]) : dv_acc[nt][3];
            }
        }
    }
}

#endif  // __CUDA_ARCH__ >= 750

// ============================================================================
// 10. Zero-Materialization Fused QLoRA Affine Q4/Q8 Forward (NT) & Backward (NN)
//     (`clade:RES-233`, P1: SM80+ Tensor Core MMA + SM75 SIMT fallback)
// ============================================================================

__device__ __forceinline__ uint qtrain_group_shift(uint g) {
    return static_cast<uint>(__ffs(static_cast<int>(g)) - 1);
}

template <int BITS>
__device__ __forceinline__ void qtrain_load8(const uchar* row_bytes, uint k_idx, float (&w)[8]);

template <>
__device__ __forceinline__ void qtrain_load8<4>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    uint packed = __ldg(reinterpret_cast<const uint*>(row_bytes + (k_idx >> 1)));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        w[i] = static_cast<float>((packed >> (4 * i)) & 0xFu);
    }
}

template <>
__device__ __forceinline__ void qtrain_load8<8>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    const uint* p = reinterpret_cast<const uint*>(row_bytes + k_idx);
    uint a = __ldg(p);
    uint b = __ldg(p + 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = static_cast<float>((a >> (8 * i)) & 0xFFu);
        w[i + 4] = static_cast<float>((b >> (8 * i)) & 0xFFu);
    }
}

template <int BITS>
__device__ __forceinline__ float qtrain_load1(const uchar* row_bytes, uint k_idx) {
    if (BITS == 4) {
        uchar b = __ldg(row_bytes + (k_idx >> 1));
        return static_cast<float>(((k_idx & 1u) == 0u) ? (b & 0xFu) : (b >> 4));
    }
    return static_cast<float>(__ldg(row_bytes + k_idx));
}

template <int BITS>
__device__ __forceinline__ void qmv_nt_impl(
    const bf16_t* x,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* y,
    const QuantTrainParams& p,
    uint tid,
    uint tgid_x
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint row = tgid_x * 4u + sg;
    if (row >= p.n) return;

    uint g_shift = qtrain_group_shift(p.group_size);
    uint n_groups = p.k >> g_shift;
    ulong row_bytes = (static_cast<ulong>(p.k) * static_cast<ulong>(BITS)) >> 3;
    const uchar* w_row = w_q + static_cast<ulong>(row) * row_bytes;
    const bf16_t* s_row = scales + static_cast<ulong>(row) * n_groups;
    const bf16_t* b_row = biases + static_cast<ulong>(row) * n_groups;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k_base = 0u; k_base < p.k; k_base += 256u) {
        uint k_idx = k_base + lane * 8u;
        if (k_idx < p.k) {
            float wv[8];
            qtrain_load8<BITS>(w_row, k_idx, wv);
            uint g_idx = k_idx >> g_shift;
            float sc = bf16_to_f32(__ldg(s_row + g_idx));
            float bi = bf16_to_f32(__ldg(b_row + g_idx));
            for (uint mi = 0u; mi < p.m; ++mi) {
                const bf16_t* xp = x + static_cast<ulong>(mi) * p.k + k_idx;
                float xv[8];
                float xsum = 0.0f;
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    xv[i] = bf16_to_f32(__ldg(xp + i));
                    xsum += xv[i];
                }
                float d0 = fmaf(wv[0], xv[0], fmaf(wv[2], xv[2], fmaf(wv[4], xv[4], wv[6] * xv[6])));
                float d1 = fmaf(wv[1], xv[1], fmaf(wv[3], xv[3], fmaf(wv[5], xv[5], wv[7] * xv[7])));
                acc[mi] = fmaf(d0 + d1, sc, fmaf(xsum, bi, acc[mi]));
            }
        }
    }

    for (uint mi = 0u; mi < p.m; ++mi) {
        float tot = simd_sum(acc[mi]);
        if (lane == 0u) {
            ulong idx = static_cast<ulong>(mi) * p.n + row;
            float out = p.alpha * tot;
            if (p.beta != 0.0f) {
                out = fmaf(p.beta, bf16_to_f32(y[idx]), out);
            }
            y[idx] = f32_to_bf16(out);
        }
    }
}

TENSA_KERNEL qmv_nt_4b_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* y,
    const QuantTrainParams p
) {
    qmv_nt_impl<4>(x, w_q, scales, biases, y, p, thread_index_in_threadgroup(), threadgroup_position_in_grid().x);
}

TENSA_KERNEL qmv_nt_8b_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* y,
    const QuantTrainParams p
) {
    qmv_nt_impl<8>(x, w_q, scales, biases, y, p, thread_index_in_threadgroup(), threadgroup_position_in_grid().x);
}

template <int BITS>
__device__ __forceinline__ void qmv_nn_impl(
    const bf16_t* dy,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* dx,
    const QuantTrainParams& p,
    uint tx,
    uint ty,
    uint tgid_x
) {
    uint k_base = tgid_x * 64u + tx * 8u;
    uint g_shift = qtrain_group_shift(p.group_size);
    uint n_groups = p.k >> g_shift;
    ulong row_bytes = (static_cast<ulong>(p.k) * static_cast<ulong>(BITS)) >> 3;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (k_base < p.k) {
        uint g_idx = k_base >> g_shift;
        for (uint n = ty; n < p.n; n += 32u) {
            float dyv = bf16_to_f32(__ldg(dy + n));
            float sc = bf16_to_f32(__ldg(scales + static_cast<ulong>(n) * n_groups + g_idx));
            float bi = bf16_to_f32(__ldg(biases + static_cast<ulong>(n) * n_groups + g_idx));
            float dy_sc = dyv * sc;
            float dy_bi = dyv * bi;
            float wv[8];
            qtrain_load8<BITS>(w_q + static_cast<ulong>(n) * row_bytes, k_base, wv);
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                acc[i] = fmaf(dy_sc, wv[i], acc[i] + dy_bi);
            }
        }
    }

    __shared__ float sAcc[32][64];
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        sAcc[ty][tx * 8u + i] = acc[i];
    }
    __syncthreads();

    if (ty == 0u && k_base < p.k) {
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float tot = 0.0f;
            for (uint r = 0u; r < 32u; ++r) {
                tot += sAcc[r][tx * 8u + i];
            }
            float out = p.alpha * tot;
            if (p.beta != 0.0f) {
                out = fmaf(p.beta, bf16_to_f32(dx[k_base + i]), out);
            }
            dx[k_base + i] = f32_to_bf16(out);
        }
    }
}

TENSA_KERNEL qmv_nn_4b_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* dx,
    const QuantTrainParams p
) {
    qmv_nn_impl<4>(dy, w_q, scales, biases, dx, p, threadIdx.x, threadIdx.y, threadgroup_position_in_grid().x);
}

TENSA_KERNEL qmv_nn_8b_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* dx,
    const QuantTrainParams p
) {
    qmv_nn_impl<8>(dy, w_q, scales, biases, dx, p, threadIdx.x, threadIdx.y, threadgroup_position_in_grid().x);
}

template <int BITS>
__device__ __forceinline__ void qmm_nt_impl(
    const bf16_t* x,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* y,
    const QuantTrainParams& p,
    uint tid,
    uint3 tgid
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    const uint g_shift = qtrain_group_shift(p.group_size);
    const uint n_groups = p.k >> g_shift;
    const ulong row_bytes = (static_cast<ulong>(p.k) * static_cast<ulong>(BITS)) >> 3;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr uint BK_PAD = 36u;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint wm_row = (warp_id >> 1) * 16u;
    const uint wn_row = (warp_id & 1u) * 32u;

    __shared__ bf16_t sX[BM * BK_PAD];
    __shared__ bf16_t sW[BN * BK_PAD];

    float c[1][4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int r = 0; r < 4; ++r)
            c[0][ni][r] = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            uint lr = idx >> 5;
            uint lk = idx & 31u;
            uint gr = row0 + lr;
            uint gk = k0 + lk;
            sX[lr * BK_PAD + lk] = (gr < p.m && gk < p.k)
                ? tensa_bf16_to_tc_smem(__ldg(x + static_cast<ulong>(gr) * p.k + gk))
                : static_cast<bf16_t>(0u);
        }
        uint g_idx = k0 >> g_shift;
        uint ln = tid >> 1;
        uint k_half = (tid & 1u) * 16u;
        uint gn = col0 + ln;
        if (gn < p.n) {
            float sc = bf16_to_f32(__ldg(scales + static_cast<ulong>(gn) * n_groups + g_idx));
            float bi = bf16_to_f32(__ldg(biases + static_cast<ulong>(gn) * n_groups + g_idx));
            const uchar* wr = w_q + static_cast<ulong>(gn) * row_bytes;
            float w0[8], w1[8];
            qtrain_load8<BITS>(wr, k0 + k_half, w0);
            qtrain_load8<BITS>(wr, k0 + k_half + 8u, w1);
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                sW[ln * BK_PAD + k_half + i] = tensa_f32_to_tc_smem(fmaf(sc, w0[i], bi));
                sW[ln * BK_PAD + k_half + 8u + i] = tensa_f32_to_tc_smem(fmaf(sc, w1[i], bi));
            }
        } else {
#pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                sW[ln * BK_PAD + k_half + i] = static_cast<bf16_t>(0u);
            }
        }
        __syncthreads();

        train_mma_warp_k32<1, BK_PAD>(sX, sW, wm_row, wn_row, gid, tid4, c);
        __syncthreads();
    }

    const uint gr0 = row0 + wm_row + gid;
    const uint gr1 = gr0 + 8u;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint gc0 = col0 + wn_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
        const uint gc1 = gc0 + 1u;
        if (gr0 < p.m) {
            ulong base = static_cast<ulong>(gr0) * p.n;
            if (gc0 < p.n) {
                float v = p.alpha * c[0][ni][0];
                if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(y[base + gc0]), v);
                y[base + gc0] = f32_to_bf16(v);
            }
            if (gc1 < p.n) {
                float v = p.alpha * c[0][ni][1];
                if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(y[base + gc1]), v);
                y[base + gc1] = f32_to_bf16(v);
            }
        }
        if (gr1 < p.m) {
            ulong base = static_cast<ulong>(gr1) * p.n;
            if (gc0 < p.n) {
                float v = p.alpha * c[0][ni][2];
                if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(y[base + gc0]), v);
                y[base + gc0] = f32_to_bf16(v);
            }
            if (gc1 < p.n) {
                float v = p.alpha * c[0][ni][3];
                if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(y[base + gc1]), v);
                y[base + gc1] = f32_to_bf16(v);
            }
        }
    }
#else
    __shared__ float sX[BM][BK + 1u];
    __shared__ float sW[BN][BK + 1u];
    uint tr = tid >> 3;
    uint tc = tid & 7u;
    float acc[2][8];
#pragma unroll
    for (uint r = 0u; r < 2u; ++r)
#pragma unroll
        for (uint c = 0u; c < 8u; ++c)
            acc[r][c] = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            uint lr = idx >> 5;
            uint lk = idx & 31u;
            uint gr = row0 + lr;
            uint gk = k0 + lk;
            sX[lr][lk] = (gr < p.m && gk < p.k) ? bf16_to_f32(__ldg(x + static_cast<ulong>(gr) * p.k + gk)) : 0.0f;
        }
        uint g_idx = k0 >> g_shift;
        for (uint idx = tid; idx < BN * BK; idx += 128u) {
            uint ln = idx >> 5;
            uint lk = idx & 31u;
            uint gn = col0 + ln;
            uint gk = k0 + lk;
            if (gn < p.n && gk < p.k) {
                float sc = bf16_to_f32(__ldg(scales + static_cast<ulong>(gn) * n_groups + g_idx));
                float bi = bf16_to_f32(__ldg(biases + static_cast<ulong>(gn) * n_groups + g_idx));
                float q = qtrain_load1<BITS>(w_q + static_cast<ulong>(gn) * row_bytes, gk);
                sW[ln][lk] = fmaf(sc, q, bi);
            } else {
                sW[ln][lk] = 0.0f;
            }
        }
        __syncthreads();

        for (uint kk = 0u; kk < BK; ++kk) {
            float x0 = sX[tr * 2u][kk];
            float x1 = sX[tr * 2u + 1u][kk];
#pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                float wv = sW[tc * 8u + c][kk];
                acc[0][c] = fmaf(x0, wv, acc[0][c]);
                acc[1][c] = fmaf(x1, wv, acc[1][c]);
            }
        }
        __syncthreads();
    }

    for (uint r = 0u; r < 2u; ++r) {
        uint gm = row0 + tr * 2u + r;
        if (gm >= p.m) continue;
        for (uint c = 0u; c < 8u; ++c) {
            uint gn = col0 + tc * 8u + c;
            if (gn >= p.n) continue;
            ulong idx = static_cast<ulong>(gm) * p.n + gn;
            float v = p.alpha * acc[r][c];
            if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(y[idx]), v);
            y[idx] = f32_to_bf16(v);
        }
    }
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) qmm_nt_4b_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* y,
    const QuantTrainParams p
) {
    qmm_nt_impl<4>(x, w_q, scales, biases, y, p, thread_index_in_threadgroup(), threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) qmm_nt_8b_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* y,
    const QuantTrainParams p
) {
    qmm_nt_impl<8>(x, w_q, scales, biases, y, p, thread_index_in_threadgroup(), threadgroup_position_in_grid());
}

template <int BITS>
__device__ __forceinline__ void qmm_nn_impl(
    const bf16_t* dy,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* dx,
    const QuantTrainParams& p,
    uint tid,
    uint3 tgid
) {
    constexpr uint BM = 32u;
    constexpr uint BK_OUT = 64u;
    constexpr uint BN_RED = 32u;
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BK_OUT;
    if (row0 >= p.m || col0 >= p.k) return;

    const uint g_shift = qtrain_group_shift(p.group_size);
    const uint n_groups = p.k >> g_shift;
    const ulong row_bytes = (static_cast<ulong>(p.k) * static_cast<ulong>(BITS)) >> 3;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr uint BN_PAD = 36u;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint wm_row = (warp_id >> 1) * 16u;
    const uint wn_row = (warp_id & 1u) * 32u;

    __shared__ bf16_t sDY[BM * BN_PAD];
    __shared__ bf16_t sW_T[BK_OUT * BN_PAD];
#if __CUDA_ARCH__ < 800
    __shared__ float sWMax[4];
#endif

    float c[1][4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int r = 0; r < 4; ++r)
            c[0][ni][r] = 0.0f;

    for (uint n0 = 0u; n0 < p.n; n0 += BN_RED) {
#if __CUDA_ARCH__ < 800
        float dyv[8];
        float lmax = 0.0f;
#pragma unroll
        for (uint t = 0u; t < 8u; ++t) {
            uint idx = tid + t * 128u;
            uint lr = idx >> 5;
            uint ln = idx & 31u;
            uint gr = row0 + lr;
            uint gn = n0 + ln;
            float v = (gr < p.m && gn < p.n)
                ? bf16_to_f32(__ldg(dy + static_cast<ulong>(gr) * p.n + gn))
                : 0.0f;
            dyv[t] = v;
            lmax = fmaxf(lmax, fabsf(v));
        }
        float bmax = tensa_sm75_block_max4(lmax, warp_id, lane, sWMax);
        float sc_a, inv_sc_a;
        tensa_sm75_pow2_scale(bmax, sc_a, inv_sc_a);
#pragma unroll
        for (uint t = 0u; t < 8u; ++t) {
            uint idx = tid + t * 128u;
            uint lr = idx >> 5;
            uint ln = idx & 31u;
            sDY[lr * BN_PAD + ln] = tensa_f32_to_tc_smem(dyv[t] * sc_a);
        }
#else
        for (uint idx = tid; idx < BM * BN_RED; idx += 128u) {
            uint lr = idx >> 5;
            uint ln = idx & 31u;
            uint gr = row0 + lr;
            uint gn = n0 + ln;
            sDY[lr * BN_PAD + ln] = (gr < p.m && gn < p.n)
                ? tensa_bf16_to_tc_smem(__ldg(dy + static_cast<ulong>(gr) * p.n + gn))
                : static_cast<bf16_t>(0u);
        }
#endif
        // 128 threads dequantize 32 rows x 64 cols transposed into sW_T[64, 36]
        uint ln = tid >> 2;
        uint k_off = (tid & 3u) * 16u;
        uint gn = n0 + ln;
        uint gk = col0 + k_off;
        if (gn < p.n && gk < p.k) {
            uint g_idx = gk >> g_shift;
            float sc = bf16_to_f32(__ldg(scales + static_cast<ulong>(gn) * n_groups + g_idx));
            float bi = bf16_to_f32(__ldg(biases + static_cast<ulong>(gn) * n_groups + g_idx));
            const uchar* wr = w_q + static_cast<ulong>(gn) * row_bytes;
            float w0[8], w1[8];
            qtrain_load8<BITS>(wr, gk, w0);
            qtrain_load8<BITS>(wr, gk + 8u, w1);
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                sW_T[(k_off + i) * BN_PAD + ln] = tensa_f32_to_tc_smem(fmaf(sc, w0[i], bi));
                sW_T[(k_off + 8u + i) * BN_PAD + ln] = tensa_f32_to_tc_smem(fmaf(sc, w1[i], bi));
            }
        } else {
#pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                sW_T[(k_off + i) * BN_PAD + ln] = static_cast<bf16_t>(0u);
            }
        }
        __syncthreads();

#if __CUDA_ARCH__ < 800
        float ct[1][4][4] = {{{0.0f}}};
        train_mma_warp_k32<1, BN_PAD>(sDY, sW_T, wm_row, wn_row, gid, tid4, ct);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r)
                c[0][ni][r] = fmaf(ct[0][ni][r], inv_sc_a, c[0][ni][r]);
#else
        train_mma_warp_k32<1, BN_PAD>(sDY, sW_T, wm_row, wn_row, gid, tid4, c);
#endif
        __syncthreads();
    }

    const uint gr0 = row0 + wm_row + gid;
    const uint gr1 = gr0 + 8u;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint gk0 = col0 + wn_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
        const uint gk1 = gk0 + 1u;
        if (gr0 < p.m) {
            ulong base = static_cast<ulong>(gr0) * p.k;
            if (gk0 < p.k) {
                float v = p.alpha * c[0][ni][0];
                if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(dx[base + gk0]), v);
                dx[base + gk0] = f32_to_bf16(v);
            }
            if (gk1 < p.k) {
                float v = p.alpha * c[0][ni][1];
                if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(dx[base + gk1]), v);
                dx[base + gk1] = f32_to_bf16(v);
            }
        }
        if (gr1 < p.m) {
            ulong base = static_cast<ulong>(gr1) * p.k;
            if (gk0 < p.k) {
                float v = p.alpha * c[0][ni][2];
                if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(dx[base + gk0]), v);
                dx[base + gk0] = f32_to_bf16(v);
            }
            if (gk1 < p.k) {
                float v = p.alpha * c[0][ni][3];
                if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(dx[base + gk1]), v);
                dx[base + gk1] = f32_to_bf16(v);
            }
        }
    }
#else
    __shared__ float sDY[BM][BN_RED + 1u];
    __shared__ float sW[BN_RED][BK_OUT + 1u];
    uint tr = tid >> 3;
    uint tc = tid & 7u;
    float acc[2][8];
#pragma unroll
    for (uint r = 0u; r < 2u; ++r)
#pragma unroll
        for (uint c = 0u; c < 8u; ++c)
            acc[r][c] = 0.0f;

    for (uint n0 = 0u; n0 < p.n; n0 += BN_RED) {
        for (uint idx = tid; idx < BM * BN_RED; idx += 128u) {
            uint lr = idx >> 5;
            uint ln = idx & 31u;
            uint gr = row0 + lr;
            uint gn = n0 + ln;
            sDY[lr][ln] = (gr < p.m && gn < p.n) ? bf16_to_f32(__ldg(dy + static_cast<ulong>(gr) * p.n + gn)) : 0.0f;
        }
        for (uint idx = tid; idx < BN_RED * BK_OUT; idx += 128u) {
            uint ln = idx >> 6;
            uint lk = idx & 63u;
            uint gn = n0 + ln;
            uint gk = col0 + lk;
            if (gn < p.n && gk < p.k) {
                uint g_idx = gk >> g_shift;
                float sc = bf16_to_f32(__ldg(scales + static_cast<ulong>(gn) * n_groups + g_idx));
                float bi = bf16_to_f32(__ldg(biases + static_cast<ulong>(gn) * n_groups + g_idx));
                float q = qtrain_load1<BITS>(w_q + static_cast<ulong>(gn) * row_bytes, gk);
                sW[ln][lk] = fmaf(sc, q, bi);
            } else {
                sW[ln][lk] = 0.0f;
            }
        }
        __syncthreads();

        for (uint nn = 0u; nn < BN_RED; ++nn) {
            float d0 = sDY[tr * 2u][nn];
            float d1 = sDY[tr * 2u + 1u][nn];
#pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                float wv = sW[nn][tc * 8u + c];
                acc[0][c] = fmaf(d0, wv, acc[0][c]);
                acc[1][c] = fmaf(d1, wv, acc[1][c]);
            }
        }
        __syncthreads();
    }

    for (uint r = 0u; r < 2u; ++r) {
        uint gm = row0 + tr * 2u + r;
        if (gm >= p.m) continue;
        for (uint c = 0u; c < 8u; ++c) {
            uint gk = col0 + tc * 8u + c;
            if (gk >= p.k) continue;
            ulong idx = static_cast<ulong>(gm) * p.k + gk;
            float v = p.alpha * acc[r][c];
            if (p.beta != 0.0f) v = fmaf(p.beta, bf16_to_f32(dx[idx]), v);
            dx[idx] = f32_to_bf16(v);
        }
    }
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) qmm_nn_4b_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* dx,
    const QuantTrainParams p
) {
    qmm_nn_impl<4>(dy, w_q, scales, biases, dx, p, thread_index_in_threadgroup(), threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) qmm_nn_8b_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* dx,
    const QuantTrainParams p
) {
    qmm_nn_impl<8>(dy, w_q, scales, biases, dx, p, thread_index_in_threadgroup(), threadgroup_position_in_grid());
}

// ============================================================================
// 10b. SM80+ High-Throughput 128x128x32 Tensor Core Fused QLoRA Kernels
//      (`clade:DES-571`, `clade:PLAN-139`):
//      - 8 warps (256 threads), 3-stage cp.async pipeline (48 KiB static SMEM)
//      - Marlin zero-I2F Q4 & PRMT+FADD zero-I2F Q8 -> BF16x2 dequantization
//      - GROUP_M=8 CTA L2 swizzle + 1-row/thread wide LDG.64/LDG.128 (NT) +
//        2x/4x warp-broadcast scale loads + 2-slot ping-pong double-buffered A
//        (`a0[4], a1[4]`) hiding all `ldmatrix` SMEM latency behind HMMA
//      - NN (Backward): row-major coalesced sW[32,128] + hardware ldmatrix.x4.trans
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

struct QTrainQ4Scale {
#if __CUDA_ARCH__ >= 900
    uint sc2;
    uint zr2;
#else
    float sc;
    float zr_adj;
#endif
};

__device__ __forceinline__ QTrainQ4Scale qtrain_make_q4_scale(ushort sc_bits, ushort zr_bits) {
    QTrainQ4Scale out;
#if __CUDA_ARCH__ >= 900
    out.sc2 = static_cast<uint>(sc_bits) | (static_cast<uint>(sc_bits) << 16);
    out.zr2 = static_cast<uint>(zr_bits) | (static_cast<uint>(zr_bits) << 16);
#else
    out.sc = bf16_to_f32(sc_bits);
    out.zr_adj = fmaf(-16.0f, out.sc, bf16_to_f32(zr_bits));
#endif
    return out;
}

__device__ __forceinline__ QTrainQ4Scale qtrain_shfl_q4_scale(QTrainQ4Scale s, uint src_lane) {
    QTrainQ4Scale out;
#if __CUDA_ARCH__ >= 900
    out.sc2 = __shfl_sync(0xFFFFFFFFu, s.sc2, src_lane);
    out.zr2 = __shfl_sync(0xFFFFFFFFu, s.zr2, src_lane);
#else
    out.sc = __shfl_sync(0xFFFFFFFFu, s.sc, src_lane);
    out.zr_adj = __shfl_sync(0xFFFFFFFFu, s.zr_adj, src_lane);
#endif
    return out;
}

#if __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint qtrain_q4_byte_to_bf16x2_sm90(uint b, QTrainQ4Scale s) {
    const uint v = 0x43004300u | (b & 0x0Fu) | ((b & 0xF0u) << 12);
    uint q2, out2;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(q2) : "r"(v), "r"(0x43004300u));
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(out2) : "r"(q2), "r"(s.sc2), "r"(s.zr2));
    return out2;
}
#endif

// Unpacks low 4 nibbles (weights 0..3) of `pk` -> 2x bf16x2.
__device__ __forceinline__ uint2 qtrain_dequant_q4_u32_lo(uint pk, QTrainQ4Scale s) {
#if __CUDA_ARCH__ >= 900
    return make_uint2(
        qtrain_q4_byte_to_bf16x2_sm90(pk & 0xFFu, s),
        qtrain_q4_byte_to_bf16x2_sm90((pk >> 8) & 0xFFu, s)
    );
#else
    const float f0 = fmaf(__uint_as_float(0x41800000u | ((pk << 19) & 0x00780000u)), s.sc, s.zr_adj);
    const float f1 = fmaf(__uint_as_float(0x41800000u | ((pk << 15) & 0x00780000u)), s.sc, s.zr_adj);
    const float f2 = fmaf(__uint_as_float(0x41800000u | ((pk << 11) & 0x00780000u)), s.sc, s.zr_adj);
    const float f3 = fmaf(__uint_as_float(0x41800000u | ((pk <<  7) & 0x00780000u)), s.sc, s.zr_adj);
    return make_uint2(tensa_f32x2_to_bf16x2(f0, f1), tensa_f32x2_to_bf16x2(f2, f3));
#endif
}

// Unpacks high 4 nibbles (weights 4..7) of `pk` -> 2x bf16x2.
__device__ __forceinline__ uint2 qtrain_dequant_q4_u32_hi(uint pk, QTrainQ4Scale s) {
#if __CUDA_ARCH__ >= 900
    return make_uint2(
        qtrain_q4_byte_to_bf16x2_sm90((pk >> 16) & 0xFFu, s),
        qtrain_q4_byte_to_bf16x2_sm90((pk >> 24) & 0xFFu, s)
    );
#else
    const float f4 = fmaf(__uint_as_float(0x41800000u | ((pk << 3) & 0x00780000u)), s.sc, s.zr_adj);
    const float f5 = fmaf(__uint_as_float(0x41800000u | ((pk >> 1) & 0x00780000u)), s.sc, s.zr_adj);
    const float f6 = fmaf(__uint_as_float(0x41800000u | ((pk >> 5) & 0x00780000u)), s.sc, s.zr_adj);
    const float f7 = fmaf(__uint_as_float(0x41800000u | ((pk >> 9) & 0x00780000u)), s.sc, s.zr_adj);
    return make_uint2(tensa_f32x2_to_bf16x2(f4, f5), tensa_f32x2_to_bf16x2(f6, f7));
#endif
}

// Zero-I2F bit-exact Q8 unpack (`PRMT + FADD` on 64-wide FP32 pipe instead of 16-wide XU `I2F`).
__device__ __forceinline__ uint2 qtrain_dequant_q8_u32_to_u2(uint w, float sc, float bi) {
    const float q0 = __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7650u)) - 8388608.0f;
    const float q1 = __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7651u)) - 8388608.0f;
    const float q2 = __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7652u)) - 8388608.0f;
    const float q3 = __uint_as_float(__byte_perm(w, 0x4B000000u, 0x7653u)) - 8388608.0f;
    return make_uint2(
        tensa_f32x2_to_bf16x2(fmaf(q0, sc, bi), fmaf(q1, sc, bi)),
        tensa_f32x2_to_bf16x2(fmaf(q2, sc, bi), fmaf(q3, sc, bi))
    );
}

__device__ __forceinline__ void qtrain_load_bf16_u4_scalar(
    uint4* dst,
    const bf16_t* row_ptr,
    uint c_start,
    uint c_dim,
    bool row_ok
) {
    ushort tmp[8];
    if (row_ok) {
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            uint gc = c_start + i;
            tmp[i] = (gc < c_dim) ? __ldg(row_ptr + gc) : 0u;
        }
    } else {
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) tmp[i] = 0u;
    }
    *dst = make_uint4(
        tensa_pack_bf16x2(tmp[0], tmp[1]),
        tensa_pack_bf16x2(tmp[2], tmp[3]),
        tensa_pack_bf16x2(tmp[4], tmp[5]),
        tensa_pack_bf16x2(tmp[6], tmp[7])
    );
}

// Bank-conflict-free XOR swizzle for row-major W[32, 128] BF16 stored as [32, 16] uint4.
// Both coalesced row-major uint4 stores and ldmatrix.m8n8.x4.trans reads are 0-conflict.
__device__ __forceinline__ uint qtrain_swizzle_w16(uint r, uint c16) {
    return (r << 4) | (c16 ^ (r & 7u));
}

// Register-slim 64x32x32 NT warp MMA with 2-slot ping-pong double-buffered A (`a0[4], a1[4]`,
// +4 regs over single-buffered) and preloaded K0/K1 B fragments: every `ldmatrix.x4(A)` is
// issued a full 4-HMMA (~32-cycle) slice ahead of consumption, eliminating the ~28-cycle SMEM
// stall per `mi` slice while keeping total kernel registers <= 128 (0 spill, 2 CTAs/SM).
__device__ __forceinline__ void qtrain_mma_warp_k32_4x4_nt_db_bf16(
    const uint4* sA,
    const uint4* sB,
    uint warp_m_row,
    uint warp_n_row,
    uint lane,
    float (&c)[4][4][4]
) {
    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off  = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c4_off  = mat & 1u;

    uint b0_0[4], b1_0[4], b0_1[4], b1_1[4];
    uint a0[4], a1[4];
    tensa_ldmatrix_x4(b0_0, sB + tensa_swizzle_c4(warp_n_row + 0u  + b_row_off, b_c4_off));
    tensa_ldmatrix_x4(b1_0, sB + tensa_swizzle_c4(warp_n_row + 16u + b_row_off, b_c4_off));
    tensa_ldmatrix_x4(a0,   sA + tensa_swizzle_c4(warp_m_row + 0u  + a_row_off, a_c4_off));
    tensa_ldmatrix_x4(a1,   sA + tensa_swizzle_c4(warp_m_row + 16u + a_row_off, a_c4_off));
    tensa_ldmatrix_x4(b0_1, sB + tensa_swizzle_c4(warp_n_row + 0u  + b_row_off, 2u + b_c4_off));
    tensa_ldmatrix_x4(b1_1, sB + tensa_swizzle_c4(warp_n_row + 16u + b_row_off, 2u + b_c4_off));

    {
        const uint b0[2] = {b0_0[0], b0_0[1]};
        const uint b1[2] = {b0_0[2], b0_0[3]};
        const uint b2[2] = {b1_0[0], b1_0[1]};
        const uint b3[2] = {b1_0[2], b1_0[3]};

        tensa_mma_m16n8k16_bf16(c[0][0], a0, b0, c[0][0]);
        tensa_mma_m16n8k16_bf16(c[0][1], a0, b1, c[0][1]);
        tensa_mma_m16n8k16_bf16(c[0][2], a0, b2, c[0][2]);
        tensa_mma_m16n8k16_bf16(c[0][3], a0, b3, c[0][3]);
        tensa_ldmatrix_x4(a0, sA + tensa_swizzle_c4(warp_m_row + 32u + a_row_off, a_c4_off));

        tensa_mma_m16n8k16_bf16(c[1][0], a1, b0, c[1][0]);
        tensa_mma_m16n8k16_bf16(c[1][1], a1, b1, c[1][1]);
        tensa_mma_m16n8k16_bf16(c[1][2], a1, b2, c[1][2]);
        tensa_mma_m16n8k16_bf16(c[1][3], a1, b3, c[1][3]);
        tensa_ldmatrix_x4(a1, sA + tensa_swizzle_c4(warp_m_row + 48u + a_row_off, a_c4_off));

        tensa_mma_m16n8k16_bf16(c[2][0], a0, b0, c[2][0]);
        tensa_mma_m16n8k16_bf16(c[2][1], a0, b1, c[2][1]);
        tensa_mma_m16n8k16_bf16(c[2][2], a0, b2, c[2][2]);
        tensa_mma_m16n8k16_bf16(c[2][3], a0, b3, c[2][3]);
        tensa_ldmatrix_x4(a0, sA + tensa_swizzle_c4(warp_m_row + 0u  + a_row_off, 2u + a_c4_off));

        tensa_mma_m16n8k16_bf16(c[3][0], a1, b0, c[3][0]);
        tensa_mma_m16n8k16_bf16(c[3][1], a1, b1, c[3][1]);
        tensa_mma_m16n8k16_bf16(c[3][2], a1, b2, c[3][2]);
        tensa_mma_m16n8k16_bf16(c[3][3], a1, b3, c[3][3]);
        tensa_ldmatrix_x4(a1, sA + tensa_swizzle_c4(warp_m_row + 16u + a_row_off, 2u + a_c4_off));
    }
    {
        const uint b0[2] = {b0_1[0], b0_1[1]};
        const uint b1[2] = {b0_1[2], b0_1[3]};
        const uint b2[2] = {b1_1[0], b1_1[1]};
        const uint b3[2] = {b1_1[2], b1_1[3]};

        tensa_mma_m16n8k16_bf16(c[0][0], a0, b0, c[0][0]);
        tensa_mma_m16n8k16_bf16(c[0][1], a0, b1, c[0][1]);
        tensa_mma_m16n8k16_bf16(c[0][2], a0, b2, c[0][2]);
        tensa_mma_m16n8k16_bf16(c[0][3], a0, b3, c[0][3]);
        tensa_ldmatrix_x4(a0, sA + tensa_swizzle_c4(warp_m_row + 32u + a_row_off, 2u + a_c4_off));

        tensa_mma_m16n8k16_bf16(c[1][0], a1, b0, c[1][0]);
        tensa_mma_m16n8k16_bf16(c[1][1], a1, b1, c[1][1]);
        tensa_mma_m16n8k16_bf16(c[1][2], a1, b2, c[1][2]);
        tensa_mma_m16n8k16_bf16(c[1][3], a1, b3, c[1][3]);
        tensa_ldmatrix_x4(a1, sA + tensa_swizzle_c4(warp_m_row + 48u + a_row_off, 2u + a_c4_off));

        tensa_mma_m16n8k16_bf16(c[2][0], a0, b0, c[2][0]);
        tensa_mma_m16n8k16_bf16(c[2][1], a0, b1, c[2][1]);
        tensa_mma_m16n8k16_bf16(c[2][2], a0, b2, c[2][2]);
        tensa_mma_m16n8k16_bf16(c[2][3], a0, b3, c[2][3]);

        tensa_mma_m16n8k16_bf16(c[3][0], a1, b0, c[3][0]);
        tensa_mma_m16n8k16_bf16(c[3][1], a1, b1, c[3][1]);
        tensa_mma_m16n8k16_bf16(c[3][2], a1, b2, c[3][2]);
        tensa_mma_m16n8k16_bf16(c[3][3], a1, b3, c[3][3]);
    }
}

// Register-slim 64x32x32 NN warp MMA reading row-major sW[32, 128] via hardware
// `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` (zero SMEM transpose) with 2-slot
// ping-pong double-buffered A (`a0[4], a1[4]`) and preloaded K0/K1 B fragments.
__device__ __forceinline__ void qtrain_mma_warp_k32_4x4_nn_db_bf16(
    const uint4* sA,
    const uint4* sW,
    uint warp_m_row,
    uint warp_n_row,
    uint lane,
    float (&c)[4][4][4]
) {
    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off  = mat >> 1;
    const uint w_c16_base = warp_n_row >> 3;
    const uint w_c16_off  = mat >> 1;
    const uint w_row_k0   = lane8 + ((mat & 1u) << 3);
    const uint w_row_k1   = 16u + w_row_k0;

    uint b0_0[4], b1_0[4], b0_1[4], b1_1[4];
    uint a0[4], a1[4];
    tensa_ldmatrix_x4_trans(b0_0, sW + qtrain_swizzle_w16(w_row_k0, w_c16_base + 0u + w_c16_off));
    tensa_ldmatrix_x4_trans(b1_0, sW + qtrain_swizzle_w16(w_row_k0, w_c16_base + 2u + w_c16_off));
    tensa_ldmatrix_x4(a0,         sA + tensa_swizzle_c4(warp_m_row + 0u  + a_row_off, a_c4_off));
    tensa_ldmatrix_x4(a1,         sA + tensa_swizzle_c4(warp_m_row + 16u + a_row_off, a_c4_off));
    tensa_ldmatrix_x4_trans(b0_1, sW + qtrain_swizzle_w16(w_row_k1, w_c16_base + 0u + w_c16_off));
    tensa_ldmatrix_x4_trans(b1_1, sW + qtrain_swizzle_w16(w_row_k1, w_c16_base + 2u + w_c16_off));

    {
        const uint b0[2] = {b0_0[0], b0_0[1]};
        const uint b1[2] = {b0_0[2], b0_0[3]};
        const uint b2[2] = {b1_0[0], b1_0[1]};
        const uint b3[2] = {b1_0[2], b1_0[3]};

        tensa_mma_m16n8k16_bf16(c[0][0], a0, b0, c[0][0]);
        tensa_mma_m16n8k16_bf16(c[0][1], a0, b1, c[0][1]);
        tensa_mma_m16n8k16_bf16(c[0][2], a0, b2, c[0][2]);
        tensa_mma_m16n8k16_bf16(c[0][3], a0, b3, c[0][3]);
        tensa_ldmatrix_x4(a0, sA + tensa_swizzle_c4(warp_m_row + 32u + a_row_off, a_c4_off));

        tensa_mma_m16n8k16_bf16(c[1][0], a1, b0, c[1][0]);
        tensa_mma_m16n8k16_bf16(c[1][1], a1, b1, c[1][1]);
        tensa_mma_m16n8k16_bf16(c[1][2], a1, b2, c[1][2]);
        tensa_mma_m16n8k16_bf16(c[1][3], a1, b3, c[1][3]);
        tensa_ldmatrix_x4(a1, sA + tensa_swizzle_c4(warp_m_row + 48u + a_row_off, a_c4_off));

        tensa_mma_m16n8k16_bf16(c[2][0], a0, b0, c[2][0]);
        tensa_mma_m16n8k16_bf16(c[2][1], a0, b1, c[2][1]);
        tensa_mma_m16n8k16_bf16(c[2][2], a0, b2, c[2][2]);
        tensa_mma_m16n8k16_bf16(c[2][3], a0, b3, c[2][3]);
        tensa_ldmatrix_x4(a0, sA + tensa_swizzle_c4(warp_m_row + 0u  + a_row_off, 2u + a_c4_off));

        tensa_mma_m16n8k16_bf16(c[3][0], a1, b0, c[3][0]);
        tensa_mma_m16n8k16_bf16(c[3][1], a1, b1, c[3][1]);
        tensa_mma_m16n8k16_bf16(c[3][2], a1, b2, c[3][2]);
        tensa_mma_m16n8k16_bf16(c[3][3], a1, b3, c[3][3]);
        tensa_ldmatrix_x4(a1, sA + tensa_swizzle_c4(warp_m_row + 16u + a_row_off, 2u + a_c4_off));
    }
    {
        const uint b0[2] = {b0_1[0], b0_1[1]};
        const uint b1[2] = {b0_1[2], b0_1[3]};
        const uint b2[2] = {b1_1[0], b1_1[1]};
        const uint b3[2] = {b1_1[2], b1_1[3]};

        tensa_mma_m16n8k16_bf16(c[0][0], a0, b0, c[0][0]);
        tensa_mma_m16n8k16_bf16(c[0][1], a0, b1, c[0][1]);
        tensa_mma_m16n8k16_bf16(c[0][2], a0, b2, c[0][2]);
        tensa_mma_m16n8k16_bf16(c[0][3], a0, b3, c[0][3]);
        tensa_ldmatrix_x4(a0, sA + tensa_swizzle_c4(warp_m_row + 32u + a_row_off, 2u + a_c4_off));

        tensa_mma_m16n8k16_bf16(c[1][0], a1, b0, c[1][0]);
        tensa_mma_m16n8k16_bf16(c[1][1], a1, b1, c[1][1]);
        tensa_mma_m16n8k16_bf16(c[1][2], a1, b2, c[1][2]);
        tensa_mma_m16n8k16_bf16(c[1][3], a1, b3, c[1][3]);
        tensa_ldmatrix_x4(a1, sA + tensa_swizzle_c4(warp_m_row + 48u + a_row_off, 2u + a_c4_off));

        tensa_mma_m16n8k16_bf16(c[2][0], a0, b0, c[2][0]);
        tensa_mma_m16n8k16_bf16(c[2][1], a0, b1, c[2][1]);
        tensa_mma_m16n8k16_bf16(c[2][2], a0, b2, c[2][2]);
        tensa_mma_m16n8k16_bf16(c[2][3], a0, b3, c[2][3]);

        tensa_mma_m16n8k16_bf16(c[3][0], a1, b0, c[3][0]);
        tensa_mma_m16n8k16_bf16(c[3][1], a1, b1, c[3][1]);
        tensa_mma_m16n8k16_bf16(c[3][2], a1, b2, c[3][2]);
        tensa_mma_m16n8k16_bf16(c[3][3], a1, b3, c[3][3]);
    }
}

__device__ __forceinline__ void qtrain_store_warp_mma_bf16_4x4(
    bf16_t* out,
    uint row0,
    uint col0,
    uint warp_m_row,
    uint warp_n_row,
    uint out_rows,
    uint out_cols,
    float alpha,
    float beta,
    uint lane,
    const float (&c)[4][4][4]
) {
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const bool aligned_pairs = ((out_cols & 1u) == 0u) && ((reinterpret_cast<size_t>(out) & 3u) == 0u);
    const bool has_beta = (beta != 0.0f);

#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const uint gr0 = row0 + warp_m_row + static_cast<uint>(mi) * 16u + gid;
        const uint gr1 = gr0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint gc0 = col0 + warp_n_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint gc1 = gc0 + 1u;
            if (gr0 < out_rows && gc0 < out_cols) {
                bf16_t* dst = out + static_cast<ulong>(gr0) * static_cast<ulong>(out_cols) + gc0;
                if (gc1 < out_cols) {
                    float v0 = alpha * c[mi][ni][0];
                    float v1 = alpha * c[mi][ni][1];
                    if (has_beta) {
                        if (aligned_pairs) {
                            const uint prev = *reinterpret_cast<const uint*>(dst);
                            v0 = fmaf(beta, bf16_to_f32(static_cast<ushort>(prev & 0xFFFFu)), v0);
                            v1 = fmaf(beta, bf16_to_f32(static_cast<ushort>(prev >> 16)), v1);
                        } else {
                            v0 = fmaf(beta, bf16_to_f32(dst[0]), v0);
                            v1 = fmaf(beta, bf16_to_f32(dst[1]), v1);
                        }
                    }
                    const uint packed = tensa_f32x2_to_bf16x2(v0, v1);
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0] = static_cast<ushort>(packed & 0xFFFFu); dst[1] = static_cast<ushort>(packed >> 16); }
                } else {
                    float v0 = alpha * c[mi][ni][0];
                    if (has_beta) v0 = fmaf(beta, bf16_to_f32(dst[0]), v0);
                    dst[0] = f32_to_bf16(v0);
                }
            }
            if (gr1 < out_rows && gc0 < out_cols) {
                bf16_t* dst = out + static_cast<ulong>(gr1) * static_cast<ulong>(out_cols) + gc0;
                if (gc1 < out_cols) {
                    float v0 = alpha * c[mi][ni][2];
                    float v1 = alpha * c[mi][ni][3];
                    if (has_beta) {
                        if (aligned_pairs) {
                            const uint prev = *reinterpret_cast<const uint*>(dst);
                            v0 = fmaf(beta, bf16_to_f32(static_cast<ushort>(prev & 0xFFFFu)), v0);
                            v1 = fmaf(beta, bf16_to_f32(static_cast<ushort>(prev >> 16)), v1);
                        } else {
                            v0 = fmaf(beta, bf16_to_f32(dst[0]), v0);
                            v1 = fmaf(beta, bf16_to_f32(dst[1]), v1);
                        }
                    }
                    const uint packed = tensa_f32x2_to_bf16x2(v0, v1);
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0] = static_cast<ushort>(packed & 0xFFFFu); dst[1] = static_cast<ushort>(packed >> 16); }
                } else {
                    float v0 = alpha * c[mi][ni][2];
                    if (has_beta) v0 = fmaf(beta, bf16_to_f32(dst[0]), v0);
                    dst[0] = f32_to_bf16(v0);
                }
            }
        }
    }
}

template <int BITS>
__device__ __forceinline__ void qmm_nt_tc128_impl(
    const bf16_t* x,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* y,
    const QuantTrainParams& p,
    uint3 tgid
) {
    constexpr uint BM = 128u;
    constexpr uint BN = 128u;
    constexpr uint BK = 32u;

    const uint num_m = (p.m + BM - 1u) / BM;
    const uint num_n = (p.n + BN - 1u) / BN;
    if (tgid.y >= num_m || tgid.x >= num_n) return;

    constexpr uint GROUP_M = 8u;
    const uint linear = tgid.y * num_n + tgid.x;
    const uint group_ctas = GROUP_M * num_n;
    const uint group_id = linear / group_ctas;
    const uint first_m = group_id * GROUP_M;
    const uint group_m = min(num_m - first_m, GROUP_M);
    const uint in_group = linear - group_id * group_ctas;
    const uint row0 = (first_m + (in_group % group_m)) * BM;
    const uint col0 = (in_group / group_m) * BN;

    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint g_shift = qtrain_group_shift(p.group_size);
    const uint n_groups = p.k >> g_shift;
    const ulong row_bytes = (static_cast<ulong>(p.k) * static_cast<ulong>(BITS)) >> 3;
    const bool x_vec = ((p.k & 7u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool w_vec = ((reinterpret_cast<size_t>(w_q) & ((BITS == 4) ? 7u : 15u)) == 0u);

    __shared__ uint4 sA[3][BM * 4u];
    __shared__ uint4 sB[3][BN * 4u];

    const uint warp_m_row = (sgitg >> 2) * 64u;
    const uint warp_n_row = (sgitg & 3u) * 32u;
    float c[4][4][4] = {{{0.f}}};

    const uint num_k = (p.k + BK - 1u) / BK;
    if (num_k == 0u) return;

    // A (X[128, 32]): 256 threads load 2 uint4/thread (r_a, r_a+64) via cp.async.
    const uint r_a = tid >> 2;
    const uint c4_a = tid & 3u;
    const uint c_off_a = c4_a << 3;
    const uint gr_a0 = row0 + r_a;
    const uint gr_a1 = gr_a0 + 64u;
    const bool a0_ok = (gr_a0 < p.m);
    const bool a1_ok = (gr_a1 < p.m);
    const bf16_t* x_row0 = x + static_cast<ulong>(a0_ok ? gr_a0 : 0u) * static_cast<ulong>(p.k);
    const bf16_t* x_row1 = x + static_cast<ulong>(a1_ok ? gr_a1 : 0u) * static_cast<ulong>(p.k);
    const uint sw_a0 = tensa_swizzle_c4(r_a, c4_a);
    const uint sw_a1 = tensa_swizzle_c4(r_a + 64u, c4_a);

    // B (W[128, 32]): 1 row/thread (`r_b = tid >> 1`, `k_half = tid & 1`) loads 16 weights
    // via a single LDG.64 (Q4 `uint2`) / LDG.128 (Q8 `uint4`), halving row pointers & scale
    // traffic and sharing scale/bias across each even/odd lane pair via `__shfl_sync`.
    const uint r_b = tid >> 1;
    const uint k_half = tid & 1u;
    const uint gn_b = col0 + r_b;
    const bool b_ok = (gn_b < p.n);
    const uchar* w_row = b_ok ? (w_q + static_cast<ulong>(gn_b) * row_bytes) : nullptr;
    const bf16_t* s_row = b_ok ? (scales + static_cast<ulong>(gn_b) * n_groups) : nullptr;
    const bf16_t* z_row = b_ok ? (biases + static_cast<ulong>(gn_b) * n_groups) : nullptr;
    const uint sw_b0 = tensa_swizzle_c4(r_b, k_half << 1);
    const uint sw_b1 = tensa_swizzle_c4(r_b, (k_half << 1) | 1u);

    uint cached_g = 0xFFFFFFFFu;
    QTrainQ4Scale dq4 = qtrain_make_q4_scale(0u, 0u);
    float sc8 = 0.0f, bi8 = 0.0f;

    auto refresh_scale = [&](uint g) {
        if (g != cached_g) {
            if constexpr (BITS == 4) {
                QTrainQ4Scale local = (b_ok && k_half == 0u)
                    ? qtrain_make_q4_scale(__ldg(s_row + g), __ldg(z_row + g))
                    : qtrain_make_q4_scale(0u, 0u);
                dq4 = qtrain_shfl_q4_scale(local, lane & ~1u);
            } else {
                float ls = (b_ok && k_half == 0u) ? bf16_to_f32(__ldg(s_row + g)) : 0.0f;
                float lb = (b_ok && k_half == 0u) ? bf16_to_f32(__ldg(z_row + g)) : 0.0f;
                sc8 = __shfl_sync(0xFFFFFFFFu, ls, lane & ~1u);
                bi8 = __shfl_sync(0xFFFFFFFFu, lb, lane & ~1u);
            }
            cached_g = g;
        }
    };

    auto issue_a_and_prefetch_w = [&](uint kt, uint st, uint4& pk) {
        const uint k0 = kt * BK;
        const uint gk_a = k0 + c_off_a;
        const bool ka_ok = (gk_a < p.k);
        if (x_vec) {
            const uint safe_kc = ka_ok ? gk_a : 0u;
            tensa_cp_async_16_z(sA[st] + sw_a0, x_row0 + safe_kc, a0_ok && ka_ok);
            tensa_cp_async_16_z(sA[st] + sw_a1, x_row1 + safe_kc, a1_ok && ka_ok);
        } else {
            qtrain_load_bf16_u4_scalar(sA[st] + sw_a0, x_row0, gk_a, p.k, a0_ok);
            qtrain_load_bf16_u4_scalar(sA[st] + sw_a1, x_row1, gk_a, p.k, a1_ok);
        }
        const uint gk_b = k0 + (k_half << 4);
        const bool wb_ok = b_ok && (gk_b < p.k);
        if constexpr (BITS == 4) {
            if (wb_ok) {
                const uchar* wp = w_row + (gk_b >> 1);
                if (w_vec) {
                    const uint2 v = __ldg(reinterpret_cast<const uint2*>(wp));
                    pk.x = v.x; pk.y = v.y;
                } else {
                    pk.x = __ldg(reinterpret_cast<const uint*>(wp));
                    pk.y = __ldg(reinterpret_cast<const uint*>(wp + 4u));
                }
            } else {
                pk.x = 0u; pk.y = 0u;
            }
        } else {
            if (wb_ok) {
                const uchar* wp = w_row + gk_b;
                if (w_vec) {
                    pk = __ldg(reinterpret_cast<const uint4*>(wp));
                } else {
                    pk.x = __ldg(reinterpret_cast<const uint*>(wp));
                    pk.y = __ldg(reinterpret_cast<const uint*>(wp + 4u));
                    pk.z = __ldg(reinterpret_cast<const uint*>(wp + 8u));
                    pk.w = __ldg(reinterpret_cast<const uint*>(wp + 12u));
                }
            } else {
                pk = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto dequant_store_w_full = [&](uint kt, uint st, const uint4& pk) {
        refresh_scale((kt * BK) >> g_shift);
        if constexpr (BITS == 4) {
            const uint2 lo0 = qtrain_dequant_q4_u32_lo(pk.x, dq4);
            const uint2 hi0 = qtrain_dequant_q4_u32_hi(pk.x, dq4);
            const uint2 lo1 = qtrain_dequant_q4_u32_lo(pk.y, dq4);
            const uint2 hi1 = qtrain_dequant_q4_u32_hi(pk.y, dq4);
            sB[st][sw_b0] = make_uint4(lo0.x, lo0.y, hi0.x, hi0.y);
            sB[st][sw_b1] = make_uint4(lo1.x, lo1.y, hi1.x, hi1.y);
        } else {
            const uint2 lo0 = qtrain_dequant_q8_u32_to_u2(pk.x, sc8, bi8);
            const uint2 hi0 = qtrain_dequant_q8_u32_to_u2(pk.y, sc8, bi8);
            const uint2 lo1 = qtrain_dequant_q8_u32_to_u2(pk.z, sc8, bi8);
            const uint2 hi1 = qtrain_dequant_q8_u32_to_u2(pk.w, sc8, bi8);
            sB[st][sw_b0] = make_uint4(lo0.x, lo0.y, hi0.x, hi0.y);
            sB[st][sw_b1] = make_uint4(lo1.x, lo1.y, hi1.x, hi1.y);
        }
    };

    uint4 pk0 = make_uint4(0u, 0u, 0u, 0u);
    issue_a_and_prefetch_w(0u, 0u, pk0);
    tensa_cp_async_commit();
    dequant_store_w_full(0u, 0u, pk0);

    if (num_k > 1u) {
        uint4 pk1 = make_uint4(0u, 0u, 0u, 0u);
        issue_a_and_prefetch_w(1u, 1u, pk1);
        tensa_cp_async_commit();
        dequant_store_w_full(1u, 1u, pk1);
    } else {
        tensa_cp_async_commit();
    }
    tensa_cp_async_wait<1>();
    __syncthreads();

    uint st = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        const bool has_nxt = (kt + 2u < num_k);
        uint4 pk_n = make_uint4(0u, 0u, 0u, 0u);
        if (has_nxt) {
            issue_a_and_prefetch_w(kt + 2u, st2, pk_n);
        }
        tensa_cp_async_commit();

        qtrain_mma_warp_k32_4x4_nt_db_bf16(sA[st], sB[st], warp_m_row, warp_n_row, lane, c);

        if (has_nxt) {
            dequant_store_w_full(kt + 2u, st2, pk_n);
        }
        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    qtrain_store_warp_mma_bf16_4x4(
        y, row0, col0, warp_m_row, warp_n_row, p.m, p.n, p.alpha, p.beta, lane, c
    );
}

template <int BITS>
__device__ __forceinline__ void qmm_nn_tc128_impl(
    const bf16_t* dy,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* dx,
    const QuantTrainParams& p,
    uint3 tgid
) {
    constexpr uint BM = 128u;
    constexpr uint BK_OUT = 128u;
    constexpr uint BN_RED = 32u;

    const uint num_m = (p.m + BM - 1u) / BM;
    const uint num_k = (p.k + BK_OUT - 1u) / BK_OUT;
    if (tgid.y >= num_m || tgid.x >= num_k) return;

    constexpr uint GROUP_M = 8u;
    const uint linear = tgid.y * num_k + tgid.x;
    const uint group_ctas = GROUP_M * num_k;
    const uint group_id = linear / group_ctas;
    const uint first_m = group_id * GROUP_M;
    const uint group_m = min(num_m - first_m, GROUP_M);
    const uint in_group = linear - group_id * group_ctas;
    const uint row0 = (first_m + (in_group % group_m)) * BM;
    const uint col0 = (in_group / group_m) * BK_OUT;

    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint g_shift = qtrain_group_shift(p.group_size);
    const uint n_groups = p.k >> g_shift;
    const ulong row_bytes = (static_cast<ulong>(p.k) * static_cast<ulong>(BITS)) >> 3;
    const bool dy_vec = ((p.n & 7u) == 0u) && ((reinterpret_cast<size_t>(dy) & 15u) == 0u);
    const bool w_vec8 = ((reinterpret_cast<size_t>(w_q) & 7u) == 0u);

    __shared__ uint4 sA[3][BM * 4u];
    __shared__ uint4 sW[3][BN_RED * 16u];

    const uint warp_m_row = (sgitg >> 2) * 64u;
    const uint warp_n_row = (sgitg & 3u) * 32u;
    float c[4][4][4] = {{{0.f}}};

    const uint num_n = (p.n + BN_RED - 1u) / BN_RED;
    if (num_n == 0u) return;

    // A (dY[128, 32]): 256 threads load 2 uint4/thread into sA[st][swizzle_c4(r, c4)].
    const uint r_load = tid >> 2;
    const uint c4 = tid & 3u;
    const uint c_off = c4 << 3;
    const uint gr_a0 = row0 + r_load;
    const bool a0_ok = (gr_a0 < p.m);
    const bool a1_ok = (gr_a0 + 64u < p.m);
    const bf16_t* dy_row0 = dy + static_cast<ulong>(a0_ok ? gr_a0 : 0u) * static_cast<ulong>(p.n);
    const uint sw_a0 = tensa_swizzle_c4(r_load, c4);
    const uint sw_a1 = tensa_swizzle_c4(r_load + 64u, c4);

    // W[32, 128]: 256 threads -> 16 consecutive threads per row n (kc8 = 0..15) load 16
    // contiguous uint32 (Q4) / uint2 (Q8) along K (100% coalesced!), 2 rows/thread (ln0, ln0+16).
    // Pure non-blocking __ldg(scales/biases) into raw ushort regs (zero bit-packing before MMA)
    // so 100% of L2/HBM latency overlaps behind the 32 ping-pong Tensor Core MMAs.
    const uint ln0 = tid >> 4;
    const uint ln1 = ln0 + 16u;
    const uint kc8 = tid & 15u;
    const uint gk = col0 + (kc8 << 3);
    const bool k_ok = (gk < p.k);
    const uint g_idx = gk >> g_shift;
    const uint sw_w0 = qtrain_swizzle_w16(ln0, kc8);
    const uint sw_w1 = qtrain_swizzle_w16(ln1, kc8);
    const ulong k_byte_off = (BITS == 4) ? static_cast<ulong>(gk >> 1) : static_cast<ulong>(gk);

    auto issue_a_and_prefetch_w = [&](
        uint nt, uint st, uint2& pk0, uint2& pk1, ushort& s0, ushort& z0, ushort& s1, ushort& z1
    ) {
        const uint n0 = nt * BN_RED;
        const uint gn_a = n0 + c_off;
        const bf16_t* dy_row1 = a1_ok ? (dy_row0 + 64ull * static_cast<ulong>(p.n)) : dy;
        if (dy_vec) {
            const bool n_ok = (gn_a < p.n);
            const uint safe_nc = n_ok ? gn_a : 0u;
            tensa_cp_async_16_z(sA[st] + sw_a0, dy_row0 + safe_nc, a0_ok && n_ok);
            tensa_cp_async_16_z(sA[st] + sw_a1, dy_row1 + safe_nc, a1_ok && n_ok);
        } else {
            qtrain_load_bf16_u4_scalar(sA[st] + sw_a0, dy_row0, gn_a, p.n, a0_ok);
            qtrain_load_bf16_u4_scalar(sA[st] + sw_a1, dy_row1, gn_a, p.n, a1_ok);
        }
        const uint gn0 = n0 + ln0;
        const uint gn1 = n0 + ln1;
        const bool w0_ok = k_ok && (gn0 < p.n);
        const bool w1_ok = k_ok && (gn1 < p.n);
        if (w0_ok) {
            const uchar* wr0 = w_q + static_cast<ulong>(gn0) * row_bytes + k_byte_off;
            if constexpr (BITS == 4) {
                pk0.x = __ldg(reinterpret_cast<const uint*>(wr0));
            } else if (w_vec8) {
                pk0 = __ldg(reinterpret_cast<const uint2*>(wr0));
            } else {
                pk0.x = __ldg(reinterpret_cast<const uint*>(wr0));
                pk0.y = __ldg(reinterpret_cast<const uint*>(wr0 + 4u));
            }
            const ulong sz_off0 = static_cast<ulong>(gn0) * n_groups + g_idx;
            s0 = __ldg(scales + sz_off0);
            z0 = __ldg(biases + sz_off0);
        } else {
            pk0 = make_uint2(0u, 0u);
            s0 = 0u; z0 = 0u;
        }
        if (w1_ok) {
            const uchar* wr1 = w_q + static_cast<ulong>(gn1) * row_bytes + k_byte_off;
            if constexpr (BITS == 4) {
                pk1.x = __ldg(reinterpret_cast<const uint*>(wr1));
            } else if (w_vec8) {
                pk1 = __ldg(reinterpret_cast<const uint2*>(wr1));
            } else {
                pk1.x = __ldg(reinterpret_cast<const uint*>(wr1));
                pk1.y = __ldg(reinterpret_cast<const uint*>(wr1 + 4u));
            }
            const ulong sz_off1 = static_cast<ulong>(gn1) * n_groups + g_idx;
            s1 = __ldg(scales + sz_off1);
            z1 = __ldg(biases + sz_off1);
        } else {
            pk1 = make_uint2(0u, 0u);
            s1 = 0u; z1 = 0u;
        }
    };

    auto dequant_store_w_full = [&](
        uint st, uint2 pk0, uint2 pk1, ushort s0, ushort z0, ushort s1, ushort z1
    ) {
        if constexpr (BITS == 4) {
            const QTrainQ4Scale d0 = qtrain_make_q4_scale(s0, z0);
            const QTrainQ4Scale d1 = qtrain_make_q4_scale(s1, z1);
            const uint2 lo0 = qtrain_dequant_q4_u32_lo(pk0.x, d0);
            const uint2 hi0 = qtrain_dequant_q4_u32_hi(pk0.x, d0);
            const uint2 lo1 = qtrain_dequant_q4_u32_lo(pk1.x, d1);
            const uint2 hi1 = qtrain_dequant_q4_u32_hi(pk1.x, d1);
            sW[st][sw_w0] = make_uint4(lo0.x, lo0.y, hi0.x, hi0.y);
            sW[st][sw_w1] = make_uint4(lo1.x, lo1.y, hi1.x, hi1.y);
        } else {
            const float fs0 = bf16_to_f32(s0);
            const float fz0 = bf16_to_f32(z0);
            const float fs1 = bf16_to_f32(s1);
            const float fz1 = bf16_to_f32(z1);
            const uint2 lo0 = qtrain_dequant_q8_u32_to_u2(pk0.x, fs0, fz0);
            const uint2 hi0 = qtrain_dequant_q8_u32_to_u2(pk0.y, fs0, fz0);
            const uint2 lo1 = qtrain_dequant_q8_u32_to_u2(pk1.x, fs1, fz1);
            const uint2 hi1 = qtrain_dequant_q8_u32_to_u2(pk1.y, fs1, fz1);
            sW[st][sw_w0] = make_uint4(lo0.x, lo0.y, hi0.x, hi0.y);
            sW[st][sw_w1] = make_uint4(lo1.x, lo1.y, hi1.x, hi1.y);
        }
    };

    uint2 pk0_0 = make_uint2(0u, 0u), pk1_0 = make_uint2(0u, 0u);
    ushort s0_0 = 0u, z0_0 = 0u, s1_0 = 0u, z1_0 = 0u;
    issue_a_and_prefetch_w(0u, 0u, pk0_0, pk1_0, s0_0, z0_0, s1_0, z1_0);
    tensa_cp_async_commit();
    dequant_store_w_full(0u, pk0_0, pk1_0, s0_0, z0_0, s1_0, z1_0);

    if (num_n > 1u) {
        uint2 pk0_1 = make_uint2(0u, 0u), pk1_1 = make_uint2(0u, 0u);
        ushort s0_1 = 0u, z0_1 = 0u, s1_1 = 0u, z1_1 = 0u;
        issue_a_and_prefetch_w(1u, 1u, pk0_1, pk1_1, s0_1, z0_1, s1_1, z1_1);
        tensa_cp_async_commit();
        dequant_store_w_full(1u, pk0_1, pk1_1, s0_1, z0_1, s1_1, z1_1);
    } else {
        tensa_cp_async_commit();
    }
    tensa_cp_async_wait<1>();
    __syncthreads();

    uint st = 0u;
    for (uint nt = 0u; nt < num_n; ++nt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        const bool has_nxt = (nt + 2u < num_n);
        uint2 pk0_n = make_uint2(0u, 0u), pk1_n = make_uint2(0u, 0u);
        ushort s0_n = 0u, z0_n = 0u, s1_n = 0u, z1_n = 0u;
        if (has_nxt) {
            issue_a_and_prefetch_w(nt + 2u, st2, pk0_n, pk1_n, s0_n, z0_n, s1_n, z1_n);
        }
        tensa_cp_async_commit();

        qtrain_mma_warp_k32_4x4_nn_db_bf16(sA[st], sW[st], warp_m_row, warp_n_row, lane, c);

        if (has_nxt) {
            dequant_store_w_full(st2, pk0_n, pk1_n, s0_n, z0_n, s1_n, z1_n);
        }
        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    qtrain_store_warp_mma_bf16_4x4(
        dx, row0, col0, warp_m_row, warp_n_row, p.m, p.k, p.alpha, p.beta, lane, c
    );
}

TENSA_KERNEL_BOUNDS(256, 2) qmm_nt_4b_tc128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* y,
    const QuantTrainParams p
) {
    qmm_nt_tc128_impl<4>(x, w_q, scales, biases, y, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(256, 2) qmm_nt_8b_tc128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* y,
    const QuantTrainParams p
) {
    qmm_nt_tc128_impl<8>(x, w_q, scales, biases, y, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(256, 2) qmm_nn_4b_tc128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* dx,
    const QuantTrainParams p
) {
    qmm_nn_tc128_impl<4>(dy, w_q, scales, biases, dx, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(256, 2) qmm_nn_8b_tc128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* dx,
    const QuantTrainParams p
) {
    qmm_nn_tc128_impl<8>(dy, w_q, scales, biases, dx, p, threadgroup_position_in_grid());
}

// ============================================================================
// 10c. SM80+ Streaming Vectorized Q4/Q8 -> BF16 Dequantization (`clade:DES-574`)
//      1 thread = 16 contiguous weights (`LDG.64` Q4 / `LDG.128` Q8 -> 2x `STG.128`),
//      reusing zero-I2F shift+mask Q4 (SM90+ native bf16x2) and PRMT+FADD Q8 unpackers
//      to saturate A100/H100 HBM bandwidth (~40 us for 11008x2048) before cuBLASLt GEMM.
// ============================================================================

template <int BITS>
__device__ __forceinline__ void qdequant_to_bf16_vec_impl(
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* dst_bf16,
    const QuantTrainParams& p,
    const ulong idx
) {
    const uint k16 = p.k >> 4;
    const ulong total = static_cast<ulong>(p.n) * static_cast<ulong>(k16);
    if (idx >= total) return;

    const ulong row = idx / static_cast<ulong>(k16);
    const uint col16 = static_cast<uint>(idx - row * static_cast<ulong>(k16));
    const uint col = col16 << 4;
    const uint g_shift = qtrain_group_shift(p.group_size);
    const uint n_groups = p.k >> g_shift;
    const uint g = col >> g_shift;
    const ulong sz_off = row * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
    const ushort sc_bits = __ldg(scales + sz_off);
    const ushort zr_bits = __ldg(biases + sz_off);

    uint4 out0, out1;
    if constexpr (BITS == 4) {
        const ulong byte_off = row * static_cast<ulong>(p.k >> 1) + static_cast<ulong>(col >> 1);
        const uchar* wp = w_q + byte_off;
        uint w0, w1;
        if ((reinterpret_cast<size_t>(w_q) & 7u) == 0u) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(wp));
            w0 = v.x; w1 = v.y;
        } else {
            w0 = __ldg(reinterpret_cast<const uint*>(wp));
            w1 = __ldg(reinterpret_cast<const uint*>(wp + 4u));
        }
        const QTrainQ4Scale d = qtrain_make_q4_scale(sc_bits, zr_bits);
        const uint2 lo0 = qtrain_dequant_q4_u32_lo(w0, d);
        const uint2 hi0 = qtrain_dequant_q4_u32_hi(w0, d);
        const uint2 lo1 = qtrain_dequant_q4_u32_lo(w1, d);
        const uint2 hi1 = qtrain_dequant_q4_u32_hi(w1, d);
        out0 = make_uint4(lo0.x, lo0.y, hi0.x, hi0.y);
        out1 = make_uint4(lo1.x, lo1.y, hi1.x, hi1.y);
    } else {
        const ulong byte_off = row * static_cast<ulong>(p.k) + static_cast<ulong>(col);
        const uchar* wp = w_q + byte_off;
        uint4 pk;
        if ((reinterpret_cast<size_t>(w_q) & 15u) == 0u) {
            pk = __ldg(reinterpret_cast<const uint4*>(wp));
        } else {
            pk.x = __ldg(reinterpret_cast<const uint*>(wp));
            pk.y = __ldg(reinterpret_cast<const uint*>(wp + 4u));
            pk.z = __ldg(reinterpret_cast<const uint*>(wp + 8u));
            pk.w = __ldg(reinterpret_cast<const uint*>(wp + 12u));
        }
        const float sc = bf16_to_f32(sc_bits);
        const float bi = bf16_to_f32(zr_bits);
        const uint2 lo0 = qtrain_dequant_q8_u32_to_u2(pk.x, sc, bi);
        const uint2 hi0 = qtrain_dequant_q8_u32_to_u2(pk.y, sc, bi);
        const uint2 lo1 = qtrain_dequant_q8_u32_to_u2(pk.z, sc, bi);
        const uint2 hi1 = qtrain_dequant_q8_u32_to_u2(pk.w, sc, bi);
        out0 = make_uint4(lo0.x, lo0.y, hi0.x, hi0.y);
        out1 = make_uint4(lo1.x, lo1.y, hi1.x, hi1.y);
    }

    if ((reinterpret_cast<size_t>(dst_bf16) & 15u) == 0u) {
        uint4* dst4 = reinterpret_cast<uint4*>(dst_bf16) + (idx << 1);
        dst4[0] = out0;
        dst4[1] = out1;
    } else {
        bf16_t* dst = dst_bf16 + (idx << 4);
        const uint words[8] = { out0.x, out0.y, out0.z, out0.w, out1.x, out1.y, out1.z, out1.w };
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            dst[i * 2u] = static_cast<ushort>(words[i] & 0xFFFFu);
            dst[i * 2u + 1u] = static_cast<ushort>(words[i] >> 16);
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 4) qdequant_4b_to_bf16_vec(
    TENSA_GRID_PARAM,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* dst_bf16,
    const QuantTrainParams p
) {
    const ulong idx =
        static_cast<ulong>(threadgroup_position_in_grid().x) * 256ull
        + static_cast<ulong>(thread_index_in_threadgroup());
    qdequant_to_bf16_vec_impl<4>(w_q, scales, biases, dst_bf16, p, idx);
}

TENSA_KERNEL_BOUNDS(256, 4) qdequant_8b_to_bf16_vec(
    TENSA_GRID_PARAM,
    const uchar* w_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* dst_bf16,
    const QuantTrainParams p
) {
    const ulong idx =
        static_cast<ulong>(threadgroup_position_in_grid().x) * 256ull
        + static_cast<ulong>(thread_index_in_threadgroup());
    qdequant_to_bf16_vec_impl<8>(w_q, scales, biases, dst_bf16, p, idx);
}

#endif  // __CUDA_ARCH__ >= 800

// ============================================================================
// 11. Apple Cut Cross-Entropy (CCE) Chunked Large-Vocab LM-Head Loss Helpers
// ============================================================================

static __device__ __forceinline__ float tensa_fast_exp2f(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return __expf(x * 0.6931471805599453f);
#endif
}

TENSA_KERNEL_BOUNDS(256, 4) cce_lse_update_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ z_tile,
    const uint* __restrict__ targets,
    float* __restrict__ row_max,
    float* __restrict__ row_sum,
    float* __restrict__ target_logit,
    float* __restrict__ row_logit_sum,
    const CceTileParams p
) {
    const uint r = threadgroup_position_in_grid().y;
    if (r >= p.rows) return;
    const uint tid = thread_index_in_threadgroup();
    const uint target = __ldg(targets + r);
    if (target == 0xFFFFFFFFu) {
        if (tid == 0u && p.is_first != 0u) {
            row_max[r] = 0.0f;
            row_sum[r] = 1.0f;
            if (p._pad == 0u) {
                target_logit[r] = 0.0f;
                row_logit_sum[r] = 0.0f;
            }
        }
        return;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    const uint nthreads = blockDim.x;
    const uint nwarps = nthreads >> 5;
    const float inv_t = 1.0f / p.temperature;
    const float inv_t_log2e = inv_t * LOG2E;
    const ulong base = static_cast<ulong>(r) * p.chunk_v;
    const bool vec8 = ((p.chunk_v & 7u) == 0u)
        && ((reinterpret_cast<unsigned long long>(z_tile + base) & 15ull) == 0ull);
    const bool vec4 = ((p.chunk_v & 3u) == 0u)
        && ((reinterpret_cast<unsigned long long>(z_tile + base) & 7ull) == 0ull);

    __shared__ float sg_buf[8];
    __shared__ float tile_max_s;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;

    // Single-pass register-cached path: for `chunk_v <= 16 * blockDim.x` (up to 2 `uint4` = 16
    // BF16s per thread, e.g. `cv <= 4096` at 256 threads), load each `uint4` ONCE into registers,
    // reduce tile max, and compute `ex2.approx` directly from registers with ZERO second L2 read!
    if (vec8 && p.softcap <= 0.0f && p.label_smoothing <= 0.0f && (p.chunk_v >> 3) <= (nthreads << 1)) {
        const uint cv8 = p.chunk_v >> 3;
        const uint4* z8 = reinterpret_cast<const uint4*>(z_tile + base);
        float a0 = -1e30f, a1 = -1e30f, a2 = -1e30f, a3 = -1e30f;
        float a4 = -1e30f, a5 = -1e30f, a6 = -1e30f, a7 = -1e30f;
        float b0 = -1e30f, b1 = -1e30f, b2 = -1e30f, b3 = -1e30f;
        float b4 = -1e30f, b5 = -1e30f, b6 = -1e30f, b7 = -1e30f;
        float lmax = -1e30f;
        const bool has_a = tid < cv8;
        const bool has_b = (tid + nthreads) < cv8;
        if (has_a) {
            const uint4 pk = __ldg(z8 + tid);
            a0 = bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu));
            a1 = bf16_to_f32(static_cast<ushort>(pk.x >> 16));
            a2 = bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu));
            a3 = bf16_to_f32(static_cast<ushort>(pk.y >> 16));
            a4 = bf16_to_f32(static_cast<ushort>(pk.z & 0xFFFFu));
            a5 = bf16_to_f32(static_cast<ushort>(pk.z >> 16));
            a6 = bf16_to_f32(static_cast<ushort>(pk.w & 0xFFFFu));
            a7 = bf16_to_f32(static_cast<ushort>(pk.w >> 16));
            lmax = fmaxf(
                fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)),
                fmaxf(fmaxf(a4, a5), fmaxf(a6, a7))
            ) * inv_t;
        }
        if (has_b) {
            const uint4 pk = __ldg(z8 + tid + nthreads);
            b0 = bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu));
            b1 = bf16_to_f32(static_cast<ushort>(pk.x >> 16));
            b2 = bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu));
            b3 = bf16_to_f32(static_cast<ushort>(pk.y >> 16));
            b4 = bf16_to_f32(static_cast<ushort>(pk.z & 0xFFFFu));
            b5 = bf16_to_f32(static_cast<ushort>(pk.z >> 16));
            b6 = bf16_to_f32(static_cast<ushort>(pk.w & 0xFFFFu));
            b7 = bf16_to_f32(static_cast<ushort>(pk.w >> 16));
            float mb = fmaxf(
                fmaxf(fmaxf(b0, b1), fmaxf(b2, b3)),
                fmaxf(fmaxf(b4, b5), fmaxf(b6, b7))
            ) * inv_t;
            lmax = fmaxf(lmax, mb);
        }
        float sm = simd_max(lmax);
        if (lane == 0u) sg_buf[sg] = sm;
        __syncthreads();
        if (sg == 0u) {
            float m = simd_max((lane < nwarps) ? sg_buf[lane] : -1e30f);
            if (lane == 0u) tile_max_s = m;
        }
        __syncthreads();
        const float tm = tile_max_s;
        const float tm_log2e = tm * LOG2E;
        float lsum = 0.0f;
        if (has_a) {
            lsum += tensa_fast_exp2f(fmaf(a0, inv_t_log2e, -tm_log2e))
                  + tensa_fast_exp2f(fmaf(a1, inv_t_log2e, -tm_log2e))
                  + tensa_fast_exp2f(fmaf(a2, inv_t_log2e, -tm_log2e))
                  + tensa_fast_exp2f(fmaf(a3, inv_t_log2e, -tm_log2e))
                  + tensa_fast_exp2f(fmaf(a4, inv_t_log2e, -tm_log2e))
                  + tensa_fast_exp2f(fmaf(a5, inv_t_log2e, -tm_log2e))
                  + tensa_fast_exp2f(fmaf(a6, inv_t_log2e, -tm_log2e))
                  + tensa_fast_exp2f(fmaf(a7, inv_t_log2e, -tm_log2e));
        }
        if (has_b) {
            lsum += tensa_fast_exp2f(fmaf(b0, inv_t_log2e, -tm_log2e))
                  + tensa_fast_exp2f(fmaf(b1, inv_t_log2e, -tm_log2e))
                  + tensa_fast_exp2f(fmaf(b2, inv_t_log2e, -tm_log2e))
                  + tensa_fast_exp2f(fmaf(b3, inv_t_log2e, -tm_log2e))
                  + tensa_fast_exp2f(fmaf(b4, inv_t_log2e, -tm_log2e))
                  + tensa_fast_exp2f(fmaf(b5, inv_t_log2e, -tm_log2e))
                  + tensa_fast_exp2f(fmaf(b6, inv_t_log2e, -tm_log2e))
                  + tensa_fast_exp2f(fmaf(b7, inv_t_log2e, -tm_log2e));
        }
        float ss = simd_sum(lsum);
        if (lane == 0u) sg_buf[sg] = ss;
        __syncthreads();
        if (sg == 0u) {
            float tot_s = simd_sum((lane < nwarps) ? sg_buf[lane] : 0.0f);
            if (lane == 0u) {
                if (p.is_first != 0u) {
                    row_max[r] = tm;
                    row_sum[r] = tot_s;
                    if (p._pad == 0u) target_logit[r] = 0.0f;
                } else {
                    float pm = row_max[r];
                    float ps = row_sum[r];
                    float nm = fmaxf(pm, tm);
                    row_max[r] = nm;
                    row_sum[r] = ps * expf(pm - nm) + tot_s * expf(tm - nm);
                }
                if (target >= p.v_offset && target < p.v_offset + p.chunk_v) {
                    float z_t = bf16_to_f32(__ldg(z_tile + base + static_cast<ulong>(target - p.v_offset)));
                    target_logit[r] = z_t * inv_t;
                }
            }
        }
        return;
    }

    float lmax = -1e30f;
    if (vec8 && p.softcap <= 0.0f) {
        const uint cv8 = p.chunk_v >> 3;
        const uint4* z8 = reinterpret_cast<const uint4*>(z_tile + base);
        for (uint j = tid; j < cv8; j += nthreads) {
            const uint4 pk = __ldg(z8 + j);
            float f0 = bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu));
            float f1 = bf16_to_f32(static_cast<ushort>(pk.x >> 16));
            float f2 = bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu));
            float f3 = bf16_to_f32(static_cast<ushort>(pk.y >> 16));
            float f4 = bf16_to_f32(static_cast<ushort>(pk.z & 0xFFFFu));
            float f5 = bf16_to_f32(static_cast<ushort>(pk.z >> 16));
            float f6 = bf16_to_f32(static_cast<ushort>(pk.w & 0xFFFFu));
            float f7 = bf16_to_f32(static_cast<ushort>(pk.w >> 16));
            float m8 = fmaxf(fmaxf(fmaxf(f0, f1), fmaxf(f2, f3)), fmaxf(fmaxf(f4, f5), fmaxf(f6, f7))) * inv_t;
            lmax = fmaxf(lmax, m8);
        }
    } else if (vec4 && p.softcap <= 0.0f) {
        const uint cv4 = p.chunk_v >> 2;
        const uint2* z4 = reinterpret_cast<const uint2*>(z_tile + base);
        for (uint j = tid; j < cv4; j += nthreads) {
            uint2 pk = __ldg(z4 + j);
            float f0 = bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu)) * inv_t;
            float f1 = bf16_to_f32(static_cast<ushort>(pk.x >> 16)) * inv_t;
            float f2 = bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu)) * inv_t;
            float f3 = bf16_to_f32(static_cast<ushort>(pk.y >> 16)) * inv_t;
            lmax = fmaxf(lmax, fmaxf(fmaxf(f0, f1), fmaxf(f2, f3)));
        }
    } else {
        for (uint j = tid; j < p.chunk_v; j += nthreads) {
            float s = tensa_apply_softcap(bf16_to_f32(__ldg(z_tile + base + j)), p.softcap) * inv_t;
            lmax = fmaxf(lmax, s);
        }
    }

    float sm = simd_max(lmax);
    if (lane == 0u) sg_buf[sg] = sm;
    __syncthreads();
    if (sg == 0u) {
        float m = simd_max((lane < nwarps) ? sg_buf[lane] : -1e30f);
        if (lane == 0u) tile_max_s = m;
    }
    __syncthreads();
    const float tm = tile_max_s;
    const float tm_log2e = tm * LOG2E;

    float lsum = 0.0f;
    float lsum_logit = 0.0f;
    const bool track_sum = p.label_smoothing > 0.0f;
    if (vec8 && p.softcap <= 0.0f) {
        const uint cv8 = p.chunk_v >> 3;
        const uint4* z8 = reinterpret_cast<const uint4*>(z_tile + base);
        for (uint j = tid; j < cv8; j += nthreads) {
            const uint4 pk = __ldg(z8 + j);
            const float f0 = bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu));
            const float f1 = bf16_to_f32(static_cast<ushort>(pk.x >> 16));
            const float f2 = bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu));
            const float f3 = bf16_to_f32(static_cast<ushort>(pk.y >> 16));
            const float f4 = bf16_to_f32(static_cast<ushort>(pk.z & 0xFFFFu));
            const float f5 = bf16_to_f32(static_cast<ushort>(pk.z >> 16));
            const float f6 = bf16_to_f32(static_cast<ushort>(pk.w & 0xFFFFu));
            const float f7 = bf16_to_f32(static_cast<ushort>(pk.w >> 16));
            lsum += tensa_fast_exp2f(fmaf(f0, inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(f1, inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(f2, inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(f3, inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(f4, inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(f5, inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(f6, inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(f7, inv_t_log2e, -tm_log2e));
            if (track_sum) {
                lsum_logit += (f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7) * inv_t;
            }
        }
    } else if (vec4 && p.softcap <= 0.0f) {
        const uint cv4 = p.chunk_v >> 2;
        const uint2* z4 = reinterpret_cast<const uint2*>(z_tile + base);
        for (uint j = tid; j < cv4; j += nthreads) {
            uint2 pk = __ldg(z4 + j);
            const float f0 = bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu));
            const float f1 = bf16_to_f32(static_cast<ushort>(pk.x >> 16));
            const float f2 = bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu));
            const float f3 = bf16_to_f32(static_cast<ushort>(pk.y >> 16));
            lsum += tensa_fast_exp2f(fmaf(f0, inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(f1, inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(f2, inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(f3, inv_t_log2e, -tm_log2e));
            if (track_sum) {
                lsum_logit += (f0 + f1 + f2 + f3) * inv_t;
            }
        }
    } else {
        for (uint j = tid; j < p.chunk_v; j += nthreads) {
            float s = tensa_apply_softcap(bf16_to_f32(__ldg(z_tile + base + j)), p.softcap) * inv_t;
            lsum += __expf(s - tm);
            if (track_sum) lsum_logit += s;
        }
    }
    float ss = simd_sum(lsum);
    if (lane == 0u) sg_buf[sg] = ss;
    __syncthreads();
    if (sg == 0u) {
        float tot_s = simd_sum((lane < nwarps) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) {
            if (p.is_first != 0u) {
                row_max[r] = tm;
                row_sum[r] = tot_s;
                if (p._pad == 0u) target_logit[r] = 0.0f;
            } else {
                float pm = row_max[r];
                float ps = row_sum[r];
                float nm = fmaxf(pm, tm);
                row_max[r] = nm;
                row_sum[r] = ps * expf(pm - nm) + tot_s * expf(tm - nm);
            }
            if (target >= p.v_offset && target < p.v_offset + p.chunk_v) {
                float z_t = bf16_to_f32(__ldg(z_tile + base + static_cast<ulong>(target - p.v_offset)));
                target_logit[r] = tensa_apply_softcap(z_t, p.softcap) * inv_t;
            }
        }
    }
    if (track_sum) {
        __syncthreads();
        float sl = simd_sum(lsum_logit);
        if (lane == 0u) sg_buf[sg] = sl;
        __syncthreads();
        if (sg == 0u) {
            float tot_l = simd_sum((lane < nwarps) ? sg_buf[lane] : 0.0f);
            if (lane == 0u) {
                if (p.is_first != 0u) {
                    row_logit_sum[r] = tot_l;
                } else {
                    row_logit_sum[r] += tot_l;
                }
            }
        }
    } else if (tid == 0u && p.is_first != 0u && p._pad == 0u) {
        row_logit_sum[r] = 0.0f;
    }
}

TENSA_KERNEL cce_loss_finalize_f32(
    TENSA_GRID_PARAM,
    const float* row_max,
    const float* row_sum,
    const float* target_logit,
    const uint* targets,
    const float* row_weights,
    float* lse_out,
    float* logprob_out,
    float* loss_out,
    const float* row_logit_sum,
    const CceTileParams p
) {
    const uint r = thread_position_in_grid().x;
    if (r >= p.rows) return;
    if (targets[r] == 0xFFFFFFFFu) {
        lse_out[r] = 0.0f;
        logprob_out[r] = 0.0f;
        loss_out[r] = 0.0f;
        return;
    }
    float lse = row_max[r] + logf(fmaxf(row_sum[r], 1e-30f));
    float lp = target_logit[r] - lse;
    float rw = row_weights[r];
    lse_out[r] = lse;
    logprob_out[r] = lp;
    float ce_loss;
    if (p.mode == 1u) {
        ce_loss = rw * lp;
    } else if (p.label_smoothing > 0.0f && p.total_vocab > 0u) {
        float mean_s = row_logit_sum[r] / static_cast<float>(p.total_vocab);
        float lp_smooth = (1.0f - p.label_smoothing) * lp + p.label_smoothing * (mean_s - lse);
        ce_loss = rw * (-lp_smooth);
    } else {
        ce_loss = rw * (-lp);
    }
    float logz_loss = 0.0f;
    if (p.log_z_scale != 0.0f) {
        float diff = lse - p.log_z_target;
        logz_loss = p.log_z_scale * diff * diff;
    }
    loss_out[r] = ce_loss + logz_loss;
}

TENSA_KERNEL_BOUNDS(256, 4) cce_dlogits_tile_bf16(
    TENSA_GRID_PARAM,
    bf16_t* __restrict__ z_tile,
    const float* __restrict__ lse,
    const uint* __restrict__ targets,
    const float* __restrict__ row_weights,
    const CceTileParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint r = gid.y;
    if (r >= p.rows) return;
    const uint target = __ldg(targets + r);
    const ulong base = static_cast<ulong>(r) * p.chunk_v;

    // Ultra-fast 8-BF16 (`uint4` 128-bit) vectorized path when caller dispatches `(chunk_v/8, rows, 1)`
    // (`_pad == 2` indicates vec8 grid). Uses `ex2.approx.ftz.f32` and a branch-free no-target fast
    // path that triggers on >99% of vocabulary tiles.
    if (p._pad == 2u) {
        const uint j8 = gid.x;
        const uint j0 = j8 << 3;
        if (j0 >= p.chunk_v) return;
        uint4* z8 = reinterpret_cast<uint4*>(z_tile + base);
        if (target == 0xFFFFFFFFu) {
            z8[j8] = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        constexpr float LOG2E = 1.4426950408889634f;
        const float inv_t = 1.0f / p.temperature;
        const float sign = (p.mode == 1u) ? -1.0f : 1.0f;
        const float eps = (p.mode == 0u) ? p.label_smoothing : 0.0f;
        const float base_coeff = sign * __ldg(row_weights + r) * inv_t;
        const float tgt_coeff = base_coeff * (1.0f - eps);
        const float smooth_term = (eps > 0.0f && p.total_vocab > 0u)
            ? (base_coeff * (eps / static_cast<float>(p.total_vocab)))
            : 0.0f;
        const float lse_r = __ldg(lse + r);
        const float prob_coeff = base_coeff + ((p.log_z_scale != 0.0f)
            ? (2.0f * p.log_z_scale * (lse_r - p.log_z_target) * inv_t)
            : 0.0f);
        const uint4 pk = z8[j8];
        const uint v0 = p.v_offset + j0;
        if (p.softcap <= 0.0f) {
            const float inv_t_log2e = inv_t * LOG2E;
            const float neg_lse_log2e = -lse_r * LOG2E;
            const bool has_tgt_here = (target >= v0 && target < v0 + 8u);
            if (!has_tgt_here) {
                auto proc2_fast = [&](uint u) -> uint {
                    const float z0 = bf16_to_f32(static_cast<ushort>(u & 0xFFFFu));
                    const float z1 = bf16_to_f32(static_cast<ushort>(u >> 16));
                    const float d0 = prob_coeff * tensa_fast_exp2f(fmaf(z0, inv_t_log2e, neg_lse_log2e)) - smooth_term;
                    const float d1 = prob_coeff * tensa_fast_exp2f(fmaf(z1, inv_t_log2e, neg_lse_log2e)) - smooth_term;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    return tensa_f32x2_to_bf16x2(d0, d1);
#else
                    return tensa_pack_bf16x2(f32_to_bf16(d0), f32_to_bf16(d1));
#endif
                };
                uint4 out;
                out.x = proc2_fast(pk.x);
                out.y = proc2_fast(pk.y);
                out.z = proc2_fast(pk.z);
                out.w = proc2_fast(pk.w);
                z8[j8] = out;
                return;
            }
            auto proc2_tgt = [&](uint u, uint off) -> uint {
                const float z0 = bf16_to_f32(static_cast<ushort>(u & 0xFFFFu));
                const float z1 = bf16_to_f32(static_cast<ushort>(u >> 16));
                const float d0 = prob_coeff * tensa_fast_exp2f(fmaf(z0, inv_t_log2e, neg_lse_log2e)) - ((v0 + off == target) ? tgt_coeff : 0.0f) - smooth_term;
                const float d1 = prob_coeff * tensa_fast_exp2f(fmaf(z1, inv_t_log2e, neg_lse_log2e)) - ((v0 + off + 1u == target) ? tgt_coeff : 0.0f) - smooth_term;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                return tensa_f32x2_to_bf16x2(d0, d1);
#else
                return tensa_pack_bf16x2(f32_to_bf16(d0), f32_to_bf16(d1));
#endif
            };
            uint4 out;
            out.x = proc2_tgt(pk.x, 0u);
            out.y = proc2_tgt(pk.y, 2u);
            out.z = proc2_tgt(pk.z, 4u);
            out.w = proc2_tgt(pk.w, 6u);
            z8[j8] = out;
            return;
        }
        auto proc2_sc = [&](uint u, uint off) -> uint {
            const float z0 = bf16_to_f32(static_cast<ushort>(u & 0xFFFFu));
            const float z1 = bf16_to_f32(static_cast<ushort>(u >> 16));
            const float d0 = (prob_coeff * __expf(tensa_apply_softcap(z0, p.softcap) * inv_t - lse_r) - ((v0 + off == target) ? tgt_coeff : 0.0f) - smooth_term) * tensa_softcap_deriv(z0, p.softcap);
            const float d1 = (prob_coeff * __expf(tensa_apply_softcap(z1, p.softcap) * inv_t - lse_r) - ((v0 + off + 1u == target) ? tgt_coeff : 0.0f) - smooth_term) * tensa_softcap_deriv(z1, p.softcap);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            return tensa_f32x2_to_bf16x2(d0, d1);
#else
            return tensa_pack_bf16x2(f32_to_bf16(d0), f32_to_bf16(d1));
#endif
        };
        uint4 out;
        out.x = proc2_sc(pk.x, 0u);
        out.y = proc2_sc(pk.y, 2u);
        out.z = proc2_sc(pk.z, 4u);
        out.w = proc2_sc(pk.w, 6u);
        z8[j8] = out;
        return;
    }

    // Fast 4-BF16 vectorized path when caller dispatches `(chunk_v/4, rows, 1)` on CUDA
    // (`_pad == 1` indicates vec4 grid).
    if (p._pad == 1u) {
        const uint j4 = gid.x;
        const uint j0 = j4 << 2;
        if (j0 >= p.chunk_v) return;
        uint2* z4 = reinterpret_cast<uint2*>(z_tile + base);
        if (target == 0xFFFFFFFFu) {
            z4[j4] = make_uint2(0u, 0u);
            return;
        }
        const float inv_t = 1.0f / p.temperature;
        const float sign = (p.mode == 1u) ? -1.0f : 1.0f;
        const float eps = (p.mode == 0u) ? p.label_smoothing : 0.0f;
        const float base_coeff = sign * __ldg(row_weights + r) * inv_t;
        const float tgt_coeff = base_coeff * (1.0f - eps);
        const float smooth_term = (eps > 0.0f && p.total_vocab > 0u)
            ? (base_coeff * (eps / static_cast<float>(p.total_vocab)))
            : 0.0f;
        const float lse_r = __ldg(lse + r);
        const float prob_coeff = base_coeff + ((p.log_z_scale != 0.0f)
            ? (2.0f * p.log_z_scale * (lse_r - p.log_z_target) * inv_t)
            : 0.0f);
        const uint2 pk = z4[j4];
        const float z0 = bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu));
        const float z1 = bf16_to_f32(static_cast<ushort>(pk.x >> 16));
        const float z2 = bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu));
        const float z3 = bf16_to_f32(static_cast<ushort>(pk.y >> 16));
        const uint v0 = p.v_offset + j0;
        float d0, d1, d2, d3;
        if (p.softcap <= 0.0f) {
            d0 = prob_coeff * __expf(z0 * inv_t - lse_r) - ((v0 + 0u == target) ? tgt_coeff : 0.0f) - smooth_term;
            d1 = prob_coeff * __expf(z1 * inv_t - lse_r) - ((v0 + 1u == target) ? tgt_coeff : 0.0f) - smooth_term;
            d2 = prob_coeff * __expf(z2 * inv_t - lse_r) - ((v0 + 2u == target) ? tgt_coeff : 0.0f) - smooth_term;
            d3 = prob_coeff * __expf(z3 * inv_t - lse_r) - ((v0 + 3u == target) ? tgt_coeff : 0.0f) - smooth_term;
        } else {
            d0 = (prob_coeff * __expf(tensa_apply_softcap(z0, p.softcap) * inv_t - lse_r) - ((v0 + 0u == target) ? tgt_coeff : 0.0f) - smooth_term) * tensa_softcap_deriv(z0, p.softcap);
            d1 = (prob_coeff * __expf(tensa_apply_softcap(z1, p.softcap) * inv_t - lse_r) - ((v0 + 1u == target) ? tgt_coeff : 0.0f) - smooth_term) * tensa_softcap_deriv(z1, p.softcap);
            d2 = (prob_coeff * __expf(tensa_apply_softcap(z2, p.softcap) * inv_t - lse_r) - ((v0 + 2u == target) ? tgt_coeff : 0.0f) - smooth_term) * tensa_softcap_deriv(z2, p.softcap);
            d3 = (prob_coeff * __expf(tensa_apply_softcap(z3, p.softcap) * inv_t - lse_r) - ((v0 + 3u == target) ? tgt_coeff : 0.0f) - smooth_term) * tensa_softcap_deriv(z3, p.softcap);
        }
        uint2 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        out.x = tensa_f32x2_to_bf16x2(d0, d1);
        out.y = tensa_f32x2_to_bf16x2(d2, d3);
#else
        out.x = tensa_pack_bf16x2(f32_to_bf16(d0), f32_to_bf16(d1));
        out.y = tensa_pack_bf16x2(f32_to_bf16(d2), f32_to_bf16(d3));
#endif
        z4[j4] = out;
        return;
    }

    const uint j = gid.x;
    if (j >= p.chunk_v) return;
    const ulong idx = base + j;
    if (target == 0xFFFFFFFFu) {
        z_tile[idx] = f32_to_bf16(0.0f);
        return;
    }
    const float inv_t = 1.0f / p.temperature;
    const float z_raw = bf16_to_f32(z_tile[idx]);
    const float s = tensa_apply_softcap(z_raw, p.softcap) * inv_t;
    const float lse_r = __ldg(lse + r);
    const float prob = __expf(s - lse_r);
    const float ind = ((p.v_offset + j) == target) ? 1.0f : 0.0f;
    const float sign = (p.mode == 1u) ? -1.0f : 1.0f;
    const float eps = (p.mode == 0u) ? p.label_smoothing : 0.0f;
    const float base_coeff = sign * __ldg(row_weights + r) * inv_t;
    const float tgt_coeff = base_coeff * (1.0f - eps);
    const float smooth_term = (eps > 0.0f && p.total_vocab > 0u)
        ? (base_coeff * (eps / static_cast<float>(p.total_vocab)))
        : 0.0f;
    const float prob_coeff = base_coeff + ((p.log_z_scale != 0.0f)
        ? (2.0f * p.log_z_scale * (lse_r - p.log_z_target) * inv_t)
        : 0.0f);
    const float d_z = (prob_coeff * prob - tgt_coeff * ind - smooth_term)
        * tensa_softcap_deriv(z_raw, p.softcap);
    z_tile[idx] = f32_to_bf16(d_z);
}

// ============================================================================
// 11. Backend-Neutral Causal LM Forward & Utility Helpers (Stage A)
// ============================================================================

TENSA_KERNEL rope_fwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uint* pos_ids,
    const float* cos_tbl,
    const float* sin_tbl,
    bf16_t* y,
    const RopeBwdParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_d = p.head_dim >> 1;
    const uint i = gid.x;
    const uint h = gid.y;
    const uint s = gid.z;
    if (i >= half_d || h >= p.heads || s >= p.s) return;

    const uint pos = pos_ids[s];
    const float c = cos_tbl[static_cast<ulong>(pos) * half_d + i];
    const float sn = sin_tbl[static_cast<ulong>(pos) * half_d + i];
    const ulong base = (static_cast<ulong>(s) * p.heads + h) * p.head_dim;
    const float x0 = bf16_to_f32(x[base + i]);
    const float x1 = bf16_to_f32(x[base + half_d + i]);
    y[base + i] = f32_to_bf16(fmaf(x0, c, -x1 * sn));
    y[base + half_d + i] = f32_to_bf16(fmaf(x1, c, x0 * sn));
}

TENSA_KERNEL_BOUNDS(32, 8) sdpa_fwd_causal_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    float* lse_out,
    const SdpaFwdParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint h = tgid.x;
    const uint qi = tgid.y;
    const uint lane = thread_index_in_simdgroup();
    if (h >= p.n_heads || qi >= p.q_len) return;

    const uint kv_h = h / (p.n_heads / p.kv_heads);
    const uint hd = p.head_dim;
    const uint k_limit = min(p.kv_len, p.q_pos_offset + qi + 1u);

    const ulong q_base = (static_cast<ulong>(qi) * p.n_heads + h) * hd;
    float q_reg[8];
    float acc[8];
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        q_reg[r] = (d < hd) ? bf16_to_f32(__ldg(q + q_base + d)) : 0.0f;
        acc[r] = 0.0f;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;
    for (uint kj = 0u; kj < k_limit; ++kj) {
        const ulong kv_base = (static_cast<ulong>(kj) * p.kv_heads + kv_h) * hd;
        float dot = 0.0f;
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                dot = fmaf(q_reg[r], bf16_to_f32(__ldg(k + kv_base + d)), dot);
            }
        }
        const float score = simd_sum(dot) * p.scale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        const float w = expf(score - m_new);
        l_val = l_val * alpha + w;
        m_val = m_new;
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                acc[r] = fmaf(acc[r], alpha, w * bf16_to_f32(__ldg(v + kv_base + d)));
            }
        }
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        if (d < hd) {
            out[q_base + d] = f32_to_bf16(acc[r] * inv_l);
        }
    }
    if (lane == 0u) {
        lse_out[static_cast<ulong>(qi) * p.n_heads + h] =
            (l_val > 0.0f) ? (m_val + logf(fmaxf(l_val, 1e-30f))) : 0.0f;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ float train_fa2_exp2f(float x) {
#if defined(TENSA_FA4_FAST_EXP2) || (__CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200)
    // FlashAttention-4 Blackwell datacenter SM100 (B200/GB200 UMMA) software-emulated exp2 on FMA
    // ALU pipes (`clade:DES-561` §2): endpoint-matched degree-3 minimax polynomial on [0, 1) with
    // exact p(0)=1.0, p(1)=2.0, <1.1e-4 max relative error across [-126, 127].
    // SM120 (RTX PRO 6000 / 50-series) uses standard warp-level `mma.m16n8k16` where the 1-cycle
    // hardware SFU `ex2.approx.ftz.f32` outperforms the 3-branch FMA polynomial (`clade:RES-312`).
    if (isnan(x)) {
        return x;
    }
    if (x <= -126.0f) {
        return 0.0f;
    }
    if (isinf(x)) {
        return x;
    }
    const float xc = fminf(x, 127.0f);
    const float nf = floorf(xc);
    const int n = static_cast<int>(nf);
    const float f = xc - nf;
    const float poly = fmaf(fmaf(fmaf(0.07826797f, f, 0.22630768f), f, 0.69542432f), f, 1.0f);
    const float scale = __int_as_float((n + 127) << 23);
    return scale * poly;
#else
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#endif
}

static __device__ __forceinline__ void train_red_add_f32(float* addr, float val) {
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(addr), "f"(val) : "memory");
}

static __device__ __forceinline__ void train_red_add_f32x2(float* addr, float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(addr), "f"(v0), "f"(v1) : "memory");
#else
    train_red_add_f32(addr, v0);
    train_red_add_f32(addr + 1, v1);
#endif
}

template <uint ROWS, uint MAX_D, uint D_PAD, uint THREADS>
static __device__ __forceinline__ void train_fa2_load_tile_async(
    ushort* smem,
    const bf16_t* gmem_base,
    uint row_start,
    uint row_limit,
    uint hd,
    ulong inner_dim,
    uint tid,
    bool vec8_ok
) {
    if (vec8_ok) {
        const uint d8_max = MAX_D >> 3;
        const uint hd8 = hd >> 3;
        for (uint idx = tid; idx < ROWS * d8_max; idx += THREADS) {
            const uint lr = idx / d8_max;
            const uint ld8 = idx - lr * d8_max;
            const uint gr = row_start + lr;
            ushort* dst = smem + lr * D_PAD + (ld8 << 3);
            if (gr < row_limit && ld8 < hd8) {
                tensa_cp_async_16(dst, gmem_base + static_cast<ulong>(gr) * inner_dim + (ld8 << 3));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        for (uint idx = tid; idx < ROWS * MAX_D; idx += THREADS) {
            const uint lr = idx / MAX_D;
            const uint ld = idx - lr * MAX_D;
            const uint gr = row_start + lr;
            smem[lr * D_PAD + ld] = (gr < row_limit && ld < hd)
                ? __ldg(gmem_base + static_cast<ulong>(gr) * inner_dim + ld)
                : 0u;
        }
    }
}

static __device__ __forceinline__ uint train_swz128(uint r, uint c) {
    return (r << 7) | (((c >> 3) ^ (r & 7u)) << 3) | (c & 7u);
}

template <uint MAX_D>
static __device__ __forceinline__ uint train_swz_d(uint r, uint c) {
    if constexpr (MAX_D == 128u) {
        return (r << 7) | (((c >> 3) ^ (r & 7u)) << 3) | (c & 7u);
    } else {
        return (r << 6) | (((c >> 3) ^ (r & 7u)) << 3) | (c & 7u);
    }
}

template <uint ROWS, uint MAX_D, uint THREADS>
static __device__ __forceinline__ void train_fa2_load_swz_async(
    ushort* smem,
    const bf16_t* gmem_base,
    uint row_start,
    uint row_limit,
    uint hd,
    ulong inner_dim,
    uint tid,
    bool vec8_ok
) {
    constexpr uint D8 = MAX_D >> 3;
    if (vec8_ok) {
        const uint hd8 = hd >> 3;
        for (uint idx = tid; idx < ROWS * D8; idx += THREADS) {
            const uint r = idx / D8;
            const uint c8 = idx - r * D8;
            ushort* dst = smem + train_swz_d<MAX_D>(r, c8 << 3);
            const uint gr = row_start + r;
            if (gr < row_limit && c8 < hd8) {
                tensa_cp_async_16(dst, gmem_base + static_cast<ulong>(gr) * inner_dim + (c8 << 3));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        for (uint idx = tid; idx < ROWS * D8; idx += THREADS) {
            const uint r = idx / D8;
            const uint c8 = idx - r * D8;
            const uint c0 = c8 << 3;
            const uint gr = row_start + r;
            ushort* dst = smem + train_swz_d<MAX_D>(r, c0);
            if (gr < row_limit) {
                const bf16_t* row = gmem_base + static_cast<ulong>(gr) * inner_dim;
#pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    dst[j] = (c0 + j < hd) ? __ldg(row + c0 + j) : 0u;
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

// Binary search segment bounds `[seq_start, seq_end)` for packed `cu_seqlens` token `tok`.
static __device__ __forceinline__ uint2 train_find_varlen_bounds(
    const uint* cu_seqlens,
    uint tok,
    uint hi_bound
) {
    uint lo = 0u;
    uint hi = hi_bound;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        if (__ldg(cu_seqlens + mid) <= tok) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return make_uint2(__ldg(cu_seqlens + lo), __ldg(cu_seqlens + lo + 1u));
}

// SM80+ BF16 Tensor Core Causal GQA-Packed FlashAttention-2 Forward + LSE
// (`BQ=64, BK=64, 4 warps = 128 threads`, `TENSA_KERNEL_BOUNDS(128, 2)` -> 2 CTAs/SM = 8 warps/SM,
// 0 register spill, `Swizzle<3,3,3>` double-buffered `sV[2]` = 48 KiB static SMEM cutting
// `__syncthreads()` from 3 -> 2 per K-tile, 4-head GQA packing, reverse K-loop with branchless
// unmasked main body + FA4 conditional rescaling, `clade:DES-563` Round 5).
// Supports both contiguous (`VARLEN=false`) and single-launch packed `cu_seqlens` (`VARLEN=true`).
template <uint MAX_D, uint BK, bool VARLEN = false>
static __device__ __forceinline__ void train_sdpa_fwd_causal_fa2_impl(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    float* __restrict__ lse_out,
    SdpaFwdParams p,
    uint3 tgid,
    const uint* __restrict__ cu_seqlens = nullptr,
    uint hi_bound = 0u
) {
    constexpr uint BQ = 64u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint N_TILES = BK / 8u;
    constexpr uint K_STEPS = BK / 16u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;

    const uint gqa = p.n_heads / p.kv_heads;
    const uint heads_per_cta = ((gqa & 3u) == 0u) ? 4u : (((gqa & 1u) == 0u) ? 2u : 1u);
    const uint warps_per_head = 4u / heads_per_cta;
    const uint q_toks_per_cta = BQ / heads_per_cta;
    const uint num_h_groups = p.n_heads / heads_per_cta;
    const uint num_q_blocks = (p.q_len + q_toks_per_cta - 1u) / q_toks_per_cta;
    if (tgid.x >= num_h_groups || tgid.y >= num_q_blocks) return;

    const uint q_start = (num_q_blocks - 1u - tgid.y) * q_toks_per_cta;
    if (q_start >= p.q_len) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_b_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint ldm_b_col = ((lane >> 3) & 1u) * 8u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm4_c8 = (lane >> 4) * 8u;

    const uint local_h = warp_id / warps_per_head;
    const uint q_warp = warp_id - local_h * warps_per_head;
    const uint h = tgid.x * heads_per_cta + local_h;
    const uint kv_h = h / gqa;
    const uint hd = p.head_dim;
    const ulong q_inner = static_cast<ulong>(p.n_heads) * hd;
    const ulong kv_inner = static_cast<ulong>(p.kv_heads) * hd;
    const ulong q_head_off = static_cast<ulong>(h) * hd;
    const ulong kv_head_off = static_cast<ulong>(kv_h) * hd;
    const float scale_log2e = p.scale * LOG2E;

    const uint wq_base = q_start + q_warp * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;

    uint q_frag[K_D_STEPS][4];
    auto load_q2 = [&](uint gr, uint d) -> uint {
        if (gr >= p.q_len) return 0u;
        const bf16_t* row = q + static_cast<ulong>(gr) * q_inner + q_head_off;
        if (d + 1u < hd && ((reinterpret_cast<size_t>(row + d) & 3u) == 0u)) {
            return __ldg(reinterpret_cast<const uint*>(row + d));
        }
        const ushort lo = (d < hd) ? __ldg(row + d) : 0u;
        const ushort hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0u;
        return tensa_pack_bf16x2(lo, hi);
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        q_frag[dk][0] = load_q2(gr0, d0);
        q_frag[dk][1] = load_q2(gr1, d0);
        q_frag[dk][2] = load_q2(gr0, d1);
        q_frag[dk][3] = load_q2(gr1, d1);
    }

    // 48.00 KiB static SMEM for d128 (`sK[16K] + sV[2][16K]`), 24 KiB for d64:
    // double-buffering `sV` eliminates the 3rd `__syncthreads()` per K-tile completely!
    __shared__ __align__(16) ushort sK[BK * MAX_D];
    __shared__ __align__(16) ushort sV[2][BK * MAX_D];

    const bool vec8_kv = ((hd & 7u) == 0u)
        && ((kv_inner & 7ull) == 0ull)
        && ((reinterpret_cast<size_t>(k + kv_head_off) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(v + kv_head_off) & 15u) == 0u);

    float o_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const uint q_hi = min(p.q_len, q_start + q_toks_per_cta) - 1u;
    uint k_lo_blk = 0u;
    uint k_end = 0u;
    uint k_start0 = 0u;
    uint k_start1 = 0u;
    uint k_lim0 = 0u;
    uint k_lim1 = 0u;
    if constexpr (VARLEN) {
        k_lo_blk = train_find_varlen_bounds(cu_seqlens, q_start, hi_bound).x;
        k_end = q_hi + 1u;
        const uint2 b0 = (gr0 < p.q_len) ? train_find_varlen_bounds(cu_seqlens, gr0, hi_bound) : make_uint2(0u, 0u);
        const uint2 b1 = (gr1 < p.q_len) ? train_find_varlen_bounds(cu_seqlens, gr1, hi_bound) : make_uint2(0u, 0u);
        k_start0 = b0.x;
        k_start1 = b1.x;
        k_lim0 = (gr0 < p.q_len && gr0 >= b0.x) ? (gr0 + 1u) : b0.x;
        k_lim1 = (gr1 < p.q_len && gr1 >= b1.x) ? (gr1 + 1u) : b1.x;
    } else {
        k_end = min(p.kv_len, p.q_pos_offset + q_hi + 1u);
        k_lim0 = min(p.kv_len, p.q_pos_offset + gr0 + 1u);
        k_lim1 = min(p.kv_len, p.q_pos_offset + gr1 + 1u);
    }
    const uint n_k_blocks = (k_end > k_lo_blk) ? ((k_end - k_lo_blk + BK - 1u) / BK) : 0u;

    // Reverse K-block schedule: first (diagonal) block initializes `m0`/`m1` to local-recency peak
    // so FA4 conditional rescaling skips nearly all `o_acc *= alpha` on the remaining unmasked loop.
    if (n_k_blocks > 0u) {
        train_fa2_load_swz_async<BK, MAX_D, 128u>(
            sK, k + kv_head_off, k_lo_blk + (n_k_blocks - 1u) * BK, k_end, hd, kv_inner, tid, vec8_kv);
        tensa_cp_async_commit();
    }

    for (uint step = 0u; step < n_k_blocks; ++step) {
        const uint kb = n_k_blocks - 1u - step;
        const uint k0 = k_lo_blk + kb * BK;
        const uint cur_v = step & 1u;
        train_fa2_load_swz_async<BK, MAX_D, 128u>(
            sV[cur_v], v + kv_head_off, k0, k_end, hd, kv_inner, tid, vec8_kv);
        tensa_cp_async_commit();
        tensa_cp_async_wait<1>();
        __syncthreads();

        float s_acc[N_TILES][4];
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            s_acc[ni][0] = 0.0f;
            s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f;
            s_acc[ni][3] = 0.0f;
        }
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u + ldm_b_col;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ni += 2u) {
                uint bf4[4];
                tensa_ldmatrix_x4(bf4, sK + train_swz_d<MAX_D>(ni * 8u + ldm_b_row, k_col));
                const uint b0[2] = {bf4[0], bf4[1]};
                const uint b1[2] = {bf4[2], bf4[3]};
                tensa_mma_m16n8k16_bf16(s_acc[ni], q_frag[dk], b0, s_acc[ni]);
                tensa_mma_m16n8k16_bf16(s_acc[ni + 1u], q_frag[dk], b1, s_acc[ni + 1u]);
            }
        }

        const bool full_causal = VARLEN
            ? ((k0 >= k_start0) && (k0 >= k_start1) && (k0 + BK <= k_lim0) && (k0 + BK <= k_lim1))
            : ((k0 + BK <= k_lim0) && (k0 + BK <= k_lim1));
        float m0_blk = -INFINITY;
        float m1_blk = -INFINITY;
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            if (full_causal) {
                s_acc[ni][0] *= scale_log2e;
                s_acc[ni][1] *= scale_log2e;
                s_acc[ni][2] *= scale_log2e;
                s_acc[ni][3] *= scale_log2e;
            } else {
                const uint c0 = k0 + ni * 8u + tid4 * 2u;
                const uint c1 = c0 + 1u;
                if constexpr (VARLEN) {
                    s_acc[ni][0] = (c0 >= k_start0 && c0 < k_lim0) ? (s_acc[ni][0] * scale_log2e) : -INFINITY;
                    s_acc[ni][1] = (c1 >= k_start0 && c1 < k_lim0) ? (s_acc[ni][1] * scale_log2e) : -INFINITY;
                    s_acc[ni][2] = (c0 >= k_start1 && c0 < k_lim1) ? (s_acc[ni][2] * scale_log2e) : -INFINITY;
                    s_acc[ni][3] = (c1 >= k_start1 && c1 < k_lim1) ? (s_acc[ni][3] * scale_log2e) : -INFINITY;
                } else {
                    s_acc[ni][0] = (c0 < k_lim0) ? (s_acc[ni][0] * scale_log2e) : -INFINITY;
                    s_acc[ni][1] = (c1 < k_lim0) ? (s_acc[ni][1] * scale_log2e) : -INFINITY;
                    s_acc[ni][2] = (c0 < k_lim1) ? (s_acc[ni][2] * scale_log2e) : -INFINITY;
                    s_acc[ni][3] = (c1 < k_lim1) ? (s_acc[ni][3] * scale_log2e) : -INFINITY;
                }
            }
            m0_blk = fmaxf(m0_blk, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            m1_blk = fmaxf(m1_blk, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 1));
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 2));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 1));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 2));

        constexpr float FA4_RESCALE_TAU = 4.0f;
        const bool rescale0 =
            (m0_blk > -INFINITY) && (m0 == -INFINITY || m0_blk > m0 + FA4_RESCALE_TAU);
        const bool rescale1 =
            (m1_blk > -INFINITY) && (m1 == -INFINITY || m1_blk > m1 + FA4_RESCALE_TAU);
        const float m0_new = rescale0 ? fmaxf(m0, m0_blk) : m0;
        const float m1_new = rescale1 ? fmaxf(m1, m1_blk) : m1;
        const float alpha0 =
            (rescale0 && m0 > -INFINITY && m0_new > -INFINITY) ? train_fa2_exp2f(m0 - m0_new) : 1.0f;
        const float alpha1 =
            (rescale1 && m1 > -INFINITY && m1_new > -INFINITY) ? train_fa2_exp2f(m1 - m1_new) : 1.0f;
        if (step > 0u && ((rescale0 && alpha0 < 1.0f) || (rescale1 && alpha1 < 1.0f))) {
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1;
                o_acc[nt][3] *= alpha1;
            }
        }
        if (rescale0 && m0 > -INFINITY) {
            l0 *= alpha0;
        }
        if (rescale1 && m1 > -INFINITY) {
            l1 *= alpha1;
        }

        const float m0_safe = (m0_new > -INFINITY) ? m0_new : 0.0f;
        const float m1_safe = (m1_new > -INFINITY) ? m1_new : 0.0f;
        uint p_frag[K_STEPS][4];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint n0 = kt * 2u;
            const uint n1 = n0 + 1u;
            const float p00 = train_fa2_exp2f(s_acc[n0][0] - m0_safe);
            const float p01 = train_fa2_exp2f(s_acc[n0][1] - m0_safe);
            const float p10 = train_fa2_exp2f(s_acc[n0][2] - m1_safe);
            const float p11 = train_fa2_exp2f(s_acc[n0][3] - m1_safe);
            const float q00 = train_fa2_exp2f(s_acc[n1][0] - m0_safe);
            const float q01 = train_fa2_exp2f(s_acc[n1][1] - m0_safe);
            const float q10 = train_fa2_exp2f(s_acc[n1][2] - m1_safe);
            const float q11 = train_fa2_exp2f(s_acc[n1][3] - m1_safe);
            sum0 += (p00 + p01) + (q00 + q01);
            sum1 += (p10 + p11) + (q10 + q11);
            p_frag[kt][0] = tensa_f32x2_to_bf16x2(p00, p01);
            p_frag[kt][1] = tensa_f32x2_to_bf16x2(p10, p11);
            p_frag[kt][2] = tensa_f32x2_to_bf16x2(q00, q01);
            p_frag[kt][3] = tensa_f32x2_to_bf16x2(q10, q11);
        }
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 1);
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 2);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 1);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 2);
        m0 = m0_new;
        m1 = m1_new;
        l0 += sum0;
        l1 += sum1;

        tensa_cp_async_wait<0>();
        __syncthreads();

        // Overlap next K-tile HBM->SMEM DMA with P@V Tensor Core MMA (sK is completely consumed).
        if (kb > 0u) {
            train_fa2_load_swz_async<BK, MAX_D, 128u>(
                sK, k + kv_head_off, k_lo_blk + (kb - 1u) * BK, k_end, hd, kv_inner, tid, vec8_kv);
            tensa_cp_async_commit();
        }

#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint v_row = kt * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; nt += 2u) {
                uint bf4[4];
                tensa_ldmatrix_x4_trans(bf4, sV[cur_v] + train_swz_d<MAX_D>(v_row, nt * 8u + ldm4_c8));
                const uint b0[2] = {bf4[0], bf4[1]};
                const uint b1[2] = {bf4[2], bf4[3]};
                tensa_mma_m16n8k16_bf16(o_acc[nt], p_frag[kt], b0, o_acc[nt]);
                tensa_mma_m16n8k16_bf16(o_acc[nt + 1u], p_frag[kt], b1, o_acc[nt + 1u]);
            }
        }
        // No 3rd `__syncthreads()` needed! Next iteration writes `sV[cur_v ^ 1]`, and the
        // `__syncthreads()` at the top of the next iteration guarantees `sV[cur_v]` is retired
        // before it is reused two iterations later.
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (tid4 == 0u) {
        if (gr0 < p.q_len) {
            lse_out[static_cast<ulong>(gr0) * p.n_heads + h] =
                (l0 > 0.0f) ? (m0 * LN2 + logf(fmaxf(l0, 1e-30f))) : 0.0f;
        }
        if (gr1 < p.q_len) {
            lse_out[static_cast<ulong>(gr1) * p.n_heads + h] =
                (l1 > 0.0f) ? (m1 * LN2 + logf(fmaxf(l1, 1e-30f))) : 0.0f;
        }
    }
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < p.q_len) {
            bf16_t* dst = out + static_cast<ulong>(gr0) * q_inner + q_head_off;
            if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                *reinterpret_cast<uint*>(dst + gd0) =
                    tensa_f32x2_to_bf16x2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
            } else {
                if (gd0 < hd) dst[gd0] = f32_to_bf16(o_acc[nt][0] * inv0);
                if (gd1 < hd) dst[gd1] = f32_to_bf16(o_acc[nt][1] * inv0);
            }
        }
        if (gr1 < p.q_len) {
            bf16_t* dst = out + static_cast<ulong>(gr1) * q_inner + q_head_off;
            if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                *reinterpret_cast<uint*>(dst + gd0) =
                    tensa_f32x2_to_bf16x2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
            } else {
                if (gd0 < hd) dst[gd0] = f32_to_bf16(o_acc[nt][2] * inv1);
                if (gd1 < hd) dst[gd1] = f32_to_bf16(o_acc[nt][3] * inv1);
            }
        }
    }
}
// SM80+ BF16 Tensor Core FlashAttention-2 SDPA Backward dQ (`BQ=64, BK=32`, 4 warps = 128 threads,
// register-resident Q/dO, `cp.async` pipelined K/V, `ldmatrix` + `m16n8k16` + `ex2.approx`, ZERO spill).
// Supports all 4 mask modes (FullBidir / Causal / SlidingCausal / PrefixBidir), GQA, and optional
// precomputed `lse` (`p._pad0 != 0` skips LSE recomputation; `p._pad0 == 0` computes exact LSE via
// fast Tensor Core online pass so backward-only callers remain 100% compatible).
template <uint MAX_D, bool VARLEN = false>
static __device__ __forceinline__ void train_sdpa_bwd_dq_fa2_impl(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ o,
    const bf16_t* __restrict__ do_in,
    bf16_t* __restrict__ dq,
    float* __restrict__ lse_buf,
    float* __restrict__ delta_out,
    const SdpaBwdParams p,
    uint3 tgid,
    const uint* __restrict__ cu_seqlens = nullptr,
    uint hi_bound = 0u
) {
    constexpr uint BQ = 64u;
    constexpr uint BK = 32u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint N_TILES = BK / 8u;
    constexpr uint K_STEPS = BK / 16u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;

    const uint num_q_blocks = (p.q_len + BQ - 1u) / BQ;
    const uint h = tgid.x;
    if (tgid.y >= num_q_blocks || h >= p.n_heads) return;
    // Launch longest causal/sliding blocks first to eliminate tail-wave imbalance on 188 SMs.
    const uint q_blk = (p.mask_mode == 1u || p.mask_mode == 2u) ? (num_q_blocks - 1u - tgid.y) : tgid.y;
    const uint q_start = q_blk * BQ;
    if (q_start >= p.q_len) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;

    const uint hd = p.head_dim;
    const uint kvh = h / (p.n_heads / p.kv_heads);
    const ulong q_inner = static_cast<ulong>(p.n_heads) * hd;
    const ulong kv_inner = static_cast<ulong>(p.kv_heads) * hd;
    const ulong q_head_off = static_cast<ulong>(h) * hd;
    const ulong kv_head_off = static_cast<ulong>(kvh) * hd;
    const float scale_log2e = p.scale * LOG2E;

    const uint wq_base = q_start + warp_id * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;

    uint q_frag[K_D_STEPS][4];
    uint do_frag[K_D_STEPS][4];
    float del0 = 0.0f;
    float del1 = 0.0f;
    auto load_q_pair = [&](const bf16_t* base, uint gr, uint d) -> uint {
        if (gr >= p.q_len) return 0u;
        const bf16_t* row = base + static_cast<ulong>(gr) * q_inner + q_head_off;
        if (d + 1u < hd && ((reinterpret_cast<size_t>(row + d) & 3u) == 0u)) {
            return __ldg(reinterpret_cast<const uint*>(row + d));
        }
        const ushort lo = (d < hd) ? __ldg(row + d) : 0u;
        const ushort hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0u;
        return tensa_pack_bf16x2(lo, hi);
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        q_frag[dk][0] = load_q_pair(q, gr0, d0);
        q_frag[dk][1] = load_q_pair(q, gr1, d0);
        q_frag[dk][2] = load_q_pair(q, gr0, d1);
        q_frag[dk][3] = load_q_pair(q, gr1, d1);

        const uint do00 = load_q_pair(do_in, gr0, d0);
        const uint do10 = load_q_pair(do_in, gr1, d0);
        const uint do01 = load_q_pair(do_in, gr0, d1);
        const uint do11 = load_q_pair(do_in, gr1, d1);
        do_frag[dk][0] = do00;
        do_frag[dk][1] = do10;
        do_frag[dk][2] = do01;
        do_frag[dk][3] = do11;

        const uint o00 = load_q_pair(o, gr0, d0);
        const uint o10 = load_q_pair(o, gr1, d0);
        const uint o01 = load_q_pair(o, gr0, d1);
        const uint o11 = load_q_pair(o, gr1, d1);
        del0 = fmaf(bf16_to_f32(static_cast<ushort>(o00 & 0xffffu)), bf16_to_f32(static_cast<ushort>(do00 & 0xffffu)), del0);
        del0 = fmaf(bf16_to_f32(static_cast<ushort>(o00 >> 16)), bf16_to_f32(static_cast<ushort>(do00 >> 16)), del0);
        del0 = fmaf(bf16_to_f32(static_cast<ushort>(o01 & 0xffffu)), bf16_to_f32(static_cast<ushort>(do01 & 0xffffu)), del0);
        del0 = fmaf(bf16_to_f32(static_cast<ushort>(o01 >> 16)), bf16_to_f32(static_cast<ushort>(do01 >> 16)), del0);
        del1 = fmaf(bf16_to_f32(static_cast<ushort>(o10 & 0xffffu)), bf16_to_f32(static_cast<ushort>(do10 & 0xffffu)), del1);
        del1 = fmaf(bf16_to_f32(static_cast<ushort>(o10 >> 16)), bf16_to_f32(static_cast<ushort>(do10 >> 16)), del1);
        del1 = fmaf(bf16_to_f32(static_cast<ushort>(o11 & 0xffffu)), bf16_to_f32(static_cast<ushort>(do11 & 0xffffu)), del1);
        del1 = fmaf(bf16_to_f32(static_cast<ushort>(o11 >> 16)), bf16_to_f32(static_cast<ushort>(do11 >> 16)), del1);
    }
    del0 += __shfl_xor_sync(TENSA_FULL_MASK, del0, 1);
    del0 += __shfl_xor_sync(TENSA_FULL_MASK, del0, 2);
    del1 += __shfl_xor_sync(TENSA_FULL_MASK, del1, 1);
    del1 += __shfl_xor_sync(TENSA_FULL_MASK, del1, 2);
    if (tid4 == 0u) {
        if (gr0 < p.q_len) delta_out[static_cast<ulong>(gr0) * p.n_heads + h] = del0;
        if (gr1 < p.q_len) delta_out[static_cast<ulong>(gr1) * p.n_heads + h] = del1;
    }

    uint k_lo_blk = p.kv_len;
    uint k_hi_blk = 0u;
    const uint q_end_blk = min(p.q_len, q_start + BQ);
    uint k_begin = 0u;
    uint2 kr0 = make_uint2(0u, 0u);
    uint2 kr1 = make_uint2(0u, 0u);
    if constexpr (VARLEN) {
        k_lo_blk = train_find_varlen_bounds(cu_seqlens, q_start, hi_bound).x;
        k_hi_blk = q_end_blk;
        k_begin = (k_lo_blk < k_hi_blk) ? k_lo_blk : k_hi_blk;
        if (gr0 < p.q_len) {
            const uint2 b0 = train_find_varlen_bounds(cu_seqlens, gr0, hi_bound);
            kr0 = (gr0 >= b0.x) ? make_uint2(b0.x, gr0 + 1u) : make_uint2(0u, 0u);
        }
        if (gr1 < p.q_len) {
            const uint2 b1 = train_find_varlen_bounds(cu_seqlens, gr1, hi_bound);
            kr1 = (gr1 >= b1.x) ? make_uint2(b1.x, gr1 + 1u) : make_uint2(0u, 0u);
        }
    } else {
        for (uint qi = q_start; qi < q_end_blk; ++qi) {
            uint2 kr = tensa_sdpa_k_range(qi, p);
            k_lo_blk = min(k_lo_blk, kr.x);
            k_hi_blk = max(k_hi_blk, kr.y);
        }
        k_begin = (k_lo_blk < k_hi_blk) ? ((k_lo_blk / BK) * BK) : 0u;
        kr0 = (gr0 < p.q_len) ? tensa_sdpa_k_range(gr0, p) : make_uint2(0u, 0u);
        kr1 = (gr1 < p.q_len) ? tensa_sdpa_k_range(gr1, p) : make_uint2(0u, 0u);
    }

    __shared__ __align__(16) ushort sK[2][BK * D_PAD];
    __shared__ __align__(16) ushort sV[2][BK * D_PAD];
    const bool vec8_kv = ((hd & 7u) == 0u)
        && ((kv_inner & 7ull) == 0ull)
        && ((reinterpret_cast<size_t>(k + kv_head_off) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(v + kv_head_off) & 15u) == 0u);

    float lse0_log2;
    float lse1_log2;
    if (p._pad0 != 0u) {
        lse0_log2 = (gr0 < p.q_len) ? (__ldg(lse_buf + static_cast<ulong>(gr0) * p.n_heads + h) * LOG2E) : INFINITY;
        lse1_log2 = (gr1 < p.q_len) ? (__ldg(lse_buf + static_cast<ulong>(gr1) * p.n_heads + h) * LOG2E) : INFINITY;
    } else {
        // Compute exact LSE via fast register-resident Tensor Core pass when caller did not supply LSE.
        float m0 = -INFINITY;
        float m1 = -INFINITY;
        float l0 = 0.0f;
        float l1 = 0.0f;
        for (uint k0 = k_begin; k0 < k_hi_blk; k0 += BK) {
            train_fa2_load_tile_async<BK, MAX_D, D_PAD, 128u>(
                sK[0], k + kv_head_off, k0, k_hi_blk, hd, kv_inner, tid, vec8_kv);
            tensa_cp_async_commit();
            tensa_cp_async_wait<0>();
            __syncthreads();

            float s_acc[N_TILES][4];
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
            }
#pragma unroll
            for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
                const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
                for (uint ni = 0u; ni < N_TILES; ++ni) {
                    uint kb[2];
                    tensa_ldmatrix_x2(kb, sK[0] + (ni * 8u + ldm_r8) * D_PAD + k_col);
                    tensa_mma_m16n8k16_bf16(s_acc[ni], q_frag[dk], kb, s_acc[ni]);
                }
            }
            const bool full_valid = (k0 >= kr0.x && k0 + BK <= kr0.y) && (k0 >= kr1.x && k0 + BK <= kr1.y);
            float m0_blk = -INFINITY;
            float m1_blk = -INFINITY;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                if (full_valid) {
                    s_acc[ni][0] *= scale_log2e;
                    s_acc[ni][1] *= scale_log2e;
                    s_acc[ni][2] *= scale_log2e;
                    s_acc[ni][3] *= scale_log2e;
                } else {
                    const uint c0 = k0 + ni * 8u + tid4 * 2u;
                    const uint c1 = c0 + 1u;
                    s_acc[ni][0] = (c0 >= kr0.x && c0 < kr0.y) ? (s_acc[ni][0] * scale_log2e) : -INFINITY;
                    s_acc[ni][1] = (c1 >= kr0.x && c1 < kr0.y) ? (s_acc[ni][1] * scale_log2e) : -INFINITY;
                    s_acc[ni][2] = (c0 >= kr1.x && c0 < kr1.y) ? (s_acc[ni][2] * scale_log2e) : -INFINITY;
                    s_acc[ni][3] = (c1 >= kr1.x && c1 < kr1.y) ? (s_acc[ni][3] * scale_log2e) : -INFINITY;
                }
                m0_blk = fmaxf(m0_blk, fmaxf(s_acc[ni][0], s_acc[ni][1]));
                m1_blk = fmaxf(m1_blk, fmaxf(s_acc[ni][2], s_acc[ni][3]));
            }
            m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 1));
            m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 2));
            m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 1));
            m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 2));
            const float m0_new = fmaxf(m0, m0_blk);
            const float m1_new = fmaxf(m1, m1_blk);
            l0 *= (m0 > -INFINITY && m0_new > m0)
                      ? train_fa2_exp2f(m0 - m0_new)
                      : ((m0 > -INFINITY) ? 1.0f : 0.0f);
            l1 *= (m1 > -INFINITY && m1_new > m1)
                      ? train_fa2_exp2f(m1 - m1_new)
                      : ((m1 > -INFINITY) ? 1.0f : 0.0f);
            float sum0 = 0.0f;
            float sum1 = 0.0f;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                sum0 += (m0_new > -INFINITY && s_acc[ni][0] > -INFINITY) ? train_fa2_exp2f(s_acc[ni][0] - m0_new) : 0.0f;
                sum0 += (m0_new > -INFINITY && s_acc[ni][1] > -INFINITY) ? train_fa2_exp2f(s_acc[ni][1] - m0_new) : 0.0f;
                sum1 += (m1_new > -INFINITY && s_acc[ni][2] > -INFINITY) ? train_fa2_exp2f(s_acc[ni][2] - m1_new) : 0.0f;
                sum1 += (m1_new > -INFINITY && s_acc[ni][3] > -INFINITY) ? train_fa2_exp2f(s_acc[ni][3] - m1_new) : 0.0f;
            }
            sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 1);
            sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 2);
            sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 1);
            sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 2);
            m0 = m0_new;
            m1 = m1_new;
            l0 += sum0;
            l1 += sum1;
            __syncthreads();
        }
        const float lse0_nat = (l0 > 0.0f) ? (m0 * LN2 + logf(fmaxf(l0, 1e-30f))) : -INFINITY;
        const float lse1_nat = (l1 > 0.0f) ? (m1 * LN2 + logf(fmaxf(l1, 1e-30f))) : -INFINITY;
        if (tid4 == 0u) {
            if (gr0 < p.q_len) lse_buf[static_cast<ulong>(gr0) * p.n_heads + h] = lse0_nat;
            if (gr1 < p.q_len) lse_buf[static_cast<ulong>(gr1) * p.n_heads + h] = lse1_nat;
        }
        lse0_log2 = (l0 > 0.0f) ? (lse0_nat * LOG2E) : INFINITY;
        lse1_log2 = (l1 > 0.0f) ? (lse1_nat * LOG2E) : INFINITY;
    }

    float dq_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        dq_acc[nt][0] = 0.0f; dq_acc[nt][1] = 0.0f; dq_acc[nt][2] = 0.0f; dq_acc[nt][3] = 0.0f;
    }

    // Double-buffered `cp.async` pipeline over `sK[2]` / `sV[2]`: overlaps next-tile K+V DMA
    // prefetch with `dO @ V^T`, `exp2f`, and `dS @ K`, cutting 1 `__syncthreads()` per tile.
    if (k_begin < k_hi_blk) {
        train_fa2_load_tile_async<BK, MAX_D, D_PAD, 128u>(
            sK[0], k + kv_head_off, k_begin, k_hi_blk, hd, kv_inner, tid, vec8_kv);
        tensa_cp_async_commit();
        train_fa2_load_tile_async<BK, MAX_D, D_PAD, 128u>(
            sV[0], v + kv_head_off, k_begin, k_hi_blk, hd, kv_inner, tid, vec8_kv);
        tensa_cp_async_commit();
    }

    uint stage = 0u;
    for (uint k0 = k_begin; k0 < k_hi_blk; k0 += BK, stage ^= 1u) {
        const uint cur = stage;
        const uint nxt = stage ^ 1u;
        tensa_cp_async_wait<1>();
        __syncthreads();

        float s_acc[N_TILES][4];
        float dp_acc[N_TILES][4];
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
            dp_acc[ni][0] = 0.0f; dp_acc[ni][1] = 0.0f; dp_acc[ni][2] = 0.0f; dp_acc[ni][3] = 0.0f;
        }
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                uint kb[2];
                tensa_ldmatrix_x2(kb, sK[cur] + (ni * 8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(s_acc[ni], q_frag[dk], kb, s_acc[ni]);
            }
        }
        tensa_cp_async_wait<0>();
        __syncthreads();

        // Prefetch next K & V tiles into alternate stage while computing dP, dS, and dQ.
        if (k0 + BK < k_hi_blk) {
            train_fa2_load_tile_async<BK, MAX_D, D_PAD, 128u>(
                sK[nxt], k + kv_head_off, k0 + BK, k_hi_blk, hd, kv_inner, tid, vec8_kv);
            tensa_cp_async_commit();
            train_fa2_load_tile_async<BK, MAX_D, D_PAD, 128u>(
                sV[nxt], v + kv_head_off, k0 + BK, k_hi_blk, hd, kv_inner, tid, vec8_kv);
            tensa_cp_async_commit();
        }
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                uint vb[2];
                tensa_ldmatrix_x2(vb, sV[cur] + (ni * 8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(dp_acc[ni], do_frag[dk], vb, dp_acc[ni]);
            }
        }

        const bool full_valid = (k0 >= kr0.x && k0 + BK <= kr0.y) && (k0 >= kr1.x && k0 + BK <= kr1.y);
        uint ds_frag[K_STEPS][4];
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint n0 = kt * 2u;
            const uint n1 = n0 + 1u;
            float p00, p01, p10, p11, q00, q01, q10, q11;
            if (full_valid) {
                p00 = train_fa2_exp2f(s_acc[n0][0] * scale_log2e - lse0_log2);
                p01 = train_fa2_exp2f(s_acc[n0][1] * scale_log2e - lse0_log2);
                p10 = train_fa2_exp2f(s_acc[n0][2] * scale_log2e - lse1_log2);
                p11 = train_fa2_exp2f(s_acc[n0][3] * scale_log2e - lse1_log2);
                q00 = train_fa2_exp2f(s_acc[n1][0] * scale_log2e - lse0_log2);
                q01 = train_fa2_exp2f(s_acc[n1][1] * scale_log2e - lse0_log2);
                q10 = train_fa2_exp2f(s_acc[n1][2] * scale_log2e - lse1_log2);
                q11 = train_fa2_exp2f(s_acc[n1][3] * scale_log2e - lse1_log2);
            } else {
                const uint c00 = k0 + n0 * 8u + tid4 * 2u;
                const uint c01 = c00 + 1u;
                const uint c10 = k0 + n1 * 8u + tid4 * 2u;
                const uint c11 = c10 + 1u;
                p00 = (c00 >= kr0.x && c00 < kr0.y) ? train_fa2_exp2f(s_acc[n0][0] * scale_log2e - lse0_log2) : 0.0f;
                p01 = (c01 >= kr0.x && c01 < kr0.y) ? train_fa2_exp2f(s_acc[n0][1] * scale_log2e - lse0_log2) : 0.0f;
                p10 = (c00 >= kr1.x && c00 < kr1.y) ? train_fa2_exp2f(s_acc[n0][2] * scale_log2e - lse1_log2) : 0.0f;
                p11 = (c01 >= kr1.x && c01 < kr1.y) ? train_fa2_exp2f(s_acc[n0][3] * scale_log2e - lse1_log2) : 0.0f;
                q00 = (c10 >= kr0.x && c10 < kr0.y) ? train_fa2_exp2f(s_acc[n1][0] * scale_log2e - lse0_log2) : 0.0f;
                q01 = (c11 >= kr0.x && c11 < kr0.y) ? train_fa2_exp2f(s_acc[n1][1] * scale_log2e - lse0_log2) : 0.0f;
                q10 = (c10 >= kr1.x && c10 < kr1.y) ? train_fa2_exp2f(s_acc[n1][2] * scale_log2e - lse1_log2) : 0.0f;
                q11 = (c11 >= kr1.x && c11 < kr1.y) ? train_fa2_exp2f(s_acc[n1][3] * scale_log2e - lse1_log2) : 0.0f;
            }
            ds_frag[kt][0] = tensa_f32x2_to_bf16x2(p00 * (dp_acc[n0][0] - del0), p01 * (dp_acc[n0][1] - del0));
            ds_frag[kt][1] = tensa_f32x2_to_bf16x2(p10 * (dp_acc[n0][2] - del1), p11 * (dp_acc[n0][3] - del1));
            ds_frag[kt][2] = tensa_f32x2_to_bf16x2(q00 * (dp_acc[n1][0] - del0), q01 * (dp_acc[n1][1] - del0));
            ds_frag[kt][3] = tensa_f32x2_to_bf16x2(q10 * (dp_acc[n1][2] - del1), q11 * (dp_acc[n1][3] - del1));
        }

#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint k_row = kt * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                uint bf[2];
                tensa_ldmatrix_x2_trans(bf, sK[cur] + k_row * D_PAD + nt * 8u);
                tensa_mma_m16n8k16_bf16(dq_acc[nt], ds_frag[kt], bf, dq_acc[nt]);
            }
        }
    }

#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < p.q_len) {
            bf16_t* dst = dq + static_cast<ulong>(gr0) * q_inner + q_head_off;
            if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                *reinterpret_cast<uint*>(dst + gd0) =
                    tensa_f32x2_to_bf16x2(dq_acc[nt][0] * p.scale, dq_acc[nt][1] * p.scale);
            } else {
                if (gd0 < hd) dst[gd0] = f32_to_bf16(dq_acc[nt][0] * p.scale);
                if (gd1 < hd) dst[gd1] = f32_to_bf16(dq_acc[nt][1] * p.scale);
            }
        }
        if (gr1 < p.q_len) {
            bf16_t* dst = dq + static_cast<ulong>(gr1) * q_inner + q_head_off;
            if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                *reinterpret_cast<uint*>(dst + gd0) =
                    tensa_f32x2_to_bf16x2(dq_acc[nt][2] * p.scale, dq_acc[nt][3] * p.scale);
            } else {
                if (gd0 < hd) dst[gd0] = f32_to_bf16(dq_acc[nt][2] * p.scale);
                if (gd1 < hd) dst[gd1] = f32_to_bf16(dq_acc[nt][3] * p.scale);
            }
        }
    }
}

// SM80+ Unified 4-warp FlashAttention-2 SDPA Backward dK/dV (`BK=64, BQ=32`, 128 threads,
// `sK[64]` resident in SMEM read via `ldmatrix.x4`, `V` resident in registers, ZERO `sPT`/`sDP`
// SMEM exchange, ZERO split-role stall, 2x KV reuse per `Q`/`dO` load, 35 KiB SMEM = 2 CTAs/SM!).
// - `SPLIT_H == false`: Grid `(1, ceil(kv_len / 64), kv_heads)`, zero atomics (loops over `gqa`).
// - `SPLIT_H == true`:  Grid `(1, ceil(kv_len / 64), n_heads)`, 1 query head per CTA (cuts GQA
//   causal critical path by `gqa`x on 188-SM Blackwell, 1 coalesced `atomicAdd` at epilogue).
template <uint MAX_D, bool SPLIT_H, bool VARLEN = false>
static __device__ __forceinline__ void train_sdpa_bwd_dkv_fa2_impl(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p,
    uint3 tgid,
    const uint* __restrict__ cu_seqlens = nullptr,
    uint hi_bound = 0u
) {
    constexpr uint BK = 64u;
    constexpr uint BQ = 32u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint N_TILES = BQ / 8u;
    constexpr uint K_STEPS = BQ / 16u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint k_start = tgid.y * BK;
    const uint gqa = p.n_heads / p.kv_heads;
    const uint kvh = SPLIT_H ? (tgid.x / gqa) : tgid.x;
    if (k_start >= p.kv_len || (SPLIT_H ? (tgid.x >= p.n_heads) : (kvh >= p.kv_heads))) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;  // 0..3 -> 16 KV rows each (64 KV rows per CTA)
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm4_c8 = (lane >> 4) * 8u;

    const uint hd = p.head_dim;
    const ulong q_inner = static_cast<ulong>(p.n_heads) * hd;
    const ulong kv_inner = static_cast<ulong>(p.kv_heads) * hd;
    const ulong kv_head_off = static_cast<ulong>(kvh) * hd;
    const float scale_log2e = p.scale * LOG2E;

    const uint wk_base = k_start + warp_id * 16u;
    const uint gk0 = wk_base + gid;
    const uint gk1 = gk0 + 8u;
    uint2 qr0 = make_uint2(0u, 0u);
    uint2 qr1 = make_uint2(0u, 0u);
    uint q_lo_blk = p.q_len;
    uint q_hi_blk = 0u;
    uint q_begin = 0u;
    const uint k_end_blk = min(p.kv_len, k_start + BK);
    if constexpr (VARLEN) {
        if (gk0 < p.kv_len) {
            const uint2 b0 = train_find_varlen_bounds(cu_seqlens, gk0, hi_bound);
            qr0 = (gk0 < b0.y) ? make_uint2(gk0, b0.y) : make_uint2(0u, 0u);
        }
        if (gk1 < p.kv_len) {
            const uint2 b1 = train_find_varlen_bounds(cu_seqlens, gk1, hi_bound);
            qr1 = (gk1 < b1.y) ? make_uint2(gk1, b1.y) : make_uint2(0u, 0u);
        }
        if (k_end_blk > k_start) {
            q_lo_blk = k_start;
            q_hi_blk = train_find_varlen_bounds(cu_seqlens, k_end_blk - 1u, hi_bound).y;
            q_begin = (q_lo_blk < q_hi_blk) ? q_lo_blk : q_hi_blk;
        }
    } else {
        qr0 = (gk0 < p.kv_len) ? tensa_sdpa_q_range(gk0, p) : make_uint2(0u, 0u);
        qr1 = (gk1 < p.kv_len) ? tensa_sdpa_q_range(gk1, p) : make_uint2(0u, 0u);
        for (uint kj = k_start; kj < k_end_blk; ++kj) {
            uint2 qr = tensa_sdpa_q_range(kj, p);
            q_lo_blk = min(q_lo_blk, qr.x);
            q_hi_blk = max(q_hi_blk, qr.y);
        }
        q_begin = (q_lo_blk < q_hi_blk) ? ((q_lo_blk / BQ) * BQ) : 0u;
    }

    // 35,072 bytes total SMEM for d128 (<= 48 KiB, 2 CTAs/SM): sK stays constant in SMEM!
    __shared__ __align__(16) ushort sK[BK * D_PAD];
    __shared__ __align__(16) ushort sQ[BQ * D_PAD];
    __shared__ __align__(16) ushort sDO[BQ * D_PAD];
    __shared__ __align__(16) float sLSE[BQ];
    __shared__ __align__(16) float sDEL[BQ];

    const bool vec8_kv = ((hd & 7u) == 0u)
        && ((kv_inner & 7ull) == 0ull)
        && ((reinterpret_cast<size_t>(k + kv_head_off) & 15u) == 0u);
    train_fa2_load_tile_async<BK, MAX_D, D_PAD, 128u>(
        sK, k + kv_head_off, k_start, p.kv_len, hd, kv_inner, tid, vec8_kv);
    tensa_cp_async_commit();

    // Load V tile directly into registers while sK streams into SMEM.
    const bf16_t* v_src = v + kv_head_off;
    uint v_frag[K_D_STEPS][4];
    auto load_v2 = [&](uint gk, uint d) -> uint {
        if (gk >= p.kv_len) return 0u;
        const bf16_t* row = v_src + static_cast<ulong>(gk) * kv_inner;
        if (d + 1u < hd && ((reinterpret_cast<size_t>(row + d) & 3u) == 0u)) {
            return __ldg(reinterpret_cast<const uint*>(row + d));
        }
        const ushort lo = (d < hd) ? __ldg(row + d) : 0u;
        const ushort hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0u;
        return tensa_pack_bf16x2(lo, hi);
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        v_frag[dk][0] = load_v2(gk0, d0);
        v_frag[dk][1] = load_v2(gk1, d0);
        v_frag[dk][2] = load_v2(gk0, d1);
        v_frag[dk][3] = load_v2(gk1, d1);
    }
    tensa_cp_async_wait<0>();
    __syncthreads();

    float dk_acc[D_TILES][4];
    float dv_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        dk_acc[nt][0] = 0.0f; dk_acc[nt][1] = 0.0f; dk_acc[nt][2] = 0.0f; dk_acc[nt][3] = 0.0f;
        dv_acc[nt][0] = 0.0f; dv_acc[nt][1] = 0.0f; dv_acc[nt][2] = 0.0f; dv_acc[nt][3] = 0.0f;
    }

    const uint h_start = SPLIT_H ? tgid.x : (kvh * gqa);
    const uint h_end = SPLIT_H ? (tgid.x + 1u) : (h_start + gqa);
    for (uint h = h_start; h < h_end; ++h) {
        const ulong q_head_off = static_cast<ulong>(h) * hd;
        const bool vec8_q = ((hd & 7u) == 0u)
            && ((q_inner & 7ull) == 0ull)
            && ((reinterpret_cast<size_t>(q + q_head_off) & 15u) == 0u)
            && ((reinterpret_cast<size_t>(do_in + q_head_off) & 15u) == 0u);

        for (uint q0 = q_begin; q0 < q_hi_blk; q0 += BQ) {
            train_fa2_load_tile_async<BQ, MAX_D, D_PAD, 128u>(
                sDO, do_in + q_head_off, q0, q_hi_blk, hd, q_inner, tid, vec8_q);
            tensa_cp_async_commit();
            train_fa2_load_tile_async<BQ, MAX_D, D_PAD, 128u>(
                sQ, q + q_head_off, q0, q_hi_blk, hd, q_inner, tid, vec8_q);
            tensa_cp_async_commit();
            if (tid < BQ) {
                const uint gq = q0 + tid;
                if (gq < q_hi_blk) {
                    const ulong stat_idx = static_cast<ulong>(gq) * p.n_heads + h;
                    sLSE[tid] = __ldg(lse_in + stat_idx) * LOG2E;
                    sDEL[tid] = __ldg(delta_in + stat_idx);
                } else {
                    sLSE[tid] = INFINITY;
                    sDEL[tid] = 0.0f;
                }
            }
            // Wait for sDO first so dP = V @ dO^T overlaps with sQ DMA!
            tensa_cp_async_wait<1>();
            __syncthreads();

            float dp_acc[N_TILES][4];
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                dp_acc[ni][0] = 0.0f; dp_acc[ni][1] = 0.0f; dp_acc[ni][2] = 0.0f; dp_acc[ni][3] = 0.0f;
            }
#pragma unroll
            for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
                const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
                for (uint ni = 0u; ni < N_TILES; ++ni) {
                    uint bf[2];
                    tensa_ldmatrix_x2(bf, sDO + (ni * 8u + ldm_r8) * D_PAD + k_col);
                    tensa_mma_m16n8k16_bf16(dp_acc[ni], v_frag[dk], bf, dp_acc[ni]);
                }
            }

            tensa_cp_async_wait<0>();
            __syncthreads();

            float s_acc[N_TILES][4];
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
            }
            const ushort* sK_warp = sK + (warp_id * 16u + ldm_r16) * D_PAD + ldm4_c8;
#pragma unroll
            for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
                uint ka[4];
                tensa_ldmatrix_x4(ka, sK_warp + dk * 16u);
                const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
                for (uint ni = 0u; ni < N_TILES; ++ni) {
                    uint bf[2];
                    tensa_ldmatrix_x2(bf, sQ + (ni * 8u + ldm_r8) * D_PAD + k_col);
                    tensa_mma_m16n8k16_bf16(s_acc[ni], ka, bf, s_acc[ni]);
                }
            }

            // Compute P_T and dS_T completely in registers (zero SMEM exchange!).
            const bool full_valid = (q0 >= qr0.x && q0 + BQ <= qr0.y) && (q0 >= qr1.x && q0 + BQ <= qr1.y);
            uint p_frag[K_STEPS][4];
            uint ds_frag[K_STEPS][4];
#pragma unroll
            for (uint kt = 0u; kt < K_STEPS; ++kt) {
                const uint n0 = kt * 2u;
                const uint n1 = n0 + 1u;
                const uint lq00 = n0 * 8u + tid4 * 2u;
                const uint lq01 = lq00 + 1u;
                const uint lq10 = n1 * 8u + tid4 * 2u;
                const uint lq11 = lq10 + 1u;
                const float l00 = sLSE[lq00];
                const float l01 = sLSE[lq01];
                const float l10 = sLSE[lq10];
                const float l11 = sLSE[lq11];
                const float d00 = sDEL[lq00];
                const float d01 = sDEL[lq01];
                const float d10 = sDEL[lq10];
                const float d11 = sDEL[lq11];
                float p00, p01, p10, p11, q00, q01, q10, q11;
                if (full_valid) {
                    p00 = train_fa2_exp2f(s_acc[n0][0] * scale_log2e - l00);
                    p01 = train_fa2_exp2f(s_acc[n0][1] * scale_log2e - l01);
                    p10 = train_fa2_exp2f(s_acc[n0][2] * scale_log2e - l00);
                    p11 = train_fa2_exp2f(s_acc[n0][3] * scale_log2e - l01);
                    q00 = train_fa2_exp2f(s_acc[n1][0] * scale_log2e - l10);
                    q01 = train_fa2_exp2f(s_acc[n1][1] * scale_log2e - l11);
                    q10 = train_fa2_exp2f(s_acc[n1][2] * scale_log2e - l10);
                    q11 = train_fa2_exp2f(s_acc[n1][3] * scale_log2e - l11);
                } else {
                    const uint gq00 = q0 + lq00;
                    const uint gq01 = q0 + lq01;
                    const uint gq10 = q0 + lq10;
                    const uint gq11 = q0 + lq11;
                    p00 = (gq00 >= qr0.x && gq00 < qr0.y) ? train_fa2_exp2f(s_acc[n0][0] * scale_log2e - l00) : 0.0f;
                    p01 = (gq01 >= qr0.x && gq01 < qr0.y) ? train_fa2_exp2f(s_acc[n0][1] * scale_log2e - l01) : 0.0f;
                    p10 = (gq00 >= qr1.x && gq00 < qr1.y) ? train_fa2_exp2f(s_acc[n0][2] * scale_log2e - l00) : 0.0f;
                    p11 = (gq01 >= qr1.x && gq01 < qr1.y) ? train_fa2_exp2f(s_acc[n0][3] * scale_log2e - l01) : 0.0f;
                    q00 = (gq10 >= qr0.x && gq10 < qr0.y) ? train_fa2_exp2f(s_acc[n1][0] * scale_log2e - l10) : 0.0f;
                    q01 = (gq11 >= qr0.x && gq11 < qr0.y) ? train_fa2_exp2f(s_acc[n1][1] * scale_log2e - l11) : 0.0f;
                    q10 = (gq10 >= qr1.x && gq10 < qr1.y) ? train_fa2_exp2f(s_acc[n1][2] * scale_log2e - l10) : 0.0f;
                    q11 = (gq11 >= qr1.x && gq11 < qr1.y) ? train_fa2_exp2f(s_acc[n1][3] * scale_log2e - l11) : 0.0f;
                }
                p_frag[kt][0] = tensa_f32x2_to_bf16x2(p00, p01);
                p_frag[kt][1] = tensa_f32x2_to_bf16x2(p10, p11);
                p_frag[kt][2] = tensa_f32x2_to_bf16x2(q00, q01);
                p_frag[kt][3] = tensa_f32x2_to_bf16x2(q10, q11);

                ds_frag[kt][0] = tensa_f32x2_to_bf16x2(p00 * (dp_acc[n0][0] - d00), p01 * (dp_acc[n0][1] - d01));
                ds_frag[kt][1] = tensa_f32x2_to_bf16x2(p10 * (dp_acc[n0][2] - d00), p11 * (dp_acc[n0][3] - d01));
                ds_frag[kt][2] = tensa_f32x2_to_bf16x2(q00 * (dp_acc[n1][0] - d10), q01 * (dp_acc[n1][1] - d11));
                ds_frag[kt][3] = tensa_f32x2_to_bf16x2(q10 * (dp_acc[n1][2] - d10), q11 * (dp_acc[n1][3] - d11));
            }

#pragma unroll
            for (uint kt = 0u; kt < K_STEPS; ++kt) {
                const uint row_idx = kt * 16u + ldm_r16;
#pragma unroll
                for (uint nt = 0u; nt < D_TILES; ++nt) {
                    uint bf[2];
                    tensa_ldmatrix_x2_trans(bf, sDO + row_idx * D_PAD + nt * 8u);
                    tensa_mma_m16n8k16_bf16(dv_acc[nt], p_frag[kt], bf, dv_acc[nt]);
                }
            }
#pragma unroll
            for (uint kt = 0u; kt < K_STEPS; ++kt) {
                const uint row_idx = kt * 16u + ldm_r16;
#pragma unroll
                for (uint nt = 0u; nt < D_TILES; ++nt) {
                    uint bf[2];
                    tensa_ldmatrix_x2_trans(bf, sQ + row_idx * D_PAD + nt * 8u);
                    tensa_mma_m16n8k16_bf16(dk_acc[nt], ds_frag[kt], bf, dk_acc[nt]);
                }
            }
            if (q0 + BQ < q_hi_blk || h + 1u < h_end) {
                __syncthreads();
            }
        }
    }

    float* dk_base = dk_f32 + kv_head_off;
    float* dv_base = dv_f32 + kv_head_off;
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gk0 < p.kv_len) {
            float* dkr = dk_base + static_cast<ulong>(gk0) * kv_inner;
            float* dvr = dv_base + static_cast<ulong>(gk0) * kv_inner;
            if constexpr (SPLIT_H) {
                if (gd0 < hd) { train_red_add_f32(dkr + gd0, dk_acc[nt][0] * p.scale); train_red_add_f32(dvr + gd0, dv_acc[nt][0]); }
                if (gd1 < hd) { train_red_add_f32(dkr + gd1, dk_acc[nt][1] * p.scale); train_red_add_f32(dvr + gd1, dv_acc[nt][1]); }
            } else {
                if (gd0 < hd) {
                    float k0 = dk_acc[nt][0] * p.scale;
                    float v0 = dv_acc[nt][0];
                    dkr[gd0] = (p.accumulate_kv != 0u) ? (dkr[gd0] + k0) : k0;
                    dvr[gd0] = (p.accumulate_kv != 0u) ? (dvr[gd0] + v0) : v0;
                }
                if (gd1 < hd) {
                    float k1 = dk_acc[nt][1] * p.scale;
                    float v1 = dv_acc[nt][1];
                    dkr[gd1] = (p.accumulate_kv != 0u) ? (dkr[gd1] + k1) : k1;
                    dvr[gd1] = (p.accumulate_kv != 0u) ? (dvr[gd1] + v1) : v1;
                }
            }
        }
        if (gk1 < p.kv_len) {
            float* dkr = dk_base + static_cast<ulong>(gk1) * kv_inner;
            float* dvr = dv_base + static_cast<ulong>(gk1) * kv_inner;
            if constexpr (SPLIT_H) {
                if (gd0 < hd) { train_red_add_f32(dkr + gd0, dk_acc[nt][2] * p.scale); train_red_add_f32(dvr + gd0, dv_acc[nt][2]); }
                if (gd1 < hd) { train_red_add_f32(dkr + gd1, dk_acc[nt][3] * p.scale); train_red_add_f32(dvr + gd1, dv_acc[nt][3]); }
            } else {
                if (gd0 < hd) {
                    float k2 = dk_acc[nt][2] * p.scale;
                    float v2 = dv_acc[nt][2];
                    dkr[gd0] = (p.accumulate_kv != 0u) ? (dkr[gd0] + k2) : k2;
                    dvr[gd0] = (p.accumulate_kv != 0u) ? (dvr[gd0] + v2) : v2;
                }
                if (gd1 < hd) {
                    float k3 = dk_acc[nt][3] * p.scale;
                    float v3 = dv_acc[nt][3];
                    dkr[gd1] = (p.accumulate_kv != 0u) ? (dkr[gd1] + k3) : k3;
                    dvr[gd1] = (p.accumulate_kv != 0u) ? (dvr[gd1] + v3) : v3;
                }
            }
        }
    }
}
// SM80+ 4-Warp (128 threads, 2 CTAs/SM = 8 warps/SM) Single-Pass 5-GEMM FlashAttention-2
// SDPA Backward (`BK=64, BQ=32`, `39,680 B < 48 KiB` static SMEM, `ldmatrix.x4` / `ldmatrix.x4.trans`
// across all 5 GEMMs, streaming per-kt `P`/`dS` consumption -> ZERO `sP` SMEM roundtrip, ONLY 2
// `__syncthreads()` per `q0` tile, and zero register spill, `clade:DES-563` Round 3).
template <uint MAX_D, bool SPLIT_H>
static __device__ __forceinline__ void train_sdpa_bwd_fused_fa2_impl(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    float* __restrict__ dq_f32,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p,
    uint3 tgid
) {
    constexpr uint BK = 64u;
    constexpr uint BQ = 32u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint BK_PAD = BK + 8u;       // 72 ushorts = 144 B (16B aligned, bank-conflict free)
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint DQ_D_TILES = D_TILES / 2u; // 2x2 warp partition for dQ[32, MAX_D]
    constexpr uint N_TILES = BQ / 8u;      // 4
    constexpr uint K_STEPS = BQ / 16u;     // 2
    constexpr uint DQ_K_STEPS = BK / 16u;  // 4
    constexpr float LOG2E = 1.4426950408889634f;

    const uint k_start = tgid.y * BK;
    const uint gqa = p.n_heads / p.kv_heads;
    const uint kvh = SPLIT_H ? (tgid.x / gqa) : tgid.x;
    if (k_start >= p.kv_len || (SPLIT_H ? (tgid.x >= p.n_heads) : (kvh >= p.kv_heads))) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_b_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint ldm_b_col = ((lane >> 3) & 1u) * 8u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm4_c8 = (lane >> 4) * 8u;

    const uint hd = p.head_dim;
    const ulong q_inner = static_cast<ulong>(p.n_heads) * hd;
    const ulong kv_inner = static_cast<ulong>(p.kv_heads) * hd;
    const ulong kv_head_off = static_cast<ulong>(kvh) * hd;
    const float scale_log2e = p.scale * LOG2E;

    const uint wk_base = k_start + warp_id * 16u;
    const uint gk0 = wk_base + gid;
    const uint gk1 = gk0 + 8u;
    const uint k0_loc = warp_id * 16u + gid;
    const uint k1_loc = k0_loc + 8u;
    const uint2 qr0 = (gk0 < p.kv_len) ? tensa_sdpa_q_range(gk0, p) : make_uint2(0u, 0u);
    const uint2 qr1 = (gk1 < p.kv_len) ? tensa_sdpa_q_range(gk1, p) : make_uint2(0u, 0u);

    uint q_lo_blk = p.q_len;
    uint q_hi_blk = 0u;
    const uint k_end_blk = min(p.kv_len, k_start + BK);
    for (uint kj = k_start; kj < k_end_blk; ++kj) {
        uint2 qr = tensa_sdpa_q_range(kj, p);
        q_lo_blk = min(q_lo_blk, qr.x);
        q_hi_blk = max(q_hi_blk, qr.y);
    }
    const uint q_begin = (q_lo_blk < q_hi_blk) ? ((q_lo_blk / BQ) * BQ) : q_hi_blk;
    const uint num_q_steps = (q_lo_blk < q_hi_blk) ? ((q_hi_blk - q_begin + BQ - 1u) / BQ) : 0u;
    const uint step_off = (num_q_steps > 1u) ? ((tgid.y * 7u) % num_q_steps) : 0u;

    // 39,680 B total static SMEM for d128 (<= 48 KiB -> 2 CTAs/SM on SM80/SM89/SM90/SM120!).
    __shared__ __align__(16) ushort sK[BK * D_PAD];
    __shared__ __align__(16) ushort sQ[BQ * D_PAD];
    __shared__ __align__(16) ushort sDO[BQ * D_PAD];
    __shared__ __align__(16) ushort sDS[BQ * BK_PAD];
    __shared__ __align__(16) float sLSE[BQ];
    __shared__ __align__(16) float sDEL[BQ];

    const bool vec8_kv = ((hd & 7u) == 0u)
        && ((kv_inner & 7ull) == 0ull)
        && ((reinterpret_cast<size_t>(k + kv_head_off) & 15u) == 0u);
    train_fa2_load_tile_async<BK, MAX_D, D_PAD, 128u>(
        sK, k + kv_head_off, k_start, p.kv_len, hd, kv_inner, tid, vec8_kv);
    tensa_cp_async_commit();

    // Load V tile into registers while sK streams into SMEM.
    const bf16_t* v_src = v + kv_head_off;
    uint v_frag[K_D_STEPS][4];
    auto load_v2 = [&](uint gk, uint d) -> uint {
        if (gk >= p.kv_len) return 0u;
        const bf16_t* row = v_src + static_cast<ulong>(gk) * kv_inner;
        if (d + 1u < hd && ((reinterpret_cast<size_t>(row + d) & 3u) == 0u)) {
            return __ldg(reinterpret_cast<const uint*>(row + d));
        }
        const ushort lo = (d < hd) ? __ldg(row + d) : 0u;
        const ushort hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0u;
        return tensa_pack_bf16x2(lo, hi);
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        v_frag[dk][0] = load_v2(gk0, d0);
        v_frag[dk][1] = load_v2(gk1, d0);
        v_frag[dk][2] = load_v2(gk0, d1);
        v_frag[dk][3] = load_v2(gk1, d1);
    }
    tensa_cp_async_wait<0>();
    __syncthreads();

    float dk_acc[D_TILES][4];
    float dv_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        dk_acc[nt][0] = 0.0f; dk_acc[nt][1] = 0.0f; dk_acc[nt][2] = 0.0f; dk_acc[nt][3] = 0.0f;
        dv_acc[nt][0] = 0.0f; dv_acc[nt][1] = 0.0f; dv_acc[nt][2] = 0.0f; dv_acc[nt][3] = 0.0f;
    }

    const uint dq_q_base = (warp_id >> 1) * 16u;
    const uint dq_d_base = (warp_id & 1u) * (MAX_D >> 1);
    const ushort* sK_warp = sK + (warp_id * 16u + ldm_r16) * D_PAD + ldm4_c8;

    const uint h_start = SPLIT_H ? tgid.x : (kvh * gqa);
    const uint h_end = SPLIT_H ? (tgid.x + 1u) : (h_start + gqa);
    for (uint h = h_start; h < h_end; ++h) {
        if (num_q_steps == 0u) continue;
        const ulong q_head_off = static_cast<ulong>(h) * hd;
        const bool vec8_q = ((hd & 7u) == 0u)
            && ((q_inner & 7ull) == 0ull)
            && ((reinterpret_cast<size_t>(q + q_head_off) & 15u) == 0u)
            && ((reinterpret_cast<size_t>(do_in + q_head_off) & 15u) == 0u);

        auto prefetch_q_tile = [&](uint q0_t) {
            train_fa2_load_tile_async<BQ, MAX_D, D_PAD, 128u>(
                sDO, do_in + q_head_off, q0_t, q_hi_blk, hd, q_inner, tid, vec8_q);
            train_fa2_load_tile_async<BQ, MAX_D, D_PAD, 128u>(
                sQ, q + q_head_off, q0_t, q_hi_blk, hd, q_inner, tid, vec8_q);
            tensa_cp_async_commit();
            if (tid < BQ) {
                const uint gq = q0_t + tid;
                if (gq < q_hi_blk) {
                    const ulong stat_idx = static_cast<ulong>(gq) * p.n_heads + h;
                    sLSE[tid] = __ldg(lse_in + stat_idx) * LOG2E;
                    sDEL[tid] = __ldg(delta_in + stat_idx);
                } else {
                    sLSE[tid] = INFINITY;
                    sDEL[tid] = 0.0f;
                }
            }
        };

        const uint q0_first = q_begin + step_off * BQ;
        prefetch_q_tile(q0_first);

        for (uint step = 0u; step < num_q_steps; ++step) {
            const uint q_step_idx = (step + step_off < num_q_steps) ? (step + step_off) : (step + step_off - num_q_steps);
            const uint q0 = q_begin + q_step_idx * BQ;

            tensa_cp_async_wait<0>();
            __syncthreads();

            // GEMMs 1 & 2 (`dP = V @ dO^T`, `S = K @ Q^T`) using `ldmatrix.x4` (halves LDSM!).
            float dp_acc[N_TILES][4];
            float s_acc[N_TILES][4];
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                dp_acc[ni][0] = 0.0f; dp_acc[ni][1] = 0.0f; dp_acc[ni][2] = 0.0f; dp_acc[ni][3] = 0.0f;
                s_acc[ni][0] = 0.0f;  s_acc[ni][1] = 0.0f;  s_acc[ni][2] = 0.0f;  s_acc[ni][3] = 0.0f;
            }
#pragma unroll
            for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
                const uint k_col = dk * 16u + ldm_b_col;
#pragma unroll
                for (uint ni = 0u; ni < N_TILES; ni += 2u) {
                    uint bf4[4];
                    tensa_ldmatrix_x4(bf4, sDO + (ni * 8u + ldm_b_row) * D_PAD + k_col);
                    const uint b0[2] = {bf4[0], bf4[1]};
                    const uint b1[2] = {bf4[2], bf4[3]};
                    tensa_mma_m16n8k16_bf16(dp_acc[ni], v_frag[dk], b0, dp_acc[ni]);
                    tensa_mma_m16n8k16_bf16(dp_acc[ni + 1u], v_frag[dk], b1, dp_acc[ni + 1u]);
                }
            }
#pragma unroll
            for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
                uint ka[4];
                tensa_ldmatrix_x4(ka, sK_warp + dk * 16u);
                const uint k_col = dk * 16u + ldm_b_col;
#pragma unroll
                for (uint ni = 0u; ni < N_TILES; ni += 2u) {
                    uint bf4[4];
                    tensa_ldmatrix_x4(bf4, sQ + (ni * 8u + ldm_b_row) * D_PAD + k_col);
                    const uint b0[2] = {bf4[0], bf4[1]};
                    const uint b1[2] = {bf4[2], bf4[3]};
                    tensa_mma_m16n8k16_bf16(s_acc[ni], ka, b0, s_acc[ni]);
                    tensa_mma_m16n8k16_bf16(s_acc[ni + 1u], ka, b1, s_acc[ni + 1u]);
                }
            }

            // Stream per-kt `P` and `dS` in registers -> publish `sDS` -> immediately consume in
            // GEMM 3 (`dV += P @ sDO`) & GEMM 4 (`dK += dS @ sQ`) using `ldmatrix.x4.trans`!
            const bool full_valid = (q0 >= qr0.x && q0 + BQ <= qr0.y) && (q0 >= qr1.x && q0 + BQ <= qr1.y);
            auto store_ds_pair = [&](uint ds_val, uint row0, uint row1, uint k_loc) {
                const uint peer = __shfl_xor_sync(0xFFFFFFFFu, ds_val, 4);
                const bool is_odd = (gid & 1u) != 0u;
                const uint k_even = k_loc & ~1u;
                const uint row = is_odd ? row1 : row0;
                const uint packed = is_odd
                    ? ((peer >> 16) | (ds_val & 0xFFFF0000u))
                    : ((ds_val & 0xFFFFu) | ((peer & 0xFFFFu) << 16));
                *reinterpret_cast<uint*>(&sDS[row * BK_PAD + k_even]) = packed;
            };
#pragma unroll
            for (uint kt = 0u; kt < K_STEPS; ++kt) {
                const uint n0 = kt * 2u;
                const uint n1 = n0 + 1u;
                const uint lq00 = n0 * 8u + tid4 * 2u;
                const uint lq01 = lq00 + 1u;
                const uint lq10 = n1 * 8u + tid4 * 2u;
                const uint lq11 = lq10 + 1u;
                const float l00 = sLSE[lq00];
                const float l01 = sLSE[lq01];
                const float l10 = sLSE[lq10];
                const float l11 = sLSE[lq11];
                const float d00 = sDEL[lq00];
                const float d01 = sDEL[lq01];
                const float d10 = sDEL[lq10];
                const float d11 = sDEL[lq11];
                float p00, p01, p10, p11, q00, q01, q10, q11;
                if (full_valid) {
                    p00 = train_fa2_exp2f(s_acc[n0][0] * scale_log2e - l00);
                    p01 = train_fa2_exp2f(s_acc[n0][1] * scale_log2e - l01);
                    p10 = train_fa2_exp2f(s_acc[n0][2] * scale_log2e - l00);
                    p11 = train_fa2_exp2f(s_acc[n0][3] * scale_log2e - l01);
                    q00 = train_fa2_exp2f(s_acc[n1][0] * scale_log2e - l10);
                    q01 = train_fa2_exp2f(s_acc[n1][1] * scale_log2e - l11);
                    q10 = train_fa2_exp2f(s_acc[n1][2] * scale_log2e - l10);
                    q11 = train_fa2_exp2f(s_acc[n1][3] * scale_log2e - l11);
                } else {
                    const uint gq00 = q0 + lq00;
                    const uint gq01 = q0 + lq01;
                    const uint gq10 = q0 + lq10;
                    const uint gq11 = q0 + lq11;
                    p00 = (gq00 >= qr0.x && gq00 < qr0.y) ? train_fa2_exp2f(s_acc[n0][0] * scale_log2e - l00) : 0.0f;
                    p01 = (gq01 >= qr0.x && gq01 < qr0.y) ? train_fa2_exp2f(s_acc[n0][1] * scale_log2e - l01) : 0.0f;
                    p10 = (gq00 >= qr1.x && gq00 < qr1.y) ? train_fa2_exp2f(s_acc[n0][2] * scale_log2e - l00) : 0.0f;
                    p11 = (gq01 >= qr1.x && gq01 < qr1.y) ? train_fa2_exp2f(s_acc[n0][3] * scale_log2e - l01) : 0.0f;
                    q00 = (gq10 >= qr0.x && gq10 < qr0.y) ? train_fa2_exp2f(s_acc[n1][0] * scale_log2e - l10) : 0.0f;
                    q01 = (gq11 >= qr0.x && gq11 < qr0.y) ? train_fa2_exp2f(s_acc[n1][1] * scale_log2e - l11) : 0.0f;
                    q10 = (gq10 >= qr1.x && gq10 < qr1.y) ? train_fa2_exp2f(s_acc[n1][2] * scale_log2e - l10) : 0.0f;
                    q11 = (gq11 >= qr1.x && gq11 < qr1.y) ? train_fa2_exp2f(s_acc[n1][3] * scale_log2e - l11) : 0.0f;
                }
                const uint pf[4] = {
                    tensa_f32x2_to_bf16x2(p00, p01),
                    tensa_f32x2_to_bf16x2(p10, p11),
                    tensa_f32x2_to_bf16x2(q00, q01),
                    tensa_f32x2_to_bf16x2(q10, q11),
                };
                const uint dsf[4] = {
                    tensa_f32x2_to_bf16x2((p00 * p.scale) * (dp_acc[n0][0] - d00), (p01 * p.scale) * (dp_acc[n0][1] - d01)),
                    tensa_f32x2_to_bf16x2((p10 * p.scale) * (dp_acc[n0][2] - d00), (p11 * p.scale) * (dp_acc[n0][3] - d01)),
                    tensa_f32x2_to_bf16x2((q00 * p.scale) * (dp_acc[n1][0] - d10), (q01 * p.scale) * (dp_acc[n1][1] - d11)),
                    tensa_f32x2_to_bf16x2((q10 * p.scale) * (dp_acc[n1][2] - d10), (q11 * p.scale) * (dp_acc[n1][3] - d11)),
                };
                store_ds_pair(dsf[0], lq00, lq01, k0_loc);
                store_ds_pair(dsf[1], lq00, lq01, k1_loc);
                store_ds_pair(dsf[2], lq10, lq11, k0_loc);
                store_ds_pair(dsf[3], lq10, lq11, k1_loc);

                const uint row_idx = kt * 16u + ldm_r16;
#pragma unroll
                for (uint nt = 0u; nt < D_TILES; nt += 2u) {
                    uint bf4[4];
                    tensa_ldmatrix_x4_trans(bf4, sDO + row_idx * D_PAD + nt * 8u + ldm4_c8);
                    const uint b0[2] = {bf4[0], bf4[1]};
                    const uint b1[2] = {bf4[2], bf4[3]};
                    tensa_mma_m16n8k16_bf16(dv_acc[nt], pf, b0, dv_acc[nt]);
                    tensa_mma_m16n8k16_bf16(dv_acc[nt + 1u], pf, b1, dv_acc[nt + 1u]);
                }
#pragma unroll
                for (uint nt = 0u; nt < D_TILES; nt += 2u) {
                    uint bf4[4];
                    tensa_ldmatrix_x4_trans(bf4, sQ + row_idx * D_PAD + nt * 8u + ldm4_c8);
                    const uint b0[2] = {bf4[0], bf4[1]};
                    const uint b1[2] = {bf4[2], bf4[3]};
                    tensa_mma_m16n8k16_bf16(dk_acc[nt], dsf, b0, dk_acc[nt]);
                    tensa_mma_m16n8k16_bf16(dk_acc[nt + 1u], dsf, b1, dk_acc[nt + 1u]);
                }
            }

            // Single sync publishes sDS AND retires sDO/sQ/sLSE/sDEL so next-tile prefetch overlaps
            // directly with GEMM 5 (`dQ = sDS @ sK`).
            __syncthreads();
            if (step + 1u < num_q_steps) {
                const uint nxt_idx = (step + 1u + step_off < num_q_steps)
                    ? (step + 1u + step_off)
                    : (step + 1u + step_off - num_q_steps);
                prefetch_q_tile(q_begin + nxt_idx * BQ);
            }

            // Fused 5th GEMM: dQ[32, MAX_D] = sDS[32, 64] @ sK[64, MAX_D] (2x2 warp partition).
            float dq_acc[DQ_D_TILES][4];
#pragma unroll
            for (uint nt = 0u; nt < DQ_D_TILES; ++nt) {
                dq_acc[nt][0] = 0.0f; dq_acc[nt][1] = 0.0f; dq_acc[nt][2] = 0.0f; dq_acc[nt][3] = 0.0f;
            }
#pragma unroll
            for (uint kt = 0u; kt < DQ_K_STEPS; ++kt) {
                const uint k_sub = kt * 16u;
                uint a_ds[4];
                tensa_ldmatrix_x4(a_ds, sDS + (dq_q_base + ldm_r16) * BK_PAD + k_sub + ldm4_c8);
#pragma unroll
                for (uint nt = 0u; nt < DQ_D_TILES; nt += 2u) {
                    uint bk4[4];
                    tensa_ldmatrix_x4_trans(bk4, sK + (k_sub + ldm_r16) * D_PAD + dq_d_base + nt * 8u + ldm4_c8);
                    const uint b0[2] = {bk4[0], bk4[1]};
                    const uint b1[2] = {bk4[2], bk4[3]};
                    tensa_mma_m16n8k16_bf16(dq_acc[nt], a_ds, b0, dq_acc[nt]);
                    tensa_mma_m16n8k16_bf16(dq_acc[nt + 1u], a_ds, b1, dq_acc[nt + 1u]);
                }
            }

            const uint dq_gq0 = q0 + dq_q_base + gid;
            const uint dq_gq1 = dq_gq0 + 8u;
            // Internal BHSD `[n_heads, q_len, head_dim]` scratch layout (`clade:DES-567`):
            // 512 B row stride (vs 16 KiB in BSHD) keeps all Q-tile L2 atomics contiguous!
            float* dq_base = dq_f32 + (static_cast<ulong>(h) * p.q_len) * hd;
            const bool vec2_dq = ((hd & 1u) == 0u) && ((reinterpret_cast<size_t>(dq_base) & 7u) == 0u);
#pragma unroll
            for (uint nt = 0u; nt < DQ_D_TILES; ++nt) {
                const uint gd0 = dq_d_base + nt * 8u + tid4 * 2u;
                const uint gd1 = gd0 + 1u;
                if (dq_gq0 < q_hi_blk) {
                    float* dqr = dq_base + static_cast<ulong>(dq_gq0) * hd;
                    if (vec2_dq && gd1 < hd) {
                        train_red_add_f32x2(dqr + gd0, dq_acc[nt][0], dq_acc[nt][1]);
                    } else {
                        if (gd0 < hd) train_red_add_f32(dqr + gd0, dq_acc[nt][0]);
                        if (gd1 < hd) train_red_add_f32(dqr + gd1, dq_acc[nt][1]);
                    }
                }
                if (dq_gq1 < q_hi_blk) {
                    float* dqr = dq_base + static_cast<ulong>(dq_gq1) * hd;
                    if (vec2_dq && gd1 < hd) {
                        train_red_add_f32x2(dqr + gd0, dq_acc[nt][2], dq_acc[nt][3]);
                    } else {
                        if (gd0 < hd) train_red_add_f32(dqr + gd0, dq_acc[nt][2]);
                        if (gd1 < hd) train_red_add_f32(dqr + gd1, dq_acc[nt][3]);
                    }
                }
            }
        }
        if (h + 1u < h_end) {
            __syncthreads();
        }
    }

    float* dk_base = dk_f32 + kv_head_off;
    float* dv_base = dv_f32 + kv_head_off;
    const bool vec2_kv = ((hd & 1u) == 0u)
        && ((reinterpret_cast<size_t>(dk_base) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(dv_base) & 7u) == 0u);
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gk0 < p.kv_len) {
            float* dkr = dk_base + static_cast<ulong>(gk0) * kv_inner;
            float* dvr = dv_base + static_cast<ulong>(gk0) * kv_inner;
            if constexpr (SPLIT_H) {
                if (vec2_kv && gd1 < hd) {
                    train_red_add_f32x2(dkr + gd0, dk_acc[nt][0], dk_acc[nt][1]);
                    train_red_add_f32x2(dvr + gd0, dv_acc[nt][0], dv_acc[nt][1]);
                } else {
                    if (gd0 < hd) { train_red_add_f32(dkr + gd0, dk_acc[nt][0]); train_red_add_f32(dvr + gd0, dv_acc[nt][0]); }
                    if (gd1 < hd) { train_red_add_f32(dkr + gd1, dk_acc[nt][1]); train_red_add_f32(dvr + gd1, dv_acc[nt][1]); }
                }
            } else {
                if (gd0 < hd) {
                    float k0 = dk_acc[nt][0];
                    float v0 = dv_acc[nt][0];
                    dkr[gd0] = (p.accumulate_kv != 0u) ? (dkr[gd0] + k0) : k0;
                    dvr[gd0] = (p.accumulate_kv != 0u) ? (dvr[gd0] + v0) : v0;
                }
                if (gd1 < hd) {
                    float k1 = dk_acc[nt][1];
                    float v1 = dv_acc[nt][1];
                    dkr[gd1] = (p.accumulate_kv != 0u) ? (dkr[gd1] + k1) : k1;
                    dvr[gd1] = (p.accumulate_kv != 0u) ? (dvr[gd1] + v1) : v1;
                }
            }
        }
        if (gk1 < p.kv_len) {
            float* dkr = dk_base + static_cast<ulong>(gk1) * kv_inner;
            float* dvr = dv_base + static_cast<ulong>(gk1) * kv_inner;
            if constexpr (SPLIT_H) {
                if (vec2_kv && gd1 < hd) {
                    train_red_add_f32x2(dkr + gd0, dk_acc[nt][2], dk_acc[nt][3]);
                    train_red_add_f32x2(dvr + gd0, dv_acc[nt][2], dv_acc[nt][3]);
                } else {
                    if (gd0 < hd) { train_red_add_f32(dkr + gd0, dk_acc[nt][2]); train_red_add_f32(dvr + gd0, dv_acc[nt][2]); }
                    if (gd1 < hd) { train_red_add_f32(dkr + gd1, dk_acc[nt][3]); train_red_add_f32(dvr + gd1, dv_acc[nt][3]); }
                }
            } else {
                if (gd0 < hd) {
                    float k2 = dk_acc[nt][2];
                    float v2 = dv_acc[nt][2];
                    dkr[gd0] = (p.accumulate_kv != 0u) ? (dkr[gd0] + k2) : k2;
                    dvr[gd0] = (p.accumulate_kv != 0u) ? (dvr[gd0] + v2) : v2;
                }
                if (gd1 < hd) {
                    float k3 = dk_acc[nt][3];
                    float v3 = dv_acc[nt][3];
                    dkr[gd1] = (p.accumulate_kv != 0u) ? (dkr[gd1] + k3) : k3;
                    dvr[gd1] = (p.accumulate_kv != 0u) ? (dvr[gd1] + v3) : v3;
                }
            }
        }
    }
}
#endif

// Fused pre-pass for single-pass 5-GEMM FA2 backward: computes `delta[q, h] = sum_d(O * dO)`,
// zeroes internal BHSD `dq_f32[h, q, d]` (`clade:DES-567`), and (when `p._pad1 != 0`) zeroes
// `dk_f32` and `dv_f32` in the same coalesced memory sweep.
TENSA_KERNEL_BOUNDS(128, 4) sdpa_bwd_delta_zero_dq_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ o,
    const bf16_t* __restrict__ do_in,
    float* __restrict__ delta_out,
    float* __restrict__ dq_f32,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint qi = tgid.y * 4u + warp_id;
    const uint h = tgid.z;
    if (qi >= p.q_len || h >= p.n_heads) return;

    const uint hd = p.head_dim;
    const ulong off = (static_cast<ulong>(qi) * p.n_heads + h) * hd;
    const ulong bhsd_off = (static_cast<ulong>(h) * p.q_len + qi) * hd;
    const bf16_t* orow = o + off;
    const bf16_t* dorow = do_in + off;
    float* dqrow = dq_f32 + bhsd_off;

    const bool zero_kv = (p._pad1 != 0u) && (qi < p.kv_len) && (h < p.kv_heads);
    const ulong kv_off = zero_kv ? ((static_cast<ulong>(qi) * p.kv_heads + h) * hd) : 0ull;
    float* dkrow = dk_f32 + kv_off;
    float* dvrow = dv_f32 + kv_off;

    float acc = 0.0f;
    if (((hd & 3u) == 0u)
        && ((reinterpret_cast<size_t>(orow) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(dorow) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(dqrow) & 15u) == 0u)
        && (!zero_kv
            || (((reinterpret_cast<size_t>(dkrow) & 15u) == 0u)
                && ((reinterpret_cast<size_t>(dvrow) & 15u) == 0u)))) {
        const uint hd4 = hd >> 2;
        const uint2* o4 = reinterpret_cast<const uint2*>(orow);
        const uint2* do4 = reinterpret_cast<const uint2*>(dorow);
        float4* dq4 = reinterpret_cast<float4*>(dqrow);
        float4* dk4 = reinterpret_cast<float4*>(dkrow);
        float4* dv4 = reinterpret_cast<float4*>(dvrow);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint i = lane; i < hd4; i += 32u) {
            const uint2 ov = __ldg(o4 + i);
            const uint2 dv = __ldg(do4 + i);
            dq4[i] = z4;
            if (zero_kv) {
                dk4[i] = z4;
                dv4[i] = z4;
            }
            acc = fmaf(bf16_to_f32(static_cast<ushort>(ov.x & 0xFFFFu)), bf16_to_f32(static_cast<ushort>(dv.x & 0xFFFFu)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(ov.x >> 16)), bf16_to_f32(static_cast<ushort>(dv.x >> 16)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(ov.y & 0xFFFFu)), bf16_to_f32(static_cast<ushort>(dv.y & 0xFFFFu)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(ov.y >> 16)), bf16_to_f32(static_cast<ushort>(dv.y >> 16)), acc);
        }
    } else {
        for (uint d = lane; d < hd; d += 32u) {
            dqrow[d] = 0.0f;
            if (zero_kv) {
                dkrow[d] = 0.0f;
                dvrow[d] = 0.0f;
            }
            acc = fmaf(bf16_to_f32(__ldg(orow + d)), bf16_to_f32(__ldg(dorow + d)), acc);
        }
    }
    const float total = simd_sum(acc);
    if (lane == 0u) {
        delta_out[static_cast<ulong>(qi) * p.n_heads + h] = total;
    }
}

// Fused BHSD `[n_heads, q_len, head_dim]` FP32 -> BSHD `[q_len, n_heads, head_dim]` BF16
// coalesced transpose-cast (`float4` read -> `uint2` store, 100% full-warp coalescing for d=128).
TENSA_KERNEL_BOUNDS(128, 4) dq_f32_bhsd_to_bf16_bshd_vec4(
    TENSA_GRID_PARAM,
    const float* __restrict__ src_bhsd,
    bf16_t* __restrict__ dst_bshd,
    const SdpaBwdParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint qi = tgid.y * 4u + warp_id;
    const uint h = tgid.z;
    if (qi >= p.q_len || h >= p.n_heads) return;

    const uint hd = p.head_dim;
    const float* src_row = src_bhsd + (static_cast<ulong>(h) * p.q_len + qi) * hd;
    bf16_t* dst_row = dst_bshd + (static_cast<ulong>(qi) * p.n_heads + h) * hd;
    if (((hd & 3u) == 0u)
        && ((reinterpret_cast<size_t>(src_row) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(dst_row) & 7u) == 0u)) {
        const uint hd4 = hd >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src_row);
        uint2* dst2 = reinterpret_cast<uint2*>(dst_row);
        for (uint i = lane; i < hd4; i += 32u) {
            const float4 v = __ldg(src4 + i);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            dst2[i] = make_uint2(
                tensa_f32x2_to_bf16x2(v.x, v.y),
                tensa_f32x2_to_bf16x2(v.z, v.w));
#else
            dst2[i] = make_uint2(
                tensa_pack_bf16x2(f32_to_bf16(v.x), f32_to_bf16(v.y)),
                tensa_pack_bf16x2(f32_to_bf16(v.z), f32_to_bf16(v.w)));
#endif
        }
    } else {
        for (uint d = lane; d < hd; d += 32u) {
            dst_row[d] = f32_to_bf16(__ldg(src_row + d));
        }
    }
}

// 256-bit (`2 x float4`) -> 128-bit (`uint4`) vectorized FP32 -> BF16 cast (8 elements/thread).
TENSA_KERNEL_BOUNDS(256, 4) f32_to_bf16_vec4(
    TENSA_GRID_PARAM,
    const float* __restrict__ src,
    bf16_t* __restrict__ dst,
    const uint count
) {
    const uint base = thread_position_in_grid().x << 3;
    if (base >= count) return;
    if (base + 8u <= count
        && ((reinterpret_cast<size_t>(src) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(dst) & 15u) == 0u)) {
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(src + base));
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(src + base + 4u));
        uint4 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        out.x = tensa_f32x2_to_bf16x2(v0.x, v0.y);
        out.y = tensa_f32x2_to_bf16x2(v0.z, v0.w);
        out.z = tensa_f32x2_to_bf16x2(v1.x, v1.y);
        out.w = tensa_f32x2_to_bf16x2(v1.z, v1.w);
#else
        out.x = tensa_pack_bf16x2(f32_to_bf16(v0.x), f32_to_bf16(v0.y));
        out.y = tensa_pack_bf16x2(f32_to_bf16(v0.z), f32_to_bf16(v0.w));
        out.z = tensa_pack_bf16x2(f32_to_bf16(v1.x), f32_to_bf16(v1.y));
        out.w = tensa_pack_bf16x2(f32_to_bf16(v1.z), f32_to_bf16(v1.w));
#endif
        *reinterpret_cast<uint4*>(dst + base) = out;
    } else {
        for (uint i = base; i < min(base + 8u, count); ++i) {
            dst[i] = f32_to_bf16(__ldg(src + i));
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_fused_fa2_d64_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    float* __restrict__ dq_f32,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_bwd_fused_fa2_impl<64u, false>(q, k, v, do_in, lse_in, delta_in, dq_f32, dk_f32, dv_f32, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)do_in; (void)lse_in; (void)delta_in; (void)dq_f32; (void)dk_f32; (void)dv_f32; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_fused_fa2_d128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    float* __restrict__ dq_f32,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_bwd_fused_fa2_impl<128u, false>(q, k, v, do_in, lse_in, delta_in, dq_f32, dk_f32, dv_f32, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)do_in; (void)lse_in; (void)delta_in; (void)dq_f32; (void)dk_f32; (void)dv_f32; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_fused_fa2_d64_splith_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    float* __restrict__ dq_f32,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_bwd_fused_fa2_impl<64u, true>(q, k, v, do_in, lse_in, delta_in, dq_f32, dk_f32, dv_f32, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)do_in; (void)lse_in; (void)delta_in; (void)dq_f32; (void)dk_f32; (void)dv_f32; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_fused_fa2_d128_splith_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    float* __restrict__ dq_f32,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_bwd_fused_fa2_impl<128u, true>(q, k, v, do_in, lse_in, delta_in, dq_f32, dk_f32, dv_f32, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)do_in; (void)lse_in; (void)delta_in; (void)dq_f32; (void)dk_f32; (void)dv_f32; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) sdpa_fwd_causal_fa2_d64_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    float* __restrict__ lse_out,
    const SdpaFwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_fwd_causal_fa2_impl<64u, 64u>(q, k, v, out, lse_out, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)out; (void)lse_out; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_fwd_causal_fa2_d128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    float* __restrict__ lse_out,
    const SdpaFwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_fwd_causal_fa2_impl<128u, 64u>(q, k, v, out, lse_out, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)out; (void)lse_out; (void)p;
#endif
}

// ============================================================================
// SM80+ Opt-In Dynamic-SMEM FlashAttention-2 Kernels (modeled on Dao-AILab
// flash-attention v2 SM80 headdim=128 traits: `Swizzle<3,3,3>` zero-padding
// SMEM, 80 KiB 4-warp BQ=128 GQA-packed Forward [2 CTAs/SM], and 144.5 KiB
// 8-warp BQ=64 BK=128 double-buffered `sQ` + SMEM `sV` Backward, `clade:DES-563`).
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <uint ROWS, uint THREADS>
static __device__ __forceinline__ void train_fa2_load_swz128_async(
    ushort* smem,
    const bf16_t* gmem_base,
    uint row_start,
    uint row_limit,
    uint hd,
    ulong inner_dim,
    uint tid,
    bool vec8_ok
) {
    train_fa2_load_swz_async<ROWS, 128u, THREADS>(
        smem, gmem_base, row_start, row_limit, hd, inner_dim, tid, vec8_ok);
}

// SM80+ 80 KiB Dynamic-SMEM Causal GQA-Packed FlashAttention-2 Forward + LSE
// (`BQ=128, BK=64, 4 warps = 128 threads`, `Is_Q_in_regs = false`, `80 KiB` SMEM = 2 CTAs/SM on
// A100/H100, double-buffered `sV[2]`, `Swizzle<3,3,3>`, 4-head GQA packing, reverse K-loop with
// unmasked main body + FA4 conditional rescaling + SW-pipelined `ldmatrix` + `uint4` epilogue).
static __device__ __forceinline__ void train_sdpa_fwd_causal_fa2_d128_64k_impl(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    float* __restrict__ lse_out,
    SdpaFwdParams p,
    uint3 tgid
) {
    constexpr uint BQ = 128u;
    constexpr uint BK = 64u;
    constexpr uint K_D_STEPS = 8u;   // 128 / 16
    constexpr uint D_TILES = 16u;    // 128 / 8
    constexpr uint N_TILES = 8u;     // 64 / 8
    constexpr uint K_STEPS = 4u;     // 64 / 16
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;

    const uint gqa = p.n_heads / p.kv_heads;
    const uint heads_per_cta = ((gqa & 3u) == 0u) ? 4u : (((gqa & 1u) == 0u) ? 2u : 1u);
    const uint warps_per_head = 4u / heads_per_cta;
    const uint q_toks_per_cta = BQ / heads_per_cta;
    const uint num_h_groups = p.n_heads / heads_per_cta;
    const uint num_q_blocks = (p.q_len + q_toks_per_cta - 1u) / q_toks_per_cta;
    if (tgid.x >= num_h_groups || tgid.y >= num_q_blocks) return;

    const uint q_start = (num_q_blocks - 1u - tgid.y) * q_toks_per_cta;
    if (q_start >= p.q_len) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_b_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint ldm_b_col = ((lane >> 3) & 1u) * 8u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm4_c8 = (lane >> 4) * 8u;

    const uint local_h = warp_id / warps_per_head;
    const uint q_warp = warp_id - local_h * warps_per_head;
    const uint h = tgid.x * heads_per_cta + local_h;
    const uint kv_h = h / gqa;
    const uint hd = p.head_dim;
    const ulong q_inner = static_cast<ulong>(p.n_heads) * hd;
    const ulong kv_inner = static_cast<ulong>(p.kv_heads) * hd;
    const ulong kv_head_off = static_cast<ulong>(kv_h) * hd;
    const float scale_log2e = p.scale * LOG2E;

    // 81,920 B dynamic SMEM (`sQ: 32 KiB`, `sK: 16 KiB`, `sV[2]: 32 KiB` -> 2 CTAs/SM = 160 KiB <=
    // 163 KiB A100 opt-in SMEM), double-buffering `sV` cuts `__syncthreads()` from 3 -> 2/tile.
    // Compile-time offsets from `dyn_smem` avoid pinning 4 SMEM pointer registers across loops.
    extern __shared__ __align__(16) ushort dyn_smem[];
    constexpr uint OFF_SQ  = 0u;
    constexpr uint OFF_SK  = OFF_SQ  + BQ * 128u;
    constexpr uint OFF_SV0 = OFF_SK  + BK * 128u;
    constexpr uint OFF_SV1 = OFF_SV0 + BK * 128u;
    ushort* const sQ  = dyn_smem + OFF_SQ;
    ushort* const sK  = dyn_smem + OFF_SK;
    ushort* const sV0 = dyn_smem + OFF_SV0;
    ushort* const sV1 = dyn_smem + OFF_SV1;

    const bool vec8_q = ((hd & 7u) == 0u)
        && ((q_inner & 7ull) == 0ull)
        && ((reinterpret_cast<size_t>(q) & 15u) == 0u);
    const bool vec8_kv = ((hd & 7u) == 0u)
        && ((kv_inner & 7ull) == 0ull)
        && ((reinterpret_cast<size_t>(k + kv_head_off) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(v + kv_head_off) & 15u) == 0u);

    // Load GQA-packed Q[128, 128] into swizzled sQ via cp.async (`Is_Q_in_regs = false`).
    const uint hd8 = hd >> 3;
    for (uint idx = tid; idx < BQ * 16u; idx += 128u) {
        const uint r = idx >> 4;
        const uint c8 = idx & 15u;
        const uint c0 = c8 << 3;
        const uint r_lh = r / q_toks_per_cta;
        const uint r_in_h = r - r_lh * q_toks_per_cta;
        const uint gr = q_start + r_in_h;
        const uint gh = tgid.x * heads_per_cta + r_lh;
        ushort* dst = sQ + train_swz128(r, c0);
        if (gr < p.q_len) {
            const bf16_t* row = q + static_cast<ulong>(gr) * q_inner + static_cast<ulong>(gh) * hd;
            if (vec8_q && c8 < hd8) {
                tensa_cp_async_16(dst, row + c0);
            } else {
#pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    dst[j] = (c0 + j < hd) ? __ldg(row + c0 + j) : 0u;
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    tensa_cp_async_commit();

    const uint q_hi = min(p.q_len, q_start + q_toks_per_cta) - 1u;
    const uint k_end = min(p.kv_len, p.q_pos_offset + q_hi + 1u);
    const uint n_k_blocks = (k_end + BK - 1u) / BK;

    const uint wq_base = q_start + q_warp * 32u;
    const uint sq_warp_base = warp_id * 32u;
    const uint k_lim_cta_min = min(p.kv_len, p.q_pos_offset + q_start + 1u);

    float o_acc[2][D_TILES][4];
#pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (uint nt = 0u; nt < D_TILES; ++nt) {
            o_acc[mi][nt][0] = 0.0f; o_acc[mi][nt][1] = 0.0f;
            o_acc[mi][nt][2] = 0.0f; o_acc[mi][nt][3] = 0.0f;
        }
    }
    float m_val[2][2] = {{-INFINITY, -INFINITY}, {-INFINITY, -INFINITY}};
    float l_val[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    // Reverse K-block iteration (Dao-AILab FA2): only the first (diagonal) tile needs causal
    // masking, AND it initializes `m_val` to the peak diagonal scores so FA4 conditional rescaling
    // skips almost every `o_acc *= alpha` on all remaining unmasked blocks!
    if (n_k_blocks > 0u) {
        const uint k0_first = (n_k_blocks - 1u) * BK;
        train_fa2_load_swz128_async<BK, 128u>(
            sK, k + kv_head_off, k0_first, k_end, hd, kv_inner, tid, vec8_kv);
        tensa_cp_async_commit();
    }

    for (uint step = 0u; step < n_k_blocks; ++step) {
        const uint kb = n_k_blocks - 1u - step;
        const uint k0 = kb * BK;
        ushort* sV_cur = ((step & 1u) == 0u) ? sV0 : sV1;
        train_fa2_load_swz128_async<BK, 128u>(
            sV_cur, v + kv_head_off, k0, k_end, hd, kv_inner, tid, vec8_kv);
        tensa_cp_async_commit();
        tensa_cp_async_wait<1>();
        __syncthreads();

        // Union overlays `p_frag[2][4][4]` (32 regs) onto `s_acc[2][8][4]` (64 regs), saving
        // 32 registers per thread so 4-warp 80 KiB Forward runs at 2 CTAs/SM with minimal pressure.
        union {
            float s[2][N_TILES][4];
            uint p[2][K_STEPS][4];
        } sp;
#pragma unroll
        for (uint mi = 0u; mi < 2u; ++mi) {
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                sp.s[mi][ni][0] = 0.0f; sp.s[mi][ni][1] = 0.0f;
                sp.s[mi][ni][2] = 0.0f; sp.s[mi][ni][3] = 0.0f;
            }
        }
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u;
            uint qa0[4], qa1[4];
            tensa_ldmatrix_x4(qa0, sQ + train_swz128(sq_warp_base + ldm_r16, k_col + ldm4_c8));
            tensa_ldmatrix_x4(qa1, sQ + train_swz128(sq_warp_base + 16u + ldm_r16, k_col + ldm4_c8));
            uint bf_cur[4];
            tensa_ldmatrix_x4(bf_cur, sK + train_swz128(ldm_b_row, k_col + ldm_b_col));
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ni += 2u) {
                uint bf_nxt[4];
                if (ni + 2u < N_TILES) {
                    tensa_ldmatrix_x4(bf_nxt, sK + train_swz128((ni + 2u) * 8u + ldm_b_row, k_col + ldm_b_col));
                }
                const uint b0[2] = {bf_cur[0], bf_cur[1]};
                const uint b1[2] = {bf_cur[2], bf_cur[3]};
                tensa_mma_m16n8k16_bf16(sp.s[0][ni], qa0, b0, sp.s[0][ni]);
                tensa_mma_m16n8k16_bf16(sp.s[0][ni + 1u], qa0, b1, sp.s[0][ni + 1u]);
                tensa_mma_m16n8k16_bf16(sp.s[1][ni], qa1, b0, sp.s[1][ni]);
                tensa_mma_m16n8k16_bf16(sp.s[1][ni + 1u], qa1, b1, sp.s[1][ni + 1u]);
                if (ni + 2u < N_TILES) {
                    bf_cur[0] = bf_nxt[0]; bf_cur[1] = bf_nxt[1];
                    bf_cur[2] = bf_nxt[2]; bf_cur[3] = bf_nxt[3];
                }
            }
        }

        // CTA-uniform fast path: `fmaf(sp.s, scale_log2e, -m_scaled)` eliminates 32 FMULs/tile!
        const bool tile_unmasked = (k0 + BK <= k_lim_cta_min);
#pragma unroll
        for (uint mi = 0u; mi < 2u; ++mi) {
            float m0_raw = -INFINITY;
            float m1_raw = -INFINITY;
            if (tile_unmasked) {
#pragma unroll
                for (uint ni = 0u; ni < N_TILES; ++ni) {
                    m0_raw = fmaxf(m0_raw, fmaxf(sp.s[mi][ni][0], sp.s[mi][ni][1]));
                    m1_raw = fmaxf(m1_raw, fmaxf(sp.s[mi][ni][2], sp.s[mi][ni][3]));
                }
            } else {
                const uint klim0 = min(p.kv_len, p.q_pos_offset + wq_base + mi * 16u + gid + 1u);
                const uint klim1 = min(p.kv_len, p.q_pos_offset + wq_base + mi * 16u + gid + 9u);
#pragma unroll
                for (uint ni = 0u; ni < N_TILES; ++ni) {
                    const uint c0 = k0 + ni * 8u + tid4 * 2u;
                    const uint c1 = c0 + 1u;
                    if (c0 >= klim0) sp.s[mi][ni][0] = -INFINITY;
                    if (c1 >= klim0) sp.s[mi][ni][1] = -INFINITY;
                    if (c0 >= klim1) sp.s[mi][ni][2] = -INFINITY;
                    if (c1 >= klim1) sp.s[mi][ni][3] = -INFINITY;
                    m0_raw = fmaxf(m0_raw, fmaxf(sp.s[mi][ni][0], sp.s[mi][ni][1]));
                    m1_raw = fmaxf(m1_raw, fmaxf(sp.s[mi][ni][2], sp.s[mi][ni][3]));
                }
            }
            m0_raw = fmaxf(m0_raw, __shfl_xor_sync(TENSA_FULL_MASK, m0_raw, 1));
            m0_raw = fmaxf(m0_raw, __shfl_xor_sync(TENSA_FULL_MASK, m0_raw, 2));
            m1_raw = fmaxf(m1_raw, __shfl_xor_sync(TENSA_FULL_MASK, m1_raw, 1));
            m1_raw = fmaxf(m1_raw, __shfl_xor_sync(TENSA_FULL_MASK, m1_raw, 2));

            constexpr float FA4_RESCALE_TAU = 4.0f;
            const float m0_blk = (m0_raw > -INFINITY) ? (m0_raw * scale_log2e) : -INFINITY;
            const float m1_blk = (m1_raw > -INFINITY) ? (m1_raw * scale_log2e) : -INFINITY;
            const float m0 = m_val[mi][0];
            const float m1 = m_val[mi][1];
            const bool rescale0 = (m0_blk > -INFINITY) && (m0 == -INFINITY || m0_blk > m0 + FA4_RESCALE_TAU);
            const bool rescale1 = (m1_blk > -INFINITY) && (m1 == -INFINITY || m1_blk > m1 + FA4_RESCALE_TAU);
            const float m0_new = rescale0 ? fmaxf(m0, m0_blk) : m0;
            const float m1_new = rescale1 ? fmaxf(m1, m1_blk) : m1;
            const float alpha0 = (rescale0 && m0 > -INFINITY && m0_new > -INFINITY) ? train_fa2_exp2f(m0 - m0_new) : 1.0f;
            const float alpha1 = (rescale1 && m1 > -INFINITY && m1_new > -INFINITY) ? train_fa2_exp2f(m1 - m1_new) : 1.0f;
            if (step > 0u && ((rescale0 && alpha0 < 1.0f) || (rescale1 && alpha1 < 1.0f))) {
#pragma unroll
                for (uint nt = 0u; nt < D_TILES; ++nt) {
                    o_acc[mi][nt][0] *= alpha0;
                    o_acc[mi][nt][1] *= alpha0;
                    o_acc[mi][nt][2] *= alpha1;
                    o_acc[mi][nt][3] *= alpha1;
                }
            }
            if (rescale0 && m0 > -INFINITY) l_val[mi][0] *= alpha0;
            if (rescale1 && m1 > -INFINITY) l_val[mi][1] *= alpha1;

            const float neg_m0 = (m0_new > -INFINITY) ? (-m0_new) : 0.0f;
            const float neg_m1 = (m1_new > -INFINITY) ? (-m1_new) : 0.0f;
            float sum0 = 0.0f;
            float sum1 = 0.0f;
#pragma unroll
            for (uint kt = 0u; kt < K_STEPS; ++kt) {
                const uint n0 = kt * 2u;
                const uint n1 = n0 + 1u;
                const float p00 = train_fa2_exp2f(fmaf(sp.s[mi][n0][0], scale_log2e, neg_m0));
                const float p01 = train_fa2_exp2f(fmaf(sp.s[mi][n0][1], scale_log2e, neg_m0));
                const float p10 = train_fa2_exp2f(fmaf(sp.s[mi][n0][2], scale_log2e, neg_m1));
                const float p11 = train_fa2_exp2f(fmaf(sp.s[mi][n0][3], scale_log2e, neg_m1));
                const float q00 = train_fa2_exp2f(fmaf(sp.s[mi][n1][0], scale_log2e, neg_m0));
                const float q01 = train_fa2_exp2f(fmaf(sp.s[mi][n1][1], scale_log2e, neg_m0));
                const float q10 = train_fa2_exp2f(fmaf(sp.s[mi][n1][2], scale_log2e, neg_m1));
                const float q11 = train_fa2_exp2f(fmaf(sp.s[mi][n1][3], scale_log2e, neg_m1));
                sum0 += (p00 + p01) + (q00 + q01);
                sum1 += (p10 + p11) + (q10 + q11);
                const uint pf0 = tensa_f32x2_to_bf16x2(p00, p01);
                const uint pf1 = tensa_f32x2_to_bf16x2(p10, p11);
                const uint pf2 = tensa_f32x2_to_bf16x2(q00, q01);
                const uint pf3 = tensa_f32x2_to_bf16x2(q10, q11);
                sp.p[mi][kt][0] = pf0;
                sp.p[mi][kt][1] = pf1;
                sp.p[mi][kt][2] = pf2;
                sp.p[mi][kt][3] = pf3;
            }
            sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 1);
            sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 2);
            sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 1);
            sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 2);
            m_val[mi][0] = m0_new;
            m_val[mi][1] = m1_new;
            l_val[mi][0] += sum0;
            l_val[mi][1] += sum1;
        }

        tensa_cp_async_wait<0>();
        __syncthreads();

        if (kb > 0u) {
            train_fa2_load_swz128_async<BK, 128u>(
                sK, k + kv_head_off, (kb - 1u) * BK, k_end, hd, kv_inner, tid, vec8_kv);
            tensa_cp_async_commit();
        }

        // Software-pipelined `bf_cur`/`bf_nxt` hides 25-cycle `ldmatrix.x4.trans` latency behind 4 MMAs!
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint v_row = kt * 16u + ldm_r16;
            uint bf_cur[4];
            tensa_ldmatrix_x4_trans(bf_cur, sV_cur + train_swz128(v_row, ldm4_c8));
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; nt += 2u) {
                uint bf_nxt[4];
                if (nt + 2u < D_TILES) {
                    tensa_ldmatrix_x4_trans(bf_nxt, sV_cur + train_swz128(v_row, (nt + 2u) * 8u + ldm4_c8));
                }
                const uint b0[2] = {bf_cur[0], bf_cur[1]};
                const uint b1[2] = {bf_cur[2], bf_cur[3]};
                tensa_mma_m16n8k16_bf16(o_acc[0][nt], sp.p[0][kt], b0, o_acc[0][nt]);
                tensa_mma_m16n8k16_bf16(o_acc[0][nt + 1u], sp.p[0][kt], b1, o_acc[0][nt + 1u]);
                tensa_mma_m16n8k16_bf16(o_acc[1][nt], sp.p[1][kt], b0, o_acc[1][nt]);
                tensa_mma_m16n8k16_bf16(o_acc[1][nt + 1u], sp.p[1][kt], b1, o_acc[1][nt + 1u]);
                if (nt + 2u < D_TILES) {
                    bf_cur[0] = bf_nxt[0]; bf_cur[1] = bf_nxt[1];
                    bf_cur[2] = bf_nxt[2]; bf_cur[3] = bf_nxt[3];
                }
            }
        }
        // Double-buffered `sV0`/`sV1` eliminates the 3rd `__syncthreads()` completely!
    }

    // Coalesced 16-byte `uint4` epilogue staged through dead `sQ` (Dao-AILab FA2 epilogue):
    // cuts global output L2 transactions 4x vs scattered 4-byte writes on BSHD tensors!
    __syncthreads();
#pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        const float l0 = l_val[mi][0];
        const float l1 = l_val[mi][1];
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const uint r0 = wq_base + mi * 16u + gid;
        const uint r1 = r0 + 8u;
        const uint lr0 = sq_warp_base + mi * 16u + gid;
        const uint lr1 = lr0 + 8u;
        if (tid4 == 0u) {
            if (r0 < p.q_len) {
                lse_out[static_cast<ulong>(r0) * p.n_heads + h] =
                    (l0 > 0.0f) ? (m_val[mi][0] * LN2 + logf(fmaxf(l0, 1e-30f))) : 0.0f;
            }
            if (r1 < p.q_len) {
                lse_out[static_cast<ulong>(r1) * p.n_heads + h] =
                    (l1 > 0.0f) ? (m_val[mi][1] * LN2 + logf(fmaxf(l1, 1e-30f))) : 0.0f;
            }
        }
#pragma unroll
        for (uint nt = 0u; nt < D_TILES; ++nt) {
            const uint c0 = nt * 8u + tid4 * 2u;
            *reinterpret_cast<uint*>(&sQ[train_swz128(lr0, c0)]) =
                tensa_f32x2_to_bf16x2(o_acc[mi][nt][0] * inv0, o_acc[mi][nt][1] * inv0);
            *reinterpret_cast<uint*>(&sQ[train_swz128(lr1, c0)]) =
                tensa_f32x2_to_bf16x2(o_acc[mi][nt][2] * inv1, o_acc[mi][nt][3] * inv1);
        }
    }
    __syncthreads();
    const bool vec8_out = ((hd & 7u) == 0u)
        && ((q_inner & 7ull) == 0ull)
        && ((reinterpret_cast<size_t>(out) & 15u) == 0u);
    for (uint idx = tid; idx < BQ * 16u; idx += 128u) {
        const uint r = idx >> 4;
        const uint c8 = idx & 15u;
        const uint c0 = c8 << 3;
        const uint r_lh = r / q_toks_per_cta;
        const uint r_in_h = r - r_lh * q_toks_per_cta;
        const uint gr = q_start + r_in_h;
        if (gr < p.q_len) {
            const uint gh = tgid.x * heads_per_cta + r_lh;
            bf16_t* dst = out + static_cast<ulong>(gr) * q_inner + static_cast<ulong>(gh) * hd + c0;
            const ushort* src = sQ + train_swz128(r, c0);
            if (vec8_out && c8 < hd8) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
            } else {
#pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if (c0 + j < hd) dst[j] = src[j];
                }
            }
        }
    }
}

// SM80+ 144.5 KiB Dynamic-SMEM Single-Pass 5-GEMM FlashAttention-2 Backward (d=128)
// Modeled directly on Dao-AILab `flash_bwd_launch_template.h` SM80/A100 champion config:
// `BQ=64, BK=128, 8 warps = 256 threads`, `AtomLayoutMSdP=2 (2x4)`, `AtomLayoutNdKV=4 (4x2)`,
// `AtomLayoutMdQ=2 (2x4)`, `Is_V_in_regs=false` (`sK` & `sV` both in SMEM -> 0 register spill!),
// double-buffered `sQ[2]` + async-overlapped `sDO`, `Swizzle<3,3,3>` zero-shuffle `sP`/`sDS`,
// and HALF the global `dq_f32` atomicAdd contention (`BK=128` -> 16 K-blocks at s=2048).
template <bool SPLIT_H>
static __device__ __forceinline__ void train_sdpa_bwd_fused_fa2_d128_144k_impl(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    float* __restrict__ dq_f32,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p,
    uint3 tgid
) {
    constexpr uint BQ = 64u;
    constexpr uint BK = 128u;
    constexpr uint K_D_STEPS = 8u;   // 128 / 16
    constexpr uint QT_STEPS = 4u;    // 64 / 16
    constexpr uint KT_STEPS = 8u;    // 128 / 16
    constexpr float LOG2E = 1.4426950408889634f;

    const uint k_start = tgid.y * BK;
    const uint gqa = p.n_heads / p.kv_heads;
    const uint kvh = SPLIT_H ? (tgid.x / gqa) : tgid.x;
    if (k_start >= p.kv_len || (SPLIT_H ? (tgid.x >= p.n_heads) : (kvh >= p.kv_heads))) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_b_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint ldm_b_col = ((lane >> 3) & 1u) * 8u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm4_c8 = (lane >> 4) * 8u;

    const uint hd = p.head_dim;
    const ulong q_inner = static_cast<ulong>(p.n_heads) * hd;
    const ulong kv_inner = static_cast<ulong>(p.kv_heads) * hd;
    const ulong kv_head_off = static_cast<ulong>(kvh) * hd;
    const float scale_log2e = p.scale * LOG2E;

    uint q_lo_blk = p.q_len;
    uint q_hi_blk = 0u;
    const uint k_end_blk = min(p.kv_len, k_start + BK);
    for (uint kj = k_start; kj < k_end_blk; ++kj) {
        uint2 qr = tensa_sdpa_q_range(kj, p);
        q_lo_blk = min(q_lo_blk, qr.x);
        q_hi_blk = max(q_hi_blk, qr.y);
    }
    const uint q_begin = (q_lo_blk < q_hi_blk) ? ((q_lo_blk / BQ) * BQ) : q_hi_blk;
    const uint num_q_steps = (q_lo_blk < q_hi_blk) ? ((q_hi_blk - q_begin + BQ - 1u) / BQ) : 0u;
    const uint step_off = (num_q_steps > 1u) ? ((tgid.y * 7u) % num_q_steps) : 0u;

    // 147,968 B total dynamic SMEM (`144.5 KiB <= 163 KiB` A100 opt-in SMEM):
    //   sQ[2] (32 KiB) + sDO (16 KiB) + sK (32 KiB) + sV (32 KiB) + sDS (16 KiB) +
    //   sLSE/sDEL (512 B) + sP (16 KiB).
    // Compile-time offsets from `dyn_smem` avoid pinning 9 SMEM pointer registers across loops.
    extern __shared__ __align__(16) ushort dyn_smem[];
    constexpr uint OFF_SQ0  = 0u;
    constexpr uint OFF_SQ1  = OFF_SQ0  + BQ * 128u;
    constexpr uint OFF_SDO  = OFF_SQ1  + BQ * 128u;
    constexpr uint OFF_SK   = OFF_SDO  + BQ * 128u;
    constexpr uint OFF_SV   = OFF_SK   + BK * 128u;
    constexpr uint OFF_SDS  = OFF_SV   + BK * 128u;
    constexpr uint OFF_LSE  = OFF_SDS  + BQ * BK;       // 64 floats = 128 ushorts
    constexpr uint OFF_DEL  = OFF_LSE  + BQ * 2u;       // 64 floats = 128 ushorts
    constexpr uint OFF_SP   = OFF_DEL  + BQ * 2u;       // 16 KiB sP
    ushort* const sQ0 = dyn_smem + OFF_SQ0;
    ushort* const sQ1 = dyn_smem + OFF_SQ1;
    ushort* const sDO = dyn_smem + OFF_SDO;
    ushort* const sK  = dyn_smem + OFF_SK;
    ushort* const sV  = dyn_smem + OFF_SV;
    ushort* const sDS = dyn_smem + OFF_SDS;
    float* const sLSE = reinterpret_cast<float*>(dyn_smem + OFF_LSE);
    float* const sDEL = reinterpret_cast<float*>(dyn_smem + OFF_DEL);
    ushort* const sP  = dyn_smem + OFF_SP;

    const bool vec8_kv = ((hd & 7u) == 0u)
        && ((kv_inner & 7ull) == 0ull)
        && ((reinterpret_cast<size_t>(k + kv_head_off) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(v + kv_head_off) & 15u) == 0u);
    train_fa2_load_swz128_async<BK, 256u>(
        sK, k + kv_head_off, k_start, p.kv_len, hd, kv_inner, tid, vec8_kv);
    train_fa2_load_swz128_async<BK, 256u>(
        sV, v + kv_head_off, k_start, p.kv_len, hd, kv_inner, tid, vec8_kv);
    tensa_cp_async_commit();

    // Warp partitions matching Dao-AILab FA2 traits:
    //   S / dP:  2x4 (32 Q x 32 K per warp)
    //   dK / dV: 4x2 (32 K x 64 D per warp) -> 64 regs each (128 regs total)
    //   dQ:      2x4 (32 Q x 32 D per warp) -> 32 regs
    const uint sdp_q_base = (warp_id >> 2) * 32u;
    const uint sdp_k_base = (warp_id & 3u) * 32u;
    const uint dkv_k_base = (warp_id >> 1) * 32u;
    const uint dkv_d_base = (warp_id & 1u) * 64u;
    const uint dq_q_base  = (warp_id >> 2) * 32u;
    const uint dq_d_base  = (warp_id & 3u) * 32u;

    float dk_acc[2][8][4];
    float dv_acc[2][8][4];
#pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (uint nt = 0u; nt < 8u; ++nt) {
            dk_acc[mi][nt][0] = 0.0f; dk_acc[mi][nt][1] = 0.0f; dk_acc[mi][nt][2] = 0.0f; dk_acc[mi][nt][3] = 0.0f;
            dv_acc[mi][nt][0] = 0.0f; dv_acc[mi][nt][1] = 0.0f; dv_acc[mi][nt][2] = 0.0f; dv_acc[mi][nt][3] = 0.0f;
        }
    }

    tensa_cp_async_wait<0>();
    __syncthreads();

    const uint h_start = SPLIT_H ? tgid.x : (kvh * gqa);
    const uint h_end = SPLIT_H ? (tgid.x + 1u) : (h_start + gqa);
    for (uint h = h_start; h < h_end; ++h) {
        if (num_q_steps == 0u) continue;
        const ulong q_head_off = static_cast<ulong>(h) * hd;
        const bool vec8_q = ((hd & 7u) == 0u)
            && ((q_inner & 7ull) == 0ull)
            && ((reinterpret_cast<size_t>(q + q_head_off) & 15u) == 0u)
            && ((reinterpret_cast<size_t>(do_in + q_head_off) & 15u) == 0u);
        const ulong dq_bhsd_off = (static_cast<ulong>(h) * p.q_len) * hd;
        const bool vec2_dq = ((hd & 1u) == 0u)
            && ((reinterpret_cast<size_t>(dq_f32 + dq_bhsd_off) & 7u) == 0u);

        auto load_stats = [&](uint q0_t) {
            if (tid < BQ) {
                const uint gq = q0_t + tid;
                if (gq < q_hi_blk) {
                    const ulong stat_idx = static_cast<ulong>(gq) * p.n_heads + h;
                    sLSE[tid] = __ldg(lse_in + stat_idx) * LOG2E;
                    sDEL[tid] = __ldg(delta_in + stat_idx);
                } else {
                    sLSE[tid] = INFINITY;
                    sDEL[tid] = 0.0f;
                }
            }
        };

        uint q_stage = 0u;
        const uint q0_first = q_begin + step_off * BQ;
        train_fa2_load_swz128_async<BQ, 256u>(
            sQ0, q + q_head_off, q0_first, q_hi_blk, hd, q_inner, tid, vec8_q);
        train_fa2_load_swz128_async<BQ, 256u>(
            sDO, do_in + q_head_off, q0_first, q_hi_blk, hd, q_inner, tid, vec8_q);
        tensa_cp_async_commit();
        load_stats(q0_first);

        for (uint step = 0u; step < num_q_steps; ++step) {
            const uint q_step_idx = (step + step_off < num_q_steps)
                ? (step + step_off)
                : (step + step_off - num_q_steps);
            const uint q0 = q_begin + q_step_idx * BQ;
            ushort* sQ_cur = (q_stage == 0u) ? sQ0 : sQ1;
            ushort* sQ_nxt = (q_stage == 0u) ? sQ1 : sQ0;

            tensa_cp_async_wait<0>();
            __syncthreads();

            // Double-buffered prefetch of next `sQ_nxt` at TOP of step -> overlaps ALL 5 GEMMs!
            const uint nxt_q0 = (step + 1u < num_q_steps)
                ? (q_begin + (((step + 1u + step_off < num_q_steps)
                    ? (step + 1u + step_off)
                    : (step + 1u + step_off - num_q_steps)) * BQ))
                : 0u;
            if (step + 1u < num_q_steps) {
                train_fa2_load_swz128_async<BQ, 256u>(
                    sQ_nxt, q + q_head_off, nxt_q0, q_hi_blk, hd, q_inner, tid, vec8_q);
                tensa_cp_async_commit();
            }

            // Single shared `acc[2][4][4]` reused across GEMM 1 (S), GEMM 2 (dP), and GEMM 4 (dQ),
            // full `#pragma unroll` + `p_pk[2][4][2]` in registers (zero `sP` readback!) —
            // proven fastest A100 SM80 backward config (994.7 us / 86.4 TFLOPS, +49.1% vs baseline).
            float acc[2][4][4];
            uint p_pk[2][4][2];

            // GEMM 1: S[64, 128] = sQ_cur[64, 128] @ sK[128, 128]^T (2x4 warps)
#pragma unroll
            for (uint mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
                }
            }
#pragma unroll
            for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
                const uint k_col = dk * 16u;
                uint qa0[4], qa1[4];
                tensa_ldmatrix_x4(qa0, sQ_cur + train_swz128(sdp_q_base + ldm_r16, k_col + ldm4_c8));
                tensa_ldmatrix_x4(qa1, sQ_cur + train_swz128(sdp_q_base + 16u + ldm_r16, k_col + ldm4_c8));
#pragma unroll
                for (uint ni = 0u; ni < 4u; ni += 2u) {
                    uint bf4[4];
                    tensa_ldmatrix_x4(bf4, sK + train_swz128(sdp_k_base + ni * 8u + ldm_b_row, k_col + ldm_b_col));
                    const uint b0[2] = {bf4[0], bf4[1]};
                    const uint b1[2] = {bf4[2], bf4[3]};
                    tensa_mma_m16n8k16_bf16(acc[0][ni], qa0, b0, acc[0][ni]);
                    tensa_mma_m16n8k16_bf16(acc[0][ni + 1u], qa0, b1, acc[0][ni + 1u]);
                    tensa_mma_m16n8k16_bf16(acc[1][ni], qa1, b0, acc[1][ni]);
                    tensa_mma_m16n8k16_bf16(acc[1][ni + 1u], qa1, b1, acc[1][ni + 1u]);
                }
            }

            // Compute P = exp2(fmaf(S, scale_log2e, -LSE)), retain packed BF16 in `p_pk` & write sP.
            const bool tile_unmasked =
                (p.mask_mode == 1u && q0 >= k_start + BK && q0 + BQ <= q_hi_blk && k_start + BK <= p.kv_len)
                || (p.mask_mode == 0u && q0 + BQ <= q_hi_blk && k_start + BK <= p.kv_len);
            if (tile_unmasked) {
#pragma unroll
                for (uint mi = 0u; mi < 2u; ++mi) {
                    const uint lq0 = sdp_q_base + mi * 16u + gid;
                    const uint lq1 = lq0 + 8u;
                    const float neg_l0 = -sLSE[lq0];
                    const float neg_l1 = -sLSE[lq1];
#pragma unroll
                    for (uint ni = 0u; ni < 4u; ++ni) {
                        const uint lk = sdp_k_base + ni * 8u + tid4 * 2u;
                        const uint pk01 = tensa_f32x2_to_bf16x2(
                            train_fa2_exp2f(fmaf(acc[mi][ni][0], scale_log2e, neg_l0)),
                            train_fa2_exp2f(fmaf(acc[mi][ni][1], scale_log2e, neg_l0)));
                        const uint pk23 = tensa_f32x2_to_bf16x2(
                            train_fa2_exp2f(fmaf(acc[mi][ni][2], scale_log2e, neg_l1)),
                            train_fa2_exp2f(fmaf(acc[mi][ni][3], scale_log2e, neg_l1)));
                        p_pk[mi][ni][0] = pk01;
                        p_pk[mi][ni][1] = pk23;
                        *reinterpret_cast<uint*>(&sP[train_swz128(lq0, lk)]) = pk01;
                        *reinterpret_cast<uint*>(&sP[train_swz128(lq1, lk)]) = pk23;
                    }
                }
            } else {
#pragma unroll
                for (uint mi = 0u; mi < 2u; ++mi) {
                    const uint lq0 = sdp_q_base + mi * 16u + gid;
                    const uint lq1 = lq0 + 8u;
                    const uint gq0 = q0 + lq0;
                    const uint gq1 = q0 + lq1;
                    const uint2 kr0 = (gq0 < q_hi_blk) ? tensa_sdpa_k_range(gq0, p) : make_uint2(0u, 0u);
                    const uint2 kr1 = (gq1 < q_hi_blk) ? tensa_sdpa_k_range(gq1, p) : make_uint2(0u, 0u);
                    const float neg_l0 = -sLSE[lq0];
                    const float neg_l1 = -sLSE[lq1];
                    const uint k_tile_lo = k_start + sdp_k_base;
                    const uint k_tile_hi = k_tile_lo + 32u;
                    const bool full_valid = (k_tile_lo >= kr0.x && k_tile_hi <= kr0.y)
                        && (k_tile_lo >= kr1.x && k_tile_hi <= kr1.y);
#pragma unroll
                    for (uint ni = 0u; ni < 4u; ++ni) {
                        const uint lk = sdp_k_base + ni * 8u + tid4 * 2u;
                        float p0, p1, p2, p3;
                        if (full_valid) {
                            p0 = train_fa2_exp2f(fmaf(acc[mi][ni][0], scale_log2e, neg_l0));
                            p1 = train_fa2_exp2f(fmaf(acc[mi][ni][1], scale_log2e, neg_l0));
                            p2 = train_fa2_exp2f(fmaf(acc[mi][ni][2], scale_log2e, neg_l1));
                            p3 = train_fa2_exp2f(fmaf(acc[mi][ni][3], scale_log2e, neg_l1));
                        } else {
                            const uint gk0 = k_start + lk;
                            const uint gk1 = gk0 + 1u;
                            p0 = (gk0 >= kr0.x && gk0 < kr0.y) ? train_fa2_exp2f(fmaf(acc[mi][ni][0], scale_log2e, neg_l0)) : 0.0f;
                            p1 = (gk1 >= kr0.x && gk1 < kr0.y) ? train_fa2_exp2f(fmaf(acc[mi][ni][1], scale_log2e, neg_l0)) : 0.0f;
                            p2 = (gk0 >= kr1.x && gk0 < kr1.y) ? train_fa2_exp2f(fmaf(acc[mi][ni][2], scale_log2e, neg_l1)) : 0.0f;
                            p3 = (gk1 >= kr1.x && gk1 < kr1.y) ? train_fa2_exp2f(fmaf(acc[mi][ni][3], scale_log2e, neg_l1)) : 0.0f;
                        }
                        const uint pk01 = tensa_f32x2_to_bf16x2(p0, p1);
                        const uint pk23 = tensa_f32x2_to_bf16x2(p2, p3);
                        p_pk[mi][ni][0] = pk01;
                        p_pk[mi][ni][1] = pk23;
                        *reinterpret_cast<uint*>(&sP[train_swz128(lq0, lk)]) = pk01;
                        *reinterpret_cast<uint*>(&sP[train_swz128(lq1, lk)]) = pk23;
                    }
                }
            }

            // GEMM 2: dP[64, 128] = sDO[64, 128] @ sV[128, 128]^T (2x4 warps)
#pragma unroll
            for (uint mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
                }
            }
#pragma unroll
            for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
                const uint k_col = dk * 16u;
                uint doa0[4], doa1[4];
                tensa_ldmatrix_x4(doa0, sDO + train_swz128(sdp_q_base + ldm_r16, k_col + ldm4_c8));
                tensa_ldmatrix_x4(doa1, sDO + train_swz128(sdp_q_base + 16u + ldm_r16, k_col + ldm4_c8));
#pragma unroll
                for (uint ni = 0u; ni < 4u; ni += 2u) {
                    uint bf4[4];
                    tensa_ldmatrix_x4(bf4, sV + train_swz128(sdp_k_base + ni * 8u + ldm_b_row, k_col + ldm_b_col));
                    const uint b0[2] = {bf4[0], bf4[1]};
                    const uint b1[2] = {bf4[2], bf4[3]};
                    tensa_mma_m16n8k16_bf16(acc[0][ni], doa0, b0, acc[0][ni]);
                    tensa_mma_m16n8k16_bf16(acc[0][ni + 1u], doa0, b1, acc[0][ni + 1u]);
                    tensa_mma_m16n8k16_bf16(acc[1][ni], doa1, b0, acc[1][ni]);
                    tensa_mma_m16n8k16_bf16(acc[1][ni + 1u], doa1, b1, acc[1][ni + 1u]);
                }
            }

            // Compute unscaled dS = P * (dP - delta) directly from register `p_pk` (zero SMEM readback).
#pragma unroll
            for (uint mi = 0u; mi < 2u; ++mi) {
                const uint lq0 = sdp_q_base + mi * 16u + gid;
                const uint lq1 = lq0 + 8u;
                const float d0 = sDEL[lq0];
                const float d1 = sDEL[lq1];
#pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    const uint lk = sdp_k_base + ni * 8u + tid4 * 2u;
                    const uint pk01 = p_pk[mi][ni][0];
                    const uint pk23 = p_pk[mi][ni][1];
                    const float p0 = bf16_to_f32(static_cast<ushort>(pk01 & 0xFFFFu));
                    const float p1 = bf16_to_f32(static_cast<ushort>(pk01 >> 16));
                    const float p2 = bf16_to_f32(static_cast<ushort>(pk23 & 0xFFFFu));
                    const float p3 = bf16_to_f32(static_cast<ushort>(pk23 >> 16));
                    *reinterpret_cast<uint*>(&sDS[train_swz128(lq0, lk)]) = tensa_f32x2_to_bf16x2(
                        p0 * (acc[mi][ni][0] - d0),
                        p1 * (acc[mi][ni][1] - d0));
                    *reinterpret_cast<uint*>(&sDS[train_swz128(lq1, lk)]) = tensa_f32x2_to_bf16x2(
                        p2 * (acc[mi][ni][2] - d1),
                        p3 * (acc[mi][ni][3] - d1));
                }
            }

            __syncthreads();

            // GEMM 3: dV[128, 128] += sP[64, 128]^T @ sDO[64, 128] (4x2 warps)
            // Software-pipelined `bf_cur`/`bf_nxt` (`acc` is dead here -> 0 spill!) hides `ldmatrix` behind 4 MMAs!
#pragma unroll
            for (uint qt = 0u; qt < QT_STEPS; ++qt) {
                const uint q_sub = qt * 16u;
                uint ap0[4], ap1[4];
                tensa_ldmatrix_x4_trans(ap0, sP + train_swz128(q_sub + ldm_b_row, dkv_k_base + ldm_b_col));
                tensa_ldmatrix_x4_trans(ap1, sP + train_swz128(q_sub + ldm_b_row, dkv_k_base + 16u + ldm_b_col));
                const uint row_idx = q_sub + ldm_r16;
                uint bf_cur[4];
                tensa_ldmatrix_x4_trans(bf_cur, sDO + train_swz128(row_idx, dkv_d_base + ldm4_c8));
#pragma unroll
                for (uint nt = 0u; nt < 8u; nt += 2u) {
                    uint bf_nxt[4];
                    if (nt + 2u < 8u) {
                        tensa_ldmatrix_x4_trans(bf_nxt, sDO + train_swz128(row_idx, dkv_d_base + (nt + 2u) * 8u + ldm4_c8));
                    }
                    const uint b0[2] = {bf_cur[0], bf_cur[1]};
                    const uint b1[2] = {bf_cur[2], bf_cur[3]};
                    tensa_mma_m16n8k16_bf16(dv_acc[0][nt], ap0, b0, dv_acc[0][nt]);
                    tensa_mma_m16n8k16_bf16(dv_acc[0][nt + 1u], ap0, b1, dv_acc[0][nt + 1u]);
                    tensa_mma_m16n8k16_bf16(dv_acc[1][nt], ap1, b0, dv_acc[1][nt]);
                    tensa_mma_m16n8k16_bf16(dv_acc[1][nt + 1u], ap1, b1, dv_acc[1][nt + 1u]);
                    if (nt + 2u < 8u) {
                        bf_cur[0] = bf_nxt[0]; bf_cur[1] = bf_nxt[1];
                        bf_cur[2] = bf_nxt[2]; bf_cur[3] = bf_nxt[3];
                    }
                }
            }

            // Retire sDO/sLSE/sDEL and launch next sDO DMA overlapped behind GEMM 4 (dQ) & GEMM 5 (dK)!
            __syncthreads();
            if (step + 1u < num_q_steps) {
                train_fa2_load_swz128_async<BQ, 256u>(
                    sDO, do_in + q_head_off, nxt_q0, q_hi_blk, hd, q_inner, tid, vec8_q);
                tensa_cp_async_commit();
                load_stats(nxt_q0);
            }

            // GEMM 4: dQ[64, 128] = sDS[64, 128] @ sK[128, 128] (2x4 warps)
#pragma unroll
            for (uint mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                for (uint nt = 0u; nt < 4u; ++nt) {
                    acc[mi][nt][0] = 0.0f; acc[mi][nt][1] = 0.0f;
                    acc[mi][nt][2] = 0.0f; acc[mi][nt][3] = 0.0f;
                }
            }
#pragma unroll
            for (uint kt = 0u; kt < KT_STEPS; ++kt) {
                const uint k_sub = kt * 16u;
                uint ads0[4], ads1[4];
                tensa_ldmatrix_x4(ads0, sDS + train_swz128(dq_q_base + ldm_r16, k_sub + ldm4_c8));
                tensa_ldmatrix_x4(ads1, sDS + train_swz128(dq_q_base + 16u + ldm_r16, k_sub + ldm4_c8));
#pragma unroll
                for (uint nt = 0u; nt < 4u; nt += 2u) {
                    uint bk4[4];
                    tensa_ldmatrix_x4_trans(bk4, sK + train_swz128(k_sub + ldm_r16, dq_d_base + nt * 8u + ldm4_c8));
                    const uint b0[2] = {bk4[0], bk4[1]};
                    const uint b1[2] = {bk4[2], bk4[3]};
                    tensa_mma_m16n8k16_bf16(acc[0][nt], ads0, b0, acc[0][nt]);
                    tensa_mma_m16n8k16_bf16(acc[0][nt + 1u], ads0, b1, acc[0][nt + 1u]);
                    tensa_mma_m16n8k16_bf16(acc[1][nt], ads1, b0, acc[1][nt]);
                    tensa_mma_m16n8k16_bf16(acc[1][nt + 1u], ads1, b1, acc[1][nt + 1u]);
                }
            }

            // Direct register -> L2 `red.global.add.v2.f32` into contiguous BHSD `[H, S, D]`
            // scratch (`512 B` row stride vs `16 KiB` BSHD -> 100% L2-hot atomics, `clade:DES-567`).
            float* dq_base = dq_f32 + dq_bhsd_off;
            const float sc = p.scale;
#pragma unroll
            for (uint mi = 0u; mi < 2u; ++mi) {
                const uint gq0 = q0 + dq_q_base + mi * 16u + gid;
                const uint gq1 = gq0 + 8u;
                if (gq0 < q_hi_blk) {
                    float* dqr = dq_base + static_cast<ulong>(gq0) * hd;
#pragma unroll
                    for (uint nt = 0u; nt < 4u; ++nt) {
                        const uint gd0 = dq_d_base + nt * 8u + tid4 * 2u;
                        if (vec2_dq && gd0 + 1u < hd) {
                            train_red_add_f32x2(dqr + gd0, acc[mi][nt][0] * sc, acc[mi][nt][1] * sc);
                        } else {
                            if (gd0 < hd) train_red_add_f32(dqr + gd0, acc[mi][nt][0] * sc);
                            if (gd0 + 1u < hd) train_red_add_f32(dqr + gd0 + 1u, acc[mi][nt][1] * sc);
                        }
                    }
                }
                if (gq1 < q_hi_blk) {
                    float* dqr = dq_base + static_cast<ulong>(gq1) * hd;
#pragma unroll
                    for (uint nt = 0u; nt < 4u; ++nt) {
                        const uint gd0 = dq_d_base + nt * 8u + tid4 * 2u;
                        if (vec2_dq && gd0 + 1u < hd) {
                            train_red_add_f32x2(dqr + gd0, acc[mi][nt][2] * sc, acc[mi][nt][3] * sc);
                        } else {
                            if (gd0 < hd) train_red_add_f32(dqr + gd0, acc[mi][nt][2] * sc);
                            if (gd0 + 1u < hd) train_red_add_f32(dqr + gd0 + 1u, acc[mi][nt][3] * sc);
                        }
                    }
                }
            }

            // GEMM 5: dK[128, 128] += sDS[64, 128]^T @ sQ_cur[64, 128] (4x2 warps)
            // Runs concurrently with BOTH next sQ_nxt and next sDO `cp.async` DMA!
#pragma unroll
            for (uint qt = 0u; qt < QT_STEPS; ++qt) {
                const uint q_sub = qt * 16u;
                uint ads0[4], ads1[4];
                tensa_ldmatrix_x4_trans(ads0, sDS + train_swz128(q_sub + ldm_b_row, dkv_k_base + ldm_b_col));
                tensa_ldmatrix_x4_trans(ads1, sDS + train_swz128(q_sub + ldm_b_row, dkv_k_base + 16u + ldm_b_col));
                const uint row_idx = q_sub + ldm_r16;
                uint bf_cur[4];
                tensa_ldmatrix_x4_trans(bf_cur, sQ_cur + train_swz128(row_idx, dkv_d_base + ldm4_c8));
#pragma unroll
                for (uint nt = 0u; nt < 8u; nt += 2u) {
                    uint bf_nxt[4];
                    if (nt + 2u < 8u) {
                        tensa_ldmatrix_x4_trans(bf_nxt, sQ_cur + train_swz128(row_idx, dkv_d_base + (nt + 2u) * 8u + ldm4_c8));
                    }
                    const uint b0[2] = {bf_cur[0], bf_cur[1]};
                    const uint b1[2] = {bf_cur[2], bf_cur[3]};
                    tensa_mma_m16n8k16_bf16(dk_acc[0][nt], ads0, b0, dk_acc[0][nt]);
                    tensa_mma_m16n8k16_bf16(dk_acc[0][nt + 1u], ads0, b1, dk_acc[0][nt + 1u]);
                    tensa_mma_m16n8k16_bf16(dk_acc[1][nt], ads1, b0, dk_acc[1][nt]);
                    tensa_mma_m16n8k16_bf16(dk_acc[1][nt + 1u], ads1, b1, dk_acc[1][nt + 1u]);
                    if (nt + 2u < 8u) {
                        bf_cur[0] = bf_nxt[0]; bf_cur[1] = bf_nxt[1];
                        bf_cur[2] = bf_nxt[2]; bf_cur[3] = bf_nxt[3];
                    }
                }
            }

            q_stage ^= 1u;
        }
        if (h + 1u < h_end) {
            __syncthreads();
        }
    }

    // Apply deferred `* p.scale` to `dk_acc` ONCE in the epilogue!
    float* dk_base = dk_f32 + kv_head_off;
    float* dv_base = dv_f32 + kv_head_off;
    const float sc_dk = p.scale;
    const bool vec2_kv = ((hd & 1u) == 0u)
        && ((reinterpret_cast<size_t>(dk_base) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(dv_base) & 7u) == 0u);
#pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        const uint gk0 = k_start + dkv_k_base + mi * 16u + gid;
        const uint gk1 = gk0 + 8u;
#pragma unroll
        for (uint nt = 0u; nt < 8u; ++nt) {
            const uint gd0 = dkv_d_base + nt * 8u + tid4 * 2u;
            const uint gd1 = gd0 + 1u;
            if (gk0 < p.kv_len) {
                float* dkr = dk_base + static_cast<ulong>(gk0) * kv_inner;
                float* dvr = dv_base + static_cast<ulong>(gk0) * kv_inner;
                const float dk0 = dk_acc[mi][nt][0] * sc_dk;
                const float dk1 = dk_acc[mi][nt][1] * sc_dk;
                if constexpr (SPLIT_H) {
                    if (vec2_kv && gd1 < hd) {
                        train_red_add_f32x2(dkr + gd0, dk0, dk1);
                        train_red_add_f32x2(dvr + gd0, dv_acc[mi][nt][0], dv_acc[mi][nt][1]);
                    } else {
                        if (gd0 < hd) { train_red_add_f32(dkr + gd0, dk0); train_red_add_f32(dvr + gd0, dv_acc[mi][nt][0]); }
                        if (gd1 < hd) { train_red_add_f32(dkr + gd1, dk1); train_red_add_f32(dvr + gd1, dv_acc[mi][nt][1]); }
                    }
                } else {
                    if (gd0 < hd) {
                        dkr[gd0] = (p.accumulate_kv != 0u) ? (dkr[gd0] + dk0) : dk0;
                        dvr[gd0] = (p.accumulate_kv != 0u) ? (dvr[gd0] + dv_acc[mi][nt][0]) : dv_acc[mi][nt][0];
                    }
                    if (gd1 < hd) {
                        dkr[gd1] = (p.accumulate_kv != 0u) ? (dkr[gd1] + dk1) : dk1;
                        dvr[gd1] = (p.accumulate_kv != 0u) ? (dvr[gd1] + dv_acc[mi][nt][1]) : dv_acc[mi][nt][1];
                    }
                }
            }
            if (gk1 < p.kv_len) {
                float* dkr = dk_base + static_cast<ulong>(gk1) * kv_inner;
                float* dvr = dv_base + static_cast<ulong>(gk1) * kv_inner;
                const float dk2 = dk_acc[mi][nt][2] * sc_dk;
                const float dk3 = dk_acc[mi][nt][3] * sc_dk;
                if constexpr (SPLIT_H) {
                    if (vec2_kv && gd1 < hd) {
                        train_red_add_f32x2(dkr + gd0, dk2, dk3);
                        train_red_add_f32x2(dvr + gd0, dv_acc[mi][nt][2], dv_acc[mi][nt][3]);
                    } else {
                        if (gd0 < hd) { train_red_add_f32(dkr + gd0, dk2); train_red_add_f32(dvr + gd0, dv_acc[mi][nt][2]); }
                        if (gd1 < hd) { train_red_add_f32(dkr + gd1, dk3); train_red_add_f32(dvr + gd1, dv_acc[mi][nt][3]); }
                    }
                } else {
                    if (gd0 < hd) {
                        dkr[gd0] = (p.accumulate_kv != 0u) ? (dkr[gd0] + dk2) : dk2;
                        dvr[gd0] = (p.accumulate_kv != 0u) ? (dvr[gd0] + dv_acc[mi][nt][2]) : dv_acc[mi][nt][2];
                    }
                    if (gd1 < hd) {
                        dkr[gd1] = (p.accumulate_kv != 0u) ? (dkr[gd1] + dk3) : dk3;
                        dvr[gd1] = (p.accumulate_kv != 0u) ? (dvr[gd1] + dv_acc[mi][nt][3]) : dv_acc[mi][nt][3];
                    }
                }
            }
        }
    }
}

// SM86/SM89/SM120 96.5 KiB Opt-In Dynamic-SMEM 8-Warp Single-Pass 5-GEMM FlashAttention-2
// Backward (`BQ=64, BK=64, D=128, 8 warps = 256 threads`, `98,816 B <= 99 KiB` SMEM ceiling on
// Blackwell G4 / RTX 5090 / RTX 4090 / L4 / RTX 3090, `clade:DES-567`).
// `4x2` warp layout across all 5 GEMMs uses only 96 peak accumulator registers -> 0 bytes spill,
// double-buffered `sQ[2]`, async-overlapped `sDO`, SW-pipelined `ldmatrix`, deferred `* scale`,
// and internal BHSD `[H, S, D]` L2-hot `dq_f32` atomic accumulation.
template <bool SPLIT_H>
static __device__ __forceinline__ void train_sdpa_bwd_fused_fa2_d128_96k_impl(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    float* __restrict__ dq_f32,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p,
    uint3 tgid
) {
    constexpr uint BQ = 64u;
    constexpr uint BK = 64u;
    constexpr uint K_D_STEPS = 8u;   // 128 / 16
    constexpr uint QT_STEPS = 4u;    // 64 / 16
    constexpr uint KT_STEPS = 4u;    // 64 / 16
    constexpr float LOG2E = 1.4426950408889634f;

    const uint k_start = tgid.y * BK;
    const uint gqa = p.n_heads / p.kv_heads;
    const uint kvh = SPLIT_H ? (tgid.x / gqa) : tgid.x;
    if (k_start >= p.kv_len || (SPLIT_H ? (tgid.x >= p.n_heads) : (kvh >= p.kv_heads))) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_b_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint ldm_b_col = ((lane >> 3) & 1u) * 8u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm4_c8 = (lane >> 4) * 8u;

    const uint hd = p.head_dim;
    const ulong q_inner = static_cast<ulong>(p.n_heads) * hd;
    const ulong kv_inner = static_cast<ulong>(p.kv_heads) * hd;
    const ulong kv_head_off = static_cast<ulong>(kvh) * hd;
    const float scale_log2e = p.scale * LOG2E;

    uint q_lo_blk = p.q_len;
    uint q_hi_blk = 0u;
    const uint k_end_blk = min(p.kv_len, k_start + BK);
    for (uint kj = k_start; kj < k_end_blk; ++kj) {
        uint2 qr = tensa_sdpa_q_range(kj, p);
        q_lo_blk = min(q_lo_blk, qr.x);
        q_hi_blk = max(q_hi_blk, qr.y);
    }
    const uint q_begin = (q_lo_blk < q_hi_blk) ? ((q_lo_blk / BQ) * BQ) : q_hi_blk;
    const uint num_q_steps = (q_lo_blk < q_hi_blk) ? ((q_hi_blk - q_begin + BQ - 1u) / BQ) : 0u;
    const uint step_off = (num_q_steps > 1u) ? ((tgid.y * 7u) % num_q_steps) : 0u;

    // 98,816 B total dynamic SMEM (`96.5 KiB <= 99 KiB` SM86/SM89/SM120 opt-in SMEM):
    //   sQ[2] (32 KiB) + sDO (16 KiB) + sK (16 KiB) + sV (16 KiB) + sDS (8 KiB) +
    //   sP (8 KiB) + sLSE/sDEL (512 B).
    extern __shared__ __align__(16) ushort dyn_smem[];
    constexpr uint OFF_SQ0 = 0u;
    constexpr uint OFF_SQ1 = OFF_SQ0 + BQ * 128u;
    constexpr uint OFF_SDO = OFF_SQ1 + BQ * 128u;
    constexpr uint OFF_SK  = OFF_SDO + BQ * 128u;
    constexpr uint OFF_SV  = OFF_SK  + BK * 128u;
    constexpr uint OFF_SDS = OFF_SV  + BK * 128u;
    constexpr uint OFF_SP  = OFF_SDS + BQ * BK;
    constexpr uint OFF_LSE = OFF_SP  + BQ * BK;
    constexpr uint OFF_DEL = OFF_LSE + BQ * 2u;
    ushort* const sQ0 = dyn_smem + OFF_SQ0;
    ushort* const sQ1 = dyn_smem + OFF_SQ1;
    ushort* const sDO = dyn_smem + OFF_SDO;
    ushort* const sK  = dyn_smem + OFF_SK;
    ushort* const sV  = dyn_smem + OFF_SV;
    ushort* const sDS = dyn_smem + OFF_SDS;
    ushort* const sP  = dyn_smem + OFF_SP;
    float* const sLSE = reinterpret_cast<float*>(dyn_smem + OFF_LSE);
    float* const sDEL = reinterpret_cast<float*>(dyn_smem + OFF_DEL);

    const bool vec8_kv = ((hd & 7u) == 0u)
        && ((kv_inner & 7ull) == 0ull)
        && ((reinterpret_cast<size_t>(k + kv_head_off) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(v + kv_head_off) & 15u) == 0u);
    train_fa2_load_swz128_async<BK, 256u>(
        sK, k + kv_head_off, k_start, p.kv_len, hd, kv_inner, tid, vec8_kv);
    train_fa2_load_swz128_async<BK, 256u>(
        sV, v + kv_head_off, k_start, p.kv_len, hd, kv_inner, tid, vec8_kv);
    tensa_cp_async_commit();

    // Uniform 4x2 warp layout across all 5 GEMMs (only 96 peak accumulator regs -> 0 spill!):
    //   S / dP:  16 Q x 32 K per warp -> 16 regs
    //   dK / dV: 16 K x 64 D per warp -> 32 regs each (64 regs total)
    //   dQ:      16 Q x 64 D per warp -> 32 regs
    const uint w_m = warp_id >> 1;
    const uint w_n = warp_id & 1u;
    const uint sdp_q_base = w_m * 16u;
    const uint sdp_k_base = w_n * 32u;
    const uint dkv_k_base = w_m * 16u;
    const uint dkv_d_base = w_n * 64u;
    const uint dq_q_base  = w_m * 16u;
    const uint dq_d_base  = w_n * 64u;

    float dk_acc[8][4];
    float dv_acc[8][4];
#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        dk_acc[nt][0] = 0.0f; dk_acc[nt][1] = 0.0f; dk_acc[nt][2] = 0.0f; dk_acc[nt][3] = 0.0f;
        dv_acc[nt][0] = 0.0f; dv_acc[nt][1] = 0.0f; dv_acc[nt][2] = 0.0f; dv_acc[nt][3] = 0.0f;
    }

    tensa_cp_async_wait<0>();
    __syncthreads();

    const uint h_start = SPLIT_H ? tgid.x : (kvh * gqa);
    const uint h_end = SPLIT_H ? (tgid.x + 1u) : (h_start + gqa);
    for (uint h = h_start; h < h_end; ++h) {
        if (num_q_steps == 0u) continue;
        const ulong q_head_off = static_cast<ulong>(h) * hd;
        const bool vec8_q = ((hd & 7u) == 0u)
            && ((q_inner & 7ull) == 0ull)
            && ((reinterpret_cast<size_t>(q + q_head_off) & 15u) == 0u)
            && ((reinterpret_cast<size_t>(do_in + q_head_off) & 15u) == 0u);
        const ulong dq_bhsd_off = (static_cast<ulong>(h) * p.q_len) * hd;
        const bool vec2_dq = ((hd & 1u) == 0u)
            && ((reinterpret_cast<size_t>(dq_f32 + dq_bhsd_off) & 7u) == 0u);

        auto load_stats = [&](uint q0_t) {
            if (tid < BQ) {
                const uint gq = q0_t + tid;
                if (gq < q_hi_blk) {
                    const ulong stat_idx = static_cast<ulong>(gq) * p.n_heads + h;
                    sLSE[tid] = __ldg(lse_in + stat_idx) * LOG2E;
                    sDEL[tid] = __ldg(delta_in + stat_idx);
                } else {
                    sLSE[tid] = INFINITY;
                    sDEL[tid] = 0.0f;
                }
            }
        };

        uint q_stage = 0u;
        const uint q0_first = q_begin + step_off * BQ;
        train_fa2_load_swz128_async<BQ, 256u>(
            sQ0, q + q_head_off, q0_first, q_hi_blk, hd, q_inner, tid, vec8_q);
        train_fa2_load_swz128_async<BQ, 256u>(
            sDO, do_in + q_head_off, q0_first, q_hi_blk, hd, q_inner, tid, vec8_q);
        tensa_cp_async_commit();
        load_stats(q0_first);

        for (uint step = 0u; step < num_q_steps; ++step) {
            const uint q_step_idx = (step + step_off < num_q_steps)
                ? (step + step_off)
                : (step + step_off - num_q_steps);
            const uint q0 = q_begin + q_step_idx * BQ;
            ushort* sQ_cur = (q_stage == 0u) ? sQ0 : sQ1;
            ushort* sQ_nxt = (q_stage == 0u) ? sQ1 : sQ0;

            tensa_cp_async_wait<0>();
            __syncthreads();

            const uint nxt_q0 = (step + 1u < num_q_steps)
                ? (q_begin + (((step + 1u + step_off < num_q_steps)
                    ? (step + 1u + step_off)
                    : (step + 1u + step_off - num_q_steps)) * BQ))
                : 0u;
            if (step + 1u < num_q_steps) {
                train_fa2_load_swz128_async<BQ, 256u>(
                    sQ_nxt, q + q_head_off, nxt_q0, q_hi_blk, hd, q_inner, tid, vec8_q);
                tensa_cp_async_commit();
            }

            // GEMM 1: S[64, 64] = sQ_cur[64, 128] @ sK[64, 128]^T (4x2 warps)
            float s_acc[4][4];
#pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
            }
#pragma unroll
            for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
                const uint k_col = dk * 16u;
                uint qa[4], bf0[4], bf1[4];
                tensa_ldmatrix_x4(qa, sQ_cur + train_swz128(sdp_q_base + ldm_r16, k_col + ldm4_c8));
                tensa_ldmatrix_x4(bf0, sK + train_swz128(sdp_k_base + ldm_b_row, k_col + ldm_b_col));
                tensa_ldmatrix_x4(bf1, sK + train_swz128(sdp_k_base + 16u + ldm_b_row, k_col + ldm_b_col));
                const uint b0[2] = {bf0[0], bf0[1]};
                const uint b1[2] = {bf0[2], bf0[3]};
                const uint b2[2] = {bf1[0], bf1[1]};
                const uint b3[2] = {bf1[2], bf1[3]};
                tensa_mma_m16n8k16_bf16(s_acc[0], qa, b0, s_acc[0]);
                tensa_mma_m16n8k16_bf16(s_acc[1], qa, b1, s_acc[1]);
                tensa_mma_m16n8k16_bf16(s_acc[2], qa, b2, s_acc[2]);
                tensa_mma_m16n8k16_bf16(s_acc[3], qa, b3, s_acc[3]);
            }

            // Compute P = exp2(fmaf(S, scale_log2e, -LSE)), keep `p_pk` in regs & store sP[64, 64].
            uint p_pk[4][2];
            const bool tile_unmasked =
                (p.mask_mode == 1u && q0 >= k_start + BK && q0 + BQ <= q_hi_blk && k_start + BK <= p.kv_len)
                || (p.mask_mode == 0u && q0 + BQ <= q_hi_blk && k_start + BK <= p.kv_len);
            const uint lq0 = sdp_q_base + gid;
            const uint lq1 = lq0 + 8u;
            const float neg_l0 = -sLSE[lq0];
            const float neg_l1 = -sLSE[lq1];
            if (tile_unmasked) {
#pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    const uint lk = sdp_k_base + ni * 8u + tid4 * 2u;
                    const uint pk01 = tensa_f32x2_to_bf16x2(
                        train_fa2_exp2f(fmaf(s_acc[ni][0], scale_log2e, neg_l0)),
                        train_fa2_exp2f(fmaf(s_acc[ni][1], scale_log2e, neg_l0)));
                    const uint pk23 = tensa_f32x2_to_bf16x2(
                        train_fa2_exp2f(fmaf(s_acc[ni][2], scale_log2e, neg_l1)),
                        train_fa2_exp2f(fmaf(s_acc[ni][3], scale_log2e, neg_l1)));
                    p_pk[ni][0] = pk01;
                    p_pk[ni][1] = pk23;
                    *reinterpret_cast<uint*>(&sP[train_swz_d<64u>(lq0, lk)]) = pk01;
                    *reinterpret_cast<uint*>(&sP[train_swz_d<64u>(lq1, lk)]) = pk23;
                }
            } else {
                const uint gq0 = q0 + lq0;
                const uint gq1 = q0 + lq1;
                const uint2 kr0 = (gq0 < q_hi_blk) ? tensa_sdpa_k_range(gq0, p) : make_uint2(0u, 0u);
                const uint2 kr1 = (gq1 < q_hi_blk) ? tensa_sdpa_k_range(gq1, p) : make_uint2(0u, 0u);
                const uint k_tile_lo = k_start + sdp_k_base;
                const uint k_tile_hi = k_tile_lo + 32u;
                const bool full_valid = (k_tile_lo >= kr0.x && k_tile_hi <= kr0.y)
                    && (k_tile_lo >= kr1.x && k_tile_hi <= kr1.y);
#pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    const uint lk = sdp_k_base + ni * 8u + tid4 * 2u;
                    float p0, p1, p2, p3;
                    if (full_valid) {
                        p0 = train_fa2_exp2f(fmaf(s_acc[ni][0], scale_log2e, neg_l0));
                        p1 = train_fa2_exp2f(fmaf(s_acc[ni][1], scale_log2e, neg_l0));
                        p2 = train_fa2_exp2f(fmaf(s_acc[ni][2], scale_log2e, neg_l1));
                        p3 = train_fa2_exp2f(fmaf(s_acc[ni][3], scale_log2e, neg_l1));
                    } else {
                        const uint gk0 = k_start + lk;
                        const uint gk1 = gk0 + 1u;
                        p0 = (gk0 >= kr0.x && gk0 < kr0.y) ? train_fa2_exp2f(fmaf(s_acc[ni][0], scale_log2e, neg_l0)) : 0.0f;
                        p1 = (gk1 >= kr0.x && gk1 < kr0.y) ? train_fa2_exp2f(fmaf(s_acc[ni][1], scale_log2e, neg_l0)) : 0.0f;
                        p2 = (gk0 >= kr1.x && gk0 < kr1.y) ? train_fa2_exp2f(fmaf(s_acc[ni][2], scale_log2e, neg_l1)) : 0.0f;
                        p3 = (gk1 >= kr1.x && gk1 < kr1.y) ? train_fa2_exp2f(fmaf(s_acc[ni][3], scale_log2e, neg_l1)) : 0.0f;
                    }
                    const uint pk01 = tensa_f32x2_to_bf16x2(p0, p1);
                    const uint pk23 = tensa_f32x2_to_bf16x2(p2, p3);
                    p_pk[ni][0] = pk01;
                    p_pk[ni][1] = pk23;
                    *reinterpret_cast<uint*>(&sP[train_swz_d<64u>(lq0, lk)]) = pk01;
                    *reinterpret_cast<uint*>(&sP[train_swz_d<64u>(lq1, lk)]) = pk23;
                }
            }

            // GEMM 2: dP[64, 64] = sDO[64, 128] @ sV[64, 128]^T (4x2 warps)
#pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
            }
#pragma unroll
            for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
                const uint k_col = dk * 16u;
                uint doa[4], bf0[4], bf1[4];
                tensa_ldmatrix_x4(doa, sDO + train_swz128(sdp_q_base + ldm_r16, k_col + ldm4_c8));
                tensa_ldmatrix_x4(bf0, sV + train_swz128(sdp_k_base + ldm_b_row, k_col + ldm_b_col));
                tensa_ldmatrix_x4(bf1, sV + train_swz128(sdp_k_base + 16u + ldm_b_row, k_col + ldm_b_col));
                const uint b0[2] = {bf0[0], bf0[1]};
                const uint b1[2] = {bf0[2], bf0[3]};
                const uint b2[2] = {bf1[0], bf1[1]};
                const uint b3[2] = {bf1[2], bf1[3]};
                tensa_mma_m16n8k16_bf16(s_acc[0], doa, b0, s_acc[0]);
                tensa_mma_m16n8k16_bf16(s_acc[1], doa, b1, s_acc[1]);
                tensa_mma_m16n8k16_bf16(s_acc[2], doa, b2, s_acc[2]);
                tensa_mma_m16n8k16_bf16(s_acc[3], doa, b3, s_acc[3]);
            }

            // Compute unscaled dS = P * (dP - delta) directly from register `p_pk` into sDS[64, 64].
            const float d0 = sDEL[lq0];
            const float d1 = sDEL[lq1];
#pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                const uint lk = sdp_k_base + ni * 8u + tid4 * 2u;
                const uint pk01 = p_pk[ni][0];
                const uint pk23 = p_pk[ni][1];
                const float p0 = bf16_to_f32(static_cast<ushort>(pk01 & 0xFFFFu));
                const float p1 = bf16_to_f32(static_cast<ushort>(pk01 >> 16));
                const float p2 = bf16_to_f32(static_cast<ushort>(pk23 & 0xFFFFu));
                const float p3 = bf16_to_f32(static_cast<ushort>(pk23 >> 16));
                *reinterpret_cast<uint*>(&sDS[train_swz_d<64u>(lq0, lk)]) = tensa_f32x2_to_bf16x2(
                    p0 * (s_acc[ni][0] - d0),
                    p1 * (s_acc[ni][1] - d0));
                *reinterpret_cast<uint*>(&sDS[train_swz_d<64u>(lq1, lk)]) = tensa_f32x2_to_bf16x2(
                    p2 * (s_acc[ni][2] - d1),
                    p3 * (s_acc[ni][3] - d1));
            }

            __syncthreads();

            // GEMM 3: dV[64, 128] += sP[64, 64]^T @ sDO[64, 128] (4x2 warps, SW-pipelined ldmatrix)
#pragma unroll
            for (uint qt = 0u; qt < QT_STEPS; ++qt) {
                const uint q_sub = qt * 16u;
                uint ap[4];
                tensa_ldmatrix_x4_trans(ap, sP + train_swz_d<64u>(q_sub + ldm_b_row, dkv_k_base + ldm_b_col));
                const uint row_idx = q_sub + ldm_r16;
                uint bf_cur[4];
                tensa_ldmatrix_x4_trans(bf_cur, sDO + train_swz128(row_idx, dkv_d_base + ldm4_c8));
#pragma unroll
                for (uint nt = 0u; nt < 8u; nt += 2u) {
                    uint bf_nxt[4];
                    if (nt + 2u < 8u) {
                        tensa_ldmatrix_x4_trans(bf_nxt, sDO + train_swz128(row_idx, dkv_d_base + (nt + 2u) * 8u + ldm4_c8));
                    }
                    const uint b0[2] = {bf_cur[0], bf_cur[1]};
                    const uint b1[2] = {bf_cur[2], bf_cur[3]};
                    tensa_mma_m16n8k16_bf16(dv_acc[nt], ap, b0, dv_acc[nt]);
                    tensa_mma_m16n8k16_bf16(dv_acc[nt + 1u], ap, b1, dv_acc[nt + 1u]);
                    if (nt + 2u < 8u) {
                        bf_cur[0] = bf_nxt[0]; bf_cur[1] = bf_nxt[1];
                        bf_cur[2] = bf_nxt[2]; bf_cur[3] = bf_nxt[3];
                    }
                }
            }

            // Retire sDO/sLSE/sDEL and overlap next sDO DMA behind GEMM 4 (dQ) & GEMM 5 (dK)!
            __syncthreads();
            if (step + 1u < num_q_steps) {
                train_fa2_load_swz128_async<BQ, 256u>(
                    sDO, do_in + q_head_off, nxt_q0, q_hi_blk, hd, q_inner, tid, vec8_q);
                tensa_cp_async_commit();
                load_stats(nxt_q0);
            }

            // GEMM 4: dQ[64, 128] = sDS[64, 64] @ sK[64, 128] (4x2 warps, SW-pipelined ldmatrix)
            float dq_acc[8][4];
#pragma unroll
            for (uint nt = 0u; nt < 8u; ++nt) {
                dq_acc[nt][0] = 0.0f; dq_acc[nt][1] = 0.0f; dq_acc[nt][2] = 0.0f; dq_acc[nt][3] = 0.0f;
            }
#pragma unroll
            for (uint kt = 0u; kt < KT_STEPS; ++kt) {
                const uint k_sub = kt * 16u;
                uint ads[4];
                tensa_ldmatrix_x4(ads, sDS + train_swz_d<64u>(dq_q_base + ldm_r16, k_sub + ldm4_c8));
                uint bk_cur[4];
                tensa_ldmatrix_x4_trans(bk_cur, sK + train_swz128(k_sub + ldm_r16, dq_d_base + ldm4_c8));
#pragma unroll
                for (uint nt = 0u; nt < 8u; nt += 2u) {
                    uint bk_nxt[4];
                    if (nt + 2u < 8u) {
                        tensa_ldmatrix_x4_trans(bk_nxt, sK + train_swz128(k_sub + ldm_r16, dq_d_base + (nt + 2u) * 8u + ldm4_c8));
                    }
                    const uint b0[2] = {bk_cur[0], bk_cur[1]};
                    const uint b1[2] = {bk_cur[2], bk_cur[3]};
                    tensa_mma_m16n8k16_bf16(dq_acc[nt], ads, b0, dq_acc[nt]);
                    tensa_mma_m16n8k16_bf16(dq_acc[nt + 1u], ads, b1, dq_acc[nt + 1u]);
                    if (nt + 2u < 8u) {
                        bk_cur[0] = bk_nxt[0]; bk_cur[1] = bk_nxt[1];
                        bk_cur[2] = bk_nxt[2]; bk_cur[3] = bk_nxt[3];
                    }
                }
            }

            // Direct register -> L2 `red.global.add.v2.f32` into contiguous BHSD `[H, S, D]`!
            float* dq_base = dq_f32 + dq_bhsd_off;
            const float sc = p.scale;
            const uint gq0 = q0 + dq_q_base + gid;
            const uint gq1 = gq0 + 8u;
            if (gq0 < q_hi_blk) {
                float* dqr = dq_base + static_cast<ulong>(gq0) * hd;
#pragma unroll
                for (uint nt = 0u; nt < 8u; ++nt) {
                    const uint gd0 = dq_d_base + nt * 8u + tid4 * 2u;
                    if (vec2_dq && gd0 + 1u < hd) {
                        train_red_add_f32x2(dqr + gd0, dq_acc[nt][0] * sc, dq_acc[nt][1] * sc);
                    } else {
                        if (gd0 < hd) train_red_add_f32(dqr + gd0, dq_acc[nt][0] * sc);
                        if (gd0 + 1u < hd) train_red_add_f32(dqr + gd0 + 1u, dq_acc[nt][1] * sc);
                    }
                }
            }
            if (gq1 < q_hi_blk) {
                float* dqr = dq_base + static_cast<ulong>(gq1) * hd;
#pragma unroll
                for (uint nt = 0u; nt < 8u; ++nt) {
                    const uint gd0 = dq_d_base + nt * 8u + tid4 * 2u;
                    if (vec2_dq && gd0 + 1u < hd) {
                        train_red_add_f32x2(dqr + gd0, dq_acc[nt][2] * sc, dq_acc[nt][3] * sc);
                    } else {
                        if (gd0 < hd) train_red_add_f32(dqr + gd0, dq_acc[nt][2] * sc);
                        if (gd0 + 1u < hd) train_red_add_f32(dqr + gd0 + 1u, dq_acc[nt][3] * sc);
                    }
                }
            }

            // GEMM 5: dK[64, 128] += sDS[64, 64]^T @ sQ_cur[64, 128] (4x2 warps, SW-pipelined)
#pragma unroll
            for (uint qt = 0u; qt < QT_STEPS; ++qt) {
                const uint q_sub = qt * 16u;
                uint ads[4];
                tensa_ldmatrix_x4_trans(ads, sDS + train_swz_d<64u>(q_sub + ldm_b_row, dkv_k_base + ldm_b_col));
                const uint row_idx = q_sub + ldm_r16;
                uint bf_cur[4];
                tensa_ldmatrix_x4_trans(bf_cur, sQ_cur + train_swz128(row_idx, dkv_d_base + ldm4_c8));
#pragma unroll
                for (uint nt = 0u; nt < 8u; nt += 2u) {
                    uint bf_nxt[4];
                    if (nt + 2u < 8u) {
                        tensa_ldmatrix_x4_trans(bf_nxt, sQ_cur + train_swz128(row_idx, dkv_d_base + (nt + 2u) * 8u + ldm4_c8));
                    }
                    const uint b0[2] = {bf_cur[0], bf_cur[1]};
                    const uint b1[2] = {bf_cur[2], bf_cur[3]};
                    tensa_mma_m16n8k16_bf16(dk_acc[nt], ads, b0, dk_acc[nt]);
                    tensa_mma_m16n8k16_bf16(dk_acc[nt + 1u], ads, b1, dk_acc[nt + 1u]);
                    if (nt + 2u < 8u) {
                        bf_cur[0] = bf_nxt[0]; bf_cur[1] = bf_nxt[1];
                        bf_cur[2] = bf_nxt[2]; bf_cur[3] = bf_nxt[3];
                    }
                }
            }

            q_stage ^= 1u;
        }
        if (h + 1u < h_end) {
            __syncthreads();
        }
    }

    // Apply deferred `* p.scale` to `dk_acc` ONCE in the epilogue!
    float* dk_base = dk_f32 + kv_head_off;
    float* dv_base = dv_f32 + kv_head_off;
    const float sc_dk = p.scale;
    const bool vec2_kv = ((hd & 1u) == 0u)
        && ((reinterpret_cast<size_t>(dk_base) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(dv_base) & 7u) == 0u);
    const uint gk0 = k_start + dkv_k_base + gid;
    const uint gk1 = gk0 + 8u;
#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        const uint gd0 = dkv_d_base + nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gk0 < p.kv_len) {
            float* dkr = dk_base + static_cast<ulong>(gk0) * kv_inner;
            float* dvr = dv_base + static_cast<ulong>(gk0) * kv_inner;
            const float dk0 = dk_acc[nt][0] * sc_dk;
            const float dk1 = dk_acc[nt][1] * sc_dk;
            if constexpr (SPLIT_H) {
                if (vec2_kv && gd1 < hd) {
                    train_red_add_f32x2(dkr + gd0, dk0, dk1);
                    train_red_add_f32x2(dvr + gd0, dv_acc[nt][0], dv_acc[nt][1]);
                } else {
                    if (gd0 < hd) { train_red_add_f32(dkr + gd0, dk0); train_red_add_f32(dvr + gd0, dv_acc[nt][0]); }
                    if (gd1 < hd) { train_red_add_f32(dkr + gd1, dk1); train_red_add_f32(dvr + gd1, dv_acc[nt][1]); }
                }
            } else {
                if (gd0 < hd) {
                    dkr[gd0] = (p.accumulate_kv != 0u) ? (dkr[gd0] + dk0) : dk0;
                    dvr[gd0] = (p.accumulate_kv != 0u) ? (dvr[gd0] + dv_acc[nt][0]) : dv_acc[nt][0];
                }
                if (gd1 < hd) {
                    dkr[gd1] = (p.accumulate_kv != 0u) ? (dkr[gd1] + dk1) : dk1;
                    dvr[gd1] = (p.accumulate_kv != 0u) ? (dvr[gd1] + dv_acc[nt][1]) : dv_acc[nt][1];
                }
            }
        }
        if (gk1 < p.kv_len) {
            float* dkr = dk_base + static_cast<ulong>(gk1) * kv_inner;
            float* dvr = dv_base + static_cast<ulong>(gk1) * kv_inner;
            const float dk2 = dk_acc[nt][2] * sc_dk;
            const float dk3 = dk_acc[nt][3] * sc_dk;
            if constexpr (SPLIT_H) {
                if (vec2_kv && gd1 < hd) {
                    train_red_add_f32x2(dkr + gd0, dk2, dk3);
                    train_red_add_f32x2(dvr + gd0, dv_acc[nt][2], dv_acc[nt][3]);
                } else {
                    if (gd0 < hd) { train_red_add_f32(dkr + gd0, dk2); train_red_add_f32(dvr + gd0, dv_acc[nt][2]); }
                    if (gd1 < hd) { train_red_add_f32(dkr + gd1, dk3); train_red_add_f32(dvr + gd1, dv_acc[nt][3]); }
                }
            } else {
                if (gd0 < hd) {
                    dkr[gd0] = (p.accumulate_kv != 0u) ? (dkr[gd0] + dk2) : dk2;
                    dvr[gd0] = (p.accumulate_kv != 0u) ? (dvr[gd0] + dv_acc[nt][2]) : dv_acc[nt][2];
                }
                if (gd1 < hd) {
                    dkr[gd1] = (p.accumulate_kv != 0u) ? (dkr[gd1] + dk3) : dk3;
                    dvr[gd1] = (p.accumulate_kv != 0u) ? (dvr[gd1] + dv_acc[nt][3]) : dv_acc[nt][3];
                }
            }
        }
    }
}
#endif

TENSA_KERNEL_BOUNDS(128, 2) sdpa_fwd_causal_fa2_d128_64k_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    float* __restrict__ lse_out,
    const SdpaFwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_fwd_causal_fa2_d128_64k_impl(q, k, v, out, lse_out, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)out; (void)lse_out; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(256, 1) sdpa_bwd_fused_fa2_d128_144k_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    float* __restrict__ dq_f32,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_bwd_fused_fa2_d128_144k_impl<false>(q, k, v, do_in, lse_in, delta_in, dq_f32, dk_f32, dv_f32, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)do_in; (void)lse_in; (void)delta_in; (void)dq_f32; (void)dk_f32; (void)dv_f32; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(256, 1) sdpa_bwd_fused_fa2_d128_144k_splith_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    float* __restrict__ dq_f32,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_bwd_fused_fa2_d128_144k_impl<true>(q, k, v, do_in, lse_in, delta_in, dq_f32, dk_f32, dv_f32, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)do_in; (void)lse_in; (void)delta_in; (void)dq_f32; (void)dk_f32; (void)dv_f32; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(256, 1) sdpa_bwd_fused_fa2_d128_96k_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    float* __restrict__ dq_f32,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_bwd_fused_fa2_d128_96k_impl<false>(q, k, v, do_in, lse_in, delta_in, dq_f32, dk_f32, dv_f32, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)do_in; (void)lse_in; (void)delta_in; (void)dq_f32; (void)dk_f32; (void)dv_f32; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(256, 1) sdpa_bwd_fused_fa2_d128_96k_splith_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    float* __restrict__ dq_f32,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_bwd_fused_fa2_d128_96k_impl<true>(q, k, v, do_in, lse_in, delta_in, dq_f32, dk_f32, dv_f32, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)do_in; (void)lse_in; (void)delta_in; (void)dq_f32; (void)dk_f32; (void)dv_f32; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) sdpa_bwd_dq_fa2_d64_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ o,
    const bf16_t* __restrict__ do_in,
    bf16_t* __restrict__ dq,
    float* __restrict__ lse_buf,
    float* __restrict__ delta_out,
    const SdpaBwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_bwd_dq_fa2_impl<64u>(q, k, v, o, do_in, dq, lse_buf, delta_out, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)o; (void)do_in; (void)dq; (void)lse_buf; (void)delta_out; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_dq_fa2_d128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ o,
    const bf16_t* __restrict__ do_in,
    bf16_t* __restrict__ dq,
    float* __restrict__ lse_buf,
    float* __restrict__ delta_out,
    const SdpaBwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_bwd_dq_fa2_impl<128u>(q, k, v, o, do_in, dq, lse_buf, delta_out, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)o; (void)do_in; (void)dq; (void)lse_buf; (void)delta_out; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_dkv_fa2_d64_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_bwd_dkv_fa2_impl<64u, false>(q, k, v, do_in, lse_in, delta_in, dk_f32, dv_f32, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)do_in; (void)lse_in; (void)delta_in; (void)dk_f32; (void)dv_f32; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_dkv_fa2_d128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_bwd_dkv_fa2_impl<128u, false>(q, k, v, do_in, lse_in, delta_in, dk_f32, dv_f32, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)do_in; (void)lse_in; (void)delta_in; (void)dk_f32; (void)dv_f32; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_dkv_fa2_d64_splith_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_bwd_dkv_fa2_impl<64u, true>(q, k, v, do_in, lse_in, delta_in, dk_f32, dv_f32, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)do_in; (void)lse_in; (void)delta_in; (void)dk_f32; (void)dv_f32; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_dkv_fa2_d128_splith_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaBwdParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    train_sdpa_bwd_dkv_fa2_impl<128u, true>(q, k, v, do_in, lse_in, delta_in, dk_f32, dv_f32, p, threadgroup_position_in_grid());
#else
    (void)q; (void)k; (void)v; (void)do_in; (void)lse_in; (void)delta_in; (void)dk_f32; (void)dv_f32; (void)p;
#endif
}

// ============================================================================
// 11b. Multi-Stream Split-V Online-LSE Reduction for Apple CCE
// ============================================================================

TENSA_KERNEL_BOUNDS(256, 4) cce_lse_reduce_splits_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ split_max,
    const float* __restrict__ split_sum,
    float* __restrict__ row_max,
    float* __restrict__ row_sum,
    uint rows,
    uint split_v
) {
    const uint r = thread_position_in_grid().x;
    if (r >= rows) return;
    float mmax = -INFINITY;
    for (uint sv = 0u; sv < split_v; ++sv) {
        const float sm = __ldg(split_max + static_cast<ulong>(sv) * rows + r);
        mmax = fmaxf(mmax, sm);
    }
    float total = 0.0f;
    if (mmax > -INFINITY) {
        for (uint sv = 0u; sv < split_v; ++sv) {
            const ulong idx = static_cast<ulong>(sv) * rows + r;
            const float sm = __ldg(split_max + idx);
            const float ss = __ldg(split_sum + idx);
            if (ss > 0.0f && sm > -INFINITY) {
                total += ss * expf(sm - mmax);
            }
        }
    } else {
        mmax = 0.0f;
        total = 1.0f;
    }
    row_max[r] = mmax;
    row_sum[r] = total;
}

// 64-bit `uint2` (4 BF16s/thread) vectorized split SwiGLU forward for CUDA training.
TENSA_KERNEL_BOUNDS(256, 4) swiglu_split_vec4_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ gate_up,
    bf16_t* __restrict__ out,
    uint rows,
    uint inter
) {
    const uint3 gid = thread_position_in_grid();
    const uint c4 = gid.x;
    const uint r = gid.y;
    const uint inter4 = inter >> 2;
    if (c4 >= inter4 || r >= rows) return;
    const ulong src_base = static_cast<ulong>(r) * static_cast<ulong>(inter * 2u);
    const ulong dst_base = static_cast<ulong>(r) * static_cast<ulong>(inter);
    const uint2 gpk = __ldg(reinterpret_cast<const uint2*>(gate_up + src_base) + c4);
    const uint2 upk = __ldg(reinterpret_cast<const uint2*>(gate_up + src_base + inter) + c4);
    auto swi = [](float g, float u) -> float {
        return (g / (1.0f + __expf(-g))) * u;
    };
    const float y0 = swi(bf16_to_f32(static_cast<ushort>(gpk.x & 0xFFFFu)), bf16_to_f32(static_cast<ushort>(upk.x & 0xFFFFu)));
    const float y1 = swi(bf16_to_f32(static_cast<ushort>(gpk.x >> 16)), bf16_to_f32(static_cast<ushort>(upk.x >> 16)));
    const float y2 = swi(bf16_to_f32(static_cast<ushort>(gpk.y & 0xFFFFu)), bf16_to_f32(static_cast<ushort>(upk.y & 0xFFFFu)));
    const float y3 = swi(bf16_to_f32(static_cast<ushort>(gpk.y >> 16)), bf16_to_f32(static_cast<ushort>(upk.y >> 16)));
    uint2 res;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    res.x = tensa_f32x2_to_bf16x2(y0, y1);
    res.y = tensa_f32x2_to_bf16x2(y2, y3);
#else
    res.x = tensa_pack_bf16x2(f32_to_bf16(y0), f32_to_bf16(y1));
    res.y = tensa_pack_bf16x2(f32_to_bf16(y2), f32_to_bf16(y3));
#endif
    reinterpret_cast<uint2*>(out + dst_base)[c4] = res;
}

// 128-bit `uint4` (8 BF16s/thread) vectorized residual add for CUDA training.
TENSA_KERNEL_BOUNDS(256, 4) add_scaled_vec8_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ a,
    const bf16_t* __restrict__ b,
    bf16_t* __restrict__ dst,
    float scale,
    uint count
) {
    const uint base = thread_position_in_grid().x << 3;
    if (base >= count) return;
    if (base + 8u <= count
        && ((reinterpret_cast<unsigned long long>(a) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(b) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(dst) & 15ull) == 0ull)) {
        const uint4 av = __ldg(reinterpret_cast<const uint4*>(a + base));
        const uint4 bv = __ldg(reinterpret_cast<const uint4*>(b + base));
        auto add2 = [&](uint au, uint bu) -> uint {
            float r0 = fmaf(scale, bf16_to_f32(static_cast<ushort>(bu & 0xFFFFu)), bf16_to_f32(static_cast<ushort>(au & 0xFFFFu)));
            float r1 = fmaf(scale, bf16_to_f32(static_cast<ushort>(bu >> 16)), bf16_to_f32(static_cast<ushort>(au >> 16)));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            return tensa_f32x2_to_bf16x2(r0, r1);
#else
            return tensa_pack_bf16x2(f32_to_bf16(r0), f32_to_bf16(r1));
#endif
        };
        uint4 out;
        out.x = add2(av.x, bv.x);
        out.y = add2(av.y, bv.y);
        out.z = add2(av.z, bv.z);
        out.w = add2(av.w, bv.w);
        *reinterpret_cast<uint4*>(dst + base) = out;
    } else {
        for (uint i = base; i < min(base + 8u, count); ++i) {
            dst[i] = f32_to_bf16(fmaf(scale, bf16_to_f32(__ldg(b + i)), bf16_to_f32(__ldg(a + i))));
        }
    }
}

TENSA_KERNEL bias_add_rows_bf16(
    TENSA_GRID_PARAM,
    bf16_t* y,
    const bf16_t* bias,
    uint rows,
    uint cols
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= cols || r >= rows) return;
    const ulong idx = static_cast<ulong>(r) * cols + c;
    y[idx] = f32_to_bf16(bf16_to_f32(y[idx]) + bf16_to_f32(__ldg(bias + c)));
}

TENSA_KERNEL zero_u32(
    TENSA_GRID_PARAM,
    uint* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = 0u;
}

TENSA_KERNEL copy_rows_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* dst,
    const CopyRowsParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.cols || r >= p.rows) return;
    dst[static_cast<ulong>(p.dst_row_off + r) * p.cols + c] =
        __ldg(src + static_cast<ulong>(p.src_row_off + r) * p.cols + c);
}

TENSA_KERNEL swiglu_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* gate,
    const bf16_t* up,
    const bf16_t* dy,
    bf16_t* d_gate,
    bf16_t* d_up,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float g = bf16_to_f32(__ldg(gate + gid));
    const float u = bf16_to_f32(__ldg(up + gid));
    const float d = bf16_to_f32(__ldg(dy + gid));
    const float sig = (g >= -80.0f) ? (1.0f / (1.0f + expf(-g))) : 0.0f;
    const float silu = g * sig;
    const float dsilu = sig * (1.0f + g * (1.0f - sig));
    d_gate[gid] = f32_to_bf16(d * u * dsilu);
    d_up[gid] = f32_to_bf16(d * silu);
}

// ============================================================================
// 12. Full-Parameter Weight Gradient Kernels (M0-PR2, `clade:DES-497`)
//     Zero-atomic deterministic FP32 reductions for RMSNorm dW, Bias dB,
//     and Embedding scatter-add dTable.
// ============================================================================

struct BiasBwdParams {
    uint rows;
    uint cols;
    float beta;
    uint _pad;
};

struct EmbedBwdParams {
    uint seq_len;
    uint embed_dim;
    uint vocab_size;
    float scale;
};

TENSA_KERNEL rmsnorm_inv_rms_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    float* inv_rms_out,
    const RmsNormBwdParams p
) {
    const uint s = threadgroup_position_in_grid().y;
    if (s >= p.s) return;
    const uint tid = thread_index_in_threadgroup();
    const ulong base = static_cast<ulong>(s) * p.d;
    float sq = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float xv = bf16_to_f32(__ldg(x + base + i));
        sq = fmaf(xv, xv, sq);
    }
    __shared__ float sg_buf[8];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    float ss = simd_sum(sq);
    if (lane == 0u) sg_buf[sg] = ss;
    __syncthreads();
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms_out[s] = rsqrtf(tot / static_cast<float>(p.d) + p.eps);
        }
    }
}

TENSA_KERNEL rmsnorm_bwd_dw_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* dy,
    const float* inv_rms,
    float* dw_f32,
    const RmsNormBwdParams p
) {
    const uint j = threadgroup_position_in_grid().x;
    if (j >= p.d) return;
    const uint tid = thread_index_in_threadgroup();
    float acc = 0.0f;
    for (uint r = tid; r < p.s; r += 64u) {
        const ulong idx = static_cast<ulong>(r) * p.d + j;
        const float xv = bf16_to_f32(__ldg(x + idx));
        const float dyv = bf16_to_f32(__ldg(dy + idx));
        acc = fmaf(dyv * xv, __ldg(inv_rms + r), acc);
    }
    __shared__ float sg_buf[2];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    float ss = simd_sum(acc);
    if (lane == 0u) sg_buf[sg] = ss;
    __syncthreads();
    if (tid == 0u) {
        const float tot = sg_buf[0] + sg_buf[1];
        dw_f32[j] = (p.beta == 0.0f) ? tot : fmaf(p.beta, dw_f32[j], tot);
    }
}

TENSA_KERNEL bias_bwd_f32(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    float* db_f32,
    const BiasBwdParams p
) {
    const uint c = threadgroup_position_in_grid().x;
    if (c >= p.cols) return;
    const uint tid = thread_index_in_threadgroup();
    float acc = 0.0f;
    for (uint r = tid; r < p.rows; r += 64u) {
        acc += bf16_to_f32(__ldg(dy + static_cast<ulong>(r) * p.cols + c));
    }
    __shared__ float sg_buf[2];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    float ss = simd_sum(acc);
    if (lane == 0u) sg_buf[sg] = ss;
    __syncthreads();
    if (tid == 0u) {
        const float tot = sg_buf[0] + sg_buf[1];
        db_f32[c] = (p.beta == 0.0f) ? tot : fmaf(p.beta, db_f32[c], tot);
    }
}

TENSA_KERNEL embed_bwd_scatter_add_f32(
    TENSA_GRID_PARAM,
    const int* ids,
    const bf16_t* dy,
    float* d_table_f32,
    const EmbedBwdParams p
) {
    const uint d = thread_position_in_grid().x;
    if (d >= p.embed_dim) return;
    for (uint s = 0u; s < p.seq_len; ++s) {
        const int tid = __ldg(ids + s);
        if (tid >= 0 && static_cast<uint>(tid) < p.vocab_size) {
            const float g = bf16_to_f32(__ldg(dy + static_cast<ulong>(s) * p.embed_dim + d)) * p.scale;
            d_table_f32[static_cast<ulong>(static_cast<uint>(tid)) * p.embed_dim + d] += g;
        }
    }
}

// ============================================================================
// 11. Single-Launch Varlen `cu_seqlens` Causal GQA SDPA Forward + Backward
// ============================================================================

TENSA_KERNEL_BOUNDS(128, 4) sdpa_fwd_causal_varlen_fa2_d64_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const uint* __restrict__ cu_seqlens,
    bf16_t* __restrict__ out,
    float* __restrict__ lse_out,
    const SdpaVarlenParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const SdpaFwdParams fp = { p.total_tokens, p.total_tokens, p.n_heads, p.kv_heads, p.head_dim, 0u, p.scale, 0u };
    const uint hi_bound = (p.num_seqs > 0u) ? p.num_seqs : p.total_tokens;
    train_sdpa_fwd_causal_fa2_impl<64u, 64u, true>(
        q, k, v, out, lse_out, fp, threadgroup_position_in_grid(), cu_seqlens, hi_bound);
#else
    (void)q; (void)k; (void)v; (void)cu_seqlens; (void)out; (void)lse_out; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_fwd_causal_varlen_fa2_d128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const uint* __restrict__ cu_seqlens,
    bf16_t* __restrict__ out,
    float* __restrict__ lse_out,
    const SdpaVarlenParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const SdpaFwdParams fp = { p.total_tokens, p.total_tokens, p.n_heads, p.kv_heads, p.head_dim, 0u, p.scale, 0u };
    const uint hi_bound = (p.num_seqs > 0u) ? p.num_seqs : p.total_tokens;
    train_sdpa_fwd_causal_fa2_impl<128u, 64u, true>(
        q, k, v, out, lse_out, fp, threadgroup_position_in_grid(), cu_seqlens, hi_bound);
#else
    (void)q; (void)k; (void)v; (void)cu_seqlens; (void)out; (void)lse_out; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) sdpa_bwd_dq_varlen_fa2_d64_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ o,
    const bf16_t* __restrict__ do_in,
    const uint* __restrict__ cu_seqlens,
    bf16_t* __restrict__ dq,
    float* __restrict__ lse_buf,
    float* __restrict__ delta_out,
    const SdpaVarlenParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const SdpaBwdParams bp = { p.total_tokens, p.total_tokens, p.n_heads, p.kv_heads, p.head_dim, 1u, 0u, p.accumulate_kv, p.scale, 0u, 0u, 0u };
    const uint hi_bound = (p.num_seqs > 0u) ? p.num_seqs : p.total_tokens;
    train_sdpa_bwd_dq_fa2_impl<64u, true>(
        q, k, v, o, do_in, dq, lse_buf, delta_out, bp, threadgroup_position_in_grid(), cu_seqlens, hi_bound);
#else
    (void)q; (void)k; (void)v; (void)o; (void)do_in; (void)cu_seqlens; (void)dq; (void)lse_buf; (void)delta_out; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_dq_varlen_fa2_d128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ o,
    const bf16_t* __restrict__ do_in,
    const uint* __restrict__ cu_seqlens,
    bf16_t* __restrict__ dq,
    float* __restrict__ lse_buf,
    float* __restrict__ delta_out,
    const SdpaVarlenParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const SdpaBwdParams bp = { p.total_tokens, p.total_tokens, p.n_heads, p.kv_heads, p.head_dim, 1u, 0u, p.accumulate_kv, p.scale, 0u, 0u, 0u };
    const uint hi_bound = (p.num_seqs > 0u) ? p.num_seqs : p.total_tokens;
    train_sdpa_bwd_dq_fa2_impl<128u, true>(
        q, k, v, o, do_in, dq, lse_buf, delta_out, bp, threadgroup_position_in_grid(), cu_seqlens, hi_bound);
#else
    (void)q; (void)k; (void)v; (void)o; (void)do_in; (void)cu_seqlens; (void)dq; (void)lse_buf; (void)delta_out; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) sdpa_bwd_dq_varlen_fa2_d64_with_lse_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ o,
    const bf16_t* __restrict__ do_in,
    const uint* __restrict__ cu_seqlens,
    bf16_t* __restrict__ dq,
    float* __restrict__ lse_buf,
    float* __restrict__ delta_out,
    const SdpaVarlenParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const SdpaBwdParams bp = { p.total_tokens, p.total_tokens, p.n_heads, p.kv_heads, p.head_dim, 1u, 0u, p.accumulate_kv, p.scale, 1u, 0u, 0u };
    const uint hi_bound = (p.num_seqs > 0u) ? p.num_seqs : p.total_tokens;
    train_sdpa_bwd_dq_fa2_impl<64u, true>(
        q, k, v, o, do_in, dq, lse_buf, delta_out, bp, threadgroup_position_in_grid(), cu_seqlens, hi_bound);
#else
    (void)q; (void)k; (void)v; (void)o; (void)do_in; (void)cu_seqlens; (void)dq; (void)lse_buf; (void)delta_out; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_dq_varlen_fa2_d128_with_lse_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ o,
    const bf16_t* __restrict__ do_in,
    const uint* __restrict__ cu_seqlens,
    bf16_t* __restrict__ dq,
    float* __restrict__ lse_buf,
    float* __restrict__ delta_out,
    const SdpaVarlenParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const SdpaBwdParams bp = { p.total_tokens, p.total_tokens, p.n_heads, p.kv_heads, p.head_dim, 1u, 0u, p.accumulate_kv, p.scale, 1u, 0u, 0u };
    const uint hi_bound = (p.num_seqs > 0u) ? p.num_seqs : p.total_tokens;
    train_sdpa_bwd_dq_fa2_impl<128u, true>(
        q, k, v, o, do_in, dq, lse_buf, delta_out, bp, threadgroup_position_in_grid(), cu_seqlens, hi_bound);
#else
    (void)q; (void)k; (void)v; (void)o; (void)do_in; (void)cu_seqlens; (void)dq; (void)lse_buf; (void)delta_out; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_dkv_varlen_fa2_d64_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    const uint* __restrict__ cu_seqlens,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaVarlenParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const SdpaBwdParams bp = { p.total_tokens, p.total_tokens, p.n_heads, p.kv_heads, p.head_dim, 1u, 0u, p.accumulate_kv, p.scale, 0u, 0u, 0u };
    const uint hi_bound = (p.num_seqs > 0u) ? p.num_seqs : p.total_tokens;
    train_sdpa_bwd_dkv_fa2_impl<64u, false, true>(
        q, k, v, do_in, lse_in, delta_in, dk_f32, dv_f32, bp, threadgroup_position_in_grid(), cu_seqlens, hi_bound);
#else
    (void)q; (void)k; (void)v; (void)do_in; (void)lse_in; (void)delta_in; (void)cu_seqlens; (void)dk_f32; (void)dv_f32; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_dkv_varlen_fa2_d128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    const uint* __restrict__ cu_seqlens,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaVarlenParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const SdpaBwdParams bp = { p.total_tokens, p.total_tokens, p.n_heads, p.kv_heads, p.head_dim, 1u, 0u, p.accumulate_kv, p.scale, 0u, 0u, 0u };
    const uint hi_bound = (p.num_seqs > 0u) ? p.num_seqs : p.total_tokens;
    train_sdpa_bwd_dkv_fa2_impl<128u, false, true>(
        q, k, v, do_in, lse_in, delta_in, dk_f32, dv_f32, bp, threadgroup_position_in_grid(), cu_seqlens, hi_bound);
#else
    (void)q; (void)k; (void)v; (void)do_in; (void)lse_in; (void)delta_in; (void)cu_seqlens; (void)dk_f32; (void)dv_f32; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_dkv_varlen_fa2_d64_splith_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    const uint* __restrict__ cu_seqlens,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaVarlenParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const SdpaBwdParams bp = { p.total_tokens, p.total_tokens, p.n_heads, p.kv_heads, p.head_dim, 1u, 0u, p.accumulate_kv, p.scale, 0u, 0u, 0u };
    const uint hi_bound = (p.num_seqs > 0u) ? p.num_seqs : p.total_tokens;
    train_sdpa_bwd_dkv_fa2_impl<64u, true, true>(
        q, k, v, do_in, lse_in, delta_in, dk_f32, dv_f32, bp, threadgroup_position_in_grid(), cu_seqlens, hi_bound);
#else
    (void)q; (void)k; (void)v; (void)do_in; (void)lse_in; (void)delta_in; (void)cu_seqlens; (void)dk_f32; (void)dv_f32; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) sdpa_bwd_dkv_varlen_fa2_d128_splith_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    const bf16_t* __restrict__ do_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ delta_in,
    const uint* __restrict__ cu_seqlens,
    float* __restrict__ dk_f32,
    float* __restrict__ dv_f32,
    const SdpaVarlenParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const SdpaBwdParams bp = { p.total_tokens, p.total_tokens, p.n_heads, p.kv_heads, p.head_dim, 1u, 0u, p.accumulate_kv, p.scale, 0u, 0u, 0u };
    const uint hi_bound = (p.num_seqs > 0u) ? p.num_seqs : p.total_tokens;
    train_sdpa_bwd_dkv_fa2_impl<128u, true, true>(
        q, k, v, do_in, lse_in, delta_in, dk_f32, dv_f32, bp, threadgroup_position_in_grid(), cu_seqlens, hi_bound);
#else
    (void)q; (void)k; (void)v; (void)do_in; (void)lse_in; (void)delta_in; (void)cu_seqlens; (void)dk_f32; (void)dv_f32; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(32, 8) sdpa_fwd_causal_varlen_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const uint* cu_seqlens,
    bf16_t* out,
    float* lse_out,
    const SdpaVarlenParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint h = tgid.x;
    const uint qi = tgid.y;
    if (h >= p.n_heads || qi >= p.total_tokens) return;

    const uint kv_h = h / (p.n_heads / p.kv_heads);
    const uint hd = p.head_dim;
    const uint hi_bound = (p.num_seqs > 0u) ? p.num_seqs : p.total_tokens;
    const uint2 bnd = train_find_varlen_bounds(cu_seqlens, qi, hi_bound);
    const uint k_start = bnd.x;
    const uint k_end = qi + 1u;

    const ulong q_base = (static_cast<ulong>(qi) * p.n_heads + h) * hd;
    float q_reg[8];
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) {
        const uint d = lane + r * 32u;
        q_reg[r] = (d < hd) ? bf16_to_f32(__ldg(q + q_base + d)) : 0.0f;
        acc[r] = 0.0f;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;
    for (uint kj = k_start; kj < k_end; ++kj) {
        const ulong kv_base = (static_cast<ulong>(kj) * p.kv_heads + kv_h) * hd;
        float dot = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            const uint d = lane + r * 32u;
            if (d < hd) {
                dot = fmaf(q_reg[r], bf16_to_f32(__ldg(k + kv_base + d)), dot);
            }
        }
        const float score = simd_sum(dot) * p.scale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        const float w = expf(score - m_new);
        l_val = l_val * alpha + w;
        m_val = m_new;
        for (uint r = 0u; r < 8u; ++r) {
            const uint d = lane + r * 32u;
            if (d < hd) {
                acc[r] = fmaf(acc[r], alpha, w * bf16_to_f32(__ldg(v + kv_base + d)));
            }
        }
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    for (uint r = 0u; r < 8u; ++r) {
        const uint d = lane + r * 32u;
        if (d < hd) {
            out[q_base + d] = f32_to_bf16(acc[r] * inv_l);
        }
    }
    if (lane == 0u) {
        lse_out[static_cast<ulong>(qi) * p.n_heads + h] =
            (l_val > 0.0f) ? (m_val + logf(fmaxf(l_val, 1e-30f))) : 0.0f;
    }
}

TENSA_KERNEL_BOUNDS(32, 8) sdpa_bwd_dq_varlen_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* o,
    const bf16_t* do_in,
    const uint* cu_seqlens,
    bf16_t* dq,
    float* lse_out,
    float* delta_out,
    const SdpaVarlenParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint h = tgid.x;
    const uint qi = tgid.y;
    if (h >= p.n_heads || qi >= p.total_tokens) return;

    const uint kv_h = h / (p.n_heads / p.kv_heads);
    const uint hd = p.head_dim;
    const uint hi_bound = (p.num_seqs > 0u) ? p.num_seqs : p.total_tokens;
    const uint2 bnd = train_find_varlen_bounds(cu_seqlens, qi, hi_bound);
    const uint k_start = bnd.x;
    const uint k_end = qi + 1u;

    const ulong q_base = (static_cast<ulong>(qi) * p.n_heads + h) * hd;
    float q_reg[8];
    float do_reg[8];
    float dq_acc[8];
    float d_dot = 0.0f;
    for (uint r = 0u; r < 8u; ++r) {
        const uint d = lane + r * 32u;
        q_reg[r] = (d < hd) ? bf16_to_f32(__ldg(q + q_base + d)) : 0.0f;
        do_reg[r] = (d < hd) ? bf16_to_f32(__ldg(do_in + q_base + d)) : 0.0f;
        const float ov = (d < hd) ? bf16_to_f32(__ldg(o + q_base + d)) : 0.0f;
        d_dot = fmaf(do_reg[r], ov, d_dot);
        dq_acc[r] = 0.0f;
    }
    const float delta = simd_sum(d_dot);

    float m_val = -1e30f;
    float l_val = 0.0f;
    for (uint kj = k_start; kj < k_end; ++kj) {
        const ulong kv_base = (static_cast<ulong>(kj) * p.kv_heads + kv_h) * hd;
        float dot = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            const uint d = lane + r * 32u;
            if (d < hd) dot = fmaf(q_reg[r], bf16_to_f32(__ldg(k + kv_base + d)), dot);
        }
        const float score = simd_sum(dot) * p.scale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        l_val = l_val * alpha + expf(score - m_new);
        m_val = m_new;
    }
    const float lse = (l_val > 0.0f) ? (m_val + logf(fmaxf(l_val, 1e-30f))) : 0.0f;
    if (lane == 0u) {
        const ulong stat_idx = static_cast<ulong>(qi) * p.n_heads + h;
        lse_out[stat_idx] = lse;
        delta_out[stat_idx] = delta;
    }

    for (uint kj = k_start; kj < k_end; ++kj) {
        const ulong kv_base = (static_cast<ulong>(kj) * p.kv_heads + kv_h) * hd;
        float qk = 0.0f;
        float dp = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            const uint d = lane + r * 32u;
            if (d < hd) {
                qk = fmaf(q_reg[r], bf16_to_f32(__ldg(k + kv_base + d)), qk);
                dp = fmaf(do_reg[r], bf16_to_f32(__ldg(v + kv_base + d)), dp);
            }
        }
        const float score = simd_sum(qk) * p.scale;
        const float dp_sum = simd_sum(dp);
        const float prob = expf(score - lse);
        const float ds = prob * (dp_sum - delta) * p.scale;
        for (uint r = 0u; r < 8u; ++r) {
            const uint d = lane + r * 32u;
            if (d < hd) {
                dq_acc[r] = fmaf(ds, bf16_to_f32(__ldg(k + kv_base + d)), dq_acc[r]);
            }
        }
    }
    for (uint r = 0u; r < 8u; ++r) {
        const uint d = lane + r * 32u;
        if (d < hd) dq[q_base + d] = f32_to_bf16(dq_acc[r]);
    }
}

TENSA_KERNEL_BOUNDS(32, 8) sdpa_bwd_dkv_varlen_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* do_in,
    const float* lse_in,
    const float* delta_in,
    const uint* cu_seqlens,
    float* dk_f32,
    float* dv_f32,
    const SdpaVarlenParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint kv_h = tgid.x;
    const uint kj = tgid.y;
    if (kv_h >= p.kv_heads || kj >= p.total_tokens) return;

    const uint gqa = p.n_heads / p.kv_heads;
    const uint hd = p.head_dim;
    const uint hi_bound = (p.num_seqs > 0u) ? p.num_seqs : p.total_tokens;
    const uint2 bnd = train_find_varlen_bounds(cu_seqlens, kj, hi_bound);
    const uint q_start = kj;
    const uint q_end = bnd.y;

    const ulong kv_base = (static_cast<ulong>(kj) * p.kv_heads + kv_h) * hd;
    float k_reg[8];
    float v_reg[8];
    float dk_acc[8];
    float dv_acc[8];
    for (uint r = 0u; r < 8u; ++r) {
        const uint d = lane + r * 32u;
        k_reg[r] = (d < hd) ? bf16_to_f32(__ldg(k + kv_base + d)) : 0.0f;
        v_reg[r] = (d < hd) ? bf16_to_f32(__ldg(v + kv_base + d)) : 0.0f;
        dk_acc[r] = 0.0f;
        dv_acc[r] = 0.0f;
    }

    for (uint g = 0u; g < gqa; ++g) {
        const uint h = kv_h * gqa + g;
        for (uint qi = q_start; qi < q_end; ++qi) {
            const ulong q_base = (static_cast<ulong>(qi) * p.n_heads + h) * hd;
            float qk = 0.0f;
            float dp = 0.0f;
            for (uint r = 0u; r < 8u; ++r) {
                const uint d = lane + r * 32u;
                if (d < hd) {
                    qk = fmaf(bf16_to_f32(__ldg(q + q_base + d)), k_reg[r], qk);
                    dp = fmaf(bf16_to_f32(__ldg(do_in + q_base + d)), v_reg[r], dp);
                }
            }
            const ulong stat_idx = static_cast<ulong>(qi) * p.n_heads + h;
            const float prob = expf(simd_sum(qk) * p.scale - __ldg(lse_in + stat_idx));
            const float ds = prob * (simd_sum(dp) - __ldg(delta_in + stat_idx)) * p.scale;
            for (uint r = 0u; r < 8u; ++r) {
                const uint d = lane + r * 32u;
                if (d < hd) {
                    dk_acc[r] = fmaf(ds, bf16_to_f32(__ldg(q + q_base + d)), dk_acc[r]);
                    dv_acc[r] = fmaf(prob, bf16_to_f32(__ldg(do_in + q_base + d)), dv_acc[r]);
                }
            }
        }
    }

    for (uint r = 0u; r < 8u; ++r) {
        const uint d = lane + r * 32u;
        if (d < hd) {
            if (p.accumulate_kv != 0u) {
                dk_f32[kv_base + d] += dk_acc[r];
                dv_f32[kv_base + d] += dv_acc[r];
            } else {
                dk_f32[kv_base + d] = dk_acc[r];
                dv_f32[kv_base + d] = dv_acc[r];
            }
        }
    }
}

// ============================================================================
// 12. On-GPU Batched Top-K / Top-P Categorical Sampler (Zero Logits D2H Copy)
// ============================================================================

TENSA_KERNEL_BOUNDS(256, 1) sample_top_k_top_p_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* logits,
    const float* u_vals,
    uint* out_tokens,
    float* out_logprobs,
    float* out_entropies,
    const SampleTopKTopPParams p
) {
    const uint b = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (b >= p.batch || p.vocab == 0u) return;

    const bf16_t* row = logits + static_cast<ulong>(b) * p.vocab;
    const bool is_greedy = (p.temperature == 0.0f);
    const float inv_t = is_greedy ? 1.0f : (1.0f / p.temperature);

    __shared__ float s_val[8];
    __shared__ uint s_idx[8];
    __shared__ float s_val2[8];
    __shared__ float s_chunk[256];
    __shared__ uint s_shared_u[4];
    __shared__ float s_shared_f[6];

    float l_max = -INFINITY;
    uint l_argmax = p.vocab;
    float l_min = INFINITY;
    for (uint v = tid; v < p.vocab; v += 256u) {
        const float sc = bf16_to_f32(__ldg(row + v)) * inv_t;
        if (sc > l_max || (sc == l_max && v < l_argmax)) {
            l_max = sc;
            l_argmax = v;
        }
        if (sc < l_min) l_min = sc;
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float o_max = simd_shuffle_down(l_max, off);
        const uint o_idx = simd_shuffle_down(l_argmax, off);
        if (o_max > l_max || (o_max == l_max && o_idx < l_argmax)) {
            l_max = o_max;
            l_argmax = o_idx;
        }
    }
    const float sg_min = simd_min(l_min);
    if (lane == 0u) {
        s_val[sg] = l_max;
        s_idx[sg] = l_argmax;
        s_val2[sg] = sg_min;
    }
    __syncthreads();
    if (tid == 0u) {
        float gmax = s_val[0];
        uint gargmax = s_idx[0];
        float gmin = s_val2[0];
        for (uint i = 1u; i < 8u; ++i) {
            if (s_val[i] > gmax || (s_val[i] == gmax && s_idx[i] < gargmax)) {
                gmax = s_val[i];
                gargmax = s_idx[i];
            }
            gmin = fminf(gmin, s_val2[i]);
        }
        s_shared_f[0] = gmax;
        s_shared_f[1] = gmin;
        s_shared_u[0] = (gargmax < p.vocab) ? gargmax : 0u;
    }
    __syncthreads();
    const float global_max = s_shared_f[0];
    const float global_min = s_shared_f[1];
    const uint global_argmax = s_shared_u[0];

    float l_sum = 0.0f;
    float l_ps = 0.0f;
    for (uint v = tid; v < p.vocab; v += 256u) {
        const float d = bf16_to_f32(__ldg(row + v)) * inv_t - global_max;
        const float e = expf(d);
        l_sum += e;
        l_ps = fmaf(e, d, l_ps);
    }
    const float sg_sum = simd_sum(l_sum);
    const float sg_ps = simd_sum(l_ps);
    if (lane == 0u) {
        s_val[sg] = sg_sum;
        s_val2[sg] = sg_ps;
    }
    __syncthreads();
    if (tid == 0u) {
        float tot_sum = 0.0f;
        float tot_ps = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            tot_sum += s_val[i];
            tot_ps += s_val2[i];
        }
        const float safe_sum = fmaxf(tot_sum, 1e-30f);
        const float log_z = logf(safe_sum);
        s_shared_f[2] = safe_sum;
        s_shared_f[3] = fmaxf(log_z - tot_ps / safe_sum, 0.0f);
    }
    __syncthreads();
    const float sum_exp = s_shared_f[2];
    const float full_entropy = s_shared_f[3];

    if (is_greedy) {
        if (tid == 0u) {
            out_tokens[b] = global_argmax;
            out_logprobs[b] = -logf(sum_exp);
            out_entropies[b] = full_entropy;
        }
        return;
    }

    const bool use_topk = (p.top_k > 0u && p.top_k < p.vocab);
    const bool use_topp = (p.top_p > 0.0f && p.top_p < 1.0f);

    if (!use_topk && !use_topp) {
        const float u_clamped = fminf(fmaxf(__ldg(u_vals + b), 0.0f), 0.9999999f);
        const float target = u_clamped * sum_exp;
        float running = 0.0f;
        for (uint base = 0u; base < p.vocab; base += 256u) {
            const uint v = base + tid;
            const float w = (v < p.vocab)
                ? expf(bf16_to_f32(__ldg(row + v)) * inv_t - global_max)
                : 0.0f;
            s_chunk[tid] = w;
            const float csum = simd_sum(w);
            if (lane == 0u) s_val[sg] = csum;
            __syncthreads();
            if (tid == 0u) {
                float tot = 0.0f;
                for (uint i = 0u; i < 8u; ++i) tot += s_val[i];
                s_shared_f[4] = tot;
                if (running + tot > target || base + 256u >= p.vocab) {
                    float acc = running;
                    uint chosen = (base + 255u < p.vocab) ? (base + 255u) : (p.vocab - 1u);
                    const uint lim = (p.vocab - base < 256u) ? (p.vocab - base) : 256u;
                    for (uint j = 0u; j < lim; ++j) {
                        acc += s_chunk[j];
                        if (acc > target) {
                            chosen = base + j;
                            break;
                        }
                    }
                    out_tokens[b] = chosen;
                    const float sc = bf16_to_f32(__ldg(row + chosen)) * inv_t;
                    out_logprobs[b] = (sc - global_max) - logf(sum_exp);
                    out_entropies[b] = full_entropy;
                    s_shared_u[1] = 1u;
                } else {
                    s_shared_u[1] = 0u;
                }
            }
            __syncthreads();
            if (s_shared_u[1] != 0u) return;
            running += s_shared_f[4];
        }
        return;
    }

    float lo_k = global_min, hi_k = global_max;
    if (use_topk) {
        for (uint it = 0u; it < 28u; ++it) {
            const float mid = 0.5f * (lo_k + hi_k);
            if (mid == lo_k || mid == hi_k) break;
            uint l_cnt = 0u;
            for (uint v = tid; v < p.vocab; v += 256u) {
                if (bf16_to_f32(__ldg(row + v)) * inv_t > mid) l_cnt += 1u;
            }
            const uint sg_cnt = simd_sum(l_cnt);
            if (lane == 0u) s_idx[sg] = sg_cnt;
            __syncthreads();
            if (tid == 0u) {
                uint tot = 0u;
                for (uint i = 0u; i < 8u; ++i) tot += s_idx[i];
                s_shared_u[1] = tot;
            }
            __syncthreads();
            if (s_shared_u[1] >= p.top_k) {
                lo_k = mid;
            } else {
                hi_k = mid;
            }
        }
    }

    float lo_p = global_min, hi_p = global_max;
    const float mass_target = p.top_p * sum_exp;
    if (use_topp) {
        for (uint it = 0u; it < 28u; ++it) {
            const float mid = 0.5f * (lo_p + hi_p);
            if (mid == lo_p || mid == hi_p) break;
            float l_mass = 0.0f;
            for (uint v = tid; v < p.vocab; v += 256u) {
                const float sc = bf16_to_f32(__ldg(row + v)) * inv_t;
                if (sc > mid) l_mass += expf(sc - global_max);
            }
            const float sg_mass = simd_sum(l_mass);
            if (lane == 0u) s_val[sg] = sg_mass;
            __syncthreads();
            if (tid == 0u) {
                float tot = 0.0f;
                for (uint i = 0u; i < 8u; ++i) tot += s_val[i];
                s_shared_f[4] = tot;
            }
            __syncthreads();
            if (s_shared_f[4] >= mass_target) {
                lo_p = mid;
            } else {
                hi_p = mid;
            }
        }
    }

    float s_lo = use_topk ? lo_k : lo_p;
    float s_hi = use_topk ? hi_k : hi_p;
    if (use_topk && use_topp && hi_p > hi_k) {
        s_lo = lo_p;
        s_hi = hi_p;
    }

    uint l_strict_cnt = 0u;
    float l_strict_mass = 0.0f;
    for (uint v = tid; v < p.vocab; v += 256u) {
        const float sc = bf16_to_f32(__ldg(row + v)) * inv_t;
        if (sc > s_hi) {
            l_strict_cnt += 1u;
            l_strict_mass += expf(sc - global_max);
        }
    }
    const uint sg_scnt = simd_sum(l_strict_cnt);
    const float sg_smass = simd_sum(l_strict_mass);
    if (lane == 0u) {
        s_idx[sg] = sg_scnt;
        s_val[sg] = sg_smass;
    }
    __syncthreads();
    if (tid == 0u) {
        uint scnt = 0u;
        float smass = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            scnt += s_idx[i];
            smass += s_val[i];
        }
        const uint ties_k = use_topk ? ((p.top_k > scnt) ? (p.top_k - scnt) : 0u) : p.vocab;
        uint ties_p = p.vocab;
        if (use_topp) {
            if (smass >= mass_target) {
                ties_p = 0u;
            } else {
                const float w_cut = fmaxf(expf(s_lo - global_max), 1e-30f);
                ties_p = static_cast<uint>(ceilf((mass_target - smass) / w_cut));
                if (ties_p == 0u) ties_p = 1u;
            }
        }
        uint ties = (ties_k < ties_p) ? ties_k : ties_p;
        if (scnt == 0u && ties == 0u) ties = 1u;
        s_shared_u[2] = ties;
    }
    __syncthreads();
    const uint ties_to_keep = s_shared_u[2];

    uint ties_seen = 0u;
    float renorm_sum = 0.0f;
    float renorm_ps = 0.0f;
    for (uint base = 0u; base < p.vocab; base += 256u) {
        const uint v = base + tid;
        uint flag = 0u;
        float w = 0.0f;
        if (v < p.vocab) {
            const float sc = bf16_to_f32(__ldg(row + v)) * inv_t;
            const float d = sc - global_max;
            if (sc > s_hi) {
                flag = 2u;
                w = expf(d);
            } else if (sc >= s_lo) {
                flag = 1u;
                w = expf(d);
            }
        }
        s_chunk[tid] = (flag == 2u) ? w : ((flag == 1u) ? -w : 0.0f);
        __syncthreads();
        if (tid == 0u) {
            const uint lim = (p.vocab - base < 256u) ? (p.vocab - base) : 256u;
            float c_sum = 0.0f;
            float c_ps = 0.0f;
            for (uint j = 0u; j < lim; ++j) {
                const float val = s_chunk[j];
                if (val > 0.0f) {
                    const float sc = bf16_to_f32(__ldg(row + base + j)) * inv_t;
                    c_sum += val;
                    c_ps = fmaf(val, sc - global_max, c_ps);
                } else if (val < 0.0f && ties_seen < ties_to_keep) {
                    const float ww = -val;
                    const float sc = bf16_to_f32(__ldg(row + base + j)) * inv_t;
                    c_sum += ww;
                    c_ps = fmaf(ww, sc - global_max, c_ps);
                    ties_seen += 1u;
                }
            }
            renorm_sum += c_sum;
            renorm_ps += c_ps;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        const float safe_renorm = fmaxf(renorm_sum, 1e-30f);
        const float log_renorm = logf(safe_renorm);
        s_shared_f[4] = safe_renorm;
        s_shared_f[5] = fmaxf(log_renorm - renorm_ps / safe_renorm, 0.0f);
    }
    __syncthreads();
    const float safe_renorm = s_shared_f[4];
    const float warped_entropy = s_shared_f[5];

    if (tid == 0u) {
        const float u_clamped = fminf(fmaxf(__ldg(u_vals + b), 0.0f), 0.9999999f);
        const float target = u_clamped * safe_renorm;
        float acc = 0.0f;
        uint t_seen = 0u;
        uint chosen = global_argmax;
        for (uint v = 0u; v < p.vocab; ++v) {
            const float sc = bf16_to_f32(__ldg(row + v)) * inv_t;
            bool keep = false;
            if (sc > s_hi) {
                keep = true;
            } else if (sc >= s_lo && t_seen < ties_to_keep) {
                keep = true;
                t_seen += 1u;
            }
            if (keep) {
                chosen = v;
                acc += expf(sc - global_max);
                if (acc > target) break;
            }
        }
        const float sc_c = bf16_to_f32(__ldg(row + chosen)) * inv_t;
        out_tokens[b] = chosen;
        out_logprobs[b] = (sc_c - global_max) - logf(safe_renorm);
        out_entropies[b] = warped_entropy;
    }
}
