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
            if (p._pad == 0u) target_logit[r] = 0.0f;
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

    // Single-pass register-cached path: for `chunk_v <= 8 * blockDim.x` (e.g. `cv <= 1024` at
    // 128 threads or `cv <= 2048` at 256 threads), load each `uint4` (8 BF16s) ONCE into
    // registers, reduce tile max, and compute `ex2.approx` directly from registers with ZERO
    // second L2/HBM read!
    if (vec8 && p.softcap <= 0.0f && (p.chunk_v >> 3) <= nthreads) {
        const uint cv8 = p.chunk_v >> 3;
        const uint4* z8 = reinterpret_cast<const uint4*>(z_tile + base);
        float f0 = -1e30f, f1 = -1e30f, f2 = -1e30f, f3 = -1e30f;
        float f4 = -1e30f, f5 = -1e30f, f6 = -1e30f, f7 = -1e30f;
        float lmax = -1e30f;
        const bool active = tid < cv8;
        if (active) {
            const uint4 pk = __ldg(z8 + tid);
            f0 = bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu));
            f1 = bf16_to_f32(static_cast<ushort>(pk.x >> 16));
            f2 = bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu));
            f3 = bf16_to_f32(static_cast<ushort>(pk.y >> 16));
            f4 = bf16_to_f32(static_cast<ushort>(pk.z & 0xFFFFu));
            f5 = bf16_to_f32(static_cast<ushort>(pk.z >> 16));
            f6 = bf16_to_f32(static_cast<ushort>(pk.w & 0xFFFFu));
            f7 = bf16_to_f32(static_cast<ushort>(pk.w >> 16));
            lmax = fmaxf(
                fmaxf(fmaxf(f0, f1), fmaxf(f2, f3)),
                fmaxf(fmaxf(f4, f5), fmaxf(f6, f7))
            ) * inv_t;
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
        if (active) {
            lsum = tensa_fast_exp2f(fmaf(f0, inv_t_log2e, -tm_log2e))
                 + tensa_fast_exp2f(fmaf(f1, inv_t_log2e, -tm_log2e))
                 + tensa_fast_exp2f(fmaf(f2, inv_t_log2e, -tm_log2e))
                 + tensa_fast_exp2f(fmaf(f3, inv_t_log2e, -tm_log2e))
                 + tensa_fast_exp2f(fmaf(f4, inv_t_log2e, -tm_log2e))
                 + tensa_fast_exp2f(fmaf(f5, inv_t_log2e, -tm_log2e))
                 + tensa_fast_exp2f(fmaf(f6, inv_t_log2e, -tm_log2e))
                 + tensa_fast_exp2f(fmaf(f7, inv_t_log2e, -tm_log2e));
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
    if (vec8 && p.softcap <= 0.0f) {
        const uint cv8 = p.chunk_v >> 3;
        const uint4* z8 = reinterpret_cast<const uint4*>(z_tile + base);
        for (uint j = tid; j < cv8; j += nthreads) {
            const uint4 pk = __ldg(z8 + j);
            lsum += tensa_fast_exp2f(fmaf(bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu)), inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(bf16_to_f32(static_cast<ushort>(pk.x >> 16)), inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu)), inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(bf16_to_f32(static_cast<ushort>(pk.y >> 16)), inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(bf16_to_f32(static_cast<ushort>(pk.z & 0xFFFFu)), inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(bf16_to_f32(static_cast<ushort>(pk.z >> 16)), inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(bf16_to_f32(static_cast<ushort>(pk.w & 0xFFFFu)), inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(bf16_to_f32(static_cast<ushort>(pk.w >> 16)), inv_t_log2e, -tm_log2e));
        }
    } else if (vec4 && p.softcap <= 0.0f) {
        const uint cv4 = p.chunk_v >> 2;
        const uint2* z4 = reinterpret_cast<const uint2*>(z_tile + base);
        for (uint j = tid; j < cv4; j += nthreads) {
            uint2 pk = __ldg(z4 + j);
            lsum += tensa_fast_exp2f(fmaf(bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu)), inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(bf16_to_f32(static_cast<ushort>(pk.x >> 16)), inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu)), inv_t_log2e, -tm_log2e));
            lsum += tensa_fast_exp2f(fmaf(bf16_to_f32(static_cast<ushort>(pk.y >> 16)), inv_t_log2e, -tm_log2e));
        }
    } else {
        for (uint j = tid; j < p.chunk_v; j += nthreads) {
            float s = tensa_apply_softcap(bf16_to_f32(__ldg(z_tile + base + j)), p.softcap) * inv_t;
            lsum += __expf(s - tm);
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
    loss_out[r] = (p.mode == 1u) ? (rw * lp) : (rw * (-lp));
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
        const float coeff = sign * __ldg(row_weights + r) * inv_t;
        const float lse_r = __ldg(lse + r);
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
                    const float d0 = coeff * tensa_fast_exp2f(fmaf(z0, inv_t_log2e, neg_lse_log2e));
                    const float d1 = coeff * tensa_fast_exp2f(fmaf(z1, inv_t_log2e, neg_lse_log2e));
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
                const float d0 = coeff * (tensa_fast_exp2f(fmaf(z0, inv_t_log2e, neg_lse_log2e)) - ((v0 + off == target) ? 1.0f : 0.0f));
                const float d1 = coeff * (tensa_fast_exp2f(fmaf(z1, inv_t_log2e, neg_lse_log2e)) - ((v0 + off + 1u == target) ? 1.0f : 0.0f));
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
            const float d0 = coeff * (__expf(tensa_apply_softcap(z0, p.softcap) * inv_t - lse_r) - ((v0 + off == target) ? 1.0f : 0.0f)) * tensa_softcap_deriv(z0, p.softcap);
            const float d1 = coeff * (__expf(tensa_apply_softcap(z1, p.softcap) * inv_t - lse_r) - ((v0 + off + 1u == target) ? 1.0f : 0.0f)) * tensa_softcap_deriv(z1, p.softcap);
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
        const float coeff = sign * __ldg(row_weights + r) * inv_t;
        const float lse_r = __ldg(lse + r);
        const uint2 pk = z4[j4];
        const float z0 = bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu));
        const float z1 = bf16_to_f32(static_cast<ushort>(pk.x >> 16));
        const float z2 = bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu));
        const float z3 = bf16_to_f32(static_cast<ushort>(pk.y >> 16));
        const uint v0 = p.v_offset + j0;
        float d0, d1, d2, d3;
        if (p.softcap <= 0.0f) {
            d0 = coeff * (__expf(z0 * inv_t - lse_r) - ((v0 + 0u == target) ? 1.0f : 0.0f));
            d1 = coeff * (__expf(z1 * inv_t - lse_r) - ((v0 + 1u == target) ? 1.0f : 0.0f));
            d2 = coeff * (__expf(z2 * inv_t - lse_r) - ((v0 + 2u == target) ? 1.0f : 0.0f));
            d3 = coeff * (__expf(z3 * inv_t - lse_r) - ((v0 + 3u == target) ? 1.0f : 0.0f));
        } else {
            d0 = coeff * (__expf(tensa_apply_softcap(z0, p.softcap) * inv_t - lse_r) - ((v0 + 0u == target) ? 1.0f : 0.0f)) * tensa_softcap_deriv(z0, p.softcap);
            d1 = coeff * (__expf(tensa_apply_softcap(z1, p.softcap) * inv_t - lse_r) - ((v0 + 1u == target) ? 1.0f : 0.0f)) * tensa_softcap_deriv(z1, p.softcap);
            d2 = coeff * (__expf(tensa_apply_softcap(z2, p.softcap) * inv_t - lse_r) - ((v0 + 2u == target) ? 1.0f : 0.0f)) * tensa_softcap_deriv(z2, p.softcap);
            d3 = coeff * (__expf(tensa_apply_softcap(z3, p.softcap) * inv_t - lse_r) - ((v0 + 3u == target) ? 1.0f : 0.0f)) * tensa_softcap_deriv(z3, p.softcap);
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
    const float prob = __expf(s - __ldg(lse + r));
    const float ind = ((p.v_offset + j) == target) ? 1.0f : 0.0f;
    const float sign = (p.mode == 1u) ? -1.0f : 1.0f;
    const float d_z = sign * __ldg(row_weights + r) * (prob - ind) * inv_t * tensa_softcap_deriv(z_raw, p.softcap);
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
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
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

// SM80+ BF16 Tensor Core Causal GQA FlashAttention-2 Forward + LSE
// (`BQ=64, BK=64, 4 warps = 128 threads`, `cp.async` pipelined K/V + `ldmatrix` + `m16n8k16`).
template <uint MAX_D, uint BK>
static __device__ __forceinline__ void train_sdpa_fwd_causal_fa2_impl(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    float* __restrict__ lse_out,
    SdpaFwdParams p,
    uint3 tgid
) {
    constexpr uint BQ = 64u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint N_TILES = BK / 8u;
    constexpr uint K_STEPS = BK / 16u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;

    const uint h = tgid.x;
    // Reverse Q-block schedule so the longest causal blocks launch first (eliminating tail-wave
    // imbalance on 188-SM Blackwell).
    const uint num_q_blocks = (p.q_len + BQ - 1u) / BQ;
    if (h >= p.n_heads || tgid.y >= num_q_blocks) return;
    const uint q_start = (num_q_blocks - 1u - tgid.y) * BQ;
    if (q_start >= p.q_len) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;

    const uint kv_h = h / (p.n_heads / p.kv_heads);
    const uint hd = p.head_dim;
    const ulong q_inner = static_cast<ulong>(p.n_heads) * hd;
    const ulong kv_inner = static_cast<ulong>(p.kv_heads) * hd;
    const ulong q_head_off = static_cast<ulong>(h) * hd;
    const ulong kv_head_off = static_cast<ulong>(kv_h) * hd;
    const float scale_log2e = p.scale * LOG2E;

    const uint wq_base = q_start + warp_id * 16u;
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

    __shared__ __align__(16) ushort sK[BK * D_PAD];
    __shared__ __align__(16) ushort sV[BK * D_PAD];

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

    const uint q_hi = min(p.q_len, q_start + BQ) - 1u;
    const uint k_end = min(p.kv_len, p.q_pos_offset + q_hi + 1u);
    const uint k_lim0 = min(p.kv_len, p.q_pos_offset + gr0 + 1u);
    const uint k_lim1 = min(p.kv_len, p.q_pos_offset + gr1 + 1u);

    if (k_end > 0u) {
        train_fa2_load_tile_async<BK, MAX_D, D_PAD, 128u>(
            sK, k + kv_head_off, 0u, k_end, hd, kv_inner, tid, vec8_kv);
        tensa_cp_async_commit();
    }

    for (uint k0 = 0u; k0 < k_end; k0 += BK) {
        train_fa2_load_tile_async<BK, MAX_D, D_PAD, 128u>(
            sV, v + kv_head_off, k0, k_end, hd, kv_inner, tid, vec8_kv);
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
            const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                uint bf[2];
                tensa_ldmatrix_x2(bf, sK + (ni * 8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(s_acc[ni], q_frag[dk], bf, s_acc[ni]);
            }
        }

        const bool full_causal = (k0 + BK <= k_lim0) && (k0 + BK <= k_lim1);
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
                s_acc[ni][0] = (c0 < k_lim0) ? (s_acc[ni][0] * scale_log2e) : -INFINITY;
                s_acc[ni][1] = (c1 < k_lim0) ? (s_acc[ni][1] * scale_log2e) : -INFINITY;
                s_acc[ni][2] = (c0 < k_lim1) ? (s_acc[ni][2] * scale_log2e) : -INFINITY;
                s_acc[ni][3] = (c1 < k_lim1) ? (s_acc[ni][3] * scale_log2e) : -INFINITY;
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
        const float alpha0 = (m0 > -INFINITY && m0_new > -INFINITY) ? train_fa2_exp2f(m0 - m0_new) : 0.0f;
        const float alpha1 = (m1 > -INFINITY && m1_new > -INFINITY) ? train_fa2_exp2f(m1 - m1_new) : 0.0f;
        if (k0 > 0u && (alpha0 < 1.0f || alpha1 < 1.0f)) {
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1;
                o_acc[nt][3] *= alpha1;
            }
        }
        l0 *= alpha0;
        l1 *= alpha1;

        uint p_frag[K_STEPS][4];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint n0 = kt * 2u;
            const uint n1 = n0 + 1u;
            const float p00 = (m0_new > -INFINITY && s_acc[n0][0] > -INFINITY) ? train_fa2_exp2f(s_acc[n0][0] - m0_new) : 0.0f;
            const float p01 = (m0_new > -INFINITY && s_acc[n0][1] > -INFINITY) ? train_fa2_exp2f(s_acc[n0][1] - m0_new) : 0.0f;
            const float p10 = (m1_new > -INFINITY && s_acc[n0][2] > -INFINITY) ? train_fa2_exp2f(s_acc[n0][2] - m1_new) : 0.0f;
            const float p11 = (m1_new > -INFINITY && s_acc[n0][3] > -INFINITY) ? train_fa2_exp2f(s_acc[n0][3] - m1_new) : 0.0f;
            const float q00 = (m0_new > -INFINITY && s_acc[n1][0] > -INFINITY) ? train_fa2_exp2f(s_acc[n1][0] - m0_new) : 0.0f;
            const float q01 = (m0_new > -INFINITY && s_acc[n1][1] > -INFINITY) ? train_fa2_exp2f(s_acc[n1][1] - m0_new) : 0.0f;
            const float q10 = (m1_new > -INFINITY && s_acc[n1][2] > -INFINITY) ? train_fa2_exp2f(s_acc[n1][2] - m1_new) : 0.0f;
            const float q11 = (m1_new > -INFINITY && s_acc[n1][3] > -INFINITY) ? train_fa2_exp2f(s_acc[n1][3] - m1_new) : 0.0f;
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
        if (k0 + BK < k_end) {
            train_fa2_load_tile_async<BK, MAX_D, D_PAD, 128u>(
                sK, k + kv_head_off, k0 + BK, k_end, hd, kv_inner, tid, vec8_kv);
            tensa_cp_async_commit();
        }

#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint v_row = kt * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                uint bf[2];
                tensa_ldmatrix_x2_trans(bf, sV + v_row * D_PAD + nt * 8u);
                tensa_mma_m16n8k16_bf16(o_acc[nt], p_frag[kt], bf, o_acc[nt]);
            }
        }
        if (k0 + BK < k_end) {
            __syncthreads();
        }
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
template <uint MAX_D>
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
    uint3 tgid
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
    for (uint qi = q_start; qi < q_end_blk; ++qi) {
        uint2 kr = tensa_sdpa_k_range(qi, p);
        k_lo_blk = min(k_lo_blk, kr.x);
        k_hi_blk = max(k_hi_blk, kr.y);
    }
    const uint k_begin = (k_lo_blk < k_hi_blk) ? ((k_lo_blk / BK) * BK) : 0u;

    const uint2 kr0 = (gr0 < p.q_len) ? tensa_sdpa_k_range(gr0, p) : make_uint2(0u, 0u);
    const uint2 kr1 = (gr1 < p.q_len) ? tensa_sdpa_k_range(gr1, p) : make_uint2(0u, 0u);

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
            l0 *= (m0 > -INFINITY && m0_new > -INFINITY) ? train_fa2_exp2f(m0 - m0_new) : 0.0f;
            l1 *= (m1 > -INFINITY && m1_new > -INFINITY) ? train_fa2_exp2f(m1 - m1_new) : 0.0f;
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
template <uint MAX_D, bool SPLIT_H>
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
    uint3 tgid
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
    const uint q_begin = (q_lo_blk < q_hi_blk) ? ((q_lo_blk / BQ) * BQ) : 0u;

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
// SM80+ Single-Pass 5-GEMM FlashAttention-2 SDPA Backward (dQ + dK + dV in ONE pass!
// `BK=64, BQ=32`, 4 warps = 128 threads, `38.75 KiB` SMEM = 2 CTAs/SM, ZERO register spill).
// Eliminates redundant Q@K^T, dO@V^T, exp2f, and Q/K/V/dO HBM reads from the 2-pass backward
// (`7 GEMMs -> 5 GEMMs`) AND overlaps next-tile `sDO`/`sQ` `cp.async` DMA directly behind `dQ = sDS @ sK`
// with only 2 `__syncthreads()` per `q0` tile!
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
    constexpr uint BK_PAD = BK + 8u;  // 72 ushorts = 144 B (16B aligned, bank-conflict free)
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint DQ_D_TILES = D_TILES / 2u;  // 2x2 warp partition for dQ[32, MAX_D]
    constexpr uint N_TILES = BQ / 8u;
    constexpr uint K_STEPS = BQ / 16u;
    constexpr uint DQ_K_STEPS = BK / 16u;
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
    const uint q_begin = (q_lo_blk < q_hi_blk) ? ((q_lo_blk / BQ) * BQ) : 0u;
    const uint num_q_steps = (q_begin < q_hi_blk) ? ((q_hi_blk - q_begin + BQ - 1u) / BQ) : 0u;
    // Stagger starting Q-tile across K-blocks in ALL modes (including Causal!) so concurrent
    // K-blocks on the same head never march in lockstep over the same `dq_f32` L2 cache lines.
    const uint step_off = (num_q_steps > 1u) ? ((tgid.y * 7u) % num_q_steps) : 0u;

    // 39,680 B total SMEM for d128 (<= 48 KiB -> 2 CTAs/SM on SM80/SM89/SM90/SM120!).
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

            float dp_acc[N_TILES][4];
            float s_acc[N_TILES][4];
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                dp_acc[ni][0] = 0.0f; dp_acc[ni][1] = 0.0f; dp_acc[ni][2] = 0.0f; dp_acc[ni][3] = 0.0f;
                s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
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

                const uint ds0 = tensa_f32x2_to_bf16x2(p00 * (dp_acc[n0][0] - d00), p01 * (dp_acc[n0][1] - d01));
                const uint ds1 = tensa_f32x2_to_bf16x2(p10 * (dp_acc[n0][2] - d00), p11 * (dp_acc[n0][3] - d01));
                const uint ds2 = tensa_f32x2_to_bf16x2(q00 * (dp_acc[n1][0] - d10), q01 * (dp_acc[n1][1] - d11));
                const uint ds3 = tensa_f32x2_to_bf16x2(q10 * (dp_acc[n1][2] - d10), q11 * (dp_acc[n1][3] - d11));
                ds_frag[kt][0] = ds0;
                ds_frag[kt][1] = ds1;
                ds_frag[kt][2] = ds2;
                ds_frag[kt][3] = ds3;

                // Publish transposed dS[q_local, k_local] into SMEM using warp-shuffle 32-bit
                // packed stores (halving SMEM writes from 16 -> 8 and eliminating 2-way bank
                // conflicts: all 32 lanes hit 32 distinct banks because `BK_PAD/2 = 36 ≡ 4 mod 32`).
                auto store_ds_pair = [&](uint ds_val, uint row0, uint row1, uint k_loc) {
                    const uint peer_ds = __shfl_xor_sync(0xFFFFFFFFu, ds_val, 4);
                    const bool is_odd = (gid & 1u) != 0u;
                    const uint k_even = k_loc & ~1u;
                    const uint row = is_odd ? row1 : row0;
                    const uint packed = is_odd
                        ? ((peer_ds >> 16) | (ds_val & 0xFFFF0000u))
                        : ((ds_val & 0xFFFFu) | ((peer_ds & 0xFFFFu) << 16));
                    *reinterpret_cast<uint*>(&sDS[row * BK_PAD + k_even]) = packed;
                };
                store_ds_pair(ds0, lq00, lq01, k0_loc);
                store_ds_pair(ds1, lq00, lq01, k1_loc);
                store_ds_pair(ds2, lq10, lq11, k0_loc);
                store_ds_pair(ds3, lq10, lq11, k1_loc);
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

            // Publish sDS across all 4 warps AND ensure sDO/sQ/sLSE/sDEL are completely consumed.
            __syncthreads();

            // Overlap NEXT tile's sDO/sQ cp.async DMA + sLSE/sDEL load behind dQ = sDS @ sK!
            if (step + 1u < num_q_steps) {
                const uint nxt_idx = (step + 1u + step_off < num_q_steps)
                    ? (step + 1u + step_off)
                    : (step + 1u + step_off - num_q_steps);
                prefetch_q_tile(q_begin + nxt_idx * BQ);
            }

            // Fused 5th GEMM: dQ_tile[32, MAX_D] = sDS[32, 64] @ sK[64, MAX_D] (2x2 warp partition).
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
                for (uint nt = 0u; nt < DQ_D_TILES; ++nt) {
                    uint b_k[2];
                    tensa_ldmatrix_x2_trans(b_k, sK + (k_sub + ldm_r16) * D_PAD + dq_d_base + nt * 8u);
                    tensa_mma_m16n8k16_bf16(dq_acc[nt], a_ds, b_k, dq_acc[nt]);
                }
            }

            const uint dq_gq0 = q0 + dq_q_base + gid;
            const uint dq_gq1 = dq_gq0 + 8u;
            float* dq_base = dq_f32 + q_head_off;
            const bool vec2_dq = ((hd & 1u) == 0u) && ((reinterpret_cast<size_t>(dq_base) & 7u) == 0u);
#pragma unroll
            for (uint nt = 0u; nt < DQ_D_TILES; ++nt) {
                const uint gd0 = dq_d_base + nt * 8u + tid4 * 2u;
                const uint gd1 = gd0 + 1u;
                if (dq_gq0 < q_hi_blk) {
                    float* dqr = dq_base + static_cast<ulong>(dq_gq0) * q_inner;
                    if (vec2_dq && gd1 < hd) {
                        train_red_add_f32x2(dqr + gd0, dq_acc[nt][0] * p.scale, dq_acc[nt][1] * p.scale);
                    } else {
                        if (gd0 < hd) train_red_add_f32(dqr + gd0, dq_acc[nt][0] * p.scale);
                        if (gd1 < hd) train_red_add_f32(dqr + gd1, dq_acc[nt][1] * p.scale);
                    }
                }
                if (dq_gq1 < q_hi_blk) {
                    float* dqr = dq_base + static_cast<ulong>(dq_gq1) * q_inner;
                    if (vec2_dq && gd1 < hd) {
                        train_red_add_f32x2(dqr + gd0, dq_acc[nt][2] * p.scale, dq_acc[nt][3] * p.scale);
                    } else {
                        if (gd0 < hd) train_red_add_f32(dqr + gd0, dq_acc[nt][2] * p.scale);
                        if (gd1 < hd) train_red_add_f32(dqr + gd1, dq_acc[nt][3] * p.scale);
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
                    train_red_add_f32x2(dkr + gd0, dk_acc[nt][0] * p.scale, dk_acc[nt][1] * p.scale);
                    train_red_add_f32x2(dvr + gd0, dv_acc[nt][0], dv_acc[nt][1]);
                } else {
                    if (gd0 < hd) { train_red_add_f32(dkr + gd0, dk_acc[nt][0] * p.scale); train_red_add_f32(dvr + gd0, dv_acc[nt][0]); }
                    if (gd1 < hd) { train_red_add_f32(dkr + gd1, dk_acc[nt][1] * p.scale); train_red_add_f32(dvr + gd1, dv_acc[nt][1]); }
                }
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
                if (vec2_kv && gd1 < hd) {
                    train_red_add_f32x2(dkr + gd0, dk_acc[nt][2] * p.scale, dk_acc[nt][3] * p.scale);
                    train_red_add_f32x2(dvr + gd0, dv_acc[nt][2], dv_acc[nt][3]);
                } else {
                    if (gd0 < hd) { train_red_add_f32(dkr + gd0, dk_acc[nt][2] * p.scale); train_red_add_f32(dvr + gd0, dv_acc[nt][2]); }
                    if (gd1 < hd) { train_red_add_f32(dkr + gd1, dk_acc[nt][3] * p.scale); train_red_add_f32(dvr + gd1, dv_acc[nt][3]); }
                }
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
#endif

// Fused pre-pass for single-pass 5-GEMM FA2 backward: computes `delta[q, h] = sum_d(O * dO)`,
// zeroes `dq_f32[q, h, d]`, and (when `p._pad1 != 0`) zeroes `dk_f32` and `dv_f32` in the same
// coalesced memory sweep (eliminating two separate `zero_u32` kernel launches!).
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
    const bf16_t* orow = o + off;
    const bf16_t* dorow = do_in + off;
    float* dqrow = dq_f32 + off;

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
// 11b. Multi-Stream Split-V Online-LSE Reduction & SM80+ Fused Tensor Core
//      Pass-1 Online-LSE for Apple CCE + Top-K KL Distillation
// ============================================================================

struct CceFusedLseParams {
    uint rows;
    uint vocab;
    uint hidden_dim;
    uint v_per_split;
    float inv_t;
    uint v_offset;
    uint mode_flags;
    float grad_t_mult;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Shared `BM=64, BN=128, BK=64` zero-padding XOR-swizzled double-buffered Tensor Core GEMM tile
// (`49,152 B = 48.0 KiB` static SMEM -> 2 CTAs/SM on SM120, 128-byte coalesced cache-line loads,
// zero bank conflicts, 4 warps = 128 threads -> 32x64 output per warp).
static __device__ __forceinline__ void train_cce_gemm_bm64_bn128_bk64_tile(
    ushort (*sH)[64u * 64u],
    ushort (*sW)[128u * 64u],
    const bf16_t* __restrict__ hidden,
    const bf16_t* __restrict__ lm_head_w,
    uint m_start,
    uint n_start,
    uint rows,
    uint n_end,
    uint d,
    uint tid,
    uint wm_base,
    uint wn_base,
    uint ldm_r16,
    uint ldm_c8_a,
    uint ldm_r8,
    uint ldm_sub,
    bool vec8_h,
    bool vec8_w,
    float acc[2][8][4]
) {
    constexpr uint BK = 64u;
    const uint k_iters = d >> 6; // Host guarantees `d >= 64 && (d % 64) == 0`

#pragma unroll
    for (uint mt = 0u; mt < 2u; ++mt) {
#pragma unroll
        for (uint nt = 0u; nt < 8u; ++nt) {
            acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
    }

    auto load_stage = [&](uint stage, uint k_off) {
        ushort* sh_s = sH[stage];
        ushort* sw_s = sW[stage];
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint idx = tid + i * 128u;
            const uint row = idx >> 3;
            const uint col8 = idx & 7u;
            const uint swz = col8 ^ (row & 7u);
            ushort* dst = sh_s + row * BK + (swz << 3);
            const uint gr = m_start + row;
            if (gr < rows) {
                const bf16_t* src = hidden + static_cast<ulong>(gr) * d + k_off + (col8 << 3);
                if (vec8_h) {
                    tensa_cp_async_16(dst, src);
                } else {
#pragma unroll
                    for (uint e = 0u; e < 8u; ++e) dst[e] = __ldg(src + e);
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint idx = tid + i * 128u;
            const uint row = idx >> 3;
            const uint col8 = idx & 7u;
            const uint swz = col8 ^ (row & 7u);
            ushort* dst = sw_s + row * BK + (swz << 3);
            const uint gn = n_start + row;
            if (gn < n_end) {
                const bf16_t* src = lm_head_w + static_cast<ulong>(gn) * d + k_off + (col8 << 3);
                if (vec8_w) {
                    tensa_cp_async_16(dst, src);
                } else {
#pragma unroll
                    for (uint e = 0u; e < 8u; ++e) dst[e] = __ldg(src + e);
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        tensa_cp_async_commit();
    };

    const uint ra0 = wm_base + ldm_r16;
    const uint ra1 = wm_base + 16u + ldm_r16;
    const uint ra0_sw = ra0 & 7u;
    const uint ra1_sw = ra1 & 7u;

    load_stage(0u, 0u);
    for (uint ki = 0u; ki < k_iters; ++ki) {
        const uint cur = ki & 1u;
        const uint nxt = cur ^ 1u;
        tensa_cp_async_wait<0>();
        __syncthreads();
        if (ki + 1u < k_iters) {
            load_stage(nxt, (ki + 1u) * BK);
        }
        const ushort* sh_cur = sH[cur];
        const ushort* sw_cur = sW[cur];
#pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            const uint c8_a = (ks << 1) | ldm_c8_a;
            const uint c8_b = (ks << 1) | ldm_sub;
            uint af0[4], af1[4];
            tensa_ldmatrix_x4(af0, sh_cur + ra0 * BK + ((c8_a ^ ra0_sw) << 3));
            tensa_ldmatrix_x4(af1, sh_cur + ra1 * BK + ((c8_a ^ ra1_sw) << 3));
#pragma unroll
            for (uint nt = 0u; nt < 8u; ++nt) {
                const uint rb = wn_base + nt * 8u + ldm_r8;
                uint bf[2];
                tensa_ldmatrix_x2(bf, sw_cur + rb * BK + ((c8_b ^ (rb & 7u)) << 3));
                tensa_mma_m16n8k16_bf16(acc[0][nt], af0, bf, acc[0][nt]);
                tensa_mma_m16n8k16_bf16(acc[1][nt], af1, bf, acc[1][nt]);
            }
        }
    }
}
#endif

// Exact FP32 target logit dot product `target_logit[r] = dot(H[r], W[targets[r]]) * inv_t`
// paired with `cce_fused_lse_fwd_tc_bf16` (~4 us for S=1024, D=2048).
TENSA_KERNEL_BOUNDS(256, 4) cce_target_logit_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ hidden,
    const bf16_t* __restrict__ lm_head_w,
    const uint* __restrict__ targets,
    float* __restrict__ target_logit,
    const CceFusedLseParams p
) {
    const uint r = threadgroup_position_in_grid().y;
    if (r >= p.rows) return;
    const uint tid = thread_index_in_threadgroup();
    const uint tgt = __ldg(targets + r);
    if (tgt == 0xFFFFFFFFu || tgt >= p.vocab) {
        if (tid == 0u) target_logit[r] = 0.0f;
        return;
    }
    const bf16_t* hrow = hidden + static_cast<ulong>(r) * p.hidden_dim;
    const bf16_t* wrow = lm_head_w + static_cast<ulong>(tgt) * p.hidden_dim;
    float acc = 0.0f;
    if (((p.hidden_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(hrow) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(wrow) & 15u) == 0u)) {
        const uint d8 = p.hidden_dim >> 3;
        const uint4* h8 = reinterpret_cast<const uint4*>(hrow);
        const uint4* w8 = reinterpret_cast<const uint4*>(wrow);
        for (uint j = tid; j < d8; j += 256u) {
            const uint4 hv = __ldg(h8 + j);
            const uint4 wv = __ldg(w8 + j);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(hv.x & 0xFFFFu)), bf16_to_f32(static_cast<ushort>(wv.x & 0xFFFFu)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(hv.x >> 16)), bf16_to_f32(static_cast<ushort>(wv.x >> 16)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(hv.y & 0xFFFFu)), bf16_to_f32(static_cast<ushort>(wv.y & 0xFFFFu)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(hv.y >> 16)), bf16_to_f32(static_cast<ushort>(wv.y >> 16)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(hv.z & 0xFFFFu)), bf16_to_f32(static_cast<ushort>(wv.z & 0xFFFFu)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(hv.z >> 16)), bf16_to_f32(static_cast<ushort>(wv.z >> 16)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(hv.w & 0xFFFFu)), bf16_to_f32(static_cast<ushort>(wv.w & 0xFFFFu)), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(hv.w >> 16)), bf16_to_f32(static_cast<ushort>(wv.w >> 16)), acc);
        }
    } else {
        for (uint j = tid; j < p.hidden_dim; j += 256u) {
            acc = fmaf(bf16_to_f32(__ldg(hrow + j)), bf16_to_f32(__ldg(wrow + j)), acc);
        }
    }
    __shared__ float sg_buf[8];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const float ss = simd_sum(acc);
    if (lane == 0u) sg_buf[sg] = ss;
    __syncthreads();
    if (sg == 0u) {
        const float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) {
            target_logit[r] = tot * p.inv_t;
        }
    }
}

// Single-launch SM80+ Tensor Core (`BM=64, BN=128, BK=64` XOR-swizzled 128B-coalesced) fused
// Pass-1 online-LSE kernel for Apple CCE & Top-K KL Distillation.
TENSA_KERNEL_BOUNDS(128, 2) cce_fused_lse_fwd_tc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ hidden,
    const bf16_t* __restrict__ lm_head_w,
    float* __restrict__ split_max,
    float* __restrict__ split_sum,
    const CceFusedLseParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint BM = 64u;
    constexpr uint BN = 128u;
    constexpr uint BK = 64u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint sv = tgid.x;
    const uint m_start = tgid.y * BM;
    const uint v_begin = sv * p.v_per_split;
    if (m_start >= p.rows || v_begin >= p.vocab) return;
    const uint v_end = min(p.vocab, v_begin + p.v_per_split);

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint warp_m = warp_id >> 1;   // 0..1 (2 warps along M -> 32 rows/warp)
    const uint warp_n = warp_id & 1u;   // 0..1 (2 warps along N -> 64 cols/warp)
    const uint wm_base = warp_m * 32u;
    const uint wn_base = warp_n * 64u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm_c8_a = lane >> 4;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;

    const uint d = p.hidden_dim;
    const float inv_t = p.inv_t;
    const float inv_t_log2e = inv_t * LOG2E;
    const bool vec8_h = ((reinterpret_cast<size_t>(hidden) & 15u) == 0u);
    const bool vec8_w = ((reinterpret_cast<size_t>(lm_head_w) & 15u) == 0u);

    // Exact 49,152 B (48.0 KiB) static SMEM -> 2 CTAs/SM on SM120.
    __shared__ __align__(16) ushort sH[2][BM * BK];
    __shared__ __align__(16) ushort sW[2][BN * BK];

    float run_max[2][2];
    float run_sum[2][2];
#pragma unroll
    for (uint mt = 0u; mt < 2u; ++mt) {
        run_max[mt][0] = -INFINITY; run_max[mt][1] = -INFINITY;
        run_sum[mt][0] = 0.0f;      run_sum[mt][1] = 0.0f;
    }

    for (uint n_start = v_begin; n_start < v_end; n_start += BN) {
        float acc[2][8][4];
        train_cce_gemm_bm64_bn128_bk64_tile(
            sH, sW, hidden, lm_head_w, m_start, n_start, p.rows, v_end, d,
            tid, wm_base, wn_base, ldm_r16, ldm_c8_a, ldm_r8, ldm_sub,
            vec8_h, vec8_w, acc
        );

        const bool full_n = (n_start + wn_base + 64u) <= v_end;
#pragma unroll
        for (uint mt = 0u; mt < 2u; ++mt) {
            float m0 = -INFINITY;
            float m1 = -INFINITY;
            if (full_n) {
#pragma unroll
                for (uint nt = 0u; nt < 8u; ++nt) {
                    m0 = fmaxf(m0, fmaxf(acc[mt][nt][0], acc[mt][nt][1]));
                    m1 = fmaxf(m1, fmaxf(acc[mt][nt][2], acc[mt][nt][3]));
                }
                m0 *= inv_t;
                m1 *= inv_t;
            } else {
#pragma unroll
                for (uint nt = 0u; nt < 8u; ++nt) {
                    const uint c0 = n_start + wn_base + nt * 8u + tid4 * 2u;
                    if (c0 < v_end) {
                        m0 = fmaxf(m0, acc[mt][nt][0] * inv_t);
                        m1 = fmaxf(m1, acc[mt][nt][2] * inv_t);
                    }
                    if (c0 + 1u < v_end) {
                        m0 = fmaxf(m0, acc[mt][nt][1] * inv_t);
                        m1 = fmaxf(m1, acc[mt][nt][3] * inv_t);
                    }
                }
            }
            m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 1));
            m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 1));
            m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 2));

            float s0 = 0.0f;
            float s1 = 0.0f;
            const float m0_l2 = m0 * LOG2E;
            const float m1_l2 = m1 * LOG2E;
            if (full_n) {
#pragma unroll
                for (uint nt = 0u; nt < 8u; ++nt) {
                    s0 += tensa_fast_exp2f(fmaf(acc[mt][nt][0], inv_t_log2e, -m0_l2));
                    s0 += tensa_fast_exp2f(fmaf(acc[mt][nt][1], inv_t_log2e, -m0_l2));
                    s1 += tensa_fast_exp2f(fmaf(acc[mt][nt][2], inv_t_log2e, -m1_l2));
                    s1 += tensa_fast_exp2f(fmaf(acc[mt][nt][3], inv_t_log2e, -m1_l2));
                }
            } else if (m0 > -INFINITY) {
#pragma unroll
                for (uint nt = 0u; nt < 8u; ++nt) {
                    const uint c0 = n_start + wn_base + nt * 8u + tid4 * 2u;
                    if (c0 < v_end) {
                        s0 += tensa_fast_exp2f(fmaf(acc[mt][nt][0], inv_t_log2e, -m0_l2));
                        s1 += tensa_fast_exp2f(fmaf(acc[mt][nt][2], inv_t_log2e, -m1_l2));
                    }
                    if (c0 + 1u < v_end) {
                        s0 += tensa_fast_exp2f(fmaf(acc[mt][nt][1], inv_t_log2e, -m0_l2));
                        s1 += tensa_fast_exp2f(fmaf(acc[mt][nt][3], inv_t_log2e, -m1_l2));
                    }
                }
            }
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);

            if (m0 > -INFINITY) {
                const float pm = run_max[mt][0];
                const float nm = fmaxf(pm, m0);
                run_sum[mt][0] = ((pm > -INFINITY) ? (run_sum[mt][0] * expf(pm - nm)) : 0.0f)
                    + s0 * expf(m0 - nm);
                run_max[mt][0] = nm;
            }
            if (m1 > -INFINITY) {
                const float pm = run_max[mt][1];
                const float nm = fmaxf(pm, m1);
                run_sum[mt][1] = ((pm > -INFINITY) ? (run_sum[mt][1] * expf(pm - nm)) : 0.0f)
                    + s1 * expf(m1 - nm);
                run_max[mt][1] = nm;
            }
        }
        if (n_start + BN < v_end) {
            __syncthreads();
        }
    }

    // Reuse `sH[0]` (dead after the V-loop) for final 2-warp merge (`64 * 4 = 256` floats = 1 KiB).
    __syncthreads();
    float* sM = reinterpret_cast<float*>(sH[0]);
    float* sS = sM + BM * 2u;
    if (tid4 == 0u) {
#pragma unroll
        for (uint mt = 0u; mt < 2u; ++mt) {
            const uint lr0 = wm_base + mt * 16u + gid;
            const uint lr1 = lr0 + 8u;
            sM[lr0 * 2u + warp_n] = run_max[mt][0];
            sS[lr0 * 2u + warp_n] = run_sum[mt][0];
            sM[lr1 * 2u + warp_n] = run_max[mt][1];
            sS[lr1 * 2u + warp_n] = run_sum[mt][1];
        }
    }
    __syncthreads();

    if (warp_n == 0u && tid4 == 0u) {
        const ulong split_off = static_cast<ulong>(sv) * p.rows;
#pragma unroll
        for (uint mt = 0u; mt < 2u; ++mt) {
            const uint lr0 = wm_base + mt * 16u + gid;
            const uint lr1 = lr0 + 8u;
            const uint gr0 = m_start + lr0;
            const uint gr1 = m_start + lr1;
            if (gr0 < p.rows) {
                const float m_a = sM[lr0 * 2u];
                const float s_a = sS[lr0 * 2u];
                const float m_b = sM[lr0 * 2u + 1u];
                const float s_b = sS[lr0 * 2u + 1u];
                const float nm = fmaxf(m_a, m_b);
                float ns = 0.0f;
                if (nm > -INFINITY) {
                    if (m_a > -INFINITY) ns += s_a * expf(m_a - nm);
                    if (m_b > -INFINITY) ns += s_b * expf(m_b - nm);
                }
                split_max[split_off + gr0] = nm;
                split_sum[split_off + gr0] = ns;
            }
            if (gr1 < p.rows) {
                const float m_a = sM[lr1 * 2u];
                const float s_a = sS[lr1 * 2u];
                const float m_b = sM[lr1 * 2u + 1u];
                const float s_b = sS[lr1 * 2u + 1u];
                const float nm = fmaxf(m_a, m_b);
                float ns = 0.0f;
                if (nm > -INFINITY) {
                    if (m_a > -INFINITY) ns += s_a * expf(m_a - nm);
                    if (m_b > -INFINITY) ns += s_b * expf(m_b - nm);
                }
                split_max[split_off + gr1] = nm;
                split_sum[split_off + gr1] = ns;
            }
        }
    }
#endif
}

// Fused Pass-2 Tensor Core `Z = H @ W_tile^T` + `dlogits` epilogue (`softcap <= 0`):
// computes logits in FP32 registers and writes `dZ` directly to `z_tile[rows, chunk_v]` in ONE
// kernel launch, eliminating the separate `dlogits` kernel + barrier + full `z_tile` read/write!
// `mode_flags`: 0 = CCE CrossEntropy, 1 = CCE Linear, 2 = Distill dense base (`rw * grad_t_mult * mass`).
TENSA_KERNEL_BOUNDS(128, 2) cce_fused_dlogits_tile_tc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ hidden,
    const bf16_t* __restrict__ w_tile,
    const float* __restrict__ lse,
    const uint* __restrict__ targets,
    const float* __restrict__ row_weights,
    const float* __restrict__ mass_acc,
    bf16_t* __restrict__ z_tile,
    const CceFusedLseParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint BM = 64u;
    constexpr uint BN = 128u;
    constexpr uint BK = 64u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint chunk_v = p.vocab;
    const uint n_start = tgid.x * BN;
    const uint m_start = tgid.y * BM;
    if (m_start >= p.rows || n_start >= chunk_v) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint warp_m = warp_id >> 1;
    const uint warp_n = warp_id & 1u;
    const uint wm_base = warp_m * 32u;
    const uint wn_base = warp_n * 64u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm_c8_a = lane >> 4;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;

    const uint d = p.hidden_dim;
    const bool vec8_h = ((reinterpret_cast<size_t>(hidden) & 15u) == 0u);
    const bool vec8_w = ((reinterpret_cast<size_t>(w_tile) & 15u) == 0u);

    __shared__ __align__(16) ushort sH[2][BM * BK];
    __shared__ __align__(16) ushort sW[2][BN * BK];

    float acc[2][8][4];
    train_cce_gemm_bm64_bn128_bk64_tile(
        sH, sW, hidden, w_tile, m_start, n_start, p.rows, chunk_v, d,
        tid, wm_base, wn_base, ldm_r16, ldm_c8_a, ldm_r8, ldm_sub,
        vec8_h, vec8_w, acc
    );

    const float inv_t = p.inv_t;
    const float inv_t_log2e = inv_t * LOG2E;
    const bool is_distill = (p.mode_flags == 2u);
    const float cce_sign = (p.mode_flags == 1u) ? -1.0f : 1.0f;

#pragma unroll
    for (uint mt = 0u; mt < 2u; ++mt) {
        const uint gr0 = m_start + wm_base + mt * 16u + gid;
        const uint gr1 = gr0 + 8u;

        if (gr0 < p.rows) {
            const float rw = __ldg(row_weights + gr0);
            const float lse_r = __ldg(lse + gr0);
            const float neg_lse_l2 = -lse_r * LOG2E;
            const uint tgt = is_distill ? 0xFFFFFFFFu : __ldg(targets + gr0);
            const float mass = is_distill ? __ldg(mass_acc + gr0) : 1.0f;
            const bool zero_row = is_distill ? (rw == 0.0f || mass <= 0.0f) : (tgt == 0xFFFFFFFFu);
            const float coeff = is_distill ? (rw * p.grad_t_mult * mass) : (cce_sign * rw * inv_t);
            const bool has_tgt = !is_distill && !zero_row
                && (tgt >= p.v_offset + n_start + wn_base)
                && (tgt < p.v_offset + n_start + wn_base + 64u);
            bf16_t* zrow = z_tile + static_cast<ulong>(gr0) * chunk_v;
#pragma unroll
            for (uint nt = 0u; nt < 8u; ++nt) {
                const uint lc0 = n_start + wn_base + nt * 8u + tid4 * 2u;
                if (lc0 + 1u < chunk_v) {
                    uint pk = 0u;
                    if (!zero_row) {
                        float d0 = tensa_fast_exp2f(fmaf(acc[mt][nt][0], inv_t_log2e, neg_lse_l2));
                        float d1 = tensa_fast_exp2f(fmaf(acc[mt][nt][1], inv_t_log2e, neg_lse_l2));
                        if (has_tgt) {
                            const uint gv0 = p.v_offset + lc0;
                            if (gv0 == tgt) d0 -= 1.0f;
                            if (gv0 + 1u == tgt) d1 -= 1.0f;
                        }
                        pk = tensa_f32x2_to_bf16x2(coeff * d0, coeff * d1);
                    }
                    *reinterpret_cast<uint*>(zrow + lc0) = pk;
                } else if (lc0 < chunk_v) {
                    float d0 = 0.0f;
                    if (!zero_row) {
                        d0 = tensa_fast_exp2f(fmaf(acc[mt][nt][0], inv_t_log2e, neg_lse_l2));
                        if (has_tgt && (p.v_offset + lc0 == tgt)) d0 -= 1.0f;
                        d0 *= coeff;
                    }
                    zrow[lc0] = f32_to_bf16(d0);
                }
            }
        }

        if (gr1 < p.rows) {
            const float rw = __ldg(row_weights + gr1);
            const float lse_r = __ldg(lse + gr1);
            const float neg_lse_l2 = -lse_r * LOG2E;
            const uint tgt = is_distill ? 0xFFFFFFFFu : __ldg(targets + gr1);
            const float mass = is_distill ? __ldg(mass_acc + gr1) : 1.0f;
            const bool zero_row = is_distill ? (rw == 0.0f || mass <= 0.0f) : (tgt == 0xFFFFFFFFu);
            const float coeff = is_distill ? (rw * p.grad_t_mult * mass) : (cce_sign * rw * inv_t);
            const bool has_tgt = !is_distill && !zero_row
                && (tgt >= p.v_offset + n_start + wn_base)
                && (tgt < p.v_offset + n_start + wn_base + 64u);
            bf16_t* zrow = z_tile + static_cast<ulong>(gr1) * chunk_v;
#pragma unroll
            for (uint nt = 0u; nt < 8u; ++nt) {
                const uint lc0 = n_start + wn_base + nt * 8u + tid4 * 2u;
                if (lc0 + 1u < chunk_v) {
                    uint pk = 0u;
                    if (!zero_row) {
                        float d0 = tensa_fast_exp2f(fmaf(acc[mt][nt][2], inv_t_log2e, neg_lse_l2));
                        float d1 = tensa_fast_exp2f(fmaf(acc[mt][nt][3], inv_t_log2e, neg_lse_l2));
                        if (has_tgt) {
                            const uint gv0 = p.v_offset + lc0;
                            if (gv0 == tgt) d0 -= 1.0f;
                            if (gv0 + 1u == tgt) d1 -= 1.0f;
                        }
                        pk = tensa_f32x2_to_bf16x2(coeff * d0, coeff * d1);
                    }
                    *reinterpret_cast<uint*>(zrow + lc0) = pk;
                } else if (lc0 < chunk_v) {
                    float d0 = 0.0f;
                    if (!zero_row) {
                        d0 = tensa_fast_exp2f(fmaf(acc[mt][nt][2], inv_t_log2e, neg_lse_l2));
                        if (has_tgt && (p.v_offset + lc0 == tgt)) d0 -= 1.0f;
                        d0 *= coeff;
                    }
                    zrow[lc0] = f32_to_bf16(d0);
                }
            }
        }
    }
#endif
}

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
