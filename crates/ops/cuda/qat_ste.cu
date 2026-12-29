// GPU-first Group-Wise Straight-Through Estimator (STE) QAT CUDA kernels for `tensa-ops`
// (`clade:DES-545` §2.3 #1, D2; `clade:PLAN-125` PR-1.1).
//
// 1:1 ABI and bit-exact mathematical parity with `crates/core/src/quant.rs:536-590`,
// `crates/ops/src/cpu_qat.rs`, and `crates/ops/shaders/qat_ste.metal`.
// Vectorized 128-bit `float4`/`uint4` STE backward for full G4 HBM bandwidth utilization.

#include "common.cuh"

struct GroupQatParams {
    uint num_groups;
    uint group_size;
    uint bits;
    uint scheme;
    uint write_mask;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct QatSteBwdParams {
    uint count;
    uint apply_mask;
    uint _pad0;
    uint _pad1;
};

static __device__ __forceinline__ void qat_compute_group_params(
    float w_min,
    float w_max,
    uint bits,
    uint scheme,
    float& step,
    float& offset,
    float& inv_step,
    float& q_lo,
    float& q_hi
) {
    constexpr float QAT_SCALE_EPS = 1e-7f;
    if (scheme == 0u) {
        float n_bins = static_cast<float>((1u << bits) - 1u);
        bool min_is_edge = fabsf(w_min) > fabsf(w_max);
        float mag = fmaxf(__fdiv_rn(w_max - w_min, n_bins), QAT_SCALE_EPS);
        float raw_scale = min_is_edge ? mag : -mag;
        float edge = min_is_edge ? w_min : w_max;
        float q0 = roundf(__fdiv_rn(edge, raw_scale));
        float scale_f = (q0 == 0.0f) ? raw_scale : __fdiv_rn(edge, q0);
        float bias_f = (q0 == 0.0f) ? 0.0f : edge;
        step = bf16_to_f32(f32_to_bf16(scale_f));
        offset = bf16_to_f32(f32_to_bf16(bias_f));
        inv_step = (fabsf(step) > 0.0f) ? __fdiv_rn(1.0f, step) : 0.0f;
        q_lo = 0.0f;
        q_hi = n_bins;
    } else {
        uint qmax_u = ((1u << (bits - 1u)) - 1u);
        if (qmax_u < 1u) {
            qmax_u = 1u;
        }
        float qmax = static_cast<float>(qmax_u);
        float amax = fmaxf(fabsf(w_min), fabsf(w_max));
        step = fmaxf(__fdiv_rn(amax, qmax), QAT_SCALE_EPS);
        offset = 0.0f;
        inv_step = __fdiv_rn(1.0f, step);
        q_lo = -qmax;
        q_hi = qmax;
    }
}

TENSA_KERNEL_BOUNDS(256, 4) fake_quantize_group_ste_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint* __restrict__ clip_mask,
    const GroupQatParams p
) {
    const uint tg_id = threadgroup_position_in_grid().x;
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint group_id = (tg_id << 3) + sg;
    if (group_id >= p.num_groups) {
        return;
    }
    const uint gs = p.group_size;
    const uint words_per_group = gs >> 5;
    const unsigned long long base = static_cast<unsigned long long>(group_id) * gs;

    float vals[4];
    float local_min = INFINITY;
    float local_max = -INFINITY;
#pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        if (w < words_per_group) {
            float v = __ldg(src + base + (w << 5) + lane);
            vals[w] = v;
            local_min = fminf(local_min, v);
            local_max = fmaxf(local_max, v);
        }
    }

    float g_min = simd_min_f32(local_min);
    float g_max = simd_max_f32(local_max);

    float step, offset, inv_step, q_lo, q_hi;
    qat_compute_group_params(g_min, g_max, p.bits, p.scheme, step, offset, inv_step, q_lo, q_hi);

    const unsigned long long mask_base = static_cast<unsigned long long>(group_id) * words_per_group;
#pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        if (w < words_per_group) {
            float v = vals[w];
            float q_raw = roundf((v - offset) * inv_step);
            bool in_range = (q_raw >= q_lo) && (q_raw <= q_hi);
            float q = isnan(q_raw) ? q_raw : fminf(fmaxf(q_raw, q_lo), q_hi);
            dst[base + (w << 5) + lane] = fmaf(step, q, offset);
            if (p.write_mask != 0u) {
                uint mask_word = __ballot_sync(TENSA_FULL_MASK, in_range);
                if (lane == 0u) {
                    clip_mask[mask_base + w] = mask_word;
                }
            }
        }
    }
}

static __device__ __forceinline__ uint qat_spread16(uint x) {
    x &= 0x0000FFFFu;
    x = (x | (x << 8)) & 0x00FF00FFu;
    x = (x | (x << 4)) & 0x0F0F0F0Fu;
    x = (x | (x << 2)) & 0x33333333u;
    x = (x | (x << 1)) & 0x55555555u;
    return x;
}

TENSA_KERNEL_BOUNDS(256, 4) fake_quantize_group_ste_fwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ src,
    bf16_t* __restrict__ dst,
    uint* __restrict__ clip_mask,
    const GroupQatParams p
) {
    const uint tg_id = threadgroup_position_in_grid().x;
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    // Fast 8-lane sub-warp path (`p._pad0 == 1`, `gs == 64`, 4 groups/warp = 32 groups/CTA):
    // 1x 128-bit `uint4` load (8 BF16s) + 1x 128-bit `uint4` store per lane, 3-step sub-warp
    // min/max shuffle, and 1x `qat_compute_group_params` per 8 lanes (32x less division overhead).
    if (p._pad0 == 1u) {
        const uint sub_id = lane >> 3;     // 0..3 within warp
        const uint sub_lane = lane & 7u;   // 0..7 within 8-lane sub-warp
        const uint group_id = (tg_id << 5) + (sg << 2) + sub_id;
        if (group_id >= p.num_groups) {
            return;
        }
        const unsigned long long base = static_cast<unsigned long long>(group_id) * 64ull;
        const bool vec8_ok = ((reinterpret_cast<unsigned long long>(src) & 15ull) == 0ull)
            && ((reinterpret_cast<unsigned long long>(dst) & 15ull) == 0ull);
        float v[8];
        if (vec8_ok) {
            const uint4 pk = __ldg(reinterpret_cast<const uint4*>(src + base) + sub_lane);
            v[0] = bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu));
            v[1] = bf16_to_f32(static_cast<ushort>(pk.x >> 16));
            v[2] = bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu));
            v[3] = bf16_to_f32(static_cast<ushort>(pk.y >> 16));
            v[4] = bf16_to_f32(static_cast<ushort>(pk.z & 0xFFFFu));
            v[5] = bf16_to_f32(static_cast<ushort>(pk.z >> 16));
            v[6] = bf16_to_f32(static_cast<ushort>(pk.w & 0xFFFFu));
            v[7] = bf16_to_f32(static_cast<ushort>(pk.w >> 16));
        } else {
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                v[i] = bf16_to_f32(__ldg(src + base + (sub_lane << 3) + i));
            }
        }
        float lmin = fminf(fminf(fminf(v[0], v[1]), fminf(v[2], v[3])),
                           fminf(fminf(v[4], v[5]), fminf(v[6], v[7])));
        float lmax = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                           fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
        lmin = fminf(lmin, __shfl_xor_sync(TENSA_FULL_MASK, lmin, 4));
        lmin = fminf(lmin, __shfl_xor_sync(TENSA_FULL_MASK, lmin, 2));
        lmin = fminf(lmin, __shfl_xor_sync(TENSA_FULL_MASK, lmin, 1));
        lmax = fmaxf(lmax, __shfl_xor_sync(TENSA_FULL_MASK, lmax, 4));
        lmax = fmaxf(lmax, __shfl_xor_sync(TENSA_FULL_MASK, lmax, 2));
        lmax = fmaxf(lmax, __shfl_xor_sync(TENSA_FULL_MASK, lmax, 1));

        float step = 0.0f, offset = 0.0f, inv_step = 0.0f, q_lo = 0.0f, q_hi = 0.0f;
        if (sub_lane == 0u) {
            qat_compute_group_params(lmin, lmax, p.bits, p.scheme, step, offset, inv_step, q_lo, q_hi);
        }
        const int leader = static_cast<int>(sub_id << 3);
        step = __shfl_sync(TENSA_FULL_MASK, step, leader);
        offset = __shfl_sync(TENSA_FULL_MASK, offset, leader);
        inv_step = __shfl_sync(TENSA_FULL_MASK, inv_step, leader);
        q_lo = __shfl_sync(TENSA_FULL_MASK, q_lo, leader);
        q_hi = __shfl_sync(TENSA_FULL_MASK, q_hi, leader);

        float r[8];
        uint m8 = 0u;
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float q_raw = roundf((v[i] - offset) * inv_step);
            bool in_r = (q_raw >= q_lo) && (q_raw <= q_hi);
            m8 |= (in_r ? (1u << i) : 0u);
            float q = isnan(q_raw) ? q_raw : fminf(fmaxf(q_raw, q_lo), q_hi);
            r[i] = fmaf(step, q, offset);
        }
        if (vec8_ok) {
            uint4 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            out.x = tensa_f32x2_to_bf16x2(r[0], r[1]);
            out.y = tensa_f32x2_to_bf16x2(r[2], r[3]);
            out.z = tensa_f32x2_to_bf16x2(r[4], r[5]);
            out.w = tensa_f32x2_to_bf16x2(r[6], r[7]);
#else
            out.x = tensa_pack_bf16x2(f32_to_bf16(r[0]), f32_to_bf16(r[1]));
            out.y = tensa_pack_bf16x2(f32_to_bf16(r[2]), f32_to_bf16(r[3]));
            out.z = tensa_pack_bf16x2(f32_to_bf16(r[4]), f32_to_bf16(r[5]));
            out.w = tensa_pack_bf16x2(f32_to_bf16(r[6]), f32_to_bf16(r[7]));
#endif
            reinterpret_cast<uint4*>(dst + base)[sub_lane] = out;
        } else {
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                dst[base + (sub_lane << 3) + i] = f32_to_bf16(r[i]);
            }
        }
        if (p.write_mask != 0u) {
            // Pack 4 consecutive lanes' 8-bit masks into 32-bit `mask_word`:
            // sub_lane 0 -> word0 (bits 0..31), sub_lane 4 -> word1 (bits 32..63).
            const uint b1 = __shfl_down_sync(TENSA_FULL_MASK, m8, 1);
            const uint b2 = __shfl_down_sync(TENSA_FULL_MASK, m8, 2);
            const uint b3 = __shfl_down_sync(TENSA_FULL_MASK, m8, 3);
            if ((sub_lane & 3u) == 0u) {
                const uint word = m8 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                clip_mask[static_cast<unsigned long long>(group_id) * 2ull + (sub_lane >> 2)] = word;
            }
        }
        return;
    }

    const uint group_id = (tg_id << 3) + sg;
    if (group_id >= p.num_groups) {
        return;
    }
    const uint gs = p.group_size;
    const uint words_per_group = gs >> 5;
    const unsigned long long base = static_cast<unsigned long long>(group_id) * gs;
    const unsigned long long mask_base = static_cast<unsigned long long>(group_id) * words_per_group;

    // Fast 32-bit `uint` (2x BF16) coalesced 128-byte warp load/store path for gs in {64, 128}.
    const bool vec2_ok = (gs == 64u || gs == 128u)
        && ((reinterpret_cast<unsigned long long>(src + base) & 3ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(dst + base) & 3ull) == 0ull);
    if (vec2_ok) {
        const uint pairs = gs >> 6; // 1 for gs=64, 2 for gs=128
        const uint* __restrict__ src2 = reinterpret_cast<const uint*>(src + base);
        uint* __restrict__ dst2 = reinterpret_cast<uint*>(dst + base);
        float v_lo[2], v_hi[2];
        float local_min = INFINITY;
        float local_max = -INFINITY;
#pragma unroll
        for (uint k = 0u; k < 2u; ++k) {
            if (k < pairs) {
                uint pk = __ldg(src2 + (k << 5) + lane);
                float a = bf16_to_f32(static_cast<ushort>(pk & 0xFFFFu));
                float b = bf16_to_f32(static_cast<ushort>(pk >> 16));
                v_lo[k] = a;
                v_hi[k] = b;
                local_min = fminf(local_min, fminf(a, b));
                local_max = fmaxf(local_max, fmaxf(a, b));
            }
        }
        float g_min = simd_min_f32(local_min);
        float g_max = simd_max_f32(local_max);

        float step, offset, inv_step, q_lo, q_hi;
        qat_compute_group_params(g_min, g_max, p.bits, p.scheme, step, offset, inv_step, q_lo, q_hi);

#pragma unroll
        for (uint k = 0u; k < 2u; ++k) {
            if (k < pairs) {
                float q_raw0 = roundf((v_lo[k] - offset) * inv_step);
                float q_raw1 = roundf((v_hi[k] - offset) * inv_step);
                bool in0 = (q_raw0 >= q_lo) && (q_raw0 <= q_hi);
                bool in1 = (q_raw1 >= q_lo) && (q_raw1 <= q_hi);
                float q0 = isnan(q_raw0) ? q_raw0 : fminf(fmaxf(q_raw0, q_lo), q_hi);
                float q1 = isnan(q_raw1) ? q_raw1 : fminf(fmaxf(q_raw1, q_lo), q_hi);
                float r0 = fmaf(step, q0, offset);
                float r1 = fmaf(step, q1, offset);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                dst2[(k << 5) + lane] = tensa_f32x2_to_bf16x2(r0, r1);
#else
                dst2[(k << 5) + lane] = tensa_pack_bf16x2(f32_to_bf16(r0), f32_to_bf16(r1));
#endif
                if (p.write_mask != 0u) {
                    uint b_lo = __ballot_sync(TENSA_FULL_MASK, in0);
                    uint b_hi = __ballot_sync(TENSA_FULL_MASK, in1);
                    if (lane == 0u) {
                        clip_mask[mask_base + (k << 1)] = qat_spread16(b_lo) | (qat_spread16(b_hi) << 1);
                        clip_mask[mask_base + (k << 1) + 1u] =
                            qat_spread16(b_lo >> 16) | (qat_spread16(b_hi >> 16) << 1);
                    }
                }
            }
        }
        return;
    }

    float vals[4];
    float local_min = INFINITY;
    float local_max = -INFINITY;
#pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        if (w < words_per_group) {
            float v = bf16_to_f32(__ldg(src + base + (w << 5) + lane));
            vals[w] = v;
            local_min = fminf(local_min, v);
            local_max = fmaxf(local_max, v);
        }
    }

    float g_min = simd_min_f32(local_min);
    float g_max = simd_max_f32(local_max);

    float step, offset, inv_step, q_lo, q_hi;
    qat_compute_group_params(g_min, g_max, p.bits, p.scheme, step, offset, inv_step, q_lo, q_hi);

#pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        if (w < words_per_group) {
            float v = vals[w];
            float q_raw = roundf((v - offset) * inv_step);
            bool in_range = (q_raw >= q_lo) && (q_raw <= q_hi);
            float q = isnan(q_raw) ? q_raw : fminf(fmaxf(q_raw, q_lo), q_hi);
            dst[base + (w << 5) + lane] = f32_to_bf16(fmaf(step, q, offset));
            if (p.write_mask != 0u) {
                uint mask_word = __ballot_sync(TENSA_FULL_MASK, in_range);
                if (lane == 0u) {
                    clip_mask[mask_base + w] = mask_word;
                }
            }
        }
    }
}

// 128-bit `float4` vectorized STE backward (4 FP32 elements per thread).
TENSA_KERNEL_BOUNDS(256, 4) fake_quantize_ste_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ grad_out,
    const uint* __restrict__ clip_mask,
    float* __restrict__ grad_in,
    const QatSteBwdParams p
) {
    const uint base = thread_position_in_grid().x << 2;
    if (base >= p.count) return;
    if (base + 4u <= p.count
        && ((reinterpret_cast<unsigned long long>(grad_out) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(grad_in) & 15ull) == 0ull)) {
        float4 g = __ldg(reinterpret_cast<const float4*>(grad_out + base));
        if (p.apply_mask != 0u) {
            uint bits = (__ldg(clip_mask + (base >> 5)) >> (base & 31u)) & 0xFu;
            g.x = (bits & 1u) ? g.x : 0.0f;
            g.y = (bits & 2u) ? g.y : 0.0f;
            g.z = (bits & 4u) ? g.z : 0.0f;
            g.w = (bits & 8u) ? g.w : 0.0f;
        }
        *reinterpret_cast<float4*>(grad_in + base) = g;
    } else {
        for (uint i = base; i < min(base + 4u, p.count); ++i) {
            if (p.apply_mask != 0u) {
                uint bit = (__ldg(clip_mask + (i >> 5)) >> (i & 31u)) & 1u;
                grad_in[i] = (bit != 0u) ? __ldg(grad_out + i) : 0.0f;
            } else {
                grad_in[i] = __ldg(grad_out + i);
            }
        }
    }
}

// 128-bit `uint4` vectorized STE backward (8 BF16 elements per thread).
TENSA_KERNEL_BOUNDS(256, 4) fake_quantize_ste_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ grad_out,
    const uint* __restrict__ clip_mask,
    bf16_t* __restrict__ grad_in,
    const QatSteBwdParams p
) {
    const uint base = thread_position_in_grid().x << 3;
    if (base >= p.count) return;
    if (base + 8u <= p.count
        && ((reinterpret_cast<unsigned long long>(grad_out) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(grad_in) & 15ull) == 0ull)) {
        uint4 g = __ldg(reinterpret_cast<const uint4*>(grad_out + base));
        if (p.apply_mask != 0u) {
            uint bits = (__ldg(clip_mask + (base >> 5)) >> (base & 31u)) & 0xFFu;
            uint m0 = ((bits & 0x01u) ? 0x0000FFFFu : 0u) | ((bits & 0x02u) ? 0xFFFF0000u : 0u);
            uint m1 = ((bits & 0x04u) ? 0x0000FFFFu : 0u) | ((bits & 0x08u) ? 0xFFFF0000u : 0u);
            uint m2 = ((bits & 0x10u) ? 0x0000FFFFu : 0u) | ((bits & 0x20u) ? 0xFFFF0000u : 0u);
            uint m3 = ((bits & 0x40u) ? 0x0000FFFFu : 0u) | ((bits & 0x80u) ? 0xFFFF0000u : 0u);
            g.x &= m0;
            g.y &= m1;
            g.z &= m2;
            g.w &= m3;
        }
        *reinterpret_cast<uint4*>(grad_in + base) = g;
    } else {
        for (uint i = base; i < min(base + 8u, p.count); ++i) {
            if (p.apply_mask != 0u) {
                uint bit = (__ldg(clip_mask + (i >> 5)) >> (i & 31u)) & 1u;
                grad_in[i] = (bit != 0u) ? __ldg(grad_out + i) : 0u;
            } else {
                grad_in[i] = __ldg(grad_out + i);
            }
        }
    }
}

// ===========================================================================
// Wave 4 Fused Microscaling Block Projection Kernels (`clade:DES-563` Phase 2)
// Direct FP32 master -> BF16 active weight projection with ZERO D2H host sync.
// ===========================================================================

struct BlockProjectParams {
    uint num_groups;
    uint stochastic;
    uint seed_lo;
    uint seed_hi;
};

struct BlockAmaxParams {
    uint count;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Bit-exact IEEE FP8 E4M3FN (`bias=7, max=448.0, 3-bit mantissa`) quantize-dequantize.
static __device__ __forceinline__ float qat_f32_to_f8e4m3_dq(float x) {
    if (!isfinite(x)) {
        return isnan(x) ? x : copysignf(448.0f, x);
    }
    const float ax = fminf(fabsf(x), 448.0f);
    float q;
    if (ax < 0.015625f) {
        // Subnormal regime: multiples of 2^-9 = 1/512; carry at 8/512 = 2^-6 is exact.
        q = rintf(ax * 512.0f) * (1.0f / 512.0f);
    } else {
        const uint bits = __float_as_uint(ax);
        const int e = static_cast<int>((bits >> 23) & 0xFFu) - 127;
        const float step = ldexpf(1.0f, e - 3);
        const float inv_step = ldexpf(1.0f, 3 - e);
        q = fminf(rintf(ax * inv_step) * step, 448.0f);
    }
    return copysignf(q, x);
}

static __device__ __forceinline__ float qat_ue8m0_ceil_scale(float req) {
    if (!(req > 0.0f) || !isfinite(req)) {
        return 0.0f;
    }
    const uint bits = __float_as_uint(req);
    const uint exp_raw = (bits >> 23) & 0xFFu;
    const uint mant = bits & 0x7FFFFFu;
    int e_unbiased;
    if (exp_raw == 0u) {
        const int lz = __clz(mant) - 8;
        const int round_up = ((mant & (mant - 1u)) != 0u) ? 1 : 0;
        e_unbiased = -126 - lz + round_up;
    } else {
        e_unbiased = static_cast<int>(exp_raw) - 127 + ((mant != 0u) ? 1 : 0);
    }
    const int ue = max(1, min(254, e_unbiased + 127));
    return __uint_as_float(static_cast<uint>(ue) << 23);
}

static __device__ __forceinline__ float qat_splitmix_uniform(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x = x ^ (x >> 31);
    return static_cast<float>(x >> 40) * (1.0f / 16777216.0f);
}

static __device__ __forceinline__ float qat_fp4_e2m1_project(
    float norm_v,
    uint stochastic,
    unsigned long long key
) {
    if (!isfinite(norm_v)) {
        return isnan(norm_v) ? 0.0f : copysignf(6.0f, norm_v);
    }
    const float clamped = fminf(fmaxf(norm_v, -6.0f), 6.0f);
    const float av = fabsf(clamped);
    if (stochastic != 0u) {
        // Exact unbiased piecewise-linear stochastic rounding on [0, 0.5, 1, 1.5, 2, 3, 4, 6].
        float lo, hi;
        if (av <= 0.5f) {
            lo = 0.0f; hi = 0.5f;
        } else if (av <= 1.0f) {
            lo = 0.5f; hi = 1.0f;
        } else if (av <= 1.5f) {
            lo = 1.0f; hi = 1.5f;
        } else if (av <= 2.0f) {
            lo = 1.5f; hi = 2.0f;
        } else if (av <= 3.0f) {
            lo = 2.0f; hi = 3.0f;
        } else if (av <= 4.0f) {
            lo = 3.0f; hi = 4.0f;
        } else {
            lo = 4.0f; hi = 6.0f;
        }
        const float u = qat_splitmix_uniform(key);
        const float p_hi = (av - lo) / (hi - lo);
        const float mag = (u < p_hi) ? hi : lo;
        return copysignf(mag, clamped);
    }
    // Round-to-nearest-even on FP4 E2M1 magnitude grid [0, 0.5, 1, 1.5, 2, 3, 4, 6].
    float mag;
    if (av <= 0.25f) {
        mag = 0.0f;
    } else if (av < 0.75f) {
        mag = 0.5f;
    } else if (av <= 1.25f) {
        mag = 1.0f;
    } else if (av < 1.75f) {
        mag = 1.5f;
    } else if (av <= 2.5f) {
        mag = 2.0f;
    } else if (av < 3.5f) {
        mag = 3.0f;
    } else if (av <= 5.0f) {
        mag = 4.0f;
    } else {
        mag = 6.0f;
    }
    return copysignf(mag, clamped);
}

// Fused OCP MXFP8 (block-32 E4M3 + UE8M0) FP32 -> BF16 projection:
// 4-lane sub-warp per block-32 (8 elems/lane via 2x float4 reads + 1x uint4 BF16 store),
// 64 blocks per 256-thread CTA, zero SMEM, zero D2H sync.
TENSA_KERNEL_BOUNDS(256, 4) mxfp8_block32_project_f32_to_bf16(
    TENSA_GRID_PARAM,
    const float* __restrict__ src,
    bf16_t* __restrict__ dst,
    const BlockProjectParams p
) {
    const uint tg_id = threadgroup_position_in_grid().x;
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sub_id = lane >> 2;      // 0..7 within warp
    const uint sub_lane = lane & 3u;    // 0..3 within 4-lane sub-warp
    const uint group_id = (tg_id << 6) + (sg << 3) + sub_id;
    if (group_id >= p.num_groups) {
        return;
    }

    const unsigned long long base = static_cast<unsigned long long>(group_id) * 32ull;
    const unsigned long long lane_off = base + static_cast<unsigned long long>(sub_lane) * 8ull;
    const bool vec_ok = ((reinterpret_cast<unsigned long long>(src) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(dst) & 15ull) == 0ull);
    float v[8];
    if (vec_ok) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(src + lane_off));
        const float4 b = __ldg(reinterpret_cast<const float4*>(src + lane_off + 4ull));
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            v[i] = __ldg(src + lane_off + i);
        }
    }

    float amax = 0.0f;
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const float a = fabsf(v[i]);
        if (isfinite(a) && a > amax) {
            amax = a;
        }
    }
    const uint sub_mask = 0xFu << (sub_id << 2);
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2, 4));

    const float scale = (amax > 0.0f) ? qat_ue8m0_ceil_scale(amax * (1.0f / 448.0f)) : 0.0f;
    const float inv_scale = (scale > 0.0f && isfinite(scale)) ? (1.0f / scale) : 0.0f;

    float o[8];
    if (amax == 0.0f) {
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            o[i] = 0.0f;
        }
    } else {
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float raw = qat_f32_to_f8e4m3_dq(v[i] * inv_scale) * scale;
            o[i] = isfinite(v[i]) ? fminf(fmaxf(raw, -3.4028234e38f), 3.4028234e38f) : raw;
        }
    }

    if (vec_ok) {
        const uint4 out_pk = make_uint4(
            tensa_f32x2_to_bf16x2(o[0], o[1]),
            tensa_f32x2_to_bf16x2(o[2], o[3]),
            tensa_f32x2_to_bf16x2(o[4], o[5]),
            tensa_f32x2_to_bf16x2(o[6], o[7])
        );
        *reinterpret_cast<uint4*>(dst + lane_off) = out_pk;
    } else {
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            dst[lane_off + i] = f32_to_bf16(o[i]);
        }
    }
}

// Fast device-only FP32 tensor finite abs-max reduction into `amax_u32_dev[0]` (must be pre-zeroed).
TENSA_KERNEL_BOUNDS(256, 4) nvfp4_tensor_amax_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ src,
    uint* __restrict__ amax_u32_dev,
    const BlockAmaxParams p
) {
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint gid = threadgroup_position_in_grid().x;
    const uint stride = gridDim.x * 256u;

    float local_max = 0.0f;
    const uint count4 = p.count >> 2;
    const bool vec4_ok = ((reinterpret_cast<unsigned long long>(src) & 15ull) == 0ull);
    if (vec4_ok) {
        const float4* src4 = reinterpret_cast<const float4*>(src);
        for (uint idx = gid * 256u + tid; idx < count4; idx += stride) {
            const float4 v = __ldg(src4 + idx);
            const float a0 = fabsf(v.x);
            const float a1 = fabsf(v.y);
            const float a2 = fabsf(v.z);
            const float a3 = fabsf(v.w);
            if (isfinite(a0) && a0 > local_max) local_max = a0;
            if (isfinite(a1) && a1 > local_max) local_max = a1;
            if (isfinite(a2) && a2 > local_max) local_max = a2;
            if (isfinite(a3) && a3 > local_max) local_max = a3;
        }
        if (gid == 0u && tid < (p.count & 3u)) {
            const float a = fabsf(__ldg(src + (count4 << 2) + tid));
            if (isfinite(a) && a > local_max) local_max = a;
        }
    } else {
        for (uint idx = gid * 256u + tid; idx < p.count; idx += stride) {
            const float a = fabsf(__ldg(src + idx));
            if (isfinite(a) && a > local_max) local_max = a;
        }
    }

    local_max = simd_max_f32(local_max);
    __shared__ float s_max[8];
    if (lane == 0u) {
        s_max[sg] = local_max;
    }
    __syncthreads();
    if (sg == 0u) {
        float w = (lane < 8u) ? s_max[lane] : 0.0f;
        w = fmaxf(w, __shfl_xor_sync(TENSA_FULL_MASK, w, 1));
        w = fmaxf(w, __shfl_xor_sync(TENSA_FULL_MASK, w, 2));
        w = fmaxf(w, __shfl_xor_sync(TENSA_FULL_MASK, w, 4));
        if (lane == 0u && w > 0.0f) {
            atomicMax(amax_u32_dev, __float_as_uint(w));
        }
    }
}

// Fused Blackwell NVFP4 (block-16 E2M1 + two-level F8E4M3/FP32 scaling + unbiased piecewise-linear
// stochastic rounding) FP32 -> BF16 projection:
// 2-lane sub-warp per block-16 (8 elems/lane via 2x float4 reads + 1x uint4 BF16 store),
// 128 blocks per 256-thread CTA, zero D2H sync.
TENSA_KERNEL_BOUNDS(256, 4) nvfp4_block16_project_f32_to_bf16(
    TENSA_GRID_PARAM,
    const float* __restrict__ src,
    const uint* __restrict__ amax_u32_dev,
    bf16_t* __restrict__ dst,
    const BlockProjectParams p
) {
    const uint tg_id = threadgroup_position_in_grid().x;
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sub_id = lane >> 1;      // 0..15 within warp
    const uint sub_lane = lane & 1u;    // 0..1 within 2-lane sub-warp
    const uint group_id = (tg_id << 7) + (sg << 4) + sub_id;
    if (group_id >= p.num_groups) {
        return;
    }

    const unsigned long long base = static_cast<unsigned long long>(group_id) * 16ull;
    const unsigned long long lane_off = base + static_cast<unsigned long long>(sub_lane) * 8ull;
    const bool vec_ok = ((reinterpret_cast<unsigned long long>(src) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(dst) & 15ull) == 0ull);

    const float tensor_amax = __uint_as_float(__ldg(amax_u32_dev));
    if (!(tensor_amax > 0.0f) || !isfinite(tensor_amax)) {
        if (vec_ok) {
            *reinterpret_cast<uint4*>(dst + lane_off) = make_uint4(0u, 0u, 0u, 0u);
        } else {
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                dst[lane_off + i] = 0u;
            }
        }
        return;
    }

    float v[8];
    if (vec_ok) {
        const float4 a = __ldg(reinterpret_cast<const float4*>(src + lane_off));
        const float4 b = __ldg(reinterpret_cast<const float4*>(src + lane_off + 4ull));
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            v[i] = __ldg(src + lane_off + i);
        }
    }

    float blk_amax = 0.0f;
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const float a = fabsf(v[i]);
        if (isfinite(a) && a > blk_amax) {
            blk_amax = a;
        }
    }
    const uint sub_mask = 0x3u << (sub_id << 1);
    blk_amax = fmaxf(blk_amax, __shfl_xor_sync(sub_mask, blk_amax, 1, 2));

    float o[8];
    if (blk_amax == 0.0f) {
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            o[i] = 0.0f;
        }
    } else {
        const float tensor_scale = fmaxf(tensor_amax / (448.0f * 6.0f), 1.0e-30f);
        const float raw_blk_scale = fminf(fmaxf(blk_amax / (tensor_scale * 6.0f), 0.001953125f), 448.0f);
        const float eff_scale = qat_f32_to_f8e4m3_dq(raw_blk_scale) * tensor_scale;
        const float inv_scale = (eff_scale > 0.0f && isfinite(eff_scale)) ? (1.0f / eff_scale) : 0.0f;
        const unsigned long long seed = (static_cast<unsigned long long>(p.seed_hi) << 32)
            | static_cast<unsigned long long>(p.seed_lo);
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float qv = qat_fp4_e2m1_project(
                v[i] * inv_scale,
                p.stochastic,
                seed ^ (lane_off + static_cast<unsigned long long>(i))
            );
            o[i] = qv * eff_scale;
        }
    }

    if (vec_ok) {
        const uint4 out_pk = make_uint4(
            tensa_f32x2_to_bf16x2(o[0], o[1]),
            tensa_f32x2_to_bf16x2(o[2], o[3]),
            tensa_f32x2_to_bf16x2(o[4], o[5]),
            tensa_f32x2_to_bf16x2(o[6], o[7])
        );
        *reinterpret_cast<uint4*>(dst + lane_off) = out_pk;
    } else {
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            dst[lane_off + i] = f32_to_bf16(o[i]);
        }
    }
}

// ===========================================================================
// 4D Vector Quantization & Residual Vector Quantization (4D-VQ / 4D-RVQ) STE QAT
// Shared-memory float4 codebook caching + zero-atomic deterministic codebook backward.
// ===========================================================================

struct Vq4dQatParams {
    uint rows;
    uint cols;
    uint group_size;
    uint k1;
    uint k2;
    uint zero_centroid;
    uint _pad0;
    uint _pad1;
};

TENSA_KERNEL_BOUNDS(256, 4) vq4d_ste_fwd_f32(
    TENSA_GRID_PARAM,
    const float4* __restrict__ w,
    const float4* __restrict__ c1,
    const float4* __restrict__ c2,
    float4* __restrict__ w_q,
    float* __restrict__ scales,
    uint* __restrict__ idx1,
    uint* __restrict__ idx2,
    const Vq4dQatParams p
) {
    const uint g = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint eff_gs = (p.group_size == 0u) ? p.cols : p.group_size;
    const uint groups_per_row = p.cols / eff_gs;
    const uint num_groups = p.rows * groups_per_row;
    if (g >= num_groups) return;

    const uint vecs_per_group = eff_gs >> 2;
    const ulong group_vec_base = static_cast<ulong>(g) * vecs_per_group;

    __shared__ float4 sh_c1[256];
    __shared__ float4 sh_c2[256];
    __shared__ float sh_warp[8];

    if (tid < p.k1) {
        sh_c1[tid] = (p.zero_centroid != 0u && tid == 0u)
            ? make_float4(0.0f, 0.0f, 0.0f, 0.0f)
            : __ldg(c1 + tid);
    }
    if (tid < p.k2) {
        sh_c2[tid] = (p.zero_centroid != 0u && tid == 0u)
            ? make_float4(0.0f, 0.0f, 0.0f, 0.0f)
            : __ldg(c2 + tid);
    }

    float local_amax = 0.0f;
    for (uint v = tid; v < vecs_per_group; v += 256u) {
        const float4 x = __ldg(w + group_vec_base + v);
        local_amax = fmaxf(
            local_amax,
            fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)))
        );
    }
    const float w_max = simd_max_f32(local_amax);
    if (lane == 0u) sh_warp[sg] = w_max;
    __syncthreads();
    if (sg == 0u) {
        float gm = (lane < 8u) ? sh_warp[lane] : 0.0f;
        gm = fmaxf(gm, __shfl_xor_sync(TENSA_FULL_MASK, gm, 4));
        gm = fmaxf(gm, __shfl_xor_sync(TENSA_FULL_MASK, gm, 2));
        gm = fmaxf(gm, __shfl_xor_sync(TENSA_FULL_MASK, gm, 1));
        if (lane == 0u) sh_warp[0] = fmaxf(gm, 1e-7f);
    }
    __syncthreads();

    const float scale = sh_warp[0];
    const float inv_scale = 1.0f / scale;
    if (tid == 0u) {
        scales[g] = scale;
    }

    for (uint v = tid; v < vecs_per_group; v += 256u) {
        const float4 raw = __ldg(w + group_vec_base + v);
        const float4 wn = make_float4(
            raw.x * inv_scale, raw.y * inv_scale, raw.z * inv_scale, raw.w * inv_scale
        );
        uint best_k = 0u;
        float best_d = INFINITY;
        for (uint k = 0u; k < p.k1; ++k) {
            const float4 ck = sh_c1[k];
            const float d0 = wn.x - ck.x;
            const float d1 = wn.y - ck.y;
            const float d2 = wn.z - ck.z;
            const float d3 = wn.w - ck.w;
            const float dist = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            if (dist < best_d) {
                best_d = dist;
                best_k = k;
            }
        }
        idx1[group_vec_base + v] = best_k;
        float4 q = sh_c1[best_k];

        if (p.k2 > 0u) {
            const float4 res = make_float4(wn.x - q.x, wn.y - q.y, wn.z - q.z, wn.w - q.w);
            uint best_j = 0u;
            float best_d2 = INFINITY;
            for (uint j = 0u; j < p.k2; ++j) {
                const float4 cj = sh_c2[j];
                const float d0 = res.x - cj.x;
                const float d1 = res.y - cj.y;
                const float d2 = res.z - cj.z;
                const float d3 = res.w - cj.w;
                const float dist = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                if (dist < best_d2) {
                    best_d2 = dist;
                    best_j = j;
                }
            }
            idx2[group_vec_base + v] = best_j;
            const float4 c2v = sh_c2[best_j];
            q.x += c2v.x;
            q.y += c2v.y;
            q.z += c2v.z;
            q.w += c2v.w;
        }
        w_q[group_vec_base + v] = make_float4(q.x * scale, q.y * scale, q.z * scale, q.w * scale);
    }
}

TENSA_KERNEL_BOUNDS(256, 4) vq4d_ste_bwd_codebook_f32(
    TENSA_GRID_PARAM,
    const float4* __restrict__ dy,
    const float* __restrict__ scales,
    const uint* __restrict__ idx1,
    const uint* __restrict__ idx2,
    float4* __restrict__ dc1,
    float4* __restrict__ dc2,
    const Vq4dQatParams p
) {
    const uint tg_id = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const bool is_stage2 = (tg_id >= p.k1);
    const uint c_idx = is_stage2 ? (tg_id - p.k1) : tg_id;
    if (is_stage2 && c_idx >= p.k2) return;
    if (!is_stage2 && c_idx >= p.k1) return;

    float4* dc_out = is_stage2 ? dc2 : dc1;
    if (p.zero_centroid != 0u && c_idx == 0u) {
        if (tid == 0u) {
            dc_out[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }

    const uint eff_gs = (p.group_size == 0u) ? p.cols : p.group_size;
    const uint vecs_per_group = eff_gs >> 2;
    const ulong n_vecs = static_cast<ulong>(p.rows) * static_cast<ulong>(p.cols >> 2);
    const uint* __restrict__ idx_buf = is_stage2 ? idx2 : idx1;

    float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
    for (ulong i = tid; i < n_vecs; i += 256u) {
        if (__ldg(idx_buf + i) == c_idx) {
            const float s = __ldg(scales + (i / vecs_per_group));
            const float4 g = __ldg(dy + i);
            ax = fmaf(s, g.x, ax);
            ay = fmaf(s, g.y, ay);
            az = fmaf(s, g.z, az);
            aw = fmaf(s, g.w, aw);
        }
    }

    ax = simd_sum(ax);
    ay = simd_sum(ay);
    az = simd_sum(az);
    aw = simd_sum(aw);

    __shared__ float4 sh_warp[8];
    if (lane == 0u) sh_warp[sg] = make_float4(ax, ay, az, aw);
    __syncthreads();
    if (sg == 0u) {
        const float4 v = (lane < 8u) ? sh_warp[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float tx = v.x, ty = v.y, tz = v.z, tw = v.w;
        tx += __shfl_xor_sync(TENSA_FULL_MASK, tx, 4);
        tx += __shfl_xor_sync(TENSA_FULL_MASK, tx, 2);
        tx += __shfl_xor_sync(TENSA_FULL_MASK, tx, 1);
        ty += __shfl_xor_sync(TENSA_FULL_MASK, ty, 4);
        ty += __shfl_xor_sync(TENSA_FULL_MASK, ty, 2);
        ty += __shfl_xor_sync(TENSA_FULL_MASK, ty, 1);
        tz += __shfl_xor_sync(TENSA_FULL_MASK, tz, 4);
        tz += __shfl_xor_sync(TENSA_FULL_MASK, tz, 2);
        tz += __shfl_xor_sync(TENSA_FULL_MASK, tz, 1);
        tw += __shfl_xor_sync(TENSA_FULL_MASK, tw, 4);
        tw += __shfl_xor_sync(TENSA_FULL_MASK, tw, 2);
        tw += __shfl_xor_sync(TENSA_FULL_MASK, tw, 1);
        if (lane == 0u) {
            dc_out[c_idx] = make_float4(tx, ty, tz, tw);
        }
    }
}
