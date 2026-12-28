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
