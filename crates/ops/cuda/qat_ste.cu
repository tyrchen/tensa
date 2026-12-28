// GPU-first Group-Wise Straight-Through Estimator (STE) QAT CUDA kernels for `tensa-ops`
// (`clade:DES-545` §2.3 #1, D2; `clade:PLAN-125` PR-1.1).
//
// 1:1 ABI and bit-exact mathematical parity with `crates/core/src/quant.rs:536-590`,
// `crates/ops/src/cpu_qat.rs`, and `crates/ops/shaders/qat_ste.metal`.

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
        // MLX-affine: exact-zero signed-scale edge selection + BF16 scale/bias storage rounding.
        // Use IEEE-754 `__fdiv_rn` so fast-math NVRTC flags cannot perturb midpoint rounding.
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
        // Symmetric signed quantization: q in [-qmax, qmax].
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

// 8 warps (256 threads) per CTA, 1 warp per quantization group (`group_size ∈ {32, 64, 128}`)
// for full SM occupancy on Hopper/Blackwell while keeping zero shared memory.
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
            float v = src[base + (w << 5) + lane];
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
            float v = bf16_to_f32(src[base + (w << 5) + lane]);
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

TENSA_KERNEL_BOUNDS(256, 4) fake_quantize_ste_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ grad_out,
    const uint* __restrict__ clip_mask,
    float* __restrict__ grad_in,
    const QatSteBwdParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count) {
        return;
    }
    if (p.apply_mask != 0u) {
        uint bit = (clip_mask[gid >> 5] >> (gid & 31u)) & 1u;
        grad_in[gid] = (bit != 0u) ? grad_out[gid] : 0.0f;
    } else {
        grad_in[gid] = grad_out[gid];
    }
}

TENSA_KERNEL_BOUNDS(256, 4) fake_quantize_ste_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ grad_out,
    const uint* __restrict__ clip_mask,
    bf16_t* __restrict__ grad_in,
    const QatSteBwdParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count) {
        return;
    }
    if (p.apply_mask != 0u) {
        uint bit = (clip_mask[gid >> 5] >> (gid & 31u)) & 1u;
        grad_in[gid] = (bit != 0u) ? grad_out[gid] : f32_to_bf16(0.0f);
    } else {
        grad_in[gid] = grad_out[gid];
    }
}
