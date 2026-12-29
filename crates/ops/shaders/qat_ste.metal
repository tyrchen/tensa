// GPU-first Group-Wise Straight-Through Estimator (STE) QAT compute kernels for `tensa-ops`
// (`clade:DES-545` §2.3 #1, D2; `clade:PLAN-125` PR-1.1).
//
// 1:1 bit-exact mathematical parity with `crates/core/src/quant.rs:536-590`,
// `crates/ops/src/cpu_qat.rs`, and `crates/ops/cuda/qat_ste.cu`.
// Compiles cleanly across Metal 2.4 / 3.1 / 4.0 / 4.1 via `tensa_bf16_compat.h`.

#include "tensa_bf16_compat.h"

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

static inline float qat_bf16_round_f32(float v) {
    uint u = as_type<uint>(v);
    uint abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return as_type<float>((u | 0x00400000u) & 0xFFFF0000u);
    }
    uint rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    return as_type<float>((u + rounding_bias) & 0xFFFF0000u);
}

static inline void qat_compute_group_params(
    float w_min,
    float w_max,
    uint bits,
    uint scheme,
    thread float& step,
    thread float& offset,
    thread float& inv_step,
    thread float& q_lo,
    thread float& q_hi
) {
    constexpr float QAT_SCALE_EPS = 1e-7f;
    if (scheme == 0u) {
        // MLX-affine: exact-zero signed-scale edge selection + BF16 scale/bias storage rounding.
        float n_bins = float((1u << bits) - 1u);
        bool min_is_edge = fabs(w_min) > fabs(w_max);
        float mag = fmax(precise::divide(w_max - w_min, n_bins), QAT_SCALE_EPS);
        float raw_scale = min_is_edge ? mag : -mag;
        float edge = min_is_edge ? w_min : w_max;
        float q0 = round(precise::divide(edge, raw_scale));
        float scale_f = (q0 == 0.0f) ? raw_scale : precise::divide(edge, q0);
        float bias_f = (q0 == 0.0f) ? 0.0f : edge;
        step = qat_bf16_round_f32(scale_f);
        offset = qat_bf16_round_f32(bias_f);
        inv_step = (fabs(step) > 0.0f) ? precise::divide(1.0f, step) : 0.0f;
        q_lo = 0.0f;
        q_hi = n_bins;
    } else {
        // Symmetric signed quantization: q in [-qmax, qmax].
        uint qmax_u = max((1u << (bits - 1u)) - 1u, 1u);
        float qmax = float(qmax_u);
        float amax = fmax(fabs(w_min), fabs(w_max));
        step = fmax(precise::divide(amax, qmax), QAT_SCALE_EPS);
        offset = 0.0f;
        inv_step = precise::divide(1.0f, step);
        q_lo = -qmax;
        q_hi = qmax;
    }
}

// 8 simdgroups (256 threads) per threadgroup, 1 simdgroup per quantization group
// (`group_size ∈ {32, 64, 128}`) for high GPU occupancy with zero threadgroup memory.
kernel void fake_quantize_group_ste_fwd_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device uint* clip_mask [[buffer(2)]],
    constant GroupQatParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint group_id = (tg_id << 3) + sg;
    if (group_id >= p.num_groups) {
        return;
    }
    const uint gs = p.group_size;
    const uint words_per_group = gs >> 5;
    const ulong base = ulong(group_id) * ulong(gs);

    float vals[4];
    float local_min = INFINITY;
    float local_max = -INFINITY;
    for (uint w = 0u; w < words_per_group; ++w) {
        float v = src[base + (w << 5) + lane];
        vals[w] = v;
        local_min = fmin(local_min, v);
        local_max = fmax(local_max, v);
    }

    float g_min = simd_min(local_min);
    float g_max = simd_max(local_max);

    float step, offset, inv_step, q_lo, q_hi;
    qat_compute_group_params(g_min, g_max, p.bits, p.scheme, step, offset, inv_step, q_lo, q_hi);

    const ulong mask_base = ulong(group_id) * ulong(words_per_group);
    for (uint w = 0u; w < words_per_group; ++w) {
        float v = vals[w];
        float q_raw = round((v - offset) * inv_step);
        bool in_range = (q_raw >= q_lo) && (q_raw <= q_hi);
        float q = isnan(q_raw) ? q_raw : clamp(q_raw, q_lo, q_hi);
        dst[base + (w << 5) + lane] = fma(step, q, offset);
        if (p.write_mask != 0u) {
            uint bit = in_range ? (1u << lane) : 0u;
            uint mask_word = simd_sum(bit);
            if (lane == 0u) {
                clip_mask[mask_base + w] = mask_word;
            }
        }
    }
}

kernel void fake_quantize_group_ste_fwd_bf16(
    device const bf16_t* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    device uint* clip_mask [[buffer(2)]],
    constant GroupQatParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint group_id = (tg_id << 3) + sg;
    if (group_id >= p.num_groups) {
        return;
    }
    const uint gs = p.group_size;
    const uint words_per_group = gs >> 5;
    const ulong base = ulong(group_id) * ulong(gs);

    float vals[4];
    float local_min = INFINITY;
    float local_max = -INFINITY;
    for (uint w = 0u; w < words_per_group; ++w) {
        float v = bf16_to_f32(src[base + (w << 5) + lane]);
        vals[w] = v;
        local_min = fmin(local_min, v);
        local_max = fmax(local_max, v);
    }

    float g_min = simd_min(local_min);
    float g_max = simd_max(local_max);

    float step, offset, inv_step, q_lo, q_hi;
    qat_compute_group_params(g_min, g_max, p.bits, p.scheme, step, offset, inv_step, q_lo, q_hi);

    const ulong mask_base = ulong(group_id) * ulong(words_per_group);
    for (uint w = 0u; w < words_per_group; ++w) {
        float v = vals[w];
        float q_raw = round((v - offset) * inv_step);
        bool in_range = (q_raw >= q_lo) && (q_raw <= q_hi);
        float q = isnan(q_raw) ? q_raw : clamp(q_raw, q_lo, q_hi);
        dst[base + (w << 5) + lane] = f32_to_bf16(fma(step, q, offset));
        if (p.write_mask != 0u) {
            uint bit = in_range ? (1u << lane) : 0u;
            uint mask_word = simd_sum(bit);
            if (lane == 0u) {
                clip_mask[mask_base + w] = mask_word;
            }
        }
    }
}

kernel void fake_quantize_ste_bwd_f32(
    device const float* grad_out [[buffer(0)]],
    device const uint* clip_mask [[buffer(1)]],
    device float* grad_in [[buffer(2)]],
    constant QatSteBwdParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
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

kernel void fake_quantize_ste_bwd_bf16(
    device const bf16_t* grad_out [[buffer(0)]],
    device const uint* clip_mask [[buffer(1)]],
    device bf16_t* grad_in [[buffer(2)]],
    constant QatSteBwdParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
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

// ===========================================================================
// 4D Vector Quantization & Residual Vector Quantization (4D-VQ / 4D-RVQ) STE QAT
// Zero atomics (Metal 2.4 / 3.1 / 4.0 / 4.1 compatible), float4 codebook caching.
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

kernel void vq4d_ste_fwd_f32(
    device const float4* w [[buffer(0)]],
    device const float4* c1 [[buffer(1)]],
    device const float4* c2 [[buffer(2)]],
    device float4* w_q [[buffer(3)]],
    device float* scales [[buffer(4)]],
    device uint* idx1 [[buffer(5)]],
    device uint* idx2 [[buffer(6)]],
    constant Vq4dQatParams& p [[buffer(7)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint eff_gs = (p.group_size == 0u) ? p.cols : p.group_size;
    const uint groups_per_row = p.cols / eff_gs;
    const uint num_groups = p.rows * groups_per_row;
    if (g >= num_groups) return;

    const uint vecs_per_group = eff_gs >> 2;
    const ulong group_vec_base = ulong(g) * vecs_per_group;

    threadgroup float4 sh_c1[256];
    threadgroup float4 sh_c2[256];
    threadgroup float sh_warp[8];

    if (tid < p.k1) {
        sh_c1[tid] = (p.zero_centroid != 0u && tid == 0u) ? float4(0.0f) : c1[tid];
    }
    if (tid < p.k2) {
        sh_c2[tid] = (p.zero_centroid != 0u && tid == 0u) ? float4(0.0f) : c2[tid];
    }

    float local_amax = 0.0f;
    for (uint v = tid; v < vecs_per_group; v += 256u) {
        const float4 x = fabs(w[group_vec_base + v]);
        local_amax = fmax(local_amax, fmax(fmax(x.x, x.y), fmax(x.z, x.w)));
    }
    const float w_max = simd_max(local_amax);
    if (lane == 0u) sh_warp[sg] = w_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float gm = simd_max((lane < 8u) ? sh_warp[lane] : 0.0f);
        if (lane == 0u) {
            sh_warp[0] = fmax(gm, 1e-7f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float scale = sh_warp[0];
    const float inv_scale = 1.0f / scale;
    if (tid == 0u) {
        scales[g] = scale;
    }

    for (uint v = tid; v < vecs_per_group; v += 256u) {
        const float4 wn = w[group_vec_base + v] * inv_scale;
        uint best_k = 0u;
        float best_d = INFINITY;
        for (uint k = 0u; k < p.k1; ++k) {
            const float4 diff = wn - sh_c1[k];
            const float dist = diff.x * diff.x + diff.y * diff.y + diff.z * diff.z + diff.w * diff.w;
            if (dist < best_d) {
                best_d = dist;
                best_k = k;
            }
        }
        idx1[group_vec_base + v] = best_k;
        float4 q = sh_c1[best_k];

        if (p.k2 > 0u) {
            const float4 res = wn - q;
            uint best_j = 0u;
            float best_d2 = INFINITY;
            for (uint j = 0u; j < p.k2; ++j) {
                const float4 diff = res - sh_c2[j];
                const float dist = diff.x * diff.x + diff.y * diff.y + diff.z * diff.z + diff.w * diff.w;
                if (dist < best_d2) {
                    best_d2 = dist;
                    best_j = j;
                }
            }
            idx2[group_vec_base + v] = best_j;
            q += sh_c2[best_j];
        }
        w_q[group_vec_base + v] = q * scale;
    }
}

kernel void vq4d_ste_bwd_codebook_f32(
    device const float4* dy [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device const uint* idx1 [[buffer(2)]],
    device const uint* idx2 [[buffer(3)]],
    device float4* dc1 [[buffer(4)]],
    device float4* dc2 [[buffer(5)]],
    constant Vq4dQatParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const bool is_stage2 = (tg_id >= p.k1);
    const uint c_idx = is_stage2 ? (tg_id - p.k1) : tg_id;
    if (is_stage2 && c_idx >= p.k2) return;
    if (!is_stage2 && c_idx >= p.k1) return;

    device float4* dc_out = is_stage2 ? dc2 : dc1;
    if (p.zero_centroid != 0u && c_idx == 0u) {
        if (tid == 0u) {
            dc_out[0] = float4(0.0f);
        }
        return;
    }

    const uint eff_gs = (p.group_size == 0u) ? p.cols : p.group_size;
    const uint vecs_per_group = eff_gs >> 2;
    const ulong n_vecs = ulong(p.rows) * ulong(p.cols >> 2);
    device const uint* idx_buf = is_stage2 ? idx2 : idx1;

    float4 acc = float4(0.0f);
    for (ulong i = tid; i < n_vecs; i += 256u) {
        if (idx_buf[i] == c_idx) {
            const float s = scales[i / vecs_per_group];
            acc = fma(float4(s), dy[i], acc);
        }
    }

    float4 ws = float4(simd_sum(acc.x), simd_sum(acc.y), simd_sum(acc.z), simd_sum(acc.w));
    threadgroup float4 sh_warp[8];
    if (lane == 0u) sh_warp[sg] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float4 v = (lane < 8u) ? sh_warp[lane] : float4(0.0f);
        const float4 tot = float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));
        if (lane == 0u) {
            dc_out[c_idx] = tot;
        }
    }
}
