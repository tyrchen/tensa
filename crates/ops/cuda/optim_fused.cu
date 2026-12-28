// Zero-sync device-side gradient norm/inf check, gradient clipping, and guarded FP32/Q8 AdamW
// NVIDIA CUDA kernels (`clade:DES-545` §2.3 #6, `clade:PLAN-125` PR-1.2).
//
// 1:1 ABI and mathematical parity with `crates/ops/shaders/optim_fused.metal` and
// `crates/ops/src/cpu_optim_fused.rs`.

#include "common.cuh"

struct OptimNormParams {
    uint count;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct OptimGuardParams {
    float max_norm;
    float loss_inv_scale;
    float eps;
    uint _pad0;
};

struct OptimScaleParams {
    uint count;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct OptimStepParams {
    float beta1;
    float beta2;
    uint _pad0;
    uint _pad1;
};

struct OptimAdamWGuardedParams {
    uint count;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    float bc1_inv;
    float bc2_inv;
    uint use_ctrl;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

TENSA_KERNEL_BOUNDS(256, 4) grad_norm_sq_and_inf_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ grad,
    uint* __restrict__ stats,
    const OptimNormParams p
) {
    const uint tg_id = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint stride = gridDim.x * 256u;

    float local_sum = 0.0f;
    uint local_inf = 0u;
    uint local_nan = 0u;
    const bool aligned16 = ((reinterpret_cast<unsigned long long>(grad) & 15ull) == 0ull);
    const uint vec_count = aligned16 ? (p.count >> 2) : 0u;
    if (vec_count > 0u) {
        const float4* __restrict__ grad4 = reinterpret_cast<const float4*>(grad);
        for (uint i = tg_id * 256u + tid; i < vec_count; i += stride) {
            float4 v = grad4[i];
            if (isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w)) {
                local_sum = fmaf(v.x, v.x, local_sum);
                local_sum = fmaf(v.y, v.y, local_sum);
                local_sum = fmaf(v.z, v.z, local_sum);
                local_sum = fmaf(v.w, v.w, local_sum);
            } else {
                if (isnan(v.x) || isnan(v.y) || isnan(v.z) || isnan(v.w)) {
                    local_nan = 1u;
                }
                if (isinf(v.x) || isinf(v.y) || isinf(v.z) || isinf(v.w)) {
                    local_inf = 1u;
                }
            }
        }
    }
    const uint tail_start = vec_count << 2;
    for (uint i = tail_start + tg_id * 256u + tid; i < p.count; i += stride) {
        float v = grad[i];
        if (isfinite(v)) {
            local_sum = fmaf(v, v, local_sum);
        } else if (isnan(v)) {
            local_nan = 1u;
        } else {
            local_inf = 1u;
        }
    }

    local_sum = simd_sum(local_sum);
    local_inf = simd_max(local_inf);
    local_nan = simd_max(local_nan);

    __shared__ float s_sum[8];
    __shared__ uint s_inf[8];
    __shared__ uint s_nan[8];
    if (lane == 0u) {
        s_sum[sg] = local_sum;
        s_inf[sg] = local_inf;
        s_nan[sg] = local_nan;
    }
    threadgroup_barrier_all();

    if (sg == 0u) {
        float v = (lane < 8u) ? s_sum[lane] : 0.0f;
        uint fi = (lane < 8u) ? s_inf[lane] : 0u;
        uint fn = (lane < 8u) ? s_nan[lane] : 0u;
        v = simd_sum(v);
        fi = simd_max(fi);
        fn = simd_max(fn);
        if (lane == 0u) {
            if (v > 0.0f) {
                atomicAdd(reinterpret_cast<float*>(&stats[0]), v);
            }
            uint flags = (fi != 0u || isinf(v) ? 1u : 0u) | (fn != 0u || isnan(v) ? 2u : 0u);
            if (flags != 0u) {
                atomicOr(&stats[1], flags);
            }
        }
    }
}

TENSA_KERNEL_BOUNDS(32, 1) finalize_clip_and_guard_f32(
    TENSA_GRID_PARAM,
    const uint* __restrict__ stats,
    uint* __restrict__ ctrl,
    const OptimGuardParams p
) {
    if (thread_position_in_grid().x != 0u) {
        return;
    }
    float norm_sq = __uint_as_float(stats[0]);
    uint found_inf = stats[1];
    if (found_inf != 0u || !isfinite(norm_sq) || norm_sq < 0.0f) {
        ctrl[0] = __float_as_uint(0.0f);
        ctrl[1] = 1u;
        return;
    }
    float total_norm = sqrtf(norm_sq) * p.loss_inv_scale;
    if (!isfinite(total_norm)) {
        ctrl[0] = __float_as_uint(0.0f);
        ctrl[1] = 1u;
        return;
    }
    float clip_coef = (p.max_norm >= 0.0f && total_norm > p.max_norm)
        ? (p.max_norm / (total_norm + p.eps)) * p.loss_inv_scale
        : p.loss_inv_scale;
    ctrl[0] = __float_as_uint(clip_coef);
    ctrl[1] = 0u;
}

TENSA_KERNEL_BOUNDS(256, 4) scale_grad_guarded_f32(
    TENSA_GRID_PARAM,
    float* __restrict__ grad,
    const uint* __restrict__ ctrl,
    const OptimScaleParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count || ctrl[1] != 0u) {
        return;
    }
    float scale = __uint_as_float(ctrl[0]);
    if (scale != 1.0f) {
        grad[gid] *= scale;
    }
}

TENSA_KERNEL_BOUNDS(32, 1) advance_adamw_step_guarded_f32(
    TENSA_GRID_PARAM,
    uint* __restrict__ ctrl,
    uint* __restrict__ step_buf,
    const OptimStepParams p
) {
    if (thread_position_in_grid().x != 0u) {
        return;
    }
    if (ctrl[1] != 0u) {
        return;
    }
    uint t = step_buf[0] + 1u;
    step_buf[0] = t;
    float tf = static_cast<float>(t);
    float bc1 = 1.0f - powf(p.beta1, tf);
    float bc2 = 1.0f - powf(p.beta2, tf);
    ctrl[2] = __float_as_uint(1.0f / bc1);
    ctrl[3] = __float_as_uint(1.0f / bc2);
}

TENSA_KERNEL_BOUNDS(256, 4) adamw_fp32_guarded_f32(
    TENSA_GRID_PARAM,
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    const uint* __restrict__ ctrl,
    const OptimAdamWGuardedParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count) {
        return;
    }
    float clip_coef = 1.0f;
    float bc1_inv = p.bc1_inv;
    float bc2_inv = p.bc2_inv;
    if (p.use_ctrl != 0u) {
        if (ctrl[1] != 0u) {
            return;
        }
        clip_coef = __uint_as_float(ctrl[0]);
        if (p.use_ctrl == 2u) {
            bc1_inv = __uint_as_float(ctrl[2]);
            bc2_inv = __uint_as_float(ctrl[3]);
        }
    }
    float g = grad[gid] * clip_coef;
    float mn = fmaf(p.beta1, m[gid], (1.0f - p.beta1) * g);
    float vn = fmaf(p.beta2, v[gid], (1.0f - p.beta2) * g * g);
    m[gid] = mn;
    v[gid] = vn;
    float m_hat = mn * bc1_inv;
    float v_hat = vn * bc2_inv;
    float pv = param[gid] * (1.0f - p.lr * p.weight_decay);
    param[gid] = pv - p.lr * m_hat / (sqrtf(v_hat) + p.eps);
}

// 1 block (256 threads) = 1 Q8 quantization block (`OPTIM_Q8_BLOCK_SIZE = 256`).
TENSA_KERNEL_BOUNDS(256, 4) adamw_q8_guarded_f32(
    TENSA_GRID_PARAM,
    float* __restrict__ param,
    const float* __restrict__ grad,
    signed char* __restrict__ m_q,
    float* __restrict__ m_scales,
    uchar* __restrict__ v_sqrt_q,
    float* __restrict__ v_scales,
    const uint* __restrict__ ctrl,
    const OptimAdamWGuardedParams p
) {
    float clip_coef = 1.0f;
    float bc1_inv = p.bc1_inv;
    float bc2_inv = p.bc2_inv;
    if (p.use_ctrl != 0u) {
        if (ctrl[1] != 0u) {
            return;
        }
        clip_coef = __uint_as_float(ctrl[0]);
        if (p.use_ctrl == 2u) {
            bc1_inv = __uint_as_float(ctrl[2]);
            bc2_inv = __uint_as_float(ctrl[3]);
        }
    }

    const uint block_id = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint idx = block_id * 256u + tid;

    const float one_minus_b1 = 1.0f - p.beta1;
    const float one_minus_b2 = 1.0f - p.beta2;
    const float decay_mul = 1.0f - p.lr * p.weight_decay;

    float m_new = 0.0f;
    float s_new = 0.0f;
    if (idx < p.count) {
        float g = grad[idx] * clip_coef;
        float m_old = static_cast<float>(m_q[idx]) * m_scales[block_id];
        float s_old = static_cast<float>(v_sqrt_q[idx]) * v_scales[block_id];
        float v_old = s_old * s_old;
        m_new = fmaf(p.beta1, m_old, one_minus_b1 * g);
        float v_new = fmaf(p.beta2, v_old, one_minus_b2 * g * g);
        s_new = sqrtf(fmaxf(v_new, 0.0f));
        float m_hat = m_new * bc1_inv;
        float v_hat = v_new * bc2_inv;
        float pv = param[idx] * decay_mul;
        param[idx] = pv - p.lr * m_hat / (sqrtf(v_hat) + p.eps);
    }

    float sg_m = simd_max(fabsf(m_new));
    float sg_s = simd_max(s_new);
    __shared__ float sm_m[8];
    __shared__ float sm_s[8];
    if (lane == 0u) {
        sm_m[sg] = sg_m;
        sm_s[sg] = sg_s;
    }
    threadgroup_barrier_all();

    __shared__ float blk_m_scale;
    __shared__ float blk_v_scale;
    if (sg == 0u) {
        float vm = (lane < 8u) ? sm_m[lane] : 0.0f;
        float vs = (lane < 8u) ? sm_s[lane] : 0.0f;
        float m_amax = simd_max(vm);
        float s_amax = simd_max(vs);
        if (lane == 0u) {
            float new_ms = (m_amax > 0.0f) ? (m_amax / 127.0f) : 1.0f;
            float new_vs = (s_amax > 0.0f) ? (s_amax / 255.0f) : 1.0f;
            blk_m_scale = new_ms;
            blk_v_scale = new_vs;
            m_scales[block_id] = new_ms;
            v_scales[block_id] = new_vs;
        }
    }
    threadgroup_barrier_all();

    if (idx < p.count) {
        float inv_ms = 1.0f / blk_m_scale;
        float inv_vs = 1.0f / blk_v_scale;
        m_q[idx] = static_cast<signed char>(
            static_cast<int>(fminf(fmaxf(roundf(m_new * inv_ms), -127.0f), 127.0f)));
        v_sqrt_q[idx] = static_cast<uchar>(
            static_cast<uint>(fminf(fmaxf(roundf(s_new * inv_vs), 0.0f), 255.0f)));
    }
}
