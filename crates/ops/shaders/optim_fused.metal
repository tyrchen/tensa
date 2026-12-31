// Zero-sync device-side gradient norm/inf check, gradient clipping, and guarded FP32/Q8 AdamW
// Metal compute kernels (`clade:DES-545` §2.3 #6, `clade:PLAN-125` PR-1.2).
//
// Compiles cleanly across Metal 2.4 / 3.1 / 4.0 / 4.1.

#include <metal_stdlib>
using namespace metal;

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

static inline void atomic_add_f32_cas(device atomic_uint* addr, float val) {
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    while (true) {
        float next_f = as_type<float>(expected) + val;
        uint desired = as_type<uint>(next_f);
        if (atomic_compare_exchange_weak_explicit(
                addr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

kernel void grad_norm_sq_and_inf_f32(
    device const float* grad [[buffer(0)]],
    device atomic_uint* stats [[buffer(1)]],
    constant OptimNormParams& p [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    float local_sum = 0.0f;
    uint local_inf = 0u;
    uint local_nan = 0u;
    const uint stride = tgs * 256u;
    for (uint i = tg_id * 256u + tid; i < p.count; i += stride) {
        float v = grad[i];
        if (isfinite(v)) {
            local_sum = fma(v, v, local_sum);
        } else if (isnan(v)) {
            local_nan = 1u;
        } else {
            local_inf = 1u;
        }
    }

    local_sum = simd_sum(local_sum);
    local_inf = simd_max(local_inf);
    local_nan = simd_max(local_nan);

    threadgroup float s_sum[8];
    threadgroup uint s_inf[8];
    threadgroup uint s_nan[8];
    if (lane == 0u) {
        s_sum[sg] = local_sum;
        s_inf[sg] = local_inf;
        s_nan[sg] = local_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v = (lane < 8u) ? s_sum[lane] : 0.0f;
        uint fi = (lane < 8u) ? s_inf[lane] : 0u;
        uint fn = (lane < 8u) ? s_nan[lane] : 0u;
        v = simd_sum(v);
        fi = simd_max(fi);
        fn = simd_max(fn);
        if (lane == 0u) {
            if (v > 0.0f) {
                atomic_add_f32_cas(&stats[0], v);
            }
            uint flags = (fi != 0u || isinf(v) ? 1u : 0u) | (fn != 0u || isnan(v) ? 2u : 0u);
            if (flags != 0u) {
                atomic_fetch_or_explicit(&stats[1], flags, memory_order_relaxed);
            }
        }
    }
}

kernel void finalize_clip_and_guard_f32(
    device const uint* stats [[buffer(0)]],
    device uint* ctrl [[buffer(1)]],
    constant OptimGuardParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) {
        return;
    }
    float norm_sq = as_type<float>(stats[0]);
    uint found_inf = stats[1];
    if (found_inf != 0u || !isfinite(norm_sq) || norm_sq < 0.0f) {
        ctrl[0] = as_type<uint>(0.0f);
        ctrl[1] = 1u;
        return;
    }
    float total_norm = sqrt(norm_sq) * p.loss_inv_scale;
    if (!isfinite(total_norm)) {
        ctrl[0] = as_type<uint>(0.0f);
        ctrl[1] = 1u;
        return;
    }
    float clip_coef = (p.max_norm > 0.0f && total_norm > p.max_norm)
        ? (p.max_norm / (total_norm + p.eps)) * p.loss_inv_scale
        : p.loss_inv_scale;
    ctrl[0] = as_type<uint>(clip_coef);
    ctrl[1] = 0u;
}

kernel void scale_grad_guarded_f32(
    device float* grad [[buffer(0)]],
    device const uint* ctrl [[buffer(1)]],
    constant OptimScaleParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count || ctrl[1] != 0u) {
        return;
    }
    float scale = as_type<float>(ctrl[0]);
    if (scale != 1.0f) {
        grad[gid] *= scale;
    }
}

kernel void advance_adamw_step_guarded_f32(
    device uint* ctrl [[buffer(0)]],
    device uint* step_buf [[buffer(1)]],
    constant OptimStepParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u || ctrl[1] != 0u) {
        return;
    }
    uint t = step_buf[0] + 1u;
    step_buf[0] = t;
    float tf = float(t);
    float bc1 = 1.0f - pow(p.beta1, tf);
    float bc2 = 1.0f - pow(p.beta2, tf);
    ctrl[2] = as_type<uint>(1.0f / bc1);
    ctrl[3] = as_type<uint>(1.0f / bc2);
}

kernel void adamw_fp32_guarded_f32(
    device float* param [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    device float* m [[buffer(2)]],
    device float* v [[buffer(3)]],
    device const uint* ctrl [[buffer(4)]],
    constant OptimAdamWGuardedParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) {
        return;
    }
    float clip_coef = 1.0f;
    float bc1_inv = p.bc1_inv;
    float bc2_inv = p.bc2_inv;
    float eff_lr = p.lr;
    if (p.use_ctrl != 0u) {
        if (ctrl[1] != 0u) {
            return;
        }
        clip_coef = as_type<float>(ctrl[0]);
        if (p.use_ctrl >= 2u) {
            bc1_inv = as_type<float>(ctrl[2]);
            bc2_inv = as_type<float>(ctrl[3]);
        }
        if (p.use_ctrl >= 3u) {
            eff_lr = as_type<float>(ctrl[4]) * p.lr;
        }
    }
    float g = grad[gid] * clip_coef;
    float mn = fma(p.beta1, m[gid], (1.0f - p.beta1) * g);
    float vn = fma(p.beta2, v[gid], (1.0f - p.beta2) * g * g);
    m[gid] = mn;
    v[gid] = vn;
    float m_hat = mn * bc1_inv;
    float v_hat = vn * bc2_inv;
    float pv = param[gid] * (1.0f - eff_lr * p.weight_decay);
    param[gid] = pv - eff_lr * m_hat / (sqrt(v_hat) + p.eps);
}

// 1 threadgroup (256 threads) = 1 Q8 quantization block (`OPTIM_Q8_BLOCK_SIZE = 256`).
kernel void adamw_q8_guarded_f32(
    device float* param [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    device char* m_q [[buffer(2)]],
    device float* m_scales [[buffer(3)]],
    device uchar* v_sqrt_q [[buffer(4)]],
    device float* v_scales [[buffer(5)]],
    device const uint* ctrl [[buffer(6)]],
    constant OptimAdamWGuardedParams& p [[buffer(7)]],
    uint block_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    float clip_coef = 1.0f;
    float bc1_inv = p.bc1_inv;
    float bc2_inv = p.bc2_inv;
    float eff_lr = p.lr;
    if (p.use_ctrl != 0u) {
        if (ctrl[1] != 0u) {
            return;
        }
        clip_coef = as_type<float>(ctrl[0]);
        if (p.use_ctrl >= 2u) {
            bc1_inv = as_type<float>(ctrl[2]);
            bc2_inv = as_type<float>(ctrl[3]);
        }
        if (p.use_ctrl >= 3u) {
            eff_lr = as_type<float>(ctrl[4]) * p.lr;
        }
    }

    const uint idx = block_id * 256u + tid;
    float m_new = 0.0f;
    float s_new = 0.0f;
    if (idx < p.count) {
        float g = grad[idx] * clip_coef;
        float m_old = float(m_q[idx]) * (m_scales[block_id] * (1.0f / 127.0f));
        float s_old = float(v_sqrt_q[idx]) * (v_scales[block_id] * (1.0f / 255.0f));
        float v_old = s_old * s_old;
        m_new = fma(p.beta1, m_old, (1.0f - p.beta1) * g);
        float v_new = fma(p.beta2, v_old, (1.0f - p.beta2) * g * g);
        s_new = sqrt(fmax(v_new, 0.0f));
        float m_hat = m_new * bc1_inv;
        float v_hat = v_new * bc2_inv;
        float pv = param[idx] * (1.0f - eff_lr * p.weight_decay);
        param[idx] = pv - eff_lr * m_hat / (sqrt(v_hat) + p.eps);
    }

    float sg_m = simd_max(fabs(m_new));
    float sg_s = simd_max(s_new);
    threadgroup float sm_m[8];
    threadgroup float sm_s[8];
    if (lane == 0u) {
        sm_m[sg] = sg_m;
        sm_s[sg] = sg_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float blk_m_scale;
    threadgroup float blk_v_scale;
    if (sg == 0u) {
        float vm = (lane < 8u) ? sm_m[lane] : 0.0f;
        float vs = (lane < 8u) ? sm_s[lane] : 0.0f;
        float m_amax = simd_max(vm);
        float s_amax = simd_max(vs);
        if (lane == 0u) {
            blk_m_scale = (m_amax > 0.0f) ? (127.0f / m_amax) : 0.0f;
            blk_v_scale = (s_amax > 0.0f) ? (255.0f / s_amax) : 0.0f;
            m_scales[block_id] = m_amax;
            v_scales[block_id] = s_amax;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (idx < p.count) {
        float inv_ms = blk_m_scale;
        float inv_vs = blk_v_scale;
        m_q[idx] = char(int(clamp(round(m_new * inv_ms), -127.0f, 127.0f)));
        v_sqrt_q[idx] = uchar(uint(clamp(round(s_new * inv_vs), 0.0f, 255.0f)));
    }
}
