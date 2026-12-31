// Zero-sync device-side gradient norm/inf check, gradient clipping, and guarded FP32/Q8 AdamW
// NVIDIA CUDA kernels (`clade:DES-545` §2.3 #6, `clade:PLAN-125` PR-1.2).
//
// Roofline-optimized with 128-bit `float4` coalesced loads/stores across `grad_norm_sq_and_inf`,
// `scale_grad_guarded`, and `adamw_fp32_guarded` for full Blackwell HBM bandwidth utilization.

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
            float4 v = __ldg(grad4 + i);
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
        float v = __ldg(grad + i);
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
    float clip_coef = (p.max_norm > 0.0f && total_norm > p.max_norm)
        ? (p.max_norm / (total_norm + p.eps)) * p.loss_inv_scale
        : p.loss_inv_scale;
    ctrl[0] = __float_as_uint(clip_coef);
    ctrl[1] = 0u;
}

// 128-bit `float4` vectorized gradient scaling.
TENSA_KERNEL_BOUNDS(256, 4) scale_grad_guarded_f32(
    TENSA_GRID_PARAM,
    float* __restrict__ grad,
    const uint* __restrict__ ctrl,
    const OptimScaleParams p
) {
    if (__ldg(ctrl + 1) != 0u) {
        return;
    }
    const float scale = __uint_as_float(__ldg(ctrl));
    if (scale == 1.0f) {
        return;
    }
    const uint base = thread_position_in_grid().x << 2;
    if (base >= p.count) return;
    if (base + 4u <= p.count && ((reinterpret_cast<unsigned long long>(grad) & 15ull) == 0ull)) {
        float4 g = *reinterpret_cast<const float4*>(grad + base);
        g.x *= scale;
        g.y *= scale;
        g.z *= scale;
        g.w *= scale;
        *reinterpret_cast<float4*>(grad + base) = g;
    } else {
        for (uint i = base; i < min(base + 4u, p.count); ++i) {
            grad[i] *= scale;
        }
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

static __device__ __forceinline__ void optim_adamw_scalar_update(
    float& pv,
    float g_raw,
    float& mv,
    float& vv,
    float clip_coef,
    float beta1,
    float one_minus_b1,
    float beta2,
    float one_minus_b2,
    float decay_mul,
    float step_size,
    float sqrt_bc2_inv,
    float eps
) {
    float g = g_raw * clip_coef;
    float mn = fmaf(beta1, mv, one_minus_b1 * g);
    float vn = fmaf(beta2, vv, one_minus_b2 * g * g);
    mv = mn;
    vv = vn;
    pv = pv * decay_mul - step_size * mn / (sqrtf(vn) * sqrt_bc2_inv + eps);
}

// 128-bit `float4` vectorized guarded FP32 AdamW (4 elements per thread).
TENSA_KERNEL_BOUNDS(256, 4) adamw_fp32_guarded_f32(
    TENSA_GRID_PARAM,
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    const uint* __restrict__ ctrl,
    const OptimAdamWGuardedParams p
) {
    float clip_coef = 1.0f;
    float bc1_inv = p.bc1_inv;
    float bc2_inv = p.bc2_inv;
    float eff_lr = p.lr;
    if (p.use_ctrl != 0u) {
        if (__ldg(ctrl + 1) != 0u) {
            return;
        }
        clip_coef = __uint_as_float(__ldg(ctrl));
        if (p.use_ctrl >= 2u) {
            bc1_inv = __uint_as_float(__ldg(ctrl + 2));
            bc2_inv = __uint_as_float(__ldg(ctrl + 3));
        }
        if (p.use_ctrl >= 3u) {
            eff_lr = __uint_as_float(__ldg(ctrl + 4)) * p.lr;
        }
    }
    const uint base = thread_position_in_grid().x << 2;
    if (base >= p.count) return;

    const float one_minus_b1 = 1.0f - p.beta1;
    const float one_minus_b2 = 1.0f - p.beta2;
    const float decay_mul = 1.0f - eff_lr * p.weight_decay;
    const float step_size = eff_lr * bc1_inv;
    const float sqrt_bc2_inv = sqrtf(bc2_inv);

    if (base + 4u <= p.count
        && ((reinterpret_cast<unsigned long long>(param) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(grad) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(m) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(v) & 15ull) == 0ull)) {
        float4 pv = *reinterpret_cast<const float4*>(param + base);
        float4 gv = __ldg(reinterpret_cast<const float4*>(grad + base));
        float4 mv = *reinterpret_cast<const float4*>(m + base);
        float4 vv = *reinterpret_cast<const float4*>(v + base);
        optim_adamw_scalar_update(pv.x, gv.x, mv.x, vv.x, clip_coef, p.beta1, one_minus_b1, p.beta2, one_minus_b2, decay_mul, step_size, sqrt_bc2_inv, p.eps);
        optim_adamw_scalar_update(pv.y, gv.y, mv.y, vv.y, clip_coef, p.beta1, one_minus_b1, p.beta2, one_minus_b2, decay_mul, step_size, sqrt_bc2_inv, p.eps);
        optim_adamw_scalar_update(pv.z, gv.z, mv.z, vv.z, clip_coef, p.beta1, one_minus_b1, p.beta2, one_minus_b2, decay_mul, step_size, sqrt_bc2_inv, p.eps);
        optim_adamw_scalar_update(pv.w, gv.w, mv.w, vv.w, clip_coef, p.beta1, one_minus_b1, p.beta2, one_minus_b2, decay_mul, step_size, sqrt_bc2_inv, p.eps);
        *reinterpret_cast<float4*>(param + base) = pv;
        *reinterpret_cast<float4*>(m + base) = mv;
        *reinterpret_cast<float4*>(v + base) = vv;
    } else {
        for (uint i = base; i < min(base + 4u, p.count); ++i) {
            float pv = param[i], mv = m[i], vv = v[i];
            optim_adamw_scalar_update(pv, __ldg(grad + i), mv, vv, clip_coef, p.beta1, one_minus_b1, p.beta2, one_minus_b2, decay_mul, step_size, sqrt_bc2_inv, p.eps);
            param[i] = pv;
            m[i] = mv;
            v[i] = vv;
        }
    }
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
    float eff_lr = p.lr;
    if (p.use_ctrl != 0u) {
        if (__ldg(ctrl + 1) != 0u) {
            return;
        }
        clip_coef = __uint_as_float(__ldg(ctrl));
        if (p.use_ctrl >= 2u) {
            bc1_inv = __uint_as_float(__ldg(ctrl + 2));
            bc2_inv = __uint_as_float(__ldg(ctrl + 3));
        }
        if (p.use_ctrl >= 3u) {
            eff_lr = __uint_as_float(__ldg(ctrl + 4)) * p.lr;
        }
    }

    const uint block_id = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint idx = block_id * 256u + tid;

    const float one_minus_b1 = 1.0f - p.beta1;
    const float one_minus_b2 = 1.0f - p.beta2;
    const float decay_mul = 1.0f - eff_lr * p.weight_decay;
    const float step_size = eff_lr * bc1_inv;
    const float sqrt_bc2_inv = sqrtf(bc2_inv);
    const float m_deq = __ldg(m_scales + block_id) * (1.0f / 127.0f);
    const float v_deq = __ldg(v_scales + block_id) * (1.0f / 255.0f);

    float m_new = 0.0f;
    float s_new = 0.0f;
    if (idx < p.count) {
        float g = __ldg(grad + idx) * clip_coef;
        float m_old = static_cast<float>(m_q[idx]) * m_deq;
        float s_old = static_cast<float>(v_sqrt_q[idx]) * v_deq;
        float v_old = s_old * s_old;
        m_new = fmaf(p.beta1, m_old, one_minus_b1 * g);
        float v_new = fmaf(p.beta2, v_old, one_minus_b2 * g * g);
        s_new = sqrtf(fmaxf(v_new, 0.0f));
        float pv = param[idx] * decay_mul;
        param[idx] = pv - step_size * m_new / (s_new * sqrt_bc2_inv + p.eps);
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
            blk_m_scale = (m_amax > 0.0f) ? (127.0f / m_amax) : 0.0f;
            blk_v_scale = (s_amax > 0.0f) ? (255.0f / s_amax) : 0.0f;
            m_scales[block_id] = m_amax;
            v_scales[block_id] = s_amax;
        }
    }
    threadgroup_barrier_all();

    if (idx < p.count) {
        m_q[idx] = static_cast<signed char>(
            static_cast<int>(fminf(fmaxf(rintf(m_new * blk_m_scale), -127.0f), 127.0f)));
        v_sqrt_q[idx] = static_cast<uchar>(
            static_cast<uint>(fminf(fmaxf(rintf(s_new * blk_v_scale), 0.0f), 255.0f)));
    }
}

// ============================================================================
// Multi-Tensor Fused AdamW Single-Kernel Launch (`multi_tensor_adamw_f32`)
//
// Updates an entire optimizer (one or many ParamGroups with distinct lr/wd,
// F32 or BF16 master+model weights, F32 or BF16 grads, optional device ctrl
// clip/overflow guard and static grad_scale) in ONE GPU kernel launch.
// ============================================================================

struct MultiTensorAdamWEntry {
    ulong param_ptr;
    ulong grad_ptr;
    ulong m_ptr;
    ulong v_ptr;
    ulong bf16_param_ptr;
    uint count;
    uint block_offset;
    uint block_count;
    uint flags;
    float lr;
    float weight_decay;
};

struct MultiTensorAdamWParams {
    uint num_tensors;
    uint total_blocks;
    float beta1;
    float beta2;
    float eps;
    float grad_scale;
    float bc1_inv;
    float bc2_inv;
    uint use_ctrl;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

TENSA_KERNEL_BOUNDS(256, 4) multi_tensor_adamw_f32(
    TENSA_GRID_PARAM,
    const MultiTensorAdamWEntry* __restrict__ entries,
    const uint* __restrict__ ctrl,
    const MultiTensorAdamWParams p
) {
    float clip_coef = p.grad_scale;
    float bc1_inv = p.bc1_inv;
    float bc2_inv = p.bc2_inv;
    if (p.use_ctrl != 0u) {
        if (__ldg(ctrl + 1) != 0u) {
            return;
        }
        clip_coef *= __uint_as_float(__ldg(ctrl));
        if (p.use_ctrl == 2u) {
            bc1_inv = __uint_as_float(__ldg(ctrl + 2));
            bc2_inv = __uint_as_float(__ldg(ctrl + 3));
        }
    }

    const uint bid = threadgroup_position_in_grid().x;
    if (bid >= p.total_blocks || p.num_tensors == 0u) {
        return;
    }

    // Binary search for the unique tensor descriptor owning `bid`.
    uint lo = 0u;
    uint hi = p.num_tensors - 1u;
    while (lo < hi) {
        const uint mid = (lo + hi + 1u) >> 1;
        if (entries[mid].block_offset <= bid) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    const MultiTensorAdamWEntry e = entries[lo];
    const uint local_block = bid - e.block_offset;
    const uint base = (local_block * 256u + thread_index_in_threadgroup()) << 2;
    if (base >= e.count) {
        return;
    }

    const float one_minus_b1 = 1.0f - p.beta1;
    const float one_minus_b2 = 1.0f - p.beta2;
    const float decay_mul = 1.0f - e.lr * e.weight_decay;
    const float step_size = e.lr * bc1_inv;
    const float sqrt_bc2_inv = sqrtf(bc2_inv);

    const bool grad_is_bf16 = (e.flags & 1u) != 0u;
    const bool write_bf16 = (e.flags & 2u) != 0u && e.bf16_param_ptr != 0ull;

    float* param = reinterpret_cast<float*>(e.param_ptr);
    float* m = reinterpret_cast<float*>(e.m_ptr);
    float* v = reinterpret_cast<float*>(e.v_ptr);
    bf16_t* bf16_param = reinterpret_cast<bf16_t*>(e.bf16_param_ptr);

    const bool f32_aligned16 = ((e.param_ptr | e.m_ptr | e.v_ptr) & 15ull) == 0ull;
    const bool grad_aligned = grad_is_bf16
        ? ((e.grad_ptr & 7ull) == 0ull)
        : ((e.grad_ptr & 15ull) == 0ull);
    const bool bf16_out_aligned = !write_bf16 || ((e.bf16_param_ptr & 7ull) == 0ull);

    if (base + 4u <= e.count && f32_aligned16 && grad_aligned && bf16_out_aligned) {
        float4 pv = *reinterpret_cast<const float4*>(param + base);
        float4 gv = grad_is_bf16
            ? bf16x4_to_f32x4(reinterpret_cast<const bf16_t*>(e.grad_ptr) + base)
            : __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(e.grad_ptr) + base));
        float4 mv = *reinterpret_cast<const float4*>(m + base);
        float4 vv = *reinterpret_cast<const float4*>(v + base);
        optim_adamw_scalar_update(pv.x, gv.x, mv.x, vv.x, clip_coef, p.beta1, one_minus_b1, p.beta2, one_minus_b2, decay_mul, step_size, sqrt_bc2_inv, p.eps);
        optim_adamw_scalar_update(pv.y, gv.y, mv.y, vv.y, clip_coef, p.beta1, one_minus_b1, p.beta2, one_minus_b2, decay_mul, step_size, sqrt_bc2_inv, p.eps);
        optim_adamw_scalar_update(pv.z, gv.z, mv.z, vv.z, clip_coef, p.beta1, one_minus_b1, p.beta2, one_minus_b2, decay_mul, step_size, sqrt_bc2_inv, p.eps);
        optim_adamw_scalar_update(pv.w, gv.w, mv.w, vv.w, clip_coef, p.beta1, one_minus_b1, p.beta2, one_minus_b2, decay_mul, step_size, sqrt_bc2_inv, p.eps);
        *reinterpret_cast<float4*>(param + base) = pv;
        *reinterpret_cast<float4*>(m + base) = mv;
        *reinterpret_cast<float4*>(v + base) = vv;
        if (write_bf16) {
            uint2 packed = make_uint2(
                tensa_pack_bf16x2(f32_to_bf16(pv.x), f32_to_bf16(pv.y)),
                tensa_pack_bf16x2(f32_to_bf16(pv.z), f32_to_bf16(pv.w))
            );
            *reinterpret_cast<uint2*>(bf16_param + base) = packed;
        }
        return;
    }

    const float* grad_f32 = reinterpret_cast<const float*>(e.grad_ptr);
    const bf16_t* grad_bf16 = reinterpret_cast<const bf16_t*>(e.grad_ptr);
    for (uint i = base; i < min(base + 4u, e.count); ++i) {
        float g_raw = grad_is_bf16 ? bf16_to_f32(__ldg(grad_bf16 + i)) : __ldg(grad_f32 + i);
        float pv = param[i];
        float mv = m[i];
        float vv = v[i];
        optim_adamw_scalar_update(pv, g_raw, mv, vv, clip_coef, p.beta1, one_minus_b1, p.beta2, one_minus_b2, decay_mul, step_size, sqrt_bc2_inv, p.eps);
        param[i] = pv;
        m[i] = mv;
        v[i] = vv;
        if (write_bf16) {
            bf16_param[i] = f32_to_bf16(pv);
        }
    }
}
