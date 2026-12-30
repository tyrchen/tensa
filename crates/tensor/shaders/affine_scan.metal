#include "tensa_bf16_compat.h"

// ============================================================================
// Fused 1-Kernel First-Order Linear Recurrence Scan (`affine_scan_1d`)
//   Forward : s[b, t, d] = a[b, t, d] * s[b, t - 1, d] + u[b, t, d],  s[b, 0, d] = u[b, 0, d]
//   Backward: delta[b, t, d] = grad_s[b, t, d] + (t + 1 < T ? a[b, t + 1, d] * delta[b, t + 1, d] : 0)
//             grad_u[b, t, d] = delta[b, t, d]
//             grad_a[b, t, d] = (t > 0 ? delta[b, t, d] * s[b, t - 1, d] : 0)
//
// Each thread owns 1 (scalar) or 4 (vec4) contiguous `d` lanes for a single batch `b`,
// streaming strictly in FP32 registers along `t` with coalesced stride-1 memory access along `D`
// and zero intermediate HBM traffic. ABI-identical to `cuda/affine_scan.cu`.
// ============================================================================

struct AffineScan1dParams {
    uint batch;
    uint seq;
    uint dim;
    uint use_vec4;
};

static inline void affine_scan_store_bf16x4(device bf16_t* p, float4 v) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
    *reinterpret_cast<device bfloat4*>(p) = bfloat4(v);
#else
    *reinterpret_cast<device ushort4*>(p) = ushort4(
        f32_to_bf16(v.x),
        f32_to_bf16(v.y),
        f32_to_bf16(v.z),
        f32_to_bf16(v.w)
    );
#endif
}

kernel void prim_affine_scan_1d_fwd_f32(
    device const float* a [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device float* s [[buffer(2)]],
    constant AffineScan1dParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.seq == 0u) return;
    const size_t stride = size_t(p.dim);

    if (p.use_vec4 != 0u) {
        const uint d4 = p.dim >> 2;
        if (gid >= p.batch * d4) return;
        const uint bi = gid / d4;
        const uint di = (gid - bi * d4) << 2;
        size_t idx = (size_t(bi) * size_t(p.seq)) * stride + size_t(di);

        float4 state = *reinterpret_cast<device const float4*>(u + idx);
        *reinterpret_cast<device float4*>(s + idx) = state;
        for (uint t = 1u; t < p.seq; ++t) {
            idx += stride;
            const float4 av = *reinterpret_cast<device const float4*>(a + idx);
            const float4 uv = *reinterpret_cast<device const float4*>(u + idx);
            state = fma(av, state, uv);
            *reinterpret_cast<device float4*>(s + idx) = state;
        }
        return;
    }

    if (gid >= p.batch * p.dim) return;
    const uint bi = gid / p.dim;
    const uint di = gid - bi * p.dim;
    size_t idx = (size_t(bi) * size_t(p.seq)) * stride + size_t(di);

    float state = u[idx];
    s[idx] = state;
    for (uint t = 1u; t < p.seq; ++t) {
        idx += stride;
        state = fma(a[idx], state, u[idx]);
        s[idx] = state;
    }
}

kernel void prim_affine_scan_1d_bwd_f32(
    device const float* a [[buffer(0)]],
    device const float* s [[buffer(1)]],
    device const float* grad_s [[buffer(2)]],
    device float* grad_a [[buffer(3)]],
    device float* grad_u [[buffer(4)]],
    constant AffineScan1dParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.seq == 0u) return;
    const size_t stride = size_t(p.dim);

    if (p.use_vec4 != 0u) {
        const uint d4 = p.dim >> 2;
        if (gid >= p.batch * d4) return;
        const uint bi = gid / d4;
        const uint di = (gid - bi * d4) << 2;
        size_t idx = (size_t(bi) * size_t(p.seq) + size_t(p.seq - 1u)) * stride + size_t(di);

        float4 delta = *reinterpret_cast<device const float4*>(grad_s + idx);
        *reinterpret_cast<device float4*>(grad_u + idx) = delta;
        if (p.seq == 1u) {
            *reinterpret_cast<device float4*>(grad_a + idx) = float4(0.0f);
            return;
        }
        float4 s_prev = *reinterpret_cast<device const float4*>(s + idx - stride);
        *reinterpret_cast<device float4*>(grad_a + idx) = delta * s_prev;
        float4 a_next = *reinterpret_cast<device const float4*>(a + idx);

        for (uint t = p.seq - 1u; t > 1u; --t) {
            idx -= stride;
            const float4 gs = *reinterpret_cast<device const float4*>(grad_s + idx);
            delta = fma(a_next, delta, gs);
            *reinterpret_cast<device float4*>(grad_u + idx) = delta;
            s_prev = *reinterpret_cast<device const float4*>(s + idx - stride);
            *reinterpret_cast<device float4*>(grad_a + idx) = delta * s_prev;
            a_next = *reinterpret_cast<device const float4*>(a + idx);
        }

        idx -= stride;
        const float4 gs0 = *reinterpret_cast<device const float4*>(grad_s + idx);
        delta = fma(a_next, delta, gs0);
        *reinterpret_cast<device float4*>(grad_u + idx) = delta;
        *reinterpret_cast<device float4*>(grad_a + idx) = float4(0.0f);
        return;
    }

    if (gid >= p.batch * p.dim) return;
    const uint bi = gid / p.dim;
    const uint di = gid - bi * p.dim;
    size_t idx = (size_t(bi) * size_t(p.seq) + size_t(p.seq - 1u)) * stride + size_t(di);

    float delta = grad_s[idx];
    grad_u[idx] = delta;
    if (p.seq == 1u) {
        grad_a[idx] = 0.0f;
        return;
    }
    grad_a[idx] = delta * s[idx - stride];
    float a_next = a[idx];

    for (uint t = p.seq - 1u; t > 1u; --t) {
        idx -= stride;
        delta = fma(a_next, delta, grad_s[idx]);
        grad_u[idx] = delta;
        grad_a[idx] = delta * s[idx - stride];
        a_next = a[idx];
    }

    idx -= stride;
    delta = fma(a_next, delta, grad_s[idx]);
    grad_u[idx] = delta;
    grad_a[idx] = 0.0f;
}

kernel void prim_affine_scan_1d_fwd_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* u [[buffer(1)]],
    device bf16_t* s [[buffer(2)]],
    constant AffineScan1dParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.seq == 0u) return;
    const size_t stride = size_t(p.dim);

    if (p.use_vec4 != 0u) {
        const uint d4 = p.dim >> 2;
        if (gid >= p.batch * d4) return;
        const uint bi = gid / d4;
        const uint di = (gid - bi * d4) << 2;
        size_t idx = (size_t(bi) * size_t(p.seq)) * stride + size_t(di);

        float4 state = bf16x4_to_f32x4(u + idx);
        affine_scan_store_bf16x4(s + idx, state);
        for (uint t = 1u; t < p.seq; ++t) {
            idx += stride;
            const float4 av = bf16x4_to_f32x4(a + idx);
            const float4 uv = bf16x4_to_f32x4(u + idx);
            state = fma(av, state, uv);
            affine_scan_store_bf16x4(s + idx, state);
        }
        return;
    }

    if (gid >= p.batch * p.dim) return;
    const uint bi = gid / p.dim;
    const uint di = gid - bi * p.dim;
    size_t idx = (size_t(bi) * size_t(p.seq)) * stride + size_t(di);

    float state = bf16_to_f32(u[idx]);
    s[idx] = f32_to_bf16(state);
    for (uint t = 1u; t < p.seq; ++t) {
        idx += stride;
        state = fma(bf16_to_f32(a[idx]), state, bf16_to_f32(u[idx]));
        s[idx] = f32_to_bf16(state);
    }
}

kernel void prim_affine_scan_1d_bwd_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* s [[buffer(1)]],
    device const bf16_t* grad_s [[buffer(2)]],
    device bf16_t* grad_a [[buffer(3)]],
    device bf16_t* grad_u [[buffer(4)]],
    constant AffineScan1dParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (p.seq == 0u) return;
    const size_t stride = size_t(p.dim);

    if (p.use_vec4 != 0u) {
        const uint d4 = p.dim >> 2;
        if (gid >= p.batch * d4) return;
        const uint bi = gid / d4;
        const uint di = (gid - bi * d4) << 2;
        size_t idx = (size_t(bi) * size_t(p.seq) + size_t(p.seq - 1u)) * stride + size_t(di);

        float4 delta = bf16x4_to_f32x4(grad_s + idx);
        affine_scan_store_bf16x4(grad_u + idx, delta);
        if (p.seq == 1u) {
            affine_scan_store_bf16x4(grad_a + idx, float4(0.0f));
            return;
        }
        float4 s_prev = bf16x4_to_f32x4(s + idx - stride);
        affine_scan_store_bf16x4(grad_a + idx, delta * s_prev);
        float4 a_next = bf16x4_to_f32x4(a + idx);

        for (uint t = p.seq - 1u; t > 1u; --t) {
            idx -= stride;
            const float4 gs = bf16x4_to_f32x4(grad_s + idx);
            delta = fma(a_next, delta, gs);
            affine_scan_store_bf16x4(grad_u + idx, delta);
            s_prev = bf16x4_to_f32x4(s + idx - stride);
            affine_scan_store_bf16x4(grad_a + idx, delta * s_prev);
            a_next = bf16x4_to_f32x4(a + idx);
        }

        idx -= stride;
        const float4 gs0 = bf16x4_to_f32x4(grad_s + idx);
        delta = fma(a_next, delta, gs0);
        affine_scan_store_bf16x4(grad_u + idx, delta);
        affine_scan_store_bf16x4(grad_a + idx, float4(0.0f));
        return;
    }

    if (gid >= p.batch * p.dim) return;
    const uint bi = gid / p.dim;
    const uint di = gid - bi * p.dim;
    size_t idx = (size_t(bi) * size_t(p.seq) + size_t(p.seq - 1u)) * stride + size_t(di);

    float delta = bf16_to_f32(grad_s[idx]);
    grad_u[idx] = f32_to_bf16(delta);
    if (p.seq == 1u) {
        grad_a[idx] = f32_to_bf16(0.0f);
        return;
    }
    grad_a[idx] = f32_to_bf16(delta * bf16_to_f32(s[idx - stride]));
    float a_next = bf16_to_f32(a[idx]);

    for (uint t = p.seq - 1u; t > 1u; --t) {
        idx -= stride;
        delta = fma(a_next, delta, bf16_to_f32(grad_s[idx]));
        grad_u[idx] = f32_to_bf16(delta);
        grad_a[idx] = f32_to_bf16(delta * bf16_to_f32(s[idx - stride]));
        a_next = bf16_to_f32(a[idx]);
    }

    idx -= stride;
    delta = fma(a_next, delta, bf16_to_f32(grad_s[idx]));
    grad_u[idx] = f32_to_bf16(delta);
    grad_a[idx] = f32_to_bf16(0.0f);
}
