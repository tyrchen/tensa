// Fused 1-Kernel First-Order Linear Recurrence Scan (`affine_scan_1d`) for CUDA
// (ABI-identical to `shaders/affine_scan.metal`).
//   Forward : s[b, t, d] = a[b, t, d] * s[b, t - 1, d] + u[b, t, d],  s[b, 0, d] = u[b, 0, d]
//   Backward: delta[b, t, d] = grad_s[b, t, d] + (t + 1 < T ? a[b, t + 1, d] * delta[b, t + 1, d] : 0)
//             grad_u[b, t, d] = delta[b, t, d]
//             grad_a[b, t, d] = (t > 0 ? delta[b, t, d] * s[b, t - 1, d] : 0)
//
// Each thread owns 1 (scalar) or 4 (vec4) contiguous `d` lanes for a single batch `b`,
// streaming strictly in FP32 registers along `t` with coalesced 128-bit (`float4`) / 64-bit
// (`uint2` = 4x BF16) HBM accesses along `D` and zero intermediate HBM buffers.

struct AffineScan1dParams {
    uint batch;
    uint seq;
    uint dim;
    uint use_vec4;
};

__device__ __forceinline__ float4 affine_scan_load_f32x4(const float* p) {
    return __ldg(reinterpret_cast<const float4*>(p));
}

__device__ __forceinline__ void affine_scan_store_f32x4(float* p, float4 v) {
    *reinterpret_cast<float4*>(p) = v;
}

__device__ __forceinline__ float4 affine_scan_load_bf16x4(const bf16_t* p) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
    return make_float4(
        bf16_to_f32(static_cast<ushort>(raw.x & 0xffffu)),
        bf16_to_f32(static_cast<ushort>(raw.x >> 16)),
        bf16_to_f32(static_cast<ushort>(raw.y & 0xffffu)),
        bf16_to_f32(static_cast<ushort>(raw.y >> 16))
    );
}

__device__ __forceinline__ void affine_scan_store_bf16x4(bf16_t* p, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint lo = tensa_f32x2_to_bf16x2(v.x, v.y);
    const uint hi = tensa_f32x2_to_bf16x2(v.z, v.w);
#else
    const uint lo = static_cast<uint>(f32_to_bf16(v.x))
        | (static_cast<uint>(f32_to_bf16(v.y)) << 16);
    const uint hi = static_cast<uint>(f32_to_bf16(v.z))
        | (static_cast<uint>(f32_to_bf16(v.w)) << 16);
#endif
    *reinterpret_cast<uint2*>(p) = make_uint2(lo, hi);
}

__device__ __forceinline__ float4 affine_scan_fma4(float4 a, float4 b, float4 c) {
    return make_float4(
        fmaf(a.x, b.x, c.x),
        fmaf(a.y, b.y, c.y),
        fmaf(a.z, b.z, c.z),
        fmaf(a.w, b.w, c.w)
    );
}

__device__ __forceinline__ float4 affine_scan_mul4(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

TENSA_KERNEL_BOUNDS(256, 4) prim_affine_scan_1d_fwd_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* u,
    float* s,
    const AffineScan1dParams p
) {
    if (p.seq == 0u) return;
    const uint gid = thread_position_in_grid().x;
    const ulong stride = static_cast<ulong>(p.dim);

    if (p.use_vec4 != 0u) {
        const uint d4 = p.dim >> 2;
        if (gid >= p.batch * d4) return;
        const uint bi = gid / d4;
        const uint di = (gid - bi * d4) << 2;
        ulong idx = (static_cast<ulong>(bi) * static_cast<ulong>(p.seq)) * stride
            + static_cast<ulong>(di);

        float4 state = affine_scan_load_f32x4(u + idx);
        affine_scan_store_f32x4(s + idx, state);
        for (uint t = 1u; t < p.seq; ++t) {
            idx += stride;
            const float4 av = affine_scan_load_f32x4(a + idx);
            const float4 uv = affine_scan_load_f32x4(u + idx);
            state = affine_scan_fma4(av, state, uv);
            affine_scan_store_f32x4(s + idx, state);
        }
        return;
    }

    if (gid >= p.batch * p.dim) return;
    const uint bi = gid / p.dim;
    const uint di = gid - bi * p.dim;
    ulong idx = (static_cast<ulong>(bi) * static_cast<ulong>(p.seq)) * stride
        + static_cast<ulong>(di);

    float state = __ldg(u + idx);
    s[idx] = state;
    for (uint t = 1u; t < p.seq; ++t) {
        idx += stride;
        state = fmaf(__ldg(a + idx), state, __ldg(u + idx));
        s[idx] = state;
    }
}

TENSA_KERNEL_BOUNDS(256, 4) prim_affine_scan_1d_bwd_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* s,
    const float* grad_s,
    float* grad_a,
    float* grad_u,
    const AffineScan1dParams p
) {
    if (p.seq == 0u) return;
    const uint gid = thread_position_in_grid().x;
    const ulong stride = static_cast<ulong>(p.dim);
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (p.use_vec4 != 0u) {
        const uint d4 = p.dim >> 2;
        if (gid >= p.batch * d4) return;
        const uint bi = gid / d4;
        const uint di = (gid - bi * d4) << 2;
        ulong idx = (static_cast<ulong>(bi) * static_cast<ulong>(p.seq)
            + static_cast<ulong>(p.seq - 1u)) * stride + static_cast<ulong>(di);

        float4 delta = affine_scan_load_f32x4(grad_s + idx);
        affine_scan_store_f32x4(grad_u + idx, delta);
        if (p.seq == 1u) {
            affine_scan_store_f32x4(grad_a + idx, zero4);
            return;
        }
        float4 s_prev = affine_scan_load_f32x4(s + idx - stride);
        affine_scan_store_f32x4(grad_a + idx, affine_scan_mul4(delta, s_prev));
        float4 a_next = affine_scan_load_f32x4(a + idx);

        for (uint t = p.seq - 1u; t > 1u; --t) {
            idx -= stride;
            const float4 gs = affine_scan_load_f32x4(grad_s + idx);
            delta = affine_scan_fma4(a_next, delta, gs);
            affine_scan_store_f32x4(grad_u + idx, delta);
            s_prev = affine_scan_load_f32x4(s + idx - stride);
            affine_scan_store_f32x4(grad_a + idx, affine_scan_mul4(delta, s_prev));
            a_next = affine_scan_load_f32x4(a + idx);
        }

        idx -= stride;
        const float4 gs0 = affine_scan_load_f32x4(grad_s + idx);
        delta = affine_scan_fma4(a_next, delta, gs0);
        affine_scan_store_f32x4(grad_u + idx, delta);
        affine_scan_store_f32x4(grad_a + idx, zero4);
        return;
    }

    if (gid >= p.batch * p.dim) return;
    const uint bi = gid / p.dim;
    const uint di = gid - bi * p.dim;
    ulong idx = (static_cast<ulong>(bi) * static_cast<ulong>(p.seq)
        + static_cast<ulong>(p.seq - 1u)) * stride + static_cast<ulong>(di);

    float delta = __ldg(grad_s + idx);
    grad_u[idx] = delta;
    if (p.seq == 1u) {
        grad_a[idx] = 0.0f;
        return;
    }
    grad_a[idx] = delta * __ldg(s + idx - stride);
    float a_next = __ldg(a + idx);

    for (uint t = p.seq - 1u; t > 1u; --t) {
        idx -= stride;
        delta = fmaf(a_next, delta, __ldg(grad_s + idx));
        grad_u[idx] = delta;
        grad_a[idx] = delta * __ldg(s + idx - stride);
        a_next = __ldg(a + idx);
    }

    idx -= stride;
    delta = fmaf(a_next, delta, __ldg(grad_s + idx));
    grad_u[idx] = delta;
    grad_a[idx] = 0.0f;
}

TENSA_KERNEL_BOUNDS(256, 4) prim_affine_scan_1d_fwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* u,
    bf16_t* s,
    const AffineScan1dParams p
) {
    if (p.seq == 0u) return;
    const uint gid = thread_position_in_grid().x;
    const ulong stride = static_cast<ulong>(p.dim);

    if (p.use_vec4 != 0u) {
        const uint d4 = p.dim >> 2;
        if (gid >= p.batch * d4) return;
        const uint bi = gid / d4;
        const uint di = (gid - bi * d4) << 2;
        ulong idx = (static_cast<ulong>(bi) * static_cast<ulong>(p.seq)) * stride
            + static_cast<ulong>(di);

        float4 state = affine_scan_load_bf16x4(u + idx);
        affine_scan_store_bf16x4(s + idx, state);
        for (uint t = 1u; t < p.seq; ++t) {
            idx += stride;
            const float4 av = affine_scan_load_bf16x4(a + idx);
            const float4 uv = affine_scan_load_bf16x4(u + idx);
            state = affine_scan_fma4(av, state, uv);
            affine_scan_store_bf16x4(s + idx, state);
        }
        return;
    }

    if (gid >= p.batch * p.dim) return;
    const uint bi = gid / p.dim;
    const uint di = gid - bi * p.dim;
    ulong idx = (static_cast<ulong>(bi) * static_cast<ulong>(p.seq)) * stride
        + static_cast<ulong>(di);

    float state = bf16_to_f32(__ldg(u + idx));
    s[idx] = f32_to_bf16(state);
    for (uint t = 1u; t < p.seq; ++t) {
        idx += stride;
        state = fmaf(bf16_to_f32(__ldg(a + idx)), state, bf16_to_f32(__ldg(u + idx)));
        s[idx] = f32_to_bf16(state);
    }
}

TENSA_KERNEL_BOUNDS(256, 4) prim_affine_scan_1d_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* s,
    const bf16_t* grad_s,
    bf16_t* grad_a,
    bf16_t* grad_u,
    const AffineScan1dParams p
) {
    if (p.seq == 0u) return;
    const uint gid = thread_position_in_grid().x;
    const ulong stride = static_cast<ulong>(p.dim);
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (p.use_vec4 != 0u) {
        const uint d4 = p.dim >> 2;
        if (gid >= p.batch * d4) return;
        const uint bi = gid / d4;
        const uint di = (gid - bi * d4) << 2;
        ulong idx = (static_cast<ulong>(bi) * static_cast<ulong>(p.seq)
            + static_cast<ulong>(p.seq - 1u)) * stride + static_cast<ulong>(di);

        float4 delta = affine_scan_load_bf16x4(grad_s + idx);
        affine_scan_store_bf16x4(grad_u + idx, delta);
        if (p.seq == 1u) {
            affine_scan_store_bf16x4(grad_a + idx, zero4);
            return;
        }
        float4 s_prev = affine_scan_load_bf16x4(s + idx - stride);
        affine_scan_store_bf16x4(grad_a + idx, affine_scan_mul4(delta, s_prev));
        float4 a_next = affine_scan_load_bf16x4(a + idx);

        for (uint t = p.seq - 1u; t > 1u; --t) {
            idx -= stride;
            const float4 gs = affine_scan_load_bf16x4(grad_s + idx);
            delta = affine_scan_fma4(a_next, delta, gs);
            affine_scan_store_bf16x4(grad_u + idx, delta);
            s_prev = affine_scan_load_bf16x4(s + idx - stride);
            affine_scan_store_bf16x4(grad_a + idx, affine_scan_mul4(delta, s_prev));
            a_next = affine_scan_load_bf16x4(a + idx);
        }

        idx -= stride;
        const float4 gs0 = affine_scan_load_bf16x4(grad_s + idx);
        delta = affine_scan_fma4(a_next, delta, gs0);
        affine_scan_store_bf16x4(grad_u + idx, delta);
        affine_scan_store_bf16x4(grad_a + idx, zero4);
        return;
    }

    if (gid >= p.batch * p.dim) return;
    const uint bi = gid / p.dim;
    const uint di = gid - bi * p.dim;
    ulong idx = (static_cast<ulong>(bi) * static_cast<ulong>(p.seq)
        + static_cast<ulong>(p.seq - 1u)) * stride + static_cast<ulong>(di);

    float delta = bf16_to_f32(__ldg(grad_s + idx));
    grad_u[idx] = f32_to_bf16(delta);
    if (p.seq == 1u) {
        grad_a[idx] = f32_to_bf16(0.0f);
        return;
    }
    grad_a[idx] = f32_to_bf16(delta * bf16_to_f32(__ldg(s + idx - stride)));
    float a_next = bf16_to_f32(__ldg(a + idx));

    for (uint t = p.seq - 1u; t > 1u; --t) {
        idx -= stride;
        delta = fmaf(a_next, delta, bf16_to_f32(__ldg(grad_s + idx)));
        grad_u[idx] = f32_to_bf16(delta);
        grad_a[idx] = f32_to_bf16(delta * bf16_to_f32(__ldg(s + idx - stride)));
        a_next = bf16_to_f32(__ldg(a + idx));
    }

    idx -= stride;
    delta = fmaf(a_next, delta, bf16_to_f32(__ldg(grad_s + idx)));
    grad_u[idx] = f32_to_bf16(delta);
    grad_a[idx] = f32_to_bf16(0.0f);
}
