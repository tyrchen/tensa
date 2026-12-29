// Model-private CUDA compute kernels for `tensa-inkling2` (`clade:DES-525`, `clade:RES-289`).
//
// Exact kernel-name & ABI parity with `shaders/inkling2_ops.metal`.

#include "common.cuh"

struct InkEmbedNormParams {
    uint num_tokens;
    uint hidden_dim;
    uint vocab_size;
    float eps;
};

struct InkRmsNormParams {
    uint num_rows;
    uint dim;
    float eps;
    uint pad;
};

struct InkLinearParams {
    uint M;
    uint N;
    uint K;
    uint pad;
};

struct InkAttnResParams {
    uint num_tokens;
    uint hidden_dim;
    uint num_blocks;
    uint num_queries;
    float eps;
    uint pad;
};

struct InkMsgGateParams {
    uint num_tokens;
    uint hidden_dim;
    float eps;
    uint pad;
};

struct InkStaticSConvParams {
    uint num_tokens;
    uint channels;
    uint kernel_size;
    float inv_scale;
};

struct InkDynamicSConvParams {
    uint num_tokens;
    uint n_kv_heads;
    uint head_dim;
    uint kernel_size;
    float inv_scale;
    uint pad;
};

struct InkKvAppendParams {
    uint num_tokens;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint max_seq_len;
    uint pad;
};

struct InkRelBiasAttnParams {
    uint q_len;
    uint kv_len;
    uint q_offset;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint d_rel;
    uint rel_extent;
    uint swa_window;
    float scale;
};

struct InkMoeRouterParams {
    uint num_tokens;
    uint num_experts;
    uint top_k;
    uint has_bias;
    float route_scale;
    float norm_eps;
};

struct InkElemParams {
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
};

TENSA_KERNEL inkling2_embed_norm_bf16(
    TENSA_GRID_PARAM,
    const uint* TokenIds,
    const bf16_t* Embed,
    const bf16_t* Gamma,
    bf16_t* Out,
    InkEmbedNormParams p
) {
    uint t = threadgroup_position_in_grid().x;
    uint lane = threadIdx.x & 31u;
    if (t >= p.num_tokens) return;
    uint tok = TokenIds[t];
    if (tok >= p.vocab_size) tok = 0u;
    const bf16_t* src = Embed + static_cast<ulong>(tok) * p.hidden_dim;
    bf16_t* dst = Out + static_cast<ulong>(t) * p.hidden_dim;

    float sum_sq = 0.0f;
    if ((p.hidden_dim & 7u) == 0u
        && ((reinterpret_cast<size_t>(src) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(Gamma) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(dst) & 15u) == 0u)) {
        const uint d8 = p.hidden_dim >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        const uint4* g4 = reinterpret_cast<const uint4*>(Gamma);
        uint4* o4 = reinterpret_cast<uint4*>(dst);
        for (uint i = lane; i < d8; i += 32u) {
            const uint4 xv = __ldg(s4 + i);
            float v0 = bf16_to_f32(xv.x & 0xffffu), v1 = bf16_to_f32(xv.x >> 16);
            float v2 = bf16_to_f32(xv.y & 0xffffu), v3 = bf16_to_f32(xv.y >> 16);
            float v4 = bf16_to_f32(xv.z & 0xffffu), v5 = bf16_to_f32(xv.z >> 16);
            float v6 = bf16_to_f32(xv.w & 0xffffu), v7 = bf16_to_f32(xv.w >> 16);
            sum_sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                     fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, fmaf(v7, v7, sum_sq))))))));
        }
        const float inv_rms = rsqrtf(simd_sum(sum_sq) / static_cast<float>(p.hidden_dim) + p.eps);
        for (uint i = lane; i < d8; i += 32u) {
            const uint4 xv = __ldg(s4 + i);
            const uint4 gv = __ldg(g4 + i);
            o4[i] = make_uint4(
                tensa_pack_bf16x2(
                    f32_to_bf16(bf16_to_f32(xv.x & 0xffffu) * inv_rms * bf16_to_f32(gv.x & 0xffffu)),
                    f32_to_bf16(bf16_to_f32(xv.x >> 16)     * inv_rms * bf16_to_f32(gv.x >> 16))),
                tensa_pack_bf16x2(
                    f32_to_bf16(bf16_to_f32(xv.y & 0xffffu) * inv_rms * bf16_to_f32(gv.y & 0xffffu)),
                    f32_to_bf16(bf16_to_f32(xv.y >> 16)     * inv_rms * bf16_to_f32(gv.y >> 16))),
                tensa_pack_bf16x2(
                    f32_to_bf16(bf16_to_f32(xv.z & 0xffffu) * inv_rms * bf16_to_f32(gv.z & 0xffffu)),
                    f32_to_bf16(bf16_to_f32(xv.z >> 16)     * inv_rms * bf16_to_f32(gv.z >> 16))),
                tensa_pack_bf16x2(
                    f32_to_bf16(bf16_to_f32(xv.w & 0xffffu) * inv_rms * bf16_to_f32(gv.w & 0xffffu)),
                    f32_to_bf16(bf16_to_f32(xv.w >> 16)     * inv_rms * bf16_to_f32(gv.w >> 16)))
            );
        }
        return;
    }
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        float v = bf16_to_f32(__ldg(src + d));
        sum_sq = fmaf(v, v, sum_sq);
    }
    float inv_rms = rsqrtf(simd_sum(sum_sq) / static_cast<float>(p.hidden_dim) + p.eps);
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        dst[d] = f32_to_bf16(bf16_to_f32(__ldg(src + d)) * inv_rms * bf16_to_f32(__ldg(Gamma + d)));
    }
}

TENSA_KERNEL inkling2_rmsnorm_f32_to_bf16(
    TENSA_GRID_PARAM,
    const float* X,
    const bf16_t* Gamma,
    bf16_t* Y,
    InkRmsNormParams p
) {
    uint r = threadgroup_position_in_grid().x;
    uint lane = threadIdx.x & 31u;
    if (r >= p.num_rows) return;
    const float* xr = X + static_cast<ulong>(r) * p.dim;
    bf16_t* yr = Y + static_cast<ulong>(r) * p.dim;

    float sum_sq = 0.0f;
    if ((p.dim & 3u) == 0u
        && ((reinterpret_cast<size_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(Gamma) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(yr) & 7u) == 0u)) {
        const uint d4 = p.dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const uint2* g2 = reinterpret_cast<const uint2*>(Gamma);
        uint2* y2 = reinterpret_cast<uint2*>(yr);
        for (uint i = lane; i < d4; i += 32u) {
            const float4 v = __ldg(x4 + i);
            sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
        }
        const float inv_rms = rsqrtf(simd_sum(sum_sq) / static_cast<float>(p.dim) + p.eps);
        for (uint i = lane; i < d4; i += 32u) {
            const float4 v = __ldg(x4 + i);
            const uint2 gv = __ldg(g2 + i);
            y2[i] = make_uint2(
                tensa_pack_bf16x2(
                    f32_to_bf16(v.x * inv_rms * bf16_to_f32(gv.x & 0xffffu)),
                    f32_to_bf16(v.y * inv_rms * bf16_to_f32(gv.x >> 16))),
                tensa_pack_bf16x2(
                    f32_to_bf16(v.z * inv_rms * bf16_to_f32(gv.y & 0xffffu)),
                    f32_to_bf16(v.w * inv_rms * bf16_to_f32(gv.y >> 16)))
            );
        }
        return;
    }
    for (uint d = lane; d < p.dim; d += 32u) {
        float v = __ldg(xr + d);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float inv_rms = rsqrtf(simd_sum(sum_sq) / static_cast<float>(p.dim) + p.eps);
    for (uint d = lane; d < p.dim; d += 32u) {
        yr[d] = f32_to_bf16(__ldg(xr + d) * inv_rms * bf16_to_f32(__ldg(Gamma + d)));
    }
}

TENSA_KERNEL inkling2_unweighted_rmsnorm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    bf16_t* Y,
    InkRmsNormParams p
) {
    uint r = threadgroup_position_in_grid().x;
    uint lane = threadIdx.x & 31u;
    if (r >= p.num_rows) return;
    const bf16_t* xr = X + static_cast<ulong>(r) * p.dim;
    bf16_t* yr = Y + static_cast<ulong>(r) * p.dim;

    float sum_sq = 0.0f;
    if ((p.dim & 7u) == 0u
        && ((reinterpret_cast<size_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(yr) & 15u) == 0u)) {
        const uint d8 = p.dim >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        uint4* y4 = reinterpret_cast<uint4*>(yr);
        for (uint i = lane; i < d8; i += 32u) {
            const uint4 xv = __ldg(x4 + i);
            float v0 = bf16_to_f32(xv.x & 0xffffu), v1 = bf16_to_f32(xv.x >> 16);
            float v2 = bf16_to_f32(xv.y & 0xffffu), v3 = bf16_to_f32(xv.y >> 16);
            float v4 = bf16_to_f32(xv.z & 0xffffu), v5 = bf16_to_f32(xv.z >> 16);
            float v6 = bf16_to_f32(xv.w & 0xffffu), v7 = bf16_to_f32(xv.w >> 16);
            sum_sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                     fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, fmaf(v7, v7, sum_sq))))))));
        }
        const float inv_rms = rsqrtf(simd_sum(sum_sq) / static_cast<float>(p.dim) + p.eps);
        for (uint i = lane; i < d8; i += 32u) {
            const uint4 xv = __ldg(x4 + i);
            y4[i] = make_uint4(
                tensa_pack_bf16x2(f32_to_bf16(bf16_to_f32(xv.x & 0xffffu) * inv_rms), f32_to_bf16(bf16_to_f32(xv.x >> 16) * inv_rms)),
                tensa_pack_bf16x2(f32_to_bf16(bf16_to_f32(xv.y & 0xffffu) * inv_rms), f32_to_bf16(bf16_to_f32(xv.y >> 16) * inv_rms)),
                tensa_pack_bf16x2(f32_to_bf16(bf16_to_f32(xv.z & 0xffffu) * inv_rms), f32_to_bf16(bf16_to_f32(xv.z >> 16) * inv_rms)),
                tensa_pack_bf16x2(f32_to_bf16(bf16_to_f32(xv.w & 0xffffu) * inv_rms), f32_to_bf16(bf16_to_f32(xv.w >> 16) * inv_rms))
            );
        }
        return;
    }
    for (uint d = lane; d < p.dim; d += 32u) {
        float v = bf16_to_f32(__ldg(xr + d));
        sum_sq = fmaf(v, v, sum_sq);
    }
    float inv_rms = rsqrtf(simd_sum(sum_sq) / static_cast<float>(p.dim) + p.eps);
    for (uint d = lane; d < p.dim; d += 32u) {
        yr[d] = f32_to_bf16(bf16_to_f32(__ldg(xr + d)) * inv_rms);
    }
}

TENSA_KERNEL inkling2_bf16_gemv_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const bf16_t* W,
    float* C,
    InkLinearParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint row = tgid.x * 4u + sgitg;
    if (row >= p.N) return;
    const bf16_t* w_row = W + static_cast<ulong>(row) * p.K;
    float acc = 0.0f;
    const bool vec8 = ((p.K & 7u) == 0u)
        && ((reinterpret_cast<size_t>(A) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w_row) & 15u) == 0u);
    if (vec8) {
        const uint k8 = p.K >> 3;
        const uint4* av4 = reinterpret_cast<const uint4*>(A);
        const uint4* wv4 = reinterpret_cast<const uint4*>(w_row);
        for (uint i = lane; i < k8; i += 32u) {
            const uint4 xv = __ldg(av4 + i);
            const uint4 wv = __ldg(wv4 + i);
            acc = fmaf(bf16_to_f32(xv.x & 0xffffu), bf16_to_f32(wv.x & 0xffffu), acc);
            acc = fmaf(bf16_to_f32(xv.x >> 16),     bf16_to_f32(wv.x >> 16),     acc);
            acc = fmaf(bf16_to_f32(xv.y & 0xffffu), bf16_to_f32(wv.y & 0xffffu), acc);
            acc = fmaf(bf16_to_f32(xv.y >> 16),     bf16_to_f32(wv.y >> 16),     acc);
            acc = fmaf(bf16_to_f32(xv.z & 0xffffu), bf16_to_f32(wv.z & 0xffffu), acc);
            acc = fmaf(bf16_to_f32(xv.z >> 16),     bf16_to_f32(wv.z >> 16),     acc);
            acc = fmaf(bf16_to_f32(xv.w & 0xffffu), bf16_to_f32(wv.w & 0xffffu), acc);
            acc = fmaf(bf16_to_f32(xv.w >> 16),     bf16_to_f32(wv.w >> 16),     acc);
        }
    } else if ((p.K & 7u) == 0u) {
        uint k8 = p.K >> 3;
        for (uint i = lane; i < k8; i += 32u) {
            uint base = i << 3;
            float4 xa = bf16x4_to_f32x4(A + base);
            float4 xb = bf16x4_to_f32x4(A + base + 4u);
            float4 wa = bf16x4_to_f32x4(w_row + base);
            float4 wb = bf16x4_to_f32x4(w_row + base + 4u);
            acc += tensa_dot4(xa, wa) + tensa_dot4(xb, wb);
        }
    } else {
        for (uint k = lane; k < p.K; k += 32u) {
            acc = fmaf(bf16_to_f32(A[k]), bf16_to_f32(w_row[k]), acc);
        }
    }
    float s = simd_sum(acc);
    if (lane == 0u) C[row] = s;
}

TENSA_KERNEL inkling2_f32_bf16w_gemv_f32(
    TENSA_GRID_PARAM,
    const float* A,
    const bf16_t* W,
    float* C,
    InkLinearParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint row = tgid.x * 4u + sgitg;
    if (row >= p.N) return;
    const bf16_t* w_row = W + static_cast<ulong>(row) * p.K;
    float acc = 0.0f;
    if ((p.K & 3u) == 0u
        && ((reinterpret_cast<size_t>(A) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w_row) & 7u) == 0u)) {
        const uint k4 = p.K >> 2;
        const float4* a4 = reinterpret_cast<const float4*>(A);
        const uint2* w2 = reinterpret_cast<const uint2*>(w_row);
        for (uint i = lane; i < k4; i += 32u) {
            const float4 av = __ldg(a4 + i);
            const uint2 wv = __ldg(w2 + i);
            acc = fmaf(av.x, bf16_to_f32(wv.x & 0xffffu), acc);
            acc = fmaf(av.y, bf16_to_f32(wv.x >> 16), acc);
            acc = fmaf(av.z, bf16_to_f32(wv.y & 0xffffu), acc);
            acc = fmaf(av.w, bf16_to_f32(wv.y >> 16), acc);
        }
    } else if ((p.K & 3u) == 0u) {
        uint k4 = p.K >> 2;
        for (uint i = lane; i < k4; i += 32u) {
            uint base = i << 2;
            float4 av = make_float4(A[base], A[base + 1u], A[base + 2u], A[base + 3u]);
            acc += tensa_dot4(av, bf16x4_to_f32x4(w_row + base));
        }
    } else {
        for (uint k = lane; k < p.K; k += 32u) {
            acc = fmaf(A[k], bf16_to_f32(w_row[k]), acc);
        }
    }
    float s = simd_sum(acc);
    if (lane == 0u) C[row] = s;
}

TENSA_KERNEL inkling2_bf16_linear_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const bf16_t* W,
    bf16_t* C,
    InkLinearParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint n0 = (tgid.x * 4u + sgitg) * 2u;
    uint m0 = tgid.y * 4u;
    if (m0 >= p.M || n0 >= p.N) return;
    bool has_n1 = (n0 + 1u) < p.N;
    uint n1 = has_n1 ? (n0 + 1u) : n0;
    uint m_cnt = (p.M - m0 < 4u) ? (p.M - m0) : 4u;
    const bf16_t* w0 = W + static_cast<ulong>(n0) * p.K;
    const bf16_t* w1 = W + static_cast<ulong>(n1) * p.K;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if ((p.K & 7u) == 0u) {
        uint k8 = p.K >> 3;
        for (uint i = lane; i < k8; i += 32u) {
            uint base = i << 3;
            float4 w0a = bf16x4_to_f32x4(w0 + base);
            float4 w0b = bf16x4_to_f32x4(w0 + base + 4u);
            float4 w1a = has_n1 ? bf16x4_to_f32x4(w1 + base) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 w1b = has_n1 ? bf16x4_to_f32x4(w1 + base + 4u) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint mi = 0u; mi < m_cnt; ++mi) {
                const bf16_t* am = A + static_cast<ulong>(m0 + mi) * p.K + base;
                float4 xa = bf16x4_to_f32x4(am);
                float4 xb = bf16x4_to_f32x4(am + 4u);
                acc0[mi] += tensa_dot4(xa, w0a) + tensa_dot4(xb, w0b);
                if (has_n1) acc1[mi] += tensa_dot4(xa, w1a) + tensa_dot4(xb, w1b);
            }
        }
    } else {
        for (uint k = lane; k < p.K; k += 32u) {
            float w0v = bf16_to_f32(w0[k]);
            float w1v = has_n1 ? bf16_to_f32(w1[k]) : 0.0f;
            for (uint mi = 0u; mi < m_cnt; ++mi) {
                float av = bf16_to_f32(A[static_cast<ulong>(m0 + mi) * p.K + k]);
                acc0[mi] = fmaf(av, w0v, acc0[mi]);
                if (has_n1) acc1[mi] = fmaf(av, w1v, acc1[mi]);
            }
        }
    }
    for (uint mi = 0u; mi < m_cnt; ++mi) {
        float s0 = simd_sum(acc0[mi]);
        float s1 = has_n1 ? simd_sum(acc1[mi]) : 0.0f;
        if (lane == 0u) {
            ulong out_base = static_cast<ulong>(m0 + mi) * p.N;
            C[out_base + n0] = f32_to_bf16(s0);
            if (has_n1) C[out_base + n1] = f32_to_bf16(s1);
        }
    }
}

TENSA_KERNEL inkling2_bf16_linear_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const bf16_t* W,
    float* C,
    InkLinearParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint n0 = (tgid.x * 4u + sgitg) * 2u;
    uint m0 = tgid.y * 4u;
    if (m0 >= p.M || n0 >= p.N) return;
    bool has_n1 = (n0 + 1u) < p.N;
    uint n1 = has_n1 ? (n0 + 1u) : n0;
    uint m_cnt = (p.M - m0 < 4u) ? (p.M - m0) : 4u;
    const bf16_t* w0 = W + static_cast<ulong>(n0) * p.K;
    const bf16_t* w1 = W + static_cast<ulong>(n1) * p.K;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if ((p.K & 7u) == 0u) {
        uint k8 = p.K >> 3;
        for (uint i = lane; i < k8; i += 32u) {
            uint base = i << 3;
            float4 w0a = bf16x4_to_f32x4(w0 + base);
            float4 w0b = bf16x4_to_f32x4(w0 + base + 4u);
            float4 w1a = has_n1 ? bf16x4_to_f32x4(w1 + base) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 w1b = has_n1 ? bf16x4_to_f32x4(w1 + base + 4u) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint mi = 0u; mi < m_cnt; ++mi) {
                const bf16_t* am = A + static_cast<ulong>(m0 + mi) * p.K + base;
                float4 xa = bf16x4_to_f32x4(am);
                float4 xb = bf16x4_to_f32x4(am + 4u);
                acc0[mi] += tensa_dot4(xa, w0a) + tensa_dot4(xb, w0b);
                if (has_n1) acc1[mi] += tensa_dot4(xa, w1a) + tensa_dot4(xb, w1b);
            }
        }
    } else {
        for (uint k = lane; k < p.K; k += 32u) {
            float w0v = bf16_to_f32(w0[k]);
            float w1v = has_n1 ? bf16_to_f32(w1[k]) : 0.0f;
            for (uint mi = 0u; mi < m_cnt; ++mi) {
                float av = bf16_to_f32(A[static_cast<ulong>(m0 + mi) * p.K + k]);
                acc0[mi] = fmaf(av, w0v, acc0[mi]);
                if (has_n1) acc1[mi] = fmaf(av, w1v, acc1[mi]);
            }
        }
    }
    for (uint mi = 0u; mi < m_cnt; ++mi) {
        float s0 = simd_sum(acc0[mi]);
        float s1 = has_n1 ? simd_sum(acc1[mi]) : 0.0f;
        if (lane == 0u) {
            ulong out_base = static_cast<ulong>(m0 + mi) * p.N;
            C[out_base + n0] = s0;
            if (has_n1) C[out_base + n1] = s1;
        }
    }
}

TENSA_KERNEL inkling2_f32_bf16w_linear_f32(
    TENSA_GRID_PARAM,
    const float* A,
    const bf16_t* W,
    float* C,
    InkLinearParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint n0 = (tgid.x * 4u + sgitg) * 2u;
    uint m0 = tgid.y * 4u;
    if (m0 >= p.M || n0 >= p.N) return;
    bool has_n1 = (n0 + 1u) < p.N;
    uint n1 = has_n1 ? (n0 + 1u) : n0;
    uint m_cnt = (p.M - m0 < 4u) ? (p.M - m0) : 4u;
    const bf16_t* w0 = W + static_cast<ulong>(n0) * p.K;
    const bf16_t* w1 = W + static_cast<ulong>(n1) * p.K;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if ((p.K & 3u) == 0u
        && ((reinterpret_cast<size_t>(A) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w0) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(w1) & 7u) == 0u)) {
        const uint k4 = p.K >> 2;
        const uint2* w0_2 = reinterpret_cast<const uint2*>(w0);
        const uint2* w1_2 = reinterpret_cast<const uint2*>(w1);
        for (uint i = lane; i < k4; i += 32u) {
            const uint2 p0 = __ldg(w0_2 + i);
            const float4 w0v = make_float4(
                bf16_to_f32(p0.x & 0xffffu), bf16_to_f32(p0.x >> 16),
                bf16_to_f32(p0.y & 0xffffu), bf16_to_f32(p0.y >> 16)
            );
            float4 w1v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (has_n1) {
                const uint2 p1 = __ldg(w1_2 + i);
                w1v = make_float4(
                    bf16_to_f32(p1.x & 0xffffu), bf16_to_f32(p1.x >> 16),
                    bf16_to_f32(p1.y & 0xffffu), bf16_to_f32(p1.y >> 16)
                );
            }
            for (uint mi = 0u; mi < m_cnt; ++mi) {
                const float4* a4 = reinterpret_cast<const float4*>(
                    A + static_cast<ulong>(m0 + mi) * p.K
                );
                const float4 av = __ldg(a4 + i);
                acc0[mi] += tensa_dot4(av, w0v);
                if (has_n1) acc1[mi] += tensa_dot4(av, w1v);
            }
        }
    } else if ((p.K & 3u) == 0u) {
        uint k4 = p.K >> 2;
        for (uint i = lane; i < k4; i += 32u) {
            uint base = i << 2;
            float4 w0v = bf16x4_to_f32x4(w0 + base);
            float4 w1v = has_n1 ? bf16x4_to_f32x4(w1 + base) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint mi = 0u; mi < m_cnt; ++mi) {
                const float* am = A + static_cast<ulong>(m0 + mi) * p.K + base;
                float4 av = make_float4(am[0], am[1], am[2], am[3]);
                acc0[mi] += tensa_dot4(av, w0v);
                if (has_n1) acc1[mi] += tensa_dot4(av, w1v);
            }
        }
    } else {
        for (uint k = lane; k < p.K; k += 32u) {
            float w0v = bf16_to_f32(w0[k]);
            float w1v = has_n1 ? bf16_to_f32(w1[k]) : 0.0f;
            for (uint mi = 0u; mi < m_cnt; ++mi) {
                float av = A[static_cast<ulong>(m0 + mi) * p.K + k];
                acc0[mi] = fmaf(av, w0v, acc0[mi]);
                if (has_n1) acc1[mi] = fmaf(av, w1v, acc1[mi]);
            }
        }
    }
    for (uint mi = 0u; mi < m_cnt; ++mi) {
        float s0 = simd_sum(acc0[mi]);
        float s1 = has_n1 ? simd_sum(acc1[mi]) : 0.0f;
        if (lane == 0u) {
            ulong out_base = static_cast<ulong>(m0 + mi) * p.N;
            C[out_base + n0] = s0;
            if (has_n1) C[out_base + n1] = s1;
        }
    }
}

TENSA_KERNEL inkling2_attn_res_mix_f32(
    TENSA_GRID_PARAM,
    const float* Blocks,
    const float* Partial,
    const float* Queries,
    float* Out,
    InkAttnResParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint qi = tgid.x;
    uint t = tgid.y;
    if (qi >= p.num_queries || t >= p.num_tokens) return;

    uint n_states = p.num_blocks + 1u;
    constexpr uint MAX_STATES = 32u;
    if (n_states > MAX_STATES) return;
    const float* q_vec = Queries + static_cast<ulong>(qi) * p.hidden_dim;
    float scale = rsqrtf(static_cast<float>(p.hidden_dim));

    float inv_rms_s[MAX_STATES];
    float logits_s[MAX_STATES];
    float max_l = -INFINITY;

    for (uint s = 0u; s < n_states; ++s) {
        const float* src = (s < p.num_blocks)
            ? (Blocks + (static_cast<ulong>(s) * p.num_tokens + t) * p.hidden_dim)
            : (Partial + static_cast<ulong>(t) * p.hidden_dim);
        float sq = 0.0f, dq = 0.0f;
        for (uint d = lane; d < p.hidden_dim; d += 32u) {
            float v = src[d];
            sq = fmaf(v, v, sq);
            dq = fmaf(v, q_vec[d], dq);
        }
        float ir = rsqrtf(simd_sum(sq) / static_cast<float>(p.hidden_dim) + p.eps);
        float score = simd_sum(dq) * ir * scale;
        inv_rms_s[s] = ir;
        logits_s[s] = score;
        max_l = fmaxf(max_l, score);
    }

    float denom = 0.0f;
    for (uint s = 0u; s < n_states; ++s) {
        float w = expf(logits_s[s] - max_l);
        logits_s[s] = w;
        denom += w;
    }
    float inv_denom = 1.0f / denom;
    for (uint s = 0u; s < n_states; ++s) {
        logits_s[s] *= inv_denom * inv_rms_s[s];
    }

    float* dst = Out + (static_cast<ulong>(qi) * p.num_tokens + t) * p.hidden_dim;
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        float acc = 0.0f;
        for (uint s = 0u; s < n_states; ++s) {
            const float* src = (s < p.num_blocks)
                ? (Blocks + (static_cast<ulong>(s) * p.num_tokens + t) * p.hidden_dim)
                : (Partial + static_cast<ulong>(t) * p.hidden_dim);
            acc = fmaf(logits_s[s], src[d], acc);
        }
        dst[d] = acc;
    }
}

TENSA_KERNEL inkling2_message_gate_prep_bf16(
    TENSA_GRID_PARAM,
    const float* H,
    const float* M,
    bf16_t* OutCat,
    InkMsgGateParams p
) {
    uint t = threadgroup_position_in_grid().x;
    uint lane = threadIdx.x & 31u;
    if (t >= p.num_tokens) return;
    const float* hr = H + static_cast<ulong>(t) * p.hidden_dim;
    const float* mr = M + static_cast<ulong>(t) * p.hidden_dim;
    bf16_t* dst = OutCat + static_cast<ulong>(t) * (p.hidden_dim * 2u);

    float sq_h = 0.0f, sq_m = 0.0f;
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        sq_h = fmaf(hr[d], hr[d], sq_h);
        sq_m = fmaf(mr[d], mr[d], sq_m);
    }
    float ir_h = rsqrtf(simd_sum(sq_h) / static_cast<float>(p.hidden_dim) + p.eps);
    float ir_m = rsqrtf(simd_sum(sq_m) / static_cast<float>(p.hidden_dim) + p.eps);
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        dst[d] = f32_to_bf16(hr[d] * ir_h);
        dst[p.hidden_dim + d] = f32_to_bf16(mr[d] * ir_m);
    }
}

TENSA_KERNEL inkling2_message_gate_apply_f32(
    TENSA_GRID_PARAM,
    const float* H,
    const float* M,
    const float* ForgetRaw,
    const float* GainRaw,
    float* Out,
    InkElemParams p
) {
    uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    float fg = tanhf(fminf(fmaxf(ForgetRaw[gid], -20.0f), 20.0f));
    float mg = tanhf(fminf(fmaxf(GainRaw[gid], -20.0f), 20.0f));
    Out[gid] = (1.0f - fg) * H[gid] + mg * M[gid];
}

TENSA_KERNEL inkling2_sconv_static_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* Weight,
    float* State,
    bf16_t* Y,
    InkStaticSConvParams p
) {
    uint c = thread_position_in_grid().x;
    if (c >= p.channels) return;
    uint K = p.kernel_size;
    if (K == 0u || K > 8u) return;
    uint Km1 = K - 1u;
    float w[8], hist[8];
    for (uint j = 0u; j < K; ++j) w[j] = bf16_to_f32(Weight[static_cast<ulong>(c) * K + (K - 1u - j)]);
    for (uint j = 0u; j < Km1; ++j) hist[j] = State[static_cast<ulong>(Km1 - 1u - j) * p.channels + c];

    for (uint t = 0u; t < p.num_tokens; ++t) {
        float x0 = bf16_to_f32(X[static_cast<ulong>(t) * p.channels + c]);
        float acc = w[0] * x0;
        for (uint lag = 1u; lag < K; ++lag) acc = fmaf(w[lag], hist[lag - 1u], acc);
        Y[static_cast<ulong>(t) * p.channels + c] = f32_to_bf16((acc + x0) * p.inv_scale);
        for (int j = static_cast<int>(Km1) - 1; j > 0; --j) hist[j] = hist[j - 1];
        if (Km1 > 0u) hist[0] = x0;
    }
    for (uint j = 0u; j < Km1; ++j) State[static_cast<ulong>(Km1 - 1u - j) * p.channels + c] = hist[j];
}

TENSA_KERNEL inkling2_sconv_static_f32_out(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* Weight,
    float* State,
    float* Y,
    InkStaticSConvParams p
) {
    uint c = thread_position_in_grid().x;
    if (c >= p.channels) return;
    uint K = p.kernel_size;
    if (K == 0u || K > 8u) return;
    uint Km1 = K - 1u;
    float w[8], hist[8];
    for (uint j = 0u; j < K; ++j) w[j] = bf16_to_f32(Weight[static_cast<ulong>(c) * K + (K - 1u - j)]);
    for (uint j = 0u; j < Km1; ++j) hist[j] = State[static_cast<ulong>(Km1 - 1u - j) * p.channels + c];

    for (uint t = 0u; t < p.num_tokens; ++t) {
        float x0 = bf16_to_f32(X[static_cast<ulong>(t) * p.channels + c]);
        float acc = w[0] * x0;
        for (uint lag = 1u; lag < K; ++lag) acc = fmaf(w[lag], hist[lag - 1u], acc);
        Y[static_cast<ulong>(t) * p.channels + c] = (acc + x0) * p.inv_scale;
        for (int j = static_cast<int>(Km1) - 1; j > 0; --j) hist[j] = hist[j - 1];
        if (Km1 > 0u) hist[0] = x0;
    }
    for (uint j = 0u; j < Km1; ++j) State[static_cast<ulong>(Km1 - 1u - j) * p.channels + c] = hist[j];
}

TENSA_KERNEL inkling2_sconv_dynamic_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* StaticW,
    const float* DynW,
    float* State,
    bf16_t* Y,
    InkDynamicSConvParams p
) {
    uint C = p.n_kv_heads * p.head_dim;
    uint c = thread_position_in_grid().x;
    if (c >= C || p.head_dim == 0u) return;
    uint kv_h = c / p.head_dim;
    uint K = p.kernel_size;
    if (K == 0u || K > 8u) return;
    uint Km1 = K - 1u;
    float sw[8], hist[8];
    for (uint lag = 0u; lag < K; ++lag) sw[lag] = bf16_to_f32(StaticW[static_cast<ulong>(lag) * C + c]);
    for (uint j = 0u; j < Km1; ++j) hist[j] = State[static_cast<ulong>(Km1 - 1u - j) * C + c];

    for (uint t = 0u; t < p.num_tokens; ++t) {
        float x0 = bf16_to_f32(X[static_cast<ulong>(t) * C + c]);
        const float* dw = DynW + (static_cast<ulong>(t) * p.n_kv_heads + kv_h) * K;
        float acc = (sw[0] + dw[0]) * x0;
        for (uint lag = 1u; lag < K; ++lag) acc = fmaf(sw[lag] + dw[lag], hist[lag - 1u], acc);
        Y[static_cast<ulong>(t) * C + c] = f32_to_bf16((acc + x0) * p.inv_scale);
        for (int j = static_cast<int>(Km1) - 1; j > 0; --j) hist[j] = hist[j - 1];
        if (Km1 > 0u) hist[0] = x0;
    }
    for (uint j = 0u; j < Km1; ++j) State[static_cast<ulong>(Km1 - 1u - j) * C + c] = hist[j];
}

TENSA_KERNEL inkling2_kv_append_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* KIn,
    const bf16_t* VIn,
    bf16_t* KCache,
    bf16_t* VCache,
    InkKvAppendParams p
) {
    uint3 gid = thread_position_in_grid();
    uint elem = gid.x;
    uint t = gid.y;
    uint stride = p.n_kv_heads * p.head_dim;
    if (elem >= stride || t >= p.num_tokens) return;
    uint dst_pos = p.start_pos + t;
    if (dst_pos >= p.max_seq_len) return;
    ulong src_off = static_cast<ulong>(t) * stride + elem;
    ulong dst_off = static_cast<ulong>(dst_pos) * stride + elem;
    KCache[dst_off] = KIn[src_off];
    VCache[dst_off] = VIn[src_off];
}

TENSA_KERNEL inkling2_relbias_attn_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Q,
    const bf16_t* KCache,
    const bf16_t* VCache,
    const bf16_t* R,
    const bf16_t* PRelT,
    const float* Sink,
    bf16_t* Out,
    InkRelBiasAttnParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint qi = tgid.y;
    if (h >= p.n_heads || qi >= p.q_len || p.head_dim == 0u || p.head_dim > 256u
        || p.n_kv_heads == 0u || p.n_heads < p.n_kv_heads) return;
    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.q_offset + qi;
    uint kv_start = (p.swa_window > 0u && q_pos + 1u > p.swa_window)
                        ? (q_pos + 1u - p.swa_window) : 0u;
    uint kv_end = min(p.kv_len, q_pos + 1u);

    const bf16_t* q_ptr = Q + (static_cast<ulong>(qi) * p.n_heads + h) * p.head_dim;
    const bf16_t* r_ptr = R + (static_cast<ulong>(qi) * p.n_heads + h) * p.d_rel;
    float sink_t = Sink[static_cast<ulong>(qi) * p.n_heads + h];

    float m_max = 0.0f;
    float l_sum = 1.0f;
    float o_acc[8];
    for (uint j = 0u; j < 8u; ++j) o_acc[j] = 0.0f;

    ulong kv_tok_stride = static_cast<ulong>(p.n_kv_heads) * p.head_dim;
    ulong kv_h_off = static_cast<ulong>(kv_h) * p.head_dim;

    for (uint kv = kv_start; kv < kv_end; ++kv) {
        const bf16_t* k_ptr = KCache + static_cast<ulong>(kv) * kv_tok_stride + kv_h_off;
        float qk = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            qk = fmaf(bf16_to_f32(q_ptr[d]), bf16_to_f32(k_ptr[d]), qk);
        }
        float score = simd_sum(qk) * p.scale;

        uint dist = q_pos - kv;
        float rel_b = 0.0f;
        if (dist < p.rel_extent) {
            const bf16_t* pr = PRelT + static_cast<ulong>(dist) * p.d_rel;
            float rb = 0.0f;
            for (uint rd = lane; rd < p.d_rel; rd += 32u) {
                rb = fmaf(bf16_to_f32(r_ptr[rd]), bf16_to_f32(pr[rd]), rb);
            }
            rel_b = simd_sum(rb);
        }
        score = score + rel_b - sink_t;

        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float beta = expf(score - m_new);

        const bf16_t* v_ptr = VCache + static_cast<ulong>(kv) * kv_tok_stride + kv_h_off;
        uint slot = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            o_acc[slot] = o_acc[slot] * alpha + bf16_to_f32(v_ptr[d]) * beta;
            slot += 1u;
        }
        l_sum = l_sum * alpha + beta;
        m_max = m_new;
    }

    bf16_t* dst = Out + (static_cast<ulong>(qi) * p.n_heads + h) * p.head_dim;
    float inv_l = 1.0f / l_sum;
    uint slot = 0u;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        dst[d] = f32_to_bf16(o_acc[slot] * inv_l);
        slot += 1u;
    }
}

TENSA_KERNEL inkling2_moe_router_f32(
    TENSA_GRID_PARAM,
    const float* Logits,
    const float* Bias,
    uint* TopKIdx,
    float* TopKW,
    InkMoeRouterParams p
) {
    uint t = threadgroup_position_in_grid().x;
    uint lane = threadIdx.x & 31u;
    if (t >= p.num_tokens || p.num_experts == 0u || p.num_experts > 256u
        || p.top_k == 0u || p.top_k > 16u || p.top_k > p.num_experts) return;

    const float* lr = Logits + static_cast<ulong>(t) * p.num_experts;
    const uint n_slots = (p.num_experts + 31u) >> 5;
    float sc[8];
    float ch[8];
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint e = lane + (i << 5);
        if (e < p.num_experts) {
            float x = __ldg(lr + e);
            float s = (x >= -80.0f) ? tensa_sigmoid_f32(x) : 0.0f;
            sc[i] = s;
            ch[i] = (p.has_bias != 0u) ? (s + __ldg(Bias + e)) : s;
        } else {
            sc[i] = 0.0f;
            ch[i] = -INFINITY;
        }
    }

    uint sel_idx[16];
    float sel_w[16];
    float w_sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        float lmax = -INFINITY;
        uint lbest_e = 0xFFFFFFFFu;
        for (uint i = 0u; i < n_slots; ++i) {
            uint e = lane + (i << 5);
            if (e < p.num_experts && ch[i] > lmax) {
                lmax = ch[i];
                lbest_e = e;
            }
        }
        float gmax = simd_max(lmax);
        uint win_e = (lmax == gmax && lbest_e < p.num_experts) ? lbest_e : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint other = __shfl_xor_sync(0xFFFFFFFFu, win_e, off);
            win_e = (other < win_e) ? other : win_e;
        }
        float win_s = 0.0f;
        for (uint i = 0u; i < n_slots; ++i) {
            uint e = lane + (i << 5);
            if (e == win_e) {
                win_s = sc[i];
                ch[i] = -INFINITY;
            }
        }
        float bcast_s = simd_sum(win_s);
        sel_idx[k] = win_e;
        sel_w[k] = bcast_s;
        w_sum += bcast_s;
    }

    if (lane == 0u) {
        float inv_sum = p.route_scale / (w_sum + p.norm_eps);
        ulong out_base = static_cast<ulong>(t) * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) {
            TopKIdx[out_base + k] = sel_idx[k];
            TopKW[out_base + k] = sel_w[k] * inv_sum;
        }
    }
}

TENSA_KERNEL inkling2_sigmoid_gate_mul_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* Gate,
    bf16_t* Y,
    InkElemParams p
) {
    uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    float gx = bf16_to_f32(Gate[gid]);
    float sig = (gx >= -80.0f) ? tensa_sigmoid_f32(gx) : 0.0f;
    Y[gid] = f32_to_bf16(bf16_to_f32(X[gid]) * sig);
}

TENSA_KERNEL inkling2_add_f32(
    TENSA_GRID_PARAM,
    const float* A,
    const float* B,
    float* C,
    InkElemParams p
) {
    uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    C[gid] = A[gid] + B[gid];
}

TENSA_KERNEL inkling2_add_bf16_round_f32(
    TENSA_GRID_PARAM,
    const float* A,
    const float* B,
    float* C,
    InkElemParams p
) {
    uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    C[gid] = bf16_to_f32(f32_to_bf16(A[gid] + B[gid]));
}

TENSA_KERNEL inkling2_bf16_to_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Src,
    float* Dst,
    InkElemParams p
) {
    uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    Dst[gid] = bf16_to_f32(Src[gid]);
}

TENSA_KERNEL inkling2_f32_to_bf16(
    TENSA_GRID_PARAM,
    const float* Src,
    bf16_t* Dst,
    InkElemParams p
) {
    uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    Dst[gid] = f32_to_bf16(Src[gid]);
}

TENSA_KERNEL inkling2_copy_f32(
    TENSA_GRID_PARAM,
    const float* Src,
    float* Dst,
    InkElemParams p
) {
    uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    Dst[gid] = Src[gid];
}

// ============================================================================
// Vision Tower Fused Kernels (single-batch ViT execution, clade:PLAN-121 M3)
// ============================================================================

struct InkVisionAxialRopeParams {
    uint seq_len;
    uint num_heads;
    uint head_dim;
    uint pad0;
};

struct InkVisionRowParams {
    uint seq_len;
    uint hidden_dim;
    uint pad0;
    uint pad1;
};

struct InkVisionMergeParams {
    uint grid_h;
    uint grid_w;
    uint merge_size;
    uint hidden_dim;
};

TENSA_KERNEL inkling2_vision_assemble_embed_f32(
    TENSA_GRID_PARAM,
    const float* PatchProj,
    const float* ClsAndPos,
    float* Out,
    InkVisionRowParams p
) {
    uint gid = thread_position_in_grid().x;
    uint total = p.seq_len * p.hidden_dim;
    if (gid >= total) return;
    if (gid < p.hidden_dim) {
        Out[gid] = ClsAndPos[gid];
    } else {
        Out[gid] = PatchProj[gid - p.hidden_dim] + ClsAndPos[gid];
    }
}

TENSA_KERNEL inkling2_vision_axial_rope_2d_f32(
    TENSA_GRID_PARAM,
    float* X,
    const float* CosSin,
    InkVisionAxialRopeParams p
) {
    uint gid = thread_position_in_grid().x;
    uint half_hd = p.head_dim >> 1u;
    uint total_pairs = p.seq_len * p.num_heads * half_hd;
    if (gid >= total_pairs) return;
    uint pair = gid % half_hd;
    uint ht = gid / half_hd;
    uint tok = ht / p.num_heads;
    uint x_base = ht * p.head_dim + (pair << 1u);
    uint cs_base = (tok * half_hd + pair) << 1u;
    float c = CosSin[cs_base];
    float s = CosSin[cs_base + 1u];
    float x0 = X[x_base];
    float x1 = X[x_base + 1u];
    X[x_base] = x0 * c - x1 * s;
    X[x_base + 1u] = x1 * c + x0 * s;
}

TENSA_KERNEL inkling2_vision_layerscale_add_f32(
    TENSA_GRID_PARAM,
    float* H,
    const float* Delta,
    const float* Gamma,
    InkVisionRowParams p
) {
    uint gid = thread_position_in_grid().x;
    uint total = p.seq_len * p.hidden_dim;
    if (gid >= total) return;
    uint col = gid % p.hidden_dim;
    H[gid] += Delta[gid] * Gamma[col];
}

TENSA_KERNEL inkling2_vision_gelu_erf_f32(
    TENSA_GRID_PARAM,
    float* X,
    InkElemParams p
) {
    uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    X[gid] = tensa_gelu_exact_f32(X[gid]);
}

TENSA_KERNEL inkling2_vision_merge_spatial_f32(
    TENSA_GRID_PARAM,
    const float* H,
    float* Out,
    InkVisionMergeParams p
) {
    uint gid = thread_position_in_grid().x;
    uint out_h = p.grid_h / p.merge_size;
    uint out_w = p.grid_w / p.merge_size;
    uint sub_n = p.merge_size * p.merge_size;
    uint total = out_h * out_w * sub_n * p.hidden_dim;
    if (gid >= total) return;
    uint col = gid % p.hidden_dim;
    uint rem = gid / p.hidden_dim;
    uint sub = rem % sub_n;
    uint tok = rem / sub_n;
    uint oy = tok / out_w;
    uint ox = tok % out_w;
    uint dy = sub / p.merge_size;
    uint dx = sub % p.merge_size;
    uint py = oy * p.merge_size + dy;
    uint px = ox * p.merge_size + dx;
    uint src_idx = (1u + py * p.grid_w + px) * p.hidden_dim + col;
    Out[gid] = H[src_idx];
}

// ============================================================================
// Official Inkling-2 MTP (DFlare 3-Layer Bidirectional + Markov RNN-Hidden)
// ============================================================================

struct InkMtpMixParams {
    uint rows;
    uint tap_stride;
    uint row_offset;
    uint hidden_dim;
    float alpha0;
    float alpha1;
    float alpha2;
    float alpha3;
    float eps;
    uint pad;
};

struct InkMtpRopeParams {
    uint rows;
    uint n_heads;
    uint head_dim;
    uint pos_offset;
    float eps;
    float rope_theta;
};

struct InkMtpCtxAppendParams {
    uint rows;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint ring_cap;
    uint max_cap;
};

struct InkMtpBidirAttnParams {
    uint block_len;
    uint ctx_len;
    uint ctx_start_pos;
    uint ring_cap;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    float scale;
};

struct InkMtpMarkovParams {
    uint step;
    uint vocab_size;
    uint rank;
    uint num_tgs;
};

TENSA_KERNEL inkling2_mtp_dflare_mix_norm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* AllTaps,
    const bf16_t* Gamma,
    bf16_t* Out,
    InkMtpMixParams p
) {
    uint r = threadgroup_position_in_grid().x;
    uint lane = threadIdx.x & 31u;
    if (r >= p.rows) return;
    ulong plane = static_cast<ulong>(p.tap_stride) * p.hidden_dim;
    ulong row_off = static_cast<ulong>(p.row_offset + r) * p.hidden_dim;
    const bf16_t* t0 = AllTaps + row_off;
    const bf16_t* t1 = AllTaps + plane + row_off;
    const bf16_t* t2 = AllTaps + 2ull * plane + row_off;
    const bf16_t* t3 = AllTaps + 3ull * plane + row_off;
    bf16_t* dst = Out + static_cast<ulong>(r) * p.hidden_dim;

    float sum_sq = 0.0f;
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        float v = bf16_to_f32(t0[d]) * p.alpha0;
        v = fmaf(bf16_to_f32(t1[d]), p.alpha1, v);
        v = fmaf(bf16_to_f32(t2[d]), p.alpha2, v);
        v = fmaf(bf16_to_f32(t3[d]), p.alpha3, v);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float inv_rms = rsqrtf(simd_sum(sum_sq) / static_cast<float>(p.hidden_dim) + p.eps);
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        float v = bf16_to_f32(t0[d]) * p.alpha0;
        v = fmaf(bf16_to_f32(t1[d]), p.alpha1, v);
        v = fmaf(bf16_to_f32(t2[d]), p.alpha2, v);
        v = fmaf(bf16_to_f32(t3[d]), p.alpha3, v);
        dst[d] = f32_to_bf16(v * inv_rms * bf16_to_f32(Gamma[d]));
    }
}

TENSA_KERNEL inkling2_mtp_head_norm_rope_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* Gamma,
    bf16_t* Out,
    InkMtpRopeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint r = tgid.y;
    if (h >= p.n_heads || r >= p.rows) return;
    ulong base = (static_cast<ulong>(r) * p.n_heads + h) * p.head_dim;
    const bf16_t* src = X + base;
    bf16_t* dst = Out + base;

    float sum_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = bf16_to_f32(src[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float inv_rms = rsqrtf(simd_sum(sum_sq) / static_cast<float>(p.head_dim) + p.eps);
    uint half_hd = p.head_dim >> 1u;
    float pos = static_cast<float>(p.pos_offset + r);
    for (uint i = lane; i < half_hd; i += 32u) {
        float x0 = bf16_to_f32(src[i]) * inv_rms * bf16_to_f32(Gamma[i]);
        float x1 = bf16_to_f32(src[i + half_hd]) * inv_rms * bf16_to_f32(Gamma[i + half_hd]);
        float inv_freq = powf(p.rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(p.head_dim));
        float angle = pos * inv_freq;
        float c = cosf(angle);
        float s = sinf(angle);
        dst[i] = f32_to_bf16(x0 * c - x1 * s);
        dst[i + half_hd] = f32_to_bf16(x1 * c + x0 * s);
    }
}

TENSA_KERNEL inkling2_mtp_ctx_append_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* KIn,
    const bf16_t* VIn,
    bf16_t* KCache,
    bf16_t* VCache,
    InkMtpCtxAppendParams p
) {
    uint gid = thread_position_in_grid().x;
    uint row_elems = p.n_kv_heads * p.head_dim;
    uint total = p.rows * row_elems;
    if (gid >= total) return;
    uint r = gid / row_elems;
    uint col = gid % row_elems;
    uint pos = p.start_pos + r;
    uint dst_row = (p.ring_cap > 0u) ? (pos % p.ring_cap) : pos;
    if (dst_row >= p.max_cap) return;
    ulong dst_idx = static_cast<ulong>(dst_row) * row_elems + col;
    KCache[dst_idx] = KIn[gid];
    VCache[dst_idx] = VIn[gid];
}

TENSA_KERNEL inkling2_mtp_bidir_gqa_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Q,
    const bf16_t* KCtx,
    const bf16_t* VCtx,
    const bf16_t* KBlk,
    const bf16_t* VBlk,
    bf16_t* Out,
    InkMtpBidirAttnParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint qi = tgid.y;
    if (h >= p.n_heads || qi >= p.block_len) return;
    uint gqa = p.n_heads / p.n_kv_heads;
    uint kvh = h / gqa;
    ulong kv_stride = static_cast<ulong>(p.n_kv_heads) * p.head_dim;
    ulong kvh_off = static_cast<ulong>(kvh) * p.head_dim;
    const bf16_t* q_ptr = Q + (static_cast<ulong>(qi) * p.n_heads + h) * p.head_dim;
    bf16_t* o_ptr = Out + (static_cast<ulong>(qi) * p.n_heads + h) * p.head_dim;

    uint total_kv = p.ctx_len + p.block_len;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint t = 0u; t < total_kv; ++t) {
        const bf16_t* kp;
        const bf16_t* vp;
        if (t < p.ctx_len) {
            uint pos = p.ctx_start_pos + t;
            uint row = (p.ring_cap > 0u) ? (pos % p.ring_cap) : pos;
            ulong off = static_cast<ulong>(row) * kv_stride + kvh_off;
            kp = KCtx + off;
            vp = VCtx + off;
        } else {
            ulong off = static_cast<ulong>(t - p.ctx_len) * kv_stride + kvh_off;
            kp = KBlk + off;
            vp = VBlk + off;
        }
        float acc = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            acc = fmaf(bf16_to_f32(q_ptr[d]), bf16_to_f32(kp[d]), acc);
        }
        float score = simd_sum(acc) * p.scale;
        float new_m = fmaxf(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_m);
        float w = expf(score - new_m);
        for (uint d = lane, idx = 0u; d < p.head_dim; d += 32u, ++idx) {
            o_acc[idx] = fmaf(bf16_to_f32(vp[d]), w, o_acc[idx] * alpha);
        }
        l_sum = l_sum * alpha + w;
        m_max = new_m;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint d = lane, idx = 0u; d < p.head_dim; d += 32u, ++idx) {
        o_ptr[d] = f32_to_bf16(o_acc[idx] * inv_l);
    }
}

struct InkMtpBidirSplitParams {
    uint block_len;
    uint ctx_len;
    uint ctx_start_pos;
    uint ring_cap;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint num_splits;
    float scale;
    uint pad;
};

TENSA_KERNEL inkling2_mtp_bidir_gqa3_split_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Q,
    const bf16_t* KCtx,
    const bf16_t* VCtx,
    const bf16_t* KBlk,
    const bf16_t* VBlk,
    float* PartialO,
    float* PartialM,
    float* PartialL,
    InkMtpBidirSplitParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint kvh = tgid.x;
    uint qi = tgid.y;
    uint sp = tgid.z;
    if (kvh >= p.n_kv_heads || qi >= p.block_len || sp >= p.num_splits || sgitg >= 3u) return;

    uint h = kvh * 3u + sgitg;
    uint total_kv = p.ctx_len + p.block_len;
    uint chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
    uint t_start = sp * chunk;
    uint t_end = (t_start + chunk < total_kv) ? (t_start + chunk) : total_kv;

    ulong kv_stride = static_cast<ulong>(p.n_kv_heads) * 128ull;
    ulong kvh_off = static_cast<ulong>(kvh) * 128ull;
    const bf16_t* q_ptr = Q + (static_cast<ulong>(qi) * p.n_heads + h) * 128ull;

    uint d4 = lane << 2u;
    float4 qv = bf16x4_to_f32x4(q_ptr + d4);
    float4 ov = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        const bf16_t* kp;
        const bf16_t* vp;
        if (t < p.ctx_len) {
            uint pos = p.ctx_start_pos + t;
            uint row = (p.ring_cap > 0u) ? (pos % p.ring_cap) : pos;
            ulong off = static_cast<ulong>(row) * kv_stride + kvh_off;
            kp = KCtx + off;
            vp = VCtx + off;
        } else {
            ulong off = static_cast<ulong>(t - p.ctx_len) * kv_stride + kvh_off;
            kp = KBlk + off;
            vp = VBlk + off;
        }
        float score = simd_sum(tensa_dot4(qv, bf16x4_to_f32x4(kp + d4))) * p.scale;
        float new_m = fmaxf(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_m);
        float w = expf(score - new_m);
        float4 vv = bf16x4_to_f32x4(vp + d4);
        ov.x = fmaf(vv.x, w, ov.x * alpha);
        ov.y = fmaf(vv.y, w, ov.y * alpha);
        ov.z = fmaf(vv.z, w, ov.z * alpha);
        ov.w = fmaf(vv.w, w, ov.w * alpha);
        l_sum = l_sum * alpha + w;
        m_max = new_m;
    }

    ulong slot = (static_cast<ulong>(qi) * p.n_heads + h) * p.num_splits + sp;
    float* po = PartialO + slot * 128ull;
    po[d4] = ov.x;
    po[d4 + 1u] = ov.y;
    po[d4 + 2u] = ov.z;
    po[d4 + 3u] = ov.w;
    if (lane == 0u) {
        PartialM[slot] = m_max;
        PartialL[slot] = l_sum;
    }
}

TENSA_KERNEL inkling2_mtp_bidir_gqa_reduce_bf16(
    TENSA_GRID_PARAM,
    const float* PartialO,
    const float* PartialM,
    const float* PartialL,
    bf16_t* Out,
    InkMtpBidirSplitParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint qi = tgid.y;
    if (h >= p.n_heads || qi >= p.block_len) return;

    ulong base_slot = (static_cast<ulong>(qi) * p.n_heads + h) * p.num_splits;
    float global_m = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        global_m = fmaxf(global_m, PartialM[base_slot + sp]);
    }

    uint d4 = lane << 2u;
    float4 ov = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float total_l = 0.0f;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float m_sp = PartialM[base_slot + sp];
        if (m_sp == -INFINITY) continue;
        float w = expf(m_sp - global_m);
        total_l += PartialL[base_slot + sp] * w;
        const float* po = PartialO + (base_slot + sp) * 128ull + d4;
        ov.x = fmaf(po[0], w, ov.x);
        ov.y = fmaf(po[1], w, ov.y);
        ov.z = fmaf(po[2], w, ov.z);
        ov.w = fmaf(po[3], w, ov.w);
    }

    float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
    bf16_t* o_ptr = Out + (static_cast<ulong>(qi) * p.n_heads + h) * 128ull;
    o_ptr[d4] = f32_to_bf16(ov.x * inv_l);
    o_ptr[d4 + 1u] = f32_to_bf16(ov.y * inv_l);
    o_ptr[d4 + 2u] = f32_to_bf16(ov.z * inv_l);
    o_ptr[d4 + 3u] = f32_to_bf16(ov.w * inv_l);
}

TENSA_KERNEL inkling2_mtp_add_norm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* Res,
    const bf16_t* Gamma,
    bf16_t* Carried,
    bf16_t* Normed,
    InkRmsNormParams p
) {
    uint r = threadgroup_position_in_grid().x;
    uint lane = threadIdx.x & 31u;
    if (r >= p.num_rows) return;
    ulong base = static_cast<ulong>(r) * p.dim;
    const bf16_t* xr = X + base;
    const bf16_t* rr = Res + base;
    bf16_t* cr = Carried + base;
    bf16_t* nr = Normed + base;
    bool has_res = (p.pad != 0u);

    float sum_sq = 0.0f;
    for (uint d = lane; d < p.dim; d += 32u) {
        float v = bf16_to_f32(xr[d]) + (has_res ? bf16_to_f32(rr[d]) : 0.0f);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float inv_rms = rsqrtf(simd_sum(sum_sq) / static_cast<float>(p.dim) + p.eps);
    for (uint d = lane; d < p.dim; d += 32u) {
        float v = bf16_to_f32(xr[d]) + (has_res ? bf16_to_f32(rr[d]) : 0.0f);
        cr[d] = f32_to_bf16(v);
        nr[d] = f32_to_bf16(v * inv_rms * bf16_to_f32(Gamma[d]));
    }
}

TENSA_KERNEL inkling2_mtp_swiglu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Gate,
    const bf16_t* Up,
    bf16_t* Out,
    InkElemParams p
) {
    uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    float g = bf16_to_f32(Gate[gid]);
    float u = bf16_to_f32(Up[gid]);
    float sig = (g >= -80.0f) ? tensa_sigmoid_f32(g) : 0.0f;
    Out[gid] = f32_to_bf16((g * sig) * u);
}

TENSA_KERNEL inkling2_mtp_concat_ctx_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* Newest,
    bf16_t* Out,
    InkVisionRowParams p
) {
    uint gid = thread_position_in_grid().x;
    uint row_w = p.hidden_dim * 2u;
    uint total = p.seq_len * row_w;
    if (gid >= total) return;
    uint r = gid / row_w;
    uint col = gid % row_w;
    if (col < p.hidden_dim) {
        Out[gid] = X[static_cast<ulong>(r) * p.hidden_dim + col];
    } else {
        Out[gid] = Newest[col - p.hidden_dim];
    }
}

TENSA_KERNEL inkling2_mtp_add_bias_f32(
    TENSA_GRID_PARAM,
    float* X,
    const float* Bias,
    InkVisionRowParams p
) {
    uint gid = thread_position_in_grid().x;
    uint total = p.seq_len * p.hidden_dim;
    if (gid >= total) return;
    X[gid] += Bias[gid % p.hidden_dim];
}

TENSA_KERNEL inkling2_mtp_rnn_step_bf16(
    TENSA_GRID_PARAM,
    const uint* PrevTok,
    const bf16_t* MarkovW1,
    const bf16_t* RnnStateW,
    const float* Hidden,
    bf16_t* State,
    bf16_t* Latent,
    InkMtpMarkovParams p
) {
    __shared__ float tg_in[512];
    uint tid = threadIdx.x;
    uint r = p.rank;
    uint tok = PrevTok[0];
    if (tok >= p.vocab_size) tok = 0u;
    if (tid < r) {
        tg_in[tid] = bf16_to_f32(State[tid]);
        tg_in[r + tid] = bf16_to_f32(MarkovW1[static_cast<ulong>(tok) * r + tid]);
    }
    __syncthreads();

    if (tid < r) {
        uint in_dim = r * 2u;
        const bf16_t* wg = RnnStateW + static_cast<ulong>(tid) * in_dim;
        const bf16_t* wc = RnnStateW + static_cast<ulong>(r + tid) * in_dim;
        const bf16_t* wo = RnnStateW + static_cast<ulong>(2u * r + tid) * in_dim;
        const float* h_row = Hidden + static_cast<ulong>(p.step) * (3u * r);

        float ag = 0.0f, ac = 0.0f, ao = 0.0f;
        for (uint k = 0u; k < in_dim; ++k) {
            float xv = tg_in[k];
            ag = fmaf(xv, bf16_to_f32(wg[k]), ag);
            ac = fmaf(xv, bf16_to_f32(wc[k]), ac);
            ao = fmaf(xv, bf16_to_f32(wo[k]), ao);
        }
        float g_raw = bf16_to_f32(f32_to_bf16(ag + h_row[tid]));
        float c_raw = bf16_to_f32(f32_to_bf16(ac + h_row[r + tid]));
        float o_raw = bf16_to_f32(f32_to_bf16(ao + h_row[2u * r + tid]));

        float g_sig = (g_raw >= -80.0f) ? tensa_sigmoid_f32(g_raw) : 0.0f;
        float g_bf = bf16_to_f32(f32_to_bf16(g_sig));
        float c_bf = bf16_to_f32(f32_to_bf16(tanhf(c_raw)));
        float s_new = fmaf(g_bf, tg_in[tid], (1.0f - g_bf) * c_bf);
        State[tid] = f32_to_bf16(s_new);
        Latent[tid] = f32_to_bf16(tanhf(o_raw));
    }
}

TENSA_KERNEL inkling2_mtp_markov_argmax_stage1_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Base,
    const bf16_t* FoldBias,
    const bf16_t* FoldWeight,
    const bf16_t* Latent,
    float* PartialVal,
    uint* PartialIdx,
    InkMtpMarkovParams p
) {
    __shared__ float tg_lat[256];
    __shared__ float sg_val[4];
    __shared__ uint sg_idx[4];
    uint tgid = threadgroup_position_in_grid().x;
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint tid = threadIdx.x;
    for (uint i = tid; i < p.rank; i += 128u) {
        tg_lat[i] = bf16_to_f32(Latent[i]);
    }
    __syncthreads();

    uint chunk = (p.vocab_size + p.num_tgs - 1u) / p.num_tgs;
    uint v_start = tgid * chunk;
    uint v_end = (v_start + chunk < p.vocab_size) ? (v_start + chunk) : p.vocab_size;
    const bf16_t* base_row = Base + static_cast<ulong>(p.step) * p.vocab_size;

    float best_v = -INFINITY;
    uint best_i = 0u;
    uint r4 = p.rank >> 2u;
    for (uint v = v_start + sgitg; v < v_end; v += 4u) {
        const bf16_t* w_row = FoldWeight + static_cast<ulong>(v) * p.rank;
        float acc = 0.0f;
        for (uint i = lane; i < r4; i += 32u) {
            uint k0 = i << 2u;
            float4 lv = make_float4(tg_lat[k0], tg_lat[k0 + 1u], tg_lat[k0 + 2u], tg_lat[k0 + 3u]);
            acc += tensa_dot4(lv, bf16x4_to_f32x4(w_row + k0));
        }
        float total = simd_sum(acc);
        if (lane == 0u) {
            float val = bf16_to_f32(base_row[v]) + bf16_to_f32(FoldBias[v]) + total;
            if (val > best_v) {
                best_v = val;
                best_i = v;
            }
        }
    }
    if (lane == 0u) {
        sg_val[sgitg] = best_v;
        sg_idx[sgitg] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv = sg_val[0];
        uint bi = sg_idx[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (sg_val[s] > bv) {
                bv = sg_val[s];
                bi = sg_idx[s];
            }
        }
        PartialVal[tgid] = bv;
        PartialIdx[tgid] = bi;
    }
}

TENSA_KERNEL inkling2_mtp_markov_argmax_stage2_u32(
    TENSA_GRID_PARAM,
    const float* PartialVal,
    const uint* PartialIdx,
    uint* PrevTok,
    uint* OutTokens,
    InkMtpMarkovParams p
) {
    __shared__ float tg_v[256];
    __shared__ uint tg_i[256];
    uint tid = threadIdx.x;
    float bv = -INFINITY;
    uint bi = 0u;
    for (uint i = tid; i < p.num_tgs; i += 256u) {
        float v = PartialVal[i];
        if (v > bv) {
            bv = v;
            bi = PartialIdx[i];
        }
    }
    tg_v[tid] = bv;
    tg_i[tid] = bi;
    __syncthreads();
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride && tg_v[tid + stride] > tg_v[tid]) {
            tg_v[tid] = tg_v[tid + stride];
            tg_i[tid] = tg_i[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        PrevTok[0] = tg_i[0];
        OutTokens[p.step] = tg_i[0];
    }
}

struct InkSconvRestoreParams {
    uint num_slots;
    uint kv_dim;
    uint hidden_dim;
    uint hist;
    uint max_verify;
    uint accepted;
};

TENSA_KERNEL inkling2_sconv_restore_prefix_f32(
    TENSA_GRID_PARAM,
    const float* Checkpoint,
    const bf16_t* Trace,
    float* Active,
    InkSconvRestoreParams p
) {
    uint gid = thread_position_in_grid().x;
    uint slot_ch = 2u * p.kv_dim + 2u * p.hidden_dim;
    uint total = p.num_slots * slot_ch;
    if (gid >= total) return;
    uint slot = gid / slot_ch;
    uint ch = gid % slot_ch;

    uint sub_off_ch;
    uint c_dim;
    uint c;
    if (ch < p.kv_dim) {
        sub_off_ch = 0u;
        c_dim = p.kv_dim;
        c = ch;
    } else if (ch < 2u * p.kv_dim) {
        sub_off_ch = p.kv_dim;
        c_dim = p.kv_dim;
        c = ch - p.kv_dim;
    } else if (ch < 2u * p.kv_dim + p.hidden_dim) {
        sub_off_ch = 2u * p.kv_dim;
        c_dim = p.hidden_dim;
        c = ch - 2u * p.kv_dim;
    } else {
        sub_off_ch = 2u * p.kv_dim + p.hidden_dim;
        c_dim = p.hidden_dim;
        c = ch - (2u * p.kv_dim + p.hidden_dim);
    }

    ulong ck_base = (static_cast<ulong>(slot) * slot_ch + sub_off_ch) * p.hist;
    ulong tr_base = (static_cast<ulong>(slot) * slot_ch + sub_off_ch) * p.max_verify;

    for (uint h = 0u; h < p.hist; ++h) {
        int rel = static_cast<int>(p.accepted) - static_cast<int>(p.hist - h);
        float val;
        if (rel < 0) {
            uint ck_h = static_cast<uint>(static_cast<int>(p.hist) + rel);
            val = Checkpoint[ck_base + static_cast<ulong>(ck_h) * c_dim + c];
        } else {
            val = bf16_to_f32(Trace[tr_base + static_cast<ulong>(rel) * c_dim + c]);
        }
        Active[ck_base + static_cast<ulong>(h) * c_dim + c] = val;
    }
}
