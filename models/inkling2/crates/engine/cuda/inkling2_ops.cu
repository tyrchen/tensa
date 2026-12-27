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
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        float v = bf16_to_f32(src[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float inv_rms = rsqrtf(simd_sum(sum_sq) / static_cast<float>(p.hidden_dim) + p.eps);
    for (uint d = lane; d < p.hidden_dim; d += 32u) {
        dst[d] = f32_to_bf16(bf16_to_f32(src[d]) * inv_rms * bf16_to_f32(Gamma[d]));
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
    for (uint d = lane; d < p.dim; d += 32u) {
        float v = xr[d];
        sum_sq = fmaf(v, v, sum_sq);
    }
    float inv_rms = rsqrtf(simd_sum(sum_sq) / static_cast<float>(p.dim) + p.eps);
    for (uint d = lane; d < p.dim; d += 32u) {
        yr[d] = f32_to_bf16(xr[d] * inv_rms * bf16_to_f32(Gamma[d]));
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
    for (uint d = lane; d < p.dim; d += 32u) {
        float v = bf16_to_f32(xr[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float inv_rms = rsqrtf(simd_sum(sum_sq) / static_cast<float>(p.dim) + p.eps);
    for (uint d = lane; d < p.dim; d += 32u) {
        yr[d] = f32_to_bf16(bf16_to_f32(xr[d]) * inv_rms);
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
    if ((p.K & 7u) == 0u) {
        uint k8 = p.K >> 3;
        for (uint i = lane; i < k8; i += 32u) {
            uint base = i << 3;
            float4 xa = bf16x4_to_f32x4(A + base);
            float4 xb = bf16x4_to_f32x4(A + base + 4u);
            float4 wa = bf16x4_to_f32x4(w_row + base);
            float4 wb = bf16x4_to_f32x4(w_row + base + 4u);
            acc += dot(xa, wa) + dot(xb, wb);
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
    if ((p.K & 3u) == 0u) {
        uint k4 = p.K >> 2;
        for (uint i = lane; i < k4; i += 32u) {
            uint base = i << 2;
            float4 av = make_float4(A[base], A[base + 1u], A[base + 2u], A[base + 3u]);
            acc += dot(av, bf16x4_to_f32x4(w_row + base));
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
                acc0[mi] += dot(xa, w0a) + dot(xb, w0b);
                if (has_n1) acc1[mi] += dot(xa, w1a) + dot(xb, w1b);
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
                acc0[mi] += dot(xa, w0a) + dot(xb, w0b);
                if (has_n1) acc1[mi] += dot(xa, w1a) + dot(xb, w1b);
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
    if ((p.K & 3u) == 0u) {
        uint k4 = p.K >> 2;
        for (uint i = lane; i < k4; i += 32u) {
            uint base = i << 2;
            float4 w0v = bf16x4_to_f32x4(w0 + base);
            float4 w1v = has_n1 ? bf16x4_to_f32x4(w1 + base) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint mi = 0u; mi < m_cnt; ++mi) {
                const float* am = A + static_cast<ulong>(m0 + mi) * p.K + base;
                float4 av = make_float4(am[0], am[1], am[2], am[3]);
                acc0[mi] += dot(av, w0v);
                if (has_n1) acc1[mi] += dot(av, w1v);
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
    if (t >= p.num_tokens || lane != 0u || p.num_experts == 0u || p.num_experts > 256u
        || p.top_k == 0u || p.top_k > 16u || p.top_k > p.num_experts) return;

    const float* lr = Logits + static_cast<ulong>(t) * p.num_experts;
    float scores[256];
    float biased[256];
    bool picked[256];
    for (uint e = 0u; e < p.num_experts; ++e) {
        float x = lr[e];
        float s = (x >= -80.0f) ? tensa_sigmoid_f32(x) : 0.0f;
        scores[e] = s;
        biased[e] = (p.has_bias != 0u) ? (s + Bias[e]) : s;
        picked[e] = false;
    }

    uint sel_idx[16];
    float sel_w[16];
    float w_sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint best_e = 0u;
        bool found = false;
        float best_v = -INFINITY;
        for (uint e = 0u; e < p.num_experts; ++e) {
            if (picked[e]) continue;
            if (!found || biased[e] > best_v) {
                best_v = biased[e];
                best_e = e;
                found = true;
            }
        }
        picked[best_e] = true;
        sel_idx[k] = best_e;
        sel_w[k] = scores[best_e];
        w_sum += scores[best_e];
    }

    float inv_sum = p.route_scale / (w_sum + p.norm_eps);
    ulong out_base = static_cast<ulong>(t) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        TopKIdx[out_base + k] = sel_idx[k];
        TopKW[out_base + k] = sel_w[k] * inv_sum;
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
