// Generic audio encoder inference frontend CUDA kernels (FP16 & BF16 activations, FP32 acc)
// for `tensa-ops` (`clade:DES-509`).
//
// 1:1 ABI and mathematical parity with `crates/ops/shaders/audio_infer.metal`.

#include "common.cuh"

struct AudioInferIm2ColParams {
    uint B;
    uint H_in;
    uint W_in;
    uint C_in;
    uint H_out;
    uint W_out;
};

struct AudioInferGemmParams {
    uint M;
    uint N;
    uint K;
    uint has_bias;
    uint apply_gelu;
    uint add_residual;
};

struct AudioInferConvReorderParams {
    uint B;
    uint F;
    uint T;
    uint C;
};

struct AudioInferPosEmbChunkParams {
    uint B;
    uint T;
    uint D;
    uint last_valid_t;
};

struct AudioInferNormParams {
    uint M;
    uint D;
    float eps;
};

struct AudioInferBiasActParams {
    uint M;
    uint N;
    uint mode;
};

struct AudioInferWindowedMhaParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint win_size;
    float scale;
};

namespace tensa_audio_infer_detail {

template <typename ActT>
static __device__ __forceinline__ void im2col_3x3_s2_p1_impl(
    const ActT* inp,
    ActT* out,
    const AudioInferIm2ColParams p,
    const uint3 gid
) {
    uint col = gid.x;
    uint row = gid.y;
    uint K = 9u * p.C_in;
    uint M = p.B * p.H_out * p.W_out;
    if (col >= K || row >= M) return;

    uint hw_out = p.H_out * p.W_out;
    uint b = row / hw_out;
    uint rem = row - b * hw_out;
    uint ho = rem / p.W_out;
    uint wo = rem - ho * p.W_out;

    uint k_idx = col / p.C_in;
    uint c = col - k_idx * p.C_in;
    uint kh = k_idx / 3u;
    uint kw = k_idx - kh * 3u;

    int hi = static_cast<int>(ho * 2u + kh) - 1;
    int wi = static_cast<int>(wo * 2u + kw) - 1;

    ActT val = ActT(0.0f);
    if (hi >= 0 && hi < static_cast<int>(p.H_in) && wi >= 0 && wi < static_cast<int>(p.W_in)) {
        ulong src = (((static_cast<ulong>(b) * p.H_in + static_cast<ulong>(hi)) * p.W_in
                     + static_cast<ulong>(wi)) * p.C_in) + c;
        val = inp[src];
    }
    out[static_cast<ulong>(row) * K + col] = val;
}

template <typename ActT>
static __device__ __forceinline__ void gemm_tiled_impl(
    const ActT* x,
    const ActT* w,
    const ActT* bias,
    ActT* y,
    const AudioInferGemmParams p,
    const uint3 tg_id,
    uint tid
) {
    constexpr uint BM = 32u, BN = 32u, BK = 32u, PAD = 33u;
    uint n0 = tg_id.x * BN;
    uint m0 = tg_id.y * BM;
    if (n0 >= p.N || m0 >= p.M) return;

    __shared__ float sA[BM * PAD];
    __shared__ float sB[BN * PAD];

    uint tr = tid >> 3;
    uint tc = tid & 7u;
    uint row_local = tid >> 2;
    uint k_chunk = (tid & 3u) << 3;

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    for (uint k_base = 0; k_base < p.K; k_base += BK) {
        uint m_abs = m0 + row_local;
        uint n_abs = n0 + row_local;
#pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            uint k = k_base + k_chunk + j;
            sA[row_local * PAD + k_chunk + j] = (m_abs < p.M && k < p.K)
                ? static_cast<float>(x[static_cast<ulong>(m_abs) * p.K + k])
                : 0.0f;
            sB[row_local * PAD + k_chunk + j] = (n_abs < p.N && k < p.K)
                ? static_cast<float>(w[static_cast<ulong>(n_abs) * p.K + k])
                : 0.0f;
        }
        __syncthreads();
        for (uint kk = 0; kk < BK; ++kk) {
            float av0 = sA[(tr * 2u + 0u) * PAD + kk];
            float av1 = sA[(tr * 2u + 1u) * PAD + kk];
#pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                float bv = sB[(tc * 4u + j) * PAD + kk];
                acc[0][j] = fmaf(av0, bv, acc[0][j]);
                acc[1][j] = fmaf(av1, bv, acc[1][j]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint i = 0; i < 2u; ++i) {
        uint gm = m0 + tr * 2u + i;
        if (gm >= p.M) continue;
#pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            uint gn = n0 + tc * 4u + j;
            if (gn >= p.N) continue;
            float val = acc[i][j];
            if (p.has_bias != 0u) {
                val += static_cast<float>(bias[gn]);
            }
            if (p.apply_gelu != 0u) {
                val = tensa_gelu_exact_f32(val);
            }
            ulong dst = static_cast<ulong>(gm) * p.N + gn;
            if (p.add_residual != 0u) {
                y[dst] = ActT(static_cast<float>(y[dst]) + val);
            } else {
                y[dst] = ActT(val);
            }
        }
    }
}

template <typename ActT>
static __device__ __forceinline__ void layer_norm_impl(
    const ActT* x,
    const ActT* w,
    const ActT* b,
    ActT* y,
    const AudioInferNormParams p,
    uint tg_id,
    uint lane
) {
    uint m = tg_id;
    if (m >= p.M) return;
    const ActT* x_row = x + static_cast<ulong>(m) * p.D;
    ActT* y_row = y + static_cast<ulong>(m) * p.D;

    float sum = 0.0f;
    for (uint i = lane; i < p.D; i += 32u) {
        sum += static_cast<float>(x_row[i]);
    }
    float mean = simd_sum(sum) / static_cast<float>(p.D);

    float sq_sum = 0.0f;
    for (uint i = lane; i < p.D; i += 32u) {
        float d = static_cast<float>(x_row[i]) - mean;
        sq_sum = fmaf(d, d, sq_sum);
    }
    float inv_std = rsqrtf(simd_sum(sq_sum) / static_cast<float>(p.D) + p.eps);

    for (uint i = lane; i < p.D; i += 32u) {
        float v = static_cast<float>(x_row[i]);
        float wi = static_cast<float>(w[i]);
        float bi = static_cast<float>(b[i]);
        y_row[i] = ActT(fmaf((v - mean) * inv_std, wi, bi));
    }
}

template <typename ActT>
static __device__ __forceinline__ void windowed_mha_impl(
    const ActT* qkv,
    ActT* out,
    const AudioInferWindowedMhaParams p,
    const uint3 tg_id,
    uint lane
) {
    uint h = tg_id.x;
    uint m = tg_id.y;
    if (h >= p.n_heads || m >= p.seq_len) return;

    uint D = p.n_heads * p.head_dim;
    uint qkv_stride = 3u * D;
    uint win_start = (m / p.win_size) * p.win_size;
    uint win_end = (win_start + p.win_size) < p.seq_len ? (win_start + p.win_size) : p.seq_len;

    uint elems = p.head_dim >> 5;
    uint d_off = lane * elems;

    const ActT* q_ptr = qkv + static_cast<ulong>(m) * qkv_stride + (h * p.head_dim + d_off);
    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint e = 0; e < elems; ++e) {
        qv[e] = static_cast<float>(q_ptr[e]);
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint t = win_start; t < win_end; ++t) {
        const ActT* row = qkv + static_cast<ulong>(t) * qkv_stride;
        const ActT* k_ptr = row + (D + h * p.head_dim + d_off);
        const ActT* v_ptr = row + (2u * D + h * p.head_dim + d_off);

        float part = 0.0f;
        for (uint e = 0; e < elems; ++e) {
            part = fmaf(qv[e], static_cast<float>(k_ptr[e]), part);
        }
        float score = simd_sum(part) * p.scale;

        float new_max = fmaxf(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_max);
        float beta = expf(score - new_max);
        l_sum = l_sum * alpha + beta;
        m_max = new_max;

        for (uint e = 0; e < elems; ++e) {
            ov[e] = fmaf(ov[e], alpha, beta * static_cast<float>(v_ptr[e]));
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    ActT* o_ptr = out + static_cast<ulong>(m) * D + (h * p.head_dim + d_off);
    for (uint e = 0; e < elems; ++e) {
        o_ptr[e] = ActT(ov[e] * inv_l);
    }
}

}  // namespace tensa_audio_infer_detail

#define DEFINE_CUDA_AUDIO_INFER_FAMILY(SUFFIX, ACT_T)                          \
    TENSA_KERNEL audio_infer_im2col_3x3_s2_p1_##SUFFIX(                        \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* inp,                                                      \
        ACT_T* out,                                                            \
        AudioInferIm2ColParams p                                               \
    ) {                                                                        \
        tensa_audio_infer_detail::im2col_3x3_s2_p1_impl<ACT_T>(                \
            inp, out, p, thread_position_in_grid()                             \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL audio_infer_gemm_tiled_##SUFFIX(                              \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* x,                                                        \
        const ACT_T* w,                                                        \
        const ACT_T* bias,                                                     \
        ACT_T* y,                                                              \
        AudioInferGemmParams p                                                 \
    ) {                                                                        \
        tensa_audio_infer_detail::gemm_tiled_impl<ACT_T>(                      \
            x, w, bias, y, p, threadgroup_position_in_grid(),                  \
            thread_index_in_threadgroup()                                      \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL audio_infer_conv_reorder_##SUFFIX(                            \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* inp,                                                      \
        ACT_T* out,                                                            \
        AudioInferConvReorderParams p                                          \
    ) {                                                                        \
        const uint3 gid = thread_position_in_grid();                           \
        uint cf = gid.x;                                                       \
        uint bt = gid.y;                                                       \
        uint CF = p.C * p.F;                                                   \
        uint BT = p.B * p.T;                                                   \
        if (cf >= CF || bt >= BT) return;                                      \
        uint b = bt / p.T;                                                     \
        uint t = bt - b * p.T;                                                 \
        uint c = cf / p.F;                                                     \
        uint f = cf - c * p.F;                                                 \
        ulong src = (((static_cast<ulong>(b) * p.F + f) * p.T + t) * p.C) + c; \
        out[static_cast<ulong>(bt) * CF + cf] = inp[src];                      \
    }                                                                          \
    TENSA_KERNEL audio_infer_add_pos_emb_chunks_##SUFFIX(                      \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* inp,                                                      \
        const ACT_T* pos_emb,                                                  \
        ACT_T* out,                                                            \
        AudioInferPosEmbChunkParams p                                          \
    ) {                                                                        \
        const uint3 gid = thread_position_in_grid();                           \
        uint d = gid.x;                                                        \
        uint row = gid.y;                                                      \
        uint total_rows = (p.B > 1u) ? ((p.B - 1u) * p.T + p.last_valid_t) : p.last_valid_t; \
        if (d >= p.D || row >= total_rows) return;                             \
        uint t = row % p.T;                                                    \
        out[static_cast<ulong>(row) * p.D + d] = ACT_T(                        \
            static_cast<float>(inp[static_cast<ulong>(row) * p.D + d])         \
          + static_cast<float>(pos_emb[static_cast<ulong>(t) * p.D + d])       \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL audio_infer_layer_norm_##SUFFIX(                              \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* x,                                                        \
        const ACT_T* w,                                                        \
        const ACT_T* b,                                                        \
        ACT_T* y,                                                              \
        AudioInferNormParams p                                                 \
    ) {                                                                        \
        tensa_audio_infer_detail::layer_norm_impl<ACT_T>(                      \
            x, w, b, y, p, threadgroup_position_in_grid().x,                   \
            thread_index_in_simdgroup()                                        \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL audio_infer_add_bias_act_##SUFFIX(                            \
        TENSA_GRID_PARAM,                                                      \
        ACT_T* y,                                                              \
        const ACT_T* bias,                                                     \
        const ACT_T* delta,                                                    \
        AudioInferBiasActParams p                                              \
    ) {                                                                        \
        const uint3 gid = thread_position_in_grid();                           \
        if (gid.x >= p.N || gid.y >= p.M) return;                              \
        ulong idx = static_cast<ulong>(gid.y) * p.N + gid.x;                   \
        float b = static_cast<float>(bias[gid.x]);                             \
        if (p.mode == 0u) {                                                    \
            y[idx] = ACT_T(static_cast<float>(y[idx]) + b);                    \
        } else if (p.mode == 1u) {                                             \
            y[idx] = ACT_T(tensa_gelu_exact_f32(static_cast<float>(y[idx]) + b)); \
        } else {                                                               \
            y[idx] = ACT_T(                                                    \
                static_cast<float>(y[idx]) + static_cast<float>(delta[idx]) + b \
            );                                                                 \
        }                                                                      \
    }                                                                          \
    TENSA_KERNEL audio_infer_windowed_mha_##SUFFIX(                            \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* qkv,                                                      \
        ACT_T* out,                                                            \
        AudioInferWindowedMhaParams p                                          \
    ) {                                                                        \
        tensa_audio_infer_detail::windowed_mha_impl<ACT_T>(                    \
            qkv, out, p, threadgroup_position_in_grid(),                       \
            thread_index_in_simdgroup()                                        \
        );                                                                     \
    }

DEFINE_CUDA_AUDIO_INFER_FAMILY(f16, half)
DEFINE_CUDA_AUDIO_INFER_FAMILY(bf16, bfloat)
