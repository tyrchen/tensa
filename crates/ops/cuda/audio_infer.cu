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

// ---------------------------------------------------------------------------
// 8. CosyVoice3 / DiT / HiFT FP32 Audio Inference Primitives (clade:DES-526)
// ---------------------------------------------------------------------------

struct AudioInferAdaLnZeroParams {
    uint rows;
    uint dim;
    float eps;
    uint mode;
};

struct AudioInferCausalConv1dParams {
    uint c_in;
    uint c_out;
    uint seq_len;
    uint kernel_size;
    uint dilation;
    uint groups;
    uint cache_len;
    uint right_pad;
    uint has_bias;
};

struct AudioInferNsfSineParams {
    uint n_frames;
    uint upsample_scale;
    uint n_harmonics;
    float sample_rate;
    float sine_amp;
    float noise_std;
    float voiced_threshold;
    uint _pad;
};

struct AudioInferChunkCausalSdpaParams {
    uint batch;
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint chunk_size;
    int num_left_chunks;
    float scale;
    uint _pad;
};

TENSA_KERNEL audio_infer_adaln_zero_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* scale_or_gate,
    const float* shift_or_res,
    float* y,
    AudioInferAdaLnZeroParams p
) {
    const uint tg_id = threadgroup_position_in_grid().x;
    const uint lane = thread_index_in_simdgroup();
    if (tg_id >= p.rows) return;
    const ulong base = static_cast<ulong>(tg_id) * p.dim;
    if (p.mode == 1u) {
        for (uint d = lane; d < p.dim; d += 32u) {
            y[base + d] = shift_or_res[base + d] + scale_or_gate[d] * x[base + d];
        }
        return;
    }

    float sum = 0.0f;
    for (uint d = lane; d < p.dim; d += 32u) {
        sum += x[base + d];
    }
    float mean = simd_sum(sum) / static_cast<float>(p.dim);

    float var_sum = 0.0f;
    for (uint d = lane; d < p.dim; d += 32u) {
        float diff = x[base + d] - mean;
        var_sum += diff * diff;
    }
    float inv_std = rsqrtf(simd_sum(var_sum) / static_cast<float>(p.dim) + p.eps);

    for (uint d = lane; d < p.dim; d += 32u) {
        float norm = (x[base + d] - mean) * inv_std;
        y[base + d] = norm * (1.0f + scale_or_gate[d]) + shift_or_res[d];
    }
}

TENSA_KERNEL audio_infer_causal_conv1d_step_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* cache,
    const float* weight,
    const float* bias,
    float* y,
    AudioInferCausalConv1dParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint t = gid.x;
    const uint oc = gid.y;
    if (t >= p.seq_len || oc >= p.c_out) return;

    const uint c_in_per_group = p.c_in / p.groups;
    const uint c_out_per_group = p.c_out / p.groups;
    const uint g = oc / c_out_per_group;
    const uint ic_start = g * c_in_per_group;
    const int pad_span = static_cast<int>((p.kernel_size - 1u) * p.dilation);

    float acc = (p.has_bias != 0u) ? bias[oc] : 0.0f;
    for (uint ic_rel = 0u; ic_rel < c_in_per_group; ++ic_rel) {
        const uint ic = ic_start + ic_rel;
        const ulong x_row = static_cast<ulong>(ic) * p.seq_len;
        const ulong c_row = static_cast<ulong>(ic) * p.cache_len;
        const ulong w_row = (static_cast<ulong>(oc) * c_in_per_group + ic_rel) * p.kernel_size;
        for (uint k = 0u; k < p.kernel_size; ++k) {
            float sample = 0.0f;
            if (p.right_pad == 0u) {
                int pos = static_cast<int>(t) + static_cast<int>(k * p.dilation) - pad_span;
                if (pos >= 0 && pos < static_cast<int>(p.seq_len)) {
                    sample = x[x_row + pos];
                } else if (pos < 0 && p.cache_len > 0u) {
                    int c_idx = static_cast<int>(p.cache_len) + pos;
                    if (c_idx >= 0 && c_idx < static_cast<int>(p.cache_len)) {
                        sample = cache[c_row + c_idx];
                    }
                }
            } else {
                int pos = static_cast<int>(t) + static_cast<int>(k * p.dilation);
                if (pos >= 0 && pos < static_cast<int>(p.seq_len)) {
                    sample = x[x_row + pos];
                } else if (pos >= static_cast<int>(p.seq_len) && p.cache_len > 0u) {
                    int c_idx = pos - static_cast<int>(p.seq_len);
                    if (c_idx >= 0 && c_idx < static_cast<int>(p.cache_len)) {
                        sample = cache[c_row + c_idx];
                    }
                }
            }
            acc = fmaf(sample, weight[w_row + k], acc);
        }
    }
    y[static_cast<ulong>(oc) * p.seq_len + t] = acc;
}

TENSA_KERNEL audio_infer_nsf_sine_source_f32(
    TENSA_GRID_PARAM,
    const float* f0_frames,
    const float* phase_cum,
    const float* noise_in,
    float* sine_out,
    float* uv_out,
    AudioInferNsfSineParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint h = gid.x;
    const uint s = gid.y;
    const uint total_samples = p.n_frames * p.upsample_scale;
    if (h >= p.n_harmonics || s >= total_samples) return;

    const uint frame = s / p.upsample_scale;
    const uint sub = s - frame * p.upsample_scale;
    const uint next_frame = (frame + 1u < p.n_frames) ? (frame + 1u) : (p.n_frames - 1u);
    const float f0_cur = f0_frames[frame];
    const float f0_next = f0_frames[next_frame];
    const float inv_up = 1.0f / static_cast<float>(p.upsample_scale);
    const float f0 = f0_cur + (f0_next - f0_cur) * (static_cast<float>(sub) * inv_up);
    const float uv = (f0 > p.voiced_threshold) ? 1.0f : 0.0f;
    if (h == 0u) {
        uv_out[s] = uv;
    }
    const float base_phase = phase_cum[static_cast<ulong>(frame) * p.n_harmonics + h];
    const float two_pi = 6.2831853071795864769f;
    const float sub_p1 = static_cast<float>(sub + 1u);
    const float sum_f0 =
        sub_p1 * f0_cur + (f0_next - f0_cur) * (0.5f * static_cast<float>(sub) * sub_p1 * inv_up);
    const float phase =
        base_phase + two_pi * static_cast<float>(h + 1u) * (sum_f0 / p.sample_rate);
    const float sine_val = sinf(phase) * p.sine_amp;
    const float noise_amp = uv * p.noise_std + (1.0f - uv) * (p.sine_amp / 3.0f);
    const ulong idx = static_cast<ulong>(s) * p.n_harmonics + h;
    sine_out[idx] = sine_val * uv + noise_amp * noise_in[idx];
}

TENSA_KERNEL audio_infer_chunk_causal_sdpa_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    AudioInferChunkCausalSdpaParams p
) {
    const uint3 tg_id = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint h = tg_id.x;
    const uint t = tg_id.y;
    const uint b = tg_id.z;
    if (b >= p.batch || h >= p.n_heads || t >= p.seq_len) return;

    const uint hd = p.head_dim;
    const uint per_lane = (hd + 31u) / 32u;
    const ulong head_base = (static_cast<ulong>(b) * p.n_heads + h) * p.seq_len * hd;
    const ulong q_base = head_base + static_cast<ulong>(t) * hd;

    float q_reg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o_reg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint i = 0u; i < per_lane; ++i) {
        uint d = lane + i * 32u;
        if (d < hd) q_reg[i] = q[q_base + d];
    }

    uint min_k = 0u;
    uint max_k = p.seq_len;
    if (p.chunk_size > 0u) {
        uint chunk_id = t / p.chunk_size;
        uint end_k = (chunk_id + 1u) * p.chunk_size;
        max_k = (end_k < p.seq_len) ? end_k : p.seq_len;
        if (p.num_left_chunks >= 0) {
            uint left = static_cast<uint>(p.num_left_chunks);
            uint start_chunk = (chunk_id > left) ? (chunk_id - left) : 0u;
            min_k = start_chunk * p.chunk_size;
        }
    }

    float max_score = -INFINITY;
    float sum_exp = 0.0f;
    for (uint j = min_k; j < max_k; ++j) {
        const ulong kv_base = head_base + static_cast<ulong>(j) * hd;
        float dot = 0.0f;
        for (uint i = 0u; i < per_lane; ++i) {
            uint d = lane + i * 32u;
            if (d < hd) dot = fmaf(q_reg[i], k[kv_base + d], dot);
        }
        float score = simd_sum(dot) * p.scale;
        float new_max = (score > max_score) ? score : max_score;
        float alpha = (max_score == -INFINITY) ? 0.0f : expf(max_score - new_max);
        float weight = expf(score - new_max);
        sum_exp = sum_exp * alpha + weight;
        for (uint i = 0u; i < per_lane; ++i) {
            uint d = lane + i * 32u;
            if (d < hd) o_reg[i] = o_reg[i] * alpha + weight * v[kv_base + d];
        }
        max_score = new_max;
    }

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint i = 0u; i < per_lane; ++i) {
        uint d = lane + i * 32u;
        if (d < hd) out[q_base + d] = o_reg[i] * inv_sum;
    }
}

// ---------------------------------------------------------------------------
// 9. Fused DiT / HiFT Single-Batch GPU Audio Primitives (clade:DES-526)
// ---------------------------------------------------------------------------

struct AudioInferDitQkvRopeParams {
    uint batch;
    uint seq_len;
    uint n_heads;
    uint head_dim;
    float rope_theta;
    uint _pad;
};

struct AudioInferDitPackParams {
    uint seq_len;
    uint mel_dim;
    uint mu_dim;
    uint spk_dim;
};

struct AudioInferCfgEulerParams {
    uint n;
    float dt;
    float cfg_rate;
    uint _pad;
};

struct AudioInferBtdBctParams {
    uint batch;
    uint seq_len;
    uint channels;
    uint _pad;
};

struct AudioInferElemActParams {
    uint count;
    uint mode;
    float alpha;
    uint _pad;
};

struct AudioInferSnakeParams {
    uint channels;
    uint seq_len;
};

struct AudioInferUpsampleParams {
    uint channels;
    uint in_len;
    uint stride;
    uint _pad;
};

struct AudioInferAddCtParams {
    uint channels;
    uint dst_t;
    uint src_t;
    uint copy_t;
};

struct AudioInferCacheExtractParams {
    uint c_in;
    uint seq_len;
    uint commit_len;
    uint cache_len;
    uint has_prev;
    uint _pad;
};

namespace tensa_audio_dit_detail {

template <typename ActT>
static __device__ __forceinline__ void adaln_mod_f32_to_act_impl(
    const float* x,
    const ActT* scale,
    const ActT* shift,
    ActT* y,
    const AudioInferAdaLnZeroParams p,
    const uint tg_id,
    const uint lane
) {
    if (tg_id >= p.rows) return;
    const ulong base = static_cast<ulong>(tg_id) * p.dim;
    float sum = 0.0f;
    for (uint d = lane; d < p.dim; d += 32u) sum += x[base + d];
    float mean = simd_sum(sum) / static_cast<float>(p.dim);
    float var_sum = 0.0f;
    for (uint d = lane; d < p.dim; d += 32u) {
        float diff = x[base + d] - mean;
        var_sum += diff * diff;
    }
    float inv_std = rsqrtf(simd_sum(var_sum) / static_cast<float>(p.dim) + p.eps);
    for (uint d = lane; d < p.dim; d += 32u) {
        float norm = (x[base + d] - mean) * inv_std;
        float sc = static_cast<float>(scale[d]);
        float sh = static_cast<float>(shift[d]);
        y[base + d] = ActT(norm * (1.0f + sc) + sh);
    }
}

template <typename ActT>
static __device__ __forceinline__ void adaln_gate_act_to_f32_impl(
    const ActT* delta,
    const ActT* gate,
    const float* residual,
    float* y,
    const AudioInferAdaLnZeroParams p,
    const uint tg_id,
    const uint lane
) {
    if (tg_id >= p.rows) return;
    const ulong base = static_cast<ulong>(tg_id) * p.dim;
    for (uint d = lane; d < p.dim; d += 32u) {
        y[base + d] = residual[base + d] + static_cast<float>(gate[d]) * static_cast<float>(delta[base + d]);
    }
}

template <typename ActT>
static __device__ __forceinline__ void dit_qkv_rope_act_to_f32_impl(
    const ActT* qkv,
    float* q_out,
    float* k_out,
    float* v_out,
    const AudioInferDitQkvRopeParams p,
    const uint3 gid
) {
    const uint pair = gid.x;
    const uint t = gid.y;
    const uint bh = gid.z;
    const uint half_d = p.head_dim >> 1u;
    if (pair >= half_d || t >= p.seq_len || bh >= p.batch * p.n_heads) return;

    const uint b = bh / p.n_heads;
    const uint h = bh - b * p.n_heads;
    const uint inner = p.n_heads * p.head_dim;
    const ulong row = static_cast<ulong>(b * p.seq_len + t) * (3u * inner);
    const ulong dst = (static_cast<ulong>(bh) * p.seq_len + t) * p.head_dim + 2u * pair;
    const ulong h_off = static_cast<ulong>(h) * p.head_dim + 2u * pair;

    const float freq = powf(p.rope_theta, -static_cast<float>(2u * pair) / static_cast<float>(p.head_dim));
    const float angle = static_cast<float>(t) * freq;
    const float c = cosf(angle);
    const float s = sinf(angle);

    const float q0 = static_cast<float>(qkv[row + h_off]);
    const float q1 = static_cast<float>(qkv[row + h_off + 1u]);
    const float k0 = static_cast<float>(qkv[row + inner + h_off]);
    const float k1 = static_cast<float>(qkv[row + inner + h_off + 1u]);
    // Upstream FunAudioLLM/CosyVoice (`DiT/modules.py::AttnProcessor`) applies
    // `x_transformers.apply_rotary_pos_emb` with `rot_dim = head_dim` before splitting heads, so
    // only head 0 is rotated and heads 1..N stay unrotated.
    if (h == 0u) {
        q_out[dst] = q0 * c - q1 * s;
        q_out[dst + 1u] = q1 * c + q0 * s;
        k_out[dst] = k0 * c - k1 * s;
        k_out[dst + 1u] = k1 * c + k0 * s;
    } else {
        q_out[dst] = q0;
        q_out[dst + 1u] = q1;
        k_out[dst] = k0;
        k_out[dst + 1u] = k1;
    }

    v_out[dst] = static_cast<float>(qkv[row + 2u * inner + h_off]);
    v_out[dst + 1u] = static_cast<float>(qkv[row + 2u * inner + h_off + 1u]);
}

template <typename ActT>
static __device__ __forceinline__ void bhtd_to_btd_f32_to_act_impl(
    const float* src,
    ActT* dst,
    const AudioInferDitQkvRopeParams p,
    const uint3 gid
) {
    const uint d = gid.x;
    const uint t = gid.y;
    const uint bh = gid.z;
    if (d >= p.head_dim || t >= p.seq_len || bh >= p.batch * p.n_heads) return;

    const uint b = bh / p.n_heads;
    const uint h = bh - b * p.n_heads;
    const uint inner = p.n_heads * p.head_dim;
    const ulong src_idx = (static_cast<ulong>(bh) * p.seq_len + t) * p.head_dim + d;
    const ulong dst_idx = static_cast<ulong>(b * p.seq_len + t) * inner + h * p.head_dim + d;
    dst[dst_idx] = ActT(src[src_idx]);
}

template <typename ActT>
static __device__ __forceinline__ void dit_pack_input_act_impl(
    const float* x_mel,
    const float* cond,
    const float* mu,
    const float* spks,
    ActT* cat_out,
    const AudioInferDitPackParams p,
    const uint3 gid
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    const uint in_cat = 2u * p.mel_dim + p.mu_dim + p.spk_dim;
    if (c >= in_cat || t >= p.seq_len || b >= 2u) return;

    float val = 0.0f;
    if (c < p.mel_dim) {
        val = x_mel[static_cast<ulong>(t) * p.mel_dim + c];
    } else if (b == 0u) {
        if (c < 2u * p.mel_dim) {
            val = cond[static_cast<ulong>(t) * p.mel_dim + (c - p.mel_dim)];
        } else if (c < 2u * p.mel_dim + p.mu_dim) {
            val = mu[static_cast<ulong>(t) * p.mu_dim + (c - 2u * p.mel_dim)];
        } else {
            val = spks[c - (2u * p.mel_dim + p.mu_dim)];
        }
    }
    cat_out[static_cast<ulong>(b * p.seq_len + t) * in_cat + c] = ActT(val);
}

template <typename ActT>
static __device__ __forceinline__ void cfg_euler_step_act_impl(
    const ActT* v_both,
    float* x_mel,
    const AudioInferCfgEulerParams p,
    const uint gid
) {
    if (gid >= p.n) return;
    const float vc = static_cast<float>(v_both[gid]);
    const float vu = static_cast<float>(v_both[static_cast<ulong>(p.n) + gid]);
    const float vel = (1.0f + p.cfg_rate) * vc - p.cfg_rate * vu;
    x_mel[gid] += p.dt * vel;
}

template <typename ActT>
static __device__ __forceinline__ void silu_act_impl(
    ActT* x,
    const uint count,
    const uint gid
) {
    if (gid >= count) return;
    const float v = static_cast<float>(x[gid]);
    const float out_v = (v < -80.0f) ? 0.0f : ((v > 80.0f) ? v : (v / (1.0f + expf(-v))));
    x[gid] = ActT(out_v);
}

template <typename ActT>
static __device__ __forceinline__ void btd_act_to_f32_bct_impl(
    const ActT* src,
    float* dst_btd,
    float* dst_bct,
    const AudioInferBtdBctParams p,
    const uint3 gid
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= p.channels || t >= p.seq_len || b >= p.batch) return;
    const ulong btd_idx = (static_cast<ulong>(b) * p.seq_len + t) * p.channels + c;
    const ulong bct_idx = (static_cast<ulong>(b) * p.channels + c) * p.seq_len + t;
    const float v = static_cast<float>(src[btd_idx]);
    dst_btd[btd_idx] = v;
    dst_bct[bct_idx] = v;
}

} // namespace tensa_audio_dit_detail

#define DEFINE_CUDA_AUDIO_DIT_FUSED(SUFFIX, ACT_T)                             \
    TENSA_KERNEL audio_infer_adaln_mod_f32_to_act_##SUFFIX(                    \
        TENSA_GRID_PARAM,                                                      \
        const float* x,                                                        \
        const ACT_T* scale,                                                    \
        const ACT_T* shift,                                                    \
        ACT_T* y,                                                              \
        AudioInferAdaLnZeroParams p                                            \
    ) {                                                                        \
        tensa_audio_dit_detail::adaln_mod_f32_to_act_impl<ACT_T>(              \
            x, scale, shift, y, p, threadgroup_position_in_grid().x,           \
            thread_index_in_simdgroup()                                        \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL audio_infer_adaln_gate_act_to_f32_##SUFFIX(                   \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* delta,                                                    \
        const ACT_T* gate,                                                     \
        const float* residual,                                                 \
        float* y,                                                              \
        AudioInferAdaLnZeroParams p                                            \
    ) {                                                                        \
        tensa_audio_dit_detail::adaln_gate_act_to_f32_impl<ACT_T>(             \
            delta, gate, residual, y, p, threadgroup_position_in_grid().x,     \
            thread_index_in_simdgroup()                                        \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL audio_infer_dit_qkv_rope_act_to_f32_##SUFFIX(                 \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* qkv,                                                      \
        float* q_out,                                                          \
        float* k_out,                                                          \
        float* v_out,                                                          \
        AudioInferDitQkvRopeParams p                                           \
    ) {                                                                        \
        tensa_audio_dit_detail::dit_qkv_rope_act_to_f32_impl<ACT_T>(           \
            qkv, q_out, k_out, v_out, p, thread_position_in_grid()             \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL audio_infer_bhtd_to_btd_f32_to_act_##SUFFIX(                  \
        TENSA_GRID_PARAM,                                                      \
        const float* src,                                                      \
        ACT_T* dst,                                                            \
        AudioInferDitQkvRopeParams p                                           \
    ) {                                                                        \
        tensa_audio_dit_detail::bhtd_to_btd_f32_to_act_impl<ACT_T>(            \
            src, dst, p, thread_position_in_grid()                             \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL audio_infer_dit_pack_input_act_##SUFFIX(                      \
        TENSA_GRID_PARAM,                                                      \
        const float* x_mel,                                                    \
        const float* cond,                                                     \
        const float* mu,                                                       \
        const float* spks,                                                     \
        ACT_T* cat_out,                                                        \
        AudioInferDitPackParams p                                              \
    ) {                                                                        \
        tensa_audio_dit_detail::dit_pack_input_act_impl<ACT_T>(                \
            x_mel, cond, mu, spks, cat_out, p, thread_position_in_grid()       \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL audio_infer_cfg_euler_step_act_##SUFFIX(                      \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* v_both,                                                   \
        float* x_mel,                                                          \
        AudioInferCfgEulerParams p                                             \
    ) {                                                                        \
        tensa_audio_dit_detail::cfg_euler_step_act_impl<ACT_T>(                \
            v_both, x_mel, p, thread_position_in_grid().x                      \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL audio_infer_silu_act_##SUFFIX(                                \
        TENSA_GRID_PARAM,                                                      \
        ACT_T* x,                                                              \
        uint count                                                             \
    ) {                                                                        \
        tensa_audio_dit_detail::silu_act_impl<ACT_T>(                          \
            x, count, thread_position_in_grid().x                              \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL audio_infer_btd_act_to_f32_bct_##SUFFIX(                      \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* src,                                                      \
        float* dst_btd,                                                        \
        float* dst_bct,                                                        \
        AudioInferBtdBctParams p                                               \
    ) {                                                                        \
        tensa_audio_dit_detail::btd_act_to_f32_bct_impl<ACT_T>(                \
            src, dst_btd, dst_bct, p, thread_position_in_grid()                \
        );                                                                     \
    }

DEFINE_CUDA_AUDIO_DIT_FUSED(f16, half)
DEFINE_CUDA_AUDIO_DIT_FUSED(bf16, bfloat)

TENSA_KERNEL audio_infer_bct_add_to_btd_f32(
    TENSA_GRID_PARAM,
    const float* src_bct,
    float* dst_btd,
    AudioInferBtdBctParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= p.channels || t >= p.seq_len || b >= p.batch) return;
    const ulong btd_idx = (static_cast<ulong>(b) * p.seq_len + t) * p.channels + c;
    const ulong bct_idx = (static_cast<ulong>(b) * p.channels + c) * p.seq_len + t;
    dst_btd[btd_idx] += src_bct[bct_idx];
}

TENSA_KERNEL audio_infer_elem_act_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    AudioInferElemActParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    if (p.mode == 4u) {
        dst[gid] = 0.0f;
        return;
    }
    const float v = src[gid];
    if (p.mode == 0u) {
        dst[gid] = (v < -80.0f) ? 0.0f : ((v > 80.0f) ? v : (v / (1.0f + expf(-v))));
    } else if (p.mode == 1u) {
        const float sp = (v > 20.0f) ? v : ((v < -80.0f) ? 0.0f : logf(1.0f + expf(v)));
        const float t = (sp > 20.0f) ? 1.0f : tanhf(sp);
        dst[gid] = v * t;
    } else if (p.mode == 2u) {
        dst[gid] = (v < 0.0f) ? (v * p.alpha) : v;
    } else if (p.mode == 3u) {
        dst[gid] += p.alpha * v;
    } else if (p.mode == 5u) {
        dst[gid] = (v < 0.0f) ? (expf((v > -80.0f) ? v : -80.0f) - 1.0f) : v;
    }
}

TENSA_KERNEL audio_infer_snake_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* alpha,
    float* y,
    AudioInferSnakeParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint t = gid.x;
    const uint c = gid.y;
    if (t >= p.seq_len || c >= p.channels) return;
    const ulong idx = static_cast<ulong>(c) * p.seq_len + t;
    const float a = (alpha[c] > 1e-6f) ? alpha[c] : 1e-6f;
    const float v = x[idx];
    const float s = sinf(a * v);
    y[idx] = v + (s * s) / a;
}

TENSA_KERNEL audio_infer_nearest_upsample_ct_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    AudioInferUpsampleParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint t_out = gid.x;
    const uint c = gid.y;
    const uint out_len = p.in_len * p.stride;
    if (t_out >= out_len || c >= p.channels) return;
    y[static_cast<ulong>(c) * out_len + t_out] = x[static_cast<ulong>(c) * p.in_len + (t_out / p.stride)];
}

TENSA_KERNEL audio_infer_add_ct_f32(
    TENSA_GRID_PARAM,
    float* dst,
    const float* src,
    AudioInferAddCtParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint t = gid.x;
    const uint c = gid.y;
    if (t >= p.copy_t || c >= p.channels) return;
    dst[static_cast<ulong>(c) * p.dst_t + t] += src[static_cast<ulong>(c) * p.src_t + t];
}

TENSA_KERNEL audio_infer_extract_conv_cache_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* prev_cache,
    float* next_cache,
    AudioInferCacheExtractParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint k = gid.x;
    const uint c = gid.y;
    if (k >= p.cache_len || c >= p.c_in) return;
    float val = 0.0f;
    if (p.commit_len >= p.cache_len) {
        const uint src_t = p.commit_len - p.cache_len + k;
        val = x[static_cast<ulong>(c) * p.seq_len + src_t];
    } else {
        const uint keep = p.cache_len - p.commit_len;
        if (k < keep) {
            if (p.has_prev != 0u) {
                val = prev_cache[static_cast<ulong>(c) * p.cache_len + (p.commit_len + k)];
            }
        } else {
            val = x[static_cast<ulong>(c) * p.seq_len + (k - keep)];
        }
    }
    next_cache[static_cast<ulong>(c) * p.cache_len + k] = val;
}

struct AudioInferStridedConv1dParams {
    uint c_in;
    uint c_out;
    uint t_in;
    uint t_out;
    uint kernel_size;
    uint stride;
    uint left_pad;
};

TENSA_KERNEL audio_infer_strided_conv1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    AudioInferStridedConv1dParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint to = gid.x;
    const uint oc = gid.y;
    if (to >= p.t_out || oc >= p.c_out) return;
    float acc = bias[oc];
    const ulong w_oc = static_cast<ulong>(oc) * p.c_in * p.kernel_size;
    for (uint ic = 0u; ic < p.c_in; ++ic) {
        const ulong x_row = static_cast<ulong>(ic) * p.t_in;
        const ulong w_row = w_oc + static_cast<ulong>(ic) * p.kernel_size;
        for (uint k = 0u; k < p.kernel_size; ++k) {
            const uint p_idx = to * p.stride + k;
            if (p_idx >= p.left_pad) {
                const uint src_t = p_idx - p.left_pad;
                if (src_t < p.t_in) {
                    acc = fmaf(x[x_row + src_t], weight[w_row + k], acc);
                }
            }
        }
    }
    y[static_cast<ulong>(oc) * p.t_out + to] = acc;
}

// ---------------------------------------------------------------------------
// 10. High-throughput HiFT Conv1d im2col/GEMM + DiT Flash Chunk-Causal SDPA w/ KV Cache
// ---------------------------------------------------------------------------

struct AudioInferReflectPad1Params {
    uint channels;
    uint seq_len;
};

struct AudioInferConv1dIm2ColParams {
    uint c_in;
    uint seq_len;
    uint t_start;
    uint t_count;
    uint cache_len;
    uint kernel_size;
    uint dilation;
    uint right_pad;
};

struct AudioInferGemmOutToCtParams {
    uint c_out;
    uint seq_len;
    uint t_start;
    uint t_count;
    uint has_bias;
    uint pad;
};

struct AudioInferDitQkvCacheParams {
    uint batch;
    uint q_len;
    uint kv_stride;
    uint q_offset;
    uint n_heads;
    uint head_dim;
    float rope_theta;
    uint pad;
};

struct AudioInferFlashChunkSdpaParams {
    uint batch;
    uint q_len;
    uint kv_len;
    uint kv_stride;
    uint q_offset;
    uint n_heads;
    uint head_dim;
    uint chunk_size;
    int num_left_chunks;
    float scale;
};

TENSA_KERNEL audio_infer_reflect_pad_left_1_ct_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    AudioInferReflectPad1Params p
) {
    const uint3 gid = thread_position_in_grid();
    const uint t_out = gid.x;
    const uint c = gid.y;
    const uint out_len = p.seq_len + 1u;
    if (t_out >= out_len || c >= p.channels) return;
    const ulong src_row = static_cast<ulong>(c) * p.seq_len;
    const ulong dst_row = static_cast<ulong>(c) * out_len;
    const uint src_t = (t_out == 0u) ? ((p.seq_len > 1u) ? 1u : 0u) : (t_out - 1u);
    y[dst_row + t_out] = x[src_row + src_t];
}

template <typename ActT>
static __device__ __forceinline__ float infer_act_to_f32(ActT v) {
    return static_cast<float>(v);
}

template <typename ActT>
static __device__ __forceinline__ ActT infer_f32_to_act(float v) {
    return ActT(v);
}

template <typename ActT>
__device__ __forceinline__ void audio_infer_conv1d_im2col_f32_to_act_impl(
    const float* x,
    const float* cache,
    ActT* col_out,
    const AudioInferConv1dIm2ColParams& p,
    uint3 gid
) {
    const uint k_eff = p.c_in * p.kernel_size;
    const uint col = gid.x;
    const uint tr = gid.y;
    if (col >= k_eff || tr >= p.t_count) return;
    const uint ic = col / p.kernel_size;
    const uint k = col - ic * p.kernel_size;
    const uint t = p.t_start + tr;
    const int pad_span = static_cast<int>((p.kernel_size - 1u) * p.dilation);
    float sample = 0.0f;
    if (p.right_pad == 0u) {
        int pos = static_cast<int>(t) + static_cast<int>(k * p.dilation) - pad_span;
        if (pos >= 0 && pos < static_cast<int>(p.seq_len)) {
            sample = x[static_cast<ulong>(ic) * p.seq_len + pos];
        } else if (pos < 0 && p.cache_len > 0u) {
            int c_idx = static_cast<int>(p.cache_len) + pos;
            if (c_idx >= 0 && c_idx < static_cast<int>(p.cache_len)) {
                sample = cache[static_cast<ulong>(ic) * p.cache_len + c_idx];
            }
        }
    } else {
        int pos = static_cast<int>(t) + static_cast<int>(k * p.dilation);
        if (pos >= 0 && pos < static_cast<int>(p.seq_len)) {
            sample = x[static_cast<ulong>(ic) * p.seq_len + pos];
        } else if (pos >= static_cast<int>(p.seq_len) && p.cache_len > 0u) {
            int c_idx = pos - static_cast<int>(p.seq_len);
            if (c_idx >= 0 && c_idx < static_cast<int>(p.cache_len)) {
                sample = cache[static_cast<ulong>(ic) * p.cache_len + c_idx];
            }
        }
    }
    col_out[static_cast<ulong>(tr) * k_eff + col] = infer_f32_to_act<ActT>(sample);
}

template <typename ActT>
__device__ __forceinline__ void audio_infer_gemm_out_to_ct_f32_impl(
    const ActT* y_act,
    const float* bias,
    float* y_ct,
    const AudioInferGemmOutToCtParams& p,
    uint3 gid
) {
    const uint tr = gid.x;
    const uint oc = gid.y;
    if (tr >= p.t_count || oc >= p.c_out) return;
    float v = infer_act_to_f32(y_act[static_cast<ulong>(tr) * p.c_out + oc]);
    if (p.has_bias != 0u) {
        v += bias[oc];
    }
    y_ct[static_cast<ulong>(oc) * p.seq_len + (p.t_start + tr)] = v;
}

template <typename ActT>
__device__ __forceinline__ void audio_infer_dit_qkv_rope_act_to_cache_impl(
    const ActT* qkv,
    ActT* q_out,
    ActT* k_cache,
    ActT* v_cache,
    const AudioInferDitQkvCacheParams& p,
    uint3 gid
) {
    const uint half_d = p.head_dim >> 1;
    const uint i = gid.x;
    const uint t = gid.y;
    const uint bh = gid.z;
    if (i >= half_d || t >= p.q_len || bh >= p.batch * p.n_heads) return;
    const uint b = bh / p.n_heads;
    const uint h = bh - b * p.n_heads;
    const uint inner = p.n_heads * p.head_dim;
    const ulong row = static_cast<ulong>(b) * p.q_len + t;
    const ulong src_base = row * (3u * inner) + static_cast<ulong>(h) * p.head_dim;
    const ulong d0 = static_cast<ulong>(2u * i);
    const ulong d1 = d0 + 1u;

    const float exponent = static_cast<float>(2u * i) / static_cast<float>(p.head_dim);
    const float angle = static_cast<float>(p.q_offset + t) * powf(p.rope_theta, -exponent);
    const float c = cosf(angle);
    const float s = sinf(angle);

    const float q0 = infer_act_to_f32(qkv[src_base + d0]);
    const float q1 = infer_act_to_f32(qkv[src_base + d1]);
    const float k0 = infer_act_to_f32(qkv[src_base + inner + d0]);
    const float k1 = infer_act_to_f32(qkv[src_base + inner + d1]);

    const ulong q_dst = (static_cast<ulong>(bh) * p.q_len + t) * p.head_dim;
    const ulong kv_dst = (static_cast<ulong>(bh) * p.kv_stride + (p.q_offset + t)) * p.head_dim;

    // Upstream FunAudioLLM/CosyVoice (`DiT/modules.py::AttnProcessor`) applies
    // `x_transformers.apply_rotary_pos_emb` with `rot_dim = head_dim` before splitting heads, so
    // only head 0 is rotated and heads 1..N pass through unrotated.
    if (h == 0u) {
        q_out[q_dst + d0] = infer_f32_to_act<ActT>(q0 * c - q1 * s);
        q_out[q_dst + d1] = infer_f32_to_act<ActT>(q0 * s + q1 * c);
        k_cache[kv_dst + d0] = infer_f32_to_act<ActT>(k0 * c - k1 * s);
        k_cache[kv_dst + d1] = infer_f32_to_act<ActT>(k0 * s + k1 * c);
    } else {
        q_out[q_dst + d0] = qkv[src_base + d0];
        q_out[q_dst + d1] = qkv[src_base + d1];
        k_cache[kv_dst + d0] = qkv[src_base + inner + d0];
        k_cache[kv_dst + d1] = qkv[src_base + inner + d1];
    }
    v_cache[kv_dst + d0] = qkv[src_base + 2u * inner + d0];
    v_cache[kv_dst + d1] = qkv[src_base + 2u * inner + d1];
}

__device__ __forceinline__ void audio_infer_compute_chunk_bounds(
    const AudioInferFlashChunkSdpaParams& p,
    uint q_pos,
    uint& lo,
    uint& hi
) {
    lo = 0u;
    hi = p.kv_len;
    if (p.chunk_size > 0u) {
        const uint chunk_id = q_pos / p.chunk_size;
        const uint end_k = (chunk_id + 1u) * p.chunk_size;
        hi = (end_k < p.kv_len) ? end_k : p.kv_len;
        if (p.num_left_chunks >= 0) {
            const uint left = static_cast<uint>(p.num_left_chunks);
            const uint start_chunk = (chunk_id > left) ? (chunk_id - left) : 0u;
            lo = start_chunk * p.chunk_size;
        }
    }
}

template <typename ActT>
__device__ __forceinline__ void audio_infer_chunk_causal_flash_sdpa_act_impl(
    const ActT* q,
    const ActT* k_cache,
    const ActT* v_cache,
    ActT* out_btd,
    const AudioInferFlashChunkSdpaParams& p,
    uint3 tg_id,
    uint lane
) {
    const uint h = tg_id.x;
    const uint t_local = tg_id.y;
    const uint b = tg_id.z;
    if (b >= p.batch || h >= p.n_heads || t_local >= p.q_len) return;

    const uint hd = p.head_dim;
    const uint per_lane = (hd + 31u) / 32u;
    const ulong bh = static_cast<ulong>(b) * p.n_heads + h;
    const ulong q_row = (bh * p.q_len + t_local) * hd;
    const ulong kv_head_base = bh * p.kv_stride * hd;

    float q_reg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o_reg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint i = 0u; i < per_lane; ++i) {
        const uint d = lane + i * 32u;
        if (d < hd) q_reg[i] = infer_act_to_f32(q[q_row + d]);
    }

    uint min_k = 0u;
    uint max_k = 0u;
    audio_infer_compute_chunk_bounds(p, p.q_offset + t_local, min_k, max_k);

    float max_score = -INFINITY;
    float sum_exp = 0.0f;
    for (uint j = min_k; j < max_k; ++j) {
        const ulong kv_row = kv_head_base + static_cast<ulong>(j) * hd;
        float dot = 0.0f;
        for (uint i = 0u; i < per_lane; ++i) {
            const uint d = lane + i * 32u;
            if (d < hd) dot = fmaf(q_reg[i], infer_act_to_f32(k_cache[kv_row + d]), dot);
        }
        const float score = simd_sum(dot) * p.scale;
        const float new_max = (score > max_score) ? score : max_score;
        const float alpha = (max_score == -INFINITY) ? 0.0f : expf(max_score - new_max);
        const float weight = expf(score - new_max);
        sum_exp = sum_exp * alpha + weight;
        for (uint i = 0u; i < per_lane; ++i) {
            const uint d = lane + i * 32u;
            if (d < hd) o_reg[i] = fmaf(weight, infer_act_to_f32(v_cache[kv_row + d]), o_reg[i] * alpha);
        }
        max_score = new_max;
    }

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    const ulong dst_base =
        ((static_cast<ulong>(b) * p.q_len + t_local) * p.n_heads + h) * hd;
    for (uint i = 0u; i < per_lane; ++i) {
        const uint d = lane + i * 32u;
        if (d < hd) out_btd[dst_base + d] = infer_f32_to_act<ActT>(o_reg[i] * inv_sum);
    }
}

#define DEFINE_CUDA_AUDIO_INFER_PERF_KERNELS(SUFFIX, ACT_T)                    \
    TENSA_KERNEL audio_infer_conv1d_im2col_f32_to_act_##SUFFIX(                \
        TENSA_GRID_PARAM,                                                      \
        const float* x,                                                        \
        const float* cache,                                                    \
        ACT_T* col_out,                                                        \
        AudioInferConv1dIm2ColParams p                                         \
    ) {                                                                        \
        audio_infer_conv1d_im2col_f32_to_act_impl<ACT_T>(                      \
            x, cache, col_out, p, thread_position_in_grid());                  \
    }                                                                          \
    TENSA_KERNEL audio_infer_gemm_out_to_ct_f32_##SUFFIX(                      \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* y_act,                                                    \
        const float* bias,                                                     \
        float* y_ct,                                                           \
        AudioInferGemmOutToCtParams p                                          \
    ) {                                                                        \
        audio_infer_gemm_out_to_ct_f32_impl<ACT_T>(                            \
            y_act, bias, y_ct, p, thread_position_in_grid());                  \
    }                                                                          \
    TENSA_KERNEL audio_infer_dit_qkv_rope_act_to_cache_##SUFFIX(               \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* qkv,                                                      \
        ACT_T* q_out,                                                          \
        ACT_T* k_cache,                                                        \
        ACT_T* v_cache,                                                        \
        AudioInferDitQkvCacheParams p                                          \
    ) {                                                                        \
        audio_infer_dit_qkv_rope_act_to_cache_impl<ACT_T>(                     \
            qkv, q_out, k_cache, v_cache, p, thread_position_in_grid());       \
    }                                                                          \
    TENSA_KERNEL audio_infer_chunk_causal_flash_sdpa_act_##SUFFIX(             \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* q,                                                        \
        const ACT_T* k_cache,                                                  \
        const ACT_T* v_cache,                                                  \
        ACT_T* out_btd,                                                        \
        AudioInferFlashChunkSdpaParams p                                       \
    ) {                                                                        \
        audio_infer_chunk_causal_flash_sdpa_act_impl<ACT_T>(                   \
            q, k_cache, v_cache, out_btd, p, threadgroup_position_in_grid(),   \
            thread_index_in_simdgroup());                                      \
    }

DEFINE_CUDA_AUDIO_INFER_PERF_KERNELS(f16, half)
DEFINE_CUDA_AUDIO_INFER_PERF_KERNELS(bf16, bfloat)

// ============================================================================
// Code2Wav / Qwen3-TTS Streaming Vocoder Extensions (`clade:RFC-175`, `clade:DES-598`)
// ============================================================================

struct AudioInferSnakeBetaParams {
    uint channels;
    uint seq_len;
    uint log_scale;
    uint pad0;
};

struct AudioInferCausalTransConv1dParams {
    uint c_in;
    uint c_out;
    uint t_in;
    uint kernel_size;
    uint stride;
    uint right_pad;
    uint has_bias;
    uint pad0;
};

TENSA_KERNEL audio_infer_snake_beta_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* alpha,
    const float* beta,
    float* y,
    AudioInferSnakeBetaParams p
) {
    uint3 gid = thread_position_in_grid();
    uint t = gid.x;
    uint c = gid.y;
    if (t >= p.seq_len || c >= p.channels) return;
    ulong idx = static_cast<ulong>(c) * p.seq_len + t;
    float xv = x[idx];
    float a = (p.log_scale != 0u) ? expf(alpha[c]) : alpha[c];
    float b = (p.log_scale != 0u) ? expf(beta[c]) : beta[c];
    float s = sinf(xv * a);
    y[idx] = xv + (s * s) / (b + 1e-9f);
}

TENSA_KERNEL audio_infer_causal_transconv1d_step_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    const float* overlap_in,
    float* y,
    float* overlap_out,
    AudioInferCausalTransConv1dParams p
) {
    uint3 gid = thread_position_in_grid();
    uint out_pos = gid.x;
    uint oc = gid.y;
    uint t_out = p.t_in * p.stride;
    uint raw_len = t_out + p.right_pad;
    if (out_pos >= raw_len || oc >= p.c_out) return;

    float acc = 0.0f;
    uint k_end = (p.kernel_size < out_pos + 1u) ? p.kernel_size : (out_pos + 1u);
    for (uint k = 0u; k < k_end; ++k) {
        uint diff = out_pos - k;
        uint ti = diff / p.stride;
        if (ti * p.stride == diff && ti < p.t_in) {
            for (uint ic = 0u; ic < p.c_in; ++ic) {
                float xv = x[static_cast<ulong>(ic) * p.t_in + ti];
                float wv = w[(static_cast<ulong>(ic) * p.c_out + oc) * p.kernel_size + k];
                acc = fmaf(xv, wv, acc);
            }
        }
    }

    if (out_pos < t_out) {
        if (p.has_bias != 0u) acc += bias[oc];
        if (out_pos < p.right_pad) {
            acc += overlap_in[static_cast<ulong>(oc) * p.right_pad + out_pos];
        }
        y[static_cast<ulong>(oc) * t_out + out_pos] = acc;
    } else if (p.right_pad > 0u) {
        overlap_out[static_cast<ulong>(oc) * p.right_pad + (out_pos - t_out)] = acc;
    }
}

template <typename ActT>
__device__ inline void audio_infer_transconv1d_col2im_impl(
    const ActT* z_act,
    const float* bias,
    const float* overlap_in,
    float* y,
    float* overlap_out,
    AudioInferCausalTransConv1dParams p,
    uint3 gid
) {
    uint out_pos = gid.x;
    uint oc = gid.y;
    uint t_out = p.t_in * p.stride;
    uint raw_len = t_out + p.right_pad;
    if (out_pos >= raw_len || oc >= p.c_out) return;

    float acc = 0.0f;
    uint k_end = (p.kernel_size < out_pos + 1u) ? p.kernel_size : (out_pos + 1u);
    for (uint k = 0u; k < k_end; ++k) {
        uint diff = out_pos - k;
        uint ti = diff / p.stride;
        if (ti * p.stride == diff && ti < p.t_in) {
            ulong idx = (static_cast<ulong>(ti) * p.kernel_size + k) * p.c_out + oc;
            acc += infer_act_to_f32(z_act[idx]);
        }
    }

    if (out_pos < t_out) {
        if (p.has_bias != 0u) acc += bias[oc];
        if (out_pos < p.right_pad) {
            acc += overlap_in[static_cast<ulong>(oc) * p.right_pad + out_pos];
        }
        y[static_cast<ulong>(oc) * t_out + out_pos] = acc;
    } else if (p.right_pad > 0u) {
        overlap_out[static_cast<ulong>(oc) * p.right_pad + (out_pos - t_out)] = acc;
    }
}

#define DEFINE_CUDA_AUDIO_INFER_TRANSCONV_COL2IM(SUFFIX, ACT_T)                \
    TENSA_KERNEL audio_infer_transconv1d_col2im_##SUFFIX(                      \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* z_act,                                                    \
        const float* bias,                                                     \
        const float* overlap_in,                                               \
        float* y,                                                              \
        float* overlap_out,                                                    \
        AudioInferCausalTransConv1dParams p                                    \
    ) {                                                                        \
        audio_infer_transconv1d_col2im_impl<ACT_T>(                            \
            z_act, bias, overlap_in, y, overlap_out, p,                        \
            thread_position_in_grid()                                          \
        );                                                                     \
    }

DEFINE_CUDA_AUDIO_INFER_TRANSCONV_COL2IM(f16, half)
DEFINE_CUDA_AUDIO_INFER_TRANSCONV_COL2IM(bf16, bf16_t)
