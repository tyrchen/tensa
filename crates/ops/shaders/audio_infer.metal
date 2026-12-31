// Generic audio encoder inference frontend kernels (Conv2d 3x3 s2 p1 im2col, dense tiled GEMM
// with fused bias/GELU/residual, conv reorder, chunked positional embedding compaction,
// LayerNorm, bias+activation, and block-diagonal windowed MHA) for `tensa-ops` (`clade:DES-509`).
//
// Instantiated for both FP16 (`_f16`) and BF16 (`_bf16`) activations with FP32 accumulation.
// Compiles cleanly on Metal 2.4, Metal 3.1, Metal 4.0, and iOS Metal 3.1.

#include "infer_act_compat.h"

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
    uint mode; // 0: y += bias, 1: y = gelu(y + bias), 2: y = y + delta + bias
};

struct AudioInferWindowedMhaParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    uint win_size;
    float scale;
};

// ---------------------------------------------------------------------------
// 1. NHWC `[B, H_in, W_in, C_in]` -> `[B*H_out*W_out, 9*C_in]` (3x3, stride=2, pad=1)
// ---------------------------------------------------------------------------

template <typename ActT>
inline void audio_infer_im2col_3x3_s2_p1_impl(
    const device ActT* inp,
    device ActT* out,
    constant AudioInferIm2ColParams& p,
    uint2 gid
) {
    uint col = gid.x;
    uint row = gid.y;
    uint K = 9u * p.C_in;
    uint M = p.B * p.H_out * p.W_out;
    if (col >= K || row >= M) {
        return;
    }
    uint hw_out = p.H_out * p.W_out;
    uint b = row / hw_out;
    uint rem = row - b * hw_out;
    uint ho = rem / p.W_out;
    uint wo = rem - ho * p.W_out;

    uint k_idx = col / p.C_in;
    uint c = col - k_idx * p.C_in;
    uint kh = k_idx / 3u;
    uint kw = k_idx - kh * 3u;

    int hi = int(ho * 2u + kh) - 1;
    int wi = int(wo * 2u + kw) - 1;

    ActT val = infer_f32_to_act<ActT>(0.0f);
    if (hi >= 0 && hi < int(p.H_in) && wi >= 0 && wi < int(p.W_in)) {
        size_t src = (((size_t(b) * size_t(p.H_in) + size_t(hi)) * size_t(p.W_in) + size_t(wi))
                     * size_t(p.C_in)) + size_t(c);
        val = inp[src];
    }
    out[size_t(row) * size_t(K) + size_t(col)] = val;
}

#define DEFINE_AUDIO_INFER_IM2COL(SUFFIX, ACT_T)                               \
    kernel void audio_infer_im2col_3x3_s2_p1_##SUFFIX(                         \
        const device ACT_T* inp [[buffer(0)]],                                 \
        device ACT_T* out [[buffer(1)]],                                       \
        constant AudioInferIm2ColParams& p [[buffer(2)]],                      \
        uint2 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        audio_infer_im2col_3x3_s2_p1_impl<ACT_T>(inp, out, p, gid);            \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_AUDIO_INFER_IM2COL(f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_AUDIO_INFER_IM2COL(bf16, bf16_t)
#endif

// ---------------------------------------------------------------------------
// 2. Dense Tiled GEMM (`y = x @ W^T [+ bias] [-> gelu] [+ res]`, `BM=32, BN=32, BK=32`)
//    - FP16: `simdgroup_half8x8` -> `simdgroup_float8x8`
//    - BF16: `simdgroup_float8x8` (full BF16 range, Metal 2.4+ compatible)
// ---------------------------------------------------------------------------

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
kernel void audio_infer_gemm_tiled_f16(
    const device half* x [[buffer(0)]],
    const device half* w [[buffer(1)]],
    const device half* bias [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant AudioInferGemmParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint n0 = tg_id.x * 32u;
    uint m0 = tg_id.y * 32u;
    if (n0 >= p.N || m0 >= p.M) {
        return;
    }

    threadgroup half A_tile[32][40];
    threadgroup half B_tile[32][40];
    threadgroup float C_stage[4][64];

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_local = tid >> 2;
    uint k_chunk = (tid & 3u) << 3;
    uint m_abs = m0 + row_local;
    uint n_abs = n0 + row_local;
    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 16u;

    for (uint k_base = 0; k_base < p.K; k_base += 32u) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) {
            uint k = k_base + k_chunk + j;
            A_tile[row_local][k_chunk + j] = (m_abs < p.M && k < p.K)
                ? x[size_t(m_abs) * size_t(p.K) + size_t(k)]
                : 0.0h;
            B_tile[k_chunk + j][row_local] = (n_abs < p.N && k < p.K)
                ? w[size_t(n_abs) * size_t(p.K) + size_t(k)]
                : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &A_tile[sg_m + 0u][ks], 40);
            simdgroup_load(a1, &A_tile[sg_m + 8u][ks], 40);
            simdgroup_load(b0, &B_tile[ks][sg_n + 0u], 40);
            simdgroup_load(b1, &B_tile[ks][sg_n + 8u], 40);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 tiles[4] = { c00, c01, c10, c11 };
    uint tile_m[4] = { sg_m, sg_m, sg_m + 8u, sg_m + 8u };
    uint tile_n[4] = { sg_n, sg_n + 8u, sg_n, sg_n + 8u };

    #pragma clang loop unroll(full)
    for (uint t = 0; t < 4u; ++t) {
        simdgroup_store(tiles[t], &C_stage[sg][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint gm = m0 + tile_m[t] + (idx >> 3);
            uint gn = n0 + tile_n[t] + (idx & 7u);
            if (gm < p.M && gn < p.N) {
                float val = C_stage[sg][idx];
                if (p.has_bias != 0u) {
                    val += float(bias[gn]);
                }
                if (p.apply_gelu != 0u) {
                    val = infer_gelu_exact_f32(val);
                }
                size_t dst = size_t(gm) * size_t(p.N) + size_t(gn);
                if (p.add_residual != 0u) {
                    y[dst] = half(float(y[dst]) + val);
                } else {
                    y[dst] = half(val);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
kernel void audio_infer_gemm_tiled_bf16(
    const device bf16_t* x [[buffer(0)]],
    const device bf16_t* w [[buffer(1)]],
    const device bf16_t* bias [[buffer(2)]],
    device bf16_t* y [[buffer(3)]],
    constant AudioInferGemmParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint n0 = tg_id.x * 32u;
    uint m0 = tg_id.y * 32u;
    if (n0 >= p.N || m0 >= p.M) {
        return;
    }

    threadgroup float A_tile[32][36];
    threadgroup float B_tile[32][36];
    threadgroup float C_stage[4][64];

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_local = tid >> 2;
    uint k_chunk = (tid & 3u) << 3;
    uint m_abs = m0 + row_local;
    uint n_abs = n0 + row_local;
    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 16u;

    for (uint k_base = 0; k_base < p.K; k_base += 32u) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) {
            uint k = k_base + k_chunk + j;
            A_tile[row_local][k_chunk + j] = (m_abs < p.M && k < p.K)
                ? bf16_to_f32(x[size_t(m_abs) * size_t(p.K) + size_t(k)])
                : 0.0f;
            B_tile[k_chunk + j][row_local] = (n_abs < p.N && k < p.K)
                ? bf16_to_f32(w[size_t(n_abs) * size_t(p.K) + size_t(k)])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &A_tile[sg_m + 0u][ks], 36);
            simdgroup_load(a1, &A_tile[sg_m + 8u][ks], 36);
            simdgroup_load(b0, &B_tile[ks][sg_n + 0u], 36);
            simdgroup_load(b1, &B_tile[ks][sg_n + 8u], 36);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 tiles[4] = { c00, c01, c10, c11 };
    uint tile_m[4] = { sg_m, sg_m, sg_m + 8u, sg_m + 8u };
    uint tile_n[4] = { sg_n, sg_n + 8u, sg_n, sg_n + 8u };

    #pragma clang loop unroll(full)
    for (uint t = 0; t < 4u; ++t) {
        simdgroup_store(tiles[t], &C_stage[sg][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            uint gm = m0 + tile_m[t] + (idx >> 3);
            uint gn = n0 + tile_n[t] + (idx & 7u);
            if (gm < p.M && gn < p.N) {
                float val = C_stage[sg][idx];
                if (p.has_bias != 0u) {
                    val += bf16_to_f32(bias[gn]);
                }
                if (p.apply_gelu != 0u) {
                    val = infer_gelu_exact_f32(val);
                }
                size_t dst = size_t(gm) * size_t(p.N) + size_t(gn);
                if (p.add_residual != 0u) {
                    y[dst] = f32_to_bf16(bf16_to_f32(y[dst]) + val);
                } else {
                    y[dst] = f32_to_bf16(val);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

// ---------------------------------------------------------------------------
// 3. Conv Reorder (`[B, F, T, C]` -> `[B, T, C * F]`) & Chunk PosEmb Compaction
// ---------------------------------------------------------------------------

#define DEFINE_AUDIO_INFER_REORDER_AND_POSEMB(SUFFIX, ACT_T)                   \
    kernel void audio_infer_conv_reorder_##SUFFIX(                             \
        const device ACT_T* inp [[buffer(0)]],                                 \
        device ACT_T* out [[buffer(1)]],                                       \
        constant AudioInferConvReorderParams& p [[buffer(2)]],                 \
        uint2 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        uint cf = gid.x;                                                       \
        uint bt = gid.y;                                                       \
        uint CF = p.C * p.F;                                                   \
        uint BT = p.B * p.T;                                                   \
        if (cf >= CF || bt >= BT) return;                                      \
        uint b = bt / p.T;                                                     \
        uint t = bt - b * p.T;                                                 \
        uint c = cf / p.F;                                                     \
        uint f = cf - c * p.F;                                                 \
        size_t src = (((size_t(b) * size_t(p.F) + size_t(f)) * size_t(p.T) + size_t(t)) \
                     * size_t(p.C)) + size_t(c);                               \
        out[size_t(bt) * size_t(CF) + size_t(cf)] = inp[src];                  \
    }                                                                          \
    kernel void audio_infer_add_pos_emb_chunks_##SUFFIX(                       \
        const device ACT_T* inp [[buffer(0)]],                                 \
        const device ACT_T* pos_emb [[buffer(1)]],                             \
        device ACT_T* out [[buffer(2)]],                                       \
        constant AudioInferPosEmbChunkParams& p [[buffer(3)]],                 \
        uint2 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        uint d = gid.x;                                                        \
        uint row = gid.y;                                                      \
        uint total_rows = (p.B > 1u) ? ((p.B - 1u) * p.T + p.last_valid_t) : p.last_valid_t; \
        if (d >= p.D || row >= total_rows) return;                             \
        uint t = row % p.T;                                                    \
        out[size_t(row) * size_t(p.D) + size_t(d)] = infer_f32_to_act<ACT_T>(  \
            infer_act_to_f32(inp[size_t(row) * size_t(p.D) + size_t(d)])       \
          + infer_act_to_f32(pos_emb[size_t(t) * size_t(p.D) + size_t(d)])     \
        );                                                                     \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_AUDIO_INFER_REORDER_AND_POSEMB(f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_AUDIO_INFER_REORDER_AND_POSEMB(bf16, bf16_t)
#endif

// ---------------------------------------------------------------------------
// 4. Zero-Barrier 1-SG LayerNorm & Bias/Activation Fusion
// ---------------------------------------------------------------------------

template <typename ActT>
inline void audio_infer_layer_norm_impl(
    const device ActT* x,
    const device ActT* w,
    const device ActT* b,
    device ActT* y,
    constant AudioInferNormParams& p,
    uint tg_id,
    uint lane
) {
    uint m = tg_id;
    if (m >= p.M) {
        return;
    }
    const device ActT* x_row = x + size_t(m) * size_t(p.D);
    device ActT* y_row = y + size_t(m) * size_t(p.D);
    uint d4 = p.D >> 2;
    uint d_vec_end = d4 << 2;

    float sum = 0.0f;
    for (uint i = lane; i < d4; i += 32u) {
        float4 v = infer_actx4_to_f32x4(x_row + (i << 2));
        sum += (v.x + v.y) + (v.z + v.w);
    }
    for (uint i = d_vec_end + lane; i < p.D; i += 32u) {
        sum += infer_act_to_f32(x_row[i]);
    }
    float mean = simd_sum(sum) / float(p.D);

    float sq_sum = 0.0f;
    for (uint i = lane; i < d4; i += 32u) {
        float4 d = infer_actx4_to_f32x4(x_row + (i << 2)) - float4(mean);
        sq_sum = fma(d.x, d.x, fma(d.y, d.y, fma(d.z, d.z, fma(d.w, d.w, sq_sum))));
    }
    for (uint i = d_vec_end + lane; i < p.D; i += 32u) {
        float d = infer_act_to_f32(x_row[i]) - mean;
        sq_sum = fma(d, d, sq_sum);
    }
    float inv_std = rsqrt(simd_sum(sq_sum) / float(p.D) + p.eps);

    for (uint i = lane; i < d4; i += 32u) {
        uint off = i << 2;
        float4 v = infer_actx4_to_f32x4(x_row + off);
        float4 wi = infer_actx4_to_f32x4(w + off);
        float4 bi = infer_actx4_to_f32x4(b + off);
        infer_store_actx4(y_row + off, fma((v - float4(mean)) * inv_std, wi, bi));
    }
    for (uint i = d_vec_end + lane; i < p.D; i += 32u) {
        float v = infer_act_to_f32(x_row[i]);
        float wi = infer_act_to_f32(w[i]);
        float bi = infer_act_to_f32(b[i]);
        y_row[i] = infer_f32_to_act<ActT>(fma((v - mean) * inv_std, wi, bi));
    }
}

#define DEFINE_AUDIO_INFER_NORM_AND_BIAS(SUFFIX, ACT_T)                        \
    kernel void audio_infer_layer_norm_##SUFFIX(                               \
        const device ACT_T* x [[buffer(0)]],                                   \
        const device ACT_T* w [[buffer(1)]],                                   \
        const device ACT_T* b [[buffer(2)]],                                   \
        device ACT_T* y [[buffer(3)]],                                         \
        constant AudioInferNormParams& p [[buffer(4)]],                        \
        uint tg_id [[threadgroup_position_in_grid]],                           \
        uint lane [[thread_index_in_simdgroup]]                                \
    ) {                                                                        \
        audio_infer_layer_norm_impl<ACT_T>(x, w, b, y, p, tg_id, lane);        \
    }                                                                          \
    kernel void audio_infer_add_bias_act_##SUFFIX(                             \
        device ACT_T* y [[buffer(0)]],                                         \
        const device ACT_T* bias [[buffer(1)]],                                \
        const device ACT_T* delta [[buffer(2)]],                               \
        constant AudioInferBiasActParams& p [[buffer(3)]],                     \
        uint2 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        uint n = gid.x;                                                        \
        uint m = gid.y;                                                        \
        if (n >= p.N || m >= p.M) return;                                      \
        size_t idx = size_t(m) * size_t(p.N) + size_t(n);                      \
        float b = infer_act_to_f32(bias[n]);                                   \
        if (p.mode == 0u) {                                                    \
            y[idx] = infer_f32_to_act<ACT_T>(infer_act_to_f32(y[idx]) + b);    \
        } else if (p.mode == 1u) {                                             \
            y[idx] = infer_f32_to_act<ACT_T>(infer_gelu_exact_f32(infer_act_to_f32(y[idx]) + b)); \
        } else {                                                               \
            y[idx] = infer_f32_to_act<ACT_T>(                                  \
                infer_act_to_f32(y[idx]) + infer_act_to_f32(delta[idx]) + b    \
            );                                                                 \
        }                                                                      \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_AUDIO_INFER_NORM_AND_BIAS(f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_AUDIO_INFER_NORM_AND_BIAS(bf16, bf16_t)
#endif

// ---------------------------------------------------------------------------
// 5. Block-Diagonal Bidirectional Windowed Multi-Head Self-Attention
//    Grid: (n_heads, seq_len, 1) threadgroups, 32 threads/TG (head_dim in {32, 64, 96, 128}).
// ---------------------------------------------------------------------------

template <typename ActT>
inline void audio_infer_windowed_mha_impl(
    const device ActT* qkv,
    device ActT* out,
    constant AudioInferWindowedMhaParams& p,
    uint2 tg_id,
    uint lane
) {
    uint h = tg_id.x;
    uint m = tg_id.y;
    if (h >= p.n_heads || m >= p.seq_len) {
        return;
    }

    uint D = p.n_heads * p.head_dim;
    uint qkv_stride = 3u * D;
    uint win_start = (m / p.win_size) * p.win_size;
    uint win_end = min(win_start + p.win_size, p.seq_len);

    uint elems = p.head_dim >> 5;
    uint d_off = lane * elems;

    const device ActT* q_ptr =
        qkv + size_t(m) * size_t(qkv_stride) + size_t(h * p.head_dim + d_off);
    float qv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint e = 0; e < elems; ++e) {
        qv[e] = infer_act_to_f32(q_ptr[e]);
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float ov[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint t = win_start; t < win_end; ++t) {
        const device ActT* row = qkv + size_t(t) * size_t(qkv_stride);
        const device ActT* k_ptr = row + size_t(D + h * p.head_dim + d_off);
        const device ActT* v_ptr = row + size_t(2u * D + h * p.head_dim + d_off);

        float part = 0.0f;
        for (uint e = 0; e < elems; ++e) {
            part = fma(qv[e], infer_act_to_f32(k_ptr[e]), part);
        }
        float score = simd_sum(part) * p.scale;

        float new_max = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_max);
        float beta = exp(score - new_max);
        l_sum = l_sum * alpha + beta;
        m_max = new_max;

        for (uint e = 0; e < elems; ++e) {
            ov[e] = fma(ov[e], alpha, beta * infer_act_to_f32(v_ptr[e]));
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device ActT* o_ptr = out + size_t(m) * size_t(D) + size_t(h * p.head_dim + d_off);
    for (uint e = 0; e < elems; ++e) {
        o_ptr[e] = infer_f32_to_act<ActT>(ov[e] * inv_l);
    }
}

#define DEFINE_AUDIO_INFER_WINDOWED_MHA(SUFFIX, ACT_T)                         \
    kernel void audio_infer_windowed_mha_##SUFFIX(                             \
        const device ACT_T* qkv [[buffer(0)]],                                 \
        device ACT_T* out [[buffer(1)]],                                       \
        constant AudioInferWindowedMhaParams& p [[buffer(2)]],                 \
        uint2 tg_id [[threadgroup_position_in_grid]],                          \
        uint lane [[thread_index_in_simdgroup]]                                \
    ) {                                                                        \
        audio_infer_windowed_mha_impl<ACT_T>(qkv, out, p, tg_id, lane);        \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_AUDIO_INFER_WINDOWED_MHA(f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_AUDIO_INFER_WINDOWED_MHA(bf16, bf16_t)
#endif

// ---------------------------------------------------------------------------
// 8. CosyVoice3 / DiT / HiFT FP32 Audio Inference Primitives (clade:DES-526)
// ---------------------------------------------------------------------------

struct AudioInferAdaLnZeroParams {
    uint rows;
    uint dim;
    float eps;
    uint mode; // 0: LN(x) * (1 + scale) + shift; 1: residual + gate * x
};

struct AudioInferCausalConv1dParams {
    uint c_in;
    uint c_out;
    uint seq_len;
    uint kernel_size;
    uint dilation;
    uint groups;
    uint cache_len;
    uint right_pad; // 0: left-causal [cache, x], 1: right-lookahead [x, cache]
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
    uint chunk_size;      // 0 = full bidirectional, >0 = block-chunk causal
    int num_left_chunks;  // <0 = all left chunks
    float scale;
    uint _pad;
};

kernel void audio_infer_adaln_zero_f32(
    const device float* x [[buffer(0)]],
    const device float* scale_or_gate [[buffer(1)]],
    const device float* shift_or_res [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant AudioInferAdaLnZeroParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tg_id >= p.rows) {
        return;
    }
    const size_t base = size_t(tg_id) * size_t(p.dim);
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
    float mean = simd_sum(sum) / float(p.dim);

    float var_sum = 0.0f;
    for (uint d = lane; d < p.dim; d += 32u) {
        float diff = x[base + d] - mean;
        var_sum += diff * diff;
    }
    float inv_std = rsqrt(simd_sum(var_sum) / float(p.dim) + p.eps);

    for (uint d = lane; d < p.dim; d += 32u) {
        float norm = (x[base + d] - mean) * inv_std;
        y[base + d] = norm * (1.0f + scale_or_gate[d]) + shift_or_res[d];
    }
}

kernel void audio_infer_causal_conv1d_step_f32(
    const device float* x [[buffer(0)]],      // [c_in, seq_len]
    const device float* cache [[buffer(1)]],  // [c_in, cache_len] (may be dummy when cache_len == 0)
    const device float* weight [[buffer(2)]], // [c_out, c_in / groups, kernel_size]
    const device float* bias [[buffer(3)]],   // [c_out]
    device float* y [[buffer(4)]],            // [c_out, seq_len]
    constant AudioInferCausalConv1dParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint t = gid.x;
    const uint oc = gid.y;
    if (t >= p.seq_len || oc >= p.c_out) {
        return;
    }
    const uint c_in_per_group = p.c_in / p.groups;
    const uint c_out_per_group = p.c_out / p.groups;
    const uint g = oc / c_out_per_group;
    const uint ic_start = g * c_in_per_group;
    const int pad_span = int((p.kernel_size - 1u) * p.dilation);

    float acc = (p.has_bias != 0u) ? bias[oc] : 0.0f;
    for (uint ic_rel = 0u; ic_rel < c_in_per_group; ++ic_rel) {
        const uint ic = ic_start + ic_rel;
        const size_t x_row = size_t(ic) * size_t(p.seq_len);
        const size_t c_row = size_t(ic) * size_t(p.cache_len);
        const size_t w_row = (size_t(oc) * size_t(c_in_per_group) + size_t(ic_rel)) * size_t(p.kernel_size);
        for (uint k = 0u; k < p.kernel_size; ++k) {
            float sample = 0.0f;
            if (p.right_pad == 0u) {
                int pos = int(t) + int(k * p.dilation) - pad_span;
                if (pos >= 0 && pos < int(p.seq_len)) {
                    sample = x[x_row + size_t(pos)];
                } else if (pos < 0 && p.cache_len > 0u) {
                    int c_idx = int(p.cache_len) + pos;
                    if (c_idx >= 0 && c_idx < int(p.cache_len)) {
                        sample = cache[c_row + size_t(c_idx)];
                    }
                }
            } else {
                int pos = int(t) + int(k * p.dilation);
                if (pos >= 0 && pos < int(p.seq_len)) {
                    sample = x[x_row + size_t(pos)];
                } else if (pos >= int(p.seq_len) && p.cache_len > 0u) {
                    int c_idx = pos - int(p.seq_len);
                    if (c_idx >= 0 && c_idx < int(p.cache_len)) {
                        sample = cache[c_row + size_t(c_idx)];
                    }
                }
            }
            acc = fma(sample, weight[w_row + size_t(k)], acc);
        }
    }
    y[size_t(oc) * size_t(p.seq_len) + size_t(t)] = acc;
}

kernel void audio_infer_nsf_sine_source_f32(
    const device float* f0_frames [[buffer(0)]],  // [n_frames]
    const device float* phase_cum [[buffer(1)]],  // [n_frames, n_harmonics] (in radians)
    const device float* noise_in [[buffer(2)]],   // [total_samples, n_harmonics]
    device float* sine_out [[buffer(3)]],         // [total_samples, n_harmonics]
    device float* uv_out [[buffer(4)]],           // [total_samples]
    constant AudioInferNsfSineParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint h = gid.x;
    const uint s = gid.y;
    const uint total_samples = p.n_frames * p.upsample_scale;
    if (h >= p.n_harmonics || s >= total_samples) {
        return;
    }
    const uint frame = s / p.upsample_scale;
    const uint sub = s - frame * p.upsample_scale;
    const uint next_frame = (frame + 1u < p.n_frames) ? (frame + 1u) : (p.n_frames - 1u);
    const float f0_cur = f0_frames[frame];
    const float f0_next = f0_frames[next_frame];
    const float inv_up = 1.0f / float(p.upsample_scale);
    const float f0 = f0_cur + (f0_next - f0_cur) * (float(sub) * inv_up);
    const float uv = (f0 > p.voiced_threshold) ? 1.0f : 0.0f;
    if (h == 0u) {
        uv_out[s] = uv;
    }
    const float base_phase = phase_cum[size_t(frame) * size_t(p.n_harmonics) + size_t(h)];
    const float two_pi = 6.2831853071795864769f;
    const float sub_p1 = float(sub + 1u);
    const float sum_f0 =
        sub_p1 * f0_cur + (f0_next - f0_cur) * (0.5f * float(sub) * sub_p1 * inv_up);
    const float phase = base_phase + two_pi * float(h + 1u) * (sum_f0 / p.sample_rate);
    const float sine_val = sin(phase) * p.sine_amp;
    const float noise_amp = uv * p.noise_std + (1.0f - uv) * (p.sine_amp / 3.0f);
    const size_t idx = size_t(s) * size_t(p.n_harmonics) + size_t(h);
    sine_out[idx] = sine_val * uv + noise_amp * noise_in[idx];
}

kernel void audio_infer_chunk_causal_sdpa_f32(
    const device float* q [[buffer(0)]],   // [B, H, T, D]
    const device float* k [[buffer(1)]],   // [B, H, T, D]
    const device float* v [[buffer(2)]],   // [B, H, T, D]
    device float* out [[buffer(3)]],       // [B, H, T, D]
    constant AudioInferChunkCausalSdpaParams& p [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg_id.x;
    const uint t = tg_id.y;
    const uint b = tg_id.z;
    if (b >= p.batch || h >= p.n_heads || t >= p.seq_len) {
        return;
    }
    const uint hd = p.head_dim;
    const uint per_lane = (hd + 31u) / 32u;
    const size_t head_base = (size_t(b) * size_t(p.n_heads) + size_t(h)) * size_t(p.seq_len) * size_t(hd);
    const size_t q_base = head_base + size_t(t) * size_t(hd);

    float q_reg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o_reg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint i = 0u; i < per_lane; ++i) {
        uint d = lane + i * 32u;
        if (d < hd) {
            q_reg[i] = q[q_base + d];
        }
    }

    uint min_k = 0u;
    uint max_k = p.seq_len;
    if (p.chunk_size > 0u) {
        uint chunk_id = t / p.chunk_size;
        max_k = min(p.seq_len, (chunk_id + 1u) * p.chunk_size);
        if (p.num_left_chunks >= 0) {
            uint left = uint(p.num_left_chunks);
            uint start_chunk = (chunk_id > left) ? (chunk_id - left) : 0u;
            min_k = start_chunk * p.chunk_size;
        }
    }

    float max_score = -INFINITY;
    float sum_exp = 0.0f;
    for (uint j = min_k; j < max_k; ++j) {
        const size_t kv_base = head_base + size_t(j) * size_t(hd);
        float dot = 0.0f;
        for (uint i = 0u; i < per_lane; ++i) {
            uint d = lane + i * 32u;
            if (d < hd) {
                dot = fma(q_reg[i], k[kv_base + d], dot);
            }
        }
        float score = simd_sum(dot) * p.scale;
        float new_max = max(max_score, score);
        float alpha = (max_score == -INFINITY) ? 0.0f : exp(max_score - new_max);
        float weight = exp(score - new_max);
        sum_exp = sum_exp * alpha + weight;
        for (uint i = 0u; i < per_lane; ++i) {
            uint d = lane + i * 32u;
            if (d < hd) {
                o_reg[i] = o_reg[i] * alpha + weight * v[kv_base + d];
            }
        }
        max_score = new_max;
    }

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (uint i = 0u; i < per_lane; ++i) {
        uint d = lane + i * 32u;
        if (d < hd) {
            out[q_base + d] = o_reg[i] * inv_sum;
        }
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
    uint mode; // 0: SiLU, 1: Mish, 2: LeakyReLU(alpha), 3: dst += alpha*src, 4: dst = 0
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

template <typename ActT>
inline void audio_infer_adaln_mod_f32_to_act_impl(
    const device float* x,
    const device ActT* scale,
    const device ActT* shift,
    device ActT* y,
    constant AudioInferAdaLnZeroParams& p,
    uint tg_id,
    uint lane
) {
    if (tg_id >= p.rows) {
        return;
    }
    const size_t base = size_t(tg_id) * size_t(p.dim);
    float sum = 0.0f;
    for (uint d = lane; d < p.dim; d += 32u) {
        sum += x[base + d];
    }
    float mean = simd_sum(sum) / float(p.dim);
    float var_sum = 0.0f;
    for (uint d = lane; d < p.dim; d += 32u) {
        float diff = x[base + d] - mean;
        var_sum += diff * diff;
    }
    float inv_std = rsqrt(simd_sum(var_sum) / float(p.dim) + p.eps);
    for (uint d = lane; d < p.dim; d += 32u) {
        float norm = (x[base + d] - mean) * inv_std;
        float sc = infer_act_to_f32(scale[d]);
        float sh = infer_act_to_f32(shift[d]);
        y[base + d] = infer_f32_to_act<ActT>(norm * (1.0f + sc) + sh);
    }
}

template <typename ActT>
inline void audio_infer_adaln_gate_act_to_f32_impl(
    const device ActT* delta,
    const device ActT* gate,
    const device float* residual,
    device float* y,
    constant AudioInferAdaLnZeroParams& p,
    uint tg_id,
    uint lane
) {
    if (tg_id >= p.rows) {
        return;
    }
    const size_t base = size_t(tg_id) * size_t(p.dim);
    for (uint d = lane; d < p.dim; d += 32u) {
        y[base + d] = residual[base + d] + infer_act_to_f32(gate[d]) * infer_act_to_f32(delta[base + d]);
    }
}

template <typename ActT>
inline void audio_infer_dit_qkv_rope_act_to_f32_impl(
    const device ActT* qkv,
    device float* q_out,
    device float* k_out,
    device float* v_out,
    constant AudioInferDitQkvRopeParams& p,
    uint3 gid
) {
    const uint pair = gid.x;
    const uint t = gid.y;
    const uint bh = gid.z;
    const uint half_d = p.head_dim >> 1u;
    if (pair >= half_d || t >= p.seq_len || bh >= p.batch * p.n_heads) {
        return;
    }
    const uint b = bh / p.n_heads;
    const uint h = bh - b * p.n_heads;
    const uint inner = p.n_heads * p.head_dim;
    const size_t row = size_t(b * p.seq_len + t) * size_t(3u * inner);
    const size_t dst = (size_t(bh) * size_t(p.seq_len) + size_t(t)) * size_t(p.head_dim) + size_t(2u * pair);
    const size_t h_off = size_t(h) * size_t(p.head_dim) + size_t(2u * pair);

    const float freq = pow(p.rope_theta, -float(2u * pair) / float(p.head_dim));
    const float angle = float(t) * freq;
    const float c = cos(angle);
    const float s = sin(angle);

    const float q0 = infer_act_to_f32(qkv[row + h_off]);
    const float q1 = infer_act_to_f32(qkv[row + h_off + 1u]);
    const float k0 = infer_act_to_f32(qkv[row + size_t(inner) + h_off]);
    const float k1 = infer_act_to_f32(qkv[row + size_t(inner) + h_off + 1u]);
    // Upstream FunAudioLLM/CosyVoice (`DiT/modules.py::AttnProcessor`) applies
    // `x_transformers.apply_rotary_pos_emb(q, freqs)` with `rot_dim = head_dim` BEFORE splitting
    // `[B, N, heads * head_dim]` into heads, so only head 0 is rotated and heads 1..N stay
    // unrotated.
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

    v_out[dst] = infer_act_to_f32(qkv[row + size_t(2u * inner) + h_off]);
    v_out[dst + 1u] = infer_act_to_f32(qkv[row + size_t(2u * inner) + h_off + 1u]);
}

template <typename ActT>
inline void audio_infer_bhtd_to_btd_f32_to_act_impl(
    const device float* src,
    device ActT* dst,
    constant AudioInferDitQkvRopeParams& p,
    uint3 gid
) {
    const uint d = gid.x;
    const uint t = gid.y;
    const uint bh = gid.z;
    if (d >= p.head_dim || t >= p.seq_len || bh >= p.batch * p.n_heads) {
        return;
    }
    const uint b = bh / p.n_heads;
    const uint h = bh - b * p.n_heads;
    const uint inner = p.n_heads * p.head_dim;
    const size_t src_idx = (size_t(bh) * size_t(p.seq_len) + size_t(t)) * size_t(p.head_dim) + size_t(d);
    const size_t dst_idx = size_t(b * p.seq_len + t) * size_t(inner) + size_t(h * p.head_dim + d);
    dst[dst_idx] = infer_f32_to_act<ActT>(src[src_idx]);
}

template <typename ActT>
inline void audio_infer_dit_pack_input_act_impl(
    const device float* x_mel,
    const device float* cond,
    const device float* mu,
    const device float* spks,
    device ActT* cat_out,
    constant AudioInferDitPackParams& p,
    uint3 gid
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    const uint in_cat = 2u * p.mel_dim + p.mu_dim + p.spk_dim;
    if (c >= in_cat || t >= p.seq_len || b >= 2u) {
        return;
    }
    float val = 0.0f;
    if (c < p.mel_dim) {
        val = x_mel[size_t(t) * size_t(p.mel_dim) + size_t(c)];
    } else if (b == 0u) {
        if (c < 2u * p.mel_dim) {
            val = cond[size_t(t) * size_t(p.mel_dim) + size_t(c - p.mel_dim)];
        } else if (c < 2u * p.mel_dim + p.mu_dim) {
            val = mu[size_t(t) * size_t(p.mu_dim) + size_t(c - 2u * p.mel_dim)];
        } else {
            val = spks[c - (2u * p.mel_dim + p.mu_dim)];
        }
    }
    cat_out[size_t(b * p.seq_len + t) * size_t(in_cat) + size_t(c)] = infer_f32_to_act<ActT>(val);
}

template <typename ActT>
inline void audio_infer_cfg_euler_step_act_impl(
    const device ActT* v_both,
    device float* x_mel,
    constant AudioInferCfgEulerParams& p,
    uint gid
) {
    if (gid >= p.n) {
        return;
    }
    const float vc = infer_act_to_f32(v_both[gid]);
    const float vu = infer_act_to_f32(v_both[size_t(p.n) + size_t(gid)]);
    const float vel = (1.0f + p.cfg_rate) * vc - p.cfg_rate * vu;
    x_mel[gid] += p.dt * vel;
}

template <typename ActT>
inline void audio_infer_silu_act_impl(
    device ActT* x,
    uint count,
    uint gid
) {
    if (gid >= count) {
        return;
    }
    const float v = infer_act_to_f32(x[gid]);
    const float out_v = (v < -80.0f) ? 0.0f : ((v > 80.0f) ? v : (v / (1.0f + exp(-v))));
    x[gid] = infer_f32_to_act<ActT>(out_v);
}

template <typename ActT>
inline void audio_infer_btd_act_to_f32_bct_impl(
    const device ActT* src,
    device float* dst_btd,
    device float* dst_bct,
    constant AudioInferBtdBctParams& p,
    uint3 gid
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= p.channels || t >= p.seq_len || b >= p.batch) {
        return;
    }
    const size_t btd_idx = (size_t(b) * size_t(p.seq_len) + size_t(t)) * size_t(p.channels) + size_t(c);
    const size_t bct_idx = (size_t(b) * size_t(p.channels) + size_t(c)) * size_t(p.seq_len) + size_t(t);
    const float v = infer_act_to_f32(src[btd_idx]);
    dst_btd[btd_idx] = v;
    dst_bct[bct_idx] = v;
}

#define DEFINE_AUDIO_INFER_DIT_FUSED(SUFFIX, ACT_T)                            \
    kernel void audio_infer_adaln_mod_f32_to_act_##SUFFIX(                     \
        const device float* x [[buffer(0)]],                                   \
        const device ACT_T* scale [[buffer(1)]],                               \
        const device ACT_T* shift [[buffer(2)]],                               \
        device ACT_T* y [[buffer(3)]],                                         \
        constant AudioInferAdaLnZeroParams& p [[buffer(4)]],                   \
        uint tg_id [[threadgroup_position_in_grid]],                           \
        uint lane [[thread_index_in_simdgroup]]                                \
    ) {                                                                        \
        audio_infer_adaln_mod_f32_to_act_impl<ACT_T>(                          \
            x, scale, shift, y, p, tg_id, lane                                 \
        );                                                                     \
    }                                                                          \
    kernel void audio_infer_adaln_gate_act_to_f32_##SUFFIX(                    \
        const device ACT_T* delta [[buffer(0)]],                               \
        const device ACT_T* gate [[buffer(1)]],                                \
        const device float* residual [[buffer(2)]],                            \
        device float* y [[buffer(3)]],                                         \
        constant AudioInferAdaLnZeroParams& p [[buffer(4)]],                   \
        uint tg_id [[threadgroup_position_in_grid]],                           \
        uint lane [[thread_index_in_simdgroup]]                                \
    ) {                                                                        \
        audio_infer_adaln_gate_act_to_f32_impl<ACT_T>(                         \
            delta, gate, residual, y, p, tg_id, lane                           \
        );                                                                     \
    }                                                                          \
    kernel void audio_infer_dit_qkv_rope_act_to_f32_##SUFFIX(                  \
        const device ACT_T* qkv [[buffer(0)]],                                 \
        device float* q_out [[buffer(1)]],                                     \
        device float* k_out [[buffer(2)]],                                     \
        device float* v_out [[buffer(3)]],                                     \
        constant AudioInferDitQkvRopeParams& p [[buffer(4)]],                  \
        uint3 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        audio_infer_dit_qkv_rope_act_to_f32_impl<ACT_T>(                       \
            qkv, q_out, k_out, v_out, p, gid                                   \
        );                                                                     \
    }                                                                          \
    kernel void audio_infer_bhtd_to_btd_f32_to_act_##SUFFIX(                   \
        const device float* src [[buffer(0)]],                                 \
        device ACT_T* dst [[buffer(1)]],                                       \
        constant AudioInferDitQkvRopeParams& p [[buffer(2)]],                  \
        uint3 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        audio_infer_bhtd_to_btd_f32_to_act_impl<ACT_T>(src, dst, p, gid);      \
    }                                                                          \
    kernel void audio_infer_dit_pack_input_act_##SUFFIX(                       \
        const device float* x_mel [[buffer(0)]],                               \
        const device float* cond [[buffer(1)]],                                \
        const device float* mu [[buffer(2)]],                                  \
        const device float* spks [[buffer(3)]],                                \
        device ACT_T* cat_out [[buffer(4)]],                                   \
        constant AudioInferDitPackParams& p [[buffer(5)]],                     \
        uint3 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        audio_infer_dit_pack_input_act_impl<ACT_T>(                            \
            x_mel, cond, mu, spks, cat_out, p, gid                             \
        );                                                                     \
    }                                                                          \
    kernel void audio_infer_cfg_euler_step_act_##SUFFIX(                       \
        const device ACT_T* v_both [[buffer(0)]],                              \
        device float* x_mel [[buffer(1)]],                                     \
        constant AudioInferCfgEulerParams& p [[buffer(2)]],                    \
        uint gid [[thread_position_in_grid]]                                   \
    ) {                                                                        \
        audio_infer_cfg_euler_step_act_impl<ACT_T>(v_both, x_mel, p, gid);     \
    }                                                                          \
    kernel void audio_infer_silu_act_##SUFFIX(                                 \
        device ACT_T* x [[buffer(0)]],                                         \
        constant uint& count [[buffer(1)]],                                    \
        uint gid [[thread_position_in_grid]]                                   \
    ) {                                                                        \
        audio_infer_silu_act_impl<ACT_T>(x, count, gid);                       \
    }                                                                          \
    kernel void audio_infer_btd_act_to_f32_bct_##SUFFIX(                       \
        const device ACT_T* src [[buffer(0)]],                                 \
        device float* dst_btd [[buffer(1)]],                                   \
        device float* dst_bct [[buffer(2)]],                                   \
        constant AudioInferBtdBctParams& p [[buffer(3)]],                      \
        uint3 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        audio_infer_btd_act_to_f32_bct_impl<ACT_T>(                            \
            src, dst_btd, dst_bct, p, gid                                      \
        );                                                                     \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_AUDIO_INFER_DIT_FUSED(f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_AUDIO_INFER_DIT_FUSED(bf16, bf16_t)
#endif

kernel void audio_infer_bct_add_to_btd_f32(
    const device float* src_bct [[buffer(0)]],
    device float* dst_btd [[buffer(1)]],
    constant AudioInferBtdBctParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= p.channels || t >= p.seq_len || b >= p.batch) {
        return;
    }
    const size_t btd_idx = (size_t(b) * size_t(p.seq_len) + size_t(t)) * size_t(p.channels) + size_t(c);
    const size_t bct_idx = (size_t(b) * size_t(p.channels) + size_t(c)) * size_t(p.seq_len) + size_t(t);
    dst_btd[btd_idx] += src_bct[bct_idx];
}

kernel void audio_infer_elem_act_f32(
    const device float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant AudioInferElemActParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) {
        return;
    }
    if (p.mode == 4u) {
        dst[gid] = 0.0f;
        return;
    }
    const float v = src[gid];
    if (p.mode == 0u) {
        dst[gid] = (v < -80.0f) ? 0.0f : ((v > 80.0f) ? v : (v / (1.0f + exp(-v))));
    } else if (p.mode == 1u) {
        const float sp = (v > 20.0f) ? v : ((v < -80.0f) ? 0.0f : log(1.0f + exp(v)));
        const float t = (sp > 20.0f) ? 1.0f : tanh(sp);
        dst[gid] = v * t;
    } else if (p.mode == 2u) {
        dst[gid] = (v < 0.0f) ? (v * p.alpha) : v;
    } else if (p.mode == 3u) {
        dst[gid] += p.alpha * v;
    } else if (p.mode == 5u) {
        dst[gid] = (v < 0.0f) ? (exp(max(v, -80.0f)) - 1.0f) : v;
    }
}

kernel void audio_infer_snake_f32(
    const device float* x [[buffer(0)]],
    const device float* alpha [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant AudioInferSnakeParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint t = gid.x;
    const uint c = gid.y;
    if (t >= p.seq_len || c >= p.channels) {
        return;
    }
    const size_t idx = size_t(c) * size_t(p.seq_len) + size_t(t);
    const float a = max(alpha[c], 1e-6f);
    const float v = x[idx];
    const float s = sin(a * v);
    y[idx] = v + (s * s) / a;
}

kernel void audio_infer_nearest_upsample_ct_f32(
    const device float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant AudioInferUpsampleParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint t_out = gid.x;
    const uint c = gid.y;
    const uint out_len = p.in_len * p.stride;
    if (t_out >= out_len || c >= p.channels) {
        return;
    }
    y[size_t(c) * size_t(out_len) + size_t(t_out)] = x[size_t(c) * size_t(p.in_len) + size_t(t_out / p.stride)];
}

kernel void audio_infer_add_ct_f32(
    device float* dst [[buffer(0)]],
    const device float* src [[buffer(1)]],
    constant AudioInferAddCtParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint t = gid.x;
    const uint c = gid.y;
    if (t >= p.copy_t || c >= p.channels) {
        return;
    }
    dst[size_t(c) * size_t(p.dst_t) + size_t(t)] += src[size_t(c) * size_t(p.src_t) + size_t(t)];
}

kernel void audio_infer_extract_conv_cache_f32(
    const device float* x [[buffer(0)]],
    const device float* prev_cache [[buffer(1)]],
    device float* next_cache [[buffer(2)]],
    constant AudioInferCacheExtractParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint k = gid.x;
    const uint c = gid.y;
    if (k >= p.cache_len || c >= p.c_in) {
        return;
    }
    float val = 0.0f;
    if (p.commit_len >= p.cache_len) {
        const uint src_t = p.commit_len - p.cache_len + k;
        val = x[size_t(c) * size_t(p.seq_len) + size_t(src_t)];
    } else {
        const uint keep = p.cache_len - p.commit_len;
        if (k < keep) {
            if (p.has_prev != 0u) {
                val = prev_cache[size_t(c) * size_t(p.cache_len) + size_t(p.commit_len + k)];
            }
        } else {
            val = x[size_t(c) * size_t(p.seq_len) + size_t(k - keep)];
        }
    }
    next_cache[size_t(c) * size_t(p.cache_len) + size_t(k)] = val;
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

kernel void audio_infer_strided_conv1d_f32(
    const device float* x [[buffer(0)]],
    const device float* weight [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant AudioInferStridedConv1dParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint to = gid.x;
    const uint oc = gid.y;
    if (to >= p.t_out || oc >= p.c_out) {
        return;
    }
    float acc = bias[oc];
    const size_t w_oc = size_t(oc) * size_t(p.c_in) * size_t(p.kernel_size);
    for (uint ic = 0u; ic < p.c_in; ++ic) {
        const size_t x_row = size_t(ic) * size_t(p.t_in);
        const size_t w_row = w_oc + size_t(ic) * size_t(p.kernel_size);
        for (uint k = 0u; k < p.kernel_size; ++k) {
            const uint p_idx = to * p.stride + k;
            if (p_idx >= p.left_pad) {
                const uint src_t = p_idx - p.left_pad;
                if (src_t < p.t_in) {
                    acc = fma(x[x_row + size_t(src_t)], weight[w_row + size_t(k)], acc);
                }
            }
        }
    }
    y[size_t(oc) * size_t(p.t_out) + size_t(to)] = acc;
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

kernel void audio_infer_reflect_pad_left_1_ct_f32(
    const device float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant AudioInferReflectPad1Params& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint t_out = gid.x;
    const uint c = gid.y;
    const uint out_len = p.seq_len + 1u;
    if (t_out >= out_len || c >= p.channels) {
        return;
    }
    const size_t src_row = size_t(c) * size_t(p.seq_len);
    const size_t dst_row = size_t(c) * size_t(out_len);
    const uint src_t = (t_out == 0u) ? ((p.seq_len > 1u) ? 1u : 0u) : (t_out - 1u);
    y[dst_row + size_t(t_out)] = x[src_row + size_t(src_t)];
}

template <typename ActT>
inline void audio_infer_conv1d_im2col_f32_to_act_impl(
    const device float* x,
    const device float* cache,
    device ActT* col_out,
    constant AudioInferConv1dIm2ColParams& p,
    uint2 gid
) {
    const uint k_eff = p.c_in * p.kernel_size;
    const uint col = gid.x;
    const uint tr = gid.y;
    if (col >= k_eff || tr >= p.t_count) {
        return;
    }
    const uint ic = col / p.kernel_size;
    const uint k = col - ic * p.kernel_size;
    const uint t = p.t_start + tr;
    const int pad_span = int((p.kernel_size - 1u) * p.dilation);
    float sample = 0.0f;
    if (p.right_pad == 0u) {
        int pos = int(t) + int(k * p.dilation) - pad_span;
        if (pos >= 0 && pos < int(p.seq_len)) {
            sample = x[size_t(ic) * size_t(p.seq_len) + size_t(pos)];
        } else if (pos < 0 && p.cache_len > 0u) {
            int c_idx = int(p.cache_len) + pos;
            if (c_idx >= 0 && c_idx < int(p.cache_len)) {
                sample = cache[size_t(ic) * size_t(p.cache_len) + size_t(c_idx)];
            }
        }
    } else {
        int pos = int(t) + int(k * p.dilation);
        if (pos >= 0 && pos < int(p.seq_len)) {
            sample = x[size_t(ic) * size_t(p.seq_len) + size_t(pos)];
        } else if (pos >= int(p.seq_len) && p.cache_len > 0u) {
            int c_idx = pos - int(p.seq_len);
            if (c_idx >= 0 && c_idx < int(p.cache_len)) {
                sample = cache[size_t(ic) * size_t(p.cache_len) + size_t(c_idx)];
            }
        }
    }
    col_out[size_t(tr) * size_t(k_eff) + size_t(col)] = infer_f32_to_act<ActT>(sample);
}

template <typename ActT>
inline void audio_infer_gemm_out_to_ct_f32_impl(
    const device ActT* y_act,
    const device float* bias,
    device float* y_ct,
    constant AudioInferGemmOutToCtParams& p,
    uint2 gid
) {
    const uint tr = gid.x;
    const uint oc = gid.y;
    if (tr >= p.t_count || oc >= p.c_out) {
        return;
    }
    float v = infer_act_to_f32(y_act[size_t(tr) * size_t(p.c_out) + size_t(oc)]);
    if (p.has_bias != 0u) {
        v += bias[oc];
    }
    y_ct[size_t(oc) * size_t(p.seq_len) + size_t(p.t_start + tr)] = v;
}

template <typename ActT>
inline void audio_infer_dit_qkv_rope_act_to_cache_impl(
    const device ActT* qkv,
    device ActT* q_out,
    device ActT* k_cache,
    device ActT* v_cache,
    constant AudioInferDitQkvCacheParams& p,
    uint3 gid
) {
    const uint half_d = p.head_dim >> 1;
    const uint i = gid.x;
    const uint t = gid.y;
    const uint bh = gid.z;
    if (i >= half_d || t >= p.q_len || bh >= p.batch * p.n_heads) {
        return;
    }
    const uint b = bh / p.n_heads;
    const uint h = bh - b * p.n_heads;
    const uint inner = p.n_heads * p.head_dim;
    const size_t row = size_t(b) * size_t(p.q_len) + size_t(t);
    const size_t src_base = row * size_t(3u * inner) + size_t(h) * size_t(p.head_dim);
    const size_t d0 = size_t(2u * i);
    const size_t d1 = d0 + 1u;

    const float exponent = float(2u * i) / float(p.head_dim);
    const float angle = float(p.q_offset + t) * pow(p.rope_theta, -exponent);
    const float c = cos(angle);
    const float s = sin(angle);

    const float q0 = infer_act_to_f32(qkv[src_base + d0]);
    const float q1 = infer_act_to_f32(qkv[src_base + d1]);
    const float k0 = infer_act_to_f32(qkv[src_base + size_t(inner) + d0]);
    const float k1 = infer_act_to_f32(qkv[src_base + size_t(inner) + d1]);

    const size_t q_dst = (size_t(bh) * size_t(p.q_len) + size_t(t)) * size_t(p.head_dim);
    const size_t kv_dst =
        (size_t(bh) * size_t(p.kv_stride) + size_t(p.q_offset + t)) * size_t(p.head_dim);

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
        k_cache[kv_dst + d0] = qkv[src_base + size_t(inner) + d0];
        k_cache[kv_dst + d1] = qkv[src_base + size_t(inner) + d1];
    }
    v_cache[kv_dst + d0] = qkv[src_base + size_t(2u * inner) + d0];
    v_cache[kv_dst + d1] = qkv[src_base + size_t(2u * inner) + d1];
}

inline void audio_infer_compute_chunk_bounds(
    constant AudioInferFlashChunkSdpaParams& p,
    uint q_pos,
    thread uint& lo,
    thread uint& hi
) {
    lo = 0u;
    hi = p.kv_len;
    if (p.chunk_size > 0u) {
        const uint chunk_id = q_pos / p.chunk_size;
        hi = min(p.kv_len, (chunk_id + 1u) * p.chunk_size);
        if (p.num_left_chunks >= 0) {
            const uint left = uint(p.num_left_chunks);
            const uint start_chunk = (chunk_id > left) ? (chunk_id - left) : 0u;
            lo = start_chunk * p.chunk_size;
        }
    }
}

template <typename ActT>
inline void audio_infer_chunk_causal_flash_sdpa_act_impl(
    const device ActT* q,
    const device ActT* k_cache,
    const device ActT* v_cache,
    device ActT* out_btd,
    constant AudioInferFlashChunkSdpaParams& p,
    uint3 tg_id,
    uint lane
) {
    const uint h = tg_id.x;
    const uint t_local = tg_id.y;
    const uint b = tg_id.z;
    if (b >= p.batch || h >= p.n_heads || t_local >= p.q_len) {
        return;
    }

    const uint hd = p.head_dim;
    const uint per_lane = (hd + 31u) / 32u;
    const size_t bh = size_t(b) * size_t(p.n_heads) + size_t(h);
    const size_t q_row = (bh * size_t(p.q_len) + size_t(t_local)) * size_t(hd);
    const size_t kv_head_base = bh * size_t(p.kv_stride) * size_t(hd);

    float q_reg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o_reg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint i = 0u; i < per_lane; ++i) {
        const uint d = lane + i * 32u;
        if (d < hd) {
            q_reg[i] = infer_act_to_f32(q[q_row + d]);
        }
    }

    uint min_k = 0u;
    uint max_k = 0u;
    audio_infer_compute_chunk_bounds(p, p.q_offset + t_local, min_k, max_k);

    float max_score = -INFINITY;
    float sum_exp = 0.0f;
    for (uint j = min_k; j < max_k; ++j) {
        const size_t kv_row = kv_head_base + size_t(j) * size_t(hd);
        float dot = 0.0f;
        for (uint i = 0u; i < per_lane; ++i) {
            const uint d = lane + i * 32u;
            if (d < hd) {
                dot = fma(q_reg[i], infer_act_to_f32(k_cache[kv_row + d]), dot);
            }
        }
        const float score = simd_sum(dot) * p.scale;
        const float new_max = max(max_score, score);
        const float alpha = (max_score == -INFINITY) ? 0.0f : exp(max_score - new_max);
        const float weight = exp(score - new_max);
        sum_exp = sum_exp * alpha + weight;
        for (uint i = 0u; i < per_lane; ++i) {
            const uint d = lane + i * 32u;
            if (d < hd) {
                o_reg[i] = fma(weight, infer_act_to_f32(v_cache[kv_row + d]), o_reg[i] * alpha);
            }
        }
        max_score = new_max;
    }

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    const size_t dst_base =
        ((size_t(b) * size_t(p.q_len) + size_t(t_local)) * size_t(p.n_heads) + size_t(h))
        * size_t(hd);
    for (uint i = 0u; i < per_lane; ++i) {
        const uint d = lane + i * 32u;
        if (d < hd) {
            out_btd[dst_base + d] = infer_f32_to_act<ActT>(o_reg[i] * inv_sum);
        }
    }
}

#define DEFINE_AUDIO_INFER_PERF_KERNELS(SUFFIX, ACT_T)                         \
    kernel void audio_infer_conv1d_im2col_f32_to_act_##SUFFIX(                 \
        const device float* x [[buffer(0)]],                                   \
        const device float* cache [[buffer(1)]],                               \
        device ACT_T* col_out [[buffer(2)]],                                   \
        constant AudioInferConv1dIm2ColParams& p [[buffer(3)]],                \
        uint2 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        audio_infer_conv1d_im2col_f32_to_act_impl<ACT_T>(x, cache, col_out, p, gid); \
    }                                                                          \
    kernel void audio_infer_gemm_out_to_ct_f32_##SUFFIX(                       \
        const device ACT_T* y_act [[buffer(0)]],                               \
        const device float* bias [[buffer(1)]],                                \
        device float* y_ct [[buffer(2)]],                                      \
        constant AudioInferGemmOutToCtParams& p [[buffer(3)]],                 \
        uint2 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        audio_infer_gemm_out_to_ct_f32_impl<ACT_T>(y_act, bias, y_ct, p, gid); \
    }                                                                          \
    kernel void audio_infer_dit_qkv_rope_act_to_cache_##SUFFIX(                \
        const device ACT_T* qkv [[buffer(0)]],                                 \
        device ACT_T* q_out [[buffer(1)]],                                     \
        device ACT_T* k_cache [[buffer(2)]],                                   \
        device ACT_T* v_cache [[buffer(3)]],                                   \
        constant AudioInferDitQkvCacheParams& p [[buffer(4)]],                 \
        uint3 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        audio_infer_dit_qkv_rope_act_to_cache_impl<ACT_T>(                     \
            qkv, q_out, k_cache, v_cache, p, gid);                             \
    }                                                                          \
    kernel void audio_infer_chunk_causal_flash_sdpa_act_##SUFFIX(              \
        const device ACT_T* q [[buffer(0)]],                                   \
        const device ACT_T* k_cache [[buffer(1)]],                             \
        const device ACT_T* v_cache [[buffer(2)]],                             \
        device ACT_T* out_btd [[buffer(3)]],                                   \
        constant AudioInferFlashChunkSdpaParams& p [[buffer(4)]],              \
        uint3 tg_id [[threadgroup_position_in_grid]],                          \
        uint lane [[thread_index_in_simdgroup]]                                \
    ) {                                                                        \
        audio_infer_chunk_causal_flash_sdpa_act_impl<ACT_T>(                   \
            q, k_cache, v_cache, out_btd, p, tg_id, lane);                     \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_AUDIO_INFER_PERF_KERNELS(f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_AUDIO_INFER_PERF_KERNELS(bf16, bf16_t)
#endif

// ============================================================================
// Code2Wav / Qwen3-TTS Streaming Vocoder Extensions (`clade:RFC-175`, `clade:DES-598`)
// ============================================================================

struct AudioInferSnakeBetaParams {
    uint channels;
    uint seq_len;
    uint log_scale; // 1: alpha/beta stored in log space (exp(alpha), exp(beta)); 0: linear
    uint pad0;
};

struct AudioInferCausalTransConv1dParams {
    uint c_in;
    uint c_out;
    uint t_in;
    uint kernel_size;
    uint stride;
    uint right_pad; // kernel_size - stride
    uint has_bias;
    uint pad0;
};

// Grid: (ceil(seq_len / 64), channels, 1), TG: (64, 1, 1)
kernel void audio_infer_snake_beta_f32(
    const device float* x [[buffer(0)]],
    const device float* alpha [[buffer(1)]],
    const device float* beta [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant AudioInferSnakeBetaParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint t = gid.x;
    uint c = gid.y;
    if (t >= p.seq_len || c >= p.channels) return;
    ulong idx = ulong(c) * p.seq_len + t;
    float xv = x[idx];
    float a = (p.log_scale != 0u) ? exp(alpha[c]) : alpha[c];
    float b = (p.log_scale != 0u) ? exp(beta[c]) : beta[c];
    float s = sin(xv * a);
    y[idx] = xv + (s * s) / (b + 1e-9f);
}

// Streaming causal transposed 1D conv with overlap-add state (`[C_in, T_in]` -> `[C_out, T_in * S]`).
// Weight layout: `[C_in, C_out, K]`. Output length `t_out = t_in * stride`, total raw length `t_out + right_pad`.
// Grid: (ceil((t_in * stride + right_pad) / 64), c_out, 1), TG: (64, 1, 1)
kernel void audio_infer_causal_transconv1d_step_f32(
    const device float* x [[buffer(0)]],          // [c_in, t_in]
    const device float* w [[buffer(1)]],          // [c_in, c_out, k]
    const device float* bias [[buffer(2)]],       // [c_out]
    const device float* overlap_in [[buffer(3)]], // [c_out, right_pad] (unused if right_pad == 0)
    device float* y [[buffer(4)]],                // [c_out, t_in * stride]
    device float* overlap_out [[buffer(5)]],      // [c_out, right_pad] (unused if right_pad == 0)
    constant AudioInferCausalTransConv1dParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint out_pos = gid.x;
    uint oc = gid.y;
    uint t_out = p.t_in * p.stride;
    uint raw_len = t_out + p.right_pad;
    if (out_pos >= raw_len || oc >= p.c_out) return;

    float acc = 0.0f;
    // out_pos = ti * stride + k  =>  ti = (out_pos - k) / stride, k in [0, K)
    uint k_end = min(p.kernel_size, out_pos + 1u);
    for (uint k = 0u; k < k_end; ++k) {
        uint diff = out_pos - k;
        uint ti = diff / p.stride;
        if (ti * p.stride == diff && ti < p.t_in) {
            for (uint ic = 0u; ic < p.c_in; ++ic) {
                float xv = x[ulong(ic) * p.t_in + ti];
                float wv = w[(ulong(ic) * p.c_out + oc) * p.kernel_size + k];
                acc = fma(xv, wv, acc);
            }
        }
    }

    if (out_pos < t_out) {
        if (p.has_bias != 0u) acc += bias[oc];
        if (out_pos < p.right_pad) {
            acc += overlap_in[ulong(oc) * p.right_pad + out_pos];
        }
        y[ulong(oc) * t_out + out_pos] = acc;
    } else if (p.right_pad > 0u) {
        // Overlap tail excludes bias (matches upstream `_streaming_causal_transconv`).
        overlap_out[ulong(oc) * p.right_pad + (out_pos - t_out)] = acc;
    }
}

// Overlap-add col2im scatter after GEMM `Z[t_in, k * c_out] = X[t_in, c_in] @ W[k * c_out, c_in]^T`.
// Grid: (ceil((t_in * stride + right_pad) / 64), c_out, 1), TG: (64, 1, 1)
template <typename ActT>
inline void audio_infer_transconv1d_col2im_impl(
    const device ActT* z_act,
    const device float* bias,
    const device float* overlap_in,
    device float* y,
    device float* overlap_out,
    constant AudioInferCausalTransConv1dParams& p,
    uint2 gid
) {
    uint out_pos = gid.x;
    uint oc = gid.y;
    uint t_out = p.t_in * p.stride;
    uint raw_len = t_out + p.right_pad;
    if (out_pos >= raw_len || oc >= p.c_out) return;

    float acc = 0.0f;
    uint k_end = min(p.kernel_size, out_pos + 1u);
    for (uint k = 0u; k < k_end; ++k) {
        uint diff = out_pos - k;
        uint ti = diff / p.stride;
        if (ti * p.stride == diff && ti < p.t_in) {
            ulong idx = (ulong(ti) * p.kernel_size + k) * p.c_out + oc;
            acc += infer_act_to_f32(z_act[idx]);
        }
    }

    if (out_pos < t_out) {
        if (p.has_bias != 0u) acc += bias[oc];
        if (out_pos < p.right_pad) {
            acc += overlap_in[ulong(oc) * p.right_pad + out_pos];
        }
        y[ulong(oc) * t_out + out_pos] = acc;
    } else if (p.right_pad > 0u) {
        overlap_out[ulong(oc) * p.right_pad + (out_pos - t_out)] = acc;
    }
}

#define DEFINE_AUDIO_INFER_TRANSCONV_COL2IM(SUFFIX, ACT_T)                     \
    kernel void audio_infer_transconv1d_col2im_##SUFFIX(                       \
        const device ACT_T* z_act [[buffer(0)]],                               \
        const device float* bias [[buffer(1)]],                                \
        const device float* overlap_in [[buffer(2)]],                          \
        device float* y [[buffer(3)]],                                         \
        device float* overlap_out [[buffer(4)]],                               \
        constant AudioInferCausalTransConv1dParams& p [[buffer(5)]],           \
        uint2 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        audio_infer_transconv1d_col2im_impl<ACT_T>(                            \
            z_act, bias, overlap_in, y, overlap_out, p, gid                    \
        );                                                                     \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_AUDIO_INFER_TRANSCONV_COL2IM(f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_AUDIO_INFER_TRANSCONV_COL2IM(bf16, bf16_t)
#endif
