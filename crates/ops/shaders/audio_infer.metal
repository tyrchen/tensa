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
