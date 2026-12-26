// Generic MLX-affine quantized inference kernels (Q3/Q4/Q6/Q8, FP16 & BF16 activations, FP32 acc)
// for `tensa-ops` (`clade:DES-509`).
//
// Compiles cleanly on Metal 2.4, Metal 3.1, Metal 4.0, and iOS Metal 3.1.

#include "infer_act_compat.h"

struct InferEmbedParams {
    uint M;
    uint hidden;
    uint G;
    uint vocab_size;
};

struct InferQuantParams {
    uint M;
    uint N;
    uint K;
    uint G;
    uint add_residual;
};

// ---------------------------------------------------------------------------
// Exact MLX-affine dequantization for 8 consecutive weights at 8-aligned k_idx
// ---------------------------------------------------------------------------

template <int BITS>
inline void infer_load_8_weights(
    const device uchar* row_bytes,
    uint k_idx,
    thread float (&w)[8]
);

template <>
inline void infer_load_8_weights<8>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    const device uchar4* p = reinterpret_cast<const device uchar4*>(row_bytes + k_idx);
    uchar4 a = p[0];
    uchar4 b = p[1];
    w[0] = float(a.x); w[1] = float(a.y); w[2] = float(a.z); w[3] = float(a.w);
    w[4] = float(b.x); w[5] = float(b.y); w[6] = float(b.z); w[7] = float(b.w);
}

template <>
inline void infer_load_8_weights<4>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    uint packed = *reinterpret_cast<const device uint*>(row_bytes + (k_idx >> 1));
    w[0] = float((packed      ) & 0xFu);
    w[1] = float((packed >>  4) & 0xFu);
    w[2] = float((packed >>  8) & 0xFu);
    w[3] = float((packed >> 12) & 0xFu);
    w[4] = float((packed >> 16) & 0xFu);
    w[5] = float((packed >> 20) & 0xFu);
    w[6] = float((packed >> 24) & 0xFu);
    w[7] = float((packed >> 28) & 0xFu);
}

template <>
inline void infer_load_8_weights<3>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    size_t off = (size_t(k_idx) * 3u) >> 3;
    uint pk = uint(row_bytes[off])
            | (uint(row_bytes[off + 1u]) << 8)
            | (uint(row_bytes[off + 2u]) << 16);
    w[0] = float((pk      ) & 0x7u);
    w[1] = float((pk >>  3) & 0x7u);
    w[2] = float((pk >>  6) & 0x7u);
    w[3] = float((pk >>  9) & 0x7u);
    w[4] = float((pk >> 12) & 0x7u);
    w[5] = float((pk >> 15) & 0x7u);
    w[6] = float((pk >> 18) & 0x7u);
    w[7] = float((pk >> 21) & 0x7u);
}

template <>
inline void infer_load_8_weights<6>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    size_t off = (size_t(k_idx) * 6u) >> 3;
    uint pk0 = uint(row_bytes[off])
             | (uint(row_bytes[off + 1u]) << 8)
             | (uint(row_bytes[off + 2u]) << 16);
    uint pk1 = uint(row_bytes[off + 3u])
             | (uint(row_bytes[off + 4u]) << 8)
             | (uint(row_bytes[off + 5u]) << 16);
    w[0] = float((pk0      ) & 0x3Fu);
    w[1] = float((pk0 >>  6) & 0x3Fu);
    w[2] = float((pk0 >> 12) & 0x3Fu);
    w[3] = float((pk0 >> 18) & 0x3Fu);
    w[4] = float((pk1      ) & 0x3Fu);
    w[5] = float((pk1 >>  6) & 0x3Fu);
    w[6] = float((pk1 >> 12) & 0x3Fu);
    w[7] = float((pk1 >> 18) & 0x3Fu);
}

// ---------------------------------------------------------------------------
// 1. Group-quantized embedding lookup (Q4 / Q6 / Q8 -> FP16 / BF16 [M, hidden])
// ---------------------------------------------------------------------------

template <typename ActT, int BITS>
inline void infer_embed_lookup_impl(
    const device uint* token_ids,
    const device uchar* w_q,
    const device ActT* scales,
    const device ActT* biases,
    device ActT* out,
    constant InferEmbedParams& p,
    uint2 gid
) {
    uint d = gid.x;
    uint m = gid.y;
    if (d >= p.hidden || m >= p.M) {
        return;
    }
    uint tok = min(token_ids[m], p.vocab_size - 1u);
    uint n_groups = p.hidden / p.G;
    uint g = d / p.G;
    float q;
    if (BITS == 4) {
        size_t row_bytes = size_t(p.hidden >> 1);
        uchar packed = w_q[size_t(tok) * row_bytes + (d >> 1)];
        q = float((packed >> ((d & 1u) * 4u)) & 0xFu);
    } else if (BITS == 6) {
        size_t row_bytes = (size_t(p.hidden) * 6u) >> 3;
        uint bit_off = d * 6u;
        size_t byte_off = size_t(tok) * row_bytes + (bit_off >> 3);
        uint bit_in_byte = bit_off & 7u;
        uint hi = (bit_in_byte > 2u) ? uint(w_q[byte_off + 1u]) : 0u;
        uint word = uint(w_q[byte_off]) | (hi << 8);
        q = float((word >> bit_in_byte) & 0x3Fu);
    } else {
        q = float(w_q[size_t(tok) * size_t(p.hidden) + d]);
    }
    float sc = infer_act_to_f32(scales[size_t(tok) * size_t(n_groups) + g]);
    float bi = infer_act_to_f32(biases[size_t(tok) * size_t(n_groups) + g]);
    out[size_t(m) * size_t(p.hidden) + d] = infer_f32_to_act<ActT>(fma(q, sc, bi));
}

#define DEFINE_INFER_EMBED(BITS, SUFFIX, ACT_T)                                \
    kernel void infer_embed_lookup_q##BITS##_##SUFFIX(                         \
        const device uint* token_ids [[buffer(0)]],                            \
        const device uchar* w_q [[buffer(1)]],                                 \
        const device ACT_T* scales [[buffer(2)]],                              \
        const device ACT_T* biases [[buffer(3)]],                              \
        device ACT_T* out [[buffer(4)]],                                       \
        constant InferEmbedParams& p [[buffer(5)]],                            \
        uint2 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        infer_embed_lookup_impl<ACT_T, BITS>(token_ids, w_q, scales, biases, out, p, gid); \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_INFER_EMBED(4, f16, half)
DEFINE_INFER_EMBED(6, f16, half)
DEFINE_INFER_EMBED(8, f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_INFER_EMBED(4, bf16, bf16_t)
DEFINE_INFER_EMBED(6, bf16, bf16_t)
DEFINE_INFER_EMBED(8, bf16, bf16_t)
#endif

// ---------------------------------------------------------------------------
// 2. M == 1 High-Bandwidth Affine QMV (NR = 4 or 2 rows/simdgroup)
// ---------------------------------------------------------------------------

template <typename ActT, int BITS, uint NR, bool FUSED_GATE_UP>
inline void infer_qmv_affine_impl(
    const device ActT* x,
    const device uchar* w_q,
    const device ActT* scales,
    const device ActT* biases,
    device ActT* y,
    constant InferQuantParams& p,
    uint lane,
    uint sg_global
) {
    uint row0 = sg_global * NR;
    if (row0 >= p.N) {
        return;
    }

    uint K = p.K;
    uint G = p.G;
    uint n_groups = K / G;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;

    float acc[NR];
    const device uchar* w_rows[NR];
    const device ActT* s_rows[NR];
    const device ActT* b_rows[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        acc[r] = 0.0f;
        uint row = min(row0 + r, p.N - 1u);
        w_rows[r] = w_q + size_t(row) * row_stride_bytes;
        s_rows[r] = scales + size_t(row) * size_t(n_groups);
        b_rows[r] = biases + size_t(row) * size_t(n_groups);
    }

    for (uint k_base = 0; k_base < K; k_base += 512u) {
        uint k_idx = k_base + lane * 16u;
        if (k_idx + 15u < K) {
            float4 f0 = infer_actx4_to_f32x4(x + k_idx);
            float4 f1 = infer_actx4_to_f32x4(x + k_idx + 4u);
            float4 f2 = infer_actx4_to_f32x4(x + k_idx + 8u);
            float4 f3 = infer_actx4_to_f32x4(x + k_idx + 12u);
            float x_sum = ((f0.x + f0.y) + (f0.z + f0.w)) + ((f1.x + f1.y) + (f1.z + f1.w))
                        + ((f2.x + f2.y) + (f2.z + f2.w)) + ((f3.x + f3.y) + (f3.z + f3.w));
            uint g_idx = k_idx / G;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                float w0[8];
                float w1[8];
                infer_load_8_weights<BITS>(w_rows[r], k_idx, w0);
                infer_load_8_weights<BITS>(w_rows[r], k_idx + 8u, w1);
                float dot0 = fma(w0[0], f0.x,
                             fma(w0[1], f0.y,
                             fma(w0[2], f0.z,
                             fma(w0[3], f0.w,
                             fma(w0[4], f1.x,
                             fma(w0[5], f1.y,
                             fma(w0[6], f1.z, w0[7] * f1.w)))))));
                float dot1 = fma(w1[0], f2.x,
                             fma(w1[1], f2.y,
                             fma(w1[2], f2.z,
                             fma(w1[3], f2.w,
                             fma(w1[4], f3.x,
                             fma(w1[5], f3.y,
                             fma(w1[6], f3.z, w1[7] * f3.w)))))));
                float sc = infer_act_to_f32(s_rows[r][g_idx]);
                float bi = infer_act_to_f32(b_rows[r][g_idx]);
                acc[r] = fma(dot0 + dot1, sc, fma(x_sum, bi, acc[r]));
            }
        } else if (k_idx + 7u < K) {
            float4 f0 = infer_actx4_to_f32x4(x + k_idx);
            float4 f1 = infer_actx4_to_f32x4(x + k_idx + 4u);
            float x_sum = (f0.x + f0.y) + (f0.z + f0.w) + (f1.x + f1.y) + (f1.z + f1.w);
            uint g_idx = k_idx / G;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                float wv[8];
                infer_load_8_weights<BITS>(w_rows[r], k_idx, wv);
                float dot = fma(wv[0], f0.x,
                            fma(wv[1], f0.y,
                            fma(wv[2], f0.z,
                            fma(wv[3], f0.w,
                            fma(wv[4], f1.x,
                            fma(wv[5], f1.y,
                            fma(wv[6], f1.z, wv[7] * f1.w)))))));
                float sc = infer_act_to_f32(s_rows[r][g_idx]);
                float bi = infer_act_to_f32(b_rows[r][g_idx]);
                acc[r] = fma(dot, sc, fma(x_sum, bi, acc[r]));
            }
        }
    }

    if (FUSED_GATE_UP) {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; r += 2) {
            float g = simd_sum(acc[r]);
            float u = simd_sum(acc[r + 1u]);
            if (lane == 0u && (row0 + r + 1u) < p.N) {
                y[(row0 + r) >> 1] = infer_f32_to_act<ActT>(infer_silu_f32(g) * u);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            float total = simd_sum(acc[r]);
            if (lane == 0u && (row0 + r) < p.N) {
                if (p.add_residual != 0u) {
                    y[row0 + r] = infer_f32_to_act<ActT>(infer_act_to_f32(y[row0 + r]) + total);
                } else {
                    y[row0 + r] = infer_f32_to_act<ActT>(total);
                }
            }
        }
    }
}

#define DEFINE_INFER_QMV(NAME, BITS, NR, FUSED, SUFFIX, ACT_T)                 \
    kernel void NAME##_##SUFFIX(                                               \
        const device ACT_T* x [[buffer(0)]],                                   \
        const device uchar* w_q [[buffer(1)]],                                 \
        const device ACT_T* scales [[buffer(2)]],                              \
        const device ACT_T* biases [[buffer(3)]],                              \
        device ACT_T* y [[buffer(4)]],                                         \
        constant InferQuantParams& p [[buffer(5)]],                            \
        uint lane [[thread_index_in_simdgroup]],                               \
        uint2 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        infer_qmv_affine_impl<ACT_T, BITS, NR, FUSED>(x, w_q, scales, biases, y, p, lane, gid.y); \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_INFER_QMV(infer_qmv_affine_3b, 3, 4, false, f16, half)
DEFINE_INFER_QMV(infer_qmv_affine_4b, 4, 4, false, f16, half)
DEFINE_INFER_QMV(infer_qmv_affine_6b, 6, 4, false, f16, half)
DEFINE_INFER_QMV(infer_qmv_affine_8b, 8, 4, false, f16, half)
DEFINE_INFER_QMV(infer_qmv_narrow_4b, 4, 2, false, f16, half)
DEFINE_INFER_QMV(infer_qmv_gate_up_swiglu_3b, 3, 4, true, f16, half)
DEFINE_INFER_QMV(infer_qmv_gate_up_swiglu_4b, 4, 4, true, f16, half)
#endif

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_INFER_QMV(infer_qmv_affine_3b, 3, 4, false, bf16, bf16_t)
DEFINE_INFER_QMV(infer_qmv_affine_4b, 4, 4, false, bf16, bf16_t)
DEFINE_INFER_QMV(infer_qmv_affine_6b, 6, 4, false, bf16, bf16_t)
DEFINE_INFER_QMV(infer_qmv_affine_8b, 8, 4, false, bf16, bf16_t)
DEFINE_INFER_QMV(infer_qmv_narrow_4b, 4, 2, false, bf16, bf16_t)
DEFINE_INFER_QMV(infer_qmv_gate_up_swiglu_3b, 3, 4, true, bf16, bf16_t)
DEFINE_INFER_QMV(infer_qmv_gate_up_swiglu_4b, 4, 4, true, bf16, bf16_t)
#endif

// ---------------------------------------------------------------------------
// 3. Zero-Spill Multi-Row Affine QMM (`M_FIXED in 2..=8`)
// ---------------------------------------------------------------------------

template <typename ActT, int BITS, uint M_FIXED, uint NR, bool FUSED_GATE_UP>
inline void infer_qmm_fixed_impl(
    const device ActT* x,
    const device uchar* w_q,
    const device ActT* scales,
    const device ActT* biases,
    device ActT* y,
    constant InferQuantParams& p,
    uint lane,
    uint sg_row_id,
    uint m_tile
) {
    uint row0 = sg_row_id * NR;
    uint m0 = m_tile * M_FIXED;
    if (row0 >= p.N || m0 >= p.M) {
        return;
    }
    uint K = p.K;
    uint G = p.G;
    uint n_groups = K / G;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;

    const device uchar* w_rows[NR];
    const device ActT* s_rows[NR];
    const device ActT* b_rows[NR];
    float acc[NR][M_FIXED];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        uint row = min(row0 + r, p.N - 1u);
        w_rows[r] = w_q + size_t(row) * row_stride_bytes;
        s_rows[r] = scales + size_t(row) * size_t(n_groups);
        b_rows[r] = biases + size_t(row) * size_t(n_groups);
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M_FIXED; ++m) {
            acc[r][m] = 0.0f;
        }
    }

    for (uint k_base = 0; k_base < K; k_base += 256u) {
        uint k_idx = k_base + lane * 8u;
        if (k_idx + 7u < K) {
            uint g_idx = k_idx / G;
            float wv[NR][8];
            float sc[NR];
            float bi[NR];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                infer_load_8_weights<BITS>(w_rows[r], k_idx, wv[r]);
                sc[r] = infer_act_to_f32(s_rows[r][g_idx]);
                bi[r] = infer_act_to_f32(b_rows[r][g_idx]);
            }

            #pragma clang loop unroll(full)
            for (uint m = 0; m < M_FIXED; ++m) {
                uint m_abs = min(m0 + m, p.M - 1u);
                const device ActT* xp = x + size_t(m_abs) * size_t(K) + k_idx;
                float4 f0 = infer_actx4_to_f32x4(xp);
                float4 f1 = infer_actx4_to_f32x4(xp + 4u);
                float x_sum = (f0.x + f0.y) + (f0.z + f0.w) + (f1.x + f1.y) + (f1.z + f1.w);

                #pragma clang loop unroll(full)
                for (uint r = 0; r < NR; ++r) {
                    float dot = fma(wv[r][0], f0.x,
                                fma(wv[r][1], f0.y,
                                fma(wv[r][2], f0.z,
                                fma(wv[r][3], f0.w,
                                fma(wv[r][4], f1.x,
                                fma(wv[r][5], f1.y,
                                fma(wv[r][6], f1.z, wv[r][7] * f1.w)))))));
                    acc[r][m] = fma(dot, sc[r], fma(x_sum, bi[r], acc[r][m]));
                }
            }
        }
    }

    if (FUSED_GATE_UP) {
        uint out_inter = p.N >> 1;
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; r += 2) {
            if ((row0 + r + 1u) < p.N) {
                uint col = (row0 + r) >> 1;
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M_FIXED; ++m) {
                    float g = simd_sum(acc[r][m]);
                    float u = simd_sum(acc[r + 1u][m]);
                    if (lane == 0u && (m0 + m) < p.M) {
                        y[size_t(m0 + m) * size_t(out_inter) + col] =
                            infer_f32_to_act<ActT>(infer_silu_f32(g) * u);
                    }
                }
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            if ((row0 + r) < p.N) {
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M_FIXED; ++m) {
                    float total = simd_sum(acc[r][m]);
                    if (lane == 0u && (m0 + m) < p.M) {
                        size_t dst = size_t(m0 + m) * size_t(p.N) + (row0 + r);
                        if (p.add_residual != 0u) {
                            y[dst] = infer_f32_to_act<ActT>(infer_act_to_f32(y[dst]) + total);
                        } else {
                            y[dst] = infer_f32_to_act<ActT>(total);
                        }
                    }
                }
            }
        }
    }
}

#define DEFINE_INFER_QMM_FIXED(M_VAL, BITS, SUFFIX, ACT_T)                     \
    kernel void infer_qmm_m##M_VAL##_##BITS##b_##SUFFIX(                       \
        const device ACT_T* x [[buffer(0)]],                                   \
        const device uchar* w_q [[buffer(1)]],                                 \
        const device ACT_T* scales [[buffer(2)]],                              \
        const device ACT_T* biases [[buffer(3)]],                              \
        device ACT_T* y [[buffer(4)]],                                         \
        constant InferQuantParams& p [[buffer(5)]],                            \
        uint lane [[thread_index_in_simdgroup]],                               \
        uint3 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        infer_qmm_fixed_impl<ACT_T, BITS, M_VAL, 2, false>(                    \
            x, w_q, scales, biases, y, p, lane, gid.y, gid.z                   \
        );                                                                     \
    }

#define DEFINE_INFER_QMM_GATE_UP(M_VAL, BITS, SUFFIX, ACT_T)                   \
    kernel void infer_qmm_gate_up_m##M_VAL##_##BITS##b_##SUFFIX(               \
        const device ACT_T* x [[buffer(0)]],                                   \
        const device uchar* w_q [[buffer(1)]],                                 \
        const device ACT_T* scales [[buffer(2)]],                              \
        const device ACT_T* biases [[buffer(3)]],                              \
        device ACT_T* y [[buffer(4)]],                                         \
        constant InferQuantParams& p [[buffer(5)]],                            \
        uint lane [[thread_index_in_simdgroup]],                               \
        uint3 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        infer_qmm_fixed_impl<ACT_T, BITS, M_VAL, 2, true>(                     \
            x, w_q, scales, biases, y, p, lane, gid.y, gid.z                   \
        );                                                                     \
    }

#define DEFINE_INFER_QMM_M_FAMILY(BITS, SUFFIX, ACT_T)                         \
    DEFINE_INFER_QMM_FIXED(2, BITS, SUFFIX, ACT_T)                             \
    DEFINE_INFER_QMM_FIXED(3, BITS, SUFFIX, ACT_T)                             \
    DEFINE_INFER_QMM_FIXED(4, BITS, SUFFIX, ACT_T)                             \
    DEFINE_INFER_QMM_FIXED(5, BITS, SUFFIX, ACT_T)                             \
    DEFINE_INFER_QMM_FIXED(6, BITS, SUFFIX, ACT_T)                             \
    DEFINE_INFER_QMM_FIXED(7, BITS, SUFFIX, ACT_T)                             \
    DEFINE_INFER_QMM_FIXED(8, BITS, SUFFIX, ACT_T)

#define DEFINE_INFER_QMM_GATE_UP_FAMILY(BITS, SUFFIX, ACT_T)                   \
    DEFINE_INFER_QMM_GATE_UP(2, BITS, SUFFIX, ACT_T)                           \
    DEFINE_INFER_QMM_GATE_UP(3, BITS, SUFFIX, ACT_T)                           \
    DEFINE_INFER_QMM_GATE_UP(4, BITS, SUFFIX, ACT_T)                           \
    DEFINE_INFER_QMM_GATE_UP(5, BITS, SUFFIX, ACT_T)                           \
    DEFINE_INFER_QMM_GATE_UP(6, BITS, SUFFIX, ACT_T)                           \
    DEFINE_INFER_QMM_GATE_UP(7, BITS, SUFFIX, ACT_T)                           \
    DEFINE_INFER_QMM_GATE_UP(8, BITS, SUFFIX, ACT_T)

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_INFER_QMM_M_FAMILY(3, f16, half)
DEFINE_INFER_QMM_M_FAMILY(4, f16, half)
DEFINE_INFER_QMM_M_FAMILY(6, f16, half)
DEFINE_INFER_QMM_M_FAMILY(8, f16, half)
DEFINE_INFER_QMM_GATE_UP_FAMILY(3, f16, half)
DEFINE_INFER_QMM_GATE_UP_FAMILY(4, f16, half)
#endif

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_INFER_QMM_M_FAMILY(3, bf16, bf16_t)
DEFINE_INFER_QMM_M_FAMILY(4, bf16, bf16_t)
DEFINE_INFER_QMM_M_FAMILY(6, bf16, bf16_t)
DEFINE_INFER_QMM_M_FAMILY(8, bf16, bf16_t)
DEFINE_INFER_QMM_GATE_UP_FAMILY(3, bf16, bf16_t)
DEFINE_INFER_QMM_GATE_UP_FAMILY(4, bf16, bf16_t)
#endif

// ---------------------------------------------------------------------------
// 4. Hardware `simdgroup_matrix` Tiled QMM (`BM=32, BN=32`)
//    - FP16: `BK=64` with `simdgroup_half8x8` -> `simdgroup_float8x8`
//    - BF16: `BK=32` with `simdgroup_float8x8` (preserves full BF16 exponent range & Metal 2.4+)
// ---------------------------------------------------------------------------

template <int BITS>
inline void infer_qmm_tiled_f16_impl(
    const device half* x,
    const device uchar* w_q,
    const device half* scales,
    const device half* biases,
    device half* y,
    constant InferQuantParams& p,
    uint2 tg_id,
    uint tid,
    uint lane,
    uint sg,
    threadgroup half (&A_tile)[32][72],
    threadgroup half (&B_tile)[64][40],
    threadgroup float (&C_stage)[4][64]
) {
    uint n0 = tg_id.x * 32u;
    uint m0 = tg_id.y * 32u;
    if (n0 >= p.N || m0 >= p.M) {
        return;
    }

    uint K = p.K;
    uint G = p.G;
    uint n_groups = K / G;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_local = tid >> 2;
    uint k_chunk = (tid & 3u) << 4;
    uint m_abs_load = m0 + row_local;
    uint n_abs_load = n0 + row_local;

    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 16u;

    for (uint k_base = 0; k_base < K; k_base += 64u) {
        uint k_abs = k_base + k_chunk;

        if (m_abs_load < p.M && (k_abs + 15u) < K) {
            const device half4* xp = reinterpret_cast<const device half4*>(
                x + size_t(m_abs_load) * size_t(K) + k_abs
            );
            threadgroup half4* ap = reinterpret_cast<threadgroup half4*>(
                &A_tile[row_local][k_chunk]
            );
            ap[0] = xp[0];
            ap[1] = xp[1];
            ap[2] = xp[2];
            ap[3] = xp[3];
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 16u; ++j) {
                A_tile[row_local][k_chunk + j] = (m_abs_load < p.M && (k_abs + j) < K)
                    ? x[size_t(m_abs_load) * size_t(K) + k_abs + j]
                    : 0.0h;
            }
        }

        if (n_abs_load < p.N && (k_abs + 15u) < K) {
            uint g_idx = k_abs / G;
            float sc = float(scales[size_t(n_abs_load) * size_t(n_groups) + g_idx]);
            float bi = float(biases[size_t(n_abs_load) * size_t(n_groups) + g_idx]);
            const device uchar* w_row = w_q + size_t(n_abs_load) * row_stride_bytes;
            float w0[8];
            float w1[8];
            infer_load_8_weights<BITS>(w_row, k_abs, w0);
            infer_load_8_weights<BITS>(w_row, k_abs + 8u, w1);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) {
                B_tile[k_chunk + j][row_local] = half(fma(w0[j], sc, bi));
                B_tile[k_chunk + 8u + j][row_local] = half(fma(w1[j], sc, bi));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 16u; ++j) {
                B_tile[k_chunk + j][row_local] = 0.0h;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ks = 0; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &A_tile[sg_m + 0u][ks], 72);
            simdgroup_load(a1, &A_tile[sg_m + 8u][ks], 72);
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
            uint dm = idx >> 3;
            uint dn = idx & 7u;
            uint gm = m0 + tile_m[t] + dm;
            uint gn = n0 + tile_n[t] + dn;
            if (gm < p.M && gn < p.N) {
                size_t dst = size_t(gm) * size_t(p.N) + size_t(gn);
                float val = C_stage[sg][idx];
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

template <int BITS>
inline void infer_qmm_tiled_bf16_impl(
    const device bf16_t* x,
    const device uchar* w_q,
    const device bf16_t* scales,
    const device bf16_t* biases,
    device bf16_t* y,
    constant InferQuantParams& p,
    uint2 tg_id,
    uint tid,
    uint lane,
    uint sg,
    threadgroup float (&A_tile)[32][36],
    threadgroup float (&B_tile)[32][36],
    threadgroup float (&C_stage)[4][64]
) {
    uint n0 = tg_id.x * 32u;
    uint m0 = tg_id.y * 32u;
    if (n0 >= p.N || m0 >= p.M) {
        return;
    }

    uint K = p.K;
    uint G = p.G;
    uint n_groups = K / G;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint row_local = tid >> 2;
    uint k_chunk = (tid & 3u) << 3;
    uint m_abs_load = m0 + row_local;
    uint n_abs_load = n0 + row_local;

    uint sg_m = (sg >> 1) * 16u;
    uint sg_n = (sg & 1u) * 16u;

    for (uint k_base = 0; k_base < K; k_base += 32u) {
        uint k_abs = k_base + k_chunk;

        if (m_abs_load < p.M && (k_abs + 7u) < K) {
            const device bf16_t* xp = x + size_t(m_abs_load) * size_t(K) + k_abs;
            float4 f0 = bf16x4_to_f32x4(xp);
            float4 f1 = bf16x4_to_f32x4(xp + 4u);
            A_tile[row_local][k_chunk + 0u] = f0.x;
            A_tile[row_local][k_chunk + 1u] = f0.y;
            A_tile[row_local][k_chunk + 2u] = f0.z;
            A_tile[row_local][k_chunk + 3u] = f0.w;
            A_tile[row_local][k_chunk + 4u] = f1.x;
            A_tile[row_local][k_chunk + 5u] = f1.y;
            A_tile[row_local][k_chunk + 6u] = f1.z;
            A_tile[row_local][k_chunk + 7u] = f1.w;
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) {
                A_tile[row_local][k_chunk + j] = (m_abs_load < p.M && (k_abs + j) < K)
                    ? bf16_to_f32(x[size_t(m_abs_load) * size_t(K) + k_abs + j])
                    : 0.0f;
            }
        }

        if (n_abs_load < p.N && (k_abs + 7u) < K) {
            uint g_idx = k_abs / G;
            float sc = bf16_to_f32(scales[size_t(n_abs_load) * size_t(n_groups) + g_idx]);
            float bi = bf16_to_f32(biases[size_t(n_abs_load) * size_t(n_groups) + g_idx]);
            const device uchar* w_row = w_q + size_t(n_abs_load) * row_stride_bytes;
            float w0[8];
            infer_load_8_weights<BITS>(w_row, k_abs, w0);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) {
                B_tile[k_chunk + j][row_local] = fma(w0[j], sc, bi);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) {
                B_tile[k_chunk + j][row_local] = 0.0f;
            }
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
            uint dm = idx >> 3;
            uint dn = idx & 7u;
            uint gm = m0 + tile_m[t] + dm;
            uint gn = n0 + tile_n[t] + dn;
            if (gm < p.M && gn < p.N) {
                size_t dst = size_t(gm) * size_t(p.N) + size_t(gn);
                float val = C_stage[sg][idx];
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

#define DEFINE_INFER_QMM_TILED_F16(BITS)                                       \
    kernel void infer_qmm_tiled_##BITS##b_f16(                                 \
        const device half* x [[buffer(0)]],                                    \
        const device uchar* w_q [[buffer(1)]],                                 \
        const device half* scales [[buffer(2)]],                               \
        const device half* biases [[buffer(3)]],                               \
        device half* y [[buffer(4)]],                                          \
        constant InferQuantParams& p [[buffer(5)]],                            \
        uint2 tg_id [[threadgroup_position_in_grid]],                          \
        uint tid [[thread_index_in_threadgroup]],                              \
        uint lane [[thread_index_in_simdgroup]],                               \
        uint sg [[simdgroup_index_in_threadgroup]]                             \
    ) {                                                                        \
        threadgroup half A_tile[32][72];                                       \
        threadgroup half B_tile[64][40];                                       \
        threadgroup float C_stage[4][64];                                      \
        infer_qmm_tiled_f16_impl<BITS>(                                        \
            x, w_q, scales, biases, y, p, tg_id, tid, lane, sg, A_tile, B_tile, C_stage \
        );                                                                     \
    }

#define DEFINE_INFER_QMM_TILED_BF16(BITS)                                      \
    kernel void infer_qmm_tiled_##BITS##b_bf16(                                \
        const device bf16_t* x [[buffer(0)]],                                  \
        const device uchar* w_q [[buffer(1)]],                                 \
        const device bf16_t* scales [[buffer(2)]],                             \
        const device bf16_t* biases [[buffer(3)]],                             \
        device bf16_t* y [[buffer(4)]],                                        \
        constant InferQuantParams& p [[buffer(5)]],                            \
        uint2 tg_id [[threadgroup_position_in_grid]],                          \
        uint tid [[thread_index_in_threadgroup]],                              \
        uint lane [[thread_index_in_simdgroup]],                               \
        uint sg [[simdgroup_index_in_threadgroup]]                             \
    ) {                                                                        \
        threadgroup float A_tile[32][36];                                      \
        threadgroup float B_tile[32][36];                                      \
        threadgroup float C_stage[4][64];                                      \
        infer_qmm_tiled_bf16_impl<BITS>(                                       \
            x, w_q, scales, biases, y, p, tg_id, tid, lane, sg, A_tile, B_tile, C_stage \
        );                                                                     \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_INFER_QMM_TILED_F16(3)
DEFINE_INFER_QMM_TILED_F16(4)
DEFINE_INFER_QMM_TILED_F16(6)
DEFINE_INFER_QMM_TILED_F16(8)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_INFER_QMM_TILED_BF16(3)
DEFINE_INFER_QMM_TILED_BF16(4)
DEFINE_INFER_QMM_TILED_BF16(6)
DEFINE_INFER_QMM_TILED_BF16(8)
#endif
