// Generic MLX-affine quantized inference CUDA kernels (Q3/Q4/Q6/Q8, FP16 & BF16 activations,
// FP32 accumulation) for `tensa-ops` (`clade:DES-509`).
//
// 1:1 ABI and mathematical parity with `crates/ops/shaders/infer_quant_common.metal`.

#include "common.cuh"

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

namespace tensa_infer_quant_detail {

template <int BITS>
static __device__ __forceinline__ void load_8_weights(
    const uchar* row_bytes,
    uint k_idx,
    float (&w)[8]
);

template <>
__device__ __forceinline__ void load_8_weights<8>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    const uchar* p = row_bytes + k_idx;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        w[i] = static_cast<float>(p[i]);
    }
}

template <>
__device__ __forceinline__ void load_8_weights<4>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    const uchar* p = row_bytes + (k_idx >> 1);
    uint packed = static_cast<uint>(p[0])
                | (static_cast<uint>(p[1]) << 8)
                | (static_cast<uint>(p[2]) << 16)
                | (static_cast<uint>(p[3]) << 24);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        w[i] = static_cast<float>((packed >> (i * 4)) & 0xFu);
    }
}

template <>
__device__ __forceinline__ void load_8_weights<3>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    ulong off = (static_cast<ulong>(k_idx) * 3ull) >> 3;
    uint pk = static_cast<uint>(row_bytes[off])
            | (static_cast<uint>(row_bytes[off + 1ull]) << 8)
            | (static_cast<uint>(row_bytes[off + 2ull]) << 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        w[i] = static_cast<float>((pk >> (i * 3)) & 0x7u);
    }
}

template <>
__device__ __forceinline__ void load_8_weights<6>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    ulong off = (static_cast<ulong>(k_idx) * 6ull) >> 3;
    uint pk0 = static_cast<uint>(row_bytes[off])
             | (static_cast<uint>(row_bytes[off + 1ull]) << 8)
             | (static_cast<uint>(row_bytes[off + 2ull]) << 16);
    uint pk1 = static_cast<uint>(row_bytes[off + 3ull])
             | (static_cast<uint>(row_bytes[off + 4ull]) << 8)
             | (static_cast<uint>(row_bytes[off + 5ull]) << 16);
    w[0] = static_cast<float>((pk0      ) & 0x3Fu);
    w[1] = static_cast<float>((pk0 >>  6) & 0x3Fu);
    w[2] = static_cast<float>((pk0 >> 12) & 0x3Fu);
    w[3] = static_cast<float>((pk0 >> 18) & 0x3Fu);
    w[4] = static_cast<float>((pk1      ) & 0x3Fu);
    w[5] = static_cast<float>((pk1 >>  6) & 0x3Fu);
    w[6] = static_cast<float>((pk1 >> 12) & 0x3Fu);
    w[7] = static_cast<float>((pk1 >> 18) & 0x3Fu);
}

template <typename ActT, int BITS>
static __device__ __forceinline__ void embed_lookup_impl(
    const uint* token_ids,
    const uchar* w_q,
    const ActT* scales,
    const ActT* biases,
    ActT* out,
    const InferEmbedParams p,
    const uint3 gid
) {
    uint d = gid.x;
    uint m = gid.y;
    if (d >= p.hidden || m >= p.M) return;
    uint tok = token_ids[m] < p.vocab_size ? token_ids[m] : (p.vocab_size - 1u);
    uint n_groups = p.hidden / p.G;
    uint g = d / p.G;
    float q;
    if (BITS == 4) {
        ulong row_bytes = static_cast<ulong>(p.hidden >> 1);
        uchar packed = w_q[static_cast<ulong>(tok) * row_bytes + (d >> 1)];
        q = static_cast<float>((packed >> ((d & 1u) * 4u)) & 0xFu);
    } else if (BITS == 6) {
        ulong row_bytes = (static_cast<ulong>(p.hidden) * 6ull) >> 3;
        uint bit_off = d * 6u;
        ulong byte_off = static_cast<ulong>(tok) * row_bytes + (bit_off >> 3);
        uint bit_in_byte = bit_off & 7u;
        uint hi = (bit_in_byte > 2u) ? static_cast<uint>(w_q[byte_off + 1ull]) : 0u;
        uint word = static_cast<uint>(w_q[byte_off]) | (hi << 8);
        q = static_cast<float>((word >> bit_in_byte) & 0x3Fu);
    } else {
        q = static_cast<float>(w_q[static_cast<ulong>(tok) * static_cast<ulong>(p.hidden) + d]);
    }
    float sc = static_cast<float>(scales[static_cast<ulong>(tok) * n_groups + g]);
    float bi = static_cast<float>(biases[static_cast<ulong>(tok) * n_groups + g]);
    out[static_cast<ulong>(m) * p.hidden + d] = ActT(fmaf(q, sc, bi));
}

template <typename ActT, int BITS, uint NR, bool FUSED_GATE_UP>
static __device__ __forceinline__ void qmv_affine_impl(
    const ActT* x,
    const uchar* w_q,
    const ActT* scales,
    const ActT* biases,
    ActT* y,
    const InferQuantParams p,
    uint lane,
    uint sg_global
) {
    uint row0 = sg_global * NR;
    if (row0 >= p.N) return;

    uint K = p.K;
    uint G = p.G;
    uint n_groups = K / G;
    ulong row_stride_bytes = (static_cast<ulong>(K) * static_cast<ulong>(BITS)) >> 3;

    float acc[NR];
    const uchar* w_rows[NR];
    const ActT* s_rows[NR];
    const ActT* b_rows[NR];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        acc[r] = 0.0f;
        uint row = (row0 + r) < p.N ? (row0 + r) : (p.N - 1u);
        w_rows[r] = w_q + static_cast<ulong>(row) * row_stride_bytes;
        s_rows[r] = scales + static_cast<ulong>(row) * n_groups;
        b_rows[r] = biases + static_cast<ulong>(row) * n_groups;
    }

    for (uint k_base = 0; k_base < K; k_base += 512u) {
        uint k_idx = k_base + lane * 16u;
        if (k_idx + 15u < K) {
            float xv[16];
            float x_sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                xv[j] = static_cast<float>(x[k_idx + j]);
                x_sum += xv[j];
            }
            uint g_idx = k_idx / G;
#pragma unroll
            for (uint r = 0; r < NR; ++r) {
                float w0[8], w1[8];
                load_8_weights<BITS>(w_rows[r], k_idx, w0);
                load_8_weights<BITS>(w_rows[r], k_idx + 8u, w1);
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot = fmaf(w0[j], xv[j], dot);
                    dot = fmaf(w1[j], xv[8 + j], dot);
                }
                float sc = static_cast<float>(s_rows[r][g_idx]);
                float bi = static_cast<float>(b_rows[r][g_idx]);
                acc[r] = fmaf(dot, sc, fmaf(x_sum, bi, acc[r]));
            }
        } else if (k_idx + 7u < K) {
            float xv[8];
            float x_sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                xv[j] = static_cast<float>(x[k_idx + j]);
                x_sum += xv[j];
            }
            uint g_idx = k_idx / G;
#pragma unroll
            for (uint r = 0; r < NR; ++r) {
                float w0[8];
                load_8_weights<BITS>(w_rows[r], k_idx, w0);
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot = fmaf(w0[j], xv[j], dot);
                }
                float sc = static_cast<float>(s_rows[r][g_idx]);
                float bi = static_cast<float>(b_rows[r][g_idx]);
                acc[r] = fmaf(dot, sc, fmaf(x_sum, bi, acc[r]));
            }
        }
    }

    if (FUSED_GATE_UP) {
#pragma unroll
        for (uint r = 0; r < NR; r += 2) {
            float g = simd_sum(acc[r]);
            float u = simd_sum(acc[r + 1u]);
            if (lane == 0u && (row0 + r + 1u) < p.N) {
                y[(row0 + r) >> 1] = ActT(tensa_silu_f32(g) * u);
            }
        }
    } else {
#pragma unroll
        for (uint r = 0; r < NR; ++r) {
            float total = simd_sum(acc[r]);
            if (lane == 0u && (row0 + r) < p.N) {
                if (p.add_residual != 0u) {
                    y[row0 + r] = ActT(static_cast<float>(y[row0 + r]) + total);
                } else {
                    y[row0 + r] = ActT(total);
                }
            }
        }
    }
}

template <typename ActT, int BITS, uint M_FIXED, uint NR, bool FUSED_GATE_UP>
static __device__ __forceinline__ void qmm_fixed_impl(
    const ActT* x,
    const uchar* w_q,
    const ActT* scales,
    const ActT* biases,
    ActT* y,
    const InferQuantParams p,
    uint lane,
    uint sg_row_id,
    uint m_tile
) {
    uint row0 = sg_row_id * NR;
    uint m0 = m_tile * M_FIXED;
    if (row0 >= p.N || m0 >= p.M) return;

    uint K = p.K;
    uint G = p.G;
    uint n_groups = K / G;
    ulong row_stride_bytes = (static_cast<ulong>(K) * static_cast<ulong>(BITS)) >> 3;

    const uchar* w_rows[NR];
    const ActT* s_rows[NR];
    const ActT* b_rows[NR];
    float acc[NR][M_FIXED];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        uint row = (row0 + r) < p.N ? (row0 + r) : (p.N - 1u);
        w_rows[r] = w_q + static_cast<ulong>(row) * row_stride_bytes;
        s_rows[r] = scales + static_cast<ulong>(row) * n_groups;
        b_rows[r] = biases + static_cast<ulong>(row) * n_groups;
#pragma unroll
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
#pragma unroll
            for (uint r = 0; r < NR; ++r) {
                load_8_weights<BITS>(w_rows[r], k_idx, wv[r]);
                sc[r] = static_cast<float>(s_rows[r][g_idx]);
                bi[r] = static_cast<float>(b_rows[r][g_idx]);
            }
#pragma unroll
            for (uint m = 0; m < M_FIXED; ++m) {
                uint m_abs = (m0 + m) < p.M ? (m0 + m) : (p.M - 1u);
                const ActT* xp = x + static_cast<ulong>(m_abs) * K + k_idx;
                float xv[8];
                float x_sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    xv[j] = static_cast<float>(xp[j]);
                    x_sum += xv[j];
                }
#pragma unroll
                for (uint r = 0; r < NR; ++r) {
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dot = fmaf(wv[r][j], xv[j], dot);
                    }
                    acc[r][m] = fmaf(dot, sc[r], fmaf(x_sum, bi[r], acc[r][m]));
                }
            }
        }
    }

    if (FUSED_GATE_UP) {
        uint out_inter = p.N >> 1;
#pragma unroll
        for (uint r = 0; r < NR; r += 2) {
            if ((row0 + r + 1u) < p.N) {
                uint col = (row0 + r) >> 1;
#pragma unroll
                for (uint m = 0; m < M_FIXED; ++m) {
                    float g = simd_sum(acc[r][m]);
                    float u = simd_sum(acc[r + 1u][m]);
                    if (lane == 0u && (m0 + m) < p.M) {
                        y[static_cast<ulong>(m0 + m) * out_inter + col] =
                            ActT(tensa_silu_f32(g) * u);
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (uint r = 0; r < NR; ++r) {
            if ((row0 + r) < p.N) {
#pragma unroll
                for (uint m = 0; m < M_FIXED; ++m) {
                    float total = simd_sum(acc[r][m]);
                    if (lane == 0u && (m0 + m) < p.M) {
                        ulong dst = static_cast<ulong>(m0 + m) * p.N + (row0 + r);
                        if (p.add_residual != 0u) {
                            y[dst] = ActT(static_cast<float>(y[dst]) + total);
                        } else {
                            y[dst] = ActT(total);
                        }
                    }
                }
            }
        }
    }
}

template <typename ActT, int BITS>
static __device__ __forceinline__ void qmm_tiled_impl(
    const ActT* x,
    const uchar* w_q,
    const ActT* scales,
    const ActT* biases,
    ActT* y,
    const InferQuantParams p,
    const uint3 tg_id,
    uint tid
) {
    constexpr uint BM = 32u, BN = 32u, BK = 32u, PAD = 33u;
    uint n0 = tg_id.x * BN;
    uint m0 = tg_id.y * BM;
    if (n0 >= p.N || m0 >= p.M) return;

    uint K = p.K;
    uint G = p.G;
    uint n_groups = K / G;
    ulong row_stride_bytes = (static_cast<ulong>(K) * static_cast<ulong>(BITS)) >> 3;

    __shared__ float sA[BM * PAD];
    __shared__ float sB[BN * PAD];

    uint tr = tid >> 3;       // 0..15 (2 rows each)
    uint tc = tid & 7u;       // 0..7  (4 cols each)
    uint row_local = tid >> 2; // 0..31
    uint k_chunk = (tid & 3u) << 3; // 0, 8, 16, 24

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    for (uint k_base = 0; k_base < K; k_base += BK) {
        uint k_abs = k_base + k_chunk;
        uint m_abs = m0 + row_local;
        uint n_abs = n0 + row_local;

#pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            sA[row_local * PAD + k_chunk + j] = (m_abs < p.M && (k_abs + j) < K)
                ? static_cast<float>(x[static_cast<ulong>(m_abs) * K + k_abs + j])
                : 0.0f;
        }

        if (n_abs < p.N && (k_abs + 7u) < K) {
            uint g_idx = k_abs / G;
            float sc = static_cast<float>(scales[static_cast<ulong>(n_abs) * n_groups + g_idx]);
            float bi = static_cast<float>(biases[static_cast<ulong>(n_abs) * n_groups + g_idx]);
            const uchar* w_row = w_q + static_cast<ulong>(n_abs) * row_stride_bytes;
            float wv[8];
            load_8_weights<BITS>(w_row, k_abs, wv);
#pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                sB[row_local * PAD + k_chunk + j] = fmaf(wv[j], sc, bi);
            }
        } else {
#pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                sB[row_local * PAD + k_chunk + j] = 0.0f;
            }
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
            ulong dst = static_cast<ulong>(gm) * p.N + gn;
            float val = acc[i][j];
            if (p.add_residual != 0u) {
                y[dst] = ActT(static_cast<float>(y[dst]) + val);
            } else {
                y[dst] = ActT(val);
            }
        }
    }
}

}  // namespace tensa_infer_quant_detail

#define DEFINE_CUDA_INFER_EMBED(BITS, SUFFIX, ACT_T)                           \
    TENSA_KERNEL infer_embed_lookup_q##BITS##_##SUFFIX(                        \
        TENSA_GRID_PARAM,                                                      \
        const uint* token_ids,                                                 \
        const uchar* w_q,                                                      \
        const ACT_T* scales,                                                   \
        const ACT_T* biases,                                                   \
        ACT_T* out,                                                            \
        InferEmbedParams p                                                     \
    ) {                                                                        \
        tensa_infer_quant_detail::embed_lookup_impl<ACT_T, BITS>(              \
            token_ids, w_q, scales, biases, out, p, thread_position_in_grid()  \
        );                                                                     \
    }

DEFINE_CUDA_INFER_EMBED(4, f16, half)
DEFINE_CUDA_INFER_EMBED(6, f16, half)
DEFINE_CUDA_INFER_EMBED(8, f16, half)
DEFINE_CUDA_INFER_EMBED(4, bf16, bfloat)
DEFINE_CUDA_INFER_EMBED(6, bf16, bfloat)
DEFINE_CUDA_INFER_EMBED(8, bf16, bfloat)

#define DEFINE_CUDA_INFER_QMV(NAME, BITS, NR, FUSED, SUFFIX, ACT_T)            \
    TENSA_KERNEL NAME##_##SUFFIX(                                              \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* x,                                                        \
        const uchar* w_q,                                                      \
        const ACT_T* scales,                                                   \
        const ACT_T* biases,                                                   \
        ACT_T* y,                                                              \
        InferQuantParams p                                                     \
    ) {                                                                        \
        const uint3 gid = thread_position_in_grid();                           \
        tensa_infer_quant_detail::qmv_affine_impl<ACT_T, BITS, NR, FUSED>(     \
            x, w_q, scales, biases, y, p, thread_index_in_simdgroup(), gid.y   \
        );                                                                     \
    }

DEFINE_CUDA_INFER_QMV(infer_qmv_affine_3b, 3, 4, false, f16, half)
DEFINE_CUDA_INFER_QMV(infer_qmv_affine_4b, 4, 4, false, f16, half)
DEFINE_CUDA_INFER_QMV(infer_qmv_affine_6b, 6, 4, false, f16, half)
DEFINE_CUDA_INFER_QMV(infer_qmv_affine_8b, 8, 4, false, f16, half)
DEFINE_CUDA_INFER_QMV(infer_qmv_narrow_4b, 4, 2, false, f16, half)
DEFINE_CUDA_INFER_QMV(infer_qmv_gate_up_swiglu_3b, 3, 4, true, f16, half)
DEFINE_CUDA_INFER_QMV(infer_qmv_gate_up_swiglu_4b, 4, 4, true, f16, half)

DEFINE_CUDA_INFER_QMV(infer_qmv_affine_3b, 3, 4, false, bf16, bfloat)
DEFINE_CUDA_INFER_QMV(infer_qmv_affine_4b, 4, 4, false, bf16, bfloat)
DEFINE_CUDA_INFER_QMV(infer_qmv_affine_6b, 6, 4, false, bf16, bfloat)
DEFINE_CUDA_INFER_QMV(infer_qmv_affine_8b, 8, 4, false, bf16, bfloat)
DEFINE_CUDA_INFER_QMV(infer_qmv_narrow_4b, 4, 2, false, bf16, bfloat)
DEFINE_CUDA_INFER_QMV(infer_qmv_gate_up_swiglu_3b, 3, 4, true, bf16, bfloat)
DEFINE_CUDA_INFER_QMV(infer_qmv_gate_up_swiglu_4b, 4, 4, true, bf16, bfloat)

#define DEFINE_CUDA_INFER_QMM_FIXED(M_VAL, BITS, SUFFIX, ACT_T)                \
    TENSA_KERNEL infer_qmm_m##M_VAL##_##BITS##b_##SUFFIX(                      \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* x,                                                        \
        const uchar* w_q,                                                      \
        const ACT_T* scales,                                                   \
        const ACT_T* biases,                                                   \
        ACT_T* y,                                                              \
        InferQuantParams p                                                     \
    ) {                                                                        \
        const uint3 gid = thread_position_in_grid();                           \
        tensa_infer_quant_detail::qmm_fixed_impl<ACT_T, BITS, M_VAL, 2, false>(\
            x, w_q, scales, biases, y, p, thread_index_in_simdgroup(), gid.y, gid.z \
        );                                                                     \
    }

#define DEFINE_CUDA_INFER_QMM_GATE_UP(M_VAL, BITS, SUFFIX, ACT_T)              \
    TENSA_KERNEL infer_qmm_gate_up_m##M_VAL##_##BITS##b_##SUFFIX(              \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* x,                                                        \
        const uchar* w_q,                                                      \
        const ACT_T* scales,                                                   \
        const ACT_T* biases,                                                   \
        ACT_T* y,                                                              \
        InferQuantParams p                                                     \
    ) {                                                                        \
        const uint3 gid = thread_position_in_grid();                           \
        tensa_infer_quant_detail::qmm_fixed_impl<ACT_T, BITS, M_VAL, 2, true>( \
            x, w_q, scales, biases, y, p, thread_index_in_simdgroup(), gid.y, gid.z \
        );                                                                     \
    }

#define DEFINE_CUDA_INFER_QMM_M_FAMILY(BITS, SUFFIX, ACT_T)                    \
    DEFINE_CUDA_INFER_QMM_FIXED(2, BITS, SUFFIX, ACT_T)                        \
    DEFINE_CUDA_INFER_QMM_FIXED(3, BITS, SUFFIX, ACT_T)                        \
    DEFINE_CUDA_INFER_QMM_FIXED(4, BITS, SUFFIX, ACT_T)                        \
    DEFINE_CUDA_INFER_QMM_FIXED(5, BITS, SUFFIX, ACT_T)                        \
    DEFINE_CUDA_INFER_QMM_FIXED(6, BITS, SUFFIX, ACT_T)                        \
    DEFINE_CUDA_INFER_QMM_FIXED(7, BITS, SUFFIX, ACT_T)                        \
    DEFINE_CUDA_INFER_QMM_FIXED(8, BITS, SUFFIX, ACT_T)

#define DEFINE_CUDA_INFER_QMM_GATE_UP_FAMILY(BITS, SUFFIX, ACT_T)              \
    DEFINE_CUDA_INFER_QMM_GATE_UP(2, BITS, SUFFIX, ACT_T)                      \
    DEFINE_CUDA_INFER_QMM_GATE_UP(3, BITS, SUFFIX, ACT_T)                      \
    DEFINE_CUDA_INFER_QMM_GATE_UP(4, BITS, SUFFIX, ACT_T)                      \
    DEFINE_CUDA_INFER_QMM_GATE_UP(5, BITS, SUFFIX, ACT_T)                      \
    DEFINE_CUDA_INFER_QMM_GATE_UP(6, BITS, SUFFIX, ACT_T)                      \
    DEFINE_CUDA_INFER_QMM_GATE_UP(7, BITS, SUFFIX, ACT_T)                      \
    DEFINE_CUDA_INFER_QMM_GATE_UP(8, BITS, SUFFIX, ACT_T)

DEFINE_CUDA_INFER_QMM_M_FAMILY(3, f16, half)
DEFINE_CUDA_INFER_QMM_M_FAMILY(4, f16, half)
DEFINE_CUDA_INFER_QMM_M_FAMILY(6, f16, half)
DEFINE_CUDA_INFER_QMM_M_FAMILY(8, f16, half)
DEFINE_CUDA_INFER_QMM_GATE_UP_FAMILY(3, f16, half)
DEFINE_CUDA_INFER_QMM_GATE_UP_FAMILY(4, f16, half)

DEFINE_CUDA_INFER_QMM_M_FAMILY(3, bf16, bfloat)
DEFINE_CUDA_INFER_QMM_M_FAMILY(4, bf16, bfloat)
DEFINE_CUDA_INFER_QMM_M_FAMILY(6, bf16, bfloat)
DEFINE_CUDA_INFER_QMM_M_FAMILY(8, bf16, bfloat)
DEFINE_CUDA_INFER_QMM_GATE_UP_FAMILY(3, bf16, bfloat)
DEFINE_CUDA_INFER_QMM_GATE_UP_FAMILY(4, bf16, bfloat)

#define DEFINE_CUDA_INFER_QMM_TILED(BITS, SUFFIX, ACT_T)                       \
    TENSA_KERNEL infer_qmm_tiled_##BITS##b_##SUFFIX(                           \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* x,                                                        \
        const uchar* w_q,                                                      \
        const ACT_T* scales,                                                   \
        const ACT_T* biases,                                                   \
        ACT_T* y,                                                              \
        InferQuantParams p                                                     \
    ) {                                                                        \
        tensa_infer_quant_detail::qmm_tiled_impl<ACT_T, BITS>(                 \
            x, w_q, scales, biases, y, p,                                      \
            threadgroup_position_in_grid(), thread_index_in_threadgroup()      \
        );                                                                     \
    }

DEFINE_CUDA_INFER_QMM_TILED(3, f16, half)
DEFINE_CUDA_INFER_QMM_TILED(4, f16, half)
DEFINE_CUDA_INFER_QMM_TILED(6, f16, half)
DEFINE_CUDA_INFER_QMM_TILED(8, f16, half)
DEFINE_CUDA_INFER_QMM_TILED(3, bf16, bfloat)
DEFINE_CUDA_INFER_QMM_TILED(4, bf16, bfloat)
DEFINE_CUDA_INFER_QMM_TILED(6, bf16, bfloat)
DEFINE_CUDA_INFER_QMM_TILED(8, bf16, bfloat)
