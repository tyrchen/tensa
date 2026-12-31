// Shared GGUF quantized (Q8_0, Q4_0, Q4_K, Q6_K, IQ4_XS) QMV/QMM/Embedding + 2D Block-FP8
// (128x128) GEMV/GEMM CUDA compute kernels for `tensa-ops` (`clade:RFC-176`, `clade:DES-602`).
//
// Exact kernel-name & ABI parity with `crates/ops/shaders/gguf_quant.metal`.

#include "common.cuh"

struct GgufMatParams {
    uint m_dim;
    uint n_dim;
    uint k_dim;
    uint blocks_per_row;
};

struct GgufEmbedParams {
    uint num_tokens;
    uint vocab_size;
    uint hidden_dim;
    uint blocks_per_row;
};

struct BlockFp8MatParams {
    uint m_dim;
    uint n_dim;
    uint k_dim;
    uint block_n;
    uint block_k;
    uint scale_cols;
    uint pad0;
    uint pad1;
};

__device__ __forceinline__ float gguf_iq4_nl_val(uint idx) {
    static constexpr signed char kValues[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    return static_cast<float>(kValues[idx & 15u]);
}

__device__ __forceinline__ float gguf_load_f16(const uchar* p) {
    ushort bits = static_cast<ushort>(__ldg(p)) | (static_cast<ushort>(__ldg(p + 1u)) << 8);
    return f16_to_f32(bits);
}

__device__ __forceinline__ ushort gguf_load_u16(const uchar* p) {
    return static_cast<ushort>(__ldg(p)) | (static_cast<ushort>(__ldg(p + 1u)) << 8);
}

__device__ __forceinline__ void gguf_q4_k_scale_min(
    uint j,
    const uchar* sc,
    uchar& d_sc,
    uchar& m_sc
) {
    if (j < 4u) {
        d_sc = __ldg(sc + j) & 63u;
        m_sc = __ldg(sc + j + 4u) & 63u;
    } else {
        uchar s_hi = __ldg(sc + j + 4u);
        d_sc = (s_hi & 0x0Fu) | ((__ldg(sc + j - 4u) >> 6) << 4);
        m_sc = (s_hi >> 4) | ((__ldg(sc + j) >> 6) << 4);
    }
}

__device__ __forceinline__ float gguf_dot_q8_0_blk(const uchar* blk, const bf16_t* a) {
    float d = gguf_load_f16(blk);
    float sum = 0.0f;
#pragma unroll 8
    for (uint j = 0; j < 32u; ++j) {
        signed char q = static_cast<signed char>(__ldg(blk + 2u + j));
        sum = fmaf(static_cast<float>(q), bf16_to_f32(__ldg(a + j)), sum);
    }
    return d * sum;
}

__device__ __forceinline__ float gguf_dot_q4_0_blk(const uchar* blk, const bf16_t* a) {
    float d = gguf_load_f16(blk);
    float sum = 0.0f;
#pragma unroll 8
    for (uint j = 0; j < 16u; ++j) {
        uchar b = __ldg(blk + 2u + j);
        float lo = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
        float hi = static_cast<float>(static_cast<int>(b >> 4) - 8);
        sum = fmaf(lo, bf16_to_f32(__ldg(a + j)), sum);
        sum = fmaf(hi, bf16_to_f32(__ldg(a + 16u + j)), sum);
    }
    return d * sum;
}

__device__ __forceinline__ float gguf_dot_q4_k_blk(const uchar* blk, const bf16_t* a) {
    float d = gguf_load_f16(blk);
    float dmin = gguf_load_f16(blk + 2u);
    const uchar* sc = blk + 4u;
    const uchar* qs = blk + 16u;
    float acc = 0.0f;
    for (uint chunk = 0; chunk < 4u; ++chunk) {
        uchar sc0, mn0, sc1, mn1;
        gguf_q4_k_scale_min(chunk * 2u, sc, sc0, mn0);
        gguf_q4_k_scale_min(chunk * 2u + 1u, sc, sc1, mn1);
        float d1 = d * static_cast<float>(sc0);
        float m1 = dmin * static_cast<float>(mn0);
        float d2 = d * static_cast<float>(sc1);
        float m2 = dmin * static_cast<float>(mn1);
        const uchar* q = qs + chunk * 32u;
        const bf16_t* a0 = a + chunk * 64u;
        const bf16_t* a1 = a0 + 32u;
        float s_lo = 0.0f, s_hi = 0.0f, a_lo = 0.0f, a_hi = 0.0f;
#pragma unroll 8
        for (uint l = 0; l < 32u; ++l) {
            uchar b = __ldg(q + l);
            float x0 = bf16_to_f32(__ldg(a0 + l));
            float x1 = bf16_to_f32(__ldg(a1 + l));
            s_lo = fmaf(static_cast<float>(b & 0x0Fu), x0, s_lo);
            a_lo += x0;
            s_hi = fmaf(static_cast<float>(b >> 4), x1, s_hi);
            a_hi += x1;
        }
        acc = fmaf(d1, s_lo, fmaf(-m1, a_lo, fmaf(d2, s_hi, fmaf(-m2, a_hi, acc))));
    }
    return acc;
}

__device__ __forceinline__ float gguf_dot_q6_k_blk(const uchar* blk, const bf16_t* a) {
    const uchar* ql = blk;
    const uchar* qh = blk + 128u;
    const signed char* scales = reinterpret_cast<const signed char*>(blk + 192u);
    float d = gguf_load_f16(blk + 208u);
    float acc = 0.0f;
    for (uint h = 0; h < 2u; ++h) {
        const uchar* qlp = ql + h * 64u;
        const uchar* qhp = qh + h * 32u;
        const signed char* scp = scales + h * 8u;
        const bf16_t* ap = a + h * 128u;
#pragma unroll 8
        for (uint l = 0; l < 32u; ++l) {
            uint is = l >> 4;
            uchar qhb = __ldg(qhp + l);
            uchar qlo = __ldg(qlp + l);
            uchar qhi = __ldg(qlp + 32u + l);
            float q1 = static_cast<float>(static_cast<int>((qlo & 0x0Fu) | ((qhb & 3u) << 4)) - 32);
            float q2 = static_cast<float>(static_cast<int>((qhi & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32);
            float q3 = static_cast<float>(static_cast<int>((qlo >> 4) | (((qhb >> 4) & 3u) << 4)) - 32);
            float q4 = static_cast<float>(static_cast<int>((qhi >> 4) | (((qhb >> 6) & 3u) << 4)) - 32);
            acc = fmaf(static_cast<float>(__ldg(scp + is + 0u)) * q1, bf16_to_f32(__ldg(ap + l + 0u)), acc);
            acc = fmaf(static_cast<float>(__ldg(scp + is + 2u)) * q2, bf16_to_f32(__ldg(ap + l + 32u)), acc);
            acc = fmaf(static_cast<float>(__ldg(scp + is + 4u)) * q3, bf16_to_f32(__ldg(ap + l + 64u)), acc);
            acc = fmaf(static_cast<float>(__ldg(scp + is + 6u)) * q4, bf16_to_f32(__ldg(ap + l + 96u)), acc);
        }
    }
    return d * acc;
}

__device__ __forceinline__ float gguf_dot_iq4_xs_blk(const uchar* blk, const bf16_t* a) {
    float d = gguf_load_f16(blk);
    ushort scales_h = gguf_load_u16(blk + 2u);
    const uchar* scales_l = blk + 4u;
    const uchar* qs = blk + 8u;
    float acc = 0.0f;
    for (uint ib = 0; ib < 8u; ++ib) {
        uchar lo = (__ldg(scales_l + (ib >> 1)) >> (4u * (ib & 1u))) & 0x0Fu;
        uchar hi = static_cast<uchar>((scales_h >> (2u * ib)) & 3u);
        float dl = d * static_cast<float>(static_cast<int>(lo | (hi << 4)) - 32);
        const uchar* q = qs + ib * 16u;
        const bf16_t* ap = a + ib * 32u;
        float sub = 0.0f;
#pragma unroll 8
        for (uint j = 0; j < 16u; ++j) {
            uchar b = __ldg(q + j);
            sub = fmaf(gguf_iq4_nl_val(b & 0x0Fu), bf16_to_f32(__ldg(ap + j)), sub);
            sub = fmaf(gguf_iq4_nl_val(b >> 4), bf16_to_f32(__ldg(ap + 16u + j)), sub);
        }
        acc = fmaf(dl, sub, acc);
    }
    return acc;
}

#define DEFINE_GGUF_MAT_KERNELS_CUDA(NAME, BLK_SIZE, BLK_BYTES, DOT_FN) \
TENSA_KERNEL gguf_qmv_##NAME##_bf16( \
    TENSA_GRID_PARAM, \
    const bf16_t* a, \
    const uchar* w, \
    bf16_t* out, \
    const GgufMatParams p \
) { \
    const uint tg_x = blockIdx.x + tensa_block_offset.x; \
    const uint simd_id = threadIdx.x >> 5; \
    const uint lane = threadIdx.x & 31u; \
    const uint row = tg_x * 4u + simd_id; \
    if (row >= p.n_dim) return; \
    const uchar* w_row = w + static_cast<ulong>(row) * static_cast<ulong>(p.blocks_per_row) * static_cast<ulong>(BLK_BYTES); \
    float acc = 0.0f; \
    for (uint b = lane; b < p.blocks_per_row; b += 32u) { \
        acc += DOT_FN(w_row + static_cast<ulong>(b) * static_cast<ulong>(BLK_BYTES), a + static_cast<ulong>(b) * static_cast<ulong>(BLK_SIZE)); \
    } \
    acc = simd_sum(acc); \
    if (lane == 0u) { \
        out[row] = f32_to_bf16(acc); \
    } \
} \
TENSA_KERNEL gguf_qmm_##NAME##_bf16( \
    TENSA_GRID_PARAM, \
    const bf16_t* a, \
    const uchar* w, \
    bf16_t* out, \
    const GgufMatParams p \
) { \
    const uint tg_x = blockIdx.x + tensa_block_offset.x; \
    const uint tg_y = blockIdx.y + tensa_block_offset.y; \
    const uint simd_id = threadIdx.x >> 5; \
    const uint lane = threadIdx.x & 31u; \
    const uint row = tg_x * 4u + simd_id; \
    const uint m0 = tg_y * 4u; \
    if (row >= p.n_dim || m0 >= p.m_dim) return; \
    const uint m_cnt = (p.m_dim - m0 < 4u) ? (p.m_dim - m0) : 4u; \
    const uchar* w_row = w + static_cast<ulong>(row) * static_cast<ulong>(p.blocks_per_row) * static_cast<ulong>(BLK_BYTES); \
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f; \
    const ulong k_stride = static_cast<ulong>(p.k_dim); \
    for (uint b = lane; b < p.blocks_per_row; b += 32u) { \
        const uchar* blk = w_row + static_cast<ulong>(b) * static_cast<ulong>(BLK_BYTES); \
        const ulong k_off = static_cast<ulong>(b) * static_cast<ulong>(BLK_SIZE); \
        acc0 += DOT_FN(blk, a + static_cast<ulong>(m0 + 0u) * k_stride + k_off); \
        if (m_cnt > 1u) acc1 += DOT_FN(blk, a + static_cast<ulong>(m0 + 1u) * k_stride + k_off); \
        if (m_cnt > 2u) acc2 += DOT_FN(blk, a + static_cast<ulong>(m0 + 2u) * k_stride + k_off); \
        if (m_cnt > 3u) acc3 += DOT_FN(blk, a + static_cast<ulong>(m0 + 3u) * k_stride + k_off); \
    } \
    acc0 = simd_sum(acc0); \
    if (m_cnt > 1u) acc1 = simd_sum(acc1); \
    if (m_cnt > 2u) acc2 = simd_sum(acc2); \
    if (m_cnt > 3u) acc3 = simd_sum(acc3); \
    if (lane == 0u) { \
        out[static_cast<ulong>(m0 + 0u) * static_cast<ulong>(p.n_dim) + row] = f32_to_bf16(acc0); \
        if (m_cnt > 1u) out[static_cast<ulong>(m0 + 1u) * static_cast<ulong>(p.n_dim) + row] = f32_to_bf16(acc1); \
        if (m_cnt > 2u) out[static_cast<ulong>(m0 + 2u) * static_cast<ulong>(p.n_dim) + row] = f32_to_bf16(acc2); \
        if (m_cnt > 3u) out[static_cast<ulong>(m0 + 3u) * static_cast<ulong>(p.n_dim) + row] = f32_to_bf16(acc3); \
    } \
}

DEFINE_GGUF_MAT_KERNELS_CUDA(q8_0, 32u, 34u, gguf_dot_q8_0_blk)
DEFINE_GGUF_MAT_KERNELS_CUDA(q4_0, 32u, 18u, gguf_dot_q4_0_blk)
DEFINE_GGUF_MAT_KERNELS_CUDA(q4_k, 256u, 144u, gguf_dot_q4_k_blk)
DEFINE_GGUF_MAT_KERNELS_CUDA(q6_k, 256u, 210u, gguf_dot_q6_k_blk)
DEFINE_GGUF_MAT_KERNELS_CUDA(iq4_xs, 256u, 136u, gguf_dot_iq4_xs_blk)

// ============================================================================
// GGUF Embedding Lookup Kernels (1 block per token row, 128 threads)
// ============================================================================

TENSA_KERNEL gguf_embed_q8_0_bf16(
    TENSA_GRID_PARAM,
    const uint* token_ids,
    const uchar* w,
    bf16_t* out,
    const GgufEmbedParams p
) {
    const uint tg_x = blockIdx.x + tensa_block_offset.x;
    const uint tid = threadIdx.x;
    if (tg_x >= p.num_tokens) return;
    const uint tok = token_ids[tg_x];
    bf16_t* dst_row = out + static_cast<ulong>(tg_x) * static_cast<ulong>(p.hidden_dim);
    if (tok >= p.vocab_size) {
        for (uint c = tid; c < p.hidden_dim; c += 128u) dst_row[c] = f32_to_bf16(0.0f);
        return;
    }
    const uchar* w_row = w + static_cast<ulong>(tok) * static_cast<ulong>(p.blocks_per_row) * 34ull;
    for (uint b = tid; b < p.blocks_per_row; b += 128u) {
        const uchar* blk = w_row + static_cast<ulong>(b) * 34ull;
        float d = gguf_load_f16(blk);
        bf16_t* dst = dst_row + static_cast<ulong>(b) * 32ull;
        for (uint j = 0; j < 32u; ++j) {
            dst[j] = f32_to_bf16(d * static_cast<float>(static_cast<signed char>(__ldg(blk + 2u + j))));
        }
    }
}

TENSA_KERNEL gguf_embed_q4_0_bf16(
    TENSA_GRID_PARAM,
    const uint* token_ids,
    const uchar* w,
    bf16_t* out,
    const GgufEmbedParams p
) {
    const uint tg_x = blockIdx.x + tensa_block_offset.x;
    const uint tid = threadIdx.x;
    if (tg_x >= p.num_tokens) return;
    const uint tok = token_ids[tg_x];
    bf16_t* dst_row = out + static_cast<ulong>(tg_x) * static_cast<ulong>(p.hidden_dim);
    if (tok >= p.vocab_size) {
        for (uint c = tid; c < p.hidden_dim; c += 128u) dst_row[c] = f32_to_bf16(0.0f);
        return;
    }
    const uchar* w_row = w + static_cast<ulong>(tok) * static_cast<ulong>(p.blocks_per_row) * 18ull;
    for (uint b = tid; b < p.blocks_per_row; b += 128u) {
        const uchar* blk = w_row + static_cast<ulong>(b) * 18ull;
        float d = gguf_load_f16(blk);
        bf16_t* dst = dst_row + static_cast<ulong>(b) * 32ull;
        for (uint j = 0; j < 16u; ++j) {
            uchar byte = __ldg(blk + 2u + j);
            dst[j] = f32_to_bf16(d * static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8));
            dst[16u + j] = f32_to_bf16(d * static_cast<float>(static_cast<int>(byte >> 4) - 8));
        }
    }
}

TENSA_KERNEL gguf_embed_q4_k_bf16(
    TENSA_GRID_PARAM,
    const uint* token_ids,
    const uchar* w,
    bf16_t* out,
    const GgufEmbedParams p
) {
    const uint tg_x = blockIdx.x + tensa_block_offset.x;
    const uint tid = threadIdx.x;
    if (tg_x >= p.num_tokens) return;
    const uint tok = token_ids[tg_x];
    bf16_t* dst_row = out + static_cast<ulong>(tg_x) * static_cast<ulong>(p.hidden_dim);
    if (tok >= p.vocab_size) {
        for (uint c = tid; c < p.hidden_dim; c += 128u) dst_row[c] = f32_to_bf16(0.0f);
        return;
    }
    const uchar* w_row = w + static_cast<ulong>(tok) * static_cast<ulong>(p.blocks_per_row) * 144ull;
    for (uint b = tid; b < p.blocks_per_row; b += 128u) {
        const uchar* blk = w_row + static_cast<ulong>(b) * 144ull;
        float d = gguf_load_f16(blk);
        float dmin = gguf_load_f16(blk + 2u);
        const uchar* sc = blk + 4u;
        const uchar* qs = blk + 16u;
        bf16_t* dst = dst_row + static_cast<ulong>(b) * 256ull;
        for (uint chunk = 0; chunk < 4u; ++chunk) {
            uchar sc0, mn0, sc1, mn1;
            gguf_q4_k_scale_min(chunk * 2u, sc, sc0, mn0);
            gguf_q4_k_scale_min(chunk * 2u + 1u, sc, sc1, mn1);
            float d1 = d * static_cast<float>(sc0), m1 = dmin * static_cast<float>(mn0);
            float d2 = d * static_cast<float>(sc1), m2 = dmin * static_cast<float>(mn1);
            const uchar* q = qs + chunk * 32u;
            bf16_t* out_c = dst + chunk * 64u;
            for (uint l = 0; l < 32u; ++l) {
                uchar byte = __ldg(q + l);
                out_c[l] = f32_to_bf16(fmaf(d1, static_cast<float>(byte & 0x0Fu), -m1));
                out_c[32u + l] = f32_to_bf16(fmaf(d2, static_cast<float>(byte >> 4), -m2));
            }
        }
    }
}

TENSA_KERNEL gguf_embed_q6_k_bf16(
    TENSA_GRID_PARAM,
    const uint* token_ids,
    const uchar* w,
    bf16_t* out,
    const GgufEmbedParams p
) {
    const uint tg_x = blockIdx.x + tensa_block_offset.x;
    const uint tid = threadIdx.x;
    if (tg_x >= p.num_tokens) return;
    const uint tok = token_ids[tg_x];
    bf16_t* dst_row = out + static_cast<ulong>(tg_x) * static_cast<ulong>(p.hidden_dim);
    if (tok >= p.vocab_size) {
        for (uint c = tid; c < p.hidden_dim; c += 128u) dst_row[c] = f32_to_bf16(0.0f);
        return;
    }
    const uchar* w_row = w + static_cast<ulong>(tok) * static_cast<ulong>(p.blocks_per_row) * 210ull;
    for (uint b = tid; b < p.blocks_per_row; b += 128u) {
        const uchar* blk = w_row + static_cast<ulong>(b) * 210ull;
        const uchar* ql = blk;
        const uchar* qh = blk + 128u;
        const signed char* scales = reinterpret_cast<const signed char*>(blk + 192u);
        float d = gguf_load_f16(blk + 208u);
        bf16_t* dst = dst_row + static_cast<ulong>(b) * 256ull;
        for (uint h = 0; h < 2u; ++h) {
            const uchar* qlp = ql + h * 64u;
            const uchar* qhp = qh + h * 32u;
            const signed char* scp = scales + h * 8u;
            bf16_t* out_h = dst + h * 128u;
            for (uint l = 0; l < 32u; ++l) {
                uint is = l >> 4;
                uchar qhb = __ldg(qhp + l);
                uchar qlo = __ldg(qlp + l);
                uchar qhi = __ldg(qlp + 32u + l);
                float q1 = static_cast<float>(static_cast<int>((qlo & 0x0Fu) | ((qhb & 3u) << 4)) - 32);
                float q2 = static_cast<float>(static_cast<int>((qhi & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32);
                float q3 = static_cast<float>(static_cast<int>((qlo >> 4) | (((qhb >> 4) & 3u) << 4)) - 32);
                float q4 = static_cast<float>(static_cast<int>((qhi >> 4) | (((qhb >> 6) & 3u) << 4)) - 32);
                out_h[l + 0u] = f32_to_bf16(d * static_cast<float>(__ldg(scp + is + 0u)) * q1);
                out_h[l + 32u] = f32_to_bf16(d * static_cast<float>(__ldg(scp + is + 2u)) * q2);
                out_h[l + 64u] = f32_to_bf16(d * static_cast<float>(__ldg(scp + is + 4u)) * q3);
                out_h[l + 96u] = f32_to_bf16(d * static_cast<float>(__ldg(scp + is + 6u)) * q4);
            }
        }
    }
}

TENSA_KERNEL gguf_embed_iq4_xs_bf16(
    TENSA_GRID_PARAM,
    const uint* token_ids,
    const uchar* w,
    bf16_t* out,
    const GgufEmbedParams p
) {
    const uint tg_x = blockIdx.x + tensa_block_offset.x;
    const uint tid = threadIdx.x;
    if (tg_x >= p.num_tokens) return;
    const uint tok = token_ids[tg_x];
    bf16_t* dst_row = out + static_cast<ulong>(tg_x) * static_cast<ulong>(p.hidden_dim);
    if (tok >= p.vocab_size) {
        for (uint c = tid; c < p.hidden_dim; c += 128u) dst_row[c] = f32_to_bf16(0.0f);
        return;
    }
    const uchar* w_row = w + static_cast<ulong>(tok) * static_cast<ulong>(p.blocks_per_row) * 136ull;
    for (uint b = tid; b < p.blocks_per_row; b += 128u) {
        const uchar* blk = w_row + static_cast<ulong>(b) * 136ull;
        float d = gguf_load_f16(blk);
        ushort scales_h = gguf_load_u16(blk + 2u);
        const uchar* scales_l = blk + 4u;
        const uchar* qs = blk + 8u;
        bf16_t* dst = dst_row + static_cast<ulong>(b) * 256ull;
        for (uint ib = 0; ib < 8u; ++ib) {
            uchar lo = (__ldg(scales_l + (ib >> 1)) >> (4u * (ib & 1u))) & 0x0Fu;
            uchar hi = static_cast<uchar>((scales_h >> (2u * ib)) & 3u);
            float dl = d * static_cast<float>(static_cast<int>(lo | (hi << 4)) - 32);
            const uchar* q = qs + ib * 16u;
            bf16_t* out_b = dst + ib * 32ull;
            for (uint j = 0; j < 16u; ++j) {
                uchar byte = __ldg(q + j);
                out_b[j] = f32_to_bf16(dl * gguf_iq4_nl_val(byte & 0x0Fu));
                out_b[16u + j] = f32_to_bf16(dl * gguf_iq4_nl_val(byte >> 4));
            }
        }
    }
}

// ============================================================================
// 2D Block-FP8 (e.g. 128x128) Fused GEMV & GEMM -> BF16
// ============================================================================

TENSA_KERNEL block_fp8_gemv_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const uchar* w_fp8,
    const float* scale_inv,
    bf16_t* out,
    const BlockFp8MatParams p
) {
    const uint tg_x = blockIdx.x + tensa_block_offset.x;
    const uint simd_id = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint row = tg_x * 4u + simd_id;
    if (row >= p.n_dim) return;
    const uint scale_row = row / p.block_n;
    const uchar* w_row = w_fp8 + static_cast<ulong>(row) * static_cast<ulong>(p.k_dim);
    const float* s_row = scale_inv + static_cast<ulong>(scale_row) * static_cast<ulong>(p.scale_cols);
    float acc = 0.0f;
    for (uint bc = 0; bc < p.scale_cols; ++bc) {
        const uint c0 = bc * p.block_k;
        const uint c1 = (c0 + p.block_k < p.k_dim) ? (c0 + p.block_k) : p.k_dim;
        float tile_sum = 0.0f;
        for (uint c = c0 + lane; c < c1; c += 32u) {
            tile_sum = fmaf(tensa_e4m3_to_f32<true>(__ldg(w_row + c)), bf16_to_f32(__ldg(a + c)), tile_sum);
        }
        acc = fmaf(tile_sum, __ldg(s_row + bc), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        out[row] = f32_to_bf16(acc);
    }
}

TENSA_KERNEL block_fp8_gemm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const uchar* w_fp8,
    const float* scale_inv,
    bf16_t* out,
    const BlockFp8MatParams p
) {
    const uint tg_x = blockIdx.x + tensa_block_offset.x;
    const uint tg_y = blockIdx.y + tensa_block_offset.y;
    const uint simd_id = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint row = tg_x * 4u + simd_id;
    const uint m0 = tg_y * 4u;
    if (row >= p.n_dim || m0 >= p.m_dim) return;
    const uint m_cnt = (p.m_dim - m0 < 4u) ? (p.m_dim - m0) : 4u;
    const uint scale_row = row / p.block_n;
    const uchar* w_row = w_fp8 + static_cast<ulong>(row) * static_cast<ulong>(p.k_dim);
    const float* s_row = scale_inv + static_cast<ulong>(scale_row) * static_cast<ulong>(p.scale_cols);
    const ulong k_stride = static_cast<ulong>(p.k_dim);
    const bf16_t* a0 = a + static_cast<ulong>(m0 + 0u) * k_stride;
    const bf16_t* a1 = a + static_cast<ulong>(m0 + 1u) * k_stride;
    const bf16_t* a2 = a + static_cast<ulong>(m0 + 2u) * k_stride;
    const bf16_t* a3 = a + static_cast<ulong>(m0 + 3u) * k_stride;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint bc = 0; bc < p.scale_cols; ++bc) {
        const uint c0 = bc * p.block_k;
        const uint c1 = (c0 + p.block_k < p.k_dim) ? (c0 + p.block_k) : p.k_dim;
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (uint c = c0 + lane; c < c1; c += 32u) {
            float wv = tensa_e4m3_to_f32<true>(__ldg(w_row + c));
            t0 = fmaf(wv, bf16_to_f32(__ldg(a0 + c)), t0);
            if (m_cnt > 1u) t1 = fmaf(wv, bf16_to_f32(__ldg(a1 + c)), t1);
            if (m_cnt > 2u) t2 = fmaf(wv, bf16_to_f32(__ldg(a2 + c)), t2);
            if (m_cnt > 3u) t3 = fmaf(wv, bf16_to_f32(__ldg(a3 + c)), t3);
        }
        float sc = __ldg(s_row + bc);
        acc0 = fmaf(t0, sc, acc0);
        if (m_cnt > 1u) acc1 = fmaf(t1, sc, acc1);
        if (m_cnt > 2u) acc2 = fmaf(t2, sc, acc2);
        if (m_cnt > 3u) acc3 = fmaf(t3, sc, acc3);
    }
    acc0 = simd_sum(acc0);
    if (m_cnt > 1u) acc1 = simd_sum(acc1);
    if (m_cnt > 2u) acc2 = simd_sum(acc2);
    if (m_cnt > 3u) acc3 = simd_sum(acc3);
    if (lane == 0u) {
        out[static_cast<ulong>(m0 + 0u) * static_cast<ulong>(p.n_dim) + row] = f32_to_bf16(acc0);
        if (m_cnt > 1u) out[static_cast<ulong>(m0 + 1u) * static_cast<ulong>(p.n_dim) + row] = f32_to_bf16(acc1);
        if (m_cnt > 2u) out[static_cast<ulong>(m0 + 2u) * static_cast<ulong>(p.n_dim) + row] = f32_to_bf16(acc2);
        if (m_cnt > 3u) out[static_cast<ulong>(m0 + 3u) * static_cast<ulong>(p.n_dim) + row] = f32_to_bf16(acc3);
    }
}
