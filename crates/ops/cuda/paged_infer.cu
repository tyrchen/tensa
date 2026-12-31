// Generic paged-KV continuous-batching inference kernels for NVIDIA CUDA SM75/SM80+
// (`clade:RFC-172`, `clade:DES-581`, 1:1 parity with `shaders/paged_infer.metal`).
//
// Roofline-tuned for A100/H100 HBM bandwidth:
// - 4-warp (128 threads/CTA) Split-KV FlashDecoding with `tensa_exp2f` (`ex2.approx.ftz.f32`)
//   and `__ldg` read-only cache loads across block-paged `[num_blocks, n_kv_heads, 16, head_dim]`
//   pools (supports `head_dim <= 256`, BF16 and FP8 E4M3).
// - Zero-side-effect CUDA Graph padding via `slot_mapping == 0xFFFFFFFF` and `query_kv_len == 0`.
// - Two-stage parallel GPU `argmax` and Philox4x32-10 Gumbel-Max sampling (`[B] u32` D2H only).

#include "common.cuh"

struct PagedKvScatterParams {
    uint num_tokens;
    uint n_kv_heads;
    uint head_dim;
    uint block_size;
};

struct PagedGqaDecodeParams {
    uint num_queries;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint max_blocks_per_seq;
    uint block_size;
    float scale;
    uint _pad;
};

struct PagedGqaSplitKvParams {
    uint num_queries;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint max_blocks_per_seq;
    uint block_size;
    float scale;
    uint num_splits;
};

struct GatherRowsParams {
    uint out_rows;
    uint cols;
    uint total_rows;
    uint _pad;
};

struct ArgmaxRowsParams {
    uint rows;
    uint vocab_size;
    uint num_blocks;
    float softcap;
};

struct GumbelMaxRowsParams {
    uint rows;
    uint vocab_size;
    uint num_blocks;
    float inv_temp;
    float softcap;
    uint seed_lo;
    uint seed_hi;
    uint step;
};

namespace tensa_paged_infer_detail {

static __device__ __forceinline__ uchar f32_to_e4m3(float val) {
    uint u = __float_as_uint(val);
    uint sign = (u >> 24) & 0x80u;
    uint abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return static_cast<uchar>(sign | 0x7Fu);
    }
    float a = fabsf(val);
    if (a >= 448.0f) {
        return static_cast<uchar>(sign | 0x7Eu);
    }
    if (a < 0.001953125f) {
        uint m = static_cast<uint>(rintf(a * 512.0f));
        if (m >= 8u) return static_cast<uchar>(sign | 0x08u);
        return static_cast<uchar>(sign | (m & 0x07u));
    }
    int exp_unbiased = static_cast<int>((abs_u >> 23) & 0xFFu) - 127;
    int e_biased = exp_unbiased + 7;
    if (e_biased <= 0) {
        uint m = static_cast<uint>(rintf(a * 512.0f));
        if (m >= 8u) return static_cast<uchar>(sign | 0x08u);
        return static_cast<uchar>(sign | (m & 0x07u));
    }
    uint mant = abs_u & 0x007FFFFFu;
    uint rem = mant & 0x000FFFFFu;
    uint m3 = mant >> 20;
    if (rem > 0x00080000u || (rem == 0x00080000u && (m3 & 1u) != 0u)) {
        m3 += 1u;
        if (m3 == 8u) {
            m3 = 0u;
            e_biased += 1;
        }
    }
    if ((e_biased >= 15 && m3 >= 7u) || e_biased > 15) {
        return static_cast<uchar>(sign | 0x7Eu);
    }
    return static_cast<uchar>(sign | (static_cast<uint>(e_biased) << 3) | (m3 & 0x07u));
}

static __device__ __forceinline__ float e4m3_to_f32(uchar bits) {
    uint sign = (static_cast<uint>(bits) & 0x80u) << 24;
    uint exp = (static_cast<uint>(bits) >> 3) & 0x0Fu;
    uint mant = static_cast<uint>(bits) & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        float v = static_cast<float>(mant) * 0.001953125f;
        return (sign != 0u) ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return __uint_as_float(sign | 0x7FC00000u);
    }
    uint f_exp = (exp + 120u) << 23;
    uint f_mant = mant << 20;
    return __uint_as_float(sign | f_exp | f_mant);
}

static __device__ __forceinline__ float apply_softcap(float x, float softcap) {
    if (softcap > 0.0f) {
        return softcap * tanhf(x / softcap);
    }
    return x;
}

static __device__ __forceinline__ uint philox_u32(uint c0, uint c1, uint k0, uint k1) {
    uint x0 = c0;
    uint x1 = c1;
    uint x2 = 0u;
    uint x3 = 0u;
    uint key0 = k0;
    uint key1 = k1;
#pragma unroll
    for (uint round = 0u; round < 10u; ++round) {
        ulong p0 = static_cast<ulong>(0xD2511F53u) * static_cast<ulong>(x0);
        ulong p1 = static_cast<ulong>(0xCD9E8D57u) * static_cast<ulong>(x2);
        uint hi0 = static_cast<uint>(p0 >> 32);
        uint lo0 = static_cast<uint>(p0);
        uint hi1 = static_cast<uint>(p1 >> 32);
        uint lo1 = static_cast<uint>(p1);
        x0 = hi1 ^ x1 ^ key0;
        x1 = lo1;
        x2 = hi0 ^ x3 ^ key1;
        x3 = lo0;
        key0 += 0x9E3779B9u;
        key1 += 0xBB67AE85u;
    }
    return x0;
}

}  // namespace tensa_paged_infer_detail

// ---------------------------------------------------------------------------
// 1. Paged KV Scatter (BF16)
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(32, 8) paged_kv_scatter_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* k_src,
    const bf16_t* v_src,
    const uint* slot_mapping,
    bf16_t* k_pool,
    bf16_t* v_pool,
    const PagedKvScatterParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint kvh = tgid.x;
    const uint tok = tgid.y;
    const uint lane = thread_index_in_simdgroup();
    if (kvh >= p.n_kv_heads || tok >= p.num_tokens) return;

    const uint slot = __ldg(slot_mapping + tok);
    if (slot == 0xFFFFFFFFu) return;

    const uint blk = slot / p.block_size;
    const uint off = slot - blk * p.block_size;

    const ulong src_base =
        (static_cast<ulong>(tok) * p.n_kv_heads + kvh) * static_cast<ulong>(p.head_dim);
    const ulong dst_base =
        (((static_cast<ulong>(blk) * p.n_kv_heads + kvh) * p.block_size) + off)
        * static_cast<ulong>(p.head_dim);

    for (uint d = lane; d < p.head_dim; d += 32u) {
        k_pool[dst_base + d] = __ldg(k_src + src_base + d);
        v_pool[dst_base + d] = __ldg(v_src + src_base + d);
    }
}

// ---------------------------------------------------------------------------
// 2. Paged KV Scatter (FP8 E4M3 + per-token-head FP32 absmax scales)
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(32, 8) paged_kv_scatter_fp8(
    TENSA_GRID_PARAM,
    const bf16_t* k_src,
    const bf16_t* v_src,
    const uint* slot_mapping,
    uchar* k_pool,
    uchar* v_pool,
    float* k_scales,
    float* v_scales,
    const PagedKvScatterParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint kvh = tgid.x;
    const uint tok = tgid.y;
    const uint lane = thread_index_in_simdgroup();
    if (kvh >= p.n_kv_heads || tok >= p.num_tokens) return;

    const uint slot = __ldg(slot_mapping + tok);
    if (slot == 0xFFFFFFFFu) return;

    const uint blk = slot / p.block_size;
    const uint off = slot - blk * p.block_size;

    const ulong src_base =
        (static_cast<ulong>(tok) * p.n_kv_heads + kvh) * static_cast<ulong>(p.head_dim);
    const ulong scale_idx =
        (static_cast<ulong>(blk) * p.n_kv_heads + kvh) * p.block_size + off;
    const ulong dst_base = scale_idx * static_cast<ulong>(p.head_dim);

    float k_max = 0.0f;
    float v_max = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        k_max = fmaxf(k_max, fabsf(bf16_to_f32(__ldg(k_src + src_base + d))));
        v_max = fmaxf(v_max, fabsf(bf16_to_f32(__ldg(v_src + src_base + d))));
    }
    k_max = simd_max(k_max);
    v_max = simd_max(v_max);

    const float k_sc = fmaxf(k_max / 448.0f, 1e-12f);
    const float v_sc = fmaxf(v_max / 448.0f, 1e-12f);
    const float k_inv = 1.0f / k_sc;
    const float v_inv = 1.0f / v_sc;

    if (lane == 0u) {
        k_scales[scale_idx] = k_sc;
        v_scales[scale_idx] = v_sc;
    }
    for (uint d = lane; d < p.head_dim; d += 32u) {
        k_pool[dst_base + d] =
            tensa_paged_infer_detail::f32_to_e4m3(bf16_to_f32(__ldg(k_src + src_base + d)) * k_inv);
        v_pool[dst_base + d] =
            tensa_paged_infer_detail::f32_to_e4m3(bf16_to_f32(__ldg(v_src + src_base + d)) * v_inv);
    }
}

// ---------------------------------------------------------------------------
// 3. 4-Warp Vectorized Paged GQA Decode & 2-Pass Split-KV FlashDecoding (BF16)
// ---------------------------------------------------------------------------

namespace tensa_paged_infer_detail {

// Vectorized 4-warp online-softmax scan over KV tokens `[t_start, t_end)`.
// Uses coalesced 64-bit (`uint2` = 4 BF16/lane -> 128 elems/warp) for `head_dim == 128`
// and 32-bit (`uint` = 2 BF16/lane -> 64 elems/warp) for `head_dim == 64`, cutting memory
// instructions 4x vs scalar BF16 loads (`clade:RES-312`).
static __device__ __forceinline__ void paged_gqa_scan_range_bf16(
    const bf16_t* __restrict__ q_ptr,
    const bf16_t* __restrict__ k_pool,
    const bf16_t* __restrict__ v_pool,
    const uint* __restrict__ btab,
    uint kvh,
    uint n_kv_heads,
    uint hd,
    uint block_size,
    float scale_log2e,
    uint t_start,
    uint t_end,
    uint lane,
    uint sg,
    float& out_m,
    float& out_l,
    float (&acc)[8]
) {
    float q_reg[8];
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        q_reg[r] = 0.0f;
        acc[r] = 0.0f;
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;

    if (hd == 128u) {
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_ptr) + lane);
        q_reg[0] = bf16_to_f32(qv.x & 0xFFFFu);
        q_reg[1] = bf16_to_f32(qv.x >> 16);
        q_reg[2] = bf16_to_f32(qv.y & 0xFFFFu);
        q_reg[3] = bf16_to_f32(qv.y >> 16);

        for (uint t = t_start + sg; t < t_end; t += 4u) {
            const uint blk_idx = t / block_size;
            const uint off = t - blk_idx * block_size;
            const uint phys_blk = __ldg(btab + blk_idx);
            const ulong kv_base =
                (((static_cast<ulong>(phys_blk) * n_kv_heads + kvh) * block_size) + off) * 128ull;
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_pool + kv_base) + lane);
            const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_pool + kv_base) + lane);

            float dot = fmaf(q_reg[0], bf16_to_f32(kv.x & 0xFFFFu), 0.0f);
            dot = fmaf(q_reg[1], bf16_to_f32(kv.x >> 16), dot);
            dot = fmaf(q_reg[2], bf16_to_f32(kv.y & 0xFFFFu), dot);
            dot = fmaf(q_reg[3], bf16_to_f32(kv.y >> 16), dot);

            const float score = simd_sum(dot) * scale_log2e;
            const float m_new = fmaxf(m_val, score);
            const float alpha = (m_val == -INFINITY) ? 0.0f : tensa_exp2f(m_val - m_new);
            const float beta = tensa_exp2f(score - m_new);
            l_val = fmaf(l_val, alpha, beta);
            m_val = m_new;

            acc[0] = fmaf(acc[0], alpha, beta * bf16_to_f32(vv.x & 0xFFFFu));
            acc[1] = fmaf(acc[1], alpha, beta * bf16_to_f32(vv.x >> 16));
            acc[2] = fmaf(acc[2], alpha, beta * bf16_to_f32(vv.y & 0xFFFFu));
            acc[3] = fmaf(acc[3], alpha, beta * bf16_to_f32(vv.y >> 16));
        }
    } else if (hd == 64u) {
        const uint qv = __ldg(reinterpret_cast<const uint*>(q_ptr) + lane);
        q_reg[0] = bf16_to_f32(qv & 0xFFFFu);
        q_reg[1] = bf16_to_f32(qv >> 16);

        for (uint t = t_start + sg; t < t_end; t += 4u) {
            const uint blk_idx = t / block_size;
            const uint off = t - blk_idx * block_size;
            const uint phys_blk = __ldg(btab + blk_idx);
            const ulong kv_base =
                (((static_cast<ulong>(phys_blk) * n_kv_heads + kvh) * block_size) + off) * 64ull;
            const uint kv = __ldg(reinterpret_cast<const uint*>(k_pool + kv_base) + lane);
            const uint vv = __ldg(reinterpret_cast<const uint*>(v_pool + kv_base) + lane);

            float dot = fmaf(q_reg[0], bf16_to_f32(kv & 0xFFFFu), 0.0f);
            dot = fmaf(q_reg[1], bf16_to_f32(kv >> 16), dot);

            const float score = simd_sum(dot) * scale_log2e;
            const float m_new = fmaxf(m_val, score);
            const float alpha = (m_val == -INFINITY) ? 0.0f : tensa_exp2f(m_val - m_new);
            const float beta = tensa_exp2f(score - m_new);
            l_val = fmaf(l_val, alpha, beta);
            m_val = m_new;

            acc[0] = fmaf(acc[0], alpha, beta * bf16_to_f32(vv & 0xFFFFu));
            acc[1] = fmaf(acc[1], alpha, beta * bf16_to_f32(vv >> 16));
        }
    } else {
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            q_reg[r] = (d < hd) ? bf16_to_f32(__ldg(q_ptr + d)) : 0.0f;
        }
        for (uint t = t_start + sg; t < t_end; t += 4u) {
            const uint blk_idx = t / block_size;
            const uint off = t - blk_idx * block_size;
            const uint phys_blk = __ldg(btab + blk_idx);
            const ulong kv_base =
                (((static_cast<ulong>(phys_blk) * n_kv_heads + kvh) * block_size) + off)
                * static_cast<ulong>(hd);

            float dot = 0.0f;
#pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                uint d = lane + r * 32u;
                if (d < hd) {
                    dot = fmaf(q_reg[r], bf16_to_f32(__ldg(k_pool + kv_base + d)), dot);
                }
            }
            const float score = simd_sum(dot) * scale_log2e;
            const float m_new = fmaxf(m_val, score);
            const float alpha = (m_val == -INFINITY) ? 0.0f : tensa_exp2f(m_val - m_new);
            const float beta = tensa_exp2f(score - m_new);
            l_val = fmaf(l_val, alpha, beta);
            m_val = m_new;
#pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                uint d = lane + r * 32u;
                if (d < hd) {
                    acc[r] = fmaf(acc[r], alpha, beta * bf16_to_f32(__ldg(v_pool + kv_base + d)));
                }
            }
        }
    }

    out_m = m_val;
    out_l = l_val;
}

}  // namespace tensa_paged_infer_detail

TENSA_KERNEL_BOUNDS(128, 4) paged_gqa_decode_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k_pool,
    const bf16_t* v_pool,
    const uint* block_tables,
    const uint* query_seq_idx,
    const uint* query_kv_len,
    bf16_t* out,
    const PagedGqaDecodeParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint qh = tgid.x;
    const uint qi = tgid.y;
    const uint lane = thread_index_in_simdgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    if (qh >= p.n_heads || qi >= p.num_queries) return;

    const uint hd = p.head_dim;
    const ulong q_base = (static_cast<ulong>(qi) * p.n_heads + qh) * hd;
    const uint kv_len = __ldg(query_kv_len + qi);
    if (kv_len == 0u) {
        if (sg == 0u) {
#pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                uint d = lane + r * 32u;
                if (d < hd) {
                    out[q_base + d] = f32_to_bf16(0.0f);
                }
            }
        }
        return;
    }

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint kvh = qh / gqa;
    const uint seq_idx = __ldg(query_seq_idx + qi);
    const uint* btab = block_tables + static_cast<ulong>(seq_idx) * p.max_blocks_per_seq;
    const float scale_log2e = p.scale * 1.4426950408889634f;

    float m_val, l_val;
    float acc[8];
    tensa_paged_infer_detail::paged_gqa_scan_range_bf16(
        q + q_base, k_pool, v_pool, btab, kvh, p.n_kv_heads, hd, p.block_size,
        scale_log2e, 0u, kv_len, lane, sg, m_val, l_val, acc
    );

    __shared__ float sg_m[4];
    __shared__ float sg_l[4];
    __shared__ float sg_o[4][256];

    if (lane == 0u) {
        sg_m[sg] = m_val;
        sg_l[sg] = l_val;
    }
    if (hd == 128u) {
        const uint d0 = lane * 4u;
        sg_o[sg][d0 + 0u] = acc[0];
        sg_o[sg][d0 + 1u] = acc[1];
        sg_o[sg][d0 + 2u] = acc[2];
        sg_o[sg][d0 + 3u] = acc[3];
    } else if (hd == 64u) {
        const uint d0 = lane * 2u;
        sg_o[sg][d0 + 0u] = acc[0];
        sg_o[sg][d0 + 1u] = acc[1];
    } else {
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                sg_o[sg][d] = acc[r];
            }
        }
    }
    __syncthreads();

    if (sg == 0u) {
        const float g_m = fmaxf(fmaxf(sg_m[0], sg_m[1]), fmaxf(sg_m[2], sg_m[3]));
        const float w0 = (sg_m[0] == -INFINITY) ? 0.0f : tensa_exp2f(sg_m[0] - g_m);
        const float w1 = (sg_m[1] == -INFINITY) ? 0.0f : tensa_exp2f(sg_m[1] - g_m);
        const float w2 = (sg_m[2] == -INFINITY) ? 0.0f : tensa_exp2f(sg_m[2] - g_m);
        const float w3 = (sg_m[3] == -INFINITY) ? 0.0f : tensa_exp2f(sg_m[3] - g_m);
        const float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                const float v_out =
                    (w0 * sg_o[0][d] + w1 * sg_o[1][d] + w2 * sg_o[2][d] + w3 * sg_o[3][d])
                    * inv_l;
                out[q_base + d] = f32_to_bf16(v_out);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3b. Two-Pass Split-KV FlashDecoding for Low-Batch Long-Context Paged GQA (BF16)
//     Grid Pass 1: (n_heads, num_queries, num_splits), Block: (128, 1, 1)
//     Grid Pass 2: (n_heads, num_queries, 1),          Block: (32, 1, 1)
//     Eliminates SM starvation on 188-SM Blackwell / 108-SM A100 at small batch (`clade:RES-312`).
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(128, 4) paged_gqa_decode_splitkv_pass1_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k_pool,
    const bf16_t* v_pool,
    const uint* block_tables,
    const uint* query_seq_idx,
    const uint* query_kv_len,
    float* split_m,
    float* split_l,
    float* split_o,
    const PagedGqaSplitKvParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint qh = tgid.x;
    const uint qi = tgid.y;
    const uint sp = tgid.z;
    const uint lane = thread_index_in_simdgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    if (qh >= p.n_heads || qi >= p.num_queries || sp >= p.num_splits) return;

    const uint hd = p.head_dim;
    const ulong slot_idx =
        (static_cast<ulong>(qi) * p.n_heads + qh) * p.num_splits + sp;
    const uint kv_len = __ldg(query_kv_len + qi);
    const uint chunk = (kv_len + p.num_splits - 1u) / p.num_splits;
    const uint t_start = sp * chunk;
    const uint t_end = min(kv_len, t_start + chunk);
    if (kv_len == 0u || t_start >= t_end) {
        if (sg == 0u && lane == 0u) {
            split_m[slot_idx] = -INFINITY;
            split_l[slot_idx] = 0.0f;
        }
        return;
    }

    const ulong q_base = (static_cast<ulong>(qi) * p.n_heads + qh) * hd;
    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint kvh = qh / gqa;
    const uint seq_idx = __ldg(query_seq_idx + qi);
    const uint* btab = block_tables + static_cast<ulong>(seq_idx) * p.max_blocks_per_seq;
    const float scale_log2e = p.scale * 1.4426950408889634f;

    float m_val, l_val;
    float acc[8];
    tensa_paged_infer_detail::paged_gqa_scan_range_bf16(
        q + q_base, k_pool, v_pool, btab, kvh, p.n_kv_heads, hd, p.block_size,
        scale_log2e, t_start, t_end, lane, sg, m_val, l_val, acc
    );

    __shared__ float sg_m[4];
    __shared__ float sg_l[4];
    __shared__ float sg_o[4][256];

    if (lane == 0u) {
        sg_m[sg] = m_val;
        sg_l[sg] = l_val;
    }
    if (hd == 128u) {
        const uint d0 = lane * 4u;
        sg_o[sg][d0 + 0u] = acc[0];
        sg_o[sg][d0 + 1u] = acc[1];
        sg_o[sg][d0 + 2u] = acc[2];
        sg_o[sg][d0 + 3u] = acc[3];
    } else if (hd == 64u) {
        const uint d0 = lane * 2u;
        sg_o[sg][d0 + 0u] = acc[0];
        sg_o[sg][d0 + 1u] = acc[1];
    } else {
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                sg_o[sg][d] = acc[r];
            }
        }
    }
    __syncthreads();

    if (sg == 0u) {
        const float g_m = fmaxf(fmaxf(sg_m[0], sg_m[1]), fmaxf(sg_m[2], sg_m[3]));
        const float w0 = (sg_m[0] == -INFINITY) ? 0.0f : tensa_exp2f(sg_m[0] - g_m);
        const float w1 = (sg_m[1] == -INFINITY) ? 0.0f : tensa_exp2f(sg_m[1] - g_m);
        const float w2 = (sg_m[2] == -INFINITY) ? 0.0f : tensa_exp2f(sg_m[2] - g_m);
        const float w3 = (sg_m[3] == -INFINITY) ? 0.0f : tensa_exp2f(sg_m[3] - g_m);
        const float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        if (lane == 0u) {
            split_m[slot_idx] = g_m;
            split_l[slot_idx] = g_l;
        }
        float* dst_o = split_o + slot_idx * hd;
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                dst_o[d] = w0 * sg_o[0][d] + w1 * sg_o[1][d] + w2 * sg_o[2][d] + w3 * sg_o[3][d];
            }
        }
    }
}

TENSA_KERNEL_BOUNDS(32, 8) paged_gqa_decode_splitkv_reduce_bf16(
    TENSA_GRID_PARAM,
    const float* split_m,
    const float* split_l,
    const float* split_o,
    bf16_t* out,
    const PagedGqaSplitKvParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint qh = tgid.x;
    const uint qi = tgid.y;
    const uint lane = thread_index_in_simdgroup();
    if (qh >= p.n_heads || qi >= p.num_queries) return;

    const uint hd = p.head_dim;
    const ulong base_slot = (static_cast<ulong>(qi) * p.n_heads + qh) * p.num_splits;
    const ulong out_base = (static_cast<ulong>(qi) * p.n_heads + qh) * hd;

    float g_m = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        g_m = fmaxf(g_m, __ldg(split_m + base_slot + sp));
    }
    if (g_m == -INFINITY) {
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                out[out_base + d] = f32_to_bf16(0.0f);
            }
        }
        return;
    }

    float g_l = 0.0f;
    float acc[8];
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) acc[r] = 0.0f;

    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        const float ms = __ldg(split_m + base_slot + sp);
        if (ms == -INFINITY) continue;
        const float ls = __ldg(split_l + base_slot + sp);
        if (ls <= 0.0f) continue;
        const float w = tensa_exp2f(ms - g_m);
        g_l = fmaf(w, ls, g_l);
        const float* src_o = split_o + (base_slot + sp) * hd;
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                acc[r] = fmaf(w, __ldg(src_o + d), acc[r]);
            }
        }
    }

    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        if (d < hd) {
            out[out_base + d] = f32_to_bf16(acc[r] * inv_l);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 4-Warp Split-KV Paged GQA Decode Attention (FP8 E4M3 KV)
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(128, 4) paged_gqa_decode_fp8(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const uchar* k_pool,
    const uchar* v_pool,
    const float* k_scales,
    const float* v_scales,
    const uint* block_tables,
    const uint* query_seq_idx,
    const uint* query_kv_len,
    bf16_t* out,
    const PagedGqaDecodeParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint qh = tgid.x;
    const uint qi = tgid.y;
    const uint lane = thread_index_in_simdgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    if (qh >= p.n_heads || qi >= p.num_queries) return;

    const uint hd = p.head_dim;
    const ulong q_base = (static_cast<ulong>(qi) * p.n_heads + qh) * hd;
    const uint kv_len = __ldg(query_kv_len + qi);
    if (kv_len == 0u) {
        if (sg == 0u) {
#pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                uint d = lane + r * 32u;
                if (d < hd) {
                    out[q_base + d] = f32_to_bf16(0.0f);
                }
            }
        }
        return;
    }

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint kvh = qh / gqa;
    const uint seq_idx = __ldg(query_seq_idx + qi);
    const uint* btab = block_tables + static_cast<ulong>(seq_idx) * p.max_blocks_per_seq;

    float q_reg[8];
    float acc[8];
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        q_reg[r] = (d < hd) ? bf16_to_f32(__ldg(q + q_base + d)) : 0.0f;
        acc[r] = 0.0f;
    }

    const float scale_log2e = p.scale * 1.4426950408889634f;
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint t = sg; t < kv_len; t += 4u) {
        const uint blk_idx = t / p.block_size;
        const uint off = t - blk_idx * p.block_size;
        const uint phys_blk = __ldg(btab + blk_idx);
        const ulong scale_idx =
            (static_cast<ulong>(phys_blk) * p.n_kv_heads + kvh) * p.block_size + off;
        const ulong kv_base = scale_idx * static_cast<ulong>(hd);
        const float k_sc = __ldg(k_scales + scale_idx);
        const float v_sc = __ldg(v_scales + scale_idx);

        float dot = 0.0f;
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                const float kv =
                    tensa_paged_infer_detail::e4m3_to_f32(__ldg(k_pool + kv_base + d)) * k_sc;
                dot = fmaf(q_reg[r], kv, dot);
            }
        }
        const float score = simd_sum(dot) * scale_log2e;
        const float m_new = fmaxf(m_val, score);
        const float alpha = (m_val == -INFINITY) ? 0.0f : tensa_exp2f(m_val - m_new);
        const float beta = tensa_exp2f(score - m_new);
        l_val = fmaf(l_val, alpha, beta);
        m_val = m_new;
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                const float vv =
                    tensa_paged_infer_detail::e4m3_to_f32(__ldg(v_pool + kv_base + d)) * v_sc;
                acc[r] = fmaf(acc[r], alpha, beta * vv);
            }
        }
    }

    __shared__ float sg_m[4];
    __shared__ float sg_l[4];
    __shared__ float sg_o[4][256];

    if (lane == 0u) {
        sg_m[sg] = m_val;
        sg_l[sg] = l_val;
    }
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        if (d < hd) {
            sg_o[sg][d] = acc[r];
        }
    }
    __syncthreads();

    if (sg == 0u) {
        const float g_m = fmaxf(fmaxf(sg_m[0], sg_m[1]), fmaxf(sg_m[2], sg_m[3]));
        const float w0 = (sg_m[0] == -INFINITY) ? 0.0f : tensa_exp2f(sg_m[0] - g_m);
        const float w1 = (sg_m[1] == -INFINITY) ? 0.0f : tensa_exp2f(sg_m[1] - g_m);
        const float w2 = (sg_m[2] == -INFINITY) ? 0.0f : tensa_exp2f(sg_m[2] - g_m);
        const float w3 = (sg_m[3] == -INFINITY) ? 0.0f : tensa_exp2f(sg_m[3] - g_m);
        const float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                const float v_out =
                    (w0 * sg_o[0][d] + w1 * sg_o[1][d] + w2 * sg_o[2][d] + w3 * sg_o[3][d])
                    * inv_l;
                out[q_base + d] = f32_to_bf16(v_out);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Gather Rows (BF16)
// ---------------------------------------------------------------------------

TENSA_KERNEL paged_gather_rows_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    const uint* row_indices,
    bf16_t* dst,
    const GatherRowsParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.cols || r >= p.out_rows) return;
    const uint src_row = __ldg(row_indices + r);
    if (src_row >= p.total_rows) return;
    dst[static_cast<ulong>(r) * p.cols + c] =
        __ldg(src + static_cast<ulong>(src_row) * p.cols + c);
}

// ---------------------------------------------------------------------------
// 6. Two-Stage Batched GPU Argmax & Philox Gumbel-Max (BF16 -> [B] u32)
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(256, 2) paged_argmax_rows_stage1_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* logits,
    float* partial_vals,
    uint* partial_idxs,
    const ArgmaxRowsParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint block = tgid.x;
    const uint row_idx = tgid.y;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    if (block >= p.num_blocks || row_idx >= p.rows) return;

    const bf16_t* row = logits + static_cast<ulong>(row_idx) * p.vocab_size;
    const uint stride = p.num_blocks * 256u;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = block * 256u + tid; i < p.vocab_size; i += stride) {
        const float v =
            tensa_paged_infer_detail::apply_softcap(bf16_to_f32(__ldg(row + i)), p.softcap);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

#pragma unroll
    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        const float ov = simd_shuffle_down(best_v, offset);
        const uint oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sg_v[8];
    __shared__ uint sg_i[8];
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    __syncthreads();

    if (sg == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (uint offset = 4u; offset > 0u; offset >>= 1) {
            const float ov = simd_shuffle_down(v, offset);
            const uint oi = simd_shuffle_down(idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            const ulong out_off = static_cast<ulong>(row_idx) * p.num_blocks + block;
            partial_vals[out_off] = v;
            partial_idxs[out_off] = idx;
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 2) paged_gumbel_max_rows_stage1_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* logits,
    float* partial_vals,
    uint* partial_idxs,
    const GumbelMaxRowsParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint block = tgid.x;
    const uint row_idx = tgid.y;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    if (block >= p.num_blocks || row_idx >= p.rows) return;

    const bf16_t* row = logits + static_cast<ulong>(row_idx) * p.vocab_size;
    const uint stride = p.num_blocks * 256u;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    const uint k0 = p.seed_lo ^ (row_idx * 0x9E3779B1u);
    const uint k1 = p.seed_hi ^ (p.step * 0x85EBCA77u);

    for (uint i = block * 256u + tid; i < p.vocab_size; i += stride) {
        const float z =
            tensa_paged_infer_detail::apply_softcap(bf16_to_f32(__ldg(row + i)), p.softcap)
            * p.inv_temp;
        const uint r =
            tensa_paged_infer_detail::philox_u32(i, row_idx ^ (p.step << 16), k0, k1);
        const float u = (static_cast<float>(r >> 8) + 0.5f) * 5.960464477539063e-8f;
        const float gumbel = -logf(-logf(fmaxf(u, 1e-7f)));
        const float v = z + gumbel;
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

#pragma unroll
    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        const float ov = simd_shuffle_down(best_v, offset);
        const uint oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sg_v[8];
    __shared__ uint sg_i[8];
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    __syncthreads();

    if (sg == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (uint offset = 4u; offset > 0u; offset >>= 1) {
            const float ov = simd_shuffle_down(v, offset);
            const uint oi = simd_shuffle_down(idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            const ulong out_off = static_cast<ulong>(row_idx) * p.num_blocks + block;
            partial_vals[out_off] = v;
            partial_idxs[out_off] = idx;
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 2) paged_argmax_rows_stage2_f32(
    TENSA_GRID_PARAM,
    const float* partial_vals,
    const uint* partial_idxs,
    uint* out_ids,
    const ArgmaxRowsParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint row_idx = tgid.y;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    if (row_idx >= p.rows) return;

    const ulong base = static_cast<ulong>(row_idx) * p.num_blocks;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint b = tid; b < p.num_blocks; b += 256u) {
        const float v = __ldg(partial_vals + base + b);
        const uint idx = __ldg(partial_idxs + base + b);
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

#pragma unroll
    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        const float ov = simd_shuffle_down(best_v, offset);
        const uint oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sg_v[8];
    __shared__ uint sg_i[8];
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    __syncthreads();

    if (sg == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (uint offset = 4u; offset > 0u; offset >>= 1) {
            const float ov = simd_shuffle_down(v, offset);
            const uint oi = simd_shuffle_down(idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            out_ids[row_idx] = (idx == 0xFFFFFFFFu) ? 0u : idx;
        }
    }
}
