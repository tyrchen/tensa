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

struct PagedGqaPrefillParams {
    uint q_offset;
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint seq_idx;
    uint max_blocks_per_seq;
    uint block_size;
    float scale;
};

struct PagedQkvNormRopeScatterParams {
    uint num_tokens;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint block_size;
    uint has_q_norm;
    uint has_k_norm;
    uint write_k_rot;
    float eps;
    uint _pad;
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

    if (p.head_dim == 128u) {
        const uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_src + src_base) + lane);
        const uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_src + src_base) + lane);
        const float kf0 = bf16_to_f32(static_cast<ushort>(kv.x & 0xFFFFu));
        const float kf1 = bf16_to_f32(static_cast<ushort>(kv.x >> 16));
        const float kf2 = bf16_to_f32(static_cast<ushort>(kv.y & 0xFFFFu));
        const float kf3 = bf16_to_f32(static_cast<ushort>(kv.y >> 16));
        const float vf0 = bf16_to_f32(static_cast<ushort>(vv.x & 0xFFFFu));
        const float vf1 = bf16_to_f32(static_cast<ushort>(vv.x >> 16));
        const float vf2 = bf16_to_f32(static_cast<ushort>(vv.y & 0xFFFFu));
        const float vf3 = bf16_to_f32(static_cast<ushort>(vv.y >> 16));

        float k_max = fmaxf(0.0f, fmaxf(fmaxf(fabsf(kf0), fabsf(kf1)), fmaxf(fabsf(kf2), fabsf(kf3))));
        float v_max = fmaxf(0.0f, fmaxf(fmaxf(fabsf(vf0), fabsf(vf1)), fmaxf(fabsf(vf2), fabsf(vf3))));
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
        const uint k_pack =
            static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(kf0 * k_inv))
            | (static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(kf1 * k_inv)) << 8)
            | (static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(kf2 * k_inv)) << 16)
            | (static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(kf3 * k_inv)) << 24);
        const uint v_pack =
            static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(vf0 * v_inv))
            | (static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(vf1 * v_inv)) << 8)
            | (static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(vf2 * v_inv)) << 16)
            | (static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(vf3 * v_inv)) << 24);
        reinterpret_cast<uint*>(k_pool + dst_base)[lane] = k_pack;
        reinterpret_cast<uint*>(v_pool + dst_base)[lane] = v_pack;
        return;
    }

    if (p.head_dim == 64u) {
        const uint kv = __ldg(reinterpret_cast<const uint*>(k_src + src_base) + lane);
        const uint vv = __ldg(reinterpret_cast<const uint*>(v_src + src_base) + lane);
        const float kf0 = bf16_to_f32(static_cast<ushort>(kv & 0xFFFFu));
        const float kf1 = bf16_to_f32(static_cast<ushort>(kv >> 16));
        const float vf0 = bf16_to_f32(static_cast<ushort>(vv & 0xFFFFu));
        const float vf1 = bf16_to_f32(static_cast<ushort>(vv >> 16));

        float k_max = fmaxf(0.0f, fmaxf(fabsf(kf0), fabsf(kf1)));
        float v_max = fmaxf(0.0f, fmaxf(fabsf(vf0), fabsf(vf1)));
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
        const ushort k_pack = static_cast<ushort>(
            static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(kf0 * k_inv))
            | (static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(kf1 * k_inv)) << 8)
        );
        const ushort v_pack = static_cast<ushort>(
            static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(vf0 * v_inv))
            | (static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(vf1 * v_inv)) << 8)
        );
        reinterpret_cast<ushort*>(k_pool + dst_base)[lane] = k_pack;
        reinterpret_cast<ushort*>(v_pool + dst_base)[lane] = v_pack;
        return;
    }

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

        if (block_size == 16u) {
            const uint first_blk = t_start >> 4;
            const uint last_blk = (t_end > 0u) ? ((t_end - 1u) >> 4) : 0u;
            for (uint blk_idx = first_blk; blk_idx <= last_blk && t_start < t_end; ++blk_idx) {
                const uint phys_blk = __ldg(btab + blk_idx);
                const ulong blk_base =
                    (static_cast<ulong>(phys_blk) * n_kv_heads + kvh) * 16ull * 128ull;
                const uint b_start = blk_idx << 4;
                const uint b_end = b_start + 16u;
                if (b_start >= t_start && b_end <= t_end) {
                    const uint off0 = sg;
#pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const ulong kv_base = blk_base + static_cast<ulong>(off0 + s * 4u) * 128ull;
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
                } else {
                    const uint lo = max(b_start, t_start);
                    const uint hi = min(b_end, t_end);
                    const uint rem = (lo - t_start) & 3u;
                    const uint first_off = (sg >= rem) ? (sg - rem) : (sg + 4u - rem);
                    for (uint t = lo + first_off; t < hi; t += 4u) {
                        const ulong kv_base = blk_base + static_cast<ulong>(t - b_start) * 128ull;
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
                }
            }
        } else {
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
        }
    } else if (hd == 64u) {
        const uint qv = __ldg(reinterpret_cast<const uint*>(q_ptr) + lane);
        q_reg[0] = bf16_to_f32(qv & 0xFFFFu);
        q_reg[1] = bf16_to_f32(qv >> 16);

        for (uint t = t_start + sg; t < t_end; t += 4u) {
            const uint blk_idx = (block_size == 16u) ? (t >> 4) : (t / block_size);
            const uint off = (block_size == 16u) ? (t & 15u) : (t - blk_idx * block_size);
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
            const uint blk_idx = (block_size == 16u) ? (t >> 4) : (t / block_size);
            const uint off = (block_size == 16u) ? (t & 15u) : (t - blk_idx * block_size);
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
        if (hd == 128u) {
            const uint d0 = lane * 4u;
            const ushort o0 = f32_to_bf16(
                (w0 * sg_o[0][d0 + 0u] + w1 * sg_o[1][d0 + 0u]
                 + w2 * sg_o[2][d0 + 0u] + w3 * sg_o[3][d0 + 0u])
                * inv_l
            );
            const ushort o1 = f32_to_bf16(
                (w0 * sg_o[0][d0 + 1u] + w1 * sg_o[1][d0 + 1u]
                 + w2 * sg_o[2][d0 + 1u] + w3 * sg_o[3][d0 + 1u])
                * inv_l
            );
            const ushort o2 = f32_to_bf16(
                (w0 * sg_o[0][d0 + 2u] + w1 * sg_o[1][d0 + 2u]
                 + w2 * sg_o[2][d0 + 2u] + w3 * sg_o[3][d0 + 2u])
                * inv_l
            );
            const ushort o3 = f32_to_bf16(
                (w0 * sg_o[0][d0 + 3u] + w1 * sg_o[1][d0 + 3u]
                 + w2 * sg_o[2][d0 + 3u] + w3 * sg_o[3][d0 + 3u])
                * inv_l
            );
            reinterpret_cast<uint2*>(out + q_base)[lane] = make_uint2(
                tensa_pack_bf16x2(o0, o1),
                tensa_pack_bf16x2(o2, o3)
            );
        } else if (hd == 64u) {
            const uint d0 = lane * 2u;
            const ushort o0 = f32_to_bf16(
                (w0 * sg_o[0][d0 + 0u] + w1 * sg_o[1][d0 + 0u]
                 + w2 * sg_o[2][d0 + 0u] + w3 * sg_o[3][d0 + 0u])
                * inv_l
            );
            const ushort o1 = f32_to_bf16(
                (w0 * sg_o[0][d0 + 1u] + w1 * sg_o[1][d0 + 1u]
                 + w2 * sg_o[2][d0 + 1u] + w3 * sg_o[3][d0 + 1u])
                * inv_l
            );
            reinterpret_cast<uint*>(out + q_base)[lane] = tensa_pack_bf16x2(o0, o1);
        } else {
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
// 4. 4-Warp Vectorized & Split-KV Paged GQA Decode Attention (FP8 E4M3 KV)
// ---------------------------------------------------------------------------

namespace tensa_paged_infer_detail {

static __device__ __forceinline__ void paged_gqa_scan_range_fp8(
    const bf16_t* __restrict__ q_ptr,
    const uchar* __restrict__ k_pool,
    const uchar* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const uint* __restrict__ btab,
    const float* __restrict__ e4m3_lut,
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
        q_reg[0] = bf16_to_f32(static_cast<ushort>(qv.x & 0xFFFFu));
        q_reg[1] = bf16_to_f32(static_cast<ushort>(qv.x >> 16));
        q_reg[2] = bf16_to_f32(static_cast<ushort>(qv.y & 0xFFFFu));
        q_reg[3] = bf16_to_f32(static_cast<ushort>(qv.y >> 16));

        if (block_size == 16u) {
            const uint first_blk = t_start >> 4;
            const uint last_blk = (t_end > 0u) ? ((t_end - 1u) >> 4) : 0u;
            for (uint blk_idx = first_blk; blk_idx <= last_blk && t_start < t_end; ++blk_idx) {
                const uint phys_blk = __ldg(btab + blk_idx);
                const ulong blk_scale_base =
                    (static_cast<ulong>(phys_blk) * n_kv_heads + kvh) * 16ull;
                const uint b_start = blk_idx << 4;
                const uint b_end = b_start + 16u;
                if (b_start >= t_start && b_end <= t_end) {
                    const uint off0 = sg;
#pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const ulong scale_idx = blk_scale_base + static_cast<ulong>(off0 + s * 4u);
                        const ulong kv_base = scale_idx * 128ull;
                        const float k_sc = __ldg(k_scales + scale_idx);
                        const float v_sc = __ldg(v_scales + scale_idx);
                        const uint kb = __ldg(reinterpret_cast<const uint*>(k_pool + kv_base) + lane);
                        const uint vb = __ldg(reinterpret_cast<const uint*>(v_pool + kv_base) + lane);

                        float dot = fmaf(q_reg[0], e4m3_lut[kb & 0xFFu], 0.0f);
                        dot = fmaf(q_reg[1], e4m3_lut[(kb >> 8) & 0xFFu], dot);
                        dot = fmaf(q_reg[2], e4m3_lut[(kb >> 16) & 0xFFu], dot);
                        dot = fmaf(q_reg[3], e4m3_lut[kb >> 24], dot);

                        const float score = simd_sum(dot) * (k_sc * scale_log2e);
                        const float m_new = fmaxf(m_val, score);
                        const float alpha = (m_val == -INFINITY) ? 0.0f : tensa_exp2f(m_val - m_new);
                        const float beta = tensa_exp2f(score - m_new);
                        l_val = fmaf(l_val, alpha, beta);
                        m_val = m_new;

                        const float bv = beta * v_sc;
                        acc[0] = fmaf(acc[0], alpha, bv * e4m3_lut[vb & 0xFFu]);
                        acc[1] = fmaf(acc[1], alpha, bv * e4m3_lut[(vb >> 8) & 0xFFu]);
                        acc[2] = fmaf(acc[2], alpha, bv * e4m3_lut[(vb >> 16) & 0xFFu]);
                        acc[3] = fmaf(acc[3], alpha, bv * e4m3_lut[vb >> 24]);
                    }
                } else {
                    const uint lo = max(b_start, t_start);
                    const uint hi = min(b_end, t_end);
                    const uint rem = (lo - t_start) & 3u;
                    const uint first_off = (sg >= rem) ? (sg - rem) : (sg + 4u - rem);
                    for (uint t = lo + first_off; t < hi; t += 4u) {
                        const ulong scale_idx = blk_scale_base + static_cast<ulong>(t - b_start);
                        const ulong kv_base = scale_idx * 128ull;
                        const float k_sc = __ldg(k_scales + scale_idx);
                        const float v_sc = __ldg(v_scales + scale_idx);
                        const uint kb = __ldg(reinterpret_cast<const uint*>(k_pool + kv_base) + lane);
                        const uint vb = __ldg(reinterpret_cast<const uint*>(v_pool + kv_base) + lane);

                        float dot = fmaf(q_reg[0], e4m3_lut[kb & 0xFFu], 0.0f);
                        dot = fmaf(q_reg[1], e4m3_lut[(kb >> 8) & 0xFFu], dot);
                        dot = fmaf(q_reg[2], e4m3_lut[(kb >> 16) & 0xFFu], dot);
                        dot = fmaf(q_reg[3], e4m3_lut[kb >> 24], dot);

                        const float score = simd_sum(dot) * (k_sc * scale_log2e);
                        const float m_new = fmaxf(m_val, score);
                        const float alpha = (m_val == -INFINITY) ? 0.0f : tensa_exp2f(m_val - m_new);
                        const float beta = tensa_exp2f(score - m_new);
                        l_val = fmaf(l_val, alpha, beta);
                        m_val = m_new;

                        const float bv = beta * v_sc;
                        acc[0] = fmaf(acc[0], alpha, bv * e4m3_lut[vb & 0xFFu]);
                        acc[1] = fmaf(acc[1], alpha, bv * e4m3_lut[(vb >> 8) & 0xFFu]);
                        acc[2] = fmaf(acc[2], alpha, bv * e4m3_lut[(vb >> 16) & 0xFFu]);
                        acc[3] = fmaf(acc[3], alpha, bv * e4m3_lut[vb >> 24]);
                    }
                }
            }
        } else {
            for (uint t = t_start + sg; t < t_end; t += 4u) {
                const uint blk_idx = t / block_size;
                const uint off = t - blk_idx * block_size;
                const uint phys_blk = __ldg(btab + blk_idx);
                const ulong scale_idx =
                    (static_cast<ulong>(phys_blk) * n_kv_heads + kvh) * block_size + off;
                const ulong kv_base = scale_idx * 128ull;
                const float k_sc = __ldg(k_scales + scale_idx);
                const float v_sc = __ldg(v_scales + scale_idx);

                const uint kb = __ldg(reinterpret_cast<const uint*>(k_pool + kv_base) + lane);
                const uint vb = __ldg(reinterpret_cast<const uint*>(v_pool + kv_base) + lane);

                float dot = fmaf(q_reg[0], e4m3_lut[kb & 0xFFu], 0.0f);
                dot = fmaf(q_reg[1], e4m3_lut[(kb >> 8) & 0xFFu], dot);
                dot = fmaf(q_reg[2], e4m3_lut[(kb >> 16) & 0xFFu], dot);
                dot = fmaf(q_reg[3], e4m3_lut[kb >> 24], dot);

                const float score = simd_sum(dot) * (k_sc * scale_log2e);
                const float m_new = fmaxf(m_val, score);
                const float alpha = (m_val == -INFINITY) ? 0.0f : tensa_exp2f(m_val - m_new);
                const float beta = tensa_exp2f(score - m_new);
                l_val = fmaf(l_val, alpha, beta);
                m_val = m_new;

                const float bv = beta * v_sc;
                acc[0] = fmaf(acc[0], alpha, bv * e4m3_lut[vb & 0xFFu]);
                acc[1] = fmaf(acc[1], alpha, bv * e4m3_lut[(vb >> 8) & 0xFFu]);
                acc[2] = fmaf(acc[2], alpha, bv * e4m3_lut[(vb >> 16) & 0xFFu]);
                acc[3] = fmaf(acc[3], alpha, bv * e4m3_lut[vb >> 24]);
            }
        }
    } else if (hd == 64u) {
        const uint qv = __ldg(reinterpret_cast<const uint*>(q_ptr) + lane);
        q_reg[0] = bf16_to_f32(static_cast<ushort>(qv & 0xFFFFu));
        q_reg[1] = bf16_to_f32(static_cast<ushort>(qv >> 16));

        for (uint t = t_start + sg; t < t_end; t += 4u) {
            const uint blk_idx = (block_size == 16u) ? (t >> 4) : (t / block_size);
            const uint off = (block_size == 16u) ? (t & 15u) : (t - blk_idx * block_size);
            const uint phys_blk = __ldg(btab + blk_idx);
            const ulong scale_idx =
                (static_cast<ulong>(phys_blk) * n_kv_heads + kvh) * block_size + off;
            const ulong kv_base = scale_idx * 64ull;
            const float k_sc = __ldg(k_scales + scale_idx);
            const float v_sc = __ldg(v_scales + scale_idx);

            const ushort kb = __ldg(reinterpret_cast<const ushort*>(k_pool + kv_base) + lane);
            const ushort vb = __ldg(reinterpret_cast<const ushort*>(v_pool + kv_base) + lane);

            float dot = fmaf(q_reg[0], e4m3_lut[kb & 0xFFu], 0.0f);
            dot = fmaf(q_reg[1], e4m3_lut[kb >> 8], dot);

            const float score = simd_sum(dot) * (k_sc * scale_log2e);
            const float m_new = fmaxf(m_val, score);
            const float alpha = (m_val == -INFINITY) ? 0.0f : tensa_exp2f(m_val - m_new);
            const float beta = tensa_exp2f(score - m_new);
            l_val = fmaf(l_val, alpha, beta);
            m_val = m_new;

            const float bv = beta * v_sc;
            acc[0] = fmaf(acc[0], alpha, bv * e4m3_lut[vb & 0xFFu]);
            acc[1] = fmaf(acc[1], alpha, bv * e4m3_lut[vb >> 8]);
        }
    } else {
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            q_reg[r] = (d < hd) ? bf16_to_f32(__ldg(q_ptr + d)) : 0.0f;
        }
        for (uint t = t_start + sg; t < t_end; t += 4u) {
            const uint blk_idx = (block_size == 16u) ? (t >> 4) : (t / block_size);
            const uint off = (block_size == 16u) ? (t & 15u) : (t - blk_idx * block_size);
            const uint phys_blk = __ldg(btab + blk_idx);
            const ulong scale_idx =
                (static_cast<ulong>(phys_blk) * n_kv_heads + kvh) * block_size + off;
            const ulong kv_base = scale_idx * static_cast<ulong>(hd);
            const float k_sc = __ldg(k_scales + scale_idx);
            const float v_sc = __ldg(v_scales + scale_idx);

            float dot = 0.0f;
#pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                uint d = lane + r * 32u;
                if (d < hd) {
                    dot = fmaf(q_reg[r], e4m3_lut[__ldg(k_pool + kv_base + d)], dot);
                }
            }
            const float score = simd_sum(dot) * (k_sc * scale_log2e);
            const float m_new = fmaxf(m_val, score);
            const float alpha = (m_val == -INFINITY) ? 0.0f : tensa_exp2f(m_val - m_new);
            const float beta = tensa_exp2f(score - m_new);
            l_val = fmaf(l_val, alpha, beta);
            m_val = m_new;
            const float bv = beta * v_sc;
#pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                uint d = lane + r * 32u;
                if (d < hd) {
                    acc[r] = fmaf(acc[r], alpha, bv * e4m3_lut[__ldg(v_pool + kv_base + d)]);
                }
            }
        }
    }

    out_m = m_val;
    out_l = l_val;
}

}  // namespace tensa_paged_infer_detail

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

    __shared__ float e4m3_lut[256];
    const uint tid = thread_index_in_threadgroup();
    e4m3_lut[tid] = tensa_paged_infer_detail::e4m3_to_f32(static_cast<uchar>(tid));
    e4m3_lut[tid + 128u] = tensa_paged_infer_detail::e4m3_to_f32(static_cast<uchar>(tid + 128u));
    __syncthreads();

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint kvh = qh / gqa;
    const uint seq_idx = __ldg(query_seq_idx + qi);
    const uint* btab = block_tables + static_cast<ulong>(seq_idx) * p.max_blocks_per_seq;
    const float scale_log2e = p.scale * 1.4426950408889634f;

    float m_val, l_val;
    float acc[8];
    tensa_paged_infer_detail::paged_gqa_scan_range_fp8(
        q + q_base, k_pool, v_pool, k_scales, v_scales, btab, e4m3_lut,
        kvh, p.n_kv_heads, hd, p.block_size, scale_log2e, 0u, kv_len,
        lane, sg, m_val, l_val, acc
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
        if (hd == 128u) {
            const uint d0 = lane * 4u;
            const ushort o0 = f32_to_bf16(
                (w0 * sg_o[0][d0 + 0u] + w1 * sg_o[1][d0 + 0u]
                 + w2 * sg_o[2][d0 + 0u] + w3 * sg_o[3][d0 + 0u])
                * inv_l
            );
            const ushort o1 = f32_to_bf16(
                (w0 * sg_o[0][d0 + 1u] + w1 * sg_o[1][d0 + 1u]
                 + w2 * sg_o[2][d0 + 1u] + w3 * sg_o[3][d0 + 1u])
                * inv_l
            );
            const ushort o2 = f32_to_bf16(
                (w0 * sg_o[0][d0 + 2u] + w1 * sg_o[1][d0 + 2u]
                 + w2 * sg_o[2][d0 + 2u] + w3 * sg_o[3][d0 + 2u])
                * inv_l
            );
            const ushort o3 = f32_to_bf16(
                (w0 * sg_o[0][d0 + 3u] + w1 * sg_o[1][d0 + 3u]
                 + w2 * sg_o[2][d0 + 3u] + w3 * sg_o[3][d0 + 3u])
                * inv_l
            );
            reinterpret_cast<uint2*>(out + q_base)[lane] = make_uint2(
                tensa_pack_bf16x2(o0, o1),
                tensa_pack_bf16x2(o2, o3)
            );
        } else if (hd == 64u) {
            const uint d0 = lane * 2u;
            const ushort o0 = f32_to_bf16(
                (w0 * sg_o[0][d0 + 0u] + w1 * sg_o[1][d0 + 0u]
                 + w2 * sg_o[2][d0 + 0u] + w3 * sg_o[3][d0 + 0u])
                * inv_l
            );
            const ushort o1 = f32_to_bf16(
                (w0 * sg_o[0][d0 + 1u] + w1 * sg_o[1][d0 + 1u]
                 + w2 * sg_o[2][d0 + 1u] + w3 * sg_o[3][d0 + 1u])
                * inv_l
            );
            reinterpret_cast<uint*>(out + q_base)[lane] = tensa_pack_bf16x2(o0, o1);
        } else {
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
}

TENSA_KERNEL_BOUNDS(128, 4) paged_gqa_decode_splitkv_pass1_fp8(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const uchar* k_pool,
    const uchar* v_pool,
    const float* k_scales,
    const float* v_scales,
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

    __shared__ float e4m3_lut[256];
    const uint tid = thread_index_in_threadgroup();
    e4m3_lut[tid] = tensa_paged_infer_detail::e4m3_to_f32(static_cast<uchar>(tid));
    e4m3_lut[tid + 128u] = tensa_paged_infer_detail::e4m3_to_f32(static_cast<uchar>(tid + 128u));
    __syncthreads();

    const ulong q_base = (static_cast<ulong>(qi) * p.n_heads + qh) * hd;
    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint kvh = qh / gqa;
    const uint seq_idx = __ldg(query_seq_idx + qi);
    const uint* btab = block_tables + static_cast<ulong>(seq_idx) * p.max_blocks_per_seq;
    const float scale_log2e = p.scale * 1.4426950408889634f;

    float m_val, l_val;
    float acc[8];
    tensa_paged_infer_detail::paged_gqa_scan_range_fp8(
        q + q_base, k_pool, v_pool, k_scales, v_scales, btab, e4m3_lut,
        kvh, p.n_kv_heads, hd, p.block_size, scale_log2e, t_start, t_end,
        lane, sg, m_val, l_val, acc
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
    if (p.softcap <= 0.0f && (p.vocab_size & 7u) == 0u
        && ((reinterpret_cast<size_t>(row) & 15u) == 0u)) {
        const uint vocab8 = p.vocab_size >> 3;
        const uint4* row8 = reinterpret_cast<const uint4*>(row);
        for (uint g = block * 256u + tid; g < vocab8; g += stride) {
            const uint4 vec = __ldg(row8 + g);
            const uint base_i = g << 3;
            const uint words[4] = {vec.x, vec.y, vec.z, vec.w};
#pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const float v0 = bf16_to_f32(static_cast<ushort>(words[k] & 0xFFFFu));
                const uint i0 = base_i + (k << 1);
                if (v0 > best_v || (v0 == best_v && i0 < best_i)) {
                    best_v = v0;
                    best_i = i0;
                }
                const float v1 = bf16_to_f32(static_cast<ushort>(words[k] >> 16));
                const uint i1 = i0 + 1u;
                if (v1 > best_v || (v1 == best_v && i1 < best_i)) {
                    best_v = v1;
                    best_i = i1;
                }
            }
        }
    } else {
        for (uint i = block * 256u + tid; i < p.vocab_size; i += stride) {
            const float v =
                tensa_paged_infer_detail::apply_softcap(bf16_to_f32(__ldg(row + i)), p.softcap);
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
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

// ---------------------------------------------------------------------------
// 7. Fused Q/K Optional RMSNorm + RoPE + Paged BF16 KV Scatter
//    Grid: (n_heads + n_kv_heads, num_tokens, 1), Block: (32, 1, 1)
//    Replaces 5 launches (q_norm + k_norm + rope(q) + rope(k) + paged_kv_scatter_bf16)
//    and 3 barriers with 1 warp-synchronous kernel (`clade:RES-312` Wave 3A).
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(32, 8) paged_qkv_norm_rope_scatter_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q_raw,
    const bf16_t* __restrict__ k_raw,
    const bf16_t* __restrict__ v_src,
    const bf16_t* __restrict__ q_norm_w,
    const bf16_t* __restrict__ k_norm_w,
    const uint* __restrict__ pos_ids,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const uint* __restrict__ slot_mapping,
    bf16_t* __restrict__ q_rot_out,
    bf16_t* __restrict__ k_rot_out,
    bf16_t* __restrict__ k_pool,
    bf16_t* __restrict__ v_pool,
    const PagedQkvNormRopeScatterParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint h_global = tgid.x;
    const uint tok = tgid.y;
    const uint lane = thread_index_in_simdgroup();
    if (h_global >= p.n_heads + p.n_kv_heads || tok >= p.num_tokens) return;

    const bool is_q = (h_global < p.n_heads);
    const uint hd = p.head_dim;
    const uint half_d = hd >> 1;
    const uint pos = __ldg(pos_ids + tok);
    const float* cos_row = cos_tbl + static_cast<ulong>(pos) * half_d;
    const float* sin_row = sin_tbl + static_cast<ulong>(pos) * half_d;

    const uint head_idx = is_q ? h_global : (h_global - p.n_heads);
    const ulong base = is_q
        ? (static_cast<ulong>(tok) * p.n_heads + head_idx) * hd
        : (static_cast<ulong>(tok) * p.n_kv_heads + head_idx) * hd;
    const bf16_t* src_row = (is_q ? q_raw : k_raw) + base;
    const bool do_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);
    const bf16_t* norm_w = is_q ? q_norm_w : k_norm_w;

    if (hd == 128u) {
        const uint lo_raw = __ldg(reinterpret_cast<const uint*>(src_row) + lane);
        const uint hi_raw = __ldg(reinterpret_cast<const uint*>(src_row + 64u) + lane);
        float x0_a = bf16_to_f32(static_cast<ushort>(lo_raw & 0xFFFFu));
        float x0_b = bf16_to_f32(static_cast<ushort>(lo_raw >> 16));
        float x1_a = bf16_to_f32(static_cast<ushort>(hi_raw & 0xFFFFu));
        float x1_b = bf16_to_f32(static_cast<ushort>(hi_raw >> 16));

        if (do_norm) {
            const float sq = fmaf(x0_a, x0_a, fmaf(x0_b, x0_b, fmaf(x1_a, x1_a, x1_b * x1_b)));
            const float inv_rms = rsqrtf(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
            const uint w_lo = __ldg(reinterpret_cast<const uint*>(norm_w) + lane);
            const uint w_hi = __ldg(reinterpret_cast<const uint*>(norm_w + 64u) + lane);
            x0_a = bf16_to_f32(static_cast<ushort>(w_lo & 0xFFFFu)) * (x0_a * inv_rms);
            x0_b = bf16_to_f32(static_cast<ushort>(w_lo >> 16)) * (x0_b * inv_rms);
            x1_a = bf16_to_f32(static_cast<ushort>(w_hi & 0xFFFFu)) * (x1_a * inv_rms);
            x1_b = bf16_to_f32(static_cast<ushort>(w_hi >> 16)) * (x1_b * inv_rms);
        }

        const float2 cv = __ldg(reinterpret_cast<const float2*>(cos_row) + lane);
        const float2 sv = __ldg(reinterpret_cast<const float2*>(sin_row) + lane);
        const uint r_lo = tensa_pack_bf16x2(
            f32_to_bf16(fmaf(x0_a, cv.x, -x1_a * sv.x)),
            f32_to_bf16(fmaf(x0_b, cv.y, -x1_b * sv.y))
        );
        const uint r_hi = tensa_pack_bf16x2(
            f32_to_bf16(fmaf(x1_a, cv.x, x0_a * sv.x)),
            f32_to_bf16(fmaf(x1_b, cv.y, x0_b * sv.y))
        );

        if (is_q) {
            reinterpret_cast<uint*>(q_rot_out + base)[lane] = r_lo;
            reinterpret_cast<uint*>(q_rot_out + base + 64u)[lane] = r_hi;
        } else {
            if (p.write_k_rot != 0u) {
                reinterpret_cast<uint*>(k_rot_out + base)[lane] = r_lo;
                reinterpret_cast<uint*>(k_rot_out + base + 64u)[lane] = r_hi;
            }
            const uint slot = __ldg(slot_mapping + tok);
            if (slot != 0xFFFFFFFFu) {
                const uint blk = (p.block_size == 16u) ? (slot >> 4) : (slot / p.block_size);
                const uint off = (p.block_size == 16u) ? (slot & 15u) : (slot - blk * p.block_size);
                const ulong dst_base =
                    (((static_cast<ulong>(blk) * p.n_kv_heads + head_idx) * p.block_size) + off)
                    * 128ull;
                reinterpret_cast<uint*>(k_pool + dst_base)[lane] = r_lo;
                reinterpret_cast<uint*>(k_pool + dst_base + 64u)[lane] = r_hi;
                reinterpret_cast<uint*>(v_pool + dst_base)[lane] =
                    __ldg(reinterpret_cast<const uint*>(v_src + base) + lane);
                reinterpret_cast<uint*>(v_pool + dst_base + 64u)[lane] =
                    __ldg(reinterpret_cast<const uint*>(v_src + base + 64u) + lane);
            }
        }
        return;
    }

    // General path for any even head_dim <= 256 (including head_dim == 64 and 256).
    float x0[4];
    float x1[4];
    float sq = 0.0f;
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = lane + r * 32u;
        if (i < half_d) {
            x0[r] = bf16_to_f32(__ldg(src_row + i));
            x1[r] = bf16_to_f32(__ldg(src_row + half_d + i));
            sq = fmaf(x0[r], x0[r], fmaf(x1[r], x1[r], sq));
        } else {
            x0[r] = 0.0f;
            x1[r] = 0.0f;
        }
    }
    if (do_norm) {
        const float inv_rms = rsqrtf(simd_sum(sq) / static_cast<float>(hd) + p.eps);
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint i = lane + r * 32u;
            if (i < half_d) {
                x0[r] = bf16_to_f32(__ldg(norm_w + i)) * (x0[r] * inv_rms);
                x1[r] = bf16_to_f32(__ldg(norm_w + half_d + i)) * (x1[r] * inv_rms);
            }
        }
    }

    const uint slot = is_q ? 0xFFFFFFFFu : __ldg(slot_mapping + tok);
    ulong dst_base = 0ull;
    if (!is_q && slot != 0xFFFFFFFFu) {
        const uint blk = (p.block_size == 16u) ? (slot >> 4) : (slot / p.block_size);
        const uint off = (p.block_size == 16u) ? (slot & 15u) : (slot - blk * p.block_size);
        dst_base =
            (((static_cast<ulong>(blk) * p.n_kv_heads + head_idx) * p.block_size) + off)
            * static_cast<ulong>(hd);
    }

#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = lane + r * 32u;
        if (i < half_d) {
            const float c = __ldg(cos_row + i);
            const float s = __ldg(sin_row + i);
            const bf16_t r0 = f32_to_bf16(fmaf(x0[r], c, -x1[r] * s));
            const bf16_t r1 = f32_to_bf16(fmaf(x1[r], c, x0[r] * s));
            if (is_q) {
                q_rot_out[base + i] = r0;
                q_rot_out[base + half_d + i] = r1;
            } else {
                if (p.write_k_rot != 0u) {
                    k_rot_out[base + i] = r0;
                    k_rot_out[base + half_d + i] = r1;
                }
                if (slot != 0xFFFFFFFFu) {
                    k_pool[dst_base + i] = r0;
                    k_pool[dst_base + half_d + i] = r1;
                    v_pool[dst_base + i] = __ldg(v_src + base + i);
                    v_pool[dst_base + half_d + i] = __ldg(v_src + base + half_d + i);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7b. Fused Packed-QKV Optional RMSNorm + RoPE + Paged BF16 KV Scatter
//     Grid: (n_heads + n_kv_heads, num_tokens, 1), Block: (32, 1, 1)
//     Reads directly from a single fused QKV GEMM output `[num_tokens, q_dim + 2 * kv_dim]`
//     with row layout `[Q(q_dim) | K(kv_dim) | V(kv_dim)]` (`clade:RES-312` Wave 3B).
//     When `write_k_rot != 0` (cold FA2 prefill), also materializes contiguous `k_rot_out`
//     and `v_out` (`[num_tokens, kv_dim]`) with zero extra copy kernel.
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(32, 8) paged_qkv_packed_norm_rope_scatter_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ qkv_raw,
    const bf16_t* __restrict__ q_norm_w,
    const bf16_t* __restrict__ k_norm_w,
    const uint* __restrict__ pos_ids,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const uint* __restrict__ slot_mapping,
    bf16_t* __restrict__ q_rot_out,
    bf16_t* __restrict__ k_rot_out,
    bf16_t* __restrict__ v_out,
    bf16_t* __restrict__ k_pool,
    bf16_t* __restrict__ v_pool,
    const PagedQkvNormRopeScatterParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint h_global = tgid.x;
    const uint tok = tgid.y;
    const uint lane = thread_index_in_simdgroup();
    if (h_global >= p.n_heads + p.n_kv_heads || tok >= p.num_tokens) return;

    const bool is_q = (h_global < p.n_heads);
    const uint hd = p.head_dim;
    const uint half_d = hd >> 1;
    const uint pos = __ldg(pos_ids + tok);
    const float* cos_row = cos_tbl + static_cast<ulong>(pos) * half_d;
    const float* sin_row = sin_tbl + static_cast<ulong>(pos) * half_d;

    const uint head_idx = is_q ? h_global : (h_global - p.n_heads);
    const ulong q_dim = static_cast<ulong>(p.n_heads) * hd;
    const ulong kv_dim = static_cast<ulong>(p.n_kv_heads) * hd;
    const ulong qkv_stride = q_dim + 2ull * kv_dim;
    const ulong tok_qkv_base = static_cast<ulong>(tok) * qkv_stride;

    const bf16_t* src_row = is_q
        ? (qkv_raw + tok_qkv_base + static_cast<ulong>(head_idx) * hd)
        : (qkv_raw + tok_qkv_base + q_dim + static_cast<ulong>(head_idx) * hd);
    const bf16_t* v_src_row = qkv_raw + tok_qkv_base + q_dim + kv_dim + static_cast<ulong>(head_idx) * hd;
    const ulong out_base = is_q
        ? (static_cast<ulong>(tok) * p.n_heads + head_idx) * hd
        : (static_cast<ulong>(tok) * p.n_kv_heads + head_idx) * hd;
    const bool do_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);
    const bf16_t* norm_w = is_q ? q_norm_w : k_norm_w;

    if (hd == 128u) {
        const uint lo_raw = __ldg(reinterpret_cast<const uint*>(src_row) + lane);
        const uint hi_raw = __ldg(reinterpret_cast<const uint*>(src_row + 64u) + lane);
        float x0_a = bf16_to_f32(static_cast<ushort>(lo_raw & 0xFFFFu));
        float x0_b = bf16_to_f32(static_cast<ushort>(lo_raw >> 16));
        float x1_a = bf16_to_f32(static_cast<ushort>(hi_raw & 0xFFFFu));
        float x1_b = bf16_to_f32(static_cast<ushort>(hi_raw >> 16));

        if (do_norm) {
            const float sq = fmaf(x0_a, x0_a, fmaf(x0_b, x0_b, fmaf(x1_a, x1_a, x1_b * x1_b)));
            const float inv_rms = rsqrtf(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
            const uint w_lo = __ldg(reinterpret_cast<const uint*>(norm_w) + lane);
            const uint w_hi = __ldg(reinterpret_cast<const uint*>(norm_w + 64u) + lane);
            x0_a = bf16_to_f32(static_cast<ushort>(w_lo & 0xFFFFu)) * (x0_a * inv_rms);
            x0_b = bf16_to_f32(static_cast<ushort>(w_lo >> 16)) * (x0_b * inv_rms);
            x1_a = bf16_to_f32(static_cast<ushort>(w_hi & 0xFFFFu)) * (x1_a * inv_rms);
            x1_b = bf16_to_f32(static_cast<ushort>(w_hi >> 16)) * (x1_b * inv_rms);
        }

        const float2 cv = __ldg(reinterpret_cast<const float2*>(cos_row) + lane);
        const float2 sv = __ldg(reinterpret_cast<const float2*>(sin_row) + lane);
        const uint r_lo = tensa_pack_bf16x2(
            f32_to_bf16(fmaf(x0_a, cv.x, -x1_a * sv.x)),
            f32_to_bf16(fmaf(x0_b, cv.y, -x1_b * sv.y))
        );
        const uint r_hi = tensa_pack_bf16x2(
            f32_to_bf16(fmaf(x1_a, cv.x, x0_a * sv.x)),
            f32_to_bf16(fmaf(x1_b, cv.y, x0_b * sv.y))
        );

        if (is_q) {
            reinterpret_cast<uint*>(q_rot_out + out_base)[lane] = r_lo;
            reinterpret_cast<uint*>(q_rot_out + out_base + 64u)[lane] = r_hi;
        } else {
            const uint v_lo = __ldg(reinterpret_cast<const uint*>(v_src_row) + lane);
            const uint v_hi = __ldg(reinterpret_cast<const uint*>(v_src_row + 64u) + lane);
            if (p.write_k_rot != 0u) {
                reinterpret_cast<uint*>(k_rot_out + out_base)[lane] = r_lo;
                reinterpret_cast<uint*>(k_rot_out + out_base + 64u)[lane] = r_hi;
                reinterpret_cast<uint*>(v_out + out_base)[lane] = v_lo;
                reinterpret_cast<uint*>(v_out + out_base + 64u)[lane] = v_hi;
            }
            const uint slot = __ldg(slot_mapping + tok);
            if (slot != 0xFFFFFFFFu) {
                const uint blk = (p.block_size == 16u) ? (slot >> 4) : (slot / p.block_size);
                const uint off = (p.block_size == 16u) ? (slot & 15u) : (slot - blk * p.block_size);
                const ulong dst_base =
                    (((static_cast<ulong>(blk) * p.n_kv_heads + head_idx) * p.block_size) + off)
                    * 128ull;
                reinterpret_cast<uint*>(k_pool + dst_base)[lane] = r_lo;
                reinterpret_cast<uint*>(k_pool + dst_base + 64u)[lane] = r_hi;
                reinterpret_cast<uint*>(v_pool + dst_base)[lane] = v_lo;
                reinterpret_cast<uint*>(v_pool + dst_base + 64u)[lane] = v_hi;
            }
        }
        return;
    }

    float x0[4];
    float x1[4];
    float sq = 0.0f;
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = lane + r * 32u;
        if (i < half_d) {
            x0[r] = bf16_to_f32(__ldg(src_row + i));
            x1[r] = bf16_to_f32(__ldg(src_row + half_d + i));
            sq = fmaf(x0[r], x0[r], fmaf(x1[r], x1[r], sq));
        } else {
            x0[r] = 0.0f;
            x1[r] = 0.0f;
        }
    }
    if (do_norm) {
        const float inv_rms = rsqrtf(simd_sum(sq) / static_cast<float>(hd) + p.eps);
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint i = lane + r * 32u;
            if (i < half_d) {
                x0[r] = bf16_to_f32(__ldg(norm_w + i)) * (x0[r] * inv_rms);
                x1[r] = bf16_to_f32(__ldg(norm_w + half_d + i)) * (x1[r] * inv_rms);
            }
        }
    }

    const uint slot = is_q ? 0xFFFFFFFFu : __ldg(slot_mapping + tok);
    ulong dst_base = 0ull;
    if (!is_q && slot != 0xFFFFFFFFu) {
        const uint blk = (p.block_size == 16u) ? (slot >> 4) : (slot / p.block_size);
        const uint off = (p.block_size == 16u) ? (slot & 15u) : (slot - blk * p.block_size);
        dst_base =
            (((static_cast<ulong>(blk) * p.n_kv_heads + head_idx) * p.block_size) + off)
            * static_cast<ulong>(hd);
    }

#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = lane + r * 32u;
        if (i < half_d) {
            const float c = __ldg(cos_row + i);
            const float s = __ldg(sin_row + i);
            const bf16_t r0 = f32_to_bf16(fmaf(x0[r], c, -x1[r] * s));
            const bf16_t r1 = f32_to_bf16(fmaf(x1[r], c, x0[r] * s));
            if (is_q) {
                q_rot_out[out_base + i] = r0;
                q_rot_out[out_base + half_d + i] = r1;
            } else {
                const bf16_t v0 = __ldg(v_src_row + i);
                const bf16_t v1 = __ldg(v_src_row + half_d + i);
                if (p.write_k_rot != 0u) {
                    k_rot_out[out_base + i] = r0;
                    k_rot_out[out_base + half_d + i] = r1;
                    v_out[out_base + i] = v0;
                    v_out[out_base + half_d + i] = v1;
                }
                if (slot != 0xFFFFFFFFu) {
                    k_pool[dst_base + i] = r0;
                    k_pool[dst_base + half_d + i] = r1;
                    v_pool[dst_base + i] = v0;
                    v_pool[dst_base + half_d + i] = v1;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7c. Fused Packed-QKV Optional RMSNorm + RoPE + FP8 E4M3 Paged KV Scatter
//     Grid: (n_heads + n_kv_heads, num_tokens, 1), Block: (32, 1, 1)
//     Replaces 3 separate Q/K/V GEMMs + 2 norms + 2 RoPEs + FP8 scatter with 1 fused QKV GEMM
//     + 1 fused warp-synchronous kernel (saving 168 launches/step on 28-layer Qwen3 FP8 KV!).
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(32, 8) paged_qkv_packed_norm_rope_scatter_fp8(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ qkv_raw,
    const bf16_t* __restrict__ q_norm_w,
    const bf16_t* __restrict__ k_norm_w,
    const uint* __restrict__ pos_ids,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const uint* __restrict__ slot_mapping,
    bf16_t* __restrict__ q_rot_out,
    bf16_t* __restrict__ k_rot_out,
    bf16_t* __restrict__ v_out,
    uchar* __restrict__ k_pool,
    uchar* __restrict__ v_pool,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const PagedQkvNormRopeScatterParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint h_global = tgid.x;
    const uint tok = tgid.y;
    const uint lane = thread_index_in_simdgroup();
    if (h_global >= p.n_heads + p.n_kv_heads || tok >= p.num_tokens) return;

    const bool is_q = (h_global < p.n_heads);
    const uint hd = p.head_dim;
    const uint half_d = hd >> 1;
    const uint pos = __ldg(pos_ids + tok);
    const float* cos_row = cos_tbl + static_cast<ulong>(pos) * half_d;
    const float* sin_row = sin_tbl + static_cast<ulong>(pos) * half_d;

    const uint head_idx = is_q ? h_global : (h_global - p.n_heads);
    const ulong q_dim = static_cast<ulong>(p.n_heads) * hd;
    const ulong kv_dim = static_cast<ulong>(p.n_kv_heads) * hd;
    const ulong qkv_stride = q_dim + 2ull * kv_dim;
    const ulong tok_qkv_base = static_cast<ulong>(tok) * qkv_stride;

    const bf16_t* src_row = is_q
        ? (qkv_raw + tok_qkv_base + static_cast<ulong>(head_idx) * hd)
        : (qkv_raw + tok_qkv_base + q_dim + static_cast<ulong>(head_idx) * hd);
    const bf16_t* v_src_row =
        qkv_raw + tok_qkv_base + q_dim + kv_dim + static_cast<ulong>(head_idx) * hd;
    const ulong out_base = is_q
        ? (static_cast<ulong>(tok) * p.n_heads + head_idx) * hd
        : (static_cast<ulong>(tok) * p.n_kv_heads + head_idx) * hd;
    const bool do_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);
    const bf16_t* norm_w = is_q ? q_norm_w : k_norm_w;

    if (hd == 128u) {
        const uint lo_raw = __ldg(reinterpret_cast<const uint*>(src_row) + lane);
        const uint hi_raw = __ldg(reinterpret_cast<const uint*>(src_row + 64u) + lane);
        float x0_a = bf16_to_f32(static_cast<ushort>(lo_raw & 0xFFFFu));
        float x0_b = bf16_to_f32(static_cast<ushort>(lo_raw >> 16));
        float x1_a = bf16_to_f32(static_cast<ushort>(hi_raw & 0xFFFFu));
        float x1_b = bf16_to_f32(static_cast<ushort>(hi_raw >> 16));

        if (do_norm) {
            const float sq = fmaf(x0_a, x0_a, fmaf(x0_b, x0_b, fmaf(x1_a, x1_a, x1_b * x1_b)));
            const float inv_rms = rsqrtf(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
            const uint w_lo = __ldg(reinterpret_cast<const uint*>(norm_w) + lane);
            const uint w_hi = __ldg(reinterpret_cast<const uint*>(norm_w + 64u) + lane);
            x0_a = bf16_to_f32(static_cast<ushort>(w_lo & 0xFFFFu)) * (x0_a * inv_rms);
            x0_b = bf16_to_f32(static_cast<ushort>(w_lo >> 16)) * (x0_b * inv_rms);
            x1_a = bf16_to_f32(static_cast<ushort>(w_hi & 0xFFFFu)) * (x1_a * inv_rms);
            x1_b = bf16_to_f32(static_cast<ushort>(w_hi >> 16)) * (x1_b * inv_rms);
        }

        const float2 cv = __ldg(reinterpret_cast<const float2*>(cos_row) + lane);
        const float2 sv = __ldg(reinterpret_cast<const float2*>(sin_row) + lane);
        const float r0_a = fmaf(x0_a, cv.x, -x1_a * sv.x);
        const float r0_b = fmaf(x0_b, cv.y, -x1_b * sv.y);
        const float r1_a = fmaf(x1_a, cv.x, x0_a * sv.x);
        const float r1_b = fmaf(x1_b, cv.y, x0_b * sv.y);

        if (is_q) {
            reinterpret_cast<uint*>(q_rot_out + out_base)[lane] =
                tensa_pack_bf16x2(f32_to_bf16(r0_a), f32_to_bf16(r0_b));
            reinterpret_cast<uint*>(q_rot_out + out_base + 64u)[lane] =
                tensa_pack_bf16x2(f32_to_bf16(r1_a), f32_to_bf16(r1_b));
        } else {
            const uint v_lo = __ldg(reinterpret_cast<const uint*>(v_src_row) + lane);
            const uint v_hi = __ldg(reinterpret_cast<const uint*>(v_src_row + 64u) + lane);
            if (p.write_k_rot != 0u) {
                reinterpret_cast<uint*>(k_rot_out + out_base)[lane] =
                    tensa_pack_bf16x2(f32_to_bf16(r0_a), f32_to_bf16(r0_b));
                reinterpret_cast<uint*>(k_rot_out + out_base + 64u)[lane] =
                    tensa_pack_bf16x2(f32_to_bf16(r1_a), f32_to_bf16(r1_b));
                reinterpret_cast<uint*>(v_out + out_base)[lane] = v_lo;
                reinterpret_cast<uint*>(v_out + out_base + 64u)[lane] = v_hi;
            }
            const uint slot = __ldg(slot_mapping + tok);
            if (slot != 0xFFFFFFFFu) {
                const float v0_a = bf16_to_f32(static_cast<ushort>(v_lo & 0xFFFFu));
                const float v0_b = bf16_to_f32(static_cast<ushort>(v_lo >> 16));
                const float v1_a = bf16_to_f32(static_cast<ushort>(v_hi & 0xFFFFu));
                const float v1_b = bf16_to_f32(static_cast<ushort>(v_hi >> 16));

                float k_max = fmaxf(
                    fmaxf(fabsf(r0_a), fabsf(r0_b)),
                    fmaxf(fabsf(r1_a), fabsf(r1_b))
                );
                float v_max = fmaxf(
                    fmaxf(fabsf(v0_a), fabsf(v0_b)),
                    fmaxf(fabsf(v1_a), fabsf(v1_b))
                );
                k_max = simd_max(k_max);
                v_max = simd_max(v_max);

                const float k_sc = fmaxf(k_max / 448.0f, 1e-12f);
                const float v_sc = fmaxf(v_max / 448.0f, 1e-12f);
                const float k_inv = 1.0f / k_sc;
                const float v_inv = 1.0f / v_sc;

                const uint blk = (p.block_size == 16u) ? (slot >> 4) : (slot / p.block_size);
                const uint off = (p.block_size == 16u) ? (slot & 15u) : (slot - blk * p.block_size);
                const ulong scale_idx =
                    (static_cast<ulong>(blk) * p.n_kv_heads + head_idx) * p.block_size + off;
                const ulong dst_base = scale_idx * 128ull;
                if (lane == 0u) {
                    k_scales[scale_idx] = k_sc;
                    v_scales[scale_idx] = v_sc;
                }
                const ushort k_pack_lo = static_cast<ushort>(
                    static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(r0_a * k_inv))
                    | (static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(r0_b * k_inv)) << 8)
                );
                const ushort k_pack_hi = static_cast<ushort>(
                    static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(r1_a * k_inv))
                    | (static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(r1_b * k_inv)) << 8)
                );
                const ushort v_pack_lo = static_cast<ushort>(
                    static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(v0_a * v_inv))
                    | (static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(v0_b * v_inv)) << 8)
                );
                const ushort v_pack_hi = static_cast<ushort>(
                    static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(v1_a * v_inv))
                    | (static_cast<uint>(tensa_paged_infer_detail::f32_to_e4m3(v1_b * v_inv)) << 8)
                );
                reinterpret_cast<ushort*>(k_pool + dst_base)[lane] = k_pack_lo;
                reinterpret_cast<ushort*>(k_pool + dst_base + 64u)[lane] = k_pack_hi;
                reinterpret_cast<ushort*>(v_pool + dst_base)[lane] = v_pack_lo;
                reinterpret_cast<ushort*>(v_pool + dst_base + 64u)[lane] = v_pack_hi;
            }
        }
        return;
    }

    float x0[4];
    float x1[4];
    float sq = 0.0f;
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = lane + r * 32u;
        if (i < half_d) {
            x0[r] = bf16_to_f32(__ldg(src_row + i));
            x1[r] = bf16_to_f32(__ldg(src_row + half_d + i));
            sq = fmaf(x0[r], x0[r], fmaf(x1[r], x1[r], sq));
        } else {
            x0[r] = 0.0f;
            x1[r] = 0.0f;
        }
    }
    if (do_norm) {
        const float inv_rms = rsqrtf(simd_sum(sq) / static_cast<float>(hd) + p.eps);
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint i = lane + r * 32u;
            if (i < half_d) {
                x0[r] = bf16_to_f32(__ldg(norm_w + i)) * (x0[r] * inv_rms);
                x1[r] = bf16_to_f32(__ldg(norm_w + half_d + i)) * (x1[r] * inv_rms);
            }
        }
    }

    if (is_q) {
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint i = lane + r * 32u;
            if (i < half_d) {
                const float c = __ldg(cos_row + i);
                const float s = __ldg(sin_row + i);
                q_rot_out[out_base + i] = f32_to_bf16(fmaf(x0[r], c, -x1[r] * s));
                q_rot_out[out_base + half_d + i] = f32_to_bf16(fmaf(x1[r], c, x0[r] * s));
            }
        }
        return;
    }

    float r0[4];
    float r1[4];
    float v0[4];
    float v1[4];
    float k_max = 0.0f;
    float v_max = 0.0f;
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = lane + r * 32u;
        if (i < half_d) {
            const float c = __ldg(cos_row + i);
            const float s = __ldg(sin_row + i);
            r0[r] = fmaf(x0[r], c, -x1[r] * s);
            r1[r] = fmaf(x1[r], c, x0[r] * s);
            const bf16_t vb0 = __ldg(v_src_row + i);
            const bf16_t vb1 = __ldg(v_src_row + half_d + i);
            v0[r] = bf16_to_f32(vb0);
            v1[r] = bf16_to_f32(vb1);
            k_max = fmaxf(k_max, fmaxf(fabsf(r0[r]), fabsf(r1[r])));
            v_max = fmaxf(v_max, fmaxf(fabsf(v0[r]), fabsf(v1[r])));
            if (p.write_k_rot != 0u) {
                k_rot_out[out_base + i] = f32_to_bf16(r0[r]);
                k_rot_out[out_base + half_d + i] = f32_to_bf16(r1[r]);
                v_out[out_base + i] = vb0;
                v_out[out_base + half_d + i] = vb1;
            }
        } else {
            r0[r] = 0.0f;
            r1[r] = 0.0f;
            v0[r] = 0.0f;
            v1[r] = 0.0f;
        }
    }

    const uint slot = __ldg(slot_mapping + tok);
    if (slot == 0xFFFFFFFFu) return;

    k_max = simd_max(k_max);
    v_max = simd_max(v_max);
    const float k_sc = fmaxf(k_max / 448.0f, 1e-12f);
    const float v_sc = fmaxf(v_max / 448.0f, 1e-12f);
    const float k_inv = 1.0f / k_sc;
    const float v_inv = 1.0f / v_sc;

    const uint blk = (p.block_size == 16u) ? (slot >> 4) : (slot / p.block_size);
    const uint off = (p.block_size == 16u) ? (slot & 15u) : (slot - blk * p.block_size);
    const ulong scale_idx =
        (static_cast<ulong>(blk) * p.n_kv_heads + head_idx) * p.block_size + off;
    const ulong dst_base = scale_idx * static_cast<ulong>(hd);
    if (lane == 0u) {
        k_scales[scale_idx] = k_sc;
        v_scales[scale_idx] = v_sc;
    }
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint i = lane + r * 32u;
        if (i < half_d) {
            k_pool[dst_base + i] = tensa_paged_infer_detail::f32_to_e4m3(r0[r] * k_inv);
            k_pool[dst_base + half_d + i] = tensa_paged_infer_detail::f32_to_e4m3(r1[r] * k_inv);
            v_pool[dst_base + i] = tensa_paged_infer_detail::f32_to_e4m3(v0[r] * v_inv);
            v_pool[dst_base + half_d + i] = tensa_paged_infer_detail::f32_to_e4m3(v1[r] * v_inv);
        }
    }
}

// ---------------------------------------------------------------------------
// 8. SM80+ BF16 Tensor Core Paged GQA Prefill FA2 (d64 / d128)
//    BQ=64, BK=64, 4 warps = 128 threads, 48 KiB SMEM (`sK + sV[2]`) -> 2 CTAs/SM on
//    SM80/SM89/SM90/SM120, 4-head GQA packing, `cp.async` paged block loads, `ldmatrix.x4`,
//    `mma.m16n8k16.bf16`, and 1-instruction hardware `ex2.approx.ftz.f32` (`clade:RES-312`).
// ---------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
namespace tensa_paged_infer_detail {

template <uint MAX_D>
static __device__ __forceinline__ uint paged_fa2_swz_d(uint r, uint c) {
    if constexpr (MAX_D == 128u) {
        return (r << 7) | (((c >> 3) ^ (r & 7u)) << 3) | (c & 7u);
    } else {
        return (r << 6) | (((c >> 3) ^ (r & 7u)) << 3) | (c & 7u);
    }
}

template <uint ROWS, uint MAX_D, uint THREADS>
static __device__ __forceinline__ void paged_fa2_load_swz_async(
    ushort* smem,
    const bf16_t* __restrict__ pool,
    const uint* __restrict__ btab,
    uint kvh,
    uint n_kv_heads,
    uint block_size,
    uint k0,
    uint k_end,
    uint hd,
    uint tid,
    bool vec8_ok
) {
    constexpr uint D8 = MAX_D >> 3;
    if (vec8_ok) {
        const uint hd8 = hd >> 3;
        for (uint idx = tid; idx < ROWS * D8; idx += THREADS) {
            const uint r = idx / D8;
            const uint c8 = idx - r * D8;
            ushort* dst = smem + paged_fa2_swz_d<MAX_D>(r, c8 << 3);
            const uint gr = k0 + r;
            if (gr < k_end && c8 < hd8) {
                const uint blk_idx = (block_size == 16u) ? (gr >> 4) : (gr / block_size);
                const uint off = (block_size == 16u) ? (gr & 15u) : (gr - blk_idx * block_size);
                const uint phys_blk = __ldg(btab + blk_idx);
                const ulong kv_base =
                    (((static_cast<ulong>(phys_blk) * n_kv_heads + kvh) * block_size) + off)
                    * static_cast<ulong>(hd);
                tensa_cp_async_16(dst, pool + kv_base + (c8 << 3));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        for (uint idx = tid; idx < ROWS * D8; idx += THREADS) {
            const uint r = idx / D8;
            const uint c8 = idx - r * D8;
            const uint c0 = c8 << 3;
            const uint gr = k0 + r;
            ushort* dst = smem + paged_fa2_swz_d<MAX_D>(r, c0);
            if (gr < k_end) {
                const uint blk_idx = (block_size == 16u) ? (gr >> 4) : (gr / block_size);
                const uint off = (block_size == 16u) ? (gr & 15u) : (gr - blk_idx * block_size);
                const uint phys_blk = __ldg(btab + blk_idx);
                const ulong kv_base =
                    (((static_cast<ulong>(phys_blk) * n_kv_heads + kvh) * block_size) + off)
                    * static_cast<ulong>(hd);
                const bf16_t* row = pool + kv_base;
#pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    dst[j] = (c0 + j < hd) ? __ldg(row + c0 + j) : 0u;
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

template <uint MAX_D, uint BK>
static __device__ __forceinline__ void paged_gqa_prefill_fa2_impl(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k_pool,
    const bf16_t* __restrict__ v_pool,
    const uint* __restrict__ block_tables,
    bf16_t* __restrict__ out,
    const PagedGqaPrefillParams p,
    uint3 tgid
) {
    if (p.q_len == 0u || p.kv_len < p.q_len) return;

    constexpr uint BQ = 64u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint N_TILES = BK / 8u;
    constexpr uint K_STEPS = BK / 16u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint heads_per_cta = ((gqa & 3u) == 0u) ? 4u : (((gqa & 1u) == 0u) ? 2u : 1u);
    const uint warps_per_head = 4u / heads_per_cta;
    const uint q_toks_per_cta = BQ / heads_per_cta;
    const uint num_h_groups = p.n_heads / heads_per_cta;
    const uint num_q_blocks = (p.q_len + q_toks_per_cta - 1u) / q_toks_per_cta;
    if (tgid.x >= num_h_groups || tgid.y >= num_q_blocks) return;

    const uint q_start = (num_q_blocks - 1u - tgid.y) * q_toks_per_cta;
    if (q_start >= p.q_len) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_b_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint ldm_b_col = ((lane >> 3) & 1u) * 8u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm4_c8 = (lane >> 4) * 8u;

    const uint local_h = warp_id / warps_per_head;
    const uint q_warp = warp_id - local_h * warps_per_head;
    const uint h = tgid.x * heads_per_cta + local_h;
    const uint kv_h = h / gqa;
    const uint hd = p.head_dim;
    const ulong q_inner = static_cast<ulong>(p.n_heads) * hd;
    const ulong q_head_off = static_cast<ulong>(h) * hd;
    const uint* btab = block_tables + static_cast<ulong>(p.seq_idx) * p.max_blocks_per_seq;
    const float scale_log2e = p.scale * LOG2E;

    const uint wq_base = q_start + q_warp * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;

    uint q_frag[K_D_STEPS][4];
    auto load_q2 = [&](uint gr, uint d) -> uint {
        if (gr >= p.q_len) return 0u;
        const bf16_t* row = q + static_cast<ulong>(p.q_offset + gr) * q_inner + q_head_off;
        if (d + 1u < hd && ((reinterpret_cast<size_t>(row + d) & 3u) == 0u)) {
            return __ldg(reinterpret_cast<const uint*>(row + d));
        }
        const ushort lo = (d < hd) ? __ldg(row + d) : 0u;
        const ushort hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0u;
        return tensa_pack_bf16x2(lo, hi);
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        q_frag[dk][0] = load_q2(gr0, d0);
        q_frag[dk][1] = load_q2(gr1, d0);
        q_frag[dk][2] = load_q2(gr0, d1);
        q_frag[dk][3] = load_q2(gr1, d1);
    }

    __shared__ __align__(16) ushort sK[BK * MAX_D];
    __shared__ __align__(16) ushort sV[2][BK * MAX_D];

    const bool vec8_kv = ((hd & 7u) == 0u)
        && ((reinterpret_cast<size_t>(k_pool) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(v_pool) & 15u) == 0u);

    float o_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const uint q_pos_offset = p.kv_len - p.q_len;
    const uint q_hi = min(p.q_len, q_start + q_toks_per_cta) - 1u;
    const uint k_end = min(p.kv_len, q_pos_offset + q_hi + 1u);
    const uint k_lim0 = min(p.kv_len, q_pos_offset + gr0 + 1u);
    const uint k_lim1 = min(p.kv_len, q_pos_offset + gr1 + 1u);
    const uint n_k_blocks = (k_end + BK - 1u) / BK;

    if (n_k_blocks > 0u) {
        paged_fa2_load_swz_async<BK, MAX_D, 128u>(
            sK, k_pool, btab, kv_h, p.n_kv_heads, p.block_size,
            (n_k_blocks - 1u) * BK, k_end, hd, tid, vec8_kv
        );
        tensa_cp_async_commit();
    }

    for (uint step = 0u; step < n_k_blocks; ++step) {
        const uint kb = n_k_blocks - 1u - step;
        const uint k0 = kb * BK;
        const uint cur_v = step & 1u;
        paged_fa2_load_swz_async<BK, MAX_D, 128u>(
            sV[cur_v], v_pool, btab, kv_h, p.n_kv_heads, p.block_size,
            k0, k_end, hd, tid, vec8_kv
        );
        tensa_cp_async_commit();
        tensa_cp_async_wait<1>();
        __syncthreads();

        float s_acc[N_TILES][4];
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            s_acc[ni][0] = 0.0f;
            s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f;
            s_acc[ni][3] = 0.0f;
        }
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u + ldm_b_col;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ni += 2u) {
                uint bf4[4];
                tensa_ldmatrix_x4(bf4, sK + paged_fa2_swz_d<MAX_D>(ni * 8u + ldm_b_row, k_col));
                const uint b0[2] = {bf4[0], bf4[1]};
                const uint b1[2] = {bf4[2], bf4[3]};
                tensa_mma_m16n8k16_bf16(s_acc[ni], q_frag[dk], b0, s_acc[ni]);
                tensa_mma_m16n8k16_bf16(s_acc[ni + 1u], q_frag[dk], b1, s_acc[ni + 1u]);
            }
        }

        const bool full_causal = (k0 + BK <= k_lim0) && (k0 + BK <= k_lim1);
        float m0_blk = -INFINITY;
        float m1_blk = -INFINITY;
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            if (full_causal) {
                s_acc[ni][0] *= scale_log2e;
                s_acc[ni][1] *= scale_log2e;
                s_acc[ni][2] *= scale_log2e;
                s_acc[ni][3] *= scale_log2e;
            } else {
                const uint c0 = k0 + ni * 8u + tid4 * 2u;
                const uint c1 = c0 + 1u;
                s_acc[ni][0] = (c0 < k_lim0) ? (s_acc[ni][0] * scale_log2e) : -INFINITY;
                s_acc[ni][1] = (c1 < k_lim0) ? (s_acc[ni][1] * scale_log2e) : -INFINITY;
                s_acc[ni][2] = (c0 < k_lim1) ? (s_acc[ni][2] * scale_log2e) : -INFINITY;
                s_acc[ni][3] = (c1 < k_lim1) ? (s_acc[ni][3] * scale_log2e) : -INFINITY;
            }
            m0_blk = fmaxf(m0_blk, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            m1_blk = fmaxf(m1_blk, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 1));
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 2));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 1));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 2));

        constexpr float FA4_RESCALE_TAU = 4.0f;
        const bool rescale0 =
            (m0_blk > -INFINITY) && (m0 == -INFINITY || m0_blk > m0 + FA4_RESCALE_TAU);
        const bool rescale1 =
            (m1_blk > -INFINITY) && (m1 == -INFINITY || m1_blk > m1 + FA4_RESCALE_TAU);
        const float m0_new = rescale0 ? fmaxf(m0, m0_blk) : m0;
        const float m1_new = rescale1 ? fmaxf(m1, m1_blk) : m1;
        const float alpha0 =
            (rescale0 && m0 > -INFINITY && m0_new > -INFINITY) ? tensa_exp2f(m0 - m0_new) : 1.0f;
        const float alpha1 =
            (rescale1 && m1 > -INFINITY && m1_new > -INFINITY) ? tensa_exp2f(m1 - m1_new) : 1.0f;
        if (step > 0u && ((rescale0 && alpha0 < 1.0f) || (rescale1 && alpha1 < 1.0f))) {
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1;
                o_acc[nt][3] *= alpha1;
            }
        }
        if (rescale0 && m0 > -INFINITY) {
            l0 *= alpha0;
        }
        if (rescale1 && m1 > -INFINITY) {
            l1 *= alpha1;
        }

        const float m0_safe = (m0_new > -INFINITY) ? m0_new : 0.0f;
        const float m1_safe = (m1_new > -INFINITY) ? m1_new : 0.0f;
        uint p_frag[K_STEPS][4];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint n0 = kt * 2u;
            const uint n1 = n0 + 1u;
            const float p00 = tensa_exp2f(s_acc[n0][0] - m0_safe);
            const float p01 = tensa_exp2f(s_acc[n0][1] - m0_safe);
            const float p10 = tensa_exp2f(s_acc[n0][2] - m1_safe);
            const float p11 = tensa_exp2f(s_acc[n0][3] - m1_safe);
            const float q00 = tensa_exp2f(s_acc[n1][0] - m0_safe);
            const float q01 = tensa_exp2f(s_acc[n1][1] - m0_safe);
            const float q10 = tensa_exp2f(s_acc[n1][2] - m1_safe);
            const float q11 = tensa_exp2f(s_acc[n1][3] - m1_safe);
            sum0 += (p00 + p01) + (q00 + q01);
            sum1 += (p10 + p11) + (q10 + q11);
            p_frag[kt][0] = tensa_f32x2_to_bf16x2(p00, p01);
            p_frag[kt][1] = tensa_f32x2_to_bf16x2(p10, p11);
            p_frag[kt][2] = tensa_f32x2_to_bf16x2(q00, q01);
            p_frag[kt][3] = tensa_f32x2_to_bf16x2(q10, q11);
        }
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 1);
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 2);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 1);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 2);
        m0 = m0_new;
        m1 = m1_new;
        l0 += sum0;
        l1 += sum1;

        tensa_cp_async_wait<0>();
        __syncthreads();

        if (kb > 0u) {
            paged_fa2_load_swz_async<BK, MAX_D, 128u>(
                sK, k_pool, btab, kv_h, p.n_kv_heads, p.block_size,
                (kb - 1u) * BK, k_end, hd, tid, vec8_kv
            );
            tensa_cp_async_commit();
        }

#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint v_row = kt * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; nt += 2u) {
                uint bf4[4];
                tensa_ldmatrix_x4_trans(
                    bf4, sV[cur_v] + paged_fa2_swz_d<MAX_D>(v_row, nt * 8u + ldm4_c8)
                );
                const uint b0[2] = {bf4[0], bf4[1]};
                const uint b1[2] = {bf4[2], bf4[3]};
                tensa_mma_m16n8k16_bf16(o_acc[nt], p_frag[kt], b0, o_acc[nt]);
                tensa_mma_m16n8k16_bf16(o_acc[nt + 1u], p_frag[kt], b1, o_acc[nt + 1u]);
            }
        }
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < p.q_len) {
            bf16_t* dst = out + static_cast<ulong>(p.q_offset + gr0) * q_inner + q_head_off;
            if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                *reinterpret_cast<uint*>(dst + gd0) =
                    tensa_f32x2_to_bf16x2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
            } else {
                if (gd0 < hd) dst[gd0] = f32_to_bf16(o_acc[nt][0] * inv0);
                if (gd1 < hd) dst[gd1] = f32_to_bf16(o_acc[nt][1] * inv0);
            }
        }
        if (gr1 < p.q_len) {
            bf16_t* dst = out + static_cast<ulong>(p.q_offset + gr1) * q_inner + q_head_off;
            if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                *reinterpret_cast<uint*>(dst + gd0) =
                    tensa_f32x2_to_bf16x2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
            } else {
                if (gd0 < hd) dst[gd0] = f32_to_bf16(o_acc[nt][2] * inv1);
                if (gd1 < hd) dst[gd1] = f32_to_bf16(o_acc[nt][3] * inv1);
            }
        }
    }
}

template <uint ROWS, uint MAX_D, uint THREADS>
static __device__ __forceinline__ void paged_fa2_load_swz_fp8(
    ushort* smem,
    const uchar* __restrict__ pool,
    const float* __restrict__ scales,
    const uint* __restrict__ btab,
    const float* __restrict__ e4m3_lut,
    uint kvh,
    uint n_kv_heads,
    uint block_size,
    uint k0,
    uint k_end,
    uint hd,
    uint tid,
    bool vec8_ok
) {
    constexpr uint D8 = MAX_D >> 3;
    if (vec8_ok) {
        const uint hd8 = hd >> 3;
        for (uint idx = tid; idx < ROWS * D8; idx += THREADS) {
            const uint r = idx / D8;
            const uint c8 = idx - r * D8;
            ushort* dst = smem + paged_fa2_swz_d<MAX_D>(r, c8 << 3);
            const uint gr = k0 + r;
            if (gr < k_end && c8 < hd8) {
                const uint blk_idx = (block_size == 16u) ? (gr >> 4) : (gr / block_size);
                const uint off = (block_size == 16u) ? (gr & 15u) : (gr - blk_idx * block_size);
                const uint phys_blk = __ldg(btab + blk_idx);
                const ulong scale_idx =
                    (static_cast<ulong>(phys_blk) * n_kv_heads + kvh) * block_size + off;
                const ulong kv_base = scale_idx * static_cast<ulong>(hd);
                const float sc = __ldg(scales + scale_idx);
                const uint2 raw =
                    __ldg(reinterpret_cast<const uint2*>(pool + kv_base) + c8);
                const uint p0 = tensa_f32x2_to_bf16x2(
                    e4m3_lut[raw.x & 0xFFu] * sc,
                    e4m3_lut[(raw.x >> 8) & 0xFFu] * sc
                );
                const uint p1 = tensa_f32x2_to_bf16x2(
                    e4m3_lut[(raw.x >> 16) & 0xFFu] * sc,
                    e4m3_lut[raw.x >> 24] * sc
                );
                const uint p2 = tensa_f32x2_to_bf16x2(
                    e4m3_lut[raw.y & 0xFFu] * sc,
                    e4m3_lut[(raw.y >> 8) & 0xFFu] * sc
                );
                const uint p3 = tensa_f32x2_to_bf16x2(
                    e4m3_lut[(raw.y >> 16) & 0xFFu] * sc,
                    e4m3_lut[raw.y >> 24] * sc
                );
                *reinterpret_cast<uint4*>(dst) = make_uint4(p0, p1, p2, p3);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    } else {
        for (uint idx = tid; idx < ROWS * D8; idx += THREADS) {
            const uint r = idx / D8;
            const uint c8 = idx - r * D8;
            const uint c0 = c8 << 3;
            const uint gr = k0 + r;
            ushort* dst = smem + paged_fa2_swz_d<MAX_D>(r, c0);
            if (gr < k_end) {
                const uint blk_idx = (block_size == 16u) ? (gr >> 4) : (gr / block_size);
                const uint off = (block_size == 16u) ? (gr & 15u) : (gr - blk_idx * block_size);
                const uint phys_blk = __ldg(btab + blk_idx);
                const ulong scale_idx =
                    (static_cast<ulong>(phys_blk) * n_kv_heads + kvh) * block_size + off;
                const ulong kv_base = scale_idx * static_cast<ulong>(hd);
                const float sc = __ldg(scales + scale_idx);
                const uchar* row = pool + kv_base;
#pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    dst[j] = (c0 + j < hd)
                        ? f32_to_bf16(e4m3_lut[__ldg(row + c0 + j)] * sc)
                        : 0u;
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

template <uint MAX_D, uint BK>
static __device__ __forceinline__ void paged_gqa_prefill_fa2_fp8_impl(
    const bf16_t* __restrict__ q,
    const uchar* __restrict__ k_pool,
    const uchar* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const uint* __restrict__ block_tables,
    bf16_t* __restrict__ out,
    const PagedGqaPrefillParams p,
    uint3 tgid
) {
    if (p.q_len == 0u || p.kv_len < p.q_len) return;

    constexpr uint BQ = 64u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint N_TILES = BK / 8u;
    constexpr uint K_STEPS = BK / 16u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint heads_per_cta = ((gqa & 3u) == 0u) ? 4u : (((gqa & 1u) == 0u) ? 2u : 1u);
    const uint warps_per_head = 4u / heads_per_cta;
    const uint q_toks_per_cta = BQ / heads_per_cta;
    const uint num_h_groups = p.n_heads / heads_per_cta;
    const uint num_q_blocks = (p.q_len + q_toks_per_cta - 1u) / q_toks_per_cta;
    if (tgid.x >= num_h_groups || tgid.y >= num_q_blocks) return;

    const uint q_start = (num_q_blocks - 1u - tgid.y) * q_toks_per_cta;
    if (q_start >= p.q_len) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_b_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint ldm_b_col = ((lane >> 3) & 1u) * 8u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm4_c8 = (lane >> 4) * 8u;

    const uint local_h = warp_id / warps_per_head;
    const uint q_warp = warp_id - local_h * warps_per_head;
    const uint h = tgid.x * heads_per_cta + local_h;
    const uint kv_h = h / gqa;
    const uint hd = p.head_dim;
    const ulong q_inner = static_cast<ulong>(p.n_heads) * hd;
    const ulong q_head_off = static_cast<ulong>(h) * hd;
    const uint* btab = block_tables + static_cast<ulong>(p.seq_idx) * p.max_blocks_per_seq;
    const float scale_log2e = p.scale * LOG2E;

    const uint wq_base = q_start + q_warp * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;

    uint q_frag[K_D_STEPS][4];
    auto load_q2 = [&](uint gr, uint d) -> uint {
        if (gr >= p.q_len) return 0u;
        const bf16_t* row = q + static_cast<ulong>(p.q_offset + gr) * q_inner + q_head_off;
        if (d + 1u < hd && ((reinterpret_cast<size_t>(row + d) & 3u) == 0u)) {
            return __ldg(reinterpret_cast<const uint*>(row + d));
        }
        const ushort lo = (d < hd) ? __ldg(row + d) : 0u;
        const ushort hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0u;
        return tensa_pack_bf16x2(lo, hi);
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        q_frag[dk][0] = load_q2(gr0, d0);
        q_frag[dk][1] = load_q2(gr1, d0);
        q_frag[dk][2] = load_q2(gr0, d1);
        q_frag[dk][3] = load_q2(gr1, d1);
    }

    // 33 KiB total SMEM for MAX_D=128 (16 KiB sK + 16 KiB sV + 1 KiB E4M3 LUT) <= 48 KiB limit.
    __shared__ __align__(16) ushort sK[BK * MAX_D];
    __shared__ __align__(16) ushort sV[BK * MAX_D];
    __shared__ float e4m3_lut[256];
    e4m3_lut[tid] = tensa_paged_infer_detail::e4m3_to_f32(static_cast<uchar>(tid));
    e4m3_lut[tid + 128u] = tensa_paged_infer_detail::e4m3_to_f32(static_cast<uchar>(tid + 128u));
    __syncthreads();

    const bool vec8_kv = ((hd & 7u) == 0u)
        && ((reinterpret_cast<size_t>(k_pool) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(v_pool) & 7u) == 0u);

    float o_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const uint q_pos_offset = p.kv_len - p.q_len;
    const uint q_hi = min(p.q_len, q_start + q_toks_per_cta) - 1u;
    const uint k_end = min(p.kv_len, q_pos_offset + q_hi + 1u);
    const uint k_lim0 = min(p.kv_len, q_pos_offset + gr0 + 1u);
    const uint k_lim1 = min(p.kv_len, q_pos_offset + gr1 + 1u);
    const uint n_k_blocks = (k_end + BK - 1u) / BK;

    for (uint step = 0u; step < n_k_blocks; ++step) {
        const uint kb = n_k_blocks - 1u - step;
        const uint k0 = kb * BK;
        paged_fa2_load_swz_fp8<BK, MAX_D, 128u>(
            sK, k_pool, k_scales, btab, e4m3_lut, kv_h, p.n_kv_heads, p.block_size,
            k0, k_end, hd, tid, vec8_kv
        );
        paged_fa2_load_swz_fp8<BK, MAX_D, 128u>(
            sV, v_pool, v_scales, btab, e4m3_lut, kv_h, p.n_kv_heads, p.block_size,
            k0, k_end, hd, tid, vec8_kv
        );
        __syncthreads();

        float s_acc[N_TILES][4];
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            s_acc[ni][0] = 0.0f;
            s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f;
            s_acc[ni][3] = 0.0f;
        }
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u + ldm_b_col;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ni += 2u) {
                uint bf4[4];
                tensa_ldmatrix_x4(bf4, sK + paged_fa2_swz_d<MAX_D>(ni * 8u + ldm_b_row, k_col));
                const uint b0[2] = {bf4[0], bf4[1]};
                const uint b1[2] = {bf4[2], bf4[3]};
                tensa_mma_m16n8k16_bf16(s_acc[ni], q_frag[dk], b0, s_acc[ni]);
                tensa_mma_m16n8k16_bf16(s_acc[ni + 1u], q_frag[dk], b1, s_acc[ni + 1u]);
            }
        }

        const bool full_causal = (k0 + BK <= k_lim0) && (k0 + BK <= k_lim1);
        float m0_blk = -INFINITY;
        float m1_blk = -INFINITY;
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            if (full_causal) {
                s_acc[ni][0] *= scale_log2e;
                s_acc[ni][1] *= scale_log2e;
                s_acc[ni][2] *= scale_log2e;
                s_acc[ni][3] *= scale_log2e;
            } else {
                const uint c0 = k0 + ni * 8u + tid4 * 2u;
                const uint c1 = c0 + 1u;
                s_acc[ni][0] = (c0 < k_lim0) ? (s_acc[ni][0] * scale_log2e) : -INFINITY;
                s_acc[ni][1] = (c1 < k_lim0) ? (s_acc[ni][1] * scale_log2e) : -INFINITY;
                s_acc[ni][2] = (c0 < k_lim1) ? (s_acc[ni][2] * scale_log2e) : -INFINITY;
                s_acc[ni][3] = (c1 < k_lim1) ? (s_acc[ni][3] * scale_log2e) : -INFINITY;
            }
            m0_blk = fmaxf(m0_blk, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            m1_blk = fmaxf(m1_blk, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 1));
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 2));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 1));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 2));

        constexpr float FA4_RESCALE_TAU = 4.0f;
        const bool rescale0 =
            (m0_blk > -INFINITY) && (m0 == -INFINITY || m0_blk > m0 + FA4_RESCALE_TAU);
        const bool rescale1 =
            (m1_blk > -INFINITY) && (m1 == -INFINITY || m1_blk > m1 + FA4_RESCALE_TAU);
        const float m0_new = rescale0 ? fmaxf(m0, m0_blk) : m0;
        const float m1_new = rescale1 ? fmaxf(m1, m1_blk) : m1;
        const float alpha0 =
            (rescale0 && m0 > -INFINITY && m0_new > -INFINITY) ? tensa_exp2f(m0 - m0_new) : 1.0f;
        const float alpha1 =
            (rescale1 && m1 > -INFINITY && m1_new > -INFINITY) ? tensa_exp2f(m1 - m1_new) : 1.0f;
        if (step > 0u && ((rescale0 && alpha0 < 1.0f) || (rescale1 && alpha1 < 1.0f))) {
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1;
                o_acc[nt][3] *= alpha1;
            }
        }
        if (rescale0 && m0 > -INFINITY) {
            l0 *= alpha0;
        }
        if (rescale1 && m1 > -INFINITY) {
            l1 *= alpha1;
        }

        const float m0_safe = (m0_new > -INFINITY) ? m0_new : 0.0f;
        const float m1_safe = (m1_new > -INFINITY) ? m1_new : 0.0f;
        uint p_frag[K_STEPS][4];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint n0 = kt * 2u;
            const uint n1 = n0 + 1u;
            const float p00 = tensa_exp2f(s_acc[n0][0] - m0_safe);
            const float p01 = tensa_exp2f(s_acc[n0][1] - m0_safe);
            const float p10 = tensa_exp2f(s_acc[n0][2] - m1_safe);
            const float p11 = tensa_exp2f(s_acc[n0][3] - m1_safe);
            const float q00 = tensa_exp2f(s_acc[n1][0] - m0_safe);
            const float q01 = tensa_exp2f(s_acc[n1][1] - m0_safe);
            const float q10 = tensa_exp2f(s_acc[n1][2] - m1_safe);
            const float q11 = tensa_exp2f(s_acc[n1][3] - m1_safe);
            sum0 += (p00 + p01) + (q00 + q01);
            sum1 += (p10 + p11) + (q10 + q11);
            p_frag[kt][0] = tensa_f32x2_to_bf16x2(p00, p01);
            p_frag[kt][1] = tensa_f32x2_to_bf16x2(p10, p11);
            p_frag[kt][2] = tensa_f32x2_to_bf16x2(q00, q01);
            p_frag[kt][3] = tensa_f32x2_to_bf16x2(q10, q11);
        }
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 1);
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 2);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 1);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 2);
        m0 = m0_new;
        m1 = m1_new;
        l0 += sum0;
        l1 += sum1;

#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint v_row = kt * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; nt += 2u) {
                uint bf4[4];
                tensa_ldmatrix_x4_trans(
                    bf4, sV + paged_fa2_swz_d<MAX_D>(v_row, nt * 8u + ldm4_c8)
                );
                const uint b0[2] = {bf4[0], bf4[1]};
                const uint b1[2] = {bf4[2], bf4[3]};
                tensa_mma_m16n8k16_bf16(o_acc[nt], p_frag[kt], b0, o_acc[nt]);
                tensa_mma_m16n8k16_bf16(o_acc[nt + 1u], p_frag[kt], b1, o_acc[nt + 1u]);
            }
        }
        if (step + 1u < n_k_blocks) {
            __syncthreads();
        }
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < p.q_len) {
            bf16_t* dst = out + static_cast<ulong>(p.q_offset + gr0) * q_inner + q_head_off;
            if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                *reinterpret_cast<uint*>(dst + gd0) =
                    tensa_f32x2_to_bf16x2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
            } else {
                if (gd0 < hd) dst[gd0] = f32_to_bf16(o_acc[nt][0] * inv0);
                if (gd1 < hd) dst[gd1] = f32_to_bf16(o_acc[nt][1] * inv0);
            }
        }
        if (gr1 < p.q_len) {
            bf16_t* dst = out + static_cast<ulong>(p.q_offset + gr1) * q_inner + q_head_off;
            if (gd1 < hd && ((reinterpret_cast<size_t>(dst + gd0) & 3u) == 0u)) {
                *reinterpret_cast<uint*>(dst + gd0) =
                    tensa_f32x2_to_bf16x2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
            } else {
                if (gd0 < hd) dst[gd0] = f32_to_bf16(o_acc[nt][2] * inv1);
                if (gd1 < hd) dst[gd1] = f32_to_bf16(o_acc[nt][3] * inv1);
            }
        }
    }
}

}  // namespace tensa_paged_infer_detail
#endif

TENSA_KERNEL_BOUNDS(128, 4) paged_gqa_prefill_fa2_d64_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k_pool,
    const bf16_t* __restrict__ v_pool,
    const uint* __restrict__ block_tables,
    bf16_t* __restrict__ out,
    const PagedGqaPrefillParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    tensa_paged_infer_detail::paged_gqa_prefill_fa2_impl<64u, 64u>(
        q, k_pool, v_pool, block_tables, out, p, threadgroup_position_in_grid()
    );
#else
    (void)q; (void)k_pool; (void)v_pool; (void)block_tables; (void)out; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) paged_gqa_prefill_fa2_d128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k_pool,
    const bf16_t* __restrict__ v_pool,
    const uint* __restrict__ block_tables,
    bf16_t* __restrict__ out,
    const PagedGqaPrefillParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    tensa_paged_infer_detail::paged_gqa_prefill_fa2_impl<128u, 64u>(
        q, k_pool, v_pool, block_tables, out, p, threadgroup_position_in_grid()
    );
#else
    (void)q; (void)k_pool; (void)v_pool; (void)block_tables; (void)out; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) paged_gqa_prefill_fa2_d64_fp8(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const uchar* __restrict__ k_pool,
    const uchar* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const uint* __restrict__ block_tables,
    bf16_t* __restrict__ out,
    const PagedGqaPrefillParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    tensa_paged_infer_detail::paged_gqa_prefill_fa2_fp8_impl<64u, 64u>(
        q, k_pool, v_pool, k_scales, v_scales, block_tables, out, p,
        threadgroup_position_in_grid()
    );
#else
    (void)q; (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales;
    (void)block_tables; (void)out; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) paged_gqa_prefill_fa2_d128_fp8(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const uchar* __restrict__ k_pool,
    const uchar* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const uint* __restrict__ block_tables,
    bf16_t* __restrict__ out,
    const PagedGqaPrefillParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    tensa_paged_infer_detail::paged_gqa_prefill_fa2_fp8_impl<128u, 64u>(
        q, k_pool, v_pool, k_scales, v_scales, block_tables, out, p,
        threadgroup_position_in_grid()
    );
#else
    (void)q; (void)k_pool; (void)v_pool; (void)k_scales; (void)v_scales;
    (void)block_tables; (void)out; (void)p;
#endif
}
