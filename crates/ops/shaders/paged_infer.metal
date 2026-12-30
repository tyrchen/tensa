// Generic paged-KV continuous-batching inference kernels for Apple Metal 2/3/4
// (`clade:RFC-172`, `clade:DES-581`, 1:1 parity with `cuda/paged_infer.cu`).

#include "tensa_bf16_compat.h"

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

static inline uchar paged_inf_f32_to_e4m3(float val) {
    uint u = as_type<uint>(val);
    uint sign = (u >> 24) & 0x80u;
    uint abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return uchar(sign | 0x7Fu);
    }
    float a = fabs(val);
    if (a >= 448.0f) {
        return uchar(sign | 0x7Eu);
    }
    if (a < 0.001953125f) {
        uint m = uint(rint(a * 512.0f));
        if (m >= 8u) return uchar(sign | 0x08u);
        return uchar(sign | (m & 0x07u));
    }
    int exp_unbiased = int((abs_u >> 23) & 0xFFu) - 127;
    int e_biased = exp_unbiased + 7;
    if (e_biased <= 0) {
        uint m = uint(rint(a * 512.0f));
        if (m >= 8u) return uchar(sign | 0x08u);
        return uchar(sign | (m & 0x07u));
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
        return uchar(sign | 0x7Eu);
    }
    return uchar(sign | (uint(e_biased) << 3) | (m3 & 0x07u));
}

static inline float paged_inf_e4m3_to_f32(uchar bits) {
    uint sign = (uint(bits) & 0x80u) << 24;
    uint exp = (uint(bits) >> 3) & 0x0Fu;
    uint mant = uint(bits) & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) {
            return as_type<float>(sign);
        }
        float v = float(mant) * 0.001953125f;
        return (sign != 0u) ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return as_type<float>(sign | 0x7FC00000u);
    }
    uint f_exp = (exp + 120u) << 23;
    uint f_mant = mant << 20;
    return as_type<float>(sign | f_exp | f_mant);
}

static inline float paged_inf_apply_softcap(float x, float softcap) {
    if (softcap > 0.0f) {
        return softcap * tanh(x / softcap);
    }
    return x;
}

static inline uint paged_inf_philox_u32(uint c0, uint c1, uint k0, uint k1) {
    uint x0 = c0;
    uint x1 = c1;
    uint x2 = 0u;
    uint x3 = 0u;
    uint key0 = k0;
    uint key1 = k1;
    for (uint round = 0u; round < 10u; ++round) {
        ulong p0 = ulong(0xD2511F53u) * ulong(x0);
        ulong p1 = ulong(0xCD9E8D57u) * ulong(x2);
        uint hi0 = uint(p0 >> 32);
        uint lo0 = uint(p0);
        uint hi1 = uint(p1 >> 32);
        uint lo1 = uint(p1);
        x0 = hi1 ^ x1 ^ key0;
        x1 = lo1;
        x2 = hi0 ^ x3 ^ key1;
        x3 = lo0;
        key0 += 0x9E3779B9u;
        key1 += 0xBB67AE85u;
    }
    return x0;
}

// ---------------------------------------------------------------------------
// 1. Paged KV Scatter (BF16)
//    Pool layout: [num_blocks, n_kv_heads, block_size, head_dim]
//    Grid: (n_kv_heads, num_tokens, 1) threadgroups, 32 threads/TG.
// ---------------------------------------------------------------------------

kernel void paged_kv_scatter_bf16(
    device const bf16_t* k_src [[buffer(0)]],
    device const bf16_t* v_src [[buffer(1)]],
    device const uint* slot_mapping [[buffer(2)]],
    device bf16_t* k_pool [[buffer(3)]],
    device bf16_t* v_pool [[buffer(4)]],
    constant PagedKvScatterParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kvh = tgid.x;
    uint tok = tgid.y;
    if (kvh >= p.n_kv_heads || tok >= p.num_tokens) return;

    uint slot = slot_mapping[tok];
    if (slot == 0xFFFFFFFFu) return;

    uint blk = slot / p.block_size;
    uint off = slot - blk * p.block_size;

    size_t src_base = (size_t(tok) * size_t(p.n_kv_heads) + size_t(kvh)) * size_t(p.head_dim);
    size_t dst_base =
        (((size_t(blk) * size_t(p.n_kv_heads) + size_t(kvh)) * size_t(p.block_size)) + size_t(off))
        * size_t(p.head_dim);

    for (uint d = lane; d < p.head_dim; d += 32u) {
        k_pool[dst_base + d] = k_src[src_base + d];
        v_pool[dst_base + d] = v_src[src_base + d];
    }
}

// ---------------------------------------------------------------------------
// 2. Paged KV Scatter (FP8 E4M3 + per-token-head FP32 absmax scales)
// ---------------------------------------------------------------------------

kernel void paged_kv_scatter_fp8(
    device const bf16_t* k_src [[buffer(0)]],
    device const bf16_t* v_src [[buffer(1)]],
    device const uint* slot_mapping [[buffer(2)]],
    device uchar* k_pool [[buffer(3)]],
    device uchar* v_pool [[buffer(4)]],
    device float* k_scales [[buffer(5)]],
    device float* v_scales [[buffer(6)]],
    constant PagedKvScatterParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kvh = tgid.x;
    uint tok = tgid.y;
    if (kvh >= p.n_kv_heads || tok >= p.num_tokens) return;

    uint slot = slot_mapping[tok];
    if (slot == 0xFFFFFFFFu) return;

    uint blk = slot / p.block_size;
    uint off = slot - blk * p.block_size;

    size_t src_base = (size_t(tok) * size_t(p.n_kv_heads) + size_t(kvh)) * size_t(p.head_dim);
    size_t scale_idx =
        (size_t(blk) * size_t(p.n_kv_heads) + size_t(kvh)) * size_t(p.block_size) + size_t(off);
    size_t dst_base = scale_idx * size_t(p.head_dim);

    float k_max = 0.0f;
    float v_max = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        k_max = max(k_max, fabs(bf16_to_f32(k_src[src_base + d])));
        v_max = max(v_max, fabs(bf16_to_f32(v_src[src_base + d])));
    }
    k_max = simd_max(k_max);
    v_max = simd_max(v_max);

    float k_sc = max(k_max / 448.0f, 1e-12f);
    float v_sc = max(v_max / 448.0f, 1e-12f);
    float k_inv = 1.0f / k_sc;
    float v_inv = 1.0f / v_sc;

    if (lane == 0u) {
        k_scales[scale_idx] = k_sc;
        v_scales[scale_idx] = v_sc;
    }
    for (uint d = lane; d < p.head_dim; d += 32u) {
        k_pool[dst_base + d] = paged_inf_f32_to_e4m3(bf16_to_f32(k_src[src_base + d]) * k_inv);
        v_pool[dst_base + d] = paged_inf_f32_to_e4m3(bf16_to_f32(v_src[src_base + d]) * v_inv);
    }
}

// ---------------------------------------------------------------------------
// 3. 4-Simdgroup Split-KV Paged GQA Decode / Chunked Prefill Attention (BF16)
//    Supports head_dim <= 256 (8 register slots per lane across 32 lanes).
//    Grid: (n_heads, num_queries, 1) threadgroups, 128 threads/TG (4 SGs).
// ---------------------------------------------------------------------------

kernel void paged_gqa_decode_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k_pool [[buffer(1)]],
    device const bf16_t* v_pool [[buffer(2)]],
    device const uint* block_tables [[buffer(3)]],
    device const uint* query_seq_idx [[buffer(4)]],
    device const uint* query_kv_len [[buffer(5)]],
    device bf16_t* out [[buffer(6)]],
    constant PagedGqaDecodeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint qh = tgid.x;
    uint qi = tgid.y;
    if (qh >= p.n_heads || qi >= p.num_queries) return;

    uint hd = p.head_dim;
    size_t q_base = (size_t(qi) * size_t(p.n_heads) + size_t(qh)) * size_t(hd);
    uint kv_len = query_kv_len[qi];
    if (kv_len == 0u) {
        if (sg == 0u) {
            for (uint r = 0u; r < 8u; ++r) {
                uint d = lane + r * 32u;
                if (d < hd) {
                    out[q_base + d] = f32_to_bf16(0.0f);
                }
            }
        }
        return;
    }

    uint gqa = p.n_heads / p.n_kv_heads;
    uint kvh = qh / gqa;
    uint seq_idx = query_seq_idx[qi];
    device const uint* btab = block_tables + size_t(seq_idx) * size_t(p.max_blocks_per_seq);

    float q_reg[8];
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        q_reg[r] = (d < hd) ? bf16_to_f32(q[q_base + d]) : 0.0f;
        acc[r] = 0.0f;
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;
    for (uint t = sg; t < kv_len; t += 4u) {
        uint blk_idx = t / p.block_size;
        uint off = t - blk_idx * p.block_size;
        uint phys_blk = btab[blk_idx];
        size_t kv_base =
            (((size_t(phys_blk) * size_t(p.n_kv_heads) + size_t(kvh)) * size_t(p.block_size))
             + size_t(off))
            * size_t(hd);

        float dot = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                dot = fma(q_reg[r], bf16_to_f32(k_pool[kv_base + d]), dot);
            }
        }
        float score = simd_sum(dot) * p.scale;
        float m_new = max(m_val, score);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - m_new);
        float beta = exp(score - m_new);
        l_val = l_val * alpha + beta;
        m_val = m_new;
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                acc[r] = fma(acc[r], alpha, beta * bf16_to_f32(v_pool[kv_base + d]));
            }
        }
    }

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_o[4][256];

    if (lane == 0u) {
        sg_m[sg] = m_val;
        sg_l[sg] = l_val;
    }
    for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        if (d < hd) {
            sg_o[sg][d] = acc[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        float w0 = (sg_m[0] == -INFINITY) ? 0.0f : exp(sg_m[0] - g_m);
        float w1 = (sg_m[1] == -INFINITY) ? 0.0f : exp(sg_m[1] - g_m);
        float w2 = (sg_m[2] == -INFINITY) ? 0.0f : exp(sg_m[2] - g_m);
        float w3 = (sg_m[3] == -INFINITY) ? 0.0f : exp(sg_m[3] - g_m);
        float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                float v_out =
                    (w0 * sg_o[0][d] + w1 * sg_o[1][d] + w2 * sg_o[2][d] + w3 * sg_o[3][d])
                    * inv_l;
                out[q_base + d] = f32_to_bf16(v_out);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. 4-Simdgroup Split-KV Paged GQA Decode Attention (FP8 E4M3 KV)
// ---------------------------------------------------------------------------

kernel void paged_gqa_decode_fp8(
    device const bf16_t* q [[buffer(0)]],
    device const uchar* k_pool [[buffer(1)]],
    device const uchar* v_pool [[buffer(2)]],
    device const float* k_scales [[buffer(3)]],
    device const float* v_scales [[buffer(4)]],
    device const uint* block_tables [[buffer(5)]],
    device const uint* query_seq_idx [[buffer(6)]],
    device const uint* query_kv_len [[buffer(7)]],
    device bf16_t* out [[buffer(8)]],
    constant PagedGqaDecodeParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint qh = tgid.x;
    uint qi = tgid.y;
    if (qh >= p.n_heads || qi >= p.num_queries) return;

    uint hd = p.head_dim;
    size_t q_base = (size_t(qi) * size_t(p.n_heads) + size_t(qh)) * size_t(hd);
    uint kv_len = query_kv_len[qi];
    if (kv_len == 0u) {
        if (sg == 0u) {
            for (uint r = 0u; r < 8u; ++r) {
                uint d = lane + r * 32u;
                if (d < hd) {
                    out[q_base + d] = f32_to_bf16(0.0f);
                }
            }
        }
        return;
    }

    uint gqa = p.n_heads / p.n_kv_heads;
    uint kvh = qh / gqa;
    uint seq_idx = query_seq_idx[qi];
    device const uint* btab = block_tables + size_t(seq_idx) * size_t(p.max_blocks_per_seq);

    float q_reg[8];
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        q_reg[r] = (d < hd) ? bf16_to_f32(q[q_base + d]) : 0.0f;
        acc[r] = 0.0f;
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;
    for (uint t = sg; t < kv_len; t += 4u) {
        uint blk_idx = t / p.block_size;
        uint off = t - blk_idx * p.block_size;
        uint phys_blk = btab[blk_idx];
        size_t scale_idx =
            (size_t(phys_blk) * size_t(p.n_kv_heads) + size_t(kvh)) * size_t(p.block_size)
            + size_t(off);
        size_t kv_base = scale_idx * size_t(hd);
        float k_sc = k_scales[scale_idx];
        float v_sc = v_scales[scale_idx];

        float dot = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                float kv = paged_inf_e4m3_to_f32(k_pool[kv_base + d]) * k_sc;
                dot = fma(q_reg[r], kv, dot);
            }
        }
        float score = simd_sum(dot) * p.scale;
        float m_new = max(m_val, score);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - m_new);
        float beta = exp(score - m_new);
        l_val = l_val * alpha + beta;
        m_val = m_new;
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                float vv = paged_inf_e4m3_to_f32(v_pool[kv_base + d]) * v_sc;
                acc[r] = fma(acc[r], alpha, beta * vv);
            }
        }
    }

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_o[4][256];

    if (lane == 0u) {
        sg_m[sg] = m_val;
        sg_l[sg] = l_val;
    }
    for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        if (d < hd) {
            sg_o[sg][d] = acc[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float g_m = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        float w0 = (sg_m[0] == -INFINITY) ? 0.0f : exp(sg_m[0] - g_m);
        float w1 = (sg_m[1] == -INFINITY) ? 0.0f : exp(sg_m[1] - g_m);
        float w2 = (sg_m[2] == -INFINITY) ? 0.0f : exp(sg_m[2] - g_m);
        float w3 = (sg_m[3] == -INFINITY) ? 0.0f : exp(sg_m[3] - g_m);
        float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                float v_out =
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

kernel void paged_gather_rows_bf16(
    device const bf16_t* src [[buffer(0)]],
    device const uint* row_indices [[buffer(1)]],
    device bf16_t* dst [[buffer(2)]],
    constant GatherRowsParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= p.cols || r >= p.out_rows) return;
    uint src_row = row_indices[r];
    if (src_row >= p.total_rows) return;
    dst[size_t(r) * size_t(p.cols) + size_t(c)] =
        src[size_t(src_row) * size_t(p.cols) + size_t(c)];
}

// ---------------------------------------------------------------------------
// 6. Two-Stage Batched GPU Argmax & Philox Gumbel-Max (BF16 -> [B] u32)
// ---------------------------------------------------------------------------

kernel void paged_argmax_rows_stage1_bf16(
    device const bf16_t* logits [[buffer(0)]],
    device float* partial_vals [[buffer(1)]],
    device uint* partial_idxs [[buffer(2)]],
    constant ArgmaxRowsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint block = tgid.x;
    uint row_idx = tgid.y;
    if (block >= p.num_blocks || row_idx >= p.rows) return;

    device const bf16_t* row = logits + size_t(row_idx) * size_t(p.vocab_size);
    uint stride = p.num_blocks * 256u;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = block * 256u + tid; i < p.vocab_size; i += stride) {
        float v = paged_inf_apply_softcap(bf16_to_f32(row[i]), p.softcap);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        for (uint offset = 4u; offset > 0u; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            size_t out_off = size_t(row_idx) * size_t(p.num_blocks) + size_t(block);
            partial_vals[out_off] = v;
            partial_idxs[out_off] = idx;
        }
    }
}

kernel void paged_gumbel_max_rows_stage1_bf16(
    device const bf16_t* logits [[buffer(0)]],
    device float* partial_vals [[buffer(1)]],
    device uint* partial_idxs [[buffer(2)]],
    constant GumbelMaxRowsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint block = tgid.x;
    uint row_idx = tgid.y;
    if (block >= p.num_blocks || row_idx >= p.rows) return;

    device const bf16_t* row = logits + size_t(row_idx) * size_t(p.vocab_size);
    uint stride = p.num_blocks * 256u;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    uint k0 = p.seed_lo ^ (row_idx * 0x9E3779B1u);
    uint k1 = p.seed_hi ^ (p.step * 0x85EBCA77u);

    for (uint i = block * 256u + tid; i < p.vocab_size; i += stride) {
        float z = paged_inf_apply_softcap(bf16_to_f32(row[i]), p.softcap) * p.inv_temp;
        uint r = paged_inf_philox_u32(i, row_idx ^ (p.step << 16), k0, k1);
        float u = (float(r >> 8) + 0.5f) * 5.960464477539063e-8f;
        float gumbel = -log(-log(max(u, 1e-7f)));
        float v = z + gumbel;
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        for (uint offset = 4u; offset > 0u; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            size_t out_off = size_t(row_idx) * size_t(p.num_blocks) + size_t(block);
            partial_vals[out_off] = v;
            partial_idxs[out_off] = idx;
        }
    }
}

kernel void paged_argmax_rows_stage2_f32(
    device const float* partial_vals [[buffer(0)]],
    device const uint* partial_idxs [[buffer(1)]],
    device uint* out_ids [[buffer(2)]],
    constant ArgmaxRowsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint row_idx = tgid.y;
    if (row_idx >= p.rows) return;

    size_t base = size_t(row_idx) * size_t(p.num_blocks);
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint b = tid; b < p.num_blocks; b += 256u) {
        float v = partial_vals[base + b];
        uint idx = partial_idxs[base + b];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        for (uint offset = 4u; offset > 0u; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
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
