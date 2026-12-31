// Backend-generic Block-Sparse Attention (QSA / NSA / DSA) kernels for `tensa-ops`
// (`clade:RFC-176`, `clade:DES-603`):
// 1. `pool_block_keys_bf16`: mean-pools contiguous `block_size` key blocks into compressed keys.
// 2. `score_select_topk_blocks_bf16`: causal ReLU-dot block scoring + deterministic Top-K selection.
// 3. `sparse_block_gqa_bf16`: exact causal online-softmax GQA over selected Top-K blocks.

#include "tensa_bf16_compat.h"

struct SparsePoolBlockKeysParams {
    uint seq_len;
    uint n_kv_heads;
    uint head_dim;
    uint block_size;
    uint num_blocks;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct SparseScoreTopkParams {
    uint q_len;
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint block_size;
    uint num_blocks;
    uint top_k_blocks;
    uint start_pos;
};

struct SparseBlockGqaParams {
    uint q_len;
    uint kv_len;
    uint start_pos;
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint block_size;
    uint top_k_blocks;
    float scale;
    uint pad0;
    uint pad1;
    uint pad2;
};

inline bool sparse_attn_score_better(float s_a, int i_a, float s_b, int i_b) {
    if (i_a < 0) return false;
    if (i_b < 0) return true;
    return (s_a > s_b) || (s_a == s_b && i_a < i_b);
}

// ============================================================================
// 1. Mean-Pool Contiguous Key Blocks:
//    KIn[seq_len, n_kv_heads, head_dim] -> BlockKOut[num_blocks, n_kv_heads, head_dim]
//    Grid: (ceil(n_kv_heads * head_dim / 64), num_blocks, 1), TG: (64, 1, 1)
// ============================================================================
kernel void pool_block_keys_bf16(
    const device bf16_t* KIn [[buffer(0)]],
    device bf16_t* BlockKOut [[buffer(1)]],
    constant SparsePoolBlockKeysParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row_dim = p.n_kv_heads * p.head_dim;
    uint idx = gid.x;
    uint b = gid.y;
    if (idx >= row_dim || b >= p.num_blocks) return;

    uint t_start = b * p.block_size;
    if (t_start >= p.seq_len) return;
    uint t_end = min(p.seq_len, t_start + p.block_size);
    uint count = t_end - t_start;

    float acc = 0.0f;
    for (uint t = t_start; t < t_end; ++t) {
        acc += bf16_to_f32(KIn[ulong(t) * row_dim + idx]);
    }
    BlockKOut[ulong(b) * row_dim + idx] = f32_to_bf16(acc / float(count));
}

// ============================================================================
// 2. Causal Block Scoring & Deterministic Top-K Selection:
//    Q[q_len, n_q_heads, head_dim], BlockK[num_blocks, n_kv_heads, head_dim]
//    -> OutIndices[q_len, top_k_blocks] (i32, -1 for unused/masked slots)
//    Score(qi, b) = sum_{h=0..n_q_heads} relu(dot(Q[qi, h], BlockK[b, h / gqa]))
//    for causal blocks (b * block_size <= start_pos + qi), -inf otherwise.
//    Grid: (q_len, 1, 1), TG: (128, 1, 1)
// ============================================================================
kernel void score_select_topk_blocks_bf16(
    const device bf16_t* Q [[buffer(0)]],
    const device bf16_t* BlockK [[buffer(1)]],
    device int* OutIndices [[buffer(2)]],
    constant SparseScoreTopkParams& p [[buffer(3)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qi = tgid_x;
    if (qi >= p.q_len || p.top_k_blocks == 0u || p.top_k_blocks > 256u) return;

    uint tid = sgitg * 32u + lane;
    uint k = p.top_k_blocks;
    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;

    ulong max_pos = ulong(p.start_pos) + ulong(qi);
    ulong max_causal_blocks = (max_pos / ulong(p.block_size)) + 1ul;
    uint num_valid_blocks = (ulong(p.num_blocks) < max_causal_blocks)
        ? p.num_blocks
        : uint(max_causal_blocks);

    threadgroup float top_s[256];
    threadgroup int top_i[256];
    threadgroup float tile_s[4];
    threadgroup int tile_i[4];

    for (uint j = tid; j < k; j += 128u) {
        top_s[j] = -INFINITY;
        top_i[j] = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b_base = 0u; b_base < num_valid_blocks; b_base += 4u) {
        uint b = b_base + sgitg;
        if (b < num_valid_blocks) {
            float score = 0.0f;
            for (uint h = 0u; h < p.n_q_heads; ++h) {
                uint hk = h / gqa_ratio;
                ulong q_off = (ulong(qi) * p.n_q_heads + h) * p.head_dim;
                ulong bk_off = (ulong(b) * p.n_kv_heads + hk) * p.head_dim;
                float dot = 0.0f;
                for (uint d = lane; d < p.head_dim; d += 32u) {
                    dot = fma(
                        bf16_to_f32(Q[q_off + d]),
                        bf16_to_f32(BlockK[bk_off + d]),
                        dot
                    );
                }
                float head_dot = simd_sum(dot);
                if (head_dot > 0.0f) {
                    score += head_dot;
                }
            }
            if (!(score == score)) {
                score = -INFINITY;
            }
            if (lane == 0u) {
                tile_s[sgitg] = score;
                tile_i[sgitg] = int(b);
            }
        } else if (lane == 0u) {
            tile_s[sgitg] = -INFINITY;
            tile_i[sgitg] = -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            for (uint w = 0u; w < 4u; ++w) {
                int cand_i = tile_i[w];
                if (cand_i < 0) continue;
                float cand_s = tile_s[w];
                if (!sparse_attn_score_better(cand_s, cand_i, top_s[k - 1u], top_i[k - 1u])) {
                    continue;
                }
                uint pos = k - 1u;
                while (pos > 0u
                    && sparse_attn_score_better(cand_s, cand_i, top_s[pos - 1u], top_i[pos - 1u])) {
                    top_s[pos] = top_s[pos - 1u];
                    top_i[pos] = top_i[pos - 1u];
                    pos -= 1u;
                }
                top_s[pos] = cand_s;
                top_i[pos] = cand_i;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong out_off = ulong(qi) * k;
    for (uint j = tid; j < k; j += 128u) {
        OutIndices[out_off + j] = top_i[j];
    }
}

// ============================================================================
// 3. Exact Causal Online-Softmax Block-Sparse GQA Attention:
//    Q[q_len, n_q_heads, head_dim], K/V[kv_len, n_kv_heads, head_dim],
//    BlockIndices[q_len, top_k_blocks] -> Out[q_len, n_q_heads, head_dim]
//    4 warps share 1 KV head & 1 query row in TG SRAM (supports head_dim <= 256).
//    Grid: (ceil(gqa_ratio / 4), n_kv_heads, q_len), TG: (128, 1, 1)
// ============================================================================
kernel void sparse_block_gqa_bf16(
    const device bf16_t* Q [[buffer(0)]],
    const device bf16_t* K [[buffer(1)]],
    const device bf16_t* V [[buffer(2)]],
    const device int* BlockIndices [[buffer(3)]],
    device bf16_t* Out [[buffer(4)]],
    constant SparseBlockGqaParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kv_h = tgid.y;
    uint qi = tgid.z;
    if (kv_h >= p.n_kv_heads || qi >= p.q_len || p.head_dim > 256u) return;

    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint local_h = tgid.x * 4u + sgitg;
    uint h = kv_h * gqa_ratio + local_h;
    bool active_head = (local_h < gqa_ratio) && (h < p.n_q_heads);

    uint per_lane = (p.head_dim + 31u) >> 5u; // <= 8
    float q_reg[8];
    float o_acc[8];
    for (uint i = 0u; i < 8u; ++i) {
        q_reg[i] = 0.0f;
        o_acc[i] = 0.0f;
    }

    if (active_head) {
        ulong q_off = (ulong(qi) * p.n_q_heads + h) * p.head_dim;
        for (uint i = 0u; i < per_lane; ++i) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) {
                q_reg[i] = bf16_to_f32(Q[q_off + d]);
            }
        }
    }

    threadgroup float k_s[256];
    threadgroup float v_s[256];
    uint tid = sgitg * 32u + lane;
    ulong max_pos = ulong(p.start_pos) + ulong(qi);
    ulong causal_end_u64 = max_pos + 1ul;
    uint causal_limit = (ulong(p.kv_len) < causal_end_u64) ? p.kv_len : uint(causal_end_u64);

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float scale_log2 = p.scale * 1.4426950408889634f;
    ulong idx_base = ulong(qi) * p.top_k_blocks;

    for (uint slot = 0u; slot < p.top_k_blocks; ++slot) {
        int blk = BlockIndices[idx_base + slot];
        if (blk < 0) continue;
        ulong t_start_u64 = ulong(uint(blk)) * ulong(p.block_size);
        if (t_start_u64 >= ulong(causal_limit)) continue;
        uint t_start = uint(t_start_u64);
        ulong t_end_u64 = t_start_u64 + ulong(p.block_size);
        uint t_end = (t_end_u64 < ulong(causal_limit)) ? uint(t_end_u64) : causal_limit;

        for (uint ki = t_start; ki < t_end; ++ki) {
            ulong kv_off = (ulong(ki) * p.n_kv_heads + kv_h) * p.head_dim;
            if ((p.head_dim & 3u) == 0u) {
                uint d4_max = p.head_dim >> 2u;
                const device ushort4* k4 = reinterpret_cast<const device ushort4*>(K + kv_off);
                const device ushort4* v4 = reinterpret_cast<const device ushort4*>(V + kv_off);
                for (uint d4 = tid; d4 < d4_max; d4 += 128u) {
                    ushort4 kv = k4[d4];
                    ushort4 vv = v4[d4];
                    uint base = d4 << 2u;
                    k_s[base]      = as_type<float>(uint(kv.x) << 16u);
                    k_s[base + 1u] = as_type<float>(uint(kv.y) << 16u);
                    k_s[base + 2u] = as_type<float>(uint(kv.z) << 16u);
                    k_s[base + 3u] = as_type<float>(uint(kv.w) << 16u);
                    v_s[base]      = as_type<float>(uint(vv.x) << 16u);
                    v_s[base + 1u] = as_type<float>(uint(vv.y) << 16u);
                    v_s[base + 2u] = as_type<float>(uint(vv.z) << 16u);
                    v_s[base + 3u] = as_type<float>(uint(vv.w) << 16u);
                }
            } else {
                for (uint d = tid; d < p.head_dim; d += 128u) {
                    k_s[d] = bf16_to_f32(K[kv_off + d]);
                    v_s[d] = bf16_to_f32(V[kv_off + d]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_head) {
                float dot = 0.0f;
                for (uint i = 0u; i < per_lane; ++i) {
                    uint d = lane + i * 32u;
                    if (d < p.head_dim) {
                        dot = fma(q_reg[i], k_s[d], dot);
                    }
                }
                float s_log2 = simd_sum(dot) * scale_log2;
                float m_new = max(m_run, s_log2);
                float alpha = (m_run == -INFINITY) ? 0.0f : exp2(m_run - m_new);
                float w = exp2(s_log2 - m_new);
                l_run = l_run * alpha + w;
                for (uint i = 0u; i < per_lane; ++i) {
                    uint d = lane + i * 32u;
                    if (d < p.head_dim) {
                        o_acc[i] = fma(w, v_s[d], o_acc[i] * alpha);
                    }
                }
                m_run = m_new;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (active_head) {
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        ulong out_off = (ulong(qi) * p.n_q_heads + h) * p.head_dim;
        for (uint i = 0u; i < per_lane; ++i) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) {
                Out[out_off + d] = f32_to_bf16(o_acc[i] * inv_l);
            }
        }
    }
}
