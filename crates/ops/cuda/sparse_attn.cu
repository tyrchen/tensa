// Backend-generic Block-Sparse Attention (QSA / NSA / DSA) CUDA kernels for `tensa-ops`
// (`clade:RFC-176`, `clade:DES-603`):
// 1. `pool_block_keys_bf16`: mean-pools contiguous `block_size` key blocks into compressed keys.
// 2. `score_select_topk_blocks_bf16`: causal ReLU-dot block scoring + deterministic Top-K selection.
// 3. `sparse_block_gqa_bf16`: exact causal online-softmax GQA over selected Top-K blocks.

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

static __device__ __forceinline__ bool sparse_attn_score_better(
    float s_a,
    int i_a,
    float s_b,
    int i_b
) {
    if (i_a < 0) return false;
    if (i_b < 0) return true;
    return (s_a > s_b) || (s_a == s_b && i_a < i_b);
}

TENSA_KERNEL pool_block_keys_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* KIn,
    bf16_t* BlockKOut,
    SparsePoolBlockKeysParams p
) {
    uint3 gid = thread_position_in_grid();
    uint row_dim = p.n_kv_heads * p.head_dim;
    uint idx = gid.x;
    uint b = gid.y;
    if (idx >= row_dim || b >= p.num_blocks) return;

    uint t_start = b * p.block_size;
    if (t_start >= p.seq_len) return;
    uint t_end = (t_start + p.block_size < p.seq_len) ? (t_start + p.block_size) : p.seq_len;
    uint count = t_end - t_start;

    float acc = 0.0f;
    for (uint t = t_start; t < t_end; ++t) {
        acc += bf16_to_f32(__ldg(KIn + static_cast<ulong>(t) * row_dim + idx));
    }
    BlockKOut[static_cast<ulong>(b) * row_dim + idx] = f32_to_bf16(acc / static_cast<float>(count));
}

TENSA_KERNEL_BOUNDS(128, 2) score_select_topk_blocks_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Q,
    const bf16_t* BlockK,
    int* OutIndices,
    SparseScoreTopkParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint qi = tgid.x;
    if (qi >= p.q_len || p.top_k_blocks == 0u || p.top_k_blocks > 256u) return;

    uint tid = threadIdx.x;
    uint sgitg = tid >> 5;
    uint lane = tid & 31u;
    uint k = p.top_k_blocks;
    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;

    ulong max_pos = static_cast<ulong>(p.start_pos) + static_cast<ulong>(qi);
    ulong max_causal_blocks = (max_pos / static_cast<ulong>(p.block_size)) + 1ULL;
    uint num_valid_blocks = (static_cast<ulong>(p.num_blocks) < max_causal_blocks)
        ? p.num_blocks
        : static_cast<uint>(max_causal_blocks);

    __shared__ float top_s[256];
    __shared__ int top_i[256];
    __shared__ float tile_s[4];
    __shared__ int tile_i[4];

    for (uint j = tid; j < k; j += 128u) {
        top_s[j] = -INFINITY;
        top_i[j] = -1;
    }
    __syncthreads();

    for (uint b_base = 0u; b_base < num_valid_blocks; b_base += 4u) {
        uint b = b_base + sgitg;
        if (b < num_valid_blocks) {
            float score = 0.0f;
            for (uint h = 0u; h < p.n_q_heads; ++h) {
                uint hk = h / gqa_ratio;
                ulong q_off = (static_cast<ulong>(qi) * p.n_q_heads + h) * p.head_dim;
                ulong bk_off = (static_cast<ulong>(b) * p.n_kv_heads + hk) * p.head_dim;
                float dot = 0.0f;
                for (uint d = lane; d < p.head_dim; d += 32u) {
                    dot = fmaf(
                        bf16_to_f32(__ldg(Q + q_off + d)),
                        bf16_to_f32(__ldg(BlockK + bk_off + d)),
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
                tile_i[sgitg] = static_cast<int>(b);
            }
        } else if (lane == 0u) {
            tile_s[sgitg] = -INFINITY;
            tile_i[sgitg] = -1;
        }
        __syncthreads();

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
        __syncthreads();
    }

    ulong out_off = static_cast<ulong>(qi) * k;
    for (uint j = tid; j < k; j += 128u) {
        OutIndices[out_off + j] = top_i[j];
    }
}

TENSA_KERNEL_BOUNDS(128, 2) sparse_block_gqa_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Q,
    const bf16_t* K,
    const bf16_t* V,
    const int* BlockIndices,
    bf16_t* Out,
    SparseBlockGqaParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint tid = threadIdx.x;
    uint sgitg = tid >> 5;
    uint lane = tid & 31u;
    uint kv_h = tgid.y;
    uint qi = tgid.z;
    if (kv_h >= p.n_kv_heads || qi >= p.q_len || p.head_dim > 256u) return;

    uint gqa_ratio = p.n_q_heads / p.n_kv_heads;
    uint local_h = tgid.x * 4u + sgitg;
    uint h = kv_h * gqa_ratio + local_h;
    bool active_head = (local_h < gqa_ratio) && (h < p.n_q_heads);

    uint per_lane = (p.head_dim + 31u) >> 5u;
    float q_reg[8];
    float o_acc[8];
    for (uint i = 0u; i < 8u; ++i) {
        q_reg[i] = 0.0f;
        o_acc[i] = 0.0f;
    }

    if (active_head) {
        ulong q_off = (static_cast<ulong>(qi) * p.n_q_heads + h) * p.head_dim;
        for (uint i = 0u; i < per_lane; ++i) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) {
                q_reg[i] = bf16_to_f32(__ldg(Q + q_off + d));
            }
        }
    }

    __shared__ float k_s[256];
    __shared__ float v_s[256];
    ulong max_pos = static_cast<ulong>(p.start_pos) + static_cast<ulong>(qi);
    ulong causal_end_u64 = max_pos + 1ULL;
    uint causal_limit = (static_cast<ulong>(p.kv_len) < causal_end_u64)
        ? p.kv_len
        : static_cast<uint>(causal_end_u64);

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float scale_log2 = p.scale * 1.4426950408889634f;
    ulong idx_base = static_cast<ulong>(qi) * p.top_k_blocks;

    for (uint slot = 0u; slot < p.top_k_blocks; ++slot) {
        int blk = __ldg(BlockIndices + idx_base + slot);
        if (blk < 0) continue;
        ulong t_start_u64 = static_cast<ulong>(static_cast<uint>(blk)) * static_cast<ulong>(p.block_size);
        if (t_start_u64 >= static_cast<ulong>(causal_limit)) continue;
        uint t_start = static_cast<uint>(t_start_u64);
        ulong t_end_u64 = t_start_u64 + static_cast<ulong>(p.block_size);
        uint t_end = (t_end_u64 < static_cast<ulong>(causal_limit))
            ? static_cast<uint>(t_end_u64)
            : causal_limit;

        for (uint ki = t_start; ki < t_end; ++ki) {
            ulong kv_off = (static_cast<ulong>(ki) * p.n_kv_heads + kv_h) * p.head_dim;
            for (uint d = tid; d < p.head_dim; d += 128u) {
                k_s[d] = bf16_to_f32(__ldg(K + kv_off + d));
                v_s[d] = bf16_to_f32(__ldg(V + kv_off + d));
            }
            __syncthreads();

            if (active_head) {
                float dot = 0.0f;
                for (uint i = 0u; i < per_lane; ++i) {
                    uint d = lane + i * 32u;
                    if (d < p.head_dim) {
                        dot = fmaf(q_reg[i], k_s[d], dot);
                    }
                }
                float s_log2 = simd_sum(dot) * scale_log2;
                float m_new = (s_log2 > m_run) ? s_log2 : m_run;
                float alpha = (m_run == -INFINITY) ? 0.0f : tensa_exp2f(m_run - m_new);
                float w = tensa_exp2f(s_log2 - m_new);
                l_run = l_run * alpha + w;
                for (uint i = 0u; i < per_lane; ++i) {
                    uint d = lane + i * 32u;
                    if (d < p.head_dim) {
                        o_acc[i] = fmaf(w, v_s[d], o_acc[i] * alpha);
                    }
                }
                m_run = m_new;
            }
            __syncthreads();
        }
    }

    if (active_head) {
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        ulong out_off = (static_cast<ulong>(qi) * p.n_q_heads + h) * p.head_dim;
        for (uint i = 0u; i < per_lane; ++i) {
            uint d = lane + i * 32u;
            if (d < p.head_dim) {
                Out[out_off + d] = f32_to_bf16(o_acc[i] * inv_l);
            }
        }
    }
}
