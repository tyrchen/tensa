#include "common.cuh"

// ============================================================================
// IndexTTS-2.5 RoPE (traditional interleaved pairs), KV-Cache, Causal/Full SDPA,
// Fused Relative-Key Attention (w2v-bert-2.0) & Transformer-XL Attention (EmoVec)
// (mirrors shaders/attention_ops.metal)
// ============================================================================

namespace itts_attn_detail {

__device__ __forceinline__ int clamp_i32(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

__device__ __forceinline__ uint min_u32(uint a, uint b) {
    return (a < b) ? a : b;
}

}  // namespace itts_attn_detail

// Applies traditional interleaved-pair RoPE in-place to x[B, L, H, D] in FP32.
// Grid: (D/2, H, B * L).
TENSA_KERNEL rope_traditional_f32(
    TENSA_GRID_PARAM,
    float* x,
    const float* cos_table,
    const float* sin_table,
    uint seq_len,
    uint num_heads,
    uint head_dim,
    uint pos_offset
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_d = head_dim >> 1;
    const uint pair = gid.x;
    const uint h = gid.y;
    const uint bl = gid.z;
    if (pair >= half_d || h >= num_heads || bl >= threads_per_grid().z) return;

    const uint l = bl % seq_len;
    const uint pos = pos_offset + l;

    const ulong base = (static_cast<ulong>(bl) * static_cast<ulong>(num_heads)
        + static_cast<ulong>(h)) * static_cast<ulong>(head_dim)
        + static_cast<ulong>(pair * 2u);
    const ulong t_idx = static_cast<ulong>(pos) * static_cast<ulong>(half_d)
        + static_cast<ulong>(pair);

    const float x0 = x[base];
    const float x1 = x[base + 1u];
    const float c = cos_table[t_idx];
    const float s = sin_table[t_idx];

    x[base]      = fmaf(x0, c, -x1 * s);
    x[base + 1u] = fmaf(x0, s,  x1 * c);
}

// Copies L new K/V steps [L, kv_stride] into pre-allocated FP32 KV cache at pos_offset.
TENSA_KERNEL kv_cache_write_f32(
    TENSA_GRID_PARAM,
    const float* k_in,
    const float* v_in,
    float* k_cache,
    float* v_cache,
    uint seq_len,
    uint kv_stride,
    uint pos_offset
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint l = gid.y;
    if (c >= kv_stride || l >= seq_len) return;
    const ulong src_idx = static_cast<ulong>(l) * static_cast<ulong>(kv_stride) + static_cast<ulong>(c);
    const ulong dst_idx = static_cast<ulong>(pos_offset + l) * static_cast<ulong>(kv_stride) + static_cast<ulong>(c);
    k_cache[dst_idx] = k_in[src_idx];
    v_cache[dst_idx] = v_in[src_idx];
}

// Causal MHA/GQA Scaled Dot-Product Attention in native FP32 (B == 1).
// Grid: (H_q, L_q, 1) blocks, Block: (32, 1, 1).
TENSA_KERNEL sdpa_causal_kv_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float* out,
    uint l_q,
    uint total_kv_len,
    uint q_offset,
    uint num_heads,
    uint num_kv_heads,
    uint head_dim,
    float scale
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint head = tgid.x;
    const uint q_pos = tgid.y;
    if (head >= num_heads || q_pos >= l_q) return;

    const uint kv_head = head / (num_heads / num_kv_heads);
    const uint max_k = itts_attn_detail::min_u32(total_kv_len, q_offset + q_pos + 1u);
    const uint kv_row_stride = num_kv_heads * head_dim;

    const float* q_ptr = q + (static_cast<ulong>(q_pos) * static_cast<ulong>(num_heads)
        + static_cast<ulong>(head)) * static_cast<ulong>(head_dim);

    float q_reg[8];
    float acc[8];
    const uint n_iters = (head_dim + 31u) / 32u;
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0u; k_pos < max_k; ++k_pos) {
        const ulong kv_base = static_cast<ulong>(k_pos) * static_cast<ulong>(kv_row_stride)
            + static_cast<ulong>(kv_head) * static_cast<ulong>(head_dim);
        const float* k_ptr = k_cache + kv_base;
        float dot_val = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) {
                dot_val = fmaf(q_reg[j], k_ptr[d], dot_val);
            }
        }
        const float score = simd_sum(dot_val) * scale;
        const float new_max = (k_pos == 0u) ? score : fmaxf(running_max, score);
        const float alpha = (k_pos == 0u) ? 0.0f : __expf(running_max - new_max);
        const float w = __expf(score - new_max);
        running_sum = fmaf(running_sum, alpha, w);
        running_max = new_max;

        const float* v_ptr = v_cache + kv_base;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) {
                acc[j] = fmaf(acc[j], alpha, w * v_ptr[d]);
            }
        }
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    float* out_ptr = out + (static_cast<ulong>(q_pos) * static_cast<ulong>(num_heads)
        + static_cast<ulong>(head)) * static_cast<ulong>(head_dim);
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        if (d < head_dim) {
            out_ptr[d] = acc[j] * inv_sum;
        }
    }
}

// Extracts exact causal softmax attention weights [L_q, total_kv_len] for target_head.
// Grid: (1, L_q, 1) blocks, Block: (32, 1, 1).
TENSA_KERNEL gpt_head_attn_weights_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k_cache,
    float* attn_out,
    uint l_q,
    uint total_kv_len,
    uint q_offset,
    uint num_heads,
    uint head_dim,
    uint target_head,
    float scale
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint q_pos = tgid.y;
    if (q_pos >= l_q) return;

    const uint max_k = itts_attn_detail::min_u32(total_kv_len, q_offset + q_pos + 1u);
    const uint row_stride = num_heads * head_dim;
    const float* q_ptr = q + static_cast<ulong>(q_pos) * static_cast<ulong>(row_stride)
        + static_cast<ulong>(target_head) * static_cast<ulong>(head_dim);
    float* out_row = attn_out + static_cast<ulong>(q_pos) * static_cast<ulong>(total_kv_len);

    float q_reg[8];
    const uint n_iters = (head_dim + 31u) / 32u;
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
    }

    float max_score = -INFINITY;
    for (uint k_pos = 0u; k_pos < max_k; ++k_pos) {
        const float* k_ptr = k_cache + static_cast<ulong>(k_pos) * static_cast<ulong>(row_stride)
            + static_cast<ulong>(target_head) * static_cast<ulong>(head_dim);
        float dot_val = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) dot_val = fmaf(q_reg[j], k_ptr[d], dot_val);
        }
        const float score = simd_sum(dot_val) * scale;
        if (lane == 0u) {
            out_row[k_pos] = score;
            if (score > max_score) max_score = score;
        }
    }
    max_score = simd_broadcast_first(max_score);
    __syncwarp();

    float sum_exp = 0.0f;
    for (uint k_pos = lane; k_pos < total_kv_len; k_pos += 32u) {
        if (k_pos < max_k) {
            float e = expf(out_row[k_pos] - max_score);
            out_row[k_pos] = e;
            sum_exp += e;
        } else {
            out_row[k_pos] = 0.0f;
        }
    }
    sum_exp = simd_sum(sum_exp);
    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

    for (uint k_pos = lane; k_pos < max_k; k_pos += 32u) {
        out_row[k_pos] *= inv_sum;
    }
}

// Non-causal bidirectional or cross MHA/GQA SDPA in FP32.
// Grid: (H_q, L_q, B) blocks, Block: (32, 1, 1).
TENSA_KERNEL sdpa_full_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const float* key_bias,
    float* out,
    uint batch,
    uint l_q,
    uint l_k,
    uint num_heads,
    uint num_kv_heads,
    uint head_dim,
    float scale,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint head = tgid.x;
    const uint q_pos = tgid.y;
    const uint b = tgid.z;
    if (head >= num_heads || q_pos >= l_q || b >= batch) return;

    const uint kv_head = head / (num_heads / num_kv_heads);
    const uint q_row_stride = num_heads * head_dim;
    const uint kv_row_stride = num_kv_heads * head_dim;
    const ulong b_q_base = static_cast<ulong>(b) * static_cast<ulong>(l_q) * static_cast<ulong>(q_row_stride);
    const ulong b_kv_base = static_cast<ulong>(b) * static_cast<ulong>(l_k) * static_cast<ulong>(kv_row_stride);
    const float* bias_row = key_bias + static_cast<ulong>(b) * static_cast<ulong>(l_k);

    const float* q_ptr = q + b_q_base + static_cast<ulong>(q_pos) * static_cast<ulong>(q_row_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);

    float q_reg[8];
    float acc[8];
    const uint n_iters = (head_dim + 31u) / 32u;
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0u; k_pos < l_k; ++k_pos) {
        const ulong kv_off = b_kv_base + static_cast<ulong>(k_pos) * static_cast<ulong>(kv_row_stride)
            + static_cast<ulong>(kv_head) * static_cast<ulong>(head_dim);
        const float* k_ptr = k + kv_off;
        float dot_val = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) {
                dot_val = fmaf(q_reg[j], k_ptr[d], dot_val);
            }
        }
        float score = simd_sum(dot_val) * scale;
        if (has_bias != 0u) score += bias_row[k_pos];

        const float new_max = (k_pos == 0u) ? score : fmaxf(running_max, score);
        const float alpha = (k_pos == 0u) ? 0.0f : __expf(running_max - new_max);
        const float w = __expf(score - new_max);
        running_sum = fmaf(running_sum, alpha, w);
        running_max = new_max;

        const float* v_ptr = v + kv_off;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) {
                acc[j] = fmaf(acc[j], alpha, w * v_ptr[d]);
            }
        }
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    float* out_ptr = out + b_q_base + static_cast<ulong>(q_pos) * static_cast<ulong>(q_row_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        if (d < head_dim) {
            out_ptr[d] = acc[j] * inv_sum;
        }
    }
}

// Shared-memory tiled bidirectional / cross MHA/GQA SDPA in FP32 for head_dim == 64.
// Grid: (H_q, ceil(L_q / 8), B) blocks, Block: (32, 8, 1).
TENSA_KERNEL sdpa_full_d64_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const float* key_bias,
    float* out,
    uint batch,
    uint l_q,
    uint l_k,
    uint num_heads,
    uint num_kv_heads,
    uint head_dim,
    float scale,
    uint has_bias
) {
    constexpr uint BQ = 8u;
    constexpr uint BK = 16u;
    constexpr uint D = 64u;
    (void)head_dim;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint3 tid = thread_position_in_threadgroup();
    const uint head = tgid.x;
    const uint q_base = tgid.y * BQ;
    const uint b = tgid.z;
    if (head >= num_heads || b >= batch) return;

    const uint lane = tid.x;
    const uint sg = tid.y;
    const uint tid_flat = sg * 32u + lane;
    const uint q_pos = q_base + sg;
    const bool valid_q = (q_pos < l_q);

    const uint kv_head = head / (num_heads / num_kv_heads);
    const uint q_row_stride = num_heads * D;
    const uint kv_row_stride = num_kv_heads * D;
    const ulong b_q_base = static_cast<ulong>(b) * static_cast<ulong>(l_q) * static_cast<ulong>(q_row_stride);
    const ulong b_kv_base = static_cast<ulong>(b) * static_cast<ulong>(l_k) * static_cast<ulong>(kv_row_stride);
    const float* bias_row = key_bias + static_cast<ulong>(b) * static_cast<ulong>(l_k);

    float q0 = 0.0f;
    float q1 = 0.0f;
    if (valid_q) {
        const float* q_ptr = q + b_q_base + static_cast<ulong>(q_pos) * static_cast<ulong>(q_row_stride)
            + static_cast<ulong>(head) * static_cast<ulong>(D);
        q0 = q_ptr[lane];
        q1 = q_ptr[lane + 32u];
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float running_max = 0.0f;
    float running_sum = 0.0f;

    __shared__ float k_tile[BK * D];
    __shared__ float v_tile[BK * D];
    __shared__ float bias_tile[BK];

    for (uint k_base = 0u; k_base < l_k; k_base += BK) {
        const uint k_lim = itts_attn_detail::min_u32(BK, l_k - k_base);
        for (uint idx = tid_flat; idx < BK * D; idx += 256u) {
            const uint kk = idx >> 6;
            const uint dd = idx & 63u;
            if (kk < k_lim) {
                const ulong kv_off = b_kv_base + static_cast<ulong>(k_base + kk) * static_cast<ulong>(kv_row_stride)
                    + static_cast<ulong>(kv_head) * static_cast<ulong>(D) + static_cast<ulong>(dd);
                k_tile[idx] = k[kv_off];
                v_tile[idx] = v[kv_off];
            }
        }
        if (tid_flat < BK) {
            bias_tile[tid_flat] = (has_bias != 0u && tid_flat < k_lim)
                ? bias_row[k_base + tid_flat]
                : 0.0f;
        }
        __syncthreads();

        // valid_q is uniform across every warp (sg == tid.y).
        if (valid_q) {
            for (uint kk = 0u; kk < k_lim; ++kk) {
                const uint base = kk * D;
                const float dot_val = fmaf(q0, k_tile[base + lane], q1 * k_tile[base + lane + 32u]);
                const float score = simd_sum(dot_val) * scale + bias_tile[kk];

                const bool is_first = (k_base == 0u && kk == 0u);
                const float new_max = is_first ? score : fmaxf(running_max, score);
                const float alpha = is_first ? 0.0f : expf(running_max - new_max);
                const float w = expf(score - new_max);
                running_sum = fmaf(running_sum, alpha, w);
                running_max = new_max;

                acc0 = fmaf(acc0, alpha, w * v_tile[base + lane]);
                acc1 = fmaf(acc1, alpha, w * v_tile[base + lane + 32u]);
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
        float* out_ptr = out + b_q_base + static_cast<ulong>(q_pos) * static_cast<ulong>(q_row_stride)
            + static_cast<ulong>(head) * static_cast<ulong>(D);
        out_ptr[lane] = acc0 * inv_sum;
        out_ptr[lane + 32u] = acc1 * inv_sum;
    }
}

// Fused online-softmax Relative-Key Self-Attention for SemanticModel (w2v-bert-2.0).
// Grid: (H, T, B) blocks, Block: (32, 1, 1).
TENSA_KERNEL rel_key_attn_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const float* dist_emb,
    const float* key_bias,
    float* out,
    uint batch,
    uint seq_len,
    uint num_heads,
    uint head_dim,
    int left_max,
    int right_max,
    float scale,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint head = tgid.x;
    const uint q_pos = tgid.y;
    const uint b = tgid.z;
    if (head >= num_heads || q_pos >= seq_len || b >= batch) return;

    const uint row_stride = num_heads * head_dim;
    const ulong b_base = static_cast<ulong>(b) * static_cast<ulong>(seq_len) * static_cast<ulong>(row_stride);
    const float* bias_row = key_bias + static_cast<ulong>(b) * static_cast<ulong>(seq_len);
    const float* q_ptr = q + b_base + static_cast<ulong>(q_pos) * static_cast<ulong>(row_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);

    float q_reg[8];
    float acc[8];
    const uint n_iters = (head_dim + 31u) / 32u;
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }

    const uint table_size = static_cast<uint>(left_max + right_max + 1);
    __shared__ float rel_lut[96];
    for (uint idx = 0u; idx < table_size; ++idx) {
        const float* r_ptr = dist_emb + static_cast<ulong>(idx) * static_cast<ulong>(head_dim);
        float rd = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) rd = fmaf(q_reg[j], r_ptr[d], rd);
        }
        const float rsum = simd_sum(rd);
        if (lane == 0u) rel_lut[idx] = rsum;
    }
    __syncwarp();

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0u; k_pos < seq_len; ++k_pos) {
        const ulong kv_off = b_base + static_cast<ulong>(k_pos) * static_cast<ulong>(row_stride)
            + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
        const float* k_ptr = k + kv_off;
        float dot_qk = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) dot_qk = fmaf(q_reg[j], k_ptr[d], dot_qk);
        }
        const int dist = itts_attn_detail::clamp_i32(
            static_cast<int>(k_pos) - static_cast<int>(q_pos),
            -left_max,
            right_max
        ) + left_max;
        float score = (simd_sum(dot_qk) + rel_lut[dist]) * scale;
        if (has_bias != 0u) score += bias_row[k_pos];

        const float new_max = (k_pos == 0u) ? score : fmaxf(running_max, score);
        const float alpha = (k_pos == 0u) ? 0.0f : __expf(running_max - new_max);
        const float w = __expf(score - new_max);
        running_sum = fmaf(running_sum, alpha, w);
        running_max = new_max;

        const float* v_ptr = v + kv_off;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) acc[j] = fmaf(acc[j], alpha, w * v_ptr[d]);
        }
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    float* out_ptr = out + b_base + static_cast<ulong>(q_pos) * static_cast<ulong>(row_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        if (d < head_dim) out_ptr[d] = acc[j] * inv_sum;
    }
}

// Fused online-softmax Transformer-XL Relative-Position Attention for EmoVec Conformer.
// Grid: (H, T, B) blocks, Block: (32, 1, 1).
TENSA_KERNEL rel_pos_attn_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const float* p,
    const float* pos_bias_u,
    const float* pos_bias_v,
    const float* key_bias,
    float* out,
    uint batch,
    uint seq_len,
    uint num_heads,
    uint head_dim,
    float scale,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint head = tgid.x;
    const uint q_pos = tgid.y;
    const uint b = tgid.z;
    if (head >= num_heads || q_pos >= seq_len || b >= batch) return;

    const uint row_stride = num_heads * head_dim;
    const ulong b_base = static_cast<ulong>(b) * static_cast<ulong>(seq_len) * static_cast<ulong>(row_stride);
    const float* bias_row = key_bias + static_cast<ulong>(b) * static_cast<ulong>(seq_len);
    const float* q_ptr = q + b_base + static_cast<ulong>(q_pos) * static_cast<ulong>(row_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    const float* u_ptr = pos_bias_u + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    const float* v_bias_ptr = pos_bias_v + static_cast<ulong>(head) * static_cast<ulong>(head_dim);

    float qu_reg[8];
    float qv_reg[8];
    float acc[8];
    const uint n_iters = (head_dim + 31u) / 32u;
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        float qval = (d < head_dim) ? q_ptr[d] : 0.0f;
        qu_reg[j] = (d < head_dim) ? (qval + u_ptr[d]) : 0.0f;
        qv_reg[j] = (d < head_dim) ? (qval + v_bias_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0u; k_pos < seq_len; ++k_pos) {
        const ulong kv_off = b_base + static_cast<ulong>(k_pos) * static_cast<ulong>(row_stride)
            + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
        const ulong p_off = static_cast<ulong>(k_pos) * static_cast<ulong>(row_stride)
            + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
        const float* k_ptr = k + kv_off;
        const float* p_ptr = p + p_off;
        float dot_ac = 0.0f;
        float dot_bd = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) {
                dot_ac = fmaf(qu_reg[j], k_ptr[d], dot_ac);
                dot_bd = fmaf(qv_reg[j], p_ptr[d], dot_bd);
            }
        }
        float score = (simd_sum(dot_ac) + simd_sum(dot_bd)) * scale;
        if (has_bias != 0u) score += bias_row[k_pos];

        const float new_max = (k_pos == 0u) ? score : fmaxf(running_max, score);
        const float alpha = (k_pos == 0u) ? 0.0f : __expf(running_max - new_max);
        const float w = __expf(score - new_max);
        running_sum = fmaf(running_sum, alpha, w);
        running_max = new_max;

        const float* v_ptr = v + kv_off;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) acc[j] = fmaf(acc[j], alpha, w * v_ptr[d]);
        }
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    float* out_ptr = out + b_base + static_cast<ulong>(q_pos) * static_cast<ulong>(row_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        if (d < head_dim) out_ptr[d] = acc[j] * inv_sum;
    }
}

// ============================================================================
// BF16 Fused QKV Split + Traditional RoPE & Tiled FlashAttention-2
// ============================================================================

TENSA_KERNEL split_qkv_rope_traditional_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* qkv,
    bf16_t* q_out,
    bf16_t* k_out,
    bf16_t* v_out,
    const float* cos_table,
    const float* sin_table,
    uint seq_len,
    uint num_heads,
    uint head_dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_d = head_dim >> 1;
    const uint pair = gid.x;
    const uint h_all = gid.y;
    const uint bl = gid.z;
    if (pair >= half_d || h_all >= 3u * num_heads || bl >= threads_per_grid().z) return;

    const ulong src_base = (static_cast<ulong>(bl) * static_cast<ulong>(3u * num_heads) + static_cast<ulong>(h_all)) * static_cast<ulong>(head_dim) + static_cast<ulong>(pair * 2u);
    const bf16_t b0 = __ldg(qkv + src_base);
    const bf16_t b1 = __ldg(qkv + src_base + 1u);

    if (h_all < 2u * num_heads) {
        const uint h = (h_all < num_heads) ? h_all : (h_all - num_heads);
        const uint l = bl % seq_len;
        const ulong t_idx = static_cast<ulong>(l) * static_cast<ulong>(half_d) + static_cast<ulong>(pair);
        const float c = __ldg(cos_table + t_idx);
        const float s = __ldg(sin_table + t_idx);
        const float x0 = bf16_to_f32(b0);
        const float x1 = bf16_to_f32(b1);
        const bf16_t o0 = f32_to_bf16(fmaf(x0, c, -x1 * s));
        const bf16_t o1 = f32_to_bf16(fmaf(x0, s,  x1 * c));
        const ulong dst_base = (static_cast<ulong>(bl) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim) + static_cast<ulong>(pair * 2u);
        bf16_t* dst = (h_all < num_heads) ? q_out : k_out;
        dst[dst_base]      = o0;
        dst[dst_base + 1u] = o1;
    } else {
        const uint h = h_all - 2u * num_heads;
        const ulong dst_base = (static_cast<ulong>(bl) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim) + static_cast<ulong>(pair * 2u);
        v_out[dst_base]      = b0;
        v_out[dst_base + 1u] = b1;
    }
}

// Tiled bidirectional FlashAttention-2 in BF16 for head_dim == 64 (BQ=32, BK=32, 4 warps = 128 threads,
// each warp handles 8 queries). Grid: (H_q, ceil(L_q / 32), B), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 2) sdpa_full_d64_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    uint batch,
    uint l_q,
    uint l_k,
    uint num_heads,
    uint num_kv_heads,
    float scale
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint D = 64u;
    constexpr uint D_PAD = 68u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint head = tgid.x;
    const uint q_base = tgid.y * BQ;
    const uint b = tgid.z;
    if (head >= num_heads || q_base >= l_q || b >= batch) return;

    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = tid >> 5;
    const uint lane = tid & 31u;
    const uint kv_head = head / (num_heads / num_kv_heads);
    const uint q_stride = num_heads * D;
    const uint kv_stride = num_kv_heads * D;
    const ulong b_q_base = static_cast<ulong>(b) * static_cast<ulong>(l_q) * static_cast<ulong>(q_stride);
    const ulong b_kv_base = static_cast<ulong>(b) * static_cast<ulong>(l_k) * static_cast<ulong>(kv_stride);

    float q0[8], q1[8], acc0[8], acc1[8], rmax[8], rsum[8];
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint qp = q_base + sgitg * 8u + r;
        if (qp < l_q) {
            const bf16_t* qp_ptr = q + b_q_base + static_cast<ulong>(qp) * static_cast<ulong>(q_stride) + static_cast<ulong>(head) * static_cast<ulong>(D);
            q0[r] = bf16_to_f32(__ldg(qp_ptr + lane));
            q1[r] = bf16_to_f32(__ldg(qp_ptr + lane + 32u));
        } else {
            q0[r] = 0.f; q1[r] = 0.f;
        }
        acc0[r] = 0.f; acc1[r] = 0.f;
        rmax[r] = -1e30f; rsum[r] = 0.f;
    }

    __shared__ float sK[BK * D_PAD];
    __shared__ float sV[BK * D_PAD];

    for (uint k_base = 0u; k_base < l_k; k_base += BK) {
        const uint k_lim = (k_base + BK <= l_k) ? BK : (l_k - k_base);
        for (uint idx = tid; idx < BK * D; idx += 128u) {
            const uint kk = idx >> 6;
            const uint d = idx & 63u;
            if (kk < k_lim) {
                const ulong kv_off = b_kv_base + static_cast<ulong>(k_base + kk) * static_cast<ulong>(kv_stride) + static_cast<ulong>(kv_head) * static_cast<ulong>(D) + static_cast<ulong>(d);
                sK[kk * D_PAD + d] = bf16_to_f32(__ldg(k + kv_off));
                sV[kk * D_PAD + d] = bf16_to_f32(__ldg(v + kv_off));
            }
        }
        __syncthreads();

        for (uint kk = 0u; kk < k_lim; ++kk) {
            const float k0 = sK[kk * D_PAD + lane];
            const float k1 = sK[kk * D_PAD + lane + 32u];
            const float v0 = sV[kk * D_PAD + lane];
            const float v1 = sV[kk * D_PAD + lane + 32u];
#pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                const float dot_val = fmaf(q0[r], k0, q1[r] * k1);
                const float sc = simd_sum(dot_val) * scale;
                const float nm = (k_base == 0u && kk == 0u) ? sc : fmaxf(rmax[r], sc);
                const float a = (k_base == 0u && kk == 0u) ? 0.f : __expf(rmax[r] - nm);
                const float w = __expf(sc - nm);
                rsum[r] = fmaf(rsum[r], a, w);
                rmax[r] = nm;
                acc0[r] = fmaf(acc0[r], a, w * v0);
                acc1[r] = fmaf(acc1[r], a, w * v1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint qp = q_base + sgitg * 8u + r;
        if (qp < l_q) {
            const float inv_s = (rsum[r] > 0.f) ? (1.f / rsum[r]) : 0.f;
            bf16_t* dst = out + b_q_base + static_cast<ulong>(qp) * static_cast<ulong>(q_stride) + static_cast<ulong>(head) * static_cast<ulong>(D);
            dst[lane]       = f32_to_bf16(acc0[r] * inv_s);
            dst[lane + 32u] = f32_to_bf16(acc1[r] * inv_s);
        }
    }
}
