#include "common.cuh"

// ============================================================================
// LongRoPE, KV-Cache Write, Causal GQA SDPA, and Full Bidirectional SDPA
// All tensors in row-major `[B, L, H, D]` layout (zero transposes required).
// ============================================================================

/// Applies precomputed LongRoPE `(cos, sin)` (`[table_len, D]` F32) in-place to
/// `x[B, L, H, D]` in BF16, using the exact `rotate_half` convention:
///   out[d]        = x[d] * cos[d] - x[d + half] * sin[d]
///   out[d + half] = x[d + half] * cos[d + half] + x[d] * sin[d + half]
/// Grid: (D/2, H, B * L).
TENSA_KERNEL apply_rope_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    const float* cos_table,
    const float* sin_table,
    uint seq_len,
    uint num_heads,
    uint head_dim,
    uint pos_offset
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_d = head_dim >> 1;
    const uint d = gid.x;
    const uint h = gid.y;
    const uint bl = gid.z;
    if (d >= half_d || h >= num_heads || bl >= threads_per_grid().z) return;

    const uint l = bl % seq_len;
    const uint pos = pos_offset + l;

    const ulong base = (static_cast<ulong>(bl) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
    const ulong table_base = static_cast<ulong>(pos) * static_cast<ulong>(head_dim);

    const float x0 = bf16_to_f32(x[base + d]);
    const float x1 = bf16_to_f32(x[base + d + half_d]);
    const float c0 = cos_table[table_base + d];
    const float s0 = sin_table[table_base + d];
    const float c1 = cos_table[table_base + d + half_d];
    const float s1 = sin_table[table_base + d + half_d];

    x[base + d]          = f32_to_bf16(fmaf(x0, c0, -x1 * s0));
    x[base + d + half_d] = f32_to_bf16(fmaf(x1, c1,  x0 * s1));
}

/// Copies `L` new K/V steps `[L, H_kv, D]` into pre-allocated KV cache `[max_seq, H_kv, D]`
/// starting at `pos_offset`.
TENSA_KERNEL kv_cache_write_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* k_in,
    const bf16_t* v_in,
    bf16_t* k_cache,
    bf16_t* v_cache,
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

TENSA_KERNEL split_qkv_rope_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* qkv,
    bf16_t* q_out,
    bf16_t* k_dst,
    bf16_t* v_dst,
    const float* cos_table,
    const float* sin_table,
    uint seq_len,
    uint num_heads,
    uint num_kv_heads,
    uint head_dim,
    uint rope_offset,
    uint kv_pos_offset,
    uint apply_rope
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_d = head_dim >> 1;
    const uint total_heads = num_heads + 2u * num_kv_heads;
    const uint d = gid.x;
    const uint h = gid.y;
    const uint bl = gid.z;
    if (d >= half_d || h >= total_heads || bl >= threads_per_grid().z) return;

    const ulong qkv_row_stride = static_cast<ulong>(total_heads) * static_cast<ulong>(head_dim);
    const ulong src_base = static_cast<ulong>(bl) * qkv_row_stride + static_cast<ulong>(h) * static_cast<ulong>(head_dim);
    const bf16_t b0 = qkv[src_base + d];
    const bf16_t b1 = qkv[src_base + d + half_d];

    if (h < num_heads) {
        const ulong dst_base = (static_cast<ulong>(bl) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
        if (apply_rope != 0u) {
            const uint pos = rope_offset + (bl % seq_len);
            const ulong tbase = static_cast<ulong>(pos) * static_cast<ulong>(head_dim);
            const float x0 = bf16_to_f32(b0);
            const float x1 = bf16_to_f32(b1);
            q_out[dst_base + d]          = f32_to_bf16(fmaf(x0, cos_table[tbase + d], -x1 * sin_table[tbase + d]));
            q_out[dst_base + d + half_d] = f32_to_bf16(fmaf(x1, cos_table[tbase + d + half_d], x0 * sin_table[tbase + d + half_d]));
        } else {
            q_out[dst_base + d]          = b0;
            q_out[dst_base + d + half_d] = b1;
        }
    } else if (h < num_heads + num_kv_heads) {
        const uint kh = h - num_heads;
        const ulong dst_base = (static_cast<ulong>(kv_pos_offset + bl) * static_cast<ulong>(num_kv_heads) + static_cast<ulong>(kh)) * static_cast<ulong>(head_dim);
        if (apply_rope != 0u) {
            const uint pos = rope_offset + (bl % seq_len);
            const ulong tbase = static_cast<ulong>(pos) * static_cast<ulong>(head_dim);
            const float x0 = bf16_to_f32(b0);
            const float x1 = bf16_to_f32(b1);
            k_dst[dst_base + d]          = f32_to_bf16(fmaf(x0, cos_table[tbase + d], -x1 * sin_table[tbase + d]));
            k_dst[dst_base + d + half_d] = f32_to_bf16(fmaf(x1, cos_table[tbase + d + half_d], x0 * sin_table[tbase + d + half_d]));
        } else {
            k_dst[dst_base + d]          = b0;
            k_dst[dst_base + d + half_d] = b1;
        }
    } else {
        const uint vh = h - num_heads - num_kv_heads;
        const ulong dst_base = (static_cast<ulong>(kv_pos_offset + bl) * static_cast<ulong>(num_kv_heads) + static_cast<ulong>(vh)) * static_cast<ulong>(head_dim);
        v_dst[dst_base + d]          = b0;
        v_dst[dst_base + d + half_d] = b1;
    }
}

TENSA_KERNEL split_qkv_rope_devpos_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* qkv,
    bf16_t* q_out,
    bf16_t* k_dst,
    bf16_t* v_dst,
    const float* cos_table,
    const float* sin_table,
    uint seq_len,
    uint num_heads,
    uint num_kv_heads,
    uint head_dim,
    const uint* pos_dev,
    uint apply_rope
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_d = head_dim >> 1;
    const uint total_heads = num_heads + 2u * num_kv_heads;
    const uint d = gid.x;
    const uint h = gid.y;
    const uint bl = gid.z;
    if (d >= half_d || h >= total_heads || bl >= threads_per_grid().z) return;

    const uint pos_off = pos_dev[0];
    const ulong qkv_row_stride = static_cast<ulong>(total_heads) * static_cast<ulong>(head_dim);
    const ulong src_base = static_cast<ulong>(bl) * qkv_row_stride + static_cast<ulong>(h) * static_cast<ulong>(head_dim);
    const bf16_t b0 = qkv[src_base + d];
    const bf16_t b1 = qkv[src_base + d + half_d];

    if (h < num_heads) {
        const ulong dst_base = (static_cast<ulong>(bl) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
        if (apply_rope != 0u) {
            const uint pos = pos_off + (bl % seq_len);
            const ulong tbase = static_cast<ulong>(pos) * static_cast<ulong>(head_dim);
            const float x0 = bf16_to_f32(b0);
            const float x1 = bf16_to_f32(b1);
            q_out[dst_base + d]          = f32_to_bf16(fmaf(x0, cos_table[tbase + d], -x1 * sin_table[tbase + d]));
            q_out[dst_base + d + half_d] = f32_to_bf16(fmaf(x1, cos_table[tbase + d + half_d], x0 * sin_table[tbase + d + half_d]));
        } else {
            q_out[dst_base + d]          = b0;
            q_out[dst_base + d + half_d] = b1;
        }
    } else if (h < num_heads + num_kv_heads) {
        const uint kh = h - num_heads;
        const ulong dst_base = (static_cast<ulong>(pos_off + bl) * static_cast<ulong>(num_kv_heads) + static_cast<ulong>(kh)) * static_cast<ulong>(head_dim);
        if (apply_rope != 0u) {
            const uint pos = pos_off + (bl % seq_len);
            const ulong tbase = static_cast<ulong>(pos) * static_cast<ulong>(head_dim);
            const float x0 = bf16_to_f32(b0);
            const float x1 = bf16_to_f32(b1);
            k_dst[dst_base + d]          = f32_to_bf16(fmaf(x0, cos_table[tbase + d], -x1 * sin_table[tbase + d]));
            k_dst[dst_base + d + half_d] = f32_to_bf16(fmaf(x1, cos_table[tbase + d + half_d], x0 * sin_table[tbase + d + half_d]));
        } else {
            k_dst[dst_base + d]          = b0;
            k_dst[dst_base + d + half_d] = b1;
        }
    } else {
        const uint vh = h - num_heads - num_kv_heads;
        const ulong dst_base = (static_cast<ulong>(pos_off + bl) * static_cast<ulong>(num_kv_heads) + static_cast<ulong>(vh)) * static_cast<ulong>(head_dim);
        v_dst[dst_base + d]          = b0;
        v_dst[dst_base + d + half_d] = b1;
    }
}

/// Causal GQA Scaled Dot-Product Attention (`B == 1`):
/// - `q`: `[L_q, H_q, D]` BF16
/// - `k_cache`, `v_cache`: `[>= total_kv_len, H_kv, D]` BF16
/// - `out`: `[L_q, H_q, D]` BF16
/// Grid: `(H_q, L_q, 1)` threadgroups, Threadgroup: `(32, 1, 1)` (1 warp per (head, q_pos)).
/// Supports `head_dim <= 256` (register-resident, FP32 online softmax).
TENSA_KERNEL sdpa_causal_gqa_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k_cache,
    const bf16_t* v_cache,
    bf16_t* out,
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
    const uint causal_end = q_offset + q_pos + 1u;
    const uint max_k = (total_kv_len < causal_end) ? total_kv_len : causal_end;
    const uint kv_row_stride = num_kv_heads * head_dim;

    const bf16_t* q_ptr = q + (static_cast<ulong>(q_pos) * static_cast<ulong>(num_heads) + static_cast<ulong>(head)) * static_cast<ulong>(head_dim);

    float q_reg[8];
    float acc[8];
    const uint n_iters = (head_dim + 31u) / 32u;
    for (uint j = 0; j < n_iters; ++j) {
        const uint d = j * 32u + lane;
        q_reg[j] = (d < head_dim) ? bf16_to_f32(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0; k_pos < max_k; ++k_pos) {
        const ulong kv_base = static_cast<ulong>(k_pos) * static_cast<ulong>(kv_row_stride) + static_cast<ulong>(kv_head) * static_cast<ulong>(head_dim);
        const bf16_t* k_ptr = k_cache + kv_base;
        float dot_val = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            const uint d = j * 32u + lane;
            if (d < head_dim) {
                dot_val = fmaf(q_reg[j], bf16_to_f32(k_ptr[d]), dot_val);
            }
        }
        const float score = simd_sum(dot_val) * scale;
        const float new_max = (k_pos == 0u) ? score : fmaxf(running_max, score);
        const float alpha = (k_pos == 0u) ? 0.0f : expf(running_max - new_max);
        const float w = expf(score - new_max);
        running_sum = fmaf(running_sum, alpha, w);
        running_max = new_max;

        const bf16_t* v_ptr = v_cache + kv_base;
        for (uint j = 0; j < n_iters; ++j) {
            const uint d = j * 32u + lane;
            if (d < head_dim) {
                acc[j] = fmaf(acc[j], alpha, w * bf16_to_f32(v_ptr[d]));
            }
        }
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    bf16_t* out_ptr = out + (static_cast<ulong>(q_pos) * static_cast<ulong>(num_heads) + static_cast<ulong>(head)) * static_cast<ulong>(head_dim);
    for (uint j = 0; j < n_iters; ++j) {
        const uint d = j * 32u + lane;
        if (d < head_dim) {
            out_ptr[d] = f32_to_bf16(acc[j] * inv_sum);
        }
    }
}

TENSA_KERNEL sdpa_causal_gqa_devlen_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k_cache,
    const bf16_t* v_cache,
    bf16_t* out,
    uint l_q,
    const uint* kv_len_dev,
    const uint* pos_dev,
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

    const uint total_kv_len = kv_len_dev[0];
    const uint q_offset = pos_dev[0];
    const uint kv_head = head / (num_heads / num_kv_heads);
    const uint causal_end = q_offset + q_pos + 1u;
    const uint max_k = (total_kv_len < causal_end) ? total_kv_len : causal_end;
    const uint kv_row_stride = num_kv_heads * head_dim;

    const bf16_t* q_ptr = q + (static_cast<ulong>(q_pos) * static_cast<ulong>(num_heads) + static_cast<ulong>(head)) * static_cast<ulong>(head_dim);

    float q_reg[8];
    float acc[8];
    const uint n_iters = (head_dim + 31u) / 32u;
    for (uint j = 0; j < n_iters; ++j) {
        const uint d = j * 32u + lane;
        q_reg[j] = (d < head_dim) ? bf16_to_f32(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0; k_pos < max_k; ++k_pos) {
        const ulong kv_base = static_cast<ulong>(k_pos) * static_cast<ulong>(kv_row_stride) + static_cast<ulong>(kv_head) * static_cast<ulong>(head_dim);
        const bf16_t* k_ptr = k_cache + kv_base;
        float dot_val = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            const uint d = j * 32u + lane;
            if (d < head_dim) {
                dot_val = fmaf(q_reg[j], bf16_to_f32(k_ptr[d]), dot_val);
            }
        }
        const float score = simd_sum(dot_val) * scale;
        const float new_max = (k_pos == 0u) ? score : fmaxf(running_max, score);
        const float alpha = (k_pos == 0u) ? 0.0f : expf(running_max - new_max);
        const float w = expf(score - new_max);
        running_sum = fmaf(running_sum, alpha, w);
        running_max = new_max;

        const bf16_t* v_ptr = v_cache + kv_base;
        for (uint j = 0; j < n_iters; ++j) {
            const uint d = j * 32u + lane;
            if (d < head_dim) {
                acc[j] = fmaf(acc[j], alpha, w * bf16_to_f32(v_ptr[d]));
            }
        }
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    bf16_t* out_ptr = out + (static_cast<ulong>(q_pos) * static_cast<ulong>(num_heads) + static_cast<ulong>(head)) * static_cast<ulong>(head_dim);
    for (uint j = 0; j < n_iters; ++j) {
        const uint d = j * 32u + lane;
        if (d < head_dim) {
            out_ptr[d] = f32_to_bf16(acc[j] * inv_sum);
        }
    }
}

/// Non-causal bidirectional GQA/MHA Scaled Dot-Product Attention for batched `[B, L, H, D]`
/// (used by `LocEnc` and `LocDiT V2`).
/// Grid: `(H_q, L, B)` threadgroups, Threadgroup: `(32, 1, 1)`.
TENSA_KERNEL sdpa_full_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    uint batch,
    uint seq_len,
    uint num_heads,
    uint num_kv_heads,
    uint head_dim,
    float scale
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint head = tgid.x;
    const uint q_pos = tgid.y;
    const uint b = tgid.z;
    if (head >= num_heads || q_pos >= seq_len || b >= batch) return;

    const uint kv_head = head / (num_heads / num_kv_heads);
    const uint q_row_stride = num_heads * head_dim;
    const uint kv_row_stride = num_kv_heads * head_dim;
    const ulong b_q_base = static_cast<ulong>(b) * static_cast<ulong>(seq_len) * static_cast<ulong>(q_row_stride);
    const ulong b_kv_base = static_cast<ulong>(b) * static_cast<ulong>(seq_len) * static_cast<ulong>(kv_row_stride);

    const bf16_t* q_ptr = q + b_q_base + static_cast<ulong>(q_pos) * static_cast<ulong>(q_row_stride) + static_cast<ulong>(head) * static_cast<ulong>(head_dim);

    float q_reg[8];
    float acc[8];
    const uint n_iters = (head_dim + 31u) / 32u;
    for (uint j = 0; j < n_iters; ++j) {
        const uint d = j * 32u + lane;
        q_reg[j] = (d < head_dim) ? bf16_to_f32(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0; k_pos < seq_len; ++k_pos) {
        const ulong kv_off = b_kv_base + static_cast<ulong>(k_pos) * static_cast<ulong>(kv_row_stride) + static_cast<ulong>(kv_head) * static_cast<ulong>(head_dim);
        const bf16_t* k_ptr = k + kv_off;
        float dot_val = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            const uint d = j * 32u + lane;
            if (d < head_dim) {
                dot_val = fmaf(q_reg[j], bf16_to_f32(k_ptr[d]), dot_val);
            }
        }
        const float score = simd_sum(dot_val) * scale;
        const float new_max = (k_pos == 0u) ? score : fmaxf(running_max, score);
        const float alpha = (k_pos == 0u) ? 0.0f : expf(running_max - new_max);
        const float w = expf(score - new_max);
        running_sum = fmaf(running_sum, alpha, w);
        running_max = new_max;

        const bf16_t* v_ptr = v + kv_off;
        for (uint j = 0; j < n_iters; ++j) {
            const uint d = j * 32u + lane;
            if (d < head_dim) {
                acc[j] = fmaf(acc[j], alpha, w * bf16_to_f32(v_ptr[d]));
            }
        }
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    bf16_t* out_ptr = out + b_q_base + static_cast<ulong>(q_pos) * static_cast<ulong>(q_row_stride) + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    for (uint j = 0; j < n_iters; ++j) {
        const uint d = j * 32u + lane;
        if (d < head_dim) {
            out_ptr[d] = f32_to_bf16(acc[j] * inv_sum);
        }
    }
}
