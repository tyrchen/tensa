#include "tensa_bf16_compat.h"

// ============================================================================
// LongRoPE, KV-Cache Write, Causal GQA SDPA, and Full Bidirectional SDPA
// All tensors in row-major `[B, L, H, D]` layout (zero transposes required).
// ============================================================================

/// Applies precomputed LongRoPE `(cos, sin)` (`[table_len, D]` F32) in-place to
/// `x[B, L, H, D]` in BF16, using the exact `rotate_half` convention:
///   out[d]        = x[d] * cos[d] - x[d + half] * sin[d]
///   out[d + half] = x[d + half] * cos[d + half] + x[d] * sin[d + half]
/// Grid: (D/2, H, B * L).
kernel void apply_rope_bf16(
    device bf16_t* x [[buffer(0)]],
    device const float* cos_table [[buffer(1)]],
    device const float* sin_table [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& num_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& pos_offset [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint d = gid.x;
    uint h = gid.y;
    uint bl = gid.z;
    if (d >= half_d || h >= num_heads) return;

    uint l = bl % seq_len;
    uint pos = pos_offset + l;

    ulong base = ((ulong)bl * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
    ulong table_base = (ulong)pos * (ulong)head_dim;

    float x0 = bf16_to_f32(x[base + d]);
    float x1 = bf16_to_f32(x[base + d + half_d]);
    float c0 = cos_table[table_base + d];
    float s0 = sin_table[table_base + d];
    float c1 = cos_table[table_base + d + half_d];
    float s1 = sin_table[table_base + d + half_d];

    x[base + d]          = f32_to_bf16(fma(x0, c0, -x1 * s0));
    x[base + d + half_d] = f32_to_bf16(fma(x1, c1,  x0 * s1));
}

/// Copies `L` new K/V steps `[L, H_kv, D]` into pre-allocated KV cache `[max_seq, H_kv, D]`
/// starting at `pos_offset`.
kernel void kv_cache_write_bf16(
    device const bf16_t* k_in [[buffer(0)]],
    device const bf16_t* v_in [[buffer(1)]],
    device bf16_t* k_cache [[buffer(2)]],
    device bf16_t* v_cache [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& kv_stride [[buffer(5)]],
    constant uint& pos_offset [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint l = gid.y;
    if (c >= kv_stride || l >= seq_len) return;
    ulong src_idx = (ulong)l * (ulong)kv_stride + (ulong)c;
    ulong dst_idx = (ulong)(pos_offset + l) * (ulong)kv_stride + (ulong)c;
    k_cache[dst_idx] = k_in[src_idx];
    v_cache[dst_idx] = v_in[src_idx];
}

/// Fused QKV split + optional LongRoPE + direct write into Q and K/V buffers (or KV cache).
/// - `qkv`: `[B * L, (H_q + 2 * H_kv) * D]` BF16
/// - `q_out`: `[B * L, H_q * D]` BF16
/// - `k_dst`, `v_dst`: `[>= kv_pos_offset + B * L, H_kv * D]` BF16
/// Grid: `(D/2, H_q + 2 * H_kv, B * L)`.
kernel void split_qkv_rope_bf16(
    device const bf16_t* qkv [[buffer(0)]],
    device bf16_t* q_out [[buffer(1)]],
    device bf16_t* k_dst [[buffer(2)]],
    device bf16_t* v_dst [[buffer(3)]],
    device const float* cos_table [[buffer(4)]],
    device const float* sin_table [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    constant uint& num_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant uint& rope_offset [[buffer(10)]],
    constant uint& kv_pos_offset [[buffer(11)]],
    constant uint& apply_rope [[buffer(12)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint total_heads = num_heads + 2u * num_kv_heads;
    uint d = gid.x;
    uint h = gid.y;
    uint bl = gid.z;
    if (d >= half_d || h >= total_heads) return;

    ulong qkv_row_stride = (ulong)total_heads * (ulong)head_dim;
    ulong src_base = (ulong)bl * qkv_row_stride + (ulong)h * (ulong)head_dim;
    bf16_t b0 = qkv[src_base + d];
    bf16_t b1 = qkv[src_base + d + half_d];

    if (h < num_heads) {
        ulong dst_base = ((ulong)bl * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
        if (apply_rope != 0u) {
            uint pos = rope_offset + (bl % seq_len);
            ulong tbase = (ulong)pos * (ulong)head_dim;
            float x0 = bf16_to_f32(b0);
            float x1 = bf16_to_f32(b1);
            q_out[dst_base + d]          = f32_to_bf16(fma(x0, cos_table[tbase + d], -x1 * sin_table[tbase + d]));
            q_out[dst_base + d + half_d] = f32_to_bf16(fma(x1, cos_table[tbase + d + half_d], x0 * sin_table[tbase + d + half_d]));
        } else {
            q_out[dst_base + d]          = b0;
            q_out[dst_base + d + half_d] = b1;
        }
    } else if (h < num_heads + num_kv_heads) {
        uint kh = h - num_heads;
        ulong dst_base = ((ulong)(kv_pos_offset + bl) * (ulong)num_kv_heads + (ulong)kh) * (ulong)head_dim;
        if (apply_rope != 0u) {
            uint pos = rope_offset + (bl % seq_len);
            ulong tbase = (ulong)pos * (ulong)head_dim;
            float x0 = bf16_to_f32(b0);
            float x1 = bf16_to_f32(b1);
            k_dst[dst_base + d]          = f32_to_bf16(fma(x0, cos_table[tbase + d], -x1 * sin_table[tbase + d]));
            k_dst[dst_base + d + half_d] = f32_to_bf16(fma(x1, cos_table[tbase + d + half_d], x0 * sin_table[tbase + d + half_d]));
        } else {
            k_dst[dst_base + d]          = b0;
            k_dst[dst_base + d + half_d] = b1;
        }
    } else {
        uint vh = h - num_heads - num_kv_heads;
        ulong dst_base = ((ulong)(kv_pos_offset + bl) * (ulong)num_kv_heads + (ulong)vh) * (ulong)head_dim;
        v_dst[dst_base + d]          = b0;
        v_dst[dst_base + d + half_d] = b1;
    }
}

/// Graph-invariant fused QKV split + LongRoPE + KV write reading both `rope_offset` and
/// `kv_pos_offset` from device buffer `pos_dev[0]` (zero scalar param updates per decode step).
kernel void split_qkv_rope_devpos_bf16(
    device const bf16_t* qkv [[buffer(0)]],
    device bf16_t* q_out [[buffer(1)]],
    device bf16_t* k_dst [[buffer(2)]],
    device bf16_t* v_dst [[buffer(3)]],
    device const float* cos_table [[buffer(4)]],
    device const float* sin_table [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    constant uint& num_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    device const uint* pos_dev [[buffer(10)]],
    constant uint& apply_rope [[buffer(11)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint total_heads = num_heads + 2u * num_kv_heads;
    uint d = gid.x;
    uint h = gid.y;
    uint bl = gid.z;
    if (d >= half_d || h >= total_heads) return;

    uint pos_off = pos_dev[0];
    ulong qkv_row_stride = (ulong)total_heads * (ulong)head_dim;
    ulong src_base = (ulong)bl * qkv_row_stride + (ulong)h * (ulong)head_dim;
    bf16_t b0 = qkv[src_base + d];
    bf16_t b1 = qkv[src_base + d + half_d];

    if (h < num_heads) {
        ulong dst_base = ((ulong)bl * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
        if (apply_rope != 0u) {
            uint pos = pos_off + (bl % seq_len);
            ulong tbase = (ulong)pos * (ulong)head_dim;
            float x0 = bf16_to_f32(b0);
            float x1 = bf16_to_f32(b1);
            q_out[dst_base + d]          = f32_to_bf16(fma(x0, cos_table[tbase + d], -x1 * sin_table[tbase + d]));
            q_out[dst_base + d + half_d] = f32_to_bf16(fma(x1, cos_table[tbase + d + half_d], x0 * sin_table[tbase + d + half_d]));
        } else {
            q_out[dst_base + d]          = b0;
            q_out[dst_base + d + half_d] = b1;
        }
    } else if (h < num_heads + num_kv_heads) {
        uint kh = h - num_heads;
        ulong dst_base = ((ulong)(pos_off + bl) * (ulong)num_kv_heads + (ulong)kh) * (ulong)head_dim;
        if (apply_rope != 0u) {
            uint pos = pos_off + (bl % seq_len);
            ulong tbase = (ulong)pos * (ulong)head_dim;
            float x0 = bf16_to_f32(b0);
            float x1 = bf16_to_f32(b1);
            k_dst[dst_base + d]          = f32_to_bf16(fma(x0, cos_table[tbase + d], -x1 * sin_table[tbase + d]));
            k_dst[dst_base + d + half_d] = f32_to_bf16(fma(x1, cos_table[tbase + d + half_d], x0 * sin_table[tbase + d + half_d]));
        } else {
            k_dst[dst_base + d]          = b0;
            k_dst[dst_base + d + half_d] = b1;
        }
    } else {
        uint vh = h - num_heads - num_kv_heads;
        ulong dst_base = ((ulong)(pos_off + bl) * (ulong)num_kv_heads + (ulong)vh) * (ulong)head_dim;
        v_dst[dst_base + d]          = b0;
        v_dst[dst_base + d + half_d] = b1;
    }
}

/// Causal GQA Scaled Dot-Product Attention (`B == 1`):
/// - `q`: `[L_q, H_q, D]` BF16
/// - `k_cache`, `v_cache`: `[>= total_kv_len, H_kv, D]` BF16
/// - `out`: `[L_q, H_q, D]` BF16
/// Grid: `(H_q, L_q, 1)` threadgroups, Threadgroup: `(32, 1, 1)` (1 simdgroup per (head, q_pos)).
/// Supports `head_dim <= 256` (register-resident, FP32 online softmax).
kernel void sdpa_causal_gqa_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k_cache [[buffer(1)]],
    device const bf16_t* v_cache [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& l_q [[buffer(4)]],
    constant uint& total_kv_len [[buffer(5)]],
    constant uint& q_offset [[buffer(6)]],
    constant uint& num_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    if (head >= num_heads || q_pos >= l_q) return;

    uint kv_head = head / (num_heads / num_kv_heads);
    uint max_k = min(total_kv_len, q_offset + q_pos + 1);
    uint kv_row_stride = num_kv_heads * head_dim;

    device const bf16_t* q_ptr = q + ((ulong)q_pos * (ulong)num_heads + (ulong)head) * (ulong)head_dim;

    float q_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? bf16_to_f32(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0; k_pos < max_k; ++k_pos) {
        ulong kv_base = (ulong)k_pos * (ulong)kv_row_stride + (ulong)kv_head * (ulong)head_dim;
        device const bf16_t* k_ptr = k_cache + kv_base;
        float dot_val = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                dot_val = fma(q_reg[j], bf16_to_f32(k_ptr[d]), dot_val);
            }
        }
        float score = simd_sum(dot_val) * scale;
        float new_max = (k_pos == 0) ? score : max(running_max, score);
        float alpha = (k_pos == 0) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_sum = fma(running_sum, alpha, w);
        running_max = new_max;

        device const bf16_t* v_ptr = v_cache + kv_base;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                acc[j] = fma(acc[j], alpha, w * bf16_to_f32(v_ptr[d]));
            }
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device bf16_t* out_ptr = out + ((ulong)q_pos * (ulong)num_heads + (ulong)head) * (ulong)head_dim;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) {
            out_ptr[d] = f32_to_bf16(acc[j] * inv_sum);
        }
    }
}

/// Graph-invariant Causal GQA SDPA reading `total_kv_len` and `q_offset` from device buffers
/// (`kv_len_dev[0]` and `pos_dev[0]`, zero scalar param updates per decode step).
kernel void sdpa_causal_gqa_devlen_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k_cache [[buffer(1)]],
    device const bf16_t* v_cache [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& l_q [[buffer(4)]],
    device const uint* kv_len_dev [[buffer(5)]],
    device const uint* pos_dev [[buffer(6)]],
    constant uint& num_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    if (head >= num_heads || q_pos >= l_q) return;

    uint total_kv_len = kv_len_dev[0];
    uint q_offset = pos_dev[0];
    uint kv_head = head / (num_heads / num_kv_heads);
    uint max_k = min(total_kv_len, q_offset + q_pos + 1);
    uint kv_row_stride = num_kv_heads * head_dim;

    device const bf16_t* q_ptr = q + ((ulong)q_pos * (ulong)num_heads + (ulong)head) * (ulong)head_dim;

    float q_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? bf16_to_f32(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0; k_pos < max_k; ++k_pos) {
        ulong kv_base = (ulong)k_pos * (ulong)kv_row_stride + (ulong)kv_head * (ulong)head_dim;
        device const bf16_t* k_ptr = k_cache + kv_base;
        float dot_val = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                dot_val = fma(q_reg[j], bf16_to_f32(k_ptr[d]), dot_val);
            }
        }
        float score = simd_sum(dot_val) * scale;
        float new_max = (k_pos == 0) ? score : max(running_max, score);
        float alpha = (k_pos == 0) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_sum = fma(running_sum, alpha, w);
        running_max = new_max;

        device const bf16_t* v_ptr = v_cache + kv_base;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                acc[j] = fma(acc[j], alpha, w * bf16_to_f32(v_ptr[d]));
            }
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device bf16_t* out_ptr = out + ((ulong)q_pos * (ulong)num_heads + (ulong)head) * (ulong)head_dim;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) {
            out_ptr[d] = f32_to_bf16(acc[j] * inv_sum);
        }
    }
}

/// Non-causal bidirectional GQA/MHA Scaled Dot-Product Attention for batched `[B, L, H, D]`
/// (used by `LocEnc` and `LocDiT V2`).
/// Grid: `(H_q, L, B)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void sdpa_full_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    uint b = tgid.z;
    if (head >= num_heads || q_pos >= seq_len || b >= batch) return;

    uint kv_head = head / (num_heads / num_kv_heads);
    uint q_row_stride = num_heads * head_dim;
    uint kv_row_stride = num_kv_heads * head_dim;
    ulong b_q_base = (ulong)b * (ulong)seq_len * (ulong)q_row_stride;
    ulong b_kv_base = (ulong)b * (ulong)seq_len * (ulong)kv_row_stride;

    device const bf16_t* q_ptr = q + b_q_base + (ulong)q_pos * (ulong)q_row_stride + (ulong)head * (ulong)head_dim;

    float q_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? bf16_to_f32(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0; k_pos < seq_len; ++k_pos) {
        ulong kv_off = b_kv_base + (ulong)k_pos * (ulong)kv_row_stride + (ulong)kv_head * (ulong)head_dim;
        device const bf16_t* k_ptr = k + kv_off;
        float dot_val = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                dot_val = fma(q_reg[j], bf16_to_f32(k_ptr[d]), dot_val);
            }
        }
        float score = simd_sum(dot_val) * scale;
        float new_max = (k_pos == 0) ? score : max(running_max, score);
        float alpha = (k_pos == 0) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_sum = fma(running_sum, alpha, w);
        running_max = new_max;

        device const bf16_t* v_ptr = v + kv_off;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                acc[j] = fma(acc[j], alpha, w * bf16_to_f32(v_ptr[d]));
            }
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device bf16_t* out_ptr = out + b_q_base + (ulong)q_pos * (ulong)q_row_stride + (ulong)head * (ulong)head_dim;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) {
            out_ptr[d] = f32_to_bf16(acc[j] * inv_sum);
        }
    }
}
