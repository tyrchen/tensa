#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// RoPE (traditional interleaved pairs), KV-Cache, Causal/Full SDPA,
// Fused Relative-Key Attention (w2v-bert-2.0) & Transformer-XL Attention (EmoVec)
// All tensors in row-major `[B, L, H, D]` layout (zero transposes required).
// ============================================================================

/// Applies traditional interleaved-pair RoPE (`traditional=true`, pairs `(2i, 2i+1)`) in-place
/// to `x[B, L, H, D]` in FP32 using precomputed `cos_table[max_len, D/2]` & `sin_table[max_len, D/2]`.
/// Grid: `(D/2, H, B * L)`.
kernel void rope_traditional_f32(
    device float* x [[buffer(0)]],
    device const float* cos_table [[buffer(1)]],
    device const float* sin_table [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& num_heads [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    constant uint& pos_offset [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint pair = gid.x;
    uint h = gid.y;
    uint bl = gid.z;
    if (pair >= half_d || h >= num_heads) return;

    uint l = bl % seq_len;
    uint pos = pos_offset + l;

    ulong base = (ulong(bl) * ulong(num_heads) + ulong(h)) * ulong(head_dim) + ulong(pair * 2);
    ulong t_idx = ulong(pos) * ulong(half_d) + ulong(pair);

    float x0 = x[base];
    float x1 = x[base + 1];
    float c = cos_table[t_idx];
    float s = sin_table[t_idx];

    x[base]     = fma(x0, c, -x1 * s);
    x[base + 1] = fma(x0, s,  x1 * c);
}

/// Copies `L` new K/V steps `[L, kv_stride]` into pre-allocated FP32 KV cache
/// `[max_seq, kv_stride]` starting at `pos_offset`.
kernel void kv_cache_write_f32(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device float* k_cache [[buffer(2)]],
    device float* v_cache [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& kv_stride [[buffer(5)]],
    constant uint& pos_offset [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint l = gid.y;
    if (c >= kv_stride || l >= seq_len) return;
    ulong src_idx = ulong(l) * ulong(kv_stride) + ulong(c);
    ulong dst_idx = ulong(pos_offset + l) * ulong(kv_stride) + ulong(c);
    k_cache[dst_idx] = k_in[src_idx];
    v_cache[dst_idx] = v_in[src_idx];
}

/// Causal MHA/GQA Scaled Dot-Product Attention in native FP32 (`B == 1`):
/// - `q`: `[L_q, H_q, D]`
/// - `k_cache`, `v_cache`: `[>= total_kv_len, H_kv, D]`
/// - `out`: `[L_q, H_q, D]`
/// Grid: `(H_q, L_q, 1)` threadgroups, Threadgroup: `(32, 1, 1)` (1 simdgroup per (head, q_pos)).
kernel void sdpa_causal_kv_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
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

    device const float* q_ptr = q + (ulong(q_pos) * ulong(num_heads) + ulong(head)) * ulong(head_dim);

    float q_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0; k_pos < max_k; ++k_pos) {
        ulong kv_base = ulong(k_pos) * ulong(kv_row_stride) + ulong(kv_head) * ulong(head_dim);
        device const float* k_ptr = k_cache + kv_base;
        float dot_val = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                dot_val = fma(q_reg[j], k_ptr[d], dot_val);
            }
        }
        float score = simd_sum(dot_val) * scale;
        float new_max = (k_pos == 0) ? score : max(running_max, score);
        float alpha = (k_pos == 0) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_sum = fma(running_sum, alpha, w);
        running_max = new_max;

        device const float* v_ptr = v_cache + kv_base;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                acc[j] = fma(acc[j], alpha, w * v_ptr[d]);
            }
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device float* out_ptr = out + (ulong(q_pos) * ulong(num_heads) + ulong(head)) * ulong(head_dim);
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) {
            out_ptr[d] = acc[j] * inv_sum;
        }
    }
}

/// Extracts exact causal softmax attention weights `[L_q, total_kv_len]` for a single head
/// (`target_head`) from `q[L_q, H, D]` and `k_cache[total_kv_len, H, D]` (used by `itts align`
/// for GPT alignment heads `L4H10` and `L5H10`).
/// Grid: `(1, L_q, 1)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void gpt_head_attn_weights_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device float* attn_out [[buffer(2)]],
    constant uint& l_q [[buffer(3)]],
    constant uint& total_kv_len [[buffer(4)]],
    constant uint& q_offset [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant uint& target_head [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint q_pos = tgid.y;
    if (q_pos >= l_q) return;

    uint max_k = min(total_kv_len, q_offset + q_pos + 1);
    uint row_stride = num_heads * head_dim;
    device const float* q_ptr = q + ulong(q_pos) * ulong(row_stride) + ulong(target_head) * ulong(head_dim);
    device float* out_row = attn_out + ulong(q_pos) * ulong(total_kv_len);

    float q_reg[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
    }

    // Pass 1: scores & max
    float max_score = -INFINITY;
    for (uint k_pos = 0; k_pos < max_k; ++k_pos) {
        device const float* k_ptr = k_cache + ulong(k_pos) * ulong(row_stride) + ulong(target_head) * ulong(head_dim);
        float dot_val = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) dot_val = fma(q_reg[j], k_ptr[d], dot_val);
        }
        float score = simd_sum(dot_val) * scale;
        if (lane == 0) {
            out_row[k_pos] = score;
            if (score > max_score) max_score = score;
        }
    }
    max_score = simd_broadcast_first(max_score);

    // Pass 2: exp & sum
    float sum_exp = 0.0f;
    for (uint k_pos = lane; k_pos < total_kv_len; k_pos += 32) {
        if (k_pos < max_k) {
            float e = exp(out_row[k_pos] - max_score);
            out_row[k_pos] = e;
            sum_exp += e;
        } else {
            out_row[k_pos] = 0.0f;
        }
    }
    sum_exp = simd_sum(sum_exp);
    float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

    // Pass 3: normalize
    for (uint k_pos = lane; k_pos < max_k; k_pos += 32) {
        out_row[k_pos] *= inv_sum;
    }
}

/// Non-causal bidirectional or cross MHA/GQA Scaled Dot-Product Attention in FP32:
/// - `q`: `[B, L_q, H_q, D]`
/// - `k`, `v`: `[B, L_k, H_kv, D]`
/// - `key_bias`: optional `[B, L_k]` additive mask (0.0 valid, -1e9 masked) when `has_bias != 0`
/// - `out`: `[B, L_q, H_q, D]`
/// Grid: `(H_q, L_q, B)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void sdpa_full_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* key_bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& l_q [[buffer(6)]],
    constant uint& l_k [[buffer(7)]],
    constant uint& num_heads [[buffer(8)]],
    constant uint& num_kv_heads [[buffer(9)]],
    constant uint& head_dim [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    uint b = tgid.z;
    if (head >= num_heads || q_pos >= l_q || b >= batch) return;

    uint kv_head = head / (num_heads / num_kv_heads);
    uint q_row_stride = num_heads * head_dim;
    uint kv_row_stride = num_kv_heads * head_dim;
    ulong b_q_base = ulong(b) * ulong(l_q) * ulong(q_row_stride);
    ulong b_kv_base = ulong(b) * ulong(l_k) * ulong(kv_row_stride);
    device const float* bias_row = key_bias + ulong(b) * ulong(l_k);

    device const float* q_ptr = q + b_q_base + ulong(q_pos) * ulong(q_row_stride) + ulong(head) * ulong(head_dim);

    float q_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0; k_pos < l_k; ++k_pos) {
        ulong kv_off = b_kv_base + ulong(k_pos) * ulong(kv_row_stride) + ulong(kv_head) * ulong(head_dim);
        device const float* k_ptr = k + kv_off;
        float dot_val = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                dot_val = fma(q_reg[j], k_ptr[d], dot_val);
            }
        }
        float score = simd_sum(dot_val) * scale;
        if (has_bias != 0) score += bias_row[k_pos];

        float new_max = (k_pos == 0) ? score : max(running_max, score);
        float alpha = (k_pos == 0) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_sum = fma(running_sum, alpha, w);
        running_max = new_max;

        device const float* v_ptr = v + kv_off;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                acc[j] = fma(acc[j], alpha, w * v_ptr[d]);
            }
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device float* out_ptr = out + b_q_base + ulong(q_pos) * ulong(q_row_stride) + ulong(head) * ulong(head_dim);
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) {
            out_ptr[d] = acc[j] * inv_sum;
        }
    }
}

/// Shared-memory tiled bidirectional / cross MHA/GQA SDPA in FP32 for `head_dim == 64`.
/// Cooperatively loads `BK=16` keys and values into threadgroup memory and reuses them across
/// `BQ=8` queries simultaneously (`8x` DRAM bandwidth reduction vs `sdpa_full_f32`).
/// Grid: `(H_q, ceil(L_q / 8), B)` threadgroups, Threadgroup: `(32, 8, 1)`.
kernel void sdpa_full_d64_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* key_bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& l_q [[buffer(6)]],
    constant uint& l_k [[buffer(7)]],
    constant uint& num_heads [[buffer(8)]],
    constant uint& num_kv_heads [[buffer(9)]],
    constant uint& head_dim [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    constexpr uint BQ = 8;
    constexpr uint BK = 16;
    constexpr uint D = 64;

    uint head = tgid.x;
    uint q_base = tgid.y * BQ;
    uint b = tgid.z;
    if (head >= num_heads || b >= batch) return;

    uint lane = tid.x;
    uint sg = tid.y;
    uint tid_flat = sg * 32u + lane;
    uint q_pos = q_base + sg;
    bool valid_q = (q_pos < l_q);

    uint kv_head = head / (num_heads / num_kv_heads);
    uint q_row_stride = num_heads * D;
    uint kv_row_stride = num_kv_heads * D;
    ulong b_q_base = ulong(b) * ulong(l_q) * ulong(q_row_stride);
    ulong b_kv_base = ulong(b) * ulong(l_k) * ulong(kv_row_stride);
    device const float* bias_row = key_bias + ulong(b) * ulong(l_k);

    float q0 = 0.0f;
    float q1 = 0.0f;
    if (valid_q) {
        device const float* q_ptr = q + b_q_base + ulong(q_pos) * ulong(q_row_stride) + ulong(head) * ulong(D);
        q0 = q_ptr[lane];
        q1 = q_ptr[lane + 32u];
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float running_max = 0.0f;
    float running_sum = 0.0f;

    threadgroup float k_tile[BK * D];
    threadgroup float v_tile[BK * D];
    threadgroup float bias_tile[BK];

    for (uint k_base = 0; k_base < l_k; k_base += BK) {
        uint k_lim = min(BK, l_k - k_base);
        for (uint idx = tid_flat; idx < BK * D; idx += 256u) {
            uint kk = idx >> 6;
            uint dd = idx & 63u;
            if (kk < k_lim) {
                ulong kv_off = b_kv_base + ulong(k_base + kk) * ulong(kv_row_stride) + ulong(kv_head) * ulong(D) + ulong(dd);
                k_tile[idx] = k[kv_off];
                v_tile[idx] = v[kv_off];
            }
        }
        if (tid_flat < BK) {
            bias_tile[tid_flat] = (has_bias != 0 && tid_flat < k_lim) ? bias_row[k_base + tid_flat] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_q) {
            for (uint kk = 0; kk < k_lim; ++kk) {
                uint base = kk * D;
                float dot_val = fma(q0, k_tile[base + lane], q1 * k_tile[base + lane + 32u]);
                float score = simd_sum(dot_val) * scale + bias_tile[kk];

                bool is_first = (k_base == 0 && kk == 0);
                float new_max = is_first ? score : max(running_max, score);
                float alpha = is_first ? 0.0f : exp(running_max - new_max);
                float w = exp(score - new_max);
                running_sum = fma(running_sum, alpha, w);
                running_max = new_max;

                acc0 = fma(acc0, alpha, w * v_tile[base + lane]);
                acc1 = fma(acc1, alpha, w * v_tile[base + lane + 32u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_q) {
        float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
        device float* out_ptr = out + b_q_base + ulong(q_pos) * ulong(q_row_stride) + ulong(head) * ulong(D);
        out_ptr[lane] = acc0 * inv_sum;
        out_ptr[lane + 32u] = acc1 * inv_sum;
    }
}

/// Fused online-softmax Relative-Key Self-Attention for `SemanticModel` (`w2v-bert-2.0`):
/// Eliminates the huge `[T, T, 64]` and `[B, 16, T, T]` intermediate tensors!
/// - `q`, `k`, `v`: `[B, T, H, D]` (row-major FP32, `H=16, D=64`)
/// - `dist_emb`: `[dist_table_size, D]` (`left_max + right_max + 1 = 73`)
/// - `key_bias`: optional `[B, T]` additive attention bias when `has_bias != 0`
/// - `out`: `[B, T, H, D]`
/// Grid: `(H, T, B)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void rel_key_attn_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* dist_emb [[buffer(3)]],
    device const float* key_bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint& batch [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    constant uint& num_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant int& left_max [[buffer(10)]],
    constant int& right_max [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant uint& has_bias [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    uint b = tgid.z;
    if (head >= num_heads || q_pos >= seq_len || b >= batch) return;

    uint row_stride = num_heads * head_dim;
    ulong b_base = ulong(b) * ulong(seq_len) * ulong(row_stride);
    device const float* bias_row = key_bias + ulong(b) * ulong(seq_len);
    device const float* q_ptr = q + b_base + ulong(q_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);

    float q_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }

    // Precompute `q . dist_emb[idx]` for all 73 distance slots once in threadgroup memory!
    // This reduces relative-key dot products from O(T) to O(73) per query position.
    uint table_size = uint(left_max + right_max + 1);
    threadgroup float rel_lut[96];
    for (uint idx = 0; idx < table_size; ++idx) {
        device const float* r_ptr = dist_emb + ulong(idx) * ulong(head_dim);
        float rd = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) rd = fma(q_reg[j], r_ptr[d], rd);
        }
        float rsum = simd_sum(rd);
        if (lane == 0) rel_lut[idx] = rsum;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0; k_pos < seq_len; ++k_pos) {
        ulong kv_off = b_base + ulong(k_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
        device const float* k_ptr = k + kv_off;
        float dot_qk = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) dot_qk = fma(q_reg[j], k_ptr[d], dot_qk);
        }
        int dist = clamp(int(k_pos) - int(q_pos), -left_max, right_max) + left_max;
        float score = (simd_sum(dot_qk) + rel_lut[dist]) * scale;
        if (has_bias != 0) score += bias_row[k_pos];

        float new_max = (k_pos == 0) ? score : max(running_max, score);
        float alpha = (k_pos == 0) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_sum = fma(running_sum, alpha, w);
        running_max = new_max;

        device const float* v_ptr = v + kv_off;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) acc[j] = fma(acc[j], alpha, w * v_ptr[d]);
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device float* out_ptr = out + b_base + ulong(q_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) out_ptr[d] = acc[j] * inv_sum;
    }
}

/// Fused online-softmax Transformer-XL Relative-Position Attention for `EmoVec` Conformer:
/// - `q`, `k`, `v`: `[B, T, H, D]` (`H=4, D=128`)
/// - `p`: `[T, H, D]` (projected `pos_emb @ linear_pos^T`)
/// - `pos_bias_u`, `pos_bias_v`: `[H, D]`
/// - `key_bias`: optional `[B, T]` additive mask when `has_bias != 0`
/// - `out`: `[B, T, H, D]`
/// Grid: `(H, T, B)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void rel_pos_attn_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* p [[buffer(3)]],
    device const float* pos_bias_u [[buffer(4)]],
    device const float* pos_bias_v [[buffer(5)]],
    device const float* key_bias [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant uint& batch [[buffer(8)]],
    constant uint& seq_len [[buffer(9)]],
    constant uint& num_heads [[buffer(10)]],
    constant uint& head_dim [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant uint& has_bias [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    uint b = tgid.z;
    if (head >= num_heads || q_pos >= seq_len || b >= batch) return;

    uint row_stride = num_heads * head_dim;
    ulong b_base = ulong(b) * ulong(seq_len) * ulong(row_stride);
    device const float* bias_row = key_bias + ulong(b) * ulong(seq_len);
    device const float* q_ptr = q + b_base + ulong(q_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
    device const float* u_ptr = pos_bias_u + ulong(head) * ulong(head_dim);
    device const float* v_bias_ptr = pos_bias_v + ulong(head) * ulong(head_dim);

    float qu_reg[8];
    float qv_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        float qval = (d < head_dim) ? q_ptr[d] : 0.0f;
        qu_reg[j] = (d < head_dim) ? (qval + u_ptr[d]) : 0.0f;
        qv_reg[j] = (d < head_dim) ? (qval + v_bias_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0; k_pos < seq_len; ++k_pos) {
        ulong kv_off = b_base + ulong(k_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
        ulong p_off = ulong(k_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
        device const float* k_ptr = k + kv_off;
        device const float* p_ptr = p + p_off;
        float dot_ac = 0.0f;
        float dot_bd = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) {
                dot_ac = fma(qu_reg[j], k_ptr[d], dot_ac);
                dot_bd = fma(qv_reg[j], p_ptr[d], dot_bd);
            }
        }
        float score = (simd_sum(dot_ac) + simd_sum(dot_bd)) * scale;
        if (has_bias != 0) score += bias_row[k_pos];

        float new_max = (k_pos == 0) ? score : max(running_max, score);
        float alpha = (k_pos == 0) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_sum = fma(running_sum, alpha, w);
        running_max = new_max;

        device const float* v_ptr = v + kv_off;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) acc[j] = fma(acc[j], alpha, w * v_ptr[d]);
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device float* out_ptr = out + b_base + ulong(q_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) out_ptr[d] = acc[j] * inv_sum;
    }
}

// ============================================================================
// BF16 Fused QKV Split + Traditional RoPE & Tiled Matrix-Unit FlashAttention-2
// ============================================================================

typedef ushort attn_bf16_t;

inline float attn_bf16_to_f32(attn_bf16_t v) {
    return as_type<float>(uint(v) << 16);
}

inline attn_bf16_t attn_f32_to_bf16(float f) {
    uint bits = as_type<uint>(f);
    uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return attn_bf16_t((bits + rounding) >> 16);
}

/// Fused split of `qkv[B * L, 3 * H * D]` (BF16) into `q`, `k`, `v` with traditional
/// interleaved-pair RoPE (`(2i, 2i+1)`) applied to `q` and `k` in one pass.
/// Grid: `(D/2, 3 * H, B * L)`.
kernel void split_qkv_rope_traditional_bf16(
    device const attn_bf16_t* qkv [[buffer(0)]],
    device attn_bf16_t* q_out [[buffer(1)]],
    device attn_bf16_t* k_out [[buffer(2)]],
    device attn_bf16_t* v_out [[buffer(3)]],
    device const float* cos_table [[buffer(4)]],
    device const float* sin_table [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    constant uint& num_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 grid_sz [[threads_per_grid]]
) {
    uint half_d = head_dim >> 1;
    uint pair = gid.x;
    uint h_all = gid.y;
    uint bl = gid.z;
    if (pair >= half_d || h_all >= 3u * num_heads || bl >= grid_sz.z) return;

    ulong src_base = (ulong(bl) * ulong(3u * num_heads) + ulong(h_all)) * ulong(head_dim) + ulong(pair * 2u);
    attn_bf16_t b0 = qkv[src_base];
    attn_bf16_t b1 = qkv[src_base + 1u];

    if (h_all < 2u * num_heads) {
        uint h = (h_all < num_heads) ? h_all : (h_all - num_heads);
        uint l = bl % seq_len;
        ulong t_idx = ulong(l) * ulong(half_d) + ulong(pair);
        float c = cos_table[t_idx];
        float s = sin_table[t_idx];
        float x0 = attn_bf16_to_f32(b0);
        float x1 = attn_bf16_to_f32(b1);
        attn_bf16_t o0 = attn_f32_to_bf16(fma(x0, c, -x1 * s));
        attn_bf16_t o1 = attn_f32_to_bf16(fma(x0, s,  x1 * c));
        ulong dst_base = (ulong(bl) * ulong(num_heads) + ulong(h)) * ulong(head_dim) + ulong(pair * 2u);
        device attn_bf16_t* dst = (h_all < num_heads) ? q_out : k_out;
        dst[dst_base]      = o0;
        dst[dst_base + 1u] = o1;
    } else {
        uint h = h_all - 2u * num_heads;
        ulong dst_base = (ulong(bl) * ulong(num_heads) + ulong(h)) * ulong(head_dim) + ulong(pair * 2u);
        v_out[dst_base]      = b0;
        v_out[dst_base + 1u] = b1;
    }
}

/// Hardware-accelerated tiled bidirectional FlashAttention-2 in BF16 for `head_dim == 64`
/// using `simdgroup_float8x8` matrix multiply for BOTH `Q @ K^T` and `P @ V` (`BQ=32, BK=32`).
/// Grid: `(H_q, ceil(L_q / 32), B)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void sdpa_full_d64_bf16(
    device const attn_bf16_t* q [[buffer(0)]],
    device const attn_bf16_t* k [[buffer(1)]],
    device const attn_bf16_t* v [[buffer(2)]],
    device attn_bf16_t* out [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& l_q [[buffer(5)]],
    constant uint& l_k [[buffer(6)]],
    constant uint& num_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint D = 64u;

    uint head = tgid.x;
    uint q_base = tgid.y * BQ;
    uint b = tgid.z;
    if (head >= num_heads || q_base >= l_q || b >= batch) return;

    uint kv_head = head / (num_heads / num_kv_heads);
    uint q_stride = num_heads * D;
    uint kv_stride = num_kv_heads * D;
    ulong b_q_base = ulong(b) * ulong(l_q) * ulong(q_stride);
    ulong b_kv_base = ulong(b) * ulong(l_k) * ulong(kv_stride);

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    // Metal 4 NAX FlashAttention-2 (BQ=32, BK=32, D=64):
    // Direct-device Q@K^T and P@V with register-resident NAX O accumulator (~6.5 KB TG memory!).
    using DevBf16T = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16T = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    int q_rem = int(min(BQ, l_q - q_base));
    device bfloat* q_ptr = reinterpret_cast<device bfloat*>(
        const_cast<device attn_bf16_t*>(q) + b_q_base + ulong(q_base) * ulong(q_stride) + ulong(head) * ulong(D)
    );
    auto tQ = DevBf16T(q_ptr, dextents<int, 2>(int(D), q_rem), array<int, 2>{1, int(q_stride)});

    constexpr auto desc_qk = matmul2d_descriptor(
        int(BQ), int(BK), int(D),
        false, true, true,
        matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        int(BQ), int(D), int(BK),
        false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> mm_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> mm_pv;

    auto sT = mm_qk.template get_destination_cooperative_tensor<DevBf16T, DevBf16T, float>();
    auto oT = mm_pv.template get_destination_cooperative_tensor<TgBf16T, DevBf16T, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            oT[i] = 0.0f;
        }
    }

    threadgroup float sS[BQ * BK];
    threadgroup bfloat sP[BQ * BK];
    threadgroup float sAlpha[BQ];
    threadgroup float sInvSum[BQ];

    float rmax[8];
    float rsum[8];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        rmax[r] = -INFINITY;
        rsum[r] = 0.0f;
    }

    uint sg_q0 = sgitg * 8u;
    auto tP = TgBf16T(sP, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});

    for (uint k_base = 0u; k_base < l_k; k_base += BK) {
        uint k_lim = min(BK, l_k - k_base);
        device bfloat* k_ptr = reinterpret_cast<device bfloat*>(
            const_cast<device attn_bf16_t*>(k) + b_kv_base + ulong(k_base) * ulong(kv_stride) + ulong(kv_head) * ulong(D)
        );
        device bfloat* v_ptr = reinterpret_cast<device bfloat*>(
            const_cast<device attn_bf16_t*>(v) + b_kv_base + ulong(k_base) * ulong(kv_stride) + ulong(kv_head) * ulong(D)
        );
        auto tK = DevBf16T(k_ptr, dextents<int, 2>(int(D), int(k_lim)), array<int, 2>{1, int(kv_stride)});
        auto tV = DevBf16T(v_ptr, dextents<int, 2>(int(D), int(k_lim)), array<int, 2>{1, int(kv_stride)});

        // 1. Direct-device NAX S = Q @ K^T
        mm_qk.run(tQ, tK, sT);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) {
                auto coord = sT.get_multidimensional_index(i);
                sS[uint(coord[1]) * BK + uint(coord[0])] = sT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online softmax over BK=32 keys (4 SGs x 8 rows, 1 lane per key)
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_q0 + r;
            float sc = (lane < k_lim) ? (sS[row * BK + lane] * scale) : -INFINITY;
            float tile_max = simd_max(sc);
            float new_max = max(rmax[r], tile_max);
            float a = (k_base == 0u) ? 0.0f : exp(rmax[r] - new_max);
            float p = (lane < k_lim) ? exp(sc - new_max) : 0.0f;
            float p_sum = simd_sum(p);
            rsum[r] = fma(rsum[r], a, p_sum);
            rmax[r] = new_max;
            if (lane == 0u) sAlpha[row] = a;
            sP[row * BK + lane] = bfloat(p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale register-resident NAX O accumulator & accumulate P @ V
        if (k_base > 0u) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) {
                    auto coord = oT.get_multidimensional_index(i);
                    oT[i] *= sAlpha[uint(coord[1])];
                }
            }
        }
        mm_pv.run(tP, tV, oT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            sInvSum[sg_q0 + r] = (rsum[r] > 0.0f) ? (1.0f / rsum[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* out_base = reinterpret_cast<device bfloat*>(
        out + b_q_base + ulong(q_base) * ulong(q_stride) + ulong(head) * ulong(D)
    );
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto coord = oT.get_multidimensional_index(i);
            uint qr = uint(coord[1]);
            uint d = uint(coord[0]);
            if (q_base + qr < l_q && d < D) {
                out_base[ulong(qr) * ulong(q_stride) + ulong(d)] = bfloat(oT[i] * sInvSum[qr]);
            }
        }
    }
#else
    constexpr uint D_PAD = 68u;
    constexpr uint S_PAD = 36u;
    uint tid = sgitg * 32u + lane;

    threadgroup float sQ[BQ * D_PAD];
    threadgroup float sKV[BK * D_PAD];
    threadgroup float sS[BQ * S_PAD];
    threadgroup float sO[BQ * D];

    // Cooperatively load Q[BQ, 64] -> sQ and zero sO
    for (uint idx = tid; idx < BQ * D; idx += 128u) {
        uint r = idx >> 6;
        uint d = idx & 63u;
        uint qp = q_base + r;
        float qv = (qp < l_q)
            ? attn_bf16_to_f32(q[b_q_base + ulong(qp) * ulong(q_stride) + ulong(head) * ulong(D) + ulong(d)])
            : 0.0f;
        sQ[r * D_PAD + d] = qv;
        sO[idx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rmax[8];
    float rsum[8];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        rmax[r] = -INFINITY;
        rsum[r] = 0.0f;
    }

    uint sg_q0 = sgitg * 8u;

    for (uint k_base = 0u; k_base < l_k; k_base += BK) {
        uint k_lim = min(BK, l_k - k_base);

        // 1. Load K[BK, 64] into sKV
        for (uint idx = tid; idx < BK * D; idx += 128u) {
            uint kk = idx >> 6;
            uint d = idx & 63u;
            float kv = (kk < k_lim)
                ? attn_bf16_to_f32(k[b_kv_base + ulong(k_base + kk) * ulong(kv_stride) + ulong(kv_head) * ulong(D) + ulong(d)])
                : 0.0f;
            sKV[kk * D_PAD + d] = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S[8, 32] = Q_sg[8, 64] @ K^T[64, 32] using hardware simdgroup_float8x8
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint dd = 0u; dd < D; dd += 8u) {
            simdgroup_float8x8 qa, k0, k1, k2, k3;
            simdgroup_load(qa, sQ + sg_q0 * D_PAD + dd, D_PAD);
            simdgroup_load(k0, sKV + 0u * D_PAD + dd, D_PAD, ulong2(0, 0), true);
            simdgroup_load(k1, sKV + 8u * D_PAD + dd, D_PAD, ulong2(0, 0), true);
            simdgroup_load(k2, sKV + 16u * D_PAD + dd, D_PAD, ulong2(0, 0), true);
            simdgroup_load(k3, sKV + 24u * D_PAD + dd, D_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, qa, k0, s0);
            simdgroup_multiply_accumulate(s1, qa, k1, s1);
            simdgroup_multiply_accumulate(s2, qa, k2, s2);
            simdgroup_multiply_accumulate(s3, qa, k3, s3);
        }
        simdgroup_store(s0, sS + sg_q0 * S_PAD + 0u, S_PAD);
        simdgroup_store(s1, sS + sg_q0 * S_PAD + 8u, S_PAD);
        simdgroup_store(s2, sS + sg_q0 * S_PAD + 16u, S_PAD);
        simdgroup_store(s3, sS + sg_q0 * S_PAD + 24u, S_PAD);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax across BK=32 keys (1 lane per key)
        float alpha[8];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            float sc = (lane < k_lim) ? (sS[(sg_q0 + r) * S_PAD + lane] * scale) : -INFINITY;
            float tile_max = simd_max(sc);
            float new_max = max(rmax[r], tile_max);
            float a = (k_base == 0u) ? 0.0f : exp(rmax[r] - new_max);
            float p = (lane < k_lim) ? exp(sc - new_max) : 0.0f;
            float p_sum = simd_sum(p);
            rsum[r] = fma(rsum[r], a, p_sum);
            rmax[r] = new_max;
            alpha[r] = a;
            sS[(sg_q0 + r) * S_PAD + lane] = p;
        }

        // 4. Load V[BK, 64] into sKV
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < BK * D; idx += 128u) {
            uint kk = idx >> 6;
            uint d = idx & 63u;
            float vv = (kk < k_lim)
                ? attn_bf16_to_f32(v[b_kv_base + ulong(k_base + kk) * ulong(kv_stride) + ulong(kv_head) * ulong(D) + ulong(d)])
                : 0.0f;
            sKV[kk * D_PAD + d] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. PV[8, 64] = P[8, 32] @ V[32, 64] via hardware simdgroup_float8x8
        simdgroup_float8x8 o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 o1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 o2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 o3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 o4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 o5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 o6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 o7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 pm, v0, v1, v2, v3, v4, v5, v6, v7;
            simdgroup_load(pm, sS + sg_q0 * S_PAD + kk, S_PAD);
            simdgroup_load(v0, sKV + kk * D_PAD + 0u, D_PAD);
            simdgroup_load(v1, sKV + kk * D_PAD + 8u, D_PAD);
            simdgroup_load(v2, sKV + kk * D_PAD + 16u, D_PAD);
            simdgroup_load(v3, sKV + kk * D_PAD + 24u, D_PAD);
            simdgroup_load(v4, sKV + kk * D_PAD + 32u, D_PAD);
            simdgroup_load(v5, sKV + kk * D_PAD + 40u, D_PAD);
            simdgroup_load(v6, sKV + kk * D_PAD + 48u, D_PAD);
            simdgroup_load(v7, sKV + kk * D_PAD + 56u, D_PAD);
            simdgroup_multiply_accumulate(o0, pm, v0, o0);
            simdgroup_multiply_accumulate(o1, pm, v1, o1);
            simdgroup_multiply_accumulate(o2, pm, v2, o2);
            simdgroup_multiply_accumulate(o3, pm, v3, o3);
            simdgroup_multiply_accumulate(o4, pm, v4, o4);
            simdgroup_multiply_accumulate(o5, pm, v5, o5);
            simdgroup_multiply_accumulate(o6, pm, v6, o6);
            simdgroup_multiply_accumulate(o7, pm, v7, o7);
        }

        // Reuse sKV to stage PV and merge into sO with online-softmax rescaling
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(o0, sKV + sg_q0 * D_PAD + 0u, D_PAD);
        simdgroup_store(o1, sKV + sg_q0 * D_PAD + 8u, D_PAD);
        simdgroup_store(o2, sKV + sg_q0 * D_PAD + 16u, D_PAD);
        simdgroup_store(o3, sKV + sg_q0 * D_PAD + 24u, D_PAD);
        simdgroup_store(o4, sKV + sg_q0 * D_PAD + 32u, D_PAD);
        simdgroup_store(o5, sKV + sg_q0 * D_PAD + 40u, D_PAD);
        simdgroup_store(o6, sKV + sg_q0 * D_PAD + 48u, D_PAD);
        simdgroup_store(o7, sKV + sg_q0 * D_PAD + 56u, D_PAD);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            uint row_o = (sg_q0 + r) * D;
            uint row_pv = (sg_q0 + r) * D_PAD;
            float a = alpha[r];
            sO[row_o + lane]       = fma(sO[row_o + lane],       a, sKV[row_pv + lane]);
            sO[row_o + lane + 32u] = fma(sO[row_o + lane + 32u], a, sKV[row_pv + lane + 32u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize and write BF16 output
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        uint qp = q_base + sg_q0 + r;
        if (qp < l_q) {
            float inv_s = (rsum[r] > 0.0f) ? (1.0f / rsum[r]) : 0.0f;
            uint row_o = (sg_q0 + r) * D;
            device attn_bf16_t* dst = out + b_q_base + ulong(qp) * ulong(q_stride) + ulong(head) * ulong(D);
            dst[lane]       = attn_f32_to_bf16(sO[row_o + lane] * inv_s);
            dst[lane + 32u] = attn_f32_to_bf16(sO[row_o + lane + 32u] * inv_s);
        }
    }
#endif
}
