#include "common.cuh"

// ============================================================================
// ACE-Music Gated Delta Net (GDN), Causal Depthwise Conv1d + SiLU,
// Partial NeoX RoPE, KV Cache Write, and GQA Online-Softmax FlashAttention
// (mirrors shaders/gdn_attn_ops.metal)
// ============================================================================

namespace ace_gdn_detail {

__device__ __forceinline__ float safe_silu_gdn(float x) {
    return (x < -80.0f) ? 0.0f : (x / (1.0f + expf(-x)));
}

__device__ __forceinline__ float safe_sigmoid_gdn(float x) {
    if (x >= 0.0f) {
        float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    float z = expf(x);
    return z / (1.0f + z);
}

__device__ __forceinline__ uint min_u32(uint a, uint b) {
    return (a < b) ? a : b;
}

}  // namespace ace_gdn_detail

// Causal depthwise Conv1d (kernel_size <= 8) + SiLU activation on x[T, C] (BF16).
// Grid: (C, 1, 1).
TENSA_KERNEL causal_depthwise_conv1d_silu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight,
    bf16_t* conv_state,
    bf16_t* out,
    uint seq_len,
    uint channels,
    uint kernel_size,
    uint has_state,
    uint update_state,
    uint reverse
) {
    const uint c = thread_position_in_grid().x;
    if (c >= channels) return;
    const uint state_len = kernel_size - 1u;

    float w[8];
    for (uint k = 0u; k < kernel_size; ++k) {
        w[k] = bf16_to_f32(weight[static_cast<ulong>(c) * static_cast<ulong>(kernel_size) + static_cast<ulong>(k)]);
    }

    float hist[8];
    for (uint i = 0u; i < state_len; ++i) {
        hist[i] = (has_state != 0u && reverse == 0u)
            ? bf16_to_f32(conv_state[static_cast<ulong>(i) * static_cast<ulong>(channels) + static_cast<ulong>(c)])
            : 0.0f;
    }

    for (uint t = 0u; t < seq_len; ++t) {
        const uint src_t = (reverse != 0u) ? (seq_len - 1u - t) : t;
        const float cur = bf16_to_f32(x[static_cast<ulong>(src_t) * static_cast<ulong>(channels) + static_cast<ulong>(c)]);

        float acc = 0.0f;
        for (uint k = 0u; k < state_len; ++k) {
            acc = fmaf(hist[k], w[k], acc);
        }
        acc = fmaf(cur, w[state_len], acc);

        out[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)] =
            f32_to_bf16(ace_gdn_detail::safe_silu_gdn(acc));

        for (uint k = 0u; k + 1u < state_len; ++k) {
            hist[k] = hist[k + 1u];
        }
        if (state_len > 0u) {
            hist[state_len - 1u] = cur;
        }
    }

    if (update_state != 0u && reverse == 0u) {
        for (uint i = 0u; i < state_len; ++i) {
            conv_state[static_cast<ulong>(i) * static_cast<ulong>(channels) + static_cast<ulong>(c)] =
                f32_to_bf16(hist[i]);
        }
    }
}

// Gated Delta Net (GDN) recurrent scan in strict FP32.
// Grid: (ceil(D_v / 32), H_v, 1) blocks, Block: (32, 1, 1).
TENSA_KERNEL gdn_recurrent_scan_f32(
    TENSA_GRID_PARAM,
    const bf16_t* mixed,
    const bf16_t* b_raw,
    const bf16_t* a_raw,
    const float* a_log,
    const float* dt_bias,
    float* state,
    float* out_f32,
    uint seq_len,
    uint commit_len,
    uint num_k_heads,
    uint num_v_heads,
    uint head_k_dim,
    uint head_v_dim
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint v_tile = tgid.x;
    const uint hv = tgid.y;
    if (hv >= num_v_heads) return;

    const uint dv = v_tile * 32u + lane;
    const bool valid_dv = (dv < head_v_dim);

    const uint hk = hv / (num_v_heads / num_k_heads);
    const uint q_total = num_k_heads * head_k_dim;
    const uint conv_dim = q_total * 2u + num_v_heads * head_v_dim;

    const float neg_exp_a = -expf(a_log[hv]);
    const float dt_b = dt_bias[hv];
    const float q_scale = 1.0f / sqrtf(static_cast<float>(head_k_dim));

    float* s_head = state + static_cast<ulong>(hv) * static_cast<ulong>(head_k_dim) * static_cast<ulong>(head_v_dim);
    __shared__ float q_hat[128];
    __shared__ float k_hat[128];

    float s_col[128];
    if (valid_dv) {
        for (uint dk = 0u; dk < head_k_dim; ++dk) {
            s_col[dk] = s_head[static_cast<ulong>(dk) * static_cast<ulong>(head_v_dim) + static_cast<ulong>(dv)];
        }
    }

    for (uint t = 0u; t < seq_len; ++t) {
        const ulong row_base = static_cast<ulong>(t) * static_cast<ulong>(conv_dim);
        const bf16_t* q_ptr = mixed + row_base + static_cast<ulong>(hk) * static_cast<ulong>(head_k_dim);
        const bf16_t* k_ptr = mixed + row_base + static_cast<ulong>(q_total) + static_cast<ulong>(hk) * static_cast<ulong>(head_k_dim);
        const bf16_t* v_ptr = mixed + row_base + static_cast<ulong>(q_total * 2u) + static_cast<ulong>(hv) * static_cast<ulong>(head_v_dim);

        // All 32 lanes stay active for warp reductions and __syncwarp().
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (uint dk = lane; dk < head_k_dim; dk += 32u) {
            float qv = bf16_to_f32(q_ptr[dk]);
            float kv = bf16_to_f32(k_ptr[dk]);
            q_sq = fmaf(qv, qv, q_sq);
            k_sq = fmaf(kv, kv, k_sq);
        }
        const float inv_q = (1.0f / sqrtf(simd_sum(q_sq) + 1e-6f)) * q_scale;
        const float inv_k = 1.0f / sqrtf(simd_sum(k_sq) + 1e-6f);

        for (uint dk = lane; dk < head_k_dim; dk += 32u) {
            q_hat[dk] = bf16_to_f32(q_ptr[dk]) * inv_q;
            k_hat[dk] = bf16_to_f32(k_ptr[dk]) * inv_k;
        }
        __syncwarp();

        if (valid_dv) {
            const float b_val = bf16_to_f32(b_raw[static_cast<ulong>(t) * static_cast<ulong>(num_v_heads) + static_cast<ulong>(hv)]);
            const float a_val = bf16_to_f32(a_raw[static_cast<ulong>(t) * static_cast<ulong>(num_v_heads) + static_cast<ulong>(hv)]);
            const float beta = ace_gdn_detail::safe_sigmoid_gdn(b_val);
            const float sp_in = a_val + dt_b;
            const float softplus_val = (sp_in > 20.0f) ? sp_in : ((sp_in < -80.0f) ? 0.0f : logf(1.0f + expf(sp_in)));
            const float gamma = expf(neg_exp_a * softplus_val);
            const float v_val = bf16_to_f32(v_ptr[dv]);

            float kv_dot = 0.0f;
            for (uint dk = 0u; dk < head_k_dim; ++dk) {
                kv_dot = fmaf(s_col[dk], k_hat[dk], kv_dot);
            }
            const float delta = beta * (v_val - gamma * kv_dot);

            float y_val = 0.0f;
            for (uint dk = 0u; dk < head_k_dim; ++dk) {
                float s_new = fmaf(k_hat[dk], delta, gamma * s_col[dk]);
                s_col[dk] = s_new;
                y_val = fmaf(s_new, q_hat[dk], y_val);
            }

            out_f32[(static_cast<ulong>(t) * static_cast<ulong>(num_v_heads) + static_cast<ulong>(hv))
                * static_cast<ulong>(head_v_dim) + static_cast<ulong>(dv)] = y_val;

            if (t + 1u == commit_len) {
                for (uint dk = 0u; dk < head_k_dim; ++dk) {
                    s_head[static_cast<ulong>(dk) * static_cast<ulong>(head_v_dim) + static_cast<ulong>(dv)] = s_col[dk];
                }
            }
        }
        __syncwarp();
    }
}

// Partial NeoX (half-split) RoPE in-place on x[seq_len, num_heads, head_dim] (BF16).
// Grid: (rotary_dim / 2, num_heads, seq_len).
TENSA_KERNEL partial_rope_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    uint seq_len,
    uint num_heads,
    uint head_dim,
    uint rotary_dim,
    uint pos_offset,
    float rope_theta
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_r = rotary_dim >> 1;
    const uint k = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    if (k >= half_r || h >= num_heads || t >= seq_len) return;

    const float exp_arg = -static_cast<float>(2u * k) / static_cast<float>(rotary_dim);
    const float inv_freq = powf(rope_theta, exp_arg);
    const float angle = static_cast<float>(pos_offset + t) * inv_freq;
    const float c = cosf(angle);
    const float s = sinf(angle);

    const ulong base = (static_cast<ulong>(t) * static_cast<ulong>(num_heads)
        + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
    const float x0 = bf16_to_f32(x[base + k]);
    const float x1 = bf16_to_f32(x[base + k + half_r]);
    x[base + k]          = f32_to_bf16(fmaf(x0, c, -x1 * s));
    x[base + k + half_r] = f32_to_bf16(fmaf(x1, c,  x0 * s));
}

TENSA_KERNEL partial_rope_devpos_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    uint seq_len,
    uint num_heads,
    uint head_dim,
    uint rotary_dim,
    const uint* pos_dev,
    float rope_theta
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_r = rotary_dim >> 1;
    const uint k = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    if (k >= half_r || h >= num_heads || t >= seq_len) return;

    const uint pos_offset = pos_dev[0];
    const float exp_arg = -static_cast<float>(2u * k) / static_cast<float>(rotary_dim);
    const float inv_freq = powf(rope_theta, exp_arg);
    const float angle = static_cast<float>(pos_offset + t) * inv_freq;
    const float c = cosf(angle);
    const float s = sinf(angle);

    const ulong base = (static_cast<ulong>(t) * static_cast<ulong>(num_heads)
        + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
    const float x0 = bf16_to_f32(x[base + k]);
    const float x1 = bf16_to_f32(x[base + k + half_r]);
    x[base + k]          = f32_to_bf16(fmaf(x0, c, -x1 * s));
    x[base + k + half_r] = f32_to_bf16(fmaf(x1, c,  x0 * s));
}

// Copies src[seq_len, num_kv_heads, head_dim] into preallocated KV cache at pos_offset.
// Grid: (num_kv_heads * head_dim, seq_len, 1).
TENSA_KERNEL kv_cache_write_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* cache,
    uint seq_len,
    uint row_elems,
    uint pos_offset,
    uint max_seq
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= row_elems || t >= seq_len) return;
    const uint dst_pos = pos_offset + t;
    if (dst_pos >= max_seq) return;
    cache[static_cast<ulong>(dst_pos) * static_cast<ulong>(row_elems) + static_cast<ulong>(d)] =
        src[static_cast<ulong>(t) * static_cast<ulong>(row_elems) + static_cast<ulong>(d)];
}

TENSA_KERNEL kv_cache_write_devpos_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* cache,
    uint seq_len,
    uint row_elems,
    const uint* pos_dev,
    uint max_seq
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= row_elems || t >= seq_len) return;
    const uint dst_pos = pos_dev[0] + t;
    if (dst_pos >= max_seq) return;
    cache[static_cast<ulong>(dst_pos) * static_cast<ulong>(row_elems) + static_cast<ulong>(d)] =
        src[static_cast<ulong>(t) * static_cast<ulong>(row_elems) + static_cast<ulong>(d)];
}

// Online-softmax GQA FlashAttention (FP32 accumulation, head_dim <= 256) with optional sigmoid gate.
// Grid: (num_q_heads, l_q, 1) blocks, Block: (32, 1, 1).
TENSA_KERNEL sdpa_gqa_gated_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* gate,
    bf16_t* out,
    uint l_q,
    uint l_k,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    float scale,
    uint is_causal,
    uint q_offset,
    uint has_gate
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint head = tgid.x;
    const uint q_idx = tgid.y;
    if (head >= num_q_heads || q_idx >= l_q) return;

    const uint kv_head = head / (num_q_heads / num_kv_heads);
    const uint k_limit = (is_causal != 0u)
        ? ace_gdn_detail::min_u32(l_k, q_offset + q_idx + 1u)
        : l_k;
    const uint q_stride = num_q_heads * head_dim;
    const uint kv_stride = num_kv_heads * head_dim;

    const bf16_t* q_ptr = q + static_cast<ulong>(q_idx) * static_cast<ulong>(q_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);

    float q_reg[8];
    float acc[8];
    const uint n_iters = (head_dim + 31u) >> 5;
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = (j << 5) + lane;
        q_reg[j] = (d < head_dim) ? bf16_to_f32(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    for (uint kp = 0u; kp < k_limit; ++kp) {
        const ulong kv_base = static_cast<ulong>(kp) * static_cast<ulong>(kv_stride)
            + static_cast<ulong>(kv_head) * static_cast<ulong>(head_dim);
        const bf16_t* k_ptr = k + kv_base;
        const bf16_t* v_ptr = v + kv_base;

        float dot = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = (j << 5) + lane;
            if (d < head_dim) {
                dot = fmaf(q_reg[j], bf16_to_f32(k_ptr[d]), dot);
            }
        }
        const float score = simd_sum(dot) * scale;

        const float new_max = fmaxf(max_score, score);
        const float alpha = (max_score == -INFINITY) ? 0.0f : expf(max_score - new_max);
        const float p = expf(score - new_max);
        sum_exp = sum_exp * alpha + p;
        max_score = new_max;

        for (uint j = 0u; j < n_iters; ++j) {
            uint d = (j << 5) + lane;
            float vv = (d < head_dim) ? bf16_to_f32(v_ptr[d]) : 0.0f;
            acc[j] = fmaf(p, vv, acc[j] * alpha);
        }
    }

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    bf16_t* out_ptr = out + static_cast<ulong>(q_idx) * static_cast<ulong>(q_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    const bf16_t* gate_ptr = gate + static_cast<ulong>(q_idx) * static_cast<ulong>(q_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);

    for (uint j = 0u; j < n_iters; ++j) {
        uint d = (j << 5) + lane;
        if (d < head_dim) {
            float val = acc[j] * inv_sum;
            if (has_gate != 0u) {
                float gv = bf16_to_f32(gate_ptr[d]);
                val *= ace_gdn_detail::safe_sigmoid_gdn(gv);
            }
            out_ptr[d] = f32_to_bf16(val);
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) sdpa_gqa_gated_devlen_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* gate,
    bf16_t* out,
    uint l_q,
    const uint* kv_len_dev,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    float scale,
    uint is_causal,
    const uint* pos_dev,
    uint has_gate
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint head = tgid.x;
    const uint q_idx = tgid.y;
    if (head >= num_q_heads || q_idx >= l_q) return;

    const uint l_k = kv_len_dev[0];
    const uint q_offset = pos_dev[0];
    const uint kv_head = head / (num_q_heads / num_kv_heads);
    const uint k_limit = (is_causal != 0u)
        ? ace_gdn_detail::min_u32(l_k, q_offset + q_idx + 1u)
        : l_k;
    const uint q_stride = num_q_heads * head_dim;
    const uint kv_stride = num_kv_heads * head_dim;

    const bf16_t* q_ptr = q + static_cast<ulong>(q_idx) * static_cast<ulong>(q_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);

    float q_reg[8];
    float acc[8];
    const uint n_iters = (head_dim + 31u) >> 5;
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = (j << 5) + lane;
        q_reg[j] = (d < head_dim) ? bf16_to_f32(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    for (uint kp = sg; kp < k_limit; kp += 4u) {
        const ulong kv_base = static_cast<ulong>(kp) * static_cast<ulong>(kv_stride)
            + static_cast<ulong>(kv_head) * static_cast<ulong>(head_dim);
        const bf16_t* k_ptr = k + kv_base;
        const bf16_t* v_ptr = v + kv_base;

        float dot = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = (j << 5) + lane;
            if (d < head_dim) {
                dot = fmaf(q_reg[j], bf16_to_f32(k_ptr[d]), dot);
            }
        }
        const float score = simd_sum(dot) * scale;

        const float new_max = fmaxf(max_score, score);
        const float alpha = (max_score == -INFINITY) ? 0.0f : expf(max_score - new_max);
        const float p = expf(score - new_max);
        sum_exp = sum_exp * alpha + p;
        max_score = new_max;

        for (uint j = 0u; j < n_iters; ++j) {
            uint d = (j << 5) + lane;
            float vv = (d < head_dim) ? bf16_to_f32(v_ptr[d]) : 0.0f;
            acc[j] = fmaf(p, vv, acc[j] * alpha);
        }
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4 * 256];
    if (lane == 0u) {
        s_m[sg] = max_score;
        s_l[sg] = sum_exp;
    }
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = (j << 5) + lane;
        if (d < head_dim) s_acc[sg * 256u + d] = acc[j];
    }
    __syncthreads();

    if (sg != 0u) return;
    const float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    const float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - gm) : 0.0f;
    const float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - gm) : 0.0f;
    const float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - gm) : 0.0f;
    const float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - gm) : 0.0f;
    const float gl = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
    const float inv_sum = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

    bf16_t* out_ptr = out + static_cast<ulong>(q_idx) * static_cast<ulong>(q_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    const bf16_t* gate_ptr = gate + static_cast<ulong>(q_idx) * static_cast<ulong>(q_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = (j << 5) + lane;
        if (d < head_dim) {
            const float o = w0 * s_acc[0u * 256u + d]
                          + w1 * s_acc[1u * 256u + d]
                          + w2 * s_acc[2u * 256u + d]
                          + w3 * s_acc[3u * 256u + d];
            float val = o * inv_sum;
            if (has_gate != 0u) {
                val *= ace_gdn_detail::safe_sigmoid_gdn(bf16_to_f32(gate_ptr[d]));
            }
            out_ptr[d] = f32_to_bf16(val);
        }
    }
}

// Splits interleaved [seq_len, num_q_heads, 2 * head_dim] into q_out and gate_out.
// Grid: (head_dim, num_q_heads, seq_len).
TENSA_KERNEL split_q_gate_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q_gate,
    bf16_t* q_out,
    bf16_t* gate_out,
    uint seq_len,
    uint num_q_heads,
    uint head_dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    if (d >= head_dim || h >= num_q_heads || t >= seq_len) return;

    const ulong src_base = (static_cast<ulong>(t) * static_cast<ulong>(num_q_heads)
        + static_cast<ulong>(h)) * static_cast<ulong>(2u * head_dim);
    const ulong dst_base = (static_cast<ulong>(t) * static_cast<ulong>(num_q_heads)
        + static_cast<ulong>(h)) * static_cast<ulong>(head_dim);
    q_out[dst_base + d] = q_gate[src_base + d];
    gate_out[dst_base + d] = q_gate[src_base + head_dim + d];
}

// ============================================================================
// High-Throughput GDN (Zero-Spill 4-Warp Decode + Chunkwise Parallel WY C=32)
// & GQA SDPA (4-Warp Split-KV Decode + SM80 BF16 TC FlashAttention-2)
// ============================================================================

TENSA_KERNEL_BOUNDS(128, 4) gdn_recurrent_scan_fast_f32(
    TENSA_GRID_PARAM,
    const bf16_t* mixed,
    const bf16_t* b_raw,
    const bf16_t* a_raw,
    const float* a_log,
    const float* dt_bias,
    float* state,
    float* out_f32,
    uint seq_len,
    uint commit_len,
    uint num_k_heads,
    uint num_v_heads,
    uint head_k_dim,
    uint head_v_dim
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint v_tile = tgid.x;
    const uint hv = tgid.y;
    if (hv >= num_v_heads) return;

    const uint tid = sg * 32u + lane;
    const uint dv = v_tile * 32u + lane;
    const bool valid_dv = (dv < head_v_dim);
    const uint dk_base = sg * 32u;
    const uint dk_len = (dk_base < head_k_dim) ? ((head_k_dim - dk_base < 32u) ? (head_k_dim - dk_base) : 32u) : 0u;

    const uint hk = hv / (num_v_heads / num_k_heads);
    const uint q_total = num_k_heads * head_k_dim;
    const uint conv_dim = q_total * 2u + num_v_heads * head_v_dim;
    const float neg_exp_a = -expf(a_log[hv]);
    const float dt_b = dt_bias[hv];
    const float q_scale = 1.0f / sqrtf(static_cast<float>(head_k_dim));

    float* s_head = state + static_cast<ulong>(hv) * static_cast<ulong>(head_k_dim) * static_cast<ulong>(head_v_dim);
    __shared__ float q_hat[128];
    __shared__ float k_hat[128];
    __shared__ float s_red[4];
    __shared__ float s_red_k[4];
    __shared__ float s_part[4 * 32];

    float s_col[32];
    if (valid_dv) {
        for (uint i = 0u; i < dk_len; ++i) {
            s_col[i] = s_head[static_cast<ulong>(dk_base + i) * static_cast<ulong>(head_v_dim) + dv];
        }
    }

    for (uint t = 0u; t < seq_len; ++t) {
        const ulong row_base = static_cast<ulong>(t) * static_cast<ulong>(conv_dim);
        const bf16_t* q_ptr = mixed + row_base + static_cast<ulong>(hk) * head_k_dim;
        const bf16_t* k_ptr = mixed + row_base + q_total + static_cast<ulong>(hk) * head_k_dim;
        const bf16_t* v_ptr = mixed + row_base + q_total * 2u + static_cast<ulong>(hv) * head_v_dim;

        const float q_v = (tid < head_k_dim) ? bf16_to_f32(q_ptr[tid]) : 0.0f;
        const float k_v = (tid < head_k_dim) ? bf16_to_f32(k_ptr[tid]) : 0.0f;
        const float q_sg = simd_sum(q_v * q_v);
        const float k_sg = simd_sum(k_v * k_v);
        if (lane == 0u) { s_red[sg] = q_sg; s_red_k[sg] = k_sg; }
        __syncthreads();

        const float inv_q = (1.0f / sqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) + 1e-6f)) * q_scale;
        const float inv_k = 1.0f / sqrtf((s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3]) + 1e-6f);
        if (tid < head_k_dim) { q_hat[tid] = q_v * inv_q; k_hat[tid] = k_v * inv_k; }
        __syncthreads();

        float kv_part = 0.0f;
        if (valid_dv) {
            for (uint i = 0u; i < dk_len; ++i) kv_part = fmaf(s_col[i], k_hat[dk_base + i], kv_part);
        }
        s_part[sg * 32u + lane] = kv_part;
        __syncthreads();

        const float kv_dot = s_part[lane] + s_part[32u + lane] + s_part[64u + lane] + s_part[96u + lane];
        const float b_val = bf16_to_f32(b_raw[static_cast<ulong>(t) * num_v_heads + hv]);
        const float a_val = bf16_to_f32(a_raw[static_cast<ulong>(t) * num_v_heads + hv]);
        const float beta = ace_gdn_detail::safe_sigmoid_gdn(b_val);
        const float sp_in = a_val + dt_b;
        const float sp = (sp_in > 20.0f) ? sp_in : ((sp_in < -80.0f) ? 0.0f : logf(1.0f + expf(sp_in)));
        const float gamma = expf(neg_exp_a * sp);
        const float v_val = valid_dv ? bf16_to_f32(v_ptr[dv]) : 0.0f;
        const float delta = beta * (v_val - gamma * kv_dot);

        float y_part = 0.0f;
        if (valid_dv) {
            for (uint i = 0u; i < dk_len; ++i) {
                const float s_new = fmaf(k_hat[dk_base + i], delta, gamma * s_col[i]);
                s_col[i] = s_new;
                y_part = fmaf(s_new, q_hat[dk_base + i], y_part);
            }
        }
        s_part[sg * 32u + lane] = y_part;
        __syncthreads();

        if (sg == 0u && valid_dv) {
            const float y_val = s_part[lane] + s_part[32u + lane] + s_part[64u + lane] + s_part[96u + lane];
            out_f32[(static_cast<ulong>(t) * num_v_heads + hv) * head_v_dim + dv] = y_val;
        }
        if (t + 1u == commit_len && valid_dv) {
            for (uint i = 0u; i < dk_len; ++i) {
                s_head[static_cast<ulong>(dk_base + i) * head_v_dim + dv] = s_col[i];
            }
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 2) gdn_wy_prep_f32(
    TENSA_GRID_PARAM,
    const bf16_t* mixed,
    const bf16_t* b_raw,
    const bf16_t* a_raw,
    const float* a_log,
    const float* dt_bias,
    float* scratch,
    uint seq_len,
    uint num_k_heads,
    uint num_v_heads,
    uint head_k_dim,
    uint head_v_dim
) {
    constexpr uint C = 32u;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint chunk = tgid.x;
    const uint hv = tgid.y;
    const uint t0 = chunk * C;
    if (hv >= num_v_heads || t0 >= seq_len) return;

    const uint tid = sg * 32u + lane;
    const uint clen = (seq_len - t0 < C) ? (seq_len - t0) : C;
    const uint hk = hv / (num_v_heads / num_k_heads);
    const uint q_total = num_k_heads * head_k_dim;
    const uint conv_dim = q_total * 2u + num_v_heads * head_v_dim;
    const float neg_exp_a = -expf(a_log[hv]);
    const float dt_b = dt_bias[hv];
    const float q_scale = 1.0f / sqrtf(static_cast<float>(head_k_dim));

    const uint num_chunks = (seq_len + C - 1u) / C;
    const ulong chunk_stride = static_cast<ulong>(C) * static_cast<ulong>(3u * head_k_dim + head_v_dim + C) + 1ul;
    float* base = scratch + (static_cast<ulong>(hv) * num_chunks + chunk) * chunk_stride;
    float* W_out = base;
    float* Qd_out = W_out + static_cast<ulong>(C) * head_k_dim;
    float* Kd_out = Qd_out + static_cast<ulong>(C) * head_k_dim;
    float* U_out = Kd_out + static_cast<ulong>(C) * head_k_dim;
    float* A_out = U_out + static_cast<ulong>(C) * head_v_dim;
    float* Glast_out = A_out + static_cast<ulong>(C * C);

    __shared__ float sG[32];
    __shared__ float sBeta[32];
    __shared__ float sM[32 * 32];
    __shared__ float sT[32 * 32];

    if (sg == 0u) {
        float gi = 0.0f, bi = 0.0f;
        if (lane < clen) {
            const float bv = bf16_to_f32(b_raw[static_cast<ulong>(t0 + lane) * num_v_heads + hv]);
            const float av = bf16_to_f32(a_raw[static_cast<ulong>(t0 + lane) * num_v_heads + hv]);
            bi = ace_gdn_detail::safe_sigmoid_gdn(bv);
            const float sp_in = av + dt_b;
            const float sp = (sp_in > 20.0f) ? sp_in : ((sp_in < -80.0f) ? 0.0f : logf(1.0f + expf(sp_in)));
            gi = neg_exp_a * sp;
        }
        // Warp inclusive prefix sum via __shfl_up_sync
        float G_i = gi;
#pragma unroll
        for (uint off = 1u; off < 32u; off <<= 1) {
            const float up = __shfl_up_sync(0xffffffffu, G_i, off);
            if (lane >= off) G_i += up;
        }
        sG[lane] = G_i;
        sBeta[lane] = bi;
        if (lane == clen - 1u) Glast_out[0] = expf(G_i);
    }
    __syncthreads();

    const float G_last = sG[clen - 1u];

    for (uint i = sg; i < clen; i += 4u) {
        const ulong row_base = static_cast<ulong>(t0 + i) * conv_dim;
        const bf16_t* q_ptr = mixed + row_base + static_cast<ulong>(hk) * head_k_dim;
        const bf16_t* k_ptr = mixed + row_base + q_total + static_cast<ulong>(hk) * head_k_dim;
        float q_sq = 0.0f, k_sq = 0.0f;
        for (uint d = lane; d < head_k_dim; d += 32u) {
            const float qv = bf16_to_f32(q_ptr[d]), kv = bf16_to_f32(k_ptr[d]);
            q_sq = fmaf(qv, qv, q_sq);
            k_sq = fmaf(kv, kv, k_sq);
        }
        const float inv_q = (1.0f / sqrtf(simd_sum(q_sq) + 1e-6f)) * q_scale;
        const float inv_k = 1.0f / sqrtf(simd_sum(k_sq) + 1e-6f);
        const float decay_last = expf(G_last - sG[i]);
        for (uint d = lane; d < head_k_dim; d += 32u) {
            const float qh = bf16_to_f32(q_ptr[d]) * inv_q;
            const float kh = bf16_to_f32(k_ptr[d]) * inv_k;
            Qd_out[static_cast<ulong>(i) * head_k_dim + d] = qh;
            Kd_out[static_cast<ulong>(i) * head_k_dim + d] = kh * decay_last;
            W_out[static_cast<ulong>(i) * head_k_dim + d] = kh;
        }
    }
    __syncthreads();

    for (uint idx = tid; idx < C * C; idx += 128u) {
        const uint i = idx >> 5, j = idx & 31u;
        float m_val = 0.0f, a_val = 0.0f;
        if (i < clen && j < clen && i >= j) {
            const float g_diff = expf(sG[i] - sG[j]);
            const float* ki = W_out + static_cast<ulong>(i) * head_k_dim;
            const float* kj = W_out + static_cast<ulong>(j) * head_k_dim;
            const float* qi = Qd_out + static_cast<ulong>(i) * head_k_dim;
            float dot_kk = 0.0f, dot_qk = 0.0f;
            for (uint d = 0u; d < head_k_dim; ++d) {
                const float kjv = kj[d];
                dot_qk = fmaf(qi[d], kjv, dot_qk);
                if (i > j) dot_kk = fmaf(ki[d], kjv, dot_kk);
            }
            a_val = g_diff * dot_qk;
            if (i > j) m_val = sBeta[i] * g_diff * dot_kk;
        }
        sM[idx] = m_val;
        sT[idx] = (i == j && i < clen) ? 1.0f : 0.0f;
        A_out[idx] = a_val;
    }
    __syncthreads();

    for (uint i = sg; i < clen; i += 4u) {
        const float decay_start = expf(sG[i]);
        for (uint d = lane; d < head_k_dim; d += 32u) {
            Qd_out[static_cast<ulong>(i) * head_k_dim + d] *= decay_start;
        }
    }

    if (sg == 0u) {
        for (uint i = 1u; i < clen; ++i) {
            float sum = 0.0f;
            if (lane < i) {
                for (uint m = lane; m < i; ++m) sum = fmaf(sM[i * C + m], sT[m * C + lane], sum);
                sT[i * C + lane] = -sum;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    for (uint idx = tid; idx < C * C; idx += 128u) {
        const uint j = idx & 31u;
        const float t_ij = sT[idx] * sBeta[j];
        sT[idx] = t_ij;
        sM[idx] = t_ij * expf(sG[j]);
    }
    __syncthreads();

    if (tid < head_k_dim) {
        float k_col[32];
        for (uint j = 0u; j < clen; ++j) k_col[j] = W_out[static_cast<ulong>(j) * head_k_dim + tid];
        for (uint i = 0u; i < clen; ++i) {
            float acc = 0.0f;
            for (uint j = 0u; j <= i; ++j) acc = fmaf(sM[i * C + j], k_col[j], acc);
            W_out[static_cast<ulong>(i) * head_k_dim + tid] = acc;
        }
    }

    for (uint dv = tid; dv < head_v_dim; dv += 128u) {
        float v_col[32];
        for (uint j = 0u; j < clen; ++j) {
            const ulong row_base = static_cast<ulong>(t0 + j) * conv_dim;
            v_col[j] = bf16_to_f32(mixed[row_base + q_total * 2u + static_cast<ulong>(hv) * head_v_dim + dv]);
        }
        for (uint i = 0u; i < clen; ++i) {
            float acc = 0.0f;
            for (uint j = 0u; j <= i; ++j) acc = fmaf(sT[i * C + j], v_col[j], acc);
            U_out[static_cast<ulong>(i) * head_v_dim + dv] = acc;
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 2) gdn_wy_scan_f32(
    TENSA_GRID_PARAM,
    const float* scratch,
    float* state,
    float* out_f32,
    uint seq_len,
    uint commit_len,
    uint num_v_heads,
    uint head_k_dim,
    uint head_v_dim
) {
    constexpr uint C = 32u;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint v_tile = tgid.x;
    const uint hv = tgid.y;
    if (hv >= num_v_heads) return;

    const uint dv = v_tile * 32u + lane;
    const bool valid_dv = (dv < head_v_dim);
    const uint dk_base = sg * 32u;
    const uint dk_len = (dk_base < head_k_dim) ? ((head_k_dim - dk_base < 32u) ? (head_k_dim - dk_base) : 32u) : 0u;

    const uint num_chunks = (seq_len + C - 1u) / C;
    const ulong chunk_stride = static_cast<ulong>(C) * static_cast<ulong>(3u * head_k_dim + head_v_dim + C) + 1ul;
    float* s_head = state + static_cast<ulong>(hv) * head_k_dim * head_v_dim;

    __shared__ float s_ws[4 * 32 * 32];
    __shared__ float s_vnew[32 * 32];
    __shared__ float s_mat[32 * 32];

    float s_col[32];
    if (valid_dv) {
        for (uint i = 0u; i < dk_len; ++i) s_col[i] = s_head[static_cast<ulong>(dk_base + i) * head_v_dim + dv];
    }

    for (uint chunk = 0u; chunk < num_chunks; ++chunk) {
        const uint t0 = chunk * C;
        const uint clen = (seq_len - t0 < C) ? (seq_len - t0) : C;
        const float* base = scratch + (static_cast<ulong>(hv) * num_chunks + chunk) * chunk_stride;
        const float* W_in = base;
        const float* Qd_in = W_in + static_cast<ulong>(C) * head_k_dim;
        const float* Kd_in = Qd_in + static_cast<ulong>(C) * head_k_dim;
        const float* U_in = Kd_in + static_cast<ulong>(C) * head_k_dim;
        const float* A_in = U_in + static_cast<ulong>(C) * head_v_dim;
        const float exp_glast = A_in[C * C];

        for (uint t = 0u; t < clen; ++t) {
            float acc = 0.0f;
            if (valid_dv) {
                const float* wt = W_in + static_cast<ulong>(t) * head_k_dim + dk_base;
                for (uint i = 0u; i < dk_len; ++i) acc = fmaf(wt[i], s_col[i], acc);
            }
            s_ws[(sg * C + t) * 32u + lane] = acc;
        }
        __syncthreads();

        if (sg == 0u && valid_dv) {
            for (uint t = 0u; t < clen; ++t) {
                const float ws = s_ws[(0u * C + t) * 32u + lane] + s_ws[(1u * C + t) * 32u + lane]
                               + s_ws[(2u * C + t) * 32u + lane] + s_ws[(3u * C + t) * 32u + lane];
                s_vnew[t * 32u + lane] = U_in[static_cast<ulong>(t) * head_v_dim + dv] - ws;
            }
        }
        __syncthreads();

        for (uint t = 0u; t < clen; ++t) {
            float acc = 0.0f;
            if (valid_dv) {
                const float* qt = Qd_in + static_cast<ulong>(t) * head_k_dim + dk_base;
                for (uint i = 0u; i < dk_len; ++i) acc = fmaf(qt[i], s_col[i], acc);
            }
            s_ws[(sg * C + t) * 32u + lane] = acc;
        }
        const uint tid = sg * 32u + lane;
        for (uint idx = tid; idx < C * C; idx += 128u) s_mat[idx] = A_in[idx];
        __syncthreads();

        if (valid_dv) {
            for (uint t = sg; t < clen; t += 4u) {
                float o_val = s_ws[(0u * C + t) * 32u + lane] + s_ws[(1u * C + t) * 32u + lane]
                            + s_ws[(2u * C + t) * 32u + lane] + s_ws[(3u * C + t) * 32u + lane];
                for (uint j = 0u; j <= t; ++j) o_val = fmaf(s_mat[t * C + j], s_vnew[j * 32u + lane], o_val);
                out_f32[(static_cast<ulong>(t0 + t) * num_v_heads + hv) * head_v_dim + dv] = o_val;
            }
            for (uint i = 0u; i < dk_len; ++i) s_col[i] *= exp_glast;
            for (uint t = 0u; t < clen; ++t) {
                const float vn = s_vnew[t * 32u + lane];
                const float* kt = Kd_in + static_cast<ulong>(t) * head_k_dim + dk_base;
                for (uint i = 0u; i < dk_len; ++i) s_col[i] = fmaf(kt[i], vn, s_col[i]);
            }
        }
        __syncthreads();
    }

    if (commit_len == seq_len && valid_dv) {
        for (uint i = 0u; i < dk_len; ++i) s_head[static_cast<ulong>(dk_base + i) * head_v_dim + dv] = s_col[i];
    }
}

TENSA_KERNEL_BOUNDS(128, 4) sdpa_gqa_gated_decode_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* gate,
    bf16_t* out,
    uint l_q,
    uint l_k,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    float scale,
    uint is_causal,
    uint q_offset,
    uint has_gate
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint head = tgid.x;
    const uint q_idx = tgid.y;
    if (head >= num_q_heads || q_idx >= l_q) return;

    const uint kv_head = head / (num_q_heads / num_kv_heads);
    const uint k_limit = (is_causal != 0u) ? ace_gdn_detail::min_u32(l_k, q_offset + q_idx + 1u) : l_k;
    const uint q_stride = num_q_heads * head_dim;
    const uint kv_stride = num_kv_heads * head_dim;

    const bf16_t* q_ptr = q + static_cast<ulong>(q_idx) * q_stride + static_cast<ulong>(head) * head_dim;
    bf16_t* out_ptr = out + static_cast<ulong>(q_idx) * q_stride + static_cast<ulong>(head) * head_dim;
    const bf16_t* gate_ptr = gate + static_cast<ulong>(q_idx) * q_stride + static_cast<ulong>(head) * head_dim;

    float max_score = -1e30f, sum_exp = 0.0f;
    float q_reg[8], acc[8];
    const uint n_iters = (head_dim + 31u) >> 5;
    for (uint j = 0u; j < n_iters; ++j) {
        const uint d = (j << 5) + lane;
        q_reg[j] = (d < head_dim) ? bf16_to_f32(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    for (uint kp = sg; kp < k_limit; kp += 4u) {
        const ulong kv_base = static_cast<ulong>(kp) * kv_stride + static_cast<ulong>(kv_head) * head_dim;
        const bf16_t* k_ptr = k + kv_base;
        const bf16_t* v_ptr = v + kv_base;
        float dot_qk = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            const uint d = (j << 5) + lane;
            if (d < head_dim) dot_qk = fmaf(q_reg[j], bf16_to_f32(__ldg(k_ptr + d)), dot_qk);
        }
        const float score = simd_sum(dot_qk) * scale;
        const float new_max = fmaxf(max_score, score);
        const float alpha = (sum_exp == 0.0f) ? 0.0f : expf(max_score - new_max);
        const float p = expf(score - new_max);
        sum_exp = fmaf(sum_exp, alpha, p);
        max_score = new_max;
        for (uint j = 0u; j < n_iters; ++j) {
            const uint d = (j << 5) + lane;
            if (d < head_dim) acc[j] = fmaf(acc[j], alpha, p * bf16_to_f32(__ldg(v_ptr + d)));
        }
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4 * 256];
    if (lane == 0u) { s_m[sg] = max_score; s_l[sg] = sum_exp; }
    for (uint j = 0u; j < n_iters; ++j) {
        const uint d = (j << 5) + lane;
        if (d < head_dim) s_acc[sg * 256u + d] = acc[j];
    }
    __syncthreads();

    if (sg != 0u) return;
    const float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    const float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - gm) : 0.0f;
    const float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - gm) : 0.0f;
    const float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - gm) : 0.0f;
    const float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - gm) : 0.0f;
    const float gl = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
    const float inv_l = (gl > 1e-20f) ? (1.0f / gl) : 0.0f;

    for (uint j = 0u; j < n_iters; ++j) {
        const uint d = (j << 5) + lane;
        if (d < head_dim) {
            float val = (w0 * s_acc[0u * 256u + d] + w1 * s_acc[1u * 256u + d]
                       + w2 * s_acc[2u * 256u + d] + w3 * s_acc[3u * 256u + d]) * inv_l;
            if (has_gate != 0u) val *= ace_gdn_detail::safe_sigmoid_gdn(bf16_to_f32(gate_ptr[d]));
            out_ptr[d] = f32_to_bf16(val);
        }
    }
}

/// SM80+ BF16 Tensor Core Tiled FlashAttention-2 for DiT / LM Prefill (`BQ=64, BK=32`,
/// supports `head_dim == 128` and `head_dim == 256` with optional causal mask + sigmoid gate).
/// Grid: `(num_q_heads, ceil(l_q / 64), 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 1) sdpa_gqa_gated_fa2_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* gate,
    bf16_t* out,
    uint l_q,
    uint l_k,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    float scale,
    uint is_causal,
    uint q_offset,
    uint has_gate
) {
    constexpr uint BQ = 64u, BK = 32u;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint head = tgid.x;
    const uint q_base = tgid.y * BQ;
    if (head >= num_q_heads || q_base >= l_q) return;

    const uint kv_head = head / (num_q_heads / num_kv_heads);
    const uint q_stride = num_q_heads * head_dim;
    const uint kv_stride = num_kv_heads * head_dim;
    const uint q_lim = (l_q - q_base < BQ) ? (l_q - q_base) : BQ;
    const uint k_max = (is_causal != 0u) ? ace_gdn_detail::min_u32(l_k, q_offset + q_base + q_lim) : l_k;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Shared memory: sQ[64, 256] is 32 KiB, sK[32, 256] is 16 KiB -> keep sK & sV shared sequentially (32+16=48 KiB <= 48 KiB SM80 default!)
    __shared__ ushort sQ[BQ * 256u];
    __shared__ ushort sKV[BK * 256u];

    const uint d_tiles = head_dim >> 3; // <= 32
    const uint k_tiles = head_dim >> 4; // <= 16
    for (uint idx = tid; idx < BQ * head_dim; idx += 128u) {
        const uint r = idx / head_dim, d = idx % head_dim;
        const uint gq = q_base + r;
        sQ[r * 256u + d] = (gq < l_q) ? q[static_cast<ulong>(gq) * q_stride + static_cast<ulong>(head) * head_dim + d] : 0u;
    }
    __syncthreads();

    const uint warp_q0 = sg * 16u;
    const uint g = lane >> 2, t4 = lane & 3u;
    float o_acc[32][4];
#pragma unroll
    for (uint di = 0u; di < 32u; ++di) { o_acc[di][0] = 0.f; o_acc[di][1] = 0.f; o_acc[di][2] = 0.f; o_acc[di][3] = 0.f; }
    float m_row[2] = {-1e30f, -1e30f}, l_row[2] = {0.f, 0.f};

    for (uint k0 = 0u; k0 < k_max; k0 += BK) {
        const uint k_lim = (k_max - k0 < BK) ? (k_max - k0) : BK;
        // Load K into sKV
        for (uint idx = tid; idx < BK * head_dim; idx += 128u) {
            const uint r = idx / head_dim, d = idx % head_dim;
            sKV[r * 256u + d] = (r < k_lim)
                ? k[static_cast<ulong>(k0 + r) * kv_stride + static_cast<ulong>(kv_head) * head_dim + d]
                : 0u;
        }
        __syncthreads();

        float s_tile[4][4];
#pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) { s_tile[ni][0] = 0.f; s_tile[ni][1] = 0.f; s_tile[ni][2] = 0.f; s_tile[ni][3] = 0.f; }
        for (uint kk = 0u; kk < k_tiles; ++kk) {
            const uint d0 = kk * 16u;
            const uint q_r0 = warp_q0 + g, q_r1 = warp_q0 + g + 8u;
            uint a_reg[4];
            a_reg[0] = static_cast<uint>(sQ[q_r0 * 256u + d0 + 2u * t4]) | (static_cast<uint>(sQ[q_r0 * 256u + d0 + 2u * t4 + 1u]) << 16);
            a_reg[1] = static_cast<uint>(sQ[q_r1 * 256u + d0 + 2u * t4]) | (static_cast<uint>(sQ[q_r1 * 256u + d0 + 2u * t4 + 1u]) << 16);
            a_reg[2] = static_cast<uint>(sQ[q_r0 * 256u + d0 + 8u + 2u * t4]) | (static_cast<uint>(sQ[q_r0 * 256u + d0 + 8u + 2u * t4 + 1u]) << 16);
            a_reg[3] = static_cast<uint>(sQ[q_r1 * 256u + d0 + 8u + 2u * t4]) | (static_cast<uint>(sQ[q_r1 * 256u + d0 + 8u + 2u * t4 + 1u]) << 16);
#pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                const uint k_r = ni * 8u + g;
                uint b_reg[2];
                b_reg[0] = static_cast<uint>(sKV[k_r * 256u + d0 + 2u * t4]) | (static_cast<uint>(sKV[k_r * 256u + d0 + 2u * t4 + 1u]) << 16);
                b_reg[1] = static_cast<uint>(sKV[k_r * 256u + d0 + 8u + 2u * t4]) | (static_cast<uint>(sKV[k_r * 256u + d0 + 8u + 2u * t4 + 1u]) << 16);
                tensa_mma_m16n8k16_bf16(s_tile[ni], a_reg, b_reg, s_tile[ni]);
            }
        }
        __syncthreads();

        // Load V into sKV (reusing SMEM so total SMEM stays 48 KiB!)
        for (uint idx = tid; idx < BK * head_dim; idx += 128u) {
            const uint r = idx / head_dim, d = idx % head_dim;
            sKV[r * 256u + d] = (r < k_lim)
                ? v[static_cast<ulong>(k0 + r) * kv_stride + static_cast<ulong>(kv_head) * head_dim + d]
                : 0u;
        }
        __syncthreads();

        const uint gq0 = q_offset + q_base + warp_q0 + g;
        const uint gq1 = gq0 + 8u;
        float row_max[2] = {-1e30f, -1e30f};
#pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            const uint kc0 = ni * 8u + 2u * t4, kc1 = kc0 + 1u;
            const bool ok00 = (kc0 < k_lim) && (is_causal == 0u || (k0 + kc0) <= gq0);
            const bool ok01 = (kc1 < k_lim) && (is_causal == 0u || (k0 + kc1) <= gq0);
            const bool ok10 = (kc0 < k_lim) && (is_causal == 0u || (k0 + kc0) <= gq1);
            const bool ok11 = (kc1 < k_lim) && (is_causal == 0u || (k0 + kc1) <= gq1);
            s_tile[ni][0] = ok00 ? (s_tile[ni][0] * scale) : -1e30f;
            s_tile[ni][1] = ok01 ? (s_tile[ni][1] * scale) : -1e30f;
            s_tile[ni][2] = ok10 ? (s_tile[ni][2] * scale) : -1e30f;
            s_tile[ni][3] = ok11 ? (s_tile[ni][3] * scale) : -1e30f;
            row_max[0] = fmaxf(row_max[0], fmaxf(s_tile[ni][0], s_tile[ni][1]));
            row_max[1] = fmaxf(row_max[1], fmaxf(s_tile[ni][2], s_tile[ni][3]));
        }
        row_max[0] = fmaxf(row_max[0], __shfl_xor_sync(0xffffffffu, row_max[0], 1));
        row_max[0] = fmaxf(row_max[0], __shfl_xor_sync(0xffffffffu, row_max[0], 2));
        row_max[1] = fmaxf(row_max[1], __shfl_xor_sync(0xffffffffu, row_max[1], 1));
        row_max[1] = fmaxf(row_max[1], __shfl_xor_sync(0xffffffffu, row_max[1], 2));

        const float m_new0 = fmaxf(m_row[0], row_max[0]), m_new1 = fmaxf(m_row[1], row_max[1]);
        const float a0 = (k0 == 0u) ? 0.0f : expf(m_row[0] - m_new0);
        const float a1 = (k0 == 0u) ? 0.0f : expf(m_row[1] - m_new1);
        if (k0 > 0u) {
            for (uint di = 0u; di < d_tiles; ++di) {
                o_acc[di][0] *= a0; o_acc[di][1] *= a0; o_acc[di][2] *= a1; o_acc[di][3] *= a1;
            }
        }

        float p_sum0 = 0.0f, p_sum1 = 0.0f;
        uint p_reg[2][4];
#pragma unroll
        for (uint half_k = 0u; half_k < 2u; ++half_k) {
            const uint n0 = half_k * 2u, n1 = n0 + 1u;
            const float p00 = (s_tile[n0][0] > -1e20f) ? expf(s_tile[n0][0] - m_new0) : 0.0f;
            const float p01 = (s_tile[n0][1] > -1e20f) ? expf(s_tile[n0][1] - m_new0) : 0.0f;
            const float p02 = (s_tile[n0][2] > -1e20f) ? expf(s_tile[n0][2] - m_new1) : 0.0f;
            const float p03 = (s_tile[n0][3] > -1e20f) ? expf(s_tile[n0][3] - m_new1) : 0.0f;
            const float p10 = (s_tile[n1][0] > -1e20f) ? expf(s_tile[n1][0] - m_new0) : 0.0f;
            const float p11 = (s_tile[n1][1] > -1e20f) ? expf(s_tile[n1][1] - m_new0) : 0.0f;
            const float p12 = (s_tile[n1][2] > -1e20f) ? expf(s_tile[n1][2] - m_new1) : 0.0f;
            const float p13 = (s_tile[n1][3] > -1e20f) ? expf(s_tile[n1][3] - m_new1) : 0.0f;
            p_sum0 += (p00 + p01) + (p10 + p11);
            p_sum1 += (p02 + p03) + (p12 + p13);
            p_reg[half_k][0] = tensa_f32x2_to_bf16x2(p00, p01);
            p_reg[half_k][1] = tensa_f32x2_to_bf16x2(p02, p03);
            p_reg[half_k][2] = tensa_f32x2_to_bf16x2(p10, p11);
            p_reg[half_k][3] = tensa_f32x2_to_bf16x2(p12, p13);
        }
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
        p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
        p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);
        l_row[0] = fmaf(l_row[0], a0, p_sum0);
        l_row[1] = fmaf(l_row[1], a1, p_sum1);
        m_row[0] = m_new0; m_row[1] = m_new1;

        for (uint di = 0u; di < d_tiles; ++di) {
            const uint col = di * 8u + g;
#pragma unroll
            for (uint half_k = 0u; half_k < 2u; ++half_k) {
                const uint k_off = half_k * 16u;
                uint v_reg[2];
                v_reg[0] = static_cast<uint>(sKV[(k_off + 2u * t4) * 256u + col]) | (static_cast<uint>(sKV[(k_off + 2u * t4 + 1u) * 256u + col]) << 16);
                v_reg[1] = static_cast<uint>(sKV[(k_off + 8u + 2u * t4) * 256u + col]) | (static_cast<uint>(sKV[(k_off + 8u + 2u * t4 + 1u) * 256u + col]) << 16);
                tensa_mma_m16n8k16_bf16(o_acc[di], p_reg[half_k], v_reg, o_acc[di]);
            }
        }
        __syncthreads();
    }

    const float inv0 = (l_row[0] > 1e-20f) ? (1.0f / l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 1e-20f) ? (1.0f / l_row[1]) : 0.0f;
    const uint r0 = q_base + warp_q0 + g, r1 = r0 + 8u;
    for (uint di = 0u; di < d_tiles; ++di) {
        const uint d0 = di * 8u + 2u * t4;
        if (r0 < l_q) {
            bf16_t* o0 = out + static_cast<ulong>(r0) * q_stride + static_cast<ulong>(head) * head_dim;
            const bf16_t* g0 = gate + static_cast<ulong>(r0) * q_stride + static_cast<ulong>(head) * head_dim;
            float v0 = o_acc[di][0] * inv0, v1 = o_acc[di][1] * inv0;
            if (has_gate != 0u) { v0 *= ace_gdn_detail::safe_sigmoid_gdn(bf16_to_f32(g0[d0])); v1 *= ace_gdn_detail::safe_sigmoid_gdn(bf16_to_f32(g0[d0 + 1u])); }
            o0[d0] = f32_to_bf16(v0); o0[d0 + 1u] = f32_to_bf16(v1);
        }
        if (r1 < l_q) {
            bf16_t* o1 = out + static_cast<ulong>(r1) * q_stride + static_cast<ulong>(head) * head_dim;
            const bf16_t* g1 = gate + static_cast<ulong>(r1) * q_stride + static_cast<ulong>(head) * head_dim;
            float v2 = o_acc[di][2] * inv1, v3 = o_acc[di][3] * inv1;
            if (has_gate != 0u) { v2 *= ace_gdn_detail::safe_sigmoid_gdn(bf16_to_f32(g1[d0])); v3 *= ace_gdn_detail::safe_sigmoid_gdn(bf16_to_f32(g1[d0 + 1u])); }
            o1[d0] = f32_to_bf16(v2); o1[d0 + 1u] = f32_to_bf16(v3);
        }
    }
#else
    for (uint r = sg; r < BQ; r += 4u) {
        const uint q_idx = q_base + r;
        if (q_idx >= l_q) continue;
        const uint k_limit = (is_causal != 0u) ? ace_gdn_detail::min_u32(l_k, q_offset + q_idx + 1u) : l_k;
        const bf16_t* q_ptr = q + static_cast<ulong>(q_idx) * q_stride + static_cast<ulong>(head) * head_dim;
        bf16_t* o_ptr = out + static_cast<ulong>(q_idx) * q_stride + static_cast<ulong>(head) * head_dim;
        const bf16_t* g_ptr = gate + static_cast<ulong>(q_idx) * q_stride + static_cast<ulong>(head) * head_dim;
        float q_reg[8], acc[8];
        const uint n_iters = (head_dim + 31u) >> 5;
        for (uint j = 0u; j < n_iters; ++j) { uint d = (j << 5) + lane; q_reg[j] = (d < head_dim) ? bf16_to_f32(q_ptr[d]) : 0.f; acc[j] = 0.f; }
        float ms = -INFINITY, se = 0.f;
        for (uint kp = 0u; kp < k_limit; ++kp) {
            const ulong kv_b = static_cast<ulong>(kp) * kv_stride + static_cast<ulong>(kv_head) * head_dim;
            float dot_qk = 0.f;
            for (uint j = 0u; j < n_iters; ++j) { uint d = (j << 5) + lane; if (d < head_dim) dot_qk = fmaf(q_reg[j], bf16_to_f32(k[kv_b + d]), dot_qk); }
            float sc = simd_sum(dot_qk) * scale;
            float nm = fmaxf(ms, sc), a = (ms == -INFINITY) ? 0.f : expf(ms - nm), p = expf(sc - nm);
            se = se * a + p; ms = nm;
            for (uint j = 0u; j < n_iters; ++j) { uint d = (j << 5) + lane; if (d < head_dim) acc[j] = fmaf(p, bf16_to_f32(v[kv_b + d]), acc[j] * a); }
        }
        float inv_s = (se > 0.f) ? (1.f / se) : 0.f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = (j << 5) + lane;
            if (d < head_dim) {
                float val = acc[j] * inv_s;
                if (has_gate != 0u) val *= ace_gdn_detail::safe_sigmoid_gdn(bf16_to_f32(g_ptr[d]));
                o_ptr[d] = f32_to_bf16(val);
            }
        }
    }
#endif
}
