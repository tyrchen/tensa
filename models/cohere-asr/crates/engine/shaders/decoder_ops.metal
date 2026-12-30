#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Transformer Decoder Ops: Embedding, QK-Norm, GQA Self-Attn, Cross-Attn, Argmax
// ============================================================================

/// Token embedding lookup: out[t, d] = table[ids[t], d].
kernel void embed_lookup_bf16(
    device const uint* ids [[buffer(0)]],
    device const bfloat* table [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& hidden_size [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= hidden_size || t >= seq_len) return;
    uint id = ids[t];
    out[(ulong)t * (ulong)hidden_size + (ulong)d] = table[(ulong)id * (ulong)hidden_size + (ulong)d];
}

/// Per-head RMSNorm (NO RoPE) in-place on [T, H, D] — used for Cross-Attention Q and K.
/// Grid: (H, T, 1), Threadgroup: (32, 1, 1).
kernel void qk_norm_only_bf16(
    device bfloat* buf [[buffer(0)]],
    device const bfloat* norm_w [[buffer(1)]],
    constant uint& num_heads [[buffer(2)]],
    constant uint& head_dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    device bfloat* ptr = buf + ((ulong)t * (ulong)num_heads + (ulong)h) * (ulong)head_dim;

    float sum_sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32) {
        float v = float(ptr[d]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    float inv_rms = rsqrt(sum_sq / float(head_dim) + eps);
    for (uint d = lane; d < head_dim; d += 32) {
        bfloat normed = bfloat(float(ptr[d]) * inv_rms);
        ptr[d] = bfloat(float(normed) * float(norm_w[d]));
    }
}

/// Copies K and V from [T, H_kv, D] into KV cache at positions [pos_offset .. pos_offset + T).
kernel void kv_cache_write_bf16(
    device const bfloat* k_in [[buffer(0)]],
    device const bfloat* v_in [[buffer(1)]],
    device bfloat* k_cache [[buffer(2)]],
    device bfloat* v_cache [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& kv_dim [[buffer(5)]],
    constant uint& pos_offset [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= kv_dim || t >= seq_len) return;
    ulong src = (ulong)t * (ulong)kv_dim + (ulong)d;
    ulong dst = (ulong)(pos_offset + t) * (ulong)kv_dim + (ulong)d;
    k_cache[dst] = k_in[src];
    v_cache[dst] = v_in[src];
}

/// Causal GQA Attention over self-KV cache:
/// Q: [T_q, H_q, D], K/V cache: [max_len, H_kv, D], O: [T_q, H_q, D].
/// Query at index tq attends to keys [0 .. pos_offset + tq].
/// Grid: (H_q, T_q, 1), Threadgroup: (32, 1, 1).
kernel void decoder_causal_gqa_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& t_q [[buffer(4)]],
    constant uint& pos_offset [[buffer(5)]],
    constant uint& num_q_heads [[buffer(6)]],
    constant uint& num_kv_heads [[buffer(7)]],
    constant uint& head_dim [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint hq = tgid.x;
    uint tq = tgid.y;
    if (hq >= num_q_heads || tq >= t_q) return;

    uint group_size = num_q_heads / num_kv_heads;
    uint hkv = hq / group_size;

    device const bfloat* q_ptr = q + ((ulong)tq * (ulong)num_q_heads + (ulong)hq) * (ulong)head_dim;
    device bfloat* o_ptr = out + ((ulong)tq * (ulong)num_q_heads + (ulong)hq) * (ulong)head_dim;

    float scale = rsqrt(float(head_dim));
    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint n_el = (head_dim + 31) / 32;
    for (uint j = 0; j < n_el; ++j) {
        uint d = lane + j * 32;
        q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    uint kv_len = pos_offset + tq + 1;

    for (uint tk = 0; tk < kv_len; ++tk) {
        device const bfloat* k_ptr = k_cache + ((ulong)tk * (ulong)num_kv_heads + (ulong)hkv) * (ulong)head_dim;
        device const bfloat* v_ptr = v_cache + ((ulong)tk * (ulong)num_kv_heads + (ulong)hkv) * (ulong)head_dim;

        float dot_qk = 0.0f;
        for (uint j = 0; j < n_el; ++j) {
            uint d = lane + j * 32;
            if (d < head_dim) dot_qk += q_reg[j] * float(k_ptr[d]);
        }
        dot_qk = simd_sum(dot_qk) * scale;

        float m_new = max(m_max, dot_qk);
        float alpha = exp(m_max - m_new);
        float beta = exp(dot_qk - m_new);
        l_sum = l_sum * alpha + beta;
        m_max = m_new;

        for (uint j = 0; j < n_el; ++j) {
            uint d = lane + j * 32;
            if (d < head_dim) acc[j] = acc[j] * alpha + beta * float(v_ptr[d]);
        }
    }

    float inv_l = (l_sum > 1e-20f) ? (1.0f / l_sum) : 0.0f;
    for (uint j = 0; j < n_el; ++j) {
        uint d = lane + j * 32;
        if (d < head_dim) o_ptr[d] = bfloat(acc[j] * inv_l);
    }
}

/// Cross-Attention over static Encoder K/V cache:
/// Q: [T_q, H, D], K_enc / V_enc: [T_enc, H, D], O: [T_q, H, D]. Valid keys: [0 .. valid_enc).
/// Grid: (H, T_q, 1), Threadgroup: (32, 1, 1).
kernel void decoder_cross_attn_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_enc [[buffer(1)]],
    device const bfloat* v_enc [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& t_q [[buffer(4)]],
    constant uint& valid_enc [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint tq = tgid.y;
    if (h >= num_heads || tq >= t_q) return;

    device const bfloat* q_ptr = q + ((ulong)tq * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
    device bfloat* o_ptr = out + ((ulong)tq * (ulong)num_heads + (ulong)h) * (ulong)head_dim;

    float scale = rsqrt(float(head_dim));
    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint n_el = (head_dim + 31) / 32;
    for (uint j = 0; j < n_el; ++j) {
        uint d = lane + j * 32;
        q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint tk = 0; tk < valid_enc; ++tk) {
        device const bfloat* k_ptr = k_enc + ((ulong)tk * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
        device const bfloat* v_ptr = v_enc + ((ulong)tk * (ulong)num_heads + (ulong)h) * (ulong)head_dim;

        float dot_qk = 0.0f;
        for (uint j = 0; j < n_el; ++j) {
            uint d = lane + j * 32;
            if (d < head_dim) dot_qk += q_reg[j] * float(k_ptr[d]);
        }
        dot_qk = simd_sum(dot_qk) * scale;

        float m_new = max(m_max, dot_qk);
        float alpha = exp(m_max - m_new);
        float beta = exp(dot_qk - m_new);
        l_sum = l_sum * alpha + beta;
        m_max = m_new;

        for (uint j = 0; j < n_el; ++j) {
            uint d = lane + j * 32;
            if (d < head_dim) acc[j] = acc[j] * alpha + beta * float(v_ptr[d]);
        }
    }

    float inv_l = (l_sum > 1e-20f) ? (1.0f / l_sum) : 0.0f;
    for (uint j = 0; j < n_el; ++j) {
        uint d = lane + j * 32;
        if (d < head_dim) o_ptr[d] = bfloat(acc[j] * inv_l);
    }
}

// ============================================================================
// Two-Pass GPU Argmax (returns only 4 bytes!) + BF16 -> F32 logits conversion
// ============================================================================

kernel void argmax_pass1_bf16(
    device const bfloat* logits [[buffer(0)]],
    device float* block_vals [[buffer(1)]],
    device uint* block_idxs [[buffer(2)]],
    constant uint& vocab_size [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_val[256];
    threadgroup uint s_idx[256];

    uint chunk = (vocab_size + 63) / 64;
    uint start = tgid * chunk;
    uint end = min(start + chunk, vocab_size);

    float best_v = -1e30f;
    uint best_i = 0;
    for (uint i = start + tid; i < end; i += tg_size) {
        float v = float(logits[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg_size / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        block_vals[tgid] = s_val[0];
        block_idxs[tgid] = s_idx[0];
    }
}

kernel void argmax_pass2(
    device const float* block_vals [[buffer(0)]],
    device const uint* block_idxs [[buffer(1)]],
    device uint* out_id [[buffer(2)]],
    constant uint& num_blocks [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid != 0) return;
    float best_v = -1e30f;
    uint best_i = 0;
    for (uint i = 0; i < num_blocks; ++i) {
        if (block_vals[i] > best_v) {
            best_v = block_vals[i];
            best_i = block_idxs[i];
        }
    }
    out_id[0] = best_i;
}

kernel void logits_bf16_to_f32(
    device const bfloat* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = float(src[gid]);
}

// ============================================================================
// Fused Batched Decoder Kernels (supports B=1 single-track & B=2 dual-track)
// ============================================================================

/// Fused QKV split + per-head QK RMSNorm + half-split RoPE + KV cache write.
/// Input: `qkv` [B * T, (H_q + 2 * H_kv) * D].
/// Writes `q_out` [B * T, H_q, D], `k_cache` & `v_cache` at slot `(b + batch_slot_offset) * kv_cache_stride + pos_offset + t`.
/// Grid: (H_q + 2 * H_kv, B * T, 1), Threadgroup: (32, 1, 1).
kernel void dec_qkv_split_norm_rope_kv_bf16(
    device const bfloat* qkv [[buffer(0)]],
    device const bfloat* q_norm_w [[buffer(1)]],
    device const bfloat* k_norm_w [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_cache [[buffer(4)]],
    device bfloat* v_cache [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    constant uint& num_q_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant uint& pos_offset [[buffer(10)]],
    constant uint& kv_cache_stride [[buffer(11)]],
    constant uint& batch_slot_offset [[buffer(12)]],
    constant float& rope_theta [[buffer(13)]],
    constant float& eps [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h_all = tgid.x;
    uint row = tgid.y;
    uint b = row / seq_len;
    uint t = row % seq_len;

    uint q_dim = num_q_heads * head_dim;
    uint kv_dim = num_kv_heads * head_dim;
    uint qkv_dim = q_dim + 2u * kv_dim;
    device const bfloat* qkv_row = qkv + (ulong)row * (ulong)qkv_dim;

    if (h_all >= num_q_heads + num_kv_heads) {
        uint hkv = h_all - num_q_heads - num_kv_heads;
        if (hkv >= num_kv_heads) return;
        ulong cache_pos = (ulong)(b + batch_slot_offset) * (ulong)kv_cache_stride + (ulong)(pos_offset + t);
        device const bfloat* src = qkv_row + q_dim + kv_dim + hkv * head_dim;
        device bfloat* dst = v_cache + (cache_pos * (ulong)num_kv_heads + (ulong)hkv) * (ulong)head_dim;
        for (uint d = lane; d < head_dim; d += 32u) {
            dst[d] = src[d];
        }
        return;
    }

    bool is_q = (h_all < num_q_heads);
    uint h = is_q ? h_all : (h_all - num_q_heads);
    device const bfloat* src = qkv_row + (is_q ? (h * head_dim) : (q_dim + h * head_dim));
    device const bfloat* norm_w = is_q ? q_norm_w : k_norm_w;
    device bfloat* dst;
    if (is_q) {
        dst = q_out + ((ulong)row * (ulong)num_q_heads + (ulong)h) * (ulong)head_dim;
    } else {
        ulong cache_pos = (ulong)(b + batch_slot_offset) * (ulong)kv_cache_stride + (ulong)(pos_offset + t);
        dst = k_cache + (cache_pos * (ulong)num_kv_heads + (ulong)h) * (ulong)head_dim;
    }

    float sum_sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32u) {
        float v = float(src[d]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    float inv_rms = rsqrt(sum_sq / float(head_dim) + eps);

    uint half_d = head_dim >> 1;
    float pos = float(pos_offset + t);
    for (uint i = lane; i < half_d; i += 32u) {
        float x1 = float(bfloat(float(src[i]) * inv_rms)) * float(norm_w[i]);
        float x2 = float(bfloat(float(src[i + half_d]) * inv_rms)) * float(norm_w[i + half_d]);
        float inv_freq = pow(rope_theta, -float(2u * i) / float(head_dim));
        float angle = pos * inv_freq;
        float c = cos(angle);
        float s = sin(angle);
        dst[i] = bfloat(x1 * c - x2 * s);
        dst[i + half_d] = bfloat(x2 * c + x1 * s);
    }
}

/// Graph-invariant fused QKV split + QK-Norm + RoPE + KV write reading `pos_offset` from device
/// buffer `pos_offset_dev[0]` (zero scalar param updates across decode steps).
kernel void dec_qkv_split_norm_rope_kv_devpos_bf16(
    device const bfloat* qkv [[buffer(0)]],
    device const bfloat* q_norm_w [[buffer(1)]],
    device const bfloat* k_norm_w [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_cache [[buffer(4)]],
    device bfloat* v_cache [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    constant uint& num_q_heads [[buffer(7)]],
    constant uint& num_kv_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    device const uint* pos_offset_dev [[buffer(10)]],
    constant uint& kv_cache_stride [[buffer(11)]],
    constant uint& batch_slot_offset [[buffer(12)]],
    constant float& rope_theta [[buffer(13)]],
    constant float& eps [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint pos_offset = pos_offset_dev[0];
    uint h_all = tgid.x;
    uint row = tgid.y;
    uint b = row / seq_len;
    uint t = row % seq_len;

    uint q_dim = num_q_heads * head_dim;
    uint kv_dim = num_kv_heads * head_dim;
    uint qkv_dim = q_dim + 2u * kv_dim;
    device const bfloat* qkv_row = qkv + (ulong)row * (ulong)qkv_dim;

    if (h_all >= num_q_heads + num_kv_heads) {
        uint hkv = h_all - num_q_heads - num_kv_heads;
        if (hkv >= num_kv_heads) return;
        ulong cache_pos = (ulong)(b + batch_slot_offset) * (ulong)kv_cache_stride + (ulong)(pos_offset + t);
        device const bfloat* src = qkv_row + q_dim + kv_dim + hkv * head_dim;
        device bfloat* dst = v_cache + (cache_pos * (ulong)num_kv_heads + (ulong)hkv) * (ulong)head_dim;
        for (uint d = lane; d < head_dim; d += 32u) {
            dst[d] = src[d];
        }
        return;
    }

    bool is_q = (h_all < num_q_heads);
    uint h = is_q ? h_all : (h_all - num_q_heads);
    device const bfloat* src = qkv_row + (is_q ? (h * head_dim) : (q_dim + h * head_dim));
    device const bfloat* norm_w = is_q ? q_norm_w : k_norm_w;
    device bfloat* dst;
    if (is_q) {
        dst = q_out + ((ulong)row * (ulong)num_q_heads + (ulong)h) * (ulong)head_dim;
    } else {
        ulong cache_pos = (ulong)(b + batch_slot_offset) * (ulong)kv_cache_stride + (ulong)(pos_offset + t);
        dst = k_cache + (cache_pos * (ulong)num_kv_heads + (ulong)h) * (ulong)head_dim;
    }

    float sum_sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32u) {
        float v = float(src[d]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    float inv_rms = rsqrt(sum_sq / float(head_dim) + eps);

    uint half_d = head_dim >> 1;
    float pos = float(pos_offset + t);
    for (uint i = lane; i < half_d; i += 32u) {
        float x1 = float(bfloat(float(src[i]) * inv_rms)) * float(norm_w[i]);
        float x2 = float(bfloat(float(src[i + half_d]) * inv_rms)) * float(norm_w[i + half_d]);
        float inv_freq = pow(rope_theta, -float(2u * i) / float(head_dim));
        float angle = pos * inv_freq;
        float c = cos(angle);
        float s = sin(angle);
        dst[i] = bfloat(x1 * c - x2 * s);
        dst[i + half_d] = bfloat(x2 * c + x1 * s);
    }
}

/// 4-warp Split-KV Batched Causal GQA Self-Attention over `[B, kv_cache_stride, H_kv, D]`.
/// Grid: (H_q, B * T_q, 1), Threadgroup: (128, 1, 1).
kernel void decoder_causal_gqa_batched_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& t_q [[buffer(4)]],
    constant uint& pos_offset [[buffer(5)]],
    constant uint& kv_cache_stride [[buffer(6)]],
    constant uint& batch_slot_offset [[buffer(7)]],
    constant uint& num_q_heads [[buffer(8)]],
    constant uint& num_kv_heads [[buffer(9)]],
    constant uint& head_dim [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint hq = tgid.x;
    uint row = tgid.y;
    if (hq >= num_q_heads) return;

    uint b = row / t_q;
    uint tq = row % t_q;
    uint group_size = num_q_heads / num_kv_heads;
    uint hkv = hq / group_size;

    device const bfloat* q_ptr = q + ((ulong)row * (ulong)num_q_heads + (ulong)hq) * (ulong)head_dim;
    device bfloat* o_ptr = out + ((ulong)row * (ulong)num_q_heads + (ulong)hq) * (ulong)head_dim;
    ulong batch_base = (ulong)(b + batch_slot_offset) * (ulong)kv_cache_stride;

    float scale = rsqrt(float(head_dim));
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint kv_len = pos_offset + tq + 1u;

    float m_max = -1e30f;
    float l_sum = 0.0f;

    if (head_dim == 128u) {
        bfloat4 qv = *reinterpret_cast<device const bfloat4*>(q_ptr + lane * 4u);
        float4 qf = float4(qv);
        float4 accf = float4(0.0f);
        for (uint tk = sg; tk < kv_len; tk += 4u) {
            ulong off = ((batch_base + (ulong)tk) * (ulong)num_kv_heads + (ulong)hkv) * 128ul + lane * 4u;
            float4 kf = float4(*reinterpret_cast<device const bfloat4*>(k_cache + off));
            float4 vf = float4(*reinterpret_cast<device const bfloat4*>(v_cache + off));
            float dot_qk = simd_sum(dot(qf, kf)) * scale;
            float m_new = max(m_max, dot_qk);
            float alpha = exp(m_max - m_new);
            float beta = exp(dot_qk - m_new);
            l_sum = fma(l_sum, alpha, beta);
            m_max = m_new;
            accf = fma(accf, alpha, beta * vf);
        }
        acc[0] = accf.x; acc[1] = accf.y; acc[2] = accf.z; acc[3] = accf.w;
    } else {
        uint n_el = (head_dim + 31u) / 32u;
        for (uint j = 0u; j < n_el; ++j) {
            uint d = lane + j * 32u;
            q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
        }
        for (uint tk = sg; tk < kv_len; tk += 4u) {
            ulong base = ((batch_base + (ulong)tk) * (ulong)num_kv_heads + (ulong)hkv) * (ulong)head_dim;
            device const bfloat* k_ptr = k_cache + base;
            device const bfloat* v_ptr = v_cache + base;
            float dot_qk = 0.0f;
            for (uint j = 0u; j < n_el; ++j) {
                uint d = lane + j * 32u;
                if (d < head_dim) dot_qk = fma(q_reg[j], float(k_ptr[d]), dot_qk);
            }
            dot_qk = simd_sum(dot_qk) * scale;
            float m_new = max(m_max, dot_qk);
            float alpha = exp(m_max - m_new);
            float beta = exp(dot_qk - m_new);
            l_sum = fma(l_sum, alpha, beta);
            m_max = m_new;
            for (uint j = 0u; j < n_el; ++j) {
                uint d = lane + j * 32u;
                if (d < head_dim) acc[j] = fma(acc[j], alpha, beta * float(v_ptr[d]));
            }
        }
    }

    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float s_acc[4 * 128];
    if (lane == 0u) {
        s_m[sg] = m_max;
        s_l[sg] = l_sum;
    }
    if (head_dim == 128u) {
        *reinterpret_cast<threadgroup float4*>(s_acc + sg * 128u + lane * 4u) =
            float4(acc[0], acc[1], acc[2], acc[3]);
    } else {
        uint n_el = (head_dim + 31u) / 32u;
        for (uint j = 0u; j < n_el; ++j) {
            uint d = lane + j * 32u;
            if (d < head_dim) s_acc[sg * 128u + d] = acc[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg != 0u) return;
    float gm = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? exp(s_m[0] - gm) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? exp(s_m[1] - gm) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? exp(s_m[2] - gm) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? exp(s_m[3] - gm) : 0.0f;
    float gl = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
    float inv_l = (gl > 1e-20f) ? (1.0f / gl) : 0.0f;

    if (head_dim == 128u) {
        float4 o = w0 * (*reinterpret_cast<threadgroup float4*>(s_acc + 0u * 128u + lane * 4u))
                 + w1 * (*reinterpret_cast<threadgroup float4*>(s_acc + 1u * 128u + lane * 4u))
                 + w2 * (*reinterpret_cast<threadgroup float4*>(s_acc + 2u * 128u + lane * 4u))
                 + w3 * (*reinterpret_cast<threadgroup float4*>(s_acc + 3u * 128u + lane * 4u));
        *reinterpret_cast<device bfloat4*>(o_ptr + lane * 4u) = bfloat4(o * inv_l);
    } else {
        uint n_el = (head_dim + 31u) / 32u;
        for (uint j = 0u; j < n_el; ++j) {
            uint d = lane + j * 32u;
            if (d < head_dim) {
                float o = w0 * s_acc[0u * 128u + d]
                        + w1 * s_acc[1u * 128u + d]
                        + w2 * s_acc[2u * 128u + d]
                        + w3 * s_acc[3u * 128u + d];
                o_ptr[d] = bfloat(o * inv_l);
            }
        }
    }
}

/// Graph-invariant 4-warp Split-KV Batched Causal GQA Self-Attention reading `pos_offset` from
/// device buffer `pos_offset_dev[0]` (zero scalar param updates across decode steps).
kernel void decoder_causal_gqa_batched_devpos_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& t_q [[buffer(4)]],
    device const uint* pos_offset_dev [[buffer(5)]],
    constant uint& kv_cache_stride [[buffer(6)]],
    constant uint& batch_slot_offset [[buffer(7)]],
    constant uint& num_q_heads [[buffer(8)]],
    constant uint& num_kv_heads [[buffer(9)]],
    constant uint& head_dim [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint hq = tgid.x;
    uint row = tgid.y;
    if (hq >= num_q_heads) return;

    uint pos_offset = pos_offset_dev[0];
    uint b = row / t_q;
    uint tq = row % t_q;
    uint group_size = num_q_heads / num_kv_heads;
    uint hkv = hq / group_size;

    device const bfloat* q_ptr = q + ((ulong)row * (ulong)num_q_heads + (ulong)hq) * (ulong)head_dim;
    device bfloat* o_ptr = out + ((ulong)row * (ulong)num_q_heads + (ulong)hq) * (ulong)head_dim;
    ulong batch_base = (ulong)(b + batch_slot_offset) * (ulong)kv_cache_stride;

    float scale = rsqrt(float(head_dim));
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint kv_len = pos_offset + tq + 1u;

    float m_max = -1e30f;
    float l_sum = 0.0f;

    if (head_dim == 128u) {
        bfloat4 qv = *reinterpret_cast<device const bfloat4*>(q_ptr + lane * 4u);
        float4 qf = float4(qv);
        float4 accf = float4(0.0f);
        for (uint tk = sg; tk < kv_len; tk += 4u) {
            ulong off = ((batch_base + (ulong)tk) * (ulong)num_kv_heads + (ulong)hkv) * 128ul + lane * 4u;
            float4 kf = float4(*reinterpret_cast<device const bfloat4*>(k_cache + off));
            float4 vf = float4(*reinterpret_cast<device const bfloat4*>(v_cache + off));
            float dot_qk = simd_sum(dot(qf, kf)) * scale;
            float m_new = max(m_max, dot_qk);
            float alpha = exp(m_max - m_new);
            float beta = exp(dot_qk - m_new);
            l_sum = fma(l_sum, alpha, beta);
            m_max = m_new;
            accf = fma(accf, alpha, beta * vf);
        }
        acc[0] = accf.x; acc[1] = accf.y; acc[2] = accf.z; acc[3] = accf.w;
    } else {
        uint n_el = (head_dim + 31u) / 32u;
        for (uint j = 0u; j < n_el; ++j) {
            uint d = lane + j * 32u;
            q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
        }
        for (uint tk = sg; tk < kv_len; tk += 4u) {
            ulong base = ((batch_base + (ulong)tk) * (ulong)num_kv_heads + (ulong)hkv) * (ulong)head_dim;
            device const bfloat* k_ptr = k_cache + base;
            device const bfloat* v_ptr = v_cache + base;
            float dot_qk = 0.0f;
            for (uint j = 0u; j < n_el; ++j) {
                uint d = lane + j * 32u;
                if (d < head_dim) dot_qk = fma(q_reg[j], float(k_ptr[d]), dot_qk);
            }
            dot_qk = simd_sum(dot_qk) * scale;
            float m_new = max(m_max, dot_qk);
            float alpha = exp(m_max - m_new);
            float beta = exp(dot_qk - m_new);
            l_sum = fma(l_sum, alpha, beta);
            m_max = m_new;
            for (uint j = 0u; j < n_el; ++j) {
                uint d = lane + j * 32u;
                if (d < head_dim) acc[j] = fma(acc[j], alpha, beta * float(v_ptr[d]));
            }
        }
    }

    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float s_acc[4 * 128];
    if (lane == 0u) {
        s_m[sg] = m_max;
        s_l[sg] = l_sum;
    }
    if (head_dim == 128u) {
        *reinterpret_cast<threadgroup float4*>(s_acc + sg * 128u + lane * 4u) =
            float4(acc[0], acc[1], acc[2], acc[3]);
    } else {
        uint n_el = (head_dim + 31u) / 32u;
        for (uint j = 0u; j < n_el; ++j) {
            uint d = lane + j * 32u;
            if (d < head_dim) s_acc[sg * 128u + d] = acc[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg != 0u) return;
    float gm = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? exp(s_m[0] - gm) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? exp(s_m[1] - gm) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? exp(s_m[2] - gm) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? exp(s_m[3] - gm) : 0.0f;
    float gl = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
    float inv_l = (gl > 1e-20f) ? (1.0f / gl) : 0.0f;

    if (head_dim == 128u) {
        float4 o = w0 * (*reinterpret_cast<threadgroup float4*>(s_acc + 0u * 128u + lane * 4u))
                 + w1 * (*reinterpret_cast<threadgroup float4*>(s_acc + 1u * 128u + lane * 4u))
                 + w2 * (*reinterpret_cast<threadgroup float4*>(s_acc + 2u * 128u + lane * 4u))
                 + w3 * (*reinterpret_cast<threadgroup float4*>(s_acc + 3u * 128u + lane * 4u));
        *reinterpret_cast<device bfloat4*>(o_ptr + lane * 4u) = bfloat4(o * inv_l);
    } else {
        uint n_el = (head_dim + 31u) / 32u;
        for (uint j = 0u; j < n_el; ++j) {
            uint d = lane + j * 32u;
            if (d < head_dim) {
                float o = w0 * s_acc[0u * 128u + d]
                        + w1 * s_acc[1u * 128u + d]
                        + w2 * s_acc[2u * 128u + d]
                        + w3 * s_acc[3u * 128u + d];
                o_ptr[d] = bfloat(o * inv_l);
            }
        }
    }
}

/// 4-warp Split-KV Cross-Attention over static Encoder KV cache (works for any t_q = B * T).
/// Grid: (H, t_q, 1), Threadgroup: (128, 1, 1).
kernel void decoder_cross_attn_fast_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_enc [[buffer(1)]],
    device const bfloat* v_enc [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint& t_q [[buffer(4)]],
    constant uint& valid_enc [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint tq = tgid.y;
    if (h >= num_heads || tq >= t_q) return;

    device const bfloat* q_ptr = q + ((ulong)tq * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
    device bfloat* o_ptr = out + ((ulong)tq * (ulong)num_heads + (ulong)h) * (ulong)head_dim;

    float scale = rsqrt(float(head_dim));
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -1e30f;
    float l_sum = 0.0f;

    if (head_dim == 128u) {
        float4 qf = float4(*reinterpret_cast<device const bfloat4*>(q_ptr + lane * 4u));
        float4 accf = float4(0.0f);
        for (uint tk = sg; tk < valid_enc; tk += 4u) {
            ulong off = ((ulong)tk * (ulong)num_heads + (ulong)h) * 128ul + lane * 4u;
            float4 kf = float4(*reinterpret_cast<device const bfloat4*>(k_enc + off));
            float4 vf = float4(*reinterpret_cast<device const bfloat4*>(v_enc + off));
            float dot_qk = simd_sum(dot(qf, kf)) * scale;
            float m_new = max(m_max, dot_qk);
            float alpha = exp(m_max - m_new);
            float beta = exp(dot_qk - m_new);
            l_sum = fma(l_sum, alpha, beta);
            m_max = m_new;
            accf = fma(accf, alpha, beta * vf);
        }
        acc[0] = accf.x; acc[1] = accf.y; acc[2] = accf.z; acc[3] = accf.w;
    } else {
        float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint n_el = (head_dim + 31u) / 32u;
        for (uint j = 0u; j < n_el; ++j) {
            uint d = lane + j * 32u;
            q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
        }
        for (uint tk = sg; tk < valid_enc; tk += 4u) {
            ulong base = ((ulong)tk * (ulong)num_heads + (ulong)h) * (ulong)head_dim;
            device const bfloat* k_ptr = k_enc + base;
            device const bfloat* v_ptr = v_enc + base;
            float dot_qk = 0.0f;
            for (uint j = 0u; j < n_el; ++j) {
                uint d = lane + j * 32u;
                if (d < head_dim) dot_qk = fma(q_reg[j], float(k_ptr[d]), dot_qk);
            }
            dot_qk = simd_sum(dot_qk) * scale;
            float m_new = max(m_max, dot_qk);
            float alpha = exp(m_max - m_new);
            float beta = exp(dot_qk - m_new);
            l_sum = fma(l_sum, alpha, beta);
            m_max = m_new;
            for (uint j = 0u; j < n_el; ++j) {
                uint d = lane + j * 32u;
                if (d < head_dim) acc[j] = fma(acc[j], alpha, beta * float(v_ptr[d]));
            }
        }
    }

    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float s_acc[4 * 128];
    if (lane == 0u) {
        s_m[sg] = m_max;
        s_l[sg] = l_sum;
    }
    if (head_dim == 128u) {
        *reinterpret_cast<threadgroup float4*>(s_acc + sg * 128u + lane * 4u) =
            float4(acc[0], acc[1], acc[2], acc[3]);
    } else {
        uint n_el = (head_dim + 31u) / 32u;
        for (uint j = 0u; j < n_el; ++j) {
            uint d = lane + j * 32u;
            if (d < head_dim) s_acc[sg * 128u + d] = acc[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg != 0u) return;
    float gm = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? exp(s_m[0] - gm) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? exp(s_m[1] - gm) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? exp(s_m[2] - gm) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? exp(s_m[3] - gm) : 0.0f;
    float gl = w0 * s_l[0] + w1 * s_l[1] + w2 * s_l[2] + w3 * s_l[3];
    float inv_l = (gl > 1e-20f) ? (1.0f / gl) : 0.0f;

    if (head_dim == 128u) {
        float4 o = w0 * (*reinterpret_cast<threadgroup float4*>(s_acc + 0u * 128u + lane * 4u))
                 + w1 * (*reinterpret_cast<threadgroup float4*>(s_acc + 1u * 128u + lane * 4u))
                 + w2 * (*reinterpret_cast<threadgroup float4*>(s_acc + 2u * 128u + lane * 4u))
                 + w3 * (*reinterpret_cast<threadgroup float4*>(s_acc + 3u * 128u + lane * 4u));
        *reinterpret_cast<device bfloat4*>(o_ptr + lane * 4u) = bfloat4(o * inv_l);
    } else {
        uint n_el = (head_dim + 31u) / 32u;
        for (uint j = 0u; j < n_el; ++j) {
            uint d = lane + j * 32u;
            if (d < head_dim) {
                float o = w0 * s_acc[0u * 128u + d]
                        + w1 * s_acc[1u * 128u + d]
                        + w2 * s_acc[2u * 128u + d]
                        + w3 * s_acc[3u * 128u + d];
                o_ptr[d] = bfloat(o * inv_l);
            }
        }
    }
}

/// Batched two-pass GPU argmax over `[B, vocab_size]`: Grid (64, B, 1), TG (256, 1, 1).
kernel void argmax_pass1_batched_bf16(
    device const bfloat* logits [[buffer(0)]],
    device float* block_vals [[buffer(1)]],
    device uint* block_idxs [[buffer(2)]],
    constant uint& vocab_size [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size_v [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size_v.x;
    threadgroup float s_val[256];
    threadgroup uint s_idx[256];

    uint b = tgid.y;
    device const bfloat* row = logits + (ulong)b * (ulong)vocab_size;

    uint chunk = (vocab_size + 63u) / 64u;
    uint start = tgid.x * chunk;
    uint end = min(start + chunk, vocab_size);

    float best_v = -1e30f;
    uint best_i = 0u;
    for (uint i = start + tid; i < end; i += tg_size) {
        float v = float(row[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) {
            s_val[tid] = s_val[tid + stride];
            s_idx[tid] = s_idx[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        uint out_slot = b * 64u + tgid.x;
        block_vals[out_slot] = s_val[0];
        block_idxs[out_slot] = s_idx[0];
    }
}

/// Batched argmax pass 2: Grid (1, B, 1), TG (1, 1, 1) -> writes `out_id[0..B]`.
kernel void argmax_pass2_batched(
    device const float* block_vals [[buffer(0)]],
    device const uint* block_idxs [[buffer(1)]],
    device uint* out_id [[buffer(2)]],
    constant uint& num_blocks [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid != 0u) return;
    uint b = tgid.y;
    uint base = b * num_blocks;
    float best_v = -1e30f;
    uint best_i = 0u;
    for (uint i = 0u; i < num_blocks; ++i) {
        if (block_vals[base + i] > best_v) {
            best_v = block_vals[base + i];
            best_i = block_idxs[base + i];
        }
    }
    out_id[b] = best_i;
}

/// Gathers last token of each batch sequence `[B, seq_len, d_dec]` -> `[B, d_dec]` (BF16).
/// Grid: (d_dec, B, 1).
kernel void gather_last_rows_bf16(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint& batch_size [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& d_dim [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint b = gid.y;
    if (d >= d_dim || b >= batch_size) return;
    ulong src_row = (ulong)(b * seq_len + (seq_len - 1u));
    dst[(ulong)b * (ulong)d_dim + (ulong)d] = src[src_row * (ulong)d_dim + (ulong)d];
}
