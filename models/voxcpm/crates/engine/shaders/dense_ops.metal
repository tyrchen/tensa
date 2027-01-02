#include "tensa_bf16_compat.h"

// ============================================================================
// VoxCPM2 Model-Specific BF16, LongRoPE, Batched Bidirectional SDPA, and
// AudioVAE V2 Channel-Last [T, C] FP32 Compute Kernels (Metal 2.4 / 3 / 4).
// Generic BF16/F32 GEMM/GEMV, RMSNorm, SwiGLU, SiLU, Concat, Euler/AddScaled,
// Tanh, Copy, KV-Cache Append, and Causal GQA SDPA live in `tensa-ops`.
// ============================================================================

kernel void fsq_tanh_round_bf16(
    device const bf16_t* x [[buffer(0)]],
    device bf16_t* out [[buffer(1)]],
    constant float& scale [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    // Clamp to [-20, 20] before tanh: tanh(+-20) == +-1.0f in IEEE FP32, avoiding inf/inf = NaN
    // under -ffast-math when |x| > 44.36.
    float v = clamp(bf16_to_f32(x[gid]), -20.0f, 20.0f);
    float h = precise::tanh(v);
    float q = rint(h * scale) / scale;
    out[gid] = f32_to_bf16(q);
}

kernel void masked_blend_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device const float* mask_a [[buffer(2)]],
    device const float* mask_b [[buffer(3)]],
    device bf16_t* dst [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& cols [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= cols || gid.y >= rows) return;
    ulong idx = (ulong)gid.y * (ulong)cols + (ulong)gid.x;
    float va = bf16_to_f32(a[idx]) * mask_a[gid.y];
    float vb = bf16_to_f32(b[idx]) * mask_b[gid.y];
    dst[idx] = f32_to_bf16(va + vb);
}

/// Row-wise mask scale: dst[r, c] = mask[r] * a[r, c].
kernel void mask_rows_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device bf16_t* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= cols || gid.y >= rows) return;
    ulong idx = (ulong)gid.y * (ulong)cols + (ulong)gid.x;
    dst[idx] = f32_to_bf16(bf16_to_f32(a[idx]) * mask[gid.y]);
}

/// Prepends `cls[H]` token to each of `B` sequences of `P` tokens: `[B, P, H] -> [B, P+1, H]`.
kernel void prepend_cls_token_bf16(
    device const bf16_t* cls_tok [[buffer(0)]],
    device const bf16_t* body [[buffer(1)]],
    device bf16_t* dst [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& body_len [[buffer(4)]],
    constant uint& hidden [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint pos = gid.y;
    uint b = gid.z;
    uint out_len = body_len + 1;
    if (h >= hidden || pos >= out_len || b >= batch) return;
    ulong out_idx = ((ulong)b * (ulong)out_len + (ulong)pos) * (ulong)hidden + (ulong)h;
    if (pos == 0) {
        dst[out_idx] = cls_tok[h];
    } else {
        ulong in_idx = ((ulong)b * (ulong)body_len + (ulong)(pos - 1)) * (ulong)hidden + (ulong)h;
        dst[out_idx] = body[in_idx];
    }
}

/// Extracts position `pos_idx` from each batch item: `[B, L, H] -> [B, H]`.
kernel void gather_seq_pos_bf16(
    device const bf16_t* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& hidden [[buffer(4)]],
    constant uint& pos_idx [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint b = gid.y;
    if (h >= hidden || b >= batch) return;
    dst[(ulong)b * (ulong)hidden + (ulong)h] =
        src[((ulong)b * (ulong)seq_len + (ulong)pos_idx) * (ulong)hidden + (ulong)h];
}

/// F32 CFG-Zero* (or standard CFG) + Euler step fused into a single pass per batch item.
/// `pos` and `neg` are `[B, count_per_batch]` in BF16 (directly from DiT out_proj).
/// `x` is `[B, count_per_batch]` in F32, updated in-place: `x -= dt * guided`.
/// Grid: (B, 1, 1), Threadgroup: (256, 1, 1).
kernel void cfm_cfg_euler_step(
    device float* x [[buffer(0)]],
    device const bf16_t* pos [[buffer(1)]],
    device const bf16_t* neg [[buffer(2)]],
    constant uint& count_per_batch [[buffer(3)]],
    constant float& cfg_value [[buffer(4)]],
    constant float& dt [[buffer(5)]],
    constant uint& use_cfg_zero_star [[buffer(6)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float p_dot[8];
    threadgroup float p_sq[8];

    device float* xb = x + (ulong)b * (ulong)count_per_batch;
    device const bf16_t* pb = pos + (ulong)b * (ulong)count_per_batch;
    device const bf16_t* nb = neg + (ulong)b * (ulong)count_per_batch;

    float st_star = 1.0f;
    if (use_cfg_zero_star != 0) {
        float d = 0.0f;
        float sq = 0.0f;
        for (uint i = tid; i < count_per_batch; i += tg_size) {
            float pv = bf16_to_f32(pb[i]);
            float nv = bf16_to_f32(nb[i]);
            d = fma(pv, nv, d);
            sq = fma(nv, nv, sq);
        }
        d = simd_sum(d);
        sq = simd_sum(sq);
        uint sg = tid / 32;
        uint lane = tid % 32;
        if (lane == 0) {
            p_dot[sg] = d;
            p_sq[sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint num_sg = (tg_size + 31) / 32;
        if (tid == 0) {
            float tot_d = 0.0f;
            float tot_sq = 0.0f;
            for (uint s = 0; s < num_sg; ++s) {
                tot_d += p_dot[s];
                tot_sq += p_sq[s];
            }
            p_dot[0] = tot_d / (tot_sq + 1e-8f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        st_star = p_dot[0];
    }

    for (uint i = tid; i < count_per_batch; i += tg_size) {
        float pv = bf16_to_f32(pb[i]);
        float nv = bf16_to_f32(nb[i]) * st_star;
        float guided = fma(cfg_value, pv - nv, nv);
        xb[i] = fma(-dt, guided, xb[i]);
    }
}

/// Assembles `LocDiT V2` input sequence `[B, num_mu + 1 + prefix_len + x_len, H]` in BF16:
/// - For `b == 0` (positive / single branch): `[mu[0..num_mu], t_comb, cond[0..prefix], x[0..x_len]]`
/// - For `b == 1` (CFG negative branch):      `[0..0,          t_comb, cond[0..prefix], x[0..x_len]]`
/// Grid: `(H, total_seq, B)`.
kernel void assemble_dit_tokens_bf16(
    device const bf16_t* mu [[buffer(0)]],
    device const bf16_t* t_comb [[buffer(1)]],
    device const bf16_t* cond_proj [[buffer(2)]],
    device const bf16_t* x_proj [[buffer(3)]],
    device bf16_t* dst [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& num_mu [[buffer(6)]],
    constant uint& prefix_len [[buffer(7)]],
    constant uint& x_len [[buffer(8)]],
    constant uint& hidden [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint pos = gid.y;
    uint b = gid.z;
    uint total = num_mu + 1 + prefix_len + x_len;
    if (h >= hidden || pos >= total || b >= batch) return;

    ulong out_idx = ((ulong)b * (ulong)total + (ulong)pos) * (ulong)hidden + (ulong)h;
    if (pos < num_mu) {
        dst[out_idx] = (b == 0) ? mu[(ulong)pos * (ulong)hidden + (ulong)h] : f32_to_bf16(0.0f);
    } else if (pos == num_mu) {
        dst[out_idx] = t_comb[h];
    } else if (pos < num_mu + 1 + prefix_len) {
        uint p = pos - (num_mu + 1);
        dst[out_idx] = cond_proj[(ulong)p * (ulong)hidden + (ulong)h];
    } else {
        uint p = pos - (num_mu + 1 + prefix_len);
        dst[out_idx] = x_proj[(ulong)p * (ulong)hidden + (ulong)h];
    }
}

/// Slices trailing positions `[start_pos .. start_pos + take_len)` from each batch item of
/// `src[B, seq_len, H]` -> `dst[B, take_len, H]`.
/// Grid: `(H, take_len, B)`.
kernel void slice_seq_tail_bf16(
    device const bf16_t* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& start_pos [[buffer(4)]],
    constant uint& take_len [[buffer(5)]],
    constant uint& hidden [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint p = gid.y;
    uint b = gid.z;
    if (h >= hidden || p >= take_len || b >= batch) return;
    ulong src_idx = ((ulong)b * (ulong)seq_len + (ulong)(start_pos + p)) * (ulong)hidden + (ulong)h;
    ulong dst_idx = ((ulong)b * (ulong)take_len + (ulong)p) * (ulong)hidden + (ulong)h;
    dst[dst_idx] = src[src_idx];
}

// ============================================================================
// LongRoPE, Fused QKV Split+RoPE, and Batched Full Bidirectional SDPA
// ============================================================================

/// Applies precomputed LongRoPE `(cos, sin)` (`[table_len, D]` F32) in-place to
/// `x[B, L, H, D]` in BF16, using the exact `rotate_half` convention.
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

static inline void split_qkv_rope_bf16_core(
    device const bf16_t* qkv,
    device bf16_t* q_out,
    device bf16_t* k_dst,
    device bf16_t* v_dst,
    device const float* cos_table,
    device const float* sin_table,
    uint seq_len,
    uint num_heads,
    uint num_kv_heads,
    uint head_dim,
    uint rope_offset,
    uint kv_pos_offset,
    uint apply_rope,
    uint3 gid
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

/// Fused QKV split + optional LongRoPE + direct write into Q and K/V buffers (or KV cache).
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
    split_qkv_rope_bf16_core(
        qkv, q_out, k_dst, v_dst, cos_table, sin_table, seq_len, num_heads, num_kv_heads,
        head_dim, rope_offset, kv_pos_offset, apply_rope, gid
    );
}

/// Graph-invariant fused QKV split + LongRoPE + KV write reading both `rope_offset` and
/// `kv_pos_offset` from device buffer `pos_dev[0]`.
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
    uint pos_off = pos_dev[0];
    split_qkv_rope_bf16_core(
        qkv, q_out, k_dst, v_dst, cos_table, sin_table, seq_len, num_heads, num_kv_heads,
        head_dim, pos_off, pos_off, apply_rope, gid
    );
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

// ============================================================================
// AudioVAE V2 Native FP32 Compute Kernels (Channel-Last [T, C] layout)
// ============================================================================

/// Pads or concatenates causal left context:
/// - If `has_prev == 0`: zero-pads `left_len` frames on the left of `x[t_in, C]`.
/// - If `has_prev != 0`: concatenates `prev[left_len, C]` + `x[t_in, C]` -> `dst[left_len + t_in, C]`.
kernel void pad_or_concat_left_f32(
    device const float* prev [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& left_len [[buffer(3)]],
    constant uint& t_in [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    constant uint& has_prev [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint total_t = left_len + t_in;
    if (c >= channels || t >= total_t) return;
    ulong dst_idx = (ulong)t * (ulong)channels + (ulong)c;
    if (t < left_len) {
        dst[dst_idx] = (has_prev != 0) ? prev[dst_idx] : 0.0f;
    } else {
        dst[dst_idx] = x[(ulong)(t - left_len) * (ulong)channels + (ulong)c];
    }
}

/// Depthwise 1D convolution (`groups == channels`, `stride == 1`, weight `[C, K, 1]`).
/// Input `x` is already left-padded to length `t_out + (K - 1) * dilation`.
kernel void dw_conv1d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_out [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    constant uint& kernel_size [[buffer(6)]],
    constant uint& dilation [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= channels || t >= t_out) return;

    device const float* w_c = w + (ulong)c * (ulong)kernel_size;
    float acc = (has_bias != 0) ? bias[c] : 0.0f;
    for (uint k = 0; k < kernel_size; ++k) {
        uint ti = t + k * dilation;
        acc = fma(x[(ulong)ti * (ulong)channels + (ulong)c], w_c[k], acc);
    }
    y[(ulong)t * (ulong)channels + (ulong)c] = acc;
}

/// Implicit-GEMM `simdgroup_float8x8` 1D transposed convolution grouped by phase `p = t_raw % stride`.
kernel void conv_transpose1d_tiled_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_in [[buffer(4)]],
    constant uint& t_out_len [[buffer(5)]],
    constant uint& left_skip [[buffer(6)]],
    constant uint& c_in [[buffer(7)]],
    constant uint& c_out [[buffer(8)]],
    constant uint& kernel_size [[buffer(9)]],
    constant uint& stride [[buffer(10)]],
    constant uint& has_bias [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 36;

    uint phase = tgid.z;
    if (phase >= stride) return;
    uint q_min = left_skip / stride;
    uint q_max = (left_skip + t_out_len - 1u) / stride;
    uint num_q = q_max - q_min + 1u;

    uint q0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (q0 >= num_q || col0 >= c_out) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool aligned4 = ((c_in & 3u) == 0u);
    uint tap = 0u;
    for (uint k = phase; k < kernel_size; k += stride, ++tap) {
        for (uint ci0 = 0; ci0 < c_in; ci0 += BK) {
            bool full_k = (ci0 + BK <= c_in);
            for (uint idx = tid * 4u; idx < BM * BK; idx += 128u * 4u) {
                uint r = idx / BK;
                uint c = idx % BK;

                threadgroup float* da = sA + r * BK_PAD + c;
                uint q_val = q_min + q0 + r;
                if (q0 + r < num_q && q_val >= tap && (q_val - tap) < t_in) {
                    uint ti = q_val - tap;
                    device const float* xp = x + (ulong)ti * (ulong)c_in + (ulong)(ci0 + c);
                    if (full_k && aligned4) {
                        *reinterpret_cast<threadgroup float4*>(da) = *reinterpret_cast<device const float4*>(xp);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4; ++i) {
                            uint gk = ci0 + c + i;
                            da[i] = (gk < c_in) ? xp[i] : 0.0f;
                        }
                    }
                } else {
                    *reinterpret_cast<threadgroup float4*>(da) = float4(0.0f);
                }

                uint gc = col0 + r;
                threadgroup float* db = sB + r * BK_PAD + c;
                if (gc < c_out) {
                    device const float* wp = w + ((ulong)gc * (ulong)kernel_size + (ulong)k) * (ulong)c_in + (ulong)(ci0 + c);
                    if (full_k && aligned4) {
                        *reinterpret_cast<threadgroup float4*>(db) = *reinterpret_cast<device const float4*>(wp);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4; ++i) {
                            uint gk = ci0 + c + i;
                            db[i] = (gk < c_in) ? wp[i] : 0.0f;
                        }
                    }
                } else {
                    *reinterpret_cast<threadgroup float4*>(db) = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < BK; kk += 8) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sA + (sg_m * 16 + 0) * BK_PAD + kk, BK_PAD);
                simdgroup_load(a1, sA + (sg_m * 16 + 8) * BK_PAD + kk, BK_PAD);
                simdgroup_load(b0, sB + (sg_n * 16 + 0) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sg_n * 16 + 8) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(acc00, sA + (sg_m * 16 + 0) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc01, sA + (sg_m * 16 + 0) * BN + (sg_n * 16 + 8), BN);
    simdgroup_store(acc10, sA + (sg_m * 16 + 8) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc11, sA + (sg_m * 16 + 8) * BN + (sg_n * 16 + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gc = col0 + c;
        if (q0 + r < num_q && gc < c_out) {
            uint t_raw = (q_min + q0 + r) * stride + phase;
            if (t_raw >= left_skip && t_raw < left_skip + t_out_len) {
                float v = sA[idx];
                if (has_bias != 0) v += bias[gc];
                y[(ulong)(t_raw - left_skip) * (ulong)c_out + (ulong)gc] = v;
            }
        }
    }
}

/// General dense or grouped 1D convolution in MLX channel-last layout.
kernel void conv1d_general_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_out [[buffer(4)]],
    constant uint& c_in [[buffer(5)]],
    constant uint& c_out [[buffer(6)]],
    constant uint& kernel_size [[buffer(7)]],
    constant uint& stride [[buffer(8)]],
    constant uint& dilation [[buffer(9)]],
    constant uint& groups [[buffer(10)]],
    constant uint& has_bias [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint co = tgid.x * 4 + sgitg;
    uint to = tgid.y;
    if (co >= c_out || to >= t_out) return;

    uint c_in_g = c_in / groups;
    uint c_out_g = c_out / groups;
    uint g = co / c_out_g;
    uint ci_base = g * c_in_g;

    device const float* w_co = w + (ulong)co * (ulong)kernel_size * (ulong)c_in_g;
    float acc = 0.0f;

    for (uint k = 0; k < kernel_size; ++k) {
        uint ti = to * stride + k * dilation;
        device const float* x_ti = x + (ulong)ti * (ulong)c_in + (ulong)ci_base;
        device const float* w_k = w_co + (ulong)k * (ulong)c_in_g;
        for (uint ci = lane; ci < c_in_g; ci += 32) {
            acc = fma(x_ti[ci], w_k[ci], acc);
        }
    }

    acc = simd_sum(acc);
    if (lane == 0) {
        if (has_bias != 0) acc += bias[co];
        y[(ulong)to * (ulong)c_out + (ulong)co] = acc;
    }
}

/// 1D transposed convolution matching MLX `conv_transpose1d` with integrated slicing.
kernel void conv_transpose1d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_in [[buffer(4)]],
    constant uint& t_out_len [[buffer(5)]],
    constant uint& left_skip [[buffer(6)]],
    constant uint& c_in [[buffer(7)]],
    constant uint& c_out [[buffer(8)]],
    constant uint& kernel_size [[buffer(9)]],
    constant uint& stride [[buffer(10)]],
    constant uint& has_bias [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint co = tgid.x * 4 + sgitg;
    uint out_idx = tgid.y;
    if (co >= c_out || out_idx >= t_out_len) return;

    uint t_raw = left_skip + out_idx;
    device const float* w_co = w + (ulong)co * (ulong)kernel_size * (ulong)c_in;
    float acc = 0.0f;

    uint k_start = t_raw % stride;
    for (uint k = k_start; k < kernel_size; k += stride) {
        if (t_raw < k) continue;
        uint ti = (t_raw - k) / stride;
        if (ti >= t_in) continue;
        device const float* x_ti = x + (ulong)ti * (ulong)c_in;
        device const float* w_k = w_co + (ulong)k * (ulong)c_in;

        bool vec_aligned = ((c_in & 3u) == 0u) &&
            ((((ulong)x_ti | (ulong)w_k) & 15ul) == 0ul);
        if (vec_aligned) {
            uint c4 = c_in / 4;
            for (uint i = lane; i < c4; i += 32) {
                uint base = i * 4;
                float4 xv = *reinterpret_cast<device const float4*>(x_ti + base);
                float4 wv = *reinterpret_cast<device const float4*>(w_k + base);
                acc += dot(xv, wv);
            }
        } else {
            for (uint i = lane; i < c_in; i += 32) {
                acc = fma(x_ti[i], w_k[i], acc);
            }
        }
    }

    acc = simd_sum(acc);
    if (lane == 0) {
        if (has_bias != 0) acc += bias[co];
        y[(ulong)out_idx * (ulong)c_out + (ulong)co] = acc;
    }
}

/// Periodic Snake1d activation (channel-last [T, C]): `y[t, c] = x[t, c] + inv_alpha[c] * sin(alpha[c] * x[t, c])^2`.
kernel void snake1d_f32(
    device const float* x [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* inv_alpha [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_len [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= channels || t >= t_len) return;
    ulong idx = (ulong)t * (ulong)channels + (ulong)c;
    float v = x[idx];
    float s = precise::sin(alpha[c] * v);
    y[idx] = fma(inv_alpha[c], s * s, v);
}

/// Sample-rate FiLM conditioning (`scale_bias`): `y[t, c] = x[t, c] * scale[sr_idx, c] + bias[sr_idx, c]`.
kernel void sr_cond_scale_bias_f32(
    device const float* x [[buffer(0)]],
    device const float* scale_embed [[buffer(1)]],
    device const float* bias_embed [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_len [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    constant uint& sr_idx [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= channels || t >= t_len) return;
    ulong idx = (ulong)t * (ulong)channels + (ulong)c;
    ulong emb_idx = (ulong)sr_idx * (ulong)channels + (ulong)c;
    y[idx] = fma(x[idx], scale_embed[emb_idx], bias_embed[emb_idx]);
}

/// Sample-rate additive conditioning: `y[t, c] = x[t, c] + cond[sr_idx, c]`.
kernel void sr_cond_add_f32(
    device const float* x [[buffer(0)]],
    device const float* cond_embed [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& t_len [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    constant uint& sr_idx [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= channels || t >= t_len) return;
    ulong idx = (ulong)t * (ulong)channels + (ulong)c;
    y[idx] = x[idx] + cond_embed[(ulong)sr_idx * (ulong)channels + (ulong)c];
}

/// Sample-rate concat conditioning: `y[t, 0..C] = x[t, c]`, `y[t, C..C+D] = cond[sr_idx, d]`.
kernel void sr_cond_concat_f32(
    device const float* x [[buffer(0)]],
    device const float* cond_embed [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& t_len [[buffer(3)]],
    constant uint& c_in [[buffer(4)]],
    constant uint& cond_dim [[buffer(5)]],
    constant uint& sr_idx [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint total = c_in + cond_dim;
    uint c = gid.x;
    uint t = gid.y;
    if (c >= total || t >= t_len) return;
    ulong dst = (ulong)t * (ulong)total + (ulong)c;
    if (c < c_in) {
        y[dst] = x[(ulong)t * (ulong)c_in + (ulong)c];
    } else {
        y[dst] = cond_embed[(ulong)sr_idx * (ulong)cond_dim + (ulong)(c - c_in)];
    }
}

/// NoiseBlock broadcast multiply-add: `dst[t, c] = x[t, c] + noise[t] * h[t, c]`.
kernel void noise_block_f32(
    device const float* x [[buffer(0)]],
    device const float* h [[buffer(1)]],
    device const float* noise [[buffer(2)]],
    device float* dst [[buffer(3)]],
    constant uint& t_len [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= channels || t >= t_len) return;
    ulong idx = (ulong)t * (ulong)channels + (ulong)c;
    dst[idx] = fma(noise[t], h[idx], x[idx]);
}
