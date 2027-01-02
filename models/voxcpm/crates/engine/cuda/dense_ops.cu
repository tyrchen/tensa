#include "common.cuh"

// ============================================================================
// VoxCPM2 Model-Specific BF16, LongRoPE, Batched Bidirectional SDPA, and
// AudioVAE V2 Channel-Last [T, C] FP32 CUDA Compute Kernels.
// Generic BF16/F32 GEMM/GEMV, RMSNorm, SwiGLU, SiLU, Concat, Euler/AddScaled,
// Tanh, Copy, KV-Cache Append, and Causal GQA SDPA live in `tensa-ops`.
// ============================================================================

TENSA_KERNEL fsq_tanh_round_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* out,
    float scale,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    // Clamp to [-20, 20] before tanh: tanh(+-20) == +-1.0f in IEEE FP32, avoiding inf/inf = NaN.
    const float v = fminf(fmaxf(bf16_to_f32(x[gid]), -20.0f), 20.0f);
    const float h = tanhf(v);
    const float q = rintf(h * scale) / scale;
    out[gid] = f32_to_bf16(q);
}

TENSA_KERNEL masked_blend_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    const float* mask_a,
    const float* mask_b,
    bf16_t* dst,
    uint rows,
    uint cols
) {
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= cols || gid.y >= rows) return;
    const ulong idx = static_cast<ulong>(gid.y) * static_cast<ulong>(cols) + static_cast<ulong>(gid.x);
    const float va = bf16_to_f32(a[idx]) * mask_a[gid.y];
    const float vb = bf16_to_f32(b[idx]) * mask_b[gid.y];
    dst[idx] = f32_to_bf16(va + vb);
}

/// Row-wise mask scale: dst[r, c] = mask[r] * a[r, c].
TENSA_KERNEL mask_rows_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const float* mask,
    bf16_t* dst,
    uint rows,
    uint cols
) {
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= cols || gid.y >= rows) return;
    const ulong idx = static_cast<ulong>(gid.y) * static_cast<ulong>(cols) + static_cast<ulong>(gid.x);
    dst[idx] = f32_to_bf16(bf16_to_f32(a[idx]) * mask[gid.y]);
}

/// Prepends `cls[H]` token to each of `B` sequences of `P` tokens: `[B, P, H] -> [B, P+1, H]`.
TENSA_KERNEL prepend_cls_token_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* cls_tok,
    const bf16_t* body,
    bf16_t* dst,
    uint batch,
    uint body_len,
    uint hidden
) {
    const uint3 gid = thread_position_in_grid();
    const uint h = gid.x;
    const uint pos = gid.y;
    const uint b = gid.z;
    const uint out_len = body_len + 1u;
    if (h >= hidden || pos >= out_len || b >= batch) return;
    const ulong out_idx = (static_cast<ulong>(b) * static_cast<ulong>(out_len) + static_cast<ulong>(pos)) * static_cast<ulong>(hidden) + static_cast<ulong>(h);
    if (pos == 0u) {
        dst[out_idx] = cls_tok[h];
    } else {
        const ulong in_idx = (static_cast<ulong>(b) * static_cast<ulong>(body_len) + static_cast<ulong>(pos - 1u)) * static_cast<ulong>(hidden) + static_cast<ulong>(h);
        dst[out_idx] = body[in_idx];
    }
}

/// Extracts position `pos_idx` from each batch item: `[B, L, H] -> [B, H]`.
TENSA_KERNEL gather_seq_pos_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* dst,
    uint batch,
    uint seq_len,
    uint hidden,
    uint pos_idx
) {
    const uint3 gid = thread_position_in_grid();
    const uint h = gid.x;
    const uint b = gid.y;
    if (h >= hidden || b >= batch) return;
    dst[static_cast<ulong>(b) * static_cast<ulong>(hidden) + static_cast<ulong>(h)] =
        src[(static_cast<ulong>(b) * static_cast<ulong>(seq_len) + static_cast<ulong>(pos_idx)) * static_cast<ulong>(hidden) + static_cast<ulong>(h)];
}

/// F32 CFG-Zero* (or standard CFG) + Euler step fused into a single pass per batch item.
TENSA_KERNEL cfm_cfg_euler_step(
    TENSA_GRID_PARAM,
    float* x,
    const bf16_t* pos,
    const bf16_t* neg,
    uint count_per_batch,
    float cfg_value,
    float dt,
    uint use_cfg_zero_star
) {
    const uint b = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = threads_per_threadgroup().x;

    __shared__ float p_dot[8];
    __shared__ float p_sq[8];

    float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(count_per_batch);
    const bf16_t* pb = pos + static_cast<ulong>(b) * static_cast<ulong>(count_per_batch);
    const bf16_t* nb = neg + static_cast<ulong>(b) * static_cast<ulong>(count_per_batch);

    float st_star = 1.0f;
    if (use_cfg_zero_star != 0u) {
        float d = 0.0f;
        float sq = 0.0f;
        for (uint i = tid; i < count_per_batch; i += tg_size) {
            const float pv = bf16_to_f32(pb[i]);
            const float nv = bf16_to_f32(nb[i]);
            d = fmaf(pv, nv, d);
            sq = fmaf(nv, nv, sq);
        }
        d = simd_sum(d);
        sq = simd_sum(sq);
        const uint sg = simdgroup_index_in_threadgroup();
        const uint lane = thread_index_in_simdgroup();
        if (lane == 0u) {
            p_dot[sg] = d;
            p_sq[sg] = sq;
        }
        __syncthreads();
        const uint num_sg = simdgroups_per_threadgroup();
        if (tid == 0u) {
            float tot_d = 0.0f;
            float tot_sq = 0.0f;
            for (uint s = 0; s < num_sg; ++s) {
                tot_d += p_dot[s];
                tot_sq += p_sq[s];
            }
            p_dot[0] = tot_d / (tot_sq + 1e-8f);
        }
        __syncthreads();
        st_star = p_dot[0];
    }

    for (uint i = tid; i < count_per_batch; i += tg_size) {
        const float pv = bf16_to_f32(pb[i]);
        const float nv = bf16_to_f32(nb[i]) * st_star;
        const float guided = fmaf(cfg_value, pv - nv, nv);
        xb[i] = fmaf(-dt, guided, xb[i]);
    }
}

/// Assembles `LocDiT V2` input sequence `[B, num_mu + 1 + prefix_len + x_len, H]` in BF16.
TENSA_KERNEL assemble_dit_tokens_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* mu,
    const bf16_t* t_comb,
    const bf16_t* cond_proj,
    const bf16_t* x_proj,
    bf16_t* dst,
    uint batch,
    uint num_mu,
    uint prefix_len,
    uint x_len,
    uint hidden
) {
    const uint3 gid = thread_position_in_grid();
    const uint h = gid.x;
    const uint pos = gid.y;
    const uint b = gid.z;
    const uint total = num_mu + 1u + prefix_len + x_len;
    if (h >= hidden || pos >= total || b >= batch) return;

    const ulong out_idx = (static_cast<ulong>(b) * static_cast<ulong>(total) + static_cast<ulong>(pos)) * static_cast<ulong>(hidden) + static_cast<ulong>(h);
    if (pos < num_mu) {
        dst[out_idx] = (b == 0u) ? mu[static_cast<ulong>(pos) * static_cast<ulong>(hidden) + static_cast<ulong>(h)] : f32_to_bf16(0.0f);
    } else if (pos == num_mu) {
        dst[out_idx] = t_comb[h];
    } else if (pos < num_mu + 1u + prefix_len) {
        const uint p = pos - (num_mu + 1u);
        dst[out_idx] = cond_proj[static_cast<ulong>(p) * static_cast<ulong>(hidden) + static_cast<ulong>(h)];
    } else {
        const uint p = pos - (num_mu + 1u + prefix_len);
        dst[out_idx] = x_proj[static_cast<ulong>(p) * static_cast<ulong>(hidden) + static_cast<ulong>(h)];
    }
}

/// Slices trailing positions `[start_pos .. start_pos + take_len)` from each batch item.
TENSA_KERNEL slice_seq_tail_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* dst,
    uint batch,
    uint seq_len,
    uint start_pos,
    uint take_len,
    uint hidden
) {
    const uint3 gid = thread_position_in_grid();
    const uint h = gid.x;
    const uint p = gid.y;
    const uint b = gid.z;
    if (h >= hidden || p >= take_len || b >= batch) return;
    const ulong src_idx = (static_cast<ulong>(b) * static_cast<ulong>(seq_len) + static_cast<ulong>(start_pos + p)) * static_cast<ulong>(hidden) + static_cast<ulong>(h);
    const ulong dst_idx = (static_cast<ulong>(b) * static_cast<ulong>(take_len) + static_cast<ulong>(p)) * static_cast<ulong>(hidden) + static_cast<ulong>(h);
    dst[dst_idx] = src[src_idx];
}

// ============================================================================
// LongRoPE, Fused QKV Split+RoPE, and Batched Full Bidirectional SDPA
// ============================================================================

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

static __device__ __forceinline__ void split_qkv_rope_bf16_core(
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
    uint apply_rope,
    uint3 gid,
    uint grid_z
) {
    const uint half_d = head_dim >> 1;
    const uint total_heads = num_heads + 2u * num_kv_heads;
    const uint d = gid.x;
    const uint h = gid.y;
    const uint bl = gid.z;
    if (d >= half_d || h >= total_heads || bl >= grid_z) return;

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
    split_qkv_rope_bf16_core(
        qkv, q_out, k_dst, v_dst, cos_table, sin_table, seq_len, num_heads, num_kv_heads,
        head_dim, rope_offset, kv_pos_offset, apply_rope,
        thread_position_in_grid(), threads_per_grid().z
    );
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
    const uint pos_off = pos_dev[0];
    split_qkv_rope_bf16_core(
        qkv, q_out, k_dst, v_dst, cos_table, sin_table, seq_len, num_heads, num_kv_heads,
        head_dim, pos_off, pos_off, apply_rope,
        thread_position_in_grid(), threads_per_grid().z
    );
}

/// Non-causal bidirectional GQA/MHA Scaled Dot-Product Attention for batched `[B, L, H, D]`.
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

// ============================================================================
// AudioVAE V2 Native FP32 CUDA Compute Kernels (Channel-Last [T, C] layout)
// ============================================================================

TENSA_KERNEL pad_or_concat_left_f32(
    TENSA_GRID_PARAM,
    const float* prev,
    const float* x,
    float* dst,
    uint left_len,
    uint t_in,
    uint channels,
    uint has_prev
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    const uint total_t = left_len + t_in;
    if (c >= channels || t >= total_t) return;
    const ulong dst_idx = static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    if (t < left_len) {
        dst[dst_idx] = (has_prev != 0u) ? prev[dst_idx] : 0.0f;
    } else {
        dst[dst_idx] = x[static_cast<ulong>(t - left_len) * static_cast<ulong>(channels) + static_cast<ulong>(c)];
    }
}

TENSA_KERNEL dw_conv1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint t_out,
    uint channels,
    uint kernel_size,
    uint dilation,
    uint has_bias
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= channels || t >= t_out) return;

    const float* w_c = w + static_cast<ulong>(c) * static_cast<ulong>(kernel_size);
    float acc = (has_bias != 0u) ? bias[c] : 0.0f;
    for (uint k = 0; k < kernel_size; ++k) {
        const uint ti = t + k * dilation;
        acc = fmaf(x[static_cast<ulong>(ti) * static_cast<ulong>(channels) + static_cast<ulong>(c)], w_c[k], acc);
    }
    y[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)] = acc;
}

TENSA_KERNEL conv1d_general_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint t_out,
    uint c_in,
    uint c_out,
    uint kernel_size,
    uint stride,
    uint dilation,
    uint groups,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint co = tgid.x * 4u + sgitg;
    const uint to = tgid.y;
    if (co >= c_out || to >= t_out) return;

    const uint c_in_g = c_in / groups;
    const uint c_out_g = c_out / groups;
    const uint g = co / c_out_g;
    const uint ci_base = g * c_in_g;

    const float* w_co = w + static_cast<ulong>(co) * static_cast<ulong>(kernel_size) * static_cast<ulong>(c_in_g);
    float acc = 0.0f;

    for (uint k = 0; k < kernel_size; ++k) {
        const uint ti = to * stride + k * dilation;
        const float* x_ti = x + static_cast<ulong>(ti) * static_cast<ulong>(c_in) + static_cast<ulong>(ci_base);
        const float* w_k = w_co + static_cast<ulong>(k) * static_cast<ulong>(c_in_g);
        for (uint ci = lane; ci < c_in_g; ci += 32u) {
            acc = fmaf(__ldg(x_ti + ci), __ldg(w_k + ci), acc);
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += bias[co];
        y[static_cast<ulong>(to) * static_cast<ulong>(c_out) + static_cast<ulong>(co)] = acc;
    }
}

TENSA_KERNEL conv_transpose1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint t_in,
    uint t_out_len,
    uint left_skip,
    uint c_in,
    uint c_out,
    uint kernel_size,
    uint stride,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint co = tgid.x * 4u + sgitg;
    const uint out_idx = tgid.y;
    if (co >= c_out || out_idx >= t_out_len) return;

    const uint t_raw = left_skip + out_idx;
    const float* w_co = w + static_cast<ulong>(co) * static_cast<ulong>(kernel_size) * static_cast<ulong>(c_in);
    float acc = 0.0f;

    const uint k_start = t_raw % stride;
    for (uint k = k_start; k < kernel_size; k += stride) {
        if (t_raw < k) continue;
        const uint ti = (t_raw - k) / stride;
        if (ti >= t_in) continue;
        const float* x_ti = x + static_cast<ulong>(ti) * static_cast<ulong>(c_in);
        const float* w_k = w_co + static_cast<ulong>(k) * static_cast<ulong>(c_in);

        const bool vec_aligned = ((c_in & 3u) == 0u)
            && ((reinterpret_cast<size_t>(x_ti) & 15u) == 0u)
            && ((reinterpret_cast<size_t>(w_k) & 15u) == 0u);
        if (vec_aligned) {
            const uint c4 = c_in >> 2;
            const float4* xv4 = reinterpret_cast<const float4*>(x_ti);
            const float4* wv4 = reinterpret_cast<const float4*>(w_k);
            for (uint i = lane; i < c4; i += 32u) {
                acc += tensa_dot4(__ldg(xv4 + i), __ldg(wv4 + i));
            }
        } else {
            for (uint i = lane; i < c_in; i += 32u) {
                acc = fmaf(__ldg(x_ti + i), __ldg(w_k + i), acc);
            }
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += bias[co];
        y[static_cast<ulong>(out_idx) * static_cast<ulong>(c_out) + static_cast<ulong>(co)] = acc;
    }
}

TENSA_KERNEL snake1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* alpha,
    const float* inv_alpha,
    float* y,
    uint t_len,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= channels || t >= t_len) return;
    const ulong idx = static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    const float v = x[idx];
    const float s = sinf(alpha[c] * v);
    y[idx] = fmaf(inv_alpha[c], s * s, v);
}

TENSA_KERNEL sr_cond_scale_bias_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* scale_embed,
    const float* bias_embed,
    float* y,
    uint t_len,
    uint channels,
    uint sr_idx
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= channels || t >= t_len) return;
    const ulong idx = static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    const ulong emb_idx = static_cast<ulong>(sr_idx) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    y[idx] = fmaf(x[idx], scale_embed[emb_idx], bias_embed[emb_idx]);
}

TENSA_KERNEL sr_cond_add_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* cond_embed,
    float* y,
    uint t_len,
    uint channels,
    uint sr_idx
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= channels || t >= t_len) return;
    const ulong idx = static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    y[idx] = x[idx] + cond_embed[static_cast<ulong>(sr_idx) * static_cast<ulong>(channels) + static_cast<ulong>(c)];
}

TENSA_KERNEL sr_cond_concat_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* cond_embed,
    float* y,
    uint t_len,
    uint c_in,
    uint cond_dim,
    uint sr_idx
) {
    const uint3 gid = thread_position_in_grid();
    const uint total = c_in + cond_dim;
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= total || t >= t_len) return;
    const ulong dst = static_cast<ulong>(t) * static_cast<ulong>(total) + static_cast<ulong>(c);
    if (c < c_in) {
        y[dst] = x[static_cast<ulong>(t) * static_cast<ulong>(c_in) + static_cast<ulong>(c)];
    } else {
        y[dst] = cond_embed[static_cast<ulong>(sr_idx) * static_cast<ulong>(cond_dim) + static_cast<ulong>(c - c_in)];
    }
}

TENSA_KERNEL noise_block_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* h,
    const float* noise,
    float* dst,
    uint t_len,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= channels || t >= t_len) return;
    const ulong idx = static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    dst[idx] = fmaf(noise[t], h[idx], x[idx]);
}
