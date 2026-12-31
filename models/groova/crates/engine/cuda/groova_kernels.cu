// GroovaMusic extreme-performance NVIDIA CUDA SM75-SM90+ compute kernels
// (`clade:RFC-174`, `clade:DES-597`).
//
// Prepended with `tensa_ops::TENSA_CUDA_PRELUDE` (`common.cuh`) by `CudaSourceBundle`:
// - Every kernel begins with `TENSA_GRID_PARAM` matching `tensa-cuda::CommandBatch`.
// - Every grid/block coordinate goes through `thread_position_in_grid()` /
//   `threadgroup_position_in_grid()` so `tensa-cuda` grid splitting (`tensa_block_offset`) is
//   exact even for 48 kHz BigVGAN tensors exceeding 65,535 blocks.
// - 1:1 parameter-symmetric with `shaders/groova_kernels.metal` for automatic `tensa-cuda`
//   `GraphCache` single-`cuGraphLaunch` capture across CFM ODE steps + LM step.

TENSA_KERNEL groova_split_qkv_rope_kv_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ qkv,
    bf16_t* __restrict__ q_out,
    bf16_t* __restrict__ k_dst,
    bf16_t* __restrict__ v_dst,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const uint* __restrict__ dev_pos,
    uint seq_len,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    uint host_pos,
    uint use_dev_pos,
    uint apply_rope,
    uint kv_write_at_pos,
    uint batch_size
) {
    const uint gid = thread_position_in_grid().x;
    const uint half_d = head_dim >> 1;
    const uint total_heads = num_q_heads + num_kv_heads;
    const uint total_work = batch_size * seq_len * total_heads * half_d;
    if (gid >= total_work) return;

    const uint d = gid % half_d;
    const uint tmp = gid / half_d;
    const uint h_idx = tmp % total_heads;
    const uint row = tmp / total_heads;
    const uint b = row / seq_len;
    const uint s = row % seq_len;

    const uint q_dim = num_q_heads * head_dim;
    const uint kv_dim = num_kv_heads * head_dim;
    const uint qkv_stride = q_dim + 2u * kv_dim;
    const bf16_t* row_ptr = qkv + static_cast<ulong>(row) * qkv_stride;

    const uint base_pos = (use_dev_pos != 0u) ? dev_pos[0] : host_pos;
    const uint pos = base_pos + s;

    float c0 = 1.0f;
    float s0 = 0.0f;
    if (apply_rope != 0u) {
        const ulong r_off = static_cast<ulong>(pos) * half_d + d;
        c0 = cos_tbl[r_off];
        s0 = sin_tbl[r_off];
    }

    if (h_idx < num_q_heads) {
        const bf16_t* src = row_ptr + static_cast<ulong>(h_idx) * head_dim;
        const float x0 = bf16_to_f32(src[d]);
        const float x1 = bf16_to_f32(src[d + half_d]);
        const float y0 = (apply_rope != 0u) ? (x0 * c0 - x1 * s0) : x0;
        const float y1 = (apply_rope != 0u) ? (x1 * c0 + x0 * s0) : x1;
        bf16_t* dst = q_out + (static_cast<ulong>(row) * num_q_heads + h_idx) * head_dim;
        dst[d] = f32_to_bf16(y0);
        dst[d + half_d] = f32_to_bf16(y1);
    } else {
        const uint hk = h_idx - num_q_heads;
        const bf16_t* src_k = row_ptr + q_dim + static_cast<ulong>(hk) * head_dim;
        const bf16_t* src_v = row_ptr + q_dim + kv_dim + static_cast<ulong>(hk) * head_dim;
        const float k0 = bf16_to_f32(src_k[d]);
        const float k1 = bf16_to_f32(src_k[d + half_d]);
        const float rk0 = (apply_rope != 0u) ? (k0 * c0 - k1 * s0) : k0;
        const float rk1 = (apply_rope != 0u) ? (k1 * c0 + k0 * s0) : k1;

        const ulong dst_row = (kv_write_at_pos != 0u)
            ? static_cast<ulong>(pos)
            : static_cast<ulong>(b * seq_len + s);
        const ulong dst_off = (dst_row * num_kv_heads + hk) * head_dim;
        k_dst[dst_off + d] = f32_to_bf16(rk0);
        k_dst[dst_off + d + half_d] = f32_to_bf16(rk1);
        v_dst[dst_off + d] = src_v[d];
        v_dst[dst_off + d + half_d] = src_v[d + half_d];
    }
}

TENSA_KERNEL groova_sdpa_causal_gqa_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k_cache,
    const bf16_t* __restrict__ v_cache,
    bf16_t* __restrict__ out,
    const uint* __restrict__ dev_pos,
    uint q_len,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    uint host_pos,
    uint use_dev_pos,
    float scale
) {
    const uint3 blk = threadgroup_position_in_grid();
    const uint hq = blk.x;
    const uint qi = blk.y;
    if (hq >= num_q_heads || qi >= q_len) return;

    const uint warp = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint base_pos = (use_dev_pos != 0u) ? dev_pos[0] : host_pos;
    const uint kv_len = base_pos + qi + 1u;
    const uint hkv = hq / (num_q_heads / num_kv_heads);

    const bf16_t* q_row = q + (static_cast<ulong>(qi) * num_q_heads + hq) * head_dim;
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint d_iters = (head_dim + 31u) / 32u;
    for (uint i = 0u; i < d_iters; ++i) {
        const uint d = lane + i * 32u;
        if (d < head_dim) q_reg[i] = bf16_to_f32(q_row[d]) * scale;
    }

    float m_local = -INFINITY;
    float l_local = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint ki = warp; ki < kv_len; ki += 4u) {
        const ulong kv_off = (static_cast<ulong>(ki) * num_kv_heads + hkv) * head_dim;
        const bf16_t* k_row = k_cache + kv_off;
        const bf16_t* v_row = v_cache + kv_off;

        float dot_val = 0.0f;
        for (uint i = 0u; i < d_iters; ++i) {
            const uint d = lane + i * 32u;
            if (d < head_dim) dot_val = fmaf(q_reg[i], bf16_to_f32(k_row[d]), dot_val);
        }
        const float score = simd_sum(dot_val);
        const float m_new = fmaxf(m_local, score);
        const float alpha = (l_local == 0.0f) ? 0.0f : expf(m_local - m_new);
        const float p = expf(score - m_new);
        l_local = l_local * alpha + p;
        for (uint i = 0u; i < d_iters; ++i) {
            const uint d = lane + i * 32u;
            const float vv = (d < head_dim) ? bf16_to_f32(v_row[d]) : 0.0f;
            acc[i] = fmaf(acc[i], alpha, p * vv);
        }
        m_local = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0u) {
        s_m[warp] = m_local;
        s_l[warp] = l_local;
    }
    for (uint i = 0u; i < d_iters; ++i) {
        const uint d = lane + i * 32u;
        if (d < head_dim) s_o[warp][d] = acc[i];
    }
    __syncthreads();

    if (warp == 0u) {
        const float m_g = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float l_g = 0.0f;
        float w_sg[4];
        for (uint g = 0u; g < 4u; ++g) {
            w_sg[g] = (s_l[g] > 0.0f) ? expf(s_m[g] - m_g) : 0.0f;
            l_g += s_l[g] * w_sg[g];
        }
        const float inv_l = (l_g > 0.0f) ? (1.0f / l_g) : 0.0f;
        bf16_t* o_row = out + (static_cast<ulong>(qi) * num_q_heads + hq) * head_dim;
        for (uint i = 0u; i < d_iters; ++i) {
            const uint d = lane + i * 32u;
            if (d < head_dim) {
                const float sum_o = s_o[0][d] * w_sg[0] + s_o[1][d] * w_sg[1]
                                  + s_o[2][d] * w_sg[2] + s_o[3][d] * w_sg[3];
                o_row[d] = f32_to_bf16(sum_o * inv_l);
            }
        }
    }
}

TENSA_KERNEL groova_dit_sdpa_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    uint batch_size,
    uint seq_len,
    uint num_heads,
    uint head_dim,
    uint cond_free,
    uint cond_start,
    uint cond_end,
    float scale
) {
    const uint3 blk = threadgroup_position_in_grid();
    const uint h = blk.x;
    const uint qi = blk.y;
    const uint b = blk.z;
    const uint lane = threadIdx.x;
    if (h >= num_heads || qi >= seq_len || b >= batch_size) return;

    const ulong base_b = static_cast<ulong>(b) * seq_len * num_heads * head_dim;
    const ulong q_off = base_b + (static_cast<ulong>(qi) * num_heads + h) * head_dim;
    const bf16_t* q_row = q + q_off;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint d_iters = (head_dim + 31u) / 32u;
    for (uint i = 0u; i < d_iters; ++i) {
        const uint d = lane + i * 32u;
        if (d < head_dim) q_reg[i] = bf16_to_f32(q_row[d]) * scale;
    }

    const bool q_is_non_hist = (cond_free != 0u) && (qi < cond_start || qi >= cond_end);
    float m_val = -INFINITY;
    float l_val = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint ki = 0u; ki < seq_len; ++ki) {
        if (q_is_non_hist && ki >= cond_start && ki < cond_end) continue;
        const ulong kv_off = base_b + (static_cast<ulong>(ki) * num_heads + h) * head_dim;
        const bf16_t* k_row = k + kv_off;
        const bf16_t* v_row = v + kv_off;

        float dot_val = 0.0f;
        for (uint i = 0u; i < d_iters; ++i) {
            const uint d = lane + i * 32u;
            if (d < head_dim) dot_val = fmaf(q_reg[i], bf16_to_f32(k_row[d]), dot_val);
        }
        const float score = simd_sum(dot_val);
        const float m_new = fmaxf(m_val, score);
        const float alpha = (l_val == 0.0f) ? 0.0f : expf(m_val - m_new);
        const float p = expf(score - m_new);
        l_val = l_val * alpha + p;
        for (uint i = 0u; i < d_iters; ++i) {
            const uint d = lane + i * 32u;
            const float vv = (d < head_dim) ? bf16_to_f32(v_row[d]) : 0.0f;
            acc[i] = fmaf(acc[i], alpha, p * vv);
        }
        m_val = m_new;
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    bf16_t* o_row = out + q_off;
    for (uint i = 0u; i < d_iters; ++i) {
        const uint d = lane + i * 32u;
        if (d < head_dim) o_row[d] = f32_to_bf16(acc[i] * inv_l);
    }
}

TENSA_KERNEL groova_fused_rope_dit_sdpa_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ qkv,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    bf16_t* __restrict__ out,
    uint batch_size,
    uint seq_len,
    uint num_heads,
    uint head_dim,
    uint cond_free,
    uint cond_start,
    uint cond_end,
    float scale
) {
    const uint3 blk = threadgroup_position_in_grid();
    const uint h = blk.x;
    const uint b = blk.y;
    const uint warp = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    if (h >= num_heads || b >= batch_size || seq_len > 32u || head_dim > 128u) return;

    const uint half_d = head_dim >> 1;
    const uint qkv_stride = 3u * num_heads * head_dim;
    const ulong base_qkv_b = static_cast<ulong>(b) * seq_len * qkv_stride;
    const ulong k_head_off = static_cast<ulong>(num_heads + h) * head_dim;
    const ulong v_head_off = static_cast<ulong>(2u * num_heads + h) * head_dim;
    const ulong q_head_off = static_cast<ulong>(h) * head_dim;

    __shared__ bf16_t sK[32 * 128];
    __shared__ bf16_t sV[32 * 128];

    for (uint ki = warp; ki < seq_len; ki += 4u) {
        const bf16_t* row_ptr = qkv + base_qkv_b + static_cast<ulong>(ki) * qkv_stride;
        const bf16_t* src_k = row_ptr + k_head_off;
        const bf16_t* src_v = row_ptr + v_head_off;
        const ulong r_base = static_cast<ulong>(ki) * half_d;
        const uint s_base = ki * head_dim;
        for (uint d = lane; d < half_d; d += 32u) {
            const float c0 = cos_tbl[r_base + d];
            const float s0 = sin_tbl[r_base + d];
            const float k0 = bf16_to_f32(src_k[d]);
            const float k1 = bf16_to_f32(src_k[d + half_d]);
            sK[s_base + d] = f32_to_bf16(k0 * c0 - k1 * s0);
            sK[s_base + d + half_d] = f32_to_bf16(k1 * c0 + k0 * s0);
            sV[s_base + d] = src_v[d];
            sV[s_base + d + half_d] = src_v[d + half_d];
        }
    }
    __syncthreads();

    const uint d_iters = (head_dim + 31u) / 32u;
    const ulong base_out_b = static_cast<ulong>(b) * seq_len * num_heads * head_dim;

    for (uint qi = warp; qi < seq_len; qi += 4u) {
        const bf16_t* src_q = qkv + base_qkv_b + static_cast<ulong>(qi) * qkv_stride + q_head_off;
        const ulong r_base = static_cast<ulong>(qi) * half_d;
        float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint i = 0u; i < d_iters; ++i) {
            const uint d = lane + i * 32u;
            if (d < half_d) {
                const float x0 = bf16_to_f32(src_q[d]);
                const float x1 = bf16_to_f32(src_q[d + half_d]);
                const float c0 = cos_tbl[r_base + d];
                const float s0 = sin_tbl[r_base + d];
                q_reg[i] = (x0 * c0 - x1 * s0) * scale;
            } else if (d < head_dim) {
                const uint d0 = d - half_d;
                const float x0 = bf16_to_f32(src_q[d0]);
                const float x1 = bf16_to_f32(src_q[d]);
                const float c0 = cos_tbl[r_base + d0];
                const float s0 = sin_tbl[r_base + d0];
                q_reg[i] = (x1 * c0 + x0 * s0) * scale;
            }
        }

        const bool q_is_non_hist = (cond_free != 0u) && (qi < cond_start || qi >= cond_end);
        float m_val = -INFINITY;
        float l_val = 0.0f;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint ki = 0u; ki < seq_len; ++ki) {
            if (q_is_non_hist && ki >= cond_start && ki < cond_end) continue;
            const uint s_base = ki * head_dim;
            float dot_val = 0.0f;
            for (uint i = 0u; i < d_iters; ++i) {
                const uint d = lane + i * 32u;
                if (d < head_dim) dot_val = fmaf(q_reg[i], bf16_to_f32(sK[s_base + d]), dot_val);
            }
            const float score = simd_sum(dot_val);
            const float m_new = fmaxf(m_val, score);
            const float alpha = (l_val == 0.0f) ? 0.0f : expf(m_val - m_new);
            const float p = expf(score - m_new);
            l_val = l_val * alpha + p;
            for (uint i = 0u; i < d_iters; ++i) {
                const uint d = lane + i * 32u;
                const float vv = (d < head_dim) ? bf16_to_f32(sV[s_base + d]) : 0.0f;
                acc[i] = fmaf(acc[i], alpha, p * vv);
            }
            m_val = m_new;
        }

        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        bf16_t* o_row =
            out + base_out_b + (static_cast<ulong>(qi) * num_heads + h) * head_dim;
        for (uint i = 0u; i < d_iters; ++i) {
            const uint d = lane + i * 32u;
            if (d < head_dim) o_row[d] = f32_to_bf16(acc[i] * inv_l);
        }
    }
}

TENSA_KERNEL groova_history_noise_bf16(
    TENSA_GRID_PARAM,
    const float* __restrict__ cond_f32,
    const float* __restrict__ noise_f32,
    const uchar* __restrict__ cond_mask,
    const float* __restrict__ mean_f32,
    const float* __restrict__ std_f32,
    bf16_t* __restrict__ out_bf16,
    uint cond_len,
    uint feat_dim,
    float t_val,
    float amax,
    uint enabled
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= cond_len * feat_dim) return;
    const uint frame = gid / feat_dim;
    const uint ch = gid % feat_dim;
    const float c = cond_f32[gid];
    if (enabled == 0u) {
        out_bf16[gid] = f32_to_bf16(c);
        return;
    }
    if (cond_mask[frame] == 0u) {
        out_bf16[gid] = f32_to_bf16(0.0f);
        return;
    }
    const float a = amax * fminf(fmaxf(t_val, 0.0f), 1.0f);
    const float m = mean_f32[ch];
    const float s = std_f32[ch];
    const float coef = sqrtf(fmaxf(0.0f, 1.0f - a * a)) - 1.0f;
    out_bf16[gid] = f32_to_bf16(c + coef * (c - m) + a * s * noise_f32[gid]);
}

TENSA_KERNEL groova_pack_dit_cfg_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ mu,
    const bf16_t* __restrict__ t_emb_table,
    const bf16_t* __restrict__ cond_proj,
    const bf16_t* __restrict__ x_proj,
    bf16_t* __restrict__ dst,
    uint mu_tokens,
    uint cond_len,
    uint patch_size,
    uint hidden,
    uint step_idx,
    uint batch_size
) {
    const uint gid = thread_position_in_grid().x;
    const uint seq_len = mu_tokens + 1u + cond_len + patch_size;
    if (gid >= batch_size * seq_len * hidden) return;
    const uint d = gid % hidden;
    const uint tmp = gid / hidden;
    const uint pos = tmp % seq_len;
    const uint b = tmp / seq_len;

    bf16_t val = f32_to_bf16(0.0f);
    if (pos < mu_tokens) {
        if (b == 0u) val = mu[static_cast<ulong>(pos) * hidden + d];
    } else if (pos == mu_tokens) {
        val = t_emb_table[static_cast<ulong>(step_idx) * hidden + d];
    } else if (pos < mu_tokens + 1u + cond_len) {
        const uint ci = pos - (mu_tokens + 1u);
        val = cond_proj[static_cast<ulong>(ci) * hidden + d];
    } else {
        const uint xi = pos - (mu_tokens + 1u + cond_len);
        val = x_proj[static_cast<ulong>(xi) * hidden + d];
    }
    dst[gid] = val;
}

TENSA_KERNEL groova_slice_dit_tail_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ src,
    bf16_t* __restrict__ dst,
    uint seq_len,
    uint patch_size,
    uint hidden,
    uint batch_size
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= batch_size * patch_size * hidden) return;
    const uint d = gid % hidden;
    const uint tmp = gid / hidden;
    const uint p = tmp % patch_size;
    const uint b = tmp / patch_size;
    const uint src_pos = (seq_len - patch_size) + p;
    dst[gid] = src[(static_cast<ulong>(b) * seq_len + src_pos) * hidden + d];
}

TENSA_KERNEL groova_cfm_step_f32(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ pred_both,
    float* __restrict__ x_f32,
    bf16_t* __restrict__ x_bf16,
    float* __restrict__ apg_mom,
    float* __restrict__ prev_v,
    uint n_elem,
    uint mode,
    float dt,
    float cfg_scale,
    float apg_momentum,
    float apg_eta,
    float apg_norm_threshold,
    float ab2_coef
) {
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    __shared__ float red_a[8];
    __shared__ float red_b[8];
    __shared__ float red_c[8];

    if (mode == 0u) {
        float dot_acc = 0.0f;
        float norm2_acc = 0.0f;
        for (uint i = tid; i < n_elem; i += 256u) {
            const float c = bf16_to_f32(pred_both[i]);
            const float u = bf16_to_f32(pred_both[n_elem + i]);
            dot_acc = fmaf(c, u, dot_acc);
            norm2_acc = fmaf(u, u, norm2_acc);
        }
        dot_acc = simd_sum(dot_acc);
        norm2_acc = simd_sum(norm2_acc);
        if (lane == 0u) {
            red_a[warp] = dot_acc;
            red_b[warp] = norm2_acc;
        }
        __syncthreads();
        float tot_dot = 0.0f;
        float tot_norm2 = 0.0f;
        for (uint g = 0u; g < 8u; ++g) {
            tot_dot += red_a[g];
            tot_norm2 += red_b[g];
        }
        const float st_star = tot_dot / (tot_norm2 + 1e-8f);
        for (uint i = tid; i < n_elem; i += 256u) {
            const float c = bf16_to_f32(pred_both[i]);
            const float u = bf16_to_f32(pred_both[n_elem + i]) * st_star;
            const float dphi = u + cfg_scale * (c - u);
            const float v_eff = (ab2_coef > 0.0f)
                ? fmaf(1.0f + ab2_coef, dphi, -ab2_coef * prev_v[i])
                : dphi;
            prev_v[i] = dphi;
            const float xn = x_f32[i] - dt * v_eff;
            x_f32[i] = xn;
            x_bf16[i] = f32_to_bf16(xn);
        }
    } else if (mode == 1u) {
        float diff_norm2 = 0.0f;
        float cond_norm2 = 0.0f;
        for (uint i = tid; i < n_elem; i += 256u) {
            const float c = bf16_to_f32(pred_both[i]);
            const float u = bf16_to_f32(pred_both[n_elem + i]);
            const float m_new = (c - u) + apg_momentum * apg_mom[i];
            apg_mom[i] = m_new;
            diff_norm2 = fmaf(m_new, m_new, diff_norm2);
            cond_norm2 = fmaf(c, c, cond_norm2);
        }
        diff_norm2 = simd_sum(diff_norm2);
        cond_norm2 = simd_sum(cond_norm2);
        if (lane == 0u) {
            red_a[warp] = diff_norm2;
            red_b[warp] = cond_norm2;
        }
        __syncthreads();
        float tot_diff2 = 0.0f;
        float tot_cond2 = 0.0f;
        for (uint g = 0u; g < 8u; ++g) {
            tot_diff2 += red_a[g];
            tot_cond2 += red_b[g];
        }
        const float clip_scale = (apg_norm_threshold > 0.0f)
            ? fminf(1.0f, apg_norm_threshold / (sqrtf(tot_diff2) + 1e-8f))
            : 1.0f;
        const float inv_cond = 1.0f / (sqrtf(tot_cond2) + 1e-8f);
        float proj_acc = 0.0f;
        for (uint i = tid; i < n_elem; i += 256u) {
            proj_acc = fmaf(apg_mom[i] * clip_scale, bf16_to_f32(pred_both[i]) * inv_cond, proj_acc);
        }
        proj_acc = simd_sum(proj_acc);
        // Separate shared buffer `red_c` avoids WAR race with warps still reading `red_a`.
        if (lane == 0u) red_c[warp] = proj_acc;
        __syncthreads();
        float tot_proj = 0.0f;
        for (uint g = 0u; g < 8u; ++g) tot_proj += red_c[g];
        for (uint i = tid; i < n_elem; i += 256u) {
            const float c = bf16_to_f32(pred_both[i]);
            const float g_val = apg_mom[i] * clip_scale;
            const float c_dir = c * inv_cond;
            const float g_par = tot_proj * c_dir;
            const float dphi = c + (cfg_scale - 1.0f) * ((g_val - g_par) + apg_eta * g_par);
            const float v_eff = (ab2_coef > 0.0f)
                ? fmaf(1.0f + ab2_coef, dphi, -ab2_coef * prev_v[i])
                : dphi;
            prev_v[i] = dphi;
            const float xn = x_f32[i] - dt * v_eff;
            x_f32[i] = xn;
            x_bf16[i] = f32_to_bf16(xn);
        }
    } else if (mode == 2u) {
        for (uint i = tid; i < n_elem; i += 256u) {
            const float c = bf16_to_f32(pred_both[i]);
            const float u = bf16_to_f32(pred_both[n_elem + i]);
            const float dphi = u + cfg_scale * (c - u);
            const float v_eff = (ab2_coef > 0.0f)
                ? fmaf(1.0f + ab2_coef, dphi, -ab2_coef * prev_v[i])
                : dphi;
            prev_v[i] = dphi;
            const float xn = x_f32[i] - dt * v_eff;
            x_f32[i] = xn;
            x_bf16[i] = f32_to_bf16(xn);
        }
    } else {
        for (uint i = tid; i < n_elem; i += 256u) {
            const float dphi = bf16_to_f32(pred_both[i]);
            const float v_eff = (ab2_coef > 0.0f)
                ? fmaf(1.0f + ab2_coef, dphi, -ab2_coef * prev_v[i])
                : dphi;
            prev_v[i] = dphi;
            const float xn = x_f32[i] - dt * v_eff;
            x_f32[i] = xn;
            x_bf16[i] = f32_to_bf16(xn);
        }
    }
}

TENSA_KERNEL groova_fsq_tanh_round_bf16(
    TENSA_GRID_PARAM,
    bf16_t* __restrict__ data,
    uint n_elem,
    float scale
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n_elem) return;
    const float v = tanhf(bf16_to_f32(data[gid]));
    data[gid] = f32_to_bf16(rintf(v * scale) / scale);
}

TENSA_KERNEL groova_concat_last_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ a,
    const bf16_t* __restrict__ b,
    bf16_t* __restrict__ out,
    uint rows,
    uint d_a,
    uint d_b
) {
    const uint gid = thread_position_in_grid().x;
    const uint d_tot = d_a + d_b;
    if (gid >= rows * d_tot) return;
    const uint r = gid / d_tot;
    const uint c = gid % d_tot;
    out[gid] = (c < d_a)
        ? a[static_cast<ulong>(r) * d_a + c]
        : b[static_cast<ulong>(r) * d_b + (c - d_a)];
}

TENSA_KERNEL groova_prepend_cls_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ cls_tok,
    const bf16_t* __restrict__ patch_emb,
    bf16_t* __restrict__ out,
    uint patch_size,
    uint hidden
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= (patch_size + 1u) * hidden) return;
    out[gid] = (gid < hidden) ? cls_tok[gid] : patch_emb[gid - hidden];
}

TENSA_KERNEL groova_shift_history_f32(
    TENSA_GRID_PARAM,
    float* __restrict__ cond_f32,
    uchar* __restrict__ cond_mask,
    const float* __restrict__ new_patch,
    uint n_patches,
    uint patch_size,
    uint feat_dim
) {
    const uint tid = threadIdx.x;
    const uint patch_elems = patch_size * feat_dim;
    for (uint p = 0u; p + 1u < n_patches; ++p) {
        for (uint i = tid; i < patch_elems; i += 256u) {
            cond_f32[p * patch_elems + i] = cond_f32[(p + 1u) * patch_elems + i];
        }
        __syncthreads();
    }
    const uint last_off = (n_patches - 1u) * patch_elems;
    for (uint i = tid; i < patch_elems; i += 256u) {
        cond_f32[last_off + i] = new_patch[i];
    }
    if (tid == 0u) {
        const uint total_frames = n_patches * patch_size;
        for (uint f = 0u; f + patch_size < total_frames; ++f) {
            cond_mask[f] = cond_mask[f + patch_size];
        }
        for (uint f = total_frames - patch_size; f < total_frames; ++f) {
            cond_mask[f] = 1u;
        }
    }
}

TENSA_KERNEL groova_devpos_add_u32(
    TENSA_GRID_PARAM,
    uint* dev_pos,
    uint delta
) {
    const uint3 gid = thread_position_in_grid();
    if (gid.x == 0u && gid.y == 0u && gid.z == 0u) dev_pos[0] += delta;
}

TENSA_KERNEL groova_zero_f32(
    TENSA_GRID_PARAM,
    float* dst,
    uint n_elem
) {
    const uint gid = thread_position_in_grid().x;
    if (gid < n_elem) dst[gid] = 0.0f;
}

TENSA_KERNEL groova_im2col_1d_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    float* __restrict__ col,
    uint t_in,
    uint t_out,
    uint c_in,
    uint kernel_size,
    uint stride,
    uint dilation,
    int pad_left
) {
    const uint3 gid = thread_position_in_grid();
    const uint col_idx = gid.x;
    const uint to = gid.y;
    const uint k_c = kernel_size * c_in;
    if (col_idx >= k_c || to >= t_out) return;
    const uint k = col_idx / c_in;
    const uint c = col_idx % c_in;
    const int ti = static_cast<int>(to * stride) + static_cast<int>(k * dilation) - pad_left;
    col[static_cast<ulong>(to) * k_c + col_idx] =
        (ti >= 0 && ti < static_cast<int>(t_in)) ? x[static_cast<ulong>(ti) * c_in + c] : 0.0f;
}

TENSA_KERNEL groova_conv1d_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint t_in,
    uint t_out,
    uint c_in,
    uint c_out,
    uint kernel_size,
    uint stride,
    uint dilation,
    int pad_left,
    uint has_bias
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint to = gid.y;
    if (co >= c_out || to >= t_out) return;
    const float* w_co = w + static_cast<ulong>(co) * kernel_size * c_in;
    float acc = (has_bias != 0u) ? bias[co] : 0.0f;
    for (uint k = 0u; k < kernel_size; ++k) {
        const int ti = static_cast<int>(to * stride) + static_cast<int>(k * dilation) - pad_left;
        if (ti < 0 || ti >= static_cast<int>(t_in)) continue;
        const float* x_ti = x + static_cast<ulong>(ti) * c_in;
        const float* w_k = w_co + static_cast<ulong>(k) * c_in;
        for (uint ci = 0u; ci < c_in; ++ci) acc = fmaf(x_ti[ci], w_k[ci], acc);
    }
    y[static_cast<ulong>(to) * c_out + co] = acc;
}

TENSA_KERNEL groova_conv_transpose1d_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint t_in,
    uint t_out_len,
    uint left_skip,
    uint c_in,
    uint c_out,
    uint kernel_size,
    uint stride,
    uint has_bias
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint out_idx = gid.y;
    if (co >= c_out || out_idx >= t_out_len) return;
    const uint t_raw = left_skip + out_idx;
    const float* w_co = w + static_cast<ulong>(co) * kernel_size * c_in;
    float acc = (has_bias != 0u) ? bias[co] : 0.0f;
    for (uint k = t_raw % stride; k < kernel_size; k += stride) {
        if (t_raw < k) continue;
        const uint ti = (t_raw - k) / stride;
        if (ti >= t_in) continue;
        const float* x_ti = x + static_cast<ulong>(ti) * c_in;
        const float* w_k = w_co + static_cast<ulong>(k) * c_in;
        for (uint ci = 0u; ci < c_in; ++ci) acc = fmaf(x_ti[ci], w_k[ci], acc);
    }
    y[static_cast<ulong>(out_idx) * c_out + co] = acc;
}

TENSA_KERNEL groova_conv_transpose1d_tiled_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    uint t_in,
    uint t_out_len,
    uint left_skip,
    uint c_in,
    uint c_out,
    uint kernel_size,
    uint stride,
    uint has_bias
) {
    // 16x16 shared-memory tiled phase-grouped ConvTranspose1d (matches Metal grid/semantics).
    const uint3 blk = threadgroup_position_in_grid();
    const uint phase = blk.z;
    const uint co = blk.x * 16u + threadIdx.x;
    const uint q_min = left_skip / stride;
    const uint q = q_min + blk.y * 16u + threadIdx.y;
    if (phase >= stride) return;

    const uint t_raw = q * stride + phase;
    const bool valid_out = (t_raw >= left_skip) && ((t_raw - left_skip) < t_out_len) && (co < c_out);
    __shared__ float sA[16][17];
    __shared__ float sB[16][17];

    float acc = 0.0f;
    for (uint k = phase; k < kernel_size; k += stride) {
        const uint j = k / stride;
        const bool valid_t = (t_raw >= left_skip) && ((t_raw - left_skip) < t_out_len)
                          && (q >= j) && ((q - j) < t_in);
        for (uint ci0 = 0u; ci0 < c_in; ci0 += 16u) {
            const uint ci_a = ci0 + threadIdx.x;
            sA[threadIdx.y][threadIdx.x] =
                (valid_t && ci_a < c_in) ? x[static_cast<ulong>(q - j) * c_in + ci_a] : 0.0f;
            const uint ci_b = ci0 + threadIdx.y;
            sB[threadIdx.y][threadIdx.x] =
                (co < c_out && ci_b < c_in)
                    ? w[(static_cast<ulong>(co) * kernel_size + k) * c_in + ci_b]
                    : 0.0f;
            __syncthreads();
            #pragma unroll
            for (uint kk = 0u; kk < 16u; ++kk) {
                acc = fmaf(sA[threadIdx.y][kk], sB[kk][threadIdx.x], acc);
            }
            __syncthreads();
        }
    }
    if (valid_out) {
        if (has_bias != 0u) acc += bias[co];
        y[static_cast<ulong>(t_raw - left_skip) * c_out + co] = acc;
    }
}

TENSA_KERNEL groova_kaiser_act1d_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ w_up_even,
    const float* __restrict__ w_up_odd,
    const float* __restrict__ w_dn,
    const float* __restrict__ exp_alpha,
    const float* __restrict__ inv_beta,
    float* __restrict__ y,
    uint t_len,
    uint channels
) {
    const uint BT = 32u;
    const uint BC = 32u;
    const uint NX = BT + 12u;
    const uint NU = 2u * BT + 10u;

    const uint3 blk = threadgroup_position_in_grid();
    const uint c = blk.x * BC + threadIdx.x;
    const uint t0 = blk.y * BT;
    if (t0 >= t_len) return;

    const bool valid_c = (c < channels);
    const int max_x = static_cast<int>(t_len) - 1;
    const int max_u = static_cast<int>(2u * t_len) - 1;
    const int x_base = static_cast<int>(t0) - 6;
    const int u_base = static_cast<int>(2u * t0) - 5;

    __shared__ float sX[44][32];
    __shared__ float sU[74][32];

    for (uint xi = threadIdx.y; xi < NX; xi += 8u) {
        if (valid_c) {
            const int ti = max(0, min(x_base + static_cast<int>(xi), max_x));
            sX[xi][threadIdx.x] = x[static_cast<ulong>(ti) * channels + c];
        }
    }
    __syncthreads();

    const float ea = valid_c ? exp_alpha[c] : 0.0f;
    const float ib = valid_c ? inv_beta[c] : 0.0f;
    float we[6], wo[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        we[k] = w_up_even[k];
        wo[k] = w_up_odd[k];
    }

    for (uint ui = threadIdx.y; ui < NU; ui += 8u) {
        if (valid_c) {
            const int u_clamped = max(0, min(u_base + static_cast<int>(ui), max_u));
            const int t_base = u_clamped >> 1;
            const bool is_odd = (u_clamped & 1) != 0;
            const int start = t_base + (is_odd ? -2 : -3);
            float v = 0.0f;
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                const int ti = max(0, min(start + k, max_x));
                v = fmaf(sX[ti - x_base][threadIdx.x], is_odd ? wo[k] : we[k], v);
            }
            const float s = sinf(v * ea);
            sU[ui][threadIdx.x] = fmaf(ib, s * s, v);
        }
    }
    __syncthreads();

    float wd[12];
    #pragma unroll
    for (int k = 0; k < 12; ++k) wd[k] = w_dn[k];
    for (uint ti_local = threadIdx.y; ti_local < BT; ti_local += 8u) {
        const uint to = t0 + ti_local;
        if (valid_c && to < t_len) {
            const uint u0 = 2u * ti_local;
            float acc = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 12u; ++k) acc = fmaf(sU[u0 + k][threadIdx.x], wd[k], acc);
            y[static_cast<ulong>(to) * channels + c] = acc;
        }
    }
}

TENSA_KERNEL groova_add_scaled_f32(
    TENSA_GRID_PARAM,
    float* __restrict__ dst,
    const float* __restrict__ src,
    uint n_elem,
    float scale
) {
    const uint gid = thread_position_in_grid().x;
    if (gid < n_elem) dst[gid] = fmaf(src[gid], scale, dst[gid]);
}

TENSA_KERNEL groova_final_bound_f32(
    TENSA_GRID_PARAM,
    float* __restrict__ data,
    uint n_elem,
    uint use_tanh
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n_elem) return;
    const float v = data[gid];
    data[gid] = (use_tanh != 0u) ? tanhf(v) : fminf(fmaxf(v, -1.0f), 1.0f);
}
