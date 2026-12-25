// Phase 1B Fused Training Super-Ops for `tensa-tensor` (CUDA, ABI-identical to `fused_ops.metal`).

struct AdamWParams {
    uint count;
    float beta1;
    float beta2;
    float one_minus_beta1;
    float one_minus_beta2;
    float inv_bc2;
    float step_size;
    float decay_factor;
    float eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct NormParams {
    uint rows;
    uint cols;
    float eps;
    uint flags;
};

struct SwiGluParams {
    uint count;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct SdpaParams {
    uint batch;
    uint h_q;
    uint h_kv;
    uint s_q;
    uint s_kv;
    uint d;
    uint is_causal;
    float scale;
};

struct CausalSoftmaxParams {
    uint batch_heads;
    uint s_q;
    uint s_kv;
    uint is_causal;
};

struct SoftmaxBwdParams {
    uint rows;
    uint cols;
    float scale;
    uint _pad;
};

struct AdaLnParams {
    uint batch;
    uint seq;
    uint dim;
    uint mod_stride;
    uint shift_off;
    uint scale_off;
    uint _pad0;
    uint _pad1;
};

__device__ __forceinline__ float tensa_warp_sum_f32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

TENSA_KERNEL prim_adamw_f32(
    TENSA_GRID_PARAM,
    float* param,
    const float* grad,
    float* m,
    float* v,
    const AdamWParams p
) {
    const uint base = thread_position_in_grid().x * 4u;
    if (base >= p.count) return;
    for (uint i = base; i < min(base + 4u, p.count); ++i) {
        const float gi = __ldg(grad + i);
        const float mi = fmaf(p.beta1, m[i], p.one_minus_beta1 * gi);
        const float vi = fmaf(p.beta2, v[i], p.one_minus_beta2 * gi * gi);
        m[i] = mi;
        v[i] = vi;
        const float denom = sqrtf(vi * p.inv_bc2) + p.eps;
        param[i] = fmaf(param[i], p.decay_factor, -p.step_size * (mi / denom));
    }
}

TENSA_KERNEL prim_rms_norm_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    float* y,
    float* rstd_out,
    const NormParams p
) {
    const uint row = blockIdx.x;
    if (row >= p.rows) return;
    const uint tid = threadIdx.x;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const ulong base = static_cast<ulong>(row) * p.cols;
    __shared__ float sg_buf[4];

    float ss = 0.0f;
    for (uint j = tid; j < p.cols; j += 128u) {
        const float v = __ldg(x + base + j);
        ss = fmaf(v, v, ss);
    }
    const float s = tensa_warp_sum_f32(ss);
    if (lane == 0u) sg_buf[sg] = s;
    __syncthreads();
    if (sg == 0u) {
        const float tot = tensa_warp_sum_f32((lane < 4u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = rsqrtf(tot / static_cast<float>(p.cols) + p.eps);
    }
    __syncthreads();
    const float rstd = sg_buf[0];
    if (tid == 0u) rstd_out[row] = rstd;

    const bool has_w = (p.flags & 1u) != 0u;
    for (uint j = tid; j < p.cols; j += 128u) {
        float val = __ldg(x + base + j) * rstd;
        if (has_w) val *= __ldg(w + j);
        y[base + j] = val;
    }
}

TENSA_KERNEL prim_rms_norm_bwd_dx_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    const float* x,
    const float* w,
    const float* rstd_in,
    float* dx,
    const NormParams p
) {
    const uint row = blockIdx.x;
    if (row >= p.rows) return;
    const uint tid = threadIdx.x;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const ulong base = static_cast<ulong>(row) * p.cols;
    const float rstd = rstd_in[row];
    const bool has_w = (p.flags & 1u) != 0u;
    __shared__ float sg_buf[4];

    float acc = 0.0f;
    for (uint j = tid; j < p.cols; j += 128u) {
        const float g = __ldg(dy + base + j) * (has_w ? __ldg(w + j) : 1.0f);
        acc = fmaf(g, __ldg(x + base + j), acc);
    }
    const float s = tensa_warp_sum_f32(acc);
    if (lane == 0u) sg_buf[sg] = s;
    __syncthreads();
    if (sg == 0u) {
        const float tot = tensa_warp_sum_f32((lane < 4u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = (tot / static_cast<float>(p.cols)) * rstd * rstd;
    }
    __syncthreads();
    const float c = sg_buf[0];

    for (uint j = tid; j < p.cols; j += 128u) {
        const float g = __ldg(dy + base + j) * (has_w ? __ldg(w + j) : 1.0f);
        dx[base + j] = rstd * fmaf(-__ldg(x + base + j), c, g);
    }
}

TENSA_KERNEL prim_rms_norm_bwd_dw_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    const float* x,
    const float* rstd_in,
    float* dw,
    const NormParams p
) {
    const uint j = thread_position_in_grid().x;
    if (j >= p.cols) return;
    float acc = 0.0f;
    for (uint r = 0u; r < p.rows; ++r) {
        const ulong off = static_cast<ulong>(r) * p.cols + j;
        acc = fmaf(__ldg(dy + off) * __ldg(x + off), rstd_in[r], acc);
    }
    dw[j] = acc;
}

TENSA_KERNEL prim_layer_norm_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* b,
    float* y,
    float* mean_out,
    float* rstd_out,
    const NormParams p
) {
    const uint row = blockIdx.x;
    if (row >= p.rows) return;
    const uint tid = threadIdx.x;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const ulong base = static_cast<ulong>(row) * p.cols;
    __shared__ float sg_buf[4];

    float sum = 0.0f;
    for (uint j = tid; j < p.cols; j += 128u) sum += __ldg(x + base + j);
    const float s = tensa_warp_sum_f32(sum);
    if (lane == 0u) sg_buf[sg] = s;
    __syncthreads();
    if (sg == 0u) {
        const float tot = tensa_warp_sum_f32((lane < 4u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = tot / static_cast<float>(p.cols);
    }
    __syncthreads();
    const float mean = sg_buf[0];

    float var_acc = 0.0f;
    for (uint j = tid; j < p.cols; j += 128u) {
        const float d = __ldg(x + base + j) - mean;
        var_acc = fmaf(d, d, var_acc);
    }
    const float vs = tensa_warp_sum_f32(var_acc);
    if (lane == 0u) sg_buf[sg] = vs;
    __syncthreads();
    if (sg == 0u) {
        const float tot = tensa_warp_sum_f32((lane < 4u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = rsqrtf(tot / static_cast<float>(p.cols) + p.eps);
    }
    __syncthreads();
    const float rstd = sg_buf[0];
    if (tid == 0u) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;
    for (uint j = tid; j < p.cols; j += 128u) {
        float val = (__ldg(x + base + j) - mean) * rstd;
        if (has_w) val *= __ldg(w + j);
        if (has_b) val += __ldg(b + j);
        y[base + j] = val;
    }
}

TENSA_KERNEL prim_layer_norm_bwd_dx_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    const float* x,
    const float* w,
    const float* mean_in,
    const float* rstd_in,
    float* dx,
    const NormParams p
) {
    const uint row = blockIdx.x;
    if (row >= p.rows) return;
    const uint tid = threadIdx.x;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const ulong base = static_cast<ulong>(row) * p.cols;
    const float mean = mean_in[row];
    const float rstd = rstd_in[row];
    const bool has_w = (p.flags & 1u) != 0u;
    __shared__ float sg1[4];
    __shared__ float sg2[4];

    float a1 = 0.0f;
    float a2 = 0.0f;
    for (uint j = tid; j < p.cols; j += 128u) {
        const float g = __ldg(dy + base + j) * (has_w ? __ldg(w + j) : 1.0f);
        const float xh = (__ldg(x + base + j) - mean) * rstd;
        a1 += g;
        a2 = fmaf(g, xh, a2);
    }
    const float s1 = tensa_warp_sum_f32(a1);
    const float s2 = tensa_warp_sum_f32(a2);
    if (lane == 0u) { sg1[sg] = s1; sg2[sg] = s2; }
    __syncthreads();
    if (sg == 0u) {
        const float t1 = tensa_warp_sum_f32((lane < 4u) ? sg1[lane] : 0.0f);
        const float t2 = tensa_warp_sum_f32((lane < 4u) ? sg2[lane] : 0.0f);
        if (lane == 0u) {
            const float inv_n = 1.0f / static_cast<float>(p.cols);
            sg1[0] = t1 * inv_n;
            sg2[0] = t2 * inv_n;
        }
    }
    __syncthreads();
    const float c1 = sg1[0];
    const float c2 = sg2[0];

    for (uint j = tid; j < p.cols; j += 128u) {
        const float g = __ldg(dy + base + j) * (has_w ? __ldg(w + j) : 1.0f);
        const float xh = (__ldg(x + base + j) - mean) * rstd;
        dx[base + j] = rstd * (g - c1 - xh * c2);
    }
}

TENSA_KERNEL prim_layer_norm_bwd_dw_db_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    const float* x,
    const float* mean_in,
    const float* rstd_in,
    float* dw,
    float* db,
    const NormParams p
) {
    const uint j = thread_position_in_grid().x;
    if (j >= p.cols) return;
    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;
    float aw = 0.0f;
    float ab = 0.0f;
    for (uint r = 0u; r < p.rows; ++r) {
        const ulong off = static_cast<ulong>(r) * p.cols + j;
        const float g = __ldg(dy + off);
        if (has_w) aw = fmaf(g, (__ldg(x + off) - mean_in[r]) * rstd_in[r], aw);
        if (has_b) ab += g;
    }
    if (has_w) dw[j] = aw;
    if (has_b) db[j] = ab;
}

TENSA_KERNEL prim_swiglu_fwd_f32(
    TENSA_GRID_PARAM,
    const float* gate,
    const float* up,
    float* out,
    const SwiGluParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    const float g = __ldg(gate + gid);
    const float sig = (g >= -80.0f) ? (1.0f / (1.0f + expf(-g))) : 0.0f;
    out[gid] = (g * sig) * __ldg(up + gid);
}

TENSA_KERNEL prim_swiglu_bwd_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    const float* gate,
    const float* up,
    float* dgate,
    float* dup,
    const SwiGluParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    const float d = __ldg(dy + gid);
    const float g = __ldg(gate + gid);
    const float u = __ldg(up + gid);
    const float sig = (g >= -80.0f) ? (1.0f / (1.0f + expf(-g))) : 0.0f;
    const float silu_g = g * sig;
    dup[gid] = d * silu_g;
    dgate[gid] = d * u * sig * fmaf(g, 1.0f - sig, 1.0f);
}

TENSA_KERNEL prim_sdpa_fwd_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    float* o,
    float* lse,
    const SdpaParams p
) {
    const uint bh_q = blockIdx.y;
    if (bh_q >= p.batch * p.h_q) return;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    const uint b = bh_q / p.h_q;
    const uint hq = bh_q % p.h_q;
    const uint rep = p.h_q / p.h_kv;
    const uint bh_kv = b * p.h_kv + (hq / rep);

    const uint d = p.d;
    const uint bc = (d <= 128u) ? 16u : 8u;
    const uint n_e = (d + 31u) >> 5;
    const uint q_row = blockIdx.x * 4u + sg;
    const bool q_valid = (q_row < p.s_q);

    const ulong q_head_base = static_cast<ulong>(bh_q) * p.s_q * d;
    const ulong kv_head_base = static_cast<ulong>(bh_kv) * p.s_kv * d;

    float q_reg[8];
    float o_reg[8];
    for (uint e = 0u; e < n_e; ++e) {
        const uint col = lane + (e << 5);
        q_reg[e] = (q_valid && col < d) ? (__ldg(q + q_head_base + static_cast<ulong>(q_row) * d + col) * p.scale) : 0.0f;
        o_reg[e] = 0.0f;
    }
    float m_i = -INFINITY;
    float l_i = 0.0f;

    __shared__ float sK[2048];
    __shared__ float sV[2048];

    const uint kv_end = (p.is_causal != 0u) ? min(p.s_kv, blockIdx.x * 4u + 4u) : p.s_kv;
    for (uint k0 = 0u; k0 < kv_end; k0 += bc) {
        const uint tile_len = min(bc, kv_end - k0);
        const uint tile_elems = tile_len * d;
        for (uint idx = tid; idx < tile_elems; idx += 128u) {
            const uint j = idx / d;
            const uint col = idx % d;
            const ulong off = kv_head_base + static_cast<ulong>(k0 + j) * d + col;
            sK[idx] = __ldg(k + off);
            sV[idx] = __ldg(v + off);
        }
        __syncthreads();

        if (q_valid) {
            for (uint j = 0u; j < tile_len; ++j) {
                const uint kj = k0 + j;
                if (p.is_causal != 0u && kj > q_row) break;
                const uint row_off = j * d;
                float dot = 0.0f;
                for (uint e = 0u; e < n_e; ++e) {
                    const uint col = lane + (e << 5);
                    if (col < d) dot = fmaf(q_reg[e], sK[row_off + col], dot);
                }
                const float score = tensa_warp_sum_f32(dot);
                const float m_new = fmaxf(m_i, score);
                const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
                const float p_ij = expf(score - m_new);
                l_i = fmaf(l_i, alpha, p_ij);
                for (uint e = 0u; e < n_e; ++e) {
                    const uint col = lane + (e << 5);
                    const float vv = (col < d) ? sV[row_off + col] : 0.0f;
                    o_reg[e] = fmaf(o_reg[e], alpha, p_ij * vv);
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const ulong o_off = q_head_base + static_cast<ulong>(q_row) * d;
        for (uint e = 0u; e < n_e; ++e) {
            const uint col = lane + (e << 5);
            if (col < d) o[o_off + col] = o_reg[e] * inv_l;
        }
        if (lane == 0u) {
            lse[static_cast<ulong>(bh_q) * p.s_q + q_row] = (l_i > 0.0f) ? (m_i + logf(l_i)) : -INFINITY;
        }
    }
}

TENSA_KERNEL prim_sdpa_bwd_dq_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const float* o,
    const float* d_o,
    const float* lse,
    float* dq,
    float* delta_out,
    const SdpaParams p
) {
    const uint bh_q = blockIdx.y;
    if (bh_q >= p.batch * p.h_q) return;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    const uint b = bh_q / p.h_q;
    const uint hq = bh_q % p.h_q;
    const uint rep = p.h_q / p.h_kv;
    const uint bh_kv = b * p.h_kv + (hq / rep);

    const uint d = p.d;
    const uint bc = (d <= 128u) ? 16u : 8u;
    const uint n_e = (d + 31u) >> 5;
    const uint q_row = blockIdx.x * 4u + sg;
    const bool q_valid = (q_row < p.s_q);

    const ulong q_head_base = static_cast<ulong>(bh_q) * p.s_q * d;
    const ulong kv_head_base = static_cast<ulong>(bh_kv) * p.s_kv * d;

    float q_reg[8];
    float do_reg[8];
    float dq_reg[8];
    float delta_acc = 0.0f;
    for (uint e = 0u; e < n_e; ++e) {
        const uint col = lane + (e << 5);
        const ulong off = q_head_base + static_cast<ulong>(q_row) * d + col;
        const float qv = (q_valid && col < d) ? (__ldg(q + off) * p.scale) : 0.0f;
        const float dov = (q_valid && col < d) ? __ldg(d_o + off) : 0.0f;
        const float ov = (q_valid && col < d) ? __ldg(o + off) : 0.0f;
        q_reg[e] = qv;
        do_reg[e] = dov;
        dq_reg[e] = 0.0f;
        delta_acc = fmaf(dov, ov, delta_acc);
    }
    const float di = tensa_warp_sum_f32(delta_acc);
    const float lse_i = q_valid ? lse[static_cast<ulong>(bh_q) * p.s_q + q_row] : 0.0f;
    if (q_valid && lane == 0u) {
        delta_out[static_cast<ulong>(bh_q) * p.s_q + q_row] = di;
    }

    __shared__ float sK[2048];
    __shared__ float sV[2048];

    const uint kv_end = (p.is_causal != 0u) ? min(p.s_kv, blockIdx.x * 4u + 4u) : p.s_kv;
    for (uint k0 = 0u; k0 < kv_end; k0 += bc) {
        const uint tile_len = min(bc, kv_end - k0);
        const uint tile_elems = tile_len * d;
        for (uint idx = tid; idx < tile_elems; idx += 128u) {
            const uint j = idx / d;
            const uint col = idx % d;
            const ulong off = kv_head_base + static_cast<ulong>(k0 + j) * d + col;
            sK[idx] = __ldg(k + off);
            sV[idx] = __ldg(v + off);
        }
        __syncthreads();

        if (q_valid) {
            for (uint j = 0u; j < tile_len; ++j) {
                const uint kj = k0 + j;
                if (p.is_causal != 0u && kj > q_row) break;
                const uint row_off = j * d;
                float qk_dot = 0.0f;
                float dp_dot = 0.0f;
                for (uint e = 0u; e < n_e; ++e) {
                    const uint col = lane + (e << 5);
                    if (col < d) {
                        qk_dot = fmaf(q_reg[e], sK[row_off + col], qk_dot);
                        dp_dot = fmaf(do_reg[e], sV[row_off + col], dp_dot);
                    }
                }
                const float score = tensa_warp_sum_f32(qk_dot);
                const float dp_ij = tensa_warp_sum_f32(dp_dot);
                const float p_ij = expf(score - lse_i);
                const float ds_ij = p_ij * (dp_ij - di);
                for (uint e = 0u; e < n_e; ++e) {
                    const uint col = lane + (e << 5);
                    if (col < d) dq_reg[e] = fmaf(ds_ij, sK[row_off + col], dq_reg[e]);
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        const ulong dq_off = q_head_base + static_cast<ulong>(q_row) * d;
        for (uint e = 0u; e < n_e; ++e) {
            const uint col = lane + (e << 5);
            if (col < d) dq[dq_off + col] = dq_reg[e] * p.scale;
        }
    }
}

TENSA_KERNEL prim_sdpa_bwd_dkv_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const float* d_o,
    const float* lse,
    const float* delta,
    float* dk,
    float* dv,
    const SdpaParams p
) {
    const uint bh_kv = blockIdx.y;
    if (bh_kv >= p.batch * p.h_kv) return;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    const uint b = bh_kv / p.h_kv;
    const uint hkv = bh_kv % p.h_kv;
    const uint rep = p.h_q / p.h_kv;

    const uint d = p.d;
    const uint br = (d <= 128u) ? 16u : 8u;
    const uint n_e = (d + 31u) >> 5;
    const uint kv_row = blockIdx.x * 4u + sg;
    const bool kv_valid = (kv_row < p.s_kv);

    const ulong kv_head_base = static_cast<ulong>(bh_kv) * p.s_kv * d;
    float k_reg[8];
    float v_reg[8];
    float dk_reg[8];
    float dv_reg[8];
    for (uint e = 0u; e < n_e; ++e) {
        const uint col = lane + (e << 5);
        const ulong off = kv_head_base + static_cast<ulong>(kv_row) * d + col;
        k_reg[e] = (kv_valid && col < d) ? (__ldg(k + off) * p.scale) : 0.0f;
        v_reg[e] = (kv_valid && col < d) ? __ldg(v + off) : 0.0f;
        dk_reg[e] = 0.0f;
        dv_reg[e] = 0.0f;
    }

    __shared__ float sQ[2048];
    __shared__ float sdO[2048];
    __shared__ float sLse[16];
    __shared__ float sDelta[16];

    const uint q_start = (p.is_causal != 0u) ? (blockIdx.x * 4u) : 0u;
    for (uint r = 0u; r < rep; ++r) {
        const uint bh_q = b * p.h_q + hkv * rep + r;
        const ulong q_head_base = static_cast<ulong>(bh_q) * p.s_q * d;
        const ulong stat_base = static_cast<ulong>(bh_q) * p.s_q;

        for (uint q0 = q_start; q0 < p.s_q; q0 += br) {
            const uint tile_len = min(br, p.s_q - q0);
            const uint tile_elems = tile_len * d;
            for (uint idx = tid; idx < tile_elems; idx += 128u) {
                const uint i = idx / d;
                const uint col = idx % d;
                const ulong off = q_head_base + static_cast<ulong>(q0 + i) * d + col;
                sQ[idx] = __ldg(q + off);
                sdO[idx] = __ldg(d_o + off);
            }
            if (tid < tile_len) {
                sLse[tid] = lse[stat_base + q0 + tid];
                sDelta[tid] = delta[stat_base + q0 + tid];
            }
            __syncthreads();

            if (kv_valid) {
                for (uint i = 0u; i < tile_len; ++i) {
                    const uint qi = q0 + i;
                    if (p.is_causal != 0u && qi < kv_row) continue;
                    const uint row_off = i * d;
                    float qk_dot = 0.0f;
                    float dp_dot = 0.0f;
                    for (uint e = 0u; e < n_e; ++e) {
                        const uint col = lane + (e << 5);
                        if (col < d) {
                            qk_dot = fmaf(sQ[row_off + col], k_reg[e], qk_dot);
                            dp_dot = fmaf(sdO[row_off + col], v_reg[e], dp_dot);
                        }
                    }
                    const float score = tensa_warp_sum_f32(qk_dot);
                    const float dp_ij = tensa_warp_sum_f32(dp_dot);
                    const float p_ij = expf(score - sLse[i]);
                    const float ds_ij = p_ij * (dp_ij - sDelta[i]);
                    for (uint e = 0u; e < n_e; ++e) {
                        const uint col = lane + (e << 5);
                        if (col < d) {
                            dv_reg[e] = fmaf(p_ij, sdO[row_off + col], dv_reg[e]);
                            dk_reg[e] = fmaf(ds_ij, sQ[row_off + col], dk_reg[e]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (kv_valid) {
        const ulong kv_off = kv_head_base + static_cast<ulong>(kv_row) * d;
        for (uint e = 0u; e < n_e; ++e) {
            const uint col = lane + (e << 5);
            if (col < d) {
                dk[kv_off + col] = dk_reg[e] * p.scale;
                dv[kv_off + col] = dv_reg[e];
            }
        }
    }
}

TENSA_KERNEL prim_causal_softmax_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    const CausalSoftmaxParams p
) {
    const uint qi = blockIdx.x;
    const uint bh = blockIdx.y;
    if (qi >= p.s_q || bh >= p.batch_heads) return;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const ulong base = (static_cast<ulong>(bh) * p.s_q + qi) * p.s_kv;
    const uint valid_len = (p.is_causal != 0u) ? min(p.s_kv, qi + 1u) : p.s_kv;
    __shared__ float sg_buf[4];

    float lmax = -INFINITY;
    for (uint j = tid; j < valid_len; j += 128u) lmax = fmaxf(lmax, __ldg(src + base + j));
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    if (lane == 0u) sg_buf[sg] = lmax;
    __syncthreads();
    if (sg == 0u) {
        float gm = (lane < 4u) ? sg_buf[lane] : -INFINITY;
        for (int off = 2; off > 0; off >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, off));
        if (lane == 0u) sg_buf[0] = gm;
    }
    __syncthreads();
    const float rmax = sg_buf[0];

    float lsum = 0.0f;
    for (uint j = tid; j < valid_len; j += 128u) lsum += expf(__ldg(src + base + j) - rmax);
    const float ss = tensa_warp_sum_f32(lsum);
    if (lane == 0u) sg_buf[sg] = ss;
    __syncthreads();
    if (sg == 0u) {
        const float tot = tensa_warp_sum_f32((lane < 4u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
    }
    __syncthreads();
    const float inv_sum = sg_buf[0];

    for (uint j = tid; j < valid_len; j += 128u) {
        dst[base + j] = expf(__ldg(src + base + j) - rmax) * inv_sum;
    }
    for (uint j = valid_len + tid; j < p.s_kv; j += 128u) {
        dst[base + j] = 0.0f;
    }
}

TENSA_KERNEL prim_softmax_bwd_f32(
    TENSA_GRID_PARAM,
    const float* dp,
    const float* probs,
    float* ds,
    const SoftmaxBwdParams p
) {
    const uint row = blockIdx.x;
    if (row >= p.rows) return;
    const uint tid = threadIdx.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const ulong base = static_cast<ulong>(row) * p.cols;
    __shared__ float sg_buf[4];

    float acc = 0.0f;
    for (uint j = tid; j < p.cols; j += 128u) acc = fmaf(__ldg(dp + base + j), __ldg(probs + base + j), acc);
    const float ss = tensa_warp_sum_f32(acc);
    if (lane == 0u) sg_buf[sg] = ss;
    __syncthreads();
    if (sg == 0u) {
        const float tot = tensa_warp_sum_f32((lane < 4u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) sg_buf[0] = tot;
    }
    __syncthreads();
    const float dot = sg_buf[0];

    for (uint j = tid; j < p.cols; j += 128u) {
        ds[base + j] = __ldg(probs + base + j) * (__ldg(dp + base + j) - dot) * p.scale;
    }
}

TENSA_KERNEL prim_adaln_mod_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* mod_all,
    float* y,
    const AdaLnParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.batch) * p.seq * p.dim;
    if (static_cast<ulong>(gid) >= total) return;
    const uint d = gid % p.dim;
    const uint b = (gid / p.dim) / p.seq;
    const ulong mb = static_cast<ulong>(b) * p.mod_stride;
    const float shift = __ldg(mod_all + mb + p.shift_off + d);
    const float scale = __ldg(mod_all + mb + p.scale_off + d);
    y[gid] = fmaf(__ldg(x + gid), 1.0f + scale, shift);
}

TENSA_KERNEL prim_adaln_mod_bwd_dx_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    const float* mod_all,
    float* dx,
    const AdaLnParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.batch) * p.seq * p.dim;
    if (static_cast<ulong>(gid) >= total) return;
    const uint d = gid % p.dim;
    const uint b = (gid / p.dim) / p.seq;
    const ulong mb = static_cast<ulong>(b) * p.mod_stride;
    const float scale = __ldg(mod_all + mb + p.scale_off + d);
    dx[gid] = __ldg(dy + gid) * (1.0f + scale);
}

TENSA_KERNEL prim_adaln_mod_bwd_dmod_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    const float* x,
    float* d_mod_all,
    const AdaLnParams p
) {
    const uint gid = thread_position_in_grid().x;
    const uint total = p.batch * p.dim;
    if (gid >= total) return;
    const uint b = gid / p.dim;
    const uint d = gid % p.dim;
    const ulong base = static_cast<ulong>(b) * p.seq * p.dim + d;
    float a_shift = 0.0f;
    float a_scale = 0.0f;
    for (uint s = 0u; s < p.seq; ++s) {
        const ulong off = base + static_cast<ulong>(s) * p.dim;
        const float g = __ldg(dy + off);
        a_shift += g;
        a_scale = fmaf(g, __ldg(x + off), a_scale);
    }
    const ulong mb = static_cast<ulong>(b) * p.mod_stride;
    d_mod_all[mb + p.shift_off + d] = a_shift;
    d_mod_all[mb + p.scale_off + d] = a_scale;
}

TENSA_KERNEL prim_gate_add_fwd_f32(
    TENSA_GRID_PARAM,
    const float* res,
    const float* x,
    const float* mod_all,
    float* out,
    const AdaLnParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.batch) * p.seq * p.dim;
    if (static_cast<ulong>(gid) >= total) return;
    const uint d = gid % p.dim;
    const uint b = (gid / p.dim) / p.seq;
    const float gate = __ldg(mod_all + static_cast<ulong>(b) * p.mod_stride + p.shift_off + d);
    out[gid] = fmaf(__ldg(x + gid), gate, __ldg(res + gid));
}

TENSA_KERNEL prim_gate_add_bwd_dx_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    const float* mod_all,
    float* dx,
    const AdaLnParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.batch) * p.seq * p.dim;
    if (static_cast<ulong>(gid) >= total) return;
    const uint d = gid % p.dim;
    const uint b = (gid / p.dim) / p.seq;
    const float gate = __ldg(mod_all + static_cast<ulong>(b) * p.mod_stride + p.shift_off + d);
    dx[gid] = __ldg(dy + gid) * gate;
}

TENSA_KERNEL prim_gate_add_bwd_dmod_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    const float* x,
    float* d_mod_all,
    const AdaLnParams p
) {
    const uint gid = thread_position_in_grid().x;
    const uint total = p.batch * p.dim;
    if (gid >= total) return;
    const uint b = gid / p.dim;
    const uint d = gid % p.dim;
    const ulong base = static_cast<ulong>(b) * p.seq * p.dim + d;
    float acc = 0.0f;
    for (uint s = 0u; s < p.seq; ++s) {
        const ulong off = base + static_cast<ulong>(s) * p.dim;
        acc = fmaf(__ldg(dy + off), __ldg(x + off), acc);
    }
    d_mod_all[static_cast<ulong>(b) * p.mod_stride + p.shift_off + d] = acc;
}
