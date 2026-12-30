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

struct RopeBshdParams {
    uint batch;
    uint seq;
    uint heads;
    uint half_dim;
    float sin_sign;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct GroupedConv1dParams {
    uint batch;
    uint seq;
    uint dim;
    uint groups;
    uint g_dim;
    uint kernel_size;
    uint pad;
    uint act_mish;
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

// Multi-tensor foreach AdamW single-kernel update (`clade:DES-539` §2C).
// Collapses N per-parameter launches into 1 dispatch across all contiguous F32 parameters in a
// `ParamGroup`. Each 256-thread block covers 1024 elements (`4 elems/thread`).
struct AdamWForeachEntry {
    ulong param_ptr;
    ulong grad_ptr;
    ulong m_ptr;
    ulong v_ptr;
    uint count;
    uint block_offset;
    uint block_count;
    uint pad0;
};

struct AdamWForeachParams {
    uint num_tensors;
    uint total_blocks;
    float beta1;
    float beta2;
    float one_minus_beta1;
    float one_minus_beta2;
    float inv_bc2;
    float step_size;
    float decay_factor;
    float eps;
    uint pad0;
    uint pad1;
};

TENSA_KERNEL prim_adamw_foreach_f32(
    TENSA_GRID_PARAM,
    const AdamWForeachEntry* entries,
    const AdamWForeachParams p
) {
    const uint bid = blockIdx.x;
    if (bid >= p.total_blocks || p.num_tensors == 0u) return;

    // Binary search for the unique tensor entry owning `bid`.
    uint lo = 0u;
    uint hi = p.num_tensors - 1u;
    while (lo < hi) {
        const uint mid = (lo + hi + 1u) >> 1;
        if (entries[mid].block_offset <= bid) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    const AdamWForeachEntry e = entries[lo];
    const uint local_block = bid - e.block_offset;
    const uint base = (local_block * 256u + threadIdx.x) * 4u;
    if (base >= e.count) return;

    float* param = reinterpret_cast<float*>(e.param_ptr);
    const float* grad = reinterpret_cast<const float*>(e.grad_ptr);
    float* m = reinterpret_cast<float*>(e.m_ptr);
    float* v = reinterpret_cast<float*>(e.v_ptr);

    if (base + 4u <= e.count
        && ((e.param_ptr | e.grad_ptr | e.m_ptr | e.v_ptr) & 15ull) == 0ull) {
        const float4 g4 = __ldg(reinterpret_cast<const float4*>(grad + base));
        const float4 m_old = *reinterpret_cast<const float4*>(m + base);
        const float4 v_old = *reinterpret_cast<const float4*>(v + base);
        const float4 p_old = *reinterpret_cast<const float4*>(param + base);
        const float4 m4 = make_float4(
            fmaf(p.beta1, m_old.x, p.one_minus_beta1 * g4.x),
            fmaf(p.beta1, m_old.y, p.one_minus_beta1 * g4.y),
            fmaf(p.beta1, m_old.z, p.one_minus_beta1 * g4.z),
            fmaf(p.beta1, m_old.w, p.one_minus_beta1 * g4.w)
        );
        const float4 v4 = make_float4(
            fmaf(p.beta2, v_old.x, p.one_minus_beta2 * g4.x * g4.x),
            fmaf(p.beta2, v_old.y, p.one_minus_beta2 * g4.y * g4.y),
            fmaf(p.beta2, v_old.z, p.one_minus_beta2 * g4.z * g4.z),
            fmaf(p.beta2, v_old.w, p.one_minus_beta2 * g4.w * g4.w)
        );
        *reinterpret_cast<float4*>(m + base) = m4;
        *reinterpret_cast<float4*>(v + base) = v4;
        const float4 p4 = make_float4(
            fmaf(p_old.x, p.decay_factor, -p.step_size * (m4.x / (sqrtf(v4.x * p.inv_bc2) + p.eps))),
            fmaf(p_old.y, p.decay_factor, -p.step_size * (m4.y / (sqrtf(v4.y * p.inv_bc2) + p.eps))),
            fmaf(p_old.z, p.decay_factor, -p.step_size * (m4.z / (sqrtf(v4.z * p.inv_bc2) + p.eps))),
            fmaf(p_old.w, p.decay_factor, -p.step_size * (m4.w / (sqrtf(v4.w * p.inv_bc2) + p.eps)))
        );
        *reinterpret_cast<float4*>(param + base) = p4;
        return;
    }

    for (uint i = base; i < min(base + 4u, e.count); ++i) {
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
    const uint sg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint row = blockIdx.x * 4u + sg;
    if (row >= p.rows) return;
    const ulong base = static_cast<ulong>(row) * p.cols;
    const bool has_w = (p.flags & 1u) != 0u;

    float ss = 0.0f;
    for (uint j = lane; j < p.cols; j += 32u) {
        const float v = __ldg(x + base + j);
        ss = fmaf(v, v, ss);
    }
    const float rstd = rsqrtf(tensa_warp_sum_f32(ss) / static_cast<float>(p.cols) + p.eps);
    if (lane == 0u) rstd_out[row] = rstd;

    for (uint j = lane; j < p.cols; j += 32u) {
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
    const uint sg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint row = blockIdx.x * 4u + sg;
    if (row >= p.rows) return;
    const ulong base = static_cast<ulong>(row) * p.cols;
    const float rstd = rstd_in[row];
    const bool has_w = (p.flags & 1u) != 0u;

    float acc = 0.0f;
    for (uint j = lane; j < p.cols; j += 32u) {
        const float g = __ldg(dy + base + j) * (has_w ? __ldg(w + j) : 1.0f);
        acc = fmaf(g, __ldg(x + base + j), acc);
    }
    const float c = (tensa_warp_sum_f32(acc) / static_cast<float>(p.cols)) * rstd * rstd;

    for (uint j = lane; j < p.cols; j += 32u) {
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
    const uint cl = threadIdx.x & 15u;
    const uint rw = threadIdx.x >> 4;
    const uint j = blockIdx.x * 16u + cl;
    float acc = 0.0f;
    if (j < p.cols) {
        for (uint r = rw; r < p.rows; r += 8u) {
            const ulong off = static_cast<ulong>(r) * p.cols + j;
            acc = fmaf(__ldg(dy + off) * __ldg(x + off), rstd_in[r], acc);
        }
    }
    __shared__ float smem[8][16];
    smem[rw][cl] = acc;
    __syncthreads();
    if (rw == 0u && j < p.cols) {
        dw[j] = smem[0][cl] + smem[1][cl] + smem[2][cl] + smem[3][cl]
              + smem[4][cl] + smem[5][cl] + smem[6][cl] + smem[7][cl];
    }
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
    const uint sg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint row = blockIdx.x * 4u + sg;
    if (row >= p.rows) return;
    const ulong base = static_cast<ulong>(row) * p.cols;
    const float inv_cols = 1.0f / static_cast<float>(p.cols);

    float sum = 0.0f;
    for (uint j = lane; j < p.cols; j += 32u) sum += __ldg(x + base + j);
    const float mean = tensa_warp_sum_f32(sum) * inv_cols;

    float var_acc = 0.0f;
    for (uint j = lane; j < p.cols; j += 32u) {
        const float d = __ldg(x + base + j) - mean;
        var_acc = fmaf(d, d, var_acc);
    }
    const float rstd = rsqrtf(tensa_warp_sum_f32(var_acc) * inv_cols + p.eps);
    if (lane == 0u) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;
    for (uint j = lane; j < p.cols; j += 32u) {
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
    const uint sg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint row = blockIdx.x * 4u + sg;
    if (row >= p.rows) return;
    const ulong base = static_cast<ulong>(row) * p.cols;
    const float mean = mean_in[row];
    const float rstd = rstd_in[row];
    const bool has_w = (p.flags & 1u) != 0u;
    const float inv_cols = 1.0f / static_cast<float>(p.cols);

    float a1 = 0.0f;
    float a2 = 0.0f;
    for (uint j = lane; j < p.cols; j += 32u) {
        const float g = __ldg(dy + base + j) * (has_w ? __ldg(w + j) : 1.0f);
        const float xh = (__ldg(x + base + j) - mean) * rstd;
        a1 += g;
        a2 = fmaf(g, xh, a2);
    }
    const float c1 = tensa_warp_sum_f32(a1) * inv_cols;
    const float c2 = tensa_warp_sum_f32(a2) * inv_cols;

    for (uint j = lane; j < p.cols; j += 32u) {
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
    const uint cl = threadIdx.x & 15u;
    const uint rw = threadIdx.x >> 4;
    const uint j = blockIdx.x * 16u + cl;
    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;
    float aw = 0.0f;
    float ab = 0.0f;
    if (j < p.cols) {
        for (uint r = rw; r < p.rows; r += 8u) {
            const ulong off = static_cast<ulong>(r) * p.cols + j;
            const float g = __ldg(dy + off);
            if (has_w) aw = fmaf(g, (__ldg(x + off) - mean_in[r]) * rstd_in[r], aw);
            if (has_b) ab += g;
        }
    }
    __shared__ float smem_w[8][16];
    __shared__ float smem_b[8][16];
    smem_w[rw][cl] = aw;
    smem_b[rw][cl] = ab;
    __syncthreads();
    if (rw == 0u && j < p.cols) {
        if (has_w) {
            dw[j] = smem_w[0][cl] + smem_w[1][cl] + smem_w[2][cl] + smem_w[3][cl]
                  + smem_w[4][cl] + smem_w[5][cl] + smem_w[6][cl] + smem_w[7][cl];
        }
        if (has_b) {
            db[j] = smem_b[0][cl] + smem_b[1][cl] + smem_b[2][cl] + smem_b[3][cl]
                  + smem_b[4][cl] + smem_b[5][cl] + smem_b[6][cl] + smem_b[7][cl];
        }
    }
}

TENSA_KERNEL prim_swiglu_fwd_f32(
    TENSA_GRID_PARAM,
    const float* gate,
    const float* up,
    float* out,
    const SwiGluParams p
) {
    const uint base = thread_position_in_grid().x * 4u;
    if (base >= p.count) return;
    for (uint i = base; i < min(base + 4u, p.count); ++i) {
        const float g = __ldg(gate + i);
        const float sig = (g >= -80.0f) ? (1.0f / (1.0f + expf(-g))) : 0.0f;
        out[i] = (g * sig) * __ldg(up + i);
    }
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
    const uint base = thread_position_in_grid().x * 4u;
    if (base >= p.count) return;
    for (uint i = base; i < min(base + 4u, p.count); ++i) {
        const float d = __ldg(dy + i);
        const float g = __ldg(gate + i);
        const float u = __ldg(up + i);
        const float sig = (g >= -80.0f) ? (1.0f / (1.0f + expf(-g))) : 0.0f;
        dup[i] = d * (g * sig);
        dgate[i] = d * u * sig * fmaf(g, 1.0f - sig, 1.0f);
    }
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
    const uint sg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint qi = blockIdx.x * 4u + sg;
    const uint bh = blockIdx.y;
    if (qi >= p.s_q || bh >= p.batch_heads) return;
    const ulong base = (static_cast<ulong>(bh) * p.s_q + qi) * p.s_kv;
    const uint valid_len = (p.is_causal != 0u) ? min(p.s_kv, qi + 1u) : p.s_kv;

    float lmax = -INFINITY;
    for (uint j = lane; j < valid_len; j += 32u) lmax = fmaxf(lmax, __ldg(src + base + j));
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    const float rmax = lmax;

    float lsum = 0.0f;
    for (uint j = lane; j < valid_len; j += 32u) lsum += expf(__ldg(src + base + j) - rmax);
    const float tot = tensa_warp_sum_f32(lsum);
    const float inv_sum = (tot > 0.0f) ? (1.0f / tot) : 0.0f;

    for (uint j = lane; j < valid_len; j += 32u) {
        dst[base + j] = expf(__ldg(src + base + j) - rmax) * inv_sum;
    }
    for (uint j = valid_len + lane; j < p.s_kv; j += 32u) {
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
    const uint sg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint row = blockIdx.x * 4u + sg;
    if (row >= p.rows) return;
    const ulong base = static_cast<ulong>(row) * p.cols;

    float acc = 0.0f;
    for (uint j = lane; j < p.cols; j += 32u) acc = fmaf(__ldg(dp + base + j), __ldg(probs + base + j), acc);
    const float dot = tensa_warp_sum_f32(acc);

    for (uint j = lane; j < p.cols; j += 32u) {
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
    if (p._pad0 != 0u) {
        const uint dim4 = p.dim >> 2;
        const ulong total4 = static_cast<ulong>(p.batch) * p.seq * dim4;
        if (static_cast<ulong>(gid) >= total4) return;
        const uint d4 = gid % dim4;
        const uint b = (gid / dim4) / p.seq;
        const ulong mb = static_cast<ulong>(b) * p.mod_stride;
        const uint d_base = d4 << 2;
        const ulong g_base = static_cast<ulong>(gid) << 2;
        for (uint i = 0u; i < 4u; ++i) {
            const float shift = __ldg(mod_all + mb + p.shift_off + d_base + i);
            const float scale = __ldg(mod_all + mb + p.scale_off + d_base + i);
            y[g_base + i] = fmaf(__ldg(x + g_base + i), 1.0f + scale, shift);
        }
        return;
    }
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
    if (p._pad0 != 0u) {
        const uint dim4 = p.dim >> 2;
        const ulong total4 = static_cast<ulong>(p.batch) * p.seq * dim4;
        if (static_cast<ulong>(gid) >= total4) return;
        const uint d4 = gid % dim4;
        const uint b = (gid / dim4) / p.seq;
        const ulong mb = static_cast<ulong>(b) * p.mod_stride;
        const uint d_base = d4 << 2;
        const ulong g_base = static_cast<ulong>(gid) << 2;
        for (uint i = 0u; i < 4u; ++i) {
            const float scale = __ldg(mod_all + mb + p.scale_off + d_base + i);
            dx[g_base + i] = __ldg(dy + g_base + i) * (1.0f + scale);
        }
        return;
    }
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
    const uint cl = threadIdx.x & 15u;
    const uint sw = threadIdx.x >> 4;
    const uint d = blockIdx.x * 16u + cl;
    const uint b = blockIdx.y;
    float a_shift = 0.0f;
    float a_scale = 0.0f;
    if (b < p.batch && d < p.dim) {
        const ulong base = static_cast<ulong>(b) * p.seq * p.dim + d;
        for (uint s = sw; s < p.seq; s += 8u) {
            const ulong off = base + static_cast<ulong>(s) * p.dim;
            const float g = __ldg(dy + off);
            a_shift += g;
            a_scale = fmaf(g, __ldg(x + off), a_scale);
        }
    }
    __shared__ float sm_sh[8][16];
    __shared__ float sm_sc[8][16];
    sm_sh[sw][cl] = a_shift;
    sm_sc[sw][cl] = a_scale;
    __syncthreads();
    if (sw == 0u && b < p.batch && d < p.dim) {
        const ulong mb = static_cast<ulong>(b) * p.mod_stride;
        d_mod_all[mb + p.shift_off + d] =
            sm_sh[0][cl] + sm_sh[1][cl] + sm_sh[2][cl] + sm_sh[3][cl]
          + sm_sh[4][cl] + sm_sh[5][cl] + sm_sh[6][cl] + sm_sh[7][cl];
        d_mod_all[mb + p.scale_off + d] =
            sm_sc[0][cl] + sm_sc[1][cl] + sm_sc[2][cl] + sm_sc[3][cl]
          + sm_sc[4][cl] + sm_sc[5][cl] + sm_sc[6][cl] + sm_sc[7][cl];
    }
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
    if (p._pad0 != 0u) {
        const uint dim4 = p.dim >> 2;
        const ulong total4 = static_cast<ulong>(p.batch) * p.seq * dim4;
        if (static_cast<ulong>(gid) >= total4) return;
        const uint d4 = gid % dim4;
        const uint b = (gid / dim4) / p.seq;
        const ulong mb = static_cast<ulong>(b) * p.mod_stride + p.shift_off + (d4 << 2);
        const ulong g_base = static_cast<ulong>(gid) << 2;
        for (uint i = 0u; i < 4u; ++i) {
            const float gate = __ldg(mod_all + mb + i);
            out[g_base + i] = fmaf(__ldg(x + g_base + i), gate, __ldg(res + g_base + i));
        }
        return;
    }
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
    if (p._pad0 != 0u) {
        const uint dim4 = p.dim >> 2;
        const ulong total4 = static_cast<ulong>(p.batch) * p.seq * dim4;
        if (static_cast<ulong>(gid) >= total4) return;
        const uint d4 = gid % dim4;
        const uint b = (gid / dim4) / p.seq;
        const ulong mb = static_cast<ulong>(b) * p.mod_stride + p.shift_off + (d4 << 2);
        const ulong g_base = static_cast<ulong>(gid) << 2;
        for (uint i = 0u; i < 4u; ++i) {
            const float gate = __ldg(mod_all + mb + i);
            dx[g_base + i] = __ldg(dy + g_base + i) * gate;
        }
        return;
    }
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
    const uint cl = threadIdx.x & 15u;
    const uint sw = threadIdx.x >> 4;
    const uint d = blockIdx.x * 16u + cl;
    const uint b = blockIdx.y;
    float acc = 0.0f;
    if (b < p.batch && d < p.dim) {
        const ulong base = static_cast<ulong>(b) * p.seq * p.dim + d;
        for (uint s = sw; s < p.seq; s += 8u) {
            const ulong off = base + static_cast<ulong>(s) * p.dim;
            acc = fmaf(__ldg(dy + off), __ldg(x + off), acc);
        }
    }
    __shared__ float sm[8][16];
    sm[sw][cl] = acc;
    __syncthreads();
    if (sw == 0u && b < p.batch && d < p.dim) {
        d_mod_all[static_cast<ulong>(b) * p.mod_stride + p.shift_off + d] =
            sm[0][cl] + sm[1][cl] + sm[2][cl] + sm[3][cl]
          + sm[4][cl] + sm[5][cl] + sm[6][cl] + sm[7][cl];
    }
}

TENSA_KERNEL prim_rope_interleaved_bshd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* cos_tbl,
    const float* sin_tbl,
    float* y,
    const RopeBshdParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total_pairs = static_cast<ulong>(p.batch) * p.seq * p.heads * p.half_dim;
    if (static_cast<ulong>(gid) >= total_pairs) return;
    const uint k = gid % p.half_dim;
    const uint t = gid / p.half_dim;
    const uint s = (t / p.heads) % p.seq;
    const ulong cs_off = static_cast<ulong>(s) * p.half_dim + k;
    const float c = __ldg(cos_tbl + cs_off);
    const float sv = __ldg(sin_tbl + cs_off) * p.sin_sign;
    const ulong x_off = static_cast<ulong>(gid) << 1;
    const float x0 = __ldg(x + x_off);
    const float x1 = __ldg(x + x_off + 1u);
    y[x_off] = fmaf(-x1, sv, x0 * c);
    y[x_off + 1u] = fmaf(x0, sv, x1 * c);
}

TENSA_KERNEL prim_rope_half_split_bshd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* cos_tbl,
    const float* sin_tbl,
    float* y,
    const RopeBshdParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total_pairs = static_cast<ulong>(p.batch) * p.seq * p.heads * p.half_dim;
    if (static_cast<ulong>(gid) >= total_pairs) return;
    const uint k = gid % p.half_dim;
    const uint t = gid / p.half_dim;
    const uint s = (t / p.heads) % p.seq;
    const ulong cs_off = static_cast<ulong>(s) * p.half_dim + k;
    const float c = __ldg(cos_tbl + cs_off);
    const float sv = __ldg(sin_tbl + cs_off) * p.sin_sign;
    const ulong head_base = static_cast<ulong>(t) * (static_cast<ulong>(p.half_dim) << 1);
    const ulong off0 = head_base + k;
    const ulong off1 = off0 + p.half_dim;
    const float x0 = __ldg(x + off0);
    const float x1 = __ldg(x + off1);
    y[off0] = fmaf(-x1, sv, x0 * c);
    y[off1] = fmaf(x0, sv, x1 * c);
}

TENSA_KERNEL prim_grouped_conv1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    const GroupedConv1dParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.batch) * p.seq * p.dim;
    if (static_cast<ulong>(gid) >= total) return;
    const uint out_c = gid % p.dim;
    const uint bt = gid / p.dim;
    const uint t = bt % p.seq;
    const uint b = bt / p.seq;
    const uint grp = out_c / p.g_dim;
    const uint c_base = grp * p.g_dim;

    const float* x_batch = x + static_cast<ulong>(b) * p.seq * p.dim + c_base;
    const float* w_out = w + static_cast<ulong>(out_c) * p.kernel_size * p.g_dim;

    float acc = __ldg(bias + out_c);
    for (uint k = 0u; k < p.kernel_size; ++k) {
        const int tin = static_cast<int>(t) + static_cast<int>(k) - static_cast<int>(p.pad);
        if (tin < 0 || static_cast<uint>(tin) >= p.seq) continue;
        const float* xk = x_batch + static_cast<ulong>(tin) * p.dim;
        const float* wk = w_out + static_cast<ulong>(k) * p.g_dim;
        for (uint i = 0u; i < p.g_dim; ++i) {
            acc = fmaf(__ldg(xk + i), __ldg(wk + i), acc);
        }
    }
    if (p.act_mish != 0u) {
        const float sp = fminf(fmaxf(acc, 0.0f) + logf(1.0f + expf(-fabsf(acc))), 20.0f);
        acc = acc * tanhf(sp);
    }
    y[gid] = acc;
}

// ============================================================================
// SM80+ Tensor Core Zero-Transpose [B, S, H, D] FlashAttention-2 (Fwd + Bwd)
// (`clade:DES-539` #1B: D in {32, 64, 128}, Causal + GQA + Non-Multiple S)
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

template <uint MAX_D, uint BK, bool INPUT_BF16>
__device__ __forceinline__ void prim_sdpa_bshd_tc_fwd_impl(
    const void* q_ptr,
    const void* k_ptr,
    const void* v_ptr,
    float* out,
    float* lse_out,
    const SdpaParams p,
    const uint3 tgid
) {
    constexpr uint BQ = 64u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint N_TILES = BK / 8u;
    constexpr uint K_STEPS = BK / 16u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;

    const uint q_start = tgid.x * BQ;
    const uint bh = tgid.y;
    if (q_start >= p.s_q || bh >= p.batch * p.h_q) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;

    const uint b = bh / p.h_q;
    const uint h = bh - b * p.h_q;
    const uint gqa = p.h_q / p.h_kv;
    const uint kv_h = h / gqa;
    const uint hd = p.d;
    const ulong q_row_stride = static_cast<ulong>(p.h_q) * hd;
    const ulong kv_row_stride = static_cast<ulong>(p.h_kv) * hd;
    const ulong q_batch = static_cast<ulong>(b) * p.s_q * q_row_stride + static_cast<ulong>(h) * hd;
    const ulong kv_batch = static_cast<ulong>(b) * p.s_kv * kv_row_stride + static_cast<ulong>(kv_h) * hd;
    const float scale_log2e = p.scale * LOG2E;

    const uint wq_base = q_start + warp_id * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;

    uint q_frag[K_D_STEPS][4];
    auto load_q2 = [&](uint gr, uint d) -> uint {
        if (gr >= p.s_q) return 0u;
        if constexpr (INPUT_BF16) {
            const bf16_t* row = reinterpret_cast<const bf16_t*>(q_ptr) + q_batch + static_cast<ulong>(gr) * q_row_stride;
            const ushort lo = (d < hd) ? __ldg(row + d) : 0u;
            const ushort hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0u;
            return tensa_pack_bf16x2(lo, hi);
        } else {
            const float* row = reinterpret_cast<const float*>(q_ptr) + q_batch + static_cast<ulong>(gr) * q_row_stride;
            const float lo = (d < hd) ? __ldg(row + d) : 0.0f;
            const float hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0.0f;
            return tensa_f32x2_to_bf16x2(lo, hi);
        }
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        q_frag[dk][0] = load_q2(gr0, d0);
        q_frag[dk][1] = load_q2(gr1, d0);
        q_frag[dk][2] = load_q2(gr0, d1);
        q_frag[dk][3] = load_q2(gr1, d1);
    }

    __shared__ __align__(16) ushort sK[BK * D_PAD];
    __shared__ __align__(16) ushort sV[BK * D_PAD];

    float o_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const uint k_limit = (p.is_causal != 0u) ? min(p.s_kv, q_start + BQ) : p.s_kv;
    const uint d4_max = MAX_D >> 2;
    const uint hd4 = hd >> 2;
    const bool vec4_f32 = (!INPUT_BF16) && ((hd & 3u) == 0u) && ((kv_row_stride & 3ull) == 0ull)
        && ((reinterpret_cast<size_t>(reinterpret_cast<const float*>(k_ptr) + kv_batch) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(reinterpret_cast<const float*>(v_ptr) + kv_batch) & 15u) == 0u);

    for (uint k0 = 0u; k0 < k_limit; k0 += BK) {
        if constexpr (INPUT_BF16) {
            const bf16_t* kb = reinterpret_cast<const bf16_t*>(k_ptr) + kv_batch;
            const bf16_t* vb = reinterpret_cast<const bf16_t*>(v_ptr) + kv_batch;
            for (uint idx = tid; idx < BK * MAX_D; idx += 128u) {
                const uint lk = idx / MAX_D;
                const uint ld = idx - lk * MAX_D;
                const uint gk = k0 + lk;
                const bool valid = (gk < p.s_kv && ld < hd);
                const ulong off = static_cast<ulong>(gk) * kv_row_stride + ld;
                sK[lk * D_PAD + ld] = valid ? __ldg(kb + off) : 0u;
                sV[lk * D_PAD + ld] = valid ? __ldg(vb + off) : 0u;
            }
        } else if (vec4_f32) {
            const float* kb = reinterpret_cast<const float*>(k_ptr) + kv_batch;
            const float* vb = reinterpret_cast<const float*>(v_ptr) + kv_batch;
            for (uint idx = tid; idx < BK * d4_max; idx += 128u) {
                const uint lk = idx / d4_max;
                const uint ld4 = idx - lk * d4_max;
                const uint gk = k0 + lk;
                uint2 kp = make_uint2(0u, 0u);
                uint2 vp = make_uint2(0u, 0u);
                if (gk < p.s_kv && ld4 < hd4) {
                    const ulong off = static_cast<ulong>(gk) * kv_row_stride + (ld4 << 2);
                    const float4 kv = __ldg(reinterpret_cast<const float4*>(kb + off));
                    const float4 vv = __ldg(reinterpret_cast<const float4*>(vb + off));
                    kp.x = tensa_f32x2_to_bf16x2(kv.x, kv.y);
                    kp.y = tensa_f32x2_to_bf16x2(kv.z, kv.w);
                    vp.x = tensa_f32x2_to_bf16x2(vv.x, vv.y);
                    vp.y = tensa_f32x2_to_bf16x2(vv.z, vv.w);
                }
                const uint soff = lk * D_PAD + (ld4 << 2);
                *reinterpret_cast<uint2*>(sK + soff) = kp;
                *reinterpret_cast<uint2*>(sV + soff) = vp;
            }
        } else {
            const float* kb = reinterpret_cast<const float*>(k_ptr) + kv_batch;
            const float* vb = reinterpret_cast<const float*>(v_ptr) + kv_batch;
            for (uint idx = tid; idx < BK * MAX_D; idx += 128u) {
                const uint lk = idx / MAX_D;
                const uint ld = idx - lk * MAX_D;
                const uint gk = k0 + lk;
                const bool valid = (gk < p.s_kv && ld < hd);
                const ulong off = static_cast<ulong>(gk) * kv_row_stride + ld;
                sK[lk * D_PAD + ld] = valid ? f32_to_bf16(__ldg(kb + off)) : 0u;
                sV[lk * D_PAD + ld] = valid ? f32_to_bf16(__ldg(vb + off)) : 0u;
            }
        }
        __syncthreads();

        float s_acc[N_TILES][4];
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
        }
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                uint bf[2];
                tensa_ldmatrix_x2(bf, sK + (ni * 8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(s_acc[ni], q_frag[dk], bf, s_acc[ni]);
            }
        }

        const bool causal_tile = (p.is_causal != 0u) && (k0 + BK > q_start);
        float m0_blk = -INFINITY;
        float m1_blk = -INFINITY;
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            const uint c0 = k0 + ni * 8u + tid4 * 2u;
            const uint c1 = c0 + 1u;
            const bool ok00 = (c0 < p.s_kv) && (!causal_tile || c0 <= gr0);
            const bool ok01 = (c1 < p.s_kv) && (!causal_tile || c1 <= gr0);
            const bool ok10 = (c0 < p.s_kv) && (!causal_tile || c0 <= gr1);
            const bool ok11 = (c1 < p.s_kv) && (!causal_tile || c1 <= gr1);
            s_acc[ni][0] = ok00 ? (s_acc[ni][0] * scale_log2e) : -INFINITY;
            s_acc[ni][1] = ok01 ? (s_acc[ni][1] * scale_log2e) : -INFINITY;
            s_acc[ni][2] = ok10 ? (s_acc[ni][2] * scale_log2e) : -INFINITY;
            s_acc[ni][3] = ok11 ? (s_acc[ni][3] * scale_log2e) : -INFINITY;
            m0_blk = fmaxf(m0_blk, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            m1_blk = fmaxf(m1_blk, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 1));
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 2));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 1));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 2));

        const float m0_new = fmaxf(m0, m0_blk);
        const float m1_new = fmaxf(m1, m1_blk);
        const float alpha0 = (m0 > -INFINITY && m0_new > -INFINITY) ? tensa_exp2f(m0 - m0_new) : 0.0f;
        const float alpha1 = (m1 > -INFINITY && m1_new > -INFINITY) ? tensa_exp2f(m1 - m1_new) : 0.0f;
        if (k0 > 0u && (alpha0 < 1.0f || alpha1 < 1.0f)) {
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1;
                o_acc[nt][3] *= alpha1;
            }
        }
        l0 *= alpha0;
        l1 *= alpha1;

        uint p_frag[K_STEPS][4];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint n0 = kt * 2u;
            const uint n1 = n0 + 1u;
            const float p00 = (m0_new > -INFINITY && s_acc[n0][0] > -INFINITY) ? tensa_exp2f(s_acc[n0][0] - m0_new) : 0.0f;
            const float p01 = (m0_new > -INFINITY && s_acc[n0][1] > -INFINITY) ? tensa_exp2f(s_acc[n0][1] - m0_new) : 0.0f;
            const float p10 = (m1_new > -INFINITY && s_acc[n0][2] > -INFINITY) ? tensa_exp2f(s_acc[n0][2] - m1_new) : 0.0f;
            const float p11 = (m1_new > -INFINITY && s_acc[n0][3] > -INFINITY) ? tensa_exp2f(s_acc[n0][3] - m1_new) : 0.0f;
            const float q00 = (m0_new > -INFINITY && s_acc[n1][0] > -INFINITY) ? tensa_exp2f(s_acc[n1][0] - m0_new) : 0.0f;
            const float q01 = (m0_new > -INFINITY && s_acc[n1][1] > -INFINITY) ? tensa_exp2f(s_acc[n1][1] - m0_new) : 0.0f;
            const float q10 = (m1_new > -INFINITY && s_acc[n1][2] > -INFINITY) ? tensa_exp2f(s_acc[n1][2] - m1_new) : 0.0f;
            const float q11 = (m1_new > -INFINITY && s_acc[n1][3] > -INFINITY) ? tensa_exp2f(s_acc[n1][3] - m1_new) : 0.0f;
            sum0 += (p00 + p01) + (q00 + q01);
            sum1 += (p10 + p11) + (q10 + q11);
            p_frag[kt][0] = tensa_f32x2_to_bf16x2(p00, p01);
            p_frag[kt][1] = tensa_f32x2_to_bf16x2(p10, p11);
            p_frag[kt][2] = tensa_f32x2_to_bf16x2(q00, q01);
            p_frag[kt][3] = tensa_f32x2_to_bf16x2(q10, q11);
        }
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 1);
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 2);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 1);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 2);
        m0 = m0_new;
        m1 = m1_new;
        l0 += sum0;
        l1 += sum1;

#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint v_row = kt * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                uint bf[2];
                tensa_ldmatrix_x2_trans(bf, sV + v_row * D_PAD + nt * 8u);
                tensa_mma_m16n8k16_bf16(o_acc[nt], p_frag[kt], bf, o_acc[nt]);
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (tid4 == 0u) {
        const ulong stat_b = static_cast<ulong>(bh) * p.s_q;
        if (gr0 < p.s_q) lse_out[stat_b + gr0] = (l0 > 0.0f) ? (m0 * LN2 + logf(l0)) : -INFINITY;
        if (gr1 < p.s_q) lse_out[stat_b + gr1] = (l1 > 0.0f) ? (m1 * LN2 + logf(l1)) : -INFINITY;
    }
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < p.s_q) {
            float* dst = out + q_batch + static_cast<ulong>(gr0) * q_row_stride;
            if (gd0 < hd) dst[gd0] = o_acc[nt][0] * inv0;
            if (gd1 < hd) dst[gd1] = o_acc[nt][1] * inv0;
        }
        if (gr1 < p.s_q) {
            float* dst = out + q_batch + static_cast<ulong>(gr1) * q_row_stride;
            if (gd0 < hd) dst[gd0] = o_acc[nt][2] * inv1;
            if (gd1 < hd) dst[gd1] = o_acc[nt][3] * inv1;
        }
    }
}

template <uint MAX_D>
__device__ __forceinline__ void prim_sdpa_bshd_tc_bwd_dq_impl(
    const float* q,
    const float* k,
    const float* v,
    const float* out,
    const float* dout,
    const float* lse_in,
    float* dq,
    float* delta_out,
    const SdpaParams p,
    const uint3 tgid
) {
    constexpr uint BQ = 64u;
    constexpr uint BK = 32u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint N_TILES = BK / 8u;
    constexpr uint K_STEPS = BK / 16u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint q_start = tgid.x * BQ;
    const uint bh = tgid.y;
    if (q_start >= p.s_q || bh >= p.batch * p.h_q) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;

    const uint b = bh / p.h_q;
    const uint h = bh - b * p.h_q;
    const uint gqa = p.h_q / p.h_kv;
    const uint kv_h = h / gqa;
    const uint hd = p.d;
    const ulong q_row_stride = static_cast<ulong>(p.h_q) * hd;
    const ulong kv_row_stride = static_cast<ulong>(p.h_kv) * hd;
    const ulong q_batch = static_cast<ulong>(b) * p.s_q * q_row_stride + static_cast<ulong>(h) * hd;
    const ulong kv_batch = static_cast<ulong>(b) * p.s_kv * kv_row_stride + static_cast<ulong>(kv_h) * hd;
    const ulong stat_base = static_cast<ulong>(bh) * p.s_q;
    const float scale_log2e = p.scale * LOG2E;

    const uint wq_base = q_start + warp_id * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;

    uint q_frag[K_D_STEPS][4];
    uint do_frag[K_D_STEPS][4];
    float del0 = 0.0f;
    float del1 = 0.0f;
    auto load_f32 = [&](const float* base, uint gr, uint d) -> float {
        if (gr >= p.s_q || d >= hd) return 0.0f;
        return __ldg(base + q_batch + static_cast<ulong>(gr) * q_row_stride + d);
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        q_frag[dk][0] = tensa_f32x2_to_bf16x2(load_f32(q, gr0, d0), load_f32(q, gr0, d0 + 1u));
        q_frag[dk][1] = tensa_f32x2_to_bf16x2(load_f32(q, gr1, d0), load_f32(q, gr1, d0 + 1u));
        q_frag[dk][2] = tensa_f32x2_to_bf16x2(load_f32(q, gr0, d1), load_f32(q, gr0, d1 + 1u));
        q_frag[dk][3] = tensa_f32x2_to_bf16x2(load_f32(q, gr1, d1), load_f32(q, gr1, d1 + 1u));

        const float g00 = load_f32(dout, gr0, d0);
        const float g01 = load_f32(dout, gr0, d0 + 1u);
        const float g10 = load_f32(dout, gr1, d0);
        const float g11 = load_f32(dout, gr1, d0 + 1u);
        const float h00 = load_f32(dout, gr0, d1);
        const float h01 = load_f32(dout, gr0, d1 + 1u);
        const float h10 = load_f32(dout, gr1, d1);
        const float h11 = load_f32(dout, gr1, d1 + 1u);
        do_frag[dk][0] = tensa_f32x2_to_bf16x2(g00, g01);
        do_frag[dk][1] = tensa_f32x2_to_bf16x2(g10, g11);
        do_frag[dk][2] = tensa_f32x2_to_bf16x2(h00, h01);
        do_frag[dk][3] = tensa_f32x2_to_bf16x2(h10, h11);

        del0 = fmaf(load_f32(out, gr0, d0), g00, del0);
        del0 = fmaf(load_f32(out, gr0, d0 + 1u), g01, del0);
        del0 = fmaf(load_f32(out, gr0, d1), h00, del0);
        del0 = fmaf(load_f32(out, gr0, d1 + 1u), h01, del0);
        del1 = fmaf(load_f32(out, gr1, d0), g10, del1);
        del1 = fmaf(load_f32(out, gr1, d0 + 1u), g11, del1);
        del1 = fmaf(load_f32(out, gr1, d1), h10, del1);
        del1 = fmaf(load_f32(out, gr1, d1 + 1u), h11, del1);
    }
    del0 += __shfl_xor_sync(TENSA_FULL_MASK, del0, 1);
    del0 += __shfl_xor_sync(TENSA_FULL_MASK, del0, 2);
    del1 += __shfl_xor_sync(TENSA_FULL_MASK, del1, 1);
    del1 += __shfl_xor_sync(TENSA_FULL_MASK, del1, 2);
    if (tid4 == 0u) {
        if (gr0 < p.s_q) delta_out[stat_base + gr0] = del0;
        if (gr1 < p.s_q) delta_out[stat_base + gr1] = del1;
    }

    const float lse0_log2 = (gr0 < p.s_q) ? (__ldg(lse_in + stat_base + gr0) * LOG2E) : INFINITY;
    const float lse1_log2 = (gr1 < p.s_q) ? (__ldg(lse_in + stat_base + gr1) * LOG2E) : INFINITY;

    __shared__ __align__(16) ushort sK[BK * D_PAD];
    __shared__ __align__(16) ushort sV[BK * D_PAD];

    float dq_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        dq_acc[nt][0] = 0.0f; dq_acc[nt][1] = 0.0f; dq_acc[nt][2] = 0.0f; dq_acc[nt][3] = 0.0f;
    }

    const uint k_limit = (p.is_causal != 0u) ? min(p.s_kv, q_start + BQ) : p.s_kv;
    const uint d4_max = MAX_D >> 2;
    const uint hd4 = hd >> 2;
    const bool vec4_f32 = ((hd & 3u) == 0u) && ((kv_row_stride & 3ull) == 0ull)
        && ((reinterpret_cast<size_t>(k + kv_batch) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(v + kv_batch) & 15u) == 0u);

    for (uint k0 = 0u; k0 < k_limit; k0 += BK) {
        if (vec4_f32) {
            for (uint idx = tid; idx < BK * d4_max; idx += 128u) {
                const uint lk = idx / d4_max;
                const uint ld4 = idx - lk * d4_max;
                const uint gk = k0 + lk;
                uint2 kp = make_uint2(0u, 0u);
                uint2 vp = make_uint2(0u, 0u);
                if (gk < p.s_kv && ld4 < hd4) {
                    const ulong off = kv_batch + static_cast<ulong>(gk) * kv_row_stride + (ld4 << 2);
                    const float4 kv = __ldg(reinterpret_cast<const float4*>(k + off));
                    const float4 vv = __ldg(reinterpret_cast<const float4*>(v + off));
                    kp.x = tensa_f32x2_to_bf16x2(kv.x, kv.y);
                    kp.y = tensa_f32x2_to_bf16x2(kv.z, kv.w);
                    vp.x = tensa_f32x2_to_bf16x2(vv.x, vv.y);
                    vp.y = tensa_f32x2_to_bf16x2(vv.z, vv.w);
                }
                const uint soff = lk * D_PAD + (ld4 << 2);
                *reinterpret_cast<uint2*>(sK + soff) = kp;
                *reinterpret_cast<uint2*>(sV + soff) = vp;
            }
        } else {
            for (uint idx = tid; idx < BK * MAX_D; idx += 128u) {
                const uint lk = idx / MAX_D;
                const uint ld = idx - lk * MAX_D;
                const uint gk = k0 + lk;
                const bool valid = (gk < p.s_kv && ld < hd);
                const ulong off = kv_batch + static_cast<ulong>(gk) * kv_row_stride + ld;
                sK[lk * D_PAD + ld] = valid ? f32_to_bf16(__ldg(k + off)) : 0u;
                sV[lk * D_PAD + ld] = valid ? f32_to_bf16(__ldg(v + off)) : 0u;
            }
        }
        __syncthreads();

        float s_acc[N_TILES][4];
        float dp_acc[N_TILES][4];
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
            dp_acc[ni][0] = 0.0f; dp_acc[ni][1] = 0.0f; dp_acc[ni][2] = 0.0f; dp_acc[ni][3] = 0.0f;
        }
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                uint kb[2];
                tensa_ldmatrix_x2(kb, sK + (ni * 8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(s_acc[ni], q_frag[dk], kb, s_acc[ni]);
                uint vb[2];
                tensa_ldmatrix_x2(vb, sV + (ni * 8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(dp_acc[ni], do_frag[dk], vb, dp_acc[ni]);
            }
        }

        const bool causal_tile = (p.is_causal != 0u) && (k0 + BK > q_start);
        uint ds_frag[K_STEPS][4];
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint n0 = kt * 2u;
            const uint n1 = n0 + 1u;
            const uint c00 = k0 + n0 * 8u + tid4 * 2u;
            const uint c01 = c00 + 1u;
            const uint c10 = k0 + n1 * 8u + tid4 * 2u;
            const uint c11 = c10 + 1u;
            const float p00 = (c00 < p.s_kv && gr0 < p.s_q && (!causal_tile || c00 <= gr0)) ? tensa_exp2f(s_acc[n0][0] * scale_log2e - lse0_log2) : 0.0f;
            const float p01 = (c01 < p.s_kv && gr0 < p.s_q && (!causal_tile || c01 <= gr0)) ? tensa_exp2f(s_acc[n0][1] * scale_log2e - lse0_log2) : 0.0f;
            const float p10 = (c00 < p.s_kv && gr1 < p.s_q && (!causal_tile || c00 <= gr1)) ? tensa_exp2f(s_acc[n0][2] * scale_log2e - lse1_log2) : 0.0f;
            const float p11 = (c01 < p.s_kv && gr1 < p.s_q && (!causal_tile || c01 <= gr1)) ? tensa_exp2f(s_acc[n0][3] * scale_log2e - lse1_log2) : 0.0f;
            const float q00 = (c10 < p.s_kv && gr0 < p.s_q && (!causal_tile || c10 <= gr0)) ? tensa_exp2f(s_acc[n1][0] * scale_log2e - lse0_log2) : 0.0f;
            const float q01 = (c11 < p.s_kv && gr0 < p.s_q && (!causal_tile || c11 <= gr0)) ? tensa_exp2f(s_acc[n1][1] * scale_log2e - lse0_log2) : 0.0f;
            const float q10 = (c10 < p.s_kv && gr1 < p.s_q && (!causal_tile || c10 <= gr1)) ? tensa_exp2f(s_acc[n1][2] * scale_log2e - lse1_log2) : 0.0f;
            const float q11 = (c11 < p.s_kv && gr1 < p.s_q && (!causal_tile || c11 <= gr1)) ? tensa_exp2f(s_acc[n1][3] * scale_log2e - lse1_log2) : 0.0f;
            ds_frag[kt][0] = tensa_f32x2_to_bf16x2(p00 * (dp_acc[n0][0] - del0), p01 * (dp_acc[n0][1] - del0));
            ds_frag[kt][1] = tensa_f32x2_to_bf16x2(p10 * (dp_acc[n0][2] - del1), p11 * (dp_acc[n0][3] - del1));
            ds_frag[kt][2] = tensa_f32x2_to_bf16x2(q00 * (dp_acc[n1][0] - del0), q01 * (dp_acc[n1][1] - del0));
            ds_frag[kt][3] = tensa_f32x2_to_bf16x2(q10 * (dp_acc[n1][2] - del1), q11 * (dp_acc[n1][3] - del1));
        }

#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint k_row = kt * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                uint bf[2];
                tensa_ldmatrix_x2_trans(bf, sK + k_row * D_PAD + nt * 8u);
                tensa_mma_m16n8k16_bf16(dq_acc[nt], ds_frag[kt], bf, dq_acc[nt]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < p.s_q) {
            float* dst = dq + q_batch + static_cast<ulong>(gr0) * q_row_stride;
            if (gd0 < hd) dst[gd0] = dq_acc[nt][0] * p.scale;
            if (gd1 < hd) dst[gd1] = dq_acc[nt][1] * p.scale;
        }
        if (gr1 < p.s_q) {
            float* dst = dq + q_batch + static_cast<ulong>(gr1) * q_row_stride;
            if (gd0 < hd) dst[gd0] = dq_acc[nt][2] * p.scale;
            if (gd1 < hd) dst[gd1] = dq_acc[nt][3] * p.scale;
        }
    }
}

template <uint MAX_D, uint BQ>
__device__ __forceinline__ void prim_sdpa_bshd_tc_bwd_dkv_impl(
    const float* q,
    const float* k,
    const float* v,
    const float* dout,
    const float* lse,
    const float* delta,
    float* dk,
    float* dv,
    const SdpaParams p,
    const uint3 tgid
) {
    constexpr uint BK = 64u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint N_TILES = BQ / 8u;
    constexpr uint K_STEPS = BQ / 16u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint k_start = tgid.x * BK;
    const uint bh_kv = tgid.y;
    if (k_start >= p.s_kv || bh_kv >= p.batch * p.h_kv) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint group_id = warp_id >> 1;   // 0..3 -> 16 KV rows per warp pair
    const uint role = warp_id & 1u;       // 0 = K/dK, 1 = V/dV
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;

    const uint b = bh_kv / p.h_kv;
    const uint kv_h = bh_kv - b * p.h_kv;
    const uint gqa = p.h_q / p.h_kv;
    const uint hd = p.d;
    const ulong q_row_stride = static_cast<ulong>(p.h_q) * hd;
    const ulong kv_row_stride = static_cast<ulong>(p.h_kv) * hd;
    const ulong kv_batch = static_cast<ulong>(b) * p.s_kv * kv_row_stride + static_cast<ulong>(kv_h) * hd;
    const float scale_log2e = p.scale * LOG2E;

    const uint wk_base = k_start + group_id * 16u;
    const uint gk0 = wk_base + gid;
    const uint gk1 = gk0 + 8u;

    const float* kv_src = (role == 0u) ? (k + kv_batch) : (v + kv_batch);
    uint kv_frag[K_D_STEPS][4];
    auto load_kv2 = [&](uint gk, uint d) -> uint {
        if (gk >= p.s_kv) return 0u;
        const float* row = kv_src + static_cast<ulong>(gk) * kv_row_stride;
        const float lo = (d < hd) ? __ldg(row + d) : 0.0f;
        const float hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0.0f;
        return tensa_f32x2_to_bf16x2(lo, hi);
    };
#pragma unroll
    for (uint dk_i = 0u; dk_i < K_D_STEPS; ++dk_i) {
        const uint d0 = dk_i * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        kv_frag[dk_i][0] = load_kv2(gk0, d0);
        kv_frag[dk_i][1] = load_kv2(gk1, d0);
        kv_frag[dk_i][2] = load_kv2(gk0, d1);
        kv_frag[dk_i][3] = load_kv2(gk1, d1);
    }

    __shared__ __align__(16) ushort sQ[BQ * D_PAD];
    __shared__ __align__(16) ushort sDO[BQ * D_PAD];
    __shared__ __align__(16) float sLSE[BQ];
    __shared__ __align__(16) float sDEL[BQ];
    __shared__ __align__(16) uint sPT[4][K_STEPS][4][32];

    float out_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        out_acc[nt][0] = 0.0f; out_acc[nt][1] = 0.0f; out_acc[nt][2] = 0.0f; out_acc[nt][3] = 0.0f;
    }

    const uint q_begin = (p.is_causal != 0u) ? ((k_start / BQ) * BQ) : 0u;
    const uint d4_max = MAX_D >> 2;
    const uint hd4 = hd >> 2;

    for (uint g = 0u; g < gqa; ++g) {
        const uint q_h = kv_h * gqa + g;
        const ulong q_batch = static_cast<ulong>(b) * p.s_q * q_row_stride + static_cast<ulong>(q_h) * hd;
        const ulong stat_base = (static_cast<ulong>(b) * p.h_q + q_h) * p.s_q;
        const bool vec4_q = ((hd & 3u) == 0u) && ((q_row_stride & 3ull) == 0ull)
            && ((reinterpret_cast<size_t>(q + q_batch) & 15u) == 0u)
            && ((reinterpret_cast<size_t>(dout + q_batch) & 15u) == 0u);

        for (uint q0 = q_begin; q0 < p.s_q; q0 += BQ) {
            if (vec4_q) {
                for (uint idx = tid; idx < BQ * d4_max; idx += 256u) {
                    const uint lq = idx / d4_max;
                    const uint ld4 = idx - lq * d4_max;
                    const uint gq = q0 + lq;
                    uint2 qp = make_uint2(0u, 0u);
                    uint2 dp = make_uint2(0u, 0u);
                    if (gq < p.s_q && ld4 < hd4) {
                        const ulong off = q_batch + static_cast<ulong>(gq) * q_row_stride + (ld4 << 2);
                        const float4 qv = __ldg(reinterpret_cast<const float4*>(q + off));
                        const float4 dv4 = __ldg(reinterpret_cast<const float4*>(dout + off));
                        qp.x = tensa_f32x2_to_bf16x2(qv.x, qv.y);
                        qp.y = tensa_f32x2_to_bf16x2(qv.z, qv.w);
                        dp.x = tensa_f32x2_to_bf16x2(dv4.x, dv4.y);
                        dp.y = tensa_f32x2_to_bf16x2(dv4.z, dv4.w);
                    }
                    const uint soff = lq * D_PAD + (ld4 << 2);
                    *reinterpret_cast<uint2*>(sQ + soff) = qp;
                    *reinterpret_cast<uint2*>(sDO + soff) = dp;
                }
            } else {
                for (uint idx = tid; idx < BQ * MAX_D; idx += 256u) {
                    const uint lq = idx / MAX_D;
                    const uint ld = idx - lq * MAX_D;
                    const uint gq = q0 + lq;
                    const bool valid = (gq < p.s_q && ld < hd);
                    const ulong off = q_batch + static_cast<ulong>(gq) * q_row_stride + ld;
                    sQ[lq * D_PAD + ld] = valid ? f32_to_bf16(__ldg(q + off)) : 0u;
                    sDO[lq * D_PAD + ld] = valid ? f32_to_bf16(__ldg(dout + off)) : 0u;
                }
            }
            if (tid < BQ) {
                const uint gq = q0 + tid;
                sLSE[tid] = (gq < p.s_q) ? (__ldg(lse + stat_base + gq) * LOG2E) : INFINITY;
                sDEL[tid] = (gq < p.s_q) ? __ldg(delta + stat_base + gq) : 0.0f;
            }
            __syncthreads();

            float acc[N_TILES][4];
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
            }
            const ushort* s_other = (role == 0u) ? sQ : sDO;
#pragma unroll
            for (uint dk_i = 0u; dk_i < K_D_STEPS; ++dk_i) {
                const uint k_col = dk_i * 16u + ldm_sub * 8u;
#pragma unroll
                for (uint ni = 0u; ni < N_TILES; ++ni) {
                    uint bf[2];
                    tensa_ldmatrix_x2(bf, s_other + (ni * 8u + ldm_r8) * D_PAD + k_col);
                    tensa_mma_m16n8k16_bf16(acc[ni], kv_frag[dk_i], bf, acc[ni]);
                }
            }

            const bool causal_tile = (p.is_causal != 0u) && (q0 < k_start + BK);
            float p_val[K_STEPS][8];
            if (role == 0u) {
#pragma unroll
                for (uint kt = 0u; kt < K_STEPS; ++kt) {
                    const uint n0 = kt * 2u;
                    const uint n1 = n0 + 1u;
                    const uint lq00 = n0 * 8u + tid4 * 2u;
                    const uint lq01 = lq00 + 1u;
                    const uint lq10 = n1 * 8u + tid4 * 2u;
                    const uint lq11 = lq10 + 1u;
                    const uint gq00 = q0 + lq00;
                    const uint gq01 = q0 + lq01;
                    const uint gq10 = q0 + lq10;
                    const uint gq11 = q0 + lq11;
                    const float l00 = sLSE[lq00];
                    const float l01 = sLSE[lq01];
                    const float l10 = sLSE[lq10];
                    const float l11 = sLSE[lq11];
                    const bool ok0 = (gk0 < p.s_kv);
                    const bool ok1 = (gk1 < p.s_kv);
                    const float p00 = (ok0 && gq00 < p.s_q && (!causal_tile || gk0 <= gq00)) ? tensa_exp2f(acc[n0][0] * scale_log2e - l00) : 0.0f;
                    const float p01 = (ok0 && gq01 < p.s_q && (!causal_tile || gk0 <= gq01)) ? tensa_exp2f(acc[n0][1] * scale_log2e - l01) : 0.0f;
                    const float p10 = (ok1 && gq00 < p.s_q && (!causal_tile || gk1 <= gq00)) ? tensa_exp2f(acc[n0][2] * scale_log2e - l00) : 0.0f;
                    const float p11 = (ok1 && gq01 < p.s_q && (!causal_tile || gk1 <= gq01)) ? tensa_exp2f(acc[n0][3] * scale_log2e - l01) : 0.0f;
                    const float q00 = (ok0 && gq10 < p.s_q && (!causal_tile || gk0 <= gq10)) ? tensa_exp2f(acc[n1][0] * scale_log2e - l10) : 0.0f;
                    const float q01 = (ok0 && gq11 < p.s_q && (!causal_tile || gk0 <= gq11)) ? tensa_exp2f(acc[n1][1] * scale_log2e - l11) : 0.0f;
                    const float q10 = (ok1 && gq10 < p.s_q && (!causal_tile || gk1 <= gq10)) ? tensa_exp2f(acc[n1][2] * scale_log2e - l10) : 0.0f;
                    const float q11 = (ok1 && gq11 < p.s_q && (!causal_tile || gk1 <= gq11)) ? tensa_exp2f(acc[n1][3] * scale_log2e - l11) : 0.0f;
                    p_val[kt][0] = p00; p_val[kt][1] = p01; p_val[kt][2] = p10; p_val[kt][3] = p11;
                    p_val[kt][4] = q00; p_val[kt][5] = q01; p_val[kt][6] = q10; p_val[kt][7] = q11;
                    sPT[group_id][kt][0][lane] = tensa_f32x2_to_bf16x2(p00, p01);
                    sPT[group_id][kt][1][lane] = tensa_f32x2_to_bf16x2(p10, p11);
                    sPT[group_id][kt][2][lane] = tensa_f32x2_to_bf16x2(q00, q01);
                    sPT[group_id][kt][3][lane] = tensa_f32x2_to_bf16x2(q10, q11);
                }
            }
            __syncthreads();

            uint mat_a[K_STEPS][4];
            if (role == 1u) {
#pragma unroll
                for (uint kt = 0u; kt < K_STEPS; ++kt) {
                    mat_a[kt][0] = sPT[group_id][kt][0][lane];
                    mat_a[kt][1] = sPT[group_id][kt][1][lane];
                    mat_a[kt][2] = sPT[group_id][kt][2][lane];
                    mat_a[kt][3] = sPT[group_id][kt][3][lane];
                }
            }
            __syncthreads();

            if (role == 1u) {
#pragma unroll
                for (uint kt = 0u; kt < K_STEPS; ++kt) {
                    const uint n0 = kt * 2u;
                    const uint n1 = n0 + 1u;
                    const uint lq00 = n0 * 8u + tid4 * 2u;
                    const uint lq01 = lq00 + 1u;
                    const uint lq10 = n1 * 8u + tid4 * 2u;
                    const uint lq11 = lq10 + 1u;
                    const float d00 = sDEL[lq00];
                    const float d01 = sDEL[lq01];
                    const float d10 = sDEL[lq10];
                    const float d11 = sDEL[lq11];
                    sPT[group_id][kt][0][lane] = tensa_f32x2_to_bf16x2(acc[n0][0] - d00, acc[n0][1] - d01);
                    sPT[group_id][kt][1][lane] = tensa_f32x2_to_bf16x2(acc[n0][2] - d00, acc[n0][3] - d01);
                    sPT[group_id][kt][2][lane] = tensa_f32x2_to_bf16x2(acc[n1][0] - d10, acc[n1][1] - d11);
                    sPT[group_id][kt][3][lane] = tensa_f32x2_to_bf16x2(acc[n1][2] - d10, acc[n1][3] - d11);
                }
            }
            __syncthreads();

            if (role == 0u) {
#pragma unroll
                for (uint kt = 0u; kt < K_STEPS; ++kt) {
                    const uint r0 = sPT[group_id][kt][0][lane];
                    const uint r1 = sPT[group_id][kt][1][lane];
                    const uint r2 = sPT[group_id][kt][2][lane];
                    const uint r3 = sPT[group_id][kt][3][lane];
                    mat_a[kt][0] = tensa_f32x2_to_bf16x2(
                        p_val[kt][0] * bf16_to_f32(static_cast<ushort>(r0 & 0xffffu)),
                        p_val[kt][1] * bf16_to_f32(static_cast<ushort>(r0 >> 16))
                    );
                    mat_a[kt][1] = tensa_f32x2_to_bf16x2(
                        p_val[kt][2] * bf16_to_f32(static_cast<ushort>(r1 & 0xffffu)),
                        p_val[kt][3] * bf16_to_f32(static_cast<ushort>(r1 >> 16))
                    );
                    mat_a[kt][2] = tensa_f32x2_to_bf16x2(
                        p_val[kt][4] * bf16_to_f32(static_cast<ushort>(r2 & 0xffffu)),
                        p_val[kt][5] * bf16_to_f32(static_cast<ushort>(r2 >> 16))
                    );
                    mat_a[kt][3] = tensa_f32x2_to_bf16x2(
                        p_val[kt][6] * bf16_to_f32(static_cast<ushort>(r3 & 0xffffu)),
                        p_val[kt][7] * bf16_to_f32(static_cast<ushort>(r3 >> 16))
                    );
                }
            }

            const ushort* s_rhs = (role == 0u) ? sQ : sDO;
#pragma unroll
            for (uint kt = 0u; kt < K_STEPS; ++kt) {
                const uint row_idx = kt * 16u + ldm_r16;
#pragma unroll
                for (uint nt = 0u; nt < D_TILES; ++nt) {
                    uint bf[2];
                    tensa_ldmatrix_x2_trans(bf, s_rhs + row_idx * D_PAD + nt * 8u);
                    tensa_mma_m16n8k16_bf16(out_acc[nt], mat_a[kt], bf, out_acc[nt]);
                }
            }
            __syncthreads();
        }
    }

    const float mult = (role == 0u) ? p.scale : 1.0f;
    float* dst_base = (role == 0u) ? (dk + kv_batch) : (dv + kv_batch);
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gk0 < p.s_kv) {
            float* dst = dst_base + static_cast<ulong>(gk0) * kv_row_stride;
            if (gd0 < hd) dst[gd0] = out_acc[nt][0] * mult;
            if (gd1 < hd) dst[gd1] = out_acc[nt][1] * mult;
        }
        if (gk1 < p.s_kv) {
            float* dst = dst_base + static_cast<ulong>(gk1) * kv_row_stride;
            if (gd0 < hd) dst[gd0] = out_acc[nt][2] * mult;
            if (gd1 < hd) dst[gd1] = out_acc[nt][3] * mult;
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) prim_sdpa_bshd_tc_fwd32_f32(
    TENSA_GRID_PARAM, const float* q, const float* k, const float* v, float* o, float* lse, const SdpaParams p
) { prim_sdpa_bshd_tc_fwd_impl<32u, 64u, false>(q, k, v, o, lse, p, threadgroup_position_in_grid()); }

TENSA_KERNEL_BOUNDS(128, 4) prim_sdpa_bshd_tc_fwd64_f32(
    TENSA_GRID_PARAM, const float* q, const float* k, const float* v, float* o, float* lse, const SdpaParams p
) { prim_sdpa_bshd_tc_fwd_impl<64u, 64u, false>(q, k, v, o, lse, p, threadgroup_position_in_grid()); }

TENSA_KERNEL_BOUNDS(128, 2) prim_sdpa_bshd_tc_fwd128_f32(
    TENSA_GRID_PARAM, const float* q, const float* k, const float* v, float* o, float* lse, const SdpaParams p
) { prim_sdpa_bshd_tc_fwd_impl<128u, 64u, false>(q, k, v, o, lse, p, threadgroup_position_in_grid()); }

TENSA_KERNEL_BOUNDS(128, 4) prim_sdpa_bshd_tc_fwd32_bf16(
    TENSA_GRID_PARAM, const bf16_t* q, const bf16_t* k, const bf16_t* v, float* o, float* lse, const SdpaParams p
) { prim_sdpa_bshd_tc_fwd_impl<32u, 64u, true>(q, k, v, o, lse, p, threadgroup_position_in_grid()); }

TENSA_KERNEL_BOUNDS(128, 4) prim_sdpa_bshd_tc_fwd64_bf16(
    TENSA_GRID_PARAM, const bf16_t* q, const bf16_t* k, const bf16_t* v, float* o, float* lse, const SdpaParams p
) { prim_sdpa_bshd_tc_fwd_impl<64u, 64u, true>(q, k, v, o, lse, p, threadgroup_position_in_grid()); }

TENSA_KERNEL_BOUNDS(128, 2) prim_sdpa_bshd_tc_fwd128_bf16(
    TENSA_GRID_PARAM, const bf16_t* q, const bf16_t* k, const bf16_t* v, float* o, float* lse, const SdpaParams p
) { prim_sdpa_bshd_tc_fwd_impl<128u, 64u, true>(q, k, v, o, lse, p, threadgroup_position_in_grid()); }

TENSA_KERNEL_BOUNDS(128, 4) prim_sdpa_bshd_tc_bwd_dq32_f32(
    TENSA_GRID_PARAM, const float* q, const float* k, const float* v, const float* o, const float* d_o,
    const float* lse, float* dq, float* delta, const SdpaParams p
) { prim_sdpa_bshd_tc_bwd_dq_impl<32u>(q, k, v, o, d_o, lse, dq, delta, p, threadgroup_position_in_grid()); }

TENSA_KERNEL_BOUNDS(128, 4) prim_sdpa_bshd_tc_bwd_dq64_f32(
    TENSA_GRID_PARAM, const float* q, const float* k, const float* v, const float* o, const float* d_o,
    const float* lse, float* dq, float* delta, const SdpaParams p
) { prim_sdpa_bshd_tc_bwd_dq_impl<64u>(q, k, v, o, d_o, lse, dq, delta, p, threadgroup_position_in_grid()); }

TENSA_KERNEL_BOUNDS(128, 2) prim_sdpa_bshd_tc_bwd_dq128_f32(
    TENSA_GRID_PARAM, const float* q, const float* k, const float* v, const float* o, const float* d_o,
    const float* lse, float* dq, float* delta, const SdpaParams p
) { prim_sdpa_bshd_tc_bwd_dq_impl<128u>(q, k, v, o, d_o, lse, dq, delta, p, threadgroup_position_in_grid()); }

TENSA_KERNEL_BOUNDS(256, 2) prim_sdpa_bshd_tc_bwd_dkv32_f32(
    TENSA_GRID_PARAM, const float* q, const float* k, const float* v, const float* d_o,
    const float* lse, const float* delta, float* dk, float* dv, const SdpaParams p
) { prim_sdpa_bshd_tc_bwd_dkv_impl<32u, 64u>(q, k, v, d_o, lse, delta, dk, dv, p, threadgroup_position_in_grid()); }

TENSA_KERNEL_BOUNDS(256, 2) prim_sdpa_bshd_tc_bwd_dkv64_f32(
    TENSA_GRID_PARAM, const float* q, const float* k, const float* v, const float* d_o,
    const float* lse, const float* delta, float* dk, float* dv, const SdpaParams p
) { prim_sdpa_bshd_tc_bwd_dkv_impl<64u, 64u>(q, k, v, d_o, lse, delta, dk, dv, p, threadgroup_position_in_grid()); }

TENSA_KERNEL_BOUNDS(256, 2) prim_sdpa_bshd_tc_bwd_dkv128_f32(
    TENSA_GRID_PARAM, const float* q, const float* k, const float* v, const float* d_o,
    const float* lse, const float* delta, float* dk, float* dv, const SdpaParams p
) { prim_sdpa_bshd_tc_bwd_dkv_impl<128u, 32u>(q, k, v, d_o, lse, delta, dk, dv, p, threadgroup_position_in_grid()); }

#endif  // __CUDA_ARCH__ >= 800
