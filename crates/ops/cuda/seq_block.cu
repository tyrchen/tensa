// Fused Conformer/Zipformer/Zapformer Sequence Block Kernels for NVIDIA CUDA SM80+
// (A100 / H100 / L40S / Blackwell) (`tensa-ops`).
//
// Zero atomics, zero O(T^2) attention materialization, coalesced warp-register FlashAttention,
// 1:1 ABI parity with `seq_block.metal` and `crates/ops/src/cpu_seq_block.rs`.

#include "common.cuh"

struct DepthwiseConv1dParams {
    uint batch;
    uint seq_len;
    uint channels;
    uint kernel_size;
    uint left_pad;
    uint has_bias;
    uint _pad0;
    uint _pad1;
};

struct SwooshParams {
    uint count;
    uint mode;
    uint _pad0;
    uint _pad1;
};

struct BiasNormParams {
    uint rows;
    uint dim;
    float eps;
    uint _pad0;
};

struct RelPosSdpaParams {
    uint batch;
    uint heads;
    uint seq_len;
    uint q_dim;
    uint v_dim;
    uint p_dim;
    uint chunk_size;
    uint left_chunks;
    float scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

static __device__ __forceinline__ float sb_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

static __device__ __forceinline__ float sb_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float sb_block_sum_256(
    float val,
    uint sg,
    uint lane,
    float* sh_warp
) {
    const float ws = simd_sum(val);
    if (lane == 0u) sh_warp[sg] = ws;
    __syncthreads();
    if (sg == 0u) {
        float s = (lane < 8u) ? sh_warp[lane] : 0.0f;
        s += __shfl_xor_sync(TENSA_FULL_MASK, s, 4);
        s += __shfl_xor_sync(TENSA_FULL_MASK, s, 2);
        s += __shfl_xor_sync(TENSA_FULL_MASK, s, 1);
        if (lane == 0u) sh_warp[0] = s;
    }
    __syncthreads();
    return sh_warp[0];
}

static __device__ __forceinline__ void sb_chunk_k_range(
    uint i,
    uint t,
    uint chunk_size,
    uint left_chunks,
    uint& j_lo,
    uint& j_hi
) {
    if (chunk_size == 0u) {
        j_lo = 0u;
        j_hi = t;
        return;
    }
    const uint q_chunk = i / chunk_size;
    j_hi = min(t, (q_chunk + 1u) * chunk_size);
    j_lo = (left_chunks == 0u || q_chunk <= left_chunks) ? 0u : ((q_chunk - left_chunks) * chunk_size);
}

static __device__ __forceinline__ void sb_chunk_q_range(
    uint j,
    uint t,
    uint chunk_size,
    uint left_chunks,
    uint& i_lo,
    uint& i_hi
) {
    if (chunk_size == 0u) {
        i_lo = 0u;
        i_hi = t;
        return;
    }
    const uint k_chunk = j / chunk_size;
    i_lo = k_chunk * chunk_size;
    i_hi = (left_chunks == 0u) ? t : min(t, (k_chunk + left_chunks + 1u) * chunk_size);
}

// ===========================================================================
// 1. Channels-last `[B, T, C]` Depthwise Conv1d (Fwd / Bwd-X / Bwd-W+Bias)
// ===========================================================================

TENSA_KERNEL_BOUNDS(256, 4) seq_dwconv1d_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y,
    const DepthwiseConv1dParams p
) {
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    const ulong total = static_cast<ulong>(p.batch) * p.seq_len * p.channels;
    if (gid >= total) return;

    const uint c = static_cast<uint>(gid % p.channels);
    const ulong bt = gid / p.channels;
    const uint t = static_cast<uint>(bt % p.seq_len);
    const uint b = static_cast<uint>(bt / p.seq_len);

    const ulong x_b_base = static_cast<ulong>(b) * p.seq_len * p.channels;
    const ulong w_base = static_cast<ulong>(c) * p.kernel_size;
    float acc = (p.has_bias != 0u) ? __ldg(bias + c) : 0.0f;
    const int lp = static_cast<int>(p.left_pad);
    const int t_i = static_cast<int>(t);
    const int seq_i = static_cast<int>(p.seq_len);

    for (uint k = 0u; k < p.kernel_size; ++k) {
        const int st = t_i + static_cast<int>(k) - lp;
        if (st >= 0 && st < seq_i) {
            acc = fmaf(__ldg(weight + w_base + k), __ldg(x + x_b_base + static_cast<ulong>(st) * p.channels + c), acc);
        }
    }
    y[gid] = acc;
}

TENSA_KERNEL_BOUNDS(256, 4) seq_dwconv1d_bwd_x_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ dy,
    const float* __restrict__ weight,
    float* __restrict__ dx,
    const DepthwiseConv1dParams p
) {
    const ulong gid = static_cast<ulong>(thread_position_in_grid().x);
    const ulong total = static_cast<ulong>(p.batch) * p.seq_len * p.channels;
    if (gid >= total) return;

    const uint c = static_cast<uint>(gid % p.channels);
    const ulong bt = gid / p.channels;
    const uint t = static_cast<uint>(bt % p.seq_len);
    const uint b = static_cast<uint>(bt / p.seq_len);

    const ulong dy_b_base = static_cast<ulong>(b) * p.seq_len * p.channels;
    const ulong w_base = static_cast<ulong>(c) * p.kernel_size;
    float acc = 0.0f;
    const int lp = static_cast<int>(p.left_pad);
    const int t_i = static_cast<int>(t);
    const int seq_i = static_cast<int>(p.seq_len);

    for (uint k = 0u; k < p.kernel_size; ++k) {
        const int ot = t_i + lp - static_cast<int>(k);
        if (ot >= 0 && ot < seq_i) {
            acc = fmaf(__ldg(weight + w_base + k), __ldg(dy + dy_b_base + static_cast<ulong>(ot) * p.channels + c), acc);
        }
    }
    dx[gid] = acc;
}

TENSA_KERNEL_BOUNDS(256, 4) seq_dwconv1d_bwd_w_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ dy,
    const float* __restrict__ x,
    float* __restrict__ dw,
    float* __restrict__ db,
    const DepthwiseConv1dParams p
) {
    const uint tg_id = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint c = tg_id / p.kernel_size;
    const uint k = tg_id - c * p.kernel_size;
    if (c >= p.channels) return;

    const ulong bt_total = static_cast<ulong>(p.batch) * p.seq_len;
    const int lp = static_cast<int>(p.left_pad);
    const int seq_i = static_cast<int>(p.seq_len);
    const bool do_bias = (k == 0u) && (p.has_bias != 0u);

    float acc_w = 0.0f;
    float acc_b = 0.0f;
    for (ulong idx = tid; idx < bt_total; idx += 256ull) {
        const uint b = static_cast<uint>(idx / p.seq_len);
        const uint t = static_cast<uint>(idx - static_cast<ulong>(b) * p.seq_len);
        const ulong off = idx * p.channels + c;
        const float dy_v = __ldg(dy + off);
        if (do_bias) acc_b += dy_v;
        const int st = static_cast<int>(t) + static_cast<int>(k) - lp;
        if (st >= 0 && st < seq_i) {
            const ulong x_off = (static_cast<ulong>(b) * p.seq_len + static_cast<ulong>(st)) * p.channels + c;
            acc_w = fmaf(dy_v, __ldg(x + x_off), acc_w);
        }
    }

    __shared__ float sh_warp[8];
    const float tot_w = sb_block_sum_256(acc_w, sg, lane, sh_warp);
    if (tid == 0u) dw[tg_id] = tot_w;
    if (do_bias) {
        const float tot_b = sb_block_sum_256(acc_b, sg, lane, sh_warp);
        if (tid == 0u) db[c] = tot_b;
    }
}

// ===========================================================================
// 2. Fused SwooshR / SwooshL / Swash Activations
// ===========================================================================

TENSA_KERNEL_BOUNDS(256, 4) seq_swoosh_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    float* __restrict__ y,
    const SwooshParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    const float xv = __ldg(x + gid);
    float out;
    if (p.mode == 0u) {
        out = sb_softplus(xv - 1.0f) - 0.08f * xv - 0.3132617f;
    } else if (p.mode == 1u) {
        out = sb_softplus(xv - 4.0f) - 0.08f * xv - 0.035f;
    } else {
        out = xv * sb_sigmoid(xv - 1.0f);
    }
    y[gid] = out;
}

TENSA_KERNEL_BOUNDS(256, 4) seq_swoosh_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ dy,
    const float* __restrict__ x,
    float* __restrict__ dx,
    const SwooshParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    const float xv = __ldg(x + gid);
    float g;
    if (p.mode == 0u) {
        g = sb_sigmoid(xv - 1.0f) - 0.08f;
    } else if (p.mode == 1u) {
        g = sb_sigmoid(xv - 4.0f) - 0.08f;
    } else {
        const float s = sb_sigmoid(xv - 1.0f);
        g = s * (1.0f + xv * (1.0f - s));
    }
    dx[gid] = __ldg(dy + gid) * g;
}

// ===========================================================================
// 3. Fused BiasNorm (Fwd + Atomic-Free 2-Pass Bwd)
// ===========================================================================

TENSA_KERNEL_BOUNDS(256, 4) seq_bias_norm_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ log_scale,
    float* __restrict__ y,
    float* __restrict__ inv_rms,
    const BiasNormParams p
) {
    const uint r = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (r >= p.rows) return;

    const ulong base = static_cast<ulong>(r) * p.dim;
    float ss = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        const float diff = __ldg(x + base + d) - __ldg(bias + d);
        ss = fmaf(diff, diff, ss);
    }
    __shared__ float sh_warp[8];
    const float tot_ss = sb_block_sum_256(ss, sg, lane, sh_warp);
    const float ir = rsqrtf(tot_ss / static_cast<float>(p.dim) + fmaxf(p.eps, 1e-12f));
    if (tid == 0u) inv_rms[r] = ir;
    const float c = ir * expf(__ldg(log_scale));
    for (uint d = tid; d < p.dim; d += 256u) {
        y[base + d] = __ldg(x + base + d) * c;
    }
}

TENSA_KERNEL_BOUNDS(256, 4) seq_bias_norm_bwd_dx_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ log_scale,
    const float* __restrict__ inv_rms,
    float* __restrict__ dx,
    float* __restrict__ row_scratch,
    const BiasNormParams p
) {
    const uint r = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (r >= p.rows) return;

    const ulong base = static_cast<ulong>(r) * p.dim;
    float s_loc = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        s_loc = fmaf(__ldg(dy + base + d), __ldg(x + base + d), s_loc);
    }
    __shared__ float sh_warp[8];
    const float s = sb_block_sum_256(s_loc, sg, lane, sh_warp);
    const float ir = __ldg(inv_rms + r);
    const float scale = expf(__ldg(log_scale));
    const float c = ir * scale;
    const float alpha = scale * s * (ir * ir * ir) / static_cast<float>(p.dim);
    if (tid == 0u) {
        row_scratch[r] = alpha;
        row_scratch[p.rows + r] = c * s;
    }
    for (uint d = tid; d < p.dim; d += 256u) {
        dx[base + d] = c * __ldg(dy + base + d) - alpha * (__ldg(x + base + d) - __ldg(bias + d));
    }
}

TENSA_KERNEL_BOUNDS(256, 4) seq_bias_norm_bwd_param_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    const float* __restrict__ row_scratch,
    float* __restrict__ d_bias,
    float* __restrict__ d_log_scale,
    const BiasNormParams p
) {
    const uint col = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    __shared__ float sh_warp[8];

    if (col < p.dim) {
        const float bd = __ldg(bias + col);
        float acc = 0.0f;
        for (uint r = tid; r < p.rows; r += 256u) {
            acc = fmaf(__ldg(row_scratch + r), __ldg(x + static_cast<ulong>(r) * p.dim + col) - bd, acc);
        }
        const float tot = sb_block_sum_256(acc, sg, lane, sh_warp);
        if (tid == 0u) d_bias[col] = tot;
    } else if (col == p.dim) {
        float acc = 0.0f;
        for (uint r = tid; r < p.rows; r += 256u) {
            acc += __ldg(row_scratch + p.rows + r);
        }
        const float tot = sb_block_sum_256(acc, sg, lane, sh_warp);
        if (tid == 0u) d_log_scale[0] = tot;
    }
}

// ===========================================================================
// 4. O(T)-Memory Fused Relative-Position Chunked-Causal FlashAttention
//    (1 warp / 32 threads per row, 4 warps = 128 threads per block)
// ===========================================================================

TENSA_KERNEL_BOUNDS(128, 4) seq_rel_pos_sdpa_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ pos,
    const float* __restrict__ r_proj,
    float* __restrict__ out,
    float* __restrict__ lse,
    const RelPosSdpaParams p
) {
    const uint tg_id = threadgroup_position_in_grid().x;
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint row_idx = tg_id * 4u + sg;
    const uint total_rows = p.batch * p.heads * p.seq_len;
    if (row_idx >= total_rows) return;

    const uint bh = row_idx / p.seq_len;
    const uint i = row_idx - bh * p.seq_len;
    const uint hi = bh % p.heads;
    const uint t = p.seq_len;
    const uint dq = p.q_dim;
    const uint dv = p.v_dim;
    const uint dp = p.p_dim;
    const uint n_lags = 2u * t - 1u;

    uint j_lo, j_hi;
    sb_chunk_k_range(i, t, p.chunk_size, p.left_chunks, j_lo, j_hi);

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const ulong q_base = static_cast<ulong>(row_idx) * dq;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const uint d = lane + s * 32u;
        if (d < dq) q_reg[s] = __ldg(q + q_base + d);
    }
    const float p_reg = (dp > 0u && lane < dp) ? __ldg(pos + static_cast<ulong>(row_idx) * dp + lane) : 0.0f;

    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY;
    float l = 0.0f;

    for (uint j = j_lo; j < j_hi; ++j) {
        const ulong kj_base = static_cast<ulong>(bh * t + j) * dq;
        float qk = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint d = lane + s * 32u;
            if (d < dq) qk = fmaf(q_reg[s], __ldg(k + kj_base + d), qk);
        }
        float pr = 0.0f;
        if (dp > 0u && lane < dp) {
            const uint lag = i + (t - 1u) - j;
            pr = p_reg * __ldg(r_proj + static_cast<ulong>(hi * n_lags + lag) * dp + lane);
        }
        const float sc = simd_sum(qk) * p.scale + ((dp > 0u) ? simd_sum(pr) : 0.0f);

        const float m_new = fmaxf(m, sc);
        const float alpha = expf(m - m_new);
        const float w = expf(sc - m_new);
        l = l * alpha + w;
        const ulong vj_base = static_cast<ulong>(bh * t + j) * dv;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint d = lane + s * 32u;
            if (d < dv) o_reg[s] = fmaf(w, __ldg(v + vj_base + d), o_reg[s] * alpha);
        }
        m = m_new;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const ulong o_base = static_cast<ulong>(row_idx) * dv;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const uint d = lane + s * 32u;
        if (d < dv) out[o_base + d] = o_reg[s] * inv_l;
    }
    if (lane == 0u) {
        lse[row_idx] = (l > 0.0f) ? (m + logf(l)) : -INFINITY;
    }
}

TENSA_KERNEL_BOUNDS(128, 4) seq_rel_pos_sdpa_bwd_dq_dp_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ pos,
    const float* __restrict__ r_proj,
    const float* __restrict__ out,
    const float* __restrict__ lse,
    const float* __restrict__ d_out,
    float* __restrict__ delta,
    float* __restrict__ d_q,
    float* __restrict__ d_p,
    const RelPosSdpaParams p
) {
    const uint tg_id = threadgroup_position_in_grid().x;
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint row_idx = tg_id * 4u + sg;
    const uint total_rows = p.batch * p.heads * p.seq_len;
    if (row_idx >= total_rows) return;

    const uint bh = row_idx / p.seq_len;
    const uint i = row_idx - bh * p.seq_len;
    const uint hi = bh % p.heads;
    const uint t = p.seq_len;
    const uint dq = p.q_dim;
    const uint dv = p.v_dim;
    const uint dp = p.p_dim;
    const uint n_lags = 2u * t - 1u;

    uint j_lo, j_hi;
    sb_chunk_k_range(i, t, p.chunk_size, p.left_chunks, j_lo, j_hi);

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const ulong q_base = static_cast<ulong>(row_idx) * dq;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const uint d = lane + s * 32u;
        if (d < dq) q_reg[s] = __ldg(q + q_base + d);
    }
    float do_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float di_loc = 0.0f;
    const ulong o_base = static_cast<ulong>(row_idx) * dv;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const uint d = lane + s * 32u;
        if (d < dv) {
            const float dov = __ldg(d_out + o_base + d);
            do_reg[s] = dov;
            di_loc = fmaf(dov, __ldg(out + o_base + d), di_loc);
        }
    }
    const float di = simd_sum(di_loc);
    if (lane == 0u) delta[row_idx] = di;
    const float lse_i = __ldg(lse + row_idx);
    const float p_reg = (dp > 0u && lane < dp) ? __ldg(pos + static_cast<ulong>(row_idx) * dp + lane) : 0.0f;

    float dq_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dp_acc = 0.0f;

    for (uint j = j_lo; j < j_hi; ++j) {
        const ulong kj_base = static_cast<ulong>(bh * t + j) * dq;
        const ulong vj_base = static_cast<ulong>(bh * t + j) * dv;
        float qk = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint d = lane + s * 32u;
            if (d < dq) qk = fmaf(q_reg[s], __ldg(k + kj_base + d), qk);
        }
        float r_val = 0.0f;
        float pr = 0.0f;
        if (dp > 0u && lane < dp) {
            const uint lag = i + (t - 1u) - j;
            r_val = __ldg(r_proj + static_cast<ulong>(hi * n_lags + lag) * dp + lane);
            pr = p_reg * r_val;
        }
        const float sc = simd_sum(qk) * p.scale + ((dp > 0u) ? simd_sum(pr) : 0.0f);
        const float prob = expf(sc - lse_i);

        float dp_ij_loc = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint d = lane + s * 32u;
            if (d < dv) dp_ij_loc = fmaf(do_reg[s], __ldg(v + vj_base + d), dp_ij_loc);
        }
        const float ds = prob * (simd_sum(dp_ij_loc) - di);
        const float ds_s = ds * p.scale;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint d = lane + s * 32u;
            if (d < dq) dq_acc[s] = fmaf(ds_s, __ldg(k + kj_base + d), dq_acc[s]);
        }
        if (dp > 0u && lane < dp) {
            dp_acc = fmaf(ds, r_val, dp_acc);
        }
    }

    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const uint d = lane + s * 32u;
        if (d < dq) d_q[q_base + d] = dq_acc[s];
    }
    if (dp > 0u && lane < dp) {
        d_p[static_cast<ulong>(row_idx) * dp + lane] = dp_acc;
    }
}

TENSA_KERNEL_BOUNDS(128, 4) seq_rel_pos_sdpa_bwd_dk_dv_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ pos,
    const float* __restrict__ r_proj,
    const float* __restrict__ lse,
    const float* __restrict__ d_out,
    const float* __restrict__ delta,
    float* __restrict__ d_k,
    float* __restrict__ d_v,
    const RelPosSdpaParams p
) {
    const uint tg_id = threadgroup_position_in_grid().x;
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint row_idx = tg_id * 4u + sg;
    const uint total_rows = p.batch * p.heads * p.seq_len;
    if (row_idx >= total_rows) return;

    const uint bh = row_idx / p.seq_len;
    const uint j = row_idx - bh * p.seq_len;
    const uint hi = bh % p.heads;
    const uint t = p.seq_len;
    const uint dq = p.q_dim;
    const uint dv = p.v_dim;
    const uint dp = p.p_dim;
    const uint n_lags = 2u * t - 1u;

    uint i_lo, i_hi;
    sb_chunk_q_range(j, t, p.chunk_size, p.left_chunks, i_lo, i_hi);

    float k_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const ulong k_base = static_cast<ulong>(row_idx) * dq;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const uint d = lane + s * 32u;
        if (d < dq) k_reg[s] = __ldg(k + k_base + d);
    }
    float v_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const ulong v_base = static_cast<ulong>(row_idx) * dv;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const uint d = lane + s * 32u;
        if (d < dv) v_reg[s] = __ldg(v + v_base + d);
    }

    float dk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dv_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint i = i_lo; i < i_hi; ++i) {
        const uint qi_row = bh * t + i;
        const ulong qi_base = static_cast<ulong>(qi_row) * dq;
        const ulong oi_base = static_cast<ulong>(qi_row) * dv;

        float qk = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint d = lane + s * 32u;
            if (d < dq) qk = fmaf(__ldg(q + qi_base + d), k_reg[s], qk);
        }
        float pr = 0.0f;
        if (dp > 0u && lane < dp) {
            const uint lag = i + (t - 1u) - j;
            pr = __ldg(pos + static_cast<ulong>(qi_row) * dp + lane)
                * __ldg(r_proj + static_cast<ulong>(hi * n_lags + lag) * dp + lane);
        }
        const float sc = simd_sum(qk) * p.scale + ((dp > 0u) ? simd_sum(pr) : 0.0f);
        const float prob = expf(sc - __ldg(lse + qi_row));

        float dp_ij_loc = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint d = lane + s * 32u;
            if (d < dv) dp_ij_loc = fmaf(__ldg(d_out + oi_base + d), v_reg[s], dp_ij_loc);
        }
        const float ds_s = prob * (simd_sum(dp_ij_loc) - __ldg(delta + qi_row)) * p.scale;

        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint d = lane + s * 32u;
            if (d < dv) dv_acc[s] = fmaf(prob, __ldg(d_out + oi_base + d), dv_acc[s]);
            if (d < dq) dk_acc[s] = fmaf(ds_s, __ldg(q + qi_base + d), dk_acc[s]);
        }
    }

    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const uint d = lane + s * 32u;
        if (d < dq) d_k[k_base + d] = dk_acc[s];
        if (d < dv) d_v[v_base + d] = dv_acc[s];
    }
}

TENSA_KERNEL_BOUNDS(128, 4) seq_rel_pos_sdpa_bwd_dr_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ pos,
    const float* __restrict__ r_proj,
    const float* __restrict__ lse,
    const float* __restrict__ d_out,
    const float* __restrict__ delta,
    float* __restrict__ d_r,
    const RelPosSdpaParams p
) {
    const uint dp = p.p_dim;
    if (dp == 0u) return;
    const uint tg_id = threadgroup_position_in_grid().x;
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint t = p.seq_len;
    const uint n_lags = 2u * t - 1u;
    const uint hl = tg_id * 4u + sg;
    if (hl >= p.heads * n_lags) return;

    const uint hi = hl / n_lags;
    const uint lag = hl - hi * n_lags;
    const uint dq = p.q_dim;
    const uint dv = p.v_dim;

    const int diff = static_cast<int>(lag) - static_cast<int>(t - 1u);
    const uint i_start = static_cast<uint>(max(0, diff));
    const uint i_end = static_cast<uint>(max(0, min(static_cast<int>(t), static_cast<int>(t) + diff)));
    const float r_val = (lane < dp) ? __ldg(r_proj + static_cast<ulong>(hl) * dp + lane) : 0.0f;

    float dr_acc = 0.0f;
    for (uint bi = 0u; bi < p.batch; ++bi) {
        const uint bh = bi * p.heads + hi;
        for (uint i = i_start; i < i_end; ++i) {
            const uint j = static_cast<uint>(static_cast<int>(i) - diff);
            uint j_lo, j_hi;
            sb_chunk_k_range(i, t, p.chunk_size, p.left_chunks, j_lo, j_hi);
            if (j < j_lo || j >= j_hi) continue;

            const uint qi_row = bh * t + i;
            const uint kj_row = bh * t + j;
            const ulong qi_base = static_cast<ulong>(qi_row) * dq;
            const ulong kj_base = static_cast<ulong>(kj_row) * dq;

            float qk = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const uint d = lane + s * 32u;
                if (d < dq) qk = fmaf(__ldg(q + qi_base + d), __ldg(k + kj_base + d), qk);
            }
            const float p_val = (lane < dp) ? __ldg(pos + static_cast<ulong>(qi_row) * dp + lane) : 0.0f;
            const float sc = simd_sum(qk) * p.scale + simd_sum(p_val * r_val);
            const float prob = expf(sc - __ldg(lse + qi_row));

            const ulong oi_base = static_cast<ulong>(qi_row) * dv;
            const ulong vj_base = static_cast<ulong>(kj_row) * dv;
            float dp_ij_loc = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const uint d = lane + s * 32u;
                if (d < dv) dp_ij_loc = fmaf(__ldg(d_out + oi_base + d), __ldg(v + vj_base + d), dp_ij_loc);
            }
            const float ds = prob * (simd_sum(dp_ij_loc) - __ldg(delta + qi_row));
            if (lane < dp) dr_acc = fmaf(ds, p_val, dr_acc);
        }
    }
    if (lane < dp) {
        d_r[static_cast<ulong>(hl) * dp + lane] = dr_acc;
    }
}
