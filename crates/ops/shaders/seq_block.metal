// Fused Conformer/Zipformer/Zapformer Sequence Block Kernels for Apple Metal 2.4 / 3.1 / 4.0
// (`tensa-ops`).
//
// Zero atomics, zero O(T^2) attention materialization, 1:1 ABI parity with
// `crates/ops/src/cpu_seq_block.rs` and `crates/ops/cuda/seq_block.cu`.

#include <metal_stdlib>
using namespace metal;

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

static inline float sb_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

static inline float sb_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float sb_block_sum_256(float val, uint sg, uint lane, threadgroup float* sh_warp) {
    float ws = simd_sum(val);
    if (lane == 0u) sh_warp[sg] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = simd_sum((lane < 8u) ? sh_warp[lane] : 0.0f);
        if (lane == 0u) sh_warp[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sh_warp[0];
}

static inline void sb_chunk_k_range(
    uint i,
    uint t,
    uint chunk_size,
    uint left_chunks,
    thread uint& j_lo,
    thread uint& j_hi
) {
    if (chunk_size == 0u) {
        j_lo = 0u;
        j_hi = t;
        return;
    }
    uint q_chunk = i / chunk_size;
    j_hi = min(t, (q_chunk + 1u) * chunk_size);
    if (left_chunks == 0u || q_chunk <= left_chunks) {
        j_lo = 0u;
    } else {
        j_lo = (q_chunk - left_chunks) * chunk_size;
    }
}

static inline void sb_chunk_q_range(
    uint j,
    uint t,
    uint chunk_size,
    uint left_chunks,
    thread uint& i_lo,
    thread uint& i_hi
) {
    if (chunk_size == 0u) {
        i_lo = 0u;
        i_hi = t;
        return;
    }
    uint k_chunk = j / chunk_size;
    i_lo = k_chunk * chunk_size;
    if (left_chunks == 0u) {
        i_hi = t;
    } else {
        i_hi = min(t, (k_chunk + left_chunks + 1u) * chunk_size);
    }
}

// ===========================================================================
// 1. Channels-last `[B, T, C]` Depthwise Conv1d (Fwd / Bwd-X / Bwd-W+Bias)
// ===========================================================================

kernel void seq_dwconv1d_fwd_f32(
    device const float* x      [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias   [[buffer(2)]],
    device float*       y      [[buffer(3)]],
    constant DepthwiseConv1dParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    const ulong total = ulong(p.batch) * ulong(p.seq_len) * ulong(p.channels);
    if (ulong(gid) >= total) return;

    const uint c = gid % p.channels;
    const uint bt = gid / p.channels;
    const uint t = bt % p.seq_len;
    const uint b = bt / p.seq_len;

    const ulong x_b_base = ulong(b) * ulong(p.seq_len) * ulong(p.channels);
    const ulong w_base = ulong(c) * ulong(p.kernel_size);
    float acc = (p.has_bias != 0u) ? bias[c] : 0.0f;
    const int lp = int(p.left_pad);
    const int t_i = int(t);
    const int seq_i = int(p.seq_len);

    for (uint k = 0u; k < p.kernel_size; ++k) {
        int st = t_i + int(k) - lp;
        if (st >= 0 && st < seq_i) {
            acc = fma(weight[w_base + k], x[x_b_base + ulong(st) * p.channels + c], acc);
        }
    }
    y[gid] = acc;
}

kernel void seq_dwconv1d_bwd_x_f32(
    device const float* dy     [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float*       dx     [[buffer(2)]],
    constant DepthwiseConv1dParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const ulong total = ulong(p.batch) * ulong(p.seq_len) * ulong(p.channels);
    if (ulong(gid) >= total) return;

    const uint c = gid % p.channels;
    const uint bt = gid / p.channels;
    const uint t = bt % p.seq_len;
    const uint b = bt / p.seq_len;

    const ulong dy_b_base = ulong(b) * ulong(p.seq_len) * ulong(p.channels);
    const ulong w_base = ulong(c) * ulong(p.kernel_size);
    float acc = 0.0f;
    const int lp = int(p.left_pad);
    const int t_i = int(t);
    const int seq_i = int(p.seq_len);

    for (uint k = 0u; k < p.kernel_size; ++k) {
        int ot = t_i + lp - int(k);
        if (ot >= 0 && ot < seq_i) {
            acc = fma(weight[w_base + k], dy[dy_b_base + ulong(ot) * p.channels + c], acc);
        }
    }
    dx[gid] = acc;
}

kernel void seq_dwconv1d_bwd_w_f32(
    device const float* dy [[buffer(0)]],
    device const float* x  [[buffer(1)]],
    device float*       dw [[buffer(2)]],
    device float*       db [[buffer(3)]],
    constant DepthwiseConv1dParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint c = tg_id / p.kernel_size;
    const uint k = tg_id - c * p.kernel_size;
    if (c >= p.channels) return;

    const ulong bt_total = ulong(p.batch) * ulong(p.seq_len);
    const int lp = int(p.left_pad);
    const int seq_i = int(p.seq_len);
    const bool do_bias = (k == 0u) && (p.has_bias != 0u);

    float acc_w = 0.0f;
    float acc_b = 0.0f;
    for (ulong idx = ulong(tid); idx < bt_total; idx += 256ul) {
        uint b = uint(idx / ulong(p.seq_len));
        uint t = uint(idx - ulong(b) * ulong(p.seq_len));
        ulong off = idx * ulong(p.channels) + c;
        float dy_v = dy[off];
        if (do_bias) acc_b += dy_v;
        int st = int(t) + int(k) - lp;
        if (st >= 0 && st < seq_i) {
            ulong x_off = (ulong(b) * ulong(p.seq_len) + ulong(st)) * ulong(p.channels) + c;
            acc_w = fma(dy_v, x[x_off], acc_w);
        }
    }

    threadgroup float sh_warp[8];
    float tot_w = sb_block_sum_256(acc_w, sg, lane, sh_warp);
    if (tid == 0u) dw[tg_id] = tot_w;
    if (do_bias) {
        float tot_b = sb_block_sum_256(acc_b, sg, lane, sh_warp);
        if (tid == 0u) db[c] = tot_b;
    }
}

// ===========================================================================
// 2. Fused SwooshR / SwooshL / Swash Activations
// ===========================================================================

kernel void seq_swoosh_fwd_f32(
    device const float* x [[buffer(0)]],
    device float*       y [[buffer(1)]],
    constant SwooshParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float xv = x[gid];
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

kernel void seq_swoosh_bwd_f32(
    device const float* dy [[buffer(0)]],
    device const float* x  [[buffer(1)]],
    device float*       dx [[buffer(2)]],
    constant SwooshParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float xv = x[gid];
    float g;
    if (p.mode == 0u) {
        g = sb_sigmoid(xv - 1.0f) - 0.08f;
    } else if (p.mode == 1u) {
        g = sb_sigmoid(xv - 4.0f) - 0.08f;
    } else {
        float s = sb_sigmoid(xv - 1.0f);
        g = s * (1.0f + xv * (1.0f - s));
    }
    dx[gid] = dy[gid] * g;
}

// ===========================================================================
// 3. Fused BiasNorm (Fwd + Atomic-Free 2-Pass Bwd)
// ===========================================================================

kernel void seq_bias_norm_fwd_f32(
    device const float* x         [[buffer(0)]],
    device const float* bias      [[buffer(1)]],
    device const float* log_scale [[buffer(2)]],
    device float*       y         [[buffer(3)]],
    device float*       inv_rms   [[buffer(4)]],
    constant BiasNormParams& p    [[buffer(5)]],
    uint r    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (r >= p.rows) return;
    const ulong base = ulong(r) * ulong(p.dim);
    float ss = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        float diff = x[base + d] - bias[d];
        ss = fma(diff, diff, ss);
    }
    threadgroup float sh_warp[8];
    float tot_ss = sb_block_sum_256(ss, sg, lane, sh_warp);
    float ir = rsqrt(tot_ss / float(p.dim) + max(p.eps, 1e-12f));
    if (tid == 0u) inv_rms[r] = ir;
    float c = ir * exp(log_scale[0]);
    for (uint d = tid; d < p.dim; d += 256u) {
        y[base + d] = x[base + d] * c;
    }
}

kernel void seq_bias_norm_bwd_dx_f32(
    device const float* dy          [[buffer(0)]],
    device const float* x           [[buffer(1)]],
    device const float* bias        [[buffer(2)]],
    device const float* log_scale   [[buffer(3)]],
    device const float* inv_rms     [[buffer(4)]],
    device float*       dx          [[buffer(5)]],
    device float*       row_scratch [[buffer(6)]],
    constant BiasNormParams& p      [[buffer(7)]],
    uint r    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (r >= p.rows) return;
    const ulong base = ulong(r) * ulong(p.dim);
    float s_loc = 0.0f;
    for (uint d = tid; d < p.dim; d += 256u) {
        s_loc = fma(dy[base + d], x[base + d], s_loc);
    }
    threadgroup float sh_warp[8];
    float s = sb_block_sum_256(s_loc, sg, lane, sh_warp);
    float ir = inv_rms[r];
    float scale = exp(log_scale[0]);
    float c = ir * scale;
    float alpha = scale * s * (ir * ir * ir) / float(p.dim);
    if (tid == 0u) {
        row_scratch[r] = alpha;
        row_scratch[p.rows + r] = c * s;
    }
    for (uint d = tid; d < p.dim; d += 256u) {
        dx[base + d] = c * dy[base + d] - alpha * (x[base + d] - bias[d]);
    }
}

kernel void seq_bias_norm_bwd_param_f32(
    device const float* x           [[buffer(0)]],
    device const float* bias        [[buffer(1)]],
    device const float* row_scratch [[buffer(2)]],
    device float*       d_bias      [[buffer(3)]],
    device float*       d_log_scale [[buffer(4)]],
    constant BiasNormParams& p      [[buffer(5)]],
    uint col  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_warp[8];
    if (col < p.dim) {
        float bd = bias[col];
        float acc = 0.0f;
        for (uint r = tid; r < p.rows; r += 256u) {
            acc = fma(row_scratch[r], x[ulong(r) * ulong(p.dim) + col] - bd, acc);
        }
        float tot = sb_block_sum_256(acc, sg, lane, sh_warp);
        if (tid == 0u) d_bias[col] = tot;
    } else if (col == p.dim) {
        float acc = 0.0f;
        for (uint r = tid; r < p.rows; r += 256u) {
            acc += row_scratch[p.rows + r];
        }
        float tot = sb_block_sum_256(acc, sg, lane, sh_warp);
        if (tid == 0u) d_log_scale[0] = tot;
    }
}

// ===========================================================================
// 4. O(T)-Memory Fused Relative-Position Chunked-Causal FlashAttention
//    (1 simdgroup / 32 threads per row, 4 simdgroups = 128 threads per TG)
// ===========================================================================

kernel void seq_rel_pos_sdpa_fwd_f32(
    device const float* q      [[buffer(0)]],
    device const float* k      [[buffer(1)]],
    device const float* v      [[buffer(2)]],
    device const float* pos    [[buffer(3)]],
    device const float* r_proj [[buffer(4)]],
    device float*       out    [[buffer(5)]],
    device float*       lse    [[buffer(6)]],
    constant RelPosSdpaParams& p [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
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
    const ulong q_base = ulong(row_idx) * ulong(dq);
    for (uint s = 0u; s < 4u; ++s) {
        uint d = lane + s * 32u;
        if (d < dq) q_reg[s] = q[q_base + d];
    }
    float p_reg = (dp > 0u && lane < dp) ? pos[ulong(row_idx) * ulong(dp) + lane] : 0.0f;

    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY;
    float l = 0.0f;

    for (uint j = j_lo; j < j_hi; ++j) {
        const ulong kj_base = ulong(bh * t + j) * ulong(dq);
        float qk = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            uint d = lane + s * 32u;
            if (d < dq) qk = fma(q_reg[s], k[kj_base + d], qk);
        }
        float pr = 0.0f;
        if (dp > 0u && lane < dp) {
            uint lag = i + (t - 1u) - j;
            pr = p_reg * r_proj[ulong(hi * n_lags + lag) * ulong(dp) + lane];
        }
        float sc = simd_sum(qk) * p.scale + ((dp > 0u) ? simd_sum(pr) : 0.0f);

        float m_new = fmax(m, sc);
        float alpha = exp(m - m_new);
        float w = exp(sc - m_new);
        l = l * alpha + w;
        const ulong vj_base = ulong(bh * t + j) * ulong(dv);
        for (uint s = 0u; s < 4u; ++s) {
            uint d = lane + s * 32u;
            if (d < dv) o_reg[s] = fma(w, v[vj_base + d], o_reg[s] * alpha);
        }
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const ulong o_base = ulong(row_idx) * ulong(dv);
    for (uint s = 0u; s < 4u; ++s) {
        uint d = lane + s * 32u;
        if (d < dv) out[o_base + d] = o_reg[s] * inv_l;
    }
    if (lane == 0u) {
        lse[row_idx] = (l > 0.0f) ? (m + log(l)) : -INFINITY;
    }
}

kernel void seq_rel_pos_sdpa_bwd_dq_dp_f32(
    device const float* q      [[buffer(0)]],
    device const float* k      [[buffer(1)]],
    device const float* v      [[buffer(2)]],
    device const float* pos    [[buffer(3)]],
    device const float* r_proj [[buffer(4)]],
    device const float* out    [[buffer(5)]],
    device const float* lse    [[buffer(6)]],
    device const float* d_out  [[buffer(7)]],
    device float*       delta  [[buffer(8)]],
    device float*       d_q    [[buffer(9)]],
    device float*       d_p    [[buffer(10)]],
    constant RelPosSdpaParams& p [[buffer(11)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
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
    const ulong q_base = ulong(row_idx) * ulong(dq);
    for (uint s = 0u; s < 4u; ++s) {
        uint d = lane + s * 32u;
        if (d < dq) q_reg[s] = q[q_base + d];
    }
    float do_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float di_loc = 0.0f;
    const ulong o_base = ulong(row_idx) * ulong(dv);
    for (uint s = 0u; s < 4u; ++s) {
        uint d = lane + s * 32u;
        if (d < dv) {
            float dov = d_out[o_base + d];
            do_reg[s] = dov;
            di_loc = fma(dov, out[o_base + d], di_loc);
        }
    }
    float di = simd_sum(di_loc);
    if (lane == 0u) delta[row_idx] = di;
    float lse_i = lse[row_idx];
    float p_reg = (dp > 0u && lane < dp) ? pos[ulong(row_idx) * ulong(dp) + lane] : 0.0f;

    float dq_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dp_acc = 0.0f;

    for (uint j = j_lo; j < j_hi; ++j) {
        const ulong kj_base = ulong(bh * t + j) * ulong(dq);
        const ulong vj_base = ulong(bh * t + j) * ulong(dv);
        float qk = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            uint d = lane + s * 32u;
            if (d < dq) qk = fma(q_reg[s], k[kj_base + d], qk);
        }
        float r_val = 0.0f;
        float pr = 0.0f;
        if (dp > 0u && lane < dp) {
            uint lag = i + (t - 1u) - j;
            r_val = r_proj[ulong(hi * n_lags + lag) * ulong(dp) + lane];
            pr = p_reg * r_val;
        }
        float sc = simd_sum(qk) * p.scale + ((dp > 0u) ? simd_sum(pr) : 0.0f);
        float prob = exp(sc - lse_i);

        float dp_ij_loc = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            uint d = lane + s * 32u;
            if (d < dv) dp_ij_loc = fma(do_reg[s], v[vj_base + d], dp_ij_loc);
        }
        float ds = prob * (simd_sum(dp_ij_loc) - di);
        float ds_s = ds * p.scale;
        for (uint s = 0u; s < 4u; ++s) {
            uint d = lane + s * 32u;
            if (d < dq) dq_acc[s] = fma(ds_s, k[kj_base + d], dq_acc[s]);
        }
        if (dp > 0u && lane < dp) {
            dp_acc = fma(ds, r_val, dp_acc);
        }
    }

    for (uint s = 0u; s < 4u; ++s) {
        uint d = lane + s * 32u;
        if (d < dq) d_q[q_base + d] = dq_acc[s];
    }
    if (dp > 0u && lane < dp) {
        d_p[ulong(row_idx) * ulong(dp) + lane] = dp_acc;
    }
}

kernel void seq_rel_pos_sdpa_bwd_dk_dv_f32(
    device const float* q      [[buffer(0)]],
    device const float* k      [[buffer(1)]],
    device const float* v      [[buffer(2)]],
    device const float* pos    [[buffer(3)]],
    device const float* r_proj [[buffer(4)]],
    device const float* lse    [[buffer(5)]],
    device const float* d_out  [[buffer(6)]],
    device const float* delta  [[buffer(7)]],
    device float*       d_k    [[buffer(8)]],
    device float*       d_v    [[buffer(9)]],
    constant RelPosSdpaParams& p [[buffer(10)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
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
    const ulong k_base = ulong(row_idx) * ulong(dq);
    for (uint s = 0u; s < 4u; ++s) {
        uint d = lane + s * 32u;
        if (d < dq) k_reg[s] = k[k_base + d];
    }
    float v_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const ulong v_base = ulong(row_idx) * ulong(dv);
    for (uint s = 0u; s < 4u; ++s) {
        uint d = lane + s * 32u;
        if (d < dv) v_reg[s] = v[v_base + d];
    }

    float dk_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dv_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint i = i_lo; i < i_hi; ++i) {
        const uint qi_row = bh * t + i;
        const ulong qi_base = ulong(qi_row) * ulong(dq);
        const ulong oi_base = ulong(qi_row) * ulong(dv);

        float qk = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            uint d = lane + s * 32u;
            if (d < dq) qk = fma(q[qi_base + d], k_reg[s], qk);
        }
        float pr = 0.0f;
        if (dp > 0u && lane < dp) {
            uint lag = i + (t - 1u) - j;
            pr = pos[ulong(qi_row) * ulong(dp) + lane]
                * r_proj[ulong(hi * n_lags + lag) * ulong(dp) + lane];
        }
        float sc = simd_sum(qk) * p.scale + ((dp > 0u) ? simd_sum(pr) : 0.0f);
        float prob = exp(sc - lse[qi_row]);

        float dp_ij_loc = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            uint d = lane + s * 32u;
            if (d < dv) dp_ij_loc = fma(d_out[oi_base + d], v_reg[s], dp_ij_loc);
        }
        float ds_s = prob * (simd_sum(dp_ij_loc) - delta[qi_row]) * p.scale;

        for (uint s = 0u; s < 4u; ++s) {
            uint d = lane + s * 32u;
            if (d < dv) dv_acc[s] = fma(prob, d_out[oi_base + d], dv_acc[s]);
            if (d < dq) dk_acc[s] = fma(ds_s, q[qi_base + d], dk_acc[s]);
        }
    }

    for (uint s = 0u; s < 4u; ++s) {
        uint d = lane + s * 32u;
        if (d < dq) d_k[k_base + d] = dk_acc[s];
        if (d < dv) d_v[v_base + d] = dv_acc[s];
    }
}

kernel void seq_rel_pos_sdpa_bwd_dr_f32(
    device const float* q      [[buffer(0)]],
    device const float* k      [[buffer(1)]],
    device const float* v      [[buffer(2)]],
    device const float* pos    [[buffer(3)]],
    device const float* r_proj [[buffer(4)]],
    device const float* lse    [[buffer(5)]],
    device const float* d_out  [[buffer(6)]],
    device const float* delta  [[buffer(7)]],
    device float*       d_r    [[buffer(8)]],
    constant RelPosSdpaParams& p [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint dp = p.p_dim;
    if (dp == 0u) return;
    const uint t = p.seq_len;
    const uint n_lags = 2u * t - 1u;
    const uint hl = tg_id * 4u + sg;
    if (hl >= p.heads * n_lags) return;

    const uint hi = hl / n_lags;
    const uint lag = hl - hi * n_lags;
    const uint dq = p.q_dim;
    const uint dv = p.v_dim;

    const int diff = int(lag) - int(t - 1u);
    const uint i_start = uint(max(0, diff));
    const uint i_end = uint(max(0, min(int(t), int(t) + diff)));
    const float r_val = (lane < dp) ? r_proj[ulong(hl) * ulong(dp) + lane] : 0.0f;

    float dr_acc = 0.0f;
    for (uint bi = 0u; bi < p.batch; ++bi) {
        const uint bh = bi * p.heads + hi;
        for (uint i = i_start; i < i_end; ++i) {
            const uint j = uint(int(i) - diff);
            uint j_lo, j_hi;
            sb_chunk_k_range(i, t, p.chunk_size, p.left_chunks, j_lo, j_hi);
            if (j < j_lo || j >= j_hi) continue;

            const uint qi_row = bh * t + i;
            const uint kj_row = bh * t + j;
            const ulong qi_base = ulong(qi_row) * ulong(dq);
            const ulong kj_base = ulong(kj_row) * ulong(dq);

            float qk = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                uint d = lane + s * 32u;
                if (d < dq) qk = fma(q[qi_base + d], k[kj_base + d], qk);
            }
            float p_val = (lane < dp) ? pos[ulong(qi_row) * ulong(dp) + lane] : 0.0f;
            float sc = simd_sum(qk) * p.scale + simd_sum(p_val * r_val);
            float prob = exp(sc - lse[qi_row]);

            const ulong oi_base = ulong(qi_row) * ulong(dv);
            const ulong vj_base = ulong(kj_row) * ulong(dv);
            float dp_ij_loc = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                uint d = lane + s * 32u;
                if (d < dv) dp_ij_loc = fma(d_out[oi_base + d], v[vj_base + d], dp_ij_loc);
            }
            float ds = prob * (simd_sum(dp_ij_loc) - delta[qi_row]);
            if (lane < dp) dr_acc = fma(ds, p_val, dr_acc);
        }
    }
    if (lane < dp) {
        d_r[ulong(hl) * ulong(dp) + lane] = dr_acc;
    }
}
