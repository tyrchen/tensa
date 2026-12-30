// Shared Inference + Training Conformer/Zipformer/Zapformer Forward Kernels for Apple Metal
// 2.4 / 3.1 / 4.0 (`tensa-ops`).
//
// Compiled under `infer-bf16`, `infer-f32`, `infer-audio`, and `train` so pure-inference engines
// and autograd training share the exact same forward kernel binaries with zero train-serve drift.
// Backward kernels live in `seq_block_bwd.metal` (`train` feature only).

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

static inline float sb_fwd_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

static inline float sb_fwd_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float sb_fwd_block_sum_256(
    float val,
    uint sg,
    uint lane,
    threadgroup float* sh_warp
) {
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

static inline void sb_fwd_chunk_k_range(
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

// ===========================================================================
// 1. Channels-last `[B, T, C]` Depthwise Conv1d Forward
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

// ===========================================================================
// 2. Fused SwooshR / SwooshL / Swash Forward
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
        out = sb_fwd_softplus(xv - 1.0f) - 0.08f * xv - 0.3132617f;
    } else if (p.mode == 1u) {
        out = sb_fwd_softplus(xv - 4.0f) - 0.08f * xv - 0.035f;
    } else {
        out = xv * sb_fwd_sigmoid(xv - 1.0f);
    }
    y[gid] = out;
}

// ===========================================================================
// 3. Fused BiasNorm Forward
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
    float tot_ss = sb_fwd_block_sum_256(ss, sg, lane, sh_warp);
    float ir = rsqrt(tot_ss / float(p.dim) + max(p.eps, 1e-12f));
    if (tid == 0u) inv_rms[r] = ir;
    float c = ir * exp(log_scale[0]);
    for (uint d = tid; d < p.dim; d += 256u) {
        y[base + d] = x[base + d] * c;
    }
}

// ===========================================================================
// 4. O(T)-Memory Fused Relative-Position Chunked-Causal FlashAttention Forward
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
    sb_fwd_chunk_k_range(i, t, p.chunk_size, p.left_chunks, j_lo, j_hi);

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
