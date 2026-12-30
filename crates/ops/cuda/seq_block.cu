// Shared Inference + Training Conformer/Zipformer/Zapformer Forward Kernels for NVIDIA CUDA SM80+
// (`tensa-ops`). Backward kernels live in `seq_block_bwd.cu`.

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

static __device__ __forceinline__ float sb_fwd_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

static __device__ __forceinline__ float sb_fwd_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float sb_fwd_block_sum_256(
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

static __device__ __forceinline__ void sb_fwd_chunk_k_range(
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
        out = sb_fwd_softplus(xv - 1.0f) - 0.08f * xv - 0.3132617f;
    } else if (p.mode == 1u) {
        out = sb_fwd_softplus(xv - 4.0f) - 0.08f * xv - 0.035f;
    } else {
        out = xv * sb_fwd_sigmoid(xv - 1.0f);
    }
    y[gid] = out;
}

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
    const float tot_ss = sb_fwd_block_sum_256(ss, sg, lane, sh_warp);
    const float ir = rsqrtf(tot_ss / static_cast<float>(p.dim) + fmaxf(p.eps, 1e-12f));
    if (tid == 0u) inv_rms[r] = ir;
    const float c = ir * expf(__ldg(log_scale));
    for (uint d = tid; d < p.dim; d += 256u) {
        y[base + d] = __ldg(x + base + d) * c;
    }
}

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
    sb_fwd_chunk_k_range(i, t, p.chunk_size, p.left_chunks, j_lo, j_hi);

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
