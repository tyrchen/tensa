#include "common.cuh"

// Mamba-2 Selective State Space (SSD) Training Forward & Backward CUDA Kernels
// (`clade:DES-545` §2.3 #7, §4.4; `clade:PLAN-125` PR-5.2)
// Roofline-optimized for NVIDIA Ampere / Hopper / Blackwell (SM80+):
// - mamba2_chunked_ssd_fwd_f32: 4 warps/CTA covering 4 `pd` values of `(b, h)` with warp-shuffle
//   reduction across `n_state` -> ZERO atomics on `y_out`.
// - mamba2_chunked_ssd_bwd_f32: 4 warps/CTA covering 4 `pd` values with shared-memory `h_prev`
//   checkpoint buffer (ZERO local-memory spill), ZERO atomics on `d_u`, 64x fewer `d_dt` atomics,
//   and 4x fewer `d_b`/`d_c`/`d_a`/`d_d` atomics.
// - mamba2_grouped_rmsnorm_gated_{fwd,bwd}_f32: 1 warp per `(row, group)` coalesced streaming.

#define MAMBA2_BWD_CHUNK_MAX 32u

struct Mamba2ConvTrainParams {
    uint batch;
    uint seq_len;
    uint channels;
    uint kernel_size;
    uint has_bias;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Mamba2SsdTrainParams {
    uint batch;
    uint seq_len;
    uint num_heads;
    uint head_dim;
    uint n_groups;
    uint n_state;
    uint chunk_size;
    uint num_chunks;
};

struct Mamba2GatedNormTrainParams {
    uint rows;
    uint d_inner;
    uint n_groups;
    float eps;
};

TENSA_KERNEL_BOUNDS(256, 4) mamba2_conv1d_silu_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ pre_silu,
    float* __restrict__ out,
    const Mamba2ConvTrainParams p
) {
    const uint total = p.batch * p.seq_len * p.channels;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;

    const uint c = gid % p.channels;
    const uint tmp = gid / p.channels;
    const uint t = tmp % p.seq_len;
    const uint b = tmp / p.seq_len;
    const long long b_base = static_cast<long long>(b) * p.seq_len * p.channels;
    const long long w_base = static_cast<long long>(c) * p.kernel_size;

    float acc = (p.has_bias != 0u) ? __ldg(bias + c) : 0.0f;
    for (uint k = 0u; k < p.kernel_size; ++k) {
        const int src_t = static_cast<int>(t) + static_cast<int>(k) + 1 - static_cast<int>(p.kernel_size);
        if (src_t >= 0) {
            acc = fmaf(__ldg(x + b_base + static_cast<long long>(src_t) * p.channels + c),
                       __ldg(w + w_base + k), acc);
        }
    }
    pre_silu[gid] = acc;
    out[gid] = acc / (1.0f + __expf(-acc));
}

TENSA_KERNEL_BOUNDS(256, 4) mamba2_conv1d_silu_bwd_dx_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ pre_silu,
    const float* __restrict__ dy,
    float* __restrict__ d_pre_out,
    const Mamba2ConvTrainParams p
) {
    const uint total = p.batch * p.seq_len * p.channels;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;

    const float pre = __ldg(pre_silu + gid);
    const float sig = 1.0f / (1.0f + __expf(-pre));
    d_pre_out[gid] = __ldg(dy + gid) * sig * (1.0f + pre * (1.0f - sig));
}

TENSA_KERNEL_BOUNDS(256, 4) mamba2_conv1d_silu_bwd_scatter_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ d_pre,
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ dx,
    float* __restrict__ dw,
    float* __restrict__ db,
    const Mamba2ConvTrainParams p
) {
    const uint total = p.batch * p.seq_len * p.channels;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;

    const uint c = gid % p.channels;
    const uint tmp = gid / p.channels;
    const uint t = tmp % p.seq_len;
    const uint b = tmp / p.seq_len;
    const long long b_base = static_cast<long long>(b) * p.seq_len * p.channels;
    const long long w_base = static_cast<long long>(c) * p.kernel_size;

    float gx = 0.0f;
    for (uint k = 0u; k < p.kernel_size; ++k) {
        const uint out_t = t + (p.kernel_size - 1u) - k;
        if (out_t < p.seq_len) {
            gx = fmaf(__ldg(d_pre + b_base + static_cast<long long>(out_t) * p.channels + c),
                      __ldg(w + w_base + k), gx);
        }
    }
    dx[gid] = gx;

    const float dp = __ldg(d_pre + gid);
    if (p.has_bias != 0u) {
        atomicAdd(db + c, dp);
    }
    for (uint k = 0u; k < p.kernel_size; ++k) {
        const int src_t = static_cast<int>(t) + static_cast<int>(k) + 1 - static_cast<int>(p.kernel_size);
        if (src_t >= 0) {
            const float xv = __ldg(x + b_base + static_cast<long long>(src_t) * p.channels + c);
            atomicAdd(dw + w_base + k, dp * xv);
        }
    }
}

// 4 warps (128 threads) per CTA: grid = (batch * num_heads, ceil(head_dim / 4), 1), block = (128, 1, 1).
// Warp `w` owns `pd = blockIdx.y * 4 + w`, lanes span `n_state` -> ZERO atomics on `y_out`.
TENSA_KERNEL_BOUNDS(128, 4) mamba2_chunked_ssd_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ u,
    const float* __restrict__ dt,
    const float* __restrict__ a_neg,
    const float* __restrict__ b_mat,
    const float* __restrict__ c_mat,
    const float* __restrict__ d_skip,
    float* __restrict__ chunk_states,
    float* __restrict__ y_out,
    const Mamba2SsdTrainParams p
) {
    const uint bh = threadgroup_position_in_grid().x;
    if (bh >= p.batch * p.num_heads) return;
    const uint h = bh % p.num_heads;
    const uint b = bh / p.num_heads;
    const uint heads_per_grp = p.num_heads / p.n_groups;
    const uint g = h / heads_per_grp;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint pd = threadgroup_position_in_grid().y * 4u + warp_id;
    if (pd >= p.head_dim) return;

    const float d_val = __ldg(d_skip + h);

    if (p.n_state <= 32u) {
        const bool valid_n = (lane < p.n_state);
        const float a_val = valid_n ? __ldg(a_neg + static_cast<long long>(h) * p.n_state + lane) : 0.0f;
        float h_state = 0.0f;

        for (uint t = 0u; t < p.seq_len; ++t) {
            if ((t % p.chunk_size) == 0u && valid_n) {
                const uint c_idx = t / p.chunk_size;
                const long long cs_idx =
                    (((static_cast<long long>(b) * p.num_chunks + c_idx) * p.num_heads + h) * p.head_dim + pd) * p.n_state + lane;
                chunk_states[cs_idx] = h_state;
            }
            const long long dt_idx = (static_cast<long long>(b) * p.seq_len + t) * p.num_heads + h;
            const long long u_idx = dt_idx * p.head_dim + pd;
            const float dt_v = __ldg(dt + dt_idx);
            const float u_v = __ldg(u + u_idx);

            float contrib = 0.0f;
            if (valid_n) {
                const long long bc_idx = ((static_cast<long long>(b) * p.seq_len + t) * p.n_groups + g) * p.n_state + lane;
                const float b_v = __ldg(b_mat + bc_idx);
                const float c_v = __ldg(c_mat + bc_idx);
                h_state = fmaf(__expf(dt_v * a_val), h_state, dt_v * b_v * u_v);
                contrib = c_v * h_state;
            }
            const float y_val = simd_sum(contrib);
            if (lane == 0u) {
                y_out[u_idx] = fmaf(d_val, u_v, y_val);
            }
        }
        return;
    }

    // General `n_state > 32`: tile `n_state` in 32-wide strips with zero atomics on `y_out`.
    for (uint n_base = 0u; n_base < p.n_state; n_base += 32u) {
        const uint n = n_base + lane;
        const bool valid_n = (n < p.n_state);
        const float a_val = valid_n ? __ldg(a_neg + static_cast<long long>(h) * p.n_state + n) : 0.0f;
        float h_state = 0.0f;

        for (uint t = 0u; t < p.seq_len; ++t) {
            if ((t % p.chunk_size) == 0u && valid_n) {
                const uint c_idx = t / p.chunk_size;
                const long long cs_idx =
                    (((static_cast<long long>(b) * p.num_chunks + c_idx) * p.num_heads + h) * p.head_dim + pd) * p.n_state + n;
                chunk_states[cs_idx] = h_state;
            }
            const long long dt_idx = (static_cast<long long>(b) * p.seq_len + t) * p.num_heads + h;
            const long long u_idx = dt_idx * p.head_dim + pd;
            const float dt_v = __ldg(dt + dt_idx);
            const float u_v = __ldg(u + u_idx);

            float contrib = 0.0f;
            if (valid_n) {
                const long long bc_idx = ((static_cast<long long>(b) * p.seq_len + t) * p.n_groups + g) * p.n_state + n;
                const float b_v = __ldg(b_mat + bc_idx);
                const float c_v = __ldg(c_mat + bc_idx);
                h_state = fmaf(__expf(dt_v * a_val), h_state, dt_v * b_v * u_v);
                contrib = c_v * h_state;
            }
            const float y_val = simd_sum(contrib);
            if (lane == 0u) {
                if (n_base == 0u) {
                    y_out[u_idx] = fmaf(d_val, u_v, y_val);
                } else {
                    y_out[u_idx] += y_val;
                }
            }
        }
    }
}

// 4 warps (128 threads) per CTA: grid = (batch * num_heads, ceil(head_dim / 4), 1), block = (128, 1, 1).
// Shared-memory `h_prev` buffer eliminates local-memory spill; ZERO `d_u` atomics; 4x*N fewer `d_dt` atomics.
TENSA_KERNEL_BOUNDS(128, 2) mamba2_chunked_ssd_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ u,
    const float* __restrict__ dt,
    const float* __restrict__ a_neg,
    const float* __restrict__ b_mat,
    const float* __restrict__ c_mat,
    const float* __restrict__ d_skip,
    const float* __restrict__ chunk_states,
    const float* __restrict__ dy,
    float* __restrict__ d_u,
    float* __restrict__ d_dt,
    float* __restrict__ d_a,
    float* __restrict__ d_b,
    float* __restrict__ d_c,
    float* __restrict__ d_d,
    const Mamba2SsdTrainParams p
) {
    const uint bh = threadgroup_position_in_grid().x;
    if (bh >= p.batch * p.num_heads) return;
    const uint h = bh % p.num_heads;
    const uint b = bh / p.num_heads;
    const uint heads_per_grp = p.num_heads / p.n_groups;
    const uint g = h / heads_per_grp;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint pd = threadgroup_position_in_grid().y * 4u + warp_id;
    const bool active_pd = (pd < p.head_dim);

    __shared__ float s_h_prev[4][MAMBA2_BWD_CHUNK_MAX][33];
    __shared__ float s_db[4][32];
    __shared__ float s_dc[4][32];
    __shared__ float s_dt[4];
    __shared__ float s_da[4][32];
    __shared__ float s_dd[4];

    const float d_val = __ldg(d_skip + h);
    float dd_acc = 0.0f;

    for (uint n_base = 0u; n_base < p.n_state; n_base += 32u) {
        const uint n = n_base + lane;
        const bool valid_n = (n < p.n_state);
        const bool active = active_pd && valid_n;
        const float a_val = valid_n ? __ldg(a_neg + static_cast<long long>(h) * p.n_state + n) : 0.0f;

        float dh_next = 0.0f;
        float da_acc = 0.0f;

        for (int ci = static_cast<int>(p.num_chunks) - 1; ci >= 0; --ci) {
            const uint c_idx = static_cast<uint>(ci);
            const uint t_start = c_idx * p.chunk_size;
            if (t_start >= p.seq_len) continue;
            const uint t_end = min(t_start + p.chunk_size, p.seq_len);
            const uint c_len = t_end - t_start;

            if (active) {
                const long long cs_idx =
                    (((static_cast<long long>(b) * p.num_chunks + c_idx) * p.num_heads + h) * p.head_dim + pd) * p.n_state + n;
                float h_cur = __ldg(chunk_states + cs_idx);
                for (uint l = 0u; l < c_len; ++l) {
                    s_h_prev[warp_id][l][lane] = h_cur;
                    const uint t = t_start + l;
                    const long long dt_idx = (static_cast<long long>(b) * p.seq_len + t) * p.num_heads + h;
                    const long long u_idx = dt_idx * p.head_dim + pd;
                    const long long bc_idx = ((static_cast<long long>(b) * p.seq_len + t) * p.n_groups + g) * p.n_state + n;
                    const float dt_v = __ldg(dt + dt_idx);
                    const float u_v = __ldg(u + u_idx);
                    const float b_v = __ldg(b_mat + bc_idx);
                    h_cur = fmaf(__expf(dt_v * a_val), h_cur, dt_v * b_v * u_v);
                }
            }

            for (int li = static_cast<int>(c_len) - 1; li >= 0; --li) {
                const uint l = static_cast<uint>(li);
                const uint t = t_start + l;
                const long long dt_idx = (static_cast<long long>(b) * p.seq_len + t) * p.num_heads + h;
                const long long u_idx = dt_idx * p.head_dim + (active_pd ? pd : 0u);
                const long long bc_base = ((static_cast<long long>(b) * p.seq_len + t) * p.n_groups + g) * p.n_state + n_base;

                float dc_v = 0.0f;
                float db_v = 0.0f;
                float du_part = 0.0f;
                float g_dt_part = 0.0f;

                if (active_pd) {
                    const float dt_v = __ldg(dt + dt_idx);
                    const float u_v = __ldg(u + u_idx);
                    const float dy_v = __ldg(dy + u_idx);

                    if (valid_n) {
                        const float b_v = __ldg(b_mat + bc_base + lane);
                        const float c_v = __ldg(c_mat + bc_base + lane);
                        const float decay = __expf(dt_v * a_val);
                        const float h_prev = s_h_prev[warp_id][l][lane];
                        const float h_now = fmaf(decay, h_prev, dt_v * b_v * u_v);
                        const float dh = fmaf(dy_v, c_v, dh_next);

                        dc_v = dy_v * h_now;
                        db_v = dh * dt_v * u_v;
                        du_part = dh * dt_v * b_v;
                        g_dt_part = dh * (decay * a_val * h_prev + b_v * u_v);
                        da_acc = fmaf(dh * decay * dt_v, h_prev, da_acc);
                        dh_next = dh * decay;
                    }

                    const float du_sum = simd_sum(du_part);
                    if (lane == 0u) {
                        if (n_base == 0u) {
                            d_u[u_idx] = fmaf(dy_v, d_val, du_sum);
                            dd_acc = fmaf(dy_v, u_v, dd_acc);
                        } else {
                            d_u[u_idx] += du_sum;
                        }
                    }
                }

                const float g_dt_w = simd_sum(g_dt_part);
                s_db[warp_id][lane] = db_v;
                s_dc[warp_id][lane] = dc_v;
                if (lane == 0u) s_dt[warp_id] = g_dt_w;
                __syncthreads();

                if (warp_id == 0u) {
                    if (valid_n) {
                        atomicAdd(d_b + bc_base + lane,
                                  s_db[0][lane] + s_db[1][lane] + s_db[2][lane] + s_db[3][lane]);
                        atomicAdd(d_c + bc_base + lane,
                                  s_dc[0][lane] + s_dc[1][lane] + s_dc[2][lane] + s_dc[3][lane]);
                    }
                    if (lane == 0u) {
                        atomicAdd(d_dt + dt_idx, s_dt[0] + s_dt[1] + s_dt[2] + s_dt[3]);
                    }
                }
                __syncthreads();
            }
        }

        s_da[warp_id][lane] = active ? da_acc : 0.0f;
        __syncthreads();
        if (warp_id == 0u && valid_n) {
            atomicAdd(d_a + static_cast<long long>(h) * p.n_state + n,
                      s_da[0][lane] + s_da[1][lane] + s_da[2][lane] + s_da[3][lane]);
        }
        __syncthreads();
    }

    if (lane == 0u) s_dd[warp_id] = active_pd ? dd_acc : 0.0f;
    __syncthreads();
    if (tid == 0u) {
        atomicAdd(d_d + h, s_dd[0] + s_dd[1] + s_dd[2] + s_dd[3]);
    }
}

// 8 warps (256 threads) per CTA, 1 warp per `(row, group)`.
TENSA_KERNEL_BOUNDS(256, 4) mamba2_grouped_rmsnorm_gated_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ z,
    const float* __restrict__ w,
    float* __restrict__ inv_rms_out,
    float* __restrict__ y_out,
    const Mamba2GatedNormTrainParams p
) {
    const uint total_rg = p.rows * p.n_groups;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint rg = (threadgroup_position_in_grid().x << 3) + (tid >> 5);
    if (rg >= total_rg) return;

    const uint g = rg % p.n_groups;
    const uint row = rg / p.n_groups;
    const uint gs = p.d_inner / p.n_groups;
    const long long base = static_cast<long long>(row) * p.d_inner + static_cast<long long>(g) * gs;
    const long long w_base = static_cast<long long>(g) * gs;

    float sq = 0.0f;
    for (uint j = lane; j < gs; j += 32u) {
        const float xv = __ldg(x + base + j);
        const float zv = __ldg(z + base + j);
        const float uv = xv * (zv / (1.0f + __expf(-zv)));
        sq = fmaf(uv, uv, sq);
    }
    const float inv_rms = rsqrtf(simd_sum(sq) / static_cast<float>(gs) + p.eps);
    if (lane == 0u) inv_rms_out[rg] = inv_rms;
    for (uint j = lane; j < gs; j += 32u) {
        const float xv = __ldg(x + base + j);
        const float zv = __ldg(z + base + j);
        const float uv = xv * (zv / (1.0f + __expf(-zv)));
        y_out[base + j] = uv * inv_rms * __ldg(w + w_base + j);
    }
}

// 8 warps (256 threads) per CTA, 1 warp per `(row, group)`.
TENSA_KERNEL_BOUNDS(256, 4) mamba2_grouped_rmsnorm_gated_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ z,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms_in,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    float* __restrict__ dz,
    float* __restrict__ dw,
    const Mamba2GatedNormTrainParams p
) {
    const uint total_rg = p.rows * p.n_groups;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint rg = (threadgroup_position_in_grid().x << 3) + (tid >> 5);
    if (rg >= total_rg) return;

    const uint g = rg % p.n_groups;
    const uint row = rg / p.n_groups;
    const uint gs = p.d_inner / p.n_groups;
    const long long base = static_cast<long long>(row) * p.d_inner + static_cast<long long>(g) * gs;
    const long long w_base = static_cast<long long>(g) * gs;
    const float inv_rms = __ldg(inv_rms_in + rg);

    float dot = 0.0f;
    for (uint j = lane; j < gs; j += 32u) {
        const float xv = __ldg(x + base + j);
        const float zv = __ldg(z + base + j);
        const float uv = xv * (zv / (1.0f + __expf(-zv)));
        const float dyw = __ldg(dy + base + j) * __ldg(w + w_base + j);
        dot = fmaf(dyw, uv, dot);
    }
    const float coeff = (inv_rms * inv_rms / static_cast<float>(gs)) * simd_sum(dot);

    for (uint j = lane; j < gs; j += 32u) {
        const float xv = __ldg(x + base + j);
        const float zv = __ldg(z + base + j);
        const float sig = 1.0f / (1.0f + __expf(-zv));
        const float silu_z = zv * sig;
        const float dsilu_z = sig * (1.0f + zv * (1.0f - sig));
        const float uv = xv * silu_z;
        const float dyv = __ldg(dy + base + j);
        const float wv = __ldg(w + w_base + j);
        const float du = inv_rms * (dyv * wv - uv * coeff);
        dx[base + j] = du * silu_z;
        dz[base + j] = du * xv * dsilu_z;
        atomicAdd(dw + w_base + j, dyv * uv * inv_rms);
    }
}
