#include "common.cuh"

// Mamba-2 Selective State Space (SSD) Training Forward & Backward Kernels
// (`clade:DES-545` §2.3 #7, §4.4; `clade:PLAN-125` PR-5.2)
// - mamba2_conv1d_silu_{fwd,bwd}_f32: causal depthwise Conv1d + optional bias + SiLU
// - mamba2_chunked_ssd_{fwd,bwd}_f32: chunked checkpointed SSD recurrence (32x state VRAM saving)
// - mamba2_grouped_rmsnorm_gated_{fwd,bwd}_f32: MambaRMSNormGated(x * silu(z)) * w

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

TENSA_KERNEL mamba2_conv1d_silu_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* pre_silu,
    float* out,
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
    const float sig = 1.0f / (1.0f + expf(-acc));
    out[gid] = acc * sig;
}

TENSA_KERNEL mamba2_conv1d_silu_bwd_dx_f32(
    TENSA_GRID_PARAM,
    const float* pre_silu,
    const float* dy,
    float* d_pre_out,
    const Mamba2ConvTrainParams p
) {
    const uint total = p.batch * p.seq_len * p.channels;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;

    const float pre = __ldg(pre_silu + gid);
    const float sig = 1.0f / (1.0f + expf(-pre));
    d_pre_out[gid] = __ldg(dy + gid) * sig * (1.0f + pre * (1.0f - sig));
}

TENSA_KERNEL mamba2_conv1d_silu_bwd_scatter_f32(
    TENSA_GRID_PARAM,
    const float* d_pre,
    const float* x,
    const float* w,
    float* dx,
    float* dw,
    float* db,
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

    // Exact d_x[b, t, c] without atomics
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

TENSA_KERNEL mamba2_chunked_ssd_fwd_f32(
    TENSA_GRID_PARAM,
    const float* u,
    const float* dt,
    const float* a_neg,
    const float* b_mat,
    const float* c_mat,
    const float* d_skip,
    float* chunk_states,
    float* y_out,
    const Mamba2SsdTrainParams p
) {
    const uint total = p.batch * p.num_heads * p.head_dim * p.n_state;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;

    const uint n = gid % p.n_state;
    const uint tmp0 = gid / p.n_state;
    const uint pd = tmp0 % p.head_dim;
    const uint tmp1 = tmp0 / p.head_dim;
    const uint h = tmp1 % p.num_heads;
    const uint b = tmp1 / p.num_heads;
    const uint heads_per_grp = p.num_heads / p.n_groups;
    const uint g = h / heads_per_grp;

    const float a_val = __ldg(a_neg + static_cast<long long>(h) * p.n_state + n);
    const float d_val = __ldg(d_skip + h);
    float h_state = 0.0f;

    for (uint t = 0u; t < p.seq_len; ++t) {
        if ((t % p.chunk_size) == 0u) {
            const uint c_idx = t / p.chunk_size;
            const long long cs_idx =
                (((static_cast<long long>(b) * p.num_chunks + c_idx) * p.num_heads + h) * p.head_dim + pd) * p.n_state + n;
            chunk_states[cs_idx] = h_state;
        }
        const long long dt_idx = (static_cast<long long>(b) * p.seq_len + t) * p.num_heads + h;
        const long long u_idx = dt_idx * p.head_dim + pd;
        const long long bc_idx = ((static_cast<long long>(b) * p.seq_len + t) * p.n_groups + g) * p.n_state + n;

        const float dt_v = __ldg(dt + dt_idx);
        const float u_v = __ldg(u + u_idx);
        const float b_v = __ldg(b_mat + bc_idx);
        const float c_v = __ldg(c_mat + bc_idx);

        const float decay = expf(dt_v * a_val);
        h_state = fmaf(decay, h_state, dt_v * b_v * u_v);
        float contrib = c_v * h_state;
        if (n == 0u) {
            contrib = fmaf(d_val, u_v, contrib);
        }
        atomicAdd(y_out + u_idx, contrib);
    }
}

TENSA_KERNEL mamba2_chunked_ssd_bwd_f32(
    TENSA_GRID_PARAM,
    const float* u,
    const float* dt,
    const float* a_neg,
    const float* b_mat,
    const float* c_mat,
    const float* d_skip,
    const float* chunk_states,
    const float* dy,
    float* d_u,
    float* d_dt,
    float* d_a,
    float* d_b,
    float* d_c,
    float* d_d,
    const Mamba2SsdTrainParams p
) {
    const uint total = p.batch * p.num_heads * p.head_dim * p.n_state;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;

    const uint n = gid % p.n_state;
    const uint tmp0 = gid / p.n_state;
    const uint pd = tmp0 % p.head_dim;
    const uint tmp1 = tmp0 / p.head_dim;
    const uint h = tmp1 % p.num_heads;
    const uint b = tmp1 / p.num_heads;
    const uint heads_per_grp = p.num_heads / p.n_groups;
    const uint g = h / heads_per_grp;

    const float a_val = __ldg(a_neg + static_cast<long long>(h) * p.n_state + n);
    const float d_val = __ldg(d_skip + h);
    float dh_next = 0.0f;
    float da_acc = 0.0f;
    float dd_acc = 0.0f;
    float h_prev_buf[MAMBA2_BWD_CHUNK_MAX];
    float h_cur_buf[MAMBA2_BWD_CHUNK_MAX];

    for (int ci = static_cast<int>(p.num_chunks) - 1; ci >= 0; --ci) {
        const uint c_idx = static_cast<uint>(ci);
        const uint t_start = c_idx * p.chunk_size;
        if (t_start >= p.seq_len) continue;
        const uint t_end = min(t_start + p.chunk_size, p.seq_len);
        const uint c_len = t_end - t_start;

        const long long cs_idx =
            (((static_cast<long long>(b) * p.num_chunks + c_idx) * p.num_heads + h) * p.head_dim + pd) * p.n_state + n;
        float h_cur = __ldg(chunk_states + cs_idx);
        for (uint l = 0u; l < c_len; ++l) {
            const uint t = t_start + l;
            const long long dt_idx = (static_cast<long long>(b) * p.seq_len + t) * p.num_heads + h;
            const long long u_idx = dt_idx * p.head_dim + pd;
            const long long bc_idx = ((static_cast<long long>(b) * p.seq_len + t) * p.n_groups + g) * p.n_state + n;
            h_prev_buf[l] = h_cur;
            const float dt_v = __ldg(dt + dt_idx);
            const float u_v = __ldg(u + u_idx);
            const float b_v = __ldg(b_mat + bc_idx);
            h_cur = fmaf(expf(dt_v * a_val), h_cur, dt_v * b_v * u_v);
            h_cur_buf[l] = h_cur;
        }

        for (int li = static_cast<int>(c_len) - 1; li >= 0; --li) {
            const uint l = static_cast<uint>(li);
            const uint t = t_start + l;
            const long long dt_idx = (static_cast<long long>(b) * p.seq_len + t) * p.num_heads + h;
            const long long u_idx = dt_idx * p.head_dim + pd;
            const long long bc_idx = ((static_cast<long long>(b) * p.seq_len + t) * p.n_groups + g) * p.n_state + n;

            const float dt_v = __ldg(dt + dt_idx);
            const float u_v = __ldg(u + u_idx);
            const float b_v = __ldg(b_mat + bc_idx);
            const float c_v = __ldg(c_mat + bc_idx);
            const float dy_v = __ldg(dy + u_idx);
            const float decay = expf(dt_v * a_val);

            const float dh = fmaf(dy_v, c_v, dh_next);
            const float h_prev = h_prev_buf[l];
            const float h_now = h_cur_buf[l];

            atomicAdd(d_c + bc_idx, dy_v * h_now);
            atomicAdd(d_b + bc_idx, dh * dt_v * u_v);

            float du_contrib = dh * dt_v * b_v;
            if (n == 0u) {
                du_contrib = fmaf(dy_v, d_val, du_contrib);
                dd_acc = fmaf(dy_v, u_v, dd_acc);
            }
            atomicAdd(d_u + u_idx, du_contrib);

            const float g_dt = dh * (decay * a_val * h_prev + b_v * u_v);
            atomicAdd(d_dt + dt_idx, g_dt);

            da_acc = fmaf(dh * decay * dt_v, h_prev, da_acc);
            dh_next = dh * decay;
        }
    }
    atomicAdd(d_a + static_cast<long long>(h) * p.n_state + n, da_acc);
    if (n == 0u) {
        atomicAdd(d_d + h, dd_acc);
    }
}

TENSA_KERNEL mamba2_grouped_rmsnorm_gated_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* z,
    const float* w,
    float* inv_rms_out,
    float* y_out,
    const Mamba2GatedNormTrainParams p
) {
    const uint total_rg = p.rows * p.n_groups;
    const uint rg = thread_position_in_grid().x;
    if (rg >= total_rg) return;

    const uint g = rg % p.n_groups;
    const uint row = rg / p.n_groups;
    const uint gs = p.d_inner / p.n_groups;
    const long long base = static_cast<long long>(row) * p.d_inner + static_cast<long long>(g) * gs;

    float sq = 0.0f;
    for (uint j = 0u; j < gs; ++j) {
        const float xv = __ldg(x + base + j);
        const float zv = __ldg(z + base + j);
        const float silu_z = zv / (1.0f + expf(-zv));
        const float uv = xv * silu_z;
        sq = fmaf(uv, uv, sq);
    }
    const float inv_rms = rsqrtf(sq / static_cast<float>(gs) + p.eps);
    inv_rms_out[rg] = inv_rms;
    for (uint j = 0u; j < gs; ++j) {
        const float xv = __ldg(x + base + j);
        const float zv = __ldg(z + base + j);
        const float silu_z = zv / (1.0f + expf(-zv));
        const float uv = xv * silu_z;
        y_out[base + j] = uv * inv_rms * __ldg(w + g * gs + j);
    }
}

TENSA_KERNEL mamba2_grouped_rmsnorm_gated_bwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* z,
    const float* w,
    const float* inv_rms_in,
    const float* dy,
    float* dx,
    float* dz,
    float* dw,
    const Mamba2GatedNormTrainParams p
) {
    const uint total_rg = p.rows * p.n_groups;
    const uint rg = thread_position_in_grid().x;
    if (rg >= total_rg) return;

    const uint g = rg % p.n_groups;
    const uint row = rg / p.n_groups;
    const uint gs = p.d_inner / p.n_groups;
    const long long base = static_cast<long long>(row) * p.d_inner + static_cast<long long>(g) * gs;
    const float inv_rms = __ldg(inv_rms_in + rg);

    float dot = 0.0f;
    for (uint j = 0u; j < gs; ++j) {
        const float xv = __ldg(x + base + j);
        const float zv = __ldg(z + base + j);
        const float silu_z = zv / (1.0f + expf(-zv));
        const float uv = xv * silu_z;
        const float dyw = __ldg(dy + base + j) * __ldg(w + g * gs + j);
        dot = fmaf(dyw, uv, dot);
    }
    const float coeff = (inv_rms * inv_rms / static_cast<float>(gs)) * dot;

    for (uint j = 0u; j < gs; ++j) {
        const float xv = __ldg(x + base + j);
        const float zv = __ldg(z + base + j);
        const float sig = 1.0f / (1.0f + expf(-zv));
        const float silu_z = zv * sig;
        const float dsilu_z = sig * (1.0f + zv * (1.0f - sig));
        const float uv = xv * silu_z;
        const float dyv = __ldg(dy + base + j);
        const float wv = __ldg(w + g * gs + j);
        const float du = inv_rms * (dyv * wv - uv * coeff);
        dx[base + j] = du * silu_z;
        dz[base + j] = du * xv * dsilu_z;
        atomicAdd(dw + g * gs + j, dyv * uv * inv_rms);
    }
}
