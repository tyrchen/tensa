#include <metal_stdlib>
using namespace metal;

// Mamba-2 Selective State Space (SSD) Training Forward & Backward Kernels
// (`clade:DES-545` §2.3 #7, §4.4; `clade:PLAN-125` PR-5.2)

constant uint MAMBA2_BWD_CHUNK_MAX = 32u;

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

inline void m2_atomic_add_f32(device atomic_uint* addr, float val) {
    uint expected = atomic_load_explicit(addr, memory_order_relaxed);
    while (true) {
        float next = as_type<float>(expected) + val;
        if (atomic_compare_exchange_weak_explicit(
                addr, &expected, as_type<uint>(next),
                memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

kernel void mamba2_conv1d_silu_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* pre_silu [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Mamba2ConvTrainParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.batch * p.seq_len * p.channels;
    if (gid >= total) return;

    uint c = gid % p.channels;
    uint tmp = gid / p.channels;
    uint t = tmp % p.seq_len;
    uint b = tmp / p.seq_len;
    ulong b_base = ulong(b) * p.seq_len * p.channels;
    ulong w_base = ulong(c) * p.kernel_size;

    float acc = (p.has_bias != 0u) ? bias[c] : 0.0f;
    for (uint k = 0u; k < p.kernel_size; ++k) {
        int src_t = int(t) + int(k) + 1 - int(p.kernel_size);
        if (src_t >= 0) {
            acc = fma(x[b_base + ulong(src_t) * p.channels + c], w[w_base + k], acc);
        }
    }
    pre_silu[gid] = acc;
    float sig = 1.0f / (1.0f + exp(-acc));
    out[gid] = acc * sig;
}

kernel void mamba2_conv1d_silu_bwd_dx_f32(
    device const float* pre_silu [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* d_pre_out [[buffer(2)]],
    constant Mamba2ConvTrainParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.batch * p.seq_len * p.channels;
    if (gid >= total) return;
    float pre = pre_silu[gid];
    float sig = 1.0f / (1.0f + exp(-pre));
    d_pre_out[gid] = dy[gid] * sig * (1.0f + pre * (1.0f - sig));
}

kernel void mamba2_conv1d_silu_bwd_scatter_f32(
    device const float* d_pre [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* dx [[buffer(3)]],
    device atomic_uint* dw [[buffer(4)]],
    device atomic_uint* db [[buffer(5)]],
    constant Mamba2ConvTrainParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.batch * p.seq_len * p.channels;
    if (gid >= total) return;

    uint c = gid % p.channels;
    uint tmp = gid / p.channels;
    uint t = tmp % p.seq_len;
    uint b = tmp / p.seq_len;
    ulong b_base = ulong(b) * p.seq_len * p.channels;
    ulong w_base = ulong(c) * p.kernel_size;

    float gx = 0.0f;
    for (uint k = 0u; k < p.kernel_size; ++k) {
        uint out_t = t + (p.kernel_size - 1u) - k;
        if (out_t < p.seq_len) {
            gx = fma(d_pre[b_base + ulong(out_t) * p.channels + c], w[w_base + k], gx);
        }
    }
    dx[gid] = gx;

    float dp = d_pre[gid];
    if (p.has_bias != 0u) {
        m2_atomic_add_f32(db + c, dp);
    }
    for (uint k = 0u; k < p.kernel_size; ++k) {
        int src_t = int(t) + int(k) + 1 - int(p.kernel_size);
        if (src_t >= 0) {
            float xv = x[b_base + ulong(src_t) * p.channels + c];
            m2_atomic_add_f32(dw + w_base + k, dp * xv);
        }
    }
}

kernel void mamba2_chunked_ssd_fwd_f32(
    device const float* u [[buffer(0)]],
    device const float* dt [[buffer(1)]],
    device const float* a_neg [[buffer(2)]],
    device const float* b_mat [[buffer(3)]],
    device const float* c_mat [[buffer(4)]],
    device const float* d_skip [[buffer(5)]],
    device float* chunk_states [[buffer(6)]],
    device atomic_uint* y_out [[buffer(7)]],
    constant Mamba2SsdTrainParams& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.batch * p.num_heads * p.head_dim * p.n_state;
    if (gid >= total) return;

    uint n = gid % p.n_state;
    uint tmp0 = gid / p.n_state;
    uint pd = tmp0 % p.head_dim;
    uint tmp1 = tmp0 / p.head_dim;
    uint h = tmp1 % p.num_heads;
    uint b = tmp1 / p.num_heads;
    uint heads_per_grp = p.num_heads / p.n_groups;
    uint g = h / heads_per_grp;

    float a_val = a_neg[ulong(h) * p.n_state + n];
    float d_val = d_skip[h];
    float h_state = 0.0f;

    for (uint t = 0u; t < p.seq_len; ++t) {
        if ((t % p.chunk_size) == 0u) {
            uint c_idx = t / p.chunk_size;
            ulong cs_idx =
                (((ulong(b) * p.num_chunks + c_idx) * p.num_heads + h) * p.head_dim + pd) * p.n_state + n;
            chunk_states[cs_idx] = h_state;
        }
        ulong dt_idx = (ulong(b) * p.seq_len + t) * p.num_heads + h;
        ulong u_idx = dt_idx * p.head_dim + pd;
        ulong bc_idx = ((ulong(b) * p.seq_len + t) * p.n_groups + g) * p.n_state + n;

        float dt_v = dt[dt_idx];
        float u_v = u[u_idx];
        float b_v = b_mat[bc_idx];
        float c_v = c_mat[bc_idx];

        float decay = exp(dt_v * a_val);
        h_state = fma(decay, h_state, dt_v * b_v * u_v);
        float contrib = c_v * h_state;
        if (n == 0u) {
            contrib = fma(d_val, u_v, contrib);
        }
        m2_atomic_add_f32(y_out + u_idx, contrib);
    }
}

kernel void mamba2_chunked_ssd_bwd_f32(
    device const float* u [[buffer(0)]],
    device const float* dt [[buffer(1)]],
    device const float* a_neg [[buffer(2)]],
    device const float* b_mat [[buffer(3)]],
    device const float* c_mat [[buffer(4)]],
    device const float* d_skip [[buffer(5)]],
    device const float* chunk_states [[buffer(6)]],
    device const float* dy [[buffer(7)]],
    device atomic_uint* d_u [[buffer(8)]],
    device atomic_uint* d_dt [[buffer(9)]],
    device atomic_uint* d_a [[buffer(10)]],
    device atomic_uint* d_b [[buffer(11)]],
    device atomic_uint* d_c [[buffer(12)]],
    device atomic_uint* d_d [[buffer(13)]],
    constant Mamba2SsdTrainParams& p [[buffer(14)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.batch * p.num_heads * p.head_dim * p.n_state;
    if (gid >= total) return;

    uint n = gid % p.n_state;
    uint tmp0 = gid / p.n_state;
    uint pd = tmp0 % p.head_dim;
    uint tmp1 = tmp0 / p.head_dim;
    uint h = tmp1 % p.num_heads;
    uint b = tmp1 / p.num_heads;
    uint heads_per_grp = p.num_heads / p.n_groups;
    uint g = h / heads_per_grp;

    float a_val = a_neg[ulong(h) * p.n_state + n];
    float d_val = d_skip[h];
    float dh_next = 0.0f;
    float da_acc = 0.0f;
    float dd_acc = 0.0f;
    float h_prev_buf[MAMBA2_BWD_CHUNK_MAX];
    float h_cur_buf[MAMBA2_BWD_CHUNK_MAX];

    for (int ci = int(p.num_chunks) - 1; ci >= 0; --ci) {
        uint c_idx = uint(ci);
        uint t_start = c_idx * p.chunk_size;
        if (t_start >= p.seq_len) continue;
        uint t_end = min(t_start + p.chunk_size, p.seq_len);
        uint c_len = t_end - t_start;

        ulong cs_idx =
            (((ulong(b) * p.num_chunks + c_idx) * p.num_heads + h) * p.head_dim + pd) * p.n_state + n;
        float h_cur = chunk_states[cs_idx];
        for (uint l = 0u; l < c_len; ++l) {
            uint t = t_start + l;
            ulong dt_idx = (ulong(b) * p.seq_len + t) * p.num_heads + h;
            ulong u_idx = dt_idx * p.head_dim + pd;
            ulong bc_idx = ((ulong(b) * p.seq_len + t) * p.n_groups + g) * p.n_state + n;
            h_prev_buf[l] = h_cur;
            float dt_v = dt[dt_idx];
            float u_v = u[u_idx];
            float b_v = b_mat[bc_idx];
            h_cur = fma(exp(dt_v * a_val), h_cur, dt_v * b_v * u_v);
            h_cur_buf[l] = h_cur;
        }

        for (int li = int(c_len) - 1; li >= 0; --li) {
            uint l = uint(li);
            uint t = t_start + l;
            ulong dt_idx = (ulong(b) * p.seq_len + t) * p.num_heads + h;
            ulong u_idx = dt_idx * p.head_dim + pd;
            ulong bc_idx = ((ulong(b) * p.seq_len + t) * p.n_groups + g) * p.n_state + n;

            float dt_v = dt[dt_idx];
            float u_v = u[u_idx];
            float b_v = b_mat[bc_idx];
            float c_v = c_mat[bc_idx];
            float dy_v = dy[u_idx];
            float decay = exp(dt_v * a_val);

            float dh = fma(dy_v, c_v, dh_next);
            float h_prev = h_prev_buf[l];
            float h_now = h_cur_buf[l];

            m2_atomic_add_f32(d_c + bc_idx, dy_v * h_now);
            m2_atomic_add_f32(d_b + bc_idx, dh * dt_v * u_v);

            float du_contrib = dh * dt_v * b_v;
            if (n == 0u) {
                du_contrib = fma(dy_v, d_val, du_contrib);
                dd_acc = fma(dy_v, u_v, dd_acc);
            }
            m2_atomic_add_f32(d_u + u_idx, du_contrib);

            float g_dt = dh * (decay * a_val * h_prev + b_v * u_v);
            m2_atomic_add_f32(d_dt + dt_idx, g_dt);

            da_acc = fma(dh * decay * dt_v, h_prev, da_acc);
            dh_next = dh * decay;
        }
    }
    m2_atomic_add_f32(d_a + ulong(h) * p.n_state + n, da_acc);
    if (n == 0u) {
        m2_atomic_add_f32(d_d + h, dd_acc);
    }
}

kernel void mamba2_grouped_rmsnorm_gated_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* inv_rms_out [[buffer(3)]],
    device float* y_out [[buffer(4)]],
    constant Mamba2GatedNormTrainParams& p [[buffer(5)]],
    uint rg [[thread_position_in_grid]]
) {
    uint total_rg = p.rows * p.n_groups;
    if (rg >= total_rg) return;

    uint g = rg % p.n_groups;
    uint row = rg / p.n_groups;
    uint gs = p.d_inner / p.n_groups;
    ulong base = ulong(row) * p.d_inner + ulong(g) * gs;

    float sq = 0.0f;
    for (uint j = 0u; j < gs; ++j) {
        float xv = x[base + j];
        float zv = z[base + j];
        float silu_z = zv / (1.0f + exp(-zv));
        float uv = xv * silu_z;
        sq = fma(uv, uv, sq);
    }
    float inv_rms = rsqrt(sq / float(gs) + p.eps);
    inv_rms_out[rg] = inv_rms;
    for (uint j = 0u; j < gs; ++j) {
        float xv = x[base + j];
        float zv = z[base + j];
        float silu_z = zv / (1.0f + exp(-zv));
        float uv = xv * silu_z;
        y_out[base + j] = uv * inv_rms * w[g * gs + j];
    }
}

kernel void mamba2_grouped_rmsnorm_gated_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* inv_rms_in [[buffer(3)]],
    device const float* dy [[buffer(4)]],
    device float* dx [[buffer(5)]],
    device float* dz [[buffer(6)]],
    device atomic_uint* dw [[buffer(7)]],
    constant Mamba2GatedNormTrainParams& p [[buffer(8)]],
    uint rg [[thread_position_in_grid]]
) {
    uint total_rg = p.rows * p.n_groups;
    if (rg >= total_rg) return;

    uint g = rg % p.n_groups;
    uint row = rg / p.n_groups;
    uint gs = p.d_inner / p.n_groups;
    ulong base = ulong(row) * p.d_inner + ulong(g) * gs;
    float inv_rms = inv_rms_in[rg];

    float dot = 0.0f;
    for (uint j = 0u; j < gs; ++j) {
        float xv = x[base + j];
        float zv = z[base + j];
        float silu_z = zv / (1.0f + exp(-zv));
        float uv = xv * silu_z;
        dot = fma(dy[base + j] * w[g * gs + j], uv, dot);
    }
    float coeff = (inv_rms * inv_rms / float(gs)) * dot;

    for (uint j = 0u; j < gs; ++j) {
        float xv = x[base + j];
        float zv = z[base + j];
        float sig = 1.0f / (1.0f + exp(-zv));
        float silu_z = zv * sig;
        float dsilu_z = sig * (1.0f + zv * (1.0f - sig));
        float uv = xv * silu_z;
        float dyv = dy[base + j];
        float wv = w[g * gs + j];
        float du = inv_rms * (dyv * wv - uv * coeff);
        dx[base + j] = du * silu_z;
        dz[base + j] = du * xv * dsilu_z;
        m2_atomic_add_f32(dw + g * gs + j, dyv * uv * inv_rms);
    }
}
