#include <metal_stdlib>
using namespace metal;

// Qwen4 Training Forward & Backward Kernels (`clade:DES-545` §4.4, `clade:PLAN-125` PR-5.2)

constant uint GDN_MAX_DK = 128u;

struct GdnTrainParams {
    uint batch;
    uint seq_len;
    uint hk;
    uint hv;
    uint dk;
    uint dv;
    uint chunk_size;
    uint num_chunks;
};

struct HcMixTrainParams {
    uint num_tokens;
    uint hc;
    uint hidden_dim;
    uint _pad0;
};

struct QsaSparseAttnParams {
    uint batch;
    uint hq;
    uint hkv;
    uint seq_len;
    uint head_dim;
    uint block_size;
    uint top_b;
    float scale;
};

inline void gdn_atomic_add_f32(device atomic_uint* addr, float val) {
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

kernel void gdn_chunked_fwd_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* g [[buffer(3)]],
    device const float* beta [[buffer(4)]],
    device float* chunk_states [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant GdnTrainParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.batch * p.hv * p.dv;
    if (gid >= total) return;

    uint dv_i = gid % p.dv;
    uint tmp0 = gid / p.dv;
    uint hv_i = tmp0 % p.hv;
    uint b = tmp0 / p.hv;
    uint hk_i = hv_i / (p.hv / p.hk);

    float s_vec[GDN_MAX_DK];
    for (uint j = 0u; j < p.dk; ++j) s_vec[j] = 0.0f;

    for (uint t = 0u; t < p.seq_len; ++t) {
        if ((t % p.chunk_size) == 0u) {
            uint ci = t / p.chunk_size;
            ulong cs_base = (((ulong(b) * p.num_chunks + ci) * p.hv + hv_i) * p.dv + dv_i) * p.dk;
            for (uint j = 0u; j < p.dk; ++j) chunk_states[cs_base + j] = s_vec[j];
        }
        ulong qk_base = ((ulong(b) * p.seq_len + t) * p.hk + hk_i) * p.dk;
        ulong hv_idx = (ulong(b) * p.seq_len + t) * p.hv + hv_i;
        ulong v_idx = hv_idx * p.dv + dv_i;

        float gv = g[hv_idx];
        float bv = beta[hv_idx];
        float vv = v[v_idx];

        float pred = 0.0f;
        for (uint j = 0u; j < p.dk; ++j) {
            s_vec[j] *= gv;
            pred = fma(s_vec[j], k[qk_base + j], pred);
        }
        float delta = bv * (vv - pred);
        float ov = 0.0f;
        for (uint j = 0u; j < p.dk; ++j) {
            s_vec[j] = fma(delta, k[qk_base + j], s_vec[j]);
            ov = fma(s_vec[j], q[qk_base + j], ov);
        }
        out[v_idx] = ov;
    }
}

kernel void gdn_chunked_bwd_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* g [[buffer(3)]],
    device const float* beta [[buffer(4)]],
    device const float* chunk_states [[buffer(5)]],
    device const float* dout [[buffer(6)]],
    device float* chunk_scratch [[buffer(7)]],
    device atomic_uint* dq [[buffer(8)]],
    device atomic_uint* dk [[buffer(9)]],
    device float* dv_out [[buffer(10)]],
    device atomic_uint* dg [[buffer(11)]],
    device atomic_uint* dbeta [[buffer(12)]],
    constant GdnTrainParams& p [[buffer(13)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.batch * p.hv * p.dv;
    if (gid >= total) return;

    uint dv_i = gid % p.dv;
    uint tmp0 = gid / p.dv;
    uint hv_i = tmp0 % p.hv;
    uint b = tmp0 / p.hv;
    uint hk_i = hv_i / (p.hv / p.hk);
    ulong scratch_thread_base = ulong(gid) * ulong(p.chunk_size) * p.dk;

    float s_vec[GDN_MAX_DK];
    float ds_vec[GDN_MAX_DK];
    for (uint j = 0u; j < p.dk; ++j) ds_vec[j] = 0.0f;

    for (int ci = int(p.num_chunks) - 1; ci >= 0; --ci) {
        uint c_idx = uint(ci);
        uint t_start = c_idx * p.chunk_size;
        if (t_start >= p.seq_len) continue;
        uint t_end = min(t_start + p.chunk_size, p.seq_len);
        uint c_len = t_end - t_start;

        ulong cs_base = (((ulong(b) * p.num_chunks + c_idx) * p.hv + hv_i) * p.dv + dv_i) * p.dk;
        for (uint j = 0u; j < p.dk; ++j) s_vec[j] = chunk_states[cs_base + j];

        for (uint l = 0u; l < c_len; ++l) {
            ulong sl_base = scratch_thread_base + ulong(l) * p.dk;
            for (uint j = 0u; j < p.dk; ++j) chunk_scratch[sl_base + j] = s_vec[j];
            uint t = t_start + l;
            ulong qk_base = ((ulong(b) * p.seq_len + t) * p.hk + hk_i) * p.dk;
            ulong hv_idx = (ulong(b) * p.seq_len + t) * p.hv + hv_i;
            ulong v_idx = hv_idx * p.dv + dv_i;
            float gv = g[hv_idx];
            float bv = beta[hv_idx];
            float vv = v[v_idx];
            float pred = 0.0f;
            for (uint j = 0u; j < p.dk; ++j) {
                s_vec[j] *= gv;
                pred = fma(s_vec[j], k[qk_base + j], pred);
            }
            float delta = bv * (vv - pred);
            for (uint j = 0u; j < p.dk; ++j) s_vec[j] = fma(delta, k[qk_base + j], s_vec[j]);
        }

        for (int li = int(c_len) - 1; li >= 0; --li) {
            uint l = uint(li);
            uint t = t_start + l;
            ulong sl_base = scratch_thread_base + ulong(l) * p.dk;
            ulong qk_base = ((ulong(b) * p.seq_len + t) * p.hk + hk_i) * p.dk;
            ulong hv_idx = (ulong(b) * p.seq_len + t) * p.hv + hv_i;
            ulong v_idx = hv_idx * p.dv + dv_i;
            float gv = g[hv_idx];
            float bv = beta[hv_idx];
            float vv = v[v_idx];
            float dov = dout[v_idx];

            float pred = 0.0f;
            for (uint j = 0u; j < p.dk; ++j) pred = fma(gv * chunk_scratch[sl_base + j], k[qk_base + j], pred);
            float delta = bv * (vv - pred);

            float d_delta = 0.0f;
            for (uint j = 0u; j < p.dk; ++j) {
                float s_dec = gv * chunk_scratch[sl_base + j];
                float kj = k[qk_base + j];
                float qj = q[qk_base + j];
                float s_now = fma(delta, kj, s_dec);
                float ds = fma(dov, qj, ds_vec[j]);
                ds_vec[j] = ds;
                gdn_atomic_add_f32(dq + qk_base + j, dov * s_now);
                d_delta = fma(ds, kj, d_delta);
            }
            gdn_atomic_add_f32(dbeta + hv_idx, d_delta * (vv - pred));
            dv_out[v_idx] = d_delta * bv;

            float d_pred = -d_delta * bv;
            float g_g = 0.0f;
            for (uint j = 0u; j < p.dk; ++j) {
                float sp = chunk_scratch[sl_base + j];
                float s_dec = gv * sp;
                float kj = k[qk_base + j];
                float ds = ds_vec[j];
                float d_s_dec = fma(d_pred, kj, ds);
                g_g = fma(d_s_dec, sp, g_g);
                gdn_atomic_add_f32(dk + qk_base + j, fma(ds, delta, d_pred * s_dec));
                ds_vec[j] = gv * d_s_dec;
            }
            gdn_atomic_add_f32(dg + hv_idx, g_g);
        }
    }
}

kernel void hc_mix_fwd_f32(
    device const float* x [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* alpha [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant HcMixTrainParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.num_tokens * p.hc * p.hidden_dim;
    if (gid >= total) return;

    uint d = gid % p.hidden_dim;
    uint tmp = gid / p.hidden_dim;
    uint i = tmp % p.hc;
    uint n = tmp / p.hc;

    ulong x_base = ulong(n) * p.hc * p.hidden_dim;
    ulong a_base = (ulong(n) * p.hc + i) * p.hc;
    float acc = beta[ulong(n) * p.hc + i] * branch[ulong(n) * p.hidden_dim + d];
    for (uint j = 0u; j < p.hc; ++j) {
        acc = fma(alpha[a_base + j], x[x_base + ulong(j) * p.hidden_dim + d], acc);
    }
    out[gid] = acc;
}

kernel void hc_mix_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* alpha [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* dy [[buffer(4)]],
    device float* dx [[buffer(5)]],
    device float* dbranch [[buffer(6)]],
    device atomic_uint* dalpha [[buffer(7)]],
    device atomic_uint* dbeta [[buffer(8)]],
    constant HcMixTrainParams& p [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.num_tokens * p.hidden_dim;
    if (gid >= total) return;

    uint d = gid % p.hidden_dim;
    uint n = gid / p.hidden_dim;
    ulong x_base = ulong(n) * p.hc * p.hidden_dim;
    float br = branch[ulong(n) * p.hidden_dim + d];

    float g_br = 0.0f;
    for (uint i = 0u; i < p.hc; ++i) {
        float dy_i = dy[x_base + ulong(i) * p.hidden_dim + d];
        g_br = fma(dy_i, beta[ulong(n) * p.hc + i], g_br);
        gdn_atomic_add_f32(dbeta + ulong(n) * p.hc + i, dy_i * br);
    }
    dbranch[ulong(n) * p.hidden_dim + d] = g_br;

    for (uint j = 0u; j < p.hc; ++j) {
        float x_j = x[x_base + ulong(j) * p.hidden_dim + d];
        float gx = 0.0f;
        for (uint i = 0u; i < p.hc; ++i) {
            float dy_i = dy[x_base + ulong(i) * p.hidden_dim + d];
            ulong a_idx = (ulong(n) * p.hc + i) * p.hc + j;
            gx = fma(dy_i, alpha[a_idx], gx);
            gdn_atomic_add_f32(dalpha + a_idx, dy_i * x_j);
        }
        dx[x_base + ulong(j) * p.hidden_dim + d] = gx;
    }
}

kernel void qsa_sparse_attn_fwd_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const uint* block_indices [[buffer(3)]],
    device float* out [[buffer(4)]],
    device float* lse_out [[buffer(5)]],
    constant QsaSparseAttnParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total_q = p.batch * p.hq * p.seq_len;
    if (gid >= total_q) return;

    uint qi = gid % p.seq_len;
    uint tmp = gid / p.seq_len;
    uint hq_i = tmp % p.hq;
    uint b = tmp / p.hq;
    uint hkv_i = hq_i / (p.hq / p.hkv);

    ulong q_base = ulong(gid) * p.head_dim;
    ulong kv_head_base = (ulong(b) * p.hkv + hkv_i) * p.seq_len * p.head_dim;
    ulong blk_base = (ulong(b) * p.seq_len + qi) * p.top_b;

    float max_s = -1e38f;
    for (uint bi = 0u; bi < p.top_b; ++bi) {
        uint blk = block_indices[blk_base + bi];
        bool dup = false;
        for (uint prev = 0u; prev < bi; ++prev) {
            if (block_indices[blk_base + prev] == blk) { dup = true; break; }
        }
        if (dup) continue;
        ulong k_start = ulong(blk) * ulong(p.block_size);
        if (k_start > qi || k_start >= p.seq_len) continue;
        ulong k_end = min(k_start + p.block_size, ulong(min(qi + 1u, p.seq_len)));
        for (ulong ki = k_start; ki < k_end; ++ki) {
            ulong k_base = kv_head_base + ki * p.head_dim;
            float dot = 0.0f;
            for (uint d = 0u; d < p.head_dim; ++d) dot = fma(q[q_base + d], k[k_base + d], dot);
            max_s = max(max_s, dot * p.scale);
        }
    }

    float sum_e = 0.0f;
    for (uint bi = 0u; bi < p.top_b; ++bi) {
        uint blk = block_indices[blk_base + bi];
        bool dup = false;
        for (uint prev = 0u; prev < bi; ++prev) {
            if (block_indices[blk_base + prev] == blk) { dup = true; break; }
        }
        if (dup) continue;
        ulong k_start = ulong(blk) * ulong(p.block_size);
        if (k_start > qi || k_start >= p.seq_len) continue;
        ulong k_end = min(k_start + p.block_size, ulong(min(qi + 1u, p.seq_len)));
        for (ulong ki = k_start; ki < k_end; ++ki) {
            ulong k_base = kv_head_base + ki * p.head_dim;
            float dot = 0.0f;
            for (uint d = 0u; d < p.head_dim; ++d) dot = fma(q[q_base + d], k[k_base + d], dot);
            sum_e += exp(dot * p.scale - max_s);
        }
    }
    float lse = max_s + log(max(sum_e, 1e-30f));
    lse_out[gid] = lse;

    for (uint d = 0u; d < p.head_dim; ++d) out[q_base + d] = 0.0f;
    for (uint bi = 0u; bi < p.top_b; ++bi) {
        uint blk = block_indices[blk_base + bi];
        bool dup = false;
        for (uint prev = 0u; prev < bi; ++prev) {
            if (block_indices[blk_base + prev] == blk) { dup = true; break; }
        }
        if (dup) continue;
        ulong k_start = ulong(blk) * ulong(p.block_size);
        if (k_start > qi || k_start >= p.seq_len) continue;
        ulong k_end = min(k_start + p.block_size, ulong(min(qi + 1u, p.seq_len)));
        for (ulong ki = k_start; ki < k_end; ++ki) {
            ulong k_base = kv_head_base + ki * p.head_dim;
            float dot = 0.0f;
            for (uint d = 0u; d < p.head_dim; ++d) dot = fma(q[q_base + d], k[k_base + d], dot);
            float prob = exp(dot * p.scale - lse);
            for (uint d = 0u; d < p.head_dim; ++d) {
                out[q_base + d] = fma(prob, v[k_base + d], out[q_base + d]);
            }
        }
    }
}

kernel void qsa_sparse_attn_bwd_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const uint* block_indices [[buffer(3)]],
    device const float* out [[buffer(4)]],
    device const float* lse_in [[buffer(5)]],
    device const float* dout [[buffer(6)]],
    device float* dq [[buffer(7)]],
    device atomic_uint* dk [[buffer(8)]],
    device atomic_uint* dv [[buffer(9)]],
    constant QsaSparseAttnParams& p [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total_q = p.batch * p.hq * p.seq_len;
    if (gid >= total_q) return;

    uint qi = gid % p.seq_len;
    uint tmp = gid / p.seq_len;
    uint hq_i = tmp % p.hq;
    uint b = tmp / p.hq;
    uint hkv_i = hq_i / (p.hq / p.hkv);

    ulong q_base = ulong(gid) * p.head_dim;
    ulong kv_head_base = (ulong(b) * p.hkv + hkv_i) * p.seq_len * p.head_dim;
    ulong blk_base = (ulong(b) * p.seq_len + qi) * p.top_b;
    float lse = lse_in[gid];

    float delta = 0.0f;
    for (uint d = 0u; d < p.head_dim; ++d) {
        delta = fma(dout[q_base + d], out[q_base + d], delta);
        dq[q_base + d] = 0.0f;
    }

    for (uint bi = 0u; bi < p.top_b; ++bi) {
        uint blk = block_indices[blk_base + bi];
        bool dup = false;
        for (uint prev = 0u; prev < bi; ++prev) {
            if (block_indices[blk_base + prev] == blk) { dup = true; break; }
        }
        if (dup) continue;
        ulong k_start = ulong(blk) * ulong(p.block_size);
        if (k_start > qi || k_start >= p.seq_len) continue;
        ulong k_end = min(k_start + p.block_size, ulong(min(qi + 1u, p.seq_len)));
        for (ulong ki = k_start; ki < k_end; ++ki) {
            ulong k_base = kv_head_base + ki * p.head_dim;
            float dot = 0.0f;
            float dp = 0.0f;
            for (uint d = 0u; d < p.head_dim; ++d) {
                dot = fma(q[q_base + d], k[k_base + d], dot);
                dp = fma(dout[q_base + d], v[k_base + d], dp);
            }
            float prob = exp(dot * p.scale - lse);
            float ds = prob * (dp - delta) * p.scale;
            for (uint d = 0u; d < p.head_dim; ++d) {
                dq[q_base + d] = fma(ds, k[k_base + d], dq[q_base + d]);
                gdn_atomic_add_f32(dk + k_base + d, ds * q[q_base + d]);
                gdn_atomic_add_f32(dv + k_base + d, prob * dout[q_base + d]);
            }
        }
    }
}
