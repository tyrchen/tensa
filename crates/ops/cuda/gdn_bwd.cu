#include "common.cuh"

// Qwen4 Training Forward & Backward Kernels (`clade:DES-545` §4.4, `clade:PLAN-125` PR-5.2)
// - gdn_chunked_{fwd,bwd}_f32: Gated DeltaNet chunked checkpointed recurrence (matches Qwen4
//   inference decay-before-retrieval: s_dec = g * s_prev; pred = dot(s_dec, k); s = s_dec +
//   beta * (v - pred) * k)
// - hc_mix_{fwd,bwd}_f32: Hyper-Connections multi-stream residual mixing
// - qsa_sparse_attn_{fwd,bwd}_f32: QSA block-sparse causal attention (64-bit offsets + dedup)

#define GDN_MAX_DK 128u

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

TENSA_KERNEL gdn_chunked_fwd_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    float* chunk_states,
    float* out,
    const GdnTrainParams p
) {
    const uint total = p.batch * p.hv * p.dv;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;

    const uint dv_i = gid % p.dv;
    const uint tmp0 = gid / p.dv;
    const uint hv_i = tmp0 % p.hv;
    const uint b = tmp0 / p.hv;
    const uint hpg = p.hv / p.hk;
    const uint hk_i = hv_i / hpg;

    float s_vec[GDN_MAX_DK];
    for (uint j = 0u; j < p.dk; ++j) s_vec[j] = 0.0f;

    for (uint t = 0u; t < p.seq_len; ++t) {
        if ((t % p.chunk_size) == 0u) {
            const uint ci = t / p.chunk_size;
            const long long cs_base =
                (((static_cast<long long>(b) * p.num_chunks + ci) * p.hv + hv_i) * p.dv + dv_i) * p.dk;
            for (uint j = 0u; j < p.dk; ++j) {
                chunk_states[cs_base + j] = s_vec[j];
            }
        }
        const long long qk_base = ((static_cast<long long>(b) * p.seq_len + t) * p.hk + hk_i) * p.dk;
        const long long hv_idx = (static_cast<long long>(b) * p.seq_len + t) * p.hv + hv_i;
        const long long v_idx = hv_idx * p.dv + dv_i;

        const float gv = __ldg(g + hv_idx);
        const float bv = __ldg(beta + hv_idx);
        const float vv = __ldg(v + v_idx);

        float pred = 0.0f;
        for (uint j = 0u; j < p.dk; ++j) {
            s_vec[j] *= gv;
            pred = fmaf(s_vec[j], __ldg(k + qk_base + j), pred);
        }
        const float delta = bv * (vv - pred);
        float ov = 0.0f;
        for (uint j = 0u; j < p.dk; ++j) {
            const float kj = __ldg(k + qk_base + j);
            const float qj = __ldg(q + qk_base + j);
            s_vec[j] = fmaf(delta, kj, s_vec[j]);
            ov = fmaf(s_vec[j], qj, ov);
        }
        out[v_idx] = ov;
    }
}

TENSA_KERNEL gdn_chunked_bwd_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const float* g,
    const float* beta,
    const float* chunk_states,
    const float* dout,
    float* chunk_scratch,
    float* dq,
    float* dk,
    float* dv_out,
    float* dg,
    float* dbeta,
    const GdnTrainParams p
) {
    const uint total = p.batch * p.hv * p.dv;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;

    const uint dv_i = gid % p.dv;
    const uint tmp0 = gid / p.dv;
    const uint hv_i = tmp0 % p.hv;
    const uint b = tmp0 / p.hv;
    const uint hpg = p.hv / p.hk;
    const uint hk_i = hv_i / hpg;

    const long long scratch_thread_base =
        static_cast<long long>(gid) * static_cast<long long>(p.chunk_size) * p.dk;

    float s_vec[GDN_MAX_DK];
    float ds_vec[GDN_MAX_DK];
    for (uint j = 0u; j < p.dk; ++j) ds_vec[j] = 0.0f;

    for (int ci = static_cast<int>(p.num_chunks) - 1; ci >= 0; --ci) {
        const uint c_idx = static_cast<uint>(ci);
        const uint t_start = c_idx * p.chunk_size;
        if (t_start >= p.seq_len) continue;
        const uint t_end = min(t_start + p.chunk_size, p.seq_len);
        const uint c_len = t_end - t_start;

        const long long cs_base =
            (((static_cast<long long>(b) * p.num_chunks + c_idx) * p.hv + hv_i) * p.dv + dv_i) * p.dk;
        for (uint j = 0u; j < p.dk; ++j) s_vec[j] = __ldg(chunk_states + cs_base + j);

        for (uint l = 0u; l < c_len; ++l) {
            const long long sl_base = scratch_thread_base + static_cast<long long>(l) * p.dk;
            for (uint j = 0u; j < p.dk; ++j) chunk_scratch[sl_base + j] = s_vec[j];

            const uint t = t_start + l;
            const long long qk_base = ((static_cast<long long>(b) * p.seq_len + t) * p.hk + hk_i) * p.dk;
            const long long hv_idx = (static_cast<long long>(b) * p.seq_len + t) * p.hv + hv_i;
            const long long v_idx = hv_idx * p.dv + dv_i;
            const float gv = __ldg(g + hv_idx);
            const float bv = __ldg(beta + hv_idx);
            const float vv = __ldg(v + v_idx);
            float pred = 0.0f;
            for (uint j = 0u; j < p.dk; ++j) {
                s_vec[j] *= gv;
                pred = fmaf(s_vec[j], __ldg(k + qk_base + j), pred);
            }
            const float delta = bv * (vv - pred);
            for (uint j = 0u; j < p.dk; ++j) {
                s_vec[j] = fmaf(delta, __ldg(k + qk_base + j), s_vec[j]);
            }
        }

        for (int li = static_cast<int>(c_len) - 1; li >= 0; --li) {
            const uint l = static_cast<uint>(li);
            const uint t = t_start + l;
            const long long sl_base = scratch_thread_base + static_cast<long long>(l) * p.dk;
            const long long qk_base = ((static_cast<long long>(b) * p.seq_len + t) * p.hk + hk_i) * p.dk;
            const long long hv_idx = (static_cast<long long>(b) * p.seq_len + t) * p.hv + hv_i;
            const long long v_idx = hv_idx * p.dv + dv_i;

            const float gv = __ldg(g + hv_idx);
            const float bv = __ldg(beta + hv_idx);
            const float vv = __ldg(v + v_idx);
            const float dov = __ldg(dout + v_idx);

            float pred = 0.0f;
            for (uint j = 0u; j < p.dk; ++j) {
                pred = fmaf(gv * chunk_scratch[sl_base + j], __ldg(k + qk_base + j), pred);
            }
            const float delta = bv * (vv - pred);

            float d_delta = 0.0f;
            for (uint j = 0u; j < p.dk; ++j) {
                const float s_dec = gv * chunk_scratch[sl_base + j];
                const float kj = __ldg(k + qk_base + j);
                const float qj = __ldg(q + qk_base + j);
                const float s_now = fmaf(delta, kj, s_dec);
                const float ds = fmaf(dov, qj, ds_vec[j]);
                ds_vec[j] = ds;

                atomicAdd(dq + qk_base + j, dov * s_now);
                d_delta = fmaf(ds, kj, d_delta);
            }
            atomicAdd(dbeta + hv_idx, d_delta * (vv - pred));
            dv_out[v_idx] = d_delta * bv;

            const float d_pred = -d_delta * bv;
            float g_g = 0.0f;
            for (uint j = 0u; j < p.dk; ++j) {
                const float sp = chunk_scratch[sl_base + j];
                const float s_dec = gv * sp;
                const float kj = __ldg(k + qk_base + j);
                const float ds = ds_vec[j];
                const float d_s_dec = fmaf(d_pred, kj, ds);
                g_g = fmaf(d_s_dec, sp, g_g);
                atomicAdd(dk + qk_base + j, fmaf(ds, delta, d_pred * s_dec));
                ds_vec[j] = gv * d_s_dec;
            }
            atomicAdd(dg + hv_idx, g_g);
        }
    }
}

TENSA_KERNEL hc_mix_fwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* branch,
    const float* alpha,
    const float* beta,
    float* out,
    const HcMixTrainParams p
) {
    const uint total = p.num_tokens * p.hc * p.hidden_dim;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;

    const uint d = gid % p.hidden_dim;
    const uint tmp = gid / p.hidden_dim;
    const uint i = tmp % p.hc;
    const uint n = tmp / p.hc;

    const long long x_base = static_cast<long long>(n) * p.hc * p.hidden_dim;
    const long long a_base = (static_cast<long long>(n) * p.hc + i) * p.hc;
    float acc = __ldg(beta + static_cast<long long>(n) * p.hc + i)
        * __ldg(branch + static_cast<long long>(n) * p.hidden_dim + d);
    for (uint j = 0u; j < p.hc; ++j) {
        acc = fmaf(__ldg(alpha + a_base + j), __ldg(x + x_base + static_cast<long long>(j) * p.hidden_dim + d), acc);
    }
    out[gid] = acc;
}

TENSA_KERNEL hc_mix_bwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* branch,
    const float* alpha,
    const float* beta,
    const float* dy,
    float* dx,
    float* dbranch,
    float* dalpha,
    float* dbeta,
    const HcMixTrainParams p
) {
    const uint total = p.num_tokens * p.hidden_dim;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total) return;

    const uint d = gid % p.hidden_dim;
    const uint n = gid / p.hidden_dim;
    const long long x_base = static_cast<long long>(n) * p.hc * p.hidden_dim;
    const float br = __ldg(branch + static_cast<long long>(n) * p.hidden_dim + d);

    float g_br = 0.0f;
    for (uint i = 0u; i < p.hc; ++i) {
        const float dy_i = __ldg(dy + x_base + static_cast<long long>(i) * p.hidden_dim + d);
        const float b_i = __ldg(beta + static_cast<long long>(n) * p.hc + i);
        g_br = fmaf(dy_i, b_i, g_br);
        atomicAdd(dbeta + static_cast<long long>(n) * p.hc + i, dy_i * br);
    }
    dbranch[static_cast<long long>(n) * p.hidden_dim + d] = g_br;

    for (uint j = 0u; j < p.hc; ++j) {
        const float x_j = __ldg(x + x_base + static_cast<long long>(j) * p.hidden_dim + d);
        float gx = 0.0f;
        for (uint i = 0u; i < p.hc; ++i) {
            const float dy_i = __ldg(dy + x_base + static_cast<long long>(i) * p.hidden_dim + d);
            const long long a_idx = (static_cast<long long>(n) * p.hc + i) * p.hc + j;
            gx = fmaf(dy_i, __ldg(alpha + a_idx), gx);
            atomicAdd(dalpha + a_idx, dy_i * x_j);
        }
        dx[x_base + static_cast<long long>(j) * p.hidden_dim + d] = gx;
    }
}

TENSA_KERNEL qsa_sparse_attn_fwd_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const uint* block_indices,
    float* out,
    float* lse_out,
    const QsaSparseAttnParams p
) {
    const uint total_q = p.batch * p.hq * p.seq_len;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total_q) return;

    const uint qi = gid % p.seq_len;
    const uint tmp = gid / p.seq_len;
    const uint hq_i = tmp % p.hq;
    const uint b = tmp / p.hq;
    const uint hkv_i = hq_i / (p.hq / p.hkv);

    const long long q_base = static_cast<long long>(gid) * p.head_dim;
    const long long kv_head_base = (static_cast<long long>(b) * p.hkv + hkv_i) * p.seq_len * p.head_dim;
    const long long blk_base = (static_cast<long long>(b) * p.seq_len + qi) * p.top_b;

    float max_s = -1e38f;
    for (uint bi = 0u; bi < p.top_b; ++bi) {
        const uint blk = block_indices[blk_base + bi];
        bool dup = false;
        for (uint prev = 0u; prev < bi; ++prev) {
            if (block_indices[blk_base + prev] == blk) { dup = true; break; }
        }
        if (dup) continue;
        const unsigned long long k_start = static_cast<unsigned long long>(blk) * p.block_size;
        if (k_start > qi || k_start >= p.seq_len) continue;
        const unsigned long long k_end = min(k_start + p.block_size, static_cast<unsigned long long>(min(qi + 1u, p.seq_len)));
        for (unsigned long long ki = k_start; ki < k_end; ++ki) {
            const long long k_base = kv_head_base + static_cast<long long>(ki) * p.head_dim;
            float dot = 0.0f;
            for (uint d = 0u; d < p.head_dim; ++d) {
                dot = fmaf(__ldg(q + q_base + d), __ldg(k + k_base + d), dot);
            }
            max_s = fmaxf(max_s, dot * p.scale);
        }
    }

    float sum_e = 0.0f;
    for (uint bi = 0u; bi < p.top_b; ++bi) {
        const uint blk = block_indices[blk_base + bi];
        bool dup = false;
        for (uint prev = 0u; prev < bi; ++prev) {
            if (block_indices[blk_base + prev] == blk) { dup = true; break; }
        }
        if (dup) continue;
        const unsigned long long k_start = static_cast<unsigned long long>(blk) * p.block_size;
        if (k_start > qi || k_start >= p.seq_len) continue;
        const unsigned long long k_end = min(k_start + p.block_size, static_cast<unsigned long long>(min(qi + 1u, p.seq_len)));
        for (unsigned long long ki = k_start; ki < k_end; ++ki) {
            const long long k_base = kv_head_base + static_cast<long long>(ki) * p.head_dim;
            float dot = 0.0f;
            for (uint d = 0u; d < p.head_dim; ++d) {
                dot = fmaf(__ldg(q + q_base + d), __ldg(k + k_base + d), dot);
            }
            sum_e += expf(dot * p.scale - max_s);
        }
    }
    const float lse = max_s + logf(fmaxf(sum_e, 1e-30f));
    lse_out[gid] = lse;

    for (uint d = 0u; d < p.head_dim; ++d) out[q_base + d] = 0.0f;
    for (uint bi = 0u; bi < p.top_b; ++bi) {
        const uint blk = block_indices[blk_base + bi];
        bool dup = false;
        for (uint prev = 0u; prev < bi; ++prev) {
            if (block_indices[blk_base + prev] == blk) { dup = true; break; }
        }
        if (dup) continue;
        const unsigned long long k_start = static_cast<unsigned long long>(blk) * p.block_size;
        if (k_start > qi || k_start >= p.seq_len) continue;
        const unsigned long long k_end = min(k_start + p.block_size, static_cast<unsigned long long>(min(qi + 1u, p.seq_len)));
        for (unsigned long long ki = k_start; ki < k_end; ++ki) {
            const long long k_base = kv_head_base + static_cast<long long>(ki) * p.head_dim;
            float dot = 0.0f;
            for (uint d = 0u; d < p.head_dim; ++d) {
                dot = fmaf(__ldg(q + q_base + d), __ldg(k + k_base + d), dot);
            }
            const float prob = expf(dot * p.scale - lse);
            for (uint d = 0u; d < p.head_dim; ++d) {
                out[q_base + d] = fmaf(prob, __ldg(v + k_base + d), out[q_base + d]);
            }
        }
    }
}

TENSA_KERNEL qsa_sparse_attn_bwd_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const uint* block_indices,
    const float* out,
    const float* lse_in,
    const float* dout,
    float* dq,
    float* dk,
    float* dv,
    const QsaSparseAttnParams p
) {
    const uint total_q = p.batch * p.hq * p.seq_len;
    const uint gid = thread_position_in_grid().x;
    if (gid >= total_q) return;

    const uint qi = gid % p.seq_len;
    const uint tmp = gid / p.seq_len;
    const uint hq_i = tmp % p.hq;
    const uint b = tmp / p.hq;
    const uint hkv_i = hq_i / (p.hq / p.hkv);

    const long long q_base = static_cast<long long>(gid) * p.head_dim;
    const long long kv_head_base = (static_cast<long long>(b) * p.hkv + hkv_i) * p.seq_len * p.head_dim;
    const long long blk_base = (static_cast<long long>(b) * p.seq_len + qi) * p.top_b;
    const float lse = __ldg(lse_in + gid);

    float delta = 0.0f;
    for (uint d = 0u; d < p.head_dim; ++d) {
        delta = fmaf(__ldg(dout + q_base + d), __ldg(out + q_base + d), delta);
        dq[q_base + d] = 0.0f;
    }

    for (uint bi = 0u; bi < p.top_b; ++bi) {
        const uint blk = block_indices[blk_base + bi];
        bool dup = false;
        for (uint prev = 0u; prev < bi; ++prev) {
            if (block_indices[blk_base + prev] == blk) { dup = true; break; }
        }
        if (dup) continue;
        const unsigned long long k_start = static_cast<unsigned long long>(blk) * p.block_size;
        if (k_start > qi || k_start >= p.seq_len) continue;
        const unsigned long long k_end = min(k_start + p.block_size, static_cast<unsigned long long>(min(qi + 1u, p.seq_len)));
        for (unsigned long long ki = k_start; ki < k_end; ++ki) {
            const long long k_base = kv_head_base + static_cast<long long>(ki) * p.head_dim;
            float dot = 0.0f;
            float dp = 0.0f;
            for (uint d = 0u; d < p.head_dim; ++d) {
                dot = fmaf(__ldg(q + q_base + d), __ldg(k + k_base + d), dot);
                dp = fmaf(__ldg(dout + q_base + d), __ldg(v + k_base + d), dp);
            }
            const float prob = expf(dot * p.scale - lse);
            const float ds = prob * (dp - delta) * p.scale;
            for (uint d = 0u; d < p.head_dim; ++d) {
                dq[q_base + d] = fmaf(ds, __ldg(k + k_base + d), dq[q_base + d]);
                atomicAdd(dk + k_base + d, ds * __ldg(q + q_base + d));
                atomicAdd(dv + k_base + d, prob * __ldg(dout + q_base + d));
            }
        }
    }
}
