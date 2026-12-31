#include "common.cuh"

// ============================================================================
// Unlimited-SVG LLM Attention, RoPE, Static KV Cache & Visual Token Scatter
// (RMSNorm, Add+RMSNorm, and Embed Lookup are shared via `tensa-ops`.)
// ============================================================================

struct ScatterVisParams {
    uint dst_offset;
    uint num_vis;
    uint dim;
};

struct RopeKvParams {
    uint S;
    uint pos_offset;
    uint num_heads;
    uint head_dim;
    float rope_theta;
};

struct CausalAttnParams {
    uint S;
    uint pos_offset;
    uint num_heads;
    uint head_dim;
    float scale;
};

struct SplitKvParams {
    uint kv_len;
    uint num_heads;
    uint head_dim;
    uint num_splits;
    float scale;
};

TENSA_KERNEL scatter_vis_tokens_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* vis_tokens,
    bf16_t* hidden,
    ScatterVisParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint i = gid.y;
    if (d >= p.dim || i >= p.num_vis) return;
    hidden[static_cast<ulong>(p.dst_offset + i) * static_cast<ulong>(p.dim) + static_cast<ulong>(d)] =
        vis_tokens[static_cast<ulong>(i) * static_cast<ulong>(p.dim) + static_cast<ulong>(d)];
}

TENSA_KERNEL rope_and_kv_write_bf16(
    TENSA_GRID_PARAM,
    bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* k_cache,
    bf16_t* v_cache,
    RopeKvParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint i = gid.x;
    const uint h = gid.y;
    const uint s = gid.z;
    const uint half_d = p.head_dim >> 1;
    if (i >= half_d || h >= p.num_heads || s >= p.S) return;

    const uint pos = p.pos_offset + s;
    const float inv_freq = powf(p.rope_theta, -float(2u * i) / float(p.head_dim));
    const float angle = float(pos) * inv_freq;
    const float c = cosf(angle);
    const float sn = sinf(angle);

    const uint dim = p.num_heads * p.head_dim;
    const ulong tok_h = static_cast<ulong>(s) * static_cast<ulong>(dim) + static_cast<ulong>(h * p.head_dim);

    const float q1 = bf16_to_f32(q[tok_h + i]);
    const float q2 = bf16_to_f32(q[tok_h + i + half_d]);
    q[tok_h + i]          = f32_to_bf16(fmaf(q1, c, -q2 * sn));
    q[tok_h + i + half_d] = f32_to_bf16(fmaf(q2, c,  q1 * sn));

    const float k1 = bf16_to_f32(k[tok_h + i]);
    const float k2 = bf16_to_f32(k[tok_h + i + half_d]);
    const ulong dst_h = static_cast<ulong>(pos) * static_cast<ulong>(dim) + static_cast<ulong>(h * p.head_dim);
    k_cache[dst_h + i]          = f32_to_bf16(fmaf(k1, c, -k2 * sn));
    k_cache[dst_h + i + half_d] = f32_to_bf16(fmaf(k2, c,  k1 * sn));
    v_cache[dst_h + i]          = v[tok_h + i];
    v_cache[dst_h + i + half_d] = v[tok_h + i + half_d];
}

static __device__ __forceinline__ void rope_and_kv_write_qkv_bf16_core(
    const bf16_t* qkv,
    bf16_t* q_out,
    bf16_t* k_cache,
    bf16_t* v_cache,
    RopeKvParams p,
    uint pos_offset,
    uint3 gid
) {
    const uint i = gid.x;
    const uint h = gid.y;
    const uint s = gid.z;
    const uint half_d = p.head_dim >> 1;
    if (i >= half_d || h >= p.num_heads || s >= p.S) return;

    const uint pos = pos_offset + s;
    const float inv_freq = powf(p.rope_theta, -float(2u * i) / float(p.head_dim));
    const float angle = float(pos) * inv_freq;
    const float c = cosf(angle);
    const float sn = sinf(angle);

    const uint dim = p.num_heads * p.head_dim;
    const ulong qkv_base = static_cast<ulong>(s) * static_cast<ulong>(3u * dim);
    const ulong h_off = static_cast<ulong>(h * p.head_dim);

    const bf16_t* q_src = qkv + qkv_base + h_off;
    const bf16_t* k_src = qkv + qkv_base + static_cast<ulong>(dim) + h_off;
    const bf16_t* v_src = qkv + qkv_base + static_cast<ulong>(2u * dim) + h_off;

    const ulong q_dst = static_cast<ulong>(s) * static_cast<ulong>(dim) + h_off;
    const float q1 = bf16_to_f32(__ldg(q_src + i));
    const float q2 = bf16_to_f32(__ldg(q_src + i + half_d));
    q_out[q_dst + i]          = f32_to_bf16(fmaf(q1, c, -q2 * sn));
    q_out[q_dst + i + half_d] = f32_to_bf16(fmaf(q2, c,  q1 * sn));

    const float k1 = bf16_to_f32(__ldg(k_src + i));
    const float k2 = bf16_to_f32(__ldg(k_src + i + half_d));
    const ulong dst_h = static_cast<ulong>(pos) * static_cast<ulong>(dim) + h_off;
    k_cache[dst_h + i]          = f32_to_bf16(fmaf(k1, c, -k2 * sn));
    k_cache[dst_h + i + half_d] = f32_to_bf16(fmaf(k2, c,  k1 * sn));
    v_cache[dst_h + i]          = __ldg(v_src + i);
    v_cache[dst_h + i + half_d] = __ldg(v_src + i + half_d);
}

TENSA_KERNEL rope_and_kv_write_qkv_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* qkv,
    bf16_t* q_out,
    bf16_t* k_cache,
    bf16_t* v_cache,
    RopeKvParams p
) {
    rope_and_kv_write_qkv_bf16_core(
        qkv, q_out, k_cache, v_cache, p, p.pos_offset, thread_position_in_grid()
    );
}

TENSA_KERNEL rope_and_kv_write_qkv_devpos_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* qkv,
    bf16_t* q_out,
    bf16_t* k_cache,
    bf16_t* v_cache,
    const uint* pos_dev,
    RopeKvParams p
) {
    rope_and_kv_write_qkv_bf16_core(
        qkv, q_out, k_cache, v_cache, p, pos_dev[0], thread_position_in_grid()
    );
}

TENSA_KERNEL causal_flash_attn_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k_cache,
    const bf16_t* v_cache,
    bf16_t* out,
    CausalAttnParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint s = tgid.x;
    const uint h = tgid.y;
    if (s >= p.S || h >= p.num_heads) return;

    const uint dim = p.num_heads * p.head_dim;
    const ulong q_off = static_cast<ulong>(s) * static_cast<ulong>(dim)
        + static_cast<ulong>(h * p.head_dim) + static_cast<ulong>(lane * 4u);
    const float4 qf = bf16x4_to_f32x4(q + q_off);
    const float q0 = qf.x * p.scale;
    const float q1 = qf.y * p.scale;
    const float q2 = qf.z * p.scale;
    const float q3 = qf.w * p.scale;

    const uint kv_len = p.pos_offset + s + 1u;
    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const ulong head_lane_off = static_cast<ulong>(h * p.head_dim) + static_cast<ulong>(lane * 4u);
    for (uint t = 0u; t < kv_len; ++t) {
        const ulong kv_off = static_cast<ulong>(t) * static_cast<ulong>(dim) + head_lane_off;
        const float4 kf = bf16x4_to_f32x4(k_cache + kv_off);
        const float dot = fmaf(q0, kf.x, fmaf(q1, kf.y, fmaf(q2, kf.z, q3 * kf.w)));
        const float score = simd_sum(dot);

        const float m_new = fmaxf(m_i, score);
        const float alpha = __expf(m_i - m_new);
        const float pv = __expf(score - m_new);
        l_i = fmaf(l_i, alpha, pv);

        const float4 vf = bf16x4_to_f32x4(v_cache + kv_off);
        o0 = fmaf(o0, alpha, pv * vf.x);
        o1 = fmaf(o1, alpha, pv * vf.y);
        o2 = fmaf(o2, alpha, pv * vf.z);
        o3 = fmaf(o3, alpha, pv * vf.w);
        m_i = m_new;
    }

    const float inv_l = 1.0f / l_i;
    const uint lo = static_cast<uint>(f32_to_bf16(o0 * inv_l))
                  | (static_cast<uint>(f32_to_bf16(o1 * inv_l)) << 16);
    const uint hi = static_cast<uint>(f32_to_bf16(o2 * inv_l))
                  | (static_cast<uint>(f32_to_bf16(o3 * inv_l)) << 16);
    *reinterpret_cast<uint2*>(out + q_off) = make_uint2(lo, hi);
}

static __device__ __forceinline__ void decode_flash_attn_split_bf16_core(
    const bf16_t* q,
    const bf16_t* k_cache,
    const bf16_t* v_cache,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    SplitKvParams p,
    uint kv_len,
    uint3 tgid,
    uint lane
) {
    const uint sp = tgid.x;
    const uint h = tgid.y;
    if (sp >= p.num_splits || h >= p.num_heads) return;

    const uint chunk = (kv_len + p.num_splits - 1u) / p.num_splits;
    const uint t_start = sp * chunk;
    const uint t_end = min(t_start + chunk, kv_len);

    const uint dim = p.num_heads * p.head_dim;
    const ulong head_lane_off = static_cast<ulong>(h * p.head_dim) + static_cast<ulong>(lane * 4u);
    const float4 qf = bf16x4_to_f32x4(q + head_lane_off);
    const float q0 = qf.x * p.scale;
    const float q1 = qf.y * p.scale;
    const float q2 = qf.z * p.scale;
    const float q3 = qf.w * p.scale;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        const ulong kv_off = static_cast<ulong>(t) * static_cast<ulong>(dim) + head_lane_off;
        const float4 kf = bf16x4_to_f32x4(k_cache + kv_off);
        const float dot = fmaf(q0, kf.x, fmaf(q1, kf.y, fmaf(q2, kf.z, q3 * kf.w)));
        const float score = simd_sum(dot);

        const float m_new = fmaxf(m_i, score);
        const float alpha = __expf(m_i - m_new);
        const float pv = __expf(score - m_new);
        l_i = fmaf(l_i, alpha, pv);

        const float4 vf = bf16x4_to_f32x4(v_cache + kv_off);
        o0 = fmaf(o0, alpha, pv * vf.x);
        o1 = fmaf(o1, alpha, pv * vf.y);
        o2 = fmaf(o2, alpha, pv * vf.z);
        o3 = fmaf(o3, alpha, pv * vf.w);
        m_i = m_new;
    }

    const ulong slot = static_cast<ulong>(h) * static_cast<ulong>(p.num_splits) + static_cast<ulong>(sp);
    const ulong po_off = slot * static_cast<ulong>(p.head_dim) + static_cast<ulong>(lane * 4u);
    partial_o[po_off + 0u] = o0;
    partial_o[po_off + 1u] = o1;
    partial_o[po_off + 2u] = o2;
    partial_o[po_off + 3u] = o3;
    if (lane == 0u) {
        partial_m[slot] = m_i;
        partial_l[slot] = l_i;
    }
}

TENSA_KERNEL decode_flash_attn_split_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k_cache,
    const bf16_t* v_cache,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    SplitKvParams p
) {
    decode_flash_attn_split_bf16_core(
        q, k_cache, v_cache, partial_o, partial_m, partial_l, p, p.kv_len,
        threadgroup_position_in_grid(), thread_index_in_simdgroup()
    );
}

TENSA_KERNEL decode_flash_attn_split_devlen_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k_cache,
    const bf16_t* v_cache,
    float* partial_o,
    float* partial_m,
    float* partial_l,
    const uint* kv_len_dev,
    SplitKvParams p
) {
    decode_flash_attn_split_bf16_core(
        q, k_cache, v_cache, partial_o, partial_m, partial_l, p, kv_len_dev[0],
        threadgroup_position_in_grid(), thread_index_in_simdgroup()
    );
}

TENSA_KERNEL decode_flash_attn_reduce_bf16(
    TENSA_GRID_PARAM,
    const float* partial_o,
    const float* partial_m,
    const float* partial_l,
    bf16_t* out,
    SplitKvParams p
) {
    const uint h = threadgroup_position_in_grid().y;
    const uint lane = thread_index_in_simdgroup();
    if (h >= p.num_heads) return;

    float m_max = -1e30f;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        m_max = fmaxf(m_max, partial_m[static_cast<ulong>(h) * static_cast<ulong>(p.num_splits) + static_cast<ulong>(sp)]);
    }

    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        const ulong slot = static_cast<ulong>(h) * static_cast<ulong>(p.num_splits) + static_cast<ulong>(sp);
        const float ls = partial_l[slot];
        if (ls <= 0.0f) continue;
        const float w = expf(partial_m[slot] - m_max);
        l_tot = fmaf(ls, w, l_tot);
        const ulong po_off = slot * static_cast<ulong>(p.head_dim) + static_cast<ulong>(lane * 4u);
        o0 = fmaf(partial_o[po_off + 0u], w, o0);
        o1 = fmaf(partial_o[po_off + 1u], w, o1);
        o2 = fmaf(partial_o[po_off + 2u], w, o2);
        o3 = fmaf(partial_o[po_off + 3u], w, o3);
    }

    const float inv_l = 1.0f / l_tot;
    const ulong out_off = static_cast<ulong>(h * p.head_dim) + static_cast<ulong>(lane * 4u);
    const uint lo = static_cast<uint>(f32_to_bf16(o0 * inv_l))
                  | (static_cast<uint>(f32_to_bf16(o1 * inv_l)) << 16);
    const uint hi = static_cast<uint>(f32_to_bf16(o2 * inv_l))
                  | (static_cast<uint>(f32_to_bf16(o3 * inv_l)) << 16);
    *reinterpret_cast<uint2*>(out + out_off) = make_uint2(lo, hi);
}
