// Native Metal 4 LLM Attention, RMSNorm, RoPE, Static KV Cache & Embedding kernels (`clade:DES-401`).
// Matches DeepseekV2ForCausalLM with `use_mla=false` (LlamaAttention: 10 heads x 128 dim,
// standard half-split RoPE theta=10000.0, RMSNorm eps=1e-6).

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// ---------------------------------------------------------------------------
// 1. RMSNorm: y = x * rsqrt(mean(x^2) + eps) * weight
//    Grid (threadgroups): (rows, 1, 1), TG: (256, 1, 1).
// ---------------------------------------------------------------------------

struct RmsNormParams {
    uint rows;
    uint dim; // 1280
    float eps; // 1e-6
};

kernel void rms_norm_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* weight [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.rows) {
        return;
    }
    const device bfloat* xr = x + size_t(tgid) * size_t(p.dim);
    device bfloat* yr = out + size_t(tgid) * size_t(p.dim);

    float ss = 0.0f;
    for (uint d = tid; d < p.dim; d += 256) {
        float v = float(xr[d]);
        ss = fma(v, v, ss);
    }
    float sg_ss = simd_sum(ss);
    threadgroup float s_buf[8];
    if (lane == 0) {
        s_buf[sgitg] = sg_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = (lane < 8) ? s_buf[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0) {
            s_buf[0] = rsqrt(tot / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_buf[0];

    for (uint d = tid; d < p.dim; d += 256) {
        yr[d] = bfloat(float(xr[d]) * inv_rms * float(weight[d]));
    }
}

/// Fused Residual Add + RMSNorm: `hidden[r, d] += delta[r, d]`, `out[r, d] = rmsnorm(hidden[r], weight)`.
/// Grid (threadgroups): `(rows, 1, 1)`, TG: `(256, 1, 1)`.
kernel void add_rms_norm_bf16(
    device bfloat* hidden [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* weight [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant RmsNormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.rows) {
        return;
    }
    device bfloat* hr = hidden + size_t(tgid) * size_t(p.dim);
    const device bfloat* dr = delta + size_t(tgid) * size_t(p.dim);
    device bfloat* yr = out + size_t(tgid) * size_t(p.dim);

    float ss = 0.0f;
    for (uint d = tid; d < p.dim; d += 256) {
        float v = float(hr[d]) + float(dr[d]);
        hr[d] = bfloat(v);
        ss = fma(v, v, ss);
    }
    float sg_ss = simd_sum(ss);
    threadgroup float s_buf[8];
    if (lane == 0) {
        s_buf[sgitg] = sg_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = (lane < 8) ? s_buf[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0) {
            s_buf[0] = rsqrt(tot / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = s_buf[0];

    for (uint d = tid; d < p.dim; d += 256) {
        yr[d] = bfloat(float(hr[d]) * inv_rms * float(weight[d]));
    }
}

// ---------------------------------------------------------------------------
// 2. Token Embedding Lookup & Visual Token Scatter
// ---------------------------------------------------------------------------

struct EmbedParams {
    uint seq_len;
    uint dim; // 1280
};

kernel void embed_lookup_bf16(
    const device uint* token_ids [[buffer(0)]],
    const device bfloat* table [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.dim || s >= p.seq_len) {
        return;
    }
    uint tid = token_ids[s];
    out[size_t(s) * size_t(p.dim) + size_t(d)] = table[size_t(tid) * size_t(p.dim) + size_t(d)];
}

struct ScatterVisParams {
    uint dst_offset; // 1 (after BOS)
    uint num_vis;    // 1057
    uint dim;        // 1280
};

kernel void scatter_vis_tokens_bf16(
    const device bfloat* vis_tokens [[buffer(0)]],
    device bfloat* hidden [[buffer(1)]],
    constant ScatterVisParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint i = gid.y;
    if (d >= p.dim || i >= p.num_vis) {
        return;
    }
    hidden[size_t(p.dst_offset + i) * size_t(p.dim) + size_t(d)] =
        vis_tokens[size_t(i) * size_t(p.dim) + size_t(d)];
}

// ---------------------------------------------------------------------------
// 3. Fused Standard Half-Split RoPE + Static KV-Cache Write
//    Q, K, V are [S, num_heads * head_dim] (10 * 128 = 1280).
//    KV cache layout per layer: [max_seq, num_heads, head_dim] bf16.
//    Grid: (head_dim / 2 = 64, num_heads = 10, S).
// ---------------------------------------------------------------------------

struct RopeKvParams {
    uint S;
    uint pos_offset;
    uint num_heads; // 10
    uint head_dim;  // 128
    float rope_theta; // 10000.0
};

kernel void rope_and_kv_write_bf16(
    device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    device bfloat* k_cache [[buffer(3)]],
    device bfloat* v_cache [[buffer(4)]],
    constant RopeKvParams& p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint i = gid.x; // 0..64 (half_dim)
    uint h = gid.y; // 0..10
    uint s = gid.z; // 0..S
    uint half_d = p.head_dim / 2;
    if (i >= half_d || h >= p.num_heads || s >= p.S) {
        return;
    }

    uint pos = p.pos_offset + s;
    float inv_freq = pow(p.rope_theta, -float(2 * i) / float(p.head_dim));
    float angle = float(pos) * inv_freq;
    float c = cos(angle);
    float sn = sin(angle);

    uint dim = p.num_heads * p.head_dim;
    size_t tok_h = size_t(s) * size_t(dim) + size_t(h * p.head_dim);

    // Rotate Q in-place (standard Llama rotate_half: [x1*cos - x2*sin, x2*cos + x1*sin])
    float q1 = float(q[tok_h + i]);
    float q2 = float(q[tok_h + i + half_d]);
    q[tok_h + i] = bfloat(fma(q1, c, -q2 * sn));
    q[tok_h + i + half_d] = bfloat(fma(q2, c, q1 * sn));

    // Rotate K and write both K and V into static KV cache at row `pos`
    float k1 = float(k[tok_h + i]);
    float k2 = float(k[tok_h + i + half_d]);
    size_t dst_h = size_t(pos) * size_t(dim) + size_t(h * p.head_dim);
    k_cache[dst_h + i] = bfloat(fma(k1, c, -k2 * sn));
    k_cache[dst_h + i + half_d] = bfloat(fma(k2, c, k1 * sn));
    v_cache[dst_h + i] = v[tok_h + i];
    v_cache[dst_h + i + half_d] = v[tok_h + i + half_d];
}

/// Fused QKV split + half-split RoPE + static KV cache write from fused `qkv[S, 3*D]`.
/// Grid: `(head_dim / 2, num_heads, S)`.
kernel void rope_and_kv_write_qkv_bf16(
    const device bfloat* qkv [[buffer(0)]],
    device bfloat* q_out [[buffer(1)]],
    device bfloat* k_cache [[buffer(2)]],
    device bfloat* v_cache [[buffer(3)]],
    constant RopeKvParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint h = gid.y;
    uint s = gid.z;
    uint half_d = p.head_dim / 2;
    if (i >= half_d || h >= p.num_heads || s >= p.S) {
        return;
    }

    uint pos = p.pos_offset + s;
    float inv_freq = pow(p.rope_theta, -float(2 * i) / float(p.head_dim));
    float angle = float(pos) * inv_freq;
    float c = cos(angle);
    float sn = sin(angle);

    uint dim = p.num_heads * p.head_dim;
    size_t qkv_base = size_t(s) * size_t(3u * dim);
    size_t h_off = size_t(h * p.head_dim);

    const device bfloat* q_src = qkv + qkv_base + h_off;
    const device bfloat* k_src = qkv + qkv_base + size_t(dim) + h_off;
    const device bfloat* v_src = qkv + qkv_base + size_t(2u * dim) + h_off;

    size_t q_dst = size_t(s) * size_t(dim) + h_off;
    float q1 = float(q_src[i]);
    float q2 = float(q_src[i + half_d]);
    q_out[q_dst + i] = bfloat(fma(q1, c, -q2 * sn));
    q_out[q_dst + i + half_d] = bfloat(fma(q2, c, q1 * sn));

    float k1 = float(k_src[i]);
    float k2 = float(k_src[i + half_d]);
    size_t dst_h = size_t(pos) * size_t(dim) + h_off;
    k_cache[dst_h + i] = bfloat(fma(k1, c, -k2 * sn));
    k_cache[dst_h + i + half_d] = bfloat(fma(k2, c, k1 * sn));
    v_cache[dst_h + i] = v_src[i];
    v_cache[dst_h + i + half_d] = v_src[i + half_d];
}

/// Graph-invariant QKV split + half-split RoPE + static KV cache write reading `pos_offset` from
/// device buffer `pos_dev[0]` (zero scalar param updates across decode steps).
kernel void rope_and_kv_write_qkv_devpos_bf16(
    const device bfloat* qkv [[buffer(0)]],
    device bfloat* q_out [[buffer(1)]],
    device bfloat* k_cache [[buffer(2)]],
    device bfloat* v_cache [[buffer(3)]],
    const device uint* pos_dev [[buffer(4)]],
    constant RopeKvParams& p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint h = gid.y;
    uint s = gid.z;
    uint half_d = p.head_dim / 2;
    if (i >= half_d || h >= p.num_heads || s >= p.S) {
        return;
    }

    uint pos = pos_dev[0] + s;
    float inv_freq = pow(p.rope_theta, -float(2 * i) / float(p.head_dim));
    float angle = float(pos) * inv_freq;
    float c = cos(angle);
    float sn = sin(angle);

    uint dim = p.num_heads * p.head_dim;
    size_t qkv_base = size_t(s) * size_t(3u * dim);
    size_t h_off = size_t(h * p.head_dim);

    const device bfloat* q_src = qkv + qkv_base + h_off;
    const device bfloat* k_src = qkv + qkv_base + size_t(dim) + h_off;
    const device bfloat* v_src = qkv + qkv_base + size_t(2u * dim) + h_off;

    size_t q_dst = size_t(s) * size_t(dim) + h_off;
    float q1 = float(q_src[i]);
    float q2 = float(q_src[i + half_d]);
    q_out[q_dst + i] = bfloat(fma(q1, c, -q2 * sn));
    q_out[q_dst + i + half_d] = bfloat(fma(q2, c, q1 * sn));

    float k1 = float(k_src[i]);
    float k2 = float(k_src[i + half_d]);
    size_t dst_h = size_t(pos) * size_t(dim) + h_off;
    k_cache[dst_h + i] = bfloat(fma(k1, c, -k2 * sn));
    k_cache[dst_h + i + half_d] = bfloat(fma(k2, c, k1 * sn));
    v_cache[dst_h + i] = v_src[i];
    v_cache[dst_h + i + half_d] = v_src[i + half_d];
}

// ---------------------------------------------------------------------------
// 4. Causal Online-Softmax FlashAttention (Prefill & Decode S >= 1, head_dim = 128)
//    Each simdgroup (32 lanes, 4 dims/lane) computes ONE (s, head) row across 0..=pos_offset+s.
//    Grid (threadgroups): (S, num_heads, 1), Threadgroup: (32, 1, 1).
// ---------------------------------------------------------------------------

struct CausalAttnParams {
    uint S;
    uint pos_offset;
    uint num_heads; // 10
    uint head_dim;  // 128
    float scale;    // 1 / sqrt(128)
};

kernel void causal_flash_attn_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant CausalAttnParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.x;
    uint h = tgid.y;
    if (s >= p.S || h >= p.num_heads) {
        return;
    }

    uint dim = p.num_heads * p.head_dim; // 1280
    size_t q_off = size_t(s) * size_t(dim) + size_t(h * p.head_dim) + size_t(lane * 4);
    bfloat4 qv = *reinterpret_cast<const device bfloat4*>(q + q_off);
    float q0 = float(qv.x) * p.scale;
    float q1 = float(qv.y) * p.scale;
    float q2 = float(qv.z) * p.scale;
    float q3 = float(qv.w) * p.scale;

    uint kv_len = p.pos_offset + s + 1;
    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    size_t head_lane_off = size_t(h * p.head_dim) + size_t(lane * 4);
    for (uint t = 0; t < kv_len; ++t) {
        size_t kv_off = size_t(t) * size_t(dim) + head_lane_off;
        bfloat4 kv = *reinterpret_cast<const device bfloat4*>(k_cache + kv_off);
        float dot = fma(q0, float(kv.x), fma(q1, float(kv.y), fma(q2, float(kv.z), q3 * float(kv.w))));
        float score = simd_sum(dot);

        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float pv = exp(score - m_new);
        l_i = fma(l_i, alpha, pv);

        bfloat4 vv = *reinterpret_cast<const device bfloat4*>(v_cache + kv_off);
        o0 = fma(o0, alpha, pv * float(vv.x));
        o1 = fma(o1, alpha, pv * float(vv.y));
        o2 = fma(o2, alpha, pv * float(vv.z));
        o3 = fma(o3, alpha, pv * float(vv.w));
        m_i = m_new;
    }

    float inv_l = 1.0f / l_i;
    bfloat4 res = bfloat4(bfloat(o0 * inv_l), bfloat(o1 * inv_l), bfloat(o2 * inv_l), bfloat(o3 * inv_l));
    *reinterpret_cast<device bfloat4*>(out + q_off) = res;
}

// ---------------------------------------------------------------------------
// 5. Split-KV Flash-Decoding for S == 1 Long Contexts (saturates all 20 GPU cores!)
//    Splits `kv_len` across `num_splits` threadgroups per head, then reduces in pass 2.
//    Pass 1 Grid (threadgroups): (num_splits, num_heads, 1), TG: (32, 1, 1).
//    Pass 2 Grid (threadgroups): (1, num_heads, 1), TG: (32, 1, 1).
// ---------------------------------------------------------------------------

struct SplitKvParams {
    uint kv_len;
    uint num_heads;  // 10
    uint head_dim;   // 128
    uint num_splits; // e.g. 16
    float scale;
};

kernel void decode_flash_attn_split_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    device float* partial_o [[buffer(3)]],  // [num_heads, num_splits, 128]
    device float* partial_m [[buffer(4)]],  // [num_heads, num_splits]
    device float* partial_l [[buffer(5)]],  // [num_heads, num_splits]
    constant SplitKvParams& p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint sp = tgid.x;
    uint h = tgid.y;
    if (sp >= p.num_splits || h >= p.num_heads) {
        return;
    }

    uint chunk = (p.kv_len + p.num_splits - 1) / p.num_splits;
    uint t_start = sp * chunk;
    uint t_end = min(t_start + chunk, p.kv_len);

    uint dim = p.num_heads * p.head_dim;
    size_t head_lane_off = size_t(h * p.head_dim) + size_t(lane * 4);
    bfloat4 qv = *reinterpret_cast<const device bfloat4*>(q + head_lane_off);
    float q0 = float(qv.x) * p.scale;
    float q1 = float(qv.y) * p.scale;
    float q2 = float(qv.z) * p.scale;
    float q3 = float(qv.w) * p.scale;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        size_t kv_off = size_t(t) * size_t(dim) + head_lane_off;
        bfloat4 kv = *reinterpret_cast<const device bfloat4*>(k_cache + kv_off);
        float dot = fma(q0, float(kv.x), fma(q1, float(kv.y), fma(q2, float(kv.z), q3 * float(kv.w))));
        float score = simd_sum(dot);

        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float pv = exp(score - m_new);
        l_i = fma(l_i, alpha, pv);

        bfloat4 vv = *reinterpret_cast<const device bfloat4*>(v_cache + kv_off);
        o0 = fma(o0, alpha, pv * float(vv.x));
        o1 = fma(o1, alpha, pv * float(vv.y));
        o2 = fma(o2, alpha, pv * float(vv.z));
        o3 = fma(o3, alpha, pv * float(vv.w));
        m_i = m_new;
    }

    size_t slot = size_t(h) * size_t(p.num_splits) + size_t(sp);
    size_t po_off = slot * size_t(p.head_dim) + size_t(lane * 4);
    partial_o[po_off + 0] = o0;
    partial_o[po_off + 1] = o1;
    partial_o[po_off + 2] = o2;
    partial_o[po_off + 3] = o3;
    if (lane == 0) {
        partial_m[slot] = m_i;
        partial_l[slot] = l_i;
    }
}

kernel void decode_flash_attn_reduce_bf16(
    const device float* partial_o [[buffer(0)]],
    const device float* partial_m [[buffer(1)]],
    const device float* partial_l [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant SplitKvParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint h = tgid.y;
    if (h >= p.num_heads) {
        return;
    }

    float m_max = -1e30f;
    for (uint sp = 0; sp < p.num_splits; ++sp) {
        m_max = max(m_max, partial_m[size_t(h) * size_t(p.num_splits) + size_t(sp)]);
    }

    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint sp = 0; sp < p.num_splits; ++sp) {
        size_t slot = size_t(h) * size_t(p.num_splits) + size_t(sp);
        float ls = partial_l[slot];
        if (ls <= 0.0f) {
            continue;
        }
        float w = exp(partial_m[slot] - m_max);
        l_tot = fma(ls, w, l_tot);
        size_t po_off = slot * size_t(p.head_dim) + size_t(lane * 4);
        o0 = fma(partial_o[po_off + 0], w, o0);
        o1 = fma(partial_o[po_off + 1], w, o1);
        o2 = fma(partial_o[po_off + 2], w, o2);
        o3 = fma(partial_o[po_off + 3], w, o3);
    }

    float inv_l = 1.0f / l_tot;
    size_t out_off = size_t(h * p.head_dim) + size_t(lane * 4);
    bfloat4 res = bfloat4(bfloat(o0 * inv_l), bfloat(o1 * inv_l), bfloat(o2 * inv_l), bfloat(o3 * inv_l));
    *reinterpret_cast<device bfloat4*>(out + out_off) = res;
}

/// Graph-invariant Split-KV Flash-Decoding pass 1 reading `kv_len` from device buffer
/// `kv_len_dev[0]` (zero scalar param updates across decode steps).
kernel void decode_flash_attn_split_devlen_bf16(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    device float* partial_o [[buffer(3)]],
    device float* partial_m [[buffer(4)]],
    device float* partial_l [[buffer(5)]],
    const device uint* kv_len_dev [[buffer(6)]],
    constant SplitKvParams& p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint sp = tgid.x;
    uint h = tgid.y;
    if (sp >= p.num_splits || h >= p.num_heads) {
        return;
    }

    uint kv_len = kv_len_dev[0];
    uint chunk = (kv_len + p.num_splits - 1) / p.num_splits;
    uint t_start = sp * chunk;
    uint t_end = min(t_start + chunk, kv_len);

    uint dim = p.num_heads * p.head_dim;
    size_t head_lane_off = size_t(h * p.head_dim) + size_t(lane * 4);
    bfloat4 qv = *reinterpret_cast<const device bfloat4*>(q + head_lane_off);
    float q0 = float(qv.x) * p.scale;
    float q1 = float(qv.y) * p.scale;
    float q2 = float(qv.z) * p.scale;
    float q3 = float(qv.w) * p.scale;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        size_t kv_off = size_t(t) * size_t(dim) + head_lane_off;
        bfloat4 kv = *reinterpret_cast<const device bfloat4*>(k_cache + kv_off);
        float dot = fma(q0, float(kv.x), fma(q1, float(kv.y), fma(q2, float(kv.z), q3 * float(kv.w))));
        float score = simd_sum(dot);

        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float pv = exp(score - m_new);
        l_i = fma(l_i, alpha, pv);

        bfloat4 vv = *reinterpret_cast<const device bfloat4*>(v_cache + kv_off);
        o0 = fma(o0, alpha, pv * float(vv.x));
        o1 = fma(o1, alpha, pv * float(vv.y));
        o2 = fma(o2, alpha, pv * float(vv.z));
        o3 = fma(o3, alpha, pv * float(vv.w));
        m_i = m_new;
    }

    size_t slot = size_t(h) * size_t(p.num_splits) + size_t(sp);
    size_t po_off = slot * size_t(p.head_dim) + size_t(lane * 4);
    partial_o[po_off + 0] = o0;
    partial_o[po_off + 1] = o1;
    partial_o[po_off + 2] = o2;
    partial_o[po_off + 3] = o3;
    if (lane == 0) {
        partial_m[slot] = m_i;
        partial_l[slot] = l_i;
    }
}
