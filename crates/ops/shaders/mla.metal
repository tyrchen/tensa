// Shared backend-generic Multi-Head Latent Attention (MLA) with compressed latent KV cache,
// interleaved/split partial RoPE, head-wise output gating, and Split-KV FlashDecoding for
// `tensa-ops` (`clade:RFC-175`, `clade:DES-598`).

#include "tensa_bf16_compat.h"

struct MlaRopeParams {
    uint num_tokens;
    uint n_heads;
    uint rope_dim;
    uint start_pos;
    uint layout_mode; // 0: interleaved-in -> split-out (LLaDA/DeepSeek), 1: interleaved-in -> interleaved-out, 2: split-in -> split-out
    float rope_theta;
    uint pad0;
    uint pad1;
};

struct MlaKvAppendParams {
    uint num_tokens;
    uint kv_lora_rank;
    uint rope_dim;
    uint start_pos;
    uint capacity;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct MlaAttnParams {
    uint q_len;
    uint kv_len;
    uint start_pos;
    uint n_heads;
    uint kv_lora_rank;
    uint rope_dim;
    uint num_splits;
    uint preview_bidir; // 0: causal (k <= start_pos + qi), 1: bidirectional over [0..kv_len)
    float scale;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct MlaHeadGateParams {
    uint num_tokens;
    uint n_heads;
    uint head_dim;
    uint pad0;
};

struct MlaBatchedHeadProjParams {
    uint num_tokens;
    uint n_heads;
    uint k_in;
    uint n_out;
};

struct MlaSplit2dParams {
    uint num_rows;
    uint dim_a;
    uint dim_b;
    uint pad0;
};

// ============================================================================
// 1. Partial RoPE (Interleaved / Split) in FP32
//    Grid: (ceil(n_heads * (rope_dim / 2) / 64), num_tokens, 1), TG: (64, 1, 1)
// ============================================================================
kernel void mla_rope_bf16(
    const device bf16_t* XIn [[buffer(0)]],   // [T, n_heads, rope_dim]
    device bf16_t* XOut [[buffer(1)]],        // [T, n_heads, rope_dim]
    constant MlaRopeParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint half_d = p.rope_dim >> 1u;
    uint total_pairs = p.n_heads * half_d;
    uint pair_idx = gid.x;
    uint t = gid.y;
    if (pair_idx >= total_pairs || t >= p.num_tokens) return;

    uint h = pair_idx / half_d;
    uint i = pair_idx - h * half_d;
    ulong base = (ulong(t) * p.n_heads + h) * p.rope_dim;

    float pos = float(p.start_pos + t);
    float freq = pow(p.rope_theta, -float(2u * i) / float(p.rope_dim));
    float phase = pos * freq;
    float c = cos(phase);
    float s = sin(phase);

    float a, b;
    if (p.layout_mode == 2u) {
        a = bf16_to_f32(XIn[base + i]);
        b = bf16_to_f32(XIn[base + half_d + i]);
    } else {
        a = bf16_to_f32(XIn[base + 2u * i]);
        b = bf16_to_f32(XIn[base + 2u * i + 1u]);
    }

    float ra = a * c - b * s;
    float rb = b * c + a * s;

    if (p.layout_mode == 1u) {
        XOut[base + 2u * i] = f32_to_bf16(ra);
        XOut[base + 2u * i + 1u] = f32_to_bf16(rb);
    } else {
        XOut[base + i] = f32_to_bf16(ra);
        XOut[base + half_d + i] = f32_to_bf16(rb);
    }
}

kernel void mla_rope_devpos_bf16(
    const device bf16_t* XIn [[buffer(0)]],
    device bf16_t* XOut [[buffer(1)]],
    const device uint* StartPosDev [[buffer(2)]],
    constant MlaRopeParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint half_d = p.rope_dim >> 1u;
    uint total_pairs = p.n_heads * half_d;
    uint pair_idx = gid.x;
    uint t = gid.y;
    if (pair_idx >= total_pairs || t >= p.num_tokens) return;

    uint h = pair_idx / half_d;
    uint i = pair_idx - h * half_d;
    ulong base = (ulong(t) * p.n_heads + h) * p.rope_dim;

    float pos = float(StartPosDev[0] + t);
    float freq = pow(p.rope_theta, -float(2u * i) / float(p.rope_dim));
    float phase = pos * freq;
    float c = cos(phase);
    float s = sin(phase);

    float a, b;
    if (p.layout_mode == 2u) {
        a = bf16_to_f32(XIn[base + i]);
        b = bf16_to_f32(XIn[base + half_d + i]);
    } else {
        a = bf16_to_f32(XIn[base + 2u * i]);
        b = bf16_to_f32(XIn[base + 2u * i + 1u]);
    }

    float ra = a * c - b * s;
    float rb = b * c + a * s;

    if (p.layout_mode == 1u) {
        XOut[base + 2u * i] = f32_to_bf16(ra);
        XOut[base + 2u * i + 1u] = f32_to_bf16(rb);
    } else {
        XOut[base + i] = f32_to_bf16(ra);
        XOut[base + half_d + i] = f32_to_bf16(rb);
    }
}

// ============================================================================
// 2. Compressed Latent KV Cache Append: packs [c_kv, k_rope] into [capacity, kv_lora + rope]
//    Grid: (ceil((kv_lora + rope) / 64), num_tokens, 1), TG: (64, 1, 1)
// ============================================================================
kernel void mla_kv_append_bf16(
    const device bf16_t* CKv [[buffer(0)]],      // [T, kv_lora_rank]
    const device bf16_t* KRope [[buffer(1)]],    // [T, rope_dim]
    device bf16_t* KvCache [[buffer(2)]],        // [capacity, kv_lora_rank + rope_dim]
    constant MlaKvAppendParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint stride = p.kv_lora_rank + p.rope_dim;
    uint d = gid.x;
    uint t = gid.y;
    if (d >= stride || t >= p.num_tokens) return;
    uint dst_pos = p.start_pos + t;
    if (dst_pos >= p.capacity) return;

    bf16_t v = (d < p.kv_lora_rank)
        ? CKv[ulong(t) * p.kv_lora_rank + d]
        : KRope[ulong(t) * p.rope_dim + (d - p.kv_lora_rank)];
    KvCache[ulong(dst_pos) * stride + d] = v;
}

kernel void mla_kv_append_devpos_bf16(
    const device bf16_t* CKv [[buffer(0)]],
    const device bf16_t* KRope [[buffer(1)]],
    device bf16_t* KvCache [[buffer(2)]],
    const device uint* StartPosDev [[buffer(3)]],
    constant MlaKvAppendParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint stride = p.kv_lora_rank + p.rope_dim;
    uint d = gid.x;
    uint t = gid.y;
    if (d >= stride || t >= p.num_tokens) return;
    uint dst_pos = StartPosDev[0] + t;
    if (dst_pos >= p.capacity) return;

    bf16_t v = (d < p.kv_lora_rank)
        ? CKv[ulong(t) * p.kv_lora_rank + d]
        : KRope[ulong(t) * p.rope_dim + (d - p.kv_lora_rank)];
    KvCache[ulong(dst_pos) * stride + d] = v;
}

// ============================================================================
// 3. Matrix-Absorbed MLA Attention (Compressed Latent KV, 4 warps sharing 1 KV row in TG SRAM)
//    Supports kv_lora_rank <= 512, rope_dim <= 128 (4 heads per TG, 128 threads).
//    Grid: (ceil(n_heads / 4), q_len, 1), TG: (128, 1, 1)
// ============================================================================
kernel void mla_attn_absorbed_bf16(
    const device bf16_t* QAbs [[buffer(0)]],     // [q_len, n_heads, kv_lora_rank]
    const device bf16_t* QRope [[buffer(1)]],    // [q_len, n_heads, rope_dim]
    const device bf16_t* KvCache [[buffer(2)]],  // [capacity, kv_lora_rank + rope_dim]
    device bf16_t* OutLatent [[buffer(3)]],      // [q_len, n_heads, kv_lora_rank]
    constant MlaAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h_base = tgid.x * 4u;
    uint h = h_base + sgitg;
    uint qi = tgid.y;
    if (qi >= p.q_len || p.kv_lora_rank > 512u || p.rope_dim > 128u) return;

    uint stride = p.kv_lora_rank + p.rope_dim;
    uint max_k = p.preview_bidir ? p.kv_len : min(p.kv_len, p.start_pos + qi + 1u);
    uint per_lane_kv = (p.kv_lora_rank + 31u) >> 5u; // <= 16
    uint per_lane_r = (p.rope_dim + 31u) >> 5u;      // <= 4

    float q_kv[16];
    float q_r[4];
    float o_acc[16];
    for (uint i = 0u; i < 16u; ++i) { q_kv[i] = 0.0f; o_acc[i] = 0.0f; }
    for (uint i = 0u; i < 4u; ++i) { q_r[i] = 0.0f; }

    bool active_head = (h < p.n_heads);
    if (active_head) {
        ulong qkv_off = (ulong(qi) * p.n_heads + h) * p.kv_lora_rank;
        for (uint i = 0u; i < per_lane_kv; ++i) {
            uint d = lane + i * 32u;
            if (d < p.kv_lora_rank) {
                q_kv[i] = bf16_to_f32(QAbs[qkv_off + d]);
            }
        }
        ulong qr_off = (ulong(qi) * p.n_heads + h) * p.rope_dim;
        for (uint i = 0u; i < per_lane_r; ++i) {
            uint d = lane + i * 32u;
            if (d < p.rope_dim) {
                q_r[i] = bf16_to_f32(QRope[qr_off + d]);
            }
        }
    }

    // Shared KV staging for 4 warps: avoids 4x redundant HBM reads of latent KV rows!
    threadgroup float kv_s[640]; // max 512 + 128
    uint tid = sgitg * 32u + lane;
    float m_run = -INFINITY;
    float l_run = 0.0f;
    float scale_log2 = p.scale * 1.4426950408889634f;

    for (uint ki = 0u; ki < max_k; ++ki) {
        ulong row_off = ulong(ki) * stride;
        if ((stride & 3u) == 0u) {
            uint stride4 = stride >> 2u;
            const device ushort4* kv4 = reinterpret_cast<const device ushort4*>(KvCache + row_off);
            for (uint d4 = tid; d4 < stride4; d4 += 128u) {
                ushort4 v = kv4[d4];
                uint base = d4 << 2u;
                kv_s[base]      = as_type<float>(uint(v.x) << 16u);
                kv_s[base + 1u] = as_type<float>(uint(v.y) << 16u);
                kv_s[base + 2u] = as_type<float>(uint(v.z) << 16u);
                kv_s[base + 3u] = as_type<float>(uint(v.w) << 16u);
            }
        } else {
            for (uint d = tid; d < stride; d += 128u) {
                kv_s[d] = bf16_to_f32(KvCache[row_off + d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_head) {
            float dot = 0.0f;
            for (uint i = 0u; i < per_lane_kv; ++i) {
                uint d = lane + i * 32u;
                if (d < p.kv_lora_rank) {
                    dot = fma(q_kv[i], kv_s[d], dot);
                }
            }
            for (uint i = 0u; i < per_lane_r; ++i) {
                uint d = lane + i * 32u;
                if (d < p.rope_dim) {
                    dot = fma(q_r[i], kv_s[p.kv_lora_rank + d], dot);
                }
            }
            float s_log2 = simd_sum(dot) * scale_log2;
            float m_new = max(m_run, s_log2);
            float alpha = (m_run == -INFINITY) ? 0.0f : exp2(m_run - m_new);
            float w = exp2(s_log2 - m_new);
            l_run = l_run * alpha + w;
            for (uint i = 0u; i < per_lane_kv; ++i) {
                uint d = lane + i * 32u;
                if (d < p.kv_lora_rank) {
                    o_acc[i] = fma(w, kv_s[d], o_acc[i] * alpha);
                }
            }
            m_run = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_head) {
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        ulong out_off = (ulong(qi) * p.n_heads + h) * p.kv_lora_rank;
        for (uint i = 0u; i < per_lane_kv; ++i) {
            uint d = lane + i * 32u;
            if (d < p.kv_lora_rank) {
                OutLatent[out_off + d] = f32_to_bf16(o_acc[i] * inv_l);
            }
        }
    }
}

// ============================================================================
// 4. Split-KV FlashDecoding Pass 1 (q_len == 1, long context) & Pass 2 Reduce
//    Pass 1 Grid: (ceil(n_heads / 4), num_splits, 1), TG: (128, 1, 1)
// ============================================================================
kernel void mla_decode_splitkv_pass1_bf16(
    const device bf16_t* QAbs [[buffer(0)]],
    const device bf16_t* QRope [[buffer(1)]],
    const device bf16_t* KvCache [[buffer(2)]],
    device float* PartialO [[buffer(3)]],        // [n_heads, num_splits, kv_lora_rank]
    device float* PartialLse [[buffer(4)]],      // [n_heads, num_splits]
    constant MlaAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x * 4u + sgitg;
    uint sp = tgid.y;
    if (sp >= p.num_splits || p.kv_lora_rank > 512u || p.rope_dim > 128u) return;

    uint stride = p.kv_lora_rank + p.rope_dim;
    uint chunk = (p.kv_len + p.num_splits - 1u) / p.num_splits;
    uint k_start = sp * chunk;
    uint k_end = min(p.kv_len, k_start + chunk);
    uint per_lane_kv = (p.kv_lora_rank + 31u) >> 5u;
    uint per_lane_r = (p.rope_dim + 31u) >> 5u;

    float q_kv[16];
    float q_r[4];
    float o_acc[16];
    for (uint i = 0u; i < 16u; ++i) { q_kv[i] = 0.0f; o_acc[i] = 0.0f; }
    for (uint i = 0u; i < 4u; ++i) { q_r[i] = 0.0f; }

    bool active_head = (h < p.n_heads);
    if (active_head && k_start < k_end) {
        ulong qkv_off = ulong(h) * p.kv_lora_rank;
        for (uint i = 0u; i < per_lane_kv; ++i) {
            uint d = lane + i * 32u;
            if (d < p.kv_lora_rank) q_kv[i] = bf16_to_f32(QAbs[qkv_off + d]);
        }
        ulong qr_off = ulong(h) * p.rope_dim;
        for (uint i = 0u; i < per_lane_r; ++i) {
            uint d = lane + i * 32u;
            if (d < p.rope_dim) q_r[i] = bf16_to_f32(QRope[qr_off + d]);
        }
    }

    threadgroup float kv_s[640];
    uint tid = sgitg * 32u + lane;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (uint ki = k_start; ki < k_end; ++ki) {
        ulong row_off = ulong(ki) * stride;
        if ((stride & 3u) == 0u) {
            uint stride4 = stride >> 2u;
            const device ushort4* kv4 = reinterpret_cast<const device ushort4*>(KvCache + row_off);
            for (uint d4 = tid; d4 < stride4; d4 += 128u) {
                ushort4 v = kv4[d4];
                uint base = d4 << 2u;
                kv_s[base]      = as_type<float>(uint(v.x) << 16u);
                kv_s[base + 1u] = as_type<float>(uint(v.y) << 16u);
                kv_s[base + 2u] = as_type<float>(uint(v.z) << 16u);
                kv_s[base + 3u] = as_type<float>(uint(v.w) << 16u);
            }
        } else {
            for (uint d = tid; d < stride; d += 128u) {
                kv_s[d] = bf16_to_f32(KvCache[row_off + d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_head) {
            float dot = 0.0f;
            for (uint i = 0u; i < per_lane_kv; ++i) {
                uint d = lane + i * 32u;
                if (d < p.kv_lora_rank) dot = fma(q_kv[i], kv_s[d], dot);
            }
            for (uint i = 0u; i < per_lane_r; ++i) {
                uint d = lane + i * 32u;
                if (d < p.rope_dim) dot = fma(q_r[i], kv_s[p.kv_lora_rank + d], dot);
            }
            float s = simd_sum(dot) * p.scale;
            float m_new = max(m_run, s);
            float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
            float w = exp(s - m_new);
            l_run = l_run * alpha + w;
            for (uint i = 0u; i < per_lane_kv; ++i) {
                uint d = lane + i * 32u;
                if (d < p.kv_lora_rank) o_acc[i] = fma(w, kv_s[d], o_acc[i] * alpha);
            }
            m_run = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_head) {
        ulong po_off = (ulong(h) * p.num_splits + sp) * p.kv_lora_rank;
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        for (uint i = 0u; i < per_lane_kv; ++i) {
            uint d = lane + i * 32u;
            if (d < p.kv_lora_rank) PartialO[po_off + d] = o_acc[i] * inv_l;
        }
        if (lane == 0u) {
            PartialLse[ulong(h) * p.num_splits + sp] = (l_run > 0.0f) ? (m_run + log(l_run)) : -INFINITY;
        }
    }
}

// Pass 2 Grid: (n_heads, 1, 1), TG: (128, 1, 1)
kernel void mla_decode_splitkv_pass2_bf16(
    const device float* PartialO [[buffer(0)]],
    const device float* PartialLse [[buffer(1)]],
    device bf16_t* OutLatent [[buffer(2)]],
    constant MlaAttnParams& p [[buffer(3)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint h = tgid_x;
    if (h >= p.n_heads) return;

    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float lse = PartialLse[ulong(h) * p.num_splits + sp];
        m_max = max(m_max, lse);
    }

    float denom = 0.0f;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float lse = PartialLse[ulong(h) * p.num_splits + sp];
        if (lse > -1e30f) denom += exp(lse - m_max);
    }
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    for (uint d = tid; d < p.kv_lora_rank; d += 128u) {
        float acc = 0.0f;
        for (uint sp = 0u; sp < p.num_splits; ++sp) {
            float lse = PartialLse[ulong(h) * p.num_splits + sp];
            if (lse > -1e30f) {
                float w = exp(lse - m_max) * inv_denom;
                acc = fma(w, PartialO[(ulong(h) * p.num_splits + sp) * p.kv_lora_rank + d], acc);
            }
        }
        OutLatent[ulong(h) * p.kv_lora_rank + d] = f32_to_bf16(acc);
    }
}

// ============================================================================
// 5. Head-wise Sigmoid Attention Output Gate: out[t, h, d] *= sigmoid(gate[t, h])
//    Grid: (ceil(n_heads * head_dim / 64), num_tokens, 1), TG: (64, 1, 1)
// ============================================================================
kernel void mla_head_gate_bf16(
    device bf16_t* Out [[buffer(0)]],            // [T, n_heads, head_dim]
    const device bf16_t* Gate [[buffer(1)]],     // [T, n_heads]
    constant MlaHeadGateParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row = p.n_heads * p.head_dim;
    uint idx = gid.x;
    uint t = gid.y;
    if (idx >= row || t >= p.num_tokens) return;
    uint h = idx / p.head_dim;
    float g = bf16_to_f32(Gate[ulong(t) * p.n_heads + h]);
    float s = 1.0f / (1.0f + exp(-g));
    ulong off = ulong(t) * row + idx;
    Out[off] = f32_to_bf16(bf16_to_f32(Out[off]) * s);
}

// ============================================================================
// 6. Batched Per-Head Linear Projection: Out[t, h, n] = sum_k X[t, h, k] * W[h, n, k]
//    Replaces `T * H` serial single-head GEMV launches for MLA W_UK & W_UV absorption.
//    Grid: (ceil(n_out / 4), n_heads, num_tokens), TG: (32, 4, 1)
// ============================================================================
kernel void mla_batched_head_proj_bf16(
    const device bf16_t* X [[buffer(0)]],             // [T, H, K]
    const device bf16_t* W [[buffer(1)]],             // [H, N, K]
    device bf16_t* Out [[buffer(2)]],                 // [T, H, N]
    constant MlaBatchedHeadProjParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    uint n = tgid.x * 4u + lid.y;
    uint h = tgid.y;
    uint t = tgid.z;
    if (h >= p.n_heads || t >= p.num_tokens) return;

    ulong x_off = (ulong(t) * p.n_heads + h) * p.k_in;
    // Stage X[t, h, 0..K] into threadgroup SRAM once for all 4 output rows when K <= 1024
    threadgroup float xs[1024];
    bool use_sram = (p.k_in <= 1024u);
    if (use_sram) {
        uint tid = lid.y * 32u + lid.x;
        if ((p.k_in & 3u) == 0u) {
            uint k4 = p.k_in >> 2u;
            const device ushort4* x4 = reinterpret_cast<const device ushort4*>(X + x_off);
            for (uint i = tid; i < k4; i += 128u) {
                ushort4 xv = x4[i];
                uint b = i << 2u;
                xs[b]      = as_type<float>(uint(xv.x) << 16u);
                xs[b + 1u] = as_type<float>(uint(xv.y) << 16u);
                xs[b + 2u] = as_type<float>(uint(xv.z) << 16u);
                xs[b + 3u] = as_type<float>(uint(xv.w) << 16u);
            }
        } else {
            for (uint i = tid; i < p.k_in; i += 128u) {
                xs[i] = bf16_to_f32(X[x_off + i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (n >= p.n_out) return;

    ulong w_off = (ulong(h) * p.n_out + n) * p.k_in;
    float acc = 0.0f;
    if (use_sram && (p.k_in & 3u) == 0u) {
        uint k4 = p.k_in >> 2u;
        const device ushort4* w4 = reinterpret_cast<const device ushort4*>(W + w_off);
        for (uint i = lid.x; i < k4; i += 32u) {
            ushort4 wv = w4[i];
            uint b = i << 2u;
            float4 w_f = float4(
                as_type<float>(uint(wv.x) << 16u),
                as_type<float>(uint(wv.y) << 16u),
                as_type<float>(uint(wv.z) << 16u),
                as_type<float>(uint(wv.w) << 16u)
            );
            float4 x_f = float4(xs[b], xs[b + 1u], xs[b + 2u], xs[b + 3u]);
            acc += dot(x_f, w_f);
        }
    } else {
        for (uint k = lid.x; k < p.k_in; k += 32u) {
            float xv = use_sram ? xs[k] : bf16_to_f32(X[x_off + k]);
            acc = fma(xv, bf16_to_f32(W[w_off + k]), acc);
        }
    }
    float total = simd_sum(acc);
    if (lid.x == 0u) {
        Out[(ulong(t) * p.n_heads + h) * p.n_out + n] = f32_to_bf16(total);
    }
}

// ============================================================================
// 7. Fused 2D Row Split: Src[R, A + B] -> DstA[R, A] + DstB[R, B]
//    Replaces `2 * T * H` serial copy dispatches for MLA q_b and kv_a splits.
//    Grid: (ceil((A + B) / 64), R, 1), TG: (64, 1, 1)
// ============================================================================
kernel void mla_split_2d_bf16(
    const device bf16_t* Src [[buffer(0)]],
    device bf16_t* DstA [[buffer(1)]],
    device bf16_t* DstB [[buffer(2)]],
    constant MlaSplit2dParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint r = gid.y;
    uint total = p.dim_a + p.dim_b;
    if (col >= total || r >= p.num_rows) return;
    bf16_t val = Src[ulong(r) * total + col];
    if (col < p.dim_a) {
        DstA[ulong(r) * p.dim_a + col] = val;
    } else {
        DstB[ulong(r) * p.dim_b + (col - p.dim_a)] = val;
    }
}
