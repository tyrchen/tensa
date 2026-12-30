// Shared backend-generic NoPE (No Positional Embedding) Causal GQA FlashAttention & Split-KV
// FlashDecoding Metal kernels (BF16 KV and 4-bit Hadamard Rotated KV `SharedKvRotOps`) for
// `tensa-ops` (`clade:RFC-160`, `clade:PLAN-122`).

#include "tensa_bf16_compat.h"

struct NopeKvAppendParams {
    uint num_tokens;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint capacity;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct NopeAttnParams {
    uint q_len;
    uint kv_len;       // Total valid cached tokens after append (`start_pos + q_len`)
    uint start_pos;    // Logical position of query token 0
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint num_splits;   // Split-KV count (> 1 for Split-KV decode)
    uint group_size;   // RotQ4 group size (`min(32, head_dim)`; ignored for BF16)
    float scale;       // 1 / sqrt(head_dim)
    uint pad0;
    uint pad1;
    uint pad2;
};

// ============================================================================
// 1. Contiguous BF16 KV Cache Append
//    Grid: (ceil(n_kv_heads * head_dim / 64), num_tokens, 1), TG: (64, 1, 1)
// ============================================================================
kernel void nope_kv_append_bf16(
    const device bf16_t* KIn [[buffer(0)]],   // [T, n_kv_heads, head_dim]
    const device bf16_t* VIn [[buffer(1)]],   // [T, n_kv_heads, head_dim]
    device bf16_t* KCache [[buffer(2)]],      // [capacity, n_kv_heads, head_dim]
    device bf16_t* VCache [[buffer(3)]],      // [capacity, n_kv_heads, head_dim]
    constant NopeKvAppendParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint row_elems = p.n_kv_heads * p.head_dim;
    uint idx = gid.x;
    uint t = gid.y;
    if (idx >= row_elems || t >= p.num_tokens) return;
    uint dst_pos = p.start_pos + t;
    if (dst_pos >= p.capacity) return;

    ulong src_off = ulong(t) * row_elems + idx;
    ulong dst_off = ulong(dst_pos) * row_elems + idx;
    KCache[dst_off] = KIn[src_off];
    VCache[dst_off] = VIn[src_off];
}

// ============================================================================
// 2. Causal NoPE GQA FlashAttention-2 (BF16 KV, GQA-shared BK=16 TG SRAM, exp2)
//    Grid: (n_kv_heads * ceil(gqa / 16), q_len, 1), TG: (128, 1, 1)
//    Up to 16 Q-heads sharing the same KV head & query token reuse one K/V tile.
// ============================================================================
kernel void nope_gqa_attn_bf16(
    const device bf16_t* Q [[buffer(0)]],      // [q_len, n_heads, head_dim]
    const device bf16_t* KCache [[buffer(1)]], // [kv_len, n_kv_heads, head_dim]
    const device bf16_t* VCache [[buffer(2)]], // [kv_len, n_kv_heads, head_dim]
    device bf16_t* Out [[buffer(3)]],          // [q_len, n_heads, head_dim]
    constant NopeAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint gqa = p.n_heads / p.n_kv_heads;
    uint g_blocks = (gqa + 15u) >> 4u;
    uint kvh = tgid.x / g_blocks;
    uint g_blk = tgid.x - kvh * g_blocks;
    uint qi = tgid.y;
    if (kvh >= p.n_kv_heads || qi >= p.q_len || p.head_dim > 256u) return;

    uint max_k = min(p.kv_len, p.start_pos + qi + 1u);
    uint hd = p.head_dim;
    uint kv_stride = p.n_kv_heads * hd;

    uint h_group_start = kvh * gqa + g_blk * 16u;
    uint h_group_end = min(kvh * gqa + gqa, h_group_start + 16u);
    uint h_base = h_group_start + sgitg * 4u;
    uint h_cnt = (h_base < h_group_end) ? min(4u, h_group_end - h_base) : 0u;

    // Fast path for head_dim == 128 (Cascade-3): GQA-shared BK=16 TG SRAM + block online softmax.
    if (hd == 128u) {
        threadgroup float4 K_s[16 * 32];
        threadgroup float4 V_s[16 * 32];

        float4 q_r[4];
        float4 o_r[4];
        float m_r[4];
        float l_r[4];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            if (r < h_cnt) {
                const device bf16_t* q_row = Q + (ulong(qi) * p.n_heads + (h_base + r)) * 128ul;
                q_r[r] = bf16x4_to_f32x4(q_row + (lane << 2u));
            } else {
                q_r[r] = float4(0.0f);
            }
            o_r[r] = float4(0.0f);
            m_r[r] = -INFINITY;
            l_r[r] = 0.0f;
        }

        float scale_log2 = p.scale * 1.4426950408889634f;
        uint d4_off = lane << 2u;

        for (uint k0 = 0u; k0 < max_k; k0 += 16u) {
            uint k_cnt = min(16u, max_k - k0);
            #pragma clang loop unroll(full)
            for (uint step = 0u; step < 4u; ++step) {
                uint row = (step << 2u) + sgitg;
                if (row < k_cnt) {
                    ulong kv_base = ulong(k0 + row) * kv_stride + ulong(kvh) * 128ul + d4_off;
                    K_s[(row << 5u) + lane] = bf16x4_to_f32x4(KCache + kv_base);
                    V_s[(row << 5u) + lane] = bf16x4_to_f32x4(VCache + kv_base);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (h_cnt > 0u) {
                float s[4][16];
                float m_blk[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
                for (uint k = 0u; k < k_cnt; ++k) {
                    float4 kv = K_s[(k << 5u) + lane];
                    #pragma clang loop unroll(full)
                    for (uint r = 0u; r < 4u; ++r) {
                        float sc = simd_sum(dot(q_r[r], kv)) * scale_log2;
                        s[r][k] = sc;
                        m_blk[r] = max(m_blk[r], sc);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    float m_new = max(m_r[r], m_blk[r]);
                    float alpha = (m_r[r] == -INFINITY) ? 0.0f : exp2(m_r[r] - m_new);
                    o_r[r] *= alpha;
                    l_r[r] *= alpha;
                    m_r[r] = m_new;
                }
                for (uint k = 0u; k < k_cnt; ++k) {
                    float4 vv = V_s[(k << 5u) + lane];
                    #pragma clang loop unroll(full)
                    for (uint r = 0u; r < 4u; ++r) {
                        float beta = exp2(s[r][k] - m_r[r]);
                        l_r[r] += beta;
                        o_r[r] = fma(float4(beta), vv, o_r[r]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint r = 0u; r < h_cnt; ++r) {
            float inv_l = (l_r[r] > 0.0f) ? (1.0f / l_r[r]) : 0.0f;
            float4 ov = o_r[r] * inv_l;
            device bf16_t* out_row = Out + (ulong(qi) * p.n_heads + (h_base + r)) * 128ul + d4_off;
            out_row[0] = f32_to_bf16(ov.x);
            out_row[1] = f32_to_bf16(ov.y);
            out_row[2] = f32_to_bf16(ov.z);
            out_row[3] = f32_to_bf16(ov.w);
        }
        return;
    }

    // General head_dim != 128 fallback.
    uint n_iters = (hd + 31u) >> 5;
    for (uint r = 0u; r < h_cnt; ++r) {
        uint h = h_base + r;
        const device bf16_t* q_row = Q + (ulong(qi) * p.n_heads + h) * hd;
        float q_reg[8];
        float o_reg[8];
        for (uint it = 0u; it < 8u; ++it) {
            uint d = lane + (it << 5);
            q_reg[it] = (d < hd) ? bf16_to_f32(q_row[d]) : 0.0f;
            o_reg[it] = 0.0f;
        }
        float m_run = -INFINITY;
        float l_run = 0.0f;
        for (uint ki = 0u; ki < max_k; ++ki) {
            ulong kv_base = ulong(ki) * kv_stride + ulong(kvh) * hd;
            const device bf16_t* k_row = KCache + kv_base;
            const device bf16_t* v_row = VCache + kv_base;
            float dot_qk = 0.0f;
            for (uint it = 0u; it < n_iters; ++it) {
                uint d = lane + (it << 5);
                if (d < hd) dot_qk = fma(q_reg[it], bf16_to_f32(k_row[d]), dot_qk);
            }
            float score = simd_sum(dot_qk) * p.scale;
            float m_new = max(m_run, score);
            float alpha = (m_run == -INFINITY) ? 0.0f : precise::exp(m_run - m_new);
            float beta = precise::exp(score - m_new);
            l_run = l_run * alpha + beta;
            m_run = m_new;
            for (uint it = 0u; it < n_iters; ++it) {
                uint d = lane + (it << 5);
                if (d < hd) o_reg[it] = fma(o_reg[it], alpha, beta * bf16_to_f32(v_row[d]));
            }
        }
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        device bf16_t* out_row = Out + (ulong(qi) * p.n_heads + h) * hd;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) out_row[d] = f32_to_bf16(o_reg[it] * inv_l);
        }
    }
}

// ============================================================================
// 3. Split-KV FlashDecoding (`q_len == 1`, BF16 KV)
//    Pass 1: Grid (n_heads, num_splits, 1), TG (32, 1, 1) -> PartialO [H, S, D], PartialLse [H, S, 2]
//    Pass 2: Grid (n_heads, 1, 1),          TG (32, 1, 1) -> Out [1, H, D]
// ============================================================================
kernel void nope_gqa_decode_splitkv_pass1_bf16(
    const device bf16_t* Q [[buffer(0)]],
    const device bf16_t* KCache [[buffer(1)]],
    const device bf16_t* VCache [[buffer(2)]],
    device float* PartialO [[buffer(3)]],     // [n_heads, num_splits, head_dim]
    device float* PartialLse [[buffer(4)]],   // [n_heads, num_splits, 2] (max, sum_exp)
    constant NopeAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint sp = tgid.y;
    if (h >= p.n_heads || sp >= p.num_splits || p.head_dim > 256u) return;

    uint hd = p.head_dim;
    uint kvh = h / (p.n_heads / p.n_kv_heads);
    uint kv_stride = p.n_kv_heads * hd;

    uint chunk = (p.kv_len + p.num_splits - 1u) / p.num_splits;
    uint k0 = sp * chunk;
    uint k1 = min(k0 + chunk, p.kv_len);

    ulong po_base = (ulong(h) * p.num_splits + sp) * hd;
    ulong lse_base = (ulong(h) * p.num_splits + sp) * 2ul;

    if (k0 >= k1) {
        if (lane == 0u) {
            PartialLse[lse_base] = -INFINITY;
            PartialLse[lse_base + 1ul] = 0.0f;
        }
        for (uint d = lane; d < hd; d += 32u) {
            PartialO[po_base + d] = 0.0f;
        }
        return;
    }

    if (hd == 128u) {
        uint d4 = lane << 2u;
        float4 qv = bf16x4_to_f32x4(Q + ulong(h) * 128ul + d4);
        float4 ov = float4(0.0f);
        float m_run = -INFINITY;
        float l_run = 0.0f;
        float scale_log2 = p.scale * 1.4426950408889634f;
        for (uint ki = k0; ki < k1; ++ki) {
            ulong kv_base = ulong(ki) * kv_stride + ulong(kvh) * 128ul + d4;
            float score = simd_sum(dot(qv, bf16x4_to_f32x4(KCache + kv_base))) * scale_log2;
            float m_new = max(m_run, score);
            float alpha = (m_run == -INFINITY) ? 0.0f : exp2(m_run - m_new);
            float beta = exp2(score - m_new);
            l_run = l_run * alpha + beta;
            m_run = m_new;
            ov = fma(ov, float4(alpha), float4(beta) * bf16x4_to_f32x4(VCache + kv_base));
        }
        if (lane == 0u) {
            // Convert log2 max back to natural log so pass2 remains format-agnostic.
            PartialLse[lse_base] = m_run * 0.6931471805599453f;
            PartialLse[lse_base + 1ul] = l_run;
        }
        *reinterpret_cast<device float4*>(PartialO + po_base + d4) = ov;
        return;
    }

    const device bf16_t* q_row = Q + ulong(h) * hd;
    float q_reg[8];
    float o_reg[8];
    uint n_iters = (hd + 31u) >> 5;
    for (uint it = 0u; it < 8u; ++it) {
        uint d = lane + (it << 5);
        q_reg[it] = (d < hd) ? bf16_to_f32(q_row[d]) : 0.0f;
        o_reg[it] = 0.0f;
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;
    for (uint ki = k0; ki < k1; ++ki) {
        ulong kv_base = ulong(ki) * kv_stride + ulong(kvh) * hd;
        const device bf16_t* k_row = KCache + kv_base;
        const device bf16_t* v_row = VCache + kv_base;
        float dot_qk = 0.0f;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) dot_qk = fma(q_reg[it], bf16_to_f32(k_row[d]), dot_qk);
        }
        float score = simd_sum(dot_qk) * p.scale;
        float m_new = max(m_run, score);
        float alpha = (m_run == -INFINITY) ? 0.0f : precise::exp(m_run - m_new);
        float beta = precise::exp(score - m_new);
        l_run = l_run * alpha + beta;
        m_run = m_new;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) o_reg[it] = fma(o_reg[it], alpha, beta * bf16_to_f32(v_row[d]));
        }
    }

    if (lane == 0u) {
        PartialLse[lse_base] = m_run;
        PartialLse[lse_base + 1ul] = l_run;
    }
    for (uint it = 0u; it < n_iters; ++it) {
        uint d = lane + (it << 5);
        if (d < hd) PartialO[po_base + d] = o_reg[it];
    }
}

kernel void nope_gqa_decode_splitkv_pass2_bf16(
    const device float* PartialO [[buffer(0)]],
    const device float* PartialLse [[buffer(1)]],
    device bf16_t* Out [[buffer(2)]],
    constant NopeAttnParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid;
    if (h >= p.n_heads || p.head_dim > 256u) return;

    uint hd = p.head_dim;
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float m_s = PartialLse[(ulong(h) * p.num_splits + sp) * 2ul];
        m_max = max(m_max, m_s);
    }

    float l_tot = 0.0f;
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint n_iters = (hd + 31u) >> 5;

    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        ulong lse_base = (ulong(h) * p.num_splits + sp) * 2ul;
        float m_s = PartialLse[lse_base];
        float l_s = PartialLse[lse_base + 1ul];
        if (l_s <= 0.0f || m_s == -INFINITY) continue;
        float w = precise::exp(m_s - m_max);
        l_tot = fma(l_s, w, l_tot);
        ulong po_base = (ulong(h) * p.num_splits + sp) * hd;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) o_reg[it] = fma(PartialO[po_base + d], w, o_reg[it]);
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    device bf16_t* out_row = Out + ulong(h) * hd;
    for (uint it = 0u; it < n_iters; ++it) {
        uint d = lane + (it << 5);
        if (d < hd) out_row[d] = f32_to_bf16(o_reg[it] * inv_l);
    }
}

// ============================================================================
// 4. Causal NoPE GQA Attention over 4-bit Hadamard Rotated KV (`SharedKvRotOps`)
//    Caller applies `SharedKvRotOps::hadamard_rot_bf16` to Q before and Out after!
// ============================================================================
inline float rotq4_dequant_elem(
    const device uchar* packed_row,
    const device half* meta_row,
    uint d,
    uint group_size
) {
    uint g = d / group_size;
    float sc = float(meta_row[g * 2u]);
    float mn = float(meta_row[g * 2u + 1u]);
    uchar byte = packed_row[d >> 1u];
    uint q = ((d & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
    return fma(float(q), sc, mn);
}

inline float4 rotq4_dequant_vec4(
    const device uchar* packed_row,
    const device half* meta_row,
    uint d4,
    uint group_size
) {
    uint g = d4 / group_size;
    float sc = float(meta_row[g * 2u]);
    float mn = float(meta_row[g * 2u + 1u]);
    uint byte_off = d4 >> 1u;
    uchar b0 = packed_row[byte_off];
    uchar b1 = packed_row[byte_off + 1u];
    return float4(
        fma(float(b0 & 0x0Fu), sc, mn),
        fma(float((b0 >> 4u) & 0x0Fu), sc, mn),
        fma(float(b1 & 0x0Fu), sc, mn),
        fma(float((b1 >> 4u) & 0x0Fu), sc, mn)
    );
}

kernel void nope_gqa_attn_rotq4_bf16(
    const device bf16_t* QRot [[buffer(0)]],      // [q_len, n_heads, head_dim] (FWHT rotated)
    const device uchar* KPacked [[buffer(1)]],    // [capacity, n_kv_heads, head_dim / 2]
    const device half* KMeta [[buffer(2)]],       // [capacity, n_kv_heads, num_groups, 2]
    const device uchar* VPacked [[buffer(3)]],    // [capacity, n_kv_heads, head_dim / 2]
    const device half* VMeta [[buffer(4)]],       // [capacity, n_kv_heads, num_groups, 2]
    device bf16_t* OutRot [[buffer(5)]],          // [q_len, n_heads, head_dim] (FWHT rotated)
    constant NopeAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint gqa = p.n_heads / p.n_kv_heads;
    uint g_blocks = (gqa + 15u) >> 4u;
    uint kvh = tgid.x / g_blocks;
    uint g_blk = tgid.x - kvh * g_blocks;
    uint qi = tgid.y;
    if (kvh >= p.n_kv_heads || qi >= p.q_len || p.head_dim > 256u) return;

    uint hd = p.head_dim;
    uint gs = p.group_size;
    uint num_groups = hd / gs;
    uint max_k = min(p.kv_len, p.start_pos + qi + 1u);

    uint h_group_start = kvh * gqa + g_blk * 16u;
    uint h_group_end = min(kvh * gqa + gqa, h_group_start + 16u);
    uint h_base = h_group_start + sgitg * 4u;
    uint h_cnt = (h_base < h_group_end) ? min(4u, h_group_end - h_base) : 0u;

    if (hd == 128u) {
        threadgroup float4 K_s[16 * 32];
        threadgroup float4 V_s[16 * 32];

        float4 q_r[4];
        float4 o_r[4];
        float m_r[4];
        float l_r[4];
        uint d4 = lane << 2u;
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 4u; ++r) {
            if (r < h_cnt) {
                const device bf16_t* q_row = QRot + (ulong(qi) * p.n_heads + (h_base + r)) * 128ul;
                q_r[r] = bf16x4_to_f32x4(q_row + d4);
            } else {
                q_r[r] = float4(0.0f);
            }
            o_r[r] = float4(0.0f);
            m_r[r] = -INFINITY;
            l_r[r] = 0.0f;
        }

        float scale_log2 = p.scale * 1.4426950408889634f;
        for (uint k0 = 0u; k0 < max_k; k0 += 16u) {
            uint k_cnt = min(16u, max_k - k0);
            #pragma clang loop unroll(full)
            for (uint step = 0u; step < 4u; ++step) {
                uint row = (step << 2u) + sgitg;
                if (row < k_cnt) {
                    ulong slot_h = ulong(k0 + row) * p.n_kv_heads + kvh;
                    K_s[(row << 5u) + lane] = rotq4_dequant_vec4(
                        KPacked + slot_h * 64ul, KMeta + slot_h * (num_groups * 2u), d4, gs);
                    V_s[(row << 5u) + lane] = rotq4_dequant_vec4(
                        VPacked + slot_h * 64ul, VMeta + slot_h * (num_groups * 2u), d4, gs);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (h_cnt > 0u) {
                float s[4][16];
                float m_blk[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
                for (uint k = 0u; k < k_cnt; ++k) {
                    float4 kv = K_s[(k << 5u) + lane];
                    #pragma clang loop unroll(full)
                    for (uint r = 0u; r < 4u; ++r) {
                        float sc = simd_sum(dot(q_r[r], kv)) * scale_log2;
                        s[r][k] = sc;
                        m_blk[r] = max(m_blk[r], sc);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    float m_new = max(m_r[r], m_blk[r]);
                    float alpha = (m_r[r] == -INFINITY) ? 0.0f : exp2(m_r[r] - m_new);
                    o_r[r] *= alpha;
                    l_r[r] *= alpha;
                    m_r[r] = m_new;
                }
                for (uint k = 0u; k < k_cnt; ++k) {
                    float4 vv = V_s[(k << 5u) + lane];
                    #pragma clang loop unroll(full)
                    for (uint r = 0u; r < 4u; ++r) {
                        float beta = exp2(s[r][k] - m_r[r]);
                        l_r[r] += beta;
                        o_r[r] = fma(float4(beta), vv, o_r[r]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint r = 0u; r < h_cnt; ++r) {
            float inv_l = (l_r[r] > 0.0f) ? (1.0f / l_r[r]) : 0.0f;
            float4 ov = o_r[r] * inv_l;
            device bf16_t* out_row = OutRot + (ulong(qi) * p.n_heads + (h_base + r)) * 128ul + d4;
            out_row[0] = f32_to_bf16(ov.x);
            out_row[1] = f32_to_bf16(ov.y);
            out_row[2] = f32_to_bf16(ov.z);
            out_row[3] = f32_to_bf16(ov.w);
        }
        return;
    }

    uint n_iters = (hd + 31u) >> 5;
    for (uint r = 0u; r < h_cnt; ++r) {
        uint h = h_base + r;
        const device bf16_t* q_row = QRot + (ulong(qi) * p.n_heads + h) * hd;
        float q_reg[8];
        float o_reg[8];
        for (uint it = 0u; it < 8u; ++it) {
            uint d = lane + (it << 5);
            q_reg[it] = (d < hd) ? bf16_to_f32(q_row[d]) : 0.0f;
            o_reg[it] = 0.0f;
        }
        float m_run = -INFINITY;
        float l_run = 0.0f;
        for (uint ki = 0u; ki < max_k; ++ki) {
            ulong slot_h = ulong(ki) * p.n_kv_heads + kvh;
            const device uchar* k_pk = KPacked + slot_h * (hd >> 1u);
            const device half* k_mt = KMeta + slot_h * (num_groups * 2u);
            const device uchar* v_pk = VPacked + slot_h * (hd >> 1u);
            const device half* v_mt = VMeta + slot_h * (num_groups * 2u);
            float dot_qk = 0.0f;
            for (uint it = 0u; it < n_iters; ++it) {
                uint d = lane + (it << 5);
                if (d < hd) dot_qk = fma(q_reg[it], rotq4_dequant_elem(k_pk, k_mt, d, gs), dot_qk);
            }
            float score = simd_sum(dot_qk) * p.scale;
            float m_new = max(m_run, score);
            float alpha = (m_run == -INFINITY) ? 0.0f : precise::exp(m_run - m_new);
            float beta = precise::exp(score - m_new);
            l_run = l_run * alpha + beta;
            m_run = m_new;
            for (uint it = 0u; it < n_iters; ++it) {
                uint d = lane + (it << 5);
                if (d < hd) o_reg[it] = fma(o_reg[it], alpha, beta * rotq4_dequant_elem(v_pk, v_mt, d, gs));
            }
        }
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        device bf16_t* out_row = OutRot + (ulong(qi) * p.n_heads + h) * hd;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) out_row[d] = f32_to_bf16(o_reg[it] * inv_l);
        }
    }
}

kernel void nope_gqa_decode_splitkv_rotq4_pass1_bf16(
    const device bf16_t* QRot [[buffer(0)]],
    const device uchar* KPacked [[buffer(1)]],
    const device half* KMeta [[buffer(2)]],
    const device uchar* VPacked [[buffer(3)]],
    const device half* VMeta [[buffer(4)]],
    device float* PartialO [[buffer(5)]],
    device float* PartialLse [[buffer(6)]],
    constant NopeAttnParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint sp = tgid.y;
    if (h >= p.n_heads || sp >= p.num_splits || p.head_dim > 256u) return;

    uint hd = p.head_dim;
    uint gs = p.group_size;
    uint num_groups = hd / gs;
    uint kvh = h / (p.n_heads / p.n_kv_heads);

    uint chunk = (p.kv_len + p.num_splits - 1u) / p.num_splits;
    uint k0 = sp * chunk;
    uint k1 = min(k0 + chunk, p.kv_len);
    ulong po_base = (ulong(h) * p.num_splits + sp) * hd;
    ulong lse_base = (ulong(h) * p.num_splits + sp) * 2ul;

    if (k0 >= k1) {
        if (lane == 0u) {
            PartialLse[lse_base] = -INFINITY;
            PartialLse[lse_base + 1ul] = 0.0f;
        }
        for (uint d = lane; d < hd; d += 32u) PartialO[po_base + d] = 0.0f;
        return;
    }

    if (hd == 128u) {
        uint d4 = lane << 2u;
        float4 qv = bf16x4_to_f32x4(QRot + ulong(h) * 128ul + d4);
        float4 ov = float4(0.0f);
        float m_run = -INFINITY;
        float l_run = 0.0f;
        float scale_log2 = p.scale * 1.4426950408889634f;
        for (uint ki = k0; ki < k1; ++ki) {
            ulong slot_h = ulong(ki) * p.n_kv_heads + kvh;
            float4 kv = rotq4_dequant_vec4(
                KPacked + slot_h * 64ul, KMeta + slot_h * (num_groups * 2u), d4, gs);
            float4 vv = rotq4_dequant_vec4(
                VPacked + slot_h * 64ul, VMeta + slot_h * (num_groups * 2u), d4, gs);
            float score = simd_sum(dot(qv, kv)) * scale_log2;
            float m_new = max(m_run, score);
            float alpha = (m_run == -INFINITY) ? 0.0f : exp2(m_run - m_new);
            float beta = exp2(score - m_new);
            l_run = l_run * alpha + beta;
            m_run = m_new;
            ov = fma(ov, float4(alpha), float4(beta) * vv);
        }
        if (lane == 0u) {
            PartialLse[lse_base] = m_run * 0.6931471805599453f;
            PartialLse[lse_base + 1ul] = l_run;
        }
        *reinterpret_cast<device float4*>(PartialO + po_base + d4) = ov;
        return;
    }

    const device bf16_t* q_row = QRot + ulong(h) * hd;
    float q_reg[8];
    float o_reg[8];
    uint n_iters = (hd + 31u) >> 5;
    for (uint it = 0u; it < 8u; ++it) {
        uint d = lane + (it << 5);
        q_reg[it] = (d < hd) ? bf16_to_f32(q_row[d]) : 0.0f;
        o_reg[it] = 0.0f;
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;
    for (uint ki = k0; ki < k1; ++ki) {
        ulong slot_h = ulong(ki) * p.n_kv_heads + kvh;
        const device uchar* k_pk = KPacked + slot_h * (hd >> 1u);
        const device half* k_mt = KMeta + slot_h * (num_groups * 2u);
        const device uchar* v_pk = VPacked + slot_h * (hd >> 1u);
        const device half* v_mt = VMeta + slot_h * (num_groups * 2u);

        float dot_qk = 0.0f;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) dot_qk = fma(q_reg[it], rotq4_dequant_elem(k_pk, k_mt, d, gs), dot_qk);
        }
        float score = simd_sum(dot_qk) * p.scale;
        float m_new = max(m_run, score);
        float alpha = (m_run == -INFINITY) ? 0.0f : precise::exp(m_run - m_new);
        float beta = precise::exp(score - m_new);
        l_run = l_run * alpha + beta;
        m_run = m_new;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) o_reg[it] = fma(o_reg[it], alpha, beta * rotq4_dequant_elem(v_pk, v_mt, d, gs));
        }
    }

    if (lane == 0u) {
        PartialLse[lse_base] = m_run;
        PartialLse[lse_base + 1ul] = l_run;
    }
    for (uint it = 0u; it < n_iters; ++it) {
        uint d = lane + (it << 5);
        if (d < hd) PartialO[po_base + d] = o_reg[it];
    }
}

// ============================================================================
// 6. Single-Sequence Device-Position KV Append (`T == 1`, zero-graph-update B=1)
//    Reads `start_pos = StartPosDev[0]` from device memory so scalar params stay
//    100% invariant across decode steps.
//    Grid: (ceil(n_kv_heads * head_dim / 64), 1, 1), TG: (64, 1, 1)
// ============================================================================
kernel void nope_kv_append_devpos_bf16(
    const device bf16_t* KIn [[buffer(0)]],
    const device bf16_t* VIn [[buffer(1)]],
    device bf16_t* KCache [[buffer(2)]],
    device bf16_t* VCache [[buffer(3)]],
    const device uint* StartPosDev [[buffer(4)]],
    constant NopeKvAppendParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint row_elems = p.n_kv_heads * p.head_dim;
    if (gid >= row_elems) return;
    uint dst_pos = StartPosDev[0];
    if (dst_pos >= p.capacity) return;

    ulong dst_off = ulong(dst_pos) * row_elems + gid;
    KCache[dst_off] = KIn[gid];
    VCache[dst_off] = VIn[gid];
}

// ============================================================================
// 7. Single-Sequence Device-Length Split-KV FlashDecoding Pass 1 (`q_len == 1`)
//    Reads `kv_len = KvLenDev[0]` from device memory so grid & scalar params stay
//    100% invariant across all decode steps (0 graph node param updates!).
//    Grid: (n_heads, num_splits, 1), TG: (32, 1, 1)
// ============================================================================
kernel void nope_gqa_decode_splitkv_devlen_pass1_bf16(
    const device bf16_t* Q [[buffer(0)]],
    const device bf16_t* KCache [[buffer(1)]],
    const device bf16_t* VCache [[buffer(2)]],
    device float* PartialO [[buffer(3)]],
    device float* PartialLse [[buffer(4)]],
    const device uint* KvLenDev [[buffer(5)]],
    constant NopeAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint sp = tgid.y;
    if (h >= p.n_heads || sp >= p.num_splits || p.head_dim > 256u) return;

    uint hd = p.head_dim;
    uint kvh = h / (p.n_heads / p.n_kv_heads);
    uint kv_stride = p.n_kv_heads * hd;
    uint kv_len = KvLenDev[0];

    uint chunk = (kv_len + p.num_splits - 1u) / p.num_splits;
    uint k0 = sp * chunk;
    uint k1 = min(k0 + chunk, kv_len);

    ulong po_base = (ulong(h) * p.num_splits + sp) * hd;
    ulong lse_base = (ulong(h) * p.num_splits + sp) * 2ul;

    if (k0 >= k1) {
        if (lane == 0u) {
            PartialLse[lse_base] = -INFINITY;
            PartialLse[lse_base + 1ul] = 0.0f;
        }
        for (uint d = lane; d < hd; d += 32u) {
            PartialO[po_base + d] = 0.0f;
        }
        return;
    }

    if (hd == 128u) {
        uint d4 = lane << 2u;
        float4 qv = bf16x4_to_f32x4(Q + ulong(h) * 128ul + d4);
        float4 ov = float4(0.0f);
        float m_run = -INFINITY;
        float l_run = 0.0f;
        float scale_log2 = p.scale * 1.4426950408889634f;
        for (uint ki = k0; ki < k1; ++ki) {
            ulong kv_base = ulong(ki) * kv_stride + ulong(kvh) * 128ul + d4;
            float4 kv = bf16x4_to_f32x4(KCache + kv_base);
            float4 vv = bf16x4_to_f32x4(VCache + kv_base);
            float score = simd_sum(dot(qv, kv)) * scale_log2;
            float m_new = max(m_run, score);
            float alpha = (m_run == -INFINITY) ? 0.0f : exp2(m_run - m_new);
            float beta = exp2(score - m_new);
            l_run = l_run * alpha + beta;
            m_run = m_new;
            ov = fma(ov, float4(alpha), float4(beta) * vv);
        }
        if (lane == 0u) {
            PartialLse[lse_base] = m_run * 0.6931471805599453f;
            PartialLse[lse_base + 1ul] = l_run;
        }
        *reinterpret_cast<device float4*>(PartialO + po_base + d4) = ov;
        return;
    }

    const device bf16_t* q_row = Q + ulong(h) * hd;
    float q_reg[8];
    float o_reg[8];
    uint n_iters = (hd + 31u) >> 5;
    for (uint it = 0u; it < 8u; ++it) {
        uint d = lane + (it << 5);
        q_reg[it] = (d < hd) ? bf16_to_f32(q_row[d]) : 0.0f;
        o_reg[it] = 0.0f;
    }
    float m_run = -INFINITY;
    float l_run = 0.0f;
    for (uint ki = k0; ki < k1; ++ki) {
        ulong kv_base = ulong(ki) * kv_stride + ulong(kvh) * hd;
        const device bf16_t* k_row = KCache + kv_base;
        const device bf16_t* v_row = VCache + kv_base;
        float dot_qk = 0.0f;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) dot_qk = fma(q_reg[it], bf16_to_f32(k_row[d]), dot_qk);
        }
        float score = simd_sum(dot_qk) * p.scale;
        float m_new = max(m_run, score);
        float alpha = (m_run == -INFINITY) ? 0.0f : precise::exp(m_run - m_new);
        float beta = precise::exp(score - m_new);
        l_run = l_run * alpha + beta;
        m_run = m_new;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) o_reg[it] = fma(o_reg[it], alpha, beta * bf16_to_f32(v_row[d]));
        }
    }
    if (lane == 0u) {
        PartialLse[lse_base] = m_run;
        PartialLse[lse_base + 1ul] = l_run;
    }
    for (uint it = 0u; it < n_iters; ++it) {
        uint d = lane + (it << 5);
        if (d < hd) PartialO[po_base + d] = o_reg[it];
    }
}
