// Shared backend-generic NoPE Causal GQA FlashAttention & Split-KV FlashDecoding CUDA kernels
// (BF16 KV and 4-bit Hadamard Rotated KV `SharedKvRotOps`) for `tensa-ops`
// (`clade:RFC-160`, `clade:PLAN-122`).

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
    uint kv_len;
    uint start_pos;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint num_splits;
    uint group_size;
    float scale;
    uint pad0;
    uint pad1;
    uint pad2;
};

TENSA_KERNEL nope_kv_append_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* KIn,
    const bf16_t* VIn,
    bf16_t* KCache,
    bf16_t* VCache,
    NopeKvAppendParams p
) {
    uint3 gid = thread_position_in_grid();
    uint row_elems = p.n_kv_heads * p.head_dim;
    uint idx = gid.x;
    uint t = gid.y;
    if (idx >= row_elems || t >= p.num_tokens) return;
    uint dst_pos = p.start_pos + t;
    if (dst_pos >= p.capacity) return;

    ulong src_off = static_cast<ulong>(t) * row_elems + idx;
    ulong dst_off = static_cast<ulong>(dst_pos) * row_elems + idx;
    KCache[dst_off] = KIn[src_off];
    VCache[dst_off] = VIn[src_off];
}

TENSA_KERNEL nope_gqa_attn_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Q,
    const bf16_t* KCache,
    const bf16_t* VCache,
    bf16_t* Out,
    NopeAttnParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint gqa = p.n_heads / p.n_kv_heads;
    uint g_blocks = (gqa + 15u) >> 4u;
    uint kvh = tgid.x / g_blocks;
    uint g_blk = tgid.x - kvh * g_blocks;
    uint qi = tgid.y;
    if (kvh >= p.n_kv_heads || qi >= p.q_len || p.head_dim > 256u) return;

    uint lim = p.start_pos + qi + 1u;
    uint max_k = (lim < p.kv_len) ? lim : p.kv_len;
    uint hd = p.head_dim;
    uint kv_stride = p.n_kv_heads * hd;

    uint h_group_start = kvh * gqa + g_blk * 16u;
    uint h_group_end = (kvh * gqa + gqa < h_group_start + 16u)
        ? (kvh * gqa + gqa) : (h_group_start + 16u);
    uint h_base = h_group_start + sgitg * 4u;
    uint h_cnt = (h_base < h_group_end)
        ? ((h_group_end - h_base < 4u) ? (h_group_end - h_base) : 4u) : 0u;

    // Fast path for head_dim == 128 (Nemotron Cascade 3 / standard GQA):
    // load all up to 4 query heads per warp into registers once, stream each K/V row once
    // with 64-bit `uint2` (`bf16x4`) loads, and share every K/V fetch across all `h_cnt` heads.
    if (hd == 128u && h_cnt > 0u) {
        float q_reg[4][4];
        float o_reg[4][4];
        float m_run[4];
        float l_run[4];
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            m_run[r] = -INFINITY;
            l_run[r] = 0.0f;
            if (r < h_cnt) {
                const uint2 qv = __ldg(
                    reinterpret_cast<const uint2*>(Q + (static_cast<ulong>(qi) * p.n_heads + (h_base + r)) * 128ull)
                    + lane
                );
                q_reg[r][0] = bf16_to_f32(qv.x & 0xffffu);
                q_reg[r][1] = bf16_to_f32(qv.x >> 16);
                q_reg[r][2] = bf16_to_f32(qv.y & 0xffffu);
                q_reg[r][3] = bf16_to_f32(qv.y >> 16);
            } else {
                q_reg[r][0] = q_reg[r][1] = q_reg[r][2] = q_reg[r][3] = 0.0f;
            }
            o_reg[r][0] = o_reg[r][1] = o_reg[r][2] = o_reg[r][3] = 0.0f;
        }

        for (uint ki = 0u; ki < max_k; ++ki) {
            const ulong kv_base = static_cast<ulong>(ki) * kv_stride + static_cast<ulong>(kvh) * 128ull;
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(KCache + kv_base) + lane);
            const uint2 vv = __ldg(reinterpret_cast<const uint2*>(VCache + kv_base) + lane);
            const float k0 = bf16_to_f32(kv.x & 0xffffu);
            const float k1 = bf16_to_f32(kv.x >> 16);
            const float k2 = bf16_to_f32(kv.y & 0xffffu);
            const float k3 = bf16_to_f32(kv.y >> 16);
            const float v0 = bf16_to_f32(vv.x & 0xffffu);
            const float v1 = bf16_to_f32(vv.x >> 16);
            const float v2 = bf16_to_f32(vv.y & 0xffffu);
            const float v3 = bf16_to_f32(vv.y >> 16);

#pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (r >= h_cnt) break;
                const float dot_qk = fmaf(q_reg[r][0], k0,
                                     fmaf(q_reg[r][1], k1,
                                     fmaf(q_reg[r][2], k2, q_reg[r][3] * k3)));
                const float score = simd_sum(dot_qk) * p.scale;
                const float m_new = fmaxf(m_run[r], score);
                const float alpha = (m_run[r] == -INFINITY) ? 0.0f : expf(m_run[r] - m_new);
                const float beta = expf(score - m_new);
                l_run[r] = l_run[r] * alpha + beta;
                m_run[r] = m_new;
                o_reg[r][0] = fmaf(o_reg[r][0], alpha, beta * v0);
                o_reg[r][1] = fmaf(o_reg[r][1], alpha, beta * v1);
                o_reg[r][2] = fmaf(o_reg[r][2], alpha, beta * v2);
                o_reg[r][3] = fmaf(o_reg[r][3], alpha, beta * v3);
            }
        }

#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r >= h_cnt) break;
            const float inv_l = (l_run[r] > 0.0f) ? (1.0f / l_run[r]) : 0.0f;
            const uint lo = static_cast<uint>(f32_to_bf16(o_reg[r][0] * inv_l))
                          | (static_cast<uint>(f32_to_bf16(o_reg[r][1] * inv_l)) << 16);
            const uint hi = static_cast<uint>(f32_to_bf16(o_reg[r][2] * inv_l))
                          | (static_cast<uint>(f32_to_bf16(o_reg[r][3] * inv_l)) << 16);
            uint2* out_row = reinterpret_cast<uint2*>(
                Out + (static_cast<ulong>(qi) * p.n_heads + (h_base + r)) * 128ull
            );
            out_row[lane] = make_uint2(lo, hi);
        }
        return;
    }

    uint n_iters = (hd + 31u) >> 5;
    for (uint r = 0u; r < h_cnt; ++r) {
        uint h = h_base + r;
        const bf16_t* q_row = Q + (static_cast<ulong>(qi) * p.n_heads + h) * hd;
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
            ulong kv_base = static_cast<ulong>(ki) * kv_stride + static_cast<ulong>(kvh) * hd;
            const bf16_t* k_row = KCache + kv_base;
            const bf16_t* v_row = VCache + kv_base;

            float dot_qk = 0.0f;
            for (uint it = 0u; it < n_iters; ++it) {
                uint d = lane + (it << 5);
                if (d < hd) dot_qk = fmaf(q_reg[it], bf16_to_f32(k_row[d]), dot_qk);
            }
            float score = simd_sum(dot_qk) * p.scale;
            float m_new = fmaxf(m_run, score);
            float alpha = (m_run == -INFINITY) ? 0.0f : expf(m_run - m_new);
            float beta = expf(score - m_new);
            l_run = l_run * alpha + beta;
            m_run = m_new;
            for (uint it = 0u; it < n_iters; ++it) {
                uint d = lane + (it << 5);
                if (d < hd) o_reg[it] = fmaf(o_reg[it], alpha, beta * bf16_to_f32(v_row[d]));
            }
        }

        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        bf16_t* out_row = Out + (static_cast<ulong>(qi) * p.n_heads + h) * hd;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) out_row[d] = f32_to_bf16(o_reg[it] * inv_l);
        }
    }
}

TENSA_KERNEL nope_gqa_decode_splitkv_pass1_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Q,
    const bf16_t* KCache,
    const bf16_t* VCache,
    float* PartialO,
    float* PartialLse,
    NopeAttnParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint sp = tgid.y;
    if (h >= p.n_heads || sp >= p.num_splits || p.head_dim > 256u) return;

    uint hd = p.head_dim;
    uint kvh = h / (p.n_heads / p.n_kv_heads);
    uint kv_stride = p.n_kv_heads * hd;

    uint chunk = (p.kv_len + p.num_splits - 1u) / p.num_splits;
    uint k0 = sp * chunk;
    uint k1 = (k0 + chunk < p.kv_len) ? (k0 + chunk) : p.kv_len;
    ulong po_base = (static_cast<ulong>(h) * p.num_splits + sp) * hd;
    ulong lse_base = (static_cast<ulong>(h) * p.num_splits + sp) * 2ull;

    if (k0 >= k1) {
        if (lane == 0u) {
            PartialLse[lse_base] = -INFINITY;
            PartialLse[lse_base + 1ull] = 0.0f;
        }
        for (uint d = lane; d < hd; d += 32u) PartialO[po_base + d] = 0.0f;
        return;
    }

    const bf16_t* q_row = Q + static_cast<ulong>(h) * hd;
    if (hd == 128u) {
        const uint2 qv = __ldg(reinterpret_cast<const uint2*>(q_row) + lane);
        const float q0 = bf16_to_f32(qv.x & 0xffffu);
        const float q1 = bf16_to_f32(qv.x >> 16);
        const float q2 = bf16_to_f32(qv.y & 0xffffu);
        const float q3 = bf16_to_f32(qv.y >> 16);
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float m_run = -INFINITY;
        float l_run = 0.0f;
        for (uint ki = k0; ki < k1; ++ki) {
            const ulong kv_base = static_cast<ulong>(ki) * kv_stride + static_cast<ulong>(kvh) * 128ull;
            const uint2 kv = __ldg(reinterpret_cast<const uint2*>(KCache + kv_base) + lane);
            const uint2 vv = __ldg(reinterpret_cast<const uint2*>(VCache + kv_base) + lane);
            const float dot_qk = fmaf(q0, bf16_to_f32(kv.x & 0xffffu),
                                 fmaf(q1, bf16_to_f32(kv.x >> 16),
                                 fmaf(q2, bf16_to_f32(kv.y & 0xffffu),
                                      q3 * bf16_to_f32(kv.y >> 16))));
            const float score = simd_sum(dot_qk) * p.scale;
            const float m_new = fmaxf(m_run, score);
            const float alpha = (m_run == -INFINITY) ? 0.0f : expf(m_run - m_new);
            const float beta = expf(score - m_new);
            l_run = l_run * alpha + beta;
            m_run = m_new;
            o0 = fmaf(o0, alpha, beta * bf16_to_f32(vv.x & 0xffffu));
            o1 = fmaf(o1, alpha, beta * bf16_to_f32(vv.x >> 16));
            o2 = fmaf(o2, alpha, beta * bf16_to_f32(vv.y & 0xffffu));
            o3 = fmaf(o3, alpha, beta * bf16_to_f32(vv.y >> 16));
        }
        if (lane == 0u) {
            PartialLse[lse_base] = m_run;
            PartialLse[lse_base + 1ull] = l_run;
        }
        *reinterpret_cast<float4*>(PartialO + po_base + lane * 4u) = make_float4(o0, o1, o2, o3);
        return;
    }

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
        ulong kv_base = static_cast<ulong>(ki) * kv_stride + static_cast<ulong>(kvh) * hd;
        const bf16_t* k_row = KCache + kv_base;
        const bf16_t* v_row = VCache + kv_base;
        float dot_qk = 0.0f;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) dot_qk = fmaf(q_reg[it], bf16_to_f32(k_row[d]), dot_qk);
        }
        float score = simd_sum(dot_qk) * p.scale;
        float m_new = fmaxf(m_run, score);
        float alpha = (m_run == -INFINITY) ? 0.0f : expf(m_run - m_new);
        float beta = expf(score - m_new);
        l_run = l_run * alpha + beta;
        m_run = m_new;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) o_reg[it] = fmaf(o_reg[it], alpha, beta * bf16_to_f32(v_row[d]));
        }
    }

    if (lane == 0u) {
        PartialLse[lse_base] = m_run;
        PartialLse[lse_base + 1ull] = l_run;
    }
    for (uint it = 0u; it < n_iters; ++it) {
        uint d = lane + (it << 5);
        if (d < hd) PartialO[po_base + d] = o_reg[it];
    }
}

TENSA_KERNEL nope_gqa_decode_splitkv_pass2_bf16(
    TENSA_GRID_PARAM,
    const float* PartialO,
    const float* PartialLse,
    bf16_t* Out,
    NopeAttnParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    if (h >= p.n_heads || p.head_dim > 256u) return;

    uint hd = p.head_dim;
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float m_s = PartialLse[(static_cast<ulong>(h) * p.num_splits + sp) * 2ull];
        m_max = fmaxf(m_max, m_s);
    }

    float l_tot = 0.0f;
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint n_iters = (hd + 31u) >> 5;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        ulong lse_base = (static_cast<ulong>(h) * p.num_splits + sp) * 2ull;
        float m_s = PartialLse[lse_base];
        float l_s = PartialLse[lse_base + 1ull];
        if (l_s <= 0.0f || m_s == -INFINITY) continue;
        float w = expf(m_s - m_max);
        l_tot = fmaf(l_s, w, l_tot);
        ulong po_base = (static_cast<ulong>(h) * p.num_splits + sp) * hd;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) o_reg[it] = fmaf(PartialO[po_base + d], w, o_reg[it]);
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    bf16_t* out_row = Out + static_cast<ulong>(h) * hd;
    for (uint it = 0u; it < n_iters; ++it) {
        uint d = lane + (it << 5);
        if (d < hd) out_row[d] = f32_to_bf16(o_reg[it] * inv_l);
    }
}

__device__ __forceinline__ float rotq4_dequant_elem(
    const uchar* packed_row,
    const ushort* meta_row,
    uint d,
    uint group_size
) {
    uint g = d / group_size;
    float sc = f16_to_f32(meta_row[g * 2u]);
    float mn = f16_to_f32(meta_row[g * 2u + 1u]);
    uchar byte = packed_row[d >> 1u];
    uint q = ((d & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
    return fmaf(static_cast<float>(q), sc, mn);
}

TENSA_KERNEL nope_gqa_attn_rotq4_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* QRot,
    const uchar* KPacked,
    const ushort* KMeta,
    const uchar* VPacked,
    const ushort* VMeta,
    bf16_t* OutRot,
    NopeAttnParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint gqa = p.n_heads / p.n_kv_heads;
    uint g_blocks = (gqa + 15u) >> 4u;
    uint kvh = tgid.x / g_blocks;
    uint g_blk = tgid.x - kvh * g_blocks;
    uint qi = tgid.y;
    if (kvh >= p.n_kv_heads || qi >= p.q_len || p.head_dim > 256u) return;

    uint hd = p.head_dim;
    uint gs = p.group_size;
    uint num_groups = hd / gs;
    uint lim = p.start_pos + qi + 1u;
    uint max_k = (lim < p.kv_len) ? lim : p.kv_len;

    uint h_group_start = kvh * gqa + g_blk * 16u;
    uint h_group_end = (kvh * gqa + gqa < h_group_start + 16u)
        ? (kvh * gqa + gqa) : (h_group_start + 16u);
    uint h_base = h_group_start + sgitg * 4u;
    uint h_cnt = (h_base < h_group_end)
        ? ((h_group_end - h_base < 4u) ? (h_group_end - h_base) : 4u) : 0u;

    uint n_iters = (hd + 31u) >> 5;
    for (uint r = 0u; r < h_cnt; ++r) {
        uint h = h_base + r;
        const bf16_t* q_row = QRot + (static_cast<ulong>(qi) * p.n_heads + h) * hd;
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
            ulong slot_h = static_cast<ulong>(ki) * p.n_kv_heads + kvh;
            const uchar* k_pk = KPacked + slot_h * (hd >> 1u);
            const ushort* k_mt = KMeta + slot_h * (num_groups * 2u);
            const uchar* v_pk = VPacked + slot_h * (hd >> 1u);
            const ushort* v_mt = VMeta + slot_h * (num_groups * 2u);

            float dot_qk = 0.0f;
            for (uint it = 0u; it < n_iters; ++it) {
                uint d = lane + (it << 5);
                if (d < hd) dot_qk = fmaf(q_reg[it], rotq4_dequant_elem(k_pk, k_mt, d, gs), dot_qk);
            }
            float score = simd_sum(dot_qk) * p.scale;
            float m_new = fmaxf(m_run, score);
            float alpha = (m_run == -INFINITY) ? 0.0f : expf(m_run - m_new);
            float beta = expf(score - m_new);
            l_run = l_run * alpha + beta;
            m_run = m_new;
            for (uint it = 0u; it < n_iters; ++it) {
                uint d = lane + (it << 5);
                if (d < hd) o_reg[it] = fmaf(o_reg[it], alpha, beta * rotq4_dequant_elem(v_pk, v_mt, d, gs));
            }
        }

        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        bf16_t* out_row = OutRot + (static_cast<ulong>(qi) * p.n_heads + h) * hd;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) out_row[d] = f32_to_bf16(o_reg[it] * inv_l);
        }
    }
}

TENSA_KERNEL nope_gqa_decode_splitkv_rotq4_pass1_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* QRot,
    const uchar* KPacked,
    const ushort* KMeta,
    const uchar* VPacked,
    const ushort* VMeta,
    float* PartialO,
    float* PartialLse,
    NopeAttnParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint sp = tgid.y;
    if (h >= p.n_heads || sp >= p.num_splits || p.head_dim > 256u) return;

    uint hd = p.head_dim;
    uint gs = p.group_size;
    uint num_groups = hd / gs;
    uint kvh = h / (p.n_heads / p.n_kv_heads);

    uint chunk = (p.kv_len + p.num_splits - 1u) / p.num_splits;
    uint k0 = sp * chunk;
    uint k1 = (k0 + chunk < p.kv_len) ? (k0 + chunk) : p.kv_len;
    ulong po_base = (static_cast<ulong>(h) * p.num_splits + sp) * hd;
    ulong lse_base = (static_cast<ulong>(h) * p.num_splits + sp) * 2ull;

    if (k0 >= k1) {
        if (lane == 0u) {
            PartialLse[lse_base] = -INFINITY;
            PartialLse[lse_base + 1ull] = 0.0f;
        }
        for (uint d = lane; d < hd; d += 32u) PartialO[po_base + d] = 0.0f;
        return;
    }

    const bf16_t* q_row = QRot + static_cast<ulong>(h) * hd;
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
        ulong slot_h = static_cast<ulong>(ki) * p.n_kv_heads + kvh;
        const uchar* k_pk = KPacked + slot_h * (hd >> 1u);
        const ushort* k_mt = KMeta + slot_h * (num_groups * 2u);
        const uchar* v_pk = VPacked + slot_h * (hd >> 1u);
        const ushort* v_mt = VMeta + slot_h * (num_groups * 2u);

        float dot_qk = 0.0f;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) dot_qk = fmaf(q_reg[it], rotq4_dequant_elem(k_pk, k_mt, d, gs), dot_qk);
        }
        float score = simd_sum(dot_qk) * p.scale;
        float m_new = fmaxf(m_run, score);
        float alpha = (m_run == -INFINITY) ? 0.0f : expf(m_run - m_new);
        float beta = expf(score - m_new);
        l_run = l_run * alpha + beta;
        m_run = m_new;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) o_reg[it] = fmaf(o_reg[it], alpha, beta * rotq4_dequant_elem(v_pk, v_mt, d, gs));
        }
    }

    if (lane == 0u) {
        PartialLse[lse_base] = m_run;
        PartialLse[lse_base + 1ull] = l_run;
    }
    for (uint it = 0u; it < n_iters; ++it) {
        uint d = lane + (it << 5);
        if (d < hd) PartialO[po_base + d] = o_reg[it];
    }
}

// SM80+ (Ampere/Ada/Hopper/Blackwell) register-resident 64x64 Causal GQA NoPE FlashAttention-2
// forward (head_dim <= 128, BF16 I/O and KV cache, zero sS/sP SMEM roundtrips, causal tile skip).
// Adapted from `vision_f32.cu::mha_sdpa_fa2_reg_impl` (`PR #225`).
// Grid: `(1, ceil(q_len / 64), n_heads)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 2) nope_gqa_attn_fa2_tc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Q,
    const bf16_t* KCache,
    const bf16_t* VCache,
    bf16_t* Out,
    NopeAttnParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    const uint q_start = tgid.y * 64u;
    const uint h = tgid.z;
    if (q_start >= p.q_len || h >= p.n_heads || p.head_dim > 128u) return;

    const uint gqa = p.n_heads / p.n_kv_heads;
    const uint kvh = h / gqa;
    const uint hd = p.head_dim;
    const ulong q_stride = static_cast<ulong>(p.n_heads) * hd;
    const ulong kv_stride = static_cast<ulong>(p.n_kv_heads) * hd;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint BQ = 64u;
    constexpr uint BK = 64u;
    constexpr uint MAX_D = 128u;
    constexpr uint D_PAD = MAX_D + 4u;
    constexpr uint K_PAD = BK + 4u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    const uint wq_base = q_start + warp_id * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;

    uint q_frag[K_D_STEPS][4];
    auto load_q2 = [&](uint gr, uint d) -> uint {
        if (gr >= p.q_len) return 0u;
        const bf16_t* row = Q + static_cast<ulong>(gr) * q_stride + static_cast<ulong>(h) * hd;
        const ushort lo = (d < hd) ? __ldg(row + d) : 0u;
        const ushort hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0u;
        return tensa_pack_bf16x2(lo, hi);
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        q_frag[dk][0] = load_q2(gr0, d0);
        q_frag[dk][1] = load_q2(gr1, d0);
        q_frag[dk][2] = load_q2(gr0, d1);
        q_frag[dk][3] = load_q2(gr1, d1);
    }

    __shared__ ushort sK[BK * D_PAD];
    __shared__ ushort sV_T[MAX_D * K_PAD];

    float o_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    // Causal early-stop: no query in `[q_start, q_start + BQ)` can attend past `max_k_blk`.
    const uint q_end_blk = (q_start + BQ < p.q_len) ? (q_start + BQ) : p.q_len;
    const uint causal_blk = p.start_pos + q_end_blk;
    const uint max_k_blk = (causal_blk < p.kv_len) ? causal_blk : p.kv_len;
    const uint lim0 = (gr0 < p.q_len)
        ? ((p.start_pos + gr0 + 1u < p.kv_len) ? (p.start_pos + gr0 + 1u) : p.kv_len)
        : 0u;
    const uint lim1 = (gr1 < p.q_len)
        ? ((p.start_pos + gr1 + 1u < p.kv_len) ? (p.start_pos + gr1 + 1u) : p.kv_len)
        : 0u;

    for (uint k0 = 0u; k0 < max_k_blk; k0 += BK) {
        for (uint idx = tid; idx < BK * MAX_D; idx += 128u) {
            const uint lk = idx / MAX_D;
            const uint ld = idx - lk * MAX_D;
            const uint gk = k0 + lk;
            const bool valid = (gk < max_k_blk && ld < hd);
            const ulong off = static_cast<ulong>(gk) * kv_stride + static_cast<ulong>(kvh) * hd + ld;
            sK[lk * D_PAD + ld] = valid ? __ldg(KCache + off) : 0u;
            sV_T[ld * K_PAD + lk] = valid ? __ldg(VCache + off) : 0u;
        }
        __syncthreads();

        float s_acc[8][4];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            s_acc[ni][0] = 0.0f;
            s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f;
            s_acc[ni][3] = 0.0f;
        }

#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint d0 = dk * 16u + tid4 * 2u;
            const uint d1 = d0 + 8u;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const ushort* bp = sK + (static_cast<uint>(ni) * 8u + gid) * D_PAD;
                const uint bf[2] = {
                    tensa_pack_bf16x2(bp[d0], bp[d0 + 1u]),
                    tensa_pack_bf16x2(bp[d1], bp[d1 + 1u]),
                };
                tensa_mma_m16n8k16_tc(s_acc[ni], q_frag[dk], bf, s_acc[ni]);
            }
        }

        float m0_blk = -INFINITY;
        float m1_blk = -INFINITY;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const uint c0 = static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint c1 = c0 + 1u;
            const uint gk0 = k0 + c0;
            const uint gk1 = k0 + c1;
            s_acc[ni][0] = (gk0 < lim0) ? (s_acc[ni][0] * p.scale) : -INFINITY;
            s_acc[ni][1] = (gk1 < lim0) ? (s_acc[ni][1] * p.scale) : -INFINITY;
            s_acc[ni][2] = (gk0 < lim1) ? (s_acc[ni][2] * p.scale) : -INFINITY;
            s_acc[ni][3] = (gk1 < lim1) ? (s_acc[ni][3] * p.scale) : -INFINITY;
            m0_blk = fmaxf(m0_blk, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            m1_blk = fmaxf(m1_blk, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 1));
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 2));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 1));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 2));

        const float m0_new = fmaxf(m0, m0_blk);
        const float m1_new = fmaxf(m1, m1_blk);
        const float alpha0 = (m0 > -INFINITY && m0_new > -INFINITY) ? expf(m0 - m0_new) : 0.0f;
        const float alpha1 = (m1 > -INFINITY && m1_new > -INFINITY) ? expf(m1 - m1_new) : 0.0f;
        if (k0 > 0u && (alpha0 < 1.0f || alpha1 < 1.0f)) {
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1;
                o_acc[nt][3] *= alpha1;
            }
        }
        l0 *= alpha0;
        l1 *= alpha1;

        uint p_frag[4][4];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int n0 = kt * 2;
            const int n1 = kt * 2 + 1;
            const float p00 = (m0_new > -INFINITY && s_acc[n0][0] > -INFINITY) ? expf(s_acc[n0][0] - m0_new) : 0.0f;
            const float p01 = (m0_new > -INFINITY && s_acc[n0][1] > -INFINITY) ? expf(s_acc[n0][1] - m0_new) : 0.0f;
            const float p10 = (m1_new > -INFINITY && s_acc[n0][2] > -INFINITY) ? expf(s_acc[n0][2] - m1_new) : 0.0f;
            const float p11 = (m1_new > -INFINITY && s_acc[n0][3] > -INFINITY) ? expf(s_acc[n0][3] - m1_new) : 0.0f;
            const float q00 = (m0_new > -INFINITY && s_acc[n1][0] > -INFINITY) ? expf(s_acc[n1][0] - m0_new) : 0.0f;
            const float q01 = (m0_new > -INFINITY && s_acc[n1][1] > -INFINITY) ? expf(s_acc[n1][1] - m0_new) : 0.0f;
            const float q10 = (m1_new > -INFINITY && s_acc[n1][2] > -INFINITY) ? expf(s_acc[n1][2] - m1_new) : 0.0f;
            const float q11 = (m1_new > -INFINITY && s_acc[n1][3] > -INFINITY) ? expf(s_acc[n1][3] - m1_new) : 0.0f;
            sum0 += (p00 + p01) + (q00 + q01);
            sum1 += (p10 + p11) + (q10 + q11);
            p_frag[kt][0] = tensa_f32x2_to_bf16x2(p00, p01);
            p_frag[kt][1] = tensa_f32x2_to_bf16x2(p10, p11);
            p_frag[kt][2] = tensa_f32x2_to_bf16x2(q00, q01);
            p_frag[kt][3] = tensa_f32x2_to_bf16x2(q10, q11);
        }
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 1);
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 2);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 1);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 2);
        m0 = m0_new;
        m1 = m1_new;
        l0 += sum0;
        l1 += sum1;

#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const uint k_c0 = static_cast<uint>(kt) * 16u + tid4 * 2u;
            const uint k_c1 = k_c0 + 8u;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                const ushort* bp = sV_T + (nt * 8u + gid) * K_PAD;
                const uint bf[2] = {
                    tensa_pack_bf16x2(bp[k_c0], bp[k_c0 + 1u]),
                    tensa_pack_bf16x2(bp[k_c1], bp[k_c1 + 1u]),
                };
                tensa_mma_m16n8k16_tc(o_acc[nt], p_frag[kt], bf, o_acc[nt]);
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < p.q_len) {
            bf16_t* dst = Out + static_cast<ulong>(gr0) * q_stride + static_cast<ulong>(h) * hd;
            if (gd0 < hd) dst[gd0] = f32_to_bf16(o_acc[nt][0] * inv0);
            if (gd1 < hd) dst[gd1] = f32_to_bf16(o_acc[nt][1] * inv0);
        }
        if (gr1 < p.q_len) {
            bf16_t* dst = Out + static_cast<ulong>(gr1) * q_stride + static_cast<ulong>(h) * hd;
            if (gd0 < hd) dst[gd0] = f32_to_bf16(o_acc[nt][2] * inv1);
            if (gd1 < hd) dst[gd1] = f32_to_bf16(o_acc[nt][3] * inv1);
        }
    }
#else
    // Portable fallback for SM < 80 (e.g. Turing T4)
    const uint sgitg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint n_iters = (hd + 31u) >> 5;
    for (uint qi = q_start + sgitg; qi < p.q_len && qi < q_start + 64u; qi += 4u) {
        const uint lim = p.start_pos + qi + 1u;
        const uint max_k = (lim < p.kv_len) ? lim : p.kv_len;
        const bf16_t* q_row = Q + static_cast<ulong>(qi) * q_stride + static_cast<ulong>(h) * hd;
        float q_reg[4];
        float o_reg[4];
        for (uint it = 0u; it < 4u; ++it) {
            uint d = lane + (it << 5);
            q_reg[it] = (d < hd) ? bf16_to_f32(q_row[d]) : 0.0f;
            o_reg[it] = 0.0f;
        }
        float m_run = -INFINITY;
        float l_run = 0.0f;
        for (uint ki = 0u; ki < max_k; ++ki) {
            const ulong kv_base = static_cast<ulong>(ki) * kv_stride + static_cast<ulong>(kvh) * hd;
            float dot_qk = 0.0f;
            for (uint it = 0u; it < n_iters; ++it) {
                uint d = lane + (it << 5);
                if (d < hd) dot_qk = fmaf(q_reg[it], bf16_to_f32(KCache[kv_base + d]), dot_qk);
            }
            float score = simd_sum(dot_qk) * p.scale;
            float m_new = fmaxf(m_run, score);
            float alpha = (m_run == -INFINITY) ? 0.0f : expf(m_run - m_new);
            float beta = expf(score - m_new);
            l_run = l_run * alpha + beta;
            m_run = m_new;
            for (uint it = 0u; it < n_iters; ++it) {
                uint d = lane + (it << 5);
                if (d < hd) o_reg[it] = fmaf(o_reg[it], alpha, beta * bf16_to_f32(VCache[kv_base + d]));
            }
        }
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        bf16_t* out_row = Out + static_cast<ulong>(qi) * q_stride + static_cast<ulong>(h) * hd;
        for (uint it = 0u; it < n_iters; ++it) {
            uint d = lane + (it << 5);
            if (d < hd) out_row[d] = f32_to_bf16(o_reg[it] * inv_l);
        }
    }
#endif
}
