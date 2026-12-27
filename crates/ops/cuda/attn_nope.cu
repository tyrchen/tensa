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
