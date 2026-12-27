// High-performance fused RelBias + 0-Sink FlashAttention CUDA kernels for `tensa-inkling2`
// (`clade:DES-525`, `clade:RES-291`, `clade:PLAN-121` Phase 3.1 & 3.2).
// Exact kernel-name & ABI parity with `shaders/inkling2_fa.metal`.

#include "common.cuh"

struct InkKvAppendPagedParams {
    uint num_tokens;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint capacity;
    uint page_size;
    uint num_pages;
    uint pad;
};

struct InkRelBiasFaParams {
    uint q_len;
    uint kv_len;
    uint q_offset;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint d_rel;
    uint rel_extent;
    uint swa_window;
    uint kv_capacity;
    uint page_size;
    uint num_pages;
    uint num_splits;
    uint group_size;
    float scale;
    uint pad;
};

struct InkFaReduceParams {
    uint n_heads;
    uint head_dim;
    uint num_splits;
    uint pad;
};

__device__ __forceinline__ uint resolve_kv_phys_slot(
    uint logical_pos,
    uint kv_capacity,
    uint page_size,
    uint num_pages,
    const uint* PageTable
) {
    if (page_size > 0u) {
        uint page_idx = logical_pos / page_size;
        uint page_off = logical_pos - page_idx * page_size;
        if (page_idx >= num_pages) return kv_capacity;
        return PageTable[page_idx] * page_size + page_off;
    }
    return logical_pos % kv_capacity;
}

TENSA_KERNEL inkling2_kv_append_ring_paged_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* KIn,
    const bf16_t* VIn,
    const uint* PageTable,
    bf16_t* KCache,
    bf16_t* VCache,
    InkKvAppendPagedParams p
) {
    uint3 gid = thread_position_in_grid();
    uint elem = gid.x;
    uint t = gid.y;
    uint stride = p.n_kv_heads * p.head_dim;
    if (elem >= stride || t >= p.num_tokens || p.capacity == 0u) return;
    if (p.page_size == 0u && p.num_tokens > p.capacity && t < p.num_tokens - p.capacity) return;

    uint phys_slot = resolve_kv_phys_slot(
        p.start_pos + t, p.capacity, p.page_size, p.num_pages, PageTable
    );
    if (phys_slot >= p.capacity) return;

    ulong src_off = static_cast<ulong>(t) * stride + elem;
    ulong dst_off = static_cast<ulong>(phys_slot) * stride + elem;
    KCache[dst_off] = KIn[src_off];
    VCache[dst_off] = VIn[src_off];
}

TENSA_KERNEL inkling2_relbias_fa_prefill_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Q,
    const bf16_t* KCache,
    const bf16_t* VCache,
    const bf16_t* KIn,
    const bf16_t* VIn,
    const uint* PageTable,
    const bf16_t* R,
    const bf16_t* PRelT,
    const float* Sink,
    bf16_t* Out,
    InkRelBiasFaParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint qi = tgid.y * 4u + sgitg;
    if (h >= p.n_heads || qi >= p.q_len || p.head_dim == 0u || p.head_dim > 256u
        || p.n_kv_heads == 0u || p.n_heads < p.n_kv_heads || p.kv_capacity == 0u) {
        return;
    }

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.q_offset + qi;
    uint kv_start = (p.swa_window > 0u && q_pos + 1u > p.swa_window)
                        ? (q_pos + 1u - p.swa_window) : 0u;
    uint kv_end = min(p.kv_len, q_pos + 1u);

    const bf16_t* q_ptr = Q + (static_cast<ulong>(qi) * p.n_heads + h) * p.head_dim;
    const bf16_t* r_ptr = R + (static_cast<ulong>(qi) * p.n_heads + h) * p.d_rel;
    float sink_t = Sink[static_cast<ulong>(qi) * p.n_heads + h];

    float q_reg[8], o_acc[8];
    for (uint j = 0u; j < 8u; ++j) { q_reg[j] = 0.0f; o_acc[j] = 0.0f; }
    uint qs = 0u;
    for (uint d = lane; d < p.head_dim; d += 32u) q_reg[qs++] = bf16_to_f32(q_ptr[d]);

    float m_max = 0.0f;
    float l_sum = 1.0f;
    ulong kv_tok_stride = static_cast<ulong>(p.n_kv_heads) * p.head_dim;
    ulong kv_h_off = static_cast<ulong>(kv_h) * p.head_dim;

    for (uint kv = kv_start; kv < kv_end; ++kv) {
        const bf16_t* k_ptr = nullptr;
        const bf16_t* v_ptr = nullptr;
        if (p.page_size == 0u && kv >= p.q_offset) {
            uint local_t = kv - p.q_offset;
            k_ptr = KIn + static_cast<ulong>(local_t) * kv_tok_stride + kv_h_off;
            v_ptr = VIn + static_cast<ulong>(local_t) * kv_tok_stride + kv_h_off;
        } else {
            uint phys = resolve_kv_phys_slot(kv, p.kv_capacity, p.page_size, p.num_pages, PageTable);
            if (phys >= p.kv_capacity) continue;
            k_ptr = KCache + static_cast<ulong>(phys) * kv_tok_stride + kv_h_off;
            v_ptr = VCache + static_cast<ulong>(phys) * kv_tok_stride + kv_h_off;
        }

        float qk = 0.0f;
        uint s = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            qk = fmaf(q_reg[s++], bf16_to_f32(k_ptr[d]), qk);
        }
        float score = simd_sum(qk) * p.scale;

        uint dist = q_pos - kv;
        float rel_b = 0.0f;
        if (dist < p.rel_extent) {
            const bf16_t* pr = PRelT + static_cast<ulong>(dist) * p.d_rel;
            float rb = 0.0f;
            for (uint rd = lane; rd < p.d_rel; rd += 32u) {
                rb = fmaf(bf16_to_f32(r_ptr[rd]), bf16_to_f32(pr[rd]), rb);
            }
            rel_b = simd_sum(rb);
        }
        score = score + rel_b - sink_t;

        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float beta = expf(score - m_new);

        uint vs = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            o_acc[vs] = o_acc[vs] * alpha + bf16_to_f32(v_ptr[d]) * beta;
            vs += 1u;
        }
        l_sum = l_sum * alpha + beta;
        m_max = m_new;
    }

    bf16_t* dst = Out + (static_cast<ulong>(qi) * p.n_heads + h) * p.head_dim;
    float inv_l = 1.0f / l_sum;
    uint ds = 0u;
    for (uint d = lane; d < p.head_dim; d += 32u) dst[d] = f32_to_bf16(o_acc[ds++] * inv_l);
}

TENSA_KERNEL inkling2_relbias_fa_decode_split_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Q,
    const bf16_t* KCache,
    const bf16_t* VCache,
    const uint* PageTable,
    const bf16_t* R,
    const bf16_t* PRelT,
    const float* Sink,
    float* PartialO,
    float* PartialM,
    float* PartialL,
    InkRelBiasFaParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint sp = tgid.y;
    if (h >= p.n_heads || sp >= p.num_splits || p.head_dim == 0u || p.head_dim > 256u
        || p.n_kv_heads == 0u || p.n_heads < p.n_kv_heads || p.kv_capacity == 0u
        || p.num_splits == 0u) {
        return;
    }

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.q_offset;
    uint kv_start = (p.swa_window > 0u && q_pos + 1u > p.swa_window)
                        ? (q_pos + 1u - p.swa_window) : 0u;
    uint kv_end = min(p.kv_len, q_pos + 1u);
    uint total_kv = (kv_end > kv_start) ? (kv_end - kv_start) : 0u;
    uint chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
    uint s_start = kv_start + min(total_kv, sp * chunk);
    uint s_end = kv_start + min(total_kv, (sp + 1u) * chunk);

    ulong meta_idx = static_cast<ulong>(h) * p.num_splits + sp;
    float* o_dst = PartialO + meta_idx * p.head_dim;

    if (s_start >= s_end) {
        if (lane == 0u) { PartialM[meta_idx] = -INFINITY; PartialL[meta_idx] = 0.0f; }
        for (uint d = lane; d < p.head_dim; d += 32u) o_dst[d] = 0.0f;
        return;
    }

    const bf16_t* q_ptr = Q + static_cast<ulong>(h) * p.head_dim;
    const bf16_t* r_ptr = R + static_cast<ulong>(h) * p.d_rel;
    float sink_t = Sink[h];

    float q_reg[8], o_acc[8];
    for (uint j = 0u; j < 8u; ++j) { q_reg[j] = 0.0f; o_acc[j] = 0.0f; }
    uint qs = 0u;
    for (uint d = lane; d < p.head_dim; d += 32u) q_reg[qs++] = bf16_to_f32(q_ptr[d]);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    ulong kv_tok_stride = static_cast<ulong>(p.n_kv_heads) * p.head_dim;
    ulong kv_h_off = static_cast<ulong>(kv_h) * p.head_dim;

    for (uint kv = s_start; kv < s_end; ++kv) {
        uint phys = resolve_kv_phys_slot(kv, p.kv_capacity, p.page_size, p.num_pages, PageTable);
        if (phys >= p.kv_capacity) continue;
        const bf16_t* k_ptr = KCache + static_cast<ulong>(phys) * kv_tok_stride + kv_h_off;

        float qk = 0.0f;
        uint s = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            qk = fmaf(q_reg[s++], bf16_to_f32(k_ptr[d]), qk);
        }
        float score = simd_sum(qk) * p.scale;

        uint dist = q_pos - kv;
        float rel_b = 0.0f;
        if (dist < p.rel_extent) {
            const bf16_t* pr = PRelT + static_cast<ulong>(dist) * p.d_rel;
            float rb = 0.0f;
            for (uint rd = lane; rd < p.d_rel; rd += 32u) {
                rb = fmaf(bf16_to_f32(r_ptr[rd]), bf16_to_f32(pr[rd]), rb);
            }
            rel_b = simd_sum(rb);
        }
        score = score + rel_b - sink_t;

        float m_new = fmaxf(m_max, score);
        float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        float beta = expf(score - m_new);

        const bf16_t* v_ptr = VCache + static_cast<ulong>(phys) * kv_tok_stride + kv_h_off;
        uint vs = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            o_acc[vs] = o_acc[vs] * alpha + bf16_to_f32(v_ptr[d]) * beta;
            vs += 1u;
        }
        l_sum = l_sum * alpha + beta;
        m_max = m_new;
    }

    if (lane == 0u) { PartialM[meta_idx] = m_max; PartialL[meta_idx] = l_sum; }
    uint ds = 0u;
    for (uint d = lane; d < p.head_dim; d += 32u) o_dst[d] = o_acc[ds++];
}

TENSA_KERNEL inkling2_relbias_fa_reduce_bf16(
    TENSA_GRID_PARAM,
    const float* PartialO,
    const float* PartialM,
    const float* PartialL,
    bf16_t* Out,
    InkFaReduceParams p
) {
    uint h = threadgroup_position_in_grid().x;
    uint lane = threadIdx.x & 31u;
    if (h >= p.n_heads || p.head_dim == 0u || p.head_dim > 256u || p.num_splits == 0u) return;

    float m_tot = 0.0f;
    float l_tot = 1.0f;
    float o_tot[8];
    for (uint j = 0u; j < 8u; ++j) o_tot[j] = 0.0f;

    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        ulong meta_idx = static_cast<ulong>(h) * p.num_splits + sp;
        float l_sp = PartialL[meta_idx];
        if (l_sp <= 0.0f) continue;
        float m_sp = PartialM[meta_idx];

        float m_new = fmaxf(m_tot, m_sp);
        float a = expf(m_tot - m_new);
        float b = expf(m_sp - m_new);

        const float* o_sp = PartialO + meta_idx * p.head_dim;
        uint s = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            o_tot[s] = o_tot[s] * a + o_sp[d] * b;
            s += 1u;
        }
        l_tot = l_tot * a + l_sp * b;
        m_tot = m_new;
    }

    bf16_t* dst = Out + static_cast<ulong>(h) * p.head_dim;
    float inv_l = 1.0f / l_tot;
    uint ds = 0u;
    for (uint d = lane; d < p.head_dim; d += 32u) dst[d] = f32_to_bf16(o_tot[ds++] * inv_l);
}

TENSA_KERNEL inkling2_relbias_fa_q4_prefill(
    TENSA_GRID_PARAM,
    const bf16_t* QRot,
    const unsigned char* KPacked,
    const ushort* KMeta,
    const unsigned char* VPacked,
    const ushort* VMeta,
    const uint* PageTable,
    const bf16_t* R,
    const bf16_t* PRelT,
    const float* Sink,
    bf16_t* OutRot,
    InkRelBiasFaParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint qi = tgid.y * 4u + sgitg;
    uint D = p.head_dim;
    uint gs = p.group_size;
    if (h >= p.n_heads || qi >= p.q_len || D < 16u || D > 256u || gs < 2u || (gs & 1u) != 0u
        || (D % gs) != 0u || p.n_kv_heads == 0u || p.n_heads < p.n_kv_heads
        || p.kv_capacity == 0u) {
        return;
    }

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.q_offset + qi;
    uint kv_start = (p.swa_window > 0u && q_pos + 1u > p.swa_window)
                        ? (q_pos + 1u - p.swa_window) : 0u;
    uint kv_end = min(p.kv_len, q_pos + 1u);

    const bf16_t* q_ptr = QRot + (static_cast<ulong>(qi) * p.n_heads + h) * D;
    const bf16_t* r_ptr = R + (static_cast<ulong>(qi) * p.n_heads + h) * p.d_rel;
    float sink_t = Sink[static_cast<ulong>(qi) * p.n_heads + h];

    float q_reg[8], o_acc[8];
    for (uint j = 0u; j < 8u; ++j) { q_reg[j] = 0.0f; o_acc[j] = 0.0f; }
    uint qs = 0u;
    for (uint d = lane; d < D; d += 32u) q_reg[qs++] = bf16_to_f32(q_ptr[d]);

    float m_max = 0.0f;
    float l_sum = 1.0f;
    uint half_d = D >> 1u;
    uint meta_stride = (D / gs) * 2u;

    for (uint kv = kv_start; kv < kv_end; ++kv) {
        uint phys = resolve_kv_phys_slot(kv, p.kv_capacity, p.page_size, p.num_pages, PageTable);
        if (phys >= p.kv_capacity) continue;
        ulong row = static_cast<ulong>(phys) * p.n_kv_heads + kv_h;
        const unsigned char* kp = KPacked + row * half_d;
        const ushort* km = KMeta + row * meta_stride;

        float qk = 0.0f;
        uint s = 0u;
        for (uint d = lane; d < D; d += 32u) {
            uint g = d / gs;
            float sc = f16_to_f32(km[g * 2u]);
            float mn = f16_to_f32(km[g * 2u + 1u]);
            unsigned char byte = kp[d >> 1u];
            uint qv = ((d & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
            qk = fmaf(q_reg[s++], fmaf(static_cast<float>(qv), sc, mn), qk);
        }
        float score = simd_sum(qk) * p.scale;

        uint dist = q_pos - kv;
        float rel_b = 0.0f;
        if (dist < p.rel_extent) {
            const bf16_t* pr = PRelT + static_cast<ulong>(dist) * p.d_rel;
            float rb = 0.0f;
            for (uint rd = lane; rd < p.d_rel; rd += 32u) {
                rb = fmaf(bf16_to_f32(r_ptr[rd]), bf16_to_f32(pr[rd]), rb);
            }
            rel_b = simd_sum(rb);
        }
        score = score + rel_b - sink_t;

        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float beta = expf(score - m_new);

        const unsigned char* vp = VPacked + row * half_d;
        const ushort* vm = VMeta + row * meta_stride;
        uint vs = 0u;
        for (uint d = lane; d < D; d += 32u) {
            uint g = d / gs;
            float sc = f16_to_f32(vm[g * 2u]);
            float mn = f16_to_f32(vm[g * 2u + 1u]);
            unsigned char byte = vp[d >> 1u];
            uint qv = ((d & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
            o_acc[vs] = o_acc[vs] * alpha + fmaf(static_cast<float>(qv), sc, mn) * beta;
            vs += 1u;
        }
        l_sum = l_sum * alpha + beta;
        m_max = m_new;
    }

    bf16_t* dst = OutRot + (static_cast<ulong>(qi) * p.n_heads + h) * D;
    float inv_l = 1.0f / l_sum;
    uint ds = 0u;
    for (uint d = lane; d < D; d += 32u) dst[d] = f32_to_bf16(o_acc[ds++] * inv_l);
}

TENSA_KERNEL inkling2_relbias_fa_q4_decode_split(
    TENSA_GRID_PARAM,
    const bf16_t* QRot,
    const unsigned char* KPacked,
    const ushort* KMeta,
    const unsigned char* VPacked,
    const ushort* VMeta,
    const uint* PageTable,
    const bf16_t* R,
    const bf16_t* PRelT,
    const float* Sink,
    float* PartialO,
    float* PartialM,
    float* PartialL,
    InkRelBiasFaParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint sp = tgid.y;
    uint D = p.head_dim;
    uint gs = p.group_size;
    if (h >= p.n_heads || sp >= p.num_splits || D < 16u || D > 256u || gs < 2u || (gs & 1u) != 0u
        || (D % gs) != 0u || p.n_kv_heads == 0u || p.n_heads < p.n_kv_heads
        || p.kv_capacity == 0u || p.num_splits == 0u) {
        return;
    }

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.q_offset;
    uint kv_start = (p.swa_window > 0u && q_pos + 1u > p.swa_window)
                        ? (q_pos + 1u - p.swa_window) : 0u;
    uint kv_end = min(p.kv_len, q_pos + 1u);
    uint total_kv = (kv_end > kv_start) ? (kv_end - kv_start) : 0u;
    uint chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
    uint s_start = kv_start + min(total_kv, sp * chunk);
    uint s_end = kv_start + min(total_kv, (sp + 1u) * chunk);

    ulong meta_idx = static_cast<ulong>(h) * p.num_splits + sp;
    float* o_dst = PartialO + meta_idx * D;

    if (s_start >= s_end) {
        if (lane == 0u) { PartialM[meta_idx] = -INFINITY; PartialL[meta_idx] = 0.0f; }
        for (uint d = lane; d < D; d += 32u) o_dst[d] = 0.0f;
        return;
    }

    const bf16_t* q_ptr = QRot + static_cast<ulong>(h) * D;
    const bf16_t* r_ptr = R + static_cast<ulong>(h) * p.d_rel;
    float sink_t = Sink[h];

    float q_reg[8], o_acc[8];
    for (uint j = 0u; j < 8u; ++j) { q_reg[j] = 0.0f; o_acc[j] = 0.0f; }
    uint qs = 0u;
    for (uint d = lane; d < D; d += 32u) q_reg[qs++] = bf16_to_f32(q_ptr[d]);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    uint half_d = D >> 1u;
    uint meta_stride = (D / gs) * 2u;

    for (uint kv = s_start; kv < s_end; ++kv) {
        uint phys = resolve_kv_phys_slot(kv, p.kv_capacity, p.page_size, p.num_pages, PageTable);
        if (phys >= p.kv_capacity) continue;
        ulong row = static_cast<ulong>(phys) * p.n_kv_heads + kv_h;
        const unsigned char* kp = KPacked + row * half_d;
        const ushort* km = KMeta + row * meta_stride;

        float qk = 0.0f;
        uint s = 0u;
        for (uint d = lane; d < D; d += 32u) {
            uint g = d / gs;
            float sc = f16_to_f32(km[g * 2u]);
            float mn = f16_to_f32(km[g * 2u + 1u]);
            unsigned char byte = kp[d >> 1u];
            uint qv = ((d & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
            qk = fmaf(q_reg[s++], fmaf(static_cast<float>(qv), sc, mn), qk);
        }
        float score = simd_sum(qk) * p.scale;

        uint dist = q_pos - kv;
        float rel_b = 0.0f;
        if (dist < p.rel_extent) {
            const bf16_t* pr = PRelT + static_cast<ulong>(dist) * p.d_rel;
            float rb = 0.0f;
            for (uint rd = lane; rd < p.d_rel; rd += 32u) {
                rb = fmaf(bf16_to_f32(r_ptr[rd]), bf16_to_f32(pr[rd]), rb);
            }
            rel_b = simd_sum(rb);
        }
        score = score + rel_b - sink_t;

        float m_new = fmaxf(m_max, score);
        float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        float beta = expf(score - m_new);

        const unsigned char* vp = VPacked + row * half_d;
        const ushort* vm = VMeta + row * meta_stride;
        uint vs = 0u;
        for (uint d = lane; d < D; d += 32u) {
            uint g = d / gs;
            float sc = f16_to_f32(vm[g * 2u]);
            float mn = f16_to_f32(vm[g * 2u + 1u]);
            unsigned char byte = vp[d >> 1u];
            uint qv = ((d & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
            o_acc[vs] = o_acc[vs] * alpha + fmaf(static_cast<float>(qv), sc, mn) * beta;
            vs += 1u;
        }
        l_sum = l_sum * alpha + beta;
        m_max = m_new;
    }

    if (lane == 0u) { PartialM[meta_idx] = m_max; PartialL[meta_idx] = l_sum; }
    uint ds = 0u;
    for (uint d = lane; d < D; d += 32u) o_dst[d] = o_acc[ds++];
}

// GQA 3:1 lockstep L1-sharing Split-KV Decode parity with `shaders/inkling2_fa.metal`.
TENSA_KERNEL inkling2_relbias_fa_decode_split_gqa3_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Q,
    const bf16_t* KCache,
    const bf16_t* VCache,
    const uint* PageTable,
    const bf16_t* R,
    const bf16_t* PRelT,
    const float* Sink,
    float* PartialO,
    float* PartialM,
    float* PartialL,
    InkRelBiasFaParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint kv_h = tgid.x;
    uint sp = tgid.y;
    if (kv_h >= p.n_kv_heads || sp >= p.num_splits || sgitg >= 3u || p.head_dim != 128u
        || p.d_rel > 32u || p.n_heads != 3u * p.n_kv_heads || p.kv_capacity == 0u
        || p.num_splits == 0u) {
        return;
    }

    uint h = kv_h * 3u + sgitg;
    uint q_pos = p.q_offset;
    uint kv_start = (p.swa_window > 0u && q_pos + 1u > p.swa_window)
                        ? (q_pos + 1u - p.swa_window) : 0u;
    uint kv_end = min(p.kv_len, q_pos + 1u);
    uint total_kv = (kv_end > kv_start) ? (kv_end - kv_start) : 0u;
    uint chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
    uint s_start = kv_start + min(total_kv, sp * chunk);
    uint s_end = kv_start + min(total_kv, (sp + 1u) * chunk);

    ulong meta_idx = static_cast<ulong>(h) * p.num_splits + sp;
    uint d4 = lane << 2u;
    float* od = PartialO + meta_idx * 128ul + d4;

    if (s_start >= s_end) {
        if (lane == 0u) { PartialM[meta_idx] = -INFINITY; PartialL[meta_idx] = 0.0f; }
        for (uint j = 0u; j < 4u; ++j) od[j] = 0.0f;
        return;
    }

    float qv[4], ov[4] = {};
    for (uint j = 0u; j < 4u; ++j) qv[j] = bf16_to_f32(Q[static_cast<ulong>(h) * 128ul + d4 + j]);
    float r_val = (lane < p.d_rel) ? bf16_to_f32(R[static_cast<ulong>(h) * p.d_rel + lane]) : 0.0f;
    float sink_t = Sink[h];
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    ulong kv_tok_stride = static_cast<ulong>(p.n_kv_heads) * 128ul;
    ulong kv_h_off = static_cast<ulong>(kv_h) * 128ul;

    for (uint kv = s_start; kv < s_end; ++kv) {
        uint phys = resolve_kv_phys_slot(kv, p.kv_capacity, p.page_size, p.num_pages, PageTable);
        if (phys >= p.kv_capacity) continue;
        ulong base = static_cast<ulong>(phys) * kv_tok_stride + kv_h_off + d4;
        float dotv = 0.0f;
        for (uint j = 0u; j < 4u; ++j) dotv = fmaf(qv[j], bf16_to_f32(KCache[base + j]), dotv);
        uint dist = q_pos - kv;
        float rb = (dist < p.rel_extent && lane < p.d_rel)
            ? (r_val * bf16_to_f32(PRelT[static_cast<ulong>(dist) * p.d_rel + lane]))
            : 0.0f;
        float score = simd_sum(fmaf(dotv, p.scale, rb)) - sink_t;
        float m_new = fmaxf(m_max, score);
        float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        float beta = expf(score - m_new);
        for (uint j = 0u; j < 4u; ++j) ov[j] = fmaf(bf16_to_f32(VCache[base + j]), beta, ov[j] * alpha);
        l_sum = fmaf(l_sum, alpha, beta);
        m_max = m_new;
    }

    if (lane == 0u) { PartialM[meta_idx] = m_max; PartialL[meta_idx] = l_sum; }
    for (uint j = 0u; j < 4u; ++j) od[j] = ov[j];
}

// GQA 3:1 lockstep L1-sharing Prefill & MTP Verify parity with `shaders/inkling2_fa.metal`.
TENSA_KERNEL inkling2_relbias_fa_prefill_gqa3_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Q,
    const bf16_t* KCache,
    const bf16_t* VCache,
    const bf16_t* KIn,
    const bf16_t* VIn,
    const uint* PageTable,
    const bf16_t* R,
    const bf16_t* PRelT,
    const float* Sink,
    bf16_t* Out,
    InkRelBiasFaParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint kv_h = tgid.x;
    uint sub_q = sgitg / 3u;
    uint sub_h = sgitg - sub_q * 3u;
    uint qi = tgid.y * 2u + sub_q;
    if (kv_h >= p.n_kv_heads || qi >= p.q_len || sgitg >= 6u || p.head_dim != 128u
        || p.d_rel > 32u || p.n_heads != 3u * p.n_kv_heads || p.kv_capacity == 0u) {
        return;
    }

    uint h = kv_h * 3u + sub_h;
    uint q_pos = p.q_offset + qi;
    uint kv_start = (p.swa_window > 0u && q_pos + 1u > p.swa_window)
                        ? (q_pos + 1u - p.swa_window) : 0u;
    uint kv_end = min(p.kv_len, q_pos + 1u);
    uint d4 = lane << 2u;

    ulong qh = static_cast<ulong>(qi) * p.n_heads + h;
    float qv[4], ov[4] = {};
    for (uint j = 0u; j < 4u; ++j) qv[j] = bf16_to_f32(Q[qh * 128ul + d4 + j]);
    float r_val = (lane < p.d_rel) ? bf16_to_f32(R[qh * p.d_rel + lane]) : 0.0f;
    float sink_t = Sink[qh];
    float m_max = 0.0f;
    float l_sum = 1.0f;
    ulong kv_tok_stride = static_cast<ulong>(p.n_kv_heads) * 128ul;
    ulong kv_h_off = static_cast<ulong>(kv_h) * 128ul;

    for (uint kv = kv_start; kv < kv_end; ++kv) {
        const bf16_t* k_ptr;
        const bf16_t* v_ptr;
        if (p.page_size == 0u && kv >= p.q_offset) {
            uint local_t = kv - p.q_offset;
            ulong off = static_cast<ulong>(local_t) * kv_tok_stride + kv_h_off + d4;
            k_ptr = KIn + off; v_ptr = VIn + off;
        } else {
            uint phys = resolve_kv_phys_slot(kv, p.kv_capacity, p.page_size, p.num_pages, PageTable);
            if (phys >= p.kv_capacity) continue;
            ulong off = static_cast<ulong>(phys) * kv_tok_stride + kv_h_off + d4;
            k_ptr = KCache + off; v_ptr = VCache + off;
        }
        float dotv = 0.0f;
        for (uint j = 0u; j < 4u; ++j) dotv = fmaf(qv[j], bf16_to_f32(k_ptr[j]), dotv);
        uint dist = q_pos - kv;
        float rb = (dist < p.rel_extent && lane < p.d_rel)
            ? (r_val * bf16_to_f32(PRelT[static_cast<ulong>(dist) * p.d_rel + lane]))
            : 0.0f;
        float score = simd_sum(fmaf(dotv, p.scale, rb)) - sink_t;
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float beta = expf(score - m_new);
        for (uint j = 0u; j < 4u; ++j) ov[j] = fmaf(bf16_to_f32(v_ptr[j]), beta, ov[j] * alpha);
        l_sum = fmaf(l_sum, alpha, beta);
        m_max = m_new;
    }

    float inv_l = 1.0f / l_sum;
    for (uint j = 0u; j < 4u; ++j) Out[qh * 128ul + d4 + j] = f32_to_bf16(ov[j] * inv_l);
}
