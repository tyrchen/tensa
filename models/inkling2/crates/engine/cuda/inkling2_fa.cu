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
    float sink_t = __ldg(Sink + h);

    float q_reg[8], o_acc[8];
    for (uint j = 0u; j < 8u; ++j) { q_reg[j] = 0.0f; o_acc[j] = 0.0f; }
    uint qs = 0u;
    for (uint d = lane; d < p.head_dim; d += 32u) q_reg[qs++] = bf16_to_f32(__ldg(q_ptr + d));

    // Cache R[h, 0..d_rel] in registers (avoids re-reading R on every KV position).
    float r_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (p.d_rel <= 128u) {
        uint rs = 0u;
        for (uint rd = lane; rd < p.d_rel; rd += 32u) r_reg[rs++] = bf16_to_f32(__ldg(r_ptr + rd));
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    ulong kv_tok_stride = static_cast<ulong>(p.n_kv_heads) * p.head_dim;
    ulong kv_h_off = static_cast<ulong>(kv_h) * p.head_dim;
    constexpr float kLog2E = 1.4426950408889634f;

    for (uint kv = s_start; kv < s_end; ++kv) {
        uint phys = resolve_kv_phys_slot(kv, p.kv_capacity, p.page_size, p.num_pages, PageTable);
        if (phys >= p.kv_capacity) continue;
        const bf16_t* k_ptr = KCache + static_cast<ulong>(phys) * kv_tok_stride + kv_h_off;

        float qk = 0.0f;
        uint s = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            qk = fmaf(q_reg[s++], bf16_to_f32(__ldg(k_ptr + d)), qk);
        }
        float score = simd_sum(qk) * p.scale;

        uint dist = q_pos - kv;
        float rel_b = 0.0f;
        if (dist < p.rel_extent) {
            const bf16_t* pr = PRelT + static_cast<ulong>(dist) * p.d_rel;
            float rb = 0.0f;
            if (p.d_rel <= 128u) {
                uint rs = 0u;
                for (uint rd = lane; rd < p.d_rel; rd += 32u) {
                    rb = fmaf(r_reg[rs++], bf16_to_f32(__ldg(pr + rd)), rb);
                }
            } else {
                for (uint rd = lane; rd < p.d_rel; rd += 32u) {
                    rb = fmaf(bf16_to_f32(__ldg(r_ptr + rd)), bf16_to_f32(__ldg(pr + rd)), rb);
                }
            }
            rel_b = simd_sum(rb);
        }
        score = score + rel_b - sink_t;

        float m_new = fmaxf(m_max, score);
        float alpha = (l_sum > 0.0f) ? tensa_exp2f((m_max - m_new) * kLog2E) : 0.0f;
        float beta = tensa_exp2f((score - m_new) * kLog2E);

        const bf16_t* v_ptr = VCache + static_cast<ulong>(phys) * kv_tok_stride + kv_h_off;
        uint vs = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            o_acc[vs] = fmaf(o_acc[vs], alpha, bf16_to_f32(__ldg(v_ptr + d)) * beta);
            vs += 1u;
        }
        l_sum = fmaf(l_sum, alpha, beta);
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

// ============================================================================
// SM80+ Tensor Core RelBias + 0-Sink FlashAttention-2 Prefill (`clade:DES-541` #I6)
// D=128, d_rel <= 64, BQ=64, BK=32 (4 warps = 128 threads), supports Ring/Paged/KIn+VIn/SWA.
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

TENSA_KERNEL_BOUNDS(128, 2) inkling2_relbias_fa_prefill_tc_d128_bf16(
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
    constexpr uint HD = 128u;
    constexpr uint BQ = 64u;
    constexpr uint BK = 32u;
    constexpr uint D_PAD = HD + 8u;
    constexpr uint K_D_STEPS = HD / 16u;
    constexpr uint D_TILES = HD / 8u;
    constexpr uint N_TILES = BK / 8u;
    constexpr uint K_STEPS = BK / 16u;
    constexpr uint R_PAD = 64u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint h = tgid.x;
    const uint q_start = tgid.y * BQ;
    if (h >= p.n_heads || q_start >= p.q_len || p.head_dim != HD || p.d_rel > 64u
        || p.n_kv_heads == 0u || p.n_heads < p.n_kv_heads || p.kv_capacity == 0u) {
        return;
    }

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;

    const uint kv_h = h / (p.n_heads / p.n_kv_heads);
    const ulong q_tok_stride = static_cast<ulong>(p.n_heads) * HD;
    const ulong kv_tok_stride = static_cast<ulong>(p.n_kv_heads) * HD;
    const ulong q_h_off = static_cast<ulong>(h) * HD;
    const ulong kv_h_off = static_cast<ulong>(kv_h) * HD;

    const uint wq_base = q_start + warp_id * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;
    const uint pos0 = p.q_offset + gr0;
    const uint pos1 = p.q_offset + gr1;
    const uint r0_kmin = (p.swa_window > 0u && pos0 + 1u > p.swa_window) ? (pos0 + 1u - p.swa_window) : 0u;
    const uint r1_kmin = (p.swa_window > 0u && pos1 + 1u > p.swa_window) ? (pos1 + 1u - p.swa_window) : 0u;

    const float sink0 = (gr0 < p.q_len) ? __ldg(Sink + static_cast<ulong>(gr0) * p.n_heads + h) : 0.0f;
    const float sink1 = (gr1 < p.q_len) ? __ldg(Sink + static_cast<ulong>(gr1) * p.n_heads + h) : 0.0f;

    uint q_frag[K_D_STEPS][4];
    auto load_q2 = [&](uint gr, uint d) -> uint {
        if (gr >= p.q_len) return 0u;
        const bf16_t* row = Q + static_cast<ulong>(gr) * q_tok_stride + q_h_off + d;
        return __ldg(reinterpret_cast<const uint*>(row));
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

    __shared__ __align__(16) ushort sK[BK * D_PAD];
    __shared__ __align__(16) ushort sV[BK * D_PAD];
    __shared__ __align__(16) ushort sR[BQ * R_PAD];
    __shared__ uint sPhys[BK];
    __shared__ uchar sFromIn[BK];

    // Stage R[BQ, d_rel] into SMEM once per CTA for fast relative bias lookup.
    for (uint idx = tid; idx < BQ * p.d_rel; idx += 128u) {
        const uint lq = idx / p.d_rel;
        const uint rd = idx - lq * p.d_rel;
        const uint gq = q_start + lq;
        sR[lq * R_PAD + rd] = (gq < p.q_len)
            ? __ldg(R + (static_cast<ulong>(gq) * p.n_heads + h) * p.d_rel + rd)
            : 0u;
    }
    __syncthreads();

    auto compute_rel_bias = [&](uint lq, uint qpos, uint kv_pos) -> float {
        if (p.d_rel == 0u || kv_pos > qpos) return 0.0f;
        const uint dist = qpos - kv_pos;
        if (dist >= p.rel_extent) return 0.0f;
        const ushort* r_row = sR + lq * R_PAD;
        const bf16_t* pr = PRelT + static_cast<ulong>(dist) * p.d_rel;
        float acc = 0.0f;
        for (uint rd = 0u; rd < p.d_rel; ++rd) {
            acc = fmaf(bf16_to_f32(r_row[rd]), bf16_to_f32(__ldg(pr + rd)), acc);
        }
        return acc;
    };

    float o_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
    // 0-Sink initialization: implicit sink logit = 0.0 -> m_max = 0.0, l_sum = 1.0 (in log2 domain).
    float m0 = 0.0f;
    float m1 = 0.0f;
    float l0 = 1.0f;
    float l1 = 1.0f;

    const uint last_q = min(q_start + BQ - 1u, p.q_len - 1u);
    const uint blk_k_end = min(p.kv_len, p.q_offset + last_q + 1u);
    const uint first_pos = p.q_offset + q_start;
    const uint blk_k_start = (p.swa_window > 0u && first_pos + 1u > p.swa_window)
        ? (first_pos + 1u - p.swa_window)
        : 0u;
    const uint k_base_aligned = (blk_k_start / BK) * BK;

    constexpr uint HD8 = HD >> 3;
    for (uint k0 = k_base_aligned; k0 < blk_k_end; k0 += BK) {
        if (tid < BK) {
            const uint kv = k0 + tid;
            if (kv >= blk_k_end) {
                sPhys[tid] = 0xffffffffu;
                sFromIn[tid] = 0u;
            } else if (p.page_size == 0u && kv >= p.q_offset) {
                sPhys[tid] = kv - p.q_offset;
                sFromIn[tid] = 1u;
            } else {
                const uint ph = resolve_kv_phys_slot(kv, p.kv_capacity, p.page_size, p.num_pages, PageTable);
                sPhys[tid] = (ph < p.kv_capacity) ? ph : 0xffffffffu;
                sFromIn[tid] = 0u;
            }
        }
        __syncthreads();

        for (uint idx = tid; idx < BK * HD8; idx += 128u) {
            const uint lk = idx / HD8;
            const uint ld8 = idx - lk * HD8;
            const uint phys = sPhys[lk];
            uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
            if (phys != 0xffffffffu) {
                const ulong off = static_cast<ulong>(phys) * kv_tok_stride + kv_h_off + (ld8 << 3);
                const bf16_t* ks = (sFromIn[lk] != 0u) ? KIn : KCache;
                const bf16_t* vs = (sFromIn[lk] != 0u) ? VIn : VCache;
                kv4 = __ldg(reinterpret_cast<const uint4*>(ks + off));
                vv4 = __ldg(reinterpret_cast<const uint4*>(vs + off));
            }
            *reinterpret_cast<uint4*>(sK + lk * D_PAD + (ld8 << 3)) = kv4;
            *reinterpret_cast<uint4*>(sV + lk * D_PAD + (ld8 << 3)) = vv4;
        }
        __syncthreads();

        float s_acc[N_TILES][4];
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
        }
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                uint bf[2];
                tensa_ldmatrix_x2(bf, sK + (ni * 8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(s_acc[ni], q_frag[dk], bf, s_acc[ni]);
            }
        }

        const uint lq0 = warp_id * 16u + gid;
        const uint lq1 = lq0 + 8u;
        float m0_blk = -INFINITY;
        float m1_blk = -INFINITY;
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            const uint lc0 = ni * 8u + tid4 * 2u;
            const uint lc1 = lc0 + 1u;
            const uint c0 = k0 + lc0;
            const uint c1 = k0 + lc1;
            const bool v0 = (sPhys[lc0] != 0xffffffffu);
            const bool v1 = (sPhys[lc1] != 0xffffffffu);
            const bool ok00 = v0 && (gr0 < p.q_len) && (c0 <= pos0) && (c0 >= r0_kmin);
            const bool ok01 = v1 && (gr0 < p.q_len) && (c1 <= pos0) && (c1 >= r0_kmin);
            const bool ok10 = v0 && (gr1 < p.q_len) && (c0 <= pos1) && (c0 >= r1_kmin);
            const bool ok11 = v1 && (gr1 < p.q_len) && (c1 <= pos1) && (c1 >= r1_kmin);
            s_acc[ni][0] = ok00 ? ((s_acc[ni][0] * p.scale + compute_rel_bias(lq0, pos0, c0) - sink0) * LOG2E) : -INFINITY;
            s_acc[ni][1] = ok01 ? ((s_acc[ni][1] * p.scale + compute_rel_bias(lq0, pos0, c1) - sink0) * LOG2E) : -INFINITY;
            s_acc[ni][2] = ok10 ? ((s_acc[ni][2] * p.scale + compute_rel_bias(lq1, pos1, c0) - sink1) * LOG2E) : -INFINITY;
            s_acc[ni][3] = ok11 ? ((s_acc[ni][3] * p.scale + compute_rel_bias(lq1, pos1, c1) - sink1) * LOG2E) : -INFINITY;
            m0_blk = fmaxf(m0_blk, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            m1_blk = fmaxf(m1_blk, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 1));
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 2));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 1));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 2));

        const float m0_new = fmaxf(m0, m0_blk);
        const float m1_new = fmaxf(m1, m1_blk);
        const float alpha0 = tensa_exp2f(m0 - m0_new);
        const float alpha1 = tensa_exp2f(m1 - m1_new);
        if (alpha0 < 1.0f || alpha1 < 1.0f) {
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1;
            }
        }
        l0 *= alpha0;
        l1 *= alpha1;

        uint p_frag[K_STEPS][4];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint n0 = kt * 2u;
            const uint n1 = n0 + 1u;
            const float p00 = (s_acc[n0][0] > -INFINITY) ? tensa_exp2f(s_acc[n0][0] - m0_new) : 0.0f;
            const float p01 = (s_acc[n0][1] > -INFINITY) ? tensa_exp2f(s_acc[n0][1] - m0_new) : 0.0f;
            const float p10 = (s_acc[n0][2] > -INFINITY) ? tensa_exp2f(s_acc[n0][2] - m1_new) : 0.0f;
            const float p11 = (s_acc[n0][3] > -INFINITY) ? tensa_exp2f(s_acc[n0][3] - m1_new) : 0.0f;
            const float q00 = (s_acc[n1][0] > -INFINITY) ? tensa_exp2f(s_acc[n1][0] - m0_new) : 0.0f;
            const float q01 = (s_acc[n1][1] > -INFINITY) ? tensa_exp2f(s_acc[n1][1] - m0_new) : 0.0f;
            const float q10 = (s_acc[n1][2] > -INFINITY) ? tensa_exp2f(s_acc[n1][2] - m1_new) : 0.0f;
            const float q11 = (s_acc[n1][3] > -INFINITY) ? tensa_exp2f(s_acc[n1][3] - m1_new) : 0.0f;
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
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint v_row = kt * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                uint bf[2];
                tensa_ldmatrix_x2_trans(bf, sV + v_row * D_PAD + nt * 8u);
                tensa_mma_m16n8k16_bf16(o_acc[nt], p_frag[kt], bf, o_acc[nt]);
            }
        }
        __syncthreads();
    }

    const float inv0 = 1.0f / l0;
    const float inv1 = 1.0f / l1;
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        if (gr0 < p.q_len) {
            bf16_t* dst = Out + static_cast<ulong>(gr0) * q_tok_stride + q_h_off + gd0;
            *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
        }
        if (gr1 < p.q_len) {
            bf16_t* dst = Out + static_cast<ulong>(gr1) * q_tok_stride + q_h_off + gd0;
            *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800
