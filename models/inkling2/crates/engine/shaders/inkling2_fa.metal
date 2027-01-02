// High-performance fused RelBias + 0-Sink FlashAttention kernels for `tensa-inkling2`
// (`clade:DES-525`, `clade:RES-291`, `clade:PLAN-121` Phase 3.1 & 3.2):
//   - Ring SWA (40 slots, physical cap = sliding_window_size) & Paged Full KV (8 slots, PAGE_SIZE=64)
//   - Tiled Prefill (`BQ=4` queries per TG) & GQA 3:1 lockstep L1-sharing
//   - Split-KV Decode + numerically exact log-sum-exp 0-sink reduction
//   - Fused 4-bit Walsh-Hadamard rotated KV attention (zero per-token inverse FWHT)

#include "tensa_bf16_compat.h"

struct InkKvAppendPagedParams {
    uint num_tokens;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint capacity;     // Ring slot count (page_size == 0) or physical pool slots (page_size > 0)
    uint page_size;    // 0 = ring/contiguous mode; >0 = paged mode via PageTable
    uint num_pages;    // Length of PageTable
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
    uint swa_window;   // 0 for Full, >0 for SWA
    uint kv_capacity;  // Physical slot count (ring cap for SWA, pool cap for Paged Full)
    uint page_size;    // 0 = ring mode; >0 = paged mode
    uint num_pages;    // PageTable length
    uint num_splits;   // Split-KV count (>= 1)
    uint group_size;   // 4-bit quant group size (0 for BF16 kernels)
    float scale;       // 1 / sqrt(head_dim)
    uint pad;
};

struct InkFaReduceParams {
    uint n_heads;
    uint head_dim;
    uint num_splits;
    uint pad;
};

inline uint resolve_kv_phys_slot(
    uint logical_pos,
    uint kv_capacity,
    uint page_size,
    uint num_pages,
    const device uint* PageTable
) {
    if (page_size > 0u) {
        uint page_idx = logical_pos / page_size;
        uint page_off = logical_pos - page_idx * page_size;
        if (page_idx >= num_pages) return kv_capacity;
        return PageTable[page_idx] * page_size + page_off;
    }
    return logical_pos % kv_capacity;
}

inline void fa_split_range(
    uint q_pos,
    uint swa_window,
    uint kv_len,
    uint num_splits,
    uint sp,
    thread uint& s_start,
    thread uint& s_end
) {
    uint kv_start = (swa_window > 0u && q_pos + 1u > swa_window)
                        ? (q_pos + 1u - swa_window) : 0u;
    uint kv_end = min(kv_len, q_pos + 1u);
    uint total_kv = (kv_end > kv_start) ? (kv_end - kv_start) : 0u;
    uint chunk = (total_kv + num_splits - 1u) / num_splits;
    s_start = kv_start + min(total_kv, sp * chunk);
    s_end = kv_start + min(total_kv, (sp + 1u) * chunk);
}

inline bool fa_resolve_bf16_kv(
    uint kv, bool has_in, constant InkRelBiasFaParams& p,
    const device bf16_t* KCache, const device bf16_t* VCache,
    const device bf16_t* KIn, const device bf16_t* VIn, const device uint* PageTable,
    ulong kv_tok_stride, ulong kv_h_off,
    const device bf16_t* thread& k_ptr, const device bf16_t* thread& v_ptr
) {
    if (has_in && p.page_size == 0u && kv >= p.q_offset) {
        ulong off = ulong(kv - p.q_offset) * kv_tok_stride + kv_h_off;
        k_ptr = KIn + off;
        v_ptr = VIn + off;
        return true;
    }
    uint phys = resolve_kv_phys_slot(kv, p.kv_capacity, p.page_size, p.num_pages, PageTable);
    if (phys >= p.kv_capacity) return false;
    ulong off = ulong(phys) * kv_tok_stride + kv_h_off;
    k_ptr = KCache + off;
    v_ptr = VCache + off;
    return true;
}

inline float fa_relbias_generic(
    uint q_pos, uint kv, uint rel_extent, uint d_rel,
    const device bf16_t* r_ptr, const device bf16_t* PRelT, uint lane
) {
    uint dist = q_pos - kv;
    if (dist >= rel_extent) return 0.0f;
    const device bf16_t* pr = PRelT + ulong(dist) * d_rel;
    float rb = 0.0f;
    for (uint rd = lane; rd < d_rel; rd += 32u) {
        rb = fma(bf16_to_f32(r_ptr[rd]), bf16_to_f32(pr[rd]), rb);
    }
    return simd_sum(rb);
}

// Fast-path `head_dim == 128, d_rel <= 32` core shared by prefill, decode-split, and GQA3 kernels.
template <bool IS_DECODE>
inline void relbias_fa_bf16_d128_core(
    const device bf16_t* q_ptr, const device bf16_t* KCache, const device bf16_t* VCache,
    const device bf16_t* KIn, const device bf16_t* VIn, const device uint* PageTable,
    const device bf16_t* r_ptr, const device bf16_t* PRelT, float sink_t,
    device bf16_t* out_bf16, device float* partial_o, device float* partial_m, device float* partial_l,
    ulong meta_idx, uint q_pos, uint kv_h, uint s_start, uint s_end,
    constant InkRelBiasFaParams& p, uint lane
) {
    uint d4 = lane << 2u;
    float4 q_v = bf16x4_to_f32x4(q_ptr + d4);
    float4 o_v = float4(0.0f);
    float r_val = (lane < p.d_rel) ? bf16_to_f32(r_ptr[lane]) : 0.0f;
    float m_max = IS_DECODE ? -INFINITY : 0.0f;
    float l_sum = IS_DECODE ? 0.0f : 1.0f;
    ulong kv_tok_stride = ulong(p.n_kv_heads) * 128ul;
    ulong kv_h_off = ulong(kv_h) * 128ul;

    for (uint kv = s_start; kv < s_end; ++kv) {
        const device bf16_t* k_ptr;
        const device bf16_t* v_ptr;
        if (!fa_resolve_bf16_kv(
                kv, !IS_DECODE, p, KCache, VCache, KIn, VIn, PageTable,
                kv_tok_stride, kv_h_off, k_ptr, v_ptr)) {
            continue;
        }
        float4 k_v = bf16x4_to_f32x4(k_ptr + d4);
        uint dist = q_pos - kv;
        float rb = (dist < p.rel_extent && lane < p.d_rel)
            ? (r_val * bf16_to_f32(PRelT[ulong(dist) * p.d_rel + lane]))
            : 0.0f;
        float score = simd_sum(fma(dot(q_v, k_v), p.scale, rb)) - sink_t;
        float m_new = max(m_max, score);
        float alpha = (!IS_DECODE || l_sum > 0.0f) ? precise::exp(m_max - m_new) : 0.0f;
        float beta = precise::exp(score - m_new);
        o_v = fma(bf16x4_to_f32x4(v_ptr + d4), beta, o_v * alpha);
        l_sum = fma(l_sum, alpha, beta);
        m_max = m_new;
    }

    if (IS_DECODE) {
        if (lane == 0u) {
            partial_m[meta_idx] = m_max;
            partial_l[meta_idx] = l_sum;
        }
        device float* od = partial_o + d4;
        od[0] = o_v.x; od[1] = o_v.y; od[2] = o_v.z; od[3] = o_v.w;
    } else {
        device bf16_t* dst = out_bf16 + d4;
        float4 res = o_v * (1.0f / l_sum);
        dst[0] = f32_to_bf16(res.x);
        dst[1] = f32_to_bf16(res.y);
        dst[2] = f32_to_bf16(res.z);
        dst[3] = f32_to_bf16(res.w);
    }
}

template <bool IS_DECODE>
inline void relbias_fa_bf16_generic_core(
    const device bf16_t* q_ptr, const device bf16_t* KCache, const device bf16_t* VCache,
    const device bf16_t* KIn, const device bf16_t* VIn, const device uint* PageTable,
    const device bf16_t* r_ptr, const device bf16_t* PRelT, float sink_t,
    device bf16_t* out_bf16, device float* partial_o, device float* partial_m, device float* partial_l,
    ulong meta_idx, uint q_pos, uint kv_h, uint s_start, uint s_end,
    constant InkRelBiasFaParams& p, uint lane
) {
    float q_reg[8], o_acc[8];
    for (uint j = 0u; j < 8u; ++j) { q_reg[j] = 0.0f; o_acc[j] = 0.0f; }
    uint qs = 0u;
    for (uint d = lane; d < p.head_dim; d += 32u) q_reg[qs++] = bf16_to_f32(q_ptr[d]);

    float m_max = IS_DECODE ? -INFINITY : 0.0f;
    float l_sum = IS_DECODE ? 0.0f : 1.0f;
    ulong kv_tok_stride = ulong(p.n_kv_heads) * p.head_dim;
    ulong kv_h_off = ulong(kv_h) * p.head_dim;

    for (uint kv = s_start; kv < s_end; ++kv) {
        const device bf16_t* k_ptr;
        const device bf16_t* v_ptr;
        if (!fa_resolve_bf16_kv(
                kv, !IS_DECODE, p, KCache, VCache, KIn, VIn, PageTable,
                kv_tok_stride, kv_h_off, k_ptr, v_ptr)) {
            continue;
        }
        float qk = 0.0f;
        uint s = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) qk = fma(q_reg[s++], bf16_to_f32(k_ptr[d]), qk);
        float score = simd_sum(qk) * p.scale
            + fa_relbias_generic(q_pos, kv, p.rel_extent, p.d_rel, r_ptr, PRelT, lane) - sink_t;
        float m_new = max(m_max, score);
        float alpha = (!IS_DECODE || l_sum > 0.0f) ? precise::exp(m_max - m_new) : 0.0f;
        float beta = precise::exp(score - m_new);
        uint vs = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            o_acc[vs] = o_acc[vs] * alpha + bf16_to_f32(v_ptr[d]) * beta;
            vs += 1u;
        }
        l_sum = l_sum * alpha + beta;
        m_max = m_new;
    }

    if (IS_DECODE) {
        if (lane == 0u) {
            partial_m[meta_idx] = m_max;
            partial_l[meta_idx] = l_sum;
        }
        uint ds = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) partial_o[d] = o_acc[ds++];
    } else {
        float inv_l = 1.0f / l_sum;
        uint ds = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) out_bf16[d] = f32_to_bf16(o_acc[ds++] * inv_l);
    }
}

template <bool IS_DECODE>
inline void relbias_fa_q4_core(
    const device bf16_t* q_ptr, const device uchar* KPacked, const device half* KMeta,
    const device uchar* VPacked, const device half* VMeta, const device uint* PageTable,
    const device bf16_t* r_ptr, const device bf16_t* PRelT, float sink_t,
    device bf16_t* out_bf16, device float* partial_o, device float* partial_m, device float* partial_l,
    ulong meta_idx, uint q_pos, uint kv_h, uint s_start, uint s_end,
    constant InkRelBiasFaParams& p, uint lane
) {
    uint D = p.head_dim;
    uint gs = p.group_size;
    float q_reg[8], o_acc[8];
    for (uint j = 0u; j < 8u; ++j) { q_reg[j] = 0.0f; o_acc[j] = 0.0f; }
    uint qs = 0u;
    for (uint d = lane; d < D; d += 32u) q_reg[qs++] = bf16_to_f32(q_ptr[d]);

    float m_max = IS_DECODE ? -INFINITY : 0.0f;
    float l_sum = IS_DECODE ? 0.0f : 1.0f;
    uint half_d = D >> 1u;
    uint meta_stride = (D / gs) * 2u;

    for (uint kv = s_start; kv < s_end; ++kv) {
        uint phys = resolve_kv_phys_slot(kv, p.kv_capacity, p.page_size, p.num_pages, PageTable);
        if (phys >= p.kv_capacity) continue;
        ulong row = ulong(phys) * p.n_kv_heads + kv_h;
        const device uchar* kp = KPacked + row * half_d;
        const device half* km = KMeta + row * meta_stride;

        float qk = 0.0f;
        uint s = 0u;
        for (uint d = lane; d < D; d += 32u) {
            uint g = d / gs;
            uchar byte = kp[d >> 1u];
            uint qv = ((d & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
            qk = fma(q_reg[s++], fma(float(qv), float(km[g * 2u]), float(km[g * 2u + 1u])), qk);
        }
        float score = simd_sum(qk) * p.scale
            + fa_relbias_generic(q_pos, kv, p.rel_extent, p.d_rel, r_ptr, PRelT, lane) - sink_t;

        float m_new = max(m_max, score);
        float alpha = (!IS_DECODE || l_sum > 0.0f) ? precise::exp(m_max - m_new) : 0.0f;
        float beta = precise::exp(score - m_new);

        const device uchar* vp = VPacked + row * half_d;
        const device half* vm = VMeta + row * meta_stride;
        uint vs = 0u;
        for (uint d = lane; d < D; d += 32u) {
            uint g = d / gs;
            uchar byte = vp[d >> 1u];
            uint qv = ((d & 1u) == 0u) ? (byte & 0x0Fu) : ((byte >> 4u) & 0x0Fu);
            o_acc[vs] = o_acc[vs] * alpha + fma(float(qv), float(vm[g * 2u]), float(vm[g * 2u + 1u])) * beta;
            vs += 1u;
        }
        l_sum = l_sum * alpha + beta;
        m_max = m_new;
    }

    if (IS_DECODE) {
        if (lane == 0u) {
            partial_m[meta_idx] = m_max;
            partial_l[meta_idx] = l_sum;
        }
        uint ds = 0u;
        for (uint d = lane; d < D; d += 32u) partial_o[d] = o_acc[ds++];
    } else {
        float inv_l = 1.0f / l_sum;
        uint ds = 0u;
        for (uint d = lane; d < D; d += 32u) out_bf16[d] = f32_to_bf16(o_acc[ds++] * inv_l);
    }
}

// Appends K/V BF16 into either a ring SWA slot (page_size == 0) or paged Full slot (page_size > 0).
// Grid: (n_kv_heads * head_dim, num_tokens, 1)
kernel void inkling2_kv_append_ring_paged_bf16(
    const device bf16_t* KIn [[buffer(0)]],
    const device bf16_t* VIn [[buffer(1)]],
    const device uint* PageTable [[buffer(2)]],
    device bf16_t* KCache [[buffer(3)]],
    device bf16_t* VCache [[buffer(4)]],
    constant InkKvAppendPagedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint elem = gid.x;
    uint t = gid.y;
    uint stride = p.n_kv_heads * p.head_dim;
    if (elem >= stride || t >= p.num_tokens || p.capacity == 0u) return;
    if (p.page_size == 0u && p.num_tokens > p.capacity && t < p.num_tokens - p.capacity) return;

    uint phys_slot = resolve_kv_phys_slot(
        p.start_pos + t, p.capacity, p.page_size, p.num_pages, PageTable
    );
    if (phys_slot >= p.capacity) return;

    ulong src_off = ulong(t) * stride + elem;
    ulong dst_off = ulong(phys_slot) * stride + elem;
    KCache[dst_off] = KIn[src_off];
    VCache[dst_off] = VIn[src_off];
}

// Tiled Prefill fused RelBias + 0-Sink attention (`BQ = 4` queries per TG, Ring SWA & Paged Full).
kernel void inkling2_relbias_fa_prefill_bf16(
    const device bf16_t* Q [[buffer(0)]],
    const device bf16_t* KCache [[buffer(1)]],
    const device bf16_t* VCache [[buffer(2)]],
    const device bf16_t* KIn [[buffer(3)]],
    const device bf16_t* VIn [[buffer(4)]],
    const device uint* PageTable [[buffer(5)]],
    const device bf16_t* R [[buffer(6)]],
    const device bf16_t* PRelT [[buffer(7)]],
    const device float* Sink [[buffer(8)]],
    device bf16_t* Out [[buffer(9)]],
    constant InkRelBiasFaParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qi = tgid.y * 4u + sgitg;
    if (h >= p.n_heads || qi >= p.q_len || p.head_dim == 0u || p.head_dim > 256u
        || p.n_kv_heads == 0u || p.n_heads < p.n_kv_heads || p.kv_capacity == 0u) return;

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.q_offset + qi;
    uint kv_start = (p.swa_window > 0u && q_pos + 1u > p.swa_window) ? (q_pos + 1u - p.swa_window) : 0u;
    uint kv_end = min(p.kv_len, q_pos + 1u);
    ulong qh = ulong(qi) * p.n_heads + h;
    const device bf16_t* q_ptr = Q + qh * p.head_dim;
    const device bf16_t* r_ptr = R + qh * p.d_rel;
    device bf16_t* out_ptr = Out + qh * p.head_dim;

    if (p.head_dim == 128u && p.d_rel <= 32u) {
        relbias_fa_bf16_d128_core<false>(
            q_ptr, KCache, VCache, KIn, VIn, PageTable, r_ptr, PRelT, Sink[qh],
            out_ptr, nullptr, nullptr, nullptr, 0ul, q_pos, kv_h, kv_start, kv_end, p, lane
        );
    } else {
        relbias_fa_bf16_generic_core<false>(
            q_ptr, KCache, VCache, KIn, VIn, PageTable, r_ptr, PRelT, Sink[qh],
            out_ptr, nullptr, nullptr, nullptr, 0ul, q_pos, kv_h, kv_start, kv_end, p, lane
        );
    }
}

// Split-KV Decode fused RelBias attention (q_len == 1, Ring SWA & Paged Full).
kernel void inkling2_relbias_fa_decode_split_bf16(
    const device bf16_t* Q [[buffer(0)]],
    const device bf16_t* KCache [[buffer(1)]],
    const device bf16_t* VCache [[buffer(2)]],
    const device uint* PageTable [[buffer(3)]],
    const device bf16_t* R [[buffer(4)]],
    const device bf16_t* PRelT [[buffer(5)]],
    const device float* Sink [[buffer(6)]],
    device float* PartialO [[buffer(7)]],
    device float* PartialM [[buffer(8)]],
    device float* PartialL [[buffer(9)]],
    constant InkRelBiasFaParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint sp = tgid.y;
    if (h >= p.n_heads || sp >= p.num_splits || p.head_dim == 0u || p.head_dim > 256u
        || p.n_kv_heads == 0u || p.n_heads < p.n_kv_heads || p.kv_capacity == 0u
        || p.num_splits == 0u) return;

    uint s_start, s_end;
    fa_split_range(p.q_offset, p.swa_window, p.kv_len, p.num_splits, sp, s_start, s_end);
    ulong meta_idx = ulong(h) * p.num_splits + sp;
    device float* o_dst = PartialO + meta_idx * p.head_dim;

    if (s_start >= s_end) {
        if (lane == 0u) { PartialM[meta_idx] = -INFINITY; PartialL[meta_idx] = 0.0f; }
        for (uint d = lane; d < p.head_dim; d += 32u) o_dst[d] = 0.0f;
        return;
    }

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    const device bf16_t* q_ptr = Q + ulong(h) * p.head_dim;
    const device bf16_t* r_ptr = R + ulong(h) * p.d_rel;
    if (p.head_dim == 128u && p.d_rel <= 32u) {
        relbias_fa_bf16_d128_core<true>(
            q_ptr, KCache, VCache, nullptr, nullptr, PageTable, r_ptr, PRelT, Sink[h],
            nullptr, o_dst, PartialM, PartialL, meta_idx, p.q_offset, kv_h, s_start, s_end, p, lane
        );
    } else {
        relbias_fa_bf16_generic_core<true>(
            q_ptr, KCache, VCache, nullptr, nullptr, PageTable, r_ptr, PRelT, Sink[h],
            nullptr, o_dst, PartialM, PartialL, meta_idx, p.q_offset, kv_h, s_start, s_end, p, lane
        );
    }
}

// Numerically exact Split-KV reduction incorporating the fixed 0-sink (`m = 0, l = 1`).
kernel void inkling2_relbias_fa_reduce_bf16(
    const device float* PartialO [[buffer(0)]],
    const device float* PartialM [[buffer(1)]],
    const device float* PartialL [[buffer(2)]],
    device bf16_t* Out [[buffer(3)]],
    constant InkFaReduceParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid;
    if (h >= p.n_heads || p.head_dim == 0u || p.head_dim > 256u || p.num_splits == 0u) return;

    float m_tot = 0.0f;
    float l_tot = 1.0f;
    float o_tot[8];
    for (uint j = 0u; j < 8u; ++j) o_tot[j] = 0.0f;

    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        ulong meta_idx = ulong(h) * p.num_splits + sp;
        float l_sp = PartialL[meta_idx];
        if (l_sp <= 0.0f) continue;
        float m_sp = PartialM[meta_idx];
        float m_new = max(m_tot, m_sp);
        float a = precise::exp(m_tot - m_new);
        float b = precise::exp(m_sp - m_new);

        const device float* o_sp = PartialO + meta_idx * p.head_dim;
        uint s = 0u;
        for (uint d = lane; d < p.head_dim; d += 32u) {
            o_tot[s] = o_tot[s] * a + o_sp[d] * b;
            s += 1u;
        }
        l_tot = l_tot * a + l_sp * b;
        m_tot = m_new;
    }

    device bf16_t* dst = Out + ulong(h) * p.head_dim;
    float inv_l = 1.0f / l_tot;
    uint ds = 0u;
    for (uint d = lane; d < p.head_dim; d += 32u) dst[d] = f32_to_bf16(o_tot[ds++] * inv_l);
}

// Fused 4-bit Hadamard-rotated Paged/Ring KV Prefill attention (`QRot = H_D Q`, writes `H_D O`).
kernel void inkling2_relbias_fa_q4_prefill(
    const device bf16_t* QRot [[buffer(0)]],
    const device uchar* KPacked [[buffer(1)]],
    const device half* KMeta [[buffer(2)]],
    const device uchar* VPacked [[buffer(3)]],
    const device half* VMeta [[buffer(4)]],
    const device uint* PageTable [[buffer(5)]],
    const device bf16_t* R [[buffer(6)]],
    const device bf16_t* PRelT [[buffer(7)]],
    const device float* Sink [[buffer(8)]],
    device bf16_t* OutRot [[buffer(9)]],
    constant InkRelBiasFaParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qi = tgid.y * 4u + sgitg;
    uint D = p.head_dim, gs = p.group_size;
    if (h >= p.n_heads || qi >= p.q_len || D < 16u || D > 256u || gs == 0u || (D % gs) != 0u
        || p.n_kv_heads == 0u || p.n_heads < p.n_kv_heads || p.kv_capacity == 0u) return;

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.q_offset + qi;
    uint kv_start = (p.swa_window > 0u && q_pos + 1u > p.swa_window) ? (q_pos + 1u - p.swa_window) : 0u;
    uint kv_end = min(p.kv_len, q_pos + 1u);
    ulong qh = ulong(qi) * p.n_heads + h;
    relbias_fa_q4_core<false>(
        QRot + qh * D, KPacked, KMeta, VPacked, VMeta, PageTable, R + qh * p.d_rel, PRelT,
        Sink[qh], OutRot + qh * D, nullptr, nullptr, nullptr, 0ul,
        q_pos, kv_h, kv_start, kv_end, p, lane
    );
}

// Fused 4-bit Hadamard-rotated Split-KV Decode attention (q_len == 1, shares reduce kernel).
kernel void inkling2_relbias_fa_q4_decode_split(
    const device bf16_t* QRot [[buffer(0)]],
    const device uchar* KPacked [[buffer(1)]],
    const device half* KMeta [[buffer(2)]],
    const device uchar* VPacked [[buffer(3)]],
    const device half* VMeta [[buffer(4)]],
    const device uint* PageTable [[buffer(5)]],
    const device bf16_t* R [[buffer(6)]],
    const device bf16_t* PRelT [[buffer(7)]],
    const device float* Sink [[buffer(8)]],
    device float* PartialO [[buffer(9)]],
    device float* PartialM [[buffer(10)]],
    device float* PartialL [[buffer(11)]],
    constant InkRelBiasFaParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint sp = tgid.y;
    uint D = p.head_dim, gs = p.group_size;
    if (h >= p.n_heads || sp >= p.num_splits || D < 16u || D > 256u || gs == 0u || (D % gs) != 0u
        || p.n_kv_heads == 0u || p.n_heads < p.n_kv_heads || p.kv_capacity == 0u
        || p.num_splits == 0u) return;

    uint s_start, s_end;
    fa_split_range(p.q_offset, p.swa_window, p.kv_len, p.num_splits, sp, s_start, s_end);
    ulong meta_idx = ulong(h) * p.num_splits + sp;
    device float* o_dst = PartialO + meta_idx * D;

    if (s_start >= s_end) {
        if (lane == 0u) { PartialM[meta_idx] = -INFINITY; PartialL[meta_idx] = 0.0f; }
        for (uint d = lane; d < D; d += 32u) o_dst[d] = 0.0f;
        return;
    }

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    relbias_fa_q4_core<true>(
        QRot + ulong(h) * D, KPacked, KMeta, VPacked, VMeta, PageTable, R + ulong(h) * p.d_rel, PRelT,
        Sink[h], nullptr, o_dst, PartialM, PartialL, meta_idx,
        p.q_offset, kv_h, s_start, s_end, p, lane
    );
}

// GQA 3:1 lockstep L1-sharing Split-KV Decode (head_dim == 128, d_rel <= 32, n_heads == 3 * n_kv_heads).
kernel void inkling2_relbias_fa_decode_split_gqa3_bf16(
    const device bf16_t* Q [[buffer(0)]],
    const device bf16_t* KCache [[buffer(1)]],
    const device bf16_t* VCache [[buffer(2)]],
    const device uint* PageTable [[buffer(3)]],
    const device bf16_t* R [[buffer(4)]],
    const device bf16_t* PRelT [[buffer(5)]],
    const device float* Sink [[buffer(6)]],
    device float* PartialO [[buffer(7)]],
    device float* PartialM [[buffer(8)]],
    device float* PartialL [[buffer(9)]],
    constant InkRelBiasFaParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kv_h = tgid.x;
    uint sp = tgid.y;
    if (kv_h >= p.n_kv_heads || sp >= p.num_splits || sgitg >= 3u || p.head_dim != 128u
        || p.d_rel > 32u || p.n_heads != 3u * p.n_kv_heads || p.kv_capacity == 0u
        || p.num_splits == 0u) return;

    uint h = kv_h * 3u + sgitg;
    uint s_start, s_end;
    fa_split_range(p.q_offset, p.swa_window, p.kv_len, p.num_splits, sp, s_start, s_end);
    ulong meta_idx = ulong(h) * p.num_splits + sp;
    device float* o_dst = PartialO + meta_idx * 128ul;

    if (s_start >= s_end) {
        if (lane == 0u) { PartialM[meta_idx] = -INFINITY; PartialL[meta_idx] = 0.0f; }
        device float* od = o_dst + (lane << 2u);
        od[0] = 0.0f; od[1] = 0.0f; od[2] = 0.0f; od[3] = 0.0f;
        return;
    }

    relbias_fa_bf16_d128_core<true>(
        Q + ulong(h) * 128ul, KCache, VCache, nullptr, nullptr, PageTable,
        R + ulong(h) * p.d_rel, PRelT, Sink[h], nullptr, o_dst, PartialM, PartialL, meta_idx,
        p.q_offset, kv_h, s_start, s_end, p, lane
    );
}

// GQA 3:1 lockstep L1-sharing Prefill & MTP Verify (`BQ = 2` queries x 3 GQA heads = 6 simdgroups/TG).
kernel void inkling2_relbias_fa_prefill_gqa3_bf16(
    const device bf16_t* Q [[buffer(0)]],
    const device bf16_t* KCache [[buffer(1)]],
    const device bf16_t* VCache [[buffer(2)]],
    const device bf16_t* KIn [[buffer(3)]],
    const device bf16_t* VIn [[buffer(4)]],
    const device uint* PageTable [[buffer(5)]],
    const device bf16_t* R [[buffer(6)]],
    const device bf16_t* PRelT [[buffer(7)]],
    const device float* Sink [[buffer(8)]],
    device bf16_t* Out [[buffer(9)]],
    constant InkRelBiasFaParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kv_h = tgid.x;
    uint sub_q = sgitg / 3u;
    uint sub_h = sgitg - sub_q * 3u;
    uint qi = tgid.y * 2u + sub_q;
    if (kv_h >= p.n_kv_heads || qi >= p.q_len || sgitg >= 6u || p.head_dim != 128u
        || p.d_rel > 32u || p.n_heads != 3u * p.n_kv_heads || p.kv_capacity == 0u) return;

    uint h = kv_h * 3u + sub_h;
    uint q_pos = p.q_offset + qi;
    uint kv_start = (p.swa_window > 0u && q_pos + 1u > p.swa_window) ? (q_pos + 1u - p.swa_window) : 0u;
    uint kv_end = min(p.kv_len, q_pos + 1u);
    ulong qh = ulong(qi) * p.n_heads + h;
    relbias_fa_bf16_d128_core<false>(
        Q + qh * 128ul, KCache, VCache, KIn, VIn, PageTable, R + qh * p.d_rel, PRelT,
        Sink[qh], Out + qh * 128ul, nullptr, nullptr, nullptr, 0ul,
        q_pos, kv_h, kv_start, kv_end, p, lane
    );
}
