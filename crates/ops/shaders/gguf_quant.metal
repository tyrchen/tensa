// Shared GGUF quantized (Q8_0, Q4_0, Q4_K, Q6_K, IQ4_XS) QMV/QMM/Embedding + 2D Block-FP8
// (128x128) GEMV/GEMM Metal compute kernels for `tensa-ops` (`clade:RFC-176`, `clade:DES-602`).
//
// Portable across Metal 2.4 / 3.1 / 3.2 / 4.0 / 4.1 via `tensa_bf16_compat.h`.

#include "tensa_bf16_compat.h"

struct GgufMatParams {
    uint m_dim;
    uint n_dim;
    uint k_dim;
    uint blocks_per_row;
};

struct GgufEmbedParams {
    uint num_tokens;
    uint vocab_size;
    uint hidden_dim;
    uint blocks_per_row;
};

struct GgufMoeParams {
    uint num_tokens;
    uint top_k;
    uint num_experts;
    uint out_dim;
    uint in_dim;
    uint blocks_per_row;
    uint pad0;
    uint pad1;
};

struct BlockFp8MatParams {
    uint m_dim;
    uint n_dim;
    uint k_dim;
    uint block_n;
    uint block_k;
    uint scale_cols;
    uint pad0;
    uint pad1;
};

constant char kGgufIq4NlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline float gguf_load_f16(device const uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return float(as_type<half>(bits));
}

inline ushort gguf_load_u16(device const uchar* p) {
    return ushort(p[0]) | (ushort(p[1]) << 8);
}

inline float gguf_e4m3_to_f32(uchar b) {
    uint mag = uint(b) & 0x7Fu;
    uint sign = uint(b & 0x80u) << 24;
    uint norm_bits = sign | ((mag + 960u) << 20);
    uint sub_bits = sign | as_type<uint>(float(mag) * 0.001953125f);
    uint bits = (mag < 8u) ? sub_bits : norm_bits;
    bits = (mag == 0x7Fu) ? (sign | 0x7FC00000u) : bits;
    return as_type<float>(bits);
}

inline void gguf_q4_k_scale_min(uint j, device const uchar* sc, thread uchar& d_sc, thread uchar& m_sc) {
    if (j < 4u) {
        d_sc = sc[j] & 63u;
        m_sc = sc[j + 4u] & 63u;
    } else {
        d_sc = (sc[j + 4u] & 0x0Fu) | ((sc[j - 4u] >> 6) << 4);
        m_sc = (sc[j + 4u] >> 4) | ((sc[j] >> 6) << 4);
    }
}

// ============================================================================
// Block dot-product helpers (single input row & 4-row batched)
// ============================================================================

inline float gguf_dot_q8_0_blk(device const uchar* blk, device const bf16_t* a) {
    float d = gguf_load_f16(blk);
    float sum = 0.0f;
    for (uint j = 0; j < 32u; ++j) {
        sum = fma(float(char(blk[2u + j])), bf16_to_f32(a[j]), sum);
    }
    return d * sum;
}

inline float gguf_dot_q4_0_blk(device const uchar* blk, device const bf16_t* a) {
    float d = gguf_load_f16(blk);
    float sum = 0.0f;
    for (uint j = 0; j < 16u; ++j) {
        uchar b = blk[2u + j];
        float lo = float(int(b & 0x0Fu) - 8);
        float hi = float(int(b >> 4) - 8);
        sum = fma(lo, bf16_to_f32(a[j]), sum);
        sum = fma(hi, bf16_to_f32(a[16u + j]), sum);
    }
    return d * sum;
}

inline float gguf_dot_q4_k_blk(device const uchar* blk, device const bf16_t* a) {
    float d = gguf_load_f16(blk);
    float dmin = gguf_load_f16(blk + 2u);
    device const uchar* sc = blk + 4u;
    device const uchar* qs = blk + 16u;
    float acc = 0.0f;
    for (uint chunk = 0; chunk < 4u; ++chunk) {
        uchar sc0, mn0, sc1, mn1;
        gguf_q4_k_scale_min(chunk * 2u, sc, sc0, mn0);
        gguf_q4_k_scale_min(chunk * 2u + 1u, sc, sc1, mn1);
        float d1 = d * float(sc0);
        float m1 = dmin * float(mn0);
        float d2 = d * float(sc1);
        float m2 = dmin * float(mn1);
        device const uchar* q = qs + chunk * 32u;
        device const bf16_t* a0 = a + chunk * 64u;
        device const bf16_t* a1 = a0 + 32u;
        float s_lo = 0.0f, s_hi = 0.0f, a_lo = 0.0f, a_hi = 0.0f;
        for (uint l = 0; l < 32u; ++l) {
            uchar b = q[l];
            float x0 = bf16_to_f32(a0[l]);
            float x1 = bf16_to_f32(a1[l]);
            s_lo = fma(float(b & 0x0Fu), x0, s_lo);
            a_lo += x0;
            s_hi = fma(float(b >> 4), x1, s_hi);
            a_hi += x1;
        }
        acc = fma(d1, s_lo, fma(-m1, a_lo, fma(d2, s_hi, fma(-m2, a_hi, acc))));
    }
    return acc;
}

inline float gguf_dot_q6_k_blk(device const uchar* blk, device const bf16_t* a) {
    device const uchar* ql = blk;
    device const uchar* qh = blk + 128u;
    device const char* scales = reinterpret_cast<device const char*>(blk + 192u);
    float d = gguf_load_f16(blk + 208u);
    float acc = 0.0f;
    for (uint h = 0; h < 2u; ++h) {
        device const uchar* qlp = ql + h * 64u;
        device const uchar* qhp = qh + h * 32u;
        device const char* scp = scales + h * 8u;
        device const bf16_t* ap = a + h * 128u;
        for (uint l = 0; l < 32u; ++l) {
            uint is = l >> 4;
            uchar qhb = qhp[l];
            uchar qlo = qlp[l];
            uchar qhi = qlp[32u + l];
            float q1 = float(int((qlo & 0x0Fu) | ((qhb & 3u) << 4)) - 32);
            float q2 = float(int((qhi & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32);
            float q3 = float(int((qlo >> 4) | (((qhb >> 4) & 3u) << 4)) - 32);
            float q4 = float(int((qhi >> 4) | (((qhb >> 6) & 3u) << 4)) - 32);
            acc = fma(float(scp[is + 0u]) * q1, bf16_to_f32(ap[l + 0u]), acc);
            acc = fma(float(scp[is + 2u]) * q2, bf16_to_f32(ap[l + 32u]), acc);
            acc = fma(float(scp[is + 4u]) * q3, bf16_to_f32(ap[l + 64u]), acc);
            acc = fma(float(scp[is + 6u]) * q4, bf16_to_f32(ap[l + 96u]), acc);
        }
    }
    return d * acc;
}

inline float gguf_dot_iq4_nl_blk(device const uchar* blk, device const bf16_t* a) {
    float d = gguf_load_f16(blk);
    float sum = 0.0f;
    for (uint j = 0; j < 16u; ++j) {
        uchar b = blk[2u + j];
        sum = fma(float(kGgufIq4NlValues[b & 0x0Fu]), bf16_to_f32(a[j]), sum);
        sum = fma(float(kGgufIq4NlValues[b >> 4]), bf16_to_f32(a[16u + j]), sum);
    }
    return d * sum;
}

inline float gguf_dot_q5_k_blk(device const uchar* blk, device const bf16_t* a) {
    float d = gguf_load_f16(blk);
    float dmin = gguf_load_f16(blk + 2u);
    device const uchar* sc = blk + 4u;
    device const uchar* qh = blk + 16u;
    device const uchar* qs = blk + 48u;
    float acc = 0.0f;
    uchar u1 = 1u, u2 = 2u;
    for (uint chunk = 0; chunk < 4u; ++chunk) {
        uchar sc0, mn0, sc1, mn1;
        gguf_q4_k_scale_min(chunk * 2u, sc, sc0, mn0);
        gguf_q4_k_scale_min(chunk * 2u + 1u, sc, sc1, mn1);
        float d1 = d * float(sc0);
        float m1 = dmin * float(mn0);
        float d2 = d * float(sc1);
        float m2 = dmin * float(mn1);
        device const uchar* q = qs + chunk * 32u;
        device const bf16_t* a0 = a + chunk * 64u;
        device const bf16_t* a1 = a0 + 32u;
        float s_lo = 0.0f, s_hi = 0.0f, a_lo = 0.0f, a_hi = 0.0f;
        for (uint l = 0; l < 32u; ++l) {
            uchar b = q[l];
            uchar hb = qh[l];
            float q0 = float((b & 0x0Fu) + ((hb & u1) ? 16u : 0u));
            float q1 = float((b >> 4) + ((hb & u2) ? 16u : 0u));
            float x0 = bf16_to_f32(a0[l]);
            float x1 = bf16_to_f32(a1[l]);
            s_lo = fma(q0, x0, s_lo);
            a_lo += x0;
            s_hi = fma(q1, x1, s_hi);
            a_hi += x1;
        }
        acc = fma(d1, s_lo, fma(-m1, a_lo, fma(d2, s_hi, fma(-m2, a_hi, acc))));
        u1 <<= 2;
        u2 <<= 2;
    }
    return acc;
}

inline void gguf_unpack_q3_k_scales(device const uchar* raw, thread uchar out_sc[16]) {
    uint a0 = uint(raw[0]) | (uint(raw[1]) << 8) | (uint(raw[2]) << 16) | (uint(raw[3]) << 24);
    uint a1 = uint(raw[4]) | (uint(raw[5]) << 8) | (uint(raw[6]) << 16) | (uint(raw[7]) << 24);
    uint tmp = uint(raw[8]) | (uint(raw[9]) << 8) | (uint(raw[10]) << 16) | (uint(raw[11]) << 24);
    uint kmask1 = 0x03030303u;
    uint kmask2 = 0x0F0F0F0Fu;
    uint w0 = (a0 & kmask2) | ((tmp & kmask1) << 4);
    uint w1 = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
    uint w2 = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    uint w3 = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    out_sc[0] = uchar(w0 & 0xFFu); out_sc[1] = uchar((w0 >> 8) & 0xFFu);
    out_sc[2] = uchar((w0 >> 16) & 0xFFu); out_sc[3] = uchar(w0 >> 24);
    out_sc[4] = uchar(w1 & 0xFFu); out_sc[5] = uchar((w1 >> 8) & 0xFFu);
    out_sc[6] = uchar((w1 >> 16) & 0xFFu); out_sc[7] = uchar(w1 >> 24);
    out_sc[8] = uchar(w2 & 0xFFu); out_sc[9] = uchar((w2 >> 8) & 0xFFu);
    out_sc[10] = uchar((w2 >> 16) & 0xFFu); out_sc[11] = uchar(w2 >> 24);
    out_sc[12] = uchar(w3 & 0xFFu); out_sc[13] = uchar((w3 >> 8) & 0xFFu);
    out_sc[14] = uchar((w3 >> 16) & 0xFFu); out_sc[15] = uchar(w3 >> 24);
}

inline float gguf_dot_q3_k_blk(device const uchar* blk, device const bf16_t* a) {
    device const uchar* hmask = blk;
    device const uchar* qs = blk + 32u;
    float d = gguf_load_f16(blk + 108u);
    uchar sc[16];
    gguf_unpack_q3_k_scales(blk + 96u, sc);
    float acc = 0.0f;
    uchar m = 1u;
    uint is = 0u;
    for (uint h = 0; h < 2u; ++h) {
        device const uchar* q = qs + h * 32u;
        device const bf16_t* ah = a + h * 128u;
        for (uint j = 0; j < 4u; ++j) {
            uint shift = j * 2u;
            float dl0 = float(int(sc[is++]) - 32);
            float s0 = 0.0f;
            for (uint l = 0; l < 16u; ++l) {
                int qv = int((q[l] >> shift) & 3u) - ((hmask[l] & m) ? 0 : 4);
                s0 = fma(float(qv), bf16_to_f32(ah[j * 32u + l]), s0);
            }
            float dl1 = float(int(sc[is++]) - 32);
            float s1 = 0.0f;
            for (uint l = 16u; l < 32u; ++l) {
                int qv = int((q[l] >> shift) & 3u) - ((hmask[l] & m) ? 0 : 4);
                s1 = fma(float(qv), bf16_to_f32(ah[j * 32u + l]), s1);
            }
            acc = fma(dl0, s0, fma(dl1, s1, acc));
            m <<= 1;
        }
    }
    return d * acc;
}

inline float gguf_dot_iq4_xs_blk(device const uchar* blk, device const bf16_t* a) {
    float d = gguf_load_f16(blk);
    ushort scales_h = gguf_load_u16(blk + 2u);
    device const uchar* scales_l = blk + 4u;
    device const uchar* qs = blk + 8u;
    float acc = 0.0f;
    for (uint ib = 0; ib < 8u; ++ib) {
        uchar lo = (scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu;
        uchar hi = uchar((scales_h >> (2u * ib)) & 3u);
        float dl = d * float(int(lo | (hi << 4)) - 32);
        device const uchar* q = qs + ib * 16u;
        device const bf16_t* ap = a + ib * 32u;
        float sub = 0.0f;
        for (uint j = 0; j < 16u; ++j) {
            uchar b = q[j];
            sub = fma(float(kGgufIq4NlValues[b & 0x0Fu]), bf16_to_f32(ap[j]), sub);
            sub = fma(float(kGgufIq4NlValues[b >> 4]), bf16_to_f32(ap[16u + j]), sub);
        }
        acc = fma(dl, sub, acc);
    }
    return acc;
}

// ============================================================================
// GGUF QMV (M == 1) & QMM (M >= 1, 4 rows reused per weight load) Kernels
// Grid: QMV = (ceil(N / 4), 1, 1), TG = (128, 1, 1) [4 simdgroups = 4 output rows]
// Grid: QMM = (ceil(N / 4), ceil(M / 4), 1), TG = (128, 1, 1)
// ============================================================================

#define DEFINE_GGUF_MAT_KERNELS(NAME, BLK_SIZE, BLK_BYTES, DOT_FN) \
kernel void gguf_qmv_##NAME##_bf16( \
    device const bf16_t* a [[buffer(0)]], \
    device const uchar* w [[buffer(1)]], \
    device bf16_t* out [[buffer(2)]], \
    constant GgufMatParams& p [[buffer(3)]], \
    uint tg_x [[threadgroup_position_in_grid]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    uint row = tg_x * 4u + simd_id; \
    if (row >= p.n_dim) return; \
    device const uchar* w_row = w + ulong(row) * ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
    float acc = 0.0f; \
    for (uint b = lane; b < p.blocks_per_row; b += 32u) { \
        acc += DOT_FN(w_row + ulong(b) * ulong(BLK_BYTES), a + ulong(b) * ulong(BLK_SIZE)); \
    } \
    acc = simd_sum(acc); \
    if (lane == 0u) { \
        out[row] = f32_to_bf16(acc); \
    } \
} \
kernel void gguf_qmm_##NAME##_bf16( \
    device const bf16_t* a [[buffer(0)]], \
    device const uchar* w [[buffer(1)]], \
    device bf16_t* out [[buffer(2)]], \
    constant GgufMatParams& p [[buffer(3)]], \
    uint2 tg_pos [[threadgroup_position_in_grid]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    uint row = tg_pos.x * 4u + simd_id; \
    uint m0 = tg_pos.y * 4u; \
    if (row >= p.n_dim || m0 >= p.m_dim) return; \
    uint m_cnt = min(4u, p.m_dim - m0); \
    device const uchar* w_row = w + ulong(row) * ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f; \
    ulong k_stride = ulong(p.k_dim); \
    for (uint b = lane; b < p.blocks_per_row; b += 32u) { \
        device const uchar* blk = w_row + ulong(b) * ulong(BLK_BYTES); \
        ulong k_off = ulong(b) * ulong(BLK_SIZE); \
        acc0 += DOT_FN(blk, a + ulong(m0 + 0u) * k_stride + k_off); \
        if (m_cnt > 1u) acc1 += DOT_FN(blk, a + ulong(m0 + 1u) * k_stride + k_off); \
        if (m_cnt > 2u) acc2 += DOT_FN(blk, a + ulong(m0 + 2u) * k_stride + k_off); \
        if (m_cnt > 3u) acc3 += DOT_FN(blk, a + ulong(m0 + 3u) * k_stride + k_off); \
    } \
    acc0 = simd_sum(acc0); \
    if (m_cnt > 1u) acc1 = simd_sum(acc1); \
    if (m_cnt > 2u) acc2 = simd_sum(acc2); \
    if (m_cnt > 3u) acc3 = simd_sum(acc3); \
    if (lane == 0u) { \
        out[ulong(m0 + 0u) * ulong(p.n_dim) + row] = f32_to_bf16(acc0); \
        if (m_cnt > 1u) out[ulong(m0 + 1u) * ulong(p.n_dim) + row] = f32_to_bf16(acc1); \
        if (m_cnt > 2u) out[ulong(m0 + 2u) * ulong(p.n_dim) + row] = f32_to_bf16(acc2); \
        if (m_cnt > 3u) out[ulong(m0 + 3u) * ulong(p.n_dim) + row] = f32_to_bf16(acc3); \
    } \
}

DEFINE_GGUF_MAT_KERNELS(q8_0, 32u, 34u, gguf_dot_q8_0_blk)
DEFINE_GGUF_MAT_KERNELS(q4_0, 32u, 18u, gguf_dot_q4_0_blk)
DEFINE_GGUF_MAT_KERNELS(q3_k, 256u, 110u, gguf_dot_q3_k_blk)
DEFINE_GGUF_MAT_KERNELS(q4_k, 256u, 144u, gguf_dot_q4_k_blk)
DEFINE_GGUF_MAT_KERNELS(q5_k, 256u, 176u, gguf_dot_q5_k_blk)
DEFINE_GGUF_MAT_KERNELS(q6_k, 256u, 210u, gguf_dot_q6_k_blk)
DEFINE_GGUF_MAT_KERNELS(iq4_nl, 32u, 18u, gguf_dot_iq4_nl_blk)
DEFINE_GGUF_MAT_KERNELS(iq4_xs, 256u, 136u, gguf_dot_iq4_xs_blk)

// ============================================================================
// GGUF 3D MoE Top-K Fused Kernels (Gate+Up SwiGLU & Down Weighted Sum)
// ============================================================================

inline float gguf_silu_f32(float x) {
    return (x >= -80.0f) ? (x / (1.0f + exp(-x))) : 0.0f;
}

#define DEFINE_GGUF_MOE_KERNELS(NAME, BLK_SIZE, BLK_BYTES, DOT_FN) \
kernel void gguf_moe_gate_up_swiglu_##NAME##_bf16( \
    device const bf16_t* x [[buffer(0)]], \
    device const uint* expert_ids [[buffer(1)]], \
    device const uchar* w_gate [[buffer(2)]], \
    device const uchar* w_up [[buffer(3)]], \
    device bf16_t* out [[buffer(4)]], \
    constant GgufMoeParams& p [[buffer(5)]], \
    uint2 tg_pos [[threadgroup_position_in_grid]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    uint row = tg_pos.x * 4u + simd_id; \
    uint slot = tg_pos.y; \
    uint total_slots = p.num_tokens * p.top_k; \
    if (row >= p.out_dim || slot >= total_slots) return; \
    uint tok = slot / p.top_k; \
    uint e = expert_ids[slot]; \
    if (e >= p.num_experts) { \
        if (lane == 0u) out[ulong(slot) * ulong(p.out_dim) + row] = f32_to_bf16(0.0f); \
        return; \
    } \
    ulong row_bytes = ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
    ulong exp_bytes = ulong(p.out_dim) * row_bytes; \
    device const uchar* wg = w_gate + ulong(e) * exp_bytes + ulong(row) * row_bytes; \
    device const uchar* wu = w_up + ulong(e) * exp_bytes + ulong(row) * row_bytes; \
    device const bf16_t* a = x + ulong(tok) * ulong(p.in_dim); \
    float acc_g = 0.0f, acc_u = 0.0f; \
    for (uint b = lane; b < p.blocks_per_row; b += 32u) { \
        ulong boff = ulong(b) * ulong(BLK_BYTES); \
        device const bf16_t* ab = a + ulong(b) * ulong(BLK_SIZE); \
        acc_g += DOT_FN(wg + boff, ab); \
        acc_u += DOT_FN(wu + boff, ab); \
    } \
    acc_g = simd_sum(acc_g); \
    acc_u = simd_sum(acc_u); \
    if (lane == 0u) { \
        out[ulong(slot) * ulong(p.out_dim) + row] = f32_to_bf16(gguf_silu_f32(acc_g) * acc_u); \
    } \
} \
kernel void gguf_moe_down_sum_##NAME##_bf16( \
    device const bf16_t* inter [[buffer(0)]], \
    device const uint* expert_ids [[buffer(1)]], \
    device const float* expert_weights [[buffer(2)]], \
    device const uchar* w_down [[buffer(3)]], \
    device bf16_t* out [[buffer(4)]], \
    constant GgufMoeParams& p [[buffer(5)]], \
    uint2 tg_pos [[threadgroup_position_in_grid]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    uint row = tg_pos.x * 4u + simd_id; \
    uint tok = tg_pos.y; \
    if (row >= p.out_dim || tok >= p.num_tokens) return; \
    ulong row_bytes = ulong(p.blocks_per_row) * ulong(BLK_BYTES); \
    ulong exp_bytes = ulong(p.out_dim) * row_bytes; \
    float total = 0.0f; \
    for (uint k = 0; k < p.top_k; ++k) { \
        uint slot = tok * p.top_k + k; \
        uint e = expert_ids[slot]; \
        float wt = expert_weights[slot]; \
        if (e >= p.num_experts || wt == 0.0f) continue; \
        device const uchar* wd = w_down + ulong(e) * exp_bytes + ulong(row) * row_bytes; \
        device const bf16_t* a = inter + ulong(slot) * ulong(p.in_dim); \
        float sub = 0.0f; \
        for (uint b = lane; b < p.blocks_per_row; b += 32u) { \
            sub += DOT_FN(wd + ulong(b) * ulong(BLK_BYTES), a + ulong(b) * ulong(BLK_SIZE)); \
        } \
        total = fma(wt, sub, total); \
    } \
    total = simd_sum(total); \
    if (lane == 0u) { \
        out[ulong(tok) * ulong(p.out_dim) + row] = f32_to_bf16(total); \
    } \
}

DEFINE_GGUF_MOE_KERNELS(q8_0, 32u, 34u, gguf_dot_q8_0_blk)
DEFINE_GGUF_MOE_KERNELS(q4_0, 32u, 18u, gguf_dot_q4_0_blk)
DEFINE_GGUF_MOE_KERNELS(q3_k, 256u, 110u, gguf_dot_q3_k_blk)
DEFINE_GGUF_MOE_KERNELS(q4_k, 256u, 144u, gguf_dot_q4_k_blk)
DEFINE_GGUF_MOE_KERNELS(q5_k, 256u, 176u, gguf_dot_q5_k_blk)
DEFINE_GGUF_MOE_KERNELS(q6_k, 256u, 210u, gguf_dot_q6_k_blk)
DEFINE_GGUF_MOE_KERNELS(iq4_nl, 32u, 18u, gguf_dot_iq4_nl_blk)
DEFINE_GGUF_MOE_KERNELS(iq4_xs, 256u, 136u, gguf_dot_iq4_xs_blk)

// ============================================================================
// GGUF Embedding Lookup Kernels (1 TG per token row, 128 threads)
// ============================================================================

kernel void gguf_embed_q8_0_bf16(
    device const uint* token_ids [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant GgufEmbedParams& p [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg_x >= p.num_tokens) return;
    uint tok = token_ids[tg_x];
    device bf16_t* dst_row = out + ulong(tg_x) * ulong(p.hidden_dim);
    if (tok >= p.vocab_size) {
        for (uint c = tid; c < p.hidden_dim; c += 128u) dst_row[c] = f32_to_bf16(0.0f);
        return;
    }
    device const uchar* w_row = w + ulong(tok) * ulong(p.blocks_per_row) * 34ul;
    for (uint b = tid; b < p.blocks_per_row; b += 128u) {
        device const uchar* blk = w_row + ulong(b) * 34ul;
        float d = gguf_load_f16(blk);
        device bf16_t* dst = dst_row + ulong(b) * 32ul;
        for (uint j = 0; j < 32u; ++j) {
            dst[j] = f32_to_bf16(d * float(char(blk[2u + j])));
        }
    }
}

kernel void gguf_embed_q4_0_bf16(
    device const uint* token_ids [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant GgufEmbedParams& p [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg_x >= p.num_tokens) return;
    uint tok = token_ids[tg_x];
    device bf16_t* dst_row = out + ulong(tg_x) * ulong(p.hidden_dim);
    if (tok >= p.vocab_size) {
        for (uint c = tid; c < p.hidden_dim; c += 128u) dst_row[c] = f32_to_bf16(0.0f);
        return;
    }
    device const uchar* w_row = w + ulong(tok) * ulong(p.blocks_per_row) * 18ul;
    for (uint b = tid; b < p.blocks_per_row; b += 128u) {
        device const uchar* blk = w_row + ulong(b) * 18ul;
        float d = gguf_load_f16(blk);
        device bf16_t* dst = dst_row + ulong(b) * 32ul;
        for (uint j = 0; j < 16u; ++j) {
            uchar byte = blk[2u + j];
            dst[j] = f32_to_bf16(d * float(int(byte & 0x0Fu) - 8));
            dst[16u + j] = f32_to_bf16(d * float(int(byte >> 4) - 8));
        }
    }
}

kernel void gguf_embed_q4_k_bf16(
    device const uint* token_ids [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant GgufEmbedParams& p [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg_x >= p.num_tokens) return;
    uint tok = token_ids[tg_x];
    device bf16_t* dst_row = out + ulong(tg_x) * ulong(p.hidden_dim);
    if (tok >= p.vocab_size) {
        for (uint c = tid; c < p.hidden_dim; c += 128u) dst_row[c] = f32_to_bf16(0.0f);
        return;
    }
    device const uchar* w_row = w + ulong(tok) * ulong(p.blocks_per_row) * 144ul;
    for (uint b = tid; b < p.blocks_per_row; b += 128u) {
        device const uchar* blk = w_row + ulong(b) * 144ul;
        float d = gguf_load_f16(blk);
        float dmin = gguf_load_f16(blk + 2u);
        device const uchar* sc = blk + 4u;
        device const uchar* qs = blk + 16u;
        device bf16_t* dst = dst_row + ulong(b) * 256ul;
        for (uint chunk = 0; chunk < 4u; ++chunk) {
            uchar sc0, mn0, sc1, mn1;
            gguf_q4_k_scale_min(chunk * 2u, sc, sc0, mn0);
            gguf_q4_k_scale_min(chunk * 2u + 1u, sc, sc1, mn1);
            float d1 = d * float(sc0), m1 = dmin * float(mn0);
            float d2 = d * float(sc1), m2 = dmin * float(mn1);
            device const uchar* q = qs + chunk * 32u;
            device bf16_t* out_c = dst + chunk * 64u;
            for (uint l = 0; l < 32u; ++l) {
                uchar byte = q[l];
                out_c[l] = f32_to_bf16(fma(d1, float(byte & 0x0Fu), -m1));
                out_c[32u + l] = f32_to_bf16(fma(d2, float(byte >> 4), -m2));
            }
        }
    }
}

kernel void gguf_embed_q6_k_bf16(
    device const uint* token_ids [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant GgufEmbedParams& p [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg_x >= p.num_tokens) return;
    uint tok = token_ids[tg_x];
    device bf16_t* dst_row = out + ulong(tg_x) * ulong(p.hidden_dim);
    if (tok >= p.vocab_size) {
        for (uint c = tid; c < p.hidden_dim; c += 128u) dst_row[c] = f32_to_bf16(0.0f);
        return;
    }
    device const uchar* w_row = w + ulong(tok) * ulong(p.blocks_per_row) * 210ul;
    for (uint b = tid; b < p.blocks_per_row; b += 128u) {
        device const uchar* blk = w_row + ulong(b) * 210ul;
        device const uchar* ql = blk;
        device const uchar* qh = blk + 128u;
        device const char* scales = reinterpret_cast<device const char*>(blk + 192u);
        float d = gguf_load_f16(blk + 208u);
        device bf16_t* dst = dst_row + ulong(b) * 256ul;
        for (uint h = 0; h < 2u; ++h) {
            device const uchar* qlp = ql + h * 64u;
            device const uchar* qhp = qh + h * 32u;
            device const char* scp = scales + h * 8u;
            device bf16_t* out_h = dst + h * 128u;
            for (uint l = 0; l < 32u; ++l) {
                uint is = l >> 4;
                uchar qhb = qhp[l];
                uchar qlo = qlp[l];
                uchar qhi = qlp[32u + l];
                float q1 = float(int((qlo & 0x0Fu) | ((qhb & 3u) << 4)) - 32);
                float q2 = float(int((qhi & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32);
                float q3 = float(int((qlo >> 4) | (((qhb >> 4) & 3u) << 4)) - 32);
                float q4 = float(int((qhi >> 4) | (((qhb >> 6) & 3u) << 4)) - 32);
                out_h[l + 0u] = f32_to_bf16(d * float(scp[is + 0u]) * q1);
                out_h[l + 32u] = f32_to_bf16(d * float(scp[is + 2u]) * q2);
                out_h[l + 64u] = f32_to_bf16(d * float(scp[is + 4u]) * q3);
                out_h[l + 96u] = f32_to_bf16(d * float(scp[is + 6u]) * q4);
            }
        }
    }
}

kernel void gguf_embed_iq4_xs_bf16(
    device const uint* token_ids [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant GgufEmbedParams& p [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg_x >= p.num_tokens) return;
    uint tok = token_ids[tg_x];
    device bf16_t* dst_row = out + ulong(tg_x) * ulong(p.hidden_dim);
    if (tok >= p.vocab_size) {
        for (uint c = tid; c < p.hidden_dim; c += 128u) dst_row[c] = f32_to_bf16(0.0f);
        return;
    }
    device const uchar* w_row = w + ulong(tok) * ulong(p.blocks_per_row) * 136ul;
    for (uint b = tid; b < p.blocks_per_row; b += 128u) {
        device const uchar* blk = w_row + ulong(b) * 136ul;
        float d = gguf_load_f16(blk);
        ushort scales_h = gguf_load_u16(blk + 2u);
        device const uchar* scales_l = blk + 4u;
        device const uchar* qs = blk + 8u;
        device bf16_t* dst = dst_row + ulong(b) * 256ul;
        for (uint ib = 0; ib < 8u; ++ib) {
            uchar lo = (scales_l[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu;
            uchar hi = uchar((scales_h >> (2u * ib)) & 3u);
            float dl = d * float(int(lo | (hi << 4)) - 32);
            device const uchar* q = qs + ib * 16u;
            device bf16_t* out_b = dst + ib * 32u;
            for (uint j = 0; j < 16u; ++j) {
                uchar byte = q[j];
                out_b[j] = f32_to_bf16(dl * float(kGgufIq4NlValues[byte & 0x0Fu]));
                out_b[16u + j] = f32_to_bf16(dl * float(kGgufIq4NlValues[byte >> 4]));
            }
        }
    }
}

kernel void gguf_embed_iq4_nl_bf16(
    device const uint* token_ids [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant GgufEmbedParams& p [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg_x >= p.num_tokens) return;
    uint tok = token_ids[tg_x];
    device bf16_t* dst_row = out + ulong(tg_x) * ulong(p.hidden_dim);
    if (tok >= p.vocab_size) {
        for (uint c = tid; c < p.hidden_dim; c += 128u) dst_row[c] = f32_to_bf16(0.0f);
        return;
    }
    device const uchar* w_row = w + ulong(tok) * ulong(p.blocks_per_row) * 18ul;
    for (uint b = tid; b < p.blocks_per_row; b += 128u) {
        device const uchar* blk = w_row + ulong(b) * 18ul;
        float d = gguf_load_f16(blk);
        device bf16_t* dst = dst_row + ulong(b) * 32ul;
        for (uint j = 0; j < 16u; ++j) {
            uchar byte = blk[2u + j];
            dst[j] = f32_to_bf16(d * float(kGgufIq4NlValues[byte & 0x0Fu]));
            dst[16u + j] = f32_to_bf16(d * float(kGgufIq4NlValues[byte >> 4]));
        }
    }
}

kernel void gguf_embed_q5_k_bf16(
    device const uint* token_ids [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant GgufEmbedParams& p [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg_x >= p.num_tokens) return;
    uint tok = token_ids[tg_x];
    device bf16_t* dst_row = out + ulong(tg_x) * ulong(p.hidden_dim);
    if (tok >= p.vocab_size) {
        for (uint c = tid; c < p.hidden_dim; c += 128u) dst_row[c] = f32_to_bf16(0.0f);
        return;
    }
    device const uchar* w_row = w + ulong(tok) * ulong(p.blocks_per_row) * 176ul;
    for (uint b = tid; b < p.blocks_per_row; b += 128u) {
        device const uchar* blk = w_row + ulong(b) * 176ul;
        float d = gguf_load_f16(blk);
        float dmin = gguf_load_f16(blk + 2u);
        device const uchar* sc = blk + 4u;
        device const uchar* qh = blk + 16u;
        device const uchar* qs = blk + 48u;
        device bf16_t* dst = dst_row + ulong(b) * 256ul;
        uchar u1 = 1u, u2 = 2u;
        for (uint chunk = 0; chunk < 4u; ++chunk) {
            uchar sc0, mn0, sc1, mn1;
            gguf_q4_k_scale_min(chunk * 2u, sc, sc0, mn0);
            gguf_q4_k_scale_min(chunk * 2u + 1u, sc, sc1, mn1);
            float d1 = d * float(sc0), m1 = dmin * float(mn0);
            float d2 = d * float(sc1), m2 = dmin * float(mn1);
            device const uchar* q = qs + chunk * 32u;
            device bf16_t* out_c = dst + chunk * 64u;
            for (uint l = 0; l < 32u; ++l) {
                uchar byte = q[l];
                uchar hb = qh[l];
                float q0 = float((byte & 0x0Fu) + ((hb & u1) ? 16u : 0u));
                float q1 = float((byte >> 4) + ((hb & u2) ? 16u : 0u));
                out_c[l] = f32_to_bf16(fma(d1, q0, -m1));
                out_c[32u + l] = f32_to_bf16(fma(d2, q1, -m2));
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

kernel void gguf_embed_q3_k_bf16(
    device const uint* token_ids [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant GgufEmbedParams& p [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg_x >= p.num_tokens) return;
    uint tok = token_ids[tg_x];
    device bf16_t* dst_row = out + ulong(tg_x) * ulong(p.hidden_dim);
    if (tok >= p.vocab_size) {
        for (uint c = tid; c < p.hidden_dim; c += 128u) dst_row[c] = f32_to_bf16(0.0f);
        return;
    }
    device const uchar* w_row = w + ulong(tok) * ulong(p.blocks_per_row) * 110ul;
    for (uint b = tid; b < p.blocks_per_row; b += 128u) {
        device const uchar* blk = w_row + ulong(b) * 110ul;
        device const uchar* hmask = blk;
        device const uchar* qs = blk + 32u;
        float d = gguf_load_f16(blk + 108u);
        uchar sc[16];
        gguf_unpack_q3_k_scales(blk + 96u, sc);
        device bf16_t* dst = dst_row + ulong(b) * 256ul;
        uchar m = 1u;
        uint is = 0u;
        for (uint h = 0; h < 2u; ++h) {
            device const uchar* q = qs + h * 32u;
            device bf16_t* out_h = dst + h * 128u;
            for (uint j = 0; j < 4u; ++j) {
                uint shift = j * 2u;
                float dl0 = d * float(int(sc[is++]) - 32);
                for (uint l = 0; l < 16u; ++l) {
                    int qv = int((q[l] >> shift) & 3u) - ((hmask[l] & m) ? 0 : 4);
                    out_h[j * 32u + l] = f32_to_bf16(dl0 * float(qv));
                }
                float dl1 = d * float(int(sc[is++]) - 32);
                for (uint l = 16u; l < 32u; ++l) {
                    int qv = int((q[l] >> shift) & 3u) - ((hmask[l] & m) ? 0 : 4);
                    out_h[j * 32u + l] = f32_to_bf16(dl1 * float(qv));
                }
                m <<= 1;
            }
        }
    }
}

// ============================================================================
// 2D Block-FP8 (e.g. 128x128) Fused GEMV & GEMM -> BF16
// ============================================================================

kernel void block_fp8_gemv_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const uchar* w_fp8 [[buffer(1)]],
    device const float* scale_inv [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant BlockFp8MatParams& p [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_x * 4u + simd_id;
    if (row >= p.n_dim) return;
    uint scale_row = row / p.block_n;
    device const uchar* w_row = w_fp8 + ulong(row) * ulong(p.k_dim);
    device const float* s_row = scale_inv + ulong(scale_row) * ulong(p.scale_cols);
    float acc = 0.0f;
    for (uint bc = 0; bc < p.scale_cols; ++bc) {
        uint c0 = bc * p.block_k;
        uint c1 = min(c0 + p.block_k, p.k_dim);
        float tile_sum = 0.0f;
        for (uint c = c0 + lane; c < c1; c += 32u) {
            tile_sum = fma(gguf_e4m3_to_f32(w_row[c]), bf16_to_f32(a[c]), tile_sum);
        }
        acc = fma(tile_sum, s_row[bc], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        out[row] = f32_to_bf16(acc);
    }
}

kernel void block_fp8_gemm_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const uchar* w_fp8 [[buffer(1)]],
    device const float* scale_inv [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    constant BlockFp8MatParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_pos.x * 4u + simd_id;
    uint m0 = tg_pos.y * 4u;
    if (row >= p.n_dim || m0 >= p.m_dim) return;
    uint m_cnt = min(4u, p.m_dim - m0);
    uint scale_row = row / p.block_n;
    device const uchar* w_row = w_fp8 + ulong(row) * ulong(p.k_dim);
    device const float* s_row = scale_inv + ulong(scale_row) * ulong(p.scale_cols);
    ulong k_stride = ulong(p.k_dim);
    device const bf16_t* a0 = a + ulong(m0 + 0u) * k_stride;
    device const bf16_t* a1 = a + ulong(m0 + 1u) * k_stride;
    device const bf16_t* a2 = a + ulong(m0 + 2u) * k_stride;
    device const bf16_t* a3 = a + ulong(m0 + 3u) * k_stride;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint bc = 0; bc < p.scale_cols; ++bc) {
        uint c0 = bc * p.block_k;
        uint c1 = min(c0 + p.block_k, p.k_dim);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (uint c = c0 + lane; c < c1; c += 32u) {
            float wv = gguf_e4m3_to_f32(w_row[c]);
            t0 = fma(wv, bf16_to_f32(a0[c]), t0);
            if (m_cnt > 1u) t1 = fma(wv, bf16_to_f32(a1[c]), t1);
            if (m_cnt > 2u) t2 = fma(wv, bf16_to_f32(a2[c]), t2);
            if (m_cnt > 3u) t3 = fma(wv, bf16_to_f32(a3[c]), t3);
        }
        float sc = s_row[bc];
        acc0 = fma(t0, sc, acc0);
        if (m_cnt > 1u) acc1 = fma(t1, sc, acc1);
        if (m_cnt > 2u) acc2 = fma(t2, sc, acc2);
        if (m_cnt > 3u) acc3 = fma(t3, sc, acc3);
    }
    acc0 = simd_sum(acc0);
    if (m_cnt > 1u) acc1 = simd_sum(acc1);
    if (m_cnt > 2u) acc2 = simd_sum(acc2);
    if (m_cnt > 3u) acc3 = simd_sum(acc3);
    if (lane == 0u) {
        out[ulong(m0 + 0u) * ulong(p.n_dim) + row] = f32_to_bf16(acc0);
        if (m_cnt > 1u) out[ulong(m0 + 1u) * ulong(p.n_dim) + row] = f32_to_bf16(acc1);
        if (m_cnt > 2u) out[ulong(m0 + 2u) * ulong(p.n_dim) + row] = f32_to_bf16(acc2);
        if (m_cnt > 3u) out[ulong(m0 + 3u) * ulong(p.n_dim) + row] = f32_to_bf16(acc3);
    }
}
