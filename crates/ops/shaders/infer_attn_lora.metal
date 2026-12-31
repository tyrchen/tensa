// Generic inference attention, norm, RoPE, SwiGLU, LoRA, sparse logit biasing, and argmax+LSE
// compute kernels (FP16 & BF16 activations, FP32 accumulation) for `tensa-ops` (`clade:DES-509`).
//
// Compiles cleanly on Metal 2.4, Metal 3.1, Metal 4.0, and iOS Metal 3.1.

#include "infer_act_compat.h"

struct InferNormParams {
    uint M;
    uint D;
    float eps;
};

struct InferQkRopeParams {
    uint M;
    uint n_heads;
    uint n_kv;
    uint head_dim;
    float eps;
    float rope_theta;
    uint has_qk_norm;
};

struct InferPagedAttnParams {
    uint M;
    uint n_heads;
    uint n_kv;
    uint head_dim;
    uint max_seq_stride;
    float scale;
};

struct InferCausalAttnParams {
    uint M;
    uint start_pos;
    uint n_heads;
    uint n_kv;
    uint head_dim;
    float scale;
};

struct InferSwiGluParams {
    uint M;
    uint inter;
};

struct InferLoraDownParams {
    uint M;
    uint R;
    uint K;
    float scale;
};

struct InferLoraUpAddParams {
    uint M;
    uint N;
    uint R;
    uint out_row_stride;
    uint col_offset;
    uint col_stride;
};

struct InferSparseBiasEntry {
    uint row;
    uint col;
    float bias;
};

struct InferSparseBiasParams {
    uint count;
    uint vocab_size;
};

struct InferArgmaxParams {
    uint M;
    uint N;
    uint num_blocks;
};

struct InferSampleTopKParams {
    uint N;
    uint top_k;
    float inv_temperature;
    uint seed_lo;
    uint seed_hi;
    uint pad0;
};

struct InferSampleCodec0Params {
    uint n_acoustic;
    uint top_k;
    float inv_temperature;
    float top_p;
    float repetition_penalty;
    uint seed_lo;
    uint seed_hi;
    uint has_seen_mask;
};

// ---------------------------------------------------------------------------
// 1. Zero-Barrier Single-Simdgroup RMSNorm (32 threads/row)
// ---------------------------------------------------------------------------

template <typename ActT>
inline void infer_rms_norm_impl(
    const device ActT* x,
    const device ActT* w,
    device ActT* y,
    constant InferNormParams& p,
    uint tg_id,
    uint lane
) {
    uint m = tg_id;
    if (m >= p.M) {
        return;
    }
    const device ActT* x_row = x + size_t(m) * size_t(p.D);
    device ActT* y_row = y + size_t(m) * size_t(p.D);
    uint d4 = p.D >> 2;
    uint d_vec_end = d4 << 2;

    float sum_sq = 0.0f;
    for (uint i = lane; i < d4; i += 32u) {
        float4 v = infer_actx4_to_f32x4(x_row + (i << 2));
        sum_sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sum_sq))));
    }
    for (uint i = d_vec_end + lane; i < p.D; i += 32u) {
        float v = infer_act_to_f32(x_row[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.D) + p.eps);

    for (uint i = lane; i < d4; i += 32u) {
        uint off = i << 2;
        float4 v = infer_actx4_to_f32x4(x_row + off);
        float4 wi = infer_actx4_to_f32x4(w + off);
        infer_store_actx4(y_row + off, v * inv_rms * wi);
    }
    for (uint i = d_vec_end + lane; i < p.D; i += 32u) {
        float v = infer_act_to_f32(x_row[i]);
        float wi = infer_act_to_f32(w[i]);
        y_row[i] = infer_f32_to_act<ActT>(v * inv_rms * wi);
    }
}

#define DEFINE_INFER_RMS_NORM(SUFFIX, ACT_T)                                   \
    kernel void infer_rms_norm_##SUFFIX(                                       \
        const device ACT_T* x [[buffer(0)]],                                   \
        const device ACT_T* w [[buffer(1)]],                                   \
        device ACT_T* y [[buffer(2)]],                                         \
        constant InferNormParams& p [[buffer(3)]],                             \
        uint tg_id [[threadgroup_position_in_grid]],                           \
        uint lane [[thread_index_in_simdgroup]]                                \
    ) {                                                                        \
        infer_rms_norm_impl<ACT_T>(x, w, y, p, tg_id, lane);                   \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_INFER_RMS_NORM(f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_INFER_RMS_NORM(bf16, bf16_t)
#endif

// ---------------------------------------------------------------------------
// 2. Fused QK-Norm + Neox RoPE + In-Place KV Pool Scatter
//    Grid: (n_heads + n_kv, M, 1) threadgroups, `head_dim/2` threads/TG (up to 128 -> head_dim<=256)
// ---------------------------------------------------------------------------

template <typename ActT>
inline void infer_qk_norm_rope_scatter_kv_impl(
    const device ActT* qkv,
    const device ActT* q_norm_w,
    const device ActT* k_norm_w,
    const device uint* rope_offsets,
    const device uint* write_slots,
    device ActT* q_out,
    device ActT* k_pool,
    device ActT* v_pool,
    constant InferQkRopeParams& p,
    uint2 tg_id,
    uint tid,
    uint lane,
    uint sg,
    threadgroup float (&sg_sq)[4]
) {
    uint h_idx = tg_id.x;
    uint m = tg_id.y;
    uint half_d = p.head_dim >> 1;
    if (m >= p.M || h_idx >= (p.n_heads + p.n_kv) || tid >= half_d) {
        return;
    }

    uint q_dim = p.n_heads * p.head_dim;
    uint kv_dim = p.n_kv * p.head_dim;
    uint qkv_stride = q_dim + 2u * kv_dim;
    const device ActT* row = qkv + size_t(m) * size_t(qkv_stride);

    bool is_q = (h_idx < p.n_heads);
    uint local_h = is_q ? h_idx : (h_idx - p.n_heads);
    const device ActT* src = is_q
        ? (row + size_t(local_h) * size_t(p.head_dim))
        : (row + size_t(q_dim) + size_t(local_h) * size_t(p.head_dim));
    const device ActT* norm_w = is_q ? q_norm_w : k_norm_w;

    float v0 = infer_act_to_f32(src[tid]);
    float v1 = infer_act_to_f32(src[tid + half_d]);
    float n0 = v0;
    float n1 = v1;
    if (p.has_qk_norm != 0u) {
        float sq = simd_sum(fma(v0, v0, v1 * v1));
        if (lane == 0u) {
            sg_sq[sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_sg = (half_d + 31u) >> 5;
        float total_sq = 0.0f;
        for (uint s = 0; s < n_sg; ++s) {
            total_sq += sg_sq[s];
        }
        float inv_rms = rsqrt(total_sq / float(p.head_dim) + p.eps);

        n0 = v0 * inv_rms * infer_act_to_f32(norm_w[tid]);
        n1 = v1 * inv_rms * infer_act_to_f32(norm_w[tid + half_d]);
    }

    float pos = float(rope_offsets[m]);
    float freq_exp = -2.0f * float(tid) / float(p.head_dim);
    float angle = pos * pow(p.rope_theta, freq_exp);
    float c = cos(angle);
    float s = sin(angle);
    float r0 = n0 * c - n1 * s;
    float r1 = n1 * c + n0 * s;

    if (is_q) {
        device ActT* dst =
            q_out + (size_t(m) * size_t(p.n_heads) + size_t(local_h)) * size_t(p.head_dim);
        dst[tid] = infer_f32_to_act<ActT>(r0);
        dst[tid + half_d] = infer_f32_to_act<ActT>(r1);
    } else {
        uint slot = write_slots[m];
        size_t kv_off = (size_t(slot) * size_t(p.n_kv) + size_t(local_h)) * size_t(p.head_dim);
        k_pool[kv_off + tid] = infer_f32_to_act<ActT>(r0);
        k_pool[kv_off + tid + half_d] = infer_f32_to_act<ActT>(r1);
        const device ActT* v_src =
            row + size_t(q_dim + kv_dim) + size_t(local_h) * size_t(p.head_dim);
        v_pool[kv_off + tid] = v_src[tid];
        v_pool[kv_off + tid + half_d] = v_src[tid + half_d];
    }
}

#define DEFINE_INFER_QK_ROPE(SUFFIX, ACT_T)                                    \
    kernel void infer_qk_norm_rope_scatter_kv_##SUFFIX(                        \
        const device ACT_T* qkv [[buffer(0)]],                                 \
        const device ACT_T* q_norm_w [[buffer(1)]],                            \
        const device ACT_T* k_norm_w [[buffer(2)]],                            \
        const device uint* rope_offsets [[buffer(3)]],                         \
        const device uint* write_slots [[buffer(4)]],                          \
        device ACT_T* q_out [[buffer(5)]],                                     \
        device ACT_T* k_pool [[buffer(6)]],                                    \
        device ACT_T* v_pool [[buffer(7)]],                                    \
        constant InferQkRopeParams& p [[buffer(8)]],                           \
        uint2 tg_id [[threadgroup_position_in_grid]],                          \
        uint tid [[thread_index_in_threadgroup]],                              \
        uint lane [[thread_index_in_simdgroup]],                               \
        uint sg [[simdgroup_index_in_threadgroup]]                             \
    ) {                                                                        \
        threadgroup float sg_sq[4];                                            \
        infer_qk_norm_rope_scatter_kv_impl<ACT_T>(                             \
            qkv, q_norm_w, k_norm_w, rope_offsets, write_slots,                \
            q_out, k_pool, v_pool, p, tg_id, tid, lane, sg, sg_sq              \
        );                                                                     \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_INFER_QK_ROPE(f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_INFER_QK_ROPE(bf16, bf16_t)
#endif

// ---------------------------------------------------------------------------
// 3. Zero-Copy Tree-Indexed Paged GQA Attention (Online FP32 Softmax, 1 SG/head)
//    Grid: (n_heads, M, 1) threadgroups, 32 threads/TG (each lane owns 4 dims, head_dim <= 128).
// ---------------------------------------------------------------------------

template <typename ActT>
inline void infer_paged_gqa_attn_impl(
    const device ActT* q,
    const device ActT* k_pool,
    const device ActT* v_pool,
    const device uint* slot_tables,
    const device uint* seq_lens,
    device ActT* out,
    constant InferPagedAttnParams& p,
    uint2 tg_id,
    uint lane
) {
    uint qh = tg_id.x;
    uint m = tg_id.y;
    if (qh >= p.n_heads || m >= p.M) {
        return;
    }

    uint gqa_ratio = p.n_heads / p.n_kv;
    uint kvh = qh / gqa_ratio;
    uint seq_len = seq_lens[m];
    uint d0 = lane * 4u;
    bool active_lane = (d0 < p.head_dim);

    float4 qv = float4(0.0f);
    if (active_lane) {
        qv = infer_actx4_to_f32x4(
            q + (size_t(m) * size_t(p.n_heads) + size_t(qh)) * size_t(p.head_dim) + d0
        );
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 ov = float4(0.0f);

    const device uint* slots = slot_tables + size_t(m) * size_t(p.max_seq_stride);
    for (uint t = 0; t < seq_len; ++t) {
        uint slot = slots[t];
        float part = 0.0f;
        float4 vv = float4(0.0f);
        if (active_lane) {
            size_t kv_base =
                (size_t(slot) * size_t(p.n_kv) + size_t(kvh)) * size_t(p.head_dim) + d0;
            float4 kv = infer_actx4_to_f32x4(k_pool + kv_base);
            part = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w)));
            vv = infer_actx4_to_f32x4(v_pool + kv_base);
        }
        float score = simd_sum(part) * p.scale;

        float new_max = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_max);
        float beta = exp(score - new_max);
        l_sum = l_sum * alpha + beta;
        m_max = new_max;

        if (active_lane) {
            ov = fma(ov, float4(alpha), vv * beta);
        }
    }

    if (active_lane) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        infer_store_actx4(
            out + (size_t(m) * size_t(p.n_heads) + size_t(qh)) * size_t(p.head_dim) + d0,
            ov * inv_l
        );
    }
}

#define DEFINE_INFER_PAGED_ATTN(SUFFIX, ACT_T)                                 \
    kernel void infer_paged_gqa_attn_##SUFFIX(                                 \
        const device ACT_T* q [[buffer(0)]],                                   \
        const device ACT_T* k_pool [[buffer(1)]],                              \
        const device ACT_T* v_pool [[buffer(2)]],                              \
        const device uint* slot_tables [[buffer(3)]],                          \
        const device uint* seq_lens [[buffer(4)]],                             \
        device ACT_T* out [[buffer(5)]],                                       \
        constant InferPagedAttnParams& p [[buffer(6)]],                        \
        uint2 tg_id [[threadgroup_position_in_grid]],                          \
        uint lane [[thread_index_in_simdgroup]]                                \
    ) {                                                                        \
        infer_paged_gqa_attn_impl<ACT_T>(                                      \
            q, k_pool, v_pool, slot_tables, seq_lens, out, p, tg_id, lane      \
        );                                                                     \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_INFER_PAGED_ATTN(f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_INFER_PAGED_ATTN(bf16, bf16_t)
#endif

// ---------------------------------------------------------------------------
// 4. 4-Simdgroup Split-KV Contiguous Causal GQA Attention (`FlashDecoding`)
//    Grid: (n_heads, M, 1) threadgroups, 128 threads/TG (4 simdgroups x 32 lanes).
// ---------------------------------------------------------------------------

template <typename ActT>
inline void infer_causal_gqa_attn_impl(
    const device ActT* q,
    const device ActT* k_pool,
    const device ActT* v_pool,
    device ActT* out,
    constant InferCausalAttnParams& p,
    uint2 tg_id,
    uint lane,
    uint sg,
    threadgroup float (&sg_m)[4],
    threadgroup float (&sg_l)[4],
    threadgroup float4 (&sg_o)[4][32]
) {
    uint qh = tg_id.x;
    uint m = tg_id.y;
    if (qh >= p.n_heads || m >= p.M) {
        return;
    }

    uint gqa_ratio = p.n_heads / p.n_kv;
    uint kvh = qh / gqa_ratio;
    uint seq_len = p.start_pos + m + 1u;
    uint d0 = lane * 4u;
    bool active_lane = (d0 < p.head_dim);

    float4 qv = float4(0.0f);
    if (active_lane) {
        qv = infer_actx4_to_f32x4(
            q + (size_t(m) * size_t(p.n_heads) + size_t(qh)) * size_t(p.head_dim) + d0
        );
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 ov = float4(0.0f);

    size_t kv_stride = size_t(p.n_kv) * size_t(p.head_dim);
    size_t kv_head_off = size_t(kvh) * size_t(p.head_dim) + size_t(d0);

    for (uint t = sg; t < seq_len; t += 4u) {
        float part = 0.0f;
        float4 vv = float4(0.0f);
        if (active_lane) {
            size_t kv_base = size_t(t) * kv_stride + kv_head_off;
            float4 kv = infer_actx4_to_f32x4(k_pool + kv_base);
            part = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, qv.w * kv.w)));
            vv = infer_actx4_to_f32x4(v_pool + kv_base);
        }
        float score = simd_sum(part) * p.scale;

        float new_max = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_max);
        float beta = exp(score - new_max);
        l_sum = l_sum * alpha + beta;
        m_max = new_max;

        if (active_lane) {
            ov = fma(ov, float4(alpha), vv * beta);
        }
    }

    if (lane == 0u) {
        sg_m[sg] = m_max;
        sg_l[sg] = l_sum;
    }
    sg_o[sg][lane] = ov;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && active_lane) {
        float g_max = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        float w0 = (sg_m[0] == -INFINITY) ? 0.0f : exp(sg_m[0] - g_max);
        float w1 = (sg_m[1] == -INFINITY) ? 0.0f : exp(sg_m[1] - g_max);
        float w2 = (sg_m[2] == -INFINITY) ? 0.0f : exp(sg_m[2] - g_max);
        float w3 = (sg_m[3] == -INFINITY) ? 0.0f : exp(sg_m[3] - g_max);
        float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

        float4 combined = (w0 * sg_o[0][lane] + w1 * sg_o[1][lane]
                         + w2 * sg_o[2][lane] + w3 * sg_o[3][lane]) * inv_l;
        infer_store_actx4(
            out + (size_t(m) * size_t(p.n_heads) + size_t(qh)) * size_t(p.head_dim) + d0,
            combined
        );
    }
}

#define DEFINE_INFER_CAUSAL_ATTN(SUFFIX, ACT_T)                                \
    kernel void infer_causal_gqa_attn_##SUFFIX(                                \
        const device ACT_T* q [[buffer(0)]],                                   \
        const device ACT_T* k_pool [[buffer(1)]],                              \
        const device ACT_T* v_pool [[buffer(2)]],                              \
        device ACT_T* out [[buffer(3)]],                                       \
        constant InferCausalAttnParams& p [[buffer(4)]],                       \
        uint2 tg_id [[threadgroup_position_in_grid]],                          \
        uint lane [[thread_index_in_simdgroup]],                               \
        uint sg [[simdgroup_index_in_threadgroup]]                             \
    ) {                                                                        \
        threadgroup float sg_m[4];                                             \
        threadgroup float sg_l[4];                                             \
        threadgroup float4 sg_o[4][32];                                        \
        infer_causal_gqa_attn_impl<ACT_T>(                                     \
            q, k_pool, v_pool, out, p, tg_id, lane, sg, sg_m, sg_l, sg_o       \
        );                                                                     \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_INFER_CAUSAL_ATTN(f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_INFER_CAUSAL_ATTN(bf16, bf16_t)
#endif

// ---------------------------------------------------------------------------
// 5. Residual Add, Copy, and SwiGLU (Split & Interleaved)
// ---------------------------------------------------------------------------

#define DEFINE_INFER_ELEM_AND_SWIGLU(SUFFIX, ACT_T)                            \
    kernel void infer_residual_add_##SUFFIX(                                   \
        device ACT_T* x [[buffer(0)]],                                         \
        const device ACT_T* delta [[buffer(1)]],                               \
        constant uint& count [[buffer(2)]],                                    \
        uint gid [[thread_position_in_grid]]                                   \
    ) {                                                                        \
        if (gid < count) {                                                     \
            x[gid] = infer_f32_to_act<ACT_T>(                                  \
                infer_act_to_f32(x[gid]) + infer_act_to_f32(delta[gid])        \
            );                                                                 \
        }                                                                      \
    }                                                                          \
    kernel void infer_copy_##SUFFIX(                                           \
        const device ACT_T* src [[buffer(0)]],                                 \
        device ACT_T* dst [[buffer(1)]],                                       \
        constant uint& count [[buffer(2)]],                                    \
        uint gid [[thread_position_in_grid]]                                   \
    ) {                                                                        \
        if (gid < count) {                                                     \
            dst[gid] = src[gid];                                               \
        }                                                                      \
    }                                                                          \
    kernel void infer_swiglu_split_##SUFFIX(                                   \
        const device ACT_T* gate_up [[buffer(0)]],                             \
        device ACT_T* out [[buffer(1)]],                                       \
        constant InferSwiGluParams& p [[buffer(2)]],                           \
        uint2 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        uint i = gid.x;                                                        \
        uint m = gid.y;                                                        \
        if (i >= p.inter || m >= p.M) return;                                  \
        size_t row_off = size_t(m) * size_t(p.inter * 2u);                     \
        float g = infer_act_to_f32(gate_up[row_off + i]);                      \
        float u = infer_act_to_f32(gate_up[row_off + p.inter + i]);            \
        out[size_t(m) * size_t(p.inter) + i] =                                 \
            infer_f32_to_act<ACT_T>(infer_silu_f32(g) * u);                    \
    }                                                                          \
    kernel void infer_swiglu_interleaved_##SUFFIX(                             \
        const device ACT_T* gate_up_interleaved [[buffer(0)]],                 \
        device ACT_T* out [[buffer(1)]],                                       \
        constant InferSwiGluParams& p [[buffer(2)]],                           \
        uint2 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        uint i = gid.x;                                                        \
        uint m = gid.y;                                                        \
        if (i >= p.inter || m >= p.M) return;                                  \
        size_t row_off = size_t(m) * size_t(p.inter * 2u);                     \
        float g = infer_act_to_f32(gate_up_interleaved[row_off + i * 2u]);     \
        float u = infer_act_to_f32(gate_up_interleaved[row_off + i * 2u + 1u]);\
        out[size_t(m) * size_t(p.inter) + i] =                                 \
            infer_f32_to_act<ACT_T>(infer_silu_f32(g) * u);                    \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_INFER_ELEM_AND_SWIGLU(f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_INFER_ELEM_AND_SWIGLU(bf16, bf16_t)
#endif

// ---------------------------------------------------------------------------
// 6. Low-Rank LoRA (`low[m, r] = scale * dot(x[m], A[r])`, `y += low @ B^T`)
// ---------------------------------------------------------------------------

template <typename ActT>
inline void infer_lora_down_impl(
    const device ActT* x,
    const device ActT* a_mat,
    device float* low,
    constant InferLoraDownParams& p,
    uint2 tg_id,
    uint lane
) {
    uint r = tg_id.x;
    uint m = tg_id.y;
    if (r >= p.R || m >= p.M) {
        return;
    }
    const device ActT* x_row = x + size_t(m) * size_t(p.K);
    const device ActT* a_row = a_mat + size_t(r) * size_t(p.K);
    uint k4 = p.K >> 2;
    uint k_vec_end = k4 << 2;

    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        uint off = i << 2;
        float4 xv = infer_actx4_to_f32x4(x_row + off);
        float4 av = infer_actx4_to_f32x4(a_row + off);
        acc = fma(xv.x, av.x, fma(xv.y, av.y, fma(xv.z, av.z, fma(xv.w, av.w, acc))));
    }
    for (uint i = k_vec_end + lane; i < p.K; i += 32u) {
        acc = fma(infer_act_to_f32(x_row[i]), infer_act_to_f32(a_row[i]), acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        low[size_t(m) * size_t(p.R) + r] = total * p.scale;
    }
}

template <typename ActT>
inline void infer_lora_up_add_impl(
    const device float* low,
    const device ActT* b_mat,
    device ActT* y,
    constant InferLoraUpAddParams& p,
    uint2 gid
) {
    uint n = gid.x;
    uint m = gid.y;
    if (n >= p.N || m >= p.M) {
        return;
    }
    const device float* low_row = low + size_t(m) * size_t(p.R);
    const device ActT* b_row = b_mat + size_t(n) * size_t(p.R);
    float acc = 0.0f;
    for (uint r = 0; r < p.R; ++r) {
        acc = fma(low_row[r], infer_act_to_f32(b_row[r]), acc);
    }
    size_t dst = size_t(m) * size_t(p.out_row_stride)
               + size_t(p.col_offset)
               + size_t(n) * size_t(p.col_stride);
    y[dst] = infer_f32_to_act<ActT>(infer_act_to_f32(y[dst]) + acc);
}

#define DEFINE_INFER_LORA(SUFFIX, ACT_T)                                       \
    kernel void infer_lora_down_##SUFFIX(                                      \
        const device ACT_T* x [[buffer(0)]],                                   \
        const device ACT_T* a_mat [[buffer(1)]],                               \
        device float* low [[buffer(2)]],                                       \
        constant InferLoraDownParams& p [[buffer(3)]],                         \
        uint2 tg_id [[threadgroup_position_in_grid]],                          \
        uint lane [[thread_index_in_simdgroup]]                                \
    ) {                                                                        \
        infer_lora_down_impl<ACT_T>(x, a_mat, low, p, tg_id, lane);            \
    }                                                                          \
    kernel void infer_lora_up_add_##SUFFIX(                                    \
        const device float* low [[buffer(0)]],                                 \
        const device ACT_T* b_mat [[buffer(1)]],                               \
        device ACT_T* y [[buffer(2)]],                                         \
        constant InferLoraUpAddParams& p [[buffer(3)]],                        \
        uint2 gid [[thread_position_in_grid]]                                  \
    ) {                                                                        \
        infer_lora_up_add_impl<ACT_T>(low, b_mat, y, p, gid);                  \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_INFER_LORA(f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_INFER_LORA(bf16, bf16_t)
#endif

// ---------------------------------------------------------------------------
// 7. In-Place Sparse Logit Biasing
// ---------------------------------------------------------------------------

#define DEFINE_INFER_SPARSE_BIAS(SUFFIX, ACT_T)                                \
    kernel void infer_apply_sparse_biases_##SUFFIX(                            \
        device ACT_T* logits [[buffer(0)]],                                    \
        const device InferSparseBiasEntry* entries [[buffer(1)]],              \
        constant InferSparseBiasParams& p [[buffer(2)]],                       \
        uint gid [[thread_position_in_grid]]                                   \
    ) {                                                                        \
        if (gid >= p.count) return;                                            \
        InferSparseBiasEntry e = entries[gid];                                 \
        if (e.col >= p.vocab_size) return;                                     \
        for (uint j = 0; j < gid; ++j) {                                       \
            InferSparseBiasEntry prev = entries[j];                            \
            if (prev.row == e.row && prev.col == e.col) {                      \
                return;                                                        \
            }                                                                  \
        }                                                                      \
        float total_bias = e.bias;                                             \
        for (uint j = gid + 1u; j < p.count; ++j) {                            \
            InferSparseBiasEntry next = entries[j];                            \
            if (next.row == e.row && next.col == e.col) {                      \
                total_bias += next.bias;                                       \
            }                                                                  \
        }                                                                      \
        size_t idx = size_t(e.row) * size_t(p.vocab_size) + size_t(e.col);     \
        logits[idx] = infer_f32_to_act<ACT_T>(infer_act_to_f32(logits[idx]) + total_bias); \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_INFER_SPARSE_BIAS(f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_INFER_SPARSE_BIAS(bf16, bf16_t)
#endif

// ---------------------------------------------------------------------------
// 8. Two-Stage Parallel GPU Argmax & Fused Argmax + LogSumExp
// ---------------------------------------------------------------------------

template <typename ActT>
inline void infer_argmax_stage1_impl(
    const device ActT* logits,
    device float* partial_vals,
    device uint* partial_idxs,
    constant InferArgmaxParams& p,
    uint2 tg_id,
    uint tid,
    uint lane,
    uint sg,
    threadgroup float (&sg_v)[8],
    threadgroup uint (&sg_i)[8]
) {
    uint block = tg_id.x;
    uint m = tg_id.y;
    if (block >= p.num_blocks || m >= p.M) {
        return;
    }
    const device ActT* row = logits + size_t(m) * size_t(p.N);
    uint stride = p.num_blocks * 256u;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = block * 256u + tid; i < p.N; i += stride) {
        float v = infer_act_to_f32(row[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            size_t out_off = size_t(m) * size_t(p.num_blocks) + size_t(block);
            partial_vals[out_off] = v;
            partial_idxs[out_off] = idx;
        }
    }
}

#define DEFINE_INFER_ARGMAX_STAGE1(SUFFIX, ACT_T)                              \
    kernel void infer_argmax_stage1_##SUFFIX(                                  \
        const device ACT_T* logits [[buffer(0)]],                              \
        device float* partial_vals [[buffer(1)]],                              \
        device uint* partial_idxs [[buffer(2)]],                               \
        constant InferArgmaxParams& p [[buffer(3)]],                           \
        uint2 tg_id [[threadgroup_position_in_grid]],                          \
        uint tid [[thread_index_in_threadgroup]],                              \
        uint lane [[thread_index_in_simdgroup]],                               \
        uint sg [[simdgroup_index_in_threadgroup]]                             \
    ) {                                                                        \
        threadgroup float sg_v[8];                                             \
        threadgroup uint sg_i[8];                                              \
        infer_argmax_stage1_impl<ACT_T>(                                       \
            logits, partial_vals, partial_idxs, p, tg_id, tid, lane, sg, sg_v, sg_i \
        );                                                                     \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_INFER_ARGMAX_STAGE1(f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_INFER_ARGMAX_STAGE1(bf16, bf16_t)
#endif

kernel void infer_argmax_stage2_f32(
    const device float* partial_vals [[buffer(0)]],
    const device uint* partial_idxs [[buffer(1)]],
    device uint* out_ids [[buffer(2)]],
    constant InferArgmaxParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint m = tg_id.y;
    if (m >= p.M) {
        return;
    }
    const device float* vals = partial_vals + size_t(m) * size_t(p.num_blocks);
    const device uint* idxs = partial_idxs + size_t(m) * size_t(p.num_blocks);
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = tid; i < p.num_blocks; i += 256u) {
        float v = vals[i];
        uint idx = idxs[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            out_ids[m] = idx;
        }
    }
}

template <typename ActT>
inline void infer_argmax_lse_stage1_impl(
    const device ActT* logits,
    device float* partial_vals,
    device uint* partial_idxs,
    device float* partial_sums,
    constant InferArgmaxParams& p,
    uint2 tg_id,
    uint tid,
    uint lane,
    uint sg,
    threadgroup float (&sg_v)[8],
    threadgroup uint (&sg_i)[8],
    threadgroup float (&sg_s)[8]
) {
    uint block = tg_id.x;
    uint m = tg_id.y;
    if (block >= p.num_blocks || m >= p.M) {
        return;
    }
    const device ActT* row = logits + size_t(m) * size_t(p.N);
    uint stride = p.num_blocks * 256u;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    float sum_e = 0.0f;

    for (uint i = block * 256u + tid; i < p.N; i += stride) {
        float v = infer_act_to_f32(row[i]);
        if (v == -INFINITY) {
            continue;
        }
        if (v > best_v || (v == best_v && i < best_i)) {
            if (best_v != -INFINITY) {
                float diff = best_v - v;
                sum_e = (diff > -18.0f) ? (sum_e * exp(diff)) : 0.0f;
            } else {
                sum_e = 0.0f;
            }
            best_v = v;
            best_i = i;
            sum_e += 1.0f;
        } else if (best_v != -INFINITY) {
            float diff = v - best_v;
            if (diff > -18.0f) {
                sum_e += exp(diff);
            }
        }
    }

    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        float os = simd_shuffle_down(sum_e, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            float scale = (best_v == -INFINITY) ? 0.0f : exp(best_v - ov);
            sum_e = os + sum_e * scale;
            best_v = ov;
            best_i = oi;
        } else if (ov != -INFINITY && best_v != -INFINITY) {
            sum_e += os * exp(ov - best_v);
        }
    }

    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
        sg_s[sg] = sum_e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        float s = (lane < 8u) ? sg_s[lane] : 0.0f;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            float os = simd_shuffle_down(s, offset);
            if (ov > v || (ov == v && oi < idx)) {
                float scale = (v == -INFINITY) ? 0.0f : exp(v - ov);
                s = os + s * scale;
                v = ov;
                idx = oi;
            } else if (ov != -INFINITY && v != -INFINITY) {
                s += os * exp(ov - v);
            }
        }
        if (lane == 0u) {
            size_t out_off = size_t(m) * size_t(p.num_blocks) + size_t(block);
            partial_vals[out_off] = v;
            partial_idxs[out_off] = idx;
            partial_sums[out_off] = s;
        }
    }
}

#define DEFINE_INFER_ARGMAX_LSE_STAGE1(SUFFIX, ACT_T)                          \
    kernel void infer_argmax_lse_stage1_##SUFFIX(                              \
        const device ACT_T* logits [[buffer(0)]],                              \
        device float* partial_vals [[buffer(1)]],                              \
        device uint* partial_idxs [[buffer(2)]],                               \
        device float* partial_sums [[buffer(3)]],                              \
        constant InferArgmaxParams& p [[buffer(4)]],                           \
        uint2 tg_id [[threadgroup_position_in_grid]],                          \
        uint tid [[thread_index_in_threadgroup]],                              \
        uint lane [[thread_index_in_simdgroup]],                               \
        uint sg [[simdgroup_index_in_threadgroup]]                             \
    ) {                                                                        \
        threadgroup float sg_v[8];                                             \
        threadgroup uint sg_i[8];                                              \
        threadgroup float sg_s[8];                                             \
        infer_argmax_lse_stage1_impl<ACT_T>(                                   \
            logits, partial_vals, partial_idxs, partial_sums,                  \
            p, tg_id, tid, lane, sg, sg_v, sg_i, sg_s                          \
        );                                                                     \
    }

#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_F16)
DEFINE_INFER_ARGMAX_LSE_STAGE1(f16, half)
#endif
#if !defined(TENSA_SELECT_DTYPES) || defined(TENSA_ENABLE_BF16)
DEFINE_INFER_ARGMAX_LSE_STAGE1(bf16, bf16_t)
#endif

kernel void infer_argmax_lse_stage2_f32(
    const device float* partial_vals [[buffer(0)]],
    const device uint* partial_idxs [[buffer(1)]],
    const device float* partial_sums [[buffer(2)]],
    device uint* out_ids [[buffer(3)]],
    device float* out_lps [[buffer(4)]],
    constant InferArgmaxParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint m = tg_id.y;
    if (m >= p.M) {
        return;
    }
    const device float* vals = partial_vals + size_t(m) * size_t(p.num_blocks);
    const device uint* idxs = partial_idxs + size_t(m) * size_t(p.num_blocks);
    const device float* sums = partial_sums + size_t(m) * size_t(p.num_blocks);

    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    float sum_e = 0.0f;
    for (uint i = tid; i < p.num_blocks; i += 256u) {
        float ov = vals[i];
        uint oi = idxs[i];
        float os = sums[i];
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            float scale = (best_v == -INFINITY) ? 0.0f : exp(best_v - ov);
            sum_e = os + sum_e * scale;
            best_v = ov;
            best_i = oi;
        } else if (ov != -INFINITY && best_v != -INFINITY) {
            sum_e += os * exp(ov - best_v);
        }
    }

    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        float os = simd_shuffle_down(sum_e, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            float scale = (best_v == -INFINITY) ? 0.0f : exp(best_v - ov);
            sum_e = os + sum_e * scale;
            best_v = ov;
            best_i = oi;
        } else if (ov != -INFINITY && best_v != -INFINITY) {
            sum_e += os * exp(ov - best_v);
        }
    }

    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup float sg_s[8];
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
        sg_s[sg] = sum_e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        float s = (lane < 8u) ? sg_s[lane] : 0.0f;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            float os = simd_shuffle_down(s, offset);
            if (ov > v || (ov == v && oi < idx)) {
                float scale = (v == -INFINITY) ? 0.0f : exp(v - ov);
                s = os + s * scale;
                v = ov;
                idx = oi;
            } else if (ov != -INFINITY && v != -INFINITY) {
                s += os * exp(ov - v);
            }
        }
        if (lane == 0u) {
            out_ids[m] = (idx == 0xFFFFFFFFu) ? 0u : idx;
            out_lps[m] = (s > 0.0f) ? -log(s) : 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Single-Threadgroup Register-Resident Exact Top-K Stochastic Sampler
//    Supports N <= 4096 (up to 16 logits/thread) and top_k in 1..=64.
//    Grid: (1, 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------
template <typename ActT>
inline void infer_sample_topk_impl(
    const device ActT* logits,
    device uint* out_id,
    constant InferSampleTopKParams& p,
    uint tid,
    uint lane,
    uint sg,
    threadgroup float (&sg_v)[8],
    threadgroup uint (&sg_i)[8],
    threadgroup float (&top_v)[64],
    threadgroup uint (&top_i)[64],
    threadgroup uint& picked_idx
) {
    float r[16];
    uint slots = (p.N + 255u) >> 8u;
    if (slots > 16u) slots = 16u;
    for (uint s = 0u; s < 16u; ++s) {
        uint idx = tid + s * 256u;
        r[s] = (idx < p.N) ? infer_act_to_f32(logits[idx]) : -INFINITY;
    }

    uint k_lim = min(max(p.top_k, 1u), 64u);
    k_lim = min(k_lim, p.N);

    for (uint k = 0u; k < k_lim; ++k) {
        float best_v = -INFINITY;
        uint best_i = 0xFFFFFFFFu;
        for (uint s = 0u; s < slots; ++s) {
            float v = r[s];
            uint idx = tid + s * 256u;
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
        for (ushort offset = 16; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(best_v, offset);
            uint oi = simd_shuffle_down(best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sg_v[sg] = best_v;
            sg_i[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
            uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
            for (ushort offset = 4; offset > 0; offset >>= 1) {
                float ov = simd_shuffle_down(v, offset);
                uint oi = simd_shuffle_down(idx, offset);
                if (ov > v || (ov == v && oi < idx)) {
                    v = ov;
                    idx = oi;
                }
            }
            if (lane == 0u) {
                top_v[k] = v;
                top_i[k] = idx;
                picked_idx = idx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint pi = picked_idx;
        if (pi != 0xFFFFFFFFu && (pi & 255u) == tid) {
            uint slot = pi >> 8u;
            if (slot < slots) r[slot] = -INFINITY;
        }
    }

    if (tid == 0u) {
        float max_v = top_v[0] * p.inv_temperature;
        float weights[64];
        float sum = 0.0f;
        for (uint k = 0u; k < k_lim; ++k) {
            if (top_i[k] == 0xFFFFFFFFu) {
                weights[k] = 0.0f;
            } else {
                float w = exp(top_v[k] * p.inv_temperature - max_v);
                weights[k] = w;
                sum += w;
            }
        }
        // Stateless SplitMix64 -> uniform float in [0, 1)
        ulong z = (ulong(p.seed_hi) << 32u) | ulong(p.seed_lo);
        z += 0x9E3779B97F4A7C15ul;
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
        z = z ^ (z >> 31u);
        float u = float(uint(z >> 40u)) * (1.0f / 16777216.0f);
        float target = u * sum;
        float acc = 0.0f;
        uint chosen = (top_i[0] == 0xFFFFFFFFu) ? 0u : top_i[0];
        for (uint k = 0u; k < k_lim; ++k) {
            acc += weights[k];
            if (target <= acc && top_i[k] != 0xFFFFFFFFu) {
                chosen = top_i[k];
                break;
            }
        }
        out_id[0] = chosen;
    }
}

kernel void infer_sample_topk_f16(
    const device half* logits [[buffer(0)]],
    device uint* out_id [[buffer(1)]],
    constant InferSampleTopKParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup float top_v[64];
    threadgroup uint top_i[64];
    threadgroup uint picked_idx;
    infer_sample_topk_impl<half>(logits, out_id, p, tid, lane, sg, sg_v, sg_i, top_v, top_i, picked_idx);
}

kernel void infer_sample_topk_bf16(
    const device bf16_t* logits [[buffer(0)]],
    device uint* out_id [[buffer(1)]],
    constant InferSampleTopKParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup float top_v[64];
    threadgroup uint top_i[64];
    threadgroup uint picked_idx;
    infer_sample_topk_impl<bf16_t>(logits, out_id, p, tid, lane, sg, sg_v, sg_i, top_v, top_i, picked_idx);
}

// ---------------------------------------------------------------------------
// 8. Single-Threadgroup Acoustic Codec0 Sampler with Repetition Penalty + Top-K + Top-P
//    Supports n_acoustic <= 4096, top_k in 1..=64 (or greedy when inv_temperature <= 0).
//    Grid: (1, 1, 1), TG: (256, 1, 1)
// ---------------------------------------------------------------------------
template <typename ActT>
inline void infer_sample_codec0_impl(
    const device ActT* logits,
    const device uint* seen_bits,
    device uint* out_id,
    constant InferSampleCodec0Params& p,
    uint tid,
    uint lane,
    uint sg,
    threadgroup float (&sg_v)[8],
    threadgroup uint (&sg_i)[8],
    threadgroup float (&top_v)[64],
    threadgroup uint (&top_i)[64],
    threadgroup uint& picked_idx
) {
    float r[16];
    uint slots = (p.n_acoustic + 255u) >> 8u;
    if (slots > 16u) slots = 16u;
    bool apply_rep = (p.has_seen_mask != 0u && p.repetition_penalty > 0.0f && p.repetition_penalty != 1.0f);
    for (uint s = 0u; s < 16u; ++s) {
        uint idx = tid + s * 256u;
        if (idx < p.n_acoustic) {
            float v = infer_act_to_f32(logits[idx]);
            if (apply_rep && (((seen_bits[idx >> 5u] >> (idx & 31u)) & 1u) != 0u)) {
                v = (v < 0.0f) ? (v * p.repetition_penalty) : (v / p.repetition_penalty);
            }
            r[s] = v;
        } else {
            r[s] = -INFINITY;
        }
    }

    uint k_lim = (p.inv_temperature <= 0.0f) ? 1u : min(max(p.top_k, 1u), 64u);
    k_lim = min(k_lim, p.n_acoustic);

    for (uint k = 0u; k < k_lim; ++k) {
        float best_v = -INFINITY;
        uint best_i = 0xFFFFFFFFu;
        for (uint s = 0u; s < slots; ++s) {
            float v = r[s];
            uint idx = tid + s * 256u;
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
        for (ushort offset = 16; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(best_v, offset);
            uint oi = simd_shuffle_down(best_i, offset);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sg_v[sg] = best_v;
            sg_i[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
            uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
            for (ushort offset = 4; offset > 0; offset >>= 1) {
                float ov = simd_shuffle_down(v, offset);
                uint oi = simd_shuffle_down(idx, offset);
                if (ov > v || (ov == v && oi < idx)) {
                    v = ov;
                    idx = oi;
                }
            }
            if (lane == 0u) {
                top_v[k] = v;
                top_i[k] = idx;
                picked_idx = idx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint pi = picked_idx;
        if (pi != 0xFFFFFFFFu && (pi & 255u) == tid) {
            uint slot = pi >> 8u;
            if (slot < slots) r[slot] = -INFINITY;
        }
    }

    if (tid == 0u) {
        uint chosen = (top_i[0] == 0xFFFFFFFFu) ? 0u : top_i[0];
        if (p.inv_temperature > 0.0f && k_lim > 1u) {
            float max_v = top_v[0] * p.inv_temperature;
            float weights[64];
            float sum = 0.0f;
            for (uint k = 0u; k < k_lim; ++k) {
                if (top_i[k] == 0xFFFFFFFFu) {
                    weights[k] = 0.0f;
                } else {
                    float w = exp(top_v[k] * p.inv_temperature - max_v);
                    weights[k] = w;
                    sum += w;
                }
            }
            if (sum > 0.0f) {
                uint eff_k = k_lim;
                if (p.top_p < 1.0f && p.top_p > 0.0f) {
                    float inv_sum = 1.0f / sum;
                    float cum = 0.0f;
                    uint keep = 0u;
                    for (uint k = 0u; k < k_lim; ++k) {
                        if (cum > p.top_p && keep > 0u) break;
                        cum += weights[k] * inv_sum;
                        keep += 1u;
                    }
                    eff_k = max(keep, 1u);
                    sum = 0.0f;
                    for (uint k = 0u; k < eff_k; ++k) {
                        sum += weights[k];
                    }
                }
                ulong z = (ulong(p.seed_hi) << 32u) | ulong(p.seed_lo);
                z += 0x9E3779B97F4A7C15ul;
                z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
                z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
                z = z ^ (z >> 31u);
                float u = float(uint(z >> 40u)) * (1.0f / 16777216.0f);
                float target = u * sum;
                float acc = 0.0f;
                for (uint k = 0u; k < eff_k; ++k) {
                    acc += weights[k];
                    if (target <= acc && top_i[k] != 0xFFFFFFFFu) {
                        chosen = top_i[k];
                        break;
                    }
                }
            }
        }
        out_id[0] = chosen;
    }
}

kernel void infer_sample_codec0_f16(
    const device half* logits [[buffer(0)]],
    const device uint* seen_bits [[buffer(1)]],
    device uint* out_id [[buffer(2)]],
    constant InferSampleCodec0Params& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup float top_v[64];
    threadgroup uint top_i[64];
    threadgroup uint picked_idx;
    infer_sample_codec0_impl<half>(
        logits, seen_bits, out_id, p, tid, lane, sg, sg_v, sg_i, top_v, top_i, picked_idx
    );
}

kernel void infer_sample_codec0_bf16(
    const device bf16_t* logits [[buffer(0)]],
    const device uint* seen_bits [[buffer(1)]],
    device uint* out_id [[buffer(2)]],
    constant InferSampleCodec0Params& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup float top_v[64];
    threadgroup uint top_i[64];
    threadgroup uint picked_idx;
    infer_sample_codec0_impl<bf16_t>(
        logits, seen_bits, out_id, p, tid, lane, sg, sg_v, sg_i, top_v, top_i, picked_idx
    );
}
