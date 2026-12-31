// Generic inference attention, norm, RoPE, SwiGLU, LoRA, sparse logit biasing, and argmax+LSE
// CUDA kernels (FP16 & BF16 activations, FP32 accumulation) for `tensa-ops` (`clade:DES-509`).
//
// 1:1 ABI and mathematical parity with `crates/ops/shaders/infer_attn_lora.metal`.

#include "common.cuh"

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

namespace tensa_infer_attn_detail {

template <typename ActT>
static __device__ __forceinline__ void rms_norm_impl(
    const ActT* x,
    const ActT* w,
    ActT* y,
    const InferNormParams p,
    uint tg_id,
    uint lane
) {
    uint m = tg_id;
    if (m >= p.M) return;
    const ActT* x_row = x + static_cast<ulong>(m) * p.D;
    ActT* y_row = y + static_cast<ulong>(m) * p.D;

    float sum_sq = 0.0f;
    for (uint i = lane; i < p.D; i += 32u) {
        float v = static_cast<float>(x_row[i]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float inv_rms = rsqrtf(simd_sum(sum_sq) / static_cast<float>(p.D) + p.eps);
    for (uint i = lane; i < p.D; i += 32u) {
        float v = static_cast<float>(x_row[i]);
        float wi = static_cast<float>(w[i]);
        y_row[i] = ActT(v * inv_rms * wi);
    }
}

template <typename ActT>
static __device__ __forceinline__ void qk_norm_rope_scatter_kv_impl(
    const ActT* qkv,
    const ActT* q_norm_w,
    const ActT* k_norm_w,
    const uint* rope_offsets,
    const uint* write_slots,
    ActT* q_out,
    ActT* k_pool,
    ActT* v_pool,
    const InferQkRopeParams p,
    const uint3 tg_id,
    uint tid,
    uint lane,
    uint sg
) {
    uint h_idx = tg_id.x;
    uint m = tg_id.y;
    uint half_d = p.head_dim >> 1;
    if (m >= p.M || h_idx >= (p.n_heads + p.n_kv) || tid >= half_d) return;

    uint q_dim = p.n_heads * p.head_dim;
    uint kv_dim = p.n_kv * p.head_dim;
    uint qkv_stride = q_dim + 2u * kv_dim;
    const ActT* row = qkv + static_cast<ulong>(m) * qkv_stride;

    bool is_q = (h_idx < p.n_heads);
    uint local_h = is_q ? h_idx : (h_idx - p.n_heads);
    const ActT* src = is_q
        ? (row + static_cast<ulong>(local_h) * p.head_dim)
        : (row + static_cast<ulong>(q_dim) + static_cast<ulong>(local_h) * p.head_dim);
    const ActT* norm_w = is_q ? q_norm_w : k_norm_w;

    float v0 = static_cast<float>(src[tid]);
    float v1 = static_cast<float>(src[tid + half_d]);
    float n0 = v0;
    float n1 = v1;

    __shared__ float sg_sq[4];
    if (p.has_qk_norm != 0u) {
        float sq = simd_sum(fmaf(v0, v0, v1 * v1));
        if (lane == 0u) {
            sg_sq[sg] = sq;
        }
        __syncthreads();
        uint n_sg = (half_d + 31u) >> 5;
        float total_sq = 0.0f;
        for (uint s = 0; s < n_sg; ++s) {
            total_sq += sg_sq[s];
        }
        float inv_rms = rsqrtf(total_sq / static_cast<float>(p.head_dim) + p.eps);
        n0 = v0 * inv_rms * static_cast<float>(norm_w[tid]);
        n1 = v1 * inv_rms * static_cast<float>(norm_w[tid + half_d]);
    }

    float pos = static_cast<float>(rope_offsets[m]);
    float freq_exp = -2.0f * static_cast<float>(tid) / static_cast<float>(p.head_dim);
    float angle = pos * powf(p.rope_theta, freq_exp);
    float c = cosf(angle);
    float s = sinf(angle);
    float r0 = n0 * c - n1 * s;
    float r1 = n1 * c + n0 * s;

    if (is_q) {
        ActT* dst = q_out + (static_cast<ulong>(m) * p.n_heads + local_h) * p.head_dim;
        dst[tid] = ActT(r0);
        dst[tid + half_d] = ActT(r1);
    } else {
        uint slot = write_slots[m];
        ulong kv_off = (static_cast<ulong>(slot) * p.n_kv + local_h) * p.head_dim;
        k_pool[kv_off + tid] = ActT(r0);
        k_pool[kv_off + tid + half_d] = ActT(r1);
        const ActT* v_src = row + static_cast<ulong>(q_dim + kv_dim)
                          + static_cast<ulong>(local_h) * p.head_dim;
        v_pool[kv_off + tid] = v_src[tid];
        v_pool[kv_off + tid + half_d] = v_src[tid + half_d];
    }
}

template <typename ActT>
static __device__ __forceinline__ void paged_gqa_attn_impl(
    const ActT* q,
    const ActT* k_pool,
    const ActT* v_pool,
    const uint* slot_tables,
    const uint* seq_lens,
    ActT* out,
    const InferPagedAttnParams p,
    const uint3 tg_id,
    uint lane
) {
    uint qh = tg_id.x;
    uint m = tg_id.y;
    if (qh >= p.n_heads || m >= p.M) return;

    uint gqa_ratio = p.n_heads / p.n_kv;
    uint kvh = qh / gqa_ratio;
    uint seq_len = seq_lens[m];
    uint d0 = lane * 4u;
    bool active_lane = (d0 < p.head_dim);

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (active_lane) {
        const ActT* qp = q + (static_cast<ulong>(m) * p.n_heads + qh) * p.head_dim + d0;
        q0 = static_cast<float>(qp[0]);
        q1 = static_cast<float>(qp[1]);
        q2 = static_cast<float>(qp[2]);
        q3 = static_cast<float>(qp[3]);
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const float scale_log2e = p.scale * 1.4426950408889634f;
    const uint* slots = slot_tables + static_cast<ulong>(m) * p.max_seq_stride;
    for (uint t = 0; t < seq_len; ++t) {
        uint slot = __ldg(slots + t);
        float part = 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active_lane) {
            ulong kv_base = (static_cast<ulong>(slot) * p.n_kv + kvh) * p.head_dim + d0;
            part = fmaf(q0, static_cast<float>(k_pool[kv_base + 0u]),
                   fmaf(q1, static_cast<float>(k_pool[kv_base + 1u]),
                   fmaf(q2, static_cast<float>(k_pool[kv_base + 2u]),
                        q3 * static_cast<float>(k_pool[kv_base + 3u]))));
            v0 = static_cast<float>(v_pool[kv_base + 0u]);
            v1 = static_cast<float>(v_pool[kv_base + 1u]);
            v2 = static_cast<float>(v_pool[kv_base + 2u]);
            v3 = static_cast<float>(v_pool[kv_base + 3u]);
        }
        float score = simd_sum(part) * scale_log2e;

        float new_max = fmaxf(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : tensa_exp2f(m_max - new_max);
        float beta = tensa_exp2f(score - new_max);
        l_sum = fmaf(l_sum, alpha, beta);
        m_max = new_max;

        if (active_lane) {
            o0 = fmaf(o0, alpha, beta * v0);
            o1 = fmaf(o1, alpha, beta * v1);
            o2 = fmaf(o2, alpha, beta * v2);
            o3 = fmaf(o3, alpha, beta * v3);
        }
    }

    if (active_lane) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        ActT* op = out + (static_cast<ulong>(m) * p.n_heads + qh) * p.head_dim + d0;
        op[0] = ActT(o0 * inv_l);
        op[1] = ActT(o1 * inv_l);
        op[2] = ActT(o2 * inv_l);
        op[3] = ActT(o3 * inv_l);
    }
}

template <typename ActT>
static __device__ __forceinline__ void causal_gqa_attn_impl(
    const ActT* q,
    const ActT* k_pool,
    const ActT* v_pool,
    ActT* out,
    const InferCausalAttnParams p,
    const uint3 tg_id,
    uint lane,
    uint sg
) {
    uint qh = tg_id.x;
    uint m = tg_id.y;
    if (qh >= p.n_heads || m >= p.M) return;

    uint gqa_ratio = p.n_heads / p.n_kv;
    uint kvh = qh / gqa_ratio;
    uint seq_len = p.start_pos + m + 1u;
    uint d0 = lane * 4u;
    bool active_lane = (d0 < p.head_dim);

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (active_lane) {
        const ActT* qp = q + (static_cast<ulong>(m) * p.n_heads + qh) * p.head_dim + d0;
        q0 = static_cast<float>(qp[0]);
        q1 = static_cast<float>(qp[1]);
        q2 = static_cast<float>(qp[2]);
        q3 = static_cast<float>(qp[3]);
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    ulong kv_stride = static_cast<ulong>(p.n_kv) * p.head_dim;
    ulong kv_head_off = static_cast<ulong>(kvh) * p.head_dim + d0;

    const float scale_log2e = p.scale * 1.4426950408889634f;
    for (uint t = sg; t < seq_len; t += 4u) {
        float part = 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (active_lane) {
            ulong kv_base = static_cast<ulong>(t) * kv_stride + kv_head_off;
            part = fmaf(q0, static_cast<float>(k_pool[kv_base + 0u]),
                   fmaf(q1, static_cast<float>(k_pool[kv_base + 1u]),
                   fmaf(q2, static_cast<float>(k_pool[kv_base + 2u]),
                        q3 * static_cast<float>(k_pool[kv_base + 3u]))));
            v0 = static_cast<float>(v_pool[kv_base + 0u]);
            v1 = static_cast<float>(v_pool[kv_base + 1u]);
            v2 = static_cast<float>(v_pool[kv_base + 2u]);
            v3 = static_cast<float>(v_pool[kv_base + 3u]);
        }
        float score = simd_sum(part) * scale_log2e;

        float new_max = fmaxf(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : tensa_exp2f(m_max - new_max);
        float beta = tensa_exp2f(score - new_max);
        l_sum = fmaf(l_sum, alpha, beta);
        m_max = new_max;

        if (active_lane) {
            o0 = fmaf(o0, alpha, beta * v0);
            o1 = fmaf(o1, alpha, beta * v1);
            o2 = fmaf(o2, alpha, beta * v2);
            o3 = fmaf(o3, alpha, beta * v3);
        }
    }

    __shared__ float sg_m[4];
    __shared__ float sg_l[4];
    __shared__ float4 sg_o[4][32];

    if (lane == 0u) {
        sg_m[sg] = m_max;
        sg_l[sg] = l_sum;
    }
    sg_o[sg][lane] = make_float4(o0, o1, o2, o3);
    __syncthreads();

    if (sg == 0u && active_lane) {
        float g_max = fmaxf(fmaxf(sg_m[0], sg_m[1]), fmaxf(sg_m[2], sg_m[3]));
        float w0 = (sg_m[0] == -INFINITY) ? 0.0f : tensa_exp2f(sg_m[0] - g_max);
        float w1 = (sg_m[1] == -INFINITY) ? 0.0f : tensa_exp2f(sg_m[1] - g_max);
        float w2 = (sg_m[2] == -INFINITY) ? 0.0f : tensa_exp2f(sg_m[2] - g_max);
        float w3 = (sg_m[3] == -INFINITY) ? 0.0f : tensa_exp2f(sg_m[3] - g_max);
        float g_l = w0 * sg_l[0] + w1 * sg_l[1] + w2 * sg_l[2] + w3 * sg_l[3];
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

        float4 c0 = sg_o[0][lane], c1 = sg_o[1][lane], c2 = sg_o[2][lane], c3 = sg_o[3][lane];
        ActT* op = out + (static_cast<ulong>(m) * p.n_heads + qh) * p.head_dim + d0;
        op[0] = ActT((w0 * c0.x + w1 * c1.x + w2 * c2.x + w3 * c3.x) * inv_l);
        op[1] = ActT((w0 * c0.y + w1 * c1.y + w2 * c2.y + w3 * c3.y) * inv_l);
        op[2] = ActT((w0 * c0.z + w1 * c1.z + w2 * c2.z + w3 * c3.z) * inv_l);
        op[3] = ActT((w0 * c0.w + w1 * c1.w + w2 * c2.w + w3 * c3.w) * inv_l);
    }
}

template <typename ActT>
static __device__ __forceinline__ void lora_down_impl(
    const ActT* x,
    const ActT* a_mat,
    float* low,
    const InferLoraDownParams p,
    const uint3 tg_id,
    uint lane
) {
    uint r = tg_id.x;
    uint m = tg_id.y;
    if (r >= p.R || m >= p.M) return;
    const ActT* x_row = x + static_cast<ulong>(m) * p.K;
    const ActT* a_row = a_mat + static_cast<ulong>(r) * p.K;
    float acc = 0.0f;
    for (uint i = lane; i < p.K; i += 32u) {
        acc = fmaf(static_cast<float>(x_row[i]), static_cast<float>(a_row[i]), acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        low[static_cast<ulong>(m) * p.R + r] = total * p.scale;
    }
}

template <typename ActT>
static __device__ __forceinline__ void lora_up_add_impl(
    const float* low,
    const ActT* b_mat,
    ActT* y,
    const InferLoraUpAddParams p,
    const uint3 gid
) {
    uint n = gid.x;
    uint m = gid.y;
    if (n >= p.N || m >= p.M) return;
    const float* low_row = low + static_cast<ulong>(m) * p.R;
    const ActT* b_row = b_mat + static_cast<ulong>(n) * p.R;
    float acc = 0.0f;
    for (uint r = 0; r < p.R; ++r) {
        acc = fmaf(low_row[r], static_cast<float>(b_row[r]), acc);
    }
    ulong dst = static_cast<ulong>(m) * p.out_row_stride
              + static_cast<ulong>(p.col_offset)
              + static_cast<ulong>(n) * p.col_stride;
    y[dst] = ActT(static_cast<float>(y[dst]) + acc);
}

template <typename ActT>
static __device__ __forceinline__ void argmax_stage1_impl(
    const ActT* logits,
    float* partial_vals,
    uint* partial_idxs,
    const InferArgmaxParams p,
    const uint3 tg_id,
    uint tid,
    uint lane,
    uint sg
) {
    uint block = tg_id.x;
    uint m = tg_id.y;
    if (block >= p.num_blocks || m >= p.M) return;

    const ActT* row = logits + static_cast<ulong>(m) * p.N;
    uint stride = p.num_blocks * 256u;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = block * 256u + tid; i < p.N; i += stride) {
        float v = static_cast<float>(row[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sg_v[8];
    __shared__ uint sg_i[8];
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    __syncthreads();

    if (sg == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        for (uint offset = 4u; offset > 0u; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            ulong out_off = static_cast<ulong>(m) * p.num_blocks + block;
            partial_vals[out_off] = v;
            partial_idxs[out_off] = idx;
        }
    }
}

template <typename ActT>
static __device__ __forceinline__ void argmax_lse_stage1_impl(
    const ActT* logits,
    float* partial_vals,
    uint* partial_idxs,
    float* partial_sums,
    const InferArgmaxParams p,
    const uint3 tg_id,
    uint tid,
    uint lane,
    uint sg
) {
    uint block = tg_id.x;
    uint m = tg_id.y;
    if (block >= p.num_blocks || m >= p.M) return;

    const ActT* row = logits + static_cast<ulong>(m) * p.N;
    uint stride = p.num_blocks * 256u;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    float sum_e = 0.0f;

    for (uint i = block * 256u + tid; i < p.N; i += stride) {
        float v = static_cast<float>(row[i]);
        if (v == -INFINITY) {
            continue;
        }
        if (v > best_v || (v == best_v && i < best_i)) {
            if (best_v != -INFINITY) {
                float diff = best_v - v;
                sum_e = (diff > -18.0f) ? (sum_e * expf(diff)) : 0.0f;
            } else {
                sum_e = 0.0f;
            }
            best_v = v;
            best_i = i;
            sum_e += 1.0f;
        } else if (best_v != -INFINITY) {
            float diff = v - best_v;
            if (diff > -18.0f) {
                sum_e += expf(diff);
            }
        }
    }

    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        float os = simd_shuffle_down(sum_e, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            float scale = (best_v == -INFINITY) ? 0.0f : expf(best_v - ov);
            sum_e = os + sum_e * scale;
            best_v = ov;
            best_i = oi;
        } else if (ov != -INFINITY && best_v != -INFINITY) {
            sum_e += os * expf(ov - best_v);
        }
    }

    __shared__ float sg_v[8];
    __shared__ uint sg_i[8];
    __shared__ float sg_s[8];
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
        sg_s[sg] = sum_e;
    }
    __syncthreads();

    if (sg == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        float s = (lane < 8u) ? sg_s[lane] : 0.0f;
        for (uint offset = 4u; offset > 0u; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            float os = simd_shuffle_down(s, offset);
            if (ov > v || (ov == v && oi < idx)) {
                float scale = (v == -INFINITY) ? 0.0f : expf(v - ov);
                s = os + s * scale;
                v = ov;
                idx = oi;
            } else if (ov != -INFINITY && v != -INFINITY) {
                s += os * expf(ov - v);
            }
        }
        if (lane == 0u) {
            ulong out_off = static_cast<ulong>(m) * p.num_blocks + block;
            partial_vals[out_off] = v;
            partial_idxs[out_off] = idx;
            partial_sums[out_off] = s;
        }
    }
}

}  // namespace tensa_infer_attn_detail

#define DEFINE_CUDA_INFER_ATTN_FAMILY(SUFFIX, ACT_T)                           \
    TENSA_KERNEL infer_rms_norm_##SUFFIX(                                      \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* x,                                                        \
        const ACT_T* w,                                                        \
        ACT_T* y,                                                              \
        InferNormParams p                                                      \
    ) {                                                                        \
        tensa_infer_attn_detail::rms_norm_impl<ACT_T>(                         \
            x, w, y, p, threadgroup_position_in_grid().x, thread_index_in_simdgroup() \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL infer_qk_norm_rope_scatter_kv_##SUFFIX(                       \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* qkv,                                                      \
        const ACT_T* q_norm_w,                                                 \
        const ACT_T* k_norm_w,                                                 \
        const uint* rope_offsets,                                              \
        const uint* write_slots,                                               \
        ACT_T* q_out,                                                          \
        ACT_T* k_pool,                                                         \
        ACT_T* v_pool,                                                         \
        InferQkRopeParams p                                                    \
    ) {                                                                        \
        tensa_infer_attn_detail::qk_norm_rope_scatter_kv_impl<ACT_T>(          \
            qkv, q_norm_w, k_norm_w, rope_offsets, write_slots,                \
            q_out, k_pool, v_pool, p, threadgroup_position_in_grid(),          \
            thread_index_in_threadgroup(), thread_index_in_simdgroup(),        \
            simdgroup_index_in_threadgroup()                                   \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL infer_paged_gqa_attn_##SUFFIX(                                \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* q,                                                        \
        const ACT_T* k_pool,                                                   \
        const ACT_T* v_pool,                                                   \
        const uint* slot_tables,                                               \
        const uint* seq_lens,                                                  \
        ACT_T* out,                                                            \
        InferPagedAttnParams p                                                 \
    ) {                                                                        \
        tensa_infer_attn_detail::paged_gqa_attn_impl<ACT_T>(                   \
            q, k_pool, v_pool, slot_tables, seq_lens, out, p,                  \
            threadgroup_position_in_grid(), thread_index_in_simdgroup()        \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL infer_causal_gqa_attn_##SUFFIX(                               \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* q,                                                        \
        const ACT_T* k_pool,                                                   \
        const ACT_T* v_pool,                                                   \
        ACT_T* out,                                                            \
        InferCausalAttnParams p                                                \
    ) {                                                                        \
        tensa_infer_attn_detail::causal_gqa_attn_impl<ACT_T>(                  \
            q, k_pool, v_pool, out, p, threadgroup_position_in_grid(),         \
            thread_index_in_simdgroup(), simdgroup_index_in_threadgroup()      \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL infer_residual_add_##SUFFIX(                                  \
        TENSA_GRID_PARAM,                                                      \
        ACT_T* x,                                                              \
        const ACT_T* delta,                                                    \
        uint count                                                             \
    ) {                                                                        \
        uint gid = thread_position_in_grid().x;                                \
        if (gid < count) {                                                     \
            x[gid] = ACT_T(static_cast<float>(x[gid]) + static_cast<float>(delta[gid])); \
        }                                                                      \
    }                                                                          \
    TENSA_KERNEL infer_copy_##SUFFIX(                                          \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* src,                                                      \
        ACT_T* dst,                                                            \
        uint count                                                             \
    ) {                                                                        \
        uint gid = thread_position_in_grid().x;                                \
        if (gid < count) {                                                     \
            dst[gid] = src[gid];                                               \
        }                                                                      \
    }                                                                          \
    TENSA_KERNEL infer_swiglu_split_##SUFFIX(                                  \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* gate_up,                                                  \
        ACT_T* out,                                                            \
        InferSwiGluParams p                                                    \
    ) {                                                                        \
        const uint3 gid = thread_position_in_grid();                           \
        if (gid.x >= p.inter || gid.y >= p.M) return;                          \
        ulong row_off = static_cast<ulong>(gid.y) * (p.inter * 2u);            \
        float g = static_cast<float>(gate_up[row_off + gid.x]);                \
        float u = static_cast<float>(gate_up[row_off + p.inter + gid.x]);      \
        out[static_cast<ulong>(gid.y) * p.inter + gid.x] = ACT_T(tensa_silu_f32(g) * u); \
    }                                                                          \
    TENSA_KERNEL infer_swiglu_interleaved_##SUFFIX(                            \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* gate_up_interleaved,                                      \
        ACT_T* out,                                                            \
        InferSwiGluParams p                                                    \
    ) {                                                                        \
        const uint3 gid = thread_position_in_grid();                           \
        if (gid.x >= p.inter || gid.y >= p.M) return;                          \
        ulong row_off = static_cast<ulong>(gid.y) * (p.inter * 2u);            \
        float g = static_cast<float>(gate_up_interleaved[row_off + gid.x * 2u]); \
        float u = static_cast<float>(gate_up_interleaved[row_off + gid.x * 2u + 1u]); \
        out[static_cast<ulong>(gid.y) * p.inter + gid.x] = ACT_T(tensa_silu_f32(g) * u); \
    }                                                                          \
    TENSA_KERNEL infer_lora_down_##SUFFIX(                                     \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* x,                                                        \
        const ACT_T* a_mat,                                                    \
        float* low,                                                            \
        InferLoraDownParams p                                                  \
    ) {                                                                        \
        tensa_infer_attn_detail::lora_down_impl<ACT_T>(                        \
            x, a_mat, low, p, threadgroup_position_in_grid(), thread_index_in_simdgroup() \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL infer_lora_up_add_##SUFFIX(                                   \
        TENSA_GRID_PARAM,                                                      \
        const float* low,                                                      \
        const ACT_T* b_mat,                                                    \
        ACT_T* y,                                                              \
        InferLoraUpAddParams p                                                 \
    ) {                                                                        \
        tensa_infer_attn_detail::lora_up_add_impl<ACT_T>(                      \
            low, b_mat, y, p, thread_position_in_grid()                        \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL infer_apply_sparse_biases_##SUFFIX(                           \
        TENSA_GRID_PARAM,                                                      \
        ACT_T* logits,                                                         \
        const InferSparseBiasEntry* entries,                                   \
        InferSparseBiasParams p                                                \
    ) {                                                                        \
        uint gid = thread_position_in_grid().x;                                \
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
        ulong idx = static_cast<ulong>(e.row) * p.vocab_size + e.col;          \
        logits[idx] = ACT_T(static_cast<float>(logits[idx]) + total_bias);     \
    }                                                                          \
    TENSA_KERNEL infer_argmax_stage1_##SUFFIX(                                 \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* logits,                                                   \
        float* partial_vals,                                                   \
        uint* partial_idxs,                                                    \
        InferArgmaxParams p                                                    \
    ) {                                                                        \
        tensa_infer_attn_detail::argmax_stage1_impl<ACT_T>(                    \
            logits, partial_vals, partial_idxs, p,                             \
            threadgroup_position_in_grid(), thread_index_in_threadgroup(),     \
            thread_index_in_simdgroup(), simdgroup_index_in_threadgroup()      \
        );                                                                     \
    }                                                                          \
    TENSA_KERNEL infer_argmax_lse_stage1_##SUFFIX(                             \
        TENSA_GRID_PARAM,                                                      \
        const ACT_T* logits,                                                   \
        float* partial_vals,                                                   \
        uint* partial_idxs,                                                    \
        float* partial_sums,                                                   \
        InferArgmaxParams p                                                    \
    ) {                                                                        \
        tensa_infer_attn_detail::argmax_lse_stage1_impl<ACT_T>(                \
            logits, partial_vals, partial_idxs, partial_sums, p,               \
            threadgroup_position_in_grid(), thread_index_in_threadgroup(),     \
            thread_index_in_simdgroup(), simdgroup_index_in_threadgroup()      \
        );                                                                     \
    }

DEFINE_CUDA_INFER_ATTN_FAMILY(f16, half)
DEFINE_CUDA_INFER_ATTN_FAMILY(bf16, bfloat)

TENSA_KERNEL infer_argmax_stage2_f32(
    TENSA_GRID_PARAM,
    const float* partial_vals,
    const uint* partial_idxs,
    uint* out_ids,
    InferArgmaxParams p
) {
    uint m = threadgroup_position_in_grid().y;
    if (m >= p.M) return;
    uint tid = thread_index_in_threadgroup();
    uint lane = thread_index_in_simdgroup();
    uint sg = simdgroup_index_in_threadgroup();

    const float* vals = partial_vals + static_cast<ulong>(m) * p.num_blocks;
    const uint* idxs = partial_idxs + static_cast<ulong>(m) * p.num_blocks;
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

    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sg_v[8];
    __shared__ uint sg_i[8];
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
    }
    __syncthreads();

    if (sg == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        for (uint offset = 4u; offset > 0u; offset >>= 1) {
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

TENSA_KERNEL infer_argmax_lse_stage2_f32(
    TENSA_GRID_PARAM,
    const float* partial_vals,
    const uint* partial_idxs,
    const float* partial_sums,
    uint* out_ids,
    float* out_lps,
    InferArgmaxParams p
) {
    uint m = threadgroup_position_in_grid().y;
    if (m >= p.M) return;
    uint tid = thread_index_in_threadgroup();
    uint lane = thread_index_in_simdgroup();
    uint sg = simdgroup_index_in_threadgroup();

    const float* vals = partial_vals + static_cast<ulong>(m) * p.num_blocks;
    const uint* idxs = partial_idxs + static_cast<ulong>(m) * p.num_blocks;
    const float* sums = partial_sums + static_cast<ulong>(m) * p.num_blocks;

    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    float sum_e = 0.0f;
    for (uint i = tid; i < p.num_blocks; i += 256u) {
        float ov = vals[i];
        uint oi = idxs[i];
        float os = sums[i];
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            float scale = (best_v == -INFINITY) ? 0.0f : expf(best_v - ov);
            sum_e = os + sum_e * scale;
            best_v = ov;
            best_i = oi;
        } else if (ov != -INFINITY && best_v != -INFINITY) {
            sum_e += os * expf(ov - best_v);
        }
    }

    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        float os = simd_shuffle_down(sum_e, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            float scale = (best_v == -INFINITY) ? 0.0f : expf(best_v - ov);
            sum_e = os + sum_e * scale;
            best_v = ov;
            best_i = oi;
        } else if (ov != -INFINITY && best_v != -INFINITY) {
            sum_e += os * expf(ov - best_v);
        }
    }

    __shared__ float sg_v[8];
    __shared__ uint sg_i[8];
    __shared__ float sg_s[8];
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
        sg_s[sg] = sum_e;
    }
    __syncthreads();

    if (sg == 0u) {
        float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        float s = (lane < 8u) ? sg_s[lane] : 0.0f;
        for (uint offset = 4u; offset > 0u; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            float os = simd_shuffle_down(s, offset);
            if (ov > v || (ov == v && oi < idx)) {
                float scale = (v == -INFINITY) ? 0.0f : expf(v - ov);
                s = os + s * scale;
                v = ov;
                idx = oi;
            } else if (ov != -INFINITY && v != -INFINITY) {
                s += os * expf(ov - v);
            }
        }
        if (lane == 0u) {
            out_ids[m] = (idx == 0xFFFFFFFFu) ? 0u : idx;
            out_lps[m] = (s > 0.0f) ? -logf(s) : 0.0f;
        }
    }
}

namespace tensa_infer_attn_detail {
template <typename ActT>
static __device__ __forceinline__ void sample_topk_impl(
    const ActT* logits,
    uint* out_id,
    const InferSampleTopKParams p,
    uint tid,
    uint lane,
    uint sg
) {
    float r[16];
    uint slots = (p.N + 255u) >> 8u;
    if (slots > 16u) slots = 16u;
    for (uint s = 0u; s < 16u; ++s) {
        uint idx = tid + s * 256u;
        r[s] = (idx < p.N) ? infer_act_to_f32(logits[idx]) : -INFINITY;
    }

    uint k_lim = (p.top_k < 1u) ? 1u : ((p.top_k > 64u) ? 64u : p.top_k);
    if (k_lim > p.N) k_lim = p.N;

    __shared__ float sg_v[8];
    __shared__ uint sg_i[8];
    __shared__ float top_v[64];
    __shared__ uint top_i[64];
    __shared__ uint picked_idx;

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
        for (uint offset = 16u; offset > 0u; offset >>= 1) {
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
        __syncthreads();

        if (sg == 0u) {
            float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
            uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
            for (uint offset = 4u; offset > 0u; offset >>= 1) {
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
        __syncthreads();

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
                float w = expf(top_v[k] * p.inv_temperature - max_v);
                weights[k] = w;
                sum += w;
            }
        }
        unsigned long long z =
            (static_cast<unsigned long long>(p.seed_hi) << 32u) |
            static_cast<unsigned long long>(p.seed_lo);
        z += 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        z = z ^ (z >> 31u);
        float u = static_cast<float>(static_cast<uint>(z >> 40u)) * (1.0f / 16777216.0f);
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
} // namespace tensa_infer_attn_detail

TENSA_KERNEL infer_sample_topk_f16(
    TENSA_GRID_PARAM,
    const half* logits,
    uint* out_id,
    InferSampleTopKParams p
) {
    tensa_infer_attn_detail::sample_topk_impl<half>(
        logits, out_id, p,
        thread_index_in_threadgroup(),
        thread_index_in_simdgroup(),
        simdgroup_index_in_threadgroup()
    );
}

TENSA_KERNEL infer_sample_topk_bf16(
    TENSA_GRID_PARAM,
    const bfloat* logits,
    uint* out_id,
    InferSampleTopKParams p
) {
    tensa_infer_attn_detail::sample_topk_impl<bfloat>(
        logits, out_id, p,
        thread_index_in_threadgroup(),
        thread_index_in_simdgroup(),
        simdgroup_index_in_threadgroup()
    );
}

namespace tensa_infer_attn_detail {
template <typename ActT>
static __device__ __forceinline__ void sample_codec0_impl(
    const ActT* logits,
    const uint* seen_bits,
    uint* out_id,
    const InferSampleCodec0Params p,
    uint tid,
    uint lane,
    uint sg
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

    uint k_lim = (p.inv_temperature <= 0.0f)
        ? 1u
        : ((p.top_k < 1u) ? 1u : ((p.top_k > 64u) ? 64u : p.top_k));
    if (k_lim > p.n_acoustic) k_lim = p.n_acoustic;

    __shared__ float sg_v[8];
    __shared__ uint sg_i[8];
    __shared__ float top_v[64];
    __shared__ uint top_i[64];
    __shared__ uint picked_idx;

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
        for (uint offset = 16u; offset > 0u; offset >>= 1) {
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
        __syncthreads();

        if (sg == 0u) {
            float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
            uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
            for (uint offset = 4u; offset > 0u; offset >>= 1) {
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
        __syncthreads();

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
                    float w = expf(top_v[k] * p.inv_temperature - max_v);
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
                    eff_k = (keep > 1u) ? keep : 1u;
                    sum = 0.0f;
                    for (uint k = 0u; k < eff_k; ++k) {
                        sum += weights[k];
                    }
                }
                unsigned long long z =
                    (static_cast<unsigned long long>(p.seed_hi) << 32u) |
                    static_cast<unsigned long long>(p.seed_lo);
                z += 0x9E3779B97F4A7C15ull;
                z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
                z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
                z = z ^ (z >> 31u);
                float u = static_cast<float>(static_cast<uint>(z >> 40u)) * (1.0f / 16777216.0f);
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
} // namespace tensa_infer_attn_detail

TENSA_KERNEL infer_sample_codec0_f16(
    TENSA_GRID_PARAM,
    const half* logits,
    const uint* seen_bits,
    uint* out_id,
    InferSampleCodec0Params p
) {
    tensa_infer_attn_detail::sample_codec0_impl<half>(
        logits, seen_bits, out_id, p,
        thread_index_in_threadgroup(),
        thread_index_in_simdgroup(),
        simdgroup_index_in_threadgroup()
    );
}

TENSA_KERNEL infer_sample_codec0_bf16(
    TENSA_GRID_PARAM,
    const bfloat* logits,
    const uint* seen_bits,
    uint* out_id,
    InferSampleCodec0Params p
) {
    tensa_infer_attn_detail::sample_codec0_impl<bfloat>(
        logits, seen_bits, out_id, p,
        thread_index_in_threadgroup(),
        thread_index_in_simdgroup(),
        simdgroup_index_in_threadgroup()
    );
}
