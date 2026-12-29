// CUDA port of crates/metal-runtime/shaders/qsa_ops.metal (QSA: Qwen Sparse Attention).
//   1. qsa_qk_norm_rope_kv_write_native: Q/K RMSNorm + partial NeoX RoPE from the fused
//      in_proj, writes q_out[S, HQ, D] and appends K/V straight into kv_cache[HK, max_ctx, D].
//   2. qsa_dense_sdpa_gated_native / qsa_indexed_sdpa_gated_native: single-pass flash-decoding
//      GQA attention (8 warps split the KV positions, shared-memory online-softmax merge) with the
//      fused out * sigmoid(gate) epilogue; the indexed variant attends only to tok_indices rows.
//   3. qsa_dense_sdpa_prefill_gqa8_native / qsa_indexed_sdpa_prefill_gqa8_native: one block per
//      (KV head, token); the 8 warps own the 8 query heads of the GQA group and share K/V tiles
//      staged in shared memory (D == 256, group == 8).
#include "common.cuh"

namespace qsa_ops_detail {

typedef unsigned long long usize;

// Byte-identical to the Rust #[repr(C)] QsaParams (crates/backend/src/params.rs).
struct QsaParams {
    uint S;
    uint HQ;
    uint HK;
    uint D;
    uint in_stride;
    uint k_off;
    uint v_off;
    uint rotary_dim;
    uint offset;
    uint max_ctx;
    float eps;
    float log_theta_inv;
    float scale;
};

// Matches the launcher-local #[repr(C)] QsaSparseParams { base, sel_k }.
struct QsaSparseParams {
    QsaParams base;
    uint sel_k;
};

constexpr uint NSG = 8;
constexpr float LOG2E = 1.4426950408889634f;

struct F4 {
    float x, y, z, w;
};

__device__ __forceinline__ float neg_inf() { return __uint_as_float(0xff800000u); }

__device__ __forceinline__ float bf_lo(uint w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint w) { return __uint_as_float(w & 0xffff0000u); }

__device__ __forceinline__ float qsa_fast_exp2f(float x) {
    float out;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float qsa_fast_expf(float x) {
    return qsa_fast_exp2f(x * LOG2E);
}

// Metal bfloat4 load (8-byte aligned, the same alignment the Metal kernel relies on).
// Note: called on both global KV cache and `__shared__` k_tile/v_tile, so never use `__ldg` here!
__device__ __forceinline__ F4 load_bf16x4(const bfloat* ptr) {
    const uint2 u = *reinterpret_cast<const uint2*>(ptr);
    return F4{bf_lo(u.x), bf_hi(u.x), bf_lo(u.y), bf_hi(u.y)};
}

__device__ __forceinline__ void store_bf16x4(bfloat* ptr, float a, float b, float c, float d) {
    uint2 u;
    u.x = static_cast<uint>(q4_f32_to_bf16(a)) | (static_cast<uint>(q4_f32_to_bf16(b)) << 16);
    u.y = static_cast<uint>(q4_f32_to_bf16(c)) | (static_cast<uint>(q4_f32_to_bf16(d)) << 16);
    *reinterpret_cast<uint2*>(ptr) = u;
}

__device__ __forceinline__ void copy_bf16x4(bfloat* dst, const bfloat* src) {
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
}

__device__ __forceinline__ float dot8(const float* q, F4 a, F4 b) {
    return fmaf(q[0], a.x, fmaf(q[1], a.y, fmaf(q[2], a.z, fmaf(q[3], a.w,
           fmaf(q[4], b.x, fmaf(q[5], b.y, fmaf(q[6], b.z, q[7] * b.w)))))));
}

// ---------------------------------------------------------------------------------------------
// 1. Q/K RMSNorm + partial NeoX RoPE + direct KV-cache write. One warp per (head slot, token).
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void qk_norm_rope_kv_write_at(const bfloat* __restrict__ proj_all,
                                                         const bfloat* __restrict__ q_w,
                                                         const bfloat* __restrict__ k_w,
                                                         bfloat* __restrict__ q_out,
                                                         bfloat* __restrict__ k_cache,
                                                         bfloat* __restrict__ v_cache,
                                                         const QsaParams& p, uint lane,
                                                         uint head_slot, uint s, uint rope_pos,
                                                         uint kv_pos) {
    const usize tok_base = usize(s) * usize(p.in_stride);

    if (head_slot >= p.HQ + p.HK) {
        // V head: 4-wide bf16 copy into v_cache[vh, kv_pos, 0..D].
        const uint vh = head_slot - (p.HQ + p.HK);
        const bfloat* v_in = proj_all + tok_base + p.v_off + usize(vh) * usize(p.D);
        bfloat* v_dst = v_cache + (usize(vh) * usize(p.max_ctx) + usize(kv_pos)) * usize(p.D);
        const uint d4 = p.D >> 2;
        for (uint i = lane; i < d4; i += 32) {
            copy_bf16x4(v_dst + i * 4u, v_in + i * 4u);
        }
        return;
    }

    const bool is_q = head_slot < p.HQ;
    const uint h_idx = is_q ? head_slot : (head_slot - p.HQ);
    const bfloat* in_ptr = is_q ? (proj_all + tok_base + usize(h_idx) * usize(2 * p.D))
                                : (proj_all + tok_base + p.k_off + usize(h_idx) * usize(p.D));
    const bfloat* w_ptr = is_q ? q_w : k_w;
    bfloat* out_ptr = is_q
        ? (q_out + (usize(s) * usize(p.HQ) + usize(h_idx)) * usize(p.D))
        : (k_cache + (usize(h_idx) * usize(p.max_ctx) + usize(kv_pos)) * usize(p.D));

    if (p.D == 256 && p.rotary_dim == 64) {
        // Fast path: the 8 input values per lane stay in registers.
        float xv[8];
        float sq = 0.0f;
#pragma unroll
        for (uint i = 0; i < 8; ++i) {
            const float v = in_ptr[lane + i * 32];
            xv[i] = v;
            sq = fmaf(v, v, sq);
        }
        const float inv_rms = rsqrtf(simd_sum(sq) * (1.0f / 256.0f) + p.eps);
        const float x0 = xv[0] * inv_rms * float(w_ptr[lane]);
        const float x1 = xv[1] * inv_rms * float(w_ptr[lane + 32]);
        const float angle = float(rope_pos) * exp2f(float(lane) * p.log_theta_inv);
        float s_val;
        float c_val;
        sincosf(angle, &s_val, &c_val);
        out_ptr[lane] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[lane + 32] = bfloat(x0 * s_val + x1 * c_val);
#pragma unroll
        for (uint i = 2; i < 8; ++i) {
            const uint d = lane + i * 32;
            out_ptr[d] = bfloat(xv[i] * inv_rms * float(w_ptr[d]));
        }
        return;
    }

    float sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32) {
        const float v = in_ptr[d];
        sq = fmaf(v, v, sq);
    }
    const float inv_rms = rsqrtf(simd_sum(sq) / float(p.D) + p.eps);

    const float pos = float(rope_pos);
    const uint half_rot = p.rotary_dim >> 1;
    for (uint j = lane; j < half_rot; j += 32) {
        const float x0 = float(in_ptr[j]) * inv_rms * float(w_ptr[j]);
        const float x1 = float(in_ptr[j + half_rot]) * inv_rms * float(w_ptr[j + half_rot]);
        const float angle = pos * exp2f(float(j) * p.log_theta_inv);
        float s_val;
        float c_val;
        sincosf(angle, &s_val, &c_val);
        out_ptr[j] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[j + half_rot] = bfloat(x0 * s_val + x1 * c_val);
    }
    for (uint d = p.rotary_dim + lane; d < p.D; d += 32) {
        out_ptr[d] = bfloat(float(in_ptr[d]) * inv_rms * float(w_ptr[d]));
    }
}

__device__ __forceinline__ void qk_norm_rope_kv_write(const bfloat* __restrict__ proj_all,
                                                      const bfloat* __restrict__ q_w,
                                                      const bfloat* __restrict__ k_w,
                                                      bfloat* __restrict__ q_out,
                                                      bfloat* __restrict__ k_cache,
                                                      bfloat* __restrict__ v_cache,
                                                      const QsaParams& p, uint lane,
                                                      uint head_slot, uint s) {
    const uint pos = p.offset + s;
    qk_norm_rope_kv_write_at(proj_all, q_w, k_w, q_out, k_cache, v_cache, p, lane, head_slot, s,
                             pos, pos);
}

// ---------------------------------------------------------------------------------------------
// 2. Flash-decoding GQA attention + fused sigmoid gate. Block = 8 warps for one (query head,
//    token); warp sg_id handles KV positions sg_id, sg_id + 8, ... (dense) or selected slots
//    j = sg_id, sg_id + 8, ... of tok_indices (indexed), then the partial softmax states are
//    merged through shared memory by warp 0.
// ---------------------------------------------------------------------------------------------
template <bool INDEXED>
__device__ __forceinline__ void sdpa_decode_gated(const bfloat* __restrict__ q_in,
                                                  const bfloat* __restrict__ k_cache,
                                                  const bfloat* __restrict__ v_cache,
                                                  const bfloat* __restrict__ proj_all,
                                                  const int* __restrict__ tok_indices,
                                                  bfloat* __restrict__ out, const QsaParams& p,
                                                  uint sel_k, uint3 tgid) {
    __shared__ float tg_m[NSG];
    __shared__ float tg_l[NSG];
    __shared__ float tg_o[NSG][256];

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint hq = tgid.y;
    const uint s = tgid.z;
    if (hq >= p.HQ || s >= p.S) {
        return;  // uniform across the block
    }

    const uint group = p.HQ / p.HK;
    const uint hk = hq / group;
    const uint elems = p.D >> 5;  // 8 for D = 256, 4 for D = 128
    const uint d_off = lane * elems;

    const bfloat* q_ptr = q_in + (usize(s) * usize(p.HQ) + usize(hq)) * usize(p.D);
    float qv[8];
    float o_acc[8];
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
        qv[i] = 0.0f;
        o_acc[i] = 0.0f;
    }
    const float q_scale2 = p.scale * LOG2E;
    if (p.D == 256) {
        const F4 q0 = load_bf16x4(q_ptr + d_off);
        const F4 q1 = load_bf16x4(q_ptr + d_off + 4);
        qv[0] = q0.x * q_scale2; qv[1] = q0.y * q_scale2;
        qv[2] = q0.z * q_scale2; qv[3] = q0.w * q_scale2;
        qv[4] = q1.x * q_scale2; qv[5] = q1.y * q_scale2;
        qv[6] = q1.z * q_scale2; qv[7] = q1.w * q_scale2;
    } else {
        for (uint i = 0; i < elems; ++i) {
            qv[i] = float(q_ptr[d_off + i]) * q_scale2;
        }
    }

    const usize kv_head_base = usize(hk) * usize(p.max_ctx) * usize(p.D);
    const int* idx_row = tok_indices + usize(s) * usize(sel_k);
    const uint n_iter = INDEXED ? sel_k : (p.offset + s + 1);
    float m_max = neg_inf();
    float l_sum = 0.0f;

    for (uint j = sg_id; j < n_iter; j += NSG) {
        uint t = j;
        if (INDEXED) {
            const int ti = idx_row[j];
            if (ti < 0) {
                continue;  // warp-uniform: every lane of the warp reads the same slot
            }
            t = static_cast<uint>(ti);
        }
        const bfloat* kp = k_cache + kv_head_base + usize(t) * usize(p.D);
        const bfloat* vp = v_cache + kv_head_base + usize(t) * usize(p.D);

        float dot = 0.0f;
        if (p.D == 256) {
            dot = dot8(qv, load_bf16x4(kp + d_off), load_bf16x4(kp + d_off + 4));
        } else {
            for (uint i = 0; i < elems; ++i) {
                dot = fmaf(qv[i], float(kp[d_off + i]), dot);
            }
        }
        const float score = simd_sum(dot);

        const float new_m = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? qsa_fast_exp2f(m_max - new_m) : 0.0f;
        const float w = qsa_fast_exp2f(score - new_m);
        l_sum = fmaf(l_sum, alpha, w);
        m_max = new_m;

        if (p.D == 256) {
            const F4 va = load_bf16x4(vp + d_off);
            const F4 vb = load_bf16x4(vp + d_off + 4);
            o_acc[0] = fmaf(o_acc[0], alpha, w * va.x);
            o_acc[1] = fmaf(o_acc[1], alpha, w * va.y);
            o_acc[2] = fmaf(o_acc[2], alpha, w * va.z);
            o_acc[3] = fmaf(o_acc[3], alpha, w * va.w);
            o_acc[4] = fmaf(o_acc[4], alpha, w * vb.x);
            o_acc[5] = fmaf(o_acc[5], alpha, w * vb.y);
            o_acc[6] = fmaf(o_acc[6], alpha, w * vb.z);
            o_acc[7] = fmaf(o_acc[7], alpha, w * vb.w);
        } else {
            for (uint i = 0; i < elems; ++i) {
                o_acc[i] = fmaf(o_acc[i], alpha, w * float(vp[d_off + i]));
            }
        }
    }

    if (lane == 0) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    for (uint i = 0; i < elems; ++i) {
        tg_o[sg_id][d_off + i] = o_acc[i];
    }
    threadgroup_barrier_all();

    if (sg_id == 0) {
        float g_max = neg_inf();
#pragma unroll
        for (uint k = 0; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) {
                g_max = fmaxf(g_max, tg_m[k]);
            }
        }
        float g_l = 0.0f;
        float scales[NSG];
#pragma unroll
        for (uint k = 0; k < NSG; ++k) {
            const float sc = (tg_l[k] > 0.0f) ? qsa_fast_exp2f(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fmaf(tg_l[k], sc, g_l);
        }
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

        const bfloat* gate_ptr =
            proj_all + usize(s) * usize(p.in_stride) + usize(hq) * usize(2 * p.D) + p.D;
        bfloat* out_ptr = out + usize(s) * usize(p.HQ * p.D) + usize(hq) * usize(p.D);

        for (uint i = 0; i < elems; ++i) {
            const uint d = d_off + i;
            float acc = 0.0f;
#pragma unroll
            for (uint k = 0; k < NSG; ++k) {
                acc = fmaf(tg_o[k][d], scales[k], acc);
            }
            const float gv = gate_ptr[d];
            const float sig = 1.0f / (1.0f + expf(-gv));
            out_ptr[d] = bfloat((acc * inv_l) * sig);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 3. Prefill GQA-8 shared-KV attention helpers (D == 256, warp sg_id owns hq = hk * 8 + sg_id).
// ---------------------------------------------------------------------------------------------

// Loads this lane's 8 query elements pre-scaled by scale * log2(e) (base-2 softmax).
__device__ __forceinline__ void gqa8_load_q(const bfloat* __restrict__ q_in, const QsaParams& p,
                                            uint s, uint hq, uint d_off, float* qv) {
    const float q_scale2 = p.scale * LOG2E;
    const bfloat* q_ptr = q_in + (usize(s) * usize(p.HQ) + usize(hq)) * 256u + d_off;
    const F4 qa = load_bf16x4(q_ptr);
    const F4 qb = load_bf16x4(q_ptr + 4);
    qv[0] = qa.x * q_scale2; qv[1] = qa.y * q_scale2;
    qv[2] = qa.z * q_scale2; qv[3] = qa.w * q_scale2;
    qv[4] = qb.x * q_scale2; qv[5] = qb.y * q_scale2;
    qv[6] = qb.z * q_scale2; qv[7] = qb.w * q_scale2;
}

// Stages this lane's 8 K and 8 V elements of KV position t into shared tile row "row".
__device__ __forceinline__ void gqa8_stage_kv(const bfloat* __restrict__ k_cache,
                                              const bfloat* __restrict__ v_cache,
                                              usize kv_head_base, uint t, uint row, uint d_off,
                                              bfloat* k_tile, bfloat* v_tile) {
    const bfloat* ks = k_cache + kv_head_base + usize(t) * 256u + d_off;
    const bfloat* vs = v_cache + kv_head_base + usize(t) * 256u + d_off;
    bfloat* kd = k_tile + row * 256u + d_off;
    bfloat* vd = v_tile + row * 256u + d_off;
    copy_bf16x4(kd, ks);
    copy_bf16x4(kd + 4, ks + 4);
    copy_bf16x4(vd, vs);
    copy_bf16x4(vd + 4, vs + 4);
}

// Score of tile row j (two interleaved FMA chains, exactly like the Metal kernel).
__device__ __forceinline__ float gqa8_score(const float* qv, const bfloat* k_tile, uint j,
                                            uint d_off) {
    const F4 ka = load_bf16x4(k_tile + j * 256u + d_off);
    const F4 kb = load_bf16x4(k_tile + j * 256u + d_off + 4);
    const float d0 = fmaf(qv[0], ka.x, fmaf(qv[2], ka.z, fmaf(qv[4], kb.x, qv[6] * kb.z)));
    const float d1 = fmaf(qv[1], ka.y, fmaf(qv[3], ka.w, fmaf(qv[5], kb.y, qv[7] * kb.w)));
    return simd_sum(d0 + d1);
}

__device__ __forceinline__ void gqa8_accumulate_v(float* o, float w, const bfloat* v_tile, uint j,
                                                  uint d_off) {
    const F4 va = load_bf16x4(v_tile + j * 256u + d_off);
    const F4 vb = load_bf16x4(v_tile + j * 256u + d_off + 4);
    o[0] = fmaf(w, va.x, o[0]);
    o[1] = fmaf(w, va.y, o[1]);
    o[2] = fmaf(w, va.z, o[2]);
    o[3] = fmaf(w, va.w, o[3]);
    o[4] = fmaf(w, vb.x, o[4]);
    o[5] = fmaf(w, vb.y, o[5]);
    o[6] = fmaf(w, vb.z, o[6]);
    o[7] = fmaf(w, vb.w, o[7]);
}

__device__ __forceinline__ void gqa8_rescale(float* o, float& l_sum, float& m_max, float new_m) {
    const float alpha = (l_sum > 0.0f) ? qsa_fast_exp2f(m_max - new_m) : 0.0f;
    l_sum *= alpha;
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
        o[i] *= alpha;
    }
    m_max = new_m;
}

// out[s, hq, d_off..d_off+8] = (o / l) * sigmoid(gate).
__device__ __forceinline__ void gqa8_store_gated(const bfloat* __restrict__ proj_all,
                                                 bfloat* __restrict__ out, const QsaParams& p,
                                                 uint s, uint hq, uint d_off, const float* o,
                                                 float l_sum) {
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const bfloat* g_ptr = proj_all + usize(s) * usize(p.in_stride) + usize(hq) * 512u + 256u + d_off;
    const F4 ga = load_bf16x4(g_ptr);
    const F4 gb = load_bf16x4(g_ptr + 4);
    bfloat* out_ptr = out + usize(s) * usize(p.HQ) * 256u + usize(hq) * 256u + d_off;
    store_bf16x4(out_ptr, (o[0] * inv_l) / (1.0f + expf(-ga.x)),
                 (o[1] * inv_l) / (1.0f + expf(-ga.y)), (o[2] * inv_l) / (1.0f + expf(-ga.z)),
                 (o[3] * inv_l) / (1.0f + expf(-ga.w)));
    store_bf16x4(out_ptr + 4, (o[4] * inv_l) / (1.0f + expf(-gb.x)),
                 (o[5] * inv_l) / (1.0f + expf(-gb.y)), (o[6] * inv_l) / (1.0f + expf(-gb.z)),
                 (o[7] * inv_l) / (1.0f + expf(-gb.w)));
}

}  // namespace qsa_ops_detail

// Grid: (32, round_up(HQ + 2 * HK, 4), S) threads, block (32, 4, 1): one warp per head slot.
Q4_KERNEL qsa_qk_norm_rope_kv_write_native(Q4_GRID_PARAM, const bfloat* __restrict__ proj_all,
                                           const bfloat* __restrict__ q_w,
                                           const bfloat* __restrict__ k_w,
                                           bfloat* __restrict__ q_out,
                                           bfloat* __restrict__ k_cache,
                                           bfloat* __restrict__ v_cache,
                                           const qsa_ops_detail::QsaParams p) {
    // A warp spans exactly one (head_slot, s) row, so out-of-grid exits are warp-uniform.
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;
    }
    const uint3 gid = thread_position_in_grid();
    const uint head_slot = gid.y;
    const uint s = gid.z;
    if (s >= p.S || head_slot >= p.HQ + 2 * p.HK) {
        return;
    }
    qsa_ops_detail::qk_norm_rope_kv_write(proj_all, q_w, k_w, q_out, k_cache, v_cache, p,
                                          thread_index_in_simdgroup(), head_slot, s);
}

// Grid (threadgroups): (1, HQ, S), block (256, 1, 1).
Q4_KERNEL qsa_dense_sdpa_gated_native(Q4_GRID_PARAM, const bfloat* __restrict__ q_in,
                                      const bfloat* __restrict__ k_cache,
                                      const bfloat* __restrict__ v_cache,
                                      const bfloat* __restrict__ proj_all,
                                      bfloat* __restrict__ out,
                                      const qsa_ops_detail::QsaParams p) {
    (void)q4_threads_per_grid;
    qsa_ops_detail::sdpa_decode_gated<false>(q_in, k_cache, v_cache, proj_all, nullptr, out, p, 0u,
                                             threadgroup_position_in_grid());
}

// Grid (threadgroups): (1, HQ, S), block (256, 1, 1).
Q4_KERNEL qsa_indexed_sdpa_gated_native(Q4_GRID_PARAM, const bfloat* __restrict__ q_in,
                                        const bfloat* __restrict__ k_cache,
                                        const bfloat* __restrict__ v_cache,
                                        const bfloat* __restrict__ proj_all,
                                        const int* __restrict__ tok_indices,
                                        bfloat* __restrict__ out,
                                        const qsa_ops_detail::QsaSparseParams sp) {
    (void)q4_threads_per_grid;
    qsa_ops_detail::sdpa_decode_gated<true>(q_in, k_cache, v_cache, proj_all, tok_indices, out,
                                            sp.base, sp.sel_k, threadgroup_position_in_grid());
}

// Grid (threadgroups): (1, HK, S), block (256, 1, 1). Requires D == 256 and HQ == 8 * HK.
Q4_KERNEL qsa_dense_sdpa_prefill_gqa8_native(Q4_GRID_PARAM, const bfloat* __restrict__ q_in,
                                             const bfloat* __restrict__ k_cache,
                                             const bfloat* __restrict__ v_cache,
                                             const bfloat* __restrict__ proj_all,
                                             bfloat* __restrict__ out,
                                             const qsa_ops_detail::QsaParams p) {
    using namespace qsa_ops_detail;
    (void)q4_threads_per_grid;
    __shared__ __align__(16) bfloat k_tile[8 * 256];
    __shared__ __align__(16) bfloat v_tile[8 * 256];

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint3 tgid = threadgroup_position_in_grid();
    const uint hk = tgid.y;
    const uint s = tgid.z;
    if (hk >= p.HK || s >= p.S) {
        return;  // uniform across the block
    }

    const uint hq = hk * 8u + sg_id;
    const uint d_off = lane * 8u;
    float qv[8];
    gqa8_load_q(q_in, p, s, hq, d_off, qv);

    float o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = neg_inf();
    float l_sum = 0.0f;

    const uint kv_len = p.offset + s + 1u;
    const usize kv_head_base = usize(hk) * usize(p.max_ctx) * 256u;

    for (uint t0 = 0u; t0 < kv_len; t0 += 8u) {
        const uint t_load = t0 + sg_id;
        if (t_load < kv_len) {
            gqa8_stage_kv(k_cache, v_cache, kv_head_base, t_load, sg_id, d_off, k_tile, v_tile);
        }
        threadgroup_barrier_all();

        // Tile-level base-2 softmax: all scores first, then one rescale per 8 tokens.
        const uint tile_cnt = min(8u, kv_len - t0);
        float scores[8];
        float tile_max = neg_inf();
        for (uint j = 0u; j < tile_cnt; ++j) {
            const float sc = gqa8_score(qv, k_tile, j, d_off);
            scores[j] = sc;
            tile_max = fmaxf(tile_max, sc);
        }

        const float new_m = fmaxf(m_max, tile_max);
        gqa8_rescale(o, l_sum, m_max, new_m);

        for (uint j = 0u; j < tile_cnt; ++j) {
            const float w = qsa_fast_exp2f(scores[j] - new_m);
            l_sum += w;
            gqa8_accumulate_v(o, w, v_tile, j, d_off);
        }
        threadgroup_barrier_all();
    }

    gqa8_store_gated(proj_all, out, p, s, hq, d_off, o, l_sum);
}

// Grid (threadgroups): (1, HK, S), block (256, 1, 1). Requires D == 256 and HQ == 8 * HK.
Q4_KERNEL qsa_indexed_sdpa_prefill_gqa8_native(Q4_GRID_PARAM, const bfloat* __restrict__ q_in,
                                               const bfloat* __restrict__ k_cache,
                                               const bfloat* __restrict__ v_cache,
                                               const bfloat* __restrict__ proj_all,
                                               const int* __restrict__ tok_indices,
                                               bfloat* __restrict__ out,
                                               const qsa_ops_detail::QsaSparseParams sp) {
    using namespace qsa_ops_detail;
    (void)q4_threads_per_grid;
    __shared__ __align__(16) bfloat k_tile[8 * 256];
    __shared__ __align__(16) bfloat v_tile[8 * 256];
    __shared__ int t_tile[8];

    const QsaParams& p = sp.base;
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint3 tgid = threadgroup_position_in_grid();
    const uint hk = tgid.y;
    const uint s = tgid.z;
    if (hk >= p.HK || s >= p.S) {
        return;  // uniform across the block
    }

    const uint hq = hk * 8u + sg_id;
    const uint d_off = lane * 8u;
    float qv[8];
    gqa8_load_q(q_in, p, s, hq, d_off, qv);

    float o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = neg_inf();
    float l_sum = 0.0f;

    const usize kv_head_base = usize(hk) * usize(p.max_ctx) * 256u;
    const int* idx_row = tok_indices + usize(s) * usize(sp.sel_k);

    for (uint j0 = 0u; j0 < sp.sel_k; j0 += 8u) {
        const int t = ((j0 + sg_id) < sp.sel_k) ? idx_row[j0 + sg_id] : -1;
        if (lane == 0) {
            t_tile[sg_id] = t;
        }
        if (t >= 0) {
            gqa8_stage_kv(k_cache, v_cache, kv_head_base, static_cast<uint>(t), sg_id, d_off,
                          k_tile, v_tile);
        }
        threadgroup_barrier_all();

        float scores[8];
        float tile_max = neg_inf();
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if (t_tile[j] < 0) {
                scores[j] = neg_inf();
                continue;
            }
            const float sc = gqa8_score(qv, k_tile, j, d_off);
            scores[j] = sc;
            tile_max = fmaxf(tile_max, sc);
        }

        if (tile_max > neg_inf()) {
            const float new_m = fmaxf(m_max, tile_max);
            gqa8_rescale(o, l_sum, m_max, new_m);
#pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (t_tile[j] < 0) {
                    continue;
                }
                const float w = exp2f(scores[j] - new_m);
                l_sum += w;
                gqa8_accumulate_v(o, w, v_tile, j, d_off);
            }
        }
        threadgroup_barrier_all();
    }

    gqa8_store_gated(proj_all, out, p, s, hq, d_off, o, l_sum);
}

namespace qsa_ops_detail {

// Byte-identical to Rust `#[repr(C)] QsaSlotDesc` (48 bytes, 8-byte aligned).
struct QsaSlotDesc {
    unsigned long long k_cache;
    unsigned long long v_cache;
    unsigned long long pending_k;
    unsigned long long block_keys;
    uint offset;
    uint max_ctx;
    uint n_blocks;
    uint _pad;
};

}  // namespace qsa_ops_detail

// 4. Batched pointer-table Q/K RMSNorm + partial NeoX RoPE + direct KV-cache append across B
//    heterogeneous slots in ONE launch (reads per-slot `k_cache`, `v_cache`, `offset`, `max_ctx`).
//    dispatch_threads grid (32, ceil((HQ + 2*HK)/4)*4, B), threadgroup (32, 4, 1).
Q4_KERNEL qsa_qk_norm_rope_kv_write_batched_native(Q4_GRID_PARAM, const bfloat* __restrict__ proj_all,
                                                   const bfloat* __restrict__ q_w,
                                                   const bfloat* __restrict__ k_w,
                                                   bfloat* __restrict__ q_out,
                                                   const qsa_ops_detail::QsaSlotDesc* __restrict__ slots,
                                                   const qsa_ops_detail::QsaParams p) {
    using namespace qsa_ops_detail;
    if (!q4_in_grid(q4_threads_per_grid)) {
        return;  // warp-uniform (blockDim.x == 32)
    }
    const uint3 gid = thread_position_in_grid();
    const uint head_slot = gid.y;
    const uint b = gid.z;
    if (head_slot >= p.HQ + 2u * p.HK || b >= p.S) {
        return;
    }
    const QsaSlotDesc desc = slots[b];
    QsaParams lp = p;
    lp.S = 1u;
    lp.offset = desc.offset;
    lp.max_ctx = desc.max_ctx;
    qk_norm_rope_kv_write(
        proj_all + usize(b) * usize(p.in_stride),
        q_w,
        k_w,
        q_out + usize(b) * usize(p.HQ) * usize(p.D),
        reinterpret_cast<bfloat*>(desc.k_cache),
        reinterpret_cast<bfloat*>(desc.v_cache),
        lp,
        thread_index_in_simdgroup(),
        head_slot,
        0u
    );
}

// 5. Batched pointer-table flash-decoding dense GQA SDPA + fused output sigmoid gate across B
//    heterogeneous slots in ONE launch (eliminates B-way graph node mutations on `offset`).
//    dispatch_threadgroups (1, HQ, B), threadgroup (32, 8, 1).
Q4_KERNEL qsa_dense_sdpa_gated_batched_native(Q4_GRID_PARAM, const bfloat* __restrict__ q_in,
                                              const bfloat* __restrict__ proj_all,
                                              const qsa_ops_detail::QsaSlotDesc* __restrict__ slots,
                                              bfloat* __restrict__ out,
                                              const qsa_ops_detail::QsaParams p) {
    using namespace qsa_ops_detail;
    (void)q4_threads_per_grid;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint b = tgid.z;
    if (tgid.y >= p.HQ || b >= p.S) {
        return;  // block-uniform
    }
    const QsaSlotDesc desc = slots[b];
    QsaParams lp = p;
    lp.S = 1u;
    lp.offset = desc.offset;
    lp.max_ctx = desc.max_ctx;
    sdpa_decode_gated<false>(
        q_in + usize(b) * usize(p.HQ) * usize(p.D),
        reinterpret_cast<const bfloat*>(desc.k_cache),
        reinterpret_cast<const bfloat*>(desc.v_cache),
        proj_all + usize(b) * usize(p.in_stride),
        nullptr,
        out + usize(b) * usize(p.HQ) * usize(p.D),
        lp,
        0u,
        make_uint3(0u, tgid.y, 0u)
    );
}

// 6. Paged Q/K RMSNorm + partial NeoX RoPE + indirect hot-pool KV write.
Q4_KERNEL qsa_qk_norm_rope_kv_write_paged_native(Q4_GRID_PARAM,
                                                 const bfloat* __restrict__ proj_all,
                                                 const bfloat* __restrict__ q_w,
                                                 const bfloat* __restrict__ k_w,
                                                 bfloat* __restrict__ q_out,
                                                 bfloat* __restrict__ k_cache,
                                                 bfloat* __restrict__ v_cache,
                                                 const uint* __restrict__ dst_slots,
                                                 const qsa_ops_detail::QsaParams p) {
    using namespace qsa_ops_detail;
    (void)q4_threads_per_grid;
    const uint3 gid = thread_position_in_grid();
    const uint head_slot = gid.y;
    const uint s = gid.z;
    if (s >= p.S || head_slot >= p.HQ + 2u * p.HK) {
        return;
    }
    const uint phys_pos = dst_slots[s];
    if (phys_pos >= p.max_ctx) {
        return;
    }
    qk_norm_rope_kv_write_at(proj_all, q_w, k_w, q_out, k_cache, v_cache, p,
                             thread_index_in_simdgroup(), head_slot, s, p.offset + s, phys_pos);
}

struct QsaRemapParams {
    uint n_elems;
    uint num_logical_pages;
    uint page_shift;
    uint page_mask;
};

// 7. In-place virtual -> physical token index remapping via page table.
Q4_KERNEL qsa_remap_tok_indices_native(Q4_GRID_PARAM, int* __restrict__ tok_indices,
                                       const int* __restrict__ logical_to_phys_page,
                                       const QsaRemapParams p) {
    (void)q4_threads_per_grid;
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.n_elems) {
        return;
    }
    const int t = tok_indices[gid];
    if (t < 0) {
        return;
    }
    const uint lp = static_cast<uint>(t) >> p.page_shift;
    if (lp >= p.num_logical_pages) {
        tok_indices[gid] = -1;
        return;
    }
    const int pp = logical_to_phys_page[lp];
    if (pp < 0) {
        tok_indices[gid] = -1;
        return;
    }
    tok_indices[gid] =
        static_cast<int>((static_cast<uint>(pp) << p.page_shift) | (static_cast<uint>(t) & p.page_mask));
}

struct QsaDenseIdxParams {
    uint s;
    uint sel_k;
    uint offset;
    uint num_logical_pages;
    uint page_shift;
    uint page_mask;
};

// 8. Causal dense paged token index builder (fills `tok_indices[s, sel_k]` on GPU).
Q4_KERNEL qsa_fill_dense_paged_indices_native(Q4_GRID_PARAM, int* __restrict__ tok_indices,
                                              const int* __restrict__ logical_to_phys_page,
                                              const QsaDenseIdxParams p) {
    (void)q4_threads_per_grid;
    const uint gid = thread_position_in_grid().x;
    const uint total = p.s * p.sel_k;
    if (gid >= total) {
        return;
    }
    const uint row = gid / p.sel_k;
    const uint col = gid - row * p.sel_k;
    if (col > p.offset + row) {
        tok_indices[gid] = -1;
        return;
    }
    const uint lp = col >> p.page_shift;
    if (lp >= p.num_logical_pages) {
        tok_indices[gid] = -1;
        return;
    }
    const int pp = logical_to_phys_page[lp];
    if (pp < 0) {
        tok_indices[gid] = -1;
        return;
    }
    tok_indices[gid] =
        static_cast<int>((static_cast<uint>(pp) << p.page_shift) | (col & p.page_mask));
}

namespace qsa_q4_detail {

__device__ __forceinline__ uint pack_bf16_pair(float lo, float hi) {
    return static_cast<uint>(bfloat(lo).bits) | (static_cast<uint>(bfloat(hi).bits) << 16u);
}

__device__ __forceinline__ void unpack_bf16_pair(uint packed, float& lo, float& hi) {
    lo = q4_bf16_to_f32(static_cast<ushort>(packed & 0xFFFFu));
    hi = q4_bf16_to_f32(static_cast<ushort>(packed >> 16u));
}

__device__ __forceinline__ uint quantize_pack_8(const float v[8], float& out_scale, float& out_min) {
    float mn = fminf(fminf(fminf(v[0], v[1]), fminf(v[2], v[3])),
                     fminf(fminf(v[4], v[5]), fminf(v[6], v[7])));
    float mx = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                     fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
    mn = fminf(mn, simd_shuffle_xor(mn, 1u));
    mn = fminf(mn, simd_shuffle_xor(mn, 2u));
    mx = fmaxf(mx, simd_shuffle_xor(mx, 1u));
    mx = fmaxf(mx, simd_shuffle_xor(mx, 2u));
    const float span = mx - mn;
    const float scale = span * (1.0f / 15.0f);
    const float inv_scale = (span > 1e-8f) ? (15.0f / span) : 0.0f;
    out_scale = scale;
    out_min = mn;
    uint packed = 0u;
#pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const float r = rintf((v[k] - mn) * inv_scale);
        const uint q = static_cast<uint>(fminf(fmaxf(r, 0.0f), 15.0f));
        packed |= (q << (k * 4u));
    }
    return packed;
}

}  // namespace qsa_q4_detail

// 9a. Group-32 Affine Q4 Paged KV Write (`clade:DES-458`, Phase 2).
Q4_KERNEL qsa_qk_norm_rope_kv_write_q4_paged_native(Q4_GRID_PARAM,
                                                    const bfloat* __restrict__ proj_all,
                                                    const bfloat* __restrict__ q_w,
                                                    const bfloat* __restrict__ k_w,
                                                    bfloat* __restrict__ q_out,
                                                    uint* __restrict__ kv_pool_q4,
                                                    const uint* __restrict__ dst_slots,
                                                    const qsa_ops_detail::QsaParams p) {
    using namespace qsa_ops_detail;
    using namespace qsa_q4_detail;
    __shared__ float tg_k[4][256];
    (void)q4_threads_per_grid;

    const uint3 gid = thread_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint head_slot = gid.y;
    const uint s = gid.z;
    if (s >= p.S || head_slot >= p.HQ + 2u * p.HK || p.D != 256u) {
        return;
    }

    const usize tok_base = usize(s) * usize(p.in_stride);
    const uint rope_pos = p.offset + s;
    const uint phys_pos = dst_slots[s];
    if (phys_pos >= p.max_ctx) {
        return;
    }

    const uint phys_page = phys_pos >> 6u;
    const uint tok_in_page = phys_pos & 63u;
    const usize hk_toks = usize(p.HK) * 64u;
    const usize k_data_words = hk_toks * 32u;
    const usize k_meta_words = hk_toks * 8u;
    const usize page_words = 2u * (k_data_words + k_meta_words);
    const usize page_base = usize(phys_page) * page_words;

    if (head_slot >= p.HQ + p.HK) {
        const uint vh = head_slot - (p.HQ + p.HK);
        const bfloat* vp = proj_all + tok_base + p.v_off + usize(vh) * 256u + usize(lane) * 8u;
        float vv[8];
#pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            vv[k] = float(vp[k]);
        }
        float sc, mn;
        const uint packed = quantize_pack_8(vv, sc, mn);
        const usize slot_idx = usize(vh) * 64u + usize(tok_in_page);
        kv_pool_q4[page_base + k_data_words + k_meta_words + slot_idx * 32u + usize(lane)] = packed;
        if ((lane & 3u) == 0u) {
            kv_pool_q4[page_base + 2u * k_data_words + k_meta_words + slot_idx * 8u +
                       usize(lane >> 2u)] = pack_bf16_pair(sc, mn);
        }
        return;
    }

    const bool is_q = (head_slot < p.HQ);
    const uint h_idx = is_q ? head_slot : (head_slot - p.HQ);
    const bfloat* in_ptr = is_q ? (proj_all + tok_base + usize(h_idx) * 512u)
                                : (proj_all + tok_base + p.k_off + usize(h_idx) * 256u);
    const bfloat* w_ptr = is_q ? q_w : k_w;

    float xv[8];
    float sq = 0.0f;
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const float v = float(in_ptr[lane + i * 32u]);
        xv[i] = v;
        sq = fmaf(v, v, sq);
    }
    const float inv_rms = rsqrtf(simd_sum(sq) * (1.0f / 256.0f) + p.eps);
    const float x0 = xv[0] * inv_rms * float(w_ptr[lane]);
    const float x1 = xv[1] * inv_rms * float(w_ptr[lane + 32u]);
    const float angle = float(rope_pos) * exp2f(float(lane) * p.log_theta_inv);
    float s_val, c_val;
    sincosf(angle, &s_val, &c_val);
    const float r0 = x0 * c_val - x1 * s_val;
    const float r1 = x0 * s_val + x1 * c_val;

    if (is_q) {
        bfloat* out_ptr = q_out + (usize(s) * usize(p.HQ) + usize(h_idx)) * 256u;
        out_ptr[lane] = bfloat(r0);
        out_ptr[lane + 32u] = bfloat(r1);
#pragma unroll
        for (uint i = 2u; i < 8u; ++i) {
            const uint d = lane + i * 32u;
            out_ptr[d] = bfloat(xv[i] * inv_rms * float(w_ptr[d]));
        }
        return;
    }

    const uint sg = threadIdx.y;
    tg_k[sg][lane] = r0;
    tg_k[sg][lane + 32u] = r1;
#pragma unroll
    for (uint i = 2u; i < 8u; ++i) {
        const uint d = lane + i * 32u;
        tg_k[sg][d] = xv[i] * inv_rms * float(w_ptr[d]);
    }
    __syncwarp();

    float kv[8];
    const uint d_off = lane * 8u;
#pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        kv[k] = tg_k[sg][d_off + k];
    }
    float sc, mn;
    const uint packed = quantize_pack_8(kv, sc, mn);
    const usize slot_idx = usize(h_idx) * 64u + usize(tok_in_page);
    kv_pool_q4[page_base + slot_idx * 32u + usize(lane)] = packed;
    if ((lane & 3u) == 0u) {
        kv_pool_q4[page_base + k_data_words + slot_idx * 8u + usize(lane >> 2u)] =
            pack_bf16_pair(sc, mn);
    }
}

// 9b. Group-32 Q4 Flash-Decoding Indexed SDPA + Output Gate (decode / S < 8).
Q4_KERNEL qsa_indexed_sdpa_gated_q4_native(Q4_GRID_PARAM, const bfloat* __restrict__ q_in,
                                           const uint* __restrict__ kv_pool_q4,
                                           const bfloat* __restrict__ proj_all,
                                           const int* __restrict__ tok_indices,
                                           bfloat* __restrict__ out,
                                           const qsa_ops_detail::QsaSparseParams sp) {
    using namespace qsa_ops_detail;
    using namespace qsa_q4_detail;
    constexpr uint NSG = 8u;
    (void)q4_threads_per_grid;

    const QsaParams& p = sp.base;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint hq = tgid.y;
    const uint s = tgid.z;
    if (hq >= p.HQ || s >= p.S || p.D != 256u) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint hk = hq / (p.HQ / p.HK);
    const uint d_off = lane * 8u;
    const uint g_idx = lane >> 2u;

    const bfloat* qp = q_in + (usize(s) * usize(p.HQ) + usize(hq)) * 256u + d_off;
    float qv0 = float(qp[0]) * p.scale, qv1 = float(qp[1]) * p.scale;
    float qv2 = float(qp[2]) * p.scale, qv3 = float(qp[3]) * p.scale;
    float qv4 = float(qp[4]) * p.scale, qv5 = float(qp[5]) * p.scale;
    float qv6 = float(qp[6]) * p.scale, qv7 = float(qp[7]) * p.scale;
    const float q_sum = (qv0 + qv1) + (qv2 + qv3) + (qv4 + qv5) + (qv6 + qv7);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const usize hk_toks = usize(p.HK) * 64u;
    const usize k_data_words = hk_toks * 32u;
    const usize k_meta_words = hk_toks * 8u;
    const usize v_data_rel = k_data_words + k_meta_words;
    const usize v_meta_rel = 2u * k_data_words + k_meta_words;
    const usize page_words = 2u * (k_data_words + k_meta_words);

    const int* idx_row = tok_indices + usize(s) * usize(sp.sel_k);
    for (uint j = sg_id; j < sp.sel_k; j += NSG) {
        const int t = idx_row[j];
        if (t < 0) {
            continue;
        }
        const uint phys_page = static_cast<uint>(t) >> 6u;
        const uint tok_in_page = static_cast<uint>(t) & 63u;
        const usize page_base = usize(phys_page) * page_words;
        const usize slot_idx = usize(hk) * 64u + usize(tok_in_page);

        const uint kw = kv_pool_q4[page_base + slot_idx * 32u + usize(lane)];
        const uint km = kv_pool_q4[page_base + k_data_words + slot_idx * 8u + usize(g_idx)];
        float k_sc, k_zr;
        unpack_bf16_pair(km, k_sc, k_zr);

        const float kd = fmaf(qv0, float(kw & 0xFu),
                         fmaf(qv1, float((kw >> 4u) & 0xFu),
                         fmaf(qv2, float((kw >> 8u) & 0xFu),
                         fmaf(qv3, float((kw >> 12u) & 0xFu),
                         fmaf(qv4, float((kw >> 16u) & 0xFu),
                         fmaf(qv5, float((kw >> 20u) & 0xFu),
                         fmaf(qv6, float((kw >> 24u) & 0xFu),
                              qv7 * float((kw >> 28u) & 0xFu))))))));
        const float score = simd_sum(fmaf(k_sc, kd, k_zr * q_sum));

        const float new_m = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? qsa_fast_expf(m_max - new_m) : 0.0f;
        const float w = qsa_fast_expf(score - new_m);
        l_sum = fmaf(l_sum, alpha, w);
        m_max = new_m;

        const uint vw = kv_pool_q4[page_base + v_data_rel + slot_idx * 32u + usize(lane)];
        const uint vm = kv_pool_q4[page_base + v_meta_rel + slot_idx * 8u + usize(g_idx)];
        float v_sc, v_zr;
        unpack_bf16_pair(vm, v_sc, v_zr);
        const float w_sc = w * v_sc;
        const float w_zr = w * v_zr;

        o0 = fmaf(o0, alpha, fmaf(w_sc, float(vw & 0xFu), w_zr));
        o1 = fmaf(o1, alpha, fmaf(w_sc, float((vw >> 4u) & 0xFu), w_zr));
        o2 = fmaf(o2, alpha, fmaf(w_sc, float((vw >> 8u) & 0xFu), w_zr));
        o3 = fmaf(o3, alpha, fmaf(w_sc, float((vw >> 12u) & 0xFu), w_zr));
        o4 = fmaf(o4, alpha, fmaf(w_sc, float((vw >> 16u) & 0xFu), w_zr));
        o5 = fmaf(o5, alpha, fmaf(w_sc, float((vw >> 20u) & 0xFu), w_zr));
        o6 = fmaf(o6, alpha, fmaf(w_sc, float((vw >> 24u) & 0xFu), w_zr));
        o7 = fmaf(o7, alpha, fmaf(w_sc, float((vw >> 28u) & 0xFu), w_zr));
    }

    __shared__ float tg_m[NSG];
    __shared__ float tg_l[NSG];
    __shared__ float tg_o[NSG][256];

    if (lane == 0u) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    tg_o[sg_id][d_off + 0u] = o0; tg_o[sg_id][d_off + 1u] = o1;
    tg_o[sg_id][d_off + 2u] = o2; tg_o[sg_id][d_off + 3u] = o3;
    tg_o[sg_id][d_off + 4u] = o4; tg_o[sg_id][d_off + 5u] = o5;
    tg_o[sg_id][d_off + 6u] = o6; tg_o[sg_id][d_off + 7u] = o7;
    __syncthreads();

    if (sg_id == 0u) {
        float g_max = -INFINITY;
#pragma unroll
        for (uint k = 0u; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) {
                g_max = fmaxf(g_max, tg_m[k]);
            }
        }
        float g_l = 0.0f;
        float scales[NSG];
#pragma unroll
        for (uint k = 0u; k < NSG; ++k) {
            const float sc = (tg_l[k] > 0.0f) ? expf(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fmaf(tg_l[k], sc, g_l);
        }
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        const bfloat* gate_ptr =
            proj_all + usize(s) * usize(p.in_stride) + usize(hq) * 512u + 256u + d_off;
        bfloat* out_ptr = out + (usize(s) * usize(p.HQ) + usize(hq)) * 256u + d_off;
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float acc = 0.0f;
#pragma unroll
            for (uint k = 0u; k < NSG; ++k) {
                acc = fmaf(tg_o[k][d_off + i], scales[k], acc);
            }
            const float sig = 1.0f / (1.0f + expf(-float(gate_ptr[i])));
            out_ptr[i] = bfloat(acc * inv_l * sig);
        }
    }
}

// 9c. Group-32 Q4 GQA-8 Shared-KV Prefill Indexed SDPA + Output Gate (S >= 8).
Q4_KERNEL qsa_indexed_sdpa_prefill_gqa8_q4_native(Q4_GRID_PARAM, const bfloat* __restrict__ q_in,
                                                  const uint* __restrict__ kv_pool_q4,
                                                  const bfloat* __restrict__ proj_all,
                                                  const int* __restrict__ tok_indices,
                                                  bfloat* __restrict__ out,
                                                  const qsa_ops_detail::QsaSparseParams sp) {
    using namespace qsa_ops_detail;
    using namespace qsa_q4_detail;
    (void)q4_threads_per_grid;

    const QsaParams& p = sp.base;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint hk = tgid.y;
    const uint s = tgid.z;
    if (hk >= p.HK || s >= p.S || p.D != 256u) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint hq = hk * 8u + sg_id;
    const uint d_off = lane * 8u;
    const uint g_idx = lane >> 2u;

    constexpr float LOG2E = 1.4426950408889634f;
    const float q_scale2 = p.scale * LOG2E;
    const bfloat* qp = q_in + (usize(s) * usize(p.HQ) + usize(hq)) * 256u + d_off;
    const float qv0 = float(qp[0]) * q_scale2, qv1 = float(qp[1]) * q_scale2;
    const float qv2 = float(qp[2]) * q_scale2, qv3 = float(qp[3]) * q_scale2;
    const float qv4 = float(qp[4]) * q_scale2, qv5 = float(qp[5]) * q_scale2;
    const float qv6 = float(qp[6]) * q_scale2, qv7 = float(qp[7]) * q_scale2;
    const float q_sum = (qv0 + qv1) + (qv2 + qv3) + (qv4 + qv5) + (qv6 + qv7);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const usize hk_toks = usize(p.HK) * 64u;
    const usize k_data_words = hk_toks * 32u;
    const usize k_meta_words = hk_toks * 8u;
    const usize v_data_rel = k_data_words + k_meta_words;
    const usize v_meta_rel = 2u * k_data_words + k_meta_words;
    const usize page_words = 2u * (k_data_words + k_meta_words);

    const int* idx_row = tok_indices + usize(s) * usize(sp.sel_k);

    __shared__ uint K_data_tile[8][32];
    __shared__ uint K_meta_tile[8][8];
    __shared__ uint V_data_tile[8][32];
    __shared__ uint V_meta_tile[8][8];
    __shared__ int T_tile[8];

    for (uint j0 = 0u; j0 < sp.sel_k; j0 += 8u) {
        const int t = ((j0 + sg_id) < sp.sel_k) ? idx_row[j0 + sg_id] : -1;
        if (lane == 0u) {
            T_tile[sg_id] = t;
        }
        if (t >= 0) {
            const uint phys_page = static_cast<uint>(t) >> 6u;
            const uint tok_in_page = static_cast<uint>(t) & 63u;
            const usize page_base = usize(phys_page) * page_words;
            const usize slot_idx = usize(hk) * 64u + usize(tok_in_page);
            K_data_tile[sg_id][lane] = kv_pool_q4[page_base + slot_idx * 32u + usize(lane)];
            V_data_tile[sg_id][lane] =
                kv_pool_q4[page_base + v_data_rel + slot_idx * 32u + usize(lane)];
            if (lane < 8u) {
                K_meta_tile[sg_id][lane] =
                    kv_pool_q4[page_base + k_data_words + slot_idx * 8u + usize(lane)];
                V_meta_tile[sg_id][lane] =
                    kv_pool_q4[page_base + v_meta_rel + slot_idx * 8u + usize(lane)];
            }
        }
        __syncthreads();

        float scores[8];
        float tile_max = -INFINITY;
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if (T_tile[j] < 0) {
                scores[j] = -INFINITY;
                continue;
            }
            const uint kw = K_data_tile[j][lane];
            const uint km = K_meta_tile[j][g_idx];
            float k_sc, k_zr;
            unpack_bf16_pair(km, k_sc, k_zr);
            const float kd = fmaf(qv0, float(kw & 0xFu),
                             fmaf(qv1, float((kw >> 4u) & 0xFu),
                             fmaf(qv2, float((kw >> 8u) & 0xFu),
                             fmaf(qv3, float((kw >> 12u) & 0xFu),
                             fmaf(qv4, float((kw >> 16u) & 0xFu),
                             fmaf(qv5, float((kw >> 20u) & 0xFu),
                             fmaf(qv6, float((kw >> 24u) & 0xFu),
                                  qv7 * float((kw >> 28u) & 0xFu))))))));
            const float sc = simd_sum(fmaf(k_sc, kd, k_zr * q_sum));
            scores[j] = sc;
            tile_max = fmaxf(tile_max, sc);
        }

        if (tile_max > -INFINITY) {
            const float new_m = fmaxf(m_max, tile_max);
            const float alpha = (l_sum > 0.0f) ? exp2f(m_max - new_m) : 0.0f;
            l_sum *= alpha;
            o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
            o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;
            m_max = new_m;

#pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (T_tile[j] < 0) {
                    continue;
                }
                const float w = exp2f(scores[j] - new_m);
                l_sum += w;
                const uint vw = V_data_tile[j][lane];
                const uint vm = V_meta_tile[j][g_idx];
                float v_sc, v_zr;
                unpack_bf16_pair(vm, v_sc, v_zr);
                const float w_sc = w * v_sc;
                const float w_zr = w * v_zr;
                o0 = fmaf(w_sc, float(vw & 0xFu), o0 + w_zr);
                o1 = fmaf(w_sc, float((vw >> 4u) & 0xFu), o1 + w_zr);
                o2 = fmaf(w_sc, float((vw >> 8u) & 0xFu), o2 + w_zr);
                o3 = fmaf(w_sc, float((vw >> 12u) & 0xFu), o3 + w_zr);
                o4 = fmaf(w_sc, float((vw >> 16u) & 0xFu), o4 + w_zr);
                o5 = fmaf(w_sc, float((vw >> 20u) & 0xFu), o5 + w_zr);
                o6 = fmaf(w_sc, float((vw >> 24u) & 0xFu), o6 + w_zr);
                o7 = fmaf(w_sc, float((vw >> 28u) & 0xFu), o7 + w_zr);
            }
        }
        __syncthreads();
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const bfloat* gp = proj_all + usize(s) * usize(p.in_stride) + usize(hq) * 512u + 256u + d_off;
    bfloat* out_p = out + (usize(s) * usize(p.HQ) + usize(hq)) * 256u + d_off;
    out_p[0] = bfloat((o0 * inv_l) / (1.0f + expf(-float(gp[0]))));
    out_p[1] = bfloat((o1 * inv_l) / (1.0f + expf(-float(gp[1]))));
    out_p[2] = bfloat((o2 * inv_l) / (1.0f + expf(-float(gp[2]))));
    out_p[3] = bfloat((o3 * inv_l) / (1.0f + expf(-float(gp[3]))));
    out_p[4] = bfloat((o4 * inv_l) / (1.0f + expf(-float(gp[4]))));
    out_p[5] = bfloat((o5 * inv_l) / (1.0f + expf(-float(gp[5]))));
    out_p[6] = bfloat((o6 * inv_l) / (1.0f + expf(-float(gp[6]))));
    out_p[7] = bfloat((o7 * inv_l) / (1.0f + expf(-float(gp[7]))));
}

struct QsaQ4AccumParams {
    qsa_ops_detail::QsaParams base;
    uint sel_k;
    uint pass_flags;
};

// 9d. Multi-pass online-softmax Group-32 Q4 indexed SDPA accumulator (handles arbitrary spill ratios).
Q4_KERNEL qsa_indexed_sdpa_q4_accum_native(Q4_GRID_PARAM, const bfloat* __restrict__ q_in,
                                           const uint* __restrict__ kv_pool_q4,
                                           const bfloat* __restrict__ proj_all,
                                           const int* __restrict__ tok_indices,
                                           float* __restrict__ accum,
                                           bfloat* __restrict__ out,
                                           const QsaQ4AccumParams sp) {
    using namespace qsa_ops_detail;
    using namespace qsa_q4_detail;
    constexpr uint NSG = 8u;
    (void)q4_threads_per_grid;

    const QsaParams& p = sp.base;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint hq = tgid.y;
    const uint s = tgid.z;
    if (hq >= p.HQ || s >= p.S || p.D != 256u) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint hk = hq / (p.HQ / p.HK);
    const uint d_off = lane * 8u;
    const uint g_idx = lane >> 2u;

    const bfloat* qp = q_in + (usize(s) * usize(p.HQ) + usize(hq)) * 256u + d_off;
    float qv0 = float(qp[0]) * p.scale, qv1 = float(qp[1]) * p.scale;
    float qv2 = float(qp[2]) * p.scale, qv3 = float(qp[3]) * p.scale;
    float qv4 = float(qp[4]) * p.scale, qv5 = float(qp[5]) * p.scale;
    float qv6 = float(qp[6]) * p.scale, qv7 = float(qp[7]) * p.scale;
    const float q_sum = (qv0 + qv1) + (qv2 + qv3) + (qv4 + qv5) + (qv6 + qv7);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const usize hk_toks = usize(p.HK) * 64u;
    const usize k_data_words = hk_toks * 32u;
    const usize k_meta_words = hk_toks * 8u;
    const usize v_data_rel = k_data_words + k_meta_words;
    const usize v_meta_rel = 2u * k_data_words + k_meta_words;
    const usize page_words = 2u * (k_data_words + k_meta_words);

    const int* idx_row = tok_indices + usize(s) * usize(sp.sel_k);
    for (uint j = sg_id; j < sp.sel_k; j += NSG) {
        const int t = idx_row[j];
        if (t < 0) {
            continue;
        }
        const uint phys_page = static_cast<uint>(t) >> 6u;
        const uint tok_in_page = static_cast<uint>(t) & 63u;
        const usize page_base = usize(phys_page) * page_words;
        const usize slot_idx = usize(hk) * 64u + usize(tok_in_page);

        const uint kw = kv_pool_q4[page_base + slot_idx * 32u + usize(lane)];
        const uint km = kv_pool_q4[page_base + k_data_words + slot_idx * 8u + usize(g_idx)];
        float k_sc, k_zr;
        unpack_bf16_pair(km, k_sc, k_zr);

        const float kd = fmaf(qv0, float(kw & 0xFu),
                         fmaf(qv1, float((kw >> 4u) & 0xFu),
                         fmaf(qv2, float((kw >> 8u) & 0xFu),
                         fmaf(qv3, float((kw >> 12u) & 0xFu),
                         fmaf(qv4, float((kw >> 16u) & 0xFu),
                         fmaf(qv5, float((kw >> 20u) & 0xFu),
                         fmaf(qv6, float((kw >> 24u) & 0xFu),
                              qv7 * float((kw >> 28u) & 0xFu))))))));
        const float score = simd_sum(fmaf(k_sc, kd, k_zr * q_sum));

        const float new_m = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? qsa_fast_expf(m_max - new_m) : 0.0f;
        const float w = qsa_fast_expf(score - new_m);
        l_sum = fmaf(l_sum, alpha, w);
        m_max = new_m;

        const uint vw = kv_pool_q4[page_base + v_data_rel + slot_idx * 32u + usize(lane)];
        const uint vm = kv_pool_q4[page_base + v_meta_rel + slot_idx * 8u + usize(g_idx)];
        float v_sc, v_zr;
        unpack_bf16_pair(vm, v_sc, v_zr);
        const float w_sc = w * v_sc;
        const float w_zr = w * v_zr;

        o0 = fmaf(o0, alpha, fmaf(w_sc, float(vw & 0xFu), w_zr));
        o1 = fmaf(o1, alpha, fmaf(w_sc, float((vw >> 4u) & 0xFu), w_zr));
        o2 = fmaf(o2, alpha, fmaf(w_sc, float((vw >> 8u) & 0xFu), w_zr));
        o3 = fmaf(o3, alpha, fmaf(w_sc, float((vw >> 12u) & 0xFu), w_zr));
        o4 = fmaf(o4, alpha, fmaf(w_sc, float((vw >> 16u) & 0xFu), w_zr));
        o5 = fmaf(o5, alpha, fmaf(w_sc, float((vw >> 20u) & 0xFu), w_zr));
        o6 = fmaf(o6, alpha, fmaf(w_sc, float((vw >> 24u) & 0xFu), w_zr));
        o7 = fmaf(o7, alpha, fmaf(w_sc, float((vw >> 28u) & 0xFu), w_zr));
    }

    __shared__ float tg_m[NSG];
    __shared__ float tg_l[NSG];
    __shared__ float tg_o[NSG][256];

    if (lane == 0u) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    tg_o[sg_id][d_off + 0u] = o0; tg_o[sg_id][d_off + 1u] = o1;
    tg_o[sg_id][d_off + 2u] = o2; tg_o[sg_id][d_off + 3u] = o3;
    tg_o[sg_id][d_off + 4u] = o4; tg_o[sg_id][d_off + 5u] = o5;
    tg_o[sg_id][d_off + 6u] = o6; tg_o[sg_id][d_off + 7u] = o7;
    __syncthreads();

    if (sg_id == 0u) {
        float g_max = -INFINITY;
#pragma unroll
        for (uint k = 0u; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) {
                g_max = fmaxf(g_max, tg_m[k]);
            }
        }
        float g_l = 0.0f;
        float scales[NSG];
#pragma unroll
        for (uint k = 0u; k < NSG; ++k) {
            const float sc = (tg_l[k] > 0.0f) ? expf(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fmaf(tg_l[k], sc, g_l);
        }

        float* acc_row = accum + (usize(s) * usize(p.HQ) + usize(hq)) * 258u;
        const bool is_first = (sp.pass_flags & 1u) != 0u;
        const bool is_last = (sp.pass_flags & 2u) != 0u;

        const float prev_m = is_first ? -INFINITY : acc_row[256];
        const float prev_l = is_first ? 0.0f : acc_row[257];
        const float comb_m = fmaxf(prev_m, g_max);
        const float a_prev = (prev_l > 0.0f) ? expf(prev_m - comb_m) : 0.0f;
        const float a_cur = (g_l > 0.0f) ? expf(g_max - comb_m) : 0.0f;
        const float comb_l = fmaf(prev_l, a_prev, g_l * a_cur);

        if (is_last) {
            const float inv_l = (comb_l > 0.0f) ? (1.0f / comb_l) : 0.0f;
            const bfloat* gate_ptr =
                proj_all + usize(s) * usize(p.in_stride) + usize(hq) * 512u + 256u + d_off;
            bfloat* out_ptr = out + (usize(s) * usize(p.HQ) + usize(hq)) * 256u + d_off;
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                float cur_o = 0.0f;
#pragma unroll
                for (uint k = 0u; k < NSG; ++k) {
                    cur_o = fmaf(tg_o[k][d_off + i], scales[k], cur_o);
                }
                const float prev_o = is_first ? 0.0f : acc_row[d_off + i];
                const float comb_o = fmaf(prev_o, a_prev, cur_o * a_cur);
                const float sig = 1.0f / (1.0f + expf(-float(gate_ptr[i])));
                out_ptr[i] = bfloat(comb_o * inv_l * sig);
            }
        } else {
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                float cur_o = 0.0f;
#pragma unroll
                for (uint k = 0u; k < NSG; ++k) {
                    cur_o = fmaf(tg_o[k][d_off + i], scales[k], cur_o);
                }
                const float prev_o = is_first ? 0.0f : acc_row[d_off + i];
                acc_row[d_off + i] = fmaf(prev_o, a_prev, cur_o * a_cur);
            }
            if (lane == 0u) {
                acc_row[256] = comb_m;
                acc_row[257] = comb_l;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 11. Equal-Width `W <= 8` Tree-Verify QSA Kernels & Side-Branch KV Compaction
//     + Portable PrefixCache Q8 KV Compression (`clade:DES-476` P3, `clade:DES-477` V4-P3/P6).
// ---------------------------------------------------------------------------
namespace qsa_ops_detail {

struct SpecTreeMetaW8 {
    uint width;
    uint accepted_len;
    int parent[8];
    uint depth[8];
    uint anc_mask[8];
    uint accepted_rows[8];
};

struct QsaKvQ8Params {
    uint hk;
    uint len;
    uint src_max_ctx;
    uint dst_max_ctx;
    uint d;
    uint pad0;
};

}  // namespace qsa_ops_detail

// Grid: (32, HQ + 2 * HK + [0|1], W), Block: (32, 1, 1).
Q4_KERNEL qsa_qk_norm_rope_kv_write_tree_w8_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ q_w,
    const bfloat* __restrict__ k_w,
    bfloat* __restrict__ q_out,
    bfloat* __restrict__ k_cache,
    bfloat* __restrict__ v_cache,
    bfloat* __restrict__ saved_idx_k,
    const qsa_ops_detail::QsaParams p,
    const qsa_ops_detail::SpecTreeMetaW8 tree,
    const uint2 idx_meta
) {
    using namespace qsa_ops_detail;
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint head_slot = gid.y;
    const uint s = gid.z;
    const uint total_slots = p.HQ + 2u * p.HK;
    if (s >= tree.width || s >= p.S || head_slot > total_slots) {
        return;
    }
    if (head_slot == total_slots) {
        const uint idx_k_off = idx_meta.x;
        const uint idx_hd = idx_meta.y;
        if (idx_hd > 0u) {
            const bfloat* src = proj_all + usize(s) * usize(p.in_stride) + idx_k_off;
            bfloat* dst = saved_idx_k + usize(s) * usize(idx_hd);
            for (uint d = lane; d < idx_hd; d += 32u) {
                dst[d] = src[d];
            }
        }
        return;
    }
    qk_norm_rope_kv_write_at(
        proj_all, q_w, k_w, q_out, k_cache, v_cache, p, lane,
        head_slot, s, p.offset + tree.depth[s], p.offset + s);
}

// Grid (threadgroups): (1, HQ, W), Block: (256, 1, 1).
Q4_KERNEL qsa_dense_sdpa_gated_tree_w8_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q_in,
    const bfloat* __restrict__ k_cache,
    const bfloat* __restrict__ v_cache,
    const bfloat* __restrict__ proj_all,
    bfloat* __restrict__ out,
    const qsa_ops_detail::QsaParams p,
    const qsa_ops_detail::SpecTreeMetaW8 tree
) {
    using namespace qsa_ops_detail;
    (void)q4_threads_per_grid;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint hq = tgid.y;
    const uint s = tgid.z;
    if (hq >= p.HQ || s >= tree.width || s >= p.S) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint hk = hq / (p.HQ / p.HK);
    const uint total_kv = p.offset + tree.width;
    const uint mask = tree.anc_mask[s];
    const uint elems = p.D >> 5;
    const uint d_off = lane * elems;

    const bfloat* q_ptr = q_in + (usize(s) * usize(p.HQ) + usize(hq)) * usize(p.D);
    float qv[8];
    float o_acc[8];
    if (p.D == 256u) {
        const F4 q0 = load_bf16x4(q_ptr + d_off);
        const F4 q1 = load_bf16x4(q_ptr + d_off + 4u);
        qv[0] = q0.x * p.scale; qv[1] = q0.y * p.scale;
        qv[2] = q0.z * p.scale; qv[3] = q0.w * p.scale;
        qv[4] = q1.x * p.scale; qv[5] = q1.y * p.scale;
        qv[6] = q1.z * p.scale; qv[7] = q1.w * p.scale;
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) o_acc[i] = 0.0f;
    } else {
        for (uint i = 0u; i < elems; ++i) {
            qv[i] = float(q_ptr[d_off + i]) * p.scale;
            o_acc[i] = 0.0f;
        }
    }

    const usize kv_head_base = usize(hk) * usize(p.max_ctx) * usize(p.D);
    float m_max = neg_inf();
    float l_sum = 0.0f;

    for (uint t = sg_id; t < total_kv; t += NSG) {
        if (t >= p.offset) {
            const uint c = t - p.offset;
            if ((mask & (1u << c)) == 0u) {
                continue;
            }
        }
        const bfloat* kp = k_cache + kv_head_base + usize(t) * usize(p.D);
        const bfloat* vp = v_cache + kv_head_base + usize(t) * usize(p.D);

        float dot = 0.0f;
        if (p.D == 256u) {
            dot = dot8(qv, load_bf16x4(kp + d_off), load_bf16x4(kp + d_off + 4u));
        } else {
            for (uint i = 0u; i < elems; ++i) {
                dot = fmaf(qv[i], float(kp[d_off + i]), dot);
            }
        }
        const float score = simd_sum(dot);

        const float new_m = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? qsa_fast_expf(m_max - new_m) : 0.0f;
        const float w = qsa_fast_expf(score - new_m);
        l_sum = fmaf(l_sum, alpha, w);
        m_max = new_m;

        if (p.D == 256u) {
            const F4 va = load_bf16x4(vp + d_off);
            const F4 vb = load_bf16x4(vp + d_off + 4u);
            o_acc[0] = fmaf(o_acc[0], alpha, w * va.x);
            o_acc[1] = fmaf(o_acc[1], alpha, w * va.y);
            o_acc[2] = fmaf(o_acc[2], alpha, w * va.z);
            o_acc[3] = fmaf(o_acc[3], alpha, w * va.w);
            o_acc[4] = fmaf(o_acc[4], alpha, w * vb.x);
            o_acc[5] = fmaf(o_acc[5], alpha, w * vb.y);
            o_acc[6] = fmaf(o_acc[6], alpha, w * vb.z);
            o_acc[7] = fmaf(o_acc[7], alpha, w * vb.w);
        } else {
            for (uint i = 0u; i < elems; ++i) {
                o_acc[i] = fmaf(o_acc[i], alpha, w * float(vp[d_off + i]));
            }
        }
    }

    __shared__ float tg_m[NSG];
    __shared__ float tg_l[NSG];
    __shared__ float tg_o[NSG][256];

    if (lane == 0u) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    for (uint i = 0u; i < elems; ++i) {
        tg_o[sg_id][d_off + i] = o_acc[i];
    }
    threadgroup_barrier_all();

    if (sg_id == 0u) {
        float g_max = neg_inf();
#pragma unroll
        for (uint k = 0u; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) {
                g_max = fmaxf(g_max, tg_m[k]);
            }
        }
        float g_l = 0.0f;
        float scales[NSG];
#pragma unroll
        for (uint k = 0u; k < NSG; ++k) {
            const float sc = (tg_l[k] > 0.0f) ? expf(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fmaf(tg_l[k], sc, g_l);
        }
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

        const bfloat* gate_ptr =
            proj_all + usize(s) * usize(p.in_stride) + usize(hq) * usize(2u * p.D) + p.D;
        bfloat* out_ptr = out + usize(s) * usize(p.HQ * p.D) + usize(hq) * usize(p.D);

        for (uint i = 0u; i < elems; ++i) {
            const uint d = d_off + i;
            float acc = 0.0f;
#pragma unroll
            for (uint k = 0u; k < NSG; ++k) {
                acc = fmaf(tg_o[k][d], scales[k], acc);
            }
            const float gv = float(gate_ptr[d]);
            const float sig = 1.0f / (1.0f + expf(-gv));
            out_ptr[d] = bfloat((acc * inv_l) * sig);
        }
    }
}

// Race-free sequential in-place KV compaction for side-branch accepts.
// Grid: (D, HK, 1), Block: (min(D, 256), 1, 1).
Q4_KERNEL qsa_compact_tree_kv_native(
    Q4_GRID_PARAM,
    bfloat* __restrict__ k_cache,
    bfloat* __restrict__ v_cache,
    const qsa_ops_detail::QsaParams p,
    const qsa_ops_detail::SpecTreeMetaW8 tree
) {
    using namespace qsa_ops_detail;
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint hk = gid.y;
    if (d >= p.D || hk >= p.HK) {
        return;
    }
    const uint n_acc = min(tree.accepted_len, 8u);
    const usize kv_head_base = usize(hk) * usize(p.max_ctx) * usize(p.D);
    for (uint i = 1u; i < n_acc; ++i) {
        const uint src_row = tree.accepted_rows[i];
        if (src_row != i) {
            const usize dst_idx = kv_head_base + usize(p.offset + i) * usize(p.D) + d;
            const usize src_idx = kv_head_base + usize(p.offset + src_row) * usize(p.D) + d;
            k_cache[dst_idx] = k_cache[src_idx];
            v_cache[dst_idx] = v_cache[src_idx];
        }
    }
}

// Portable PrefixCache Q8 KV Quantize: Grid (len, hk, 1), Block (256, 1, 1).
Q4_KERNEL qsa_kv_quantize_q8_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ k_bf16,
    const bfloat* __restrict__ v_bf16,
    signed char* __restrict__ k_i8,
    signed char* __restrict__ v_i8,
    float* __restrict__ k_scales,
    float* __restrict__ v_scales,
    const qsa_ops_detail::QsaKvQ8Params p
) {
    using namespace qsa_ops_detail;
    (void)q4_threads_per_grid;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint t = tgid.x;
    const uint h = tgid.y;
    if (t >= p.len || h >= p.hk) return;

    const uint tid = thread_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_idx = simdgroup_index_in_threadgroup();

    const usize src_row = (usize(h) * usize(p.src_max_ctx) + usize(t)) * usize(p.d);
    const usize dst_row = (usize(h) * usize(p.dst_max_ctx) + usize(t)) * usize(p.d);
    const usize sc_idx = usize(h) * usize(p.dst_max_ctx) + usize(t);

    float k_max = 0.0f;
    float v_max = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        k_max = fmaxf(k_max, fabsf(float(k_bf16[src_row + i])));
        v_max = fmaxf(v_max, fabsf(float(v_bf16[src_row + i])));
    }
    k_max = simd_max(k_max);
    v_max = simd_max(v_max);

    __shared__ float tg_kmax[8];
    __shared__ float tg_vmax[8];
    if (lane == 0u) {
        tg_kmax[sg_idx] = k_max;
        tg_vmax[sg_idx] = v_max;
    }
    threadgroup_barrier_all();

    if (sg_idx == 0u) {
        float km = (lane < 8u) ? tg_kmax[lane] : 0.0f;
        float vm = (lane < 8u) ? tg_vmax[lane] : 0.0f;
        km = simd_max(km);
        vm = simd_max(vm);
        if (lane == 0u) {
            const float k_sc = fmaxf(km / 127.0f, 1e-8f);
            const float v_sc = fmaxf(vm / 127.0f, 1e-8f);
            tg_kmax[0] = k_sc;
            tg_vmax[0] = v_sc;
            k_scales[sc_idx] = k_sc;
            v_scales[sc_idx] = v_sc;
        }
    }
    threadgroup_barrier_all();

    const float k_inv = 1.0f / tg_kmax[0];
    const float v_inv = 1.0f / tg_vmax[0];
    for (uint i = tid; i < p.d; i += 256u) {
        const float kv = float(k_bf16[src_row + i]);
        const float vv = float(v_bf16[src_row + i]);
        k_i8[dst_row + i] = static_cast<signed char>(fminf(fmaxf(rintf(kv * k_inv), -127.0f), 127.0f));
        v_i8[dst_row + i] = static_cast<signed char>(fminf(fmaxf(rintf(vv * v_inv), -127.0f), 127.0f));
    }
}

// Portable PrefixCache Q8 KV Dequantize: Grid (len, hk, 1), Block (256, 1, 1).
Q4_KERNEL qsa_kv_dequantize_q8_native(
    Q4_GRID_PARAM,
    const signed char* __restrict__ k_i8,
    const signed char* __restrict__ v_i8,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    bfloat* __restrict__ k_bf16,
    bfloat* __restrict__ v_bf16,
    const qsa_ops_detail::QsaKvQ8Params p
) {
    using namespace qsa_ops_detail;
    (void)q4_threads_per_grid;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint t = tgid.x;
    const uint h = tgid.y;
    if (t >= p.len || h >= p.hk) return;

    const uint tid = thread_index_in_threadgroup();
    const usize src_row = (usize(h) * usize(p.src_max_ctx) + usize(t)) * usize(p.d);
    const usize dst_row = (usize(h) * usize(p.dst_max_ctx) + usize(t)) * usize(p.d);
    const usize sc_idx = usize(h) * usize(p.src_max_ctx) + usize(t);
    const float k_sc = k_scales[sc_idx];
    const float v_sc = v_scales[sc_idx];
    for (uint i = tid; i < p.d; i += 256u) {
        k_bf16[dst_row + i] = bfloat(float(k_i8[src_row + i]) * k_sc);
        v_bf16[dst_row + i] = bfloat(float(v_i8[src_row + i]) * v_sc);
    }
}

// ---------------------------------------------------------------------------
// V5-P5 Long-Context QSA Decode 2-Pass Split-KV FlashDecoding (`clade:DES-478`)
// ---------------------------------------------------------------------------
namespace qsa_ops_detail {
struct QsaSplitKvParams {
    QsaParams base;
    uint sel_k;
    uint num_splits;
    uint split_stride;
};
}  // namespace qsa_ops_detail

Q4_KERNEL qsa_dense_sdpa_splitkv_s1_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q_in,
    const bfloat* __restrict__ k_cache,
    const bfloat* __restrict__ v_cache,
    float* __restrict__ partial_out,
    const qsa_ops_detail::QsaSplitKvParams sp
) {
    using namespace qsa_ops_detail;
    (void)q4_threads_per_grid;
    constexpr uint NSG = 8u;
    constexpr float LOG2E = 1.4426950408889634f;
    const QsaParams& p = sp.base;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint split_id = tgid.x;
    const uint hq = tgid.y;
    const uint s = tgid.z;
    if (split_id >= sp.num_splits || hq >= p.HQ || s >= p.S) {
        return;
    }

    const uint kv_len = p.offset + s + 1u;
    const uint chunk = (kv_len + sp.num_splits - 1u) / sp.num_splits;
    const uint t_start = split_id * chunk;
    const uint t_end = min(kv_len, t_start + chunk);
    const usize out_base = (usize(s * p.HQ + hq) * usize(sp.num_splits) + usize(split_id))
                         * usize(sp.split_stride);
    if (t_start >= t_end) {
        if (sg_id == 0u && lane == 0u) {
            partial_out[out_base + usize(p.D)] = neg_inf();
            partial_out[out_base + usize(p.D) + 1u] = 0.0f;
        }
        return;
    }

    const uint group = p.HQ / p.HK;
    const uint hk = hq / group;
    const uint elems = p.D >> 5;
    const uint d_off = lane * elems;
    const float q_scale2 = p.scale * LOG2E;

    const bfloat* q_ptr = q_in + (usize(s) * usize(p.HQ) + usize(hq)) * usize(p.D);
    float qv[8];
    float o_acc[8];
    if (p.D == 256u) {
        const F4 q0 = load_bf16x4(q_ptr + d_off);
        const F4 q1 = load_bf16x4(q_ptr + d_off + 4u);
        qv[0] = q0.x * q_scale2; qv[1] = q0.y * q_scale2;
        qv[2] = q0.z * q_scale2; qv[3] = q0.w * q_scale2;
        qv[4] = q1.x * q_scale2; qv[5] = q1.y * q_scale2;
        qv[6] = q1.z * q_scale2; qv[7] = q1.w * q_scale2;
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) o_acc[i] = 0.0f;
    } else {
        for (uint i = 0u; i < elems; ++i) {
            qv[i] = float(q_ptr[d_off + i]) * q_scale2;
            o_acc[i] = 0.0f;
        }
    }

    const usize kv_head_base = usize(hk) * usize(p.max_ctx) * usize(p.D);
    float m_max = neg_inf();
    float l_sum = 0.0f;

    for (uint t = t_start + sg_id; t < t_end; t += NSG) {
        const bfloat* kp = k_cache + kv_head_base + usize(t) * usize(p.D);
        const bfloat* vp = v_cache + kv_head_base + usize(t) * usize(p.D);
        float dot = 0.0f;
        if (p.D == 256u) {
            const F4 ka = load_bf16x4(kp + d_off);
            const F4 kb = load_bf16x4(kp + d_off + 4u);
            dot = fmaf(qv[0], ka.x, fmaf(qv[1], ka.y, fmaf(qv[2], ka.z, fmaf(qv[3], ka.w,
                  fmaf(qv[4], kb.x, fmaf(qv[5], kb.y, fmaf(qv[6], kb.z, qv[7] * kb.w)))))));
        } else {
            for (uint i = 0u; i < elems; ++i) {
                dot = fmaf(qv[i], float(kp[d_off + i]), dot);
            }
        }
        const float score = simd_sum(dot);
        const float new_m = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? exp2f(m_max - new_m) : 0.0f;
        const float w = exp2f(score - new_m);
        l_sum = fmaf(l_sum, alpha, w);
        m_max = new_m;

        if (p.D == 256u) {
            const F4 va = load_bf16x4(vp + d_off);
            const F4 vb = load_bf16x4(vp + d_off + 4u);
            o_acc[0] = fmaf(o_acc[0], alpha, w * va.x);
            o_acc[1] = fmaf(o_acc[1], alpha, w * va.y);
            o_acc[2] = fmaf(o_acc[2], alpha, w * va.z);
            o_acc[3] = fmaf(o_acc[3], alpha, w * va.w);
            o_acc[4] = fmaf(o_acc[4], alpha, w * vb.x);
            o_acc[5] = fmaf(o_acc[5], alpha, w * vb.y);
            o_acc[6] = fmaf(o_acc[6], alpha, w * vb.z);
            o_acc[7] = fmaf(o_acc[7], alpha, w * vb.w);
        } else {
            for (uint i = 0u; i < elems; ++i) {
                o_acc[i] = fmaf(o_acc[i], alpha, w * float(vp[d_off + i]));
            }
        }
    }

    __shared__ float tg_m[NSG];
    __shared__ float tg_l[NSG];
    __shared__ float tg_o[NSG][256];
    if (lane == 0u) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    for (uint i = 0u; i < elems; ++i) {
        tg_o[sg_id][d_off + i] = o_acc[i];
    }
    threadgroup_barrier_all();

    if (sg_id == 0u) {
        float g_max = neg_inf();
#pragma unroll
        for (uint k = 0u; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) g_max = fmaxf(g_max, tg_m[k]);
        }
        float g_l = 0.0f;
        float scales[NSG];
#pragma unroll
        for (uint k = 0u; k < NSG; ++k) {
            const float sc = (tg_l[k] > 0.0f) ? exp2f(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fmaf(tg_l[k], sc, g_l);
        }
        for (uint i = 0u; i < elems; ++i) {
            const uint d = d_off + i;
            float acc = 0.0f;
#pragma unroll
            for (uint k = 0u; k < NSG; ++k) acc = fmaf(tg_o[k][d], scales[k], acc);
            partial_out[out_base + usize(d)] = acc;
        }
        if (lane == 0u) {
            partial_out[out_base + usize(p.D)] = g_max;
            partial_out[out_base + usize(p.D) + 1u] = g_l;
        }
    }
}

Q4_KERNEL qsa_indexed_sdpa_splitkv_s1_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q_in,
    const bfloat* __restrict__ k_cache,
    const bfloat* __restrict__ v_cache,
    const int* __restrict__ tok_indices,
    float* __restrict__ partial_out,
    const qsa_ops_detail::QsaSplitKvParams sp
) {
    using namespace qsa_ops_detail;
    (void)q4_threads_per_grid;
    constexpr uint NSG = 8u;
    constexpr float LOG2E = 1.4426950408889634f;
    const QsaParams& p = sp.base;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint split_id = tgid.x;
    const uint hq = tgid.y;
    const uint s = tgid.z;
    if (split_id >= sp.num_splits || hq >= p.HQ || s >= p.S) {
        return;
    }

    const uint chunk = (sp.sel_k + sp.num_splits - 1u) / sp.num_splits;
    const uint j_start = split_id * chunk;
    const uint j_end = min(sp.sel_k, j_start + chunk);
    const usize out_base = (usize(s * p.HQ + hq) * usize(sp.num_splits) + usize(split_id))
                         * usize(sp.split_stride);
    if (j_start >= j_end) {
        if (sg_id == 0u && lane == 0u) {
            partial_out[out_base + usize(p.D)] = neg_inf();
            partial_out[out_base + usize(p.D) + 1u] = 0.0f;
        }
        return;
    }

    const uint group = p.HQ / p.HK;
    const uint hk = hq / group;
    const uint elems = p.D >> 5;
    const uint d_off = lane * elems;
    const float q_scale2 = p.scale * LOG2E;

    const bfloat* q_ptr = q_in + (usize(s) * usize(p.HQ) + usize(hq)) * usize(p.D);
    float qv[8];
    float o_acc[8];
    if (p.D == 256u) {
        const F4 q0 = load_bf16x4(q_ptr + d_off);
        const F4 q1 = load_bf16x4(q_ptr + d_off + 4u);
        qv[0] = q0.x * q_scale2; qv[1] = q0.y * q_scale2;
        qv[2] = q0.z * q_scale2; qv[3] = q0.w * q_scale2;
        qv[4] = q1.x * q_scale2; qv[5] = q1.y * q_scale2;
        qv[6] = q1.z * q_scale2; qv[7] = q1.w * q_scale2;
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) o_acc[i] = 0.0f;
    } else {
        for (uint i = 0u; i < elems; ++i) {
            qv[i] = float(q_ptr[d_off + i]) * q_scale2;
            o_acc[i] = 0.0f;
        }
    }

    const usize kv_head_base = usize(hk) * usize(p.max_ctx) * usize(p.D);
    const int* idx_row = tok_indices + usize(s) * usize(sp.sel_k);
    float m_max = neg_inf();
    float l_sum = 0.0f;

    for (uint j = j_start + sg_id; j < j_end; j += NSG) {
        const int t = idx_row[j];
        if (t < 0) continue;
        const bfloat* kp = k_cache + kv_head_base + usize(t) * usize(p.D);
        const bfloat* vp = v_cache + kv_head_base + usize(t) * usize(p.D);
        float dot = 0.0f;
        if (p.D == 256u) {
            const F4 ka = load_bf16x4(kp + d_off);
            const F4 kb = load_bf16x4(kp + d_off + 4u);
            dot = fmaf(qv[0], ka.x, fmaf(qv[1], ka.y, fmaf(qv[2], ka.z, fmaf(qv[3], ka.w,
                  fmaf(qv[4], kb.x, fmaf(qv[5], kb.y, fmaf(qv[6], kb.z, qv[7] * kb.w)))))));
        } else {
            for (uint i = 0u; i < elems; ++i) {
                dot = fmaf(qv[i], float(kp[d_off + i]), dot);
            }
        }
        const float score = simd_sum(dot);
        const float new_m = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? exp2f(m_max - new_m) : 0.0f;
        const float w = exp2f(score - new_m);
        l_sum = fmaf(l_sum, alpha, w);
        m_max = new_m;

        if (p.D == 256u) {
            const F4 va = load_bf16x4(vp + d_off);
            const F4 vb = load_bf16x4(vp + d_off + 4u);
            o_acc[0] = fmaf(o_acc[0], alpha, w * va.x);
            o_acc[1] = fmaf(o_acc[1], alpha, w * va.y);
            o_acc[2] = fmaf(o_acc[2], alpha, w * va.z);
            o_acc[3] = fmaf(o_acc[3], alpha, w * va.w);
            o_acc[4] = fmaf(o_acc[4], alpha, w * vb.x);
            o_acc[5] = fmaf(o_acc[5], alpha, w * vb.y);
            o_acc[6] = fmaf(o_acc[6], alpha, w * vb.z);
            o_acc[7] = fmaf(o_acc[7], alpha, w * vb.w);
        } else {
            for (uint i = 0u; i < elems; ++i) {
                o_acc[i] = fmaf(o_acc[i], alpha, w * float(vp[d_off + i]));
            }
        }
    }

    __shared__ float tg_m[NSG];
    __shared__ float tg_l[NSG];
    __shared__ float tg_o[NSG][256];
    if (lane == 0u) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    for (uint i = 0u; i < elems; ++i) {
        tg_o[sg_id][d_off + i] = o_acc[i];
    }
    threadgroup_barrier_all();

    if (sg_id == 0u) {
        float g_max = neg_inf();
#pragma unroll
        for (uint k = 0u; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) g_max = fmaxf(g_max, tg_m[k]);
        }
        float g_l = 0.0f;
        float scales[NSG];
#pragma unroll
        for (uint k = 0u; k < NSG; ++k) {
            const float sc = (tg_l[k] > 0.0f) ? exp2f(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fmaf(tg_l[k], sc, g_l);
        }
        for (uint i = 0u; i < elems; ++i) {
            const uint d = d_off + i;
            float acc = 0.0f;
#pragma unroll
            for (uint k = 0u; k < NSG; ++k) acc = fmaf(tg_o[k][d], scales[k], acc);
            partial_out[out_base + usize(d)] = acc;
        }
        if (lane == 0u) {
            partial_out[out_base + usize(p.D)] = g_max;
            partial_out[out_base + usize(p.D) + 1u] = g_l;
        }
    }
}

Q4_KERNEL qsa_sdpa_splitkv_reduce_gated_native(
    Q4_GRID_PARAM,
    const float* __restrict__ partial_in,
    const bfloat* __restrict__ proj_all,
    bfloat* __restrict__ out,
    const qsa_ops_detail::QsaSplitKvParams sp
) {
    using namespace qsa_ops_detail;
    (void)q4_threads_per_grid;
    const QsaParams& p = sp.base;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint hq = tgid.y;
    const uint s = tgid.z;
    if (hq >= p.HQ || s >= p.S) {
        return;
    }

    const uint nsp = min(sp.num_splits, 16u);
    const usize head_base = usize(s * p.HQ + hq) * usize(sp.num_splits) * usize(sp.split_stride);

    float m_arr[16];
    float l_arr[16];
    float g_max = neg_inf();
    for (uint k = 0u; k < nsp; ++k) {
        const usize p_off = head_base + usize(k) * usize(sp.split_stride);
        const float mk = partial_in[p_off + usize(p.D)];
        const float lk = partial_in[p_off + usize(p.D) + 1u];
        m_arr[k] = mk;
        l_arr[k] = lk;
        if (lk > 0.0f) g_max = fmaxf(g_max, mk);
    }

    float g_l = 0.0f;
    float scales[16];
    for (uint k = 0u; k < nsp; ++k) {
        const float sc = (l_arr[k] > 0.0f) ? exp2f(m_arr[k] - g_max) : 0.0f;
        scales[k] = sc;
        g_l = fmaf(l_arr[k], sc, g_l);
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    const bfloat* gate_ptr =
        proj_all + usize(s) * usize(p.in_stride) + usize(hq) * usize(2u * p.D) + p.D;
    bfloat* out_ptr = out + usize(s) * usize(p.HQ * p.D) + usize(hq) * usize(p.D);

    for (uint d = tid; d < p.D; d += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < nsp; ++k) {
            if (l_arr[k] > 0.0f) {
                const usize p_off = head_base + usize(k) * usize(sp.split_stride);
                acc = fmaf(partial_in[p_off + usize(d)], scales[k], acc);
            }
        }
        const float gv = float(gate_ptr[d]);
        const float sig = 1.0f / (1.0f + expf(-gv));
        out_ptr[d] = bfloat((acc * inv_l) * sig);
    }
}

// ---------------------------------------------------------------------------------------------
// 8. SM80+ Tensor Core FlashAttention-2 QSA Prefill (Dense & Sparse-Indexed, D = 256, GQA = 8).
//    Exact kernel names & launch ABI parity with Metal 4.1 `qsa_{dense,indexed}_sdpa_prefill_nax`
//    so `models/qwen4` automatically dispatches SM80+ Tensor Core MMA on Ampere/Ada/Hopper/Blackwell.
// ---------------------------------------------------------------------------------------------

namespace qsa_tc_detail {

__device__ __forceinline__ uint pack_bf16x2(ushort lo, ushort hi) {
    return static_cast<uint>(lo) | (static_cast<uint>(hi) << 16);
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    float e = qsa_ops_detail::qsa_fast_expf(-fabsf(x));
    return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

}  // namespace qsa_tc_detail

// Dense QSA Tensor Core FlashAttention-2 Prefill (`M_TILE = 32` = 4 tokens x 8 GQA heads, D = 256).
// Grid (threadgroups): (1, HK, ceil(S / 4)), Block: (256, 1, 1) (8 warps = 2x4 M/N partition).
Q4_KERNEL_BOUNDS(256, 2) qsa_dense_sdpa_prefill_nax(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q_in,
    const bfloat* __restrict__ k_cache,
    const bfloat* __restrict__ v_cache,
    const bfloat* __restrict__ proj_all,
    bfloat* __restrict__ out,
    const qsa_ops_detail::QsaParams p
) {
    using namespace qsa_ops_detail;
    (void)q4_threads_per_grid;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint hk = tgid.y;
    const uint s0 = tgid.z * 4u;
    if (hk >= p.HK || s0 >= p.S) return;

    const uint n_tok = min(4u, p.S - s0);
    const uint n_rows = n_tok * 8u;
    const uint max_kv_len = p.offset + s0 + n_tok;
    const usize kv_head_base = usize(hk) * usize(p.max_ctx) * 256u;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint D_PAD = 264u;
    constexpr uint P_PAD = 40u;
    __shared__ __align__(16) ushort sQ[32u * D_PAD];
    __shared__ __align__(16) ushort sKV[32u * D_PAD];
    __shared__ float sS[32u * 32u];
    __shared__ __align__(16) ushort sP[32u * P_PAD];
    __shared__ float sM[32u];
    __shared__ float sL[32u];
    __shared__ float sAlpha[32u];

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wm = warp_id >> 2;  // 0..1 (16 query rows per half)
    const uint wn = warp_id & 3u;  // 0..3 (8 KV cols in QK^T, 64 D cols in PV)
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    // 1. Load Q[32, 256] once into sQ (4 x uint4 = 32 bf16 per thread across 256 threads).
#pragma unroll
    for (uint iter = 0u; iter < 4u; ++iter) {
        const uint vec_idx = iter * 256u + tid;  // 0..1023 (32 rows x 32 uint4/row)
        const uint r = vec_idx >> 5;
        const uint c8 = (vec_idx & 31u) << 3;
        ushort* dst = sQ + r * D_PAD + c8;
        if (r < n_rows) {
            const uint s = s0 + (r >> 3);
            const uint hq = hk * 8u + (r & 7u);
            const bfloat* src = q_in + (usize(s) * usize(p.HQ) + usize(hq)) * 256u + c8;
            *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < 32u) {
        sM[tid] = neg_inf();
        sL[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
    }

    float o_acc[8][4];
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        o_acc[ni][0] = 0.0f;
        o_acc[ni][1] = 0.0f;
        o_acc[ni][2] = 0.0f;
        o_acc[ni][3] = 0.0f;
    }
    const float q_scale2 = p.scale * LOG2E;
    __syncthreads();

    for (uint k0 = 0u; k0 < max_kv_len; k0 += 32u) {
        const uint tile_k = min(32u, max_kv_len - k0);

        // 2. Stage K[k0..k0+32, 0..256] into sKV.
#pragma unroll
        for (uint iter = 0u; iter < 4u; ++iter) {
            const uint vec_idx = iter * 256u + tid;
            const uint kr = vec_idx >> 5;
            const uint c8 = (vec_idx & 31u) << 3;
            ushort* dst = sKV + kr * D_PAD + c8;
            if (kr < tile_k) {
                const bfloat* src = k_cache + kv_head_base + usize(k0 + kr) * 256u + c8;
                *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 3. QK^T Tensor Core MMA: [32, 256] @ [32, 256]^T -> sS[32, 32].
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint kd = 0u; kd < 256u; kd += 16u) {
            const ushort* ap0 = sQ + (wm * 16u + gid) * D_PAD + kd;
            const ushort* ap1 = ap0 + 8u * D_PAD;
            const uint a_frag[4] = {
                qsa_tc_detail::pack_bf16x2(ap0[tid4 * 2u], ap0[tid4 * 2u + 1u]),
                qsa_tc_detail::pack_bf16x2(ap1[tid4 * 2u], ap1[tid4 * 2u + 1u]),
                qsa_tc_detail::pack_bf16x2(ap0[tid4 * 2u + 8u], ap0[tid4 * 2u + 9u]),
                qsa_tc_detail::pack_bf16x2(ap1[tid4 * 2u + 8u], ap1[tid4 * 2u + 9u]),
            };
            const ushort* bp = sKV + (wn * 8u + gid) * D_PAD + kd;
            const uint b_frag[2] = {
                qsa_tc_detail::pack_bf16x2(bp[tid4 * 2u], bp[tid4 * 2u + 1u]),
                qsa_tc_detail::pack_bf16x2(bp[tid4 * 2u + 8u], bp[tid4 * 2u + 9u]),
            };
            q4_mma_m16n8k16_bf16(s_acc, a_frag, b_frag, s_acc);
        }

        const uint sr0 = wm * 16u + gid;
        const uint sr1 = sr0 + 8u;
        const uint sc0 = wn * 8u + tid4 * 2u;
        const uint sc1 = sc0 + 1u;
        const uint q_end0 = p.offset + s0 + (sr0 >> 3);
        const uint q_end1 = p.offset + s0 + (sr1 >> 3);
        sS[sr0 * 32u + sc0] = (sr0 < n_rows && sc0 < tile_k && k0 + sc0 <= q_end0) ? (s_acc[0] * q_scale2) : neg_inf();
        sS[sr0 * 32u + sc1] = (sr0 < n_rows && sc1 < tile_k && k0 + sc1 <= q_end0) ? (s_acc[1] * q_scale2) : neg_inf();
        sS[sr1 * 32u + sc0] = (sr1 < n_rows && sc0 < tile_k && k0 + sc0 <= q_end1) ? (s_acc[2] * q_scale2) : neg_inf();
        sS[sr1 * 32u + sc1] = (sr1 < n_rows && sc1 < tile_k && k0 + sc1 <= q_end1) ? (s_acc[3] * q_scale2) : neg_inf();
        __syncthreads();

        // 4. Online Softmax (8 warps x 4 rows each, 32 lanes = 32 KV cols) + Stage V into sKV.
        for (uint dr = 0u; dr < 4u; ++dr) {
            const uint r = warp_id * 4u + dr;
            const float sc = sS[r * 32u + lane];
            const float row_max = simd_max(sc);
            const float old_m = sM[r];
            const float new_m = fmaxf(old_m, row_max);
            const float old_l = sL[r];
            const float alpha = (old_l > 0.0f && new_m > -1e29f) ? qsa_fast_exp2f(old_m - new_m) : 0.0f;
            const float pv = (sc > -1e29f && new_m > -1e29f) ? qsa_fast_exp2f(sc - new_m) : 0.0f;
            const float row_sum = simd_sum(pv);
            sP[r * P_PAD + lane] = q4_f32_to_bf16(pv);
            if (lane == 0u) {
                sM[r] = new_m;
                sL[r] = fmaf(old_l, alpha, row_sum);
                sAlpha[r] = alpha;
            }
        }
#pragma unroll
        for (uint iter = 0u; iter < 4u; ++iter) {
            const uint vec_idx = iter * 256u + tid;
            const uint vr = vec_idx >> 5;
            const uint c8 = (vec_idx & 31u) << 3;
            ushort* dst = sKV + vr * D_PAD + c8;
            if (vr < tile_k) {
                const bfloat* src = v_cache + kv_head_base + usize(k0 + vr) * 256u + c8;
                *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 5. Rescale O + PV Tensor Core MMA: [32, 32] @ [32, 256] -> o_acc[8][4].
        const float al0 = sAlpha[sr0];
        const float al1 = sAlpha[sr1];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            o_acc[ni][0] *= al0;
            o_acc[ni][1] *= al0;
            o_acc[ni][2] *= al1;
            o_acc[ni][3] *= al1;
        }
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint kc0 = ks * 16u + tid4 * 2u;
            const uint kc1 = kc0 + 8u;
            const ushort* pp0 = sP + sr0 * P_PAD;
            const ushort* pp1 = sP + sr1 * P_PAD;
            const uint a_frag[4] = {
                qsa_tc_detail::pack_bf16x2(pp0[kc0], pp0[kc0 + 1u]),
                qsa_tc_detail::pack_bf16x2(pp1[kc0], pp1[kc0 + 1u]),
                qsa_tc_detail::pack_bf16x2(pp0[kc1], pp0[kc1 + 1u]),
                qsa_tc_detail::pack_bf16x2(pp1[kc1], pp1[kc1 + 1u]),
            };
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const uint dcol = wn * 64u + static_cast<uint>(ni) * 8u + gid;
                const uint b_frag[2] = {
                    qsa_tc_detail::pack_bf16x2(sKV[kc0 * D_PAD + dcol], sKV[(kc0 + 1u) * D_PAD + dcol]),
                    qsa_tc_detail::pack_bf16x2(sKV[kc1 * D_PAD + dcol], sKV[(kc1 + 1u) * D_PAD + dcol]),
                };
                q4_mma_m16n8k16_bf16(o_acc[ni], a_frag, b_frag, o_acc[ni]);
            }
        }
        __syncthreads();
    }

    // 6. Final normalize + fused sigmoid gate epilogue.
    const uint or0 = wm * 16u + gid;
    const uint or1 = or0 + 8u;
    const float inv_l0 = (sL[or0] > 0.0f) ? (1.0f / sL[or0]) : 0.0f;
    const float inv_l1 = (sL[or1] > 0.0f) ? (1.0f / sL[or1]) : 0.0f;
    if (or0 < n_rows) {
        const uint s = s0 + (or0 >> 3);
        const uint hq = hk * 8u + (or0 & 7u);
        const bfloat* g_ptr = proj_all + usize(s) * usize(p.in_stride) + usize(hq) * 512u + 256u;
        bfloat* out_ptr = out + (usize(s) * usize(p.HQ) + usize(hq)) * 256u;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const uint c0 = wn * 64u + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint c1 = c0 + 1u;
            out_ptr[c0] = bfloat((o_acc[ni][0] * inv_l0) * qsa_tc_detail::fast_sigmoid(float(g_ptr[c0])));
            out_ptr[c1] = bfloat((o_acc[ni][1] * inv_l0) * qsa_tc_detail::fast_sigmoid(float(g_ptr[c1])));
        }
    }
    if (or1 < n_rows) {
        const uint s = s0 + (or1 >> 3);
        const uint hq = hk * 8u + (or1 & 7u);
        const bfloat* g_ptr = proj_all + usize(s) * usize(p.in_stride) + usize(hq) * 512u + 256u;
        bfloat* out_ptr = out + (usize(s) * usize(p.HQ) + usize(hq)) * 256u;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const uint c0 = wn * 64u + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint c1 = c0 + 1u;
            out_ptr[c0] = bfloat((o_acc[ni][2] * inv_l1) * qsa_tc_detail::fast_sigmoid(float(g_ptr[c0])));
            out_ptr[c1] = bfloat((o_acc[ni][3] * inv_l1) * qsa_tc_detail::fast_sigmoid(float(g_ptr[c1])));
        }
    }
#else
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint hq = hk * 8u + sg_id;
    const uint d_off = lane * 8u;
    for (uint dt = 0u; dt < n_tok; ++dt) {
        const uint s = s0 + dt;
        float qv[8];
        gqa8_load_q(q_in, p, s, hq, d_off, qv);
        float o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float m_max = neg_inf(), l_sum = 0.0f;
        const uint kv_len = p.offset + s + 1u;
        for (uint t = 0u; t < kv_len; ++t) {
            const bfloat* kp = k_cache + kv_head_base + usize(t) * 256u + d_off;
            const bfloat* vp = v_cache + kv_head_base + usize(t) * 256u + d_off;
            const float sc = simd_sum(dot8(qv, load_bf16x4(kp), load_bf16x4(kp + 4u)));
            const float new_m = fmaxf(m_max, sc);
            gqa8_rescale(o, l_sum, m_max, new_m);
            const float w = qsa_fast_exp2f(sc - new_m);
            l_sum += w;
            const F4 va = load_bf16x4(vp), vb = load_bf16x4(vp + 4u);
            o[0] = fmaf(w, va.x, o[0]); o[1] = fmaf(w, va.y, o[1]);
            o[2] = fmaf(w, va.z, o[2]); o[3] = fmaf(w, va.w, o[3]);
            o[4] = fmaf(w, vb.x, o[4]); o[5] = fmaf(w, vb.y, o[5]);
            o[6] = fmaf(w, vb.z, o[6]); o[7] = fmaf(w, vb.w, o[7]);
        }
        gqa8_store_gated(proj_all, out, p, s, hq, d_off, o, l_sum);
    }
#endif
}

// Sparse-Indexed QSA Tensor Core FlashAttention-2 Prefill (`M_TILE = 16` = 1 token x 8 GQA heads
// padded to 16, D = 256). Grid (threadgroups): (1, HK, S), Block: (256, 1, 1) (8 warps).
Q4_KERNEL_BOUNDS(256, 2) qsa_indexed_sdpa_prefill_nax(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q_in,
    const bfloat* __restrict__ k_cache,
    const bfloat* __restrict__ v_cache,
    const bfloat* __restrict__ proj_all,
    const int* __restrict__ tok_indices,
    bfloat* __restrict__ out,
    const qsa_ops_detail::QsaSparseParams sp
) {
    using namespace qsa_ops_detail;
    (void)q4_threads_per_grid;
    const QsaParams& p = sp.base;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint hk = tgid.y;
    const uint s = tgid.z;
    if (hk >= p.HK || s >= p.S) return;

    const usize kv_head_base = usize(hk) * usize(p.max_ctx) * 256u;
    const int* idx_row = tok_indices + usize(s) * usize(sp.sel_k);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint D_PAD = 264u;
    constexpr uint P_PAD = 40u;
    __shared__ __align__(16) ushort sQ[16u * D_PAD];
    __shared__ __align__(16) ushort sKV[32u * D_PAD];
    __shared__ int sIdx[32u];
    __shared__ float sSPart[2u][16u * 32u];
    __shared__ __align__(16) ushort sP[16u * P_PAD];
    __shared__ float sM[8u];
    __shared__ float sL[8u];
    __shared__ float sAlpha[8u];

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wm = warp_id >> 2;  // 0..1 (splits D=0..128 vs 128..256 in QK^T)
    const uint wn = warp_id & 3u;  // 0..3 (8 KV cols in QK^T)
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    // 1. Load Q[0..8, 0..256] into sQ[0..8], zero sQ[8..16].
#pragma unroll
    for (uint iter = 0u; iter < 2u; ++iter) {
        const uint vec_idx = iter * 256u + tid;  // 0..511 (16 rows x 32 uint4/row)
        const uint r = vec_idx >> 5;
        const uint c8 = (vec_idx & 31u) << 3;
        ushort* dst = sQ + r * D_PAD + c8;
        if (r < 8u) {
            const uint hq = hk * 8u + r;
            const bfloat* src = q_in + (usize(s) * usize(p.HQ) + usize(hq)) * 256u + c8;
            *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < 8u) {
        sM[tid] = neg_inf();
        sL[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
    }

    // All 8 warps split D=256 in PV (warp_id owns 32 D-cols = 4 MMA N-tiles of 8!).
    float o_acc[4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        o_acc[ni][0] = 0.0f;
        o_acc[ni][1] = 0.0f;
        o_acc[ni][2] = 0.0f;
        o_acc[ni][3] = 0.0f;
    }
    const float q_scale2 = p.scale * LOG2E;
    __syncthreads();

    for (uint j0 = 0u; j0 < sp.sel_k; j0 += 32u) {
        if (tid < 32u) {
            const uint j = j0 + tid;
            sIdx[tid] = (j < sp.sel_k) ? __ldg(idx_row + j) : -1;
        }
        __syncthreads();

        // 2. Stage K[sIdx[0..32], 0..256] into sKV.
#pragma unroll
        for (uint iter = 0u; iter < 4u; ++iter) {
            const uint vec_idx = iter * 256u + tid;
            const uint kr = vec_idx >> 5;
            const uint c8 = (vec_idx & 31u) << 3;
            ushort* dst = sKV + kr * D_PAD + c8;
            const int ti = sIdx[kr];
            if (ti >= 0) {
                const bfloat* src = k_cache + kv_head_base + usize(ti) * 256u + c8;
                *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 3. Split-D QK^T Tensor Core MMA: wm=0 does kd=0..128, wm=1 does kd=128..256.
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint kd_start = wm * 128u;
        for (uint kd = kd_start; kd < kd_start + 128u; kd += 16u) {
            const ushort* ap0 = sQ + gid * D_PAD + kd;
            const ushort* ap1 = ap0 + 8u * D_PAD;
            const uint a_frag[4] = {
                qsa_tc_detail::pack_bf16x2(ap0[tid4 * 2u], ap0[tid4 * 2u + 1u]),
                qsa_tc_detail::pack_bf16x2(ap1[tid4 * 2u], ap1[tid4 * 2u + 1u]),
                qsa_tc_detail::pack_bf16x2(ap0[tid4 * 2u + 8u], ap0[tid4 * 2u + 9u]),
                qsa_tc_detail::pack_bf16x2(ap1[tid4 * 2u + 8u], ap1[tid4 * 2u + 9u]),
            };
            const ushort* bp = sKV + (wn * 8u + gid) * D_PAD + kd;
            const uint b_frag[2] = {
                qsa_tc_detail::pack_bf16x2(bp[tid4 * 2u], bp[tid4 * 2u + 1u]),
                qsa_tc_detail::pack_bf16x2(bp[tid4 * 2u + 8u], bp[tid4 * 2u + 9u]),
            };
            q4_mma_m16n8k16_bf16(s_acc, a_frag, b_frag, s_acc);
        }
        const uint sc0 = wn * 8u + tid4 * 2u;
        const uint sc1 = sc0 + 1u;
        sSPart[wm][gid * 32u + sc0] = s_acc[0];
        sSPart[wm][gid * 32u + sc1] = s_acc[1];
        __syncthreads();

        // 4. Online Softmax (warp_id owns head r = warp_id, 32 lanes = 32 KV cols) + Stage V.
        {
            const uint r = warp_id;
            const int ti = sIdx[lane];
            const float sc = (ti >= 0)
                ? ((sSPart[0][r * 32u + lane] + sSPart[1][r * 32u + lane]) * q_scale2)
                : neg_inf();
            const float row_max = simd_max(sc);
            const float old_m = sM[r];
            const float new_m = fmaxf(old_m, row_max);
            const float old_l = sL[r];
            const float alpha = (old_l > 0.0f && new_m > -1e29f) ? qsa_fast_exp2f(old_m - new_m) : 0.0f;
            const float pv = (sc > -1e29f && new_m > -1e29f) ? qsa_fast_exp2f(sc - new_m) : 0.0f;
            const float row_sum = simd_sum(pv);
            sP[r * P_PAD + lane] = q4_f32_to_bf16(pv);
            sP[(r + 8u) * P_PAD + lane] = 0u;
            if (lane == 0u) {
                sM[r] = new_m;
                sL[r] = fmaf(old_l, alpha, row_sum);
                sAlpha[r] = alpha;
            }
        }
#pragma unroll
        for (uint iter = 0u; iter < 4u; ++iter) {
            const uint vec_idx = iter * 256u + tid;
            const uint vr = vec_idx >> 5;
            const uint c8 = (vec_idx & 31u) << 3;
            ushort* dst = sKV + vr * D_PAD + c8;
            const int ti = sIdx[vr];
            if (ti >= 0) {
                const bfloat* src = v_cache + kv_head_base + usize(ti) * 256u + c8;
                *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 5. Rescale O + PV Tensor Core MMA: all 8 warps split D=256 (32 D-cols/warp).
        const float al0 = sAlpha[gid];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            o_acc[ni][0] *= al0;
            o_acc[ni][1] *= al0;
        }
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint kc0 = ks * 16u + tid4 * 2u;
            const uint kc1 = kc0 + 8u;
            const ushort* pp0 = sP + gid * P_PAD;
            const ushort* pp1 = sP + (gid + 8u) * P_PAD;
            const uint a_frag[4] = {
                qsa_tc_detail::pack_bf16x2(pp0[kc0], pp0[kc0 + 1u]),
                qsa_tc_detail::pack_bf16x2(pp1[kc0], pp1[kc0 + 1u]),
                qsa_tc_detail::pack_bf16x2(pp0[kc1], pp0[kc1 + 1u]),
                qsa_tc_detail::pack_bf16x2(pp1[kc1], pp1[kc1 + 1u]),
            };
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint dcol = warp_id * 32u + static_cast<uint>(ni) * 8u + gid;
                const uint b_frag[2] = {
                    qsa_tc_detail::pack_bf16x2(sKV[kc0 * D_PAD + dcol], sKV[(kc0 + 1u) * D_PAD + dcol]),
                    qsa_tc_detail::pack_bf16x2(sKV[kc1 * D_PAD + dcol], sKV[(kc1 + 1u) * D_PAD + dcol]),
                };
                q4_mma_m16n8k16_bf16(o_acc[ni], a_frag, b_frag, o_acc[ni]);
            }
        }
        __syncthreads();
    }

    // 6. Final normalize + fused sigmoid gate epilogue (rows 0..7 = gid).
    const uint hq = hk * 8u + gid;
    const float inv_l = (sL[gid] > 0.0f) ? (1.0f / sL[gid]) : 0.0f;
    const bfloat* g_ptr = proj_all + usize(s) * usize(p.in_stride) + usize(hq) * 512u + 256u;
    bfloat* out_ptr = out + (usize(s) * usize(p.HQ) + usize(hq)) * 256u;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint c0 = warp_id * 32u + static_cast<uint>(ni) * 8u + tid4 * 2u;
        const uint c1 = c0 + 1u;
        out_ptr[c0] = bfloat((o_acc[ni][0] * inv_l) * qsa_tc_detail::fast_sigmoid(float(g_ptr[c0])));
        out_ptr[c1] = bfloat((o_acc[ni][1] * inv_l) * qsa_tc_detail::fast_sigmoid(float(g_ptr[c1])));
    }
#else
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint hq = hk * 8u + sg_id;
    const uint d_off = lane * 8u;
    float qv[8];
    gqa8_load_q(q_in, p, s, hq, d_off, qv);
    float o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = neg_inf(), l_sum = 0.0f;
    for (uint j = 0u; j < sp.sel_k; ++j) {
        const int ti = idx_row[j];
        if (ti < 0) continue;
        const bfloat* kp = k_cache + kv_head_base + usize(ti) * 256u + d_off;
        const bfloat* vp = v_cache + kv_head_base + usize(ti) * 256u + d_off;
        const float sc = simd_sum(dot8(qv, load_bf16x4(kp), load_bf16x4(kp + 4u)));
        const float new_m = fmaxf(m_max, sc);
        gqa8_rescale(o, l_sum, m_max, new_m);
        const float w = qsa_fast_exp2f(sc - new_m);
        l_sum += w;
        const F4 va = load_bf16x4(vp), vb = load_bf16x4(vp + 4u);
        o[0] = fmaf(w, va.x, o[0]); o[1] = fmaf(w, va.y, o[1]);
        o[2] = fmaf(w, va.z, o[2]); o[3] = fmaf(w, va.w, o[3]);
        o[4] = fmaf(w, vb.x, o[4]); o[5] = fmaf(w, vb.y, o[5]);
        o[6] = fmaf(w, vb.z, o[6]); o[7] = fmaf(w, vb.w, o[7]);
    }
    gqa8_store_gated(proj_all, out, p, s, hq, d_off, o, l_sum);
#endif
}
