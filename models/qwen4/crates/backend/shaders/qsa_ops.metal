// Native Metal 4 QSA (Qwen Sparse Attention) kernels (`clade:DES-398` Phase M1).
//   1. `qsa_qk_norm_rope_kv_write_native`: zero-copy reads fused `in_proj[S, stride]`, applies
//      Q/K RMSNorm + partial NeoX RoPE, writes `q_out[S, HQ, D]`, AND writes `k, v` DIRECTLY into
//      pre-allocated `kv_cache[HK, max_ctx, D]` at `pos = offset + s` (zero KV copy!).
//   2. `qsa_dense_sdpa_gated_native`: online-softmax GQA causal attention (`HQ=16, HK=2, D=256`)
//      directly reading `kv_cache` + FUSED `out * sigmoid(gate)` reading interleaved `gate` from
//      `proj_all` (eliminates separate `mul_sigmoid` dispatch!).
//   3. `qsa_indexer_block_pool_rope_native`: updates `IndexerCache` block keys (`r=4` mean pool
//      + RMSNorm + RoPE) for newly completed blocks.
//   4. `qsa_indexed_sdpa_gated_native`: zero-copy sparse indexed attention (`ctx > 2048`) directly
//      reading selected `kv_cache` rows + fused `mul_sigmoid` gate!

#include <metal_stdlib>
#include <metal_simdgroup>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;

struct QsaParams {
    uint S;
    uint HQ;         // 16
    uint HK;         // 2
    uint D;          // 256
    uint in_stride;  // 10880
    uint k_off;      // 8192
    uint v_off;      // 8704
    uint rotary_dim; // 64
    uint offset;     // current KV cache offset before this step
    uint max_ctx;    // KV cache capacity (stride along time axis)
    float eps;       // 1e-6
    float log_theta_inv; // -2.0 * log2(rope_theta) / rotary_dim
    float scale;     // 1.0 / sqrt(D)
};

// ---------------------------------------------------------------------------
// 1. Zero-copy Q/K RMSNorm + partial NeoX RoPE + Direct KV-Cache Write
//    Grid: (32, HQ + 2 * HK, S), Threadgroup: (32, 1, 1).
//      y in [0, HQ)            -> Q head `h = y`: RMSNorm + RoPE -> q_out[s, h, :]
//      y in [HQ, HQ + HK)      -> K head `h = y - HQ`: RMSNorm + RoPE -> k_cache[h, offset+s, :]
//      y in [HQ + HK, HQ+2*HK) -> V head `h = y - HQ - HK`: direct copy -> v_cache[h, offset+s, :]
// ---------------------------------------------------------------------------

kernel void qsa_qk_norm_rope_kv_write_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* q_w [[buffer(1)]],
    const device bfloat* k_w [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_cache [[buffer(4)]],
    device bfloat* v_cache [[buffer(5)]],
    constant QsaParams& p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint head_slot = gid.y;
    uint s = gid.z;
    if (s >= p.S || head_slot >= p.HQ + 2 * p.HK) {
        return;
    }

    size_t tok_base = size_t(s) * size_t(p.in_stride);
    uint kv_pos = p.offset + s;

    if (head_slot >= p.HQ + p.HK) {
        // V head: direct vectorized `bfloat4` copy into v_cache[vh, offset + s, 0..D].
        uint vh = head_slot - (p.HQ + p.HK);
        const device bfloat* v_in = proj_all + tok_base + p.v_off + size_t(vh) * size_t(p.D);
        device bfloat* v_dst =
            v_cache + (size_t(vh) * size_t(p.max_ctx) + size_t(kv_pos)) * size_t(p.D);
        uint d4 = p.D >> 2;
        const device bfloat4* vs4 = reinterpret_cast<const device bfloat4*>(v_in);
        device bfloat4* vd4 = reinterpret_cast<device bfloat4*>(v_dst);
        for (uint i = lane; i < d4; i += 32) {
            vd4[i] = vs4[i];
        }
        return;
    }

    bool is_q = (head_slot < p.HQ);
    uint h_idx = is_q ? head_slot : (head_slot - p.HQ);
    const device bfloat* in_ptr = is_q
        ? (proj_all + tok_base + size_t(h_idx) * size_t(2 * p.D))
        : (proj_all + tok_base + p.k_off + size_t(h_idx) * size_t(p.D));
    const device bfloat* w_ptr = is_q ? q_w : k_w;
    device bfloat* out_ptr = is_q
        ? (q_out + (size_t(s) * size_t(p.HQ) + size_t(h_idx)) * size_t(p.D))
        : (k_cache + (size_t(h_idx) * size_t(p.max_ctx) + size_t(kv_pos)) * size_t(p.D));

    // Cache `in_ptr` ONCE in registers (eliminating redundant DRAM read for D == 256!).
    if (p.D == 256 && p.rotary_dim == 64) {
        float xv[8];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            float v = float(in_ptr[lane + i * 32]);
            xv[i] = v;
            sq = fma(v, v, sq);
        }
        float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + p.eps);
        float x0 = xv[0] * inv_rms * float(w_ptr[lane]);
        float x1 = xv[1] * inv_rms * float(w_ptr[lane + 32]);
        float angle = float(kv_pos) * exp2(float(lane) * p.log_theta_inv);
        float c_val;
        float s_val = sincos(angle, c_val);
        out_ptr[lane] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[lane + 32] = bfloat(x0 * s_val + x1 * c_val);
        #pragma clang loop unroll(full)
        for (uint i = 2; i < 8; ++i) {
            uint d = lane + i * 32;
            out_ptr[d] = bfloat(xv[i] * inv_rms * float(w_ptr[d]));
        }
        return;
    }

    float sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32) {
        float v = float(in_ptr[d]);
        sq = fma(v, v, sq);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    float pos = float(kv_pos);
    uint half_rot = p.rotary_dim >> 1;
    for (uint j = lane; j < half_rot; j += 32) {
        float x0 = float(in_ptr[j]) * inv_rms * float(w_ptr[j]);
        float x1 = float(in_ptr[j + half_rot]) * inv_rms * float(w_ptr[j + half_rot]);
        float angle = pos * exp2(float(j) * p.log_theta_inv);
        float c_val;
        float s_val = sincos(angle, c_val);
        out_ptr[j] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[j + half_rot] = bfloat(x0 * s_val + x1 * c_val);
    }
    for (uint d = p.rotary_dim + lane; d < p.D; d += 32) {
        out_ptr[d] = bfloat(float(in_ptr[d]) * inv_rms * float(w_ptr[d]));
    }
}

// ---------------------------------------------------------------------------
// 2. Single-Pass Zero-Scratch Flash-Decoding Causal GQA Dense Attention + FUSED `mul_sigmoid`!
//    Grid (threadgroups): (1, HQ, S), Threadgroup: (256, 1, 1) (8 simdgroups per query head!).
//    - 8 simdgroups cooperatively split KV time `t = sg_id; t < kv_len; t += 8` (8x parallelism!)
//    - Contiguous `bfloat4` vectorized K/V loads (`lane * 8` for D=256 -> 2 loads instead of 8!)
//    - On-chip 8 KiB threadgroup SRAM online-softmax merge across the 8 splits (zero 2nd dispatch!)
//    - Fused `out * sigmoid(gate)` reading interleaved gate directly from `proj_all`.
// ---------------------------------------------------------------------------

kernel void qsa_dense_sdpa_gated_native(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device bfloat* proj_all [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant QsaParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint NSG = 8;
    uint hq = tgid.y;
    uint s = tgid.z;
    if (hq >= p.HQ || s >= p.S) {
        return;
    }

    uint group = p.HQ / p.HK;
    uint hk = hq / group;
    uint kv_len = p.offset + s + 1;
    uint elems = p.D >> 5; // 8 for D=256, 4 for D=128
    uint d_off = lane * elems;

    const device bfloat* q_ptr = q_in + (size_t(s) * size_t(p.HQ) + size_t(hq)) * size_t(p.D);
    float qv[8];
    float o_acc[8];
    if (p.D == 256) {
        const device bfloat4* qp = reinterpret_cast<const device bfloat4*>(q_ptr + d_off);
        bfloat4 q0 = qp[0]; bfloat4 q1 = qp[1];
        qv[0] = float(q0.x) * p.scale; qv[1] = float(q0.y) * p.scale;
        qv[2] = float(q0.z) * p.scale; qv[3] = float(q0.w) * p.scale;
        qv[4] = float(q1.x) * p.scale; qv[5] = float(q1.y) * p.scale;
        qv[6] = float(q1.z) * p.scale; qv[7] = float(q1.w) * p.scale;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) o_acc[i] = 0.0f;
    } else {
        for (uint i = 0; i < elems; ++i) {
            qv[i] = float(q_ptr[d_off + i]) * p.scale;
            o_acc[i] = 0.0f;
        }
    }

    size_t kv_head_base = size_t(hk) * size_t(p.max_ctx) * size_t(p.D);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint t = sg_id; t < kv_len; t += NSG) {
        const device bfloat* kp = k_cache + kv_head_base + size_t(t) * size_t(p.D);
        const device bfloat* vp = v_cache + kv_head_base + size_t(t) * size_t(p.D);

        float dot = 0.0f;
        if (p.D == 256) {
            const device bfloat4* k4 = reinterpret_cast<const device bfloat4*>(kp + d_off);
            bfloat4 ka = k4[0]; bfloat4 kb = k4[1];
            dot = fma(qv[0], float(ka.x), fma(qv[1], float(ka.y), fma(qv[2], float(ka.z),
                  fma(qv[3], float(ka.w), fma(qv[4], float(kb.x), fma(qv[5], float(kb.y),
                  fma(qv[6], float(kb.z), qv[7] * float(kb.w))))))));
        } else {
            for (uint i = 0; i < elems; ++i) {
                dot = fma(qv[i], float(kp[d_off + i]), dot);
            }
        }
        float score = simd_sum(dot);

        float new_m = max(m_max, score);
        float alpha = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
        float w = exp(score - new_m);
        l_sum = fma(l_sum, alpha, w);
        m_max = new_m;

        if (p.D == 256) {
            const device bfloat4* v4 = reinterpret_cast<const device bfloat4*>(vp + d_off);
            bfloat4 va = v4[0]; bfloat4 vb = v4[1];
            o_acc[0] = fma(o_acc[0], alpha, w * float(va.x));
            o_acc[1] = fma(o_acc[1], alpha, w * float(va.y));
            o_acc[2] = fma(o_acc[2], alpha, w * float(va.z));
            o_acc[3] = fma(o_acc[3], alpha, w * float(va.w));
            o_acc[4] = fma(o_acc[4], alpha, w * float(vb.x));
            o_acc[5] = fma(o_acc[5], alpha, w * float(vb.y));
            o_acc[6] = fma(o_acc[6], alpha, w * float(vb.z));
            o_acc[7] = fma(o_acc[7], alpha, w * float(vb.w));
        } else {
            for (uint i = 0; i < elems; ++i) {
                o_acc[i] = fma(o_acc[i], alpha, w * float(vp[d_off + i]));
            }
        }
    }

    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];
    threadgroup float tg_o[NSG][256];

    if (lane == 0) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    for (uint i = 0; i < elems; ++i) {
        tg_o[sg_id][d_off + i] = o_acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float g_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) {
                g_max = max(g_max, tg_m[k]);
            }
        }
        float g_l = 0.0f;
        float scales[NSG];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < NSG; ++k) {
            float sc = (tg_l[k] > 0.0f) ? exp(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fma(tg_l[k], sc, g_l);
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

        const device bfloat* gate_ptr =
            proj_all + size_t(s) * size_t(p.in_stride) + size_t(hq) * size_t(2 * p.D) + p.D;
        device bfloat* out_ptr = out + size_t(s) * size_t(p.HQ * p.D) + size_t(hq) * size_t(p.D);

        for (uint i = 0; i < elems; ++i) {
            uint d = d_off + i;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0; k < NSG; ++k) {
                acc = fma(tg_o[k][d], scales[k], acc);
            }
            float gv = float(gate_ptr[d]);
            float sig = 1.0f / (1.0f + exp(-gv));
            out_ptr[d] = bfloat((acc * inv_l) * sig);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Single-Pass Flash-Decoding Sparse Indexed GQA Attention + FUSED `mul_sigmoid` Gate
//    Used when `kv_len > sparse_threshold` (2048): attends only over `sel_k` selected
//    KV positions in `tok_indices[S, sel_k]` (`-1` marks masked/padding slots).
//    Grid (threadgroups): (1, HQ, S), Threadgroup: (256, 1, 1) (8 simdgroups/head!).
// ---------------------------------------------------------------------------

struct QsaSparseParams {
    QsaParams base;
    uint sel_k;
};

kernel void qsa_indexed_sdpa_gated_native(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device bfloat* proj_all [[buffer(3)]],
    const device int* tok_indices [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant QsaSparseParams& sp [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint NSG = 8;
    constant QsaParams& p = sp.base;
    uint hq = tgid.y;
    uint s = tgid.z;
    if (hq >= p.HQ || s >= p.S) {
        return;
    }

    uint group = p.HQ / p.HK;
    uint hk = hq / group;
    uint elems = p.D >> 5;
    uint d_off = lane * elems;

    const device bfloat* q_ptr = q_in + (size_t(s) * size_t(p.HQ) + size_t(hq)) * size_t(p.D);
    float qv[8];
    float o_acc[8];
    for (uint i = 0; i < elems; ++i) {
        qv[i] = float(q_ptr[d_off + i]) * p.scale;
        o_acc[i] = 0.0f;
    }

    size_t kv_head_base = size_t(hk) * size_t(p.max_ctx) * size_t(p.D);
    const device int* idx_row = tok_indices + size_t(s) * size_t(sp.sel_k);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint j = sg_id; j < sp.sel_k; j += NSG) {
        int t = idx_row[j];
        if (t < 0) {
            continue;
        }
        const device bfloat* kp = k_cache + kv_head_base + size_t(t) * size_t(p.D);
        const device bfloat* vp = v_cache + kv_head_base + size_t(t) * size_t(p.D);

        float dot = 0.0f;
        if (p.D == 256) {
            const device bfloat4* k4 = reinterpret_cast<const device bfloat4*>(kp + d_off);
            bfloat4 ka = k4[0]; bfloat4 kb = k4[1];
            dot = fma(qv[0], float(ka.x), fma(qv[1], float(ka.y), fma(qv[2], float(ka.z),
                  fma(qv[3], float(ka.w), fma(qv[4], float(kb.x), fma(qv[5], float(kb.y),
                  fma(qv[6], float(kb.z), qv[7] * float(kb.w))))))));
        } else {
            for (uint i = 0; i < elems; ++i) {
                dot = fma(qv[i], float(kp[d_off + i]), dot);
            }
        }
        float score = simd_sum(dot);

        float new_m = max(m_max, score);
        float alpha = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
        float w = exp(score - new_m);
        l_sum = fma(l_sum, alpha, w);
        m_max = new_m;

        if (p.D == 256) {
            const device bfloat4* v4 = reinterpret_cast<const device bfloat4*>(vp + d_off);
            bfloat4 va = v4[0]; bfloat4 vb = v4[1];
            o_acc[0] = fma(o_acc[0], alpha, w * float(va.x));
            o_acc[1] = fma(o_acc[1], alpha, w * float(va.y));
            o_acc[2] = fma(o_acc[2], alpha, w * float(va.z));
            o_acc[3] = fma(o_acc[3], alpha, w * float(va.w));
            o_acc[4] = fma(o_acc[4], alpha, w * float(vb.x));
            o_acc[5] = fma(o_acc[5], alpha, w * float(vb.y));
            o_acc[6] = fma(o_acc[6], alpha, w * float(vb.z));
            o_acc[7] = fma(o_acc[7], alpha, w * float(vb.w));
        } else {
            for (uint i = 0; i < elems; ++i) {
                o_acc[i] = fma(o_acc[i], alpha, w * float(vp[d_off + i]));
            }
        }
    }

    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];
    threadgroup float tg_o[NSG][256];

    if (lane == 0) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    for (uint i = 0; i < elems; ++i) {
        tg_o[sg_id][d_off + i] = o_acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float g_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) {
                g_max = max(g_max, tg_m[k]);
            }
        }
        float g_l = 0.0f;
        float scales[NSG];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < NSG; ++k) {
            float sc = (tg_l[k] > 0.0f) ? exp(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fma(tg_l[k], sc, g_l);
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

        const device bfloat* gate_ptr =
            proj_all + size_t(s) * size_t(p.in_stride) + size_t(hq) * size_t(2 * p.D) + p.D;
        device bfloat* out_ptr = out + size_t(s) * size_t(p.HQ * p.D) + size_t(hq) * size_t(p.D);

        for (uint i = 0; i < elems; ++i) {
            uint d = d_off + i;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0; k < NSG; ++k) {
                acc = fma(tg_o[k][d], scales[k], acc);
            }
            float gv = float(gate_ptr[d]);
            float sig = 1.0f / (1.0f + exp(-gv));
            out_ptr[d] = bfloat((acc * inv_l) * sig);
        }
    }
}


// ---------------------------------------------------------------------------
// 4. Prefill GQA-8 Shared-KV Dense & Sparse SDPA + FUSED `mul_sigmoid` Gate (`S >= 8`)
//    In Qwen4 QSA (`HQ = 16, HK = 2, group = 8, D = 256`), all 8 query heads in a GQA group
//    attend to the EXACT same K/V vectors (and exact same `tok_indices[s, :]`).
//    1 threadgroup = 1 KV head `hk` x 1 query token `s`, with 8 simdgroups (`sg_id = 0..7`),
//    where simdgroup `sg_id` owns query head `hq = hk * 8 + sg_id`.
//    All 8 simdgroups cooperatively load 8 K+V vectors into `8 KiB` threadgroup SRAM ONCE
//    and reuse them across all 8 query heads -> 8x DRAM bandwidth reduction on `k_cache`/`v_cache`
//    and zero cross-simdgroup output reduction!
//    Grid (threadgroups): (1, HK, S), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

kernel void qsa_dense_sdpa_prefill_gqa8_native(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device bfloat* proj_all [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant QsaParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint hk = tgid.y;
    uint s = tgid.z;
    if (hk >= p.HK || s >= p.S) {
        return;
    }

    uint hq = hk * 8u + sg_id;
    uint d_off = lane * 8u; // D == 256

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale2 = p.scale * LOG2E;
    const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(
        q_in + (size_t(s) * size_t(p.HQ) + size_t(hq)) * 256u + d_off
    );
    bfloat4 qa = q4[0];
    bfloat4 qb = q4[1];
    float qv0 = float(qa.x) * q_scale2, qv1 = float(qa.y) * q_scale2;
    float qv2 = float(qa.z) * q_scale2, qv3 = float(qa.w) * q_scale2;
    float qv4 = float(qb.x) * q_scale2, qv5 = float(qb.y) * q_scale2;
    float qv6 = float(qb.z) * q_scale2, qv7 = float(qb.w) * q_scale2;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    uint kv_len = p.offset + s + 1u;
    size_t kv_head_base = size_t(hk) * size_t(p.max_ctx) * 256u;

    threadgroup bfloat K_tile[8 * 256];
    threadgroup bfloat V_tile[8 * 256];

    for (uint t0 = 0u; t0 < kv_len; t0 += 8u) {
        uint t_load = t0 + sg_id;
        threadgroup bfloat4* kd4 =
            reinterpret_cast<threadgroup bfloat4*>(K_tile + sg_id * 256u + d_off);
        threadgroup bfloat4* vd4 =
            reinterpret_cast<threadgroup bfloat4*>(V_tile + sg_id * 256u + d_off);
        if (t_load < kv_len) {
            const device bfloat4* ks4 = reinterpret_cast<const device bfloat4*>(
                k_cache + kv_head_base + size_t(t_load) * 256u + d_off
            );
            const device bfloat4* vs4 = reinterpret_cast<const device bfloat4*>(
                v_cache + kv_head_base + size_t(t_load) * 256u + d_off
            );
            kd4[0] = ks4[0]; kd4[1] = ks4[1];
            vd4[0] = vs4[0]; vd4[1] = vs4[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Tile-level base-2 softmax: compute all 8 scores, rescale `o0..o7` ONCE per 8 tokens!
        uint tile_cnt = min(8u, kv_len - t0);
        float scores[8];
        float tile_max = -INFINITY;
        for (uint j = 0u; j < tile_cnt; ++j) {
            const threadgroup bfloat4* k4 =
                reinterpret_cast<const threadgroup bfloat4*>(K_tile + j * 256u + d_off);
            bfloat4 ka = k4[0];
            bfloat4 kb = k4[1];
            float d0 = fma(qv0, float(ka.x), fma(qv2, float(ka.z), fma(qv4, float(kb.x), qv6 * float(kb.z))));
            float d1 = fma(qv1, float(ka.y), fma(qv3, float(ka.w), fma(qv5, float(kb.y), qv7 * float(kb.w))));
            float sc = simd_sum(d0 + d1);
            scores[j] = sc;
            tile_max = max(tile_max, sc);
        }

        float new_m = max(m_max, tile_max);
        float alpha = (l_sum > 0.0f) ? exp2(m_max - new_m) : 0.0f;
        l_sum *= alpha;
        o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
        o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;
        m_max = new_m;

        for (uint j = 0u; j < tile_cnt; ++j) {
            float w = exp2(scores[j] - new_m);
            l_sum += w;
            const threadgroup bfloat4* v4 =
                reinterpret_cast<const threadgroup bfloat4*>(V_tile + j * 256u + d_off);
            bfloat4 va = v4[0];
            bfloat4 vb = v4[1];
            o0 = fma(w, float(va.x), o0);
            o1 = fma(w, float(va.y), o1);
            o2 = fma(w, float(va.z), o2);
            o3 = fma(w, float(va.w), o3);
            o4 = fma(w, float(vb.x), o4);
            o5 = fma(w, float(vb.y), o5);
            o6 = fma(w, float(vb.z), o6);
            o7 = fma(w, float(vb.w), o7);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const device bfloat4* g4 = reinterpret_cast<const device bfloat4*>(
        proj_all + size_t(s) * size_t(p.in_stride) + size_t(hq) * 512u + 256u + d_off
    );
    bfloat4 ga = g4[0];
    bfloat4 gb = g4[1];
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(
        out + size_t(s) * size_t(p.HQ) * 256u + size_t(hq) * 256u + d_off
    );
    out4[0] = bfloat4(
        bfloat((o0 * inv_l) / (1.0f + exp(-float(ga.x)))),
        bfloat((o1 * inv_l) / (1.0f + exp(-float(ga.y)))),
        bfloat((o2 * inv_l) / (1.0f + exp(-float(ga.z)))),
        bfloat((o3 * inv_l) / (1.0f + exp(-float(ga.w))))
    );
    out4[1] = bfloat4(
        bfloat((o4 * inv_l) / (1.0f + exp(-float(gb.x)))),
        bfloat((o5 * inv_l) / (1.0f + exp(-float(gb.y)))),
        bfloat((o6 * inv_l) / (1.0f + exp(-float(gb.z)))),
        bfloat((o7 * inv_l) / (1.0f + exp(-float(gb.w))))
    );
}

kernel void qsa_indexed_sdpa_prefill_gqa8_native(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device bfloat* proj_all [[buffer(3)]],
    const device int* tok_indices [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant QsaSparseParams& sp [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constant QsaParams& p = sp.base;
    uint hk = tgid.y;
    uint s = tgid.z;
    if (hk >= p.HK || s >= p.S) {
        return;
    }

    uint hq = hk * 8u + sg_id;
    uint d_off = lane * 8u; // D == 256

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale2 = p.scale * LOG2E;
    const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(
        q_in + (size_t(s) * size_t(p.HQ) + size_t(hq)) * 256u + d_off
    );
    bfloat4 qa = q4[0];
    bfloat4 qb = q4[1];
    float qv0 = float(qa.x) * q_scale2, qv1 = float(qa.y) * q_scale2;
    float qv2 = float(qa.z) * q_scale2, qv3 = float(qa.w) * q_scale2;
    float qv4 = float(qb.x) * q_scale2, qv5 = float(qb.y) * q_scale2;
    float qv6 = float(qb.z) * q_scale2, qv7 = float(qb.w) * q_scale2;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    size_t kv_head_base = size_t(hk) * size_t(p.max_ctx) * 256u;
    const device int* idx_row = tok_indices + size_t(s) * size_t(sp.sel_k);

    threadgroup bfloat K_tile[8 * 256];
    threadgroup bfloat V_tile[8 * 256];
    threadgroup int T_tile[8];

    for (uint j0 = 0u; j0 < sp.sel_k; j0 += 8u) {
        int t = ((j0 + sg_id) < sp.sel_k) ? idx_row[j0 + sg_id] : -1;
        if (lane == 0) {
            T_tile[sg_id] = t;
        }
        if (t >= 0) {
            threadgroup bfloat4* kd4 =
                reinterpret_cast<threadgroup bfloat4*>(K_tile + sg_id * 256u + d_off);
            threadgroup bfloat4* vd4 =
                reinterpret_cast<threadgroup bfloat4*>(V_tile + sg_id * 256u + d_off);
            const device bfloat4* ks4 = reinterpret_cast<const device bfloat4*>(
                k_cache + kv_head_base + size_t(t) * 256u + d_off
            );
            const device bfloat4* vs4 = reinterpret_cast<const device bfloat4*>(
                v_cache + kv_head_base + size_t(t) * 256u + d_off
            );
            kd4[0] = ks4[0]; kd4[1] = ks4[1];
            vd4[0] = vs4[0]; vd4[1] = vs4[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float scores[8];
        float tile_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            if (T_tile[j] < 0) {
                scores[j] = -INFINITY;
                continue;
            }
            const threadgroup bfloat4* k4 =
                reinterpret_cast<const threadgroup bfloat4*>(K_tile + j * 256u + d_off);
            bfloat4 ka = k4[0];
            bfloat4 kb = k4[1];
            float d0 = fma(qv0, float(ka.x), fma(qv2, float(ka.z), fma(qv4, float(kb.x), qv6 * float(kb.z))));
            float d1 = fma(qv1, float(ka.y), fma(qv3, float(ka.w), fma(qv5, float(kb.y), qv7 * float(kb.w))));
            float sc = simd_sum(d0 + d1);
            scores[j] = sc;
            tile_max = max(tile_max, sc);
        }

        if (tile_max > -INFINITY) {
            float new_m = max(m_max, tile_max);
            float alpha = (l_sum > 0.0f) ? exp2(m_max - new_m) : 0.0f;
            l_sum *= alpha;
            o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
            o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;
            m_max = new_m;

            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                if (T_tile[j] < 0) {
                    continue;
                }
                float w = exp2(scores[j] - new_m);
                l_sum += w;
                const threadgroup bfloat4* v4 =
                    reinterpret_cast<const threadgroup bfloat4*>(V_tile + j * 256u + d_off);
                bfloat4 va = v4[0];
                bfloat4 vb = v4[1];
                o0 = fma(w, float(va.x), o0);
                o1 = fma(w, float(va.y), o1);
                o2 = fma(w, float(va.z), o2);
                o3 = fma(w, float(va.w), o3);
                o4 = fma(w, float(vb.x), o4);
                o5 = fma(w, float(vb.y), o5);
                o6 = fma(w, float(vb.z), o6);
                o7 = fma(w, float(vb.w), o7);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const device bfloat4* g4 = reinterpret_cast<const device bfloat4*>(
        proj_all + size_t(s) * size_t(p.in_stride) + size_t(hq) * 512u + 256u + d_off
    );
    bfloat4 ga = g4[0];
    bfloat4 gb = g4[1];
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(
        out + size_t(s) * size_t(p.HQ) * 256u + size_t(hq) * 256u + d_off
    );
    out4[0] = bfloat4(
        bfloat((o0 * inv_l) / (1.0f + exp(-float(ga.x)))),
        bfloat((o1 * inv_l) / (1.0f + exp(-float(ga.y)))),
        bfloat((o2 * inv_l) / (1.0f + exp(-float(ga.z)))),
        bfloat((o3 * inv_l) / (1.0f + exp(-float(ga.w))))
    );
    out4[1] = bfloat4(
        bfloat((o4 * inv_l) / (1.0f + exp(-float(gb.x)))),
        bfloat((o5 * inv_l) / (1.0f + exp(-float(gb.y)))),
        bfloat((o6 * inv_l) / (1.0f + exp(-float(gb.z)))),
        bfloat((o7 * inv_l) / (1.0f + exp(-float(gb.w))))
    );
}

// ---------------------------------------------------------------------------
// 5–6. Batched Pointer-Table QSA Kernels (Metal 3/4 `MTLBuffer.gpuAddress`)
//      Matches Rust `#[repr(C)] QsaSlotDesc` (48 bytes, 8-byte aligned).
// ---------------------------------------------------------------------------

struct QsaSlotDesc {
    device bfloat* k_cache;
    device bfloat* v_cache;
    device bfloat* pending_k;
    device bfloat* block_keys;
    uint offset;
    uint max_ctx;
    uint n_blocks;
    uint _pad;
};

// 5. Batched Q/K RMSNorm + partial NeoX RoPE + direct KV-cache append across B slots.
//    Grid: (32, ceil((HQ + 2*HK)/4)*4, B), Threadgroup: (32, 4, 1).
kernel void qsa_qk_norm_rope_kv_write_batched_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* q_w [[buffer(1)]],
    const device bfloat* k_w [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    const device QsaSlotDesc* slots [[buffer(4)]],
    constant QsaParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint head_slot = gid.y;
    uint b = gid.z;
    if (b >= p.S || head_slot >= p.HQ + 2u * p.HK) {
        return;
    }

    QsaSlotDesc desc = slots[b];
    size_t tok_base = size_t(b) * size_t(p.in_stride);
    uint kv_pos = desc.offset;
    uint max_ctx = desc.max_ctx;

    if (head_slot >= p.HQ + p.HK) {
        uint vh = head_slot - (p.HQ + p.HK);
        const device bfloat* v_in = proj_all + tok_base + p.v_off + size_t(vh) * size_t(p.D);
        device bfloat* v_dst =
            desc.v_cache + (size_t(vh) * size_t(max_ctx) + size_t(kv_pos)) * size_t(p.D);
        uint d4 = p.D >> 2;
        const device bfloat4* vs4 = reinterpret_cast<const device bfloat4*>(v_in);
        device bfloat4* vd4 = reinterpret_cast<device bfloat4*>(v_dst);
        for (uint i = lane; i < d4; i += 32u) {
            vd4[i] = vs4[i];
        }
        return;
    }

    bool is_q = (head_slot < p.HQ);
    uint h_idx = is_q ? head_slot : (head_slot - p.HQ);
    const device bfloat* in_ptr = is_q
        ? (proj_all + tok_base + size_t(h_idx) * size_t(2u * p.D))
        : (proj_all + tok_base + p.k_off + size_t(h_idx) * size_t(p.D));
    const device bfloat* w_ptr = is_q ? q_w : k_w;
    device bfloat* out_ptr = is_q
        ? (q_out + (size_t(b) * size_t(p.HQ) + size_t(h_idx)) * size_t(p.D))
        : (desc.k_cache + (size_t(h_idx) * size_t(max_ctx) + size_t(kv_pos)) * size_t(p.D));

    if (p.D == 256u && p.rotary_dim == 64u) {
        float xv[8];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            float v = float(in_ptr[lane + i * 32u]);
            xv[i] = v;
            sq = fma(v, v, sq);
        }
        float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + p.eps);
        float x0 = xv[0] * inv_rms * float(w_ptr[lane]);
        float x1 = xv[1] * inv_rms * float(w_ptr[lane + 32u]);
        float angle = float(kv_pos) * exp2(float(lane) * p.log_theta_inv);
        float c_val;
        float s_val = sincos(angle, c_val);
        out_ptr[lane] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[lane + 32u] = bfloat(x0 * s_val + x1 * c_val);
        #pragma clang loop unroll(full)
        for (uint i = 2u; i < 8u; ++i) {
            uint d = lane + i * 32u;
            out_ptr[d] = bfloat(xv[i] * inv_rms * float(w_ptr[d]));
        }
        return;
    }

    float sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32u) {
        float v = float(in_ptr[d]);
        sq = fma(v, v, sq);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);
    float pos = float(kv_pos);
    uint half_rot = p.rotary_dim >> 1;
    for (uint j = lane; j < half_rot; j += 32u) {
        float x0 = float(in_ptr[j]) * inv_rms * float(w_ptr[j]);
        float x1 = float(in_ptr[j + half_rot]) * inv_rms * float(w_ptr[j + half_rot]);
        float angle = pos * exp2(float(j) * p.log_theta_inv);
        float c_val;
        float s_val = sincos(angle, c_val);
        out_ptr[j] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[j + half_rot] = bfloat(x0 * s_val + x1 * c_val);
    }
    for (uint d = p.rotary_dim + lane; d < p.D; d += 32u) {
        out_ptr[d] = bfloat(float(in_ptr[d]) * inv_rms * float(w_ptr[d]));
    }
}

// 6. Batched flash-decoding dense GQA SDPA + fused output sigmoid gate across B slots.
//    Grid (threadgroups): (1, HQ, B), Threadgroup: (32, 8, 1).
kernel void qsa_dense_sdpa_gated_batched_native(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* proj_all [[buffer(1)]],
    const device QsaSlotDesc* slots [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant QsaParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint NSG = 8u;
    uint hq = tgid.y;
    uint b = tgid.z;
    if (hq >= p.HQ || b >= p.S) {
        return;
    }

    QsaSlotDesc desc = slots[b];
    uint group = p.HQ / p.HK;
    uint hk = hq / group;
    uint kv_len = desc.offset + 1u;
    uint elems = p.D >> 5;
    uint d_off = lane * elems;

    const device bfloat* q_ptr = q_in + (size_t(b) * size_t(p.HQ) + size_t(hq)) * size_t(p.D);
    float qv[8];
    float o_acc[8];
    if (p.D == 256u) {
        const device bfloat4* qp = reinterpret_cast<const device bfloat4*>(q_ptr + d_off);
        bfloat4 q0 = qp[0]; bfloat4 q1 = qp[1];
        qv[0] = float(q0.x) * p.scale; qv[1] = float(q0.y) * p.scale;
        qv[2] = float(q0.z) * p.scale; qv[3] = float(q0.w) * p.scale;
        qv[4] = float(q1.x) * p.scale; qv[5] = float(q1.y) * p.scale;
        qv[6] = float(q1.z) * p.scale; qv[7] = float(q1.w) * p.scale;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) o_acc[i] = 0.0f;
    } else {
        for (uint i = 0u; i < elems; ++i) {
            qv[i] = float(q_ptr[d_off + i]) * p.scale;
            o_acc[i] = 0.0f;
        }
    }

    size_t kv_head_base = size_t(hk) * size_t(desc.max_ctx) * size_t(p.D);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint t = sg_id; t < kv_len; t += NSG) {
        const device bfloat* kp = desc.k_cache + kv_head_base + size_t(t) * size_t(p.D);
        const device bfloat* vp = desc.v_cache + kv_head_base + size_t(t) * size_t(p.D);

        float dot = 0.0f;
        if (p.D == 256u) {
            const device bfloat4* k4 = reinterpret_cast<const device bfloat4*>(kp + d_off);
            bfloat4 ka = k4[0]; bfloat4 kb = k4[1];
            dot = fma(qv[0], float(ka.x), fma(qv[1], float(ka.y), fma(qv[2], float(ka.z),
                  fma(qv[3], float(ka.w), fma(qv[4], float(kb.x), fma(qv[5], float(kb.y),
                  fma(qv[6], float(kb.z), qv[7] * float(kb.w))))))));
        } else {
            for (uint i = 0u; i < elems; ++i) {
                dot = fma(qv[i], float(kp[d_off + i]), dot);
            }
        }
        float score = simd_sum(dot);
        float new_m = max(m_max, score);
        float alpha = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
        float w = exp(score - new_m);
        l_sum = fma(l_sum, alpha, w);
        m_max = new_m;

        if (p.D == 256u) {
            const device bfloat4* v4 = reinterpret_cast<const device bfloat4*>(vp + d_off);
            bfloat4 va = v4[0]; bfloat4 vb = v4[1];
            o_acc[0] = fma(o_acc[0], alpha, w * float(va.x));
            o_acc[1] = fma(o_acc[1], alpha, w * float(va.y));
            o_acc[2] = fma(o_acc[2], alpha, w * float(va.z));
            o_acc[3] = fma(o_acc[3], alpha, w * float(va.w));
            o_acc[4] = fma(o_acc[4], alpha, w * float(vb.x));
            o_acc[5] = fma(o_acc[5], alpha, w * float(vb.y));
            o_acc[6] = fma(o_acc[6], alpha, w * float(vb.z));
            o_acc[7] = fma(o_acc[7], alpha, w * float(vb.w));
        } else {
            for (uint i = 0u; i < elems; ++i) {
                o_acc[i] = fma(o_acc[i], alpha, w * float(vp[d_off + i]));
            }
        }
    }

    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];
    threadgroup float tg_o[NSG][256];

    if (lane == 0u) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    for (uint i = 0u; i < elems; ++i) {
        tg_o[sg_id][d_off + i] = o_acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float g_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) {
                g_max = max(g_max, tg_m[k]);
            }
        }
        float g_l = 0.0f;
        float scales[NSG];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < NSG; ++k) {
            float sc = (tg_l[k] > 0.0f) ? exp(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fma(tg_l[k], sc, g_l);
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

        const device bfloat* gate_ptr =
            proj_all + size_t(b) * size_t(p.in_stride) + size_t(hq) * size_t(2u * p.D) + p.D;
        device bfloat* out_ptr = out + size_t(b) * size_t(p.HQ * p.D) + size_t(hq) * size_t(p.D);

        for (uint i = 0u; i < elems; ++i) {
            uint d = d_off + i;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < NSG; ++k) {
                acc = fma(tg_o[k][d], scales[k], acc);
            }
            float gv = float(gate_ptr[d]);
            float sig = 1.0f / (1.0f + exp(-gv));
            out_ptr[d] = bfloat((acc * inv_l) * sig);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Paged Q/K RMSNorm + partial NeoX RoPE + Indirect Hot-Pool KV Write
//    Identical math to `qsa_qk_norm_rope_kv_write_native`, decoupling logical
//    RoPE position (`rope_pos = p.offset + s`) from physical hot-pool slot
//    (`phys_pos = dst_slots[s]`, stride `p.max_ctx = hot_tokens`).
//    Grid: (32, HQ + 2 * HK, S), Threadgroup: (32, 1, 1).
// ---------------------------------------------------------------------------

kernel void qsa_qk_norm_rope_kv_write_paged_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* q_w [[buffer(1)]],
    const device bfloat* k_w [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_cache [[buffer(4)]],
    device bfloat* v_cache [[buffer(5)]],
    const device uint* dst_slots [[buffer(6)]],
    constant QsaParams& p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint head_slot = gid.y;
    uint s = gid.z;
    if (s >= p.S || head_slot >= p.HQ + 2u * p.HK) {
        return;
    }

    size_t tok_base = size_t(s) * size_t(p.in_stride);
    uint rope_pos = p.offset + s;
    uint phys_pos = dst_slots[s];
    if (phys_pos >= p.max_ctx) {
        return;
    }

    if (head_slot >= p.HQ + p.HK) {
        uint vh = head_slot - (p.HQ + p.HK);
        const device bfloat* v_in = proj_all + tok_base + p.v_off + size_t(vh) * size_t(p.D);
        device bfloat* v_dst =
            v_cache + (size_t(vh) * size_t(p.max_ctx) + size_t(phys_pos)) * size_t(p.D);
        uint d4 = p.D >> 2;
        const device bfloat4* vs4 = reinterpret_cast<const device bfloat4*>(v_in);
        device bfloat4* vd4 = reinterpret_cast<device bfloat4*>(v_dst);
        for (uint i = lane; i < d4; i += 32u) {
            vd4[i] = vs4[i];
        }
        return;
    }

    bool is_q = (head_slot < p.HQ);
    uint h_idx = is_q ? head_slot : (head_slot - p.HQ);
    const device bfloat* in_ptr = is_q
        ? (proj_all + tok_base + size_t(h_idx) * size_t(2u * p.D))
        : (proj_all + tok_base + p.k_off + size_t(h_idx) * size_t(p.D));
    const device bfloat* w_ptr = is_q ? q_w : k_w;
    device bfloat* out_ptr = is_q
        ? (q_out + (size_t(s) * size_t(p.HQ) + size_t(h_idx)) * size_t(p.D))
        : (k_cache + (size_t(h_idx) * size_t(p.max_ctx) + size_t(phys_pos)) * size_t(p.D));

    if (p.D == 256u && p.rotary_dim == 64u) {
        float xv[8];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            float v = float(in_ptr[lane + i * 32u]);
            xv[i] = v;
            sq = fma(v, v, sq);
        }
        float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + p.eps);
        float x0 = xv[0] * inv_rms * float(w_ptr[lane]);
        float x1 = xv[1] * inv_rms * float(w_ptr[lane + 32u]);
        float angle = float(rope_pos) * exp2(float(lane) * p.log_theta_inv);
        float c_val;
        float s_val = sincos(angle, c_val);
        out_ptr[lane] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[lane + 32u] = bfloat(x0 * s_val + x1 * c_val);
        #pragma clang loop unroll(full)
        for (uint i = 2u; i < 8u; ++i) {
            uint d = lane + i * 32u;
            out_ptr[d] = bfloat(xv[i] * inv_rms * float(w_ptr[d]));
        }
        return;
    }

    float sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32u) {
        float v = float(in_ptr[d]);
        sq = fma(v, v, sq);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    float pos = float(rope_pos);
    uint half_rot = p.rotary_dim >> 1;
    for (uint j = lane; j < half_rot; j += 32u) {
        float x0 = float(in_ptr[j]) * inv_rms * float(w_ptr[j]);
        float x1 = float(in_ptr[j + half_rot]) * inv_rms * float(w_ptr[j + half_rot]);
        float angle = pos * exp2(float(j) * p.log_theta_inv);
        float c_val;
        float s_val = sincos(angle, c_val);
        out_ptr[j] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[j + half_rot] = bfloat(x0 * s_val + x1 * c_val);
    }
    for (uint d = p.rotary_dim + lane; d < p.D; d += 32u) {
        out_ptr[d] = bfloat(float(in_ptr[d]) * inv_rms * float(w_ptr[d]));
    }
}

// ---------------------------------------------------------------------------
// 7. In-Place Virtual -> Physical Token Index Remapping via Page Table
//    Rewrites logical token IDs emitted by `qsa_indexer_select_topk_native`
//    into physical hot-pool slots `(phys_page << page_shift) | (t & page_mask)`.
//    Grid: (ceil(n_elems / 256), 1, 1) * (256, 1, 1).
// ---------------------------------------------------------------------------

struct QsaRemapParams {
    uint n_elems;
    uint num_logical_pages;
    uint page_shift;
    uint page_mask;
};

kernel void qsa_remap_tok_indices_native(
    device int* tok_indices [[buffer(0)]],
    const device int* logical_to_phys_page [[buffer(1)]],
    constant QsaRemapParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n_elems) {
        return;
    }
    int t = tok_indices[gid];
    if (t < 0) {
        return;
    }
    uint lp = uint(t) >> p.page_shift;
    if (lp >= p.num_logical_pages) {
        tok_indices[gid] = -1;
        return;
    }
    int pp = logical_to_phys_page[lp];
    if (pp < 0) {
        tok_indices[gid] = -1;
        return;
    }
    tok_indices[gid] = int((uint(pp) << p.page_shift) | (uint(t) & p.page_mask));
}

// ---------------------------------------------------------------------------
// 8. Causal Dense Paged Token Index Builder
//    Fills `tok_indices[s, sel_k]` with physical hot-pool slot indices for
//    causal dense attention (`new_offset <= indexer_budget`) so paged QSA
//    can reuse `qsa_indexed_sdpa_*` with zero host-side index construction.
//    Grid: (ceil(s * sel_k / 256), 1, 1) * (256, 1, 1).
// ---------------------------------------------------------------------------

struct QsaDenseIdxParams {
    uint s;
    uint sel_k;
    uint offset;
    uint num_logical_pages;
    uint page_shift;
    uint page_mask;
};

kernel void qsa_fill_dense_paged_indices_native(
    device int* tok_indices [[buffer(0)]],
    const device int* logical_to_phys_page [[buffer(1)]],
    constant QsaDenseIdxParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.s * p.sel_k;
    if (gid >= total) {
        return;
    }
    uint row = gid / p.sel_k;
    uint col = gid - row * p.sel_k;
    if (col > p.offset + row) {
        tok_indices[gid] = -1;
        return;
    }
    uint lp = col >> p.page_shift;
    if (lp >= p.num_logical_pages) {
        tok_indices[gid] = -1;
        return;
    }
    int pp = logical_to_phys_page[lp];
    if (pp < 0) {
        tok_indices[gid] = -1;
        return;
    }
    tok_indices[gid] = int((uint(pp) << p.page_shift) | (col & p.page_mask));
}

// ---------------------------------------------------------------------------
// 9. Group-32 Affine Q4 Paged KV Cache Kernels (`clade:DES-458`, Phase 2)
//    Each 64-token physical page is one contiguous 40,960-byte (10,240 uint32_t) slice (for HK=2,
//    D=256, G=32 -> 8 groups/head):
//      [0 .. k_data_words)                        : K_data  [HK, 64, 32] uint32 (8 nibbles/word)
//      [k_data_words .. k_data_words+k_meta_words): K_meta  [HK, 64,  8] uint32 (lo16=scale, hi16=zero)
//      [v_data_off .. v_meta_off)                 : V_data  [HK, 64, 32] uint32
//      [v_meta_off .. page_words)                 : V_meta  [HK, 64,  8] uint32
// ---------------------------------------------------------------------------

static inline uint q4_pack_bf16_pair(float lo, float hi) {
    ushort lo_bits = as_type<ushort>(bfloat(lo));
    ushort hi_bits = as_type<ushort>(bfloat(hi));
    return uint(lo_bits) | (uint(hi_bits) << 16u);
}

static inline void q4_unpack_bf16_pair(uint packed, thread float& lo, thread float& hi) {
    lo = float(as_type<bfloat>(ushort(packed & 0xFFFFu)));
    hi = float(as_type<bfloat>(ushort(packed >> 16u)));
}

static inline uint q4_quantize_pack_8(
    const thread float v[8],
    uint lane,
    thread float& out_scale,
    thread float& out_min
) {
    float mn = min(min(min(v[0], v[1]), min(v[2], v[3])), min(min(v[4], v[5]), min(v[6], v[7])));
    float mx = max(max(max(v[0], v[1]), max(v[2], v[3])), max(max(v[4], v[5]), max(v[6], v[7])));
    // Reduce across the 4 lanes belonging to group `g = lane >> 2` (32 elements total).
    mn = min(mn, simd_shuffle_xor(mn, 1u));
    mn = min(mn, simd_shuffle_xor(mn, 2u));
    mx = max(mx, simd_shuffle_xor(mx, 1u));
    mx = max(mx, simd_shuffle_xor(mx, 2u));
    float span = mx - mn;
    float scale = span * (1.0f / 15.0f);
    float inv_scale = (span > 1e-8f) ? (15.0f / span) : 0.0f;
    out_scale = scale;
    out_min = mn;
    uint packed = 0u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        uint q = uint(clamp(rint((v[k] - mn) * inv_scale), 0.0f, 15.0f));
        packed |= (q << (k * 4u));
    }
    return packed;
}

kernel void qsa_qk_norm_rope_kv_write_q4_paged_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* q_w [[buffer(1)]],
    const device bfloat* k_w [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device uint* kv_pool_q4 [[buffer(4)]],
    const device uint* dst_slots [[buffer(5)]],
    constant QsaParams& p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    threadgroup float tg_k[4][256];

    uint head_slot = gid.y;
    uint s = gid.z;
    if (s >= p.S || head_slot >= p.HQ + 2u * p.HK || p.D != 256u) {
        return;
    }

    size_t tok_base = size_t(s) * size_t(p.in_stride);
    uint rope_pos = p.offset + s;
    uint phys_pos = dst_slots[s];
    if (phys_pos >= p.max_ctx) {
        return;
    }

    uint phys_page = phys_pos >> 6u;
    uint tok_in_page = phys_pos & 63u;
    size_t hk_toks = size_t(p.HK) * 64u;
    size_t k_data_words = hk_toks * 32u;
    size_t k_meta_words = hk_toks * 8u;
    size_t page_words = 2u * (k_data_words + k_meta_words);
    size_t page_base = size_t(phys_page) * page_words;

    if (head_slot >= p.HQ + p.HK) {
        // V head: direct vectorized load of 8 contiguous elements -> group-32 Q4 pack!
        uint vh = head_slot - (p.HQ + p.HK);
        const device bfloat4* vs4 = reinterpret_cast<const device bfloat4*>(
            proj_all + tok_base + p.v_off + size_t(vh) * 256u + size_t(lane) * 8u
        );
        bfloat4 va = vs4[0];
        bfloat4 vb = vs4[1];
        float vv[8] = {
            float(va.x), float(va.y), float(va.z), float(va.w),
            float(vb.x), float(vb.y), float(vb.z), float(vb.w)
        };
        float sc, mn;
        uint packed = q4_quantize_pack_8(vv, lane, sc, mn);
        size_t slot_idx = size_t(vh) * 64u + size_t(tok_in_page);
        size_t v_data_off = page_base + k_data_words + k_meta_words + slot_idx * 32u + size_t(lane);
        kv_pool_q4[v_data_off] = packed;
        if ((lane & 3u) == 0u) {
            size_t v_meta_off =
                page_base + 2u * k_data_words + k_meta_words + slot_idx * 8u + size_t(lane >> 2u);
            kv_pool_q4[v_meta_off] = q4_pack_bf16_pair(sc, mn);
        }
        return;
    }

    bool is_q = (head_slot < p.HQ);
    uint h_idx = is_q ? head_slot : (head_slot - p.HQ);
    const device bfloat* in_ptr = is_q
        ? (proj_all + tok_base + size_t(h_idx) * 512u)
        : (proj_all + tok_base + p.k_off + size_t(h_idx) * 256u);
    const device bfloat* w_ptr = is_q ? q_w : k_w;

    float xv[8];
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        float v = float(in_ptr[lane + i * 32u]);
        xv[i] = v;
        sq = fma(v, v, sq);
    }
    float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + p.eps);
    float x0 = xv[0] * inv_rms * float(w_ptr[lane]);
    float x1 = xv[1] * inv_rms * float(w_ptr[lane + 32u]);
    float angle = float(rope_pos) * exp2(float(lane) * p.log_theta_inv);
    float c_val;
    float s_val = sincos(angle, c_val);
    float r0 = x0 * c_val - x1 * s_val;
    float r1 = x0 * s_val + x1 * c_val;

    if (is_q) {
        device bfloat* out_ptr = q_out + (size_t(s) * size_t(p.HQ) + size_t(h_idx)) * 256u;
        out_ptr[lane] = bfloat(r0);
        out_ptr[lane + 32u] = bfloat(r1);
        #pragma clang loop unroll(full)
        for (uint i = 2u; i < 8u; ++i) {
            uint d = lane + i * 32u;
            out_ptr[d] = bfloat(xv[i] * inv_rms * float(w_ptr[d]));
        }
        return;
    }

    // K head: scatter RoPE'd values into simdgroup-local scratch, then quantize contiguous 8-elem chunks.
    uint sg = tid.y;
    tg_k[sg][lane] = r0;
    tg_k[sg][lane + 32u] = r1;
    #pragma clang loop unroll(full)
    for (uint i = 2u; i < 8u; ++i) {
        uint d = lane + i * 32u;
        tg_k[sg][d] = xv[i] * inv_rms * float(w_ptr[d]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float kv[8];
    uint d_off = lane * 8u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        kv[k] = tg_k[sg][d_off + k];
    }
    float sc, mn;
    uint packed = q4_quantize_pack_8(kv, lane, sc, mn);
    size_t slot_idx = size_t(h_idx) * 64u + size_t(tok_in_page);
    kv_pool_q4[page_base + slot_idx * 32u + size_t(lane)] = packed;
    if ((lane & 3u) == 0u) {
        kv_pool_q4[page_base + k_data_words + slot_idx * 8u + size_t(lane >> 2u)] =
            q4_pack_bf16_pair(sc, mn);
    }
}

kernel void qsa_indexed_sdpa_gated_q4_native(
    const device bfloat* q_in [[buffer(0)]],
    const device uint* kv_pool_q4 [[buffer(1)]],
    const device bfloat* proj_all [[buffer(2)]],
    const device int* tok_indices [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant QsaSparseParams& sp [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint NSG = 8u;
    constant QsaParams& p = sp.base;
    uint hq = tgid.y;
    uint s = tgid.z;
    if (hq >= p.HQ || s >= p.S || p.D != 256u) {
        return;
    }

    uint group = p.HQ / p.HK;
    uint hk = hq / group;
    uint d_off = lane * 8u;
    uint g_idx = lane >> 2u;

    const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(
        q_in + (size_t(s) * size_t(p.HQ) + size_t(hq)) * 256u + d_off
    );
    bfloat4 qa = q4[0];
    bfloat4 qb = q4[1];
    float qv0 = float(qa.x) * p.scale, qv1 = float(qa.y) * p.scale;
    float qv2 = float(qa.z) * p.scale, qv3 = float(qa.w) * p.scale;
    float qv4 = float(qb.x) * p.scale, qv5 = float(qb.y) * p.scale;
    float qv6 = float(qb.z) * p.scale, qv7 = float(qb.w) * p.scale;
    float q_sum = (qv0 + qv1) + (qv2 + qv3) + (qv4 + qv5) + (qv6 + qv7);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    size_t hk_toks = size_t(p.HK) * 64u;
    size_t k_data_words = hk_toks * 32u;
    size_t k_meta_words = hk_toks * 8u;
    size_t v_data_rel = k_data_words + k_meta_words;
    size_t v_meta_rel = 2u * k_data_words + k_meta_words;
    size_t page_words = 2u * (k_data_words + k_meta_words);

    const device int* idx_row = tok_indices + size_t(s) * size_t(sp.sel_k);
    for (uint j = sg_id; j < sp.sel_k; j += NSG) {
        int t = idx_row[j];
        if (t < 0) {
            continue;
        }
        uint phys_page = uint(t) >> 6u;
        uint tok_in_page = uint(t) & 63u;
        size_t page_base = size_t(phys_page) * page_words;
        size_t slot_idx = size_t(hk) * 64u + size_t(tok_in_page);

        uint kw = kv_pool_q4[page_base + slot_idx * 32u + size_t(lane)];
        uint km = kv_pool_q4[page_base + k_data_words + slot_idx * 8u + size_t(g_idx)];
        float k_sc, k_zr;
        q4_unpack_bf16_pair(km, k_sc, k_zr);

        float kd = fma(qv0, float(kw & 0xFu),
                   fma(qv1, float((kw >> 4u) & 0xFu),
                   fma(qv2, float((kw >> 8u) & 0xFu),
                   fma(qv3, float((kw >> 12u) & 0xFu),
                   fma(qv4, float((kw >> 16u) & 0xFu),
                   fma(qv5, float((kw >> 20u) & 0xFu),
                   fma(qv6, float((kw >> 24u) & 0xFu),
                       qv7 * float((kw >> 28u) & 0xFu))))))));
        float score = simd_sum(fma(k_sc, kd, k_zr * q_sum));

        float new_m = max(m_max, score);
        float alpha = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
        float w = exp(score - new_m);
        l_sum = fma(l_sum, alpha, w);
        m_max = new_m;

        uint vw = kv_pool_q4[page_base + v_data_rel + slot_idx * 32u + size_t(lane)];
        uint vm = kv_pool_q4[page_base + v_meta_rel + slot_idx * 8u + size_t(g_idx)];
        float v_sc, v_zr;
        q4_unpack_bf16_pair(vm, v_sc, v_zr);
        float w_sc = w * v_sc;
        float w_zr = w * v_zr;

        o0 = fma(o0, alpha, fma(w_sc, float(vw & 0xFu), w_zr));
        o1 = fma(o1, alpha, fma(w_sc, float((vw >> 4u) & 0xFu), w_zr));
        o2 = fma(o2, alpha, fma(w_sc, float((vw >> 8u) & 0xFu), w_zr));
        o3 = fma(o3, alpha, fma(w_sc, float((vw >> 12u) & 0xFu), w_zr));
        o4 = fma(o4, alpha, fma(w_sc, float((vw >> 16u) & 0xFu), w_zr));
        o5 = fma(o5, alpha, fma(w_sc, float((vw >> 20u) & 0xFu), w_zr));
        o6 = fma(o6, alpha, fma(w_sc, float((vw >> 24u) & 0xFu), w_zr));
        o7 = fma(o7, alpha, fma(w_sc, float((vw >> 28u) & 0xFu), w_zr));
    }

    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];
    threadgroup float tg_o[NSG][256];

    if (lane == 0u) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    tg_o[sg_id][d_off + 0u] = o0; tg_o[sg_id][d_off + 1u] = o1;
    tg_o[sg_id][d_off + 2u] = o2; tg_o[sg_id][d_off + 3u] = o3;
    tg_o[sg_id][d_off + 4u] = o4; tg_o[sg_id][d_off + 5u] = o5;
    tg_o[sg_id][d_off + 6u] = o6; tg_o[sg_id][d_off + 7u] = o7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float g_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) {
                g_max = max(g_max, tg_m[k]);
            }
        }
        float g_l = 0.0f;
        float scales[NSG];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < NSG; ++k) {
            float sc = (tg_l[k] > 0.0f) ? exp(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fma(tg_l[k], sc, g_l);
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        const device bfloat* gate_ptr =
            proj_all + size_t(s) * size_t(p.in_stride) + size_t(hq) * 512u + 256u + d_off;
        device bfloat* out_ptr =
            out + (size_t(s) * size_t(p.HQ) + size_t(hq)) * 256u + d_off;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < NSG; ++k) {
                acc = fma(tg_o[k][d_off + i], scales[k], acc);
            }
            float g_val = float(gate_ptr[i]);
            float sig = 1.0f / (1.0f + exp(-g_val));
            out_ptr[i] = bfloat(acc * inv_l * sig);
        }
    }
}

kernel void qsa_indexed_sdpa_prefill_gqa8_q4_native(
    const device bfloat* q_in [[buffer(0)]],
    const device uint* kv_pool_q4 [[buffer(1)]],
    const device bfloat* proj_all [[buffer(2)]],
    const device int* tok_indices [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant QsaSparseParams& sp [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constant QsaParams& p = sp.base;
    uint hk = tgid.y;
    uint s = tgid.z;
    if (hk >= p.HK || s >= p.S || p.D != 256u) {
        return;
    }

    uint hq = hk * 8u + sg_id;
    uint d_off = lane * 8u;
    uint g_idx = lane >> 2u;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale2 = p.scale * LOG2E;
    const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(
        q_in + (size_t(s) * size_t(p.HQ) + size_t(hq)) * 256u + d_off
    );
    bfloat4 qa = q4[0];
    bfloat4 qb = q4[1];
    float qv0 = float(qa.x) * q_scale2, qv1 = float(qa.y) * q_scale2;
    float qv2 = float(qa.z) * q_scale2, qv3 = float(qa.w) * q_scale2;
    float qv4 = float(qb.x) * q_scale2, qv5 = float(qb.y) * q_scale2;
    float qv6 = float(qb.z) * q_scale2, qv7 = float(qb.w) * q_scale2;
    float q_sum = (qv0 + qv1) + (qv2 + qv3) + (qv4 + qv5) + (qv6 + qv7);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    size_t hk_toks = size_t(p.HK) * 64u;
    size_t k_data_words = hk_toks * 32u;
    size_t k_meta_words = hk_toks * 8u;
    size_t v_data_rel = k_data_words + k_meta_words;
    size_t v_meta_rel = 2u * k_data_words + k_meta_words;
    size_t page_words = 2u * (k_data_words + k_meta_words);

    const device int* idx_row = tok_indices + size_t(s) * size_t(sp.sel_k);

    threadgroup uint K_data_tile[8][32];
    threadgroup uint K_meta_tile[8][8];
    threadgroup uint V_data_tile[8][32];
    threadgroup uint V_meta_tile[8][8];
    threadgroup int T_tile[8];

    for (uint j0 = 0u; j0 < sp.sel_k; j0 += 8u) {
        int t = ((j0 + sg_id) < sp.sel_k) ? idx_row[j0 + sg_id] : -1;
        if (lane == 0u) {
            T_tile[sg_id] = t;
        }
        if (t >= 0) {
            uint phys_page = uint(t) >> 6u;
            uint tok_in_page = uint(t) & 63u;
            size_t page_base = size_t(phys_page) * page_words;
            size_t slot_idx = size_t(hk) * 64u + size_t(tok_in_page);
            K_data_tile[sg_id][lane] = kv_pool_q4[page_base + slot_idx * 32u + size_t(lane)];
            V_data_tile[sg_id][lane] = kv_pool_q4[page_base + v_data_rel + slot_idx * 32u + size_t(lane)];
            if (lane < 8u) {
                K_meta_tile[sg_id][lane] =
                    kv_pool_q4[page_base + k_data_words + slot_idx * 8u + size_t(lane)];
                V_meta_tile[sg_id][lane] =
                    kv_pool_q4[page_base + v_meta_rel + slot_idx * 8u + size_t(lane)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float scores[8];
        float tile_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            if (T_tile[j] < 0) {
                scores[j] = -INFINITY;
                continue;
            }
            uint kw = K_data_tile[j][lane];
            uint km = K_meta_tile[j][g_idx];
            float k_sc, k_zr;
            q4_unpack_bf16_pair(km, k_sc, k_zr);
            float kd = fma(qv0, float(kw & 0xFu),
                       fma(qv1, float((kw >> 4u) & 0xFu),
                       fma(qv2, float((kw >> 8u) & 0xFu),
                       fma(qv3, float((kw >> 12u) & 0xFu),
                       fma(qv4, float((kw >> 16u) & 0xFu),
                       fma(qv5, float((kw >> 20u) & 0xFu),
                       fma(qv6, float((kw >> 24u) & 0xFu),
                           qv7 * float((kw >> 28u) & 0xFu))))))));
            float sc = simd_sum(fma(k_sc, kd, k_zr * q_sum));
            scores[j] = sc;
            tile_max = max(tile_max, sc);
        }

        if (tile_max > -INFINITY) {
            float new_m = max(m_max, tile_max);
            float alpha = (l_sum > 0.0f) ? exp2(m_max - new_m) : 0.0f;
            l_sum *= alpha;
            o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
            o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;
            m_max = new_m;

            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                if (T_tile[j] < 0) {
                    continue;
                }
                float w = exp2(scores[j] - new_m);
                l_sum += w;
                uint vw = V_data_tile[j][lane];
                uint vm = V_meta_tile[j][g_idx];
                float v_sc, v_zr;
                q4_unpack_bf16_pair(vm, v_sc, v_zr);
                float w_sc = w * v_sc;
                float w_zr = w * v_zr;
                o0 = fma(w_sc, float(vw & 0xFu), o0 + w_zr);
                o1 = fma(w_sc, float((vw >> 4u) & 0xFu), o1 + w_zr);
                o2 = fma(w_sc, float((vw >> 8u) & 0xFu), o2 + w_zr);
                o3 = fma(w_sc, float((vw >> 12u) & 0xFu), o3 + w_zr);
                o4 = fma(w_sc, float((vw >> 16u) & 0xFu), o4 + w_zr);
                o5 = fma(w_sc, float((vw >> 20u) & 0xFu), o5 + w_zr);
                o6 = fma(w_sc, float((vw >> 24u) & 0xFu), o6 + w_zr);
                o7 = fma(w_sc, float((vw >> 28u) & 0xFu), o7 + w_zr);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const device bfloat4* g4 = reinterpret_cast<const device bfloat4*>(
        proj_all + size_t(s) * size_t(p.in_stride) + size_t(hq) * 512u + 256u + d_off
    );
    bfloat4 ga = g4[0];
    bfloat4 gb = g4[1];
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(
        out + size_t(s) * size_t(p.HQ) * 256u + size_t(hq) * 256u + d_off
    );
    out4[0] = bfloat4(
        bfloat((o0 * inv_l) / (1.0f + exp(-float(ga.x)))),
        bfloat((o1 * inv_l) / (1.0f + exp(-float(ga.y)))),
        bfloat((o2 * inv_l) / (1.0f + exp(-float(ga.z)))),
        bfloat((o3 * inv_l) / (1.0f + exp(-float(ga.w))))
    );
    out4[1] = bfloat4(
        bfloat((o4 * inv_l) / (1.0f + exp(-float(gb.x)))),
        bfloat((o5 * inv_l) / (1.0f + exp(-float(gb.y)))),
        bfloat((o6 * inv_l) / (1.0f + exp(-float(gb.z)))),
        bfloat((o7 * inv_l) / (1.0f + exp(-float(gb.w))))
    );
}

// 9d. Multi-Pass Online-Softmax Group-32 Q4 Indexed SDPA Accumulator
//     Used when a query row's selected tokens span more distinct logical pages than fit in
//     the GPU hot pool (`distinct_pages > hot_pages`, e.g., extreme spill ratio or tiny hot pool).
//     `accum` has layout `[S, HQ, 258]` float: `[0..256] = o`, `[256] = m_max`, `[257] = l_sum`.
//     `pass_flags`: bit 0 = IS_FIRST (ignore prior `accum`), bit 1 = IS_LAST (normalize + gate -> `out`).
struct QsaQ4AccumParams {
    QsaParams base;
    uint sel_k;
    uint pass_flags;
};

kernel void qsa_indexed_sdpa_q4_accum_native(
    const device bfloat* q_in [[buffer(0)]],
    const device uint* kv_pool_q4 [[buffer(1)]],
    const device bfloat* proj_all [[buffer(2)]],
    const device int* tok_indices [[buffer(3)]],
    device float* accum [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant QsaQ4AccumParams& sp [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint NSG = 8u;
    constant QsaParams& p = sp.base;
    uint hq = tgid.y;
    uint s = tgid.z;
    if (hq >= p.HQ || s >= p.S || p.D != 256u) {
        return;
    }

    uint group = p.HQ / p.HK;
    uint hk = hq / group;
    uint d_off = lane * 8u;
    uint g_idx = lane >> 2u;

    const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(
        q_in + (size_t(s) * size_t(p.HQ) + size_t(hq)) * 256u + d_off
    );
    bfloat4 qa = q4[0];
    bfloat4 qb = q4[1];
    float qv0 = float(qa.x) * p.scale, qv1 = float(qa.y) * p.scale;
    float qv2 = float(qa.z) * p.scale, qv3 = float(qa.w) * p.scale;
    float qv4 = float(qb.x) * p.scale, qv5 = float(qb.y) * p.scale;
    float qv6 = float(qb.z) * p.scale, qv7 = float(qb.w) * p.scale;
    float q_sum = (qv0 + qv1) + (qv2 + qv3) + (qv4 + qv5) + (qv6 + qv7);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    size_t hk_toks = size_t(p.HK) * 64u;
    size_t k_data_words = hk_toks * 32u;
    size_t k_meta_words = hk_toks * 8u;
    size_t v_data_rel = k_data_words + k_meta_words;
    size_t v_meta_rel = 2u * k_data_words + k_meta_words;
    size_t page_words = 2u * (k_data_words + k_meta_words);

    const device int* idx_row = tok_indices + size_t(s) * size_t(sp.sel_k);
    for (uint j = sg_id; j < sp.sel_k; j += NSG) {
        int t = idx_row[j];
        if (t < 0) {
            continue;
        }
        uint phys_page = uint(t) >> 6u;
        uint tok_in_page = uint(t) & 63u;
        size_t page_base = size_t(phys_page) * page_words;
        size_t slot_idx = size_t(hk) * 64u + size_t(tok_in_page);

        uint kw = kv_pool_q4[page_base + slot_idx * 32u + size_t(lane)];
        uint km = kv_pool_q4[page_base + k_data_words + slot_idx * 8u + size_t(g_idx)];
        float k_sc, k_zr;
        q4_unpack_bf16_pair(km, k_sc, k_zr);

        float kd = fma(qv0, float(kw & 0xFu),
                   fma(qv1, float((kw >> 4u) & 0xFu),
                   fma(qv2, float((kw >> 8u) & 0xFu),
                   fma(qv3, float((kw >> 12u) & 0xFu),
                   fma(qv4, float((kw >> 16u) & 0xFu),
                   fma(qv5, float((kw >> 20u) & 0xFu),
                   fma(qv6, float((kw >> 24u) & 0xFu),
                       qv7 * float((kw >> 28u) & 0xFu))))))));
        float score = simd_sum(fma(k_sc, kd, k_zr * q_sum));

        float new_m = max(m_max, score);
        float alpha = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
        float w = exp(score - new_m);
        l_sum = fma(l_sum, alpha, w);
        m_max = new_m;

        uint vw = kv_pool_q4[page_base + v_data_rel + slot_idx * 32u + size_t(lane)];
        uint vm = kv_pool_q4[page_base + v_meta_rel + slot_idx * 8u + size_t(g_idx)];
        float v_sc, v_zr;
        q4_unpack_bf16_pair(vm, v_sc, v_zr);
        float w_sc = w * v_sc;
        float w_zr = w * v_zr;

        o0 = fma(o0, alpha, fma(w_sc, float(vw & 0xFu), w_zr));
        o1 = fma(o1, alpha, fma(w_sc, float((vw >> 4u) & 0xFu), w_zr));
        o2 = fma(o2, alpha, fma(w_sc, float((vw >> 8u) & 0xFu), w_zr));
        o3 = fma(o3, alpha, fma(w_sc, float((vw >> 12u) & 0xFu), w_zr));
        o4 = fma(o4, alpha, fma(w_sc, float((vw >> 16u) & 0xFu), w_zr));
        o5 = fma(o5, alpha, fma(w_sc, float((vw >> 20u) & 0xFu), w_zr));
        o6 = fma(o6, alpha, fma(w_sc, float((vw >> 24u) & 0xFu), w_zr));
        o7 = fma(o7, alpha, fma(w_sc, float((vw >> 28u) & 0xFu), w_zr));
    }

    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];
    threadgroup float tg_o[NSG][256];

    if (lane == 0u) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    tg_o[sg_id][d_off + 0u] = o0; tg_o[sg_id][d_off + 1u] = o1;
    tg_o[sg_id][d_off + 2u] = o2; tg_o[sg_id][d_off + 3u] = o3;
    tg_o[sg_id][d_off + 4u] = o4; tg_o[sg_id][d_off + 5u] = o5;
    tg_o[sg_id][d_off + 6u] = o6; tg_o[sg_id][d_off + 7u] = o7;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float g_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) {
                g_max = max(g_max, tg_m[k]);
            }
        }
        float g_l = 0.0f;
        float scales[NSG];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < NSG; ++k) {
            float sc = (tg_l[k] > 0.0f) ? exp(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fma(tg_l[k], sc, g_l);
        }

        device float* acc_row = accum + (size_t(s) * size_t(p.HQ) + size_t(hq)) * 258u;
        bool is_first = (sp.pass_flags & 1u) != 0u;
        bool is_last = (sp.pass_flags & 2u) != 0u;

        float prev_m = is_first ? -INFINITY : acc_row[256];
        float prev_l = is_first ? 0.0f : acc_row[257];
        float comb_m = max(prev_m, g_max);
        float a_prev = (prev_l > 0.0f) ? exp(prev_m - comb_m) : 0.0f;
        float a_cur = (g_l > 0.0f) ? exp(g_max - comb_m) : 0.0f;
        float comb_l = fma(prev_l, a_prev, g_l * a_cur);

        if (is_last) {
            float inv_l = (comb_l > 0.0f) ? (1.0f / comb_l) : 0.0f;
            const device bfloat* gate_ptr =
                proj_all + size_t(s) * size_t(p.in_stride) + size_t(hq) * 512u + 256u + d_off;
            device bfloat* out_ptr =
                out + (size_t(s) * size_t(p.HQ) + size_t(hq)) * 256u + d_off;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                float cur_o = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < NSG; ++k) {
                    cur_o = fma(tg_o[k][d_off + i], scales[k], cur_o);
                }
                float prev_o = is_first ? 0.0f : acc_row[d_off + i];
                float comb_o = fma(prev_o, a_prev, cur_o * a_cur);
                float sig = 1.0f / (1.0f + exp(-float(gate_ptr[i])));
                out_ptr[i] = bfloat(comb_o * inv_l * sig);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                float cur_o = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < NSG; ++k) {
                    cur_o = fma(tg_o[k][d_off + i], scales[k], cur_o);
                }
                float prev_o = is_first ? 0.0f : acc_row[d_off + i];
                acc_row[d_off + i] = fma(prev_o, a_prev, cur_o * a_cur);
            }
            if (lane == 0u) {
                acc_row[256] = comb_m;
                acc_row[257] = comb_l;
            }
        }
    }
}

// 9e. GQA-8 Multi-Pass Online-Softmax Group-32 Q4 Indexed SDPA Accumulator (`S >= 8`, `HQ = 8*HK`)
//     Shares every 40 KiB Q4 KV page read across all 8 query heads in the GQA group (8x lower
//     bandwidth during multi-pass NVMe prefill) and skips empty `-1` 8-token tiles in 1 instruction.
//     `accum` uses base-2 log max `m_max` consistently across all passes of the same `S >= 8` call.
kernel void qsa_indexed_sdpa_q4_accum_gqa8_native(
    const device bfloat* q_in [[buffer(0)]],
    const device uint* kv_pool_q4 [[buffer(1)]],
    const device bfloat* proj_all [[buffer(2)]],
    const device int* tok_indices [[buffer(3)]],
    device float* accum [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant QsaQ4AccumParams& sp [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constant QsaParams& p = sp.base;
    uint hk = tgid.y;
    uint s = tgid.z;
    if (hk >= p.HK || s >= p.S || p.D != 256u) {
        return;
    }

    uint hq = hk * 8u + sg_id;
    uint d_off = lane * 8u;
    uint g_idx = lane >> 2u;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale2 = p.scale * LOG2E;
    const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(
        q_in + (size_t(s) * size_t(p.HQ) + size_t(hq)) * 256u + d_off
    );
    bfloat4 qa = q4[0];
    bfloat4 qb = q4[1];
    float qv0 = float(qa.x) * q_scale2, qv1 = float(qa.y) * q_scale2;
    float qv2 = float(qa.z) * q_scale2, qv3 = float(qa.w) * q_scale2;
    float qv4 = float(qb.x) * q_scale2, qv5 = float(qb.y) * q_scale2;
    float qv6 = float(qb.z) * q_scale2, qv7 = float(qb.w) * q_scale2;
    float q_sum = (qv0 + qv1) + (qv2 + qv3) + (qv4 + qv5) + (qv6 + qv7);

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    size_t hk_toks = size_t(p.HK) * 64u;
    size_t k_data_words = hk_toks * 32u;
    size_t k_meta_words = hk_toks * 8u;
    size_t v_data_rel = k_data_words + k_meta_words;
    size_t v_meta_rel = 2u * k_data_words + k_meta_words;
    size_t page_words = 2u * (k_data_words + k_meta_words);

    const device int* idx_row = tok_indices + size_t(s) * size_t(sp.sel_k);

    threadgroup uint K_data_tile[8][32];
    threadgroup uint K_meta_tile[8][8];
    threadgroup uint V_data_tile[8][32];
    threadgroup uint V_meta_tile[8][8];
    threadgroup int T_tile[8];

    for (uint j0 = 0u; j0 < sp.sel_k; j0 += 8u) {
        int t = ((j0 + sg_id) < sp.sel_k) ? idx_row[j0 + sg_id] : -1;
        if (lane == 0u) {
            T_tile[sg_id] = t;
        }
        if (t >= 0) {
            uint phys_page = uint(t) >> 6u;
            uint tok_in_page = uint(t) & 63u;
            size_t page_base = size_t(phys_page) * page_words;
            size_t slot_idx = size_t(hk) * 64u + size_t(tok_in_page);
            K_data_tile[sg_id][lane] = kv_pool_q4[page_base + slot_idx * 32u + size_t(lane)];
            V_data_tile[sg_id][lane] = kv_pool_q4[page_base + v_data_rel + slot_idx * 32u + size_t(lane)];
            if (lane < 8u) {
                K_meta_tile[sg_id][lane] =
                    kv_pool_q4[page_base + k_data_words + slot_idx * 8u + size_t(lane)];
                V_meta_tile[sg_id][lane] =
                    kv_pool_q4[page_base + v_meta_rel + slot_idx * 8u + size_t(lane)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Fast skip when all 8 token slots in this tile belong to other passes (all `-1`).
        int all_neg = T_tile[0] & T_tile[1] & T_tile[2] & T_tile[3]
                    & T_tile[4] & T_tile[5] & T_tile[6] & T_tile[7];
        if (all_neg < 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        float scores[8];
        float tile_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            if (T_tile[j] < 0) {
                scores[j] = -INFINITY;
                continue;
            }
            uint kw = K_data_tile[j][lane];
            uint km = K_meta_tile[j][g_idx];
            float k_sc, k_zr;
            q4_unpack_bf16_pair(km, k_sc, k_zr);
            float kd = fma(qv0, float(kw & 0xFu),
                       fma(qv1, float((kw >> 4u) & 0xFu),
                       fma(qv2, float((kw >> 8u) & 0xFu),
                       fma(qv3, float((kw >> 12u) & 0xFu),
                       fma(qv4, float((kw >> 16u) & 0xFu),
                       fma(qv5, float((kw >> 20u) & 0xFu),
                       fma(qv6, float((kw >> 24u) & 0xFu),
                           qv7 * float((kw >> 28u) & 0xFu))))))));
            float sc = simd_sum(fma(k_sc, kd, k_zr * q_sum));
            scores[j] = sc;
            tile_max = max(tile_max, sc);
        }

        if (tile_max > -INFINITY) {
            float new_m = max(m_max, tile_max);
            float alpha = (l_sum > 0.0f) ? exp2(m_max - new_m) : 0.0f;
            l_sum *= alpha;
            o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
            o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;
            m_max = new_m;

            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                if (T_tile[j] < 0) {
                    continue;
                }
                float w = exp2(scores[j] - new_m);
                l_sum += w;
                uint vw = V_data_tile[j][lane];
                uint vm = V_meta_tile[j][g_idx];
                float v_sc, v_zr;
                q4_unpack_bf16_pair(vm, v_sc, v_zr);
                float w_sc = w * v_sc;
                float w_zr = w * v_zr;
                o0 = fma(w_sc, float(vw & 0xFu), o0 + w_zr);
                o1 = fma(w_sc, float((vw >> 4u) & 0xFu), o1 + w_zr);
                o2 = fma(w_sc, float((vw >> 8u) & 0xFu), o2 + w_zr);
                o3 = fma(w_sc, float((vw >> 12u) & 0xFu), o3 + w_zr);
                o4 = fma(w_sc, float((vw >> 16u) & 0xFu), o4 + w_zr);
                o5 = fma(w_sc, float((vw >> 20u) & 0xFu), o5 + w_zr);
                o6 = fma(w_sc, float((vw >> 24u) & 0xFu), o6 + w_zr);
                o7 = fma(w_sc, float((vw >> 28u) & 0xFu), o7 + w_zr);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* acc_row = accum + (size_t(s) * size_t(p.HQ) + size_t(hq)) * 258u;
    bool is_first = (sp.pass_flags & 1u) != 0u;
    bool is_last = (sp.pass_flags & 2u) != 0u;

    float prev_m = is_first ? -INFINITY : acc_row[256];
    float prev_l = is_first ? 0.0f : acc_row[257];
    float comb_m = max(prev_m, m_max);
    float a_prev = (prev_l > 0.0f) ? exp2(prev_m - comb_m) : 0.0f;
    float a_cur = (l_sum > 0.0f) ? exp2(m_max - comb_m) : 0.0f;
    float comb_l = fma(prev_l, a_prev, l_sum * a_cur);

    float co[8] = {o0, o1, o2, o3, o4, o5, o6, o7};
    if (is_last) {
        float inv_l = (comb_l > 0.0f) ? (1.0f / comb_l) : 0.0f;
        const device bfloat4* g4 = reinterpret_cast<const device bfloat4*>(
            proj_all + size_t(s) * size_t(p.in_stride) + size_t(hq) * 512u + 256u + d_off
        );
        bfloat4 ga = g4[0];
        bfloat4 gb = g4[1];
        float g_arr[8] = {
            float(ga.x), float(ga.y), float(ga.z), float(ga.w),
            float(gb.x), float(gb.y), float(gb.z), float(gb.w)
        };
        float res[8];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            float prev_o = is_first ? 0.0f : acc_row[d_off + i];
            float comb_o = fma(prev_o, a_prev, co[i] * a_cur);
            res[i] = (comb_o * inv_l) / (1.0f + exp(-g_arr[i]));
        }
        device bfloat4* out4 = reinterpret_cast<device bfloat4*>(
            out + (size_t(s) * size_t(p.HQ) + size_t(hq)) * 256u + d_off
        );
        out4[0] = bfloat4(bfloat(res[0]), bfloat(res[1]), bfloat(res[2]), bfloat(res[3]));
        out4[1] = bfloat4(bfloat(res[4]), bfloat(res[5]), bfloat(res[6]), bfloat(res[7]));
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            float prev_o = is_first ? 0.0f : acc_row[d_off + i];
            acc_row[d_off + i] = fma(prev_o, a_prev, co[i] * a_cur);
        }
        if (lane == 0u) {
            acc_row[256] = comb_m;
            acc_row[257] = comb_l;
        }
    }
}

// ---------------------------------------------------------------------------
// 11. Equal-Width `W <= 8` Tree-Verify QSA Kernels & Side-Branch KV Compaction
//     (`clade:DES-476` P3).
//     - `qsa_qk_norm_rope_kv_write_tree_w8_native`: applies RoPE at `offset + tree.depth[s]`
//       (while writing K/V into cache slot `offset + s`) and optionally captures raw indexer
//       keys `[W, idx_hd]` into `saved_idx_k` so `pending_k`/`block_keys` are updated cleanly
//       ONLY along the accepted root-to-node path!
//     - `qsa_dense_sdpa_gated_tree_w8_native`: attends to `t < offset` + tree ancestors
//       `(tree.anc_mask[s] & (1u << (t - offset))) != 0`.
//     - `qsa_compact_tree_kv_native`: race-free sequential in-place compaction when a side branch
//       is accepted (`accepted_rows != [0..L)`).
// ---------------------------------------------------------------------------

struct SpecTreeMetaW8 {
    uint width;
    uint accepted_len;
    int parent[8];
    uint depth[8];
    uint anc_mask[8];
    uint accepted_rows[8];
};

// Grid: (32, HQ + 2 * HK + 1, W), Threadgroup: (32, 1, 1).
// Extra slot `head_slot == HQ + 2 * HK` copies raw indexer key `[idx_meta.y]` from
// `proj_all[s, idx_meta.x ..]` into `saved_idx_k[s, ..]` when `idx_meta.y > 0`.
kernel void qsa_qk_norm_rope_kv_write_tree_w8_native(
    const device bfloat* proj_all [[buffer(0)]],
    const device bfloat* q_w [[buffer(1)]],
    const device bfloat* k_w [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_cache [[buffer(4)]],
    device bfloat* v_cache [[buffer(5)]],
    device bfloat* saved_idx_k [[buffer(6)]],
    constant QsaParams& p [[buffer(7)]],
    constant SpecTreeMetaW8& tree [[buffer(8)]],
    constant uint2& idx_meta [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint head_slot = gid.y;
    uint s = gid.z;
    uint total_slots = p.HQ + 2u * p.HK;
    if (s >= tree.width || s >= p.S || head_slot > total_slots) {
        return;
    }

    size_t tok_base = size_t(s) * size_t(p.in_stride);
    if (head_slot == total_slots) {
        uint idx_k_off = idx_meta.x;
        uint idx_hd = idx_meta.y;
        if (idx_hd > 0u) {
            const device bfloat* src = proj_all + tok_base + idx_k_off;
            device bfloat* dst = saved_idx_k + size_t(s) * size_t(idx_hd);
            for (uint d = lane; d < idx_hd; d += 32u) {
                dst[d] = src[d];
            }
        }
        return;
    }

    uint kv_pos = p.offset + s;
    uint rope_pos = p.offset + tree.depth[s];

    if (head_slot >= p.HQ + p.HK) {
        uint vh = head_slot - (p.HQ + p.HK);
        const device bfloat* v_in = proj_all + tok_base + p.v_off + size_t(vh) * size_t(p.D);
        device bfloat* v_dst =
            v_cache + (size_t(vh) * size_t(p.max_ctx) + size_t(kv_pos)) * size_t(p.D);
        uint d4 = p.D >> 2;
        const device bfloat4* vs4 = reinterpret_cast<const device bfloat4*>(v_in);
        device bfloat4* vd4 = reinterpret_cast<device bfloat4*>(v_dst);
        for (uint i = lane; i < d4; i += 32u) {
            vd4[i] = vs4[i];
        }
        return;
    }

    bool is_q = (head_slot < p.HQ);
    uint h_idx = is_q ? head_slot : (head_slot - p.HQ);
    const device bfloat* in_ptr = is_q
        ? (proj_all + tok_base + size_t(h_idx) * size_t(2u * p.D))
        : (proj_all + tok_base + p.k_off + size_t(h_idx) * size_t(p.D));
    const device bfloat* w_ptr = is_q ? q_w : k_w;
    device bfloat* out_ptr = is_q
        ? (q_out + (size_t(s) * size_t(p.HQ) + size_t(h_idx)) * size_t(p.D))
        : (k_cache + (size_t(h_idx) * size_t(p.max_ctx) + size_t(kv_pos)) * size_t(p.D));

    if (p.D == 256u && p.rotary_dim == 64u) {
        float xv[8];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            float v = float(in_ptr[lane + i * 32u]);
            xv[i] = v;
            sq = fma(v, v, sq);
        }
        float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + p.eps);
        float x0 = xv[0] * inv_rms * float(w_ptr[lane]);
        float x1 = xv[1] * inv_rms * float(w_ptr[lane + 32u]);
        float angle = float(rope_pos) * exp2(float(lane) * p.log_theta_inv);
        float c_val;
        float s_val = sincos(angle, c_val);
        out_ptr[lane] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[lane + 32u] = bfloat(x0 * s_val + x1 * c_val);
        #pragma clang loop unroll(full)
        for (uint i = 2u; i < 8u; ++i) {
            uint d = lane + i * 32u;
            out_ptr[d] = bfloat(xv[i] * inv_rms * float(w_ptr[d]));
        }
        return;
    }

    float sq = 0.0f;
    for (uint d = lane; d < p.D; d += 32u) {
        float v = float(in_ptr[d]);
        sq = fma(v, v, sq);
    }
    float inv_rms = rsqrt(simd_sum(sq) / float(p.D) + p.eps);

    float pos = float(rope_pos);
    uint half_rot = p.rotary_dim >> 1;
    for (uint j = lane; j < half_rot; j += 32u) {
        float x0 = float(in_ptr[j]) * inv_rms * float(w_ptr[j]);
        float x1 = float(in_ptr[j + half_rot]) * inv_rms * float(w_ptr[j + half_rot]);
        float angle = pos * exp2(float(j) * p.log_theta_inv);
        float c_val;
        float s_val = sincos(angle, c_val);
        out_ptr[j] = bfloat(x0 * c_val - x1 * s_val);
        out_ptr[j + half_rot] = bfloat(x0 * s_val + x1 * c_val);
    }
    for (uint d = p.rotary_dim + lane; d < p.D; d += 32u) {
        out_ptr[d] = bfloat(float(in_ptr[d]) * inv_rms * float(w_ptr[d]));
    }
}

// Grid (threadgroups): (1, HQ, W), Threadgroup: (256, 1, 1).
kernel void qsa_dense_sdpa_gated_tree_w8_native(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device bfloat* proj_all [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant QsaParams& p [[buffer(5)]],
    constant SpecTreeMetaW8& tree [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint NSG = 8u;
    uint hq = tgid.y;
    uint s = tgid.z;
    if (hq >= p.HQ || s >= tree.width || s >= p.S) {
        return;
    }

    uint group = p.HQ / p.HK;
    uint hk = hq / group;
    uint total_kv = p.offset + tree.width;
    uint mask = tree.anc_mask[s];
    uint elems = p.D >> 5;
    uint d_off = lane * elems;

    const device bfloat* q_ptr = q_in + (size_t(s) * size_t(p.HQ) + size_t(hq)) * size_t(p.D);
    float qv[8];
    float o_acc[8];
    if (p.D == 256u) {
        const device bfloat4* qp = reinterpret_cast<const device bfloat4*>(q_ptr + d_off);
        bfloat4 q0 = qp[0]; bfloat4 q1 = qp[1];
        qv[0] = float(q0.x) * p.scale; qv[1] = float(q0.y) * p.scale;
        qv[2] = float(q0.z) * p.scale; qv[3] = float(q0.w) * p.scale;
        qv[4] = float(q1.x) * p.scale; qv[5] = float(q1.y) * p.scale;
        qv[6] = float(q1.z) * p.scale; qv[7] = float(q1.w) * p.scale;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) o_acc[i] = 0.0f;
    } else {
        for (uint i = 0u; i < elems; ++i) {
            qv[i] = float(q_ptr[d_off + i]) * p.scale;
            o_acc[i] = 0.0f;
        }
    }

    size_t kv_head_base = size_t(hk) * size_t(p.max_ctx) * size_t(p.D);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint t = sg_id; t < total_kv; t += NSG) {
        if (t >= p.offset) {
            uint c = t - p.offset;
            if ((mask & (1u << c)) == 0u) {
                continue;
            }
        }
        const device bfloat* kp = k_cache + kv_head_base + size_t(t) * size_t(p.D);
        const device bfloat* vp = v_cache + kv_head_base + size_t(t) * size_t(p.D);

        float dot = 0.0f;
        if (p.D == 256u) {
            const device bfloat4* k4 = reinterpret_cast<const device bfloat4*>(kp + d_off);
            bfloat4 ka = k4[0]; bfloat4 kb = k4[1];
            dot = fma(qv[0], float(ka.x), fma(qv[1], float(ka.y), fma(qv[2], float(ka.z),
                  fma(qv[3], float(ka.w), fma(qv[4], float(kb.x), fma(qv[5], float(kb.y),
                  fma(qv[6], float(kb.z), qv[7] * float(kb.w))))))));
        } else {
            for (uint i = 0u; i < elems; ++i) {
                dot = fma(qv[i], float(kp[d_off + i]), dot);
            }
        }
        float score = simd_sum(dot);

        float new_m = max(m_max, score);
        float alpha = (l_sum > 0.0f) ? exp(m_max - new_m) : 0.0f;
        float w = exp(score - new_m);
        l_sum = fma(l_sum, alpha, w);
        m_max = new_m;

        if (p.D == 256u) {
            const device bfloat4* v4 = reinterpret_cast<const device bfloat4*>(vp + d_off);
            bfloat4 va = v4[0]; bfloat4 vb = v4[1];
            o_acc[0] = fma(o_acc[0], alpha, w * float(va.x));
            o_acc[1] = fma(o_acc[1], alpha, w * float(va.y));
            o_acc[2] = fma(o_acc[2], alpha, w * float(va.z));
            o_acc[3] = fma(o_acc[3], alpha, w * float(va.w));
            o_acc[4] = fma(o_acc[4], alpha, w * float(vb.x));
            o_acc[5] = fma(o_acc[5], alpha, w * float(vb.y));
            o_acc[6] = fma(o_acc[6], alpha, w * float(vb.z));
            o_acc[7] = fma(o_acc[7], alpha, w * float(vb.w));
        } else {
            for (uint i = 0u; i < elems; ++i) {
                o_acc[i] = fma(o_acc[i], alpha, w * float(vp[d_off + i]));
            }
        }
    }

    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];
    threadgroup float tg_o[NSG][256];

    if (lane == 0u) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    for (uint i = 0u; i < elems; ++i) {
        tg_o[sg_id][d_off + i] = o_acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float g_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) {
                g_max = max(g_max, tg_m[k]);
            }
        }
        float g_l = 0.0f;
        float scales[NSG];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < NSG; ++k) {
            float sc = (tg_l[k] > 0.0f) ? exp(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fma(tg_l[k], sc, g_l);
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

        const device bfloat* gate_ptr =
            proj_all + size_t(s) * size_t(p.in_stride) + size_t(hq) * size_t(2u * p.D) + p.D;
        device bfloat* out_ptr = out + size_t(s) * size_t(p.HQ * p.D) + size_t(hq) * size_t(p.D);

        for (uint i = 0u; i < elems; ++i) {
            uint d = d_off + i;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < NSG; ++k) {
                acc = fma(tg_o[k][d], scales[k], acc);
            }
            float gv = float(gate_ptr[d]);
            float sig = 1.0f / (1.0f + exp(-gv));
            out_ptr[d] = bfloat((acc * inv_l) * sig);
        }
    }
}

// Race-free sequential in-place KV compaction for side-branch accepts (`accepted_rows` strictly
// increasing with `accepted_rows[i] >= i`).
// Grid: (D, HK, 1), Threadgroup: (min(D, 256), 1, 1).
kernel void qsa_compact_tree_kv_native(
    device bfloat* k_cache [[buffer(0)]],
    device bfloat* v_cache [[buffer(1)]],
    constant QsaParams& p [[buffer(2)]],
    constant SpecTreeMetaW8& tree [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint hk = gid.y;
    if (d >= p.D || hk >= p.HK) {
        return;
    }
    uint n_acc = min(tree.accepted_len, 8u);
    size_t kv_head_base = size_t(hk) * size_t(p.max_ctx) * size_t(p.D);
    for (uint i = 1u; i < n_acc; ++i) {
        uint src_row = tree.accepted_rows[i];
        if (src_row != i) {
            size_t dst_idx = kv_head_base + size_t(p.offset + i) * size_t(p.D) + d;
            size_t src_idx = kv_head_base + size_t(p.offset + src_row) * size_t(p.D) + d;
            k_cache[dst_idx] = k_cache[src_idx];
            v_cache[dst_idx] = v_cache[src_idx];
        }
    }
}

// ---------------------------------------------------------------------------
// 10b. Portable PrefixCache Q8 KV Compression (`clade:DES-477` V4-P3)
//      Symmetric per-(head, token) INT8 quantization of frozen PrefixCache QSA K/V
//      tensors (`[HK, len, D]` BF16 -> `[HK, len, D]` INT8 + `[HK, len]` FP32 scales),
//      delivering >=2x effective PrefixCache capacity on Metal 3, Metal 4, and Metal 4.1.
//      Grid: (len, hk, 1) threadgroups, TG: (256, 1, 1).
// ---------------------------------------------------------------------------
struct QsaKvQ8Params {
    uint hk;
    uint len;
    uint src_max_ctx;
    uint dst_max_ctx;
    uint d;
    uint pad0;
};

kernel void qsa_kv_quantize_q8_native(
    const device bfloat* k_bf16 [[buffer(0)]],
    const device bfloat* v_bf16 [[buffer(1)]],
    device char* k_i8 [[buffer(2)]],
    device char* v_i8 [[buffer(3)]],
    device float* k_scales [[buffer(4)]],
    device float* v_scales [[buffer(5)]],
    constant QsaKvQ8Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_idx [[simdgroup_index_in_threadgroup]]
) {
    uint t = tgid.x;
    uint h = tgid.y;
    if (t >= p.len || h >= p.hk) return;

    size_t src_row = (size_t(h) * size_t(p.src_max_ctx) + size_t(t)) * size_t(p.d);
    size_t dst_row = (size_t(h) * size_t(p.dst_max_ctx) + size_t(t)) * size_t(p.d);
    size_t sc_idx = size_t(h) * size_t(p.dst_max_ctx) + size_t(t);

    float k_max = 0.0f;
    float v_max = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        k_max = max(k_max, abs(float(k_bf16[src_row + i])));
        v_max = max(v_max, abs(float(v_bf16[src_row + i])));
    }
    k_max = simd_max(k_max);
    v_max = simd_max(v_max);

    threadgroup float tg_kmax[8];
    threadgroup float tg_vmax[8];
    if (lane == 0u) {
        tg_kmax[sg_idx] = k_max;
        tg_vmax[sg_idx] = v_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_idx == 0u) {
        float km = (lane < 8u) ? tg_kmax[lane] : 0.0f;
        float vm = (lane < 8u) ? tg_vmax[lane] : 0.0f;
        km = simd_max(km);
        vm = simd_max(vm);
        if (lane == 0u) {
            float k_sc = max(km / 127.0f, 1e-8f);
            float v_sc = max(vm / 127.0f, 1e-8f);
            tg_kmax[0] = k_sc;
            tg_vmax[0] = v_sc;
            k_scales[sc_idx] = k_sc;
            v_scales[sc_idx] = v_sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float k_inv = 1.0f / tg_kmax[0];
    float v_inv = 1.0f / tg_vmax[0];
    for (uint i = tid; i < p.d; i += 256u) {
        float kv = float(k_bf16[src_row + i]);
        float vv = float(v_bf16[src_row + i]);
        k_i8[dst_row + i] = char(clamp(rint(kv * k_inv), -127.0f, 127.0f));
        v_i8[dst_row + i] = char(clamp(rint(vv * v_inv), -127.0f, 127.0f));
    }
}

kernel void qsa_kv_dequantize_q8_native(
    const device char* k_i8 [[buffer(0)]],
    const device char* v_i8 [[buffer(1)]],
    const device float* k_scales [[buffer(2)]],
    const device float* v_scales [[buffer(3)]],
    device bfloat* k_bf16 [[buffer(4)]],
    device bfloat* v_bf16 [[buffer(5)]],
    constant QsaKvQ8Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint t = tgid.x;
    uint h = tgid.y;
    if (t >= p.len || h >= p.hk) return;

    size_t src_row = (size_t(h) * size_t(p.src_max_ctx) + size_t(t)) * size_t(p.d);
    size_t dst_row = (size_t(h) * size_t(p.dst_max_ctx) + size_t(t)) * size_t(p.d);
    size_t sc_idx = size_t(h) * size_t(p.src_max_ctx) + size_t(t);
    float k_sc = k_scales[sc_idx];
    float v_sc = v_scales[sc_idx];
    for (uint i = tid; i < p.d; i += 256u) {
        k_bf16[dst_row + i] = bfloat(float(k_i8[src_row + i]) * k_sc);
        v_bf16[dst_row + i] = bfloat(float(v_i8[src_row + i]) * v_sc);
    }
}

#if __METAL_VERSION__ >= 400

// ---------------------------------------------------------------------------
// 11. Metal 4.1 (Apple10+) Hardware NAX FlashAttention Prefill (`clade:DES-477` V4-P1)
//     Replaces scalar `gqa8` FP32 dot loops with 8-SIMDgroup `matmul2d` BF16 NAX tiles
//     processing 256 KV tokens per outer iteration (`D = 256, GQA = 8`):
//       - `qsa_dense_sdpa_prefill_nax`:   `M_TILE = 32` (4 query tokens x 8 GQA heads)
//       - `qsa_indexed_sdpa_prefill_nax`: `M_TILE = 16` (1 query token x 8 GQA heads padded to 16)
//     `MTLMathModeFast` safe (finite sentinel `-1e30f`, subnormal-free FP16/FP32 `exp2`).
// ---------------------------------------------------------------------------

constant constexpr float kQsaNaxNegSentinel = -1e30f;
constant constexpr float kQsaNaxNegCheck    = -1e29f;
constant constexpr float kQsaNaxLog2E       = 1.4426950408889634f;
constant constexpr float kQsaNaxLazyHead    = 4.0f;
constant constexpr float kQsaNaxEGuard      = 15.0f;

inline half qsa_nax_exp2_h(float d) {
    return (d >= -14.0f) ? fast::exp2(half(min(d, 15.5f))) : half(0.0h);
}

inline float qsa_nax_exp2_f(float dm) {
    return (dm >= -126.0f) ? fast::exp2(min(dm, 0.0f)) : 0.0f;
}

inline float qsa_nax_sigmoid(float x) {
    float e = precise::exp(-abs(x));
    return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

struct QsaNaxChunkScratch {
    float ref[8][32];
    float lsum[8][32];
};

template <uint M_TILE, typename QMatOp, typename QLType, typename KRType, typename SCT>
inline void qsa_nax_page_softmax(
    thread const QMatOp& op_qk,
    thread SCT& s_ct,
    float m_ref_r,
    uint sg,
    uint lane,
    threadgroup bfloat* P_sg,
    threadgroup QsaNaxChunkScratch& scratch,
    bool sg_act
) {
    using namespace mpp::tensor_ops;
    if (sg_act) {
        auto rmax_ct = op_qk.template get_row_reduction_destination_cooperative_tensor<QLType, KRType, float>();
        reduce_rows(s_ct, rmax_ct, reduction_operation::max, kQsaNaxNegSentinel);
        rmax_ct.store(tensor<threadgroup float, dextents<int, 1>, tensor_inline>(
            scratch.ref[sg], dextents<int, 1>{int(M_TILE)}, array<int, 1>{1}
        ));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_act) {
        if (lane < M_TILE) {
            float pmax = scratch.ref[sg][lane];
            bool ph = (pmax > kQsaNaxNegCheck);
            bool sh = ph && ((m_ref_r <= kQsaNaxNegCheck) || ((pmax - m_ref_r) > kQsaNaxEGuard));
            scratch.ref[sg][lane] = ph ? (sh ? (pmax - kQsaNaxLazyHead) : m_ref_r) : kQsaNaxNegSentinel;
        }
    } else if (lane < M_TILE) {
        scratch.ref[sg][lane] = kQsaNaxNegSentinel;
        scratch.lsum[sg][lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_act) {
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < s_ct.get_capacity(); ++e) {
            if (!s_ct.is_valid_element(e)) continue;
            auto idx = s_ct.get_multidimensional_index(e);
            uint r = uint(idx[1]);
            uint c = uint(idx[0]);
            float pref = scratch.ref[sg][r];
            half ph = (pref > kQsaNaxNegCheck) ? qsa_nax_exp2_h(s_ct[e] - pref) : half(0.0h);
            s_ct[e] = float(ph);
            P_sg[r * 32u + c] = bfloat(ph);
        }
        auto rsum_ct = op_qk.template get_row_reduction_destination_cooperative_tensor<QLType, KRType, float>();
        reduce_rows(s_ct, rsum_ct, reduction_operation::sum, 0.0f);
        rsum_ct.store(tensor<threadgroup float, dextents<int, 1>, tensor_inline>(
            scratch.lsum[sg], dextents<int, 1>{int(M_TILE)}, array<int, 1>{1}
        ));
    }
}

// Dense QSA NAX Prefill (`D = 256, GQA = 8, M_TILE = 32` = 4 tokens x 8 heads).
// Grid (threadgroups): (1, HK, ceil(S / 4)), Threadgroup: (256, 1, 1).
kernel void qsa_dense_sdpa_prefill_nax(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device bfloat* proj_all [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant QsaParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]
) {
    using namespace mpp::tensor_ops;
    constexpr uint M_TILE = 32u;
    uint hk = tgp.y;
    uint s0 = tgp.z * 4u;
    if (hk >= p.HK || s0 >= p.S) {
        return;
    }

    uint n_tok = min(4u, p.S - s0);
    uint n_rows = n_tok * 8u;
    uint max_q_end = p.offset + s0 + n_tok;
    size_t kv_head_base = size_t(hk) * size_t(p.max_ctx) * 256u;
    const device bfloat* kc_h = k_cache + kv_head_base;
    const device bfloat* vc_h = v_cache + kv_head_base;

    alignas(16) threadgroup bfloat P_s[8][M_TILE * 32u]; // 16,384 B
    alignas(16) threadgroup QsaNaxChunkScratch scratch;  //  2,048 B

    using DevBf16 = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc_qk = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    auto p_dummy = TgBf16(P_s[0], dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
    auto v_dummy = DevBf16(const_cast<device bfloat*>(vc_h), dextents<int, 2>{32, 32}, array<int, 2>{1, 256});
    auto o_acc = op_pv.template get_destination_cooperative_tensor<decltype(p_dummy), decltype(v_dummy), float>();
    auto o_tmp = op_pv.template get_destination_cooperative_tensor<decltype(p_dummy), decltype(v_dummy), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
        if (o_acc.is_valid_element(e)) o_acc[e] = 0.0f;
    }

    auto q_ct = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    float m_ref_r = kQsaNaxNegSentinel;
    float l_tot_r = 0.0f;
    float q_scale = p.scale * kQsaNaxLog2E;
    uint my_q_end = p.offset + s0 + (lane >> 3u) + 1u;
    uint d_sg = sg * 32u;

    for (uint step_t = 0u; step_t < max_q_end; step_t += 256u) {
        uint sg_t0 = step_t + sg * 32u;
        bool sg_act = (sg_t0 < max_q_end);
        uint sg_cnt = sg_act ? min(32u, max_q_end - sg_t0) : 0u;

        auto k_sub0 = DevBf16(
            const_cast<device bfloat*>(kc_h + size_t(sg_t0) * 256u),
            dextents<int, 2>{32, int(sg_cnt)},
            array<int, 2>{1, 256}
        );
        auto s_ct = op_qk.template get_destination_cooperative_tensor<TgBf16, DevBf16, float>();
        if (sg_act) {
            #pragma clang loop unroll(full)
            for (ushort e = 0; e < s_ct.get_capacity(); ++e) {
                if (s_ct.is_valid_element(e)) s_ct[e] = 0.0f;
            }
            for (uint db = 0u; db < 8u; ++db) {
                uint d_off = db * 32u;
                #pragma clang loop unroll(full)
                for (ushort e = 0; e < q_ct.get_capacity(); ++e) {
                    if (!q_ct.is_valid_element(e)) continue;
                    auto idx = q_ct.get_multidimensional_index(e);
                    uint r = uint(idx[1]);
                    if (r < n_rows) {
                        uint qi = s0 + (r >> 3u);
                        uint qh = hk * 8u + (r & 7u);
                        q_ct[e] = q_in[(size_t(qi) * size_t(p.HQ) + size_t(qh)) * 256u + d_off + uint(idx[0])];
                    } else {
                        q_ct[e] = bfloat(0.0f);
                    }
                }
                auto k_sub = DevBf16(
                    const_cast<device bfloat*>(kc_h + size_t(sg_t0) * 256u + d_off),
                    dextents<int, 2>{32, int(sg_cnt)},
                    array<int, 2>{1, 256}
                );
                op_qk.run(q_ct, k_sub, s_ct);
            }
            #pragma clang loop unroll(full)
            for (ushort e = 0; e < s_ct.get_capacity(); ++e) {
                bool ve = s_ct.is_valid_element(e);
                auto idx = ve ? s_ct.get_multidimensional_index(e) : array<int, 2>{0, 0};
                uint r = uint(idx[1]);
                uint r_qend = simd_shuffle(my_q_end, ushort(r));
                if (ve) {
                    uint tp = sg_t0 + uint(idx[0]);
                    bool vis = (r < n_rows) && (tp < r_qend);
                    s_ct[e] = vis ? (s_ct[e] * q_scale) : kQsaNaxNegSentinel;
                }
            }
        }
        qsa_nax_page_softmax<M_TILE, decltype(op_qk), TgBf16, DevBf16>(
            op_qk, s_ct, m_ref_r, sg, lane, P_s[sg], scratch, sg_act
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: optimistic / guarded-raise PV accumulation across all 8 pages.
        bool row_raised = false;
        float new_ref = m_ref_r;
        #pragma clang loop unroll(full)
        for (uint pg = 0u; pg < 8u; ++pg) {
            float pl = scratch.lsum[pg][lane];
            if (pl > 0.0f) {
                float pr = scratch.ref[pg][lane];
                if ((m_ref_r <= kQsaNaxNegCheck) || (pr != m_ref_r)) row_raised = true;
                new_ref = max(new_ref, pr);
            }
        }
        bool any_raise = simd_any(row_raised);
        if (!any_raise) {
            #pragma clang loop unroll(full)
            for (uint pg = 0u; pg < 8u; ++pg) {
                uint pg_t0 = step_t + pg * 32u;
                if (pg_t0 >= max_q_end) break;
                uint pg_cnt = min(32u, max_q_end - pg_t0);
                auto p_t = TgBf16(P_s[pg], dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
                auto v_t = DevBf16(
                    const_cast<device bfloat*>(vc_h + size_t(pg_t0) * 256u + d_sg),
                    dextents<int, 2>{32, int(pg_cnt)},
                    array<int, 2>{1, 256}
                );
                op_pv.run(p_t, v_t, o_acc);
                l_tot_r += scratch.lsum[pg][lane];
            }
        } else {
            float alpha_old = (m_ref_r > kQsaNaxNegCheck && new_ref > kQsaNaxNegCheck)
                ? qsa_nax_exp2_f(m_ref_r - new_ref)
                : 0.0f;
            #pragma clang loop unroll(full)
            for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
                bool ve = o_acc.is_valid_element(e);
                float alp = simd_shuffle(alpha_old, ushort(ve ? uint(o_acc.get_multidimensional_index(e)[1]) : 0u));
                if (ve) o_acc[e] *= alp;
            }
            l_tot_r *= alpha_old;
            #pragma clang loop unroll(full)
            for (uint pg = 0u; pg < 8u; ++pg) {
                uint pg_t0 = step_t + pg * 32u;
                if (pg_t0 >= max_q_end) break;
                uint pg_cnt = min(32u, max_q_end - pg_t0);
                float pl = scratch.lsum[pg][lane];
                float pr = scratch.ref[pg][lane];
                float beta_p = (pl > 0.0f && new_ref > kQsaNaxNegCheck)
                    ? qsa_nax_exp2_f(pr - new_ref)
                    : 0.0f;
                l_tot_r = fma(pl, beta_p, l_tot_r);
                #pragma clang loop unroll(full)
                for (ushort e = 0; e < o_tmp.get_capacity(); ++e) {
                    if (o_tmp.is_valid_element(e)) o_tmp[e] = 0.0f;
                }
                auto p_t = TgBf16(P_s[pg], dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
                auto v_t = DevBf16(
                    const_cast<device bfloat*>(vc_h + size_t(pg_t0) * 256u + d_sg),
                    dextents<int, 2>{32, int(pg_cnt)},
                    array<int, 2>{1, 256}
                );
                op_pv.run(p_t, v_t, o_tmp);
                #pragma clang loop unroll(full)
                for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
                    bool ve = o_acc.is_valid_element(e);
                    float bp = simd_shuffle(beta_p, ushort(ve ? uint(o_acc.get_multidimensional_index(e)[1]) : 0u));
                    if (ve) o_acc[e] = fma(o_tmp[e], bp, o_acc[e]);
                }
            }
            m_ref_r = new_ref;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l_r = (l_tot_r > 0.0f) ? (1.0f / l_tot_r) : 0.0f;
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
        bool ve = o_acc.is_valid_element(e);
        auto idx = ve ? o_acc.get_multidimensional_index(e) : array<int, 2>{0, 0};
        uint r = uint(idx[1]);
        uint d = d_sg + uint(idx[0]);
        float inv_l = simd_shuffle(inv_l_r, ushort(r));
        if (ve && r < n_rows) {
            uint qi = s0 + (r >> 3u);
            uint qh = hk * 8u + (r & 7u);
            float gv = float(proj_all[size_t(qi) * size_t(p.in_stride) + size_t(qh) * 512u + 256u + d]);
            out[(size_t(qi) * size_t(p.HQ) + size_t(qh)) * 256u + d] =
                bfloat((o_acc[e] * inv_l) * qsa_nax_sigmoid(gv));
        }
    }
}

// Sparse Indexed QSA NAX Prefill (`D = 256, GQA = 8, M_TILE = 16` padded from 8 heads, 11.3 KiB SMEM).
// Grid (threadgroups): (1, HK, S), Threadgroup: (256, 1, 1).
kernel void qsa_indexed_sdpa_prefill_nax(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device bfloat* proj_all [[buffer(3)]],
    const device int* tok_indices [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant QsaSparseParams& sp [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgp [[threadgroup_position_in_grid]]
) {
    using namespace mpp::tensor_ops;
    constexpr uint M_TILE = 16u;
    constant QsaParams& p = sp.base;
    uint hk = tgp.y;
    uint s = tgp.z;
    if (hk >= p.HK || s >= p.S) {
        return;
    }

    size_t kv_head_base = size_t(hk) * size_t(p.max_ctx) * 256u;
    const device bfloat* kc_h = k_cache + kv_head_base;
    const device bfloat* vc_h = v_cache + kv_head_base;
    const device int* idx_row = tok_indices + size_t(s) * size_t(sp.sel_k);
    const device bfloat* q_base = q_in + (size_t(s) * size_t(p.HQ) + size_t(hk) * 8u) * 256u;

    alignas(16) threadgroup bfloat P_s[8][M_TILE * 32u]; //  8,192 B
    alignas(16) threadgroup bfloat KV_s[8][32u * 32u];   // 16,384 B (per-SG coalesced bfloat4 staging)
    alignas(16) threadgroup int pg_pos[8][32];           //  1,024 B
    alignas(16) threadgroup QsaNaxChunkScratch scratch;  //  2,048 B

    using DevBf16 = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc_qk = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        16, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    auto o_acc = op_pv.template get_destination_cooperative_tensor<TgBf16, TgBf16, float>();
    auto o_tmp = op_pv.template get_destination_cooperative_tensor<TgBf16, TgBf16, float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
        if (o_acc.is_valid_element(e)) o_acc[e] = 0.0f;
    }

    threadgroup bfloat* my_kv = KV_s[sg];
    auto kv_tg = TgBf16(my_kv, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
    float m_ref_r = kQsaNaxNegSentinel;
    float l_tot_r = 0.0f;
    float q_scale = p.scale * kQsaNaxLog2E;
    uint d_sg = sg * 32u;
    uint kv_row0 = lane >> 3u;       // 0..3 (8 lanes per 32-bf16 row = 1 coalesced bfloat4/lane)
    uint kv_col4 = (lane & 7u) * 4u; // 0, 4, ..., 28

    for (uint step_t = 0u; step_t < sp.sel_k; step_t += 256u) {
        uint sg_t0 = step_t + sg * 32u;
        bool sg_act = (sg_t0 < sp.sel_k);
        int pos_l = (sg_act && (sg_t0 + lane < sp.sel_k)) ? idx_row[sg_t0 + lane] : -1;
        pg_pos[sg][lane] = pos_l;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto s_ct = op_qk.template get_destination_cooperative_tensor<DevBf16, TgBf16, float>();
        if (sg_act) {
            #pragma clang loop unroll(full)
            for (ushort e = 0; e < s_ct.get_capacity(); ++e) {
                if (s_ct.is_valid_element(e)) s_ct[e] = 0.0f;
            }
            for (uint db = 0u; db < 8u; ++db) {
                uint d_off = db * 32u;
                #pragma clang loop unroll(full)
                for (uint r_it = 0u; r_it < 8u; ++r_it) {
                    uint r = r_it * 4u + kv_row0;
                    int tp = pg_pos[sg][r];
                    *reinterpret_cast<threadgroup bfloat4*>(my_kv + r * 32u + kv_col4) =
                        (tp >= 0)
                            ? *reinterpret_cast<const device bfloat4*>(kc_h + size_t(tp) * 256u + d_off + kv_col4)
                            : bfloat4(bfloat(0.0f));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                auto q_sub = DevBf16(
                    const_cast<device bfloat*>(q_base + d_off),
                    dextents<int, 2>{32, 8},
                    array<int, 2>{1, 256}
                );
                op_qk.run(q_sub, kv_tg, s_ct);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma clang loop unroll(full)
            for (ushort e = 0; e < s_ct.get_capacity(); ++e) {
                if (!s_ct.is_valid_element(e)) continue;
                auto idx = s_ct.get_multidimensional_index(e);
                uint r = uint(idx[1]);
                int tp = pg_pos[sg][uint(idx[0])];
                s_ct[e] = (r < 8u && tp >= 0) ? (s_ct[e] * q_scale) : kQsaNaxNegSentinel;
            }
        }
        qsa_nax_page_softmax<M_TILE, decltype(op_qk), DevBf16, TgBf16>(
            op_qk, s_ct, m_ref_r, sg, lane, P_s[sg], scratch, sg_act
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool row_raised = false;
        float new_ref = m_ref_r;
        if (lane < 8u) {
            #pragma clang loop unroll(full)
            for (uint pg = 0u; pg < 8u; ++pg) {
                float pl = scratch.lsum[pg][lane];
                if (pl > 0.0f) {
                    float pr = scratch.ref[pg][lane];
                    if ((m_ref_r <= kQsaNaxNegCheck) || (pr != m_ref_r)) row_raised = true;
                    new_ref = max(new_ref, pr);
                }
            }
        }
        bool any_raise = simd_any(row_raised);
        if (!any_raise) {
            #pragma clang loop unroll(full)
            for (uint pg = 0u; pg < 8u; ++pg) {
                if (step_t + pg * 32u >= sp.sel_k) break;
                #pragma clang loop unroll(full)
                for (uint r_it = 0u; r_it < 8u; ++r_it) {
                    uint r = r_it * 4u + kv_row0;
                    int tp = pg_pos[pg][r];
                    *reinterpret_cast<threadgroup bfloat4*>(my_kv + r * 32u + kv_col4) =
                        (tp >= 0)
                            ? *reinterpret_cast<const device bfloat4*>(vc_h + size_t(tp) * 256u + d_sg + kv_col4)
                            : bfloat4(bfloat(0.0f));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                auto p_t = TgBf16(P_s[pg], dextents<int, 2>{32, 16}, array<int, 2>{1, 32});
                op_pv.run(p_t, kv_tg, o_acc);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < 8u) l_tot_r += scratch.lsum[pg][lane];
            }
        } else {
            float alpha_old = (lane < 8u && m_ref_r > kQsaNaxNegCheck && new_ref > kQsaNaxNegCheck)
                ? qsa_nax_exp2_f(m_ref_r - new_ref)
                : 0.0f;
            #pragma clang loop unroll(full)
            for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
                bool ve = o_acc.is_valid_element(e);
                float alp = simd_shuffle(alpha_old, ushort(ve ? uint(o_acc.get_multidimensional_index(e)[1]) : 0u));
                if (ve) o_acc[e] *= alp;
            }
            if (lane < 8u) l_tot_r *= alpha_old;
            #pragma clang loop unroll(full)
            for (uint pg = 0u; pg < 8u; ++pg) {
                if (step_t + pg * 32u >= sp.sel_k) break;
                float pl = (lane < 8u) ? scratch.lsum[pg][lane] : 0.0f;
                float pr = (lane < 8u) ? scratch.ref[pg][lane] : kQsaNaxNegSentinel;
                float beta_p = (pl > 0.0f && new_ref > kQsaNaxNegCheck)
                    ? qsa_nax_exp2_f(pr - new_ref)
                    : 0.0f;
                if (lane < 8u) l_tot_r = fma(pl, beta_p, l_tot_r);
                #pragma clang loop unroll(full)
                for (ushort e = 0; e < o_tmp.get_capacity(); ++e) {
                    if (o_tmp.is_valid_element(e)) o_tmp[e] = 0.0f;
                }
                #pragma clang loop unroll(full)
                for (uint r_it = 0u; r_it < 8u; ++r_it) {
                    uint r = r_it * 4u + kv_row0;
                    int tp = pg_pos[pg][r];
                    *reinterpret_cast<threadgroup bfloat4*>(my_kv + r * 32u + kv_col4) =
                        (tp >= 0)
                            ? *reinterpret_cast<const device bfloat4*>(vc_h + size_t(tp) * 256u + d_sg + kv_col4)
                            : bfloat4(bfloat(0.0f));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                auto p_t = TgBf16(P_s[pg], dextents<int, 2>{32, 16}, array<int, 2>{1, 32});
                op_pv.run(p_t, kv_tg, o_tmp);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
                    bool ve = o_acc.is_valid_element(e);
                    float bp = simd_shuffle(beta_p, ushort(ve ? uint(o_acc.get_multidimensional_index(e)[1]) : 0u));
                    if (ve) o_acc[e] = fma(o_tmp[e], bp, o_acc[e]);
                }
            }
            if (lane < 8u) m_ref_r = new_ref;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l_r = (lane < 8u && l_tot_r > 0.0f) ? (1.0f / l_tot_r) : 0.0f;
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < o_acc.get_capacity(); ++e) {
        bool ve = o_acc.is_valid_element(e);
        auto idx = ve ? o_acc.get_multidimensional_index(e) : array<int, 2>{0, 0};
        uint r = uint(idx[1]);
        uint d = d_sg + uint(idx[0]);
        float inv_l = simd_shuffle(inv_l_r, ushort(r));
        if (ve && r < 8u) {
            uint qh = hk * 8u + r;
            float gv = float(proj_all[size_t(s) * size_t(p.in_stride) + size_t(qh) * 512u + 256u + d]);
            out[(size_t(s) * size_t(p.HQ) + size_t(qh)) * 256u + d] =
                bfloat((o_acc[e] * inv_l) * qsa_nax_sigmoid(gv));
        }
    }
}

#endif // __METAL_VERSION__ >= 400

// ---------------------------------------------------------------------------
// 11. V5-P5 Long-Context QSA Decode 2-Pass Split-KV FlashDecoding (M1-M5+ portable,
//     `clade:DES-478` V5-P5).
//     Splits KV time across `num_splits` threadgroups per `(hq, s)` so `S = 1..4` decode
//     launches `num_splits * HQ * S` TGs (e.g. `8 * 16 = 128` TGs at `S = 1`), saturating
//     M5 Pro/Max and A100/H100 cores on long dense contexts and sparse `sel_k = 2048` decode.
// ---------------------------------------------------------------------------

struct QsaSplitKvParams {
    QsaParams base;
    uint sel_k;
    uint num_splits;
    uint split_stride; // D + 2 (partial o[0..D], m at D, l at D + 1)
};

kernel void qsa_dense_sdpa_splitkv_s1_native(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    device float* partial_out [[buffer(3)]],
    constant QsaSplitKvParams& sp [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint NSG = 8u;
    constexpr float LOG2E = 1.4426950408889634f;
    constant QsaParams& p = sp.base;
    uint split_id = tgid.x;
    uint hq = tgid.y;
    uint s = tgid.z;
    if (split_id >= sp.num_splits || hq >= p.HQ || s >= p.S) {
        return;
    }

    uint kv_len = p.offset + s + 1u;
    uint chunk = (kv_len + sp.num_splits - 1u) / sp.num_splits;
    uint t_start = split_id * chunk;
    uint t_end = min(kv_len, t_start + chunk);

    size_t out_base = (size_t(s * p.HQ + hq) * size_t(sp.num_splits) + size_t(split_id))
                    * size_t(sp.split_stride);
    if (t_start >= t_end) {
        if (sg_id == 0u && lane == 0u) {
            partial_out[out_base + size_t(p.D)] = -INFINITY;
            partial_out[out_base + size_t(p.D) + 1u] = 0.0f;
        }
        return;
    }

    uint group = p.HQ / p.HK;
    uint hk = hq / group;
    uint elems = p.D >> 5;
    uint d_off = lane * elems;
    float q_scale2 = p.scale * LOG2E;

    const device bfloat* q_ptr = q_in + (size_t(s) * size_t(p.HQ) + size_t(hq)) * size_t(p.D);
    float qv[8];
    float o_acc[8];
    if (p.D == 256u) {
        const device bfloat4* qp = reinterpret_cast<const device bfloat4*>(q_ptr + d_off);
        bfloat4 q0 = qp[0]; bfloat4 q1 = qp[1];
        qv[0] = float(q0.x) * q_scale2; qv[1] = float(q0.y) * q_scale2;
        qv[2] = float(q0.z) * q_scale2; qv[3] = float(q0.w) * q_scale2;
        qv[4] = float(q1.x) * q_scale2; qv[5] = float(q1.y) * q_scale2;
        qv[6] = float(q1.z) * q_scale2; qv[7] = float(q1.w) * q_scale2;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) o_acc[i] = 0.0f;
    } else {
        for (uint i = 0u; i < elems; ++i) {
            qv[i] = float(q_ptr[d_off + i]) * q_scale2;
            o_acc[i] = 0.0f;
        }
    }

    size_t kv_head_base = size_t(hk) * size_t(p.max_ctx) * size_t(p.D);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint t = t_start + sg_id; t < t_end; t += NSG) {
        const device bfloat* kp = k_cache + kv_head_base + size_t(t) * size_t(p.D);
        const device bfloat* vp = v_cache + kv_head_base + size_t(t) * size_t(p.D);

        float dot = 0.0f;
        if (p.D == 256u) {
            const device bfloat4* k4 = reinterpret_cast<const device bfloat4*>(kp + d_off);
            bfloat4 ka = k4[0]; bfloat4 kb = k4[1];
            dot = fma(qv[0], float(ka.x), fma(qv[1], float(ka.y), fma(qv[2], float(ka.z),
                  fma(qv[3], float(ka.w), fma(qv[4], float(kb.x), fma(qv[5], float(kb.y),
                  fma(qv[6], float(kb.z), qv[7] * float(kb.w))))))));
        } else {
            for (uint i = 0u; i < elems; ++i) {
                dot = fma(qv[i], float(kp[d_off + i]), dot);
            }
        }
        float score = simd_sum(dot);
        float new_m = max(m_max, score);
        float alpha = (l_sum > 0.0f) ? exp2(m_max - new_m) : 0.0f;
        float w = exp2(score - new_m);
        l_sum = fma(l_sum, alpha, w);
        m_max = new_m;

        if (p.D == 256u) {
            const device bfloat4* v4 = reinterpret_cast<const device bfloat4*>(vp + d_off);
            bfloat4 va = v4[0]; bfloat4 vb = v4[1];
            o_acc[0] = fma(o_acc[0], alpha, w * float(va.x));
            o_acc[1] = fma(o_acc[1], alpha, w * float(va.y));
            o_acc[2] = fma(o_acc[2], alpha, w * float(va.z));
            o_acc[3] = fma(o_acc[3], alpha, w * float(va.w));
            o_acc[4] = fma(o_acc[4], alpha, w * float(vb.x));
            o_acc[5] = fma(o_acc[5], alpha, w * float(vb.y));
            o_acc[6] = fma(o_acc[6], alpha, w * float(vb.z));
            o_acc[7] = fma(o_acc[7], alpha, w * float(vb.w));
        } else {
            for (uint i = 0u; i < elems; ++i) {
                o_acc[i] = fma(o_acc[i], alpha, w * float(vp[d_off + i]));
            }
        }
    }

    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];
    threadgroup float tg_o[NSG][256];

    if (lane == 0u) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    for (uint i = 0u; i < elems; ++i) {
        tg_o[sg_id][d_off + i] = o_acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float g_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) {
                g_max = max(g_max, tg_m[k]);
            }
        }
        float g_l = 0.0f;
        float scales[NSG];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < NSG; ++k) {
            float sc = (tg_l[k] > 0.0f) ? exp2(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fma(tg_l[k], sc, g_l);
        }
        for (uint i = 0u; i < elems; ++i) {
            uint d = d_off + i;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < NSG; ++k) {
                acc = fma(tg_o[k][d], scales[k], acc);
            }
            partial_out[out_base + size_t(d)] = acc;
        }
        if (lane == 0u) {
            partial_out[out_base + size_t(p.D)] = g_max;
            partial_out[out_base + size_t(p.D) + 1u] = g_l;
        }
    }
}

kernel void qsa_indexed_sdpa_splitkv_s1_native(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_cache [[buffer(1)]],
    const device bfloat* v_cache [[buffer(2)]],
    const device int* tok_indices [[buffer(3)]],
    device float* partial_out [[buffer(4)]],
    constant QsaSplitKvParams& sp [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint NSG = 8u;
    constexpr float LOG2E = 1.4426950408889634f;
    constant QsaParams& p = sp.base;
    uint split_id = tgid.x;
    uint hq = tgid.y;
    uint s = tgid.z;
    if (split_id >= sp.num_splits || hq >= p.HQ || s >= p.S) {
        return;
    }

    uint chunk = (sp.sel_k + sp.num_splits - 1u) / sp.num_splits;
    uint j_start = split_id * chunk;
    uint j_end = min(sp.sel_k, j_start + chunk);

    size_t out_base = (size_t(s * p.HQ + hq) * size_t(sp.num_splits) + size_t(split_id))
                    * size_t(sp.split_stride);
    if (j_start >= j_end) {
        if (sg_id == 0u && lane == 0u) {
            partial_out[out_base + size_t(p.D)] = -INFINITY;
            partial_out[out_base + size_t(p.D) + 1u] = 0.0f;
        }
        return;
    }

    uint group = p.HQ / p.HK;
    uint hk = hq / group;
    uint elems = p.D >> 5;
    uint d_off = lane * elems;
    float q_scale2 = p.scale * LOG2E;

    const device bfloat* q_ptr = q_in + (size_t(s) * size_t(p.HQ) + size_t(hq)) * size_t(p.D);
    float qv[8];
    float o_acc[8];
    if (p.D == 256u) {
        const device bfloat4* qp = reinterpret_cast<const device bfloat4*>(q_ptr + d_off);
        bfloat4 q0 = qp[0]; bfloat4 q1 = qp[1];
        qv[0] = float(q0.x) * q_scale2; qv[1] = float(q0.y) * q_scale2;
        qv[2] = float(q0.z) * q_scale2; qv[3] = float(q0.w) * q_scale2;
        qv[4] = float(q1.x) * q_scale2; qv[5] = float(q1.y) * q_scale2;
        qv[6] = float(q1.z) * q_scale2; qv[7] = float(q1.w) * q_scale2;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) o_acc[i] = 0.0f;
    } else {
        for (uint i = 0u; i < elems; ++i) {
            qv[i] = float(q_ptr[d_off + i]) * q_scale2;
            o_acc[i] = 0.0f;
        }
    }

    size_t kv_head_base = size_t(hk) * size_t(p.max_ctx) * size_t(p.D);
    const device int* idx_row = tok_indices + size_t(s) * size_t(sp.sel_k);
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint j = j_start + sg_id; j < j_end; j += NSG) {
        int t = idx_row[j];
        if (t < 0) {
            continue;
        }
        const device bfloat* kp = k_cache + kv_head_base + size_t(t) * size_t(p.D);
        const device bfloat* vp = v_cache + kv_head_base + size_t(t) * size_t(p.D);

        float dot = 0.0f;
        if (p.D == 256u) {
            const device bfloat4* k4 = reinterpret_cast<const device bfloat4*>(kp + d_off);
            bfloat4 ka = k4[0]; bfloat4 kb = k4[1];
            dot = fma(qv[0], float(ka.x), fma(qv[1], float(ka.y), fma(qv[2], float(ka.z),
                  fma(qv[3], float(ka.w), fma(qv[4], float(kb.x), fma(qv[5], float(kb.y),
                  fma(qv[6], float(kb.z), qv[7] * float(kb.w))))))));
        } else {
            for (uint i = 0u; i < elems; ++i) {
                dot = fma(qv[i], float(kp[d_off + i]), dot);
            }
        }
        float score = simd_sum(dot);
        float new_m = max(m_max, score);
        float alpha = (l_sum > 0.0f) ? exp2(m_max - new_m) : 0.0f;
        float w = exp2(score - new_m);
        l_sum = fma(l_sum, alpha, w);
        m_max = new_m;

        if (p.D == 256u) {
            const device bfloat4* v4 = reinterpret_cast<const device bfloat4*>(vp + d_off);
            bfloat4 va = v4[0]; bfloat4 vb = v4[1];
            o_acc[0] = fma(o_acc[0], alpha, w * float(va.x));
            o_acc[1] = fma(o_acc[1], alpha, w * float(va.y));
            o_acc[2] = fma(o_acc[2], alpha, w * float(va.z));
            o_acc[3] = fma(o_acc[3], alpha, w * float(va.w));
            o_acc[4] = fma(o_acc[4], alpha, w * float(vb.x));
            o_acc[5] = fma(o_acc[5], alpha, w * float(vb.y));
            o_acc[6] = fma(o_acc[6], alpha, w * float(vb.z));
            o_acc[7] = fma(o_acc[7], alpha, w * float(vb.w));
        } else {
            for (uint i = 0u; i < elems; ++i) {
                o_acc[i] = fma(o_acc[i], alpha, w * float(vp[d_off + i]));
            }
        }
    }

    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];
    threadgroup float tg_o[NSG][256];

    if (lane == 0u) {
        tg_m[sg_id] = m_max;
        tg_l[sg_id] = l_sum;
    }
    for (uint i = 0u; i < elems; ++i) {
        tg_o[sg_id][d_off + i] = o_acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float g_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < NSG; ++k) {
            if (tg_l[k] > 0.0f) {
                g_max = max(g_max, tg_m[k]);
            }
        }
        float g_l = 0.0f;
        float scales[NSG];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < NSG; ++k) {
            float sc = (tg_l[k] > 0.0f) ? exp2(tg_m[k] - g_max) : 0.0f;
            scales[k] = sc;
            g_l = fma(tg_l[k], sc, g_l);
        }
        for (uint i = 0u; i < elems; ++i) {
            uint d = d_off + i;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < NSG; ++k) {
                acc = fma(tg_o[k][d], scales[k], acc);
            }
            partial_out[out_base + size_t(d)] = acc;
        }
        if (lane == 0u) {
            partial_out[out_base + size_t(p.D)] = g_max;
            partial_out[out_base + size_t(p.D) + 1u] = g_l;
        }
    }
}

kernel void qsa_sdpa_splitkv_reduce_gated_native(
    const device float* partial_in [[buffer(0)]],
    const device bfloat* proj_all [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant QsaSplitKvParams& sp [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constant QsaParams& p = sp.base;
    uint hq = tgid.y;
    uint s = tgid.z;
    if (hq >= p.HQ || s >= p.S) {
        return;
    }

    uint nsp = min(sp.num_splits, 16u);
    size_t head_base = size_t(s * p.HQ + hq) * size_t(sp.num_splits) * size_t(sp.split_stride);

    float m_arr[16];
    float l_arr[16];
    float g_max = -INFINITY;
    for (uint k = 0u; k < nsp; ++k) {
        size_t p_off = head_base + size_t(k) * size_t(sp.split_stride);
        float mk = partial_in[p_off + size_t(p.D)];
        float lk = partial_in[p_off + size_t(p.D) + 1u];
        m_arr[k] = mk;
        l_arr[k] = lk;
        if (lk > 0.0f) {
            g_max = max(g_max, mk);
        }
    }

    float g_l = 0.0f;
    float scales[16];
    for (uint k = 0u; k < nsp; ++k) {
        float sc = (l_arr[k] > 0.0f) ? exp2(m_arr[k] - g_max) : 0.0f;
        scales[k] = sc;
        g_l = fma(l_arr[k], sc, g_l);
    }
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    const device bfloat* gate_ptr =
        proj_all + size_t(s) * size_t(p.in_stride) + size_t(hq) * size_t(2u * p.D) + p.D;
    device bfloat* out_ptr = out + size_t(s) * size_t(p.HQ * p.D) + size_t(hq) * size_t(p.D);

    for (uint d = tid; d < p.D; d += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < nsp; ++k) {
            if (l_arr[k] > 0.0f) {
                size_t p_off = head_base + size_t(k) * size_t(sp.split_stride);
                acc = fma(partial_in[p_off + size_t(d)], scales[k], acc);
            }
        }
        float gv = float(gate_ptr[d]);
        float sig = 1.0f / (1.0f + exp(-gv));
        out_ptr[d] = bfloat((acc * inv_l) * sig);
    }
}
