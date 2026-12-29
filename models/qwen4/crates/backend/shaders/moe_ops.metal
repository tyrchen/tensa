// Native Metal 4 End-to-End Fused 256-Expert MoE kernels (`clade:DES-398` Phase M1).
// Eliminates intermediate `[S, 8, 512]` gate/up buffers AND `[S, 8, 2048]` routed buffer!
// Entire 256-expert Top-8 + Shared Expert MoE runs in ONLY 5 dispatches per layer:
//   1. `moe_router_bf16_topk8_native`:   BF16 matvec [256, 2048] + Top-8 + Softmax in 1 kernel!
//   2. `moe_gate_up_swiglu_qmv_4b`:      Fused 4b g64 gate + up + SwiGLU (reads x once!)
//   3. `shared_gate_up` + `shared_swiglu` + `shared_down` + `shared_expert_gate`
//   4. `moe_down_combine_qmv_4b`:        Fused 4b g64 8-expert down_proj + weighted sum + sigmoid(shared_gate)*shared_out!

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;

struct MoeParams {
    uint S;
    uint D;     // 2048
    uint I;     // 512 (routed expert intermediate)
    uint E;     // 256
    uint top_k; // 8
    uint G;     // 64
};

// ---------------------------------------------------------------------------
// 1a. Full-GPU Parallel BF16 Router MatVec: `logits[S, E] = x[S, D] @ gate_w[E, D]^T`
//     NR = 4 rows/simdgroup, 4 simdgroups/TG = 16 rows/TG -> 16 TGs/token saturating all 20 cores!
//     Grid: (32, ceil(E / 4), S), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void moe_router_matvec_bf16_native(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* gate_w [[buffer(1)]],
    device float* logits_out [[buffer(2)]],
    constant MoeParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4;
    uint e0 = gid.y * NR;
    uint s = gid.z;
    if (e0 >= p.E || s >= p.S) {
        return;
    }

    const device bfloat* xs = x + size_t(s) * size_t(p.D);
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device bfloat* w_rows[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        w_rows[r] = gate_w + size_t(min(e0 + r, p.E - 1)) * size_t(p.D);
    }

    for (uint d = lane * 8; d < p.D; d += 256) {
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + d);
        bfloat4 x0 = xp[0];
        bfloat4 x1 = xp[1];
        float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
        float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            const device bfloat4* wp = reinterpret_cast<const device bfloat4*>(w_rows[r] + d);
            bfloat4 w0 = wp[0];
            bfloat4 w1 = wp[1];
            acc[r] = fma(xv0, float(w0.x), fma(xv1, float(w0.y), fma(xv2, float(w0.z),
                     fma(xv3, float(w0.w), fma(xv4, float(w1.x), fma(xv5, float(w1.y),
                     fma(xv6, float(w1.z), fma(xv7, float(w1.w), acc[r]))))))));
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float val = simd_sum(acc[r]);
        if (lane == 0 && (e0 + r) < p.E) {
            logits_out[size_t(s) * size_t(p.E) + (e0 + r)] = val;
        }
    }
}

// ---------------------------------------------------------------------------
// 1a-wide. Wide-GPU BF16 Router MatVec (`NR = 1` row/simdgroup -> 64 TGs/token, bit-exact FMA
//          order matching `moe_router_matvec_bf16_native`).
//          Saturates 30-80 core Apple Silicon Max/Ultra dies while narrow/Pro dies keep `NR = 4`.
//          Grid: (32, E, S), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void moe_router_matvec_bf16_wide_native(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* gate_w [[buffer(1)]],
    device float* logits_out [[buffer(2)]],
    constant MoeParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint e = gid.y;
    uint s = gid.z;
    if (e >= p.E || s >= p.S) {
        return;
    }

    const device bfloat* xs = x + size_t(s) * size_t(p.D);
    const device bfloat* w_row = gate_w + size_t(e) * size_t(p.D);
    float acc = 0.0f;

    for (uint d = lane * 8; d < p.D; d += 256) {
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + d);
        const device bfloat4* wp = reinterpret_cast<const device bfloat4*>(w_row + d);
        bfloat4 x0 = xp[0];
        bfloat4 x1 = xp[1];
        bfloat4 w0 = wp[0];
        bfloat4 w1 = wp[1];
        acc = fma(float(x0.x), float(w0.x), fma(float(x0.y), float(w0.y), fma(float(x0.z), float(w0.z),
              fma(float(x0.w), float(w0.w), fma(float(x1.x), float(w1.x), fma(float(x1.y), float(w1.y),
              fma(float(x1.z), float(w1.z), fma(float(x1.w), float(w1.w), acc))))))));
    }

    float val = simd_sum(acc);
    if (lane == 0) {
        logits_out[size_t(s) * size_t(p.E) + e] = val;
    }
}

// ---------------------------------------------------------------------------
// 1b. Exact Top-K + Softmax over `logits[S, E]` (1 simdgroup per token, ~2 us).
//     Grid: (32, S, 1), Threadgroup: (32, min(S, 8), 1).
// ---------------------------------------------------------------------------

kernel void moe_topk8_softmax_native(
    const device float* logits [[buffer(0)]],
    device int* top_idx [[buffer(1)]],
    device float* top_weights [[buffer(2)]],
    constant MoeParams& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint s = gid.y;
    if (s >= p.S) {
        return;
    }

    const device float* row = logits + size_t(s) * size_t(p.E);
    uint elems = p.E / 32; // 8 for E=256
    float vals[16];
    for (uint i = 0; i < elems; ++i) {
        vals[i] = row[lane + i * 32];
    }

    int picked_idx[16];
    float picked_val[16];
    for (uint k = 0; k < p.top_k; ++k) {
        float local_max = -INFINITY;
        uint local_pos = 0;
        for (uint i = 0; i < elems; ++i) {
            if (vals[i] > local_max) {
                local_max = vals[i];
                local_pos = i;
            }
        }
        float global_max = simd_max(local_max);
        uint cand = (local_max == global_max) ? (lane + local_pos * 32) : p.E;
        uint winner = simd_min(cand);
        picked_idx[k] = int(winner);
        picked_val[k] = global_max;
        if (cand == winner) {
            vals[local_pos] = -INFINITY;
        }
    }

    if (lane == 0) {
        float m = picked_val[0];
        float sum_exp = 0.0f;
        float exps[16];
        for (uint k = 0; k < p.top_k; ++k) {
            float ev = exp(picked_val[k] - m);
            exps[k] = ev;
            sum_exp += ev;
        }
        float inv_sum = 1.0f / sum_exp;
        device int* oi = top_idx + size_t(s) * size_t(p.top_k);
        device float* ow = top_weights + size_t(s) * size_t(p.top_k);
        for (uint k = 0; k < p.top_k; ++k) {
            oi[k] = picked_idx[k];
            ow[k] = exps[k] * inv_sum;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Fused 4-bit g64 MoE `gate_proj + up_proj + SwiGLU`
//    Reads `x[s, 2048]` ONCE per tile and computes BOTH `gate` & `up` in registers!
//    NR = 2 rows/simdgroup, 4 simdgroups/TG = 8 rows/TG.
//    Grid: (32, ceil(I / 2), S * top_k), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

inline void unpack_8_u4(uint packed, thread float (&w)[8]) {
    w[0] = float((packed      ) & 0xFu);
    w[1] = float((packed >>  4) & 0xFu);
    w[2] = float((packed >>  8) & 0xFu);
    w[3] = float((packed >> 12) & 0xFu);
    w[4] = float((packed >> 16) & 0xFu);
    w[5] = float((packed >> 20) & 0xFu);
    w[6] = float((packed >> 24) & 0xFu);
    w[7] = float((packed >> 28) & 0xFu);
}

kernel void moe_gate_up_swiglu_qmv_4b(
    const device bfloat* x [[buffer(0)]],
    const device int* top_idx [[buffer(1)]],
    const device uchar* gate_w [[buffer(2)]],
    const device bfloat* gate_s [[buffer(3)]],
    const device bfloat* gate_b [[buffer(4)]],
    const device uchar* up_w [[buffer(5)]],
    const device bfloat* up_s [[buffer(6)]],
    const device bfloat* up_b [[buffer(7)]],
    device bfloat* inter_out [[buffer(8)]],
    constant MoeParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 2;
    uint row0 = gid.y * NR;
    uint slot_global = gid.z;
    if (row0 >= p.I || slot_global >= p.S * p.top_k) {
        return;
    }

    uint s = slot_global / p.top_k;
    uint expert = uint(top_idx[slot_global]);
    uint K = p.D;
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_bytes = size_t(K) >> 1;
    size_t expert_w_off = size_t(expert) * size_t(p.I) * row_bytes;
    size_t expert_sb_off = size_t(expert) * size_t(p.I) * size_t(n_groups);

    const device bfloat* xs = x + size_t(s) * size_t(K);

    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    const device uchar* gw_r[NR];
    const device bfloat* gs_r[NR];
    const device bfloat* gb_r[NR];
    const device uchar* uw_r[NR];
    const device bfloat* us_r[NR];
    const device bfloat* ub_r[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        uint row = min(row0 + r, p.I - 1);
        gw_r[r] = gate_w + expert_w_off + size_t(row) * row_bytes;
        gs_r[r] = gate_s + expert_sb_off + size_t(row) * size_t(n_groups);
        gb_r[r] = gate_b + expert_sb_off + size_t(row) * size_t(n_groups);
        uw_r[r] = up_w + expert_w_off + size_t(row) * row_bytes;
        us_r[r] = up_s + expert_sb_off + size_t(row) * size_t(n_groups);
        ub_r[r] = up_b + expert_sb_off + size_t(row) * size_t(n_groups);
    }

    for (uint k_base = 0; k_base < K; k_base += 256) {
        uint k_idx = k_base + lane * 8;
        if (k_idx < K) {
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + k_idx);
            bfloat4 x0 = xp[0];
            bfloat4 x1 = xp[1];
            float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
            float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
            float x_sum = ((xv0 + xv1) + (xv2 + xv3)) + ((xv4 + xv5) + (xv6 + xv7));
            uint g_idx = k_idx >> g_shift;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                uint gp = *reinterpret_cast<const device uint*>(gw_r[r] + (k_idx >> 1));
                float wv[8];
                unpack_8_u4(gp, wv);
                float dg0 = fma(wv[0], xv0, fma(wv[2], xv2, fma(wv[4], xv4, wv[6] * xv6)));
                float dg1 = fma(wv[1], xv1, fma(wv[3], xv3, fma(wv[5], xv5, wv[7] * xv7)));
                g_acc[r] = fma(dg0 + dg1, float(gs_r[r][g_idx]), fma(x_sum, float(gb_r[r][g_idx]), g_acc[r]));

                uint up_p = *reinterpret_cast<const device uint*>(uw_r[r] + (k_idx >> 1));
                unpack_8_u4(up_p, wv);
                float du0 = fma(wv[0], xv0, fma(wv[2], xv2, fma(wv[4], xv4, wv[6] * xv6)));
                float du1 = fma(wv[1], xv1, fma(wv[3], xv3, fma(wv[5], xv5, wv[7] * xv7)));
                u_acc[r] = fma(du0 + du1, float(us_r[r][g_idx]), fma(x_sum, float(ub_r[r][g_idx]), u_acc[r]));
            }
        }
    }

    size_t out_base = size_t(slot_global) * size_t(p.I);
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float gv = simd_sum(g_acc[r]);
        float uv = simd_sum(u_acc[r]);
        if (lane == 0 && (row0 + r) < p.I) {
            float silu_g = gv / (1.0f + exp(-gv));
            inter_out[out_base + row0 + r] = bfloat(silu_g * uv);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Fused 4-bit g64 MoE `down_proj` across all 8 active experts + weighted reduction
//    + `sigmoid(shared_gate_logit) * shared_out` in ONE SINGLE KERNEL!
//    Uses linearity of `simd_sum` to do ONLY 1 simd_sum per row across all 8 experts!
//    NR = 4 rows/simdgroup, 4 simdgroups/TG = 16 rows/TG.
//    Grid: (32, ceil(D / 4), S), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void moe_down_combine_qmv_4b(
    const device bfloat* inter [[buffer(0)]],
    const device int* top_idx [[buffer(1)]],
    const device float* top_weights [[buffer(2)]],
    const device uchar* down_w [[buffer(3)]],
    const device bfloat* down_s [[buffer(4)]],
    const device bfloat* down_b [[buffer(5)]],
    const device bfloat* shared_out [[buffer(6)]],
    const device bfloat* shared_gate_logit [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant MoeParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4;
    uint row0 = gid.y * NR;
    uint s = gid.z;
    if (row0 >= p.D || s >= p.S) {
        return;
    }

    uint K = p.I; // 512
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift; // 8
    size_t row_bytes = size_t(K) >> 1; // 256 bytes
    size_t expert_w_stride = size_t(p.D) * row_bytes;
    size_t expert_sb_stride = size_t(p.D) * size_t(n_groups);

    size_t row_w_offs[NR];
    size_t row_sb_offs[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        uint row = min(row0 + r, p.D - 1);
        row_w_offs[r] = size_t(row) * row_bytes;
        row_sb_offs[r] = size_t(row) * size_t(n_groups);
    }

    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Zero-loop fast path for `K == 512`: 16 weights/lane (`uint2` 64-bit load) covers all 512
    // elements in ONE iteration, halving `down_s`/`down_b` DRAM reads!
    if (K == 512) {
        uint k_idx = lane * 16;
        uint g_idx = k_idx >> g_shift;
        uint k_byte = k_idx >> 1;
        for (uint slot = 0; slot < p.top_k; ++slot) {
            uint slot_global = s * p.top_k + slot;
            uint expert = uint(top_idx[slot_global]);
            float wt = top_weights[slot_global];

            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(
                inter + size_t(slot_global) * 512u + k_idx
            );
            bfloat4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float xa0 = float(x0.x), xa1 = float(x0.y), xa2 = float(x0.z), xa3 = float(x0.w);
            float xa4 = float(x1.x), xa5 = float(x1.y), xa6 = float(x1.z), xa7 = float(x1.w);
            float xb0 = float(x2.x), xb1 = float(x2.y), xb2 = float(x2.z), xb3 = float(x2.w);
            float xb4 = float(x3.x), xb5 = float(x3.y), xb6 = float(x3.z), xb7 = float(x3.w);
            float x_sum = ((xa0 + xa1) + (xa2 + xa3)) + ((xa4 + xa5) + (xa6 + xa7))
                        + ((xb0 + xb1) + (xb2 + xb3)) + ((xb4 + xb5) + (xb6 + xb7));

            const device uchar* ew_base = down_w + size_t(expert) * expert_w_stride + k_byte;
            const device bfloat* es_base = down_s + size_t(expert) * expert_sb_stride + g_idx;
            const device bfloat* eb_base = down_b + size_t(expert) * expert_sb_stride + g_idx;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                uint2 dp = *reinterpret_cast<const device uint2*>(ew_base + row_w_offs[r]);
                float wa[8], wb[8];
                unpack_8_u4(dp.x, wa);
                unpack_8_u4(dp.y, wb);
                float d0 = fma(wa[0], xa0, fma(wa[2], xa2, fma(wa[4], xa4, wa[6] * xa6)));
                float d1 = fma(wa[1], xa1, fma(wa[3], xa3, fma(wa[5], xa5, wa[7] * xa7)));
                float d2 = fma(wb[0], xb0, fma(wb[2], xb2, fma(wb[4], xb4, wb[6] * xb6)));
                float d3 = fma(wb[1], xb1, fma(wb[3], xb3, fma(wb[5], xb5, wb[7] * xb7)));
                float dot = (d0 + d1) + (d2 + d3);
                float sc = float(es_base[row_sb_offs[r]]);
                float bi = float(eb_base[row_sb_offs[r]]);
                acc[r] = fma(wt, fma(dot, sc, x_sum * bi), acc[r]);
            }
        }
    } else {
        for (uint slot = 0; slot < p.top_k; ++slot) {
            uint slot_global = s * p.top_k + slot;
            uint expert = uint(top_idx[slot_global]);
            float wt = top_weights[slot_global];

            const device bfloat* xs = inter + size_t(slot_global) * size_t(K);
            size_t ew = size_t(expert) * expert_w_stride;
            size_t esb = size_t(expert) * expert_sb_stride;

            for (uint k_base = 0; k_base < K; k_base += 256) {
                uint k_idx = k_base + lane * 8;
                if (k_idx < K) {
                    const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + k_idx);
                    bfloat4 x0 = xp[0];
                    bfloat4 x1 = xp[1];
                    float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
                    float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
                    float x_sum = ((xv0 + xv1) + (xv2 + xv3)) + ((xv4 + xv5) + (xv6 + xv7));
                    uint g_idx = k_idx >> g_shift;

                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < NR; ++r) {
                        uint dp = *reinterpret_cast<const device uint*>(down_w + ew + row_w_offs[r] + (k_idx >> 1));
                        float wv[8];
                        unpack_8_u4(dp, wv);
                        float d0 = fma(wv[0], xv0, fma(wv[2], xv2, fma(wv[4], xv4, wv[6] * xv6)));
                        float d1 = fma(wv[1], xv1, fma(wv[3], xv3, fma(wv[5], xv5, wv[7] * xv7)));
                        float sc = float(down_s[esb + row_sb_offs[r] + g_idx]);
                        float bi = float(down_b[esb + row_sb_offs[r] + g_idx]);
                        acc[r] = fma(wt, fma(d0 + d1, sc, x_sum * bi), acc[r]);
                    }
                }
            }
        }
    }

    float sg = 1.0f / (1.0f + exp(-float(shared_gate_logit[s])));
    size_t out_base = size_t(s) * size_t(p.D);
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float routed = simd_sum(acc[r]);
        if (lane == 0 && (row0 + r) < p.D) {
            float sh = float(shared_out[out_base + row0 + r]);
            out[out_base + row0 + r] = bfloat(fma(sg, sh, routed));
        }
    }
}

// ---------------------------------------------------------------------------
// 3b. Fused 4-bit g64 MoE 8-expert `down_proj + weighted_sum + sigmoid(shared_gate) *
//     (shared_act @ shared_down^T)` in ONE launch (`S = 1..4`, portable M1-M5+).
//     Eliminates standalone `shared_down` launch + `[S, D]` `shared_out` DRAM round-trip!
// ---------------------------------------------------------------------------

struct MoeDownSharedParams {
    MoeParams base;
    uint shared_i;
    uint shared_g;
};

template <int SH_BITS>
inline void moe_load_sh8(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]);

template <>
inline void moe_load_sh8<8>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    const device uchar4* p = reinterpret_cast<const device uchar4*>(row_bytes + k_idx);
    uchar4 a = p[0]; uchar4 b = p[1];
    w[0] = float(a.x); w[1] = float(a.y); w[2] = float(a.z); w[3] = float(a.w);
    w[4] = float(b.x); w[5] = float(b.y); w[6] = float(b.z); w[7] = float(b.w);
}

template <>
inline void moe_load_sh8<4>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    uint packed = *reinterpret_cast<const device uint*>(row_bytes + (k_idx >> 1));
    w[0] = float((packed      ) & 0xFu); w[1] = float((packed >>  4) & 0xFu);
    w[2] = float((packed >>  8) & 0xFu); w[3] = float((packed >> 12) & 0xFu);
    w[4] = float((packed >> 16) & 0xFu); w[5] = float((packed >> 20) & 0xFu);
    w[6] = float((packed >> 24) & 0xFu); w[7] = float((packed >> 28) & 0xFu);
}

template <>
inline void moe_load_sh8<6>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    size_t b = (size_t(k_idx) * 3u) >> 2;
    uint b0 = row_bytes[b + 0]; uint b1 = row_bytes[b + 1]; uint b2 = row_bytes[b + 2];
    uint b3 = row_bytes[b + 3]; uint b4 = row_bytes[b + 4]; uint b5 = row_bytes[b + 5];
    uint lo = b0 | (b1 << 8) | (b2 << 16);
    uint hi = b3 | (b4 << 8) | (b5 << 16);
    w[0] = float((lo      ) & 0x3Fu); w[1] = float((lo >>  6) & 0x3Fu);
    w[2] = float((lo >> 12) & 0x3Fu); w[3] = float((lo >> 18) & 0x3Fu);
    w[4] = float((hi      ) & 0x3Fu); w[5] = float((hi >>  6) & 0x3Fu);
    w[6] = float((hi >> 12) & 0x3Fu); w[7] = float((hi >> 18) & 0x3Fu);
}

template <int SH_BITS>
inline void moe_down_shared_combine_impl(
    const device bfloat* inter,
    const device int* top_idx,
    const device float* top_weights,
    const device uchar* down_w,
    const device bfloat* down_s,
    const device bfloat* down_b,
    const device bfloat* shared_act,
    const device uchar* sh_w,
    const device bfloat* sh_s,
    const device bfloat* sh_b,
    const device bfloat* shared_gate_logit,
    device bfloat* out,
    constant MoeDownSharedParams& mp,
    uint lane,
    uint3 gid
) {
    constexpr uint NR = 4u;
    MoeParams p = mp.base;
    uint row0 = gid.y * NR;
    uint s = gid.z;
    if (row0 >= p.D || s >= p.S) return;

    uint K = p.I;
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_bytes = size_t(K) >> 1;
    size_t expert_w_stride = size_t(p.D) * row_bytes;
    size_t expert_sb_stride = size_t(p.D) * size_t(n_groups);

    size_t row_w_offs[NR];
    size_t row_sb_offs[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < NR; ++r) {
        uint row = min(row0 + r, p.D - 1u);
        row_w_offs[r] = size_t(row) * row_bytes;
        row_sb_offs[r] = size_t(row) * size_t(n_groups);
    }

    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (K == 512u) {
        uint k_idx = lane * 16u;
        uint g_idx = k_idx >> g_shift;
        uint k_byte = k_idx >> 1;
        for (uint slot = 0u; slot < p.top_k; ++slot) {
            uint slot_global = s * p.top_k + slot;
            uint expert = uint(top_idx[slot_global]);
            float wt = top_weights[slot_global];
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(
                inter + size_t(slot_global) * 512u + k_idx);
            bfloat4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float xa0 = float(x0.x), xa1 = float(x0.y), xa2 = float(x0.z), xa3 = float(x0.w);
            float xa4 = float(x1.x), xa5 = float(x1.y), xa6 = float(x1.z), xa7 = float(x1.w);
            float xb0 = float(x2.x), xb1 = float(x2.y), xb2 = float(x2.z), xb3 = float(x2.w);
            float xb4 = float(x3.x), xb5 = float(x3.y), xb6 = float(x3.z), xb7 = float(x3.w);
            float x_sum = ((xa0 + xa1) + (xa2 + xa3)) + ((xa4 + xa5) + (xa6 + xa7))
                        + ((xb0 + xb1) + (xb2 + xb3)) + ((xb4 + xb5) + (xb6 + xb7));
            const device uchar* ew_base = down_w + size_t(expert) * expert_w_stride + k_byte;
            const device bfloat* es_base = down_s + size_t(expert) * expert_sb_stride + g_idx;
            const device bfloat* eb_base = down_b + size_t(expert) * expert_sb_stride + g_idx;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < NR; ++r) {
                uint2 dp = *reinterpret_cast<const device uint2*>(ew_base + row_w_offs[r]);
                float wa[8], wb[8];
                unpack_8_u4(dp.x, wa);
                unpack_8_u4(dp.y, wb);
                float d0 = fma(wa[0], xa0, fma(wa[2], xa2, fma(wa[4], xa4, wa[6] * xa6)));
                float d1 = fma(wa[1], xa1, fma(wa[3], xa3, fma(wa[5], xa5, wa[7] * xa7)));
                float d2 = fma(wb[0], xb0, fma(wb[2], xb2, fma(wb[4], xb4, wb[6] * xb6)));
                float d3 = fma(wb[1], xb1, fma(wb[3], xb3, fma(wb[5], xb5, wb[7] * xb7)));
                float sc = float(es_base[row_sb_offs[r]]);
                float bi = float(eb_base[row_sb_offs[r]]);
                acc[r] = fma(wt, fma((d0 + d1) + (d2 + d3), sc, x_sum * bi), acc[r]);
            }
        }
    } else {
        for (uint slot = 0u; slot < p.top_k; ++slot) {
            uint slot_global = s * p.top_k + slot;
            uint expert = uint(top_idx[slot_global]);
            float wt = top_weights[slot_global];
            const device bfloat* xs = inter + size_t(slot_global) * size_t(K);
            size_t ew = size_t(expert) * expert_w_stride;
            size_t esb = size_t(expert) * expert_sb_stride;
            for (uint k_base = 0u; k_base < K; k_base += 256u) {
                uint k_idx = k_base + lane * 8u;
                if (k_idx < K) {
                    const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + k_idx);
                    bfloat4 x0 = xp[0], x1 = xp[1];
                    float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
                    float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
                    float x_sum = ((xv0 + xv1) + (xv2 + xv3)) + ((xv4 + xv5) + (xv6 + xv7));
                    uint g_idx = k_idx >> g_shift;
                    #pragma clang loop unroll(full)
                    for (uint r = 0u; r < NR; ++r) {
                        uint dp = *reinterpret_cast<const device uint*>(down_w + ew + row_w_offs[r] + (k_idx >> 1));
                        float wv[8];
                        unpack_8_u4(dp, wv);
                        float d0 = fma(wv[0], xv0, fma(wv[2], xv2, fma(wv[4], xv4, wv[6] * xv6)));
                        float d1 = fma(wv[1], xv1, fma(wv[3], xv3, fma(wv[5], xv5, wv[7] * xv7)));
                        float sc = float(down_s[esb + row_sb_offs[r] + g_idx]);
                        float bi = float(down_b[esb + row_sb_offs[r] + g_idx]);
                        acc[r] = fma(wt, fma(d0 + d1, sc, x_sum * bi), acc[r]);
                    }
                }
            }
        }
    }

    // Fold `sigmoid(shared_gate) * (shared_act @ shared_down^T)` directly into `acc[NR]`!
    float sg = 1.0f / (1.0f + exp(-float(shared_gate_logit[s])));
    uint sh_k = mp.shared_i;
    uint sh_g_shift = ctz(mp.shared_g);
    uint sh_ng = sh_k >> sh_g_shift;
    size_t sh_row_bytes = (size_t(sh_k) * size_t(SH_BITS)) >> 3;
    const device bfloat* sh_x = shared_act + size_t(s) * size_t(sh_k);
    for (uint k_base = 0u; k_base < sh_k; k_base += 256u) {
        uint k_idx = k_base + lane * 8u;
        if (k_idx < sh_k) {
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(sh_x + k_idx);
            bfloat4 x0 = xp[0], x1 = xp[1];
            float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
            float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
            float x_sum = ((xv0 + xv1) + (xv2 + xv3)) + ((xv4 + xv5) + (xv6 + xv7));
            uint g_idx = k_idx >> sh_g_shift;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < NR; ++r) {
                uint row = min(row0 + r, p.D - 1u);
                float wv[8];
                moe_load_sh8<SH_BITS>(sh_w + size_t(row) * sh_row_bytes, k_idx, wv);
                float d0 = fma(wv[0], xv0, fma(wv[2], xv2, fma(wv[4], xv4, wv[6] * xv6)));
                float d1 = fma(wv[1], xv1, fma(wv[3], xv3, fma(wv[5], xv5, wv[7] * xv7)));
                float sc = float(sh_s[size_t(row) * size_t(sh_ng) + g_idx]);
                float bi = float(sh_b[size_t(row) * size_t(sh_ng) + g_idx]);
                acc[r] = fma(sg, fma(d0 + d1, sc, x_sum * bi), acc[r]);
            }
        }
    }

    size_t out_base = size_t(s) * size_t(p.D);
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < NR; ++r) {
        float val = simd_sum(acc[r]);
        if (lane == 0u && (row0 + r) < p.D) {
            out[out_base + row0 + r] = bfloat(val);
        }
    }
}

#define DEFINE_MOE_DOWN_SHARED_COMBINE(BITS)                                              \
    kernel void moe_down_shared_combine_##BITS##b(                                        \
        const device bfloat* inter [[buffer(0)]],                                         \
        const device int* top_idx [[buffer(1)]],                                          \
        const device float* top_weights [[buffer(2)]],                                    \
        const device uchar* down_w [[buffer(3)]],                                         \
        const device bfloat* down_s [[buffer(4)]],                                        \
        const device bfloat* down_b [[buffer(5)]],                                        \
        const device bfloat* shared_act [[buffer(6)]],                                    \
        const device uchar* sh_w [[buffer(7)]],                                           \
        const device bfloat* sh_s [[buffer(8)]],                                          \
        const device bfloat* sh_b [[buffer(9)]],                                          \
        const device bfloat* shared_gate_logit [[buffer(10)]],                            \
        device bfloat* out [[buffer(11)]],                                                \
        constant MoeDownSharedParams& mp [[buffer(12)]],                                  \
        uint lane [[thread_index_in_simdgroup]],                                          \
        uint3 gid [[thread_position_in_grid]]                                             \
    ) {                                                                                   \
        moe_down_shared_combine_impl<BITS>(                                               \
            inter, top_idx, top_weights, down_w, down_s, down_b, shared_act, sh_w, sh_s,  \
            sh_b, shared_gate_logit, out, mp, lane, gid                                   \
        );                                                                                \
    }

DEFINE_MOE_DOWN_SHARED_COMBINE(8)
DEFINE_MOE_DOWN_SHARED_COMBINE(6)
DEFINE_MOE_DOWN_SHARED_COMBINE(4)

// ---------------------------------------------------------------------------
// 4. MEGA-FUSED S=1 Shared Expert `gate_proj + up_proj + SwiGLU + shared_expert_gate`!
//    Reads `x[D]` ONCE, outputs `sh_act[I]` AND `sh_gate[1]` in ONE single launch,
//    eliminating 80 dispatches/token (40x swiglu_split + 40x shared_expert_gate)!
//    Grid: (32, ceil(I / 4) + 1, 1), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

struct SharedFusedParams {
    uint D;    // 2048
    uint I;    // 512
    uint g_gu; // group_size of shared gate_up (128 or 64)
    uint g_sg; // group_size of shared_expert_gate (64)
};

template <int BITS>
inline void moe_load_8(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]);

template <>
inline void moe_load_8<8>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    const device uchar4* p = reinterpret_cast<const device uchar4*>(row_bytes + k_idx);
    uchar4 a = p[0]; uchar4 b = p[1];
    w[0] = float(a.x); w[1] = float(a.y); w[2] = float(a.z); w[3] = float(a.w);
    w[4] = float(b.x); w[5] = float(b.y); w[6] = float(b.z); w[7] = float(b.w);
}

template <>
inline void moe_load_8<4>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    uint packed = *reinterpret_cast<const device uint*>(row_bytes + (k_idx >> 1));
    w[0] = float((packed      ) & 0xFu); w[1] = float((packed >>  4) & 0xFu);
    w[2] = float((packed >>  8) & 0xFu); w[3] = float((packed >> 12) & 0xFu);
    w[4] = float((packed >> 16) & 0xFu); w[5] = float((packed >> 20) & 0xFu);
    w[6] = float((packed >> 24) & 0xFu); w[7] = float((packed >> 28) & 0xFu);
}

template <>
inline void moe_load_8<6>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    const device ushort* p16 = reinterpret_cast<const device ushort*>(row_bytes + (k_idx >> 2) * 3);
    uint w0 = uint(p16[0]); uint w1 = uint(p16[1]); uint w2 = uint(p16[2]);
    w[0] = float( w0 & 0x3Fu);
    w[1] = float((w0 >> 6) & 0x3Fu);
    w[2] = float(((w0 >> 12) | (w1 << 4)) & 0x3Fu);
    w[3] = float((w1 >> 2) & 0x3Fu);
    w[4] = float((w1 >> 8) & 0x3Fu);
    w[5] = float(((w1 >> 14) | (w2 << 2)) & 0x3Fu);
    w[6] = float((w2 >> 4) & 0x3Fu);
    w[7] = float((w2 >> 10) & 0x3Fu);
}

template <int BITS>
inline void moe_shared_fused_qmv_impl(
    const device bfloat* x,
    const device uchar* gu_w,
    const device bfloat* gu_s,
    const device bfloat* gu_b,
    const device uchar* sg_w,
    const device bfloat* sg_s,
    const device bfloat* sg_b,
    device bfloat* act_out,
    device bfloat* gate_out,
    constant SharedFusedParams& p,
    uint lane,
    uint sg_id
) {
    constexpr uint NR = 2;
    uint act_sgs = (p.I + NR - 1) / NR;
    if (sg_id > act_sgs) {
        return;
    }

    uint K = p.D;
    size_t row_bytes = (size_t(K) * size_t(BITS)) >> 3;

    if (sg_id == act_sgs) {
        // Compute 1-row `shared_expert_gate[1, D]` dot product -> `gate_out[0]`.
        float acc = 0.0f;
        for (uint kb = 0; kb < K; kb += 256) {
            uint ki = kb + lane * 8;
            if (ki < K) {
                const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x + ki);
                bfloat4 x0 = xp[0]; bfloat4 x1 = xp[1];
                float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
                float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
                float x_sum = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);
                float wv[8];
                moe_load_8<BITS>(sg_w, ki, wv);
                float dot = fma(wv[0], xv0, fma(wv[1], xv1, fma(wv[2], xv2,
                            fma(wv[3], xv3, fma(wv[4], xv4, fma(wv[5], xv5,
                            fma(wv[6], xv6, wv[7] * xv7)))))));
                uint gi = ki / p.g_sg;
                acc = fma(dot, float(sg_s[gi]), fma(x_sum, float(sg_b[gi]), acc));
            }
        }
        float res = simd_sum(acc);
        if (lane == 0) {
            gate_out[0] = bfloat(res);
        }
        return;
    }

    uint row0 = sg_id * NR;
    uint n_groups = K / p.g_gu;
    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    for (uint kb = 0; kb < K; kb += 256) {
        uint ki = kb + lane * 8;
        if (ki < K) {
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x + ki);
            bfloat4 x0 = xp[0]; bfloat4 x1 = xp[1];
            float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
            float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
            float x_sum = (xv0 + xv1) + (xv2 + xv3) + (xv4 + xv5) + (xv6 + xv7);
            uint gi = ki / p.g_gu;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                uint gr = min(row0 + r, p.I - 1);
                uint ur = p.I + gr;
                float wg[8], wu[8];
                moe_load_8<BITS>(gu_w + size_t(gr) * row_bytes, ki, wg);
                moe_load_8<BITS>(gu_w + size_t(ur) * row_bytes, ki, wu);
                float dg = fma(wg[0], xv0, fma(wg[1], xv1, fma(wg[2], xv2,
                           fma(wg[3], xv3, fma(wg[4], xv4, fma(wg[5], xv5,
                           fma(wg[6], xv6, wg[7] * xv7)))))));
                float du = fma(wu[0], xv0, fma(wu[1], xv1, fma(wu[2], xv2,
                           fma(wu[3], xv3, fma(wu[4], xv4, fma(wu[5], xv5,
                           fma(wu[6], xv6, wu[7] * xv7)))))));
                g_acc[r] = fma(dg, float(gu_s[size_t(gr) * size_t(n_groups) + gi]),
                               fma(x_sum, float(gu_b[size_t(gr) * size_t(n_groups) + gi]), g_acc[r]));
                u_acc[r] = fma(du, float(gu_s[size_t(ur) * size_t(n_groups) + gi]),
                               fma(x_sum, float(gu_b[size_t(ur) * size_t(n_groups) + gi]), u_acc[r]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float gv = simd_sum(g_acc[r]);
        float uv = simd_sum(u_acc[r]);
        if (lane == 0 && (row0 + r) < p.I) {
            act_out[row0 + r] = bfloat((gv / (1.0f + exp(-gv))) * uv);
        }
    }
}

#define DEFINE_MOE_SHARED_FUSED(BITS)                                               \
    kernel void moe_shared_gate_up_swiglu_qmv_##BITS##b(                            \
        const device bfloat* x [[buffer(0)]],                                       \
        const device uchar* gu_w [[buffer(1)]],                                     \
        const device bfloat* gu_s [[buffer(2)]],                                    \
        const device bfloat* gu_b [[buffer(3)]],                                    \
        const device uchar* sg_w [[buffer(4)]],                                     \
        const device bfloat* sg_s [[buffer(5)]],                                    \
        const device bfloat* sg_b [[buffer(6)]],                                    \
        device bfloat* act_out [[buffer(7)]],                                       \
        device bfloat* gate_out [[buffer(8)]],                                      \
        constant SharedFusedParams& p [[buffer(9)]],                                \
        uint lane [[thread_index_in_simdgroup]],                                    \
        uint2 gid [[thread_position_in_grid]]                                       \
    ) {                                                                             \
        moe_shared_fused_qmv_impl<BITS>(                                            \
            x, gu_w, gu_s, gu_b, sg_w, sg_s, sg_b, act_out, gate_out, p, lane, gid.y); \
    }

DEFINE_MOE_SHARED_FUSED(8)
DEFINE_MOE_SHARED_FUSED(6)
DEFINE_MOE_SHARED_FUSED(4)

// ---------------------------------------------------------------------------
// 5. Expert-Grouped Sorted Apple M5 NAX MoE Prefill Kernels (`S >= 8`, up to `S = 512`!)
//    Grid (threadgroups):
//      - `moe_grouped_gate_up_swiglu_4b`: (ceil(I / 64), 1, E), TG: (32, 4, 1)
//      - `moe_grouped_down_4b`:           (ceil(D / 64), 1, E), TG: (32, 4, 1)
//    Tile: TM = 32 (up to 32 tokens/expert in ONE weight pass!), BN = 64, BK = 64 (= G = 64!).
//    - 2 threads/row read 32 contiguous bytes = 1 full 64-weight group (1 scale/bias load/group!)
//    - 2x2 simdgroups each own 16x32 NAX tile (`13.8 KiB` SRAM -> 2 TGs/core occupancy)
//    - 4x NAX `matmul2d<16, 32, 16>` ops per barrier + fused in-register SwiGLU & direct scatter!
//    - Portable Metal 3.2 fallback (`#else`) loops 16 rows per simdgroup over `As[32][72]`.
// ---------------------------------------------------------------------------

constant constexpr uint MOE_NAX_TM = 32;
constant constexpr uint MOE_NAX_BN = 64;
constant constexpr uint MOE_NAX_BK = 64;
constant constexpr uint MOE_NAX_STRIDE = MOE_NAX_BK + 8; // 72 bf16 (bank-conflict free)

kernel void moe_bucket_sort_native(
    const device int* top_idx [[buffer(0)]],       // [S * top_k]
    device uint* expert_offsets [[buffer(1)]],     // [E + 1]
    device uint* sorted_slots [[buffer(2)]],       // [S * top_k]
    constant MoeParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup uint offsets[256];
    threadgroup atomic_uint cursors[256];

    if (tid < 256) {
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = p.S * p.top_k;
    for (uint i = tid; i < total; i += 256) {
        uint e = uint(top_idx[i]);
        if (e < p.E) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint acc = 0u;
        uint num_active = 0u;
        for (uint e = 0; e < p.E; ++e) {
            offsets[e] = acc;
            expert_offsets[e] = acc;
            atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            if (c > 0u) {
                expert_offsets[p.E + 2u + num_active] = e;
                ++num_active;
            }
            acc += c;
        }
        expert_offsets[p.E] = acc;
        expert_offsets[p.E + 1u] = num_active;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256) {
        uint e = uint(top_idx[i]);
        if (e < p.E) {
            uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = i;
        }
    }
}

// ---------------------------------------------------------------------------
// 1c. Single-Threadgroup Fused Top-K Softmax + Expert Bucket Sort (`clade:RES-236` P1-4)
//     Supports `S <= 8`, `E <= 256`, `top_k <= 16` in ONE 256-thread TG (8 simdgroups = up to
//     8 tokens in parallel), eliminating 40 separate `moe_bucket_sort_native` dispatches and 40
//     full-GPU barriers per MTP verify cycle across M1-M5+ (Metal 2.4 / 3.2 / 4.0 / 4.1).
//     Grid: (1, 1, 1) threadgroups, Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

kernel void moe_topk8_bucket_sort_native(
    const device float* logits [[buffer(0)]],      // [S, E]
    device int* top_idx [[buffer(1)]],             // [S * top_k]
    device float* top_weights [[buffer(2)]],       // [S * top_k]
    device uint* expert_offsets [[buffer(3)]],     // [E + 2 + E]
    device uint* sorted_slots [[buffer(4)]],       // [S * top_k]
    constant MoeParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint tg_top_idx[128]; // max S(8) * top_k(16) = 128

    if (tid < 256u) {
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < p.S) {
        const device float* row = logits + size_t(sg) * size_t(p.E);
        uint elems = p.E / 32u;
        float vals[8];
        for (uint i = 0; i < elems; ++i) {
            vals[i] = row[lane + i * 32u];
        }

        int picked_idx[16];
        float picked_val[16];
        for (uint k = 0; k < p.top_k; ++k) {
            float local_max = -INFINITY;
            uint local_pos = 0;
            for (uint i = 0; i < elems; ++i) {
                if (vals[i] > local_max) {
                    local_max = vals[i];
                    local_pos = i;
                }
            }
            float global_max = simd_max(local_max);
            uint cand = (local_max == global_max) ? (lane + local_pos * 32u) : p.E;
            uint winner = simd_min(cand);
            picked_idx[k] = int(winner);
            picked_val[k] = global_max;
            if (cand == winner) {
                vals[local_pos] = -INFINITY;
            }
        }

        if (lane == 0) {
            float m = picked_val[0];
            float sum_exp = 0.0f;
            float exps[16];
            for (uint k = 0; k < p.top_k; ++k) {
                float ev = exp(picked_val[k] - m);
                exps[k] = ev;
                sum_exp += ev;
            }
            float inv_sum = 1.0f / sum_exp;
            uint base = sg * p.top_k;
            device int* oi = top_idx + size_t(base);
            device float* ow = top_weights + size_t(base);
            for (uint k = 0; k < p.top_k; ++k) {
                int eid = picked_idx[k];
                oi[k] = eid;
                ow[k] = exps[k] * inv_sum;
                tg_top_idx[base + k] = uint(eid);
                if (uint(eid) < p.E) {
                    atomic_fetch_add_explicit(&counts[uint(eid)], 1u, memory_order_relaxed);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint acc = 0u;
        uint num_active = 0u;
        for (uint e = 0; e < p.E; ++e) {
            expert_offsets[e] = acc;
            atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            if (c > 0u) {
                expert_offsets[p.E + 2u + num_active] = e;
                ++num_active;
            }
            acc += c;
        }
        expert_offsets[p.E] = acc;
        expert_offsets[p.E + 1u] = num_active;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = p.S * p.top_k;
    for (uint i = tid; i < total; i += 256u) {
        uint e = tg_top_idx[i];
        if (e < p.E) {
            uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = i;
        }
    }
}

// Helper: cooperatively dequantize `B[64, 64]` (4-bit g64) into `Bs[64 * 72]` using 128 threads.
// 2 threads per row (`b_row = tid >> 1`, `b_half = tid & 1`): each thread reads 16 contiguous bytes
// (`uint4` = 32 weights) -> 32 contiguous bytes/row = 1 full quantization group, 1 scale/bias load!
inline void load_b_tile_64x64_4b(
    const device uchar* w_base,
    const device bfloat* s_base,
    const device bfloat* b_base,
    uint n_block,
    uint n_limit,
    uint k_base,
    uint k_limit,
    uint n_groups,
    uint g_size,
    size_t row_bytes,
    uint tid,
    threadgroup bfloat* Bs
) {
    uint b_row = tid >> 1;           // 0..63
    uint b_col0 = (tid & 1) * 32;    // 0 or 32
    uint gn = n_block + b_row;
    threadgroup bfloat4* dst4 =
        reinterpret_cast<threadgroup bfloat4*>(Bs + b_row * MOE_NAX_STRIDE + b_col0);
    if (gn < n_limit && (k_base + b_col0) < k_limit) {
        const device uchar* wr = w_base + size_t(gn) * row_bytes + ((k_base + b_col0) >> 1);
        uint g_idx = (k_base + b_col0) / g_size;
        float sc = float(s_base[size_t(gn) * size_t(n_groups) + g_idx]);
        float bi = float(b_base[size_t(gn) * size_t(n_groups) + g_idx]);
        uint4 packed4 = *reinterpret_cast<const device uint4*>(wr);
        uint words[4] = {packed4.x, packed4.y, packed4.z, packed4.w};
        #pragma clang loop unroll(full)
        for (uint ch = 0; ch < 4; ++ch) {
            float q[8];
            unpack_8_u4(words[ch], q);
            dst4[ch * 2] = bfloat4(
                bfloat(fma(q[0], sc, bi)),
                bfloat(fma(q[1], sc, bi)),
                bfloat(fma(q[2], sc, bi)),
                bfloat(fma(q[3], sc, bi))
            );
            dst4[ch * 2 + 1] = bfloat4(
                bfloat(fma(q[4], sc, bi)),
                bfloat(fma(q[5], sc, bi)),
                bfloat(fma(q[6], sc, bi)),
                bfloat(fma(q[7], sc, bi))
            );
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint ch = 0; ch < 8; ++ch) {
            dst4[ch] = bfloat4(bfloat(0.0f));
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310 && __METAL_VERSION__ < 400
// Metal 3.1/3.2 (Apple7/Apple8/Apple9 M1-M4): native hardware `simdgroup_half8x8` (~1.5x faster
// than `simdgroup_bfloat8x8` on M1-M4) with FP32 `simdgroup_float8x8` accumulation. 4-bit
// dequantized weights are bounded well within FP16 normal range (`clade:DES-566`).
inline void load_b_tile_64x64_4b_f16(
    const device uchar* w_base,
    const device bfloat* s_base,
    const device bfloat* b_base,
    uint n_block,
    uint n_limit,
    uint k_base,
    uint k_limit,
    uint n_groups,
    uint g_size,
    size_t row_bytes,
    uint tid,
    threadgroup half* Bs
) {
    uint b_row = tid >> 1;
    uint b_col0 = (tid & 1) * 32;
    uint gn = n_block + b_row;
    threadgroup half4* dst4 =
        reinterpret_cast<threadgroup half4*>(Bs + b_row * MOE_NAX_STRIDE + b_col0);
    if (gn < n_limit && (k_base + b_col0) < k_limit) {
        const device uchar* wr = w_base + size_t(gn) * row_bytes + ((k_base + b_col0) >> 1);
        uint g_idx = (k_base + b_col0) / g_size;
        float sc = float(s_base[size_t(gn) * size_t(n_groups) + g_idx]);
        float bi = float(b_base[size_t(gn) * size_t(n_groups) + g_idx]);
        uint4 packed4 = *reinterpret_cast<const device uint4*>(wr);
        uint words[4] = {packed4.x, packed4.y, packed4.z, packed4.w};
        #pragma clang loop unroll(full)
        for (uint ch = 0; ch < 4; ++ch) {
            uint w = words[ch];
            float4 lo = float4(
                float(w & 0xFu),
                float((w >> 4) & 0xFu),
                float((w >> 8) & 0xFu),
                float((w >> 12) & 0xFu)
            );
            float4 hi = float4(
                float((w >> 16) & 0xFu),
                float((w >> 20) & 0xFu),
                float((w >> 24) & 0xFu),
                float((w >> 28) & 0xFu)
            );
            dst4[ch * 2] = half4(clamp(fma(lo, sc, bi), -65000.0f, 65000.0f));
            dst4[ch * 2 + 1] = half4(clamp(fma(hi, sc, bi), -65000.0f, 65000.0f));
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint ch = 0; ch < 8; ++ch) {
            dst4[ch] = half4(half(0.0h));
        }
    }
}
#endif

kernel void moe_grouped_gate_up_swiglu_4b(
    const device bfloat* x [[buffer(0)]],              // [S, D]
    const device uint* expert_offsets [[buffer(1)]],   // [E + 1]
    const device uint* sorted_slots [[buffer(2)]],     // [S * top_k]
    const device uchar* gate_w [[buffer(3)]],
    const device bfloat* gate_s [[buffer(4)]],
    const device bfloat* gate_b [[buffer(5)]],
    const device uchar* up_w [[buffer(6)]],
    const device bfloat* up_s [[buffer(7)]],
    const device bfloat* up_b [[buffer(8)]],
    device bfloat* inter_out [[buffer(9)]],            // [S * top_k, I]
    constant MoeParams& p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 num_tgs [[threadgroups_per_grid]]
) {
    uint num_active = expert_offsets[p.E + 1u];
    if (tgid.z >= num_active) {
        return;
    }
    uint expert = expert_offsets[p.E + 2u + tgid.z];
    if (expert >= p.E) {
        return;
    }
    uint start = expert_offsets[expert];
    uint end = expert_offsets[expert + 1];
    uint first_m0 = start + tgid.y * MOE_NAX_TM;
    if (first_m0 >= end) {
        return;
    }

    uint n_block = tgid.x * MOE_NAX_BN;
    uint tid = sg_idx * 32 + lane; // 0..127
    uint sg_m = (sg_idx >> 1) * 16; // 0 or 16
    uint sg_n = (sg_idx & 1) * 32;  // 0 or 32
    uint K = p.D;
    uint G = p.G;
    uint g_shift = ctz(G);
    uint n_groups = K >> g_shift;
    size_t row_bytes = size_t(K) >> 1;
    size_t expert_w_off = size_t(expert) * size_t(p.I) * row_bytes;
    size_t expert_sb_off = size_t(expert) * size_t(p.I) * size_t(n_groups);

    const device uchar* gw_base = gate_w + expert_w_off;
    const device bfloat* gs_base = gate_s + expert_sb_off;
    const device bfloat* gb_base = gate_b + expert_sb_off;
    const device uchar* uw_base = up_w + expert_w_off;
    const device bfloat* us_base = up_s + expert_sb_off;
    const device bfloat* ub_base = up_b + expert_sb_off;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310 && __METAL_VERSION__ < 400
    alignas(16) threadgroup half As[MOE_NAX_TM * MOE_NAX_STRIDE];
    alignas(16) threadgroup half Bs[MOE_NAX_BN * MOE_NAX_STRIDE];
#else
    alignas(16) threadgroup bfloat As[MOE_NAX_TM * MOE_NAX_STRIDE];
    alignas(16) threadgroup bfloat Bs[MOE_NAX_BN * MOE_NAX_STRIDE];
#endif
    threadgroup uint tok_ids[MOE_NAX_TM];
    threadgroup uint slot_ids[MOE_NAX_TM];

#if __METAL_VERSION__ >= 400
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16,
        false, // transpose_left
        true,  // transpose_right: B is [32, 16] row-major (N x K)
        true,  // relaxed_precision
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm_op;
#endif

    for (uint m0 = first_m0; m0 < end; m0 += num_tgs.y * MOE_NAX_TM) {
        uint cnt = min(MOE_NAX_TM, end - m0);
        if (tid < cnt) {
            uint slot = sorted_slots[m0 + tid];
            slot_ids[tid] = slot;
            tok_ids[tid] = slot / p.top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool sg_active = (sg_m < cnt);

#if __METAL_VERSION__ >= 400
        auto cg = mm_op.get_destination_cooperative_tensor<TgBf16Tensor, TgBf16Tensor, float>();
        auto cu = mm_op.get_destination_cooperative_tensor<TgBf16Tensor, TgBf16Tensor, float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cg.get_capacity(); ++i) {
            if (cg.is_valid_element(i)) {
                cg[i] = 0.0f;
                cu[i] = 0.0f;
            }
        }
#elif defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
        simdgroup_float8x8 cg_sg[2][4];
        simdgroup_float8x8 cu_sg[2][4];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                cg_sg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                cu_sg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
#else
        float g_fb[16];
        float u_fb[16];
        for (uint t = 0; t < 16; ++t) {
            g_fb[t] = 0.0f;
            u_fb[t] = 0.0f;
        }
#endif

        for (uint k_base = 0; k_base < K; k_base += MOE_NAX_BK) {
            // 1. Cooperatively load A[32, 64] (128 threads -> 4 threads/row -> 16 elems/thread!).
            {
                uint a_row = tid >> 2;          // 0..31
                uint a_col4 = (tid & 3) * 4;    // 0, 4, 8, 12
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310 && __METAL_VERSION__ < 400
                threadgroup half4* dst4 =
                    reinterpret_cast<threadgroup half4*>(As + a_row * MOE_NAX_STRIDE);
                if (a_row < cnt) {
                    const device bfloat4* src4 = reinterpret_cast<const device bfloat4*>(
                        x + size_t(tok_ids[a_row]) * size_t(K) + k_base
                    );
                    dst4[a_col4 + 0] = half4(clamp(float4(src4[a_col4 + 0]), -65000.0f, 65000.0f));
                    dst4[a_col4 + 1] = half4(clamp(float4(src4[a_col4 + 1]), -65000.0f, 65000.0f));
                    dst4[a_col4 + 2] = half4(clamp(float4(src4[a_col4 + 2]), -65000.0f, 65000.0f));
                    dst4[a_col4 + 3] = half4(clamp(float4(src4[a_col4 + 3]), -65000.0f, 65000.0f));
                } else {
                    dst4[a_col4 + 0] = half4(half(0.0h));
                    dst4[a_col4 + 1] = half4(half(0.0h));
                    dst4[a_col4 + 2] = half4(half(0.0h));
                    dst4[a_col4 + 3] = half4(half(0.0h));
                }
#else
                threadgroup bfloat4* dst4 =
                    reinterpret_cast<threadgroup bfloat4*>(As + a_row * MOE_NAX_STRIDE);
                if (a_row < cnt) {
                    const device bfloat4* src4 = reinterpret_cast<const device bfloat4*>(
                        x + size_t(tok_ids[a_row]) * size_t(K) + k_base
                    );
                    dst4[a_col4 + 0] = src4[a_col4 + 0];
                    dst4[a_col4 + 1] = src4[a_col4 + 1];
                    dst4[a_col4 + 2] = src4[a_col4 + 2];
                    dst4[a_col4 + 3] = src4[a_col4 + 3];
                } else {
                    dst4[a_col4 + 0] = bfloat4(bfloat(0.0f));
                    dst4[a_col4 + 1] = bfloat4(bfloat(0.0f));
                    dst4[a_col4 + 2] = bfloat4(bfloat(0.0f));
                    dst4[a_col4 + 3] = bfloat4(bfloat(0.0f));
                }
#endif
            }

            // 2. Dequantize `gate_w[64, 64]` into `Bs` -> run matrix tile `cg += As @ Bs^T`.
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310 && __METAL_VERSION__ < 400
            load_b_tile_64x64_4b_f16(
                gw_base, gs_base, gb_base, n_block, p.I, k_base, K, n_groups, G, row_bytes, tid, Bs
            );
#else
            load_b_tile_64x64_4b(
                gw_base, gs_base, gb_base, n_block, p.I, k_base, K, n_groups, G, row_bytes, tid, Bs
            );
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
#if __METAL_VERSION__ >= 400
                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < MOE_NAX_BK; kk += 16) {
                    auto a_sub = TgBf16Tensor(
                        As + sg_m * MOE_NAX_STRIDE + kk,
                        dextents<int, 2>(16, 16),
                        array<int, 2>{1, int(MOE_NAX_STRIDE)}
                    );
                    auto b_sub = TgBf16Tensor(
                        Bs + sg_n * MOE_NAX_STRIDE + kk,
                        dextents<int, 2>(16, 32),
                        array<int, 2>{1, int(MOE_NAX_STRIDE)}
                    );
                    mm_op.run(a_sub, b_sub, cg);
                }
#elif defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < MOE_NAX_BK; kk += 8u) {
                    simdgroup_half8x8 a0, a1;
                    simdgroup_load(a0, As + (sg_m + 0u) * MOE_NAX_STRIDE + kk, MOE_NAX_STRIDE);
                    simdgroup_load(a1, As + (sg_m + 8u) * MOE_NAX_STRIDE + kk, MOE_NAX_STRIDE);
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_half8x8 bj;
                        simdgroup_load(
                            bj,
                            Bs + (sg_n + j * 8u) * MOE_NAX_STRIDE + kk,
                            MOE_NAX_STRIDE,
                            ulong2(0, 0),
                            true
                        );
                        simdgroup_multiply_accumulate(cg_sg[0][j], a0, bj, cg_sg[0][j]);
                        simdgroup_multiply_accumulate(cg_sg[1][j], a1, bj, cg_sg[1][j]);
                    }
                }
#else
                uint bn_local = sg_n + lane;
                const threadgroup bfloat* br_g = Bs + bn_local * MOE_NAX_STRIDE;
                uint m_cnt = min(16u, cnt - sg_m);
                for (uint t = 0; t < m_cnt; ++t) {
                    const threadgroup bfloat* ar = As + (sg_m + t) * MOE_NAX_STRIDE;
                    float s = g_fb[t];
                    for (uint kk = 0; kk < MOE_NAX_BK; ++kk) {
                        s = fma(float(ar[kk]), float(br_g[kk]), s);
                    }
                    g_fb[t] = s;
                }
#endif
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Reuse `Bs` to dequantize `up_w[64, 64]` -> run matrix tile `cu += As @ Bs^T`.
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310 && __METAL_VERSION__ < 400
            load_b_tile_64x64_4b_f16(
                uw_base, us_base, ub_base, n_block, p.I, k_base, K, n_groups, G, row_bytes, tid, Bs
            );
#else
            load_b_tile_64x64_4b(
                uw_base, us_base, ub_base, n_block, p.I, k_base, K, n_groups, G, row_bytes, tid, Bs
            );
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
#if __METAL_VERSION__ >= 400
                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < MOE_NAX_BK; kk += 16) {
                    auto a_sub = TgBf16Tensor(
                        As + sg_m * MOE_NAX_STRIDE + kk,
                        dextents<int, 2>(16, 16),
                        array<int, 2>{1, int(MOE_NAX_STRIDE)}
                    );
                    auto b_sub = TgBf16Tensor(
                        Bs + sg_n * MOE_NAX_STRIDE + kk,
                        dextents<int, 2>(16, 32),
                        array<int, 2>{1, int(MOE_NAX_STRIDE)}
                    );
                    mm_op.run(a_sub, b_sub, cu);
                }
#elif defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < MOE_NAX_BK; kk += 8u) {
                    simdgroup_half8x8 a0, a1;
                    simdgroup_load(a0, As + (sg_m + 0u) * MOE_NAX_STRIDE + kk, MOE_NAX_STRIDE);
                    simdgroup_load(a1, As + (sg_m + 8u) * MOE_NAX_STRIDE + kk, MOE_NAX_STRIDE);
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_half8x8 bj;
                        simdgroup_load(
                            bj,
                            Bs + (sg_n + j * 8u) * MOE_NAX_STRIDE + kk,
                            MOE_NAX_STRIDE,
                            ulong2(0, 0),
                            true
                        );
                        simdgroup_multiply_accumulate(cu_sg[0][j], a0, bj, cu_sg[0][j]);
                        simdgroup_multiply_accumulate(cu_sg[1][j], a1, bj, cu_sg[1][j]);
                    }
                }
#else
                uint bn_local = sg_n + lane;
                const threadgroup bfloat* br_u = Bs + bn_local * MOE_NAX_STRIDE;
                uint m_cnt = min(16u, cnt - sg_m);
                for (uint t = 0; t < m_cnt; ++t) {
                    const threadgroup bfloat* ar = As + (sg_m + t) * MOE_NAX_STRIDE;
                    float s = u_fb[t];
                    for (uint kk = 0; kk < MOE_NAX_BK; ++kk) {
                        s = fma(float(ar[kk]), float(br_u[kk]), s);
                    }
                    u_fb[t] = s;
                }
#endif
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 4. Fused in-register SwiGLU + direct scatter to `inter_out[slot_ids[t], col]`!
        if (sg_active) {
#if __METAL_VERSION__ >= 400
            #pragma clang loop unroll(full)
            for (int i = 0; i < cg.get_capacity(); ++i) {
                if (cg.is_valid_element(i)) {
                    auto coord = cg.get_multidimensional_index(i);
                    uint col = n_block + sg_n + uint(coord[0]);
                    uint t = sg_m + uint(coord[1]);
                    if (t < cnt && col < p.I) {
                        float gv = cg[i];
                        float uv = cu[i];
                        inter_out[size_t(slot_ids[t]) * size_t(p.I) + col] =
                            bfloat((gv / (1.0f + exp(-gv))) * uv);
                    }
                }
            }
#elif defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
            threadgroup float* my_g = reinterpret_cast<threadgroup float*>(Bs) + sg_idx * 128u;
            threadgroup float* my_u = my_g + 64u;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                uint t_base = sg_m + i * 8u;
                if (t_base >= cnt) {
                    continue;
                }
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint c_base = n_block + sg_n + j * 8u;
                    if (c_base >= p.I) {
                        continue;
                    }
                    simdgroup_store(cg_sg[i][j], my_g, 8u);
                    simdgroup_store(cu_sg[i][j], my_u, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    uint r0 = lane >> 3;
                    uint c0 = lane & 7u;
                    uint col = c_base + c0;
                    if (col < p.I) {
                        uint t0 = t_base + r0;
                        if (t0 < cnt) {
                            float gv = my_g[lane];
                            inter_out[size_t(slot_ids[t0]) * size_t(p.I) + col] =
                                bfloat((gv / (1.0f + exp(-gv))) * my_u[lane]);
                        }
                        uint t1 = t_base + r0 + 4u;
                        if (t1 < cnt) {
                            float gv = my_g[lane + 32u];
                            inter_out[size_t(slot_ids[t1]) * size_t(p.I) + col] =
                                bfloat((gv / (1.0f + exp(-gv))) * my_u[lane + 32u]);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
#else
            uint col = n_block + sg_n + lane;
            uint m_cnt = min(16u, cnt - sg_m);
            if (col < p.I) {
                for (uint t = 0; t < m_cnt; ++t) {
                    float gv = g_fb[t];
                    inter_out[size_t(slot_ids[sg_m + t]) * size_t(p.I) + col] =
                        bfloat((gv / (1.0f + exp(-gv))) * u_fb[t]);
                }
            }
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void moe_grouped_down_4b(
    const device bfloat* inter [[buffer(0)]],          // [S * top_k, I]
    const device uint* expert_offsets [[buffer(1)]],   // [E + 1]
    const device uint* sorted_slots [[buffer(2)]],     // [S * top_k]
    const device float* top_weights [[buffer(3)]],     // [S * top_k]
    const device uchar* down_w [[buffer(4)]],
    const device bfloat* down_s [[buffer(5)]],
    const device bfloat* down_b [[buffer(6)]],
    device bfloat* expert_out [[buffer(7)]],           // [S * top_k, D]
    constant MoeParams& p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 num_tgs [[threadgroups_per_grid]]
) {
    uint num_active = expert_offsets[p.E + 1u];
    if (tgid.z >= num_active) {
        return;
    }
    uint expert = expert_offsets[p.E + 2u + tgid.z];
    if (expert >= p.E) {
        return;
    }
    uint start = expert_offsets[expert];
    uint end = expert_offsets[expert + 1];
    uint first_m0 = start + tgid.y * MOE_NAX_TM;
    if (first_m0 >= end) {
        return;
    }

    uint n_block = tgid.x * MOE_NAX_BN;
    uint tid = sg_idx * 32 + lane;
    uint sg_m = (sg_idx >> 1) * 16; // 0 or 16
    uint sg_n = (sg_idx & 1) * 32;  // 0 or 32
    uint K = p.I;
    uint G = p.G;
    uint g_shift = ctz(G);
    uint n_groups = K >> g_shift;
    size_t row_bytes = size_t(K) >> 1;
    size_t expert_w_off = size_t(expert) * size_t(p.D) * row_bytes;
    size_t expert_sb_off = size_t(expert) * size_t(p.D) * size_t(n_groups);

    const device uchar* dw_base = down_w + expert_w_off;
    const device bfloat* ds_base = down_s + expert_sb_off;
    const device bfloat* db_base = down_b + expert_sb_off;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310 && __METAL_VERSION__ < 400
    alignas(16) threadgroup half As[MOE_NAX_TM * MOE_NAX_STRIDE];
    alignas(16) threadgroup half Bs[MOE_NAX_BN * MOE_NAX_STRIDE];
#else
    alignas(16) threadgroup bfloat As[MOE_NAX_TM * MOE_NAX_STRIDE];
    alignas(16) threadgroup bfloat Bs[MOE_NAX_BN * MOE_NAX_STRIDE];
#endif
    threadgroup uint slot_ids[MOE_NAX_TM];
    threadgroup float slot_w[MOE_NAX_TM];

#if __METAL_VERSION__ >= 400
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16,
        false,
        true,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm_op;
#endif

    for (uint m0 = first_m0; m0 < end; m0 += num_tgs.y * MOE_NAX_TM) {
        uint cnt = min(MOE_NAX_TM, end - m0);
        if (tid < cnt) {
            uint slot = sorted_slots[m0 + tid];
            slot_ids[tid] = slot;
            slot_w[tid] = top_weights[slot];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool sg_active = (sg_m < cnt);

#if __METAL_VERSION__ >= 400
        auto cd = mm_op.get_destination_cooperative_tensor<TgBf16Tensor, TgBf16Tensor, float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cd.get_capacity(); ++i) {
            if (cd.is_valid_element(i)) {
                cd[i] = 0.0f;
            }
        }
#elif defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
        simdgroup_float8x8 cd_sg[2][4];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                cd_sg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
#else
        float d_fb[16];
        for (uint t = 0; t < 16; ++t) {
            d_fb[t] = 0.0f;
        }
#endif

        for (uint k_base = 0; k_base < K; k_base += MOE_NAX_BK) {
            {
                uint a_row = tid >> 2;
                uint a_col4 = (tid & 3) * 4;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310 && __METAL_VERSION__ < 400
                threadgroup half4* dst4 =
                    reinterpret_cast<threadgroup half4*>(As + a_row * MOE_NAX_STRIDE);
                if (a_row < cnt) {
                    const device bfloat4* src4 = reinterpret_cast<const device bfloat4*>(
                        inter + size_t(slot_ids[a_row]) * size_t(K) + k_base
                    );
                    dst4[a_col4 + 0] = half4(clamp(float4(src4[a_col4 + 0]), -65000.0f, 65000.0f));
                    dst4[a_col4 + 1] = half4(clamp(float4(src4[a_col4 + 1]), -65000.0f, 65000.0f));
                    dst4[a_col4 + 2] = half4(clamp(float4(src4[a_col4 + 2]), -65000.0f, 65000.0f));
                    dst4[a_col4 + 3] = half4(clamp(float4(src4[a_col4 + 3]), -65000.0f, 65000.0f));
                } else {
                    dst4[a_col4 + 0] = half4(half(0.0h));
                    dst4[a_col4 + 1] = half4(half(0.0h));
                    dst4[a_col4 + 2] = half4(half(0.0h));
                    dst4[a_col4 + 3] = half4(half(0.0h));
                }
#else
                threadgroup bfloat4* dst4 =
                    reinterpret_cast<threadgroup bfloat4*>(As + a_row * MOE_NAX_STRIDE);
                if (a_row < cnt) {
                    const device bfloat4* src4 = reinterpret_cast<const device bfloat4*>(
                        inter + size_t(slot_ids[a_row]) * size_t(K) + k_base
                    );
                    dst4[a_col4 + 0] = src4[a_col4 + 0];
                    dst4[a_col4 + 1] = src4[a_col4 + 1];
                    dst4[a_col4 + 2] = src4[a_col4 + 2];
                    dst4[a_col4 + 3] = src4[a_col4 + 3];
                } else {
                    dst4[a_col4 + 0] = bfloat4(bfloat(0.0f));
                    dst4[a_col4 + 1] = bfloat4(bfloat(0.0f));
                    dst4[a_col4 + 2] = bfloat4(bfloat(0.0f));
                    dst4[a_col4 + 3] = bfloat4(bfloat(0.0f));
                }
#endif
            }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310 && __METAL_VERSION__ < 400
            load_b_tile_64x64_4b_f16(
                dw_base, ds_base, db_base, n_block, p.D, k_base, K, n_groups, G, row_bytes, tid, Bs
            );
#else
            load_b_tile_64x64_4b(
                dw_base, ds_base, db_base, n_block, p.D, k_base, K, n_groups, G, row_bytes, tid, Bs
            );
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_active) {
#if __METAL_VERSION__ >= 400
                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < MOE_NAX_BK; kk += 16) {
                    auto a_sub = TgBf16Tensor(
                        As + sg_m * MOE_NAX_STRIDE + kk,
                        dextents<int, 2>(16, 16),
                        array<int, 2>{1, int(MOE_NAX_STRIDE)}
                    );
                    auto b_sub = TgBf16Tensor(
                        Bs + sg_n * MOE_NAX_STRIDE + kk,
                        dextents<int, 2>(16, 32),
                        array<int, 2>{1, int(MOE_NAX_STRIDE)}
                    );
                    mm_op.run(a_sub, b_sub, cd);
                }
#elif defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < MOE_NAX_BK; kk += 8u) {
                    simdgroup_half8x8 a0, a1;
                    simdgroup_load(a0, As + (sg_m + 0u) * MOE_NAX_STRIDE + kk, MOE_NAX_STRIDE);
                    simdgroup_load(a1, As + (sg_m + 8u) * MOE_NAX_STRIDE + kk, MOE_NAX_STRIDE);
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_half8x8 bj;
                        simdgroup_load(
                            bj,
                            Bs + (sg_n + j * 8u) * MOE_NAX_STRIDE + kk,
                            MOE_NAX_STRIDE,
                            ulong2(0, 0),
                            true
                        );
                        simdgroup_multiply_accumulate(cd_sg[0][j], a0, bj, cd_sg[0][j]);
                        simdgroup_multiply_accumulate(cd_sg[1][j], a1, bj, cd_sg[1][j]);
                    }
                }
#else
                uint bn_local = sg_n + lane;
                const threadgroup bfloat* br = Bs + bn_local * MOE_NAX_STRIDE;
                uint m_cnt = min(16u, cnt - sg_m);
                for (uint t = 0; t < m_cnt; ++t) {
                    const threadgroup bfloat* ar = As + (sg_m + t) * MOE_NAX_STRIDE;
                    float s = d_fb[t];
                    for (uint kk = 0; kk < MOE_NAX_BK; ++kk) {
                        s = fma(float(ar[kk]), float(br[kk]), s);
                    }
                    d_fb[t] = s;
                }
#endif
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_active) {
#if __METAL_VERSION__ >= 400
            #pragma clang loop unroll(full)
            for (int i = 0; i < cd.get_capacity(); ++i) {
                if (cd.is_valid_element(i)) {
                    auto coord = cd.get_multidimensional_index(i);
                    uint col = n_block + sg_n + uint(coord[0]);
                    uint t = sg_m + uint(coord[1]);
                    if (t < cnt && col < p.D) {
                        expert_out[size_t(slot_ids[t]) * size_t(p.D) + col] =
                            bfloat(cd[i] * slot_w[t]);
                    }
                }
            }
#elif defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
            threadgroup float* my_d = reinterpret_cast<threadgroup float*>(Bs) + sg_idx * 64u;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                uint t_base = sg_m + i * 8u;
                if (t_base >= cnt) {
                    continue;
                }
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    uint c_base = n_block + sg_n + j * 8u;
                    if (c_base >= p.D) {
                        continue;
                    }
                    simdgroup_store(cd_sg[i][j], my_d, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    uint r0 = lane >> 3;
                    uint c0 = lane & 7u;
                    uint col = c_base + c0;
                    if (col < p.D) {
                        uint t0 = t_base + r0;
                        if (t0 < cnt) {
                            expert_out[size_t(slot_ids[t0]) * size_t(p.D) + col] =
                                bfloat(my_d[lane] * slot_w[t0]);
                        }
                        uint t1 = t_base + r0 + 4u;
                        if (t1 < cnt) {
                            expert_out[size_t(slot_ids[t1]) * size_t(p.D) + col] =
                                bfloat(my_d[lane + 32u] * slot_w[t1]);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
#else
            uint col = n_block + sg_n + lane;
            uint m_cnt = min(16u, cnt - sg_m);
            if (col < p.D) {
                for (uint t = 0; t < m_cnt; ++t) {
                    expert_out[size_t(slot_ids[sg_m + t]) * size_t(p.D) + col] =
                        bfloat(d_fb[t] * slot_w[sg_m + t]);
                }
            }
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void moe_combine_shared_native(
    const device bfloat* expert_out [[buffer(0)]],        // [S * top_k, D]
    const device bfloat* shared_out [[buffer(1)]],        // [S, D]
    const device bfloat* shared_gate_logit [[buffer(2)]], // [S]
    device bfloat* out [[buffer(3)]],                     // [S, D]
    constant MoeParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d4 = p.D >> 2;
    uint i = gid.x;
    uint s = gid.y;
    if (i >= d4 || s >= p.S) {
        return;
    }

    float sg = 1.0f / (1.0f + exp(-float(shared_gate_logit[s])));
    const device bfloat4* sh4 =
        reinterpret_cast<const device bfloat4*>(shared_out + size_t(s) * size_t(p.D));
    float4 acc = float4(sh4[i]) * sg;

    size_t base_slot = size_t(s) * size_t(p.top_k);
    for (uint k = 0; k < p.top_k; ++k) {
        const device bfloat4* eo4 =
            reinterpret_cast<const device bfloat4*>(expert_out + (base_slot + k) * size_t(p.D));
        acc += float4(eo4[i]);
    }

    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(out + size_t(s) * size_t(p.D));
    dst4[i] = bfloat4(bfloat(acc.x), bfloat(acc.y), bfloat(acc.z), bfloat(acc.w));
}

// ---------------------------------------------------------------------------
// 6. Hardware Apple M5 NAX BF16 Router GEMM (`S >= 16` Prefill, `clade:RFC-69`)
//    Zero threadgroup SRAM, zero barriers! Directly executes `matmul2d<64, 64, 64>` over
//    `device bfloat x[S, D]` and `device bfloat gate_w[E, D]^T` -> `logits_out[S, E]` (FP32).
//    Cuts 40L router reads from 20.5 GB down to ~320 MiB per 512-token chunk!
//    Grid (threadgroups): (ceil(E / 64), ceil(S / 64), 1), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void moe_router_gemm_bf16_tiled(
    device bfloat* x [[buffer(0)]],
    device bfloat* gate_w [[buffer(1)]],
    device float* logits_out [[buffer(2)]],
    constant MoeParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_idx [[simdgroup_index_in_threadgroup]]
) {
    uint m_block = tgid.y * 64u;
    uint n_block = tgid.x * 64u;
    if (m_block >= p.S || n_block >= p.E) {
        return;
    }
    int m_rem = int(min(64u, p.S - m_block));
    int n_rem = int(min(64u, p.E - n_block));

#if __METAL_VERSION__ >= 400
    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, 64,
        false, // transpose_left
        true,  // transpose_right: gate_w is [E, D] row-major
        true,  // relaxed_precision
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> mm_op;
    auto c = mm_op.get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            c[i] = 0.0f;
        }
    }

    for (uint k_base = 0u; k_base < p.D; k_base += 64u) {
        auto a_sub = DevBf16Tensor(
            x + size_t(m_block) * size_t(p.D) + k_base,
            dextents<int, 2>(64, m_rem),
            array<int, 2>{1, int(p.D)}
        );
        auto b_sub = DevBf16Tensor(
            gate_w + size_t(n_block) * size_t(p.D) + k_base,
            dextents<int, 2>(64, n_rem),
            array<int, 2>{1, int(p.D)}
        );
        mm_op.run(a_sub, b_sub, c);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto coord = c.get_multidimensional_index(i);
            uint gn = n_block + uint(coord[0]);
            uint gm = m_block + uint(coord[1]);
            if (gm < p.S && gn < p.E) {
                logits_out[size_t(gm) * size_t(p.E) + gn] = c[i];
            }
        }
    }
#elif defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
    constexpr uint R_STRIDE = 72u;
    alignas(16) threadgroup bfloat As[64u * R_STRIDE];
    alignas(16) threadgroup bfloat Bs[64u * R_STRIDE];
    uint tid = sg_idx * 32u + lane;
    uint sg_m = (sg_idx >> 1) * 32u;
    uint sg_n = (sg_idx & 1u) * 32u;
    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    uint r_base = tid >> 4;        // 0..7
    uint c_off = (tid & 15u) << 2; // 0..60
    for (uint k_base = 0u; k_base < p.D; k_base += 64u) {
        #pragma clang loop unroll(full)
        for (uint step = 0u; step < 64u; step += 8u) {
            uint r = r_base + step;
            uint gm = m_block + r;
            threadgroup bfloat4* dst_a =
                reinterpret_cast<threadgroup bfloat4*>(As + r * R_STRIDE + c_off);
            if (gm < p.S && (k_base + c_off + 3u) < p.D) {
                *dst_a = *reinterpret_cast<const device bfloat4*>(
                    x + size_t(gm) * size_t(p.D) + k_base + c_off
                );
            } else {
                *dst_a = bfloat4(bfloat(0.0f));
            }
            uint gn = n_block + r;
            threadgroup bfloat4* dst_b =
                reinterpret_cast<threadgroup bfloat4*>(Bs + r * R_STRIDE + c_off);
            if (gn < p.E && (k_base + c_off + 3u) < p.D) {
                *dst_b = *reinterpret_cast<const device bfloat4*>(
                    gate_w + size_t(gn) * size_t(p.D) + k_base + c_off
                );
            } else {
                *dst_b = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_bfloat8x8 a_f[4];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_load(a_f[i], As + (sg_m + i * 8u) * R_STRIDE + kk, R_STRIDE);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_bfloat8x8 b_f;
                simdgroup_load(
                    b_f, Bs + (sg_n + j * 8u) * R_STRIDE + kk, R_STRIDE, ulong2(0, 0), true
                );
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) {
                    simdgroup_multiply_accumulate(acc[i][j], a_f[i], b_f, acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* my_tile = reinterpret_cast<threadgroup float*>(Bs) + sg_idx * 64u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint r_tile = m_block + sg_m + i * 8u;
        if (r_tile >= p.S) {
            continue;
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            uint c_tile = n_block + sg_n + j * 8u;
            if (c_tile >= p.E) {
                continue;
            }
            simdgroup_store(acc[i][j], my_tile, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint r0 = lane >> 3;
            uint c0 = lane & 7u;
            uint gn = c_tile + c0;
            if (gn < p.E) {
                if (r_tile + r0 < p.S) {
                    logits_out[size_t(r_tile + r0) * size_t(p.E) + gn] = my_tile[lane];
                }
                if (r_tile + r0 + 4u < p.S) {
                    logits_out[size_t(r_tile + r0 + 4u) * size_t(p.E) + gn] = my_tile[lane + 32u];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#else
    uint tid = sg_idx * 32u + lane;
    for (uint lm = tid >> 5; lm < uint(m_rem); lm += 4u) {
        uint gm = m_block + lm;
        for (uint ln = lane; ln < uint(n_rem); ln += 32u) {
            uint gn = n_block + ln;
            float s = 0.0f;
            for (uint k = 0u; k < p.D; ++k) {
                s = fma(float(x[size_t(gm) * size_t(p.D) + k]),
                        float(gate_w[size_t(gn) * size_t(p.D) + k]), s);
            }
            logits_out[size_t(gm) * size_t(p.E) + gn] = s;
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 6b. Tight-M Intra-TG 4-Way Split-K Metal 4 NAX BF16 Router GEMM (`5 <= S < 64`)
//     Reads `gate_w[256, 2048]` ONCE across all `S` tokens instead of `S` separate matvec reads
//     (`40 MiB` vs `640 MiB` at `S=16`!), with 16 TGs x 4 NAX simdgroups = 64 NAX units and
//     ZERO barriers inside the K loop!
//     Grid (threadgroups): (ceil(E / 16), ceil(S / 16), 1), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void moe_router_nax_bf16(
    device bfloat* x [[buffer(0)]],
    device bfloat* gate_w [[buffer(1)]],
    device float* logits_out [[buffer(2)]],
    constant MoeParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_idx [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 16u;
    constexpr uint BN = 16u;
    constexpr uint BK = 64u;

    uint m_block = tgid.y * BM;
    uint n_block = tgid.x * BN;
    if (m_block >= p.S || n_block >= p.E) {
        return;
    }
    int m_rem = int(min(BM, p.S - m_block));
    int n_rem = int(min(BN, p.E - n_block));
    uint tid = sg_idx * 32u + lane;

#if __METAL_VERSION__ >= 400
    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 16, 64,
        false, // transpose_left
        true,  // transpose_right: gate_w is [E, D] row-major
        true,  // relaxed_precision
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm_op;
    auto c = mm_op.get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            c[i] = 0.0f;
        }
    }

    for (uint k_base = sg_idx * BK; k_base < p.D; k_base += 4u * BK) {
        auto a_sub = DevBf16Tensor(
            x + size_t(m_block) * size_t(p.D) + k_base,
            dextents<int, 2>(64, m_rem),
            array<int, 2>{1, int(p.D)}
        );
        auto b_sub = DevBf16Tensor(
            gate_w + size_t(n_block) * size_t(p.D) + k_base,
            dextents<int, 2>(64, n_rem),
            array<int, 2>{1, int(p.D)}
        );
        mm_op.run(a_sub, b_sub, c);
    }

    threadgroup float partial[4 * BM * BN];
    uint sg_off = sg_idx * (BM * BN);
    #pragma clang loop unroll(full)
    for (int i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto coord = c.get_multidimensional_index(i);
            partial[sg_off + uint(coord[1]) * BN + uint(coord[0])] = c[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint TILE = BM * BN;
    for (uint idx = tid; idx < TILE; idx += 128u) {
        uint lm = idx >> 4;
        uint ln = idx & 15u;
        uint gm = m_block + lm;
        uint gn = n_block + ln;
        if (gm < p.S && gn < p.E) {
            logits_out[size_t(gm) * size_t(p.E) + gn] =
                partial[0u * TILE + idx] + partial[1u * TILE + idx]
              + partial[2u * TILE + idx] + partial[3u * TILE + idx];
        }
    }
#else
    (void)x; (void)gate_w; (void)logits_out; (void)m_rem; (void)n_rem; (void)tid;
#endif
}

// ---------------------------------------------------------------------------
// 7. MEGA-FUSED Small-M (`M = 2, 3, 4` MTP Verify!) Shared Expert
//    `gate_proj + up_proj + SwiGLU + shared_expert_gate` (`clade:RFC-69`)!
//    Eliminates 80 dispatches AND 40 catastrophic `N=1` single-simdgroup stalls per verify cycle!
//    Grid: (32, ceil((ceil(I/2) + 1) / 4) * 4, 1), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

template <int BITS, uint M_FIXED>
inline void moe_shared_fused_qmm_impl(
    const device bfloat* x,
    const device uchar* gu_w,
    const device bfloat* gu_s,
    const device bfloat* gu_b,
    const device uchar* sg_w,
    const device bfloat* sg_s,
    const device bfloat* sg_b,
    device bfloat* act_out,
    device bfloat* gate_out,
    constant SharedFusedParams& p,
    uint lane,
    uint sg_id
) {
    constexpr uint NR = 2;
    uint act_sgs = (p.I + NR - 1) / NR;
    if (sg_id > act_sgs) {
        return;
    }

    uint K = p.D;
    size_t row_bytes = (size_t(K) * size_t(BITS)) >> 3;

    if (sg_id == act_sgs) {
        uint g_shift_sg = ctz(p.g_sg);
        float acc[M_FIXED];
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

        for (uint kb = 0; kb < K; kb += 256) {
            uint ki = kb + lane * 8;
            if (ki < K) {
                float wv[8];
                moe_load_8<BITS>(sg_w, ki, wv);
                uint gi = ki >> g_shift_sg;
                float sc = float(sg_s[gi]);
                float bi = float(sg_b[gi]);
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M_FIXED; ++m) {
                    const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(
                        x + size_t(m) * size_t(K) + ki
                    );
                    bfloat4 x0 = xp[0], x1 = xp[1];
                    float xv[8] = {
                        float(x0.x), float(x0.y), float(x0.z), float(x0.w),
                        float(x1.x), float(x1.y), float(x1.z), float(x1.w)
                    };
                    float xs = ((xv[0] + xv[1]) + (xv[2] + xv[3]))
                             + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
                    float d0 = fma(wv[0], xv[0], fma(wv[2], xv[2], fma(wv[4], xv[4], wv[6] * xv[6])));
                    float d1 = fma(wv[1], xv[1], fma(wv[3], xv[3], fma(wv[5], xv[5], wv[7] * xv[7])));
                    acc[m] = fma(d0 + d1, sc, fma(xs, bi, acc[m]));
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M_FIXED; ++m) {
            float res = simd_sum(acc[m]);
            if (lane == 0) {
                gate_out[m] = bfloat(res);
            }
        }
        return;
    }

    uint row0 = sg_id * NR;
    uint g_shift_gu = ctz(p.g_gu);
    uint n_groups = K >> g_shift_gu;
    float g_acc[NR][M_FIXED];
    float u_acc[NR][M_FIXED];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M_FIXED; ++m) {
            g_acc[r][m] = 0.0f;
            u_acc[r][m] = 0.0f;
        }
    }

    for (uint kb = 0; kb < K; kb += 256) {
        uint ki = kb + lane * 8;
        if (ki < K) {
            float xv[M_FIXED][8];
            float xs[M_FIXED];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M_FIXED; ++m) {
                const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(
                    x + size_t(m) * size_t(K) + ki
                );
                bfloat4 x0 = xp[0], x1 = xp[1];
                xv[m][0] = float(x0.x); xv[m][1] = float(x0.y);
                xv[m][2] = float(x0.z); xv[m][3] = float(x0.w);
                xv[m][4] = float(x1.x); xv[m][5] = float(x1.y);
                xv[m][6] = float(x1.z); xv[m][7] = float(x1.w);
                xs[m] = ((xv[m][0] + xv[m][1]) + (xv[m][2] + xv[m][3]))
                      + ((xv[m][4] + xv[m][5]) + (xv[m][6] + xv[m][7]));
            }
            uint gi = ki >> g_shift_gu;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                uint gr = min(row0 + r, p.I - 1);
                uint ur = p.I + gr;
                float wg[8], wu[8];
                moe_load_8<BITS>(gu_w + size_t(gr) * row_bytes, ki, wg);
                moe_load_8<BITS>(gu_w + size_t(ur) * row_bytes, ki, wu);
                float gsc = float(gu_s[size_t(gr) * size_t(n_groups) + gi]);
                float gbi = float(gu_b[size_t(gr) * size_t(n_groups) + gi]);
                float usc = float(gu_s[size_t(ur) * size_t(n_groups) + gi]);
                float ubi = float(gu_b[size_t(ur) * size_t(n_groups) + gi]);

                #pragma clang loop unroll(full)
                for (uint m = 0; m < M_FIXED; ++m) {
                    float dg0 = fma(wg[0], xv[m][0], fma(wg[2], xv[m][2], fma(wg[4], xv[m][4], wg[6] * xv[m][6])));
                    float dg1 = fma(wg[1], xv[m][1], fma(wg[3], xv[m][3], fma(wg[5], xv[m][5], wg[7] * xv[m][7])));
                    float du0 = fma(wu[0], xv[m][0], fma(wu[2], xv[m][2], fma(wu[4], xv[m][4], wu[6] * xv[m][6])));
                    float du1 = fma(wu[1], xv[m][1], fma(wu[3], xv[m][3], fma(wu[5], xv[m][5], wu[7] * xv[m][7])));
                    g_acc[r][m] = fma(dg0 + dg1, gsc, fma(xs[m], gbi, g_acc[r][m]));
                    u_acc[r][m] = fma(du0 + du1, usc, fma(xs[m], ubi, u_acc[r][m]));
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M_FIXED; ++m) {
            float gv = simd_sum(g_acc[r][m]);
            float uv = simd_sum(u_acc[r][m]);
            if (lane == 0 && (row0 + r) < p.I) {
                act_out[size_t(m) * size_t(p.I) + row0 + r] = bfloat((gv / (1.0f + exp(-gv))) * uv);
            }
        }
    }
}

#define DEFINE_MOE_SHARED_FUSED_SMALL_M(BITS)                                        \
    kernel void moe_shared_gate_up_swiglu_m2_##BITS##b(                              \
        const device bfloat* x [[buffer(0)]],                                        \
        const device uchar* gu_w [[buffer(1)]],                                      \
        const device bfloat* gu_s [[buffer(2)]],                                     \
        const device bfloat* gu_b [[buffer(3)]],                                     \
        const device uchar* sg_w [[buffer(4)]],                                      \
        const device bfloat* sg_s [[buffer(5)]],                                     \
        const device bfloat* sg_b [[buffer(6)]],                                     \
        device bfloat* act_out [[buffer(7)]],                                        \
        device bfloat* gate_out [[buffer(8)]],                                       \
        constant SharedFusedParams& p [[buffer(9)]],                                 \
        uint lane [[thread_index_in_simdgroup]],                                     \
        uint2 gid [[thread_position_in_grid]]                                        \
    ) {                                                                              \
        moe_shared_fused_qmm_impl<BITS, 2>(                                          \
            x, gu_w, gu_s, gu_b, sg_w, sg_s, sg_b, act_out, gate_out, p, lane, gid.y); \
    }                                                                                \
    kernel void moe_shared_gate_up_swiglu_m3_##BITS##b(                              \
        const device bfloat* x [[buffer(0)]],                                        \
        const device uchar* gu_w [[buffer(1)]],                                      \
        const device bfloat* gu_s [[buffer(2)]],                                     \
        const device bfloat* gu_b [[buffer(3)]],                                     \
        const device uchar* sg_w [[buffer(4)]],                                      \
        const device bfloat* sg_s [[buffer(5)]],                                     \
        const device bfloat* sg_b [[buffer(6)]],                                     \
        device bfloat* act_out [[buffer(7)]],                                        \
        device bfloat* gate_out [[buffer(8)]],                                       \
        constant SharedFusedParams& p [[buffer(9)]],                                 \
        uint lane [[thread_index_in_simdgroup]],                                     \
        uint2 gid [[thread_position_in_grid]]                                        \
    ) {                                                                              \
        moe_shared_fused_qmm_impl<BITS, 3>(                                          \
            x, gu_w, gu_s, gu_b, sg_w, sg_s, sg_b, act_out, gate_out, p, lane, gid.y); \
    }                                                                                \
    kernel void moe_shared_gate_up_swiglu_m4_##BITS##b(                              \
        const device bfloat* x [[buffer(0)]],                                        \
        const device uchar* gu_w [[buffer(1)]],                                      \
        const device bfloat* gu_s [[buffer(2)]],                                     \
        const device bfloat* gu_b [[buffer(3)]],                                     \
        const device uchar* sg_w [[buffer(4)]],                                      \
        const device bfloat* sg_s [[buffer(5)]],                                     \
        const device bfloat* sg_b [[buffer(6)]],                                     \
        device bfloat* act_out [[buffer(7)]],                                        \
        device bfloat* gate_out [[buffer(8)]],                                       \
        constant SharedFusedParams& p [[buffer(9)]],                                 \
        uint lane [[thread_index_in_simdgroup]],                                     \
        uint2 gid [[thread_position_in_grid]]                                        \
    ) {                                                                              \
        moe_shared_fused_qmm_impl<BITS, 4>(                                          \
            x, gu_w, gu_s, gu_b, sg_w, sg_s, sg_b, act_out, gate_out, p, lane, gid.y); \
    }

DEFINE_MOE_SHARED_FUSED_SMALL_M(8)
DEFINE_MOE_SHARED_FUSED_SMALL_M(6)
DEFINE_MOE_SHARED_FUSED_SMALL_M(4)

// ---------------------------------------------------------------------------
// 7b. MEGA-FUSED Continuous-Batching (`S = 5..32`) Shared Expert
//     `gate_proj + up_proj + SwiGLU + shared_expert_gate`!
//     Eliminates 80 dispatches AND 40 single-TG `N=1` `shared_expert_gate` stalls at `S=5..32`!
// ---------------------------------------------------------------------------

struct SharedSmallMParams {
    uint S;
    uint D;
    uint I;
    uint g_gu;
    uint g_sg;
};

template <int BITS>
inline void moe_shared_fused_small_m_impl(
    const device bfloat* x,
    const device uchar* gu_w,
    const device bfloat* gu_s,
    const device bfloat* gu_b,
    const device uchar* sg_w,
    const device bfloat* sg_s,
    const device bfloat* sg_b,
    device bfloat* act_out,
    device bfloat* gate_out,
    constant SharedSmallMParams& p,
    uint lane,
    uint sg_id
) {
    constexpr uint NR = 2u;
    uint act_sgs = (p.I + NR - 1u) / NR;
    if (sg_id > act_sgs) {
        return;
    }

    uint K = p.D;
    size_t row_bytes = (size_t(K) * size_t(BITS)) >> 3;

    if (sg_id == act_sgs) {
        uint g_shift_sg = ctz(p.g_sg);
        for (uint m0 = 0u; m0 < p.S; m0 += 8u) {
            uint mc = min(8u, p.S - m0);
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint kb = 0u; kb < K; kb += 256u) {
                uint ki = kb + lane * 8u;
                if (ki < K) {
                    float wv[8];
                    moe_load_8<BITS>(sg_w, ki, wv);
                    uint gi = ki >> g_shift_sg;
                    float sc = float(sg_s[gi]);
                    float bi = float(sg_b[gi]);
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < 8u; ++m) {
                        if (m < mc) {
                            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(
                                x + size_t(m0 + m) * size_t(K) + ki
                            );
                            bfloat4 x0 = xp[0], x1 = xp[1];
                            float xv[8] = {
                                float(x0.x), float(x0.y), float(x0.z), float(x0.w),
                                float(x1.x), float(x1.y), float(x1.z), float(x1.w)
                            };
                            float xs = ((xv[0] + xv[1]) + (xv[2] + xv[3]))
                                     + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
                            float d0 = fma(wv[0], xv[0], fma(wv[2], xv[2], fma(wv[4], xv[4], wv[6] * xv[6])));
                            float d1 = fma(wv[1], xv[1], fma(wv[3], xv[3], fma(wv[5], xv[5], wv[7] * xv[7])));
                            acc[m] = fma(d0 + d1, sc, fma(xs, bi, acc[m]));
                        }
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < 8u; ++m) {
                if (m < mc) {
                    float res = simd_sum(acc[m]);
                    if (lane == 0u) {
                        gate_out[m0 + m] = bfloat(res);
                    }
                }
            }
        }
        return;
    }

    uint row0 = sg_id * NR;
    uint g_shift_gu = ctz(p.g_gu);
    uint n_groups = K >> g_shift_gu;
    const device uchar* gw_r[NR];
    const device bfloat* gs_r[NR];
    const device bfloat* gb_r[NR];
    const device uchar* uw_r[NR];
    const device bfloat* us_r[NR];
    const device bfloat* ub_r[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < NR; ++r) {
        uint gr = min(row0 + r, p.I - 1u);
        uint ur = p.I + gr;
        gw_r[r] = gu_w + size_t(gr) * row_bytes;
        gs_r[r] = gu_s + size_t(gr) * size_t(n_groups);
        gb_r[r] = gu_b + size_t(gr) * size_t(n_groups);
        uw_r[r] = gu_w + size_t(ur) * row_bytes;
        us_r[r] = gu_s + size_t(ur) * size_t(n_groups);
        ub_r[r] = gu_b + size_t(ur) * size_t(n_groups);
    }

    for (uint m0 = 0u; m0 < p.S; m0 += 8u) {
        uint mc = min(8u, p.S - m0);
        float g_acc[NR][8];
        float u_acc[NR][8];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NR; ++r) {
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < 8u; ++m) {
                g_acc[r][m] = 0.0f;
                u_acc[r][m] = 0.0f;
            }
        }

        for (uint kb = 0u; kb < K; kb += 256u) {
            uint ki = kb + lane * 8u;
            if (ki < K) {
                uint gi = ki >> g_shift_gu;
                float wg[NR][8];
                float wu[NR][8];
                float gsc[NR], gbi[NR], usc[NR], ubi[NR];
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < NR; ++r) {
                    moe_load_8<BITS>(gw_r[r], ki, wg[r]);
                    moe_load_8<BITS>(uw_r[r], ki, wu[r]);
                    gsc[r] = float(gs_r[r][gi]);
                    gbi[r] = float(gb_r[r][gi]);
                    usc[r] = float(us_r[r][gi]);
                    ubi[r] = float(ub_r[r][gi]);
                }
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < 8u; ++m) {
                    if (m < mc) {
                        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(
                            x + size_t(m0 + m) * size_t(K) + ki
                        );
                        bfloat4 x0 = xp[0], x1 = xp[1];
                        float xv[8] = {
                            float(x0.x), float(x0.y), float(x0.z), float(x0.w),
                            float(x1.x), float(x1.y), float(x1.z), float(x1.w)
                        };
                        float xs = ((xv[0] + xv[1]) + (xv[2] + xv[3]))
                                 + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
                        #pragma clang loop unroll(full)
                        for (uint r = 0u; r < NR; ++r) {
                            float dg0 = fma(wg[r][0], xv[0], fma(wg[r][2], xv[2], fma(wg[r][4], xv[4], wg[r][6] * xv[6])));
                            float dg1 = fma(wg[r][1], xv[1], fma(wg[r][3], xv[3], fma(wg[r][5], xv[5], wg[r][7] * xv[7])));
                            float du0 = fma(wu[r][0], xv[0], fma(wu[r][2], xv[2], fma(wu[r][4], xv[4], wu[r][6] * xv[6])));
                            float du1 = fma(wu[r][1], xv[1], fma(wu[r][3], xv[3], fma(wu[r][5], xv[5], wu[r][7] * xv[7])));
                            g_acc[r][m] = fma(dg0 + dg1, gsc[r], fma(xs, gbi[r], g_acc[r][m]));
                            u_acc[r][m] = fma(du0 + du1, usc[r], fma(xs, ubi[r], u_acc[r][m]));
                        }
                    }
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NR; ++r) {
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < 8u; ++m) {
                if (m < mc) {
                    float gv = simd_sum(g_acc[r][m]);
                    float uv = simd_sum(u_acc[r][m]);
                    if (lane == 0u && (row0 + r) < p.I) {
                        act_out[size_t(m0 + m) * size_t(p.I) + row0 + r] =
                            bfloat((gv / (1.0f + exp(-gv))) * uv);
                    }
                }
            }
        }
    }
}

#define DEFINE_MOE_SHARED_SMALL_M(BITS)                                                    \
    kernel void moe_shared_gate_up_swiglu_small_m_##BITS##b(                               \
        const device bfloat* x [[buffer(0)]],                                              \
        const device uchar* gu_w [[buffer(1)]],                                            \
        const device bfloat* gu_s [[buffer(2)]],                                           \
        const device bfloat* gu_b [[buffer(3)]],                                           \
        const device uchar* sg_w [[buffer(4)]],                                            \
        const device bfloat* sg_s [[buffer(5)]],                                           \
        const device bfloat* sg_b [[buffer(6)]],                                           \
        device bfloat* act_out [[buffer(7)]],                                              \
        device bfloat* gate_out [[buffer(8)]],                                             \
        constant SharedSmallMParams& p [[buffer(9)]],                                      \
        uint lane [[thread_index_in_simdgroup]],                                           \
        uint2 gid [[thread_position_in_grid]]                                              \
    ) {                                                                                    \
        moe_shared_fused_small_m_impl<BITS>(                                               \
            x, gu_w, gu_s, gu_b, sg_w, sg_s, sg_b, act_out, gate_out, p, lane, gid.y);     \
    }

DEFINE_MOE_SHARED_SMALL_M(8)
DEFINE_MOE_SHARED_SMALL_M(6)
DEFINE_MOE_SHARED_SMALL_M(4)

// ---------------------------------------------------------------------------
// 8. Zero-TG-Memory, Zero-Spill Compact Active-Expert MoE Kernels (`S = 2..15` Continuous Batching)
//    Replaces NAX `moe_grouped_*` for small-batch decode/verify where each active expert serves
//    only 1..8 tokens (NAX's 13.8 KiB TG SRAM + 16x32 tile pads waste 80-94% of work).
//    - `moe_compact_qmv_gate_up_4b`: NR=2, Grid `(32, ceil(I/2), min(E, S*top_k))`, TG `(32, 4, 1)`.
//      Reads each active expert's 4-bit `gate_w`/`up_w` ONCE per up to 4 sharing tokens!
//    - `moe_compact_qmv_down_4b`:    NR=4, Grid `(32, ceil(D/4), min(E, S*top_k))`, TG `(32, 4, 1)`.
//      For `K == 512`, loads each active expert's 4-bit `down_w` (`uint2`) + `s`/`b` ONCE into
//      registers across ALL tokens sharing that expert!
// ---------------------------------------------------------------------------

kernel void moe_compact_qmv_gate_up_4b(
    const device bfloat* x [[buffer(0)]],
    const device uint* expert_offsets [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device uchar* gate_w [[buffer(3)]],
    const device bfloat* gate_s [[buffer(4)]],
    const device bfloat* gate_b [[buffer(5)]],
    const device uchar* up_w [[buffer(6)]],
    const device bfloat* up_s [[buffer(7)]],
    const device bfloat* up_b [[buffer(8)]],
    device bfloat* inter_out [[buffer(9)]],
    constant MoeParams& p [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 2u;
    uint row0 = gid.y * NR;
    uint num_active = expert_offsets[p.E + 1u];
    if (row0 >= p.I || gid.z >= num_active) {
        return;
    }
    uint expert = expert_offsets[p.E + 2u + gid.z];
    if (expert >= p.E) {
        return;
    }
    uint start = expert_offsets[expert];
    uint end = expert_offsets[expert + 1u];
    uint cnt = end - start;
    if (cnt == 0u) {
        return;
    }

    uint K = p.D;
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_bytes = size_t(K) >> 1;
    size_t expert_w_off = size_t(expert) * size_t(p.I) * row_bytes;
    size_t expert_sb_off = size_t(expert) * size_t(p.I) * size_t(n_groups);

    const device uchar* gw_r[NR];
    const device bfloat* gs_r[NR];
    const device bfloat* gb_r[NR];
    const device uchar* uw_r[NR];
    const device bfloat* us_r[NR];
    const device bfloat* ub_r[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < NR; ++r) {
        uint row = min(row0 + r, p.I - 1u);
        gw_r[r] = gate_w + expert_w_off + size_t(row) * row_bytes;
        gs_r[r] = gate_s + expert_sb_off + size_t(row) * size_t(n_groups);
        gb_r[r] = gate_b + expert_sb_off + size_t(row) * size_t(n_groups);
        uw_r[r] = up_w + expert_w_off + size_t(row) * row_bytes;
        us_r[r] = up_s + expert_sb_off + size_t(row) * size_t(n_groups);
        ub_r[r] = up_b + expert_sb_off + size_t(row) * size_t(n_groups);
    }

    if (cnt == 1u) {
        uint slot = sorted_slots[start];
        const device bfloat* xs = x + size_t(slot / p.top_k) * size_t(K);
        float g_acc[NR] = {0.0f, 0.0f};
        float u_acc[NR] = {0.0f, 0.0f};
        for (uint k_base = 0u; k_base < K; k_base += 256u) {
            uint k_idx = k_base + lane * 8u;
            if (k_idx < K) {
                const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + k_idx);
                bfloat4 x0 = xp[0];
                bfloat4 x1 = xp[1];
                float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
                float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
                float x_sum = ((xv0 + xv1) + (xv2 + xv3)) + ((xv4 + xv5) + (xv6 + xv7));
                uint g_idx = k_idx >> g_shift;
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < NR; ++r) {
                    uint gp = *reinterpret_cast<const device uint*>(gw_r[r] + (k_idx >> 1));
                    float wv[8];
                    unpack_8_u4(gp, wv);
                    float dg0 = fma(wv[0], xv0, fma(wv[2], xv2, fma(wv[4], xv4, wv[6] * xv6)));
                    float dg1 = fma(wv[1], xv1, fma(wv[3], xv3, fma(wv[5], xv5, wv[7] * xv7)));
                    g_acc[r] = fma(dg0 + dg1, float(gs_r[r][g_idx]), fma(x_sum, float(gb_r[r][g_idx]), g_acc[r]));

                    uint up_p = *reinterpret_cast<const device uint*>(uw_r[r] + (k_idx >> 1));
                    unpack_8_u4(up_p, wv);
                    float du0 = fma(wv[0], xv0, fma(wv[2], xv2, fma(wv[4], xv4, wv[6] * xv6)));
                    float du1 = fma(wv[1], xv1, fma(wv[3], xv3, fma(wv[5], xv5, wv[7] * xv7)));
                    u_acc[r] = fma(du0 + du1, float(us_r[r][g_idx]), fma(x_sum, float(ub_r[r][g_idx]), u_acc[r]));
                }
            }
        }
        size_t out_base = size_t(slot) * size_t(p.I);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NR; ++r) {
            float gv = simd_sum(g_acc[r]);
            float uv = simd_sum(u_acc[r]);
            if (lane == 0u && (row0 + r) < p.I) {
                inter_out[out_base + row0 + r] = bfloat((gv / (1.0f + exp(-gv))) * uv);
            }
        }
        return;
    }

    if (cnt == 2u) {
        uint slot0 = sorted_slots[start];
        uint slot1 = sorted_slots[start + 1u];
        const device bfloat* xs0 = x + size_t(slot0 / p.top_k) * size_t(K);
        const device bfloat* xs1 = x + size_t(slot1 / p.top_k) * size_t(K);
        float g0[NR] = {0.0f, 0.0f};
        float g1[NR] = {0.0f, 0.0f};
        float u0[NR] = {0.0f, 0.0f};
        float u1[NR] = {0.0f, 0.0f};
        for (uint k_base = 0u; k_base < K; k_base += 256u) {
            uint k_idx = k_base + lane * 8u;
            if (k_idx < K) {
                const device bfloat4* xp0 = reinterpret_cast<const device bfloat4*>(xs0 + k_idx);
                const device bfloat4* xp1 = reinterpret_cast<const device bfloat4*>(xs1 + k_idx);
                bfloat4 a0 = xp0[0], a1 = xp0[1];
                bfloat4 b0 = xp1[0], b1 = xp1[1];
                float xs0_sum = ((float(a0.x) + float(a0.y)) + (float(a0.z) + float(a0.w)))
                              + ((float(a1.x) + float(a1.y)) + (float(a1.z) + float(a1.w)));
                float xs1_sum = ((float(b0.x) + float(b0.y)) + (float(b0.z) + float(b0.w)))
                              + ((float(b1.x) + float(b1.y)) + (float(b1.z) + float(b1.w)));
                uint g_idx = k_idx >> g_shift;
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < NR; ++r) {
                    uint gp = *reinterpret_cast<const device uint*>(gw_r[r] + (k_idx >> 1));
                    float wv[8];
                    unpack_8_u4(gp, wv);
                    float gsc = float(gs_r[r][g_idx]);
                    float gbi = float(gb_r[r][g_idx]);
                    float d0a = fma(wv[0], float(a0.x), fma(wv[2], float(a0.z), fma(wv[4], float(a1.x), wv[6] * float(a1.z))));
                    float d0b = fma(wv[1], float(a0.y), fma(wv[3], float(a0.w), fma(wv[5], float(a1.y), wv[7] * float(a1.w))));
                    g0[r] = fma(d0a + d0b, gsc, fma(xs0_sum, gbi, g0[r]));
                    float d1a = fma(wv[0], float(b0.x), fma(wv[2], float(b0.z), fma(wv[4], float(b1.x), wv[6] * float(b1.z))));
                    float d1b = fma(wv[1], float(b0.y), fma(wv[3], float(b0.w), fma(wv[5], float(b1.y), wv[7] * float(b1.w))));
                    g1[r] = fma(d1a + d1b, gsc, fma(xs1_sum, gbi, g1[r]));

                    uint up_p = *reinterpret_cast<const device uint*>(uw_r[r] + (k_idx >> 1));
                    unpack_8_u4(up_p, wv);
                    float usc = float(us_r[r][g_idx]);
                    float ubi = float(ub_r[r][g_idx]);
                    float e0a = fma(wv[0], float(a0.x), fma(wv[2], float(a0.z), fma(wv[4], float(a1.x), wv[6] * float(a1.z))));
                    float e0b = fma(wv[1], float(a0.y), fma(wv[3], float(a0.w), fma(wv[5], float(a1.y), wv[7] * float(a1.w))));
                    u0[r] = fma(e0a + e0b, usc, fma(xs0_sum, ubi, u0[r]));
                    float e1a = fma(wv[0], float(b0.x), fma(wv[2], float(b0.z), fma(wv[4], float(b1.x), wv[6] * float(b1.z))));
                    float e1b = fma(wv[1], float(b0.y), fma(wv[3], float(b0.w), fma(wv[5], float(b1.y), wv[7] * float(b1.w))));
                    u1[r] = fma(e1a + e1b, usc, fma(xs1_sum, ubi, u1[r]));
                }
            }
        }
        size_t ob0 = size_t(slot0) * size_t(p.I);
        size_t ob1 = size_t(slot1) * size_t(p.I);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NR; ++r) {
            float gv0 = simd_sum(g0[r]);
            float uv0 = simd_sum(u0[r]);
            float gv1 = simd_sum(g1[r]);
            float uv1 = simd_sum(u1[r]);
            if (lane == 0u && (row0 + r) < p.I) {
                inter_out[ob0 + row0 + r] = bfloat((gv0 / (1.0f + exp(-gv0))) * uv0);
                inter_out[ob1 + row0 + r] = bfloat((gv1 / (1.0f + exp(-gv1))) * uv1);
            }
        }
        return;
    }

    for (uint m0 = start; m0 < end; m0 += 4u) {
        uint c = min(4u, end - m0);
        uint s_ids[4];
        const device bfloat* x_ptrs[4];
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 4u; ++m) {
            uint slot = sorted_slots[m0 + min(m, c - 1u)];
            s_ids[m] = slot;
            x_ptrs[m] = x + size_t(slot / p.top_k) * size_t(K);
        }
        float g_acc[NR][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float u_acc[NR][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        for (uint k_base = 0u; k_base < K; k_base += 256u) {
            uint k_idx = k_base + lane * 8u;
            if (k_idx < K) {
                bfloat4 xa[4];
                bfloat4 xb[4];
                float x_sum[4];
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < c) {
                        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x_ptrs[m] + k_idx);
                        bfloat4 v0 = xp[0];
                        bfloat4 v1 = xp[1];
                        xa[m] = v0;
                        xb[m] = v1;
                        x_sum[m] = ((float(v0.x) + float(v0.y)) + (float(v0.z) + float(v0.w)))
                                 + ((float(v1.x) + float(v1.y)) + (float(v1.z) + float(v1.w)));
                    }
                }
                uint g_idx = k_idx >> g_shift;
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < NR; ++r) {
                    uint gp = *reinterpret_cast<const device uint*>(gw_r[r] + (k_idx >> 1));
                    float wv[8];
                    unpack_8_u4(gp, wv);
                    float gsc = float(gs_r[r][g_idx]);
                    float gbi = float(gb_r[r][g_idx]);
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < 4u; ++m) {
                        if (m < c) {
                            bfloat4 v0 = xa[m];
                            bfloat4 v1 = xb[m];
                            float d0 = fma(wv[0], float(v0.x), fma(wv[2], float(v0.z),
                                       fma(wv[4], float(v1.x), wv[6] * float(v1.z))));
                            float d1 = fma(wv[1], float(v0.y), fma(wv[3], float(v0.w),
                                       fma(wv[5], float(v1.y), wv[7] * float(v1.w))));
                            g_acc[r][m] = fma(d0 + d1, gsc, fma(x_sum[m], gbi, g_acc[r][m]));
                        }
                    }

                    uint up_p = *reinterpret_cast<const device uint*>(uw_r[r] + (k_idx >> 1));
                    unpack_8_u4(up_p, wv);
                    float usc = float(us_r[r][g_idx]);
                    float ubi = float(ub_r[r][g_idx]);
                    #pragma clang loop unroll(full)
                    for (uint m = 0u; m < 4u; ++m) {
                        if (m < c) {
                            bfloat4 v0 = xa[m];
                            bfloat4 v1 = xb[m];
                            float d0 = fma(wv[0], float(v0.x), fma(wv[2], float(v0.z),
                                       fma(wv[4], float(v1.x), wv[6] * float(v1.z))));
                            float d1 = fma(wv[1], float(v0.y), fma(wv[3], float(v0.w),
                                       fma(wv[5], float(v1.y), wv[7] * float(v1.w))));
                            u_acc[r][m] = fma(d0 + d1, usc, fma(x_sum[m], ubi, u_acc[r][m]));
                        }
                    }
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NR; ++r) {
            if ((row0 + r) < p.I) {
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < c) {
                        float gv = simd_sum(g_acc[r][m]);
                        float uv = simd_sum(u_acc[r][m]);
                        if (lane == 0u) {
                            inter_out[size_t(s_ids[m]) * size_t(p.I) + row0 + r] =
                                bfloat((gv / (1.0f + exp(-gv))) * uv);
                        }
                    }
                }
            }
        }
    }
}

kernel void moe_compact_qmv_down_4b(
    const device bfloat* inter [[buffer(0)]],
    const device uint* expert_offsets [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device float* top_weights [[buffer(3)]],
    const device uchar* down_w [[buffer(4)]],
    const device bfloat* down_s [[buffer(5)]],
    const device bfloat* down_b [[buffer(6)]],
    device bfloat* expert_out [[buffer(7)]],
    constant MoeParams& p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4u;
    uint row0 = gid.y * NR;
    uint num_active = expert_offsets[p.E + 1u];
    if (row0 >= p.D || gid.z >= num_active) {
        return;
    }
    uint expert = expert_offsets[p.E + 2u + gid.z];
    if (expert >= p.E) {
        return;
    }
    uint start = expert_offsets[expert];
    uint end = expert_offsets[expert + 1u];
    if (start >= end) {
        return;
    }

    uint K = p.I;
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_bytes = size_t(K) >> 1;
    size_t expert_w_off = size_t(expert) * size_t(p.D) * row_bytes;
    size_t expert_sb_off = size_t(expert) * size_t(p.D) * size_t(n_groups);

    // Zero-K-loop optimal path for `K == 512`: loads 4-bit weights (`uint2`) + `s`/`b` ONCE into
    // registers for the ENTIRE expert and reuses them across every sharing token (`cnt = 1..S`)!
    if (K == 512u) {
        uint k_idx = lane * 16u;
        uint g_idx = k_idx >> g_shift;
        uint k_byte = k_idx >> 1;
        const device uchar* ew_base = down_w + expert_w_off + k_byte;
        const device bfloat* es_base = down_s + expert_sb_off + g_idx;
        const device bfloat* eb_base = down_b + expert_sb_off + g_idx;

        uint2 dp[NR];
        float sc[NR];
        float bi[NR];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NR; ++r) {
            uint row = min(row0 + r, p.D - 1u);
            dp[r] = *reinterpret_cast<const device uint2*>(ew_base + size_t(row) * row_bytes);
            sc[r] = float(es_base[size_t(row) * size_t(n_groups)]);
            bi[r] = float(eb_base[size_t(row) * size_t(n_groups)]);
        }

        for (uint m = start; m < end; ++m) {
            uint slot = sorted_slots[m];
            float wt = top_weights[slot];
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(
                inter + size_t(slot) * 512u + k_idx
            );
            bfloat4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float xa0 = float(x0.x), xa1 = float(x0.y), xa2 = float(x0.z), xa3 = float(x0.w);
            float xa4 = float(x1.x), xa5 = float(x1.y), xa6 = float(x1.z), xa7 = float(x1.w);
            float xb0 = float(x2.x), xb1 = float(x2.y), xb2 = float(x2.z), xb3 = float(x2.w);
            float xb4 = float(x3.x), xb5 = float(x3.y), xb6 = float(x3.z), xb7 = float(x3.w);
            float x_sum = ((xa0 + xa1) + (xa2 + xa3)) + ((xa4 + xa5) + (xa6 + xa7))
                        + ((xb0 + xb1) + (xb2 + xb3)) + ((xb4 + xb5) + (xb6 + xb7));

            size_t out_base = size_t(slot) * size_t(p.D);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < NR; ++r) {
                float wa[8], wb[8];
                unpack_8_u4(dp[r].x, wa);
                unpack_8_u4(dp[r].y, wb);
                float d0 = fma(wa[0], xa0, fma(wa[2], xa2, fma(wa[4], xa4, wa[6] * xa6)));
                float d1 = fma(wa[1], xa1, fma(wa[3], xa3, fma(wa[5], xa5, wa[7] * xa7)));
                float d2 = fma(wb[0], xb0, fma(wb[2], xb2, fma(wb[4], xb4, wb[6] * xb6)));
                float d3 = fma(wb[1], xb1, fma(wb[3], xb3, fma(wb[5], xb5, wb[7] * xb7)));
                float val = fma((d0 + d1) + (d2 + d3), sc[r], x_sum * bi[r]);
                float dv = simd_sum(val);
                if (lane == 0u && (row0 + r) < p.D) {
                    expert_out[out_base + row0 + r] = bfloat(dv * wt);
                }
            }
        }
        return;
    }

    const device uchar* dw_r[NR];
    const device bfloat* ds_r[NR];
    const device bfloat* db_r[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < NR; ++r) {
        uint row = min(row0 + r, p.D - 1u);
        dw_r[r] = down_w + expert_w_off + size_t(row) * row_bytes;
        ds_r[r] = down_s + expert_sb_off + size_t(row) * size_t(n_groups);
        db_r[r] = down_b + expert_sb_off + size_t(row) * size_t(n_groups);
    }
    for (uint m = start; m < end; ++m) {
        uint slot = sorted_slots[m];
        float wt = top_weights[slot];
        const device bfloat* xs = inter + size_t(slot) * size_t(K);
        float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k_base = 0u; k_base < K; k_base += 256u) {
            uint k_idx = k_base + lane * 8u;
            if (k_idx < K) {
                const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + k_idx);
                bfloat4 x0 = xp[0];
                bfloat4 x1 = xp[1];
                float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
                float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
                float x_sum = ((xv0 + xv1) + (xv2 + xv3)) + ((xv4 + xv5) + (xv6 + xv7));
                uint g_idx = k_idx >> g_shift;
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < NR; ++r) {
                    uint dp = *reinterpret_cast<const device uint*>(dw_r[r] + (k_idx >> 1));
                    float wv[8];
                    unpack_8_u4(dp, wv);
                    float d0 = fma(wv[0], xv0, fma(wv[2], xv2, fma(wv[4], xv4, wv[6] * xv6)));
                    float d1 = fma(wv[1], xv1, fma(wv[3], xv3, fma(wv[5], xv5, wv[7] * xv7)));
                    acc[r] = fma(d0 + d1, float(ds_r[r][g_idx]), fma(x_sum, float(db_r[r][g_idx]), acc[r]));
                }
            }
        }
        size_t out_base = size_t(slot) * size_t(p.D);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NR; ++r) {
            float dv = simd_sum(acc[r]);
            if (lane == 0u && (row0 + r) < p.D) {
                expert_out[out_base + row0 + r] = bfloat(dv * wt);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 11. Bounded SLRU GPU Slab Expert Cache Indirect-Pointer Kernels (`clade:RES-236` P0-2)
//     Reads each routed expert directly from its 64-bit GPU slab slot address (`expert_addrs[e]`),
//     setting `miss_flag = 1` and exiting early on any cold miss so host can parallel-`pread`
//     only the missing experts and replay ONLY these two MoE kernels!
// ---------------------------------------------------------------------------

struct ExpertPagedLayout {
    uint off_gate_w;
    uint off_gate_s;
    uint off_gate_b;
    uint off_up_w;
    uint off_up_s;
    uint off_up_b;
    uint off_down_w;
    uint off_down_s;
    uint off_down_b;
    uint slot_bytes;
};

kernel void moe_gate_up_swiglu_qmv_4b_paged(
    const device bfloat* x [[buffer(0)]],
    const device int* top_idx [[buffer(1)]],
    const device ulong* expert_addrs [[buffer(2)]],
    device atomic_uint* miss_flag [[buffer(3)]],
    device bfloat* inter_out [[buffer(4)]],
    constant MoeParams& p [[buffer(5)]],
    constant ExpertPagedLayout& lay [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 2;
    uint row0 = gid.y * NR;
    uint slot_global = gid.z;
    if (row0 >= p.I || slot_global >= p.S * p.top_k) {
        return;
    }

    uint s = slot_global / p.top_k;
    uint expert = uint(top_idx[slot_global]);
    ulong base_addr = expert_addrs[expert];
    if (base_addr == 0ul) {
        atomic_store_explicit(miss_flag, 1u, memory_order_relaxed);
        return;
    }

    uint K = p.D;
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_bytes = size_t(K) >> 1;

    const device uchar* gate_w = reinterpret_cast<const device uchar*>(base_addr + ulong(lay.off_gate_w));
    const device bfloat* gate_s = reinterpret_cast<const device bfloat*>(base_addr + ulong(lay.off_gate_s));
    const device bfloat* gate_b = reinterpret_cast<const device bfloat*>(base_addr + ulong(lay.off_gate_b));
    const device uchar* up_w = reinterpret_cast<const device uchar*>(base_addr + ulong(lay.off_up_w));
    const device bfloat* up_s = reinterpret_cast<const device bfloat*>(base_addr + ulong(lay.off_up_s));
    const device bfloat* up_b = reinterpret_cast<const device bfloat*>(base_addr + ulong(lay.off_up_b));
    const device bfloat* xs = x + size_t(s) * size_t(K);

    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    const device uchar* gw_r[NR];
    const device bfloat* gs_r[NR];
    const device bfloat* gb_r[NR];
    const device uchar* uw_r[NR];
    const device bfloat* us_r[NR];
    const device bfloat* ub_r[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        uint row = min(row0 + r, p.I - 1);
        gw_r[r] = gate_w + size_t(row) * row_bytes;
        gs_r[r] = gate_s + size_t(row) * size_t(n_groups);
        gb_r[r] = gate_b + size_t(row) * size_t(n_groups);
        uw_r[r] = up_w + size_t(row) * row_bytes;
        us_r[r] = up_s + size_t(row) * size_t(n_groups);
        ub_r[r] = up_b + size_t(row) * size_t(n_groups);
    }

    for (uint k_base = 0; k_base < K; k_base += 256) {
        uint k_idx = k_base + lane * 8;
        if (k_idx < K) {
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + k_idx);
            bfloat4 x0 = xp[0];
            bfloat4 x1 = xp[1];
            float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
            float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
            float x_sum = ((xv0 + xv1) + (xv2 + xv3)) + ((xv4 + xv5) + (xv6 + xv7));
            uint g_idx = k_idx >> g_shift;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                uint gp = *reinterpret_cast<const device uint*>(gw_r[r] + (k_idx >> 1));
                float wv[8];
                unpack_8_u4(gp, wv);
                float dg0 = fma(wv[0], xv0, fma(wv[2], xv2, fma(wv[4], xv4, wv[6] * xv6)));
                float dg1 = fma(wv[1], xv1, fma(wv[3], xv3, fma(wv[5], xv5, wv[7] * xv7)));
                g_acc[r] = fma(dg0 + dg1, float(gs_r[r][g_idx]), fma(x_sum, float(gb_r[r][g_idx]), g_acc[r]));

                uint up_p = *reinterpret_cast<const device uint*>(uw_r[r] + (k_idx >> 1));
                unpack_8_u4(up_p, wv);
                float du0 = fma(wv[0], xv0, fma(wv[2], xv2, fma(wv[4], xv4, wv[6] * xv6)));
                float du1 = fma(wv[1], xv1, fma(wv[3], xv3, fma(wv[5], xv5, wv[7] * xv7)));
                u_acc[r] = fma(du0 + du1, float(us_r[r][g_idx]), fma(x_sum, float(ub_r[r][g_idx]), u_acc[r]));
            }
        }
    }

    size_t out_base = size_t(slot_global) * size_t(p.I);
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float gv = simd_sum(g_acc[r]);
        float uv = simd_sum(u_acc[r]);
        if (lane == 0 && (row0 + r) < p.I) {
            float silu_g = gv / (1.0f + exp(-gv));
            inter_out[out_base + row0 + r] = bfloat(silu_g * uv);
        }
    }
}

kernel void moe_down_combine_qmv_4b_paged(
    const device bfloat* inter [[buffer(0)]],
    const device int* top_idx [[buffer(1)]],
    const device float* top_weights [[buffer(2)]],
    const device ulong* expert_addrs [[buffer(3)]],
    device atomic_uint* miss_flag [[buffer(4)]],
    const device bfloat* shared_out [[buffer(5)]],
    const device bfloat* shared_gate_logit [[buffer(6)]],
    device bfloat* out [[buffer(7)]],
    constant MoeParams& p [[buffer(8)]],
    constant ExpertPagedLayout& lay [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    if (atomic_load_explicit(miss_flag, memory_order_relaxed) != 0u) {
        return;
    }
    constexpr uint NR = 4;
    uint row0 = gid.y * NR;
    uint s = gid.z;
    if (row0 >= p.D || s >= p.S) {
        return;
    }

    uint K = p.I;
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_bytes = size_t(K) >> 1;

    size_t row_w_offs[NR];
    size_t row_sb_offs[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        uint row = min(row0 + r, p.D - 1);
        row_w_offs[r] = size_t(row) * row_bytes;
        row_sb_offs[r] = size_t(row) * size_t(n_groups);
    }

    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (K == 512) {
        uint k_idx = lane * 16;
        uint g_idx = k_idx >> g_shift;
        uint k_byte = k_idx >> 1;
        for (uint slot = 0; slot < p.top_k; ++slot) {
            uint slot_global = s * p.top_k + slot;
            uint expert = uint(top_idx[slot_global]);
            ulong base_addr = expert_addrs[expert];
            if (base_addr == 0ul) {
                atomic_store_explicit(miss_flag, 1u, memory_order_relaxed);
                return;
            }
            float wt = top_weights[slot_global];
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(
                inter + size_t(slot_global) * 512u + k_idx
            );
            bfloat4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float xa0 = float(x0.x), xa1 = float(x0.y), xa2 = float(x0.z), xa3 = float(x0.w);
            float xa4 = float(x1.x), xa5 = float(x1.y), xa6 = float(x1.z), xa7 = float(x1.w);
            float xb0 = float(x2.x), xb1 = float(x2.y), xb2 = float(x2.z), xb3 = float(x2.w);
            float xb4 = float(x3.x), xb5 = float(x3.y), xb6 = float(x3.z), xb7 = float(x3.w);
            float x_sum = ((xa0 + xa1) + (xa2 + xa3)) + ((xa4 + xa5) + (xa6 + xa7))
                        + ((xb0 + xb1) + (xb2 + xb3)) + ((xb4 + xb5) + (xb6 + xb7));

            const device uchar* ew_base = reinterpret_cast<const device uchar*>(base_addr + ulong(lay.off_down_w)) + k_byte;
            const device bfloat* es_base = reinterpret_cast<const device bfloat*>(base_addr + ulong(lay.off_down_s)) + g_idx;
            const device bfloat* eb_base = reinterpret_cast<const device bfloat*>(base_addr + ulong(lay.off_down_b)) + g_idx;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                uint2 dp = *reinterpret_cast<const device uint2*>(ew_base + row_w_offs[r]);
                float wa[8], wb[8];
                unpack_8_u4(dp.x, wa);
                unpack_8_u4(dp.y, wb);
                float d0 = fma(wa[0], xa0, fma(wa[2], xa2, fma(wa[4], xa4, wa[6] * xa6)));
                float d1 = fma(wa[1], xa1, fma(wa[3], xa3, fma(wa[5], xa5, wa[7] * xa7)));
                float d2 = fma(wb[0], xb0, fma(wb[2], xb2, fma(wb[4], xb4, wb[6] * xb6)));
                float d3 = fma(wb[1], xb1, fma(wb[3], xb3, fma(wb[5], xb5, wb[7] * xb7)));
                float dot = (d0 + d1) + (d2 + d3);
                float sc = float(es_base[row_sb_offs[r]]);
                float bi = float(eb_base[row_sb_offs[r]]);
                acc[r] = fma(wt, fma(dot, sc, x_sum * bi), acc[r]);
            }
        }
    } else {
        for (uint slot = 0; slot < p.top_k; ++slot) {
            uint slot_global = s * p.top_k + slot;
            uint expert = uint(top_idx[slot_global]);
            ulong base_addr = expert_addrs[expert];
            if (base_addr == 0ul) {
                atomic_store_explicit(miss_flag, 1u, memory_order_relaxed);
                return;
            }
            float wt = top_weights[slot_global];
            const device bfloat* xs = inter + size_t(slot_global) * size_t(K);
            const device uchar* down_w = reinterpret_cast<const device uchar*>(base_addr + ulong(lay.off_down_w));
            const device bfloat* down_s = reinterpret_cast<const device bfloat*>(base_addr + ulong(lay.off_down_s));
            const device bfloat* down_b = reinterpret_cast<const device bfloat*>(base_addr + ulong(lay.off_down_b));
            for (uint k_base = 0; k_base < K; k_base += 256) {
                uint k_idx = k_base + lane * 8;
                if (k_idx < K) {
                    const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + k_idx);
                    bfloat4 x0 = xp[0];
                    bfloat4 x1 = xp[1];
                    float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
                    float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
                    float x_sum = ((xv0 + xv1) + (xv2 + xv3)) + ((xv4 + xv5) + (xv6 + xv7));
                    uint g_idx = k_idx >> g_shift;
                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < NR; ++r) {
                        uint dp = *reinterpret_cast<const device uint*>(down_w + row_w_offs[r] + (k_idx >> 1));
                        float wv[8];
                        unpack_8_u4(dp, wv);
                        float d0 = fma(wv[0], xv0, fma(wv[2], xv2, fma(wv[4], xv4, wv[6] * xv6)));
                        float d1 = fma(wv[1], xv1, fma(wv[3], xv3, fma(wv[5], xv5, wv[7] * xv7)));
                        float sc = float(down_s[row_sb_offs[r] + g_idx]);
                        float bi = float(down_b[row_sb_offs[r] + g_idx]);
                        acc[r] = fma(wt, fma(d0 + d1, sc, x_sum * bi), acc[r]);
                    }
                }
            }
        }
    }

    float sg = 1.0f / (1.0f + exp(-float(shared_gate_logit[s])));
    size_t out_base = size_t(s) * size_t(p.D);
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float routed = simd_sum(acc[r]);
        if (lane == 0 && (row0 + r) < p.D) {
            float sh = float(shared_out[out_base + row0 + r]);
            out[out_base + row0 + r] = bfloat(fma(sg, sh, routed));
        }
    }
}

// ---------------------------------------------------------------------------
// 10b. Opt-in 3-bit g64 Mixed-Precision Routed MoE Kernels (`clade:DES-477` V4-P5)
//      Portable Metal 3/4/4.1 kernels cutting active routed MoE weight DRAM traffic
//      by ~22% and wired memory by ~3.6 GiB when `TENSA_MOE_BITS=3` is enabled, while
//      keeping shared experts, attention, GDN, PLE, and `lm_head` at full precision.
// ---------------------------------------------------------------------------

inline void unpack_8_u3(const device uchar* ptr, thread float (&w)[8]) {
    uint bits24 = uint(ptr[0]) | (uint(ptr[1]) << 8) | (uint(ptr[2]) << 16);
    w[0] = float(bits24 & 0x7u);
    w[1] = float((bits24 >> 3) & 0x7u);
    w[2] = float((bits24 >> 6) & 0x7u);
    w[3] = float((bits24 >> 9) & 0x7u);
    w[4] = float((bits24 >> 12) & 0x7u);
    w[5] = float((bits24 >> 15) & 0x7u);
    w[6] = float((bits24 >> 18) & 0x7u);
    w[7] = float((bits24 >> 21) & 0x7u);
}

// Aligned 16-bit vectorized 16-weight unpack (3 x ushort loads = 6 bytes, zero byte-load stalls).
inline float dot_16_u3_ushort3(const device ushort* sp, thread const float (&x)[16]) {
    uint s0 = uint(sp[0]);
    uint s1 = uint(sp[1]);
    uint s2 = uint(sp[2]);
    uint lo = s0 | ((s1 & 0xFFu) << 16);        // 24 bits -> weights 0..7
    uint hi = (s1 >> 8) | (s2 << 8);            // 24 bits -> weights 8..15
    float a0 = fma(float(lo & 7u), x[0], fma(float((lo >> 6) & 7u), x[2],
               fma(float((lo >> 12) & 7u), x[4], float((lo >> 18) & 7u) * x[6])));
    float a1 = fma(float((lo >> 3) & 7u), x[1], fma(float((lo >> 9) & 7u), x[3],
               fma(float((lo >> 15) & 7u), x[5], float((lo >> 21) & 7u) * x[7])));
    float b0 = fma(float(hi & 7u), x[8], fma(float((hi >> 6) & 7u), x[10],
               fma(float((hi >> 12) & 7u), x[12], float((hi >> 18) & 7u) * x[14])));
    float b1 = fma(float((hi >> 3) & 7u), x[9], fma(float((hi >> 9) & 7u), x[11],
               fma(float((hi >> 15) & 7u), x[13], float((hi >> 21) & 7u) * x[15])));
    return (a0 + a1) + (b0 + b1);
}

// Aligned 32-bit vectorized 32-weight unpack (3 x uint loads = 12 bytes, 100% 4-byte aligned,
// 1 shared scale/bias load per 32 weights!).
inline float dot_32_u3_uint3(const device uint* wp, thread const float (&x)[32]) {
    uint u0 = wp[0];
    uint u1 = wp[1];
    uint u2 = wp[2];
    float d0 = fma(float(u0 & 7u), x[0], fma(float((u0 >> 6) & 7u), x[2],
               fma(float((u0 >> 12) & 7u), x[4], fma(float((u0 >> 18) & 7u), x[6],
               float((u0 >> 24) & 7u) * x[8]))));
    float d1 = fma(float((u0 >> 3) & 7u), x[1], fma(float((u0 >> 9) & 7u), x[3],
               fma(float((u0 >> 15) & 7u), x[5], fma(float((u0 >> 21) & 7u), x[7],
               float((u0 >> 27) & 7u) * x[9]))));
    uint w10 = (u0 >> 30) | ((u1 & 1u) << 2);
    float d2 = fma(float(w10), x[10], fma(float((u1 >> 4) & 7u), x[12],
               fma(float((u1 >> 10) & 7u), x[14], fma(float((u1 >> 16) & 7u), x[16],
               fma(float((u1 >> 22) & 7u), x[18], float((u1 >> 28) & 7u) * x[20])))));
    float d3 = fma(float((u1 >> 1) & 7u), x[11], fma(float((u1 >> 7) & 7u), x[13],
               fma(float((u1 >> 13) & 7u), x[15], fma(float((u1 >> 19) & 7u), x[17],
               float((u1 >> 25) & 7u) * x[19]))));
    uint w21 = (u1 >> 31) | ((u2 & 3u) << 1);
    float d4 = fma(float((u2 >> 2) & 7u), x[22], fma(float((u2 >> 8) & 7u), x[24],
               fma(float((u2 >> 14) & 7u), x[26], fma(float((u2 >> 20) & 7u), x[28],
               float((u2 >> 26) & 7u) * x[30]))));
    float d5 = fma(float(w21), x[21], fma(float((u2 >> 5) & 7u), x[23],
               fma(float((u2 >> 11) & 7u), x[25], fma(float((u2 >> 17) & 7u), x[27],
               fma(float((u2 >> 23) & 7u), x[29], float((u2 >> 29) & 7u) * x[31])))));
    return ((d0 + d1) + (d2 + d3)) + (d4 + d5);
}

kernel void moe_gate_up_swiglu_qmv_3b(
    const device bfloat* x [[buffer(0)]],
    const device int* top_idx [[buffer(1)]],
    const device uchar* gate_w [[buffer(2)]],
    const device bfloat* gate_s [[buffer(3)]],
    const device bfloat* gate_b [[buffer(4)]],
    const device uchar* up_w [[buffer(5)]],
    const device bfloat* up_s [[buffer(6)]],
    const device bfloat* up_b [[buffer(7)]],
    device bfloat* inter_out [[buffer(8)]],
    constant MoeParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 2;
    uint row0 = gid.y * NR;
    uint slot_global = gid.z;
    if (row0 >= p.I || slot_global >= p.S * p.top_k) {
        return;
    }

    uint s = slot_global / p.top_k;
    uint expert = uint(top_idx[slot_global]);
    uint K = p.D;
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_bytes = (size_t(K) * 3u) >> 3;
    size_t expert_w_off = size_t(expert) * size_t(p.I) * row_bytes;
    size_t expert_sb_off = size_t(expert) * size_t(p.I) * size_t(n_groups);

    const device bfloat* xs = x + size_t(s) * size_t(K);

    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    const device uchar* gw_r[NR];
    const device bfloat* gs_r[NR];
    const device bfloat* gb_r[NR];
    const device uchar* uw_r[NR];
    const device bfloat* us_r[NR];
    const device bfloat* ub_r[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        uint row = min(row0 + r, p.I - 1);
        gw_r[r] = gate_w + expert_w_off + size_t(row) * row_bytes;
        gs_r[r] = gate_s + expert_sb_off + size_t(row) * size_t(n_groups);
        gb_r[r] = gate_b + expert_sb_off + size_t(row) * size_t(n_groups);
        uw_r[r] = up_w + expert_w_off + size_t(row) * row_bytes;
        us_r[r] = up_s + expert_sb_off + size_t(row) * size_t(n_groups);
        ub_r[r] = up_b + expert_sb_off + size_t(row) * size_t(n_groups);
    }

    // Fast 32-bit aligned path: 32 weights/lane (1024 elements/iter -> only 2 iters for K=2048!)
    if ((K & 1023u) == 0u && p.G >= 32u) {
        for (uint k_base = 0; k_base < K; k_base += 1024u) {
            uint k_idx = k_base + lane * 32u;
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + k_idx);
            float xv[32];
            float x_sum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) {
                bfloat4 v = xp[i];
                float f0 = float(v.x), f1 = float(v.y), f2 = float(v.z), f3 = float(v.w);
                xv[i * 4 + 0] = f0;
                xv[i * 4 + 1] = f1;
                xv[i * 4 + 2] = f2;
                xv[i * 4 + 3] = f3;
                x_sum += (f0 + f1) + (f2 + f3);
            }
            uint g_idx = k_idx >> g_shift;
            size_t k_byte = (size_t(k_idx) >> 3) * 3u;
            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                float dg = dot_32_u3_uint3(reinterpret_cast<const device uint*>(gw_r[r] + k_byte), xv);
                g_acc[r] = fma(dg, float(gs_r[r][g_idx]), fma(x_sum, float(gb_r[r][g_idx]), g_acc[r]));
                float du = dot_32_u3_uint3(reinterpret_cast<const device uint*>(uw_r[r] + k_byte), xv);
                u_acc[r] = fma(du, float(us_r[r][g_idx]), fma(x_sum, float(ub_r[r][g_idx]), u_acc[r]));
            }
        }
    } else {
        for (uint k_base = 0; k_base < K; k_base += 256) {
            uint k_idx = k_base + lane * 8;
            if (k_idx < K) {
                const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + k_idx);
                bfloat4 x0 = xp[0];
                bfloat4 x1 = xp[1];
                float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
                float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
                float x_sum = ((xv0 + xv1) + (xv2 + xv3)) + ((xv4 + xv5) + (xv6 + xv7));
                uint g_idx = k_idx >> g_shift;
                size_t k_byte = (size_t(k_idx) >> 3) * 3u;

                #pragma clang loop unroll(full)
                for (uint r = 0; r < NR; ++r) {
                    float wv[8];
                    unpack_8_u3(gw_r[r] + k_byte, wv);
                    float dg0 = fma(wv[0], xv0, fma(wv[2], xv2, fma(wv[4], xv4, wv[6] * xv6)));
                    float dg1 = fma(wv[1], xv1, fma(wv[3], xv3, fma(wv[5], xv5, wv[7] * xv7)));
                    g_acc[r] = fma(dg0 + dg1, float(gs_r[r][g_idx]), fma(x_sum, float(gb_r[r][g_idx]), g_acc[r]));

                    unpack_8_u3(uw_r[r] + k_byte, wv);
                    float du0 = fma(wv[0], xv0, fma(wv[2], xv2, fma(wv[4], xv4, wv[6] * xv6)));
                    float du1 = fma(wv[1], xv1, fma(wv[3], xv3, fma(wv[5], xv5, wv[7] * xv7)));
                    u_acc[r] = fma(du0 + du1, float(us_r[r][g_idx]), fma(x_sum, float(ub_r[r][g_idx]), u_acc[r]));
                }
            }
        }
    }

    size_t out_base = size_t(slot_global) * size_t(p.I);
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float gv = simd_sum(g_acc[r]);
        float uv = simd_sum(u_acc[r]);
        if (lane == 0 && (row0 + r) < p.I) {
            float silu_g = gv / (1.0f + exp(-gv));
            inter_out[out_base + row0 + r] = bfloat(silu_g * uv);
        }
    }
}

kernel void moe_down_combine_qmv_3b(
    const device bfloat* inter [[buffer(0)]],
    const device int* top_idx [[buffer(1)]],
    const device float* top_weights [[buffer(2)]],
    const device uchar* down_w [[buffer(3)]],
    const device bfloat* down_s [[buffer(4)]],
    const device bfloat* down_b [[buffer(5)]],
    const device bfloat* shared_out [[buffer(6)]],
    const device bfloat* shared_gate_logit [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant MoeParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4;
    uint row0 = gid.y * NR;
    uint s = gid.z;
    if (row0 >= p.D || s >= p.S) {
        return;
    }

    uint K = p.I;
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_bytes = (size_t(K) * 3u) >> 3;
    size_t expert_w_stride = size_t(p.D) * row_bytes;
    size_t expert_sb_stride = size_t(p.D) * size_t(n_groups);

    size_t row_w_offs[NR];
    size_t row_sb_offs[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        uint row = min(row0 + r, p.D - 1);
        row_w_offs[r] = size_t(row) * row_bytes;
        row_sb_offs[r] = size_t(row) * size_t(n_groups);
    }

    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (K == 512) {
        uint k_idx = lane * 16;
        uint g_idx = k_idx >> g_shift;
        size_t k_byte = size_t(lane) * 6u;
        for (uint slot = 0; slot < p.top_k; ++slot) {
            uint slot_global = s * p.top_k + slot;
            uint expert = uint(top_idx[slot_global]);
            float wt = top_weights[slot_global];

            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(
                inter + size_t(slot_global) * 512u + k_idx
            );
            float xv[16];
            float x_sum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                bfloat4 v = xp[i];
                float f0 = float(v.x), f1 = float(v.y), f2 = float(v.z), f3 = float(v.w);
                xv[i * 4 + 0] = f0;
                xv[i * 4 + 1] = f1;
                xv[i * 4 + 2] = f2;
                xv[i * 4 + 3] = f3;
                x_sum += (f0 + f1) + (f2 + f3);
            }

            const device uchar* ew_base = down_w + size_t(expert) * expert_w_stride + k_byte;
            const device bfloat* es_base = down_s + size_t(expert) * expert_sb_stride + g_idx;
            const device bfloat* eb_base = down_b + size_t(expert) * expert_sb_stride + g_idx;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                const device ushort* sp = reinterpret_cast<const device ushort*>(ew_base + row_w_offs[r]);
                float dot = dot_16_u3_ushort3(sp, xv);
                float sc = float(es_base[row_sb_offs[r]]);
                float bi = float(eb_base[row_sb_offs[r]]);
                acc[r] = fma(wt, fma(dot, sc, x_sum * bi), acc[r]);
            }
        }
    } else {
        for (uint slot = 0; slot < p.top_k; ++slot) {
            uint slot_global = s * p.top_k + slot;
            uint expert = uint(top_idx[slot_global]);
            float wt = top_weights[slot_global];

            const device bfloat* xs = inter + size_t(slot_global) * size_t(K);
            size_t ew = size_t(expert) * expert_w_stride;
            size_t esb = size_t(expert) * expert_sb_stride;

            for (uint k_base = 0; k_base < K; k_base += 256) {
                uint k_idx = k_base + lane * 8;
                if (k_idx < K) {
                    const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + k_idx);
                    bfloat4 x0 = xp[0];
                    bfloat4 x1 = xp[1];
                    float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
                    float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
                    float x_sum = ((xv0 + xv1) + (xv2 + xv3)) + ((xv4 + xv5) + (xv6 + xv7));
                    uint g_idx = k_idx >> g_shift;
                    size_t k_byte = (size_t(k_idx) >> 3) * 3u;

                    #pragma clang loop unroll(full)
                    for (uint r = 0; r < NR; ++r) {
                        float wv[8];
                        unpack_8_u3(down_w + ew + row_w_offs[r] + k_byte, wv);
                        float d0 = fma(wv[0], xv0, fma(wv[2], xv2, fma(wv[4], xv4, wv[6] * xv6)));
                        float d1 = fma(wv[1], xv1, fma(wv[3], xv3, fma(wv[5], xv5, wv[7] * xv7)));
                        float sc = float(down_s[esb + row_sb_offs[r] + g_idx]);
                        float bi = float(down_b[esb + row_sb_offs[r] + g_idx]);
                        acc[r] = fma(wt, fma(d0 + d1, sc, x_sum * bi), acc[r]);
                    }
                }
            }
        }
    }

    float sg_in = float(shared_gate_logit[s]);
    float sg = 1.0f / (1.0f + exp(-sg_in));

    size_t out_base = size_t(s) * size_t(p.D);
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float routed = simd_sum(acc[r]);
        if (lane == 0 && (row0 + r) < p.D) {
            float sh = float(shared_out[out_base + row0 + r]);
            out[out_base + row0 + r] = bfloat(fma(sg, sh, routed));
        }
    }
}

// ---------------------------------------------------------------------------
// 11. Opt-in Deadlock-Free Chained Metal 4.1 NAX Grouped MoE (`clade:DES-476` P4,
//     gated by `TENSA_CHAINED_MOE=1` and `__METAL_VERSION__ >= 400`).
//     Eliminates the chip-wide barrier between `moe_grouped_gate_up_swiglu_4b` and
//     `moe_grouped_down_4b` using oxil's `PENDING(0)/READY(1)/GIVEN_UP(2)` adoption protocol!
// ---------------------------------------------------------------------------

#if __METAL_VERSION__ >= 400

constant constexpr uint kMoeChainedMaxExperts = 256u;
constant constexpr uint kMoeChainedSpinBudget = 256u;

inline bool moe_chained_p1_arrive(
    device atomic_uint* st_ptr,
    device atomic_uint* p1_done,
    uint p1_tiles,
    uint tid,
    threadgroup uint& ctrl_s
) {
    threadgroup_barrier(mem_flags::mem_device);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (tid == 0u) {
        uint prev = atomic_fetch_add_explicit(p1_done, 1u, memory_order_relaxed);
        ctrl_s = (prev + 1u == p1_tiles)
            ? ((atomic_exchange_explicit(st_ptr, 1u, memory_order_relaxed) == 2u) ? 2u : 1u)
            : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return ctrl_s == 2u;
}

inline bool moe_chained_p2_wait(
    device atomic_uint* st_ptr,
    uint spin_budget,
    uint tid,
    threadgroup uint& ctrl_s
) {
    if (tid == 0u) {
        uint st = atomic_load_explicit(st_ptr, memory_order_relaxed);
        for (uint sp = 0u; st == 0u && sp < spin_budget; ++sp) {
            st = atomic_load_explicit(st_ptr, memory_order_relaxed);
        }
        while (st == 0u) {
            if (atomic_compare_exchange_weak_explicit(
                    st_ptr, &st, 2u, memory_order_relaxed, memory_order_relaxed)) {
                st = 2u;
                break;
            }
        }
        ctrl_s = (st == 1u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return ctrl_s != 0u;
}

// Tiny 1-TG zeroing pass for `sync_buf[3 * 256]` (state, p1_done, p2_next).
kernel void moe_chained_zero_sync_native(
    device atomic_uint* sync_buf [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    for (uint i = tid; i < 3u * kMoeChainedMaxExperts; i += 256u) {
        atomic_store_explicit(&sync_buf[i], 0u, memory_order_relaxed);
    }
}

// Single-launch deadlock-free chained Metal 4.1 NAX MoE (`gate+up+SwiGLU` -> coherent L2 handoff
// -> `down_proj * top_weights`).
// Grid (threadgroups): (max(ceil(I/64), ceil(D/64)), 1, grid_z), Threadgroup: (32, 4, 1).
kernel void moe_chained_grouped_nax_4b(
    const device bfloat* x [[buffer(0)]],
    const device uint* expert_offsets [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device float* top_weights [[buffer(3)]],
    const device uchar* gate_w [[buffer(4)]],
    const device bfloat* gate_s [[buffer(5)]],
    const device bfloat* gate_b [[buffer(6)]],
    const device uchar* up_w [[buffer(7)]],
    const device bfloat* up_s [[buffer(8)]],
    const device bfloat* up_b [[buffer(9)]],
    const device uchar* down_w [[buffer(10)]],
    const device bfloat* down_s [[buffer(11)]],
    const device bfloat* down_b [[buffer(12)]],
    device coherent(device) bfloat* inter_buf [[buffer(13)]],
    device bfloat* expert_out [[buffer(14)]],
    device atomic_uint* sync_buf [[buffer(15)]],
    constant MoeParams& p [[buffer(16)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_idx [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint num_active = expert_offsets[p.E + 1u];
    uint z = tgid.z;
    if (z >= num_active || z >= kMoeChainedMaxExperts) {
        return;
    }
    uint expert = expert_offsets[p.E + 2u + z];
    if (expert >= p.E) {
        return;
    }
    uint start = expert_offsets[expert];
    uint end = expert_offsets[expert + 1u];
    if (start >= end) {
        return;
    }

    uint tid = sg_idx * 32u + lane;
    uint sg_m = (sg_idx >> 1) * 16u;
    uint sg_n = (sg_idx & 1u) * 32u;
    uint gu_tiles = (p.I + MOE_NAX_BN - 1u) / MOE_NAX_BN;
    uint dn_tiles = (p.D + MOE_NAX_BN - 1u) / MOE_NAX_BN;

    alignas(16) threadgroup bfloat As[MOE_NAX_TM * MOE_NAX_STRIDE];
    alignas(16) threadgroup bfloat Bs[MOE_NAX_BN * MOE_NAX_STRIDE];
    threadgroup uint tok_ids[MOE_NAX_TM];
    threadgroup uint slot_ids[MOE_NAX_TM];
    threadgroup float slot_w[MOE_NAX_TM];
    threadgroup uint tg_ctrl[4];

    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16,
        false,
        true,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm_op;

    device atomic_uint* st_ptr = sync_buf + z;
    device atomic_uint* p1_done = sync_buf + kMoeChainedMaxExperts + z;
    device atomic_uint* p2_next = sync_buf + 2u * kMoeChainedMaxExperts + z;

    bool adopted = false;

    // ---- Phase 1: `gate_proj + up_proj + SwiGLU` -> coherent `inter_buf` ----
    if (tgid.x < gu_tiles) {
        uint n_block = tgid.x * MOE_NAX_BN;
        uint K = p.D;
        uint g_shift = ctz(p.G);
        uint n_groups = K >> g_shift;
        size_t row_bytes = size_t(K) >> 1;
        size_t expert_w_off = size_t(expert) * size_t(p.I) * row_bytes;
        size_t expert_sb_off = size_t(expert) * size_t(p.I) * size_t(n_groups);

        const device uchar* gw_base = gate_w + expert_w_off;
        const device bfloat* gs_base = gate_s + expert_sb_off;
        const device bfloat* gb_base = gate_b + expert_sb_off;
        const device uchar* uw_base = up_w + expert_w_off;
        const device bfloat* us_base = up_s + expert_sb_off;
        const device bfloat* ub_base = up_b + expert_sb_off;

        for (uint m0 = start; m0 < end; m0 += MOE_NAX_TM) {
            uint cnt = min(MOE_NAX_TM, end - m0);
            if (tid < cnt) {
                uint slot = sorted_slots[m0 + tid];
                slot_ids[tid] = slot;
                tok_ids[tid] = slot / p.top_k;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool sg_active = (sg_m < cnt);

            auto cg = mm_op.get_destination_cooperative_tensor<TgBf16Tensor, TgBf16Tensor, float>();
            auto cu = mm_op.get_destination_cooperative_tensor<TgBf16Tensor, TgBf16Tensor, float>();
            #pragma clang loop unroll(full)
            for (int i = 0; i < cg.get_capacity(); ++i) {
                if (cg.is_valid_element(i)) {
                    cg[i] = 0.0f;
                    cu[i] = 0.0f;
                }
            }

            for (uint k_base = 0u; k_base < K; k_base += MOE_NAX_BK) {
                uint a_row = tid >> 2;
                uint a_col4 = (tid & 3u) * 4u;
                threadgroup bfloat4* dst4 =
                    reinterpret_cast<threadgroup bfloat4*>(As + a_row * MOE_NAX_STRIDE);
                if (a_row < cnt) {
                    const device bfloat4* src4 = reinterpret_cast<const device bfloat4*>(
                        x + size_t(tok_ids[a_row]) * size_t(K) + k_base
                    );
                    dst4[a_col4 + 0] = src4[a_col4 + 0];
                    dst4[a_col4 + 1] = src4[a_col4 + 1];
                    dst4[a_col4 + 2] = src4[a_col4 + 2];
                    dst4[a_col4 + 3] = src4[a_col4 + 3];
                } else {
                    dst4[a_col4 + 0] = bfloat4(bfloat(0.0f));
                    dst4[a_col4 + 1] = bfloat4(bfloat(0.0f));
                    dst4[a_col4 + 2] = bfloat4(bfloat(0.0f));
                    dst4[a_col4 + 3] = bfloat4(bfloat(0.0f));
                }

                load_b_tile_64x64_4b(
                    gw_base, gs_base, gb_base, n_block, p.I, k_base, K, n_groups, p.G, row_bytes, tid, Bs
                );
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_active) {
                    #pragma clang loop unroll(full)
                    for (uint kk = 0u; kk < MOE_NAX_BK; kk += 16u) {
                        auto a_sub = TgBf16Tensor(
                            As + sg_m * MOE_NAX_STRIDE + kk,
                            dextents<int, 2>(16, 16),
                            array<int, 2>{1, int(MOE_NAX_STRIDE)}
                        );
                        auto b_sub = TgBf16Tensor(
                            Bs + sg_n * MOE_NAX_STRIDE + kk,
                            dextents<int, 2>(16, 32),
                            array<int, 2>{1, int(MOE_NAX_STRIDE)}
                        );
                        mm_op.run(a_sub, b_sub, cg);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                load_b_tile_64x64_4b(
                    uw_base, us_base, ub_base, n_block, p.I, k_base, K, n_groups, p.G, row_bytes, tid, Bs
                );
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_active) {
                    #pragma clang loop unroll(full)
                    for (uint kk = 0u; kk < MOE_NAX_BK; kk += 16u) {
                        auto a_sub = TgBf16Tensor(
                            As + sg_m * MOE_NAX_STRIDE + kk,
                            dextents<int, 2>(16, 16),
                            array<int, 2>{1, int(MOE_NAX_STRIDE)}
                        );
                        auto b_sub = TgBf16Tensor(
                            Bs + sg_n * MOE_NAX_STRIDE + kk,
                            dextents<int, 2>(16, 32),
                            array<int, 2>{1, int(MOE_NAX_STRIDE)}
                        );
                        mm_op.run(a_sub, b_sub, cu);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (sg_active) {
                #pragma clang loop unroll(full)
                for (int i = 0; i < cg.get_capacity(); ++i) {
                    if (cg.is_valid_element(i)) {
                        auto coord = cg.get_multidimensional_index(i);
                        uint col = n_block + sg_n + uint(coord[0]);
                        uint t = sg_m + uint(coord[1]);
                        if (t < cnt && col < p.I) {
                            float gv = cg[i];
                            float silu_g = gv / (1.0f + exp(-gv));
                            inter_buf[size_t(slot_ids[t]) * size_t(p.I) + col] =
                                bfloat(silu_g * cu[i]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        adopted = moe_chained_p1_arrive(st_ptr, p1_done, gu_tiles, tid, tg_ctrl[0]);
    }

    if (!adopted && tgid.x >= dn_tiles) {
        return;
    }
    if (!adopted && !moe_chained_p2_wait(st_ptr, kMoeChainedSpinBudget, tid, tg_ctrl[1])) {
        return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    // ---- Phase 2: Dynamic-claim `down_proj * top_weights` reading coherent `inter_buf` ----
    uint K = p.I;
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_bytes = size_t(K) >> 1;
    size_t expert_w_off = size_t(expert) * size_t(p.D) * row_bytes;
    size_t expert_sb_off = size_t(expert) * size_t(p.D) * size_t(n_groups);
    const device uchar* dw_base = down_w + expert_w_off;
    const device bfloat* ds_base = down_s + expert_sb_off;
    const device bfloat* db_base = down_b + expert_sb_off;

    for (;;) {
        if (tid == 0u) {
            tg_ctrl[2] = atomic_fetch_add_explicit(p2_next, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint dt = tg_ctrl[2];
        if (dt >= dn_tiles) {
            break;
        }
        uint n_block = dt * MOE_NAX_BN;

        for (uint m0 = start; m0 < end; m0 += MOE_NAX_TM) {
            uint cnt = min(MOE_NAX_TM, end - m0);
            if (tid < cnt) {
                uint slot = sorted_slots[m0 + tid];
                slot_ids[tid] = slot;
                slot_w[tid] = top_weights[slot];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bool sg_active = (sg_m < cnt);

            auto cd = mm_op.get_destination_cooperative_tensor<TgBf16Tensor, TgBf16Tensor, float>();
            #pragma clang loop unroll(full)
            for (int i = 0; i < cd.get_capacity(); ++i) {
                if (cd.is_valid_element(i)) {
                    cd[i] = 0.0f;
                }
            }

            for (uint k_base = 0u; k_base < K; k_base += MOE_NAX_BK) {
                uint a_row = tid >> 2;
                uint a_col = (tid & 3u) * 16u;
                threadgroup bfloat* dst_row = As + a_row * MOE_NAX_STRIDE + a_col;
                if (a_row < cnt) {
                    size_t base = size_t(slot_ids[a_row]) * size_t(K) + k_base + a_col;
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 16u; ++i) {
                        dst_row[i] = inter_buf[base + i];
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 16u; ++i) {
                        dst_row[i] = bfloat(0.0f);
                    }
                }

                load_b_tile_64x64_4b(
                    dw_base, ds_base, db_base, n_block, p.D, k_base, K, n_groups, p.G, row_bytes, tid, Bs
                );
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_active) {
                    #pragma clang loop unroll(full)
                    for (uint kk = 0u; kk < MOE_NAX_BK; kk += 16u) {
                        auto a_sub = TgBf16Tensor(
                            As + sg_m * MOE_NAX_STRIDE + kk,
                            dextents<int, 2>(16, 16),
                            array<int, 2>{1, int(MOE_NAX_STRIDE)}
                        );
                        auto b_sub = TgBf16Tensor(
                            Bs + sg_n * MOE_NAX_STRIDE + kk,
                            dextents<int, 2>(16, 32),
                            array<int, 2>{1, int(MOE_NAX_STRIDE)}
                        );
                        mm_op.run(a_sub, b_sub, cd);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (sg_active) {
                #pragma clang loop unroll(full)
                for (int i = 0; i < cd.get_capacity(); ++i) {
                    if (cd.is_valid_element(i)) {
                        auto coord = cd.get_multidimensional_index(i);
                        uint col = n_block + sg_n + uint(coord[0]);
                        uint t = sg_m + uint(coord[1]);
                        if (t < cnt && col < p.D) {
                            expert_out[size_t(slot_ids[t]) * size_t(p.D) + col] =
                                bfloat(cd[i] * slot_w[t]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (!adopted) {
            break;
        }
    }
}

#endif // __METAL_VERSION__ >= 400
