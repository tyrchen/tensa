// Native Metal 4 End-to-End Fused 64-Expert Top-6 Softmax MoE + SwiGLU kernels (`clade:DES-401`).
// Matches DeepseekV2MoE in `baidu/Unlimited-SVG`:
//   D = 1280, E = 64, top_k = 6, I = 896 (routed), I_shared = 1792 (2 shared experts fused).
//   scoring_func = softmax, topk_method = greedy, norm_topk_prob = false, routed_scaling_factor = 1.0.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

using namespace metal;

struct MoeParams {
    uint S;
    uint D;     // 1280
    uint I;     // 896
    uint E;     // 64
    uint top_k; // 6
    uint G;     // 64 (for Q4/Q8)
};

// ---------------------------------------------------------------------------
// 1. SwiGLU elementwise: out[i] = silu(gate[i]) * up[i]
// ---------------------------------------------------------------------------

kernel void swiglu_bf16(
    const device bfloat* gate [[buffer(0)]],
    const device bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) {
        return;
    }
    float g = float(gate[gid]);
    float silu = g / (1.0f + exp(-g));
    out[gid] = bfloat(silu * float(up[gid]));
}

struct SwigluSplitParams {
    uint rows;
    uint inter_dim;
};

/// Fused split SwiGLU: reads `gate_up[rows, 2 * inter_dim]` -> writes `silu(gate) * up` to `out[rows, inter_dim]`.
/// Grid: `(inter_dim, rows, 1)`.
kernel void swiglu_split_bf16(
    const device bfloat* gate_up [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant SwigluSplitParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint r = gid.y;
    if (i >= p.inter_dim || r >= p.rows) {
        return;
    }
    size_t src_base = size_t(r) * size_t(2u * p.inter_dim);
    float g = float(gate_up[src_base + size_t(i)]);
    float u = float(gate_up[src_base + size_t(p.inter_dim + i)]);
    float silu = g / (1.0f + exp(-g));
    out[size_t(r) * size_t(p.inter_dim) + size_t(i)] = bfloat(silu * u);
}

// ---------------------------------------------------------------------------
// 2. Fused Router MatVec + FP32 Softmax + Greedy Top-6 Selection
//    Single threadgroup per token (64 threads: 2 simdgroups, 1 thread per expert!).
//    Grid (threadgroups): (S, 1, 1), Threadgroup: (64, 1, 1).
// ---------------------------------------------------------------------------

kernel void moe_router_topk6_softmax_bf16(
    const device bfloat* x [[buffer(0)]],        // [S, 1280]
    const device bfloat* gate_w [[buffer(1)]],   // [64, 1280]
    device uint* topk_idx [[buffer(2)]],         // [S, 6]
    device float* topk_w [[buffer(3)]],          // [S, 6]
    constant MoeParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid;
    if (s >= p.S || tid >= p.E) {
        return;
    }

    const device bfloat4* xs = reinterpret_cast<const device bfloat4*>(x + size_t(s) * size_t(p.D));
    const device bfloat4* ws = reinterpret_cast<const device bfloat4*>(gate_w + size_t(tid) * size_t(p.D));
    uint d4 = p.D / 4;
    float acc = 0.0f;
    for (uint i = 0; i < d4; ++i) {
        bfloat4 xv = xs[i];
        bfloat4 wv = ws[i];
        acc = fma(float(xv.x), float(wv.x), fma(float(xv.y), float(wv.y),
              fma(float(xv.z), float(wv.z), fma(float(xv.w), float(wv.w), acc))));
    }

    threadgroup float s_logits[64];
    s_logits[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread 0 computes exact FP32 softmax over 64 values and picks top-6 greedily.
    if (tid == 0) {
        float mx = s_logits[0];
        for (uint e = 1; e < p.E; ++e) {
            mx = max(mx, s_logits[e]);
        }
        float denom = 0.0f;
        for (uint e = 0; e < p.E; ++e) {
            float v = exp(s_logits[e] - mx);
            s_logits[e] = v;
            denom += v;
        }
        float inv_d = 1.0f / denom;
        for (uint e = 0; e < p.E; ++e) {
            s_logits[e] *= inv_d;
        }

        for (uint k = 0; k < p.top_k; ++k) {
            uint best_e = 0;
            float best_v = -1.0f;
            for (uint e = 0; e < p.E; ++e) {
                float v = s_logits[e];
                if (v > best_v) {
                    best_v = v;
                    best_e = e;
                }
            }
            topk_idx[size_t(s) * size_t(p.top_k) + size_t(k)] = best_e;
            topk_w[size_t(s) * size_t(p.top_k) + size_t(k)] = best_v;
            s_logits[best_e] = -2.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Fused Routed MoE Gate + Up + SwiGLU (BF16 / Q8 / Q4)
//    Reads `x[s, D]` ONCE per selected expert row, computes both `gate` and `up` dot products
//    simultaneously, and writes `silu(gate) * up` directly to `inter[s, k, I]`.
//    Grid: (32, ceil(I / 2), S * top_k), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void moe_gate_up_swiglu_bf16(
    const device bfloat* x [[buffer(0)]],       // [S, 1280]
    const device bfloat* gate_w [[buffer(1)]],  // [64, 896, 1280]
    const device bfloat* up_w [[buffer(2)]],    // [64, 896, 1280]
    const device uint* topk_idx [[buffer(3)]],  // [S, 6]
    device bfloat* inter [[buffer(4)]],         // [S, 6, 896]
    constant MoeParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 2;
    uint i0 = gid.y * NR;
    uint sk = gid.z;
    if (i0 >= p.I || sk >= p.S * p.top_k) {
        return;
    }

    uint s = sk / p.top_k;
    uint e = topk_idx[sk];

    const device bfloat* xs = x + size_t(s) * size_t(p.D);
    size_t e_stride = size_t(p.I) * size_t(p.D);
    const device bfloat* gw_base = gate_w + size_t(e) * e_stride;
    const device bfloat* uw_base = up_w + size_t(e) * e_stride;

    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    for (uint d = lane * 8; d < p.D; d += 256) {
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + d);
        bfloat4 x0 = xp[0];
        bfloat4 x1 = xp[1];
        float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
        float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            uint row = min(i0 + r, p.I - 1);
            size_t row_off = size_t(row) * size_t(p.D) + size_t(d);
            const device bfloat4* gp = reinterpret_cast<const device bfloat4*>(gw_base + row_off);
            const device bfloat4* up = reinterpret_cast<const device bfloat4*>(uw_base + row_off);
            bfloat4 g0 = gp[0], g1 = gp[1];
            bfloat4 u0 = up[0], u1 = up[1];
            g_acc[r] = fma(xv0, float(g0.x), fma(xv1, float(g0.y), fma(xv2, float(g0.z),
                       fma(xv3, float(g0.w), fma(xv4, float(g1.x), fma(xv5, float(g1.y),
                       fma(xv6, float(g1.z), fma(xv7, float(g1.w), g_acc[r]))))))));
            u_acc[r] = fma(xv0, float(u0.x), fma(xv1, float(u0.y), fma(xv2, float(u0.z),
                       fma(xv3, float(u0.w), fma(xv4, float(u1.x), fma(xv5, float(u1.y),
                       fma(xv6, float(u1.z), fma(xv7, float(u1.w), u_acc[r]))))))));
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float gv = simd_sum(g_acc[r]);
        float uv = simd_sum(u_acc[r]);
        uint row = i0 + r;
        if (lane == 0 && row < p.I) {
            float silu = gv / (1.0f + exp(-gv));
            inter[size_t(sk) * size_t(p.I) + size_t(row)] = bfloat(silu * uv);
        }
    }
}

kernel void moe_gate_up_swiglu_q8(
    const device bfloat* x [[buffer(0)]],
    const device uchar* gate_q [[buffer(1)]],
    const device bfloat* gate_s [[buffer(2)]],
    const device bfloat* gate_b [[buffer(3)]],
    const device uchar* up_q [[buffer(4)]],
    const device bfloat* up_s [[buffer(5)]],
    const device bfloat* up_b [[buffer(6)]],
    const device uint* topk_idx [[buffer(7)]],
    device bfloat* inter [[buffer(8)]],
    constant MoeParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 2;
    uint i0 = gid.y * NR;
    uint sk = gid.z;
    if (i0 >= p.I || sk >= p.S * p.top_k) {
        return;
    }

    uint s = sk / p.top_k;
    uint e = topk_idx[sk];
    uint n_groups = p.D / 64;

    const device bfloat* xs = x + size_t(s) * size_t(p.D);
    size_t e_row_base = size_t(e) * size_t(p.I);

    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    for (uint g = lane >> 3; g < n_groups; g += 4) {
        uint d = g * 64 + (lane & 7u) * 8;
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + d);
        bfloat4 x0 = xp[0], x1 = xp[1];
        float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
        float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
        float xsum = (xv0 + xv1 + xv2 + xv3) + (xv4 + xv5 + xv6 + xv7);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            size_t row = e_row_base + size_t(min(i0 + r, p.I - 1));
            size_t q_off = row * size_t(p.D) + size_t(d);
            size_t g_off = row * size_t(n_groups) + size_t(g);

            const device uchar4* gp = reinterpret_cast<const device uchar4*>(gate_q + q_off);
            uchar4 ga = gp[0], gb = gp[1];
            float gdot = fma(xv0, float(ga.x), fma(xv1, float(ga.y), fma(xv2, float(ga.z),
                         fma(xv3, float(ga.w), fma(xv4, float(gb.x), fma(xv5, float(gb.y),
                         fma(xv6, float(gb.z), xv7 * float(gb.w))))))));
            g_acc[r] = fma(float(gate_s[g_off]), gdot, fma(float(gate_b[g_off]), xsum, g_acc[r]));

            const device uchar4* up = reinterpret_cast<const device uchar4*>(up_q + q_off);
            uchar4 ua = up[0], ub = up[1];
            float udot = fma(xv0, float(ua.x), fma(xv1, float(ua.y), fma(xv2, float(ua.z),
                         fma(xv3, float(ua.w), fma(xv4, float(ub.x), fma(xv5, float(ub.y),
                         fma(xv6, float(ub.z), xv7 * float(ub.w))))))));
            u_acc[r] = fma(float(up_s[g_off]), udot, fma(float(up_b[g_off]), xsum, u_acc[r]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float gv = simd_sum(g_acc[r]);
        float uv = simd_sum(u_acc[r]);
        uint row = i0 + r;
        if (lane == 0 && row < p.I) {
            float silu = gv / (1.0f + exp(-gv));
            inter[size_t(sk) * size_t(p.I) + size_t(row)] = bfloat(silu * uv);
        }
    }
}

kernel void moe_gate_up_swiglu_q4(
    const device bfloat* x [[buffer(0)]],
    const device uchar* gate_q [[buffer(1)]],
    const device bfloat* gate_s [[buffer(2)]],
    const device bfloat* gate_b [[buffer(3)]],
    const device uchar* up_q [[buffer(4)]],
    const device bfloat* up_s [[buffer(5)]],
    const device bfloat* up_b [[buffer(6)]],
    const device uint* topk_idx [[buffer(7)]],
    device bfloat* inter [[buffer(8)]],
    constant MoeParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 2;
    uint i0 = gid.y * NR;
    uint sk = gid.z;
    if (i0 >= p.I || sk >= p.S * p.top_k) {
        return;
    }

    uint s = sk / p.top_k;
    uint e = topk_idx[sk];
    uint n_groups = p.D / 64;
    uint d_bytes = p.D / 2;

    const device bfloat* xs = x + size_t(s) * size_t(p.D);
    size_t e_row_base = size_t(e) * size_t(p.I);

    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    for (uint g = lane >> 3; g < n_groups; g += 4) {
        uint d = g * 64 + (lane & 7u) * 8;
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + d);
        bfloat4 x0 = xp[0], x1 = xp[1];
        float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
        float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
        float xsum = (xv0 + xv1 + xv2 + xv3) + (xv4 + xv5 + xv6 + xv7);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            size_t row = e_row_base + size_t(min(i0 + r, p.I - 1));
            size_t q_off = row * size_t(d_bytes) + size_t(d >> 1);
            size_t g_off = row * size_t(n_groups) + size_t(g);

            uint gp = *reinterpret_cast<const device uint*>(gate_q + q_off);
            float gdot = fma(xv0, float( gp        & 0xFu),
                         fma(xv1, float((gp >>  4) & 0xFu),
                         fma(xv2, float((gp >>  8) & 0xFu),
                         fma(xv3, float((gp >> 12) & 0xFu),
                         fma(xv4, float((gp >> 16) & 0xFu),
                         fma(xv5, float((gp >> 20) & 0xFu),
                         fma(xv6, float((gp >> 24) & 0xFu),
                             xv7 * float((gp >> 28) & 0xFu))))))));
            g_acc[r] = fma(float(gate_s[g_off]), gdot, fma(float(gate_b[g_off]), xsum, g_acc[r]));

            uint up = *reinterpret_cast<const device uint*>(up_q + q_off);
            float udot = fma(xv0, float( up        & 0xFu),
                         fma(xv1, float((up >>  4) & 0xFu),
                         fma(xv2, float((up >>  8) & 0xFu),
                         fma(xv3, float((up >> 12) & 0xFu),
                         fma(xv4, float((up >> 16) & 0xFu),
                         fma(xv5, float((up >> 20) & 0xFu),
                         fma(xv6, float((up >> 24) & 0xFu),
                             xv7 * float((up >> 28) & 0xFu))))))));
            u_acc[r] = fma(float(up_s[g_off]), udot, fma(float(up_b[g_off]), xsum, u_acc[r]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float gv = simd_sum(g_acc[r]);
        float uv = simd_sum(u_acc[r]);
        uint row = i0 + r;
        if (lane == 0 && row < p.I) {
            float silu = gv / (1.0f + exp(-gv));
            inter[size_t(sk) * size_t(p.I) + size_t(row)] = bfloat(silu * uv);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Routed MoE Down + Weighted Combine + Shared Output + Residual Add (BF16 / Q8 / Q4)
//    Computes: hidden[s, d] += shared_out[s, d] + sum_{k=0..6} topk_w[s, k] * (inter[s, k] @ down_w[e_k, d])
//    Grid: (32, ceil(D / 4), S), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void moe_down_combine_bf16(
    const device bfloat* inter [[buffer(0)]],      // [S, 6, 896]
    const device bfloat* down_w [[buffer(1)]],     // [64, 1280, 896]
    const device uint* topk_idx [[buffer(2)]],     // [S, 6]
    const device float* topk_w [[buffer(3)]],      // [S, 6]
    const device bfloat* shared_out [[buffer(4)]], // [S, 1280]
    device bfloat* hidden [[buffer(5)]],           // [S, 1280] (in-place residual add)
    constant MoeParams& p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4;
    uint d0 = gid.y * NR;
    uint s = gid.z;
    if (d0 >= p.D || s >= p.S) {
        return;
    }

    size_t e_stride = size_t(p.D) * size_t(p.I);
    float tot[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0; k < p.top_k; ++k) {
        uint sk = s * p.top_k + k;
        uint e = topk_idx[sk];
        float wk = topk_w[sk];
        const device bfloat* inp = inter + size_t(sk) * size_t(p.I);
        const device bfloat* dw = down_w + size_t(e) * e_stride;

        float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint i = lane * 8; i < p.I; i += 256) {
            const device bfloat4* ip = reinterpret_cast<const device bfloat4*>(inp + i);
            bfloat4 v0 = ip[0], v1 = ip[1];
            float iv0 = float(v0.x), iv1 = float(v0.y), iv2 = float(v0.z), iv3 = float(v0.w);
            float iv4 = float(v1.x), iv5 = float(v1.y), iv6 = float(v1.z), iv7 = float(v1.w);

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                uint row = min(d0 + r, p.D - 1);
                const device bfloat4* wp = reinterpret_cast<const device bfloat4*>(dw + size_t(row) * size_t(p.I) + size_t(i));
                bfloat4 w0 = wp[0], w1 = wp[1];
                acc[r] = fma(iv0, float(w0.x), fma(iv1, float(w0.y), fma(iv2, float(w0.z),
                         fma(iv3, float(w0.w), fma(iv4, float(w1.x), fma(iv5, float(w1.y),
                         fma(iv6, float(w1.z), fma(iv7, float(w1.w), acc[r]))))))));
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            tot[r] = fma(wk, acc[r], tot[r]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float val = simd_sum(tot[r]);
        uint col = d0 + r;
        if (lane == 0 && col < p.D) {
            size_t idx = size_t(s) * size_t(p.D) + size_t(col);
            hidden[idx] = bfloat(float(hidden[idx]) + float(shared_out[idx]) + val);
        }
    }
}

kernel void moe_down_combine_q8(
    const device bfloat* inter [[buffer(0)]],
    const device uchar* down_q [[buffer(1)]],
    const device bfloat* down_s [[buffer(2)]],
    const device bfloat* down_b [[buffer(3)]],
    const device uint* topk_idx [[buffer(4)]],
    const device float* topk_w [[buffer(5)]],
    const device bfloat* shared_out [[buffer(6)]],
    device bfloat* hidden [[buffer(7)]],
    constant MoeParams& p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4;
    uint d0 = gid.y * NR;
    uint s = gid.z;
    if (d0 >= p.D || s >= p.S) {
        return;
    }

    uint n_groups = p.I / 64; // 14
    float tot[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0; k < p.top_k; ++k) {
        uint sk = s * p.top_k + k;
        uint e = topk_idx[sk];
        float wk = topk_w[sk];
        const device bfloat* inp = inter + size_t(sk) * size_t(p.I);
        size_t e_row_base = size_t(e) * size_t(p.D);

        float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint g = lane >> 3; g < n_groups; g += 4) {
            uint i = g * 64 + (lane & 7u) * 8;
            const device bfloat4* ip = reinterpret_cast<const device bfloat4*>(inp + i);
            bfloat4 v0 = ip[0], v1 = ip[1];
            float iv0 = float(v0.x), iv1 = float(v0.y), iv2 = float(v0.z), iv3 = float(v0.w);
            float iv4 = float(v1.x), iv5 = float(v1.y), iv6 = float(v1.z), iv7 = float(v1.w);
            float isum = (iv0 + iv1 + iv2 + iv3) + (iv4 + iv5 + iv6 + iv7);

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                size_t row = e_row_base + size_t(min(d0 + r, p.D - 1));
                const device uchar4* wp = reinterpret_cast<const device uchar4*>(down_q + row * size_t(p.I) + size_t(i));
                uchar4 a = wp[0], b = wp[1];
                float dot = fma(iv0, float(a.x), fma(iv1, float(a.y), fma(iv2, float(a.z),
                            fma(iv3, float(a.w), fma(iv4, float(b.x), fma(iv5, float(b.y),
                            fma(iv6, float(b.z), iv7 * float(b.w))))))));
                size_t g_off = row * size_t(n_groups) + size_t(g);
                acc[r] = fma(float(down_s[g_off]), dot, fma(float(down_b[g_off]), isum, acc[r]));
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            tot[r] = fma(wk, acc[r], tot[r]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float val = simd_sum(tot[r]);
        uint col = d0 + r;
        if (lane == 0 && col < p.D) {
            size_t idx = size_t(s) * size_t(p.D) + size_t(col);
            hidden[idx] = bfloat(float(hidden[idx]) + float(shared_out[idx]) + val);
        }
    }
}
kernel void moe_down_combine_q4(
    const device bfloat* inter [[buffer(0)]],
    const device uchar* down_q [[buffer(1)]],
    const device bfloat* down_s [[buffer(2)]],
    const device bfloat* down_b [[buffer(3)]],
    const device uint* topk_idx [[buffer(4)]],
    const device float* topk_w [[buffer(5)]],
    const device bfloat* shared_out [[buffer(6)]],
    device bfloat* hidden [[buffer(7)]],
    constant MoeParams& p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4;
    uint d0 = gid.y * NR;
    uint s = gid.z;
    if (d0 >= p.D || s >= p.S) {
        return;
    }

    uint n_groups = p.I / 64;
    uint i_bytes = p.I / 2;
    float tot[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0; k < p.top_k; ++k) {
        uint sk = s * p.top_k + k;
        uint e = topk_idx[sk];
        float wk = topk_w[sk];
        const device bfloat* inp = inter + size_t(sk) * size_t(p.I);
        size_t e_row_base = size_t(e) * size_t(p.D);

        float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint g = lane >> 3; g < n_groups; g += 4) {
            uint i = g * 64 + (lane & 7u) * 8;
            const device bfloat4* ip = reinterpret_cast<const device bfloat4*>(inp + i);
            bfloat4 v0 = ip[0], v1 = ip[1];
            float iv0 = float(v0.x), iv1 = float(v0.y), iv2 = float(v0.z), iv3 = float(v0.w);
            float iv4 = float(v1.x), iv5 = float(v1.y), iv6 = float(v1.z), iv7 = float(v1.w);
            float isum = (iv0 + iv1 + iv2 + iv3) + (iv4 + iv5 + iv6 + iv7);

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                size_t row = e_row_base + size_t(min(d0 + r, p.D - 1));
                uint pk = *reinterpret_cast<const device uint*>(down_q + row * size_t(i_bytes) + size_t(i >> 1));
                float dot = fma(iv0, float( pk        & 0xFu),
                            fma(iv1, float((pk >>  4) & 0xFu),
                            fma(iv2, float((pk >>  8) & 0xFu),
                            fma(iv3, float((pk >> 12) & 0xFu),
                            fma(iv4, float((pk >> 16) & 0xFu),
                            fma(iv5, float((pk >> 20) & 0xFu),
                            fma(iv6, float((pk >> 24) & 0xFu),
                                iv7 * float((pk >> 28) & 0xFu))))))));
                size_t g_off = row * size_t(n_groups) + size_t(g);
                acc[r] = fma(float(down_s[g_off]), dot, fma(float(down_b[g_off]), isum, acc[r]));
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            tot[r] = fma(wk, acc[r], tot[r]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float val = simd_sum(tot[r]);
        uint col = d0 + r;
        if (lane == 0 && col < p.D) {
            size_t idx = size_t(s) * size_t(p.D) + size_t(col);
            hidden[idx] = bfloat(float(hidden[idx]) + float(shared_out[idx]) + val);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. GPU Grouped-GEMM MoE Prefill (32x weight reuse via Metal 4 NAX / Metal 3 simdgroup_matrix!)
//    Eliminates 100x redundant expert weight DRAM reads on prefill (S ~ 1060).
// ---------------------------------------------------------------------------

/// Groups `S * top_k` routed assignments by expert `0..E-1` deterministically without atomics.
/// Grid: `(1, 1, 1)`, TG: `(64, 1, 1)` (1 thread per expert).
kernel void moe_group_tokens(
    const device uint* topk_idx [[buffer(0)]],
    device uint* expert_offsets [[buffer(1)]], // [E + 1]
    device uint* sorted_tokens [[buffer(2)]],  // [S * top_k] -> s_idx
    device uint* inv_map [[buffer(3)]],        // [S * top_k] -> grouped_pos
    constant MoeParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint total = p.S * p.top_k;
    uint cnt = 0u;
    if (tid < p.E) {
        for (uint sk = 0u; sk < total; ++sk) {
            if (topk_idx[sk] == tid) ++cnt;
        }
    }
    threadgroup uint s_cnt[64];
    s_cnt[tid] = cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            expert_offsets[e] = acc;
            uint c = s_cnt[e];
            s_cnt[e] = acc;
            acc += c;
        }
        expert_offsets[p.E] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.E) {
        uint pos = s_cnt[tid];
        for (uint sk = 0u; sk < total; ++sk) {
            if (topk_idx[sk] == tid) {
                sorted_tokens[pos] = sk / p.top_k;
                inv_map[sk] = pos;
                ++pos;
            }
        }
    }
}

/// Gathers `x[sorted_tokens[pos], d]` into contiguous `x_grouped[pos, d]`.
/// Grid: `(D, S * top_k, 1)`.
kernel void moe_gather_bf16(
    const device bfloat* x [[buffer(0)]],
    const device uint* sorted_tokens [[buffer(1)]],
    device bfloat* x_grouped [[buffer(2)]],
    constant MoeParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint pos = gid.y;
    uint total = p.S * p.top_k;
    if (d >= p.D || pos >= total) return;
    uint s = sorted_tokens[pos];
    x_grouped[size_t(pos) * size_t(p.D) + size_t(d)] = x[size_t(s) * size_t(p.D) + size_t(d)];
}

/// Scatters & combines grouped expert outputs with `shared_out` into `hidden` (in-place residual).
/// Grid: `(D, S, 1)`.
kernel void moe_scatter_combine_bf16(
    const device bfloat* down_grouped [[buffer(0)]],
    const device uint* inv_map [[buffer(1)]],
    const device float* topk_w [[buffer(2)]],
    const device bfloat* shared_out [[buffer(3)]],
    device bfloat* hidden [[buffer(4)]],
    constant MoeParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.D || s >= p.S) return;
    size_t idx = size_t(s) * size_t(p.D) + size_t(d);
    float acc = float(hidden[idx]) + float(shared_out[idx]);
    for (uint k = 0u; k < p.top_k; ++k) {
        uint sk = s * p.top_k + k;
        uint pos = inv_map[sk];
        acc = fma(topk_w[sk], float(down_grouped[size_t(pos) * size_t(p.D) + size_t(d)]), acc);
    }
    hidden[idx] = bfloat(acc);
}

#if __METAL_VERSION__ >= 400
template <int BITS>
static inline void dequant_tile_32x64(
    const device uchar* W_q,
    const device bfloat* scales,
    const device bfloat* biases,
    threadgroup bfloat* sB,
    size_t row_base,
    uint col0,
    uint n_dim,
    uint k_dim,
    uint g,
    uint tid
) {
    constexpr uint BK = 64u;
    uint n_groups = k_dim / 64u;
    uint k_bytes = (BITS == 8) ? k_dim : (k_dim >> 1);
    uint r = tid >> 2;
    uint chunk = (tid & 3u) << 4;
    uint gn = col0 + r;
    uint k0 = g * BK;
    threadgroup bfloat* dst = sB + r * BK + chunk;
    if (gn < n_dim) {
        size_t full_row = row_base + size_t(gn);
        size_t gidx = full_row * size_t(n_groups) + size_t(g);
        float sc = float(scales[gidx]);
        float zr = float(biases[gidx]);
        if (BITS == 8) {
            const device uchar4* qp = reinterpret_cast<const device uchar4*>(
                W_q + full_row * size_t(k_bytes) + size_t(k0 + chunk)
            );
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uchar4 qv = qp[j];
                dst[j * 4u + 0u] = bfloat(fma(float(qv.x), sc, zr));
                dst[j * 4u + 1u] = bfloat(fma(float(qv.y), sc, zr));
                dst[j * 4u + 2u] = bfloat(fma(float(qv.z), sc, zr));
                dst[j * 4u + 3u] = bfloat(fma(float(qv.w), sc, zr));
            }
        } else {
            const device uint* qp = reinterpret_cast<const device uint*>(
                W_q + full_row * size_t(k_bytes) + size_t((k0 + chunk) >> 1)
            );
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                uint pv = qp[j];
                dst[j * 8u + 0u] = bfloat(fma(float( pv        & 0xFu), sc, zr));
                dst[j * 8u + 1u] = bfloat(fma(float((pv >>  4) & 0xFu), sc, zr));
                dst[j * 8u + 2u] = bfloat(fma(float((pv >>  8) & 0xFu), sc, zr));
                dst[j * 8u + 3u] = bfloat(fma(float((pv >> 12) & 0xFu), sc, zr));
                dst[j * 8u + 4u] = bfloat(fma(float((pv >> 16) & 0xFu), sc, zr));
                dst[j * 8u + 5u] = bfloat(fma(float((pv >> 20) & 0xFu), sc, zr));
                dst[j * 8u + 6u] = bfloat(fma(float((pv >> 24) & 0xFu), sc, zr));
                dst[j * 8u + 7u] = bfloat(fma(float((pv >> 28) & 0xFu), sc, zr));
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) dst[j] = bfloat(0.0f);
    }
}
#endif

/// Grouped MoE Gate+Up+SwiGLU (BF16). Grid: `(ceil(I / 32), ceil(S / 32), E)`, TG: `(128, 1, 1)`.
kernel void moe_grouped_gate_up_swiglu_bf16(
    const device bfloat* x_grouped [[buffer(0)]],
    const device bfloat* gate_w [[buffer(1)]],
    const device bfloat* up_w [[buffer(2)]],
    const device uint* expert_offsets [[buffer(3)]],
    device bfloat* inter_grouped [[buffer(4)]],
    constant MoeParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    uint e = tgid.z;
    if (e >= p.E) return;
    uint off = expert_offsets[e];
    uint cnt = expert_offsets[e + 1u] - off;
    uint local_m0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (local_m0 >= cnt || col0 >= p.I) return;

    uint m_rem = min(BM, cnt - local_m0);
    uint n_rem = min(BN, p.I - col0);
    size_t e_row_base = size_t(e) * size_t(p.I);

#if __METAL_VERSION__ >= 400
    constexpr uint BK = 64u;
    using DevBf16T = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, metal::execution_simdgroups<4>> mm;
    auto cG = mm.template get_destination_cooperative_tensor<DevBf16T, DevBf16T, float>();
    auto cU = mm.template get_destination_cooperative_tensor<DevBf16T, DevBf16T, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
    }
    device bfloat* x_base = const_cast<device bfloat*>(x_grouped) + size_t(off + local_m0) * size_t(p.D);
    device bfloat* g_base = const_cast<device bfloat*>(gate_w) + (e_row_base + size_t(col0)) * size_t(p.D);
    device bfloat* u_base = const_cast<device bfloat*>(up_w) + (e_row_base + size_t(col0)) * size_t(p.D);
    for (uint k0 = 0u; k0 < p.D; k0 += BK) {
        int k_rem = int(min(BK, p.D - k0));
        auto tA = DevBf16T(x_base + k0, dextents<int, 2>(k_rem, int(m_rem)), array<int, 2>{1, int(p.D)});
        auto tG = DevBf16T(g_base + k0, dextents<int, 2>(k_rem, int(n_rem)), array<int, 2>{1, int(p.D)});
        auto tU = DevBf16T(u_base + k0, dextents<int, 2>(k_rem, int(n_rem)), array<int, 2>{1, int(p.D)});
        mm.run(tA, tG, cG);
        mm.run(tA, tU, cU);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto coord = cG.get_multidimensional_index(i);
            uint lm = uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (lm < m_rem && gn < p.I) {
                float gv = cG[i];
                float silu = gv / (1.0f + exp(-gv));
                inter_grouped[size_t(off + local_m0 + lm) * size_t(p.I) + size_t(gn)] = bfloat(silu * cU[i]);
            }
        }
    }
#else
    uint tid = sgitg * 32u + lane;
    for (uint idx = tid; idx < m_rem * n_rem; idx += 128u) {
        uint lm = idx / n_rem;
        uint ln = idx % n_rem;
        const device bfloat* xr = x_grouped + size_t(off + local_m0 + lm) * size_t(p.D);
        size_t wrow = (e_row_base + size_t(col0 + ln)) * size_t(p.D);
        float gv = 0.0f, uv = 0.0f;
        for (uint k = 0u; k < p.D; ++k) {
            float xv = float(xr[k]);
            gv = fma(xv, float(gate_w[wrow + k]), gv);
            uv = fma(xv, float(up_w[wrow + k]), uv);
        }
        float silu = gv / (1.0f + exp(-gv));
        inter_grouped[size_t(off + local_m0 + lm) * size_t(p.I) + size_t(col0 + ln)] = bfloat(silu * uv);
    }
#endif
}

template <int BITS>
static inline void moe_grouped_gate_up_swiglu_q_impl(
    const device bfloat* x_grouped,
    const device uchar* gate_q,
    const device bfloat* gate_s,
    const device bfloat* gate_b,
    const device uchar* up_q,
    const device bfloat* up_s,
    const device bfloat* up_b,
    const device uint* expert_offsets,
    device bfloat* inter_grouped,
    constant MoeParams& p,
    uint3 tgid,
    uint sgitg,
    uint lane,
    threadgroup bfloat* sB
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;
    uint e = tgid.z;
    if (e >= p.E) return;
    uint off = expert_offsets[e];
    uint cnt = expert_offsets[e + 1u] - off;
    uint local_m0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (local_m0 >= cnt || col0 >= p.I) return;

    uint m_rem = min(BM, cnt - local_m0);
    uint n_rem = min(BN, p.I - col0);
    uint tid = sgitg * 32u + lane;
    size_t e_row_base = size_t(e) * size_t(p.I);
    uint n_groups = p.D / 64u;

#if __METAL_VERSION__ >= 400
    using DevBf16T = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16T = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, metal::execution_simdgroups<4>> mm;
    auto cG = mm.template get_destination_cooperative_tensor<DevBf16T, TgBf16T, float>();
    auto cU = mm.template get_destination_cooperative_tensor<DevBf16T, TgBf16T, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
    }
    device bfloat* x_base = const_cast<device bfloat*>(x_grouped) + size_t(off + local_m0) * size_t(p.D);
    auto tB = TgBf16T(sB, dextents<int, 2>(int(BK), int(n_rem)), array<int, 2>{1, int(BK)});

    for (uint g = 0u; g < n_groups; ++g) {
        uint k0 = g * BK;
        auto tA = DevBf16T(x_base + k0, dextents<int, 2>(int(BK), int(m_rem)), array<int, 2>{1, int(p.D)});
        dequant_tile_32x64<BITS>(gate_q, gate_s, gate_b, sB, e_row_base, col0, p.I, p.D, g, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tA, tB, cG);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        dequant_tile_32x64<BITS>(up_q, up_s, up_b, sB, e_row_base, col0, p.I, p.D, g, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tA, tB, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto coord = cG.get_multidimensional_index(i);
            uint lm = uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (lm < m_rem && gn < p.I) {
                float gv = cG[i];
                float silu = gv / (1.0f + exp(-gv));
                inter_grouped[size_t(off + local_m0 + lm) * size_t(p.I) + size_t(gn)] = bfloat(silu * cU[i]);
            }
        }
    }
#else
    uint k_bytes = (BITS == 8) ? p.D : (p.D >> 1);
    for (uint idx = tid; idx < m_rem * n_rem; idx += 128u) {
        uint lm = idx / n_rem;
        uint ln = idx % n_rem;
        const device bfloat* xr = x_grouped + size_t(off + local_m0 + lm) * size_t(p.D);
        size_t full_row = e_row_base + size_t(col0 + ln);
        float gv = 0.0f, uv = 0.0f;
        for (uint g = 0u; g < n_groups; ++g) {
            size_t gidx = full_row * size_t(n_groups) + size_t(g);
            float gs = float(gate_s[gidx]), gb = float(gate_b[gidx]);
            float us = float(up_s[gidx]), ub = float(up_b[gidx]);
            for (uint kk = 0u; kk < 64u; ++kk) {
                uint k = g * 64u + kk;
                float xv = float(xr[k]);
                float gw, uw;
                if (BITS == 8) {
                    gw = fma(float(gate_q[full_row * size_t(k_bytes) + k]), gs, gb);
                    uw = fma(float(up_q[full_row * size_t(k_bytes) + k]), us, ub);
                } else {
                    uchar gp = gate_q[full_row * size_t(k_bytes) + (k >> 1)];
                    uchar up = up_q[full_row * size_t(k_bytes) + (k >> 1)];
                    gw = fma(float(((k & 1u) == 0u) ? (gp & 0xFu) : (gp >> 4)), gs, gb);
                    uw = fma(float(((k & 1u) == 0u) ? (up & 0xFu) : (up >> 4)), us, ub);
                }
                gv = fma(xv, gw, gv);
                uv = fma(xv, uw, uv);
            }
        }
        float silu = gv / (1.0f + exp(-gv));
        inter_grouped[size_t(off + local_m0 + lm) * size_t(p.I) + size_t(col0 + ln)] = bfloat(silu * uv);
    }
#endif
}

kernel void moe_grouped_gate_up_swiglu_q8(
    const device bfloat* x_grouped [[buffer(0)]],
    const device uchar* gate_q [[buffer(1)]],
    const device bfloat* gate_s [[buffer(2)]],
    const device bfloat* gate_b [[buffer(3)]],
    const device uchar* up_q [[buffer(4)]],
    const device bfloat* up_s [[buffer(5)]],
    const device bfloat* up_b [[buffer(6)]],
    const device uint* expert_offsets [[buffer(7)]],
    device bfloat* inter_grouped [[buffer(8)]],
    constant MoeParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sB[32 * 64];
    moe_grouped_gate_up_swiglu_q_impl<8>(x_grouped, gate_q, gate_s, gate_b, up_q, up_s, up_b, expert_offsets, inter_grouped, p, tgid, sgitg, lane, sB);
}

kernel void moe_grouped_gate_up_swiglu_q4(
    const device bfloat* x_grouped [[buffer(0)]],
    const device uchar* gate_q [[buffer(1)]],
    const device bfloat* gate_s [[buffer(2)]],
    const device bfloat* gate_b [[buffer(3)]],
    const device uchar* up_q [[buffer(4)]],
    const device bfloat* up_s [[buffer(5)]],
    const device bfloat* up_b [[buffer(6)]],
    const device uint* expert_offsets [[buffer(7)]],
    device bfloat* inter_grouped [[buffer(8)]],
    constant MoeParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sB[32 * 64];
    moe_grouped_gate_up_swiglu_q_impl<4>(x_grouped, gate_q, gate_s, gate_b, up_q, up_s, up_b, expert_offsets, inter_grouped, p, tgid, sgitg, lane, sB);
}

/// Grouped MoE Down projection (BF16). Grid: `(ceil(D / 32), ceil(S / 32), E)`, TG: `(128, 1, 1)`.
kernel void moe_grouped_down_bf16(
    const device bfloat* inter_grouped [[buffer(0)]],
    const device bfloat* down_w [[buffer(1)]],
    const device uint* expert_offsets [[buffer(2)]],
    device bfloat* down_grouped [[buffer(3)]],
    constant MoeParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    uint e = tgid.z;
    if (e >= p.E) return;
    uint off = expert_offsets[e];
    uint cnt = expert_offsets[e + 1u] - off;
    uint local_m0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (local_m0 >= cnt || col0 >= p.D) return;

    uint m_rem = min(BM, cnt - local_m0);
    uint n_rem = min(BN, p.D - col0);
    size_t e_row_base = size_t(e) * size_t(p.D);

#if __METAL_VERSION__ >= 400
    constexpr uint BK = 64u;
    using DevBf16T = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, metal::execution_simdgroups<4>> mm;
    auto cD = mm.template get_destination_cooperative_tensor<DevBf16T, DevBf16T, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) cD[i] = 0.0f;
    }
    device bfloat* x_base = const_cast<device bfloat*>(inter_grouped) + size_t(off + local_m0) * size_t(p.I);
    device bfloat* w_base = const_cast<device bfloat*>(down_w) + (e_row_base + size_t(col0)) * size_t(p.I);
    for (uint k0 = 0u; k0 < p.I; k0 += BK) {
        int k_rem = int(min(BK, p.I - k0));
        auto tA = DevBf16T(x_base + k0, dextents<int, 2>(k_rem, int(m_rem)), array<int, 2>{1, int(p.I)});
        auto tB = DevBf16T(w_base + k0, dextents<int, 2>(k_rem, int(n_rem)), array<int, 2>{1, int(p.I)});
        mm.run(tA, tB, cD);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) {
            auto coord = cD.get_multidimensional_index(i);
            uint lm = uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (lm < m_rem && gn < p.D) {
                down_grouped[size_t(off + local_m0 + lm) * size_t(p.D) + size_t(gn)] = bfloat(cD[i]);
            }
        }
    }
#else
    uint tid = sgitg * 32u + lane;
    for (uint idx = tid; idx < m_rem * n_rem; idx += 128u) {
        uint lm = idx / n_rem;
        uint ln = idx % n_rem;
        const device bfloat* xr = inter_grouped + size_t(off + local_m0 + lm) * size_t(p.I);
        size_t wrow = (e_row_base + size_t(col0 + ln)) * size_t(p.I);
        float acc = 0.0f;
        for (uint k = 0u; k < p.I; ++k) acc = fma(float(xr[k]), float(down_w[wrow + k]), acc);
        down_grouped[size_t(off + local_m0 + lm) * size_t(p.D) + size_t(col0 + ln)] = bfloat(acc);
    }
#endif
}

template <int BITS>
static inline void moe_grouped_down_q_impl(
    const device bfloat* inter_grouped,
    const device uchar* down_q,
    const device bfloat* down_s,
    const device bfloat* down_b,
    const device uint* expert_offsets,
    device bfloat* down_grouped,
    constant MoeParams& p,
    uint3 tgid,
    uint sgitg,
    uint lane,
    threadgroup bfloat* sB
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;
    uint e = tgid.z;
    if (e >= p.E) return;
    uint off = expert_offsets[e];
    uint cnt = expert_offsets[e + 1u] - off;
    uint local_m0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (local_m0 >= cnt || col0 >= p.D) return;

    uint m_rem = min(BM, cnt - local_m0);
    uint n_rem = min(BN, p.D - col0);
    uint tid = sgitg * 32u + lane;
    size_t e_row_base = size_t(e) * size_t(p.D);
    uint n_groups = p.I / 64u;

#if __METAL_VERSION__ >= 400
    using DevBf16T = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16T = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, metal::execution_simdgroups<4>> mm;
    auto cD = mm.template get_destination_cooperative_tensor<DevBf16T, TgBf16T, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) cD[i] = 0.0f;
    }
    device bfloat* x_base = const_cast<device bfloat*>(inter_grouped) + size_t(off + local_m0) * size_t(p.I);
    auto tB = TgBf16T(sB, dextents<int, 2>(int(BK), int(n_rem)), array<int, 2>{1, int(BK)});

    for (uint g = 0u; g < n_groups; ++g) {
        uint k0 = g * BK;
        dequant_tile_32x64<BITS>(down_q, down_s, down_b, sB, e_row_base, col0, p.D, p.I, g, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = DevBf16T(x_base + k0, dextents<int, 2>(int(BK), int(m_rem)), array<int, 2>{1, int(p.I)});
        mm.run(tA, tB, cD);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) {
            auto coord = cD.get_multidimensional_index(i);
            uint lm = uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (lm < m_rem && gn < p.D) {
                down_grouped[size_t(off + local_m0 + lm) * size_t(p.D) + size_t(gn)] = bfloat(cD[i]);
            }
        }
    }
#else
    uint k_bytes = (BITS == 8) ? p.I : (p.I >> 1);
    for (uint idx = tid; idx < m_rem * n_rem; idx += 128u) {
        uint lm = idx / n_rem;
        uint ln = idx % n_rem;
        const device bfloat* xr = inter_grouped + size_t(off + local_m0 + lm) * size_t(p.I);
        size_t full_row = e_row_base + size_t(col0 + ln);
        float acc = 0.0f;
        for (uint g = 0u; g < n_groups; ++g) {
            size_t gidx = full_row * size_t(n_groups) + size_t(g);
            float sc = float(down_s[gidx]), zr = float(down_b[gidx]);
            for (uint kk = 0u; kk < 64u; ++kk) {
                uint k = g * 64u + kk;
                float wv = (BITS == 8)
                    ? fma(float(down_q[full_row * size_t(k_bytes) + k]), sc, zr)
                    : fma(float(((k & 1u) == 0u) ? (down_q[full_row * size_t(k_bytes) + (k >> 1)] & 0xFu) : (down_q[full_row * size_t(k_bytes) + (k >> 1)] >> 4)), sc, zr);
                acc = fma(float(xr[k]), wv, acc);
            }
        }
        down_grouped[size_t(off + local_m0 + lm) * size_t(p.D) + size_t(col0 + ln)] = bfloat(acc);
    }
#endif
}

kernel void moe_grouped_down_q8(
    const device bfloat* inter_grouped [[buffer(0)]],
    const device uchar* down_q [[buffer(1)]],
    const device bfloat* down_s [[buffer(2)]],
    const device bfloat* down_b [[buffer(3)]],
    const device uint* expert_offsets [[buffer(4)]],
    device bfloat* down_grouped [[buffer(5)]],
    constant MoeParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sB[32 * 64];
    moe_grouped_down_q_impl<8>(inter_grouped, down_q, down_s, down_b, expert_offsets, down_grouped, p, tgid, sgitg, lane, sB);
}

kernel void moe_grouped_down_q4(
    const device bfloat* inter_grouped [[buffer(0)]],
    const device uchar* down_q [[buffer(1)]],
    const device bfloat* down_s [[buffer(2)]],
    const device bfloat* down_b [[buffer(3)]],
    const device uint* expert_offsets [[buffer(4)]],
    device bfloat* down_grouped [[buffer(5)]],
    constant MoeParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sB[32 * 64];
    moe_grouped_down_q_impl<4>(inter_grouped, down_q, down_s, down_b, expert_offsets, down_grouped, p, tgid, sgitg, lane, sB);
}
