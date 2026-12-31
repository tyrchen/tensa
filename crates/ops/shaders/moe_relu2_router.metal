// Shared backend-generic Sigmoid-Bias MoE Router and 2-Matrix ReLU^2 Sparse MoE Metal kernels
// (`BF16`, `NVFP4 [1,16]`, `MXFP8 [1,32]`, and `MLX-Affine Q4/Q8`) for `tensa-ops`
// (`clade:RFC-160`, `clade:PLAN-122`).

#include "tensa_bf16_compat.h"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

struct MoeSigmoidRouterParams {
    uint num_tokens;
    uint num_experts;
    uint top_k;
    uint n_group;
    uint topk_group;
    uint has_bias;
    uint norm_topk_prob;
    float route_scale;
    float norm_eps;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct MoeFusedRouterParams {
    uint num_tokens;
    uint hidden_dim;
    uint num_experts;
    uint top_k;
    uint n_group;
    uint topk_group;
    uint has_bias;
    uint norm_topk_prob;
    float route_scale;
    float norm_eps;
    uint pad0;
    uint pad1;
};

inline float4 moe_tg_bf16x4_to_f32x4(const threadgroup bf16_t* p) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
    return float4(*reinterpret_cast<const threadgroup bfloat4*>(p));
#else
    return float4(bf16_to_f32(p[0]), bf16_to_f32(p[1]), bf16_to_f32(p[2]), bf16_to_f32(p[3]));
#endif
}

struct Relu2ElemParams {
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct Add3RmsNormParams {
    uint num_tokens;
    uint hidden_dim;
    float eps;
    uint has_shared;
};

struct LogitsTopKParams {
    uint num_rows;
    uint vocab_size;
    uint top_k;
    uint num_chunks;
};

struct Relu2MoeParams {
    uint num_tokens;
    uint top_k;
    uint hidden_dim;
    uint inter_dim;
    uint num_experts;
    uint group_size;
    float outer_denom;
    uint pad0;
};

struct Relu2MoeTile {
    uint exp_id;
    uint cnt;
    uint p[8];
};

struct MlxMoeTile {
    uint exp_id;
    uint start;
    uint cnt;
    uint pad;
};

inline float relu2_f32_scalar(float x) {
    float r = max(x, 0.0f);
    return r * r;
}

inline float moe_sigmoid_f32(float x) {
    return (x >= -80.0f) ? (1.0f / (1.0f + precise::exp(-x))) : 0.0f;
}

inline float moe_q4_dot8(uint pk, float4 a0, float4 a1) {
    float4 w0 = float4(
        float(pk & 15u),
        float((pk >> 4u) & 15u),
        float((pk >> 8u) & 15u),
        float((pk >> 12u) & 15u)
    );
    float4 w1 = float4(
        float((pk >> 16u) & 15u),
        float((pk >> 20u) & 15u),
        float((pk >> 24u) & 15u),
        float((pk >> 28u) & 15u)
    );
    return dot(a0, w0) + dot(a1, w1);
}

inline float4 moe_decode_fp4_u16_f32(ushort pk) {
    ushort4 nibs = ushort4(pk, pk >> 4u, pk >> 8u, pk >> 12u) & 15u;
    ushort4 mag = nibs & 7u;
    ushort4 sign = (nibs & 8u) << 12u;
    ushort4 bits = select(ushort4(0x3800u) + (mag << 9u), ushort4(0x3800u), mag == 1u);
    bits = select(bits, ushort4(0u), mag == 0u);
    return float4(as_type<half4>(bits | sign));
}

inline float moe_e4m3_to_f32(uchar b) {
    uint sign = uint(b & 0x80u) << 24u;
    uint exp = (uint(b) >> 3u) & 0x0Fu;
    uint mant = uint(b) & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return as_type<float>(sign);
        float v = float(mant) * (1.0f / 512.0f);
        return (sign != 0u) ? -v : v;
    }
    if (exp == 15u && mant == 7u) return NAN;
    uint f_bits = sign | ((exp + 120u) << 23u) | (mant << 20u);
    return as_type<float>(f_bits);
}

inline float moe_ue8m0_to_f32(uchar e) {
    if (e == 0u) return as_type<float>(0x00400000u);
    if (e == 255u) return as_type<float>(0x7FC00000u);
    return as_type<float>(uint(e) << 23u);
}

// ============================================================================
// 1. Warp-Parallel Sigmoid + Bias Top-K Router (supports E <= 256, K <= 16,
//    optional group-limited routing `n_group / topk_group`)
//    Grid: (num_tokens, 1, 1), TG: (32, 1, 1)
// ============================================================================
kernel void moe_sigmoid_bias_router_bf16(
    const device bf16_t* Logits [[buffer(0)]],  // [T, E] BF16
    const device float* Bias [[buffer(1)]],     // [E] (dummy when has_bias == 0)
    device uint* TopKIdx [[buffer(2)]],         // [T, top_k]
    device float* TopKW [[buffer(3)]],          // [T, top_k]
    constant MoeSigmoidRouterParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.num_tokens || p.num_experts == 0u || p.num_experts > 256u
        || p.top_k == 0u || p.top_k > 16u || p.top_k > p.num_experts) {
        return;
    }

    const device bf16_t* lr = Logits + ulong(t) * p.num_experts;

    if (p.n_group <= 1u || p.topk_group >= p.n_group) {
        float sc[8];
        float ch[8];
        uint n_slots = (p.num_experts + 31u) >> 5;
        for (uint i = 0u; i < 8u; ++i) {
            uint e = lane + (i << 5);
            if (e < p.num_experts) {
                float s = moe_sigmoid_f32(bf16_to_f32(lr[e]));
                sc[i] = s;
                ch[i] = (p.has_bias != 0u) ? (s + Bias[e]) : s;
            } else {
                sc[i] = 0.0f;
                ch[i] = -INFINITY;
            }
        }

        uint sel_idx[16];
        float sel_w[16];
        float w_sum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            float lmax = -INFINITY;
            uint lbest_e = 0xFFFFFFFFu;
            for (uint i = 0u; i < n_slots; ++i) {
                uint e = lane + (i << 5);
                if (e < p.num_experts && ch[i] > lmax) {
                    lmax = ch[i];
                    lbest_e = e;
                }
            }
            float gmax = simd_max(lmax);
            uint cand = (lmax == gmax && lbest_e < p.num_experts) ? lbest_e : 0xFFFFFFFFu;
            uint win_e = simd_min(cand);
            float win_s = 0.0f;
            for (uint i = 0u; i < n_slots; ++i) {
                uint e = lane + (i << 5);
                if (e == win_e) {
                    win_s = sc[i];
                    ch[i] = -INFINITY;
                }
            }
            float bcast_s = simd_sum(win_s);
            sel_idx[k] = win_e;
            sel_w[k] = bcast_s;
            w_sum += bcast_s;
        }

        if (lane == 0u) {
            float mult = (p.norm_topk_prob != 0u)
                ? (p.route_scale / (w_sum + p.norm_eps))
                : p.route_scale;
            ulong out_base = ulong(t) * p.top_k;
            for (uint k = 0u; k < p.top_k; ++k) {
                TopKIdx[out_base + k] = sel_idx[k];
                TopKW[out_base + k] = sel_w[k] * mult;
            }
        }
        return;
    }

    if (lane != 0u) return;
    float scores[256];
    float choice[256];
    for (uint e = 0u; e < p.num_experts; ++e) {
        float s = moe_sigmoid_f32(bf16_to_f32(lr[e]));
        scores[e] = s;
        choice[e] = (p.has_bias != 0u) ? (s + Bias[e]) : s;
    }
    uint g_size = p.num_experts / p.n_group;
    float g_scores[64];
    bool g_allowed[64];
    for (uint g = 0u; g < p.n_group; ++g) {
        float top1 = -INFINITY;
        float top2 = -INFINITY;
        uint base = g * g_size;
        for (uint j = 0u; j < g_size; ++j) {
            float v = choice[base + j];
            if (v > top1) {
                top2 = top1;
                top1 = v;
            } else if (v > top2) {
                top2 = v;
            }
        }
        g_scores[g] = (g_size >= 2u) ? (top1 + top2) : top1;
        g_allowed[g] = false;
    }
    for (uint kg = 0u; kg < p.topk_group; ++kg) {
        uint best_g = 0u;
        float best_v = -INFINITY;
        for (uint g = 0u; g < p.n_group; ++g) {
            if (!g_allowed[g] && g_scores[g] > best_v) {
                best_v = g_scores[g];
                best_g = g;
            }
        }
        g_allowed[best_g] = true;
    }
    for (uint g = 0u; g < p.n_group; ++g) {
        if (!g_allowed[g]) {
            uint base = g * g_size;
            for (uint j = 0u; j < g_size; ++j) choice[base + j] = -INFINITY;
        }
    }
    bool picked[256];
    for (uint e = 0u; e < p.num_experts; ++e) picked[e] = false;
    uint sel_idx[16];
    float sel_w[16];
    float w_sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint best_e = 0u;
        float best_v = -INFINITY;
        bool found = false;
        for (uint e = 0u; e < p.num_experts; ++e) {
            if (!picked[e] && (!found || choice[e] > best_v)) {
                best_v = choice[e];
                best_e = e;
                found = true;
            }
        }
        picked[best_e] = true;
        sel_idx[k] = best_e;
        sel_w[k] = scores[best_e];
        w_sum += scores[best_e];
    }
    float mult = (p.norm_topk_prob != 0u)
        ? (p.route_scale / (w_sum + p.norm_eps))
        : p.route_scale;
    ulong out_base = ulong(t) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        TopKIdx[out_base + k] = sel_idx[k];
        TopKW[out_base + k] = sel_w[k] * mult;
    }
}

kernel void moe_sigmoid_bias_router_f32(
    const device float* Logits [[buffer(0)]],   // [T, E]
    const device float* Bias [[buffer(1)]],     // [E] (dummy when has_bias == 0)
    device uint* TopKIdx [[buffer(2)]],         // [T, top_k]
    device float* TopKW [[buffer(3)]],          // [T, top_k]
    constant MoeSigmoidRouterParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.num_tokens || p.num_experts == 0u || p.num_experts > 256u
        || p.top_k == 0u || p.top_k > 16u || p.top_k > p.num_experts) {
        return;
    }

    const device float* lr = Logits + ulong(t) * p.num_experts;

    // Fast warp-parallel path when n_group == 1 or all groups selected (Cascade-3, Inkling-2).
    if (p.n_group <= 1u || p.topk_group >= p.n_group) {
        float sc[8];
        float ch[8];
        uint n_slots = (p.num_experts + 31u) >> 5;
        for (uint i = 0u; i < 8u; ++i) {
            uint e = lane + (i << 5);
            if (e < p.num_experts) {
                float s = moe_sigmoid_f32(lr[e]);
                sc[i] = s;
                ch[i] = (p.has_bias != 0u) ? (s + Bias[e]) : s;
            } else {
                sc[i] = 0.0f;
                ch[i] = -INFINITY;
            }
        }

        uint sel_idx[16];
        float sel_w[16];
        float w_sum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            float lmax = -INFINITY;
            uint lbest_e = 0xFFFFFFFFu;
            for (uint i = 0u; i < n_slots; ++i) {
                uint e = lane + (i << 5);
                if (e < p.num_experts && ch[i] > lmax) {
                    lmax = ch[i];
                    lbest_e = e;
                }
            }
            float gmax = simd_max(lmax);
            uint cand = (lmax == gmax && lbest_e < p.num_experts) ? lbest_e : 0xFFFFFFFFu;
            uint win_e = simd_min(cand);
            float win_s = 0.0f;
            for (uint i = 0u; i < n_slots; ++i) {
                uint e = lane + (i << 5);
                if (e == win_e) {
                    win_s = sc[i];
                    ch[i] = -INFINITY;
                }
            }
            float bcast_s = simd_sum(win_s);
            sel_idx[k] = win_e;
            sel_w[k] = bcast_s;
            w_sum += bcast_s;
        }

        if (lane == 0u) {
            float mult = (p.norm_topk_prob != 0u)
                ? (p.route_scale / (w_sum + p.norm_eps))
                : p.route_scale;
            ulong out_base = ulong(t) * p.top_k;
            for (uint k = 0u; k < p.top_k; ++k) {
                TopKIdx[out_base + k] = sel_idx[k];
                TopKW[out_base + k] = sel_w[k] * mult;
            }
        }
        return;
    }

    // General group-limited routing path (n_group > 1 && topk_group < n_group).
    if (lane != 0u) return;
    float scores[256];
    float choice[256];
    for (uint e = 0u; e < p.num_experts; ++e) {
        float s = moe_sigmoid_f32(lr[e]);
        scores[e] = s;
        choice[e] = (p.has_bias != 0u) ? (s + Bias[e]) : s;
    }

    uint g_size = p.num_experts / p.n_group;
    float g_scores[64];
    bool g_allowed[64];
    for (uint g = 0u; g < p.n_group; ++g) {
        float top1 = -INFINITY;
        float top2 = -INFINITY;
        uint base = g * g_size;
        for (uint j = 0u; j < g_size; ++j) {
            float v = choice[base + j];
            if (v > top1) {
                top2 = top1;
                top1 = v;
            } else if (v > top2) {
                top2 = v;
            }
        }
        g_scores[g] = (g_size >= 2u) ? (top1 + top2) : top1;
        g_allowed[g] = false;
    }
    for (uint kg = 0u; kg < p.topk_group; ++kg) {
        uint best_g = 0u;
        float best_v = -INFINITY;
        for (uint g = 0u; g < p.n_group; ++g) {
            if (!g_allowed[g] && g_scores[g] > best_v) {
                best_v = g_scores[g];
                best_g = g;
            }
        }
        g_allowed[best_g] = true;
    }
    for (uint g = 0u; g < p.n_group; ++g) {
        if (!g_allowed[g]) {
            uint base = g * g_size;
            for (uint j = 0u; j < g_size; ++j) {
                choice[base + j] = -INFINITY;
            }
        }
    }

    bool picked[256];
    for (uint e = 0u; e < p.num_experts; ++e) picked[e] = false;
    uint sel_idx[16];
    float sel_w[16];
    float w_sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint best_e = 0u;
        float best_v = -INFINITY;
        bool found = false;
        for (uint e = 0u; e < p.num_experts; ++e) {
            if (!picked[e] && (!found || choice[e] > best_v)) {
                best_v = choice[e];
                best_e = e;
                found = true;
            }
        }
        picked[best_e] = true;
        sel_idx[k] = best_e;
        sel_w[k] = scores[best_e];
        w_sum += scores[best_e];
    }
    float mult = (p.norm_topk_prob != 0u)
        ? (p.route_scale / (w_sum + p.norm_eps))
        : p.route_scale;
    ulong out_base = ulong(t) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        TopKIdx[out_base + k] = sel_idx[k];
        TopKW[out_base + k] = sel_w[k] * mult;
    }
}

// ============================================================================
// 1b. Fused Single-Dispatch BF16 Linear + Sigmoid-Bias Top-K Router
//     Eliminates linear_bf16 + bf16_to_f32 + 2 barriers on T == 1 decode!
//     Grid: (num_tokens, 1, 1), TG: (256, 1, 1) (8 simdgroups)
// ============================================================================
kernel void moe_linear_sigmoid_bias_router_bf16(
    const device bf16_t* X [[buffer(0)]],       // [T, hidden_dim]
    const device bf16_t* GateW [[buffer(1)]],   // [E, hidden_dim]
    const device float* Bias [[buffer(2)]],     // [E] (dummy when has_bias == 0)
    device uint* TopKIdx [[buffer(3)]],         // [T, top_k]
    device float* TopKW [[buffer(4)]],          // [T, top_k]
    constant MoeFusedRouterParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.num_tokens || p.num_experts == 0u || p.num_experts > 256u
        || p.top_k == 0u || p.top_k > 16u || p.top_k > p.num_experts || p.hidden_dim == 0u) {
        return;
    }

    threadgroup uint2 x_s_u2[2048];
    threadgroup bf16_t* x_s = reinterpret_cast<threadgroup bf16_t*>(x_s_u2);
    threadgroup float tg_logits[256];

    const device bf16_t* xr = X + ulong(t) * p.hidden_dim;
    uint tid = (sgitg << 5) + lane;
    bool use_xs = (p.hidden_dim <= 4096u) && ((p.hidden_dim & 3u) == 0u) && (((ulong)xr & 7ul) == 0ul);
    if (use_xs) {
        for (uint i = tid * 4u; i < p.hidden_dim; i += 256u * 4u) {
            *reinterpret_cast<threadgroup uint2*>(x_s + i) =
                *reinterpret_cast<const device uint2*>(xr + i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool vec4 = ((p.hidden_dim & 3u) == 0u) && (((ulong)GateW & 7ul) == 0ul);
    uint k4 = p.hidden_dim >> 2;
    for (uint e0 = sgitg * 2u; e0 < p.num_experts; e0 += 16u) {
        uint e1 = e0 + 1u;
        bool has_e1 = (e1 < p.num_experts);
        const device bf16_t* w0 = GateW + ulong(e0) * p.hidden_dim;
        const device bf16_t* w1 = has_e1 ? (GateW + ulong(e1) * p.hidden_dim) : w0;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (vec4 && use_xs) {
            for (uint q = lane; q < k4; q += 32u) {
                uint c = q << 2;
                float4 xv = moe_tg_bf16x4_to_f32x4(x_s + c);
                acc0 += dot(xv, bf16x4_to_f32x4(w0 + c));
                if (has_e1) {
                    acc1 += dot(xv, bf16x4_to_f32x4(w1 + c));
                }
            }
        } else if (vec4 && (((ulong)xr & 7ul) == 0ul)) {
            for (uint q = lane; q < k4; q += 32u) {
                uint c = q << 2;
                float4 xv = bf16x4_to_f32x4(xr + c);
                acc0 += dot(xv, bf16x4_to_f32x4(w0 + c));
                if (has_e1) {
                    acc1 += dot(xv, bf16x4_to_f32x4(w1 + c));
                }
            }
        } else {
            for (uint c = lane; c < p.hidden_dim; c += 32u) {
                float xv = use_xs ? bf16_to_f32(x_s[c]) : bf16_to_f32(xr[c]);
                acc0 = fma(xv, bf16_to_f32(w0[c]), acc0);
                if (has_e1) {
                    acc1 = fma(xv, bf16_to_f32(w1[c]), acc1);
                }
            }
        }
        float s0 = simd_sum(acc0);
        float s1 = simd_sum(acc1);
        if (lane == 0u) {
            tg_logits[e0] = s0;
            if (has_e1) tg_logits[e1] = s1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg != 0u) return;

    if (p.n_group <= 1u || p.topk_group >= p.n_group) {
        float sc[8];
        float ch[8];
        uint n_slots = (p.num_experts + 31u) >> 5;
        for (uint i = 0u; i < 8u; ++i) {
            uint e = lane + (i << 5);
            if (e < p.num_experts) {
                float s = moe_sigmoid_f32(tg_logits[e]);
                sc[i] = s;
                ch[i] = (p.has_bias != 0u) ? (s + Bias[e]) : s;
            } else {
                sc[i] = 0.0f;
                ch[i] = -INFINITY;
            }
        }

        uint sel_idx[16];
        float sel_w[16];
        float w_sum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            float lmax = -INFINITY;
            uint lbest_e = 0xFFFFFFFFu;
            for (uint i = 0u; i < n_slots; ++i) {
                uint e = lane + (i << 5);
                if (e < p.num_experts && ch[i] > lmax) {
                    lmax = ch[i];
                    lbest_e = e;
                }
            }
            float gmax = simd_max(lmax);
            uint cand = (lmax == gmax && lbest_e < p.num_experts) ? lbest_e : 0xFFFFFFFFu;
            uint win_e = simd_min(cand);
            float win_s = 0.0f;
            for (uint i = 0u; i < n_slots; ++i) {
                uint e = lane + (i << 5);
                if (e == win_e) {
                    win_s = sc[i];
                    ch[i] = -INFINITY;
                }
            }
            float bcast_s = simd_sum(win_s);
            sel_idx[k] = win_e;
            sel_w[k] = bcast_s;
            w_sum += bcast_s;
        }

        if (lane == 0u) {
            float mult = (p.norm_topk_prob != 0u)
                ? (p.route_scale / (w_sum + p.norm_eps))
                : p.route_scale;
            ulong out_base = ulong(t) * p.top_k;
            for (uint k = 0u; k < p.top_k; ++k) {
                TopKIdx[out_base + k] = sel_idx[k];
                TopKW[out_base + k] = sel_w[k] * mult;
            }
        }
        return;
    }

    if (lane != 0u) return;
    float scores[256];
    float choice[256];
    for (uint e = 0u; e < p.num_experts; ++e) {
        float s = moe_sigmoid_f32(tg_logits[e]);
        scores[e] = s;
        choice[e] = (p.has_bias != 0u) ? (s + Bias[e]) : s;
    }
    uint g_size = p.num_experts / p.n_group;
    float g_scores[64];
    bool g_allowed[64];
    for (uint g = 0u; g < p.n_group; ++g) {
        float top1 = -INFINITY;
        float top2 = -INFINITY;
        uint base = g * g_size;
        for (uint j = 0u; j < g_size; ++j) {
            float v = choice[base + j];
            if (v > top1) {
                top2 = top1;
                top1 = v;
            } else if (v > top2) {
                top2 = v;
            }
        }
        g_scores[g] = (g_size >= 2u) ? (top1 + top2) : top1;
        g_allowed[g] = false;
    }
    for (uint kg = 0u; kg < p.topk_group; ++kg) {
        uint best_g = 0u;
        float best_v = -INFINITY;
        for (uint g = 0u; g < p.n_group; ++g) {
            if (!g_allowed[g] && g_scores[g] > best_v) {
                best_v = g_scores[g];
                best_g = g;
            }
        }
        g_allowed[best_g] = true;
    }
    for (uint g = 0u; g < p.n_group; ++g) {
        if (!g_allowed[g]) {
            uint base = g * g_size;
            for (uint j = 0u; j < g_size; ++j) {
                choice[base + j] = -INFINITY;
            }
        }
    }
    bool picked[256];
    for (uint e = 0u; e < p.num_experts; ++e) picked[e] = false;
    uint sel_idx[16];
    float sel_w[16];
    float w_sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint best_e = 0u;
        float best_v = -INFINITY;
        bool found = false;
        for (uint e = 0u; e < p.num_experts; ++e) {
            if (!picked[e] && (!found || choice[e] > best_v)) {
                best_v = choice[e];
                best_e = e;
                found = true;
            }
        }
        picked[best_e] = true;
        sel_idx[k] = best_e;
        sel_w[k] = scores[best_e];
        w_sum += scores[best_e];
    }
    float mult = (p.norm_topk_prob != 0u)
        ? (p.route_scale / (w_sum + p.norm_eps))
        : p.route_scale;
    ulong out_base = ulong(t) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        TopKIdx[out_base + k] = sel_idx[k];
        TopKW[out_base + k] = sel_w[k] * mult;
    }
}

// ============================================================================
// 2. Standalone Elementwise Squared ReLU (`relu2`)
// ============================================================================
kernel void relu2_bf16(
    const device bf16_t* X [[buffer(0)]],
    device bf16_t* Y [[buffer(1)]],
    constant Relu2ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    Y[gid] = f32_to_bf16(relu2_f32_scalar(bf16_to_f32(X[gid])));
}

kernel void relu2_f32(
    const device float* X [[buffer(0)]],
    device float* Y [[buffer(1)]],
    constant Relu2ElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    Y[gid] = relu2_f32_scalar(X[gid]);
}

// Fused FP32 + BF16 -> BF16 elementwise add (merges MoE routed F32 output + shared BF16 output
// into a single dispatch and eliminates an intermediate f32_to_bf16 barrier).
kernel void add_f32_bf16_to_bf16(
    const device float* A [[buffer(0)]],
    const device bf16_t* B [[buffer(1)]],
    device bf16_t* Out [[buffer(2)]],
    constant Relu2ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint i0 = gid << 2;
    if (i0 + 3u < p.count) {
        float4 a = *reinterpret_cast<const device float4*>(A + i0);
        float4 b = bf16x4_to_f32x4(B + i0);
        float4 s = a + b;
        Out[i0]      = f32_to_bf16(s.x);
        Out[i0 + 1u] = f32_to_bf16(s.y);
        Out[i0 + 2u] = f32_to_bf16(s.z);
        Out[i0 + 3u] = f32_to_bf16(s.w);
    } else {
        for (uint i = i0; i < p.count && i < i0 + 4u; ++i) {
            Out[i] = f32_to_bf16(A[i] + bf16_to_f32(B[i]));
        }
    }
}

// Fused 3-way residual add + next pre-RMSNorm for MoE layers:
//   h_new = hidden_bf16 + routed_f32 (+ shared_bf16 if has_shared != 0)
//   HiddenInOut = bf16(h_new), NormOut = bf16(h_new * rsqrt(mean(h_new^2) + eps) * NormW)
// Eliminates `add_f32_bf16_to_bf16` + 1 barrier + `delta_bf16` round-trip per MoE layer!
// Grid: (num_tokens, 1, 1), TG: (256, 1, 1) (8 simdgroups).
kernel void add3_f32_bf16_rmsnorm_bf16(
    device bf16_t* Hidden [[buffer(0)]],         // [T, D] in-place residual stream
    const device float* Routed [[buffer(1)]],    // [T, D] F32 routed MoE output
    const device bf16_t* Shared [[buffer(2)]],   // [T, D] BF16 shared expert output (dummy if !has_shared)
    const device bf16_t* NormW [[buffer(3)]],    // [D] BF16 next-layer RMSNorm weight
    device bf16_t* NormOut [[buffer(4)]],        // [T, D] BF16 normalized output
    constant Add3RmsNormParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.num_tokens || p.hidden_dim == 0u) return;

    uint tid = (sgitg << 5) + lane;
    ulong row_off = ulong(t) * p.hidden_dim;
    device bf16_t* h_row = Hidden + row_off;
    const device float* r_row = Routed + row_off;
    const device bf16_t* s_row = Shared + row_off;
    device bf16_t* o_row = NormOut + row_off;

    threadgroup float sg_sq[8];

    // Single-pass zero-reload fast path for D <= 3072 multiple of 4 (Cascade-3: D == 2688, <= 3 float4/thread).
    if (p.hidden_dim <= 3072u
        && (p.hidden_dim & 3u) == 0u
        && (((ulong)r_row) & 15ul) == 0ul
        && (((ulong)h_row | (ulong)s_row | (ulong)NormW) & 7ul) == 0ul) {
        uint d4 = p.hidden_dim >> 2;
        float4 hv[3];
        float sum_sq = 0.0f;
        const device float4* r4 = reinterpret_cast<const device float4*>(r_row);

        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 3u; ++it) {
            uint q = tid + (it << 8);
            if (q < d4) {
                uint c = q << 2;
                float4 h = bf16x4_to_f32x4(h_row + c) + r4[q];
                if (p.has_shared != 0u) {
                    h += bf16x4_to_f32x4(s_row + c);
                }
                hv[it] = h;
                h_row[c]      = f32_to_bf16(h.x);
                h_row[c + 1u] = f32_to_bf16(h.y);
                h_row[c + 2u] = f32_to_bf16(h.z);
                h_row[c + 3u] = f32_to_bf16(h.w);
                sum_sq += dot(h, h);
            }
        }

        float w_sum = simd_sum(sum_sq);
        if (lane == 0u) sg_sq[sgitg] = w_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_sq = (sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])
                     + (sg_sq[4] + sg_sq[5]) + (sg_sq[6] + sg_sq[7]);
        float rstd = rsqrt(tot_sq / float(p.hidden_dim) + p.eps);

        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 3u; ++it) {
            uint q = tid + (it << 8);
            if (q < d4) {
                uint c = q << 2;
                float4 nw = bf16x4_to_f32x4(NormW + c) * rstd;
                float4 out_v = hv[it] * nw;
                o_row[c]      = f32_to_bf16(out_v.x);
                o_row[c + 1u] = f32_to_bf16(out_v.y);
                o_row[c + 2u] = f32_to_bf16(out_v.z);
                o_row[c + 3u] = f32_to_bf16(out_v.w);
            }
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint c = tid; c < p.hidden_dim; c += 256u) {
        float h = bf16_to_f32(h_row[c]) + r_row[c];
        if (p.has_shared != 0u) h += bf16_to_f32(s_row[c]);
        h_row[c] = f32_to_bf16(h);
        sum_sq = fma(h, h, sum_sq);
    }
    float w_sum = simd_sum(sum_sq);
    if (lane == 0u) sg_sq[sgitg] = w_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq = (sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])
                 + (sg_sq[4] + sg_sq[5]) + (sg_sq[6] + sg_sq[7]);
    float rstd = rsqrt(tot_sq / float(p.hidden_dim) + p.eps);
    for (uint c = tid; c < p.hidden_dim; c += 256u) {
        o_row[c] = f32_to_bf16(bf16_to_f32(h_row[c]) * rstd * bf16_to_f32(NormW[c]));
    }
}

// ============================================================================
// 2b. Exact 2-Stage GPU Top-K over BF16 Logits (`K <= 64`, `M = 1..=8`)
//     Eliminates 512 KB/token D2H logits copy and 131K-vocab CPU scan in Studio
//     sampling and multi-token speculative verification!
//     Pass 1: Grid (num_chunks, num_rows, 1), TG (128, 1, 1) (4096 vocab/chunk)
//     Pass 2: Grid (1, num_rows, 1),          TG (128, 1, 1)
// ============================================================================
kernel void bf16_logits_topk_pass1_f32(
    const device bf16_t* Logits [[buffer(0)]],   // [M, V]
    device float* PartVals [[buffer(1)]],        // [M, num_chunks, K]
    device uint* PartIdxs [[buffer(2)]],         // [M, num_chunks, K]
    constant LogitsTopKParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x;
    uint row = tgid.y;
    if (chunk >= p.num_chunks || row >= p.num_rows || p.top_k == 0u || p.top_k > 64u) return;

    uint tid = (sgitg << 5) + lane;
    uint base = chunk * 4096u;
    uint len = (base < p.vocab_size) ? min(4096u, p.vocab_size - base) : 0u;
    const device bf16_t* src = Logits + ulong(row) * p.vocab_size + base;

    threadgroup float s_v[4096];
    threadgroup float sg_val[4];
    threadgroup uint sg_idx[4];

    for (uint i = tid; i < 4096u; i += 128u) {
        if (i < len) {
            float v = bf16_to_f32(src[i]);
            s_v[i] = isfinite(v) ? v : -INFINITY;
        } else {
            s_v[i] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong out_base = (ulong(row) * p.num_chunks + chunk) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        float lv = -INFINITY;
        uint li = 0xFFFFFFFFu;
        for (uint i = tid; i < len; i += 128u) {
            float v = s_v[i];
            if (v > lv) {
                lv = v;
                li = i;
            }
        }
        float wmax = simd_max(lv);
        uint w_cand = (lv == wmax && li < len) ? li : 0xFFFFFFFFu;
        uint w_idx = simd_min(w_cand);
        if (lane == 0u) {
            sg_val[sgitg] = wmax;
            sg_idx[sgitg] = w_idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = -INFINITY;
            uint bi = 0xFFFFFFFFu;
            for (uint s = 0u; s < 4u; ++s) {
                if (sg_idx[s] < len && (sg_val[s] > bv || (sg_val[s] == bv && sg_idx[s] < bi))) {
                    bv = sg_val[s];
                    bi = sg_idx[s];
                }
            }
            PartVals[out_base + k] = bv;
            PartIdxs[out_base + k] = (bi < len) ? (base + bi) : 0xFFFFFFFFu;
            if (bi < len) s_v[bi] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void bf16_logits_topk_pass2_f32(
    device float* PartVals [[buffer(0)]],        // [M, num_chunks, K] (consumed in place)
    const device uint* PartIdxs [[buffer(1)]],   // [M, num_chunks, K]
    device float* OutVals [[buffer(2)]],         // [M, K]
    device uint* OutIdxs [[buffer(3)]],          // [M, K]
    constant LogitsTopKParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.y;
    if (row >= p.num_rows || p.top_k == 0u || p.top_k > 64u) return;

    uint tid = (sgitg << 5) + lane;
    uint total = p.num_chunks * p.top_k;
    device float* pv = PartVals + ulong(row) * total;
    const device uint* pi = PartIdxs + ulong(row) * total;
    ulong out_base = ulong(row) * p.top_k;

    threadgroup float sg_val[4];
    threadgroup uint sg_tok[4];
    threadgroup uint sg_pos[4];

    for (uint k = 0u; k < p.top_k; ++k) {
        float lv = -INFINITY;
        uint ltok = 0xFFFFFFFFu;
        uint lpos = 0xFFFFFFFFu;
        for (uint i = tid; i < total; i += 128u) {
            float v = pv[i];
            uint tk = pi[i];
            if (tk < p.vocab_size && (v > lv || (v == lv && tk < ltok))) {
                lv = v;
                ltok = tk;
                lpos = i;
            }
        }
        float wmax = simd_max(lv);
        uint w_cand = (lv == wmax && ltok < p.vocab_size) ? ltok : 0xFFFFFFFFu;
        uint w_tok = simd_min(w_cand);
        uint w_pos = simd_min((ltok == w_tok && lv == wmax) ? lpos : 0xFFFFFFFFu);
        if (lane == 0u) {
            sg_val[sgitg] = wmax;
            sg_tok[sgitg] = w_tok;
            sg_pos[sgitg] = w_pos;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = -INFINITY;
            uint btok = 0xFFFFFFFFu;
            uint bpos = 0xFFFFFFFFu;
            for (uint s = 0u; s < 4u; ++s) {
                if (sg_tok[s] < p.vocab_size
                    && (sg_val[s] > bv || (sg_val[s] == bv && sg_tok[s] < btok))) {
                    bv = sg_val[s];
                    btok = sg_tok[s];
                    bpos = sg_pos[s];
                }
            }
            OutVals[out_base + k] = bv;
            OutIdxs[out_base + k] = (btok < p.vocab_size) ? btok : 0u;
            if (bpos < total) pv[bpos] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 3. BF16 2-Matrix ReLU^2 MoE (Official BF16 & Synthetic Parity)
//    - Up+ReLU^2: Grid (ceil(inter / 4), num_tokens * top_k, 1), TG (128, 1, 1)
//    - Down+Comb: Grid (ceil(hidden / 4), num_tokens, 1),        TG (128, 1, 1)
// ============================================================================
kernel void bf16_moe_up_relu2_bf16(
    const device bf16_t* X [[buffer(0)]],       // [T, hidden_dim]
    const device bf16_t* W1 [[buffer(1)]],      // [E, inter_dim, hidden_dim]
    const device uint* TopKIdx [[buffer(2)]],   // [T, top_k]
    device bf16_t* Inter [[buffer(3)]],         // [T, top_k, inter_dim]
    constant Relu2MoeParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint inter_row = tgid.x * 4u + sgitg;
    uint pair_idx = tgid.y;
    if (inter_row >= p.inter_dim || pair_idx >= p.num_tokens * p.top_k) return;

    uint tok = pair_idx / p.top_k;
    uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (lane == 0u) Inter[ulong(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(0.0f);
        return;
    }

    const device bf16_t* xr = X + ulong(tok) * p.hidden_dim;
    const device bf16_t* wr = W1 + (ulong(exp_id) * p.inter_dim + inter_row) * p.hidden_dim;
    float acc = 0.0f;
    for (uint k = lane; k < p.hidden_dim; k += 32u) {
        acc = fma(bf16_to_f32(xr[k]), bf16_to_f32(wr[k]), acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        Inter[ulong(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(relu2_f32_scalar(total));
    }
}

kernel void bf16_moe_down_combine_f32(
    const device bf16_t* Inter [[buffer(0)]],   // [T, top_k, inter_dim]
    const device bf16_t* W2 [[buffer(1)]],      // [E, hidden_dim, inter_dim]
    const device uint* TopKIdx [[buffer(2)]],   // [T, top_k]
    const device float* TopKW [[buffer(3)]],    // [T, top_k]
    device float* Out [[buffer(4)]],            // [T, hidden_dim]
    constant Relu2MoeParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint out_row = tgid.x * 4u + sgitg;
    uint tok = tgid.y;
    if (out_row >= p.hidden_dim || tok >= p.num_tokens) return;

    float sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw = TopKW[pair_idx];
        const device bf16_t* ir = Inter + ulong(pair_idx) * p.inter_dim;
        const device bf16_t* wr = W2 + (ulong(exp_id) * p.hidden_dim + out_row) * p.inter_dim;
        float acc = 0.0f;
        for (uint c = lane; c < p.inter_dim; c += 32u) {
            acc = fma(bf16_to_f32(ir[c]), bf16_to_f32(wr[c]), acc);
        }
        sum = fma(simd_sum(acc), rw, sum);
    }
    if (lane == 0u) {
        Out[ulong(tok) * p.hidden_dim + out_row] = sum;
    }
}

// ============================================================================
// 4. NVFP4 [1,16] & MXFP8 [1,32] 2-Matrix ReLU^2 MoE Up Projections
//    (Down+Combine & Grouped Down reuse existing `nvfp4_moe_down_*` / `mxfp8_moe_down_*`!)
// ============================================================================
kernel void nvfp4_moe_up_relu2_bf16(
    const device bf16_t* X [[buffer(0)]],       // [T, hidden_dim]
    const device uchar* W1 [[buffer(1)]],       // [E, inter_dim, hidden_dim/2]
    const device uchar* WS1 [[buffer(2)]],      // [E, inter_dim, hidden_dim/16]
    const device float* Amax [[buffer(3)]],     // [E]
    const device uint* TopKIdx [[buffer(4)]],   // [T, top_k]
    device bf16_t* Inter [[buffer(5)]],         // [T, top_k, inter_dim]
    constant Relu2MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint inter_row = tgid.x * 4u + sgitg;
    uint pair_idx = tgid.y;
    if (inter_row >= p.inter_dim || pair_idx >= p.num_tokens * p.top_k) return;

    uint tok = pair_idx / p.top_k;
    uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (lane == 0u) Inter[ulong(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(0.0f);
        return;
    }

    float outer_scale = Amax[exp_id] / p.outer_denom;
    ulong row_idx = ulong(exp_id) * p.inter_dim + inter_row;
    const device ushort* w_row = reinterpret_cast<const device ushort*>(W1 + row_idx * (p.hidden_dim >> 1));
    const device uchar* s_row = WS1 + row_idx * (p.hidden_dim >> 4);
    const device bf16_t* x_row = X + ulong(tok) * p.hidden_dim;

    float acc = 0.0f;
    uint num_blocks = p.hidden_dim >> 4;
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        float sc = moe_e4m3_to_f32(s_row[blk]);
        uint k0 = blk << 4;
        ushort4 wp = *reinterpret_cast<const device ushort4*>(w_row + (blk << 2));
        float bdot = dot(bf16x4_to_f32x4(x_row + k0),       moe_decode_fp4_u16_f32(wp.x))
                   + dot(bf16x4_to_f32x4(x_row + k0 + 4u),  moe_decode_fp4_u16_f32(wp.y))
                   + dot(bf16x4_to_f32x4(x_row + k0 + 8u),  moe_decode_fp4_u16_f32(wp.z))
                   + dot(bf16x4_to_f32x4(x_row + k0 + 12u), moe_decode_fp4_u16_f32(wp.w));
        acc = fma(bdot, sc, acc);
    }
    float total = simd_sum(acc) * outer_scale;
    if (lane == 0u) {
        Inter[ulong(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(relu2_f32_scalar(total));
    }
}

kernel void nvfp4_moe_up_relu2_grouped_bf16(
    const device bf16_t* X [[buffer(0)]],
    const device uchar* W1 [[buffer(1)]],
    const device uchar* WS1 [[buffer(2)]],
    const device float* Amax [[buffer(3)]],
    const device Relu2MoeTile* Tiles [[buffer(4)]],
    const device uint* TileCount [[buffer(5)]],
    device bf16_t* Inter [[buffer(6)]],
    constant Relu2MoeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= TileCount[2]) return;
    uint inter_row = tgid.x * 4u + sgitg;
    if (inter_row >= p.inter_dim) return;

    Relu2MoeTile tile = Tiles[tile_idx];
    uint exp_id = tile.exp_id;
    uint cnt = min(tile.cnt, 8u);
    float outer_scale = Amax[exp_id] / p.outer_denom;

    ulong row_idx = ulong(exp_id) * p.inter_dim + inter_row;
    const device ushort* w_row = reinterpret_cast<const device ushort*>(W1 + row_idx * (p.hidden_dim >> 1));
    const device uchar* s_row = WS1 + row_idx * (p.hidden_dim >> 4);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint num_blocks = p.hidden_dim >> 4;
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        float sc = moe_e4m3_to_f32(s_row[blk]);
        uint k0 = blk << 4;
        ushort4 wp = *reinterpret_cast<const device ushort4*>(w_row + (blk << 2));
        float4 w0 = moe_decode_fp4_u16_f32(wp.x);
        float4 w1 = moe_decode_fp4_u16_f32(wp.y);
        float4 w2 = moe_decode_fp4_u16_f32(wp.z);
        float4 w3 = moe_decode_fp4_u16_f32(wp.w);
        for (uint ti = 0u; ti < cnt; ++ti) {
            uint tok = tile.p[ti] / p.top_k;
            const device bf16_t* xr = X + ulong(tok) * p.hidden_dim + k0;
            float bdot = dot(bf16x4_to_f32x4(xr),       w0)
                       + dot(bf16x4_to_f32x4(xr + 4u),  w1)
                       + dot(bf16x4_to_f32x4(xr + 8u),  w2)
                       + dot(bf16x4_to_f32x4(xr + 12u), w3);
            acc[ti] = fma(bdot, sc, acc[ti]);
        }
    }
    for (uint ti = 0u; ti < cnt; ++ti) {
        float total = simd_sum(acc[ti]) * outer_scale;
        if (lane == 0u) {
            Inter[ulong(tile.p[ti]) * p.inter_dim + inter_row] =
                f32_to_bf16(relu2_f32_scalar(total));
        }
    }
}

kernel void mxfp8_moe_up_relu2_bf16(
    const device bf16_t* X [[buffer(0)]],       // [T, hidden_dim]
    const device uchar* W1 [[buffer(1)]],       // [E, inter_dim, hidden_dim]
    const device uchar* WS1 [[buffer(2)]],      // [E, inter_dim, hidden_dim/32]
    const device uint* TopKIdx [[buffer(3)]],   // [T, top_k]
    device bf16_t* Inter [[buffer(4)]],         // [T, top_k, inter_dim]
    constant Relu2MoeParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint inter_row = tgid.x * 4u + sgitg;
    uint pair_idx = tgid.y;
    if (inter_row >= p.inter_dim || pair_idx >= p.num_tokens * p.top_k) return;

    uint tok = pair_idx / p.top_k;
    uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (lane == 0u) Inter[ulong(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(0.0f);
        return;
    }

    ulong row_idx = ulong(exp_id) * p.inter_dim + inter_row;
    const device uchar* w_row = W1 + row_idx * p.hidden_dim;
    const device uchar* s_row = WS1 + row_idx * (p.hidden_dim >> 5);
    const device bf16_t* x_row = X + ulong(tok) * p.hidden_dim;

    float acc = 0.0f;
    uint num_blocks = p.hidden_dim >> 5;
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        float sc = moe_ue8m0_to_f32(s_row[blk]);
        uint k0 = blk << 5;
        float bdot = 0.0f;
        for (uint q = 0u; q < 32u; q += 4u) {
            float4 av = bf16x4_to_f32x4(x_row + k0 + q);
            float4 wv = float4(
                moe_e4m3_to_f32(w_row[k0 + q]),
                moe_e4m3_to_f32(w_row[k0 + q + 1u]),
                moe_e4m3_to_f32(w_row[k0 + q + 2u]),
                moe_e4m3_to_f32(w_row[k0 + q + 3u])
            );
            bdot += dot(av, wv);
        }
        acc = fma(bdot, sc, acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        Inter[ulong(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(relu2_f32_scalar(total));
    }
}

// ============================================================================
// 5. MLX-Affine Q4 / Q8 3D Stacked ReLU^2 MoE (`switch_mlp.{fc1,fc2}`)
//    Layout: W_q [E, out, in * bits / 8], Scales/Biases [E, out, in / G] BF16
// ============================================================================
inline float moe_sub8_sum(float v) {
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float moe_q4_dot8_fast(uint pk, float4 a0, float4 a1) {
    float4 w0 = float4(
        float(pk & 15u),
        float((pk >> 4u) & 15u),
        float((pk >> 8u) & 15u),
        float((pk >> 12u) & 15u)
    );
    float4 w1 = float4(
        float((pk >> 16u) & 15u),
        float((pk >> 20u) & 15u),
        float((pk >> 24u) & 15u),
        float((pk >> 28u) & 15u)
    );
    return dot(a0, w0) + dot(a1, w1);
}

inline float mlx_q8_dot_row(
    const device bf16_t* xr,
    const device uchar* wq_row,
    const device bf16_t* sc_row,
    const device bf16_t* zr_row,
    uint in_dim,
    uint g_shift,
    uint lane
) {
    float acc = 0.0f;
    uint num_quads = in_dim >> 2;
    for (uint q = lane; q < num_quads; q += 32u) {
        uint k0 = q << 2;
        uint g = k0 >> g_shift;
        float4 a0 = bf16x4_to_f32x4(xr + k0);
        float xsum = (a0.x + a0.y) + (a0.z + a0.w);
        uchar4 wv = *reinterpret_cast<const device uchar4*>(wq_row + k0);
        float d = dot(a0, float4(wv));
        acc = fma(d, bf16_to_f32(sc_row[g]), fma(xsum, bf16_to_f32(zr_row[g]), acc));
    }
    return simd_sum(acc);
}

// High-occupancy NR=2 (8 rows/TG), zero TG SRAM, 128-bit `uint4` (32-nibble) 4-bit Up+ReLU^2
// for T == 1 decode.
// Grid: (ceil(inter_dim / 8), num_tokens * top_k, 1), TG: (128, 1, 1)
kernel void mlx_moe_up_relu2_4b_bf16(
    const device bf16_t* X [[buffer(0)]],
    const device uchar* W1Q [[buffer(1)]],
    const device bf16_t* S1 [[buffer(2)]],
    const device bf16_t* Z1 [[buffer(3)]],
    const device uint* TopKIdx [[buffer(4)]],
    device bf16_t* Inter [[buffer(5)]],
    constant Relu2MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid.x * 4u + sgitg) * 2u;
    uint pair_idx = tgid.y;
    if (row0 >= p.inter_dim || pair_idx >= p.num_tokens * p.top_k) return;

    uint tok = pair_idx / p.top_k;
    uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (lane == 0u) {
            Inter[ulong(pair_idx) * p.inter_dim + row0] = f32_to_bf16(0.0f);
            if (row0 + 1u < p.inter_dim) {
                Inter[ulong(pair_idx) * p.inter_dim + row0 + 1u] = f32_to_bf16(0.0f);
            }
        }
        return;
    }

    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.inter_dim - 1u);
    uint g_shift = ctz(p.group_size);
    uint n_grps = p.hidden_dim >> g_shift;
    ulong packed_cols = ulong(p.hidden_dim >> 1);
    ulong base0 = (ulong(exp_id) * p.inter_dim + r0);
    ulong base1 = (ulong(exp_id) * p.inter_dim + r1);

    const device bf16_t* xr = X + ulong(tok) * p.hidden_dim;
    const device uchar* w0 = W1Q + base0 * packed_cols;
    const device uchar* w1 = W1Q + base1 * packed_cols;
    const device bf16_t* s0 = S1 + base0 * n_grps;
    const device bf16_t* s1 = S1 + base1 * n_grps;
    const device bf16_t* z0 = Z1 + base0 * n_grps;
    const device bf16_t* z1 = Z1 + base1 * n_grps;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (p.group_size >= 64u && (p.hidden_dim & 31u) == 0u
        && (((ulong)w0 | (ulong)w1) & 15ul) == 0ul && (((ulong)xr & 7ul) == 0ul)) {
        uint num_h32 = p.hidden_dim >> 5;
        for (uint h32 = lane; h32 < num_h32; h32 += 32u) {
            uint k0 = h32 << 5;
            uint g = k0 >> g_shift;
            uint p_idx = h32 << 4;
            uint4 pk0 = *reinterpret_cast<const device uint4*>(w0 + p_idx);
            uint4 pk1 = *reinterpret_cast<const device uint4*>(w1 + p_idx);

            float4 x0 = bf16x4_to_f32x4(xr + k0);
            float4 x1 = bf16x4_to_f32x4(xr + k0 + 4u);
            float4 x2 = bf16x4_to_f32x4(xr + k0 + 8u);
            float4 x3 = bf16x4_to_f32x4(xr + k0 + 12u);
            float xsum = ((x0.x + x0.y) + (x0.z + x0.w))
                       + ((x1.x + x1.y) + (x1.z + x1.w))
                       + ((x2.x + x2.y) + (x2.z + x2.w))
                       + ((x3.x + x3.y) + (x3.z + x3.w));
            float d0 = moe_q4_dot8_fast(pk0.x, x0, x1) + moe_q4_dot8_fast(pk0.y, x2, x3);
            float d1 = moe_q4_dot8_fast(pk1.x, x0, x1) + moe_q4_dot8_fast(pk1.y, x2, x3);

            x0 = bf16x4_to_f32x4(xr + k0 + 16u);
            x1 = bf16x4_to_f32x4(xr + k0 + 20u);
            x2 = bf16x4_to_f32x4(xr + k0 + 24u);
            x3 = bf16x4_to_f32x4(xr + k0 + 28u);
            xsum += ((x0.x + x0.y) + (x0.z + x0.w))
                  + ((x1.x + x1.y) + (x1.z + x1.w))
                  + ((x2.x + x2.y) + (x2.z + x2.w))
                  + ((x3.x + x3.y) + (x3.z + x3.w));
            d0 += moe_q4_dot8_fast(pk0.z, x0, x1) + moe_q4_dot8_fast(pk0.w, x2, x3);
            d1 += moe_q4_dot8_fast(pk1.z, x0, x1) + moe_q4_dot8_fast(pk1.w, x2, x3);

            acc0 = fma(d0, bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(z0[g]), acc0));
            acc1 = fma(d1, bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(z1[g]), acc1));
        }
    } else if (p.group_size >= 64u && (p.hidden_dim & 15u) == 0u && (((ulong)w0 | (ulong)w1) & 7ul) == 0ul) {
        uint num_h16 = p.hidden_dim >> 4;
        for (uint h16 = lane; h16 < num_h16; h16 += 32u) {
            uint k0 = h16 << 4;
            uint g = k0 >> g_shift;
            float4 x0 = bf16x4_to_f32x4(xr + k0);
            float4 x1 = bf16x4_to_f32x4(xr + k0 + 4u);
            float4 x2 = bf16x4_to_f32x4(xr + k0 + 8u);
            float4 x3 = bf16x4_to_f32x4(xr + k0 + 12u);
            float xsum = ((x0.x + x0.y) + (x0.z + x0.w))
                       + ((x1.x + x1.y) + (x1.z + x1.w))
                       + ((x2.x + x2.y) + (x2.z + x2.w))
                       + ((x3.x + x3.y) + (x3.z + x3.w));
            uint p_idx = h16 << 3;
            uint2 pk0 = *reinterpret_cast<const device uint2*>(w0 + p_idx);
            uint2 pk1 = *reinterpret_cast<const device uint2*>(w1 + p_idx);
            float d0 = moe_q4_dot8_fast(pk0.x, x0, x1) + moe_q4_dot8_fast(pk0.y, x2, x3);
            float d1 = moe_q4_dot8_fast(pk1.x, x0, x1) + moe_q4_dot8_fast(pk1.y, x2, x3);
            acc0 = fma(d0, bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(z0[g]), acc0));
            acc1 = fma(d1, bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(z1[g]), acc1));
        }
    } else {
        uint num_octs = p.hidden_dim >> 3;
        for (uint oct = lane; oct < num_octs; oct += 32u) {
            uint k0 = oct << 3;
            uint g = k0 >> g_shift;
            float4 a0 = bf16x4_to_f32x4(xr + k0);
            float4 a1 = bf16x4_to_f32x4(xr + k0 + 4u);
            float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
            uint pk0 = *reinterpret_cast<const device uint*>(w0 + (oct << 2));
            uint pk1 = *reinterpret_cast<const device uint*>(w1 + (oct << 2));
            acc0 = fma(moe_q4_dot8_fast(pk0, a0, a1), bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(z0[g]), acc0));
            acc1 = fma(moe_q4_dot8_fast(pk1, a0, a1), bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(z1[g]), acc1));
        }
    }

    float t0 = simd_sum(acc0);
    float t1 = simd_sum(acc1);
    if (lane == 0u) {
        Inter[ulong(pair_idx) * p.inter_dim + row0] = f32_to_bf16(relu2_f32_scalar(t0));
        if (row0 + 1u < p.inter_dim) {
            Inter[ulong(pair_idx) * p.inter_dim + row0 + 1u] = f32_to_bf16(relu2_f32_scalar(t1));
        }
    }
}

// High-occupancy NR=2 (8 rows/TG), zero TG SRAM, full-warp coalesced 128-bit `uint4` Down+Combine
// for T == 1 decode. Zero inner-loop barriers, maximum occupancy across all 20 GPU cores.
// Grid: (ceil(hidden_dim / 8), num_tokens, 1), TG: (128, 1, 1)
kernel void mlx_moe_down_combine_4b_f32(
    const device bf16_t* Inter [[buffer(0)]],
    const device uchar* W2Q [[buffer(1)]],
    const device bf16_t* S2 [[buffer(2)]],
    const device bf16_t* Z2 [[buffer(3)]],
    const device uint* TopKIdx [[buffer(4)]],
    const device float* TopKW [[buffer(5)]],
    device float* Out [[buffer(6)]],
    constant Relu2MoeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid.x * 4u + sgitg) * 2u;
    uint tok = tgid.y;
    if (row0 >= p.hidden_dim || tok >= p.num_tokens) return;

    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.hidden_dim - 1u);
    uint g_shift = ctz(p.group_size);
    uint n_grps = p.inter_dim >> g_shift;
    ulong packed_cols = ulong(p.inter_dim >> 1);
    bool fast32 = (p.group_size >= 64u) && ((p.inter_dim & 31u) == 0u)
        && ((packed_cols & 15ul) == 0ul) && (((ulong)W2Q & 15ul) == 0ul)
        && (((ulong)Inter & 7ul) == 0ul);
    bool fast16 = (p.group_size >= 64u) && ((p.inter_dim & 15u) == 0u)
        && ((packed_cols & 7ul) == 0ul);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw = TopKW[pair_idx];
        ulong base0 = ulong(exp_id) * p.hidden_dim + r0;
        ulong base1 = ulong(exp_id) * p.hidden_dim + r1;
        const device bf16_t* ir = Inter + ulong(pair_idx) * p.inter_dim;
        const device uchar* w0 = W2Q + base0 * packed_cols;
        const device uchar* w1 = W2Q + base1 * packed_cols;
        const device bf16_t* s0 = S2 + base0 * n_grps;
        const device bf16_t* s1 = S2 + base1 * n_grps;
        const device bf16_t* z0 = Z2 + base0 * n_grps;
        const device bf16_t* z1 = Z2 + base1 * n_grps;

        float k0_acc = 0.0f;
        float k1_acc = 0.0f;
        if (fast32) {
            uint num_h32 = p.inter_dim >> 5;
            for (uint h32 = lane; h32 < num_h32; h32 += 32u) {
                uint c0 = h32 << 5;
                uint g = c0 >> g_shift;
                uint p_idx = h32 << 4;
                uint4 pk0 = *reinterpret_cast<const device uint4*>(w0 + p_idx);
                uint4 pk1 = *reinterpret_cast<const device uint4*>(w1 + p_idx);

                float4 a0 = bf16x4_to_f32x4(ir + c0);
                float4 a1 = bf16x4_to_f32x4(ir + c0 + 4u);
                float4 a2 = bf16x4_to_f32x4(ir + c0 + 8u);
                float4 a3 = bf16x4_to_f32x4(ir + c0 + 12u);
                float xsum = ((a0.x + a0.y) + (a0.z + a0.w))
                           + ((a1.x + a1.y) + (a1.z + a1.w))
                           + ((a2.x + a2.y) + (a2.z + a2.w))
                           + ((a3.x + a3.y) + (a3.z + a3.w));
                float d0 = moe_q4_dot8_fast(pk0.x, a0, a1) + moe_q4_dot8_fast(pk0.y, a2, a3);
                float d1 = moe_q4_dot8_fast(pk1.x, a0, a1) + moe_q4_dot8_fast(pk1.y, a2, a3);

                a0 = bf16x4_to_f32x4(ir + c0 + 16u);
                a1 = bf16x4_to_f32x4(ir + c0 + 20u);
                a2 = bf16x4_to_f32x4(ir + c0 + 24u);
                a3 = bf16x4_to_f32x4(ir + c0 + 28u);
                xsum += ((a0.x + a0.y) + (a0.z + a0.w))
                      + ((a1.x + a1.y) + (a1.z + a1.w))
                      + ((a2.x + a2.y) + (a2.z + a2.w))
                      + ((a3.x + a3.y) + (a3.z + a3.w));
                d0 += moe_q4_dot8_fast(pk0.z, a0, a1) + moe_q4_dot8_fast(pk0.w, a2, a3);
                d1 += moe_q4_dot8_fast(pk1.z, a0, a1) + moe_q4_dot8_fast(pk1.w, a2, a3);

                k0_acc = fma(d0, bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(z0[g]), k0_acc));
                k1_acc = fma(d1, bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(z1[g]), k1_acc));
            }
        } else if (fast16) {
            uint num_h16 = p.inter_dim >> 4;
            for (uint h16 = lane; h16 < num_h16; h16 += 32u) {
                uint c0 = h16 << 4;
                uint g = c0 >> g_shift;
                float4 a0 = bf16x4_to_f32x4(ir + c0);
                float4 a1 = bf16x4_to_f32x4(ir + c0 + 4u);
                float4 a2 = bf16x4_to_f32x4(ir + c0 + 8u);
                float4 a3 = bf16x4_to_f32x4(ir + c0 + 12u);
                float xsum = ((a0.x + a0.y) + (a0.z + a0.w))
                           + ((a1.x + a1.y) + (a1.z + a1.w))
                           + ((a2.x + a2.y) + (a2.z + a2.w))
                           + ((a3.x + a3.y) + (a3.z + a3.w));
                uint p_idx = h16 << 3;
                uint2 pk0 = *reinterpret_cast<const device uint2*>(w0 + p_idx);
                uint2 pk1 = *reinterpret_cast<const device uint2*>(w1 + p_idx);
                float d0 = moe_q4_dot8_fast(pk0.x, a0, a1) + moe_q4_dot8_fast(pk0.y, a2, a3);
                float d1 = moe_q4_dot8_fast(pk1.x, a0, a1) + moe_q4_dot8_fast(pk1.y, a2, a3);
                k0_acc = fma(d0, bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(z0[g]), k0_acc));
                k1_acc = fma(d1, bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(z1[g]), k1_acc));
            }
        } else {
            uint num_octs = p.inter_dim >> 3;
            for (uint oct = lane; oct < num_octs; oct += 32u) {
                uint c0 = oct << 3;
                uint g = c0 >> g_shift;
                float4 a0 = bf16x4_to_f32x4(ir + c0);
                float4 a1 = bf16x4_to_f32x4(ir + c0 + 4u);
                float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
                uint pk0 = *reinterpret_cast<const device uint*>(w0 + (oct << 2));
                uint pk1 = *reinterpret_cast<const device uint*>(w1 + (oct << 2));
                k0_acc = fma(moe_q4_dot8_fast(pk0, a0, a1), bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(z0[g]), k0_acc));
                k1_acc = fma(moe_q4_dot8_fast(pk1, a0, a1), bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(z1[g]), k1_acc));
            }
        }
        sum0 = fma(k0_acc, rw, sum0);
        sum1 = fma(k1_acc, rw, sum1);
    }

    float tot0 = simd_sum(sum0);
    float tot1 = simd_sum(sum1);
    if (lane == 0u) {
        Out[ulong(tok) * p.hidden_dim + row0] = tot0;
        if (row0 + 1u < p.hidden_dim) {
            Out[ulong(tok) * p.hidden_dim + row0 + 1u] = tot1;
        }
    }
}

// CSR expert tile builder for MLX-Affine Q4 & BF16 grouped MoE (supports E <= 256).
// Mode encoding in `p.pad0` (matches CUDA `mlx_moe_build_tiles_u32`):
//   - `0`:      pure SIMT 8-row tiles into `Tiles[0..TileCount[2])`.
//   - `1`:      NAX mode with `simt_max = 2`, 32-token NAX tiles.
//   - `2..=8`:  NAX mode with `simt_max = p.pad0`, 32-token NAX tiles.
//   - `32`:     NAX mode with `simt_max = 0` (all active experts routed to 32-token NAX tiles).
// Grid: (1, 1, 1), TG: (128, 1, 1)
kernel void mlx_moe_build_tiles_u32(
    const device uint* TopKIdx [[buffer(0)]],
    device MlxMoeTile* Tiles [[buffer(1)]],
    device uint* SortedPairs [[buffer(2)]],
    device uint* TileCount [[buffer(3)]],
    constant Relu2MoeParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint tg_cnt[256];
    threadgroup uint tg_exp_start[256];
    threadgroup uint tg_simt_off[256];
    threadgroup uint tg_nax_off[256];
    threadgroup uint tg_topk_chunk[1024];
    threadgroup uint tg_simt_total;

    atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_cnt[tid + 128u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pairs = p.num_tokens * p.top_k;
    for (uint pair = tid; pair < pairs; pair += 128u) {
        uint e = TopKIdx[pair];
        if (e < p.num_experts) {
            atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint simt_max = (p.pad0 == 0u) ? 0u
        : (p.pad0 == 1u) ? 2u
        : (p.pad0 <= 8u) ? p.pad0
        : (p.pad0 == 32u) ? 0u
        : 8u;

    if (tid == 0u) {
        uint pair_running = 0u;
        uint simt_running = 0u;
        uint nax_running = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            uint c = atomic_load_explicit(&tg_cnt[e], memory_order_relaxed);
            tg_exp_start[e] = pair_running;
            tg_simt_off[e] = simt_running;
            tg_nax_off[e] = nax_running;
            pair_running += c;
            if (p.pad0 != 0u) {
                uint full32 = c >> 5u;
                uint rem = c & 31u;
                nax_running += full32 + ((rem > simt_max) ? 1u : 0u);
                simt_running += (rem > 0u && rem <= simt_max) ? 1u : 0u;
            } else {
                simt_running += (c + 7u) >> 3u;
            }
        }
        tg_simt_total = simt_running;
        TileCount[0] = simt_running;
        TileCount[1] = nax_running;
        TileCount[2] = simt_running + nax_running;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint simt_total = tg_simt_total;
    for (uint e = tid; e < p.num_experts; e += 128u) {
        uint c = atomic_load_explicit(&tg_cnt[e], memory_order_relaxed);
        if (c == 0u) continue;
        uint base = tg_exp_start[e];
        if (p.pad0 != 0u) {
            uint full32 = c >> 5u;
            uint rem = c & 31u;
            uint nax_base = simt_total + tg_nax_off[e];
            for (uint k = 0u; k < full32; ++k) {
                Tiles[nax_base + k] = { e, base + (k << 5u), 32u, 0u };
            }
            uint tail_start = base + (full32 << 5u);
            if (rem > simt_max) {
                Tiles[nax_base + full32] = { e, tail_start, rem, 0u };
            } else if (rem > 0u) {
                Tiles[tg_simt_off[e]] = { e, tail_start, rem, 0u };
            }
        } else {
            uint n_tiles = (c + 7u) >> 3u;
            uint t_base = tg_simt_off[e];
            for (uint k = 0u; k < n_tiles; ++k) {
                uint off = k << 3u;
                Tiles[t_base + k] = { e, base + off, min(8u, c - off), 0u };
            }
        }
    }

    // Deterministic per-expert scatter in strictly ascending `pair` order so NAX vs SIMT tile
    // assignment is 100% reproducible across runs (zero atomic ordering races).
    uint e0 = tid;
    uint e1 = tid + 128u;
    bool has0 = (e0 < p.num_experts) && (atomic_load_explicit(&tg_cnt[e0], memory_order_relaxed) != 0u);
    bool has1 = (e1 < p.num_experts) && (atomic_load_explicit(&tg_cnt[e1], memory_order_relaxed) != 0u);
    uint cur0 = has0 ? tg_exp_start[e0] : 0u;
    uint cur1 = has1 ? tg_exp_start[e1] : 0u;
    for (uint base_p = 0u; base_p < pairs; base_p += 1024u) {
        uint chunk = min(1024u, pairs - base_p);
        for (uint i = tid; i < chunk; i += 128u) {
            tg_topk_chunk[i] = TopKIdx[base_p + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (has0 || has1) {
            for (uint i = 0u; i < chunk; ++i) {
                uint e = tg_topk_chunk[i];
                if (has0 && e == e0) SortedPairs[cur0++] = base_p + i;
                if (has1 && e == e1) SortedPairs[cur1++] = base_p + i;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Multi-token expert-grouped MLX-Affine Q4 sub-8 SIMT (16 rows/TG, weight dequant hoisted outside
// token loop!). When `p.pad0 != 0`, runs lean zero-spill `cnt == 1 | 2` paths over `0..TileCount[0]`.
// Grid: (ceil(inter_dim / 16), simt_tile_bound, 1), TG: (128, 1, 1)
kernel void mlx_moe_up_relu2_grouped_4b_bf16(
    const device bf16_t* X [[buffer(0)]],
    const device uchar* W1Q [[buffer(1)]],
    const device bf16_t* S1 [[buffer(2)]],
    const device bf16_t* Z1 [[buffer(3)]],
    const device MlxMoeTile* Tiles [[buffer(4)]],
    const device uint* SortedPairs [[buffer(5)]],
    const device uint* TileCount [[buffer(6)]],
    device bf16_t* Inter [[buffer(7)]],
    constant Relu2MoeParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tile_limit = (p.pad0 != 0u) ? TileCount[0] : TileCount[2];
    uint tile_idx = tgid.y;
    if (tile_idx >= tile_limit) return;

    uint sub_id = (sgitg << 2) + (lane >> 3);
    uint sub_lane = lane & 7u;
    uint inter_row = tgid.x * 16u + sub_id;
    if (inter_row >= p.inter_dim) return;

    MlxMoeTile tile = Tiles[tile_idx];
    uint exp_id = tile.exp_id;
    uint cnt = min(tile.cnt, 8u);
    uint g_shift = ctz(p.group_size);
    uint n_grps = p.hidden_dim >> g_shift;
    ulong row_idx = ulong(exp_id) * p.inter_dim + inter_row;
    const device uchar* wq_row = W1Q + row_idx * (p.hidden_dim >> 1);
    const device bf16_t* sc_row = S1 + row_idx * n_grps;
    const device bf16_t* zr_row = Z1 + row_idx * n_grps;
    uint num_octs = p.hidden_dim >> 3;

    if (cnt == 1u) {
        uint pair0 = SortedPairs[tile.start];
        const device bf16_t* x0 = X + ulong(pair0 / p.top_k) * p.hidden_dim;
        float acc0 = 0.0f;
        for (uint oct = sub_lane; oct < num_octs; oct += 8u) {
            uint k0 = oct << 3;
            uint g = k0 >> g_shift;
            float sc = bf16_to_f32(sc_row[g]);
            float zr = bf16_to_f32(zr_row[g]);
            uint pk = *reinterpret_cast<const device uint*>(wq_row + (oct << 2));
            float4 a0 = bf16x4_to_f32x4(x0 + k0);
            float4 a1 = bf16x4_to_f32x4(x0 + k0 + 4u);
            float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
            acc0 = fma(moe_q4_dot8_fast(pk, a0, a1), sc, fma(xsum, zr, acc0));
        }
        float total = moe_sub8_sum(acc0);
        if (sub_lane == 0u) {
            Inter[ulong(pair0) * p.inter_dim + inter_row] = f32_to_bf16(relu2_f32_scalar(total));
        }
        return;
    }

    if (cnt == 2u) {
        uint pair0 = SortedPairs[tile.start];
        uint pair1 = SortedPairs[tile.start + 1u];
        const device bf16_t* x0 = X + ulong(pair0 / p.top_k) * p.hidden_dim;
        const device bf16_t* x1 = X + ulong(pair1 / p.top_k) * p.hidden_dim;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint oct = sub_lane; oct < num_octs; oct += 8u) {
            uint k0 = oct << 3;
            uint g = k0 >> g_shift;
            float sc = bf16_to_f32(sc_row[g]);
            float zr = bf16_to_f32(zr_row[g]);
            uint pk = *reinterpret_cast<const device uint*>(wq_row + (oct << 2));
            float4 w0 = float4(
                float(pk & 15u), float((pk >> 4u) & 15u),
                float((pk >> 8u) & 15u), float((pk >> 12u) & 15u)
            ) * sc + zr;
            float4 w1 = float4(
                float((pk >> 16u) & 15u), float((pk >> 20u) & 15u),
                float((pk >> 24u) & 15u), float((pk >> 28u) & 15u)
            ) * sc + zr;
            acc0 += dot(bf16x4_to_f32x4(x0 + k0), w0) + dot(bf16x4_to_f32x4(x0 + k0 + 4u), w1);
            acc1 += dot(bf16x4_to_f32x4(x1 + k0), w0) + dot(bf16x4_to_f32x4(x1 + k0 + 4u), w1);
        }
        float t0 = moe_sub8_sum(acc0);
        float t1 = moe_sub8_sum(acc1);
        if (sub_lane == 0u) {
            Inter[ulong(pair0) * p.inter_dim + inter_row] = f32_to_bf16(relu2_f32_scalar(t0));
            Inter[ulong(pair1) * p.inter_dim + inter_row] = f32_to_bf16(relu2_f32_scalar(t1));
        }
        return;
    }

    uint pairs_local[8];
    uint toks_local[8];
    for (uint ti = 0u; ti < cnt; ++ti) {
        uint pr = SortedPairs[tile.start + ti];
        pairs_local[ti] = pr;
        toks_local[ti] = pr / p.top_k;
    }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint oct = sub_lane; oct < num_octs; oct += 8u) {
        uint k0 = oct << 3;
        uint g = k0 >> g_shift;
        float sc = bf16_to_f32(sc_row[g]);
        float zr = bf16_to_f32(zr_row[g]);
        uint pk = *reinterpret_cast<const device uint*>(wq_row + (oct << 2));
        float4 w0 = float4(
            float(pk & 15u), float((pk >> 4u) & 15u),
            float((pk >> 8u) & 15u), float((pk >> 12u) & 15u)
        ) * sc + zr;
        float4 w1 = float4(
            float((pk >> 16u) & 15u), float((pk >> 20u) & 15u),
            float((pk >> 24u) & 15u), float((pk >> 28u) & 15u)
        ) * sc + zr;
        for (uint ti = 0u; ti < cnt; ++ti) {
            const device bf16_t* xr = X + ulong(toks_local[ti]) * p.hidden_dim + k0;
            acc[ti] += dot(bf16x4_to_f32x4(xr), w0) + dot(bf16x4_to_f32x4(xr + 4u), w1);
        }
    }
    for (uint ti = 0u; ti < cnt; ++ti) {
        float total = moe_sub8_sum(acc[ti]);
        if (sub_lane == 0u) {
            Inter[ulong(pairs_local[ti]) * p.inter_dim + inter_row] =
                f32_to_bf16(relu2_f32_scalar(total));
        }
    }
}

// Grid: (ceil(hidden_dim / 16), simt_tile_bound, 1), TG: (128, 1, 1)
kernel void mlx_moe_down_grouped_4b_f32(
    const device bf16_t* Inter [[buffer(0)]],
    const device uchar* W2Q [[buffer(1)]],
    const device bf16_t* S2 [[buffer(2)]],
    const device bf16_t* Z2 [[buffer(3)]],
    const device MlxMoeTile* Tiles [[buffer(4)]],
    const device uint* SortedPairs [[buffer(5)]],
    const device uint* TileCount [[buffer(6)]],
    const device float* TopKW [[buffer(7)]],
    device float* PartialOut [[buffer(8)]],
    constant Relu2MoeParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tile_limit = (p.pad0 != 0u) ? TileCount[0] : TileCount[2];
    uint tile_idx = tgid.y;
    if (tile_idx >= tile_limit) return;

    uint sub_id = (sgitg << 2) + (lane >> 3);
    uint sub_lane = lane & 7u;
    uint out_row = tgid.x * 16u + sub_id;
    if (out_row >= p.hidden_dim) return;

    MlxMoeTile tile = Tiles[tile_idx];
    uint exp_id = tile.exp_id;
    uint cnt = min(tile.cnt, 8u);
    uint g_shift = ctz(p.group_size);
    uint n_grps = p.inter_dim >> g_shift;
    ulong row_idx = ulong(exp_id) * p.hidden_dim + out_row;
    const device uchar* wq_row = W2Q + row_idx * (p.inter_dim >> 1);
    const device bf16_t* sc_row = S2 + row_idx * n_grps;
    const device bf16_t* zr_row = Z2 + row_idx * n_grps;
    uint num_octs = p.inter_dim >> 3;

    if (cnt == 1u) {
        uint pair0 = SortedPairs[tile.start];
        const device bf16_t* i0 = Inter + ulong(pair0) * p.inter_dim;
        float acc0 = 0.0f;
        for (uint oct = sub_lane; oct < num_octs; oct += 8u) {
            uint k0 = oct << 3;
            uint g = k0 >> g_shift;
            float sc = bf16_to_f32(sc_row[g]);
            float zr = bf16_to_f32(zr_row[g]);
            uint pk = *reinterpret_cast<const device uint*>(wq_row + (oct << 2));
            float4 a0 = bf16x4_to_f32x4(i0 + k0);
            float4 a1 = bf16x4_to_f32x4(i0 + k0 + 4u);
            float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
            acc0 = fma(moe_q4_dot8_fast(pk, a0, a1), sc, fma(xsum, zr, acc0));
        }
        float total = moe_sub8_sum(acc0) * TopKW[pair0];
        if (sub_lane == 0u) {
            PartialOut[ulong(pair0) * p.hidden_dim + out_row] = total;
        }
        return;
    }

    if (cnt == 2u) {
        uint pair0 = SortedPairs[tile.start];
        uint pair1 = SortedPairs[tile.start + 1u];
        const device bf16_t* i0 = Inter + ulong(pair0) * p.inter_dim;
        const device bf16_t* i1 = Inter + ulong(pair1) * p.inter_dim;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint oct = sub_lane; oct < num_octs; oct += 8u) {
            uint k0 = oct << 3;
            uint g = k0 >> g_shift;
            float sc = bf16_to_f32(sc_row[g]);
            float zr = bf16_to_f32(zr_row[g]);
            uint pk = *reinterpret_cast<const device uint*>(wq_row + (oct << 2));
            float4 w0 = float4(
                float(pk & 15u), float((pk >> 4u) & 15u),
                float((pk >> 8u) & 15u), float((pk >> 12u) & 15u)
            ) * sc + zr;
            float4 w1 = float4(
                float((pk >> 16u) & 15u), float((pk >> 20u) & 15u),
                float((pk >> 24u) & 15u), float((pk >> 28u) & 15u)
            ) * sc + zr;
            acc0 += dot(bf16x4_to_f32x4(i0 + k0), w0) + dot(bf16x4_to_f32x4(i0 + k0 + 4u), w1);
            acc1 += dot(bf16x4_to_f32x4(i1 + k0), w0) + dot(bf16x4_to_f32x4(i1 + k0 + 4u), w1);
        }
        float t0 = moe_sub8_sum(acc0) * TopKW[pair0];
        float t1 = moe_sub8_sum(acc1) * TopKW[pair1];
        if (sub_lane == 0u) {
            PartialOut[ulong(pair0) * p.hidden_dim + out_row] = t0;
            PartialOut[ulong(pair1) * p.hidden_dim + out_row] = t1;
        }
        return;
    }

    uint pairs_local[8];
    for (uint ti = 0u; ti < cnt; ++ti) {
        pairs_local[ti] = SortedPairs[tile.start + ti];
    }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint oct = sub_lane; oct < num_octs; oct += 8u) {
        uint k0 = oct << 3;
        uint g = k0 >> g_shift;
        float sc = bf16_to_f32(sc_row[g]);
        float zr = bf16_to_f32(zr_row[g]);
        uint pk = *reinterpret_cast<const device uint*>(wq_row + (oct << 2));
        float4 w0 = float4(
            float(pk & 15u), float((pk >> 4u) & 15u),
            float((pk >> 8u) & 15u), float((pk >> 12u) & 15u)
        ) * sc + zr;
        float4 w1 = float4(
            float((pk >> 16u) & 15u), float((pk >> 20u) & 15u),
            float((pk >> 24u) & 15u), float((pk >> 28u) & 15u)
        ) * sc + zr;
        for (uint ti = 0u; ti < cnt; ++ti) {
            const device bf16_t* ir = Inter + ulong(pairs_local[ti]) * p.inter_dim + k0;
            acc[ti] += dot(bf16x4_to_f32x4(ir), w0) + dot(bf16x4_to_f32x4(ir + 4u), w1);
        }
    }
    for (uint ti = 0u; ti < cnt; ++ti) {
        uint pair_idx = pairs_local[ti];
        float total = moe_sub8_sum(acc[ti]) * TopKW[pair_idx];
        if (sub_lane == 0u) {
            PartialOut[ulong(pair_idx) * p.hidden_dim + out_row] = total;
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

inline void moe_dequant_q4_u32_to_bf16(
    uint pk,
    float sc,
    float zr,
    threadgroup bfloat* dst
) {
    *reinterpret_cast<threadgroup bfloat4*>(dst) = bfloat4(float4(
        fma(float(pk & 15u), sc, zr),
        fma(float((pk >> 4u) & 15u), sc, zr),
        fma(float((pk >> 8u) & 15u), sc, zr),
        fma(float((pk >> 12u) & 15u), sc, zr)
    ));
    *reinterpret_cast<threadgroup bfloat4*>(dst + 4u) = bfloat4(float4(
        fma(float((pk >> 16u) & 15u), sc, zr),
        fma(float((pk >> 20u) & 15u), sc, zr),
        fma(float((pk >> 24u) & 15u), sc, zr),
        fma(float((pk >> 28u) & 15u), sc, zr)
    ));
}

// Metal 4.0+ NAX hardware `matmul2d` (32x64x64 with 64-bit uint2 loads & 2x fewer barriers when
// hidden_dim % 64 == 0, falling back to 32x64x32 otherwise) grouped MLX-4bit Up+ReLU^2 for large
// tiles `Tiles[TileCount[0] .. TileCount[0] + TileCount[1])` (`cnt in 3..=32`).
// Grid: (ceil(inter_dim / 64), nax_tile_bound, 1), TG: (128, 1, 1)
kernel void mlx_moe_up_relu2_grouped_nax_4b_bf16(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W1Q [[buffer(1)]],
    const device bfloat* S1 [[buffer(2)]],
    const device bfloat* Z1 [[buffer(3)]],
    const device MlxMoeTile* Tiles [[buffer(4)]],
    const device uint* SortedPairs [[buffer(5)]],
    const device uint* TileCount [[buffer(6)]],
    device bfloat* Inter [[buffer(7)]],
    constant Relu2MoeParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid.y >= TileCount[1]) return;
    MlxMoeTile tile = Tiles[TileCount[0] + tgid.y];
    uint exp_id = tile.exp_id;
    uint cnt = min(tile.cnt, 32u);
    uint out_base = tgid.x * 64u;
    int n_rem = min(64, int(p.inter_dim) - int(out_base));
    if (n_rem <= 0) return;

    threadgroup bfloat A_tg[32 * 64];
    threadgroup bfloat B_tg[64 * 64];
    threadgroup uint tg_pairs[32];
    threadgroup uint tg_toks[32];

    if (tid < cnt) {
        uint pr = SortedPairs[tile.start + tid];
        tg_pairs[tid] = pr;
        tg_toks[tid] = pr / p.top_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint g_shift = ctz(p.group_size);
    uint n_grps = p.hidden_dim >> g_shift;
    ulong packed_cols = ulong(p.hidden_dim >> 1);
    ulong base_w_row = ulong(exp_id) * p.inter_dim + out_base;

    if ((p.hidden_dim & 63u) == 0u) {
        auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
            A_tg, dextents<int, 2>(64, 32));
        auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
            B_tg, dextents<int, 2>(64, 64));
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            32, 64, 64, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
        auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        uint b_row0 = tid >> 2u;   // 0..31
        uint b_chunk = tid & 3u;   // 0..3 (16 nibbles = 8 bytes = uint2)
        uint col = b_chunk << 4u;  // 0, 16, 32, 48
        for (uint k0 = 0u; k0 < p.hidden_dim; k0 += 64u) {
            #pragma clang loop unroll(full)
            for (uint step = 0u; step < 4u; ++step) {
                uint idx4 = tid + step * 128u;
                uint r = idx4 >> 4u;
                uint c4 = (idx4 & 15u) << 2u;
                if (r < cnt) {
                    *reinterpret_cast<threadgroup bfloat4*>(A_tg + r * 64u + c4) =
                        *reinterpret_cast<const device bfloat4*>(
                            X + ulong(tg_toks[r]) * p.hidden_dim + k0 + c4);
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(A_tg + r * 64u + c4) = bfloat4(bfloat(0.0f));
                }
            }
            uint g = (k0 + col) >> g_shift;
            #pragma clang loop unroll(full)
            for (uint step = 0u; step < 2u; ++step) {
                uint br = b_row0 + step * 32u;
                threadgroup bfloat* b_dst = B_tg + br * 64u + col;
                if (int(br) < n_rem) {
                    ulong wr = base_w_row + ulong(br);
                    float sc = float(S1[wr * n_grps + g]);
                    float zr = float(Z1[wr * n_grps + g]);
                    uint2 pk = *reinterpret_cast<const device uint2*>(
                        W1Q + wr * packed_cols + ((k0 + col) >> 1));
                    moe_dequant_q4_u32_to_bf16(pk.x, sc, zr, b_dst);
                    moe_dequant_q4_u32_to_bf16(pk.y, sc, zr, b_dst + 8u);
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(b_dst) = bfloat4(bfloat(0.0f));
                    *reinterpret_cast<threadgroup bfloat4*>(b_dst + 4u) = bfloat4(bfloat(0.0f));
                    *reinterpret_cast<threadgroup bfloat4*>(b_dst + 8u) = bfloat4(bfloat(0.0f));
                    *reinterpret_cast<threadgroup bfloat4*>(b_dst + 12u) = bfloat4(bfloat(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint t_i = uint(idx[1]);
                uint c_out = out_base + uint(idx[0]);
                if (t_i < cnt && c_out < p.inter_dim) {
                    Inter[ulong(tg_pairs[t_i]) * p.inter_dim + c_out] =
                        bfloat(relu2_f32_scalar(cT[i]));
                }
            }
        }
        return;
    }

    auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        A_tg, dextents<int, 2>(32, 32));
    auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        B_tg, dextents<int, 2>(32, 64));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint b_row0 = tid >> 2u;
    uint b_chunk = tid & 3u;
    uint col = b_chunk << 3u;
    for (uint k0 = 0u; k0 < p.hidden_dim; k0 += 32u) {
        #pragma clang loop unroll(full)
        for (uint step = 0u; step < 2u; ++step) {
            uint idx4 = tid + step * 128u;
            uint r = idx4 >> 3u;
            uint c4 = (idx4 & 7u) << 2u;
            if (r < cnt) {
                *reinterpret_cast<threadgroup bfloat4*>(A_tg + r * 32u + c4) =
                    *reinterpret_cast<const device bfloat4*>(
                        X + ulong(tg_toks[r]) * p.hidden_dim + k0 + c4);
            } else {
                *reinterpret_cast<threadgroup bfloat4*>(A_tg + r * 32u + c4) = bfloat4(bfloat(0.0f));
            }
        }
        uint g = (k0 + col) >> g_shift;
        #pragma clang loop unroll(full)
        for (uint step = 0u; step < 2u; ++step) {
            uint br = b_row0 + step * 32u;
            threadgroup bfloat* b_dst = B_tg + br * 32u + col;
            if (int(br) < n_rem) {
                ulong wr = base_w_row + ulong(br);
                float sc = float(S1[wr * n_grps + g]);
                float zr = float(Z1[wr * n_grps + g]);
                uint pk = *reinterpret_cast<const device uint*>(
                    W1Q + wr * packed_cols + ((k0 + col) >> 1));
                moe_dequant_q4_u32_to_bf16(pk, sc, zr, b_dst);
            } else {
                *reinterpret_cast<threadgroup bfloat4*>(b_dst) = bfloat4(bfloat(0.0f));
                *reinterpret_cast<threadgroup bfloat4*>(b_dst + 4u) = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint t_i = uint(idx[1]);
            uint c_out = out_base + uint(idx[0]);
            if (t_i < cnt && c_out < p.inter_dim) {
                Inter[ulong(tg_pairs[t_i]) * p.inter_dim + c_out] =
                    bfloat(relu2_f32_scalar(cT[i]));
            }
        }
    }
}

// Metal 4.0+ NAX hardware `matmul2d` (32x64x64 with 64-bit uint2 loads when inter_dim % 64 == 0,
// falling back to 32x64x32 otherwise) grouped MLX-4bit Down for large tiles.
// Grid: (ceil(hidden_dim / 64), nax_tile_bound, 1), TG: (128, 1, 1)
kernel void mlx_moe_down_grouped_nax_4b_f32(
    const device bfloat* Inter [[buffer(0)]],
    const device uchar* W2Q [[buffer(1)]],
    const device bfloat* S2 [[buffer(2)]],
    const device bfloat* Z2 [[buffer(3)]],
    const device MlxMoeTile* Tiles [[buffer(4)]],
    const device uint* SortedPairs [[buffer(5)]],
    const device uint* TileCount [[buffer(6)]],
    const device float* TopKW [[buffer(7)]],
    device float* PartialOut [[buffer(8)]],
    constant Relu2MoeParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid.y >= TileCount[1]) return;
    MlxMoeTile tile = Tiles[TileCount[0] + tgid.y];
    uint exp_id = tile.exp_id;
    uint cnt = min(tile.cnt, 32u);
    uint out_base = tgid.x * 64u;
    int n_rem = min(64, int(p.hidden_dim) - int(out_base));
    if (n_rem <= 0) return;

    threadgroup bfloat A_tg[32 * 64];
    threadgroup bfloat B_tg[64 * 64];
    threadgroup uint tg_pairs[32];
    threadgroup float tg_rw[32];

    if (tid < cnt) {
        uint pr = SortedPairs[tile.start + tid];
        tg_pairs[tid] = pr;
        tg_rw[tid] = TopKW[pr];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint g_shift = ctz(p.group_size);
    uint n_grps = p.inter_dim >> g_shift;
    ulong packed_cols = ulong(p.inter_dim >> 1);
    ulong base_w_row = ulong(exp_id) * p.hidden_dim + out_base;

    if ((p.inter_dim & 63u) == 0u) {
        auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
            A_tg, dextents<int, 2>(64, 32));
        auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
            B_tg, dextents<int, 2>(64, 64));
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            32, 64, 64, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
        auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        uint b_row0 = tid >> 2u;
        uint b_chunk = tid & 3u;
        uint col = b_chunk << 4u;
        for (uint k0 = 0u; k0 < p.inter_dim; k0 += 64u) {
            #pragma clang loop unroll(full)
            for (uint step = 0u; step < 4u; ++step) {
                uint idx4 = tid + step * 128u;
                uint r = idx4 >> 4u;
                uint c4 = (idx4 & 15u) << 2u;
                if (r < cnt) {
                    *reinterpret_cast<threadgroup bfloat4*>(A_tg + r * 64u + c4) =
                        *reinterpret_cast<const device bfloat4*>(
                            Inter + ulong(tg_pairs[r]) * p.inter_dim + k0 + c4);
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(A_tg + r * 64u + c4) = bfloat4(bfloat(0.0f));
                }
            }
            uint g = (k0 + col) >> g_shift;
            #pragma clang loop unroll(full)
            for (uint step = 0u; step < 2u; ++step) {
                uint br = b_row0 + step * 32u;
                threadgroup bfloat* b_dst = B_tg + br * 64u + col;
                if (int(br) < n_rem) {
                    ulong wr = base_w_row + ulong(br);
                    float sc = float(S2[wr * n_grps + g]);
                    float zr = float(Z2[wr * n_grps + g]);
                    uint2 pk = *reinterpret_cast<const device uint2*>(
                        W2Q + wr * packed_cols + ((k0 + col) >> 1));
                    moe_dequant_q4_u32_to_bf16(pk.x, sc, zr, b_dst);
                    moe_dequant_q4_u32_to_bf16(pk.y, sc, zr, b_dst + 8u);
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(b_dst) = bfloat4(bfloat(0.0f));
                    *reinterpret_cast<threadgroup bfloat4*>(b_dst + 4u) = bfloat4(bfloat(0.0f));
                    *reinterpret_cast<threadgroup bfloat4*>(b_dst + 8u) = bfloat4(bfloat(0.0f));
                    *reinterpret_cast<threadgroup bfloat4*>(b_dst + 12u) = bfloat4(bfloat(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint t_i = uint(idx[1]);
                uint c_out = out_base + uint(idx[0]);
                if (t_i < cnt && c_out < p.hidden_dim) {
                    PartialOut[ulong(tg_pairs[t_i]) * p.hidden_dim + c_out] = cT[i] * tg_rw[t_i];
                }
            }
        }
        return;
    }

    auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        A_tg, dextents<int, 2>(32, 32));
    auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        B_tg, dextents<int, 2>(32, 64));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint b_row0 = tid >> 2u;
    uint b_chunk = tid & 3u;
    uint col = b_chunk << 3u;
    for (uint k0 = 0u; k0 < p.inter_dim; k0 += 32u) {
        #pragma clang loop unroll(full)
        for (uint step = 0u; step < 2u; ++step) {
            uint idx4 = tid + step * 128u;
            uint r = idx4 >> 3u;
            uint c4 = (idx4 & 7u) << 2u;
            if (r < cnt) {
                *reinterpret_cast<threadgroup bfloat4*>(A_tg + r * 32u + c4) =
                    *reinterpret_cast<const device bfloat4*>(
                        Inter + ulong(tg_pairs[r]) * p.inter_dim + k0 + c4);
            } else {
                *reinterpret_cast<threadgroup bfloat4*>(A_tg + r * 32u + c4) = bfloat4(bfloat(0.0f));
            }
        }
        uint g = (k0 + col) >> g_shift;
        #pragma clang loop unroll(full)
        for (uint step = 0u; step < 2u; ++step) {
            uint br = b_row0 + step * 32u;
            threadgroup bfloat* b_dst = B_tg + br * 32u + col;
            if (int(br) < n_rem) {
                ulong wr = base_w_row + ulong(br);
                float sc = float(S2[wr * n_grps + g]);
                float zr = float(Z2[wr * n_grps + g]);
                uint pk = *reinterpret_cast<const device uint*>(
                    W2Q + wr * packed_cols + ((k0 + col) >> 1));
                moe_dequant_q4_u32_to_bf16(pk, sc, zr, b_dst);
            } else {
                *reinterpret_cast<threadgroup bfloat4*>(b_dst) = bfloat4(bfloat(0.0f));
                *reinterpret_cast<threadgroup bfloat4*>(b_dst + 4u) = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint t_i = uint(idx[1]);
            uint c_out = out_base + uint(idx[0]);
            if (t_i < cnt && c_out < p.hidden_dim) {
                PartialOut[ulong(tg_pairs[t_i]) * p.hidden_dim + c_out] = cT[i] * tg_rw[t_i];
            }
        }
    }
}

#endif // __METAL_VERSION__ >= 400 && __HAVE_TENSOR__

kernel void mlx_moe_up_relu2_8b_bf16(
    const device bf16_t* X [[buffer(0)]],
    const device uchar* W1Q [[buffer(1)]],
    const device bf16_t* S1 [[buffer(2)]],
    const device bf16_t* Z1 [[buffer(3)]],
    const device uint* TopKIdx [[buffer(4)]],
    device bf16_t* Inter [[buffer(5)]],
    constant Relu2MoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint inter_row = tgid.x * 4u + sgitg;
    uint pair_idx = tgid.y;
    if (inter_row >= p.inter_dim || pair_idx >= p.num_tokens * p.top_k) return;

    uint tok = pair_idx / p.top_k;
    uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (lane == 0u) Inter[ulong(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(0.0f);
        return;
    }

    uint g_shift = ctz(p.group_size);
    uint n_grps = p.hidden_dim >> g_shift;
    ulong row_idx = ulong(exp_id) * p.inter_dim + inter_row;
    float total = mlx_q8_dot_row(
        X + ulong(tok) * p.hidden_dim,
        W1Q + row_idx * p.hidden_dim,
        S1 + row_idx * n_grps,
        Z1 + row_idx * n_grps,
        p.hidden_dim,
        g_shift,
        lane
    );
    if (lane == 0u) {
        Inter[ulong(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(relu2_f32_scalar(total));
    }
}

kernel void mlx_moe_down_combine_8b_f32(
    const device bf16_t* Inter [[buffer(0)]],
    const device uchar* W2Q [[buffer(1)]],
    const device bf16_t* S2 [[buffer(2)]],
    const device bf16_t* Z2 [[buffer(3)]],
    const device uint* TopKIdx [[buffer(4)]],
    const device float* TopKW [[buffer(5)]],
    device float* Out [[buffer(6)]],
    constant Relu2MoeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint out_row = tgid.x * 4u + sgitg;
    uint tok = tgid.y;
    if (out_row >= p.hidden_dim || tok >= p.num_tokens) return;

    uint g_shift = ctz(p.group_size);
    uint n_grps = p.inter_dim >> g_shift;
    float sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw = TopKW[pair_idx];
        ulong row_idx = ulong(exp_id) * p.hidden_dim + out_row;
        float d = mlx_q8_dot_row(
            Inter + ulong(pair_idx) * p.inter_dim,
            W2Q + row_idx * p.inter_dim,
            S2 + row_idx * n_grps,
            Z2 + row_idx * n_grps,
            p.inter_dim,
            g_shift,
            lane
        );
        sum = fma(d, rw, sum);
    }
    if (lane == 0u) {
        Out[ulong(tok) * p.hidden_dim + out_row] = sum;
    }
}

struct MoeDownSharedAddParams {
    uint num_tokens;
    uint top_k;
    uint hidden_dim;
    uint inter_dim;
    uint num_experts;
    uint group_size;
    uint shared_inter_dim;
    uint shared_group_size;
};

// ============================================================================
// Fused Post-MoE `routed_down + shared_down + residual_add` (MLX 4-bit)
// Computes `Hidden[t, r] += routed_down(Inter, W2) + shared_down(SharedInter, ShW)`
// in ONE full-occupancy pass across all GPU cores, eliminating `out_f32` and
// `sh_out` intermediate HBM writes/reads and saving 1 dispatch + 1 barrier/layer!
// Grid: (ceil(hidden_dim / 8), num_tokens, 1), TG: (128, 1, 1)
// ============================================================================
kernel void mlx_moe_down_shared_add_4b_bf16(
    const device bf16_t* Inter [[buffer(0)]],
    const device uchar* W2Q [[buffer(1)]],
    const device bf16_t* S2 [[buffer(2)]],
    const device bf16_t* Z2 [[buffer(3)]],
    const device uint* TopKIdx [[buffer(4)]],
    const device float* TopKW [[buffer(5)]],
    const device bf16_t* SharedInter [[buffer(6)]],
    const device uchar* ShW2Q [[buffer(7)]],
    const device bf16_t* ShS2 [[buffer(8)]],
    const device bf16_t* ShZ2 [[buffer(9)]],
    device bf16_t* Hidden [[buffer(10)]],
    constant MoeDownSharedAddParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid.x * 4u + sgitg) * 2u;
    uint tok = tgid.y;
    if (row0 >= p.hidden_dim || tok >= p.num_tokens) return;

    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.hidden_dim - 1u);
    uint g_shift = ctz(p.group_size);
    uint n_grps = p.inter_dim >> g_shift;
    ulong packed_cols = ulong(p.inter_dim >> 1);
    bool fast32 = (p.group_size >= 64u) && ((p.inter_dim & 31u) == 0u)
        && ((packed_cols & 15ul) == 0ul) && (((ulong)W2Q & 15ul) == 0ul)
        && (((ulong)Inter & 7ul) == 0ul);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw = TopKW[pair_idx];
        ulong base0 = ulong(exp_id) * p.hidden_dim + r0;
        ulong base1 = ulong(exp_id) * p.hidden_dim + r1;
        const device bf16_t* ir = Inter + ulong(pair_idx) * p.inter_dim;
        const device uchar* w0 = W2Q + base0 * packed_cols;
        const device uchar* w1 = W2Q + base1 * packed_cols;
        const device bf16_t* s0 = S2 + base0 * n_grps;
        const device bf16_t* s1 = S2 + base1 * n_grps;
        const device bf16_t* z0 = Z2 + base0 * n_grps;
        const device bf16_t* z1 = Z2 + base1 * n_grps;

        float k0_acc = 0.0f;
        float k1_acc = 0.0f;
        if (fast32) {
            uint num_h32 = p.inter_dim >> 5;
            for (uint h32 = lane; h32 < num_h32; h32 += 32u) {
                uint c0 = h32 << 5;
                uint g = c0 >> g_shift;
                uint p_idx = h32 << 4;
                uint4 pk0 = *reinterpret_cast<const device uint4*>(w0 + p_idx);
                uint4 pk1 = *reinterpret_cast<const device uint4*>(w1 + p_idx);

                float4 a0 = bf16x4_to_f32x4(ir + c0);
                float4 a1 = bf16x4_to_f32x4(ir + c0 + 4u);
                float4 a2 = bf16x4_to_f32x4(ir + c0 + 8u);
                float4 a3 = bf16x4_to_f32x4(ir + c0 + 12u);
                float xsum = ((a0.x + a0.y) + (a0.z + a0.w))
                           + ((a1.x + a1.y) + (a1.z + a1.w))
                           + ((a2.x + a2.y) + (a2.z + a2.w))
                           + ((a3.x + a3.y) + (a3.z + a3.w));
                float d0 = moe_q4_dot8_fast(pk0.x, a0, a1) + moe_q4_dot8_fast(pk0.y, a2, a3);
                float d1 = moe_q4_dot8_fast(pk1.x, a0, a1) + moe_q4_dot8_fast(pk1.y, a2, a3);

                a0 = bf16x4_to_f32x4(ir + c0 + 16u);
                a1 = bf16x4_to_f32x4(ir + c0 + 20u);
                a2 = bf16x4_to_f32x4(ir + c0 + 24u);
                a3 = bf16x4_to_f32x4(ir + c0 + 28u);
                xsum += ((a0.x + a0.y) + (a0.z + a0.w))
                      + ((a1.x + a1.y) + (a1.z + a1.w))
                      + ((a2.x + a2.y) + (a2.z + a2.w))
                      + ((a3.x + a3.y) + (a3.z + a3.w));
                d0 += moe_q4_dot8_fast(pk0.z, a0, a1) + moe_q4_dot8_fast(pk0.w, a2, a3);
                d1 += moe_q4_dot8_fast(pk1.z, a0, a1) + moe_q4_dot8_fast(pk1.w, a2, a3);

                k0_acc = fma(d0, bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(z0[g]), k0_acc));
                k1_acc = fma(d1, bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(z1[g]), k1_acc));
            }
        } else {
            uint num_octs = p.inter_dim >> 3;
            for (uint oct = lane; oct < num_octs; oct += 32u) {
                uint c0 = oct << 3;
                uint g = c0 >> g_shift;
                float4 a0 = bf16x4_to_f32x4(ir + c0);
                float4 a1 = bf16x4_to_f32x4(ir + c0 + 4u);
                float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
                uint pk0 = *reinterpret_cast<const device uint*>(w0 + (oct << 2));
                uint pk1 = *reinterpret_cast<const device uint*>(w1 + (oct << 2));
                k0_acc = fma(moe_q4_dot8_fast(pk0, a0, a1), bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(z0[g]), k0_acc));
                k1_acc = fma(moe_q4_dot8_fast(pk1, a0, a1), bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(z1[g]), k1_acc));
            }
        }
        sum0 = fma(k0_acc, rw, sum0);
        sum1 = fma(k1_acc, rw, sum1);
    }

    if (p.shared_inter_dim > 0u) {
        uint sg_shift = ctz(p.shared_group_size);
        uint sh_grps = p.shared_inter_dim >> sg_shift;
        ulong sh_pk_cols = ulong(p.shared_inter_dim >> 1);
        const device bf16_t* sh_x = SharedInter + ulong(tok) * p.shared_inter_dim;
        const device uchar* sw0 = ShW2Q + ulong(r0) * sh_pk_cols;
        const device uchar* sw1 = ShW2Q + ulong(r1) * sh_pk_cols;
        const device bf16_t* ss0 = ShS2 + ulong(r0) * sh_grps;
        const device bf16_t* ss1 = ShS2 + ulong(r1) * sh_grps;
        const device bf16_t* sz0 = ShZ2 + ulong(r0) * sh_grps;
        const device bf16_t* sz1 = ShZ2 + ulong(r1) * sh_grps;

        uint num_octs = p.shared_inter_dim >> 3;
        float sh0 = 0.0f;
        float sh1 = 0.0f;
        for (uint oct = lane; oct < num_octs; oct += 32u) {
            uint c0 = oct << 3;
            uint g = c0 >> sg_shift;
            float4 a0 = bf16x4_to_f32x4(sh_x + c0);
            float4 a1 = bf16x4_to_f32x4(sh_x + c0 + 4u);
            float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
            uint pk0 = *reinterpret_cast<const device uint*>(sw0 + (oct << 2));
            uint pk1 = *reinterpret_cast<const device uint*>(sw1 + (oct << 2));
            sh0 = fma(moe_q4_dot8_fast(pk0, a0, a1), bf16_to_f32(ss0[g]), fma(xsum, bf16_to_f32(sz0[g]), sh0));
            sh1 = fma(moe_q4_dot8_fast(pk1, a0, a1), bf16_to_f32(ss1[g]), fma(xsum, bf16_to_f32(sz1[g]), sh1));
        }
        sum0 += sh0;
        sum1 += sh1;
    }

    float tot0 = simd_sum(sum0);
    float tot1 = simd_sum(sum1);
    if (lane == 0u) {
        ulong h_base = ulong(tok) * p.hidden_dim;
        Hidden[h_base + row0] = f32_to_bf16(bf16_to_f32(Hidden[h_base + row0]) + tot0);
        if (row0 + 1u < p.hidden_dim) {
            Hidden[h_base + row0 + 1u] = f32_to_bf16(bf16_to_f32(Hidden[h_base + row0 + 1u]) + tot1);
        }
    }
}

// ============================================================================
// Fused Post-MoE `routed_down + shared_down + residual_add` (BF16 weights)
// Grid: (ceil(hidden_dim / 4), num_tokens, 1), TG: (128, 1, 1)
// ============================================================================
kernel void bf16_moe_down_shared_add_bf16(
    const device bf16_t* Inter [[buffer(0)]],
    const device bf16_t* W2 [[buffer(1)]],
    const device uint* TopKIdx [[buffer(2)]],
    const device float* TopKW [[buffer(3)]],
    const device bf16_t* SharedInter [[buffer(4)]],
    const device bf16_t* ShW2 [[buffer(5)]],
    device bf16_t* Hidden [[buffer(6)]],
    constant MoeDownSharedAddParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4u + sgitg;
    uint tok = tgid.y;
    if (row >= p.hidden_dim || tok >= p.num_tokens) return;

    float sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw = TopKW[pair_idx];
        const device bf16_t* ir = Inter + ulong(pair_idx) * p.inter_dim;
        const device bf16_t* wr = W2 + (ulong(exp_id) * p.hidden_dim + row) * p.inter_dim;
        float acc = 0.0f;
        for (uint c = lane; c < p.inter_dim; c += 32u) {
            acc = fma(bf16_to_f32(ir[c]), bf16_to_f32(wr[c]), acc);
        }
        sum = fma(acc, rw, sum);
    }

    if (p.shared_inter_dim > 0u) {
        const device bf16_t* sh_x = SharedInter + ulong(tok) * p.shared_inter_dim;
        const device bf16_t* sw = ShW2 + ulong(row) * p.shared_inter_dim;
        float sh_acc = 0.0f;
        for (uint c = lane; c < p.shared_inter_dim; c += 32u) {
            sh_acc = fma(bf16_to_f32(sh_x[c]), bf16_to_f32(sw[c]), sh_acc);
        }
        sum += sh_acc;
    }

    float tot = simd_sum(sum);
    if (lane == 0u) {
        ulong idx = ulong(tok) * p.hidden_dim + row;
        Hidden[idx] = f32_to_bf16(bf16_to_f32(Hidden[idx]) + tot);
    }
}
