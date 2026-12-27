// Shared backend-generic Sigmoid-Bias MoE Router and 2-Matrix ReLU^2 Sparse MoE Metal kernels
// (`BF16`, `NVFP4 [1,16]`, `MXFP8 [1,32]`, and `MLX-Affine Q4/Q8`) for `tensa-ops`
// (`clade:RFC-160`, `clade:PLAN-122`).

#include "tensa_bf16_compat.h"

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

struct Relu2ElemParams {
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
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
                choice[base + j] = 0.0f;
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
inline float mlx_q4_dot_row(
    const device bf16_t* xr,
    const device uchar* wq_row,
    const device bf16_t* sc_row,
    const device bf16_t* zr_row,
    uint in_dim,
    uint g_shift,
    uint lane
) {
    float acc = 0.0f;
    uint num_octs = in_dim >> 3; // 8 nibbles per uint
    for (uint oct = lane; oct < num_octs; oct += 32u) {
        uint k0 = oct << 3;
        uint g = k0 >> g_shift;
        float4 a0 = bf16x4_to_f32x4(xr + k0);
        float4 a1 = bf16x4_to_f32x4(xr + k0 + 4u);
        float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
        uint pk = *reinterpret_cast<const device uint*>(wq_row + (oct << 2));
        float d = moe_q4_dot8(pk, a0, a1);
        acc = fma(d, bf16_to_f32(sc_row[g]), fma(xsum, bf16_to_f32(zr_row[g]), acc));
    }
    return simd_sum(acc);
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
    float total = mlx_q4_dot_row(
        X + ulong(tok) * p.hidden_dim,
        W1Q + row_idx * (p.hidden_dim >> 1),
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
        float d = mlx_q4_dot_row(
            Inter + ulong(pair_idx) * p.inter_dim,
            W2Q + row_idx * (p.inter_dim >> 1),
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

// Multi-token expert-grouped MLX-Affine Q4 kernels (reads each expert weight ONCE per <=8 tokens!)
kernel void mlx_moe_up_relu2_grouped_4b_bf16(
    const device bf16_t* X [[buffer(0)]],
    const device uchar* W1Q [[buffer(1)]],
    const device bf16_t* S1 [[buffer(2)]],
    const device bf16_t* Z1 [[buffer(3)]],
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
    uint g_shift = ctz(p.group_size);
    uint n_grps = p.hidden_dim >> g_shift;
    ulong row_idx = ulong(exp_id) * p.inter_dim + inter_row;
    const device uchar* wq_row = W1Q + row_idx * (p.hidden_dim >> 1);
    const device bf16_t* sc_row = S1 + row_idx * n_grps;
    const device bf16_t* zr_row = Z1 + row_idx * n_grps;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint num_octs = p.hidden_dim >> 3;
    for (uint oct = lane; oct < num_octs; oct += 32u) {
        uint k0 = oct << 3;
        uint g = k0 >> g_shift;
        float sc = bf16_to_f32(sc_row[g]);
        float zr = bf16_to_f32(zr_row[g]);
        uint pk = *reinterpret_cast<const device uint*>(wq_row + (oct << 2));
        for (uint ti = 0u; ti < cnt; ++ti) {
            uint tok = tile.p[ti] / p.top_k;
            const device bf16_t* xr = X + ulong(tok) * p.hidden_dim + k0;
            float4 a0 = bf16x4_to_f32x4(xr);
            float4 a1 = bf16x4_to_f32x4(xr + 4u);
            float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
            acc[ti] = fma(moe_q4_dot8(pk, a0, a1), sc, fma(xsum, zr, acc[ti]));
        }
    }
    for (uint ti = 0u; ti < cnt; ++ti) {
        float total = simd_sum(acc[ti]);
        if (lane == 0u) {
            Inter[ulong(tile.p[ti]) * p.inter_dim + inter_row] =
                f32_to_bf16(relu2_f32_scalar(total));
        }
    }
}

kernel void mlx_moe_down_grouped_4b_f32(
    const device bf16_t* Inter [[buffer(0)]],
    const device uchar* W2Q [[buffer(1)]],
    const device bf16_t* S2 [[buffer(2)]],
    const device bf16_t* Z2 [[buffer(3)]],
    const device Relu2MoeTile* Tiles [[buffer(4)]],
    const device uint* TileCount [[buffer(5)]],
    const device float* TopKW [[buffer(6)]],
    device float* PartialOut [[buffer(7)]],
    constant Relu2MoeParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= TileCount[2]) return;
    uint out_row = tgid.x * 4u + sgitg;
    if (out_row >= p.hidden_dim) return;

    Relu2MoeTile tile = Tiles[tile_idx];
    uint exp_id = tile.exp_id;
    uint cnt = min(tile.cnt, 8u);
    uint g_shift = ctz(p.group_size);
    uint n_grps = p.inter_dim >> g_shift;
    ulong row_idx = ulong(exp_id) * p.hidden_dim + out_row;
    const device uchar* wq_row = W2Q + row_idx * (p.inter_dim >> 1);
    const device bf16_t* sc_row = S2 + row_idx * n_grps;
    const device bf16_t* zr_row = Z2 + row_idx * n_grps;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint num_octs = p.inter_dim >> 3;
    for (uint oct = lane; oct < num_octs; oct += 32u) {
        uint k0 = oct << 3;
        uint g = k0 >> g_shift;
        float sc = bf16_to_f32(sc_row[g]);
        float zr = bf16_to_f32(zr_row[g]);
        uint pk = *reinterpret_cast<const device uint*>(wq_row + (oct << 2));
        for (uint ti = 0u; ti < cnt; ++ti) {
            const device bf16_t* ir = Inter + ulong(tile.p[ti]) * p.inter_dim + k0;
            float4 a0 = bf16x4_to_f32x4(ir);
            float4 a1 = bf16x4_to_f32x4(ir + 4u);
            float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
            acc[ti] = fma(moe_q4_dot8(pk, a0, a1), sc, fma(xsum, zr, acc[ti]));
        }
    }
    for (uint ti = 0u; ti < cnt; ++ti) {
        uint pair_idx = tile.p[ti];
        float total = simd_sum(acc[ti]) * TopKW[pair_idx];
        if (lane == 0u) {
            PartialOut[ulong(pair_idx) * p.hidden_dim + out_row] = total;
        }
    }
}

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
