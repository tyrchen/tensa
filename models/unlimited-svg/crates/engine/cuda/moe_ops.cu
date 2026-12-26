#include "common.cuh"

// ============================================================================
// Unlimited-SVG Fused 64-Expert Top-6 Softmax MoE + SwiGLU Kernels (BF16/Q8/Q4)
// ============================================================================

struct MoeParams {
    uint S;
    uint D;
    uint I;
    uint E;
    uint top_k;
    uint G;
};

TENSA_KERNEL swiglu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* gate,
    const bf16_t* up,
    bf16_t* out,
    uint n
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    const float g = bf16_to_f32(gate[gid]);
    const float silu = g / (1.0f + expf(-g));
    out[gid] = f32_to_bf16(silu * bf16_to_f32(up[gid]));
}

struct SwigluSplitParams {
    uint rows;
    uint inter_dim;
};

TENSA_KERNEL swiglu_split_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* gate_up,
    bf16_t* out,
    SwigluSplitParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint i = gid.x;
    const uint r = gid.y;
    if (i >= p.inter_dim || r >= p.rows) return;
    const ulong src_base = static_cast<ulong>(r) * static_cast<ulong>(2u * p.inter_dim);
    const float g = bf16_to_f32(__ldg(gate_up + src_base + static_cast<ulong>(i)));
    const float u = bf16_to_f32(__ldg(gate_up + src_base + static_cast<ulong>(p.inter_dim + i)));
    const float silu = g / (1.0f + expf(-g));
    out[static_cast<ulong>(r) * static_cast<ulong>(p.inter_dim) + static_cast<ulong>(i)] = f32_to_bf16(silu * u);
}

TENSA_KERNEL moe_router_topk6_softmax_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* gate_w,
    uint* topk_idx,
    float* topk_w,
    MoeParams p
) {
    const uint s = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    if (s >= p.S) return;

    __shared__ float s_logits[256];

    if (tid < p.E) {
        const bf16_t* xs = x + static_cast<ulong>(s) * static_cast<ulong>(p.D);
        const bf16_t* ws = gate_w + static_cast<ulong>(tid) * static_cast<ulong>(p.D);
        const uint d4 = p.D >> 2;
        float acc = 0.0f;
        for (uint i = 0u; i < d4; ++i) {
            const float4 xv = bf16x4_to_f32x4(xs + (i << 2));
            const float4 wv = bf16x4_to_f32x4(ws + (i << 2));
            acc += tensa_dot4(xv, wv);
        }
        s_logits[tid] = acc;
    }
    __syncthreads();

    if (tid == 0u) {
        float mx = s_logits[0];
        for (uint e = 1u; e < p.E; ++e) {
            mx = fmaxf(mx, s_logits[e]);
        }
        float denom = 0.0f;
        for (uint e = 0u; e < p.E; ++e) {
            const float v = expf(s_logits[e] - mx);
            s_logits[e] = v;
            denom += v;
        }
        const float inv_d = 1.0f / denom;
        for (uint e = 0u; e < p.E; ++e) {
            s_logits[e] *= inv_d;
        }

        for (uint k = 0u; k < p.top_k; ++k) {
            uint best_e = 0u;
            float best_v = -1.0f;
            for (uint e = 0u; e < p.E; ++e) {
                const float v = s_logits[e];
                if (v > best_v) {
                    best_v = v;
                    best_e = e;
                }
            }
            topk_idx[static_cast<ulong>(s) * static_cast<ulong>(p.top_k) + static_cast<ulong>(k)] = best_e;
            topk_w[static_cast<ulong>(s) * static_cast<ulong>(p.top_k) + static_cast<ulong>(k)] = best_v;
            s_logits[best_e] = -2.0f;
        }
    }
}

TENSA_KERNEL moe_gate_up_swiglu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* gate_w,
    const bf16_t* up_w,
    const uint* topk_idx,
    bf16_t* inter,
    MoeParams p
) {
    constexpr uint NR = 2u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint i0 = gid.y * NR;
    const uint sk = gid.z;
    if (i0 >= p.I || sk >= p.S * p.top_k) return;

    const uint s = sk / p.top_k;
    const uint e = topk_idx[sk];

    const bf16_t* xs = x + static_cast<ulong>(s) * static_cast<ulong>(p.D);
    const ulong e_stride = static_cast<ulong>(p.I) * static_cast<ulong>(p.D);
    const bf16_t* gw_base = gate_w + static_cast<ulong>(e) * e_stride;
    const bf16_t* uw_base = up_w + static_cast<ulong>(e) * e_stride;

    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    for (uint d = lane * 8u; d < p.D; d += 256u) {
        const float4 x0 = bf16x4_to_f32x4(xs + d);
        const float4 x1 = bf16x4_to_f32x4(xs + d + 4u);

#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            const uint row = min(i0 + r, p.I - 1u);
            const ulong row_off = static_cast<ulong>(row) * static_cast<ulong>(p.D) + static_cast<ulong>(d);
            const float4 g0 = bf16x4_to_f32x4(gw_base + row_off);
            const float4 g1 = bf16x4_to_f32x4(gw_base + row_off + 4u);
            const float4 u0 = bf16x4_to_f32x4(uw_base + row_off);
            const float4 u1 = bf16x4_to_f32x4(uw_base + row_off + 4u);
            g_acc[r] += tensa_dot4(x0, g0) + tensa_dot4(x1, g1);
            u_acc[r] += tensa_dot4(x0, u0) + tensa_dot4(x1, u1);
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float gv = simd_sum(g_acc[r]);
        const float uv = simd_sum(u_acc[r]);
        const uint row = i0 + r;
        if (lane == 0u && row < p.I) {
            const float silu = gv / (1.0f + expf(-gv));
            inter[static_cast<ulong>(sk) * static_cast<ulong>(p.I) + static_cast<ulong>(row)] =
                f32_to_bf16(silu * uv);
        }
    }
}

TENSA_KERNEL moe_gate_up_swiglu_q8(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* gate_q,
    const bf16_t* gate_s,
    const bf16_t* gate_b,
    const uchar* up_q,
    const bf16_t* up_s,
    const bf16_t* up_b,
    const uint* topk_idx,
    bf16_t* inter,
    MoeParams p
) {
    constexpr uint NR = 2u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint i0 = gid.y * NR;
    const uint sk = gid.z;
    if (i0 >= p.I || sk >= p.S * p.top_k) return;

    const uint s = sk / p.top_k;
    const uint e = topk_idx[sk];
    const uint n_groups = p.D / 64u;

    const bf16_t* xs = x + static_cast<ulong>(s) * static_cast<ulong>(p.D);
    const ulong e_row_base = static_cast<ulong>(e) * static_cast<ulong>(p.I);

    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    for (uint g = lane >> 3; g < n_groups; g += 4u) {
        const uint d = g * 64u + (lane & 7u) * 8u;
        const float4 x0 = bf16x4_to_f32x4(xs + d);
        const float4 x1 = bf16x4_to_f32x4(xs + d + 4u);
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            const ulong row = e_row_base + static_cast<ulong>(min(i0 + r, p.I - 1u));
            const ulong q_off = row * static_cast<ulong>(p.D) + static_cast<ulong>(d);
            const ulong g_off = row * static_cast<ulong>(n_groups) + static_cast<ulong>(g);

            const uint2 gp = __ldg(reinterpret_cast<const uint2*>(gate_q + q_off));
            const float gdot = fmaf(x0.x, float(gp.x & 0xffu),
                               fmaf(x0.y, float((gp.x >> 8) & 0xffu),
                               fmaf(x0.z, float((gp.x >> 16) & 0xffu),
                               fmaf(x0.w, float(gp.x >> 24),
                               fmaf(x1.x, float(gp.y & 0xffu),
                               fmaf(x1.y, float((gp.y >> 8) & 0xffu),
                               fmaf(x1.z, float((gp.y >> 16) & 0xffu),
                                    x1.w * float(gp.y >> 24))))))));
            g_acc[r] = fmaf(bf16_to_f32(__ldg(gate_s + g_off)), gdot,
                            fmaf(bf16_to_f32(__ldg(gate_b + g_off)), xsum, g_acc[r]));

            const uint2 up = __ldg(reinterpret_cast<const uint2*>(up_q + q_off));
            const float udot = fmaf(x0.x, float(up.x & 0xffu),
                               fmaf(x0.y, float((up.x >> 8) & 0xffu),
                               fmaf(x0.z, float((up.x >> 16) & 0xffu),
                               fmaf(x0.w, float(up.x >> 24),
                               fmaf(x1.x, float(up.y & 0xffu),
                               fmaf(x1.y, float((up.y >> 8) & 0xffu),
                               fmaf(x1.z, float((up.y >> 16) & 0xffu),
                                    x1.w * float(up.y >> 24))))))));
            u_acc[r] = fmaf(bf16_to_f32(__ldg(up_s + g_off)), udot,
                            fmaf(bf16_to_f32(__ldg(up_b + g_off)), xsum, u_acc[r]));
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float gv = simd_sum(g_acc[r]);
        const float uv = simd_sum(u_acc[r]);
        const uint row = i0 + r;
        if (lane == 0u && row < p.I) {
            const float silu = gv / (1.0f + expf(-gv));
            inter[static_cast<ulong>(sk) * static_cast<ulong>(p.I) + static_cast<ulong>(row)] =
                f32_to_bf16(silu * uv);
        }
    }
}

TENSA_KERNEL moe_gate_up_swiglu_q4(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* gate_q,
    const bf16_t* gate_s,
    const bf16_t* gate_b,
    const uchar* up_q,
    const bf16_t* up_s,
    const bf16_t* up_b,
    const uint* topk_idx,
    bf16_t* inter,
    MoeParams p
) {
    constexpr uint NR = 2u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint i0 = gid.y * NR;
    const uint sk = gid.z;
    if (i0 >= p.I || sk >= p.S * p.top_k) return;

    const uint s = sk / p.top_k;
    const uint e = topk_idx[sk];
    const uint n_groups = p.D / 64u;
    const uint d_bytes = p.D / 2u;

    const bf16_t* xs = x + static_cast<ulong>(s) * static_cast<ulong>(p.D);
    const ulong e_row_base = static_cast<ulong>(e) * static_cast<ulong>(p.I);

    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    for (uint g = lane >> 3; g < n_groups; g += 4u) {
        const uint d = g * 64u + (lane & 7u) * 8u;
        const float4 x0 = bf16x4_to_f32x4(xs + d);
        const float4 x1 = bf16x4_to_f32x4(xs + d + 4u);
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            const ulong row = e_row_base + static_cast<ulong>(min(i0 + r, p.I - 1u));
            const ulong q_off = row * static_cast<ulong>(d_bytes) + static_cast<ulong>(d >> 1);
            const ulong g_off = row * static_cast<ulong>(n_groups) + static_cast<ulong>(g);

            const uint gp = __ldg(reinterpret_cast<const uint*>(gate_q + q_off));
            const float gdot = fmaf(x0.x, float( gp        & 0xFu),
                               fmaf(x0.y, float((gp >>  4) & 0xFu),
                               fmaf(x0.z, float((gp >>  8) & 0xFu),
                               fmaf(x0.w, float((gp >> 12) & 0xFu),
                               fmaf(x1.x, float((gp >> 16) & 0xFu),
                               fmaf(x1.y, float((gp >> 20) & 0xFu),
                               fmaf(x1.z, float((gp >> 24) & 0xFu),
                                    x1.w * float((gp >> 28) & 0xFu))))))));
            g_acc[r] = fmaf(bf16_to_f32(__ldg(gate_s + g_off)), gdot,
                            fmaf(bf16_to_f32(__ldg(gate_b + g_off)), xsum, g_acc[r]));

            const uint up = __ldg(reinterpret_cast<const uint*>(up_q + q_off));
            const float udot = fmaf(x0.x, float( up        & 0xFu),
                               fmaf(x0.y, float((up >>  4) & 0xFu),
                               fmaf(x0.z, float((up >>  8) & 0xFu),
                               fmaf(x0.w, float((up >> 12) & 0xFu),
                               fmaf(x1.x, float((up >> 16) & 0xFu),
                               fmaf(x1.y, float((up >> 20) & 0xFu),
                               fmaf(x1.z, float((up >> 24) & 0xFu),
                                    x1.w * float((up >> 28) & 0xFu))))))));
            u_acc[r] = fmaf(bf16_to_f32(__ldg(up_s + g_off)), udot,
                            fmaf(bf16_to_f32(__ldg(up_b + g_off)), xsum, u_acc[r]));
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float gv = simd_sum(g_acc[r]);
        const float uv = simd_sum(u_acc[r]);
        const uint row = i0 + r;
        if (lane == 0u && row < p.I) {
            const float silu = gv / (1.0f + expf(-gv));
            inter[static_cast<ulong>(sk) * static_cast<ulong>(p.I) + static_cast<ulong>(row)] =
                f32_to_bf16(silu * uv);
        }
    }
}

TENSA_KERNEL moe_down_combine_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* inter,
    const bf16_t* down_w,
    const uint* topk_idx,
    const float* topk_w,
    const bf16_t* shared_out,
    bf16_t* hidden,
    MoeParams p
) {
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint d0 = gid.y * NR;
    const uint s = gid.z;
    if (d0 >= p.D || s >= p.S) return;

    const ulong e_stride = static_cast<ulong>(p.D) * static_cast<ulong>(p.I);
    float tot[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0u; k < p.top_k; ++k) {
        const uint sk = s * p.top_k + k;
        const uint e = topk_idx[sk];
        const float wk = topk_w[sk];
        const bf16_t* inp = inter + static_cast<ulong>(sk) * static_cast<ulong>(p.I);
        const bf16_t* dw = down_w + static_cast<ulong>(e) * e_stride;

        float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint i = lane * 8u; i < p.I; i += 256u) {
            const float4 v0 = bf16x4_to_f32x4(inp + i);
            const float4 v1 = bf16x4_to_f32x4(inp + i + 4u);

#pragma unroll
            for (uint r = 0u; r < NR; ++r) {
                const uint row = min(d0 + r, p.D - 1u);
                const ulong woff = static_cast<ulong>(row) * static_cast<ulong>(p.I) + static_cast<ulong>(i);
                const float4 w0 = bf16x4_to_f32x4(dw + woff);
                const float4 w1 = bf16x4_to_f32x4(dw + woff + 4u);
                acc[r] += tensa_dot4(v0, w0) + tensa_dot4(v1, w1);
            }
        }
#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            tot[r] = fmaf(wk, acc[r], tot[r]);
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float val = simd_sum(tot[r]);
        const uint col = d0 + r;
        if (lane == 0u && col < p.D) {
            const ulong idx = static_cast<ulong>(s) * static_cast<ulong>(p.D) + static_cast<ulong>(col);
            hidden[idx] = f32_to_bf16(bf16_to_f32(hidden[idx]) + bf16_to_f32(shared_out[idx]) + val);
        }
    }
}

TENSA_KERNEL moe_down_combine_q8(
    TENSA_GRID_PARAM,
    const bf16_t* inter,
    const uchar* down_q,
    const bf16_t* down_s,
    const bf16_t* down_b,
    const uint* topk_idx,
    const float* topk_w,
    const bf16_t* shared_out,
    bf16_t* hidden,
    MoeParams p
) {
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint d0 = gid.y * NR;
    const uint s = gid.z;
    if (d0 >= p.D || s >= p.S) return;

    const uint n_groups = p.I / 64u;
    float tot[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0u; k < p.top_k; ++k) {
        const uint sk = s * p.top_k + k;
        const uint e = topk_idx[sk];
        const float wk = topk_w[sk];
        const bf16_t* inp = inter + static_cast<ulong>(sk) * static_cast<ulong>(p.I);
        const ulong e_row_base = static_cast<ulong>(e) * static_cast<ulong>(p.D);

        float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint g = lane >> 3; g < n_groups; g += 4u) {
            const uint i = g * 64u + (lane & 7u) * 8u;
            const float4 v0 = bf16x4_to_f32x4(inp + i);
            const float4 v1 = bf16x4_to_f32x4(inp + i + 4u);
            const float isum = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w);

#pragma unroll
            for (uint r = 0u; r < NR; ++r) {
                const ulong row = e_row_base + static_cast<ulong>(min(d0 + r, p.D - 1u));
                const uint2 wp = __ldg(reinterpret_cast<const uint2*>(
                    down_q + row * static_cast<ulong>(p.I) + static_cast<ulong>(i)
                ));
                const float dot = fmaf(v0.x, float(wp.x & 0xffu),
                                  fmaf(v0.y, float((wp.x >> 8) & 0xffu),
                                  fmaf(v0.z, float((wp.x >> 16) & 0xffu),
                                  fmaf(v0.w, float(wp.x >> 24),
                                  fmaf(v1.x, float(wp.y & 0xffu),
                                  fmaf(v1.y, float((wp.y >> 8) & 0xffu),
                                  fmaf(v1.z, float((wp.y >> 16) & 0xffu),
                                       v1.w * float(wp.y >> 24))))))));
                const ulong g_off = row * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
                acc[r] = fmaf(bf16_to_f32(__ldg(down_s + g_off)), dot,
                              fmaf(bf16_to_f32(__ldg(down_b + g_off)), isum, acc[r]));
            }
        }
#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            tot[r] = fmaf(wk, acc[r], tot[r]);
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float val = simd_sum(tot[r]);
        const uint col = d0 + r;
        if (lane == 0u && col < p.D) {
            const ulong idx = static_cast<ulong>(s) * static_cast<ulong>(p.D) + static_cast<ulong>(col);
            hidden[idx] = f32_to_bf16(bf16_to_f32(hidden[idx]) + bf16_to_f32(shared_out[idx]) + val);
        }
    }
}
TENSA_KERNEL moe_down_combine_q4(
    TENSA_GRID_PARAM,
    const bf16_t* inter,
    const uchar* down_q,
    const bf16_t* down_s,
    const bf16_t* down_b,
    const uint* topk_idx,
    const float* topk_w,
    const bf16_t* shared_out,
    bf16_t* hidden,
    MoeParams p
) {
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint d0 = gid.y * NR;
    const uint s = gid.z;
    if (d0 >= p.D || s >= p.S) return;

    const uint n_groups = p.I / 64u;
    const uint i_bytes = p.I / 2u;
    float tot[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0u; k < p.top_k; ++k) {
        const uint sk = s * p.top_k + k;
        const uint e = topk_idx[sk];
        const float wk = topk_w[sk];
        const bf16_t* inp = inter + static_cast<ulong>(sk) * static_cast<ulong>(p.I);
        const ulong e_row_base = static_cast<ulong>(e) * static_cast<ulong>(p.D);

        float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint g = lane >> 3; g < n_groups; g += 4u) {
            const uint i = g * 64u + (lane & 7u) * 8u;
            const float4 v0 = bf16x4_to_f32x4(inp + i);
            const float4 v1 = bf16x4_to_f32x4(inp + i + 4u);
            const float isum = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w);

#pragma unroll
            for (uint r = 0u; r < NR; ++r) {
                const ulong row = e_row_base + static_cast<ulong>(min(d0 + r, p.D - 1u));
                const uint pk = __ldg(reinterpret_cast<const uint*>(
                    down_q + row * static_cast<ulong>(i_bytes) + static_cast<ulong>(i >> 1)
                ));
                const float dot = fmaf(v0.x, float( pk        & 0xFu),
                                  fmaf(v0.y, float((pk >>  4) & 0xFu),
                                  fmaf(v0.z, float((pk >>  8) & 0xFu),
                                  fmaf(v0.w, float((pk >> 12) & 0xFu),
                                  fmaf(v1.x, float((pk >> 16) & 0xFu),
                                  fmaf(v1.y, float((pk >> 20) & 0xFu),
                                  fmaf(v1.z, float((pk >> 24) & 0xFu),
                                       v1.w * float((pk >> 28) & 0xFu))))))));
                const ulong g_off = row * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
                acc[r] = fmaf(bf16_to_f32(__ldg(down_s + g_off)), dot,
                              fmaf(bf16_to_f32(__ldg(down_b + g_off)), isum, acc[r]));
            }
        }
#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            tot[r] = fmaf(wk, acc[r], tot[r]);
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float val = simd_sum(tot[r]);
        const uint col = d0 + r;
        if (lane == 0u && col < p.D) {
            const ulong idx = static_cast<ulong>(s) * static_cast<ulong>(p.D) + static_cast<ulong>(col);
            hidden[idx] = f32_to_bf16(bf16_to_f32(hidden[idx]) + bf16_to_f32(shared_out[idx]) + val);
        }
    }
}

// ============================================================================
// GPU Grouped-GEMM MoE Prefill (32x weight reuse via SM80 BF16 Tensor Cores!)
// ============================================================================

TENSA_KERNEL moe_group_tokens(
    TENSA_GRID_PARAM,
    const uint* topk_idx,
    uint* expert_offsets,
    uint* sorted_tokens,
    uint* inv_map,
    MoeParams p
) {
    const uint tid = thread_index_in_threadgroup();
    const uint total = p.S * p.top_k;
    uint cnt = 0u;
    if (tid < p.E) {
        for (uint sk = 0u; sk < total; ++sk) {
            if (__ldg(topk_idx + sk) == tid) ++cnt;
        }
    }
    __shared__ uint s_cnt[64];
    if (tid < 64u) s_cnt[tid] = cnt;
    __syncthreads();
    if (tid == 0u) {
        uint acc = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            expert_offsets[e] = acc;
            const uint c = s_cnt[e];
            s_cnt[e] = acc;
            acc += c;
        }
        expert_offsets[p.E] = acc;
    }
    __syncthreads();
    if (tid < p.E) {
        uint pos = s_cnt[tid];
        for (uint sk = 0u; sk < total; ++sk) {
            if (__ldg(topk_idx + sk) == tid) {
                sorted_tokens[pos] = sk / p.top_k;
                inv_map[sk] = pos;
                ++pos;
            }
        }
    }
}

TENSA_KERNEL moe_gather_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uint* sorted_tokens,
    bf16_t* x_grouped,
    MoeParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint pos = gid.y;
    if (d >= p.D || pos >= p.S * p.top_k) return;
    const uint s = __ldg(sorted_tokens + pos);
    x_grouped[static_cast<ulong>(pos) * static_cast<ulong>(p.D) + static_cast<ulong>(d)] =
        __ldg(x + static_cast<ulong>(s) * static_cast<ulong>(p.D) + static_cast<ulong>(d));
}

TENSA_KERNEL moe_scatter_combine_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* down_grouped,
    const uint* inv_map,
    const float* topk_w,
    const bf16_t* shared_out,
    bf16_t* hidden,
    MoeParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint s = gid.y;
    if (d >= p.D || s >= p.S) return;
    const ulong idx = static_cast<ulong>(s) * static_cast<ulong>(p.D) + static_cast<ulong>(d);
    float acc = bf16_to_f32(hidden[idx]) + bf16_to_f32(__ldg(shared_out + idx));
    for (uint k = 0u; k < p.top_k; ++k) {
        const uint sk = s * p.top_k + k;
        const uint pos = __ldg(inv_map + sk);
        acc = fmaf(
            __ldg(topk_w + sk),
            bf16_to_f32(__ldg(down_grouped + static_cast<ulong>(pos) * static_cast<ulong>(p.D) + static_cast<ulong>(d))),
            acc
        );
    }
    hidden[idx] = f32_to_bf16(acc);
}

namespace usvg_moe_detail {

__device__ __forceinline__ uint pack2_bf16(bf16_t lo, bf16_t hi) {
    return static_cast<uint>(lo) | (static_cast<uint>(hi) << 16);
}

template <int BITS>
__device__ __forceinline__ void dequant_tile_32x64_cu(
    const uchar* W_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* sB,
    ulong row_base,
    uint col0,
    uint n_dim,
    uint k_dim,
    uint g,
    uint tid
) {
    constexpr uint BK = 64u;
    const uint n_groups = k_dim / 64u;
    const uint k_bytes = (BITS == 8) ? k_dim : (k_dim >> 1);
    const uint r = tid >> 2;
    const uint chunk = (tid & 3u) << 4;
    const uint gn = col0 + r;
    const uint k0 = g * BK;
    bf16_t* dst = sB + r * BK + chunk;
    if (gn < n_dim) {
        const ulong full_row = row_base + static_cast<ulong>(gn);
        const ulong gidx = full_row * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
        const float sc = bf16_to_f32(__ldg(scales + gidx));
        const float zr = bf16_to_f32(__ldg(biases + gidx));
        if constexpr (BITS == 8) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(W_q + full_row * static_cast<ulong>(k_bytes) + static_cast<ulong>(k0 + chunk)));
            const uint ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                dst[j * 4u + 0u] = f32_to_bf16(fmaf(float( ws[j]        & 0xFFu), sc, zr));
                dst[j * 4u + 1u] = f32_to_bf16(fmaf(float((ws[j] >>  8) & 0xFFu), sc, zr));
                dst[j * 4u + 2u] = f32_to_bf16(fmaf(float((ws[j] >> 16) & 0xFFu), sc, zr));
                dst[j * 4u + 3u] = f32_to_bf16(fmaf(float((ws[j] >> 24) & 0xFFu), sc, zr));
            }
        } else {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(W_q + full_row * static_cast<ulong>(k_bytes) + static_cast<ulong>((k0 + chunk) >> 1)));
            const uint ws[2] = {raw.x, raw.y};
#pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                dst[j * 8u + 0u] = f32_to_bf16(fmaf(float( ws[j]        & 0xFu), sc, zr));
                dst[j * 8u + 1u] = f32_to_bf16(fmaf(float((ws[j] >>  4) & 0xFu), sc, zr));
                dst[j * 8u + 2u] = f32_to_bf16(fmaf(float((ws[j] >>  8) & 0xFu), sc, zr));
                dst[j * 8u + 3u] = f32_to_bf16(fmaf(float((ws[j] >> 12) & 0xFu), sc, zr));
                dst[j * 8u + 4u] = f32_to_bf16(fmaf(float((ws[j] >> 16) & 0xFu), sc, zr));
                dst[j * 8u + 5u] = f32_to_bf16(fmaf(float((ws[j] >> 20) & 0xFu), sc, zr));
                dst[j * 8u + 6u] = f32_to_bf16(fmaf(float((ws[j] >> 24) & 0xFu), sc, zr));
                dst[j * 8u + 7u] = f32_to_bf16(fmaf(float((ws[j] >> 28) & 0xFu), sc, zr));
            }
        }
    } else {
#pragma unroll
        for (uint j = 0u; j < 16u; ++j) dst[j] = 0u;
    }
}

__device__ __forceinline__ void mma_tile_32x32x64_cu(
    const bf16_t* sA,
    const bf16_t* sB,
    uint wm,
    uint wn,
    uint lane,
    float (&acc)[2][4]
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint gid4 = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint row_a0 = wm * 16u + gid4;
    const uint row_a1 = row_a0 + 8u;
#pragma unroll
    for (uint kd = 0u; kd < 64u; kd += 16u) {
        uint a[4];
        a[0] = pack2_bf16(sA[row_a0 * 64u + kd + tid4 * 2u],      sA[row_a0 * 64u + kd + tid4 * 2u + 1u]);
        a[1] = pack2_bf16(sA[row_a1 * 64u + kd + tid4 * 2u],      sA[row_a1 * 64u + kd + tid4 * 2u + 1u]);
        a[2] = pack2_bf16(sA[row_a0 * 64u + kd + tid4 * 2u + 8u], sA[row_a0 * 64u + kd + tid4 * 2u + 9u]);
        a[3] = pack2_bf16(sA[row_a1 * 64u + kd + tid4 * 2u + 8u], sA[row_a1 * 64u + kd + tid4 * 2u + 9u]);
#pragma unroll
        for (uint nj = 0u; nj < 2u; ++nj) {
            const uint bn = wn * 16u + nj * 8u + gid4;
            uint b_frag[2];
            b_frag[0] = pack2_bf16(sB[bn * 64u + kd + tid4 * 2u],      sB[bn * 64u + kd + tid4 * 2u + 1u]);
            b_frag[1] = pack2_bf16(sB[bn * 64u + kd + tid4 * 2u + 8u], sB[bn * 64u + kd + tid4 * 2u + 9u]);
            tensa_mma_m16n8k16_bf16(acc[nj], a, b_frag, acc[nj]);
        }
    }
#endif
}

template <int BITS>
__device__ __forceinline__ void grouped_gate_up_q_cu(
    const uint3 tgid,
    const bf16_t* x_grouped,
    const uchar* gate_q,
    const bf16_t* gate_s,
    const bf16_t* gate_b,
    const uchar* up_q,
    const bf16_t* up_s,
    const bf16_t* up_b,
    const uint* expert_offsets,
    bf16_t* inter_grouped,
    MoeParams p
) {
    constexpr uint BM = 32u, BN = 32u, BK = 64u;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint e = tgid.z;
    if (e >= p.E) return;
    const uint off = __ldg(expert_offsets + e);
    const uint cnt = __ldg(expert_offsets + e + 1u) - off;
    const uint local_m0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (local_m0 >= cnt || col0 >= p.I) return;

    const uint m_rem = min(BM, cnt - local_m0);
    const ulong e_row_base = static_cast<ulong>(e) * static_cast<ulong>(p.I);
    const uint n_groups = p.D / 64u;

    __shared__ bf16_t sA[BM * BK];
    __shared__ bf16_t sB[BN * BK];

    const uint wm = sgitg >> 1;
    const uint wn = sgitg & 1u;
    float cG[2][4] = {{0,0,0,0}, {0,0,0,0}};
    float cU[2][4] = {{0,0,0,0}, {0,0,0,0}};

    const uint r = tid >> 2;
    const uint chunk = (tid & 3u) << 4;
    for (uint g = 0u; g < n_groups; ++g) {
        const uint k0 = g * BK;
        bf16_t* dst_a = sA + r * BK + chunk;
        if (r < m_rem) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                x_grouped + static_cast<ulong>(off + local_m0 + r) * static_cast<ulong>(p.D) + static_cast<ulong>(k0 + chunk)
            );
            uint4* dst4 = reinterpret_cast<uint4*>(dst_a);
            dst4[0] = __ldg(src4 + 0);
            dst4[1] = __ldg(src4 + 1);
        } else {
            uint4* dst4 = reinterpret_cast<uint4*>(dst_a);
            dst4[0] = make_uint4(0, 0, 0, 0);
            dst4[1] = make_uint4(0, 0, 0, 0);
        }
        dequant_tile_32x64_cu<BITS>(gate_q, gate_s, gate_b, sB, e_row_base, col0, p.I, p.D, g, tid);
        __syncthreads();
        mma_tile_32x32x64_cu(sA, sB, wm, wn, lane, cG);
        __syncthreads();

        dequant_tile_32x64_cu<BITS>(up_q, up_s, up_b, sB, e_row_base, col0, p.I, p.D, g, tid);
        __syncthreads();
        mma_tile_32x32x64_cu(sA, sB, wm, wn, lane, cU);
        __syncthreads();
    }

    const uint gid4 = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint r0 = wm * 16u + gid4;
    const uint r1 = r0 + 8u;
    auto swiglu_b = [](float g_val, float u_val) -> bf16_t {
        return f32_to_bf16((g_val / (1.0f + expf(-g_val))) * u_val);
    };
#pragma unroll
    for (uint nj = 0u; nj < 2u; ++nj) {
        const uint c0 = col0 + wn * 16u + nj * 8u + tid4 * 2u;
        if (r0 < m_rem && c0 + 1u < p.I) {
            const ulong dst0 = static_cast<ulong>(off + local_m0 + r0) * static_cast<ulong>(p.I) + c0;
            inter_grouped[dst0]      = swiglu_b(cG[nj][0], cU[nj][0]);
            inter_grouped[dst0 + 1u] = swiglu_b(cG[nj][1], cU[nj][1]);
        }
        if (r1 < m_rem && c0 + 1u < p.I) {
            const ulong dst1 = static_cast<ulong>(off + local_m0 + r1) * static_cast<ulong>(p.I) + c0;
            inter_grouped[dst1]      = swiglu_b(cG[nj][2], cU[nj][2]);
            inter_grouped[dst1 + 1u] = swiglu_b(cG[nj][3], cU[nj][3]);
        }
    }
}

template <int BITS>
__device__ __forceinline__ void grouped_down_q_cu(
    const uint3 tgid,
    const bf16_t* inter_grouped,
    const uchar* down_q,
    const bf16_t* down_s,
    const bf16_t* down_b,
    const uint* expert_offsets,
    bf16_t* down_grouped,
    MoeParams p
) {
    constexpr uint BM = 32u, BN = 32u, BK = 64u;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint e = tgid.z;
    if (e >= p.E) return;
    const uint off = __ldg(expert_offsets + e);
    const uint cnt = __ldg(expert_offsets + e + 1u) - off;
    const uint local_m0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (local_m0 >= cnt || col0 >= p.D) return;

    const uint m_rem = min(BM, cnt - local_m0);
    const ulong e_row_base = static_cast<ulong>(e) * static_cast<ulong>(p.D);
    const uint n_groups = p.I / 64u;

    __shared__ bf16_t sA[BM * BK];
    __shared__ bf16_t sB[BN * BK];

    const uint wm = sgitg >> 1;
    const uint wn = sgitg & 1u;
    float cD[2][4] = {{0,0,0,0}, {0,0,0,0}};

    const uint r = tid >> 2;
    const uint chunk = (tid & 3u) << 4;
    for (uint g = 0u; g < n_groups; ++g) {
        const uint k0 = g * BK;
        bf16_t* dst_a = sA + r * BK + chunk;
        if (r < m_rem) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                inter_grouped + static_cast<ulong>(off + local_m0 + r) * static_cast<ulong>(p.I) + static_cast<ulong>(k0 + chunk)
            );
            uint4* dst4 = reinterpret_cast<uint4*>(dst_a);
            dst4[0] = __ldg(src4 + 0);
            dst4[1] = __ldg(src4 + 1);
        } else {
            uint4* dst4 = reinterpret_cast<uint4*>(dst_a);
            dst4[0] = make_uint4(0, 0, 0, 0);
            dst4[1] = make_uint4(0, 0, 0, 0);
        }
        dequant_tile_32x64_cu<BITS>(down_q, down_s, down_b, sB, e_row_base, col0, p.D, p.I, g, tid);
        __syncthreads();
        mma_tile_32x32x64_cu(sA, sB, wm, wn, lane, cD);
        __syncthreads();
    }

    const uint gid4 = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint r0 = wm * 16u + gid4;
    const uint r1 = r0 + 8u;
#pragma unroll
    for (uint nj = 0u; nj < 2u; ++nj) {
        const uint c0 = col0 + wn * 16u + nj * 8u + tid4 * 2u;
        if (r0 < m_rem && c0 + 1u < p.D) {
            const ulong dst0 = static_cast<ulong>(off + local_m0 + r0) * static_cast<ulong>(p.D) + c0;
            down_grouped[dst0]      = f32_to_bf16(cD[nj][0]);
            down_grouped[dst0 + 1u] = f32_to_bf16(cD[nj][1]);
        }
        if (r1 < m_rem && c0 + 1u < p.D) {
            const ulong dst1 = static_cast<ulong>(off + local_m0 + r1) * static_cast<ulong>(p.D) + c0;
            down_grouped[dst1]      = f32_to_bf16(cD[nj][2]);
            down_grouped[dst1 + 1u] = f32_to_bf16(cD[nj][3]);
        }
    }
}

} // namespace usvg_moe_detail

TENSA_KERNEL moe_grouped_gate_up_swiglu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x_grouped,
    const bf16_t* gate_w,
    const bf16_t* up_w,
    const uint* expert_offsets,
    bf16_t* inter_grouped,
    MoeParams p
) {
    constexpr uint BM = 32u, BN = 32u, BK = 64u;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint e = tgid.z;
    if (e >= p.E) return;
    const uint off = __ldg(expert_offsets + e);
    const uint cnt = __ldg(expert_offsets + e + 1u) - off;
    const uint local_m0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (local_m0 >= cnt || col0 >= p.I) return;

    const uint m_rem = min(BM, cnt - local_m0);
    const ulong e_row_base = static_cast<ulong>(e) * static_cast<ulong>(p.I);
    __shared__ bf16_t sA[BM * BK];
    __shared__ bf16_t sB[BN * BK];

    const uint wm = sgitg >> 1;
    const uint wn = sgitg & 1u;
    float cG[2][4] = {{0,0,0,0}, {0,0,0,0}};
    float cU[2][4] = {{0,0,0,0}, {0,0,0,0}};
    const uint r = tid >> 2;
    const uint chunk = (tid & 3u) << 4;

    for (uint k0 = 0u; k0 < p.D; k0 += BK) {
        uint4* dst_a4 = reinterpret_cast<uint4*>(sA + r * BK + chunk);
        if (r < m_rem) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                x_grouped + static_cast<ulong>(off + local_m0 + r) * static_cast<ulong>(p.D) + static_cast<ulong>(k0 + chunk)
            );
            dst_a4[0] = __ldg(src4 + 0); dst_a4[1] = __ldg(src4 + 1);
        } else {
            dst_a4[0] = make_uint4(0,0,0,0); dst_a4[1] = make_uint4(0,0,0,0);
        }
        uint4* dst_b4 = reinterpret_cast<uint4*>(sB + r * BK + chunk);
        if (col0 + r < p.I) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                gate_w + (e_row_base + static_cast<ulong>(col0 + r)) * static_cast<ulong>(p.D) + static_cast<ulong>(k0 + chunk)
            );
            dst_b4[0] = __ldg(src4 + 0); dst_b4[1] = __ldg(src4 + 1);
        } else {
            dst_b4[0] = make_uint4(0,0,0,0); dst_b4[1] = make_uint4(0,0,0,0);
        }
        __syncthreads();
        usvg_moe_detail::mma_tile_32x32x64_cu(sA, sB, wm, wn, lane, cG);
        __syncthreads();

        if (col0 + r < p.I) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                up_w + (e_row_base + static_cast<ulong>(col0 + r)) * static_cast<ulong>(p.D) + static_cast<ulong>(k0 + chunk)
            );
            dst_b4[0] = __ldg(src4 + 0); dst_b4[1] = __ldg(src4 + 1);
        } else {
            dst_b4[0] = make_uint4(0,0,0,0); dst_b4[1] = make_uint4(0,0,0,0);
        }
        __syncthreads();
        usvg_moe_detail::mma_tile_32x32x64_cu(sA, sB, wm, wn, lane, cU);
        __syncthreads();
    }

    const uint gid4 = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint r0 = wm * 16u + gid4;
    const uint r1 = r0 + 8u;
    auto swiglu_b = [](float g_val, float u_val) -> bf16_t {
        return f32_to_bf16((g_val / (1.0f + expf(-g_val))) * u_val);
    };
#pragma unroll
    for (uint nj = 0u; nj < 2u; ++nj) {
        const uint c0 = col0 + wn * 16u + nj * 8u + tid4 * 2u;
        if (r0 < m_rem && c0 + 1u < p.I) {
            const ulong dst0 = static_cast<ulong>(off + local_m0 + r0) * static_cast<ulong>(p.I) + c0;
            inter_grouped[dst0]      = swiglu_b(cG[nj][0], cU[nj][0]);
            inter_grouped[dst0 + 1u] = swiglu_b(cG[nj][1], cU[nj][1]);
        }
        if (r1 < m_rem && c0 + 1u < p.I) {
            const ulong dst1 = static_cast<ulong>(off + local_m0 + r1) * static_cast<ulong>(p.I) + c0;
            inter_grouped[dst1]      = swiglu_b(cG[nj][2], cU[nj][2]);
            inter_grouped[dst1 + 1u] = swiglu_b(cG[nj][3], cU[nj][3]);
        }
    }
}

TENSA_KERNEL moe_grouped_gate_up_swiglu_q8(
    TENSA_GRID_PARAM,
    const bf16_t* x_grouped,
    const uchar* gate_q,
    const bf16_t* gate_s,
    const bf16_t* gate_b,
    const uchar* up_q,
    const bf16_t* up_s,
    const bf16_t* up_b,
    const uint* expert_offsets,
    bf16_t* inter_grouped,
    MoeParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    usvg_moe_detail::grouped_gate_up_q_cu<8>(tgid, x_grouped, gate_q, gate_s, gate_b, up_q, up_s, up_b, expert_offsets, inter_grouped, p);
}

TENSA_KERNEL moe_grouped_gate_up_swiglu_q4(
    TENSA_GRID_PARAM,
    const bf16_t* x_grouped,
    const uchar* gate_q,
    const bf16_t* gate_s,
    const bf16_t* gate_b,
    const uchar* up_q,
    const bf16_t* up_s,
    const bf16_t* up_b,
    const uint* expert_offsets,
    bf16_t* inter_grouped,
    MoeParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    usvg_moe_detail::grouped_gate_up_q_cu<4>(tgid, x_grouped, gate_q, gate_s, gate_b, up_q, up_s, up_b, expert_offsets, inter_grouped, p);
}

TENSA_KERNEL moe_grouped_down_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* inter_grouped,
    const bf16_t* down_w,
    const uint* expert_offsets,
    bf16_t* down_grouped,
    MoeParams p
) {
    constexpr uint BM = 32u, BN = 32u, BK = 64u;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint e = tgid.z;
    if (e >= p.E) return;
    const uint off = __ldg(expert_offsets + e);
    const uint cnt = __ldg(expert_offsets + e + 1u) - off;
    const uint local_m0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (local_m0 >= cnt || col0 >= p.D) return;

    const uint m_rem = min(BM, cnt - local_m0);
    const ulong e_row_base = static_cast<ulong>(e) * static_cast<ulong>(p.D);
    __shared__ bf16_t sA[BM * BK];
    __shared__ bf16_t sB[BN * BK];

    const uint wm = sgitg >> 1;
    const uint wn = sgitg & 1u;
    float cD[2][4] = {{0,0,0,0}, {0,0,0,0}};
    const uint r = tid >> 2;
    const uint chunk = (tid & 3u) << 4;

    for (uint k0 = 0u; k0 < p.I; k0 += BK) {
        uint4* dst_a4 = reinterpret_cast<uint4*>(sA + r * BK + chunk);
        if (r < m_rem) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                inter_grouped + static_cast<ulong>(off + local_m0 + r) * static_cast<ulong>(p.I) + static_cast<ulong>(k0 + chunk)
            );
            dst_a4[0] = __ldg(src4 + 0); dst_a4[1] = __ldg(src4 + 1);
        } else {
            dst_a4[0] = make_uint4(0,0,0,0); dst_a4[1] = make_uint4(0,0,0,0);
        }
        uint4* dst_b4 = reinterpret_cast<uint4*>(sB + r * BK + chunk);
        if (col0 + r < p.D) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                down_w + (e_row_base + static_cast<ulong>(col0 + r)) * static_cast<ulong>(p.I) + static_cast<ulong>(k0 + chunk)
            );
            dst_b4[0] = __ldg(src4 + 0); dst_b4[1] = __ldg(src4 + 1);
        } else {
            dst_b4[0] = make_uint4(0,0,0,0); dst_b4[1] = make_uint4(0,0,0,0);
        }
        __syncthreads();
        usvg_moe_detail::mma_tile_32x32x64_cu(sA, sB, wm, wn, lane, cD);
        __syncthreads();
    }

    const uint gid4 = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint r0 = wm * 16u + gid4;
    const uint r1 = r0 + 8u;
#pragma unroll
    for (uint nj = 0u; nj < 2u; ++nj) {
        const uint c0 = col0 + wn * 16u + nj * 8u + tid4 * 2u;
        if (r0 < m_rem && c0 + 1u < p.D) {
            const ulong dst0 = static_cast<ulong>(off + local_m0 + r0) * static_cast<ulong>(p.D) + c0;
            down_grouped[dst0]      = f32_to_bf16(cD[nj][0]);
            down_grouped[dst0 + 1u] = f32_to_bf16(cD[nj][1]);
        }
        if (r1 < m_rem && c0 + 1u < p.D) {
            const ulong dst1 = static_cast<ulong>(off + local_m0 + r1) * static_cast<ulong>(p.D) + c0;
            down_grouped[dst1]      = f32_to_bf16(cD[nj][2]);
            down_grouped[dst1 + 1u] = f32_to_bf16(cD[nj][3]);
        }
    }
}

TENSA_KERNEL moe_grouped_down_q8(
    TENSA_GRID_PARAM,
    const bf16_t* inter_grouped,
    const uchar* down_q,
    const bf16_t* down_s,
    const bf16_t* down_b,
    const uint* expert_offsets,
    bf16_t* down_grouped,
    MoeParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    usvg_moe_detail::grouped_down_q_cu<8>(tgid, inter_grouped, down_q, down_s, down_b, expert_offsets, down_grouped, p);
}

TENSA_KERNEL moe_grouped_down_q4(
    TENSA_GRID_PARAM,
    const bf16_t* inter_grouped,
    const uchar* down_q,
    const bf16_t* down_s,
    const bf16_t* down_b,
    const uint* expert_offsets,
    bf16_t* down_grouped,
    MoeParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    usvg_moe_detail::grouped_down_q_cu<4>(tgid, inter_grouped, down_q, down_s, down_b, expert_offsets, down_grouped, p);
}
