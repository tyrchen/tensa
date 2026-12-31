// Shared backend-generic Sigmoid-Bias MoE Router and 2-Matrix ReLU^2 Sparse MoE CUDA kernels
// (`BF16`, `NVFP4 [1,16]`, `MXFP8 [1,32]`, and `MLX-Affine Q4/Q8`) for `tensa-ops`
// (`clade:RFC-160`, `clade:PLAN-122`).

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

__device__ __forceinline__ float relu2_f32_scalar(float x) {
    float r = fmaxf(x, 0.0f);
    return r * r;
}

__device__ __forceinline__ float moe_sigmoid_f32(float x) {
    return (x >= -80.0f) ? (1.0f / (1.0f + expf(-x))) : 0.0f;
}

__device__ __forceinline__ uint moe_ctz_u32(uint x) {
    return (x == 0u) ? 32u : static_cast<uint>(__ffs(static_cast<int>(x)) - 1);
}

__device__ __forceinline__ float moe_q4_dot8(uint pk, float4 a0, float4 a1) {
    float4 w0 = make_float4(
        static_cast<float>(pk & 15u),
        static_cast<float>((pk >> 4u) & 15u),
        static_cast<float>((pk >> 8u) & 15u),
        static_cast<float>((pk >> 12u) & 15u)
    );
    float4 w1 = make_float4(
        static_cast<float>((pk >> 16u) & 15u),
        static_cast<float>((pk >> 20u) & 15u),
        static_cast<float>((pk >> 24u) & 15u),
        static_cast<float>((pk >> 28u) & 15u)
    );
    return tensa_dot4(a0, w0) + tensa_dot4(a1, w1);
}

// Zero-I2F IEEE-754 magic-float Q4 dot product: decodes each 4-bit unsigned nibble q in 0..15
// into exact `16.0f + q` via pure LOP3/SHL (`0x41800000 | ((pk << s) & 0x00780000)`).
// Caller compensates with `fmaf(-16.0f, sc, zr)` on the activation sum.
__device__ __forceinline__ float moe_q4_dot8_bias16(uint pk, uint4 xv) {
    const float x0 = bf16_to_f32(xv.x & 0xffffu), x1 = bf16_to_f32(xv.x >> 16);
    const float x2 = bf16_to_f32(xv.y & 0xffffu), x3 = bf16_to_f32(xv.y >> 16);
    const float x4 = bf16_to_f32(xv.z & 0xffffu), x5 = bf16_to_f32(xv.z >> 16);
    const float x6 = bf16_to_f32(xv.w & 0xffffu), x7 = bf16_to_f32(xv.w >> 16);
    const float q0 = __uint_as_float(0x41800000u | ((pk << 19) & 0x00780000u));
    const float q1 = __uint_as_float(0x41800000u | ((pk << 15) & 0x00780000u));
    const float q2 = __uint_as_float(0x41800000u | ((pk << 11) & 0x00780000u));
    const float q3 = __uint_as_float(0x41800000u | ((pk <<  7) & 0x00780000u));
    const float q4 = __uint_as_float(0x41800000u | ((pk <<  3) & 0x00780000u));
    const float q5 = __uint_as_float(0x41800000u | ((pk >>  1) & 0x00780000u));
    const float q6 = __uint_as_float(0x41800000u | ((pk >>  5) & 0x00780000u));
    const float q7 = __uint_as_float(0x41800000u | ((pk >>  9) & 0x00780000u));
    return fmaf(x0, q0, fmaf(x1, q1, fmaf(x2, q2, fmaf(x3, q3,
           fmaf(x4, q4, fmaf(x5, q5, fmaf(x6, q6, x7 * q7)))))));
}

__device__ __forceinline__ float moe_bf16_sum_u4(uint4 xv) {
    return ((bf16_to_f32(xv.x & 0xffffu) + bf16_to_f32(xv.x >> 16))
          + (bf16_to_f32(xv.y & 0xffffu) + bf16_to_f32(xv.y >> 16)))
         + ((bf16_to_f32(xv.z & 0xffffu) + bf16_to_f32(xv.z >> 16))
          + (bf16_to_f32(xv.w & 0xffffu) + bf16_to_f32(xv.w >> 16)));
}

__device__ __forceinline__ float4 moe_decode_fp4_u16_f32(ushort pk) {
    return tensa_e2m1_u16_to_f32x4(pk);
}

__device__ __forceinline__ float moe_e4m3_to_f32(uchar b) {
    return tensa_e4m3_to_f32<false>(b);
}

__device__ __forceinline__ float2 moe_e4m3x2_to_f32(ushort b2) {
    return tensa_e4m3x2_to_f32<false>(b2);
}

__device__ __forceinline__ float moe_nvfp4_dot_blk16_u2_u4(uint2 pk, uint4 xv0, uint4 xv1) {
    return tensa_nvfp4_dot_blk16_u2_u4(pk, xv0, xv1);
}

__device__ __forceinline__ float moe_ue8m0_to_f32(uchar e) {
    if (e == 0u) return __uint_as_float(0x00400000u);
    if (e == 255u) return __int_as_float(0x7fc00000);
    return __uint_as_float(static_cast<uint>(e) << 23u);
}

template <bool IS_BF16>
__device__ __forceinline__ void moe_sigmoid_bias_router_impl(
    const float* LogitsF32,
    const bf16_t* LogitsBf16,
    const float* Bias,
    uint* TopKIdx,
    float* TopKW,
    MoeSigmoidRouterParams p,
    uint t,
    uint in_row
) {
    uint lane = threadIdx.x & 31u;
    if (t >= p.num_tokens || p.num_experts == 0u || p.num_experts > 256u
        || p.top_k == 0u || p.top_k > 16u || p.top_k > p.num_experts) {
        return;
    }

    __shared__ float sh_ch[256];
    __shared__ float sh_gs[64];
    __shared__ uint sh_sel_idx[16];
    __shared__ float sh_sel_w[16];

    float sc[8];
    float ch[8];
    const uint n_slots = (p.num_experts + 31u) >> 5;
    const ulong row_off = static_cast<ulong>(in_row) * p.num_experts;
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint e = lane + (i << 5);
        if (e < p.num_experts) {
            float raw = IS_BF16
                ? bf16_to_f32(__ldg(LogitsBf16 + row_off + e))
                : LogitsF32[row_off + e];
            float s = moe_sigmoid_f32(raw);
            float c = (p.has_bias != 0u) ? (s + __ldg(Bias + e)) : s;
            sc[i] = s;
            ch[i] = c;
            if (p.n_group > 1u && p.topk_group < p.n_group) {
                sh_ch[e] = c;
            }
        } else {
            sc[i] = 0.0f;
            ch[i] = -INFINITY;
        }
    }

    // 32-lane warp-parallel group top-k masking (zero 2.5 KiB local stack spill).
    if (p.n_group > 1u && p.topk_group < p.n_group && p.n_group <= 64u) {
        __syncwarp();
        const uint g_size = p.num_experts / p.n_group;
        for (uint g = lane; g < p.n_group; g += 32u) {
            float top1 = -INFINITY;
            float top2 = -INFINITY;
            uint base = g * g_size;
            for (uint j = 0u; j < g_size; ++j) {
                float v = sh_ch[base + j];
                if (v > top1) {
                    top2 = top1;
                    top1 = v;
                } else if (v > top2) {
                    top2 = v;
                }
            }
            sh_gs[g] = (g_size >= 2u) ? (top1 + top2) : top1;
        }
        __syncwarp();

        ulong allowed_mask = 0ull;
        for (uint kg = 0u; kg < p.topk_group; ++kg) {
            float lmax = -INFINITY;
            uint lbest_g = 0xFFFFFFFFu;
            for (uint g = lane; g < p.n_group; g += 32u) {
                if (((allowed_mask >> g) & 1ull) == 0ull && sh_gs[g] > lmax) {
                    lmax = sh_gs[g];
                    lbest_g = g;
                }
            }
            float gmax = simd_max(lmax);
            uint cand = (lmax == gmax && lbest_g < p.n_group) ? lbest_g : 0xFFFFFFFFu;
            uint win_g = cand;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint other = __shfl_xor_sync(0xFFFFFFFFu, win_g, off);
                win_g = (other < win_g) ? other : win_g;
            }
            if (win_g < p.n_group) {
                allowed_mask |= (1ull << win_g);
            }
        }
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            if (i < n_slots) {
                uint e = lane + (i << 5);
                if (e < p.num_experts) {
                    uint g = e / g_size;
                    if (((allowed_mask >> g) & 1ull) == 0ull) {
                        ch[i] = -INFINITY;
                    }
                }
            }
        }
    }

    float w_sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        float lmax = -INFINITY;
        uint lbest_e = 0xFFFFFFFFu;
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            if (i < n_slots) {
                uint e = lane + (i << 5);
                if (e < p.num_experts && ch[i] > lmax) {
                    lmax = ch[i];
                    lbest_e = e;
                }
            }
        }
        float gmax = simd_max(lmax);
        uint cand = (lmax == gmax && lbest_e < p.num_experts) ? lbest_e : 0xFFFFFFFFu;
        uint win_e = cand;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint other = __shfl_xor_sync(0xFFFFFFFFu, win_e, off);
            win_e = (other < win_e) ? other : win_e;
        }
        float win_s = 0.0f;
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            if (i < n_slots) {
                uint e = lane + (i << 5);
                if (e == win_e) {
                    win_s = sc[i];
                    ch[i] = -INFINITY;
                }
            }
        }
        float bcast_s = simd_sum(win_s);
        if (lane == 0u) {
            sh_sel_idx[k] = win_e;
            sh_sel_w[k] = bcast_s;
        }
        w_sum += bcast_s;
    }

    if (lane == 0u) {
        float mult = (p.norm_topk_prob != 0u)
            ? (p.route_scale / (w_sum + p.norm_eps))
            : p.route_scale;
        ulong out_base = static_cast<ulong>(t) * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) {
            TopKIdx[out_base + k] = sh_sel_idx[k];
            TopKW[out_base + k] = sh_sel_w[k] * mult;
        }
    }
}

TENSA_KERNEL moe_sigmoid_bias_router_f32(
    TENSA_GRID_PARAM,
    const float* Logits,
    const float* Bias,
    uint* TopKIdx,
    float* TopKW,
    MoeSigmoidRouterParams p
) {
    const uint t = threadgroup_position_in_grid().x;
    moe_sigmoid_bias_router_impl<false>(Logits, nullptr, Bias, TopKIdx, TopKW, p, t, t);
}

TENSA_KERNEL moe_sigmoid_bias_router_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Logits,
    const float* Bias,
    uint* TopKIdx,
    float* TopKW,
    MoeSigmoidRouterParams p
) {
    const uint t = threadgroup_position_in_grid().x;
    moe_sigmoid_bias_router_impl<true>(nullptr, Logits, Bias, TopKIdx, TopKW, p, t, t);
}

TENSA_KERNEL_BOUNDS(256, 4) moe_linear_sigmoid_bias_router_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* GateW,
    const float* Bias,
    uint* TopKIdx,
    float* TopKW,
    MoeFusedRouterParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint tid = threadIdx.x;
    uint sgitg = tid >> 5;
    uint lane = tid & 31u;
    uint t = tgid.x;
    if (t >= p.num_tokens || p.num_experts == 0u || p.num_experts > 256u
        || p.top_k == 0u || p.top_k > 16u || p.top_k > p.num_experts || p.hidden_dim == 0u) {
        return;
    }

    __shared__ float tg_logits[256];
    const bf16_t* xr = X + static_cast<ulong>(t) * p.hidden_dim;
    const bool vec8 = ((p.hidden_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(GateW) & 15u) == 0u);
    for (uint e = sgitg; e < p.num_experts; e += 8u) {
        const bf16_t* wr = GateW + static_cast<ulong>(e) * p.hidden_dim;
        float acc = 0.0f;
        if (vec8) {
            const uint k8 = p.hidden_dim >> 3;
            const uint4* xv4 = reinterpret_cast<const uint4*>(xr);
            const uint4* wv4 = reinterpret_cast<const uint4*>(wr);
            for (uint i = lane; i < k8; i += 32u) {
                const uint4 xv = __ldg(xv4 + i);
                const uint4 wv = __ldg(wv4 + i);
                acc = fmaf(__uint_as_float(xv.x << 16),          __uint_as_float(wv.x << 16),          acc);
                acc = fmaf(__uint_as_float(xv.x & 0xFFFF0000u),  __uint_as_float(wv.x & 0xFFFF0000u),  acc);
                acc = fmaf(__uint_as_float(xv.y << 16),          __uint_as_float(wv.y << 16),          acc);
                acc = fmaf(__uint_as_float(xv.y & 0xFFFF0000u),  __uint_as_float(wv.y & 0xFFFF0000u),  acc);
                acc = fmaf(__uint_as_float(xv.z << 16),          __uint_as_float(wv.z << 16),          acc);
                acc = fmaf(__uint_as_float(xv.z & 0xFFFF0000u),  __uint_as_float(wv.z & 0xFFFF0000u),  acc);
                acc = fmaf(__uint_as_float(xv.w << 16),          __uint_as_float(wv.w << 16),          acc);
                acc = fmaf(__uint_as_float(xv.w & 0xFFFF0000u),  __uint_as_float(wv.w & 0xFFFF0000u),  acc);
            }
        } else {
            for (uint c = lane; c < p.hidden_dim; c += 32u) {
                acc = fmaf(bf16_to_f32(xr[c]), bf16_to_f32(wr[c]), acc);
            }
        }
        float s = simd_sum(acc);
        if (lane == 0u) tg_logits[e] = s;
    }
    __syncthreads();

    if (sgitg != 0u) return;

    MoeSigmoidRouterParams sp;
    sp.num_tokens = p.num_tokens;
    sp.num_experts = p.num_experts;
    sp.top_k = p.top_k;
    sp.n_group = p.n_group;
    sp.topk_group = p.topk_group;
    sp.has_bias = p.has_bias;
    sp.norm_topk_prob = p.norm_topk_prob;
    sp.route_scale = p.route_scale;
    sp.norm_eps = p.norm_eps;
    sp.pad0 = 0u;
    sp.pad1 = 0u;
    sp.pad2 = 0u;
    moe_sigmoid_bias_router_impl<false>(tg_logits, nullptr, Bias, TopKIdx, TopKW, sp, t, 0u);
}

TENSA_KERNEL relu2_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    bf16_t* Y,
    Relu2ElemParams p
) {
    uint3 gid = thread_position_in_grid();
    if (gid.x >= p.count) return;
    Y[gid.x] = f32_to_bf16(relu2_f32_scalar(bf16_to_f32(X[gid.x])));
}

TENSA_KERNEL relu2_f32(
    TENSA_GRID_PARAM,
    const float* X,
    float* Y,
    Relu2ElemParams p
) {
    uint3 gid = thread_position_in_grid();
    if (gid.x >= p.count) return;
    Y[gid.x] = relu2_f32_scalar(X[gid.x]);
}

TENSA_KERNEL add_f32_bf16_to_bf16(
    TENSA_GRID_PARAM,
    const float* A,
    const bf16_t* B,
    bf16_t* Out,
    Relu2ElemParams p
) {
    uint3 gid = thread_position_in_grid();
    uint i0 = gid.x << 2;
    for (uint i = i0; i < p.count && i < i0 + 4u; ++i) {
        Out[i] = f32_to_bf16(A[i] + bf16_to_f32(B[i]));
    }
}

TENSA_KERNEL add3_f32_bf16_rmsnorm_bf16(
    TENSA_GRID_PARAM,
    bf16_t* Hidden,
    const float* Routed,
    const bf16_t* Shared,
    const bf16_t* NormW,
    bf16_t* NormOut,
    Add3RmsNormParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint tid = threadIdx.x;
    uint sgitg = tid >> 5;
    uint lane = tid & 31u;
    uint t = tgid.x;
    if (t >= p.num_tokens || p.hidden_dim == 0u) return;

    __shared__ float sg_sq[8];
    ulong row_off = static_cast<ulong>(t) * p.hidden_dim;
    bf16_t* h_row = Hidden + row_off;
    const float* r_row = Routed + row_off;
    const bf16_t* s_row = Shared + row_off;
    bf16_t* o_row = NormOut + row_off;

    const bool vec8 = ((p.hidden_dim & 7u) == 0u) && (p.hidden_dim <= 4096u)
        && ((reinterpret_cast<size_t>(h_row) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(r_row) & 15u) == 0u)
        && ((p.has_shared == 0u) || ((reinterpret_cast<size_t>(s_row) & 15u) == 0u))
        && ((reinterpret_cast<size_t>(NormW) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(o_row) & 15u) == 0u);
    if (vec8) {
        const uint d8 = p.hidden_dim >> 3;
        uint4* h4 = reinterpret_cast<uint4*>(h_row);
        const float4* r4 = reinterpret_cast<const float4*>(r_row);
        const uint4* s4 = reinterpret_cast<const uint4*>(s_row);
        const uint4* w4 = reinterpret_cast<const uint4*>(NormW);
        uint4* o4 = reinterpret_cast<uint4*>(o_row);

        float sum_sq = 0.0f;
        uint4 hv[2];
#pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            const uint idx = tid + (it << 8);
            if (idx < d8) {
                const uint4 hin = h4[idx];
                const float4 rlo = __ldg(r4 + (idx << 1));
                const float4 rhi = __ldg(r4 + (idx << 1) + 1u);
                const uint4 sinv = (p.has_shared != 0u) ? __ldg(s4 + idx) : make_uint4(0u, 0u, 0u, 0u);
                float h0 = bf16_to_f32(hin.x & 0xFFFFu) + rlo.x + ((p.has_shared != 0u) ? bf16_to_f32(sinv.x & 0xFFFFu) : 0.0f);
                float h1 = bf16_to_f32(hin.x >> 16)     + rlo.y + ((p.has_shared != 0u) ? bf16_to_f32(sinv.x >> 16)     : 0.0f);
                float h2 = bf16_to_f32(hin.y & 0xFFFFu) + rlo.z + ((p.has_shared != 0u) ? bf16_to_f32(sinv.y & 0xFFFFu) : 0.0f);
                float h3 = bf16_to_f32(hin.y >> 16)     + rlo.w + ((p.has_shared != 0u) ? bf16_to_f32(sinv.y >> 16)     : 0.0f);
                float h4v = bf16_to_f32(hin.z & 0xFFFFu) + rhi.x + ((p.has_shared != 0u) ? bf16_to_f32(sinv.z & 0xFFFFu) : 0.0f);
                float h5 = bf16_to_f32(hin.z >> 16)     + rhi.y + ((p.has_shared != 0u) ? bf16_to_f32(sinv.z >> 16)     : 0.0f);
                float h6 = bf16_to_f32(hin.w & 0xFFFFu) + rhi.z + ((p.has_shared != 0u) ? bf16_to_f32(sinv.w & 0xFFFFu) : 0.0f);
                float h7 = bf16_to_f32(hin.w >> 16)     + rhi.w + ((p.has_shared != 0u) ? bf16_to_f32(sinv.w >> 16)     : 0.0f);
                sum_sq = fmaf(h0, h0, fmaf(h1, h1, fmaf(h2, h2, fmaf(h3, h3,
                         fmaf(h4v, h4v, fmaf(h5, h5, fmaf(h6, h6, fmaf(h7, h7, sum_sq))))))));
                uint4 hpack = make_uint4(
                    tensa_f32x2_to_bf16x2(h0, h1),
                    tensa_f32x2_to_bf16x2(h2, h3),
                    tensa_f32x2_to_bf16x2(h4v, h5),
                    tensa_f32x2_to_bf16x2(h6, h7)
                );
                h4[idx] = hpack;
                hv[it] = hpack;
            }
        }
        const float w_sum = simd_sum(sum_sq);
        if (lane == 0u) sg_sq[sgitg] = w_sum;
        __syncthreads();
        const float tot_sq = (sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])
                           + (sg_sq[4] + sg_sq[5]) + (sg_sq[6] + sg_sq[7]);
        const float rstd = rsqrtf(tot_sq / static_cast<float>(p.hidden_dim) + p.eps);
#pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            const uint idx = tid + (it << 8);
            if (idx < d8) {
                const uint4 hp = hv[it];
                const uint4 wp = __ldg(w4 + idx);
                o4[idx] = make_uint4(
                    tensa_f32x2_to_bf16x2(
                        bf16_to_f32(hp.x & 0xFFFFu) * rstd * bf16_to_f32(wp.x & 0xFFFFu),
                        bf16_to_f32(hp.x >> 16)     * rstd * bf16_to_f32(wp.x >> 16)
                    ),
                    tensa_f32x2_to_bf16x2(
                        bf16_to_f32(hp.y & 0xFFFFu) * rstd * bf16_to_f32(wp.y & 0xFFFFu),
                        bf16_to_f32(hp.y >> 16)     * rstd * bf16_to_f32(wp.y >> 16)
                    ),
                    tensa_f32x2_to_bf16x2(
                        bf16_to_f32(hp.z & 0xFFFFu) * rstd * bf16_to_f32(wp.z & 0xFFFFu),
                        bf16_to_f32(hp.z >> 16)     * rstd * bf16_to_f32(wp.z >> 16)
                    ),
                    tensa_f32x2_to_bf16x2(
                        bf16_to_f32(hp.w & 0xFFFFu) * rstd * bf16_to_f32(wp.w & 0xFFFFu),
                        bf16_to_f32(hp.w >> 16)     * rstd * bf16_to_f32(wp.w >> 16)
                    )
                );
            }
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint c = tid; c < p.hidden_dim; c += 256u) {
        float h = bf16_to_f32(h_row[c]) + r_row[c];
        if (p.has_shared != 0u) h += bf16_to_f32(s_row[c]);
        h_row[c] = f32_to_bf16(h);
        sum_sq = fmaf(h, h, sum_sq);
    }
    float w_sum = simd_sum(sum_sq);
    if (lane == 0u) sg_sq[sgitg] = w_sum;
    __syncthreads();
    float tot_sq = (sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])
                 + (sg_sq[4] + sg_sq[5]) + (sg_sq[6] + sg_sq[7]);
    float rstd = rsqrtf(tot_sq / static_cast<float>(p.hidden_dim) + p.eps);
    for (uint c = tid; c < p.hidden_dim; c += 256u) {
        o_row[c] = f32_to_bf16(bf16_to_f32(h_row[c]) * rstd * bf16_to_f32(NormW[c]));
    }
}

// Fused 3-way residual add (`hidden += routed_f32 [+ shared_bf16]`) + next pre-RMSNorm + SM120a
// NVFP4 dynamic per-row quantization directly from SMEM (`hidden_dim <= 4096 && % 64 == 0`),
// eliminating downstream `nvfp4_quant_rows_bf16` launches and HBM re-reads.
// Guarded at kernel declaration level so non-SM120a PTX never exports an empty no-op stub.
#if defined(TENSA_CUDA_SM120A) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
TENSA_KERNEL_BOUNDS(256, 2) add3_f32_bf16_rmsnorm_fp4_bf16(
    TENSA_GRID_PARAM,
    bf16_t* Hidden,
    const float* RoutedF32,
    const bf16_t* SharedBf16,
    const bf16_t* NormW,
    bf16_t* NormOut,
    uchar* OutPk,
    uchar* OutSf,
    float* OutRowScale,
    Add3RmsNormParams p
) {
    const uint row = threadgroup_position_in_grid().x;
    if (row >= p.num_tokens) return;
    const uint tid = threadIdx.x;
    const uint sgitg = tid >> 5;
    const uint lane = tid & 31u;
    const uint d8 = p.hidden_dim >> 3;

    __shared__ float sg_red[8];
    __shared__ uint4 s_norm4[512];  // 4096 BF16 = 8 KiB, 16B-aligned

    const ulong base = static_cast<ulong>(row) * p.hidden_dim;
    uint4* h4 = reinterpret_cast<uint4*>(Hidden + base);
    const float4* r4 = reinterpret_cast<const float4*>(RoutedF32 + base);
    const uint4* s4 = reinterpret_cast<const uint4*>(SharedBf16 + base);
    const uint4* w4 = reinterpret_cast<const uint4*>(NormW);
    uint4* o4 = reinterpret_cast<uint4*>(NormOut + base);

    float sum_sq = 0.0f;
    uint4 hv[2];
#pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        const uint idx = tid + (it << 8);
        if (idx < d8) {
            const uint4 hinv = h4[idx];
            const float4 rlo = __ldg(r4 + idx * 2u);
            const float4 rhi = __ldg(r4 + idx * 2u + 1u);
            const uint4 sinv = (p.has_shared != 0u) ? __ldg(s4 + idx) : make_uint4(0u, 0u, 0u, 0u);
            const float h0  = bf16_to_f32(hinv.x & 0xFFFFu) + rlo.x + ((p.has_shared != 0u) ? bf16_to_f32(sinv.x & 0xFFFFu) : 0.0f);
            const float h1  = bf16_to_f32(hinv.x >> 16)     + rlo.y + ((p.has_shared != 0u) ? bf16_to_f32(sinv.x >> 16)     : 0.0f);
            const float h2  = bf16_to_f32(hinv.y & 0xFFFFu) + rlo.z + ((p.has_shared != 0u) ? bf16_to_f32(sinv.y & 0xFFFFu) : 0.0f);
            const float h3  = bf16_to_f32(hinv.y >> 16)     + rlo.w + ((p.has_shared != 0u) ? bf16_to_f32(sinv.y >> 16)     : 0.0f);
            const float h4v = bf16_to_f32(hinv.z & 0xFFFFu) + rhi.x + ((p.has_shared != 0u) ? bf16_to_f32(sinv.z & 0xFFFFu) : 0.0f);
            const float h5  = bf16_to_f32(hinv.z >> 16)     + rhi.y + ((p.has_shared != 0u) ? bf16_to_f32(sinv.z >> 16)     : 0.0f);
            const float h6  = bf16_to_f32(hinv.w & 0xFFFFu) + rhi.z + ((p.has_shared != 0u) ? bf16_to_f32(sinv.w & 0xFFFFu) : 0.0f);
            const float h7  = bf16_to_f32(hinv.w >> 16)     + rhi.w + ((p.has_shared != 0u) ? bf16_to_f32(sinv.w >> 16)     : 0.0f);
            sum_sq = fmaf(h0, h0, fmaf(h1, h1, fmaf(h2, h2, fmaf(h3, h3,
                     fmaf(h4v, h4v, fmaf(h5, h5, fmaf(h6, h6, fmaf(h7, h7, sum_sq))))))));
            const uint4 hpack = make_uint4(
                tensa_f32x2_to_bf16x2(h0, h1),
                tensa_f32x2_to_bf16x2(h2, h3),
                tensa_f32x2_to_bf16x2(h4v, h5),
                tensa_f32x2_to_bf16x2(h6, h7)
            );
            h4[idx] = hpack;
            hv[it] = hpack;
        }
    }
    const float w_sum = simd_sum(sum_sq);
    if (lane == 0u) sg_red[sgitg] = w_sum;
    __syncthreads();
    const float tot_sq = (sg_red[0] + sg_red[1]) + (sg_red[2] + sg_red[3])
                       + (sg_red[4] + sg_red[5]) + (sg_red[6] + sg_red[7]);
    const float rstd = rsqrtf(tot_sq / static_cast<float>(p.hidden_dim) + p.eps);

    float local_amax = 0.0f;
#pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        const uint idx = tid + (it << 8);
        if (idx < d8) {
            const uint4 hp = hv[it];
            const uint4 wp = __ldg(w4 + idx);
            const float y0 = bf16_to_f32(hp.x & 0xFFFFu) * rstd * bf16_to_f32(wp.x & 0xFFFFu);
            const float y1 = bf16_to_f32(hp.x >> 16)     * rstd * bf16_to_f32(wp.x >> 16);
            const float y2 = bf16_to_f32(hp.y & 0xFFFFu) * rstd * bf16_to_f32(wp.y & 0xFFFFu);
            const float y3 = bf16_to_f32(hp.y >> 16)     * rstd * bf16_to_f32(wp.y >> 16);
            const float y4 = bf16_to_f32(hp.z & 0xFFFFu) * rstd * bf16_to_f32(wp.z & 0xFFFFu);
            const float y5 = bf16_to_f32(hp.z >> 16)     * rstd * bf16_to_f32(wp.z >> 16);
            const float y6 = bf16_to_f32(hp.w & 0xFFFFu) * rstd * bf16_to_f32(wp.w & 0xFFFFu);
            const float y7 = bf16_to_f32(hp.w >> 16)     * rstd * bf16_to_f32(wp.w >> 16);
            const uint4 np = make_uint4(
                tensa_f32x2_to_bf16x2(y0, y1),
                tensa_f32x2_to_bf16x2(y2, y3),
                tensa_f32x2_to_bf16x2(y4, y5),
                tensa_f32x2_to_bf16x2(y6, y7)
            );
            o4[idx] = np;
            s_norm4[idx] = np;
            const float m0 = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
            const float m1 = fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7)));
            local_amax = fmaxf(local_amax, fmaxf(m0, m1));
        }
    }
    local_amax = simd_max(local_amax);
    if (lane == 0u) sg_red[sgitg] = local_amax;
    __syncthreads();
    const float row_amax = fmaxf(
        fmaxf(fmaxf(sg_red[0], sg_red[1]), fmaxf(sg_red[2], sg_red[3])),
        fmaxf(fmaxf(sg_red[4], sg_red[5]), fmaxf(sg_red[6], sg_red[7]))
    );
    const float row_scale = fmaxf(row_amax * (1.0f / (6.0f * 256.0f)), 1e-6f);
    const float inv_row_scale = 1.0f / row_scale;
    if (tid == 0u) OutRowScale[row] = row_scale;

    const bf16_t* s_norm = reinterpret_cast<const bf16_t*>(s_norm4);
    const uint num_pairs = p.hidden_dim >> 5;
    uint4* pk_dst = reinterpret_cast<uint4*>(OutPk + static_cast<ulong>(row) * (p.hidden_dim >> 1));
    ushort* sf_dst = reinterpret_cast<ushort*>(OutSf + static_cast<ulong>(row) * (p.hidden_dim >> 4));
    for (uint bp = tid; bp < num_pairs; bp += 256u) {
        const uint k0 = bp << 5;
        uint pk0, pk1, pk2, pk3;
        uchar sf0, sf1;
        tensa_quant_smem_bf16x16_to_nvfp4(s_norm + k0, inv_row_scale, pk0, pk1, sf0);
        tensa_quant_smem_bf16x16_to_nvfp4(s_norm + k0 + 16u, inv_row_scale, pk2, pk3, sf1);
        pk_dst[bp] = make_uint4(pk0, pk1, pk2, pk3);
        sf_dst[bp] = static_cast<ushort>(sf0) | (static_cast<ushort>(sf1) << 8);
    }
}
#endif

TENSA_KERNEL bf16_logits_topk_pass1_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Logits,
    float* PartVals,
    uint* PartIdxs,
    LogitsTopKParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint tid = threadIdx.x;
    uint sgitg = tid >> 5;
    uint lane = tid & 31u;
    uint chunk = tgid.x;
    uint row = tgid.y;
    if (chunk >= p.num_chunks || row >= p.num_rows || p.top_k == 0u || p.top_k > 64u) return;

    uint base = chunk * 4096u;
    uint len = (base < p.vocab_size) ? ((p.vocab_size - base < 4096u) ? (p.vocab_size - base) : 4096u) : 0u;
    const bf16_t* src = Logits + static_cast<ulong>(row) * p.vocab_size + base;

    __shared__ float s_v[4096];
    __shared__ float sg_val[4];
    __shared__ uint sg_idx[4];

    for (uint i = tid; i < 4096u; i += 128u) {
        if (i < len) {
            float v = bf16_to_f32(src[i]);
            s_v[i] = isfinite(v) ? v : -INFINITY;
        } else {
            s_v[i] = -INFINITY;
        }
    }
    __syncthreads();

    ulong out_base = (static_cast<ulong>(row) * p.num_chunks + chunk) * p.top_k;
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
        uint w_idx = (lv == wmax && li < len) ? li : 0xFFFFFFFFu;
        for (int off = 16; off > 0; off >>= 1) {
            uint other = __shfl_xor_sync(0xFFFFFFFFu, w_idx, off);
            w_idx = (other < w_idx) ? other : w_idx;
        }
        if (lane == 0u) {
            sg_val[sgitg] = wmax;
            sg_idx[sgitg] = w_idx;
        }
        __syncthreads();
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
        __syncthreads();
    }
}

TENSA_KERNEL bf16_logits_topk_pass2_f32(
    TENSA_GRID_PARAM,
    float* PartVals,
    const uint* PartIdxs,
    float* OutVals,
    uint* OutIdxs,
    LogitsTopKParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint tid = threadIdx.x;
    uint sgitg = tid >> 5;
    uint lane = tid & 31u;
    uint row = tgid.y;
    if (row >= p.num_rows || p.top_k == 0u || p.top_k > 64u) return;

    uint total = p.num_chunks * p.top_k;
    float* pv = PartVals + static_cast<ulong>(row) * total;
    const uint* pi = PartIdxs + static_cast<ulong>(row) * total;
    ulong out_base = static_cast<ulong>(row) * p.top_k;

    __shared__ float sg_val[4];
    __shared__ uint sg_tok[4];
    __shared__ uint sg_pos[4];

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
        uint w_tok = (lv == wmax && ltok < p.vocab_size) ? ltok : 0xFFFFFFFFu;
        for (int off = 16; off > 0; off >>= 1) {
            uint other = __shfl_xor_sync(0xFFFFFFFFu, w_tok, off);
            w_tok = (other < w_tok) ? other : w_tok;
        }
        uint w_pos = (ltok == w_tok && lv == wmax) ? lpos : 0xFFFFFFFFu;
        for (int off = 16; off > 0; off >>= 1) {
            uint other = __shfl_xor_sync(0xFFFFFFFFu, w_pos, off);
            w_pos = (other < w_pos) ? other : w_pos;
        }
        if (lane == 0u) {
            sg_val[sgitg] = wmax;
            sg_tok[sgitg] = w_tok;
            sg_pos[sgitg] = w_pos;
        }
        __syncthreads();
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
        __syncthreads();
    }
}

__device__ __forceinline__ float bf16_dot_row_vec8(
    const bf16_t* xr,
    const bf16_t* wr,
    uint k_dim,
    uint lane
) {
    float acc = 0.0f;
    const bool vec8 = ((k_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(wr) & 15u) == 0u);
    if (vec8) {
        const uint k8 = k_dim >> 3;
        const uint4* xv4 = reinterpret_cast<const uint4*>(xr);
        const uint4* wv4 = reinterpret_cast<const uint4*>(wr);
        for (uint i = lane; i < k8; i += 32u) {
            const uint4 xv = __ldg(xv4 + i);
            const uint4 wv = __ldg(wv4 + i);
            acc = fmaf(bf16_to_f32(xv.x & 0xffffu), bf16_to_f32(wv.x & 0xffffu), acc);
            acc = fmaf(bf16_to_f32(xv.x >> 16),     bf16_to_f32(wv.x >> 16),     acc);
            acc = fmaf(bf16_to_f32(xv.y & 0xffffu), bf16_to_f32(wv.y & 0xffffu), acc);
            acc = fmaf(bf16_to_f32(xv.y >> 16),     bf16_to_f32(wv.y >> 16),     acc);
            acc = fmaf(bf16_to_f32(xv.z & 0xffffu), bf16_to_f32(wv.z & 0xffffu), acc);
            acc = fmaf(bf16_to_f32(xv.z >> 16),     bf16_to_f32(wv.z >> 16),     acc);
            acc = fmaf(bf16_to_f32(xv.w & 0xffffu), bf16_to_f32(wv.w & 0xffffu), acc);
            acc = fmaf(bf16_to_f32(xv.w >> 16),     bf16_to_f32(wv.w >> 16),     acc);
        }
    } else {
        for (uint k = lane; k < k_dim; k += 32u) {
            acc = fmaf(bf16_to_f32(__ldg(xr + k)), bf16_to_f32(__ldg(wr + k)), acc);
        }
    }
    return simd_sum(acc);
}

TENSA_KERNEL bf16_moe_up_relu2_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* W1,
    const uint* TopKIdx,
    bf16_t* Inter,
    Relu2MoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint inter_row = tgid.x * 4u + sgitg;
    uint pair_idx = tgid.y;
    if (inter_row >= p.inter_dim || pair_idx >= p.num_tokens * p.top_k) return;

    uint tok = pair_idx / p.top_k;
    uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (lane == 0u) Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(0.0f);
        return;
    }

    const bf16_t* xr = X + static_cast<ulong>(tok) * p.hidden_dim;
    const bf16_t* wr = W1 + (static_cast<ulong>(exp_id) * p.inter_dim + inter_row) * p.hidden_dim;
    float total = bf16_dot_row_vec8(xr, wr, p.hidden_dim, lane);
    if (lane == 0u) {
        Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(relu2_f32_scalar(total));
    }
}

TENSA_KERNEL bf16_moe_down_combine_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const bf16_t* W2,
    const uint* TopKIdx,
    const float* TopKW,
    float* Out,
    Relu2MoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint out_row = tgid.x * 4u + sgitg;
    uint tok = tgid.y;
    if (out_row >= p.hidden_dim || tok >= p.num_tokens) return;

    float sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw = TopKW[pair_idx];
        const bf16_t* ir = Inter + static_cast<ulong>(pair_idx) * p.inter_dim;
        const bf16_t* wr = W2 + (static_cast<ulong>(exp_id) * p.hidden_dim + out_row) * p.inter_dim;
        sum = fmaf(bf16_dot_row_vec8(ir, wr, p.inter_dim, lane), rw, sum);
    }
    if (lane == 0u) {
        Out[static_cast<ulong>(tok) * p.hidden_dim + out_row] = sum;
    }
}

// ============================================================================
// 4b. SM80+ Tensor Core 32x64x32 CSR-Grouped BF16 ReLU^2 MoE (+ SIMT tail for cnt <= 2)
//     Reuses `mlx_moe_build_tiles_u32` (CSR 32-token tiles) and `nvfp_moe_reduce_pairs_f32`.
// ============================================================================
TENSA_KERNEL bf16_moe_up_relu2_grouped_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* W1,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    bf16_t* Inter,
    Relu2MoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint tile_limit = (p.pad0 != 0u) ? TileCount[0] : TileCount[2];
    uint tile_idx = tgid.y;
    if (tile_idx >= tile_limit) return;
    uint inter_row = tgid.x * 4u + sgitg;
    if (inter_row >= p.inter_dim) return;

    MlxMoeTile tile = Tiles[tile_idx];
    uint exp_id = tile.exp_id;
    uint cnt = (tile.cnt < 8u) ? tile.cnt : 8u;
    const bf16_t* wr = W1 + (static_cast<ulong>(exp_id) * p.inter_dim + inter_row) * p.hidden_dim;

    for (uint ti = 0u; ti < cnt; ++ti) {
        uint pr = SortedPairs[tile.start + ti];
        uint tok = pr / p.top_k;
        const bf16_t* xr = X + static_cast<ulong>(tok) * p.hidden_dim;
        float total = bf16_dot_row_vec8(xr, wr, p.hidden_dim, lane);
        if (lane == 0u) {
            Inter[static_cast<ulong>(pr) * p.inter_dim + inter_row] = f32_to_bf16(relu2_f32_scalar(total));
        }
    }
}

template <bool ATOMIC_OUT>
__device__ __forceinline__ void bf16_moe_down_grouped_simt_impl(
    const bf16_t* Inter,
    const bf16_t* W2,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    float* OutF32,
    Relu2MoeParams p,
    uint3 tgid
) {
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint tile_limit = (p.pad0 != 0u) ? TileCount[0] : TileCount[2];
    uint tile_idx = tgid.y;
    if (tile_idx >= tile_limit) return;
    uint out_row = tgid.x * 4u + sgitg;
    if (out_row >= p.hidden_dim) return;

    MlxMoeTile tile = Tiles[tile_idx];
    uint exp_id = tile.exp_id;
    uint cnt = (tile.cnt < 8u) ? tile.cnt : 8u;
    const bf16_t* wr = W2 + (static_cast<ulong>(exp_id) * p.hidden_dim + out_row) * p.inter_dim;

    for (uint ti = 0u; ti < cnt; ++ti) {
        uint pr = SortedPairs[tile.start + ti];
        const bf16_t* ir = Inter + static_cast<ulong>(pr) * p.inter_dim;
        float total = bf16_dot_row_vec8(ir, wr, p.inter_dim, lane) * TopKW[pr];
        if (lane == 0u) {
            if constexpr (ATOMIC_OUT) {
                if (total != 0.0f) {
                    const uint tok = pr / p.top_k;
                    tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * p.hidden_dim + out_row, total);
                }
            } else {
                OutF32[static_cast<ulong>(pr) * p.hidden_dim + out_row] = total;
            }
        }
    }
}

TENSA_KERNEL bf16_moe_down_grouped_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const bf16_t* W2,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    float* PartialOut,
    Relu2MoeParams p
) {
    bf16_moe_down_grouped_simt_impl<false>(
        Inter, W2, Tiles, SortedPairs, TileCount, TopKW, PartialOut, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL bf16_moe_down_grouped_atomic_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const bf16_t* W2,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    float* OutF32,
    Relu2MoeParams p
) {
    bf16_moe_down_grouped_simt_impl<true>(
        Inter, W2, Tiles, SortedPairs, TileCount, TopKW, OutF32, p,
        threadgroup_position_in_grid()
    );
}

template <bool IS_DOWN, bool ATOMIC_OUT = false>
__device__ __forceinline__ void bf16_moe_grouped_tc_impl(
    const bf16_t* Act,
    const bf16_t* W,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    bf16_t* OutBf16,
    float* OutF32,
    Relu2MoeParams p,
    uint3 tgid
) {
    const uint simt_cnt = TileCount[0];
    const uint nax_cnt = TileCount[1];
    if (tgid.y >= nax_cnt) return;

    const uint out_dim = IS_DOWN ? p.hidden_dim : p.inter_dim;
    const uint k_dim = IS_DOWN ? p.inter_dim : p.hidden_dim;
    const uint out_base = tgid.x * 64u;
    if (out_base >= out_dim) return;

    const MlxMoeTile tile = Tiles[simt_cnt + tgid.y];
    const uint exp_id = tile.exp_id;
    const uint cnt = (tile.cnt < 32u) ? tile.cnt : 32u;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;

    __shared__ uint tg_pairs[32];
    __shared__ float tg_rw[32];
    if (tid < cnt) {
        const uint pr = SortedPairs[tile.start + tid];
        tg_pairs[tid] = pr;
        if (IS_DOWN) tg_rw[tid] = TopKW[pr];
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint BK = 32u;
    constexpr uint K_PAD = BK + 8u;
    __shared__ __align__(16) ushort sA[2][32u * K_PAD];
    __shared__ __align__(16) ushort sB[2][64u * K_PAD];

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint warp_n_base = warp_id * 16u;

    float acc[2][2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const uint ar = tid >> 2;        // 0..31
    const uint ac = (tid & 3u) << 3; // 0, 8, 16, 24
    const uint br0 = ar;             // 0..31
    const uint br1 = ar + 32u;       // 32..63
    const bool valid_a = (ar < cnt);
    const ulong act_row = valid_a
        ? (IS_DOWN ? static_cast<ulong>(tg_pairs[ar]) : static_cast<ulong>(tg_pairs[ar] / p.top_k))
        : 0ull;
    const bool valid_b0 = (out_base + br0 < out_dim);
    const bool valid_b1 = (out_base + br1 < out_dim);
    const ulong w_row0 = valid_b0 ? (static_cast<ulong>(exp_id) * out_dim + out_base + br0) : 0ull;
    const ulong w_row1 = valid_b1 ? (static_cast<ulong>(exp_id) * out_dim + out_base + br1) : 0ull;
    const bool a_aligned = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(Act) & 15u) == 0u);
    const bool w_aligned = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(W) & 15u) == 0u);
    const bf16_t* a_base = Act + act_row * k_dim;
    const bf16_t* w0_base = W + w_row0 * k_dim;
    const bf16_t* w1_base = W + w_row1 * k_dim;

    auto issue_row8 = [&](ushort* dst, const bf16_t* src, uint k_off, bool valid, bool aligned) {
        const bool ok = valid && (k_off + 8u <= k_dim);
        if (aligned) {
            tensa_cp_async_16_z(dst, src + (ok ? k_off : 0u), ok);
        } else {
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                dst[i] = (valid && k_off + i < k_dim) ? __ldg(src + k_off + i) : 0u;
            }
        }
    };

    const uint num_k = (k_dim + BK - 1u) / BK;
    if (num_k > 0u) {
        issue_row8(sA[0] + ar * K_PAD + ac, a_base, ac, valid_a, a_aligned);
        issue_row8(sB[0] + br0 * K_PAD + ac, w0_base, ac, valid_b0, w_aligned);
        issue_row8(sB[0] + br1 * K_PAD + ac, w1_base, ac, valid_b1, w_aligned);
        tensa_cp_async_commit();
        tensa_cp_async_wait<0>();
        __syncthreads();
    }

    uint cur = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        const uint nxt = cur ^ 1u;
        if (kt + 1u < num_k) {
            const uint k_next = (kt + 1u) * BK;
            issue_row8(sA[nxt] + ar * K_PAD + ac, a_base, k_next + ac, valid_a, a_aligned);
            issue_row8(sB[nxt] + br0 * K_PAD + ac, w0_base, k_next + ac, valid_b0, w_aligned);
            issue_row8(sB[nxt] + br1 * K_PAD + ac, w1_base, k_next + ac, valid_b1, w_aligned);
            tensa_cp_async_commit();
        }

        const uint mat = lane >> 3;
        const uint lane8 = lane & 7u;
        const uint a_row_off = lane8 + ((mat & 1u) << 3);
        const uint a_col_off = (mat >> 1) << 3;
        const uint b_row_off = lane8 + ((mat >> 1) << 3);
        const uint b_col_off = (mat & 1u) << 3;
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint k_sub = ks * 16u;
            uint a0[4], a1[4];
            uint b_pair[4];
            tensa_ldmatrix_x4(a0, sA[cur] + a_row_off * K_PAD + k_sub + a_col_off);
            tensa_ldmatrix_x4(a1, sA[cur] + (16u + a_row_off) * K_PAD + k_sub + a_col_off);
            tensa_ldmatrix_x4(b_pair, sB[cur] + (warp_n_base + b_row_off) * K_PAD + k_sub + b_col_off);
            const uint bf0[2] = {b_pair[0], b_pair[1]};
            const uint bf1[2] = {b_pair[2], b_pair[3]};
            tensa_mma_m16n8k16_bf16(acc[0][0], a0, bf0, acc[0][0]);
            tensa_mma_m16n8k16_bf16(acc[1][0], a1, bf0, acc[1][0]);
            tensa_mma_m16n8k16_bf16(acc[0][1], a0, bf1, acc[0][1]);
            tensa_mma_m16n8k16_bf16(acc[1][1], a1, bf1, acc[1][1]);
        }
        if (kt + 1u < num_k) {
            tensa_cp_async_wait<0>();
            __syncthreads();
        }
        cur = nxt;
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint r0 = static_cast<uint>(mi) * 16u + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint c0 = out_base + warp_n_base + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint c1 = c0 + 1u;
            if (r0 < cnt) {
                const uint pr = tg_pairs[r0];
                if (IS_DOWN) {
                    const float rw = tg_rw[r0];
                    if constexpr (ATOMIC_OUT) {
                        const uint tok = pr / p.top_k;
                        const float v0 = acc[mi][ni][0] * rw;
                        const float v1 = acc[mi][ni][1] * rw;
                        if (c0 < out_dim && v0 != 0.0f) tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + c0, v0);
                        if (c1 < out_dim && v1 != 0.0f) tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + c1, v1);
                    } else {
                        if (c0 < out_dim) OutF32[static_cast<ulong>(pr) * out_dim + c0] = acc[mi][ni][0] * rw;
                        if (c1 < out_dim) OutF32[static_cast<ulong>(pr) * out_dim + c1] = acc[mi][ni][1] * rw;
                    }
                } else {
                    if (c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(relu2_f32_scalar(acc[mi][ni][0]));
                    if (c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(relu2_f32_scalar(acc[mi][ni][1]));
                }
            }
            if (r1 < cnt) {
                const uint pr = tg_pairs[r1];
                if (IS_DOWN) {
                    const float rw = tg_rw[r1];
                    if constexpr (ATOMIC_OUT) {
                        const uint tok = pr / p.top_k;
                        const float v0 = acc[mi][ni][2] * rw;
                        const float v1 = acc[mi][ni][3] * rw;
                        if (c0 < out_dim && v0 != 0.0f) tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + c0, v0);
                        if (c1 < out_dim && v1 != 0.0f) tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + c1, v1);
                    } else {
                        if (c0 < out_dim) OutF32[static_cast<ulong>(pr) * out_dim + c0] = acc[mi][ni][2] * rw;
                        if (c1 < out_dim) OutF32[static_cast<ulong>(pr) * out_dim + c1] = acc[mi][ni][3] * rw;
                    }
                } else {
                    if (c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(relu2_f32_scalar(acc[mi][ni][2]));
                    if (c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(relu2_f32_scalar(acc[mi][ni][3]));
                }
            }
        }
    }
#else
    for (uint col = out_base + warp_id; col < out_base + 64u && col < out_dim; col += 4u) {
        const bf16_t* wr = W + (static_cast<ulong>(exp_id) * out_dim + col) * k_dim;
        for (uint ti = 0u; ti < cnt; ++ti) {
            const uint pr = tg_pairs[ti];
            const ulong a_row = IS_DOWN ? static_cast<ulong>(pr) : static_cast<ulong>(pr / p.top_k);
            const float tot = bf16_dot_row_vec8(Act + a_row * k_dim, wr, k_dim, lane);
            if (lane == 0u) {
                if (IS_DOWN) {
                    const float val = tot * tg_rw[ti];
                    if constexpr (ATOMIC_OUT) {
                        if (val != 0.0f) {
                            const uint tok = pr / p.top_k;
                            tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + col, val);
                        }
                    } else {
                        OutF32[static_cast<ulong>(pr) * out_dim + col] = val;
                    }
                } else {
                    OutBf16[static_cast<ulong>(pr) * out_dim + col] = f32_to_bf16(relu2_f32_scalar(tot));
                }
            }
        }
    }
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) bf16_moe_up_relu2_grouped_nax_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* W1,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    bf16_t* Inter,
    Relu2MoeParams p
) {
    bf16_moe_grouped_tc_impl<false, false>(
        X, W1, Tiles, SortedPairs, TileCount, nullptr, Inter, nullptr, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 2) bf16_moe_down_grouped_nax_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const bf16_t* W2,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    float* PartialOut,
    Relu2MoeParams p
) {
    bf16_moe_grouped_tc_impl<true, false>(
        Inter, W2, Tiles, SortedPairs, TileCount, TopKW, nullptr, PartialOut, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 2) bf16_moe_down_grouped_nax_atomic_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const bf16_t* W2,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    float* OutF32,
    Relu2MoeParams p
) {
    bf16_moe_grouped_tc_impl<true, true>(
        Inter, W2, Tiles, SortedPairs, TileCount, TopKW, nullptr, OutF32, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL nvfp4_moe_up_relu2_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W1,
    const uchar* WS1,
    const float* Amax,
    const uint* TopKIdx,
    bf16_t* Inter,
    Relu2MoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint inter_row = tgid.x * 4u + sgitg;
    uint pair_idx = tgid.y;
    if (inter_row >= p.inter_dim || pair_idx >= p.num_tokens * p.top_k) return;

    uint tok = pair_idx / p.top_k;
    uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (lane == 0u) Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(0.0f);
        return;
    }

    float outer_scale = Amax[exp_id] / p.outer_denom;
    ulong row_idx = static_cast<ulong>(exp_id) * p.inter_dim + inter_row;
    const ushort* w_row = reinterpret_cast<const ushort*>(W1 + row_idx * (p.hidden_dim >> 1));
    const uchar* s_row = WS1 + row_idx * (p.hidden_dim >> 4);
    const bf16_t* x_row = X + static_cast<ulong>(tok) * p.hidden_dim;

    float acc = 0.0f;
    uint num_blocks = p.hidden_dim >> 4;
    const uint2* w_row64 = reinterpret_cast<const uint2*>(w_row);
    const bool aligned_x = ((reinterpret_cast<size_t>(x_row) & 15u) == 0u);
    const bool aligned_w16 = ((p.hidden_dim & 31u) == 0u)
        && ((reinterpret_cast<size_t>(w_row) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(s_row) & 1u) == 0u);
    if (aligned_x && aligned_w16) {
        const uint num_pairs = p.hidden_dim >> 5;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
        const ushort* s2 = reinterpret_cast<const ushort*>(s_row);
        for (uint pb = lane; pb < num_pairs; pb += 32u) {
            const float2 sc = moe_e4m3x2_to_f32(__ldg(s2 + pb));
            const uint4 pk = __ldg(w4 + pb);
            const uint x_idx = pb << 2;
            const float d0 = moe_nvfp4_dot_blk16_u2_u4(
                make_uint2(pk.x, pk.y), __ldg(x4 + x_idx), __ldg(x4 + x_idx + 1u)
            );
            const float d1 = moe_nvfp4_dot_blk16_u2_u4(
                make_uint2(pk.z, pk.w), __ldg(x4 + x_idx + 2u), __ldg(x4 + x_idx + 3u)
            );
            acc = fmaf(d0, sc.x, fmaf(d1, sc.y, acc));
        }
    } else if (aligned_x) {
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        for (uint blk = lane; blk < num_blocks; blk += 32u) {
            const float sc = moe_e4m3_to_f32(__ldg(s_row + blk));
            const uint2 pk64 = __ldg(w_row64 + blk);
            const float bdot = moe_nvfp4_dot_blk16_u2_u4(
                pk64, __ldg(x4 + (blk << 1)), __ldg(x4 + (blk << 1) + 1u)
            );
            acc = fmaf(bdot, sc, acc);
        }
    } else {
        for (uint blk = lane; blk < num_blocks; blk += 32u) {
            float sc = moe_e4m3_to_f32(__ldg(s_row + blk));
            uint k0 = blk << 4;
            const uint2 pk64 = __ldg(w_row64 + blk);
            float bdot = tensa_dot4(bf16x4_to_f32x4(x_row + k0),       moe_decode_fp4_u16_f32(static_cast<ushort>(pk64.x & 0xFFFFu)))
                       + tensa_dot4(bf16x4_to_f32x4(x_row + k0 + 4u),  moe_decode_fp4_u16_f32(static_cast<ushort>(pk64.x >> 16)))
                       + tensa_dot4(bf16x4_to_f32x4(x_row + k0 + 8u),  moe_decode_fp4_u16_f32(static_cast<ushort>(pk64.y & 0xFFFFu)))
                       + tensa_dot4(bf16x4_to_f32x4(x_row + k0 + 12u), moe_decode_fp4_u16_f32(static_cast<ushort>(pk64.y >> 16)));
            acc = fmaf(bdot, sc, acc);
        }
    }
    float total = simd_sum(acc) * outer_scale;
    if (lane == 0u) {
        Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(relu2_f32_scalar(total));
    }
}

// 2-rows/warp (8 rows/block) NVFP4 MoE Up + ReLU^2 for T == 1 decode: loads activation X ONCE
// per 2 weight rows (halves L1/L2 traffic, doubles FMA ILP).
// Grid: (ceil(inter_dim / 8), num_tokens * top_k, 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) nvfp4_moe_up_relu2_nr2_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W1,
    const uchar* WS1,
    const float* Amax,
    const uint* TopKIdx,
    bf16_t* Inter,
    Relu2MoeParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sgitg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint row0 = (tgid.x * 4u + sgitg) * 2u;
    const uint pair_idx = tgid.y;
    if (row0 >= p.inter_dim || pair_idx >= p.num_tokens * p.top_k) return;
    const bool has_r1 = (row0 + 1u) < p.inter_dim;
    const uint row1 = has_r1 ? (row0 + 1u) : row0;

    const uint tok = pair_idx / p.top_k;
    const uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (lane == 0u) {
            Inter[static_cast<ulong>(pair_idx) * p.inter_dim + row0] = f32_to_bf16(0.0f);
            if (has_r1) Inter[static_cast<ulong>(pair_idx) * p.inter_dim + row1] = f32_to_bf16(0.0f);
        }
        return;
    }

    const float outer_scale = __ldg(Amax + exp_id) / p.outer_denom;
    const ulong packed_cols = static_cast<ulong>(p.hidden_dim >> 1);
    const ulong scale_cols = static_cast<ulong>(p.hidden_dim >> 4);
    const ulong base0 = static_cast<ulong>(exp_id) * p.inter_dim + row0;
    const ulong base1 = static_cast<ulong>(exp_id) * p.inter_dim + row1;
    const uchar* w0 = W1 + base0 * packed_cols;
    const uchar* w1 = W1 + base1 * packed_cols;
    const uchar* s0 = WS1 + base0 * scale_cols;
    const uchar* s1 = WS1 + base1 * scale_cols;
    const bf16_t* x_row = X + static_cast<ulong>(tok) * p.hidden_dim;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const bool aligned_x = ((reinterpret_cast<size_t>(x_row) & 15u) == 0u);
    const bool aligned_w16 = ((p.hidden_dim & 31u) == 0u)
        && ((reinterpret_cast<size_t>(w0) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w1) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(s0) & 1u) == 0u)
        && ((reinterpret_cast<size_t>(s1) & 1u) == 0u);
    if (aligned_x && aligned_w16) {
        const uint num_pairs = p.hidden_dim >> 5;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        const uint4* w0_4 = reinterpret_cast<const uint4*>(w0);
        const uint4* w1_4 = reinterpret_cast<const uint4*>(w1);
        const ushort* s0_2 = reinterpret_cast<const ushort*>(s0);
        const ushort* s1_2 = reinterpret_cast<const ushort*>(s1);
        for (uint pb = lane; pb < num_pairs; pb += 32u) {
            const uint x_idx = pb << 2;
            const uint4 xv0 = __ldg(x4 + x_idx);
            const uint4 xv1 = __ldg(x4 + x_idx + 1u);
            const uint4 xv2 = __ldg(x4 + x_idx + 2u);
            const uint4 xv3 = __ldg(x4 + x_idx + 3u);
            const float2 sc0 = moe_e4m3x2_to_f32(__ldg(s0_2 + pb));
            const uint4 pk0 = __ldg(w0_4 + pb);
            acc0 = fmaf(moe_nvfp4_dot_blk16_u2_u4(make_uint2(pk0.x, pk0.y), xv0, xv1), sc0.x,
                   fmaf(moe_nvfp4_dot_blk16_u2_u4(make_uint2(pk0.z, pk0.w), xv2, xv3), sc0.y, acc0));
            if (has_r1) {
                const float2 sc1 = moe_e4m3x2_to_f32(__ldg(s1_2 + pb));
                const uint4 pk1 = __ldg(w1_4 + pb);
                acc1 = fmaf(moe_nvfp4_dot_blk16_u2_u4(make_uint2(pk1.x, pk1.y), xv0, xv1), sc1.x,
                       fmaf(moe_nvfp4_dot_blk16_u2_u4(make_uint2(pk1.z, pk1.w), xv2, xv3), sc1.y, acc1));
            }
        }
    } else {
        const uint num_blocks = p.hidden_dim >> 4;
        const uint2* w0_2 = reinterpret_cast<const uint2*>(w0);
        const uint2* w1_2 = reinterpret_cast<const uint2*>(w1);
        for (uint blk = lane; blk < num_blocks; blk += 32u) {
            const uint k0 = blk << 4;
            const float4 a0 = bf16x4_to_f32x4(x_row + k0);
            const float4 a1 = bf16x4_to_f32x4(x_row + k0 + 4u);
            const float4 a2 = bf16x4_to_f32x4(x_row + k0 + 8u);
            const float4 a3 = bf16x4_to_f32x4(x_row + k0 + 12u);
            const float sc0 = moe_e4m3_to_f32(__ldg(s0 + blk));
            const uint2 pk0 = __ldg(w0_2 + blk);
            const float d0 = tensa_dot4(a0, moe_decode_fp4_u16_f32(static_cast<ushort>(pk0.x & 0xFFFFu)))
                           + tensa_dot4(a1, moe_decode_fp4_u16_f32(static_cast<ushort>(pk0.x >> 16)))
                           + tensa_dot4(a2, moe_decode_fp4_u16_f32(static_cast<ushort>(pk0.y & 0xFFFFu)))
                           + tensa_dot4(a3, moe_decode_fp4_u16_f32(static_cast<ushort>(pk0.y >> 16)));
            acc0 = fmaf(d0, sc0, acc0);
            if (has_r1) {
                const float sc1 = moe_e4m3_to_f32(__ldg(s1 + blk));
                const uint2 pk1 = __ldg(w1_2 + blk);
                const float d1 = tensa_dot4(a0, moe_decode_fp4_u16_f32(static_cast<ushort>(pk1.x & 0xFFFFu)))
                               + tensa_dot4(a1, moe_decode_fp4_u16_f32(static_cast<ushort>(pk1.x >> 16)))
                               + tensa_dot4(a2, moe_decode_fp4_u16_f32(static_cast<ushort>(pk1.y & 0xFFFFu)))
                               + tensa_dot4(a3, moe_decode_fp4_u16_f32(static_cast<ushort>(pk1.y >> 16)));
                acc1 = fmaf(d1, sc1, acc1);
            }
        }
    }
    const float t0 = simd_sum(acc0) * outer_scale;
    const float t1 = has_r1 ? (simd_sum(acc1) * outer_scale) : 0.0f;
    if (lane == 0u) {
        Inter[static_cast<ulong>(pair_idx) * p.inter_dim + row0] = f32_to_bf16(relu2_f32_scalar(t0));
        if (has_r1) {
            Inter[static_cast<ulong>(pair_idx) * p.inter_dim + row1] = f32_to_bf16(relu2_f32_scalar(t1));
        }
    }
}

TENSA_KERNEL nvfp4_moe_up_relu2_grouped_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W1,
    const uchar* WS1,
    const float* Amax,
    const Relu2MoeTile* Tiles,
    const uint* TileCount,
    bf16_t* Inter,
    Relu2MoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint tile_idx = tgid.y;
    if (tile_idx >= TileCount[2]) return;
    uint inter_row = tgid.x * 4u + sgitg;
    if (inter_row >= p.inter_dim) return;

    Relu2MoeTile tile = Tiles[tile_idx];
    uint exp_id = tile.exp_id;
    uint cnt = (tile.cnt < 8u) ? tile.cnt : 8u;
    float outer_scale = Amax[exp_id] / p.outer_denom;

    ulong row_idx = static_cast<ulong>(exp_id) * p.inter_dim + inter_row;
    const ushort* w_row = reinterpret_cast<const ushort*>(W1 + row_idx * (p.hidden_dim >> 1));
    const uchar* s_row = WS1 + row_idx * (p.hidden_dim >> 4);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint num_blocks = p.hidden_dim >> 4;
    const uint2* w_row64 = reinterpret_cast<const uint2*>(w_row);
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        float sc = moe_e4m3_to_f32(__ldg(s_row + blk));
        uint k0 = blk << 4;
        const uint2 pk64 = __ldg(w_row64 + blk);
        float4 w0 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk64.x & 0xFFFFu));
        float4 w1 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk64.x >> 16));
        float4 w2 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk64.y & 0xFFFFu));
        float4 w3 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk64.y >> 16));
        for (uint ti = 0u; ti < cnt; ++ti) {
            uint tok = tile.p[ti] / p.top_k;
            const bf16_t* xr = X + static_cast<ulong>(tok) * p.hidden_dim + k0;
            float bdot = tensa_dot4(bf16x4_to_f32x4(xr),       w0)
                       + tensa_dot4(bf16x4_to_f32x4(xr + 4u),  w1)
                       + tensa_dot4(bf16x4_to_f32x4(xr + 8u),  w2)
                       + tensa_dot4(bf16x4_to_f32x4(xr + 12u), w3);
            acc[ti] = fmaf(bdot, sc, acc[ti]);
        }
    }
    for (uint ti = 0u; ti < cnt; ++ti) {
        float total = simd_sum(acc[ti]) * outer_scale;
        if (lane == 0u) {
            Inter[static_cast<ulong>(tile.p[ti]) * p.inter_dim + inter_row] =
                f32_to_bf16(relu2_f32_scalar(total));
        }
    }
}

TENSA_KERNEL mxfp8_moe_up_relu2_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W1,
    const uchar* WS1,
    const uint* TopKIdx,
    bf16_t* Inter,
    Relu2MoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint inter_row = tgid.x * 4u + sgitg;
    uint pair_idx = tgid.y;
    if (inter_row >= p.inter_dim || pair_idx >= p.num_tokens * p.top_k) return;

    uint tok = pair_idx / p.top_k;
    uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (lane == 0u) Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(0.0f);
        return;
    }

    ulong row_idx = static_cast<ulong>(exp_id) * p.inter_dim + inter_row;
    const uchar* w_row = W1 + row_idx * p.hidden_dim;
    const uchar* s_row = WS1 + row_idx * (p.hidden_dim >> 5);
    const bf16_t* x_row = X + static_cast<ulong>(tok) * p.hidden_dim;

    float acc = 0.0f;
    uint num_blocks = p.hidden_dim >> 5;
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        float sc = moe_ue8m0_to_f32(s_row[blk]);
        uint k0 = blk << 5;
        float bdot = 0.0f;
        for (uint q = 0u; q < 32u; q += 4u) {
            float4 av = bf16x4_to_f32x4(x_row + k0 + q);
            uint wpk = static_cast<uint>(w_row[k0 + q])
                     | (static_cast<uint>(w_row[k0 + q + 1u]) << 8)
                     | (static_cast<uint>(w_row[k0 + q + 2u]) << 16)
                     | (static_cast<uint>(w_row[k0 + q + 3u]) << 24);
            float4 wv = tensa_e4m3x4_to_f32x4(wpk);
            bdot += tensa_dot4(av, wv);
        }
        acc = fmaf(bdot, sc, acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(relu2_f32_scalar(total));
    }
}

__device__ __forceinline__ float mlx_q4_dot_row(
    const bf16_t* xr,
    const uchar* wq_row,
    const bf16_t* sc_row,
    const bf16_t* zr_row,
    uint in_dim,
    uint g_shift,
    uint lane
) {
    float acc = 0.0f;
    uint num_octs = in_dim >> 3;
    for (uint oct = lane; oct < num_octs; oct += 32u) {
        uint k0 = oct << 3;
        uint g = k0 >> g_shift;
        float4 a0 = bf16x4_to_f32x4(xr + k0);
        float4 a1 = bf16x4_to_f32x4(xr + k0 + 4u);
        float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
        uint pk = *reinterpret_cast<const uint*>(wq_row + (oct << 2));
        float d = moe_q4_dot8(pk, a0, a1);
        acc = fmaf(d, bf16_to_f32(sc_row[g]), fmaf(xsum, bf16_to_f32(zr_row[g]), acc));
    }
    return simd_sum(acc);
}

__device__ __forceinline__ float mlx_q8_dot_row(
    const bf16_t* xr,
    const uchar* wq_row,
    const bf16_t* sc_row,
    const bf16_t* zr_row,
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
        uchar4 wv = *reinterpret_cast<const uchar4*>(wq_row + k0);
        float4 wf = make_float4(static_cast<float>(wv.x), static_cast<float>(wv.y),
                                static_cast<float>(wv.z), static_cast<float>(wv.w));
        acc = fmaf(tensa_dot4(a0, wf), bf16_to_f32(sc_row[g]), fmaf(xsum, bf16_to_f32(zr_row[g]), acc));
    }
    return simd_sum(acc);
}

__device__ __forceinline__ float moe_sub8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

TENSA_KERNEL mlx_moe_up_relu2_4b_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W1Q,
    const bf16_t* S1,
    const bf16_t* Z1,
    const uint* TopKIdx,
    bf16_t* Inter,
    Relu2MoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint row0 = (tgid.x * 4u + sgitg) * 2u;
    uint pair_idx = tgid.y;
    if (row0 >= p.inter_dim || pair_idx >= p.num_tokens * p.top_k) return;

    uint tok = pair_idx / p.top_k;
    uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (lane == 0u) {
            Inter[static_cast<ulong>(pair_idx) * p.inter_dim + row0] = f32_to_bf16(0.0f);
            if (row0 + 1u < p.inter_dim) {
                Inter[static_cast<ulong>(pair_idx) * p.inter_dim + row0 + 1u] = f32_to_bf16(0.0f);
            }
        }
        return;
    }

    uint r0 = row0;
    uint r1 = (row0 + 1u < p.inter_dim) ? (row0 + 1u) : (p.inter_dim - 1u);
    uint g_shift = moe_ctz_u32(p.group_size);
    uint n_grps = p.hidden_dim >> g_shift;
    ulong packed_cols = static_cast<ulong>(p.hidden_dim >> 1);
    ulong base0 = static_cast<ulong>(exp_id) * p.inter_dim + r0;
    ulong base1 = static_cast<ulong>(exp_id) * p.inter_dim + r1;

    const bf16_t* xr = X + static_cast<ulong>(tok) * p.hidden_dim;
    const uchar* w0 = W1Q + base0 * packed_cols;
    const uchar* w1 = W1Q + base1 * packed_cols;
    const bf16_t* s0 = S1 + base0 * n_grps;
    const bf16_t* s1 = S1 + base1 * n_grps;
    const bf16_t* z0 = Z1 + base0 * n_grps;
    const bf16_t* z1 = Z1 + base1 * n_grps;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint num_octs = p.hidden_dim >> 3;
    const bool aligned_x = ((reinterpret_cast<size_t>(xr) & 15u) == 0u);
    const bool fast_vec32 = aligned_x
        && (p.group_size >= 32u)
        && ((p.hidden_dim & 31u) == 0u)
        && ((reinterpret_cast<size_t>(w0) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w1) & 15u) == 0u);
    if (fast_vec32) {
        const uint num_32 = p.hidden_dim >> 5;
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint4* w0_4 = reinterpret_cast<const uint4*>(w0);
        const uint4* w1_4 = reinterpret_cast<const uint4*>(w1);
        for (uint q = lane; q < num_32; q += 32u) {
            const uint k0 = q << 5;
            const uint g = k0 >> g_shift;
            const uint x_idx = q << 2;
            const uint4 xa = __ldg(x4 + x_idx);
            const uint4 xb = __ldg(x4 + x_idx + 1u);
            const uint4 xc = __ldg(x4 + x_idx + 2u);
            const uint4 xd = __ldg(x4 + x_idx + 3u);
            const float xsum = (moe_bf16_sum_u4(xa) + moe_bf16_sum_u4(xb))
                             + (moe_bf16_sum_u4(xc) + moe_bf16_sum_u4(xd));
            const uint4 pk0 = __ldg(w0_4 + q);
            const uint4 pk1 = __ldg(w1_4 + q);
            const float d0 = (moe_q4_dot8_bias16(pk0.x, xa) + moe_q4_dot8_bias16(pk0.y, xb))
                           + (moe_q4_dot8_bias16(pk0.z, xc) + moe_q4_dot8_bias16(pk0.w, xd));
            const float d1 = (moe_q4_dot8_bias16(pk1.x, xa) + moe_q4_dot8_bias16(pk1.y, xb))
                           + (moe_q4_dot8_bias16(pk1.z, xc) + moe_q4_dot8_bias16(pk1.w, xd));
            const float sc0 = bf16_to_f32(__ldg(s0 + g)), zr0 = bf16_to_f32(__ldg(z0 + g));
            const float sc1 = bf16_to_f32(__ldg(s1 + g)), zr1 = bf16_to_f32(__ldg(z1 + g));
            acc0 = fmaf(d0, sc0, fmaf(xsum, fmaf(-16.0f, sc0, zr0), acc0));
            acc1 = fmaf(d1, sc1, fmaf(xsum, fmaf(-16.0f, sc1, zr1), acc1));
        }
    } else if (aligned_x) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint* w0_u32 = reinterpret_cast<const uint*>(w0);
        const uint* w1_u32 = reinterpret_cast<const uint*>(w1);
        for (uint oct = lane; oct < num_octs; oct += 32u) {
            const uint k0 = oct << 3;
            const uint g = k0 >> g_shift;
            const uint4 xv = __ldg(x4 + oct);
            const float xsum = moe_bf16_sum_u4(xv);
            const uint pk0 = __ldg(w0_u32 + oct);
            const uint pk1 = __ldg(w1_u32 + oct);
            const float sc0 = bf16_to_f32(__ldg(s0 + g)), zr0 = bf16_to_f32(__ldg(z0 + g));
            const float sc1 = bf16_to_f32(__ldg(s1 + g)), zr1 = bf16_to_f32(__ldg(z1 + g));
            acc0 = fmaf(moe_q4_dot8_bias16(pk0, xv), sc0, fmaf(xsum, fmaf(-16.0f, sc0, zr0), acc0));
            acc1 = fmaf(moe_q4_dot8_bias16(pk1, xv), sc1, fmaf(xsum, fmaf(-16.0f, sc1, zr1), acc1));
        }
    } else {
        for (uint oct = lane; oct < num_octs; oct += 32u) {
            uint k0 = oct << 3;
            uint g = k0 >> g_shift;
            float4 a0 = bf16x4_to_f32x4(xr + k0);
            float4 a1 = bf16x4_to_f32x4(xr + k0 + 4u);
            float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
            uint pk0 = __ldg(reinterpret_cast<const uint*>(w0 + (oct << 2)));
            uint pk1 = __ldg(reinterpret_cast<const uint*>(w1 + (oct << 2)));
            acc0 = fmaf(moe_q4_dot8(pk0, a0, a1), bf16_to_f32(__ldg(s0 + g)), fmaf(xsum, bf16_to_f32(__ldg(z0 + g)), acc0));
            acc1 = fmaf(moe_q4_dot8(pk1, a0, a1), bf16_to_f32(__ldg(s1 + g)), fmaf(xsum, bf16_to_f32(__ldg(z1 + g)), acc1));
        }
    }
    float t0 = simd_sum(acc0);
    float t1 = simd_sum(acc1);
    if (lane == 0u) {
        Inter[static_cast<ulong>(pair_idx) * p.inter_dim + row0] = f32_to_bf16(relu2_f32_scalar(t0));
        if (row0 + 1u < p.inter_dim) {
            Inter[static_cast<ulong>(pair_idx) * p.inter_dim + row0 + 1u] = f32_to_bf16(relu2_f32_scalar(t1));
        }
    }
}

TENSA_KERNEL mlx_moe_down_combine_4b_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uchar* W2Q,
    const bf16_t* S2,
    const bf16_t* Z2,
    const uint* TopKIdx,
    const float* TopKW,
    float* Out,
    Relu2MoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint row0 = (tgid.x * 4u + sgitg) * 2u;
    uint tok = tgid.y;
    if (row0 >= p.hidden_dim || tok >= p.num_tokens) return;

    uint r0 = row0;
    uint r1 = (row0 + 1u < p.hidden_dim) ? (row0 + 1u) : (p.hidden_dim - 1u);
    uint g_shift = moe_ctz_u32(p.group_size);
    uint n_grps = p.inter_dim >> g_shift;
    ulong packed_cols = static_cast<ulong>(p.inter_dim >> 1);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw = TopKW[pair_idx];
        ulong base0 = static_cast<ulong>(exp_id) * p.hidden_dim + r0;
        ulong base1 = static_cast<ulong>(exp_id) * p.hidden_dim + r1;
        const bf16_t* ir = Inter + static_cast<ulong>(pair_idx) * p.inter_dim;
        const uchar* w0 = W2Q + base0 * packed_cols;
        const uchar* w1 = W2Q + base1 * packed_cols;
        const bf16_t* s0 = S2 + base0 * n_grps;
        const bf16_t* s1 = S2 + base1 * n_grps;
        const bf16_t* z0 = Z2 + base0 * n_grps;
        const bf16_t* z1 = Z2 + base1 * n_grps;

        float k0_acc = 0.0f;
        float k1_acc = 0.0f;
        uint num_octs = p.inter_dim >> 3;
        const bool aligned_ir = ((reinterpret_cast<size_t>(ir) & 15u) == 0u);
        const bool fast_vec32 = aligned_ir
            && (p.group_size >= 32u)
            && ((p.inter_dim & 31u) == 0u)
            && ((reinterpret_cast<size_t>(w0) & 15u) == 0u)
            && ((reinterpret_cast<size_t>(w1) & 15u) == 0u);
        if (fast_vec32) {
            const uint num_32 = p.inter_dim >> 5;
            const uint4* ir4 = reinterpret_cast<const uint4*>(ir);
            const uint4* w0_4 = reinterpret_cast<const uint4*>(w0);
            const uint4* w1_4 = reinterpret_cast<const uint4*>(w1);
            for (uint q = lane; q < num_32; q += 32u) {
                const uint c0 = q << 5;
                const uint g = c0 >> g_shift;
                const uint ir_idx = q << 2;
                const uint4 xa = __ldg(ir4 + ir_idx);
                const uint4 xb = __ldg(ir4 + ir_idx + 1u);
                const uint4 xc = __ldg(ir4 + ir_idx + 2u);
                const uint4 xd = __ldg(ir4 + ir_idx + 3u);
                const float xsum = (moe_bf16_sum_u4(xa) + moe_bf16_sum_u4(xb))
                                 + (moe_bf16_sum_u4(xc) + moe_bf16_sum_u4(xd));
                const uint4 pk0 = __ldg(w0_4 + q);
                const uint4 pk1 = __ldg(w1_4 + q);
                const float d0 = (moe_q4_dot8_bias16(pk0.x, xa) + moe_q4_dot8_bias16(pk0.y, xb))
                               + (moe_q4_dot8_bias16(pk0.z, xc) + moe_q4_dot8_bias16(pk0.w, xd));
                const float d1 = (moe_q4_dot8_bias16(pk1.x, xa) + moe_q4_dot8_bias16(pk1.y, xb))
                               + (moe_q4_dot8_bias16(pk1.z, xc) + moe_q4_dot8_bias16(pk1.w, xd));
                const float sc0 = bf16_to_f32(__ldg(s0 + g)), zr0 = bf16_to_f32(__ldg(z0 + g));
                const float sc1 = bf16_to_f32(__ldg(s1 + g)), zr1 = bf16_to_f32(__ldg(z1 + g));
                k0_acc = fmaf(d0, sc0, fmaf(xsum, fmaf(-16.0f, sc0, zr0), k0_acc));
                k1_acc = fmaf(d1, sc1, fmaf(xsum, fmaf(-16.0f, sc1, zr1), k1_acc));
            }
        } else if (aligned_ir) {
            const uint4* ir4 = reinterpret_cast<const uint4*>(ir);
            const uint* w0_u32 = reinterpret_cast<const uint*>(w0);
            const uint* w1_u32 = reinterpret_cast<const uint*>(w1);
            for (uint oct = lane; oct < num_octs; oct += 32u) {
                const uint c0 = oct << 3;
                const uint g = c0 >> g_shift;
                const uint4 xv = __ldg(ir4 + oct);
                const float xsum = moe_bf16_sum_u4(xv);
                const uint pk0 = __ldg(w0_u32 + oct);
                const uint pk1 = __ldg(w1_u32 + oct);
                const float sc0 = bf16_to_f32(__ldg(s0 + g)), zr0 = bf16_to_f32(__ldg(z0 + g));
                const float sc1 = bf16_to_f32(__ldg(s1 + g)), zr1 = bf16_to_f32(__ldg(z1 + g));
                k0_acc = fmaf(moe_q4_dot8_bias16(pk0, xv), sc0, fmaf(xsum, fmaf(-16.0f, sc0, zr0), k0_acc));
                k1_acc = fmaf(moe_q4_dot8_bias16(pk1, xv), sc1, fmaf(xsum, fmaf(-16.0f, sc1, zr1), k1_acc));
            }
        } else {
            for (uint oct = lane; oct < num_octs; oct += 32u) {
                uint c0 = oct << 3;
                uint g = c0 >> g_shift;
                float4 a0 = bf16x4_to_f32x4(ir + c0);
                float4 a1 = bf16x4_to_f32x4(ir + c0 + 4u);
                float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
                uint pk0 = __ldg(reinterpret_cast<const uint*>(w0 + (oct << 2)));
                uint pk1 = __ldg(reinterpret_cast<const uint*>(w1 + (oct << 2)));
                k0_acc = fmaf(moe_q4_dot8(pk0, a0, a1), bf16_to_f32(__ldg(s0 + g)), fmaf(xsum, bf16_to_f32(__ldg(z0 + g)), k0_acc));
                k1_acc = fmaf(moe_q4_dot8(pk1, a0, a1), bf16_to_f32(__ldg(s1 + g)), fmaf(xsum, bf16_to_f32(__ldg(z1 + g)), k1_acc));
            }
        }
        sum0 = fmaf(k0_acc, rw, sum0);
        sum1 = fmaf(k1_acc, rw, sum1);
    }
    float tot0 = simd_sum(sum0);
    float tot1 = simd_sum(sum1);
    if (lane == 0u) {
        Out[static_cast<ulong>(tok) * p.hidden_dim + row0] = tot0;
        if (row0 + 1u < p.hidden_dim) {
            Out[static_cast<ulong>(tok) * p.hidden_dim + row0 + 1u] = tot1;
        }
    }
}

TENSA_KERNEL mlx_moe_build_tiles_u32(
    TENSA_GRID_PARAM,
    const uint* TopKIdx,
    MlxMoeTile* Tiles,
    uint* SortedPairs,
    uint* TileCount,
    Relu2MoeParams p
) {
    uint tid = threadIdx.x;
    __shared__ uint tg_cnt[256];
    __shared__ uint tg_exp_start[256];
    __shared__ uint tg_exp_cur[256];
    __shared__ uint tg_simt_off[256];
    __shared__ uint tg_nax_off[256];
    __shared__ uint tg_simt_total;

    tg_cnt[tid] = 0u;
    tg_cnt[tid + 128u] = 0u;
    __syncthreads();

    uint pairs = p.num_tokens * p.top_k;
    for (uint pair = tid; pair < pairs; pair += 128u) {
        uint e = TopKIdx[pair];
        if (e < p.num_experts) {
            atomicAdd(&tg_cnt[e], 1u);
        }
    }
    __syncthreads();

    // Mode encoding in p.pad0:
    //   0      -> pure SIMT 8-row tiles
    //   1      -> simt_max = 2, tc_tile = 32
    //   2..16  -> simt_max = p.pad0, tc_tile = 32
    //   32     -> simt_max = 0, tc_tile = 32  (all active experts -> 32x64 TC, zero SIMT launch)
    //   64     -> simt_max = 0, tc_tile = 64  (all active experts -> 64x128 TC, zero SIMT launch)
    //   128    -> simt_max = 0, tc_tile = 128 (all active experts -> 128x128 TC, 1x weight read!)
    //   80     -> simt_max = 0, tc_tile = 8   (all active experts -> 8x128 mma_trans TC!)
    //   160    -> simt_max = 0, tc_tile = 16  (all active experts -> 16x32 TC, zero SIMT launch!)
    const uint tc_shift = (p.pad0 == 80u) ? 3u
        : (p.pad0 == 160u) ? 4u
        : (p.pad0 >= 128u) ? 7u
        : ((p.pad0 >= 64u) ? 6u : 5u);
    const uint tc_mask = (1u << tc_shift) - 1u;
    const uint tc_size = 1u << tc_shift;
    const uint simt_max = (p.pad0 == 0u) ? 0u
        : (p.pad0 == 1u) ? 2u
        : (p.pad0 <= 16u) ? p.pad0
        : (p.pad0 == 32u || p.pad0 == 64u || p.pad0 == 80u || p.pad0 == 128u || p.pad0 == 160u) ? 0u
        : 8u;

    if (tid == 0u) {
        uint pair_running = 0u;
        uint simt_running = 0u;
        uint nax_running = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            uint c = tg_cnt[e];
            tg_exp_start[e] = pair_running;
            tg_exp_cur[e] = pair_running;
            tg_simt_off[e] = simt_running;
            tg_nax_off[e] = nax_running;
            pair_running += c;
            if (p.pad0 != 0u) {
                uint full_tc = c >> tc_shift;
                uint rem = c & tc_mask;
                nax_running += full_tc + ((rem > simt_max) ? 1u : 0u);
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
    __syncthreads();

    uint simt_total = tg_simt_total;
    for (uint e = tid; e < p.num_experts; e += 128u) {
        uint c = tg_cnt[e];
        if (c == 0u) continue;
        uint base = tg_exp_start[e];
        if (p.pad0 != 0u) {
            uint full_tc = c >> tc_shift;
            uint rem = c & tc_mask;
            uint nax_base = simt_total + tg_nax_off[e];
            for (uint k = 0u; k < full_tc; ++k) {
                Tiles[nax_base + k] = { e, base + (k << tc_shift), tc_size, 0u };
            }
            uint tail_start = base + (full_tc << tc_shift);
            if (rem > simt_max) {
                Tiles[nax_base + full_tc] = { e, tail_start, rem, 0u };
            } else if (rem > 0u) {
                Tiles[tg_simt_off[e]] = { e, tail_start, rem, 0u };
            }
        } else {
            uint n_tiles = (c + 7u) >> 3u;
            uint t_base = tg_simt_off[e];
            for (uint k = 0u; k < n_tiles; ++k) {
                uint off = k << 3u;
                uint len = (c - off < 8u) ? (c - off) : 8u;
                Tiles[t_base + k] = { e, base + off, len, 0u };
            }
        }
    }

    // Parallel O(pairs / 128) atomic scatter (128x faster than per-expert serial scan!).
    for (uint pair = tid; pair < pairs; pair += 128u) {
        uint e = TopKIdx[pair];
        if (e < p.num_experts) {
            uint pos = atomicAdd(&tg_exp_cur[e], 1u);
            SortedPairs[pos] = pair;
        }
    }
}

// Zero-local-spill compile-time CNT-specialized grouped MLX-Affine Q4 ReLU^2 MoE (`1 <= cnt <= 8`):
// keeps all pair indices and accumulators in registers with `#pragma unroll` + zero-I2F magic float.
template <bool IS_DOWN, uint CNT_STATIC, bool ATOMIC_OUT = false>
__device__ __forceinline__ void mlx_moe_grouped_4b_cnt_t(
    const bf16_t* Act,
    const uchar* WQ,
    const bf16_t* Scales,
    const bf16_t* Zeros,
    const uint* SortedPairs,
    const float* TopKW,
    bf16_t* OutBf16,
    float* OutF32,
    MlxMoeTile tile,
    uint out_row,
    uint sub_lane,
    Relu2MoeParams p
) {
    const uint out_dim = IS_DOWN ? p.hidden_dim : p.inter_dim;
    const uint k_dim = IS_DOWN ? p.inter_dim : p.hidden_dim;
    const uint g_shift = moe_ctz_u32(p.group_size);
    const uint n_grps = k_dim >> g_shift;
    const ulong row_idx = static_cast<ulong>(tile.exp_id) * out_dim + out_row;
    const uchar* wq_row = WQ + row_idx * (k_dim >> 1);
    const bf16_t* sc_row = Scales + row_idx * n_grps;
    const bf16_t* zr_row = Zeros + row_idx * n_grps;

    uint pairs_local[CNT_STATIC];
    ulong a_rows[CNT_STATIC];
    float acc[CNT_STATIC];
#pragma unroll
    for (uint ti = 0u; ti < CNT_STATIC; ++ti) {
        const uint pr = SortedPairs[tile.start + ti];
        pairs_local[ti] = pr;
        a_rows[ti] = IS_DOWN ? static_cast<ulong>(pr) : static_cast<ulong>(pr / p.top_k);
        acc[ti] = 0.0f;
    }

    const uint num_octs = k_dim >> 3;
    const bool aligned_a = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(Act) & 15u) == 0u);
    for (uint oct = sub_lane; oct < num_octs; oct += 8u) {
        const uint k0 = oct << 3;
        const uint g = k0 >> g_shift;
        const float sc = bf16_to_f32(__ldg(sc_row + g));
        const float zr_adj = fmaf(-16.0f, sc, bf16_to_f32(__ldg(zr_row + g)));
        const uint pk = __ldg(reinterpret_cast<const uint*>(wq_row + (oct << 2)));
        const float4 w0 = make_float4(
            fmaf(__uint_as_float(0x41800000u | ((pk << 19) & 0x00780000u)), sc, zr_adj),
            fmaf(__uint_as_float(0x41800000u | ((pk << 15) & 0x00780000u)), sc, zr_adj),
            fmaf(__uint_as_float(0x41800000u | ((pk << 11) & 0x00780000u)), sc, zr_adj),
            fmaf(__uint_as_float(0x41800000u | ((pk <<  7) & 0x00780000u)), sc, zr_adj)
        );
        const float4 w1 = make_float4(
            fmaf(__uint_as_float(0x41800000u | ((pk <<  3) & 0x00780000u)), sc, zr_adj),
            fmaf(__uint_as_float(0x41800000u | ((pk >>  1) & 0x00780000u)), sc, zr_adj),
            fmaf(__uint_as_float(0x41800000u | ((pk >>  5) & 0x00780000u)), sc, zr_adj),
            fmaf(__uint_as_float(0x41800000u | ((pk >>  9) & 0x00780000u)), sc, zr_adj)
        );
#pragma unroll
        for (uint ti = 0u; ti < CNT_STATIC; ++ti) {
            const bf16_t* ar = Act + a_rows[ti] * k_dim + k0;
            if (aligned_a) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(ar));
                const float4 a0 = make_float4(
                    bf16_to_f32(xv.x & 0xFFFFu), bf16_to_f32(xv.x >> 16),
                    bf16_to_f32(xv.y & 0xFFFFu), bf16_to_f32(xv.y >> 16)
                );
                const float4 a1 = make_float4(
                    bf16_to_f32(xv.z & 0xFFFFu), bf16_to_f32(xv.z >> 16),
                    bf16_to_f32(xv.w & 0xFFFFu), bf16_to_f32(xv.w >> 16)
                );
                acc[ti] += tensa_dot4(a0, w0) + tensa_dot4(a1, w1);
            } else {
                acc[ti] += tensa_dot4(bf16x4_to_f32x4(ar), w0) + tensa_dot4(bf16x4_to_f32x4(ar + 4u), w1);
            }
        }
    }
#pragma unroll
    for (uint ti = 0u; ti < CNT_STATIC; ++ti) {
        const uint pr = pairs_local[ti];
        const float total = moe_sub8_sum(acc[ti]);
        if (sub_lane == 0u) {
            if (IS_DOWN) {
                const float val = total * __ldg(TopKW + pr);
                if constexpr (ATOMIC_OUT) {
                    if (val != 0.0f) {
                        const uint tok = pr / p.top_k;
                        tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + out_row, val);
                    }
                } else {
                    OutF32[static_cast<ulong>(pr) * out_dim + out_row] = val;
                }
            } else {
                OutBf16[static_cast<ulong>(pr) * out_dim + out_row] = f32_to_bf16(relu2_f32_scalar(total));
            }
        }
    }
}

template <bool IS_DOWN, bool ATOMIC_OUT = false>
__device__ __forceinline__ void mlx_moe_grouped_4b_dispatch(
    const bf16_t* Act,
    const uchar* WQ,
    const bf16_t* Scales,
    const bf16_t* Zeros,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    bf16_t* OutBf16,
    float* OutF32,
    Relu2MoeParams p,
    uint3 tgid
) {
    const uint sgitg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint tile_limit = (p.pad0 != 0u) ? TileCount[0] : TileCount[2];
    if (tgid.y >= tile_limit) return;

    const uint out_dim = IS_DOWN ? p.hidden_dim : p.inter_dim;
    const uint sub_id = (sgitg << 2) + (lane >> 3);
    const uint sub_lane = lane & 7u;
    const uint out_row = tgid.x * 16u + sub_id;
    if (out_row >= out_dim) return;

    const MlxMoeTile tile = Tiles[tgid.y];
    const uint cnt = (tile.cnt < 8u) ? tile.cnt : 8u;
    switch (cnt) {
        case 1u: mlx_moe_grouped_4b_cnt_t<IS_DOWN, 1u, ATOMIC_OUT>(Act, WQ, Scales, Zeros, SortedPairs, TopKW, OutBf16, OutF32, tile, out_row, sub_lane, p); break;
        case 2u: mlx_moe_grouped_4b_cnt_t<IS_DOWN, 2u, ATOMIC_OUT>(Act, WQ, Scales, Zeros, SortedPairs, TopKW, OutBf16, OutF32, tile, out_row, sub_lane, p); break;
        case 3u: mlx_moe_grouped_4b_cnt_t<IS_DOWN, 3u, ATOMIC_OUT>(Act, WQ, Scales, Zeros, SortedPairs, TopKW, OutBf16, OutF32, tile, out_row, sub_lane, p); break;
        case 4u: mlx_moe_grouped_4b_cnt_t<IS_DOWN, 4u, ATOMIC_OUT>(Act, WQ, Scales, Zeros, SortedPairs, TopKW, OutBf16, OutF32, tile, out_row, sub_lane, p); break;
        case 5u: mlx_moe_grouped_4b_cnt_t<IS_DOWN, 5u, ATOMIC_OUT>(Act, WQ, Scales, Zeros, SortedPairs, TopKW, OutBf16, OutF32, tile, out_row, sub_lane, p); break;
        case 6u: mlx_moe_grouped_4b_cnt_t<IS_DOWN, 6u, ATOMIC_OUT>(Act, WQ, Scales, Zeros, SortedPairs, TopKW, OutBf16, OutF32, tile, out_row, sub_lane, p); break;
        case 7u: mlx_moe_grouped_4b_cnt_t<IS_DOWN, 7u, ATOMIC_OUT>(Act, WQ, Scales, Zeros, SortedPairs, TopKW, OutBf16, OutF32, tile, out_row, sub_lane, p); break;
        case 8u: mlx_moe_grouped_4b_cnt_t<IS_DOWN, 8u, ATOMIC_OUT>(Act, WQ, Scales, Zeros, SortedPairs, TopKW, OutBf16, OutF32, tile, out_row, sub_lane, p); break;
        default: break;
    }
}

TENSA_KERNEL_BOUNDS(128, 2) mlx_moe_up_relu2_grouped_4b_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W1Q,
    const bf16_t* S1,
    const bf16_t* Z1,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    bf16_t* Inter,
    Relu2MoeParams p
) {
    mlx_moe_grouped_4b_dispatch<false, false>(
        X, W1Q, S1, Z1, Tiles, SortedPairs, TileCount, nullptr, Inter, nullptr, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 2) mlx_moe_down_grouped_4b_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uchar* W2Q,
    const bf16_t* S2,
    const bf16_t* Z2,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    float* PartialOut,
    Relu2MoeParams p
) {
    mlx_moe_grouped_4b_dispatch<true, false>(
        Inter, W2Q, S2, Z2, Tiles, SortedPairs, TileCount, TopKW, nullptr, PartialOut, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 2) mlx_moe_down_grouped_atomic_4b_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uchar* W2Q,
    const bf16_t* S2,
    const bf16_t* Z2,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    float* OutF32,
    Relu2MoeParams p
) {
    mlx_moe_grouped_4b_dispatch<true, true>(
        Inter, W2Q, S2, Z2, Tiles, SortedPairs, TileCount, TopKW, nullptr, OutF32, p,
        threadgroup_position_in_grid()
    );
}

// ============================================================================
// 5b. SM80+ Tensor Core 32x64x32 Grouped MLX-Affine Q4 ReLU^2 MoE
//     Exact kernel names & ABI as Metal 4 NAX (`mlx_moe_{up_relu2,down}_grouped_nax_4b_*`)
//     so `SharedRelu2MoeOps` automatically dispatches SM80+ MMA over CSR 32-token tiles!
//     Grid: (ceil(out_dim / 64), nax_tile_bound, 1), Block: (128, 1, 1) (4 warps).
// ============================================================================
template <bool IS_DOWN, bool ATOMIC_OUT = false>
__device__ __forceinline__ void mlx_moe_grouped_tc_4b_impl(
    const bf16_t* Act,
    const uchar* WQ,
    const bf16_t* Scales,
    const bf16_t* Zeros,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    bf16_t* OutBf16,
    float* OutF32,
    Relu2MoeParams p,
    uint3 tgid
) {
    const uint simt_cnt = TileCount[0];
    const uint nax_cnt = TileCount[1];
    if (tgid.y >= nax_cnt) return;

    const uint out_dim = IS_DOWN ? p.hidden_dim : p.inter_dim;
    const uint k_dim = IS_DOWN ? p.inter_dim : p.hidden_dim;
    const uint out_base = tgid.x * 64u;
    if (out_base >= out_dim) return;

    const MlxMoeTile tile = Tiles[simt_cnt + tgid.y];
    const uint exp_id = tile.exp_id;
    const uint cnt = (tile.cnt < 32u) ? tile.cnt : 32u;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint g_shift = moe_ctz_u32(p.group_size);
    const uint n_grps = k_dim >> g_shift;
    const ulong packed_cols = static_cast<ulong>(k_dim >> 1);

    __shared__ uint tg_pairs[32];
    __shared__ float tg_rw[32];
    if (tid < cnt) {
        const uint pr = SortedPairs[tile.start + tid];
        tg_pairs[tid] = pr;
        if (IS_DOWN) tg_rw[tid] = TopKW[pr];
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint BK = 32u;
    constexpr uint K_PAD = BK + 8u;
    __shared__ __align__(16) ushort sA[2][32u * K_PAD];
    __shared__ __align__(16) ushort sB[2][64u * K_PAD];

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint warp_n_base = warp_id * 16u;

    float acc[2][2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const uint ar = tid >> 2;
    const uint ac = (tid & 3u) << 3;
    const uint br = tid >> 1;
    const uint bc = (tid & 1u) << 4;
    const bool valid_a = (ar < cnt);
    const ulong act_row = valid_a
        ? (IS_DOWN ? static_cast<ulong>(tg_pairs[ar]) : static_cast<ulong>(tg_pairs[ar] / p.top_k))
        : 0ull;
    const bool valid_b = (out_base + br < out_dim);
    const ulong w_row_idx = valid_b ? (static_cast<ulong>(exp_id) * out_dim + out_base + br) : 0ull;
    const bool a_aligned = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(Act) & 15u) == 0u);
    const bf16_t* a_base = Act + act_row * k_dim;
    const uchar* w_base = WQ + w_row_idx * packed_cols;
    const bf16_t* s_base = Scales + w_row_idx * n_grps;
    const bf16_t* z_base = Zeros + w_row_idx * n_grps;

    auto issue_stage = [&](uint k0, uint st) {
        ushort* a_dst = sA[st] + ar * K_PAD + ac;
        const bool a_ok = valid_a && (k0 + ac + 8u <= k_dim);
        if (a_aligned) {
            tensa_cp_async_16_z(a_dst, a_base + (a_ok ? (k0 + ac) : 0u), a_ok);
        } else {
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                a_dst[i] = (valid_a && k0 + ac + i < k_dim) ? __ldg(a_base + k0 + ac + i) : 0u;
            }
        }

        ushort* b_dst = sB[st] + br * K_PAD + bc;
        if (valid_b && k0 + bc + 16u <= k_dim) {
            const uint g = (k0 + bc) >> g_shift;
            const float sc = bf16_to_f32(__ldg(s_base + g));
            const float zr_adj = fmaf(-16.0f, sc, bf16_to_f32(__ldg(z_base + g)));
            const uint2 pk = __ldg(reinterpret_cast<const uint2*>(w_base + ((k0 + bc) >> 1)));
            auto dq_u32_to_u4 = [sc, zr_adj](uint word) -> uint4 {
                return make_uint4(
                    tensa_f32x2_to_bf16x2(
                        fmaf(__uint_as_float(0x41800000u | ((word << 19) & 0x00780000u)), sc, zr_adj),
                        fmaf(__uint_as_float(0x41800000u | ((word << 15) & 0x00780000u)), sc, zr_adj)
                    ),
                    tensa_f32x2_to_bf16x2(
                        fmaf(__uint_as_float(0x41800000u | ((word << 11) & 0x00780000u)), sc, zr_adj),
                        fmaf(__uint_as_float(0x41800000u | ((word <<  7) & 0x00780000u)), sc, zr_adj)
                    ),
                    tensa_f32x2_to_bf16x2(
                        fmaf(__uint_as_float(0x41800000u | ((word <<  3) & 0x00780000u)), sc, zr_adj),
                        fmaf(__uint_as_float(0x41800000u | ((word >>  1) & 0x00780000u)), sc, zr_adj)
                    ),
                    tensa_f32x2_to_bf16x2(
                        fmaf(__uint_as_float(0x41800000u | ((word >>  5) & 0x00780000u)), sc, zr_adj),
                        fmaf(__uint_as_float(0x41800000u | ((word >>  9) & 0x00780000u)), sc, zr_adj)
                    )
                );
            };
            *reinterpret_cast<uint4*>(b_dst) = dq_u32_to_u4(pk.x);
            *reinterpret_cast<uint4*>(b_dst + 8u) = dq_u32_to_u4(pk.y);
        } else {
            *reinterpret_cast<uint4*>(b_dst) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(b_dst + 8u) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    const uint num_k = (k_dim + BK - 1u) / BK;
    if (num_k > 0u) {
        issue_stage(0u, 0u);
        tensa_cp_async_commit();
        tensa_cp_async_wait<0>();
        __syncthreads();
    }

    uint cur = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        const uint nxt = cur ^ 1u;
        if (kt + 1u < num_k) {
            issue_stage((kt + 1u) * BK, nxt);
            tensa_cp_async_commit();
        }

        const uint mat = lane >> 3;
        const uint lane8 = lane & 7u;
        const uint a_row_off = lane8 + ((mat & 1u) << 3);
        const uint a_col_off = (mat >> 1) << 3;
        const uint b_row_off = lane8 + ((mat >> 1) << 3);
        const uint b_col_off = (mat & 1u) << 3;
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint k_sub = ks * 16u;
            uint a0[4], a1[4];
            uint b_pair[4];
            tensa_ldmatrix_x4(a0, sA[cur] + a_row_off * K_PAD + k_sub + a_col_off);
            tensa_ldmatrix_x4(a1, sA[cur] + (16u + a_row_off) * K_PAD + k_sub + a_col_off);
            tensa_ldmatrix_x4(b_pair, sB[cur] + (warp_n_base + b_row_off) * K_PAD + k_sub + b_col_off);
            const uint bf0[2] = {b_pair[0], b_pair[1]};
            const uint bf1[2] = {b_pair[2], b_pair[3]};
            tensa_mma_m16n8k16_bf16(acc[0][0], a0, bf0, acc[0][0]);
            tensa_mma_m16n8k16_bf16(acc[1][0], a1, bf0, acc[1][0]);
            tensa_mma_m16n8k16_bf16(acc[0][1], a0, bf1, acc[0][1]);
            tensa_mma_m16n8k16_bf16(acc[1][1], a1, bf1, acc[1][1]);
        }
        if (kt + 1u < num_k) {
            tensa_cp_async_wait<0>();
            __syncthreads();
        }
        cur = nxt;
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint r0 = static_cast<uint>(mi) * 16u + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint c0 = out_base + warp_n_base + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint c1 = c0 + 1u;
            if (r0 < cnt) {
                const uint pr = tg_pairs[r0];
                if (IS_DOWN) {
                    const float rw = tg_rw[r0];
                    if constexpr (ATOMIC_OUT) {
                        const uint tok = pr / p.top_k;
                        const float v0 = acc[mi][ni][0] * rw;
                        const float v1 = acc[mi][ni][1] * rw;
                        if (c0 < out_dim && v0 != 0.0f) tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + c0, v0);
                        if (c1 < out_dim && v1 != 0.0f) tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + c1, v1);
                    } else {
                        if (c0 < out_dim) OutF32[static_cast<ulong>(pr) * out_dim + c0] = acc[mi][ni][0] * rw;
                        if (c1 < out_dim) OutF32[static_cast<ulong>(pr) * out_dim + c1] = acc[mi][ni][1] * rw;
                    }
                } else {
                    if (c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(relu2_f32_scalar(acc[mi][ni][0]));
                    if (c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(relu2_f32_scalar(acc[mi][ni][1]));
                }
            }
            if (r1 < cnt) {
                const uint pr = tg_pairs[r1];
                if (IS_DOWN) {
                    const float rw = tg_rw[r1];
                    if constexpr (ATOMIC_OUT) {
                        const uint tok = pr / p.top_k;
                        const float v0 = acc[mi][ni][2] * rw;
                        const float v1 = acc[mi][ni][3] * rw;
                        if (c0 < out_dim && v0 != 0.0f) tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + c0, v0);
                        if (c1 < out_dim && v1 != 0.0f) tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + c1, v1);
                    } else {
                        if (c0 < out_dim) OutF32[static_cast<ulong>(pr) * out_dim + c0] = acc[mi][ni][2] * rw;
                        if (c1 < out_dim) OutF32[static_cast<ulong>(pr) * out_dim + c1] = acc[mi][ni][3] * rw;
                    }
                } else {
                    if (c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(relu2_f32_scalar(acc[mi][ni][2]));
                    if (c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(relu2_f32_scalar(acc[mi][ni][3]));
                }
            }
        }
    }
#else
    // Portable fallback for SM < 80
    for (uint col = out_base + warp_id; col < out_base + 64u && col < out_dim; col += 4u) {
        const ulong row_idx = static_cast<ulong>(exp_id) * out_dim + col;
        const uchar* wq_row = WQ + row_idx * packed_cols;
        const bf16_t* sc_row = Scales + row_idx * n_grps;
        const bf16_t* zr_row = Zeros + row_idx * n_grps;
        for (uint ti = 0u; ti < cnt; ++ti) {
            const uint pr = tg_pairs[ti];
            const ulong a_row = IS_DOWN ? static_cast<ulong>(pr) : static_cast<ulong>(pr / p.top_k);
            const bf16_t* a_ptr = Act + a_row * k_dim;
            float sum = 0.0f;
            for (uint pb = lane; pb < packed_cols; pb += 32u) {
                const uint k = pb << 1;
                const uint g = k >> g_shift;
                const float sc = bf16_to_f32(sc_row[g]);
                const float zr = bf16_to_f32(zr_row[g]);
                const uchar b = wq_row[pb];
                const float x0 = bf16_to_f32(a_ptr[k]);
                const float x1 = bf16_to_f32(a_ptr[k + 1u]);
                sum = fmaf(fmaf(x0, static_cast<float>(b & 0xFu), x1 * static_cast<float>(b >> 4)),
                           sc, fmaf(x0 + x1, zr, sum));
            }
            const float tot = simd_sum(sum);
            if (lane == 0u) {
                if (IS_DOWN) {
                    const float val = tot * tg_rw[ti];
                    if constexpr (ATOMIC_OUT) {
                        if (val != 0.0f) {
                            const uint tok = pr / p.top_k;
                            tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + col, val);
                        }
                    } else {
                        OutF32[static_cast<ulong>(pr) * out_dim + col] = val;
                    }
                } else {
                    OutBf16[static_cast<ulong>(pr) * out_dim + col] = f32_to_bf16(relu2_f32_scalar(tot));
                }
            }
        }
    }
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) mlx_moe_up_relu2_grouped_nax_4b_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W1Q,
    const bf16_t* S1,
    const bf16_t* Z1,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    bf16_t* Inter,
    Relu2MoeParams p
) {
    mlx_moe_grouped_tc_4b_impl<false, false>(
        X, W1Q, S1, Z1, Tiles, SortedPairs, TileCount, nullptr, Inter, nullptr, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 2) mlx_moe_down_grouped_nax_4b_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uchar* W2Q,
    const bf16_t* S2,
    const bf16_t* Z2,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    float* PartialOut,
    Relu2MoeParams p
) {
    mlx_moe_grouped_tc_4b_impl<true, false>(
        Inter, W2Q, S2, Z2, Tiles, SortedPairs, TileCount, TopKW, nullptr, PartialOut, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 2) mlx_moe_down_grouped_nax_atomic_4b_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uchar* W2Q,
    const bf16_t* S2,
    const bf16_t* Z2,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    float* OutF32,
    Relu2MoeParams p
) {
    mlx_moe_grouped_tc_4b_impl<true, true>(
        Inter, W2Q, S2, Z2, Tiles, SortedPairs, TileCount, TopKW, nullptr, OutF32, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL mlx_moe_up_relu2_8b_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W1Q,
    const bf16_t* S1,
    const bf16_t* Z1,
    const uint* TopKIdx,
    bf16_t* Inter,
    Relu2MoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint inter_row = tgid.x * 4u + sgitg;
    uint pair_idx = tgid.y;
    if (inter_row >= p.inter_dim || pair_idx >= p.num_tokens * p.top_k) return;

    uint tok = pair_idx / p.top_k;
    uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (lane == 0u) Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(0.0f);
        return;
    }

    uint g_shift = moe_ctz_u32(p.group_size);
    uint n_grps = p.hidden_dim >> g_shift;
    ulong row_idx = static_cast<ulong>(exp_id) * p.inter_dim + inter_row;
    float total = mlx_q8_dot_row(
        X + static_cast<ulong>(tok) * p.hidden_dim,
        W1Q + row_idx * p.hidden_dim,
        S1 + row_idx * n_grps,
        Z1 + row_idx * n_grps,
        p.hidden_dim,
        g_shift,
        lane
    );
    if (lane == 0u) {
        Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(relu2_f32_scalar(total));
    }
}

TENSA_KERNEL mlx_moe_down_combine_8b_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uchar* W2Q,
    const bf16_t* S2,
    const bf16_t* Z2,
    const uint* TopKIdx,
    const float* TopKW,
    float* Out,
    Relu2MoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint out_row = tgid.x * 4u + sgitg;
    uint tok = tgid.y;
    if (out_row >= p.hidden_dim || tok >= p.num_tokens) return;

    uint g_shift = moe_ctz_u32(p.group_size);
    uint n_grps = p.inter_dim >> g_shift;
    float sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw = TopKW[pair_idx];
        ulong row_idx = static_cast<ulong>(exp_id) * p.hidden_dim + out_row;
        float d = mlx_q8_dot_row(
            Inter + static_cast<ulong>(pair_idx) * p.inter_dim,
            W2Q + row_idx * p.inter_dim,
            S2 + row_idx * n_grps,
            Z2 + row_idx * n_grps,
            p.inter_dim,
            g_shift,
            lane
        );
        sum = fmaf(d, rw, sum);
    }
    if (lane == 0u) {
        Out[static_cast<ulong>(tok) * p.hidden_dim + out_row] = sum;
    }
}

// ============================================================================
// 6. SM80+/SM120a Dual-Zone CSR SIMT + 32x64x32 Tensor Core Grouped NVFP4 ReLU^2 MoE
//    Eliminates SIMT-only bottleneck on Nemotron-30B-A3B NVFP4 ModelOpt prefill & batched decode!
//    Uses `mlx_moe_build_tiles_u32` (MlxMoeTile + SortedPairs + TileCount[0..2]) + hardware
//    SM120a `cvt.rn.f16x2.e2m1x2` / `cvt.rn.f16x2.e4m3x2` decode.
// ============================================================================
// 2-rows/warp (8 rows/block) zero-local-spill CSR SIMT grouped NVFP4 MoE (`cnt == 1` & `cnt == 2`
// register-specialized fast paths for `pad0 == 1` dual-zone execution, vectorized 4-token chunk
// fast path for `cnt == 3..=16`).
// Grid: (ceil(out_dim / 8), simt_tile_bound, 1), Block: (128, 1, 1).
template <bool IS_DOWN, bool ATOMIC_OUT = false>
__device__ __forceinline__ void nvfp4_moe_csr_simt_impl(
    const bf16_t* Act,
    const uchar* W,
    const uchar* WS,
    const float* Amax,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    bf16_t* OutBf16,
    float* OutF32,
    Relu2MoeParams p,
    uint3 tgid
) {
    const uint simt_cnt = TileCount[0];
    if (tgid.y >= simt_cnt) return;
    const uint out_dim = IS_DOWN ? p.hidden_dim : p.inter_dim;
    const uint k_dim = IS_DOWN ? p.inter_dim : p.hidden_dim;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = tid >> 5;
    const uint lane = tid & 31u;
    const uint row0 = (tgid.x * 4u + sgitg) * 2u;
    if (row0 >= out_dim) return;
    const bool has_r1 = (row0 + 1u) < out_dim;
    const uint row1 = has_r1 ? (row0 + 1u) : row0;

    const MlxMoeTile tile = Tiles[tgid.y];
    const uint exp_id = tile.exp_id;
    const uint cnt = (tile.cnt < 16u) ? tile.cnt : 16u;
    if (cnt == 0u) return;
    const float outer_scale = __ldg(Amax + exp_id) / p.outer_denom;
    auto store_down = [&](uint pr, uint col, float v) {
        if (ATOMIC_OUT) {
            if (v != 0.0f) {
                tensa_red_add_f32(OutF32 + static_cast<ulong>(pr / p.top_k) * out_dim + col, v);
            }
        } else {
            OutF32[static_cast<ulong>(pr) * out_dim + col] = v;
        }
    };

    const ulong packed_cols = static_cast<ulong>(k_dim >> 1);
    const ulong scale_cols = static_cast<ulong>(k_dim >> 4);
    const ulong base0 = static_cast<ulong>(exp_id) * out_dim + row0;
    const ulong base1 = static_cast<ulong>(exp_id) * out_dim + row1;
    const uchar* w0_bytes = W + base0 * packed_cols;
    const uchar* w1_bytes = W + base1 * packed_cols;
    const uchar* s0_row = WS + base0 * scale_cols;
    const uchar* s1_row = WS + base1 * scale_cols;

    const bool aligned_a = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(Act) & 15u) == 0u);
    const bool aligned_w16 = ((k_dim & 31u) == 0u)
        && ((reinterpret_cast<size_t>(w0_bytes) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w1_bytes) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(s0_row) & 1u) == 0u)
        && ((reinterpret_cast<size_t>(s1_row) & 1u) == 0u);

    // Fast path 1: cnt == 1 (100% scalar registers, zero `.local` spill, 2 rows/warp activation reuse)
    if (cnt == 1u && aligned_a && aligned_w16) {
        const uint pr0 = SortedPairs[tile.start];
        const ulong a_row0 = IS_DOWN ? static_cast<ulong>(pr0) : static_cast<ulong>(pr0 / p.top_k);
        const uint4* a4 = reinterpret_cast<const uint4*>(Act + a_row0 * k_dim);
        const uint4* w0_4 = reinterpret_cast<const uint4*>(w0_bytes);
        const uint4* w1_4 = reinterpret_cast<const uint4*>(w1_bytes);
        const ushort* s0_2 = reinterpret_cast<const ushort*>(s0_row);
        const ushort* s1_2 = reinterpret_cast<const ushort*>(s1_row);
        const uint num_pairs = k_dim >> 5;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint pb = lane; pb < num_pairs; pb += 32u) {
            const uint a_idx = pb << 2;
            const uint4 av0 = __ldg(a4 + a_idx);
            const uint4 av1 = __ldg(a4 + a_idx + 1u);
            const uint4 av2 = __ldg(a4 + a_idx + 2u);
            const uint4 av3 = __ldg(a4 + a_idx + 3u);
            const float2 sc0 = moe_e4m3x2_to_f32(__ldg(s0_2 + pb));
            const uint4 pk0 = __ldg(w0_4 + pb);
            acc0 = fmaf(moe_nvfp4_dot_blk16_u2_u4(make_uint2(pk0.x, pk0.y), av0, av1), sc0.x,
                   fmaf(moe_nvfp4_dot_blk16_u2_u4(make_uint2(pk0.z, pk0.w), av2, av3), sc0.y, acc0));
            if (has_r1) {
                const float2 sc1 = moe_e4m3x2_to_f32(__ldg(s1_2 + pb));
                const uint4 pk1 = __ldg(w1_4 + pb);
                acc1 = fmaf(moe_nvfp4_dot_blk16_u2_u4(make_uint2(pk1.x, pk1.y), av0, av1), sc1.x,
                       fmaf(moe_nvfp4_dot_blk16_u2_u4(make_uint2(pk1.z, pk1.w), av2, av3), sc1.y, acc1));
            }
        }
        const float tot0 = simd_sum(acc0) * outer_scale;
        const float tot1 = has_r1 ? (simd_sum(acc1) * outer_scale) : 0.0f;
        if (lane == 0u) {
            if (IS_DOWN) {
                const float tw = __ldg(TopKW + pr0);
                store_down(pr0, row0, tot0 * tw);
                if (has_r1) store_down(pr0, row1, tot1 * tw);
            } else {
                OutBf16[static_cast<ulong>(pr0) * out_dim + row0] = f32_to_bf16(relu2_f32_scalar(tot0));
                if (has_r1) OutBf16[static_cast<ulong>(pr0) * out_dim + row1] = f32_to_bf16(relu2_f32_scalar(tot1));
            }
        }
        return;
    }

    // Fast path 2: cnt == 2 (100% scalar registers, zero `.local` spill, weight loaded & decoded ONCE across 2 tokens)
    if (cnt == 2u && aligned_a && aligned_w16) {
        const uint pr0 = SortedPairs[tile.start];
        const uint pr1 = SortedPairs[tile.start + 1u];
        const ulong a_row0 = IS_DOWN ? static_cast<ulong>(pr0) : static_cast<ulong>(pr0 / p.top_k);
        const ulong a_row1 = IS_DOWN ? static_cast<ulong>(pr1) : static_cast<ulong>(pr1 / p.top_k);
        const uint4* a0_4 = reinterpret_cast<const uint4*>(Act + a_row0 * k_dim);
        const uint4* a1_4 = reinterpret_cast<const uint4*>(Act + a_row1 * k_dim);
        const uint4* w0_4 = reinterpret_cast<const uint4*>(w0_bytes);
        const uint4* w1_4 = reinterpret_cast<const uint4*>(w1_bytes);
        const ushort* s0_2 = reinterpret_cast<const ushort*>(s0_row);
        const ushort* s1_2 = reinterpret_cast<const ushort*>(s1_row);
        const uint num_pairs = k_dim >> 5;
        float acc00 = 0.0f, acc01 = 0.0f;
        float acc10 = 0.0f, acc11 = 0.0f;
        auto dot_row2 = [&](const uint4* w4, const ushort* s2, uint pb,
                            const uint4& x00, const uint4& x01, const uint4& x02, const uint4& x03,
                            const uint4& x10, const uint4& x11, const uint4& x12, const uint4& x13,
                            float& a0_acc, float& a1_acc) {
            const float2 sc = moe_e4m3x2_to_f32(__ldg(s2 + pb));
            const uint4 pk = __ldg(w4 + pb);
            const float4 f0 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk.x & 0xFFFFu));
            const float4 f1 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk.x >> 16));
            const float4 f2 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk.y & 0xFFFFu));
            const float4 f3 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk.y >> 16));
            const float4 f4 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk.z & 0xFFFFu));
            const float4 f5 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk.z >> 16));
            const float4 f6 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk.w & 0xFFFFu));
            const float4 f7 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk.w >> 16));
            auto dot_tok = [&](const uint4& t0, const uint4& t1, const uint4& t2, const uint4& t3) -> float {
                const float d0 =
                    tensa_dot4(make_float4(bf16_to_f32(t0.x & 0xFFFFu), bf16_to_f32(t0.x >> 16), bf16_to_f32(t0.y & 0xFFFFu), bf16_to_f32(t0.y >> 16)), f0)
                  + tensa_dot4(make_float4(bf16_to_f32(t0.z & 0xFFFFu), bf16_to_f32(t0.z >> 16), bf16_to_f32(t0.w & 0xFFFFu), bf16_to_f32(t0.w >> 16)), f1)
                  + tensa_dot4(make_float4(bf16_to_f32(t1.x & 0xFFFFu), bf16_to_f32(t1.x >> 16), bf16_to_f32(t1.y & 0xFFFFu), bf16_to_f32(t1.y >> 16)), f2)
                  + tensa_dot4(make_float4(bf16_to_f32(t1.z & 0xFFFFu), bf16_to_f32(t1.z >> 16), bf16_to_f32(t1.w & 0xFFFFu), bf16_to_f32(t1.w >> 16)), f3);
                const float d1 =
                    tensa_dot4(make_float4(bf16_to_f32(t2.x & 0xFFFFu), bf16_to_f32(t2.x >> 16), bf16_to_f32(t2.y & 0xFFFFu), bf16_to_f32(t2.y >> 16)), f4)
                  + tensa_dot4(make_float4(bf16_to_f32(t2.z & 0xFFFFu), bf16_to_f32(t2.z >> 16), bf16_to_f32(t2.w & 0xFFFFu), bf16_to_f32(t2.w >> 16)), f5)
                  + tensa_dot4(make_float4(bf16_to_f32(t3.x & 0xFFFFu), bf16_to_f32(t3.x >> 16), bf16_to_f32(t3.y & 0xFFFFu), bf16_to_f32(t3.y >> 16)), f6)
                  + tensa_dot4(make_float4(bf16_to_f32(t3.z & 0xFFFFu), bf16_to_f32(t3.z >> 16), bf16_to_f32(t3.w & 0xFFFFu), bf16_to_f32(t3.w >> 16)), f7);
                return fmaf(d0, sc.x, d1 * sc.y);
            };
            a0_acc += dot_tok(x00, x01, x02, x03);
            a1_acc += dot_tok(x10, x11, x12, x13);
        };
        for (uint pb = lane; pb < num_pairs; pb += 32u) {
            const uint a_idx = pb << 2;
            const uint4 x00 = __ldg(a0_4 + a_idx),     x01 = __ldg(a0_4 + a_idx + 1u);
            const uint4 x02 = __ldg(a0_4 + a_idx + 2u), x03 = __ldg(a0_4 + a_idx + 3u);
            const uint4 x10 = __ldg(a1_4 + a_idx),     x11 = __ldg(a1_4 + a_idx + 1u);
            const uint4 x12 = __ldg(a1_4 + a_idx + 2u), x13 = __ldg(a1_4 + a_idx + 3u);
            dot_row2(w0_4, s0_2, pb, x00, x01, x02, x03, x10, x11, x12, x13, acc00, acc01);
            if (has_r1) {
                dot_row2(w1_4, s1_2, pb, x00, x01, x02, x03, x10, x11, x12, x13, acc10, acc11);
            }
        }
        const float t00 = simd_sum(acc00) * outer_scale;
        const float t01 = simd_sum(acc01) * outer_scale;
        const float t10 = has_r1 ? (simd_sum(acc10) * outer_scale) : 0.0f;
        const float t11 = has_r1 ? (simd_sum(acc11) * outer_scale) : 0.0f;
        if (lane == 0u) {
            if (IS_DOWN) {
                const float tw0 = __ldg(TopKW + pr0);
                const float tw1 = __ldg(TopKW + pr1);
                store_down(pr0, row0, t00 * tw0);
                store_down(pr1, row0, t01 * tw1);
                if (has_r1) {
                    store_down(pr0, row1, t10 * tw0);
                    store_down(pr1, row1, t11 * tw1);
                }
            } else {
                OutBf16[static_cast<ulong>(pr0) * out_dim + row0] = f32_to_bf16(relu2_f32_scalar(t00));
                OutBf16[static_cast<ulong>(pr1) * out_dim + row0] = f32_to_bf16(relu2_f32_scalar(t01));
                if (has_r1) {
                    OutBf16[static_cast<ulong>(pr0) * out_dim + row1] = f32_to_bf16(relu2_f32_scalar(t10));
                    OutBf16[static_cast<ulong>(pr1) * out_dim + row1] = f32_to_bf16(relu2_f32_scalar(t11));
                }
            }
        }
        return;
    }

    // Fast path 3: cnt == 3..=16 vectorized 128-bit weight reuse across up to 8 tokens per chunk
    // with 1x NVFP4 decode in registers (zero `.local` spill, 1x weight read for all cnt <= 8!).
    if (aligned_a && aligned_w16) {
        const uint num_pairs = k_dim >> 5;
        auto run_chunk8 = [&](uint start_off, uint c_len) {
            const uint pr0 = SortedPairs[start_off];
            const uint pr1 = (c_len > 1u) ? SortedPairs[start_off + 1u] : pr0;
            const uint pr2 = (c_len > 2u) ? SortedPairs[start_off + 2u] : pr0;
            const uint pr3 = (c_len > 3u) ? SortedPairs[start_off + 3u] : pr0;
            const uint pr4 = (c_len > 4u) ? SortedPairs[start_off + 4u] : pr0;
            const uint pr5 = (c_len > 5u) ? SortedPairs[start_off + 5u] : pr0;
            const uint pr6 = (c_len > 6u) ? SortedPairs[start_off + 6u] : pr0;
            const uint pr7 = (c_len > 7u) ? SortedPairs[start_off + 7u] : pr0;
            auto act_ptr = [&](uint pr) -> const uint4* {
                return reinterpret_cast<const uint4*>(
                    Act + (IS_DOWN ? static_cast<ulong>(pr) : static_cast<ulong>(pr / p.top_k)) * k_dim
                );
            };
            const uint4* a0_4 = act_ptr(pr0);
            const uint4* a1_4 = act_ptr(pr1);
            const uint4* a2_4 = act_ptr(pr2);
            const uint4* a3_4 = act_ptr(pr3);
            const uint4* a4_4 = act_ptr(pr4);
            const uint4* a5_4 = act_ptr(pr5);
            const uint4* a6_4 = act_ptr(pr6);
            const uint4* a7_4 = act_ptr(pr7);
            for (uint r_it = 0u; r_it < (has_r1 ? 2u : 1u); ++r_it) {
                const uint out_row = (r_it == 0u) ? row0 : row1;
                const uint4* w4 = reinterpret_cast<const uint4*>((r_it == 0u) ? w0_bytes : w1_bytes);
                const ushort* s2 = reinterpret_cast<const ushort*>((r_it == 0u) ? s0_row : s1_row);
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
                for (uint pb = lane; pb < num_pairs; pb += 32u) {
                    const uint a_idx = pb << 2;
                    const float2 sc = moe_e4m3x2_to_f32(__ldg(s2 + pb));
                    const uint4 pk = __ldg(w4 + pb);
                    const float4 w0 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk.x & 0xFFFFu));
                    const float4 w1 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk.x >> 16));
                    const float4 w2 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk.y & 0xFFFFu));
                    const float4 w3 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk.y >> 16));
                    const float4 w4f = moe_decode_fp4_u16_f32(static_cast<ushort>(pk.z & 0xFFFFu));
                    const float4 w5 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk.z >> 16));
                    const float4 w6 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk.w & 0xFFFFu));
                    const float4 w7 = moe_decode_fp4_u16_f32(static_cast<ushort>(pk.w >> 16));
                    auto dot32 = [&](const uint4* ap) -> float {
                        const uint4 x0 = __ldg(ap + a_idx),      x1 = __ldg(ap + a_idx + 1u);
                        const uint4 x2 = __ldg(ap + a_idx + 2u), x3 = __ldg(ap + a_idx + 3u);
                        const float d0 =
                            tensa_dot4(make_float4(bf16_to_f32(x0.x & 0xFFFFu), bf16_to_f32(x0.x >> 16), bf16_to_f32(x0.y & 0xFFFFu), bf16_to_f32(x0.y >> 16)), w0)
                          + tensa_dot4(make_float4(bf16_to_f32(x0.z & 0xFFFFu), bf16_to_f32(x0.z >> 16), bf16_to_f32(x0.w & 0xFFFFu), bf16_to_f32(x0.w >> 16)), w1)
                          + tensa_dot4(make_float4(bf16_to_f32(x1.x & 0xFFFFu), bf16_to_f32(x1.x >> 16), bf16_to_f32(x1.y & 0xFFFFu), bf16_to_f32(x1.y >> 16)), w2)
                          + tensa_dot4(make_float4(bf16_to_f32(x1.z & 0xFFFFu), bf16_to_f32(x1.z >> 16), bf16_to_f32(x1.w & 0xFFFFu), bf16_to_f32(x1.w >> 16)), w3);
                        const float d1 =
                            tensa_dot4(make_float4(bf16_to_f32(x2.x & 0xFFFFu), bf16_to_f32(x2.x >> 16), bf16_to_f32(x2.y & 0xFFFFu), bf16_to_f32(x2.y >> 16)), w4f)
                          + tensa_dot4(make_float4(bf16_to_f32(x2.z & 0xFFFFu), bf16_to_f32(x2.z >> 16), bf16_to_f32(x2.w & 0xFFFFu), bf16_to_f32(x2.w >> 16)), w5)
                          + tensa_dot4(make_float4(bf16_to_f32(x3.x & 0xFFFFu), bf16_to_f32(x3.x >> 16), bf16_to_f32(x3.y & 0xFFFFu), bf16_to_f32(x3.y >> 16)), w6)
                          + tensa_dot4(make_float4(bf16_to_f32(x3.z & 0xFFFFu), bf16_to_f32(x3.z >> 16), bf16_to_f32(x3.w & 0xFFFFu), bf16_to_f32(x3.w >> 16)), w7);
                        return fmaf(d0, sc.x, d1 * sc.y);
                    };
                    c0 += dot32(a0_4);
                    if (c_len > 1u) c1 += dot32(a1_4);
                    if (c_len > 2u) c2 += dot32(a2_4);
                    if (c_len > 3u) c3 += dot32(a3_4);
                    if (c_len > 4u) c4 += dot32(a4_4);
                    if (c_len > 5u) c5 += dot32(a5_4);
                    if (c_len > 6u) c6 += dot32(a6_4);
                    if (c_len > 7u) c7 += dot32(a7_4);
                }
                const float t0 = simd_sum(c0) * outer_scale;
                const float t1 = (c_len > 1u) ? (simd_sum(c1) * outer_scale) : 0.0f;
                const float t2 = (c_len > 2u) ? (simd_sum(c2) * outer_scale) : 0.0f;
                const float t3 = (c_len > 3u) ? (simd_sum(c3) * outer_scale) : 0.0f;
                const float t4 = (c_len > 4u) ? (simd_sum(c4) * outer_scale) : 0.0f;
                const float t5 = (c_len > 5u) ? (simd_sum(c5) * outer_scale) : 0.0f;
                const float t6 = (c_len > 6u) ? (simd_sum(c6) * outer_scale) : 0.0f;
                const float t7 = (c_len > 7u) ? (simd_sum(c7) * outer_scale) : 0.0f;
                if (lane == 0u) {
                    if (IS_DOWN) {
                        store_down(pr0, out_row, t0 * __ldg(TopKW + pr0));
                        if (c_len > 1u) store_down(pr1, out_row, t1 * __ldg(TopKW + pr1));
                        if (c_len > 2u) store_down(pr2, out_row, t2 * __ldg(TopKW + pr2));
                        if (c_len > 3u) store_down(pr3, out_row, t3 * __ldg(TopKW + pr3));
                        if (c_len > 4u) store_down(pr4, out_row, t4 * __ldg(TopKW + pr4));
                        if (c_len > 5u) store_down(pr5, out_row, t5 * __ldg(TopKW + pr5));
                        if (c_len > 6u) store_down(pr6, out_row, t6 * __ldg(TopKW + pr6));
                        if (c_len > 7u) store_down(pr7, out_row, t7 * __ldg(TopKW + pr7));
                    } else {
                        OutBf16[static_cast<ulong>(pr0) * out_dim + out_row] = f32_to_bf16(relu2_f32_scalar(t0));
                        if (c_len > 1u) OutBf16[static_cast<ulong>(pr1) * out_dim + out_row] = f32_to_bf16(relu2_f32_scalar(t1));
                        if (c_len > 2u) OutBf16[static_cast<ulong>(pr2) * out_dim + out_row] = f32_to_bf16(relu2_f32_scalar(t2));
                        if (c_len > 3u) OutBf16[static_cast<ulong>(pr3) * out_dim + out_row] = f32_to_bf16(relu2_f32_scalar(t3));
                        if (c_len > 4u) OutBf16[static_cast<ulong>(pr4) * out_dim + out_row] = f32_to_bf16(relu2_f32_scalar(t4));
                        if (c_len > 5u) OutBf16[static_cast<ulong>(pr5) * out_dim + out_row] = f32_to_bf16(relu2_f32_scalar(t5));
                        if (c_len > 6u) OutBf16[static_cast<ulong>(pr6) * out_dim + out_row] = f32_to_bf16(relu2_f32_scalar(t6));
                        if (c_len > 7u) OutBf16[static_cast<ulong>(pr7) * out_dim + out_row] = f32_to_bf16(relu2_f32_scalar(t7));
                    }
                }
            }
        };
        for (uint off = 0u; off < cnt; off += 8u) {
            const uint rem = cnt - off;
            run_chunk8(tile.start + off, (rem < 8u) ? rem : 8u);
        }
        return;
    }

    // General fallback (unaligned)
    const uint num_blocks = k_dim >> 4;
    for (uint r_it = 0u; r_it < (has_r1 ? 2u : 1u); ++r_it) {
        const uint out_row = (r_it == 0u) ? row0 : row1;
        const uchar* w_bytes = (r_it == 0u) ? w0_bytes : w1_bytes;
        const uchar* s_row = (r_it == 0u) ? s0_row : s1_row;
        const uint2* w_row64 = reinterpret_cast<const uint2*>(w_bytes);
        for (uint ti = 0u; ti < cnt; ++ti) {
            const uint pr = SortedPairs[tile.start + ti];
            const ulong a_row = IS_DOWN ? static_cast<ulong>(pr) : static_cast<ulong>(pr / p.top_k);
            const bf16_t* xr = Act + a_row * k_dim;
            float acc = 0.0f;
            for (uint blk = lane; blk < num_blocks; blk += 32u) {
                const float sc = moe_e4m3_to_f32(__ldg(s_row + blk));
                const uint k0 = blk << 4;
                const uint2 pk64 = __ldg(w_row64 + blk);
                const float bdot =
                    tensa_dot4(bf16x4_to_f32x4(xr + k0),       moe_decode_fp4_u16_f32(static_cast<ushort>(pk64.x & 0xFFFFu)))
                  + tensa_dot4(bf16x4_to_f32x4(xr + k0 + 4u),  moe_decode_fp4_u16_f32(static_cast<ushort>(pk64.x >> 16)))
                  + tensa_dot4(bf16x4_to_f32x4(xr + k0 + 8u),  moe_decode_fp4_u16_f32(static_cast<ushort>(pk64.y & 0xFFFFu)))
                  + tensa_dot4(bf16x4_to_f32x4(xr + k0 + 12u), moe_decode_fp4_u16_f32(static_cast<ushort>(pk64.y >> 16)));
                acc = fmaf(bdot, sc, acc);
            }
            const float total = simd_sum(acc) * outer_scale;
            if (lane == 0u) {
                if (IS_DOWN) store_down(pr, out_row, total * __ldg(TopKW + pr));
                else OutBf16[static_cast<ulong>(pr) * out_dim + out_row] = f32_to_bf16(relu2_f32_scalar(total));
            }
        }
    }
}

template <bool IS_DOWN>
__device__ __forceinline__ void nvfp4_moe_grouped_tc_impl(
    const bf16_t* Act,
    const uchar* W,
    const uchar* WS,
    const float* Amax,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    bf16_t* OutBf16,
    float* OutF32,
    Relu2MoeParams p,
    uint3 tgid
) {
    const uint simt_cnt = TileCount[0];
    const uint nax_cnt = TileCount[1];
    if (tgid.y >= nax_cnt) return;

    const uint out_dim = IS_DOWN ? p.hidden_dim : p.inter_dim;
    const uint k_dim = IS_DOWN ? p.inter_dim : p.hidden_dim;
    const uint out_base = tgid.x * 64u;
    if (out_base >= out_dim) return;

    const MlxMoeTile tile = Tiles[simt_cnt + tgid.y];
    const uint exp_id = tile.exp_id;
    const uint cnt = (tile.cnt < 32u) ? tile.cnt : 32u;
    const float outer_scale = Amax[exp_id] / p.outer_denom;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const ulong packed_cols = static_cast<ulong>(k_dim >> 1);
    const ulong scale_cols = static_cast<ulong>(k_dim >> 4);

    __shared__ uint tg_pairs[32];
    __shared__ float tg_rw[32];
    if (tid < cnt) {
        const uint pr = SortedPairs[tile.start + tid];
        tg_pairs[tid] = pr;
        if (IS_DOWN) tg_rw[tid] = TopKW[pr] * outer_scale;
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint BK = 32u;
    constexpr uint K_PAD = BK + 8u;
    __shared__ __align__(16) ushort sA[2][32u * K_PAD];
    __shared__ __align__(16) ushort sB[2][64u * K_PAD];

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint warp_n_base = warp_id * 16u;

    float acc[2][2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const uint ar = tid >> 2;
    const uint ac = (tid & 3u) << 3;
    const uint br = tid >> 1;
    const uint bc = (tid & 1u) << 4;
    const bool valid_a = (ar < cnt);
    const ulong act_row = valid_a
        ? (IS_DOWN ? static_cast<ulong>(tg_pairs[ar]) : static_cast<ulong>(tg_pairs[ar] / p.top_k))
        : 0ull;
    const bool valid_b = (out_base + br < out_dim);
    const ulong w_row_idx = valid_b ? (static_cast<ulong>(exp_id) * out_dim + out_base + br) : 0ull;
    const bool a_aligned = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(Act) & 15u) == 0u);
    const bf16_t* a_base = Act + act_row * k_dim;
    const uchar* w_base = W + w_row_idx * packed_cols;
    const uchar* s_base = WS + w_row_idx * scale_cols;

    auto issue_a = [&](uint k0, uint st) {
        ushort* a_dst = sA[st] + ar * K_PAD + ac;
        const bool a_ok = valid_a && (k0 + ac + 8u <= k_dim);
        if (a_aligned) {
            tensa_cp_async_16_z(a_dst, a_base + (a_ok ? (k0 + ac) : 0u), a_ok);
        } else {
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                a_dst[i] = (valid_a && k0 + ac + i < k_dim) ? __ldg(a_base + k0 + ac + i) : 0u;
            }
        }
    };

    auto prefetch_b = [&](uint k0, uint2& pk_out, uchar& sc_out, bool& ok_out) {
        ok_out = valid_b && (k0 + bc + 16u <= k_dim);
        if (ok_out) {
            const uint blk = (k0 + bc) >> 4;
            sc_out = __ldg(s_base + blk);
            pk_out = __ldg(reinterpret_cast<const uint2*>(w_base + ((k0 + bc) >> 1)));
        } else {
            sc_out = 0u;
            pk_out = make_uint2(0u, 0u);
        }
    };

    auto dequant_store_b = [&](uint st, uint2 pk, uchar sc, bool ok) {
        ushort* b_dst = sB[st] + br * K_PAD + bc;
        if (ok) {
            uint4 b0, b1;
            tensa_nvfp4_dequant_16_to_bf16_u4x2(pk, sc, b0, b1);
            *reinterpret_cast<uint4*>(b_dst) = b0;
            *reinterpret_cast<uint4*>(b_dst + 8u) = b1;
        } else {
            *reinterpret_cast<uint4*>(b_dst) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(b_dst + 8u) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    const uint num_k = (k_dim + BK - 1u) / BK;
    if (num_k > 0u) {
        uint2 pk0;
        uchar sc0;
        bool ok0;
        issue_a(0u, 0u);
        tensa_cp_async_commit();
        prefetch_b(0u, pk0, sc0, ok0);
        dequant_store_b(0u, pk0, sc0, ok0);
        tensa_cp_async_wait<0>();
        __syncthreads();
    }

    uint cur = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        const uint nxt = cur ^ 1u;
        const bool has_nxt = (kt + 1u < num_k);
        uint2 pk_nxt = make_uint2(0u, 0u);
        uchar sc_nxt = 0u;
        bool ok_nxt = false;
        if (has_nxt) {
            issue_a((kt + 1u) * BK, nxt);
            tensa_cp_async_commit();
            prefetch_b((kt + 1u) * BK, pk_nxt, sc_nxt, ok_nxt);
        }

        const uint mat = lane >> 3;
        const uint lane8 = lane & 7u;
        const uint a_row_off = lane8 + ((mat & 1u) << 3);
        const uint a_col_off = (mat >> 1) << 3;
        const uint b_row_off = lane8 + ((mat >> 1) << 3);
        const uint b_col_off = (mat & 1u) << 3;
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint k_sub = ks * 16u;
            uint a0[4], a1[4];
            uint b_pair[4];
            tensa_ldmatrix_x4(a0, sA[cur] + a_row_off * K_PAD + k_sub + a_col_off);
            tensa_ldmatrix_x4(a1, sA[cur] + (16u + a_row_off) * K_PAD + k_sub + a_col_off);
            tensa_ldmatrix_x4(b_pair, sB[cur] + (warp_n_base + b_row_off) * K_PAD + k_sub + b_col_off);
            const uint bf0[2] = {b_pair[0], b_pair[1]};
            const uint bf1[2] = {b_pair[2], b_pair[3]};
            tensa_mma_m16n8k16_bf16(acc[0][0], a0, bf0, acc[0][0]);
            tensa_mma_m16n8k16_bf16(acc[1][0], a1, bf0, acc[1][0]);
            tensa_mma_m16n8k16_bf16(acc[0][1], a0, bf1, acc[0][1]);
            tensa_mma_m16n8k16_bf16(acc[1][1], a1, bf1, acc[1][1]);
        }
        if (has_nxt) {
            dequant_store_b(nxt, pk_nxt, sc_nxt, ok_nxt);
            tensa_cp_async_wait<0>();
            __syncthreads();
        }
        cur = nxt;
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint r0 = static_cast<uint>(mi) * 16u + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint c0 = out_base + warp_n_base + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint c1 = c0 + 1u;
            if (r0 < cnt) {
                const uint pr = tg_pairs[r0];
                if (IS_DOWN) {
                    const float rw = tg_rw[r0];
                    if (c0 < out_dim) OutF32[static_cast<ulong>(pr) * out_dim + c0] = acc[mi][ni][0] * rw;
                    if (c1 < out_dim) OutF32[static_cast<ulong>(pr) * out_dim + c1] = acc[mi][ni][1] * rw;
                } else {
                    if (c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(relu2_f32_scalar(acc[mi][ni][0] * outer_scale));
                    if (c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(relu2_f32_scalar(acc[mi][ni][1] * outer_scale));
                }
            }
            if (r1 < cnt) {
                const uint pr = tg_pairs[r1];
                if (IS_DOWN) {
                    const float rw = tg_rw[r1];
                    if (c0 < out_dim) OutF32[static_cast<ulong>(pr) * out_dim + c0] = acc[mi][ni][2] * rw;
                    if (c1 < out_dim) OutF32[static_cast<ulong>(pr) * out_dim + c1] = acc[mi][ni][3] * rw;
                } else {
                    if (c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(relu2_f32_scalar(acc[mi][ni][2] * outer_scale));
                    if (c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(relu2_f32_scalar(acc[mi][ni][3] * outer_scale));
                }
            }
        }
    }
#else
    for (uint col = out_base + warp_id; col < out_base + 64u && col < out_dim; col += 4u) {
        const ulong row_idx = static_cast<ulong>(exp_id) * out_dim + col;
        const uint2* wr64 = reinterpret_cast<const uint2*>(W + row_idx * packed_cols);
        const uchar* sr = WS + row_idx * scale_cols;
        const uint num_blocks = k_dim >> 4;
        for (uint ti = 0u; ti < cnt; ++ti) {
            const uint pr = tg_pairs[ti];
            const ulong a_row = IS_DOWN ? static_cast<ulong>(pr) : static_cast<ulong>(pr / p.top_k);
            const bf16_t* xr = Act + a_row * k_dim;
            float sum = 0.0f;
            for (uint blk = lane; blk < num_blocks; blk += 32u) {
                const float sc = moe_e4m3_to_f32(__ldg(sr + blk));
                const uint k0 = blk << 4;
                const uint2 pk = __ldg(wr64 + blk);
                const float bdot = tensa_dot4(bf16x4_to_f32x4(xr + k0),       moe_decode_fp4_u16_f32(static_cast<ushort>(pk.x & 0xFFFFu)))
                                 + tensa_dot4(bf16x4_to_f32x4(xr + k0 + 4u),  moe_decode_fp4_u16_f32(static_cast<ushort>(pk.x >> 16)))
                                 + tensa_dot4(bf16x4_to_f32x4(xr + k0 + 8u),  moe_decode_fp4_u16_f32(static_cast<ushort>(pk.y & 0xFFFFu)))
                                 + tensa_dot4(bf16x4_to_f32x4(xr + k0 + 12u), moe_decode_fp4_u16_f32(static_cast<ushort>(pk.y >> 16)));
                sum = fmaf(bdot, sc, sum);
            }
            const float tot = simd_sum(sum);
            if (lane == 0u) {
                if (IS_DOWN) OutF32[static_cast<ulong>(pr) * out_dim + col] = tot * tg_rw[ti];
                else OutBf16[static_cast<ulong>(pr) * out_dim + col] = f32_to_bf16(relu2_f32_scalar(tot * outer_scale));
            }
        }
    }
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) nvfp4_moe_up_relu2_csr_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uchar* W1, const uchar* WS1, const float* Amax1,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    bf16_t* Inter, Relu2MoeParams p
) {
    nvfp4_moe_csr_simt_impl<false>(
        X, W1, WS1, Amax1, Tiles, SortedPairs, TileCount, nullptr, Inter, nullptr, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 2) nvfp4_moe_down_csr_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter, const uchar* W2, const uchar* WS2, const float* Amax2,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    const float* TopKW, float* PartialOut, Relu2MoeParams p
) {
    nvfp4_moe_csr_simt_impl<true, false>(
        Inter, W2, WS2, Amax2, Tiles, SortedPairs, TileCount, TopKW, nullptr, PartialOut, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 2) nvfp4_moe_down_csr_atomic_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter, const uchar* W2, const uchar* WS2, const float* Amax2,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    const float* TopKW, float* OutF32, Relu2MoeParams p
) {
    nvfp4_moe_csr_simt_impl<true, true>(
        Inter, W2, WS2, Amax2, Tiles, SortedPairs, TileCount, TopKW, nullptr, OutF32, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 2) nvfp4_moe_up_relu2_csr_nax_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uchar* W1, const uchar* WS1, const float* Amax1,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    bf16_t* Inter, Relu2MoeParams p
) {
    nvfp4_moe_grouped_tc_impl<false>(
        X, W1, WS1, Amax1, Tiles, SortedPairs, TileCount, nullptr, Inter, nullptr, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 2) nvfp4_moe_down_csr_nax_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter, const uchar* W2, const uchar* WS2, const float* Amax2,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    const float* TopKW, float* PartialOut, Relu2MoeParams p
) {
    nvfp4_moe_grouped_tc_impl<true>(
        Inter, W2, WS2, Amax2, Tiles, SortedPairs, TileCount, TopKW, nullptr, PartialOut, p,
        threadgroup_position_in_grid()
    );
}

// ============================================================================
// 6b. SM80+ Marlin-Style W4A16 NVFP4 Grouped CSR MoE Tensor Core Kernels:
//     - `BM = 16` (`16x64x64`, 4 warps = 128 threads, 12.1 KiB SMEM -> 8 CTA/SM):
//       replaces 54k-CTA scalar SIMT for batched decode (`B = 4, 8, 16`) and warm prefill!
//     - `BM = 64` (`64x64x64`, 8 warps = 256 threads, 30.5 KiB SMEM -> 3+ CTA/SM):
//       2x weight reuse & 2x dequant amortization for long prefill (`T >= 256`)!
//     - 3-stage non-blocking `cp.async` on BOTH A (BF16) and packed 4-bit W (`sWq`),
//       zero `sB` SMEM, zero B `ldmatrix`, 32-bit 4-scale coalesced `__ldg`, in-register
//       branchless FP16x2 E2M1*E4M3 -> `mma.sync.m16n8k16.bf16`, and direct L2-cached
//       `tensa_red_add_f32` on Down (eliminates 132 MiB `PartialOut` HBM round-trip!).
//     Grid: (ceil(out_dim / 64), nax_tile_bound, 1), Block: (128 or 256, 1, 1).
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint moe_w4a16_swizzle_c4(uint r, uint c4) {
    return (r << 2) | (c4 ^ ((r >> 1) & 3u));
}

__device__ __forceinline__ uint moe_w4a16_swizzle_wq_c2(uint r, uint c2) {
    return (r << 1) | (c2 ^ ((r >> 2) & 1u));
}

template <uint BM, bool IS_DOWN, bool ATOMIC_OUT>
__device__ __forceinline__ void nvfp4_moe_w4a16_csr_tc_impl(
    const bf16_t* Act,
    const uchar* W,
    const uchar* WS,
    const float* Amax,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    bf16_t* OutBf16,
    float* OutF32,
    Relu2MoeParams p,
    uint3 tgid
) {
    static_assert(BM == 16u || BM == 64u, "BM must be 16 or 64");
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    constexpr uint MI = (BM == 64u) ? 2u : 1u;

    const uint simt_cnt = TileCount[0];
    const uint nax_cnt = TileCount[1];
    const uint out_dim = IS_DOWN ? p.hidden_dim : p.inter_dim;
    const uint k_dim = IS_DOWN ? p.inter_dim : p.hidden_dim;
    const uint num_k = (k_dim + BK - 1u) / BK;
    if (nax_cnt == 0u || num_k == 0u) return;

    const uint num_n_tiles = (out_dim + BN - 1u) / BN;
    const uint total_work = nax_cnt * num_n_tiles;
    const uint grid_stride = (gridDim.x > 0u) ? gridDim.x : 1u;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wm = (BM == 64u) ? (warp_id >> 2) : 0u;
    const uint wn = (BM == 64u) ? (warp_id & 3u) : warp_id;
    const uint warp_m_base = wm * 32u;
    const uint warp_n_base = wn * 16u;

    const ulong packed_cols = static_cast<ulong>(k_dim >> 1);
    const ulong scale_cols = static_cast<ulong>(k_dim >> 4);
    const bool a_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(Act) & 15u) == 0u);
    const bool w_vec = ((packed_cols & 15ull) == 0ull) && ((reinterpret_cast<size_t>(W) & 15u) == 0u);
    const bool s_vec4 = ((scale_cols & 3ull) == 0ull) && ((reinterpret_cast<size_t>(WS) & 3u) == 0u);

    const uint ar0 = tid >> 3;
    const uint ac8 = tid & 7u;
    const uint a_kh = ac8 >> 2;
    const uint a_c4 = ac8 & 3u;
    const uint a_off = ac8 << 3;
    const uint sw_a0 = moe_w4a16_swizzle_c4(ar0, a_c4);
    const uint ar1 = (BM == 64u) ? (ar0 + 32u) : 0u;
    const uint sw_a1 = (BM == 64u) ? moe_w4a16_swizzle_c4(ar1, a_c4) : 0u;

    const uint br = tid >> 1;
    const uint b_c2 = tid & 1u;
    const bool b_load = (tid < 128u);
    const uint sw_b = b_load ? moe_w4a16_swizzle_wq_c2(br, b_c2) : 0u;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint b_shift = tid4 << 3;
    const uint sw_r0_0 = moe_w4a16_swizzle_wq_c2(warp_n_base + gid, 0u);
    const uint sw_r0_1 = moe_w4a16_swizzle_wq_c2(warp_n_base + gid, 1u);
    const uint sw_r1_0 = moe_w4a16_swizzle_wq_c2(warp_n_base + 8u + gid, 0u);
    const uint sw_r1_1 = moe_w4a16_swizzle_wq_c2(warp_n_base + 8u + gid, 1u);
    const bool aligned_bf16 = !IS_DOWN && ((out_dim & 1u) == 0u) && ((reinterpret_cast<size_t>(OutBf16) & 3u) == 0u);

    __shared__ uint tg_pairs[BM];
    __shared__ float tg_rw[BM];
    __shared__ uint4 sA[3][2][BM * 4u];
    __shared__ uint4 sWq[3][BN * 2u];

    for (uint work = tgid.x; work < total_work; work += grid_stride) {
        const uint tile_idx = work / num_n_tiles;
        const uint n_tile = work - tile_idx * num_n_tiles;
        const uint out_base = n_tile * BN;

        const MlxMoeTile tile = Tiles[simt_cnt + tile_idx];
        const uint exp_id = tile.exp_id;
        const uint cnt = (tile.cnt < BM) ? tile.cnt : BM;
        if (cnt == 0u) continue;
        const float outer_scale = __ldg(Amax + exp_id) / p.outer_denom;

        if (tid < cnt) {
            const uint pr = SortedPairs[tile.start + tid];
            tg_pairs[tid] = pr;
            if constexpr (IS_DOWN) {
                tg_rw[tid] = __ldg(TopKW + pr) * outer_scale;
            }
        }
        __syncthreads();

        float c[MI][2][4];
#pragma unroll
        for (uint mi = 0u; mi < MI; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                c[mi][ni][0] = 0.0f;
                c[mi][ni][1] = 0.0f;
                c[mi][ni][2] = 0.0f;
                c[mi][ni][3] = 0.0f;
            }
        }

        const bool a0_ok = (ar0 < cnt);
        const ulong act_r0 = a0_ok
            ? (IS_DOWN ? static_cast<ulong>(tg_pairs[ar0]) : static_cast<ulong>(tg_pairs[ar0] / p.top_k))
            : 0ull;
        const bf16_t* a_ptr0 = Act + act_r0 * static_cast<ulong>(k_dim);

        const bool a1_ok = (BM == 64u) && (ar1 < cnt);
        const ulong act_r1 = a1_ok
            ? (IS_DOWN ? static_cast<ulong>(tg_pairs[ar1]) : static_cast<ulong>(tg_pairs[ar1] / p.top_k))
            : 0ull;
        const bf16_t* a_ptr1 = Act + act_r1 * static_cast<ulong>(k_dim);

        const bool b_ok = b_load && (out_base + br < out_dim);
        const ulong w_row_idx = b_ok ? (static_cast<ulong>(exp_id) * out_dim + out_base + br) : 0ull;
        const uchar* w_row = b_ok ? (W + w_row_idx * packed_cols) : nullptr;

        auto load_a_raw = [&](uint kt, const bf16_t* a_ptr, bool ok) -> uint4 {
            if (!ok) return make_uint4(0u, 0u, 0u, 0u);
            const uint k0 = kt * BK;
            if (a_vec && (k0 + a_off + 8u <= k_dim)) {
                return __ldg(reinterpret_cast<const uint4*>(a_ptr + k0 + a_off));
            }
            ushort tmp[8];
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                tmp[i] = (k0 + a_off + i < k_dim) ? __ldg(a_ptr + k0 + a_off + i) : 0u;
            }
            return *reinterpret_cast<const uint4*>(tmp);
        };

        auto load_wq_stage = [&](uint kt, uint st) {
            if (b_load) {
                const uint k0 = kt * BK;
                const uint b_byte_off = (k0 >> 1) + (b_c2 << 4);
                const bool kb_ok = (b_byte_off + 16u <= packed_cols);
                if (w_vec) {
                    tensa_cp_async_16_z(sWq[st] + sw_b, w_row + (kb_ok ? b_byte_off : 0u), b_ok && kb_ok);
                } else {
                    uchar tmp[16];
#pragma unroll
                    for (uint i = 0u; i < 16u; ++i) {
                        tmp[i] = (b_ok && b_byte_off + i < packed_cols) ? __ldg(w_row + b_byte_off + i) : 0u;
                    }
                    sWq[st][sw_b] = *reinterpret_cast<const uint4*>(tmp);
                }
            }
        };

        load_wq_stage(0u, 0u);
        tensa_cp_async_commit();
        sA[0][a_kh][sw_a0] = a0_ok ? tensa_bf16_u4_to_f16_u4_clamped(load_a_raw(0u, a_ptr0, true)) : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (BM == 64u) {
            sA[0][a_kh][sw_a1] = a1_ok ? tensa_bf16_u4_to_f16_u4_clamped(load_a_raw(0u, a_ptr1, true)) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (num_k > 1u) {
            load_wq_stage(1u, 1u);
            tensa_cp_async_commit();
            sA[1][a_kh][sw_a0] = a0_ok ? tensa_bf16_u4_to_f16_u4_clamped(load_a_raw(1u, a_ptr0, true)) : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (BM == 64u) {
                sA[1][a_kh][sw_a1] = a1_ok ? tensa_bf16_u4_to_f16_u4_clamped(load_a_raw(1u, a_ptr1, true)) : make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            tensa_cp_async_commit();
        }
        tensa_cp_async_wait<1>();
        __syncthreads();

        const uint gc0 = out_base + warp_n_base + gid;
        const uint gc1 = gc0 + 8u;
        const bool gc0_ok = (gc0 < out_dim);
        const bool gc1_ok = (gc1 < out_dim);
        const uchar* s_row0 = gc0_ok ? (WS + (static_cast<ulong>(exp_id) * out_dim + gc0) * scale_cols) : nullptr;
        const uchar* s_row1 = gc1_ok ? (WS + (static_cast<ulong>(exp_id) * out_dim + gc1) * scale_cols) : nullptr;

        uint st = 0u;
        for (uint kt = 0u; kt < num_k; ++kt) {
            uint st2 = st + 2u;
            if (st2 >= 3u) st2 -= 3u;
            const bool has_next = (kt + 2u < num_k);
            uint4 a0_next = make_uint4(0u, 0u, 0u, 0u);
            uint4 a1_next = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) {
                load_wq_stage(kt + 2u, st2);
                if (a0_ok) a0_next = load_a_raw(kt + 2u, a_ptr0, true);
                if constexpr (BM == 64u) {
                    if (a1_ok) a1_next = load_a_raw(kt + 2u, a_ptr1, true);
                }
            }
            tensa_cp_async_commit();

            const uint s_blk0 = kt << 2;
            uint s4_0 = 0u, s4_1 = 0u;
            if (s_blk0 + 4u <= scale_cols) {
                if (s_vec4) {
                    s4_0 = gc0_ok ? __ldg(reinterpret_cast<const uint*>(s_row0) + kt) : 0u;
                    s4_1 = gc1_ok ? __ldg(reinterpret_cast<const uint*>(s_row1) + kt) : 0u;
                } else {
                    if (gc0_ok) {
                        s4_0 = static_cast<uint>(__ldg(s_row0 + s_blk0))
                             | (static_cast<uint>(__ldg(s_row0 + s_blk0 + 1u)) << 8)
                             | (static_cast<uint>(__ldg(s_row0 + s_blk0 + 2u)) << 16)
                             | (static_cast<uint>(__ldg(s_row0 + s_blk0 + 3u)) << 24);
                    }
                    if (gc1_ok) {
                        s4_1 = static_cast<uint>(__ldg(s_row1 + s_blk0))
                             | (static_cast<uint>(__ldg(s_row1 + s_blk0 + 1u)) << 8)
                             | (static_cast<uint>(__ldg(s_row1 + s_blk0 + 2u)) << 16)
                             | (static_cast<uint>(__ldg(s_row1 + s_blk0 + 3u)) << 24);
                    }
                }
            }

#pragma unroll
            for (uint kh = 0u; kh < 2u; ++kh) {
                const ushort s2_0 = (kh == 0u) ? static_cast<ushort>(s4_0 & 0xFFFFu) : static_cast<ushort>(s4_0 >> 16);
                const ushort s2_1 = (kh == 0u) ? static_cast<ushort>(s4_1 & 0xFFFFu) : static_cast<ushort>(s4_1 >> 16);
                const uint sc_p0 = tensa_e4m3x2_to_f16x2<false>(s2_0);
                const uint sc_p1 = tensa_e4m3x2_to_f16x2<false>(s2_1);
                const uint sc0_lo = __byte_perm(sc_p0, sc_p0, 0x1010);
                const uint sc0_hi = __byte_perm(sc_p0, sc_p0, 0x3232);
                const uint sc1_lo = __byte_perm(sc_p1, sc_p1, 0x1010);
                const uint sc1_hi = __byte_perm(sc_p1, sc_p1, 0x3232);

                const uint4 w0 = sWq[st][(kh == 0u) ? sw_r0_0 : sw_r0_1];
                const uint4 w1 = sWq[st][(kh == 0u) ? sw_r1_0 : sw_r1_1];
                {
                    uint bf0[2], bf1[2];
                    tensa_nvfp4_dequant_mma_b_k16_f16(w0.x, w0.y, sc0_lo, b_shift, bf0);
                    tensa_nvfp4_dequant_mma_b_k16_f16(w1.x, w1.y, sc1_lo, b_shift, bf1);
#pragma unroll
                    for (uint mi = 0u; mi < MI; ++mi) {
                        uint a0[4];
                        tensa_ldmatrix_x4(a0, sA[st][kh] + moe_w4a16_swizzle_c4(warp_m_base + mi * 16u + a_row_off, a_c4_off));
                        tensa_mma_m16n8k16_f16(c[mi][0], a0, bf0, c[mi][0]);
                        tensa_mma_m16n8k16_f16(c[mi][1], a0, bf1, c[mi][1]);
                    }
                }
                {
                    uint bf0[2], bf1[2];
                    tensa_nvfp4_dequant_mma_b_k16_f16(w0.z, w0.w, sc0_hi, b_shift, bf0);
                    tensa_nvfp4_dequant_mma_b_k16_f16(w1.z, w1.w, sc1_hi, b_shift, bf1);
#pragma unroll
                    for (uint mi = 0u; mi < MI; ++mi) {
                        uint a1[4];
                        tensa_ldmatrix_x4(a1, sA[st][kh] + moe_w4a16_swizzle_c4(warp_m_base + mi * 16u + a_row_off, 2u + a_c4_off));
                        tensa_mma_m16n8k16_f16(c[mi][0], a1, bf0, c[mi][0]);
                        tensa_mma_m16n8k16_f16(c[mi][1], a1, bf1, c[mi][1]);
                    }
                }
            }

            if (has_next) {
                sA[st2][a_kh][sw_a0] = a0_ok ? tensa_bf16_u4_to_f16_u4_clamped(a0_next) : make_uint4(0u, 0u, 0u, 0u);
                if constexpr (BM == 64u) {
                    sA[st2][a_kh][sw_a1] = a1_ok ? tensa_bf16_u4_to_f16_u4_clamped(a1_next) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            tensa_cp_async_wait<1>();
            __syncthreads();
            st = (st == 2u) ? 0u : (st + 1u);
        }

#pragma unroll
        for (uint mi = 0u; mi < MI; ++mi) {
            const uint r0 = warp_m_base + mi * 16u + gid;
            const uint r1 = r0 + 8u;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint c0 = out_base + warp_n_base + static_cast<uint>(ni) * 8u + tid4 * 2u;
                const uint c1 = c0 + 1u;
                if (r0 < cnt) {
                    const uint pr = tg_pairs[r0];
                    if constexpr (IS_DOWN) {
                        const float rw = tg_rw[r0];
                        const float v0 = c[mi][ni][0] * rw;
                        const float v1 = c[mi][ni][1] * rw;
                        const ulong row_o = ATOMIC_OUT ? static_cast<ulong>(pr / p.top_k) : static_cast<ulong>(pr);
                        if constexpr (ATOMIC_OUT) {
                            if (c0 < out_dim && v0 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c0, v0);
                            if (c1 < out_dim && v1 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c1, v1);
                        } else {
                            if (c0 < out_dim) OutF32[row_o * out_dim + c0] = v0;
                            if (c1 < out_dim) OutF32[row_o * out_dim + c1] = v1;
                        }
                    } else {
                        const float rv0 = relu2_f32_scalar(c[mi][ni][0] * outer_scale);
                        const float rv1 = relu2_f32_scalar(c[mi][ni][1] * outer_scale);
                        if (aligned_bf16 && c1 < out_dim) {
                            *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(pr) * out_dim + c0) =
                                tensa_f32x2_to_bf16x2(rv0, rv1);
                        } else {
                            if (c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(rv0);
                            if (c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(rv1);
                        }
                    }
                }
                if (r1 < cnt) {
                    const uint pr = tg_pairs[r1];
                    if constexpr (IS_DOWN) {
                        const float rw = tg_rw[r1];
                        const float v0 = c[mi][ni][2] * rw;
                        const float v1 = c[mi][ni][3] * rw;
                        const ulong row_o = ATOMIC_OUT ? static_cast<ulong>(pr / p.top_k) : static_cast<ulong>(pr);
                        if constexpr (ATOMIC_OUT) {
                            if (c0 < out_dim && v0 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c0, v0);
                            if (c1 < out_dim && v1 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c1, v1);
                        } else {
                            if (c0 < out_dim) OutF32[row_o * out_dim + c0] = v0;
                            if (c1 < out_dim) OutF32[row_o * out_dim + c1] = v1;
                        }
                    } else {
                        const float rv0 = relu2_f32_scalar(c[mi][ni][2] * outer_scale);
                        const float rv1 = relu2_f32_scalar(c[mi][ni][3] * outer_scale);
                        if (aligned_bf16 && c1 < out_dim) {
                            *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(pr) * out_dim + c0) =
                                tensa_f32x2_to_bf16x2(rv0, rv1);
                        } else {
                            if (c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(rv0);
                            if (c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(rv1);
                        }
                    }
                }
            }
        }
        tensa_cp_async_wait<0>();
        __syncthreads();
    }
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_moe_up_relu2_csr_w4a16_16x64_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uchar* W1, const uchar* WS1, const float* Amax1,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    bf16_t* Inter, Relu2MoeParams p
) {
    nvfp4_moe_w4a16_csr_tc_impl<16u, false, false>(
        X, W1, WS1, Amax1, Tiles, SortedPairs, TileCount, nullptr, Inter, nullptr, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_moe_down_csr_w4a16_16x64_atomic_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter, const uchar* W2, const uchar* WS2, const float* Amax2,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    const float* TopKW, float* OutF32, Relu2MoeParams p
) {
    nvfp4_moe_w4a16_csr_tc_impl<16u, true, true>(
        Inter, W2, WS2, Amax2, Tiles, SortedPairs, TileCount, TopKW, nullptr, OutF32, p,
        threadgroup_position_in_grid()
    );
}

// SM80+ High-Throughput 128x128x32 NVFP4 W4A16 Grouped CSR MoE Tensor Core Prefill:
// 8 warps = 256 threads (2x4 warp layout, 64x32/warp = 4x4 MMAs), 2-stage cp.async pipeline
// (33 KiB static SMEM -> 2 CTAs/SM on A100), software-pipelined __ldg weight prefetch BEFORE
// 32 MMAs + shared tensa_nvfp4_dequant_8_to_bf16_u4 AFTER MMAs, Persistent CTA Grid.
// Cuts long-prefill MoE from 36 TFLOP/s (64x64) to 120+ TFLOP/s (>3x faster)!
template <bool IS_DOWN, bool ATOMIC_OUT>
__device__ __forceinline__ void nvfp4_moe_csr_tc_128x128_impl(
    const bf16_t* Act,
    const uchar* W,
    const uchar* WS,
    const float* Amax,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    bf16_t* OutBf16,
    float* OutF32,
    Relu2MoeParams p,
    uint3 tgid
) {
    constexpr uint BM = 128u;
    constexpr uint BN = 128u;
    constexpr uint BK = 32u;

    const uint simt_cnt = TileCount[0];
    const uint nax_cnt = TileCount[1];
    const uint out_dim = IS_DOWN ? p.hidden_dim : p.inter_dim;
    const uint k_dim = IS_DOWN ? p.inter_dim : p.hidden_dim;
    const uint num_k = (k_dim + BK - 1u) / BK;
    if (nax_cnt == 0u || num_k == 0u) return;

    const uint num_n_tiles = (out_dim + BN - 1u) / BN;
    const uint total_work = nax_cnt * num_n_tiles;
    const uint grid_stride = (gridDim.x > 0u) ? gridDim.x : 1u;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint warp_m_row = (warp_id >> 2) * 64u;
    const uint warp_n_row = (warp_id & 3u) * 32u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    const ulong packed_cols = static_cast<ulong>(k_dim >> 1);
    const ulong scale_cols = static_cast<ulong>(k_dim >> 4);
    const bool a_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(Act) & 15u) == 0u);
    const bool aligned_bf16 = !IS_DOWN && ((out_dim & 1u) == 0u) && ((reinterpret_cast<size_t>(OutBf16) & 3u) == 0u);

    const uint r_load = tid >> 2;   // 0..63
    const uint c4 = tid & 3u;       // 0..3
    const uint c_off = c4 << 3;     // 0, 8, 16, 24
    const uint sw_0 = tensa_swizzle_c4(r_load, c4);
    const uint sw_1 = tensa_swizzle_c4(r_load + 64u, c4);

    __shared__ uint tg_pairs[BM];
    __shared__ float tg_rw[BM];
    __shared__ uint4 sA[2][BM * 4u];
    __shared__ uint4 sB[2][BN * 4u];

    for (uint work = tgid.x; work < total_work; work += grid_stride) {
        const uint tile_idx = work / num_n_tiles;
        const uint n_tile = work - tile_idx * num_n_tiles;
        const uint out_base = n_tile * BN;

        const MlxMoeTile tile = Tiles[simt_cnt + tile_idx];
        const uint exp_id = tile.exp_id;
        const uint cnt = (tile.cnt < BM) ? tile.cnt : BM;
        if (cnt == 0u) continue;
        const float outer_scale = __ldg(Amax + exp_id) / p.outer_denom;

        if (tid < cnt) {
            const uint pr = SortedPairs[tile.start + tid];
            tg_pairs[tid] = pr;
            if constexpr (IS_DOWN) {
                tg_rw[tid] = __ldg(TopKW + pr) * outer_scale;
            }
        }
        __syncthreads();

        float c[4][4][4] = {{{0.f}}};

        const bool a0_ok = (r_load < cnt);
        const bool a1_ok = (r_load + 64u < cnt);
        const ulong act_r0 = a0_ok
            ? (IS_DOWN ? static_cast<ulong>(tg_pairs[r_load]) : static_cast<ulong>(tg_pairs[r_load] / p.top_k))
            : 0ull;
        const ulong act_r1 = a1_ok
            ? (IS_DOWN ? static_cast<ulong>(tg_pairs[r_load + 64u]) : static_cast<ulong>(tg_pairs[r_load + 64u] / p.top_k))
            : 0ull;
        const bf16_t* a_row0 = Act + act_r0 * static_cast<ulong>(k_dim);
        const bf16_t* a_row1 = Act + act_r1 * static_cast<ulong>(k_dim);

        const uint gc_b0 = out_base + r_load;
        const uint gc_b1 = out_base + r_load + 64u;
        const bool b0_ok = (gc_b0 < out_dim);
        const bool b1_ok = (gc_b1 < out_dim);
        const ulong w_idx0 = b0_ok ? (static_cast<ulong>(exp_id) * out_dim + gc_b0) : 0ull;
        const ulong w_idx1 = b1_ok ? (static_cast<ulong>(exp_id) * out_dim + gc_b1) : 0ull;
        const uchar* w_row0 = W + w_idx0 * packed_cols;
        const uchar* w_row1 = W + w_idx1 * packed_cols;
        const uchar* s_row0 = WS + w_idx0 * scale_cols;
        const uchar* s_row1 = WS + w_idx1 * scale_cols;

        auto issue_a = [&](uint kt, uint st) {
            const uint gk = kt * BK + c_off;
            const bool k_ok = (gk + 8u <= k_dim);
            if (a_vec) {
                const uint safe_k = k_ok ? gk : 0u;
                tensa_cp_async_16_z(sA[st] + sw_0, a_row0 + safe_k, a0_ok && k_ok);
                tensa_cp_async_16_z(sA[st] + sw_1, a_row1 + safe_k, a1_ok && k_ok);
            } else {
                ushort tmp0[8], tmp1[8];
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    tmp0[i] = (a0_ok && gk + i < k_dim) ? __ldg(a_row0 + gk + i) : 0u;
                    tmp1[i] = (a1_ok && gk + i < k_dim) ? __ldg(a_row1 + gk + i) : 0u;
                }
                sA[st][sw_0] = *reinterpret_cast<const uint4*>(tmp0);
                sA[st][sw_1] = *reinterpret_cast<const uint4*>(tmp1);
            }
        };

        // Prologue: stage 0
        issue_a(0u, 0u);
        tensa_cp_async_commit();
        {
            const uint gk = c_off;
            const bool k_ok = (gk + 8u <= k_dim);
            sB[0][sw_0] = (b0_ok && k_ok)
                ? tensa_nvfp4_dequant_8_to_bf16_u4(__ldg(reinterpret_cast<const uint*>(w_row0 + (gk >> 1))), __ldg(s_row0 + (gk >> 4)))
                : make_uint4(0u, 0u, 0u, 0u);
            sB[0][sw_1] = (b1_ok && k_ok)
                ? tensa_nvfp4_dequant_8_to_bf16_u4(__ldg(reinterpret_cast<const uint*>(w_row1 + (gk >> 1))), __ldg(s_row1 + (gk >> 4)))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        tensa_cp_async_wait<0>();
        __syncthreads();

        uint st = 0u;
        for (uint kt = 0u; kt < num_k; ++kt) {
            const uint nxt = st ^ 1u;
            const bool has_next = (kt + 1u < num_k);
            uint pk0 = 0u, pk1 = 0u;
            uchar sc0 = 0u, sc1 = 0u;
            bool ok0 = false, ok1 = false;
            if (has_next) {
                issue_a(kt + 1u, nxt);
                const uint gk = (kt + 1u) * BK + c_off;
                const bool k_ok = (gk + 8u <= k_dim);
                ok0 = b0_ok && k_ok;
                ok1 = b1_ok && k_ok;
                if (ok0) { pk0 = __ldg(reinterpret_cast<const uint*>(w_row0 + (gk >> 1))); sc0 = __ldg(s_row0 + (gk >> 4)); }
                if (ok1) { pk1 = __ldg(reinterpret_cast<const uint*>(w_row1 + (gk >> 1))); sc1 = __ldg(s_row1 + (gk >> 4)); }
            }
            tensa_cp_async_commit();

            tensa_mma_warp_k32_4x4_bf16(sA[st], sB[st], warp_m_row, warp_n_row, lane, c);

            if (has_next) {
                sB[nxt][sw_0] = ok0 ? tensa_nvfp4_dequant_8_to_bf16_u4(pk0, sc0) : make_uint4(0u, 0u, 0u, 0u);
                sB[nxt][sw_1] = ok1 ? tensa_nvfp4_dequant_8_to_bf16_u4(pk1, sc1) : make_uint4(0u, 0u, 0u, 0u);
            }
            tensa_cp_async_wait<0>();
            __syncthreads();
            st = nxt;
        }

#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const uint r0 = warp_m_row + static_cast<uint>(mi) * 16u + gid;
            const uint r1 = r0 + 8u;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint c0 = out_base + warp_n_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
                const uint c1 = c0 + 1u;
                if (r0 < cnt) {
                    const uint pr = tg_pairs[r0];
                    if constexpr (IS_DOWN) {
                        const float rw = tg_rw[r0];
                        const float v0 = c[mi][ni][0] * rw;
                        const float v1 = c[mi][ni][1] * rw;
                        const ulong row_o = ATOMIC_OUT ? static_cast<ulong>(pr / p.top_k) : static_cast<ulong>(pr);
                        if constexpr (ATOMIC_OUT) {
                            if (c0 < out_dim && v0 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c0, v0);
                            if (c1 < out_dim && v1 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c1, v1);
                        } else {
                            if (c0 < out_dim) OutF32[row_o * out_dim + c0] = v0;
                            if (c1 < out_dim) OutF32[row_o * out_dim + c1] = v1;
                        }
                    } else {
                        const float rv0 = relu2_f32_scalar(c[mi][ni][0] * outer_scale);
                        const float rv1 = relu2_f32_scalar(c[mi][ni][1] * outer_scale);
                        if (aligned_bf16 && c1 < out_dim) {
                            *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(pr) * out_dim + c0) =
                                tensa_f32x2_to_bf16x2(rv0, rv1);
                        } else {
                            if (c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(rv0);
                            if (c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(rv1);
                        }
                    }
                }
                if (r1 < cnt) {
                    const uint pr = tg_pairs[r1];
                    if constexpr (IS_DOWN) {
                        const float rw = tg_rw[r1];
                        const float v0 = c[mi][ni][2] * rw;
                        const float v1 = c[mi][ni][3] * rw;
                        const ulong row_o = ATOMIC_OUT ? static_cast<ulong>(pr / p.top_k) : static_cast<ulong>(pr);
                        if constexpr (ATOMIC_OUT) {
                            if (c0 < out_dim && v0 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c0, v0);
                            if (c1 < out_dim && v1 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c1, v1);
                        } else {
                            if (c0 < out_dim) OutF32[row_o * out_dim + c0] = v0;
                            if (c1 < out_dim) OutF32[row_o * out_dim + c1] = v1;
                        }
                    } else {
                        const float rv0 = relu2_f32_scalar(c[mi][ni][2] * outer_scale);
                        const float rv1 = relu2_f32_scalar(c[mi][ni][3] * outer_scale);
                        if (aligned_bf16 && c1 < out_dim) {
                            *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(pr) * out_dim + c0) =
                                tensa_f32x2_to_bf16x2(rv0, rv1);
                        } else {
                            if (c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(rv0);
                            if (c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(rv1);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_moe_up_relu2_csr_w4a16_128x128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uchar* W1, const uchar* WS1, const float* Amax1,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    bf16_t* Inter, Relu2MoeParams p
) {
    nvfp4_moe_csr_tc_128x128_impl<false, false>(
        X, W1, WS1, Amax1, Tiles, SortedPairs, TileCount, nullptr, Inter, nullptr, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_moe_down_csr_w4a16_128x128_atomic_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter, const uchar* W2, const uchar* WS2, const float* Amax2,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    const float* TopKW, float* OutF32, Relu2MoeParams p
) {
    nvfp4_moe_csr_tc_128x128_impl<true, true>(
        Inter, W2, WS2, Amax2, Tiles, SortedPairs, TileCount, TopKW, nullptr, OutF32, p,
        threadgroup_position_in_grid()
    );
}

// ============================================================================
// 6b. SM80+ Marlin Tile-Repacked NVFP4 MoE (`[E, N/16, K/64, 32] x uint4` +
//     `[E, N/16, K/64, 8] x uint2`):
//     - B=1 (`nvfp4_moe_marlin_{up_relu2,down_combine}_b1_*`): 100% 512B sequential HBM bursts.
//     - Batched (`16x64` for B=2..16 & warm; `64x128` for long_cold): ZERO sWq/sB SMEM,
//       ZERO XU/F2F, 19-instr in-reg decode + Persistent CTA Grid + direct L2 atomic Down!
// ============================================================================
TENSA_KERNEL_BOUNDS(128, 4) nvfp4_moe_marlin_up_relu2_b1_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uchar* W1m, const uchar* WS1m, const float* Amax1,
    const uint* TopKIdx, bf16_t* Inter, Relu2MoeParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint n_tile = tgid.x;
    const uint pair = tgid.y;
    const uint total_n16 = p.inter_dim >> 4;
    if (n_tile >= total_n16 || pair >= p.num_tokens * p.top_k) return;

    const uint exp_id = TopKIdx[pair];
    if (exp_id >= p.num_experts) return;

    const uint tid = thread_index_in_threadgroup();
    const uint wk = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint num_k64 = p.hidden_dim >> 6;
    const uint tok = pair / p.top_k;

    const uint* a_row = reinterpret_cast<const uint*>(X + static_cast<ulong>(tok) * p.hidden_dim);
    const ulong tile_base = (static_cast<ulong>(exp_id) * total_n16 + n_tile) * num_k64;
    const uint4* w_base = reinterpret_cast<const uint4*>(W1m) + tile_base * 32ull;
    const uint2* s_base = reinterpret_cast<const uint2*>(WS1m) + tile_base * 8ull;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint kt = wk; kt < num_k64; kt += 4u) {
        const uint4 q = __ldg(w_base + static_cast<ulong>(kt) * 32ull + lane);
        const uint2 sc = __ldg(s_base + static_cast<ulong>(kt) * 8ull + gid);
        tensa_nvfp4_marlin_dot_k64_n16(a_row + (kt << 5), q, sc, tid4, acc0, acc1);
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    __shared__ float sRed[3][16];
    if (wk > 0u && tid4 == 0u) {
        sRed[wk - 1u][gid] = acc0;
        sRed[wk - 1u][gid + 8u] = acc1;
    }
    __syncthreads();
    if (wk == 0u && tid4 == 0u) {
        const float os = (__ldg(Amax1 + exp_id) / p.outer_denom) * TENSA_NVFP4_MARLIN_BIAS_SCALE;
        const float v0 = relu2_f32_scalar((acc0 + sRed[0][gid] + sRed[1][gid] + sRed[2][gid]) * os);
        const float v1 = relu2_f32_scalar((acc1 + sRed[0][gid + 8u] + sRed[1][gid + 8u] + sRed[2][gid + 8u]) * os);
        bf16_t* dst = Inter + static_cast<ulong>(pair) * p.inter_dim + (n_tile << 4);
        dst[gid] = f32_to_bf16(v0);
        dst[gid + 8u] = f32_to_bf16(v1);
    }
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_moe_marlin_down_combine_b1_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter, const uchar* W2m, const uchar* WS2m, const float* Amax2,
    const uint* TopKIdx, const float* TopKW, float* OutF32, Relu2MoeParams p
) {
    // Grid: (hidden_dim/16, pairs, 1) = 1,008 CTAs for Nemotron B=1 (6x more CTAs, ZERO wave tail!),
    // accumulating into pre-zeroed L1/L2-hot OutF32[T, D] via tensa_red_add_f32!
    const uint3 tgid = threadgroup_position_in_grid();
    const uint n_tile = tgid.x;
    const uint pair = tgid.y;
    const uint total_n16 = p.hidden_dim >> 4;
    if (n_tile >= total_n16 || pair >= p.num_tokens * p.top_k) return;

    const uint exp_id = TopKIdx[pair];
    if (exp_id >= p.num_experts) return;

    const uint tid = thread_index_in_threadgroup();
    const uint wk = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint num_k64 = p.inter_dim >> 6;
    const uint tok = pair / p.top_k;

    const uint* a_row = reinterpret_cast<const uint*>(Inter + static_cast<ulong>(pair) * p.inter_dim);
    const ulong tile_base = (static_cast<ulong>(exp_id) * total_n16 + n_tile) * num_k64;
    const uint4* w_base = reinterpret_cast<const uint4*>(W2m) + tile_base * 32ull;
    const uint2* s_base = reinterpret_cast<const uint2*>(WS2m) + tile_base * 8ull;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint kt = wk; kt < num_k64; kt += 4u) {
        const uint4 q = __ldg(w_base + static_cast<ulong>(kt) * 32ull + lane);
        const uint2 sc = __ldg(s_base + static_cast<ulong>(kt) * 8ull + gid);
        tensa_nvfp4_marlin_dot_k64_n16(a_row + (kt << 5), q, sc, tid4, acc0, acc1);
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    __shared__ float sRed[3][16];
    if (wk > 0u && tid4 == 0u) {
        sRed[wk - 1u][gid] = acc0;
        sRed[wk - 1u][gid + 8u] = acc1;
    }
    __syncthreads();
    if (wk == 0u && tid4 == 0u) {
        const float rw = __ldg(TopKW + pair) * (__ldg(Amax2 + exp_id) / p.outer_denom) * TENSA_NVFP4_MARLIN_BIAS_SCALE;
        const float v0 = (acc0 + sRed[0][gid] + sRed[1][gid] + sRed[2][gid]) * rw;
        const float v1 = (acc1 + sRed[0][gid + 8u] + sRed[1][gid + 8u] + sRed[2][gid + 8u]) * rw;
        float* dst = OutF32 + static_cast<ulong>(tok) * p.hidden_dim + (n_tile << 4);
        if (v0 != 0.0f) tensa_red_add_f32(dst + gid, v0);
        if (v1 != 0.0f) tensa_red_add_f32(dst + gid + 8u, v1);
    }
}

// Unified 1x8-warp (256-thread) pure `cp.async` BF16 Marlin NVFP4 Grouped CSR MoE TC:
//   - BM=8,  BN=128, BK=128 (4-stage cp.async, 44.0 KiB SMEM = 3 CTAs/SM, vLLM `m_block_size_8`
//     `mma_trans`: 2x fewer MMAs, 2x less sA reads, 4 acc regs, 6 K64 tiles in flight/warp!)
//   - BM=64, BN=128, BK=64  (3-stage cp.async, 38.0 KiB SMEM = 4 CTAs/SM, 32 acc regs = 0 spills,
//     per-N8 interleaved dequant+MMA + SM80 zero-XU bit-exact PRMT BF16!)
template <uint BM, bool IS_DOWN, bool ATOMIC_OUT>
__device__ __forceinline__ void nvfp4_moe_marlin_csr_tc_impl(
    const bf16_t* Act,
    const uchar* Wm,
    const uchar* WSm,
    const float* Amax,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    bf16_t* OutBf16,
    float* OutF32,
    Relu2MoeParams p,
    uint3 tgid
) {
    constexpr uint BN = 128u;
    constexpr bool M8 = (BM == 8u);
    constexpr uint STAGES = M8 ? 4u : 3u;
    constexpr uint W_SUB = M8 ? 2u : 1u;
    constexpr uint A_HALVES = M8 ? 4u : 2u;

    const uint simt_cnt = TileCount[0];
    const uint nax_cnt = TileCount[1];
    const uint out_dim = IS_DOWN ? p.hidden_dim : p.inter_dim;
    const uint k_dim = IS_DOWN ? p.inter_dim : p.hidden_dim;
    const uint num_k64 = k_dim >> 6;
    const uint num_k = M8 ? ((num_k64 + 1u) >> 1) : num_k64;
    const uint total_n16 = out_dim >> 4;
    if (nax_cnt == 0u || num_k == 0u) return;

    const uint num_n_tiles = (out_dim + BN - 1u) / BN;
    const uint total_work = nax_cnt * num_n_tiles;
    const uint grid_stride = (gridDim.x > 0u) ? gridDim.x : 1u;

    const uint tid = thread_index_in_threadgroup();
    const uint wn = tid >> 5;           // 0..7 -> 1x8 warps (256 thr), 1 N16 tile per warp!
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    const bool a_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(Act) & 15u) == 0u);
    const bool aligned_bf16 = !IS_DOWN && ((out_dim & 1u) == 0u) && ((reinterpret_cast<size_t>(OutBf16) & 3u) == 0u);

    __shared__ uint tg_pairs[BM];
    __shared__ float tg_rw[BM];
    // Pure cp.async SMEM: 44.0 KiB (BM=8, 4-stage) or 38.0 KiB (BM=64, 3-stage) < 48 KiB limit!
    __shared__ uint4 sA[STAGES][A_HALVES][BM * 4u];
    __shared__ uint4 sW[STAGES][8][W_SUB][32];
    __shared__ uint2 sWS[STAGES][8][W_SUB][8];

    for (uint work = tgid.x; work < total_work; work += grid_stride) {
        const uint tile_idx = work / num_n_tiles;
        const uint n_tile = work - tile_idx * num_n_tiles;
        const uint out_base = n_tile * BN;

        const MlxMoeTile tile = Tiles[simt_cnt + tile_idx];
        const uint exp_id = tile.exp_id;
        const uint cnt = (tile.cnt < BM) ? tile.cnt : BM;
        if (cnt == 0u) continue;
        const float outer_scale = (__ldg(Amax + exp_id) / p.outer_denom) * TENSA_NVFP4_MARLIN_BIAS_SCALE;

        if (tid < cnt) {
            const uint pr = SortedPairs[tile.start + tid];
            tg_pairs[tid] = pr;
            if constexpr (IS_DOWN) {
                tg_rw[tid] = __ldg(TopKW + pr) * outer_scale;
            }
        }
        __syncthreads();

        const uint nt0 = (out_base >> 4) + wn;
        const bool nt0_ok = (nt0 < total_n16);
        const ulong e_base = static_cast<ulong>(exp_id) * total_n16;
        const uint4* w0_base = reinterpret_cast<const uint4*>(Wm)
            + ((nt0_ok ? (e_base + nt0) : 0ull) * num_k64) * 32ull;
        const uint2* s0_base = reinterpret_cast<const uint2*>(WSm)
            + ((nt0_ok ? (e_base + nt0) : 0ull) * num_k64) * 8ull;

        if constexpr (M8) {
            // ---- 4-stage cp.async BM=8, BN=128, BK=128 `mma_trans` (exact vLLM small-batch) ----
            float c8[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint ar = tid >> 4;          // 0..7 for tid < 128
            const uint ac16 = tid & 15u;       // 0..15 -> 16 thr/row x 16B = 256B full K128!
            const uint a_kh = ac16 >> 2;       // 0..3
            const uint a_c4 = ac16 & 3u;       // 0..3
            const uint a_off = ac16 << 3;      // 0..120
            const uint sw_a = tensa_swizzle_c4(ar, a_c4);
            const bool a_loader = (tid < 128u);
            const bool a_ok = a_loader && (ar < cnt);
            const ulong act_r = a_ok
                ? (IS_DOWN ? static_cast<ulong>(tg_pairs[ar]) : static_cast<ulong>(tg_pairs[ar] / p.top_k))
                : 0ull;
            const bf16_t* a_ptr = Act + act_r * static_cast<ulong>(k_dim);

            auto load_stage8 = [&](uint kt, uint st) {
                if (a_loader) {
                    const uint k0 = kt * 128u + a_off;
                    const bool k_ok = (k0 + 8u <= k_dim);
                    const uint safe_k = k_ok ? k0 : 0u;
                    if (a_vec) {
                        tensa_cp_async_16_z(&sA[st][a_kh][sw_a], a_ptr + safe_k, a_ok && k_ok);
                    } else if (a_ok && k_ok) {
                        ushort t[8];
#pragma unroll
                        for (uint j = 0u; j < 8u; ++j) t[j] = __ldg(a_ptr + k0 + j);
                        sA[st][a_kh][sw_a] = *reinterpret_cast<const uint4*>(t);
                    } else {
                        sA[st][a_kh][sw_a] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                const uint kw0 = kt << 1;
                const bool w0_ok = nt0_ok && (kw0 < num_k64);
                const bool w1_ok = nt0_ok && (kw0 + 1u < num_k64);
                const ulong skw0 = w0_ok ? static_cast<ulong>(kw0) : 0ull;
                const ulong skw1 = w1_ok ? static_cast<ulong>(kw0 + 1u) : 0ull;
                tensa_cp_async_16_z(&sW[st][wn][0][lane], w0_base + skw0 * 32ull + lane, w0_ok);
                tensa_cp_async_16_z(&sW[st][wn][1][lane], w0_base + skw1 * 32ull + lane, w1_ok);
                if (tid4 == 0u) {
                    tensa_cp_async_8_z(&sWS[st][wn][0][gid], s0_base + skw0 * 8ull + gid, w0_ok);
                    tensa_cp_async_8_z(&sWS[st][wn][1][gid], s0_base + skw1 * 8ull + gid, w1_ok);
                }
            };

            load_stage8(0u, 0u);
            tensa_cp_async_commit();
            if (num_k > 1u) load_stage8(1u, 1u);
            tensa_cp_async_commit();
            if (num_k > 2u) load_stage8(2u, 2u);
            tensa_cp_async_commit();
            tensa_cp_async_wait<2>();
            __syncthreads();

            uint st = 0u;
            for (uint kt = 0u; kt < num_k; ++kt) {
                const uint st3 = (st + 3u) & 3u;
                if (kt + 3u < num_k) load_stage8(kt + 3u, st3);
                tensa_cp_async_commit();

                if (nt0_ok) {
                    tensa_nvfp4_marlin_mma_k64_n16_m8_trans_bf16(
                        sA[st][0], sA[st][1], sW[st][wn][0][lane], sWS[st][wn][0][gid], lane, c8
                    );
                    if ((kt << 1) + 1u < num_k64) {
                        tensa_nvfp4_marlin_mma_k64_n16_m8_trans_bf16(
                            sA[st][2], sA[st][3], sW[st][wn][1][lane], sWS[st][wn][1][gid], lane, c8
                        );
                    }
                }
                tensa_cp_async_wait<2>();
                __syncthreads();
                st = (st + 1u) & 3u;
            }
            tensa_cp_async_wait<0>();

            if (nt0_ok) {
                const uint col0 = (nt0 << 4) + gid;
                const uint col1 = col0 + 8u;
                const uint m0 = tid4 << 1;
                const uint m1 = m0 + 1u;
                auto store_m = [&](uint mr, float v0_raw, float v1_raw) {
                    if (mr >= cnt) return;
                    const uint pr = tg_pairs[mr];
                    if constexpr (IS_DOWN) {
                        const float rw = tg_rw[mr];
                        const float v0 = v0_raw * rw, v1 = v1_raw * rw;
                        const ulong row_o = ATOMIC_OUT ? static_cast<ulong>(pr / p.top_k) : static_cast<ulong>(pr);
                        if constexpr (ATOMIC_OUT) {
                            if (col0 < out_dim && v0 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + col0, v0);
                            if (col1 < out_dim && v1 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + col1, v1);
                        } else {
                            if (col0 < out_dim) OutF32[row_o * out_dim + col0] = v0;
                            if (col1 < out_dim) OutF32[row_o * out_dim + col1] = v1;
                        }
                    } else {
                        if (col0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + col0] = f32_to_bf16(relu2_f32_scalar(v0_raw * outer_scale));
                        if (col1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + col1] = f32_to_bf16(relu2_f32_scalar(v1_raw * outer_scale));
                    }
                };
                store_m(m0, c8[0], c8[2]);
                store_m(m1, c8[1], c8[3]);
            }
            __syncthreads();
            continue;
        } else {
            // ---- Zero-spill 1x8-warp (256-thr) pure 3-stage cp.async BF16 BM=64, BN=128, BK=64 ----
            float c[4][2][4];
#pragma unroll
            for (uint mi = 0u; mi < 4u; ++mi) {
#pragma unroll
                for (uint ni = 0u; ni < 2u; ++ni) {
                    c[mi][ni][0] = 0.0f; c[mi][ni][1] = 0.0f; c[mi][ni][2] = 0.0f; c[mi][ni][3] = 0.0f;
                }
            }
            const uint ar_base = tid >> 3;      // 0..31
            const uint ac8 = tid & 7u;          // 0..7
            const uint a_kh = ac8 >> 2;
            const uint a_c4 = ac8 & 3u;
            const uint a_off = ac8 << 3;

            uint sw_a[2];
            bool a_ok[2];
            const bf16_t* a_ptr[2];
#pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const uint ar = ar_base + (i << 5);
                sw_a[i] = tensa_swizzle_c4(ar, a_c4);
                a_ok[i] = (ar < cnt);
                const ulong act_r = a_ok[i]
                    ? (IS_DOWN ? static_cast<ulong>(tg_pairs[ar]) : static_cast<ulong>(tg_pairs[ar] / p.top_k))
                    : 0ull;
                a_ptr[i] = Act + act_r * static_cast<ulong>(k_dim);
            }
            auto load_stage64 = [&](uint kt, uint st) {
                const uint k0 = kt * 64u + a_off;
#pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    if (a_vec) {
                        tensa_cp_async_16_z(&sA[st][a_kh][sw_a[i]], a_ptr[i] + k0, a_ok[i]);
                    } else if (a_ok[i]) {
                        ushort t[8];
#pragma unroll
                        for (uint j = 0u; j < 8u; ++j) t[j] = __ldg(a_ptr[i] + k0 + j);
                        sA[st][a_kh][sw_a[i]] = *reinterpret_cast<const uint4*>(t);
                    } else {
                        sA[st][a_kh][sw_a[i]] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                const ulong kt_w = static_cast<ulong>(kt) * 32ull + lane;
                tensa_cp_async_16_z(&sW[st][wn][0][lane], w0_base + kt_w, nt0_ok);
                if (tid4 == 0u) {
                    tensa_cp_async_8_z(&sWS[st][wn][0][gid], s0_base + static_cast<ulong>(kt) * 8ull + gid, nt0_ok);
                }
            };

            load_stage64(0u, 0u);
            tensa_cp_async_commit();
            if (num_k > 1u) load_stage64(1u, 1u);
            tensa_cp_async_commit();
            tensa_cp_async_wait<1>();
            __syncthreads();

            uint st = 0u;
            for (uint kt = 0u; kt < num_k; ++kt) {
                const uint st2 = (st == 0u) ? 2u : (st - 1u);
                if (kt + 2u < num_k) load_stage64(kt + 2u, st2);
                tensa_cp_async_commit();

                if (nt0_ok) {
                    tensa_nvfp4_marlin_mma_k64_n16_bf16<4u>(
                        sA[st][0], sA[st][1], sW[st][wn][0][lane], sWS[st][wn][0][gid], 0u, lane, c
                    );
                }
                tensa_cp_async_wait<1>();
                __syncthreads();
                st = (st == 2u) ? 0u : (st + 1u);
            }
            tensa_cp_async_wait<0>();

            if (nt0_ok) {
                const uint n_base_col = nt0 << 4;
#pragma unroll
                for (uint mi = 0u; mi < 4u; ++mi) {
                    const uint r0 = mi * 16u + gid;
                    const uint r1 = r0 + 8u;
#pragma unroll
                    for (uint ni = 0u; ni < 2u; ++ni) {
                        const uint col_c0 = n_base_col + ni * 8u + tid4 * 2u;
                        const uint col_c1 = col_c0 + 1u;
                        if (r0 < cnt) {
                            const uint pr = tg_pairs[r0];
                            if constexpr (IS_DOWN) {
                                const float rw = tg_rw[r0];
                                const float v0 = c[mi][ni][0] * rw, v1 = c[mi][ni][1] * rw;
                                const ulong row_o = ATOMIC_OUT ? static_cast<ulong>(pr / p.top_k) : static_cast<ulong>(pr);
                                if constexpr (ATOMIC_OUT) {
                                    if (col_c0 < out_dim && v0 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + col_c0, v0);
                                    if (col_c1 < out_dim && v1 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + col_c1, v1);
                                } else {
                                    if (col_c0 < out_dim) OutF32[row_o * out_dim + col_c0] = v0;
                                    if (col_c1 < out_dim) OutF32[row_o * out_dim + col_c1] = v1;
                                }
                            } else {
                                const float rv0 = relu2_f32_scalar(c[mi][ni][0] * outer_scale);
                                const float rv1 = relu2_f32_scalar(c[mi][ni][1] * outer_scale);
                                if (aligned_bf16 && col_c1 < out_dim) {
                                    *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(pr) * out_dim + col_c0) = tensa_f32x2_to_bf16x2(rv0, rv1);
                                } else {
                                    if (col_c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + col_c0] = f32_to_bf16(rv0);
                                    if (col_c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + col_c1] = f32_to_bf16(rv1);
                                }
                            }
                        }
                        if (r1 < cnt) {
                            const uint pr = tg_pairs[r1];
                            if constexpr (IS_DOWN) {
                                const float rw = tg_rw[r1];
                                const float v0 = c[mi][ni][2] * rw, v1 = c[mi][ni][3] * rw;
                                const ulong row_o = ATOMIC_OUT ? static_cast<ulong>(pr / p.top_k) : static_cast<ulong>(pr);
                                if constexpr (ATOMIC_OUT) {
                                    if (col_c0 < out_dim && v0 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + col_c0, v0);
                                    if (col_c1 < out_dim && v1 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + col_c1, v1);
                                } else {
                                    if (col_c0 < out_dim) OutF32[row_o * out_dim + col_c0] = v0;
                                    if (col_c1 < out_dim) OutF32[row_o * out_dim + col_c1] = v1;
                                }
                            } else {
                                const float rv0 = relu2_f32_scalar(c[mi][ni][2] * outer_scale);
                                const float rv1 = relu2_f32_scalar(c[mi][ni][3] * outer_scale);
                                if (aligned_bf16 && col_c1 < out_dim) {
                                    *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(pr) * out_dim + col_c0) = tensa_f32x2_to_bf16x2(rv0, rv1);
                                } else {
                                    if (col_c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + col_c0] = f32_to_bf16(rv0);
                                    if (col_c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + col_c1] = f32_to_bf16(rv1);
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_moe_marlin_up_relu2_csr_8x128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uchar* W1m, const uchar* WS1m, const float* Amax1,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    bf16_t* Inter, Relu2MoeParams p
) {
    nvfp4_moe_marlin_csr_tc_impl<8u, false, false>(
        X, W1m, WS1m, Amax1, Tiles, SortedPairs, TileCount, nullptr, Inter, nullptr, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_moe_marlin_down_csr_8x128_atomic_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter, const uchar* W2m, const uchar* WS2m, const float* Amax2,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    const float* TopKW, float* OutF32, Relu2MoeParams p
) {
    nvfp4_moe_marlin_csr_tc_impl<8u, true, true>(
        Inter, W2m, WS2m, Amax2, Tiles, SortedPairs, TileCount, TopKW, nullptr, OutF32, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_moe_marlin_up_relu2_csr_64x128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uchar* W1m, const uchar* WS1m, const float* Amax1,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    bf16_t* Inter, Relu2MoeParams p
) {
    nvfp4_moe_marlin_csr_tc_impl<64u, false, false>(
        X, W1m, WS1m, Amax1, Tiles, SortedPairs, TileCount, nullptr, Inter, nullptr, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_moe_marlin_down_csr_64x128_atomic_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter, const uchar* W2m, const uchar* WS2m, const float* Amax2,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    const float* TopKW, float* OutF32, Relu2MoeParams p
) {
    nvfp4_moe_marlin_csr_tc_impl<64u, true, true>(
        Inter, W2m, WS2m, Amax2, Tiles, SortedPairs, TileCount, TopKW, nullptr, OutF32, p,
        threadgroup_position_in_grid()
    );
}
#endif  // __CUDA_ARCH__ >= 800

// ============================================================================
// 7. Blackwell SM120a Native Hardware Block-Scaled FP4 (W4A4) Grouped CSR MoE:
//    32x64x64 tile (4 warps = 128 threads, 7 KiB SMEM, ZERO weight dequant!).
//    Uses ModelOpt per-expert `InScale[exp_id]` for exact activation quantization.
// ============================================================================
#if defined(TENSA_CUDA_SM120A) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ uint moe_w4a4_swizzle_c2(uint r, uint c2) {
    return (r << 1) | (c2 ^ ((r >> 2) & 1u));
}
#endif

// ============================================================================
// 8. Pre-Quantized Activation SM120a W4A4 Grouped CSR MoE:
//    Quantizes BF16 activation rows ONCE per MoE pass into packed E2M1 + UE4M3
//    + dynamic per-row scale (`nvfp4_quant_rows_bf16`, < 10us), eliminating
//    29x/42x redundant activation quantization inside every N-tile CTA and
//    running pure 3-stage `cp.async` + `mma.m16n8k64.nvfp4` for BOTH A and B!
// ============================================================================
struct Nvfp4QuantRowsParams {
    uint num_rows;
    uint k_dim;
    uint pad0;
    uint pad1;
};

#if defined(TENSA_CUDA_SM120A) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
TENSA_KERNEL_BOUNDS(128, 4) nvfp4_quant_rows_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Src,
    uchar* OutPk,
    uchar* OutSf,
    float* OutRowScale,
    Nvfp4QuantRowsParams p
) {
    const uint r = threadgroup_position_in_grid().x;
    if (r >= p.num_rows) return;
    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint k_dim = p.k_dim;
    const bf16_t* row = Src + static_cast<ulong>(r) * k_dim;

    float local_amax = 0.0f;
    const bool vec8 = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(row) & 15u) == 0u);
    if (vec8) {
        const uint k8 = k_dim >> 3;
        const uint4* r4 = reinterpret_cast<const uint4*>(row);
        for (uint i = tid; i < k8; i += 128u) {
            const uint4 v = __ldg(r4 + i);
            float m0 = fmaxf(fabsf(bf16_to_f32(v.x & 0xFFFFu)), fabsf(bf16_to_f32(v.x >> 16)));
            float m1 = fmaxf(fabsf(bf16_to_f32(v.y & 0xFFFFu)), fabsf(bf16_to_f32(v.y >> 16)));
            float m2 = fmaxf(fabsf(bf16_to_f32(v.z & 0xFFFFu)), fabsf(bf16_to_f32(v.z >> 16)));
            float m3 = fmaxf(fabsf(bf16_to_f32(v.w & 0xFFFFu)), fabsf(bf16_to_f32(v.w >> 16)));
            local_amax = fmaxf(local_amax, fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)));
        }
    } else {
        for (uint i = tid; i < k_dim; i += 128u) {
            local_amax = fmaxf(local_amax, fabsf(bf16_to_f32(__ldg(row + i))));
        }
    }
    local_amax = simd_max(local_amax);
    __shared__ float s_amax[4];
    if (lane == 0u) s_amax[warp_id] = local_amax;
    __syncthreads();
    const float row_amax = fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));
    const float row_scale = fmaxf(row_amax * (1.0f / (6.0f * 256.0f)), 1e-6f);
    const float inv_row_scale = 1.0f / row_scale;
    if (tid == 0u) OutRowScale[r] = row_scale;

    const uint num_pairs = k_dim >> 5;
    uint4* pk_dst = reinterpret_cast<uint4*>(OutPk + static_cast<ulong>(r) * (k_dim >> 1));
    ushort* sf_dst = reinterpret_cast<ushort*>(OutSf + static_cast<ulong>(r) * (k_dim >> 4));
    for (uint bp = tid; bp < num_pairs; bp += 128u) {
        const uint k0 = bp << 5;
        uint pk0, pk1, pk2, pk3;
        uchar sf0, sf1;
        tensa_quant_bf16x16_to_nvfp4(row + k0, inv_row_scale, pk0, pk1, sf0);
        tensa_quant_bf16x16_to_nvfp4(row + k0 + 16u, inv_row_scale, pk2, pk3, sf1);
        pk_dst[bp] = make_uint4(pk0, pk1, pk2, pk3);
        sf_dst[bp] = static_cast<ushort>(sf0) | (static_cast<ushort>(sf1) << 8);
    }
}
#endif

// High-throughput 64x128x64 SM120a Pre-Quantized W4A4 Grouped CSR MoE (8 warps = 256 threads,
// 3-stage cp.async, 21 KiB SMEM): 2x fewer weight HBM reads & 2x wider N-tile vs 32x64!
// Grid: (ceil(out_dim / 128), nax_tile_bound, 1), Block: (256, 1, 1).
// Vectorized float4 zeroing for L2-cached atomicAdd MoE down reduction (overlaps with tile build
// + activation quantization for zero extra barrier cost and 100% CUDA Graph compatibility).
TENSA_KERNEL_BOUNDS(256, 4) moe_zero_f32(
    TENSA_GRID_PARAM,
    float* Out,
    uint count
) {
    const uint tid = blockIdx.x * 256u + threadIdx.x;
    const uint q = tid << 2;
    if (q + 4u <= count) {
        *reinterpret_cast<float4*>(Out + q) = make_float4(0.f, 0.f, 0.f, 0.f);
    } else {
        for (uint i = q; i < count && i < q + 4u; ++i) {
            Out[i] = 0.f;
        }
    }
}

// High-throughput 64x128x128 (BK=128) SM120a Pre-Quantized W4A4 Grouped CSR MoE:
//   8 warps = 256 threads (2x4 warp layout), 2-stage cp.async pipeline (37.0 KiB SMEM -> 2 CTA/SM),
//   16x `m16n8k64` FP4 MMAs per barrier (2x K-depth vs BK=64), 64B coalesced A/B DMA, 32B full-sector
//   double-buffered scale caches, supports any `k_dim % 64 == 0` (including 1856 and 2688), packed
//   BF16 stores for Up, and optional L2-cached `atomicAdd` direct-to-OutF32 for Down (eliminating
//   `PartialOut` HBM roundtrip and `nvfp_moe_reduce_pairs_f32`).
#if defined(TENSA_CUDA_SM120A) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
template <bool IS_DOWN, bool ATOMIC_OUT, bool OUT_FP4 = false>
__device__ __forceinline__ void nvfp4_moe_grouped_w4a4_preq_64x128_tc_impl(
    const uchar* ActPk,
    const uchar* ActSf,
    const float* ActRowScale,
    const uchar* W,
    const uchar* WS,
    const float* Amax,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    bf16_t* OutBf16,
    float* OutF32,
    Relu2MoeParams p,
    uint3 tgid,
    const float* InScale2 = nullptr,
    uchar* OutPk = nullptr,
    uchar* OutSf = nullptr,
    float* OutRowScale = nullptr
) {
    const uint simt_cnt = TileCount[0];
    const uint nax_cnt = TileCount[1];
    if (tgid.y >= nax_cnt) return;

    const uint out_dim = IS_DOWN ? p.hidden_dim : p.inter_dim;
    const uint k_dim = IS_DOWN ? p.inter_dim : p.hidden_dim;
    const uint out_base = tgid.x * 128u;
    if (out_base >= out_dim) return;

    const MlxMoeTile tile = Tiles[simt_cnt + tgid.y];
    const uint exp_id = tile.exp_id;
    const uint cnt = (tile.cnt < 64u) ? tile.cnt : 64u;
    const float w_outer = __ldg(Amax + exp_id) / p.outer_denom;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const ulong packed_cols = static_cast<ulong>(k_dim >> 1);
    const ulong scale_cols = static_cast<ulong>(k_dim >> 4);

    __shared__ uint tg_pairs[64];
    __shared__ float tg_scale[64];
    if (tid < cnt) {
        const uint pr = SortedPairs[tile.start + tid];
        const ulong act_r = IS_DOWN ? static_cast<ulong>(pr) : static_cast<ulong>(pr / p.top_k);
        tg_pairs[tid] = pr;
        const float r_sc = __ldg(ActRowScale + act_r) * w_outer;
        tg_scale[tid] = IS_DOWN ? (__ldg(TopKW + pr) * r_sc) : r_sc;
        if (!IS_DOWN && OUT_FP4 && tgid.x == 0u) {
            const float is2 = (InScale2 != nullptr) ? __ldg(InScale2 + exp_id) : 1.0f;
            OutRowScale[pr] = (is2 > 0.0f) ? is2 : 1.0f;
        }
    }
    __syncthreads();

    constexpr uint BK = 128u;
    // 3-stage cp.async pipeline (sA 12 KiB + sB 24 KiB + 4-step double-buffered scales 6.4 KiB =
    // 43.8 KiB static SMEM -> 2 CTA/SM on SM120a!) with software-pipelined __ldg scale prefetch
    // overlapped 100% behind all 16 FP4 Tensor Core MMAs per K128 iteration!
    __shared__ uint4 sA[3][2][64u * 2u];
    __shared__ uint4 sB[3][2][128u * 2u];
    __shared__ uint sSA_blk[2][4][64u + 4u];
    __shared__ uint sSB_blk[2][4][128u + 4u];

    const uint warp_m_base = (warp_id >> 2) * 32u;
    const uint warp_n_base = (warp_id & 3u) * 32u;
    float acc[2][4][4] = {{{0.f}}};

    const uint num_k64 = k_dim >> 6;
    if (num_k64 == 0u) return;
    const uint num_k128 = (num_k64 + 1u) >> 1;

    // All 256 threads load A[64, 128]: 4 threads/row x 16B = 64B coalesced!
    const uint r64 = tid >> 2;  // 0..63
    const uint c4 = tid & 3u;   // 0..3
    const uint kh = c4 >> 1;    // 0 -> k 0..63, 1 -> k 64..127
    const uint c2 = c4 & 1u;    // 0..1
    const bool valid_a = (r64 < cnt);
    const ulong act_row = valid_a
        ? (IS_DOWN ? static_cast<ulong>(tg_pairs[r64]) : static_cast<ulong>(tg_pairs[r64] / p.top_k))
        : 0ull;
    const uchar* a_pk_base = ActPk + act_row * packed_cols;
    const uint sw_a = moe_w4a4_swizzle_c2(r64, c2);

    // All 256 threads load B[128, 128] in 2 x 64-row sweeps: 4 threads/row x 16B = 64B coalesced!
    const uint br0 = r64;
    const uint br1 = r64 + 64u;
    const bool valid_b0 = (out_base + br0 < out_dim);
    const bool valid_b1 = (out_base + br1 < out_dim);
    const ulong w_row0 = valid_b0 ? (static_cast<ulong>(exp_id) * out_dim + out_base + br0) : 0ull;
    const ulong w_row1 = valid_b1 ? (static_cast<ulong>(exp_id) * out_dim + out_base + br1) : 0ull;
    const uchar* w_base0 = W + w_row0 * packed_cols;
    const uchar* w_base1 = W + w_row1 * packed_cols;
    const uint sw_b0 = moe_w4a4_swizzle_c2(br0, c2);
    const uint sw_b1 = moe_w4a4_swizzle_c2(br1, c2);

    const bool a_aligned = ((reinterpret_cast<size_t>(ActPk) & 15u) == 0u) && ((packed_cols & 15ull) == 0ull);
    const bool w_aligned = ((reinterpret_cast<size_t>(W) & 15u) == 0u) && ((packed_cols & 15ull) == 0ull);

    // All 256 threads load 64 rows x 4 contiguous uints (16B coalesced) in 1 sweep per 64 rows!
    const uchar* as_row_sf = valid_a ? (ActSf + act_row * scale_cols) : nullptr;
    const uchar* ws_row_sf0 = valid_b0 ? (WS + w_row0 * scale_cols) : nullptr;
    const uchar* ws_row_sf1 = valid_b1 ? (WS + w_row1 * scale_cols) : nullptr;

    auto fetch_scales_regs = [&](uint kt128_base, uint& va, uint& vb0, uint& vb1) {
        const uint k64_idx = (kt128_base << 1) + c4;
        const bool k_ok = (k64_idx < num_k64);
        const ulong s_byte = static_cast<ulong>(k64_idx) << 2;
        va  = (k_ok && as_row_sf)  ? __ldg(reinterpret_cast<const uint*>(as_row_sf  + s_byte)) : 0u;
        vb0 = (k_ok && ws_row_sf0) ? __ldg(reinterpret_cast<const uint*>(ws_row_sf0 + s_byte)) : 0u;
        vb1 = (k_ok && ws_row_sf1) ? __ldg(reinterpret_cast<const uint*>(ws_row_sf1 + s_byte)) : 0u;
    };

    auto store_scales_smem = [&](uint blk_st, uint va, uint vb0, uint vb1) {
        sSA_blk[blk_st][c4][r64] = va;
        sSB_blk[blk_st][c4][br0] = vb0;
        sSB_blk[blk_st][c4][br1] = vb1;
    };

    auto load_stage = [&](uint kt128, uint st) {
        const uint k64_cur = (kt128 << 1) + kh;
        const bool k_ok = (k64_cur < num_k64);
        const uint byte_off = (kt128 * (BK >> 1)) + (c4 << 4);
        const bool a_ok = valid_a && k_ok;
        const bool b0_ok = valid_b0 && k_ok;
        const bool b1_ok = valid_b1 && k_ok;
        if (a_aligned) {
            tensa_cp_async_16_z(sA[st][kh] + sw_a, a_pk_base + (a_ok ? byte_off : 0u), a_ok);
        } else if (a_ok) {
            sA[st][kh][sw_a] = *reinterpret_cast<const uint4*>(a_pk_base + byte_off);
        } else {
            sA[st][kh][sw_a] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (w_aligned) {
            tensa_cp_async_16_z(sB[st][kh] + sw_b0, w_base0 + (b0_ok ? byte_off : 0u), b0_ok);
            tensa_cp_async_16_z(sB[st][kh] + sw_b1, w_base1 + (b1_ok ? byte_off : 0u), b1_ok);
        } else {
            sB[st][kh][sw_b0] = b0_ok ? *reinterpret_cast<const uint4*>(w_base0 + byte_off) : make_uint4(0u, 0u, 0u, 0u);
            sB[st][kh][sw_b1] = b1_ok ? *reinterpret_cast<const uint4*>(w_base1 + byte_off) : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    load_stage(0u, 0u);
    tensa_cp_async_commit();
    if (num_k128 > 1u) load_stage(1u, 1u);
    tensa_cp_async_commit();
    {
        uint va, vb0, vb1;
        fetch_scales_regs(0u, va, vb0, vb1);
        store_scales_smem(0u, va, vb0, vb1);
    }
    tensa_cp_async_wait<1>();
    __syncthreads();

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c2_off = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c2_off = mat & 1u;
    const uint sfa_row_off = (lane >> 2) + ((lane & 1u) << 3);
    const uint sfb_row_off = lane >> 2;

    uint st = 0u;
    for (uint kt = 0u; kt < num_k128; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        if (kt + 2u < num_k128) load_stage(kt + 2u, st2);
        tensa_cp_async_commit();

        const uint blk_st = (kt >> 1) & 1u;
        const uint blk_base = (kt & 1u) << 1;
        const bool do_pref_sf = ((kt & 1u) == 0u) && (kt + 2u < num_k128);
        uint p_va = 0u, p_vb0 = 0u, p_vb1 = 0u;
        if (do_pref_sf) {
            fetch_scales_regs(kt + 2u, p_va, p_vb0, p_vb1);
        }
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            uint a0[4], a1[4], bp0[4], bp1[4];
            tensa_ldmatrix_x4(a0, sA[st][ks] + moe_w4a4_swizzle_c2(warp_m_base + a_row_off, a_c2_off));
            tensa_ldmatrix_x4(a1, sA[st][ks] + moe_w4a4_swizzle_c2(warp_m_base + 16u + a_row_off, a_c2_off));
            tensa_ldmatrix_x4(bp0, sB[st][ks] + moe_w4a4_swizzle_c2(warp_n_base + b_row_off, b_c2_off));
            tensa_ldmatrix_x4(bp1, sB[st][ks] + moe_w4a4_swizzle_c2(warp_n_base + 16u + b_row_off, b_c2_off));
            const uint b0[2] = {bp0[0], bp0[1]};
            const uint b1[2] = {bp0[2], bp0[3]};
            const uint b2[2] = {bp1[0], bp1[1]};
            const uint b3[2] = {bp1[2], bp1[3]};
            const uint blk_c = blk_base | ks;
            const uint sfa0 = sSA_blk[blk_st][blk_c][warp_m_base + sfa_row_off];
            const uint sfa1 = sSA_blk[blk_st][blk_c][warp_m_base + 16u + sfa_row_off];
            const uint sfb0 = sSB_blk[blk_st][blk_c][warp_n_base + 0u + sfb_row_off];
            const uint sfb1 = sSB_blk[blk_st][blk_c][warp_n_base + 8u + sfb_row_off];
            const uint sfb2 = sSB_blk[blk_st][blk_c][warp_n_base + 16u + sfb_row_off];
            const uint sfb3 = sSB_blk[blk_st][blk_c][warp_n_base + 24u + sfb_row_off];

            tensa_mma_m16n8k64_nvfp4(acc[0][0], a0, b0, acc[0][0], sfa0, sfb0);
            tensa_mma_m16n8k64_nvfp4(acc[1][0], a1, b0, acc[1][0], sfa1, sfb0);
            tensa_mma_m16n8k64_nvfp4(acc[0][1], a0, b1, acc[0][1], sfa0, sfb1);
            tensa_mma_m16n8k64_nvfp4(acc[1][1], a1, b1, acc[1][1], sfa1, sfb1);
            tensa_mma_m16n8k64_nvfp4(acc[0][2], a0, b2, acc[0][2], sfa0, sfb2);
            tensa_mma_m16n8k64_nvfp4(acc[1][2], a1, b2, acc[1][2], sfa1, sfb2);
            tensa_mma_m16n8k64_nvfp4(acc[0][3], a0, b3, acc[0][3], sfa0, sfb3);
            tensa_mma_m16n8k64_nvfp4(acc[1][3], a1, b3, acc[1][3], sfa1, sfb3);
        }
        if (do_pref_sf) {
            store_scales_smem(blk_st ^ 1u, p_va, p_vb0, p_vb1);
        }
        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    if (!IS_DOWN && OUT_FP4) {
        const float is2 = (InScale2 != nullptr) ? __ldg(InScale2 + exp_id) : 1.0f;
        const float inv_in_sc2 = (is2 > 0.0f) ? (1.0f / is2) : 1.0f;
        const ulong out_pk_stride = static_cast<ulong>(out_dim >> 1);
        const ulong out_sf_stride = static_cast<ulong>(out_dim >> 4);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const uint r0 = warp_m_base + static_cast<uint>(mi) * 16u + gid;
            const uint r1 = r0 + 8u;
            const bool r0_ok = (r0 < cnt);
            const bool r1_ok = (r1 < cnt);
            const float sc0 = r0_ok ? tg_scale[r0] : 0.0f;
            const float sc1 = r1_ok ? tg_scale[r1] : 0.0f;
            const uint pr0 = r0_ok ? tg_pairs[r0] : 0u;
            const uint pr1 = r1_ok ? tg_pairs[r1] : 0u;
#pragma unroll
            for (int ng = 0; ng < 2; ++ng) {
                const uint c_blk = out_base + warp_n_base + static_cast<uint>(ng) * 16u;
                const int ni0 = ng * 2;
                const int ni1 = ni0 + 1;
                uint pk0, pk1;
                uchar sf;
                tensa_warp4_quant_16_to_nvfp4(
                    r0_ok ? relu2_f32_scalar(acc[mi][ni0][0] * sc0) : 0.0f,
                    r0_ok ? relu2_f32_scalar(acc[mi][ni0][1] * sc0) : 0.0f,
                    r0_ok ? relu2_f32_scalar(acc[mi][ni1][0] * sc0) : 0.0f,
                    r0_ok ? relu2_f32_scalar(acc[mi][ni1][1] * sc0) : 0.0f,
                    inv_in_sc2, pk0, pk1, sf
                );
                if (r0_ok && tid4 == 0u && c_blk + 16u <= out_dim) {
                    *reinterpret_cast<uint2*>(OutPk + static_cast<ulong>(pr0) * out_pk_stride + (c_blk >> 1)) = make_uint2(pk0, pk1);
                    OutSf[static_cast<ulong>(pr0) * out_sf_stride + (c_blk >> 4)] = sf;
                }
                tensa_warp4_quant_16_to_nvfp4(
                    r1_ok ? relu2_f32_scalar(acc[mi][ni0][2] * sc1) : 0.0f,
                    r1_ok ? relu2_f32_scalar(acc[mi][ni0][3] * sc1) : 0.0f,
                    r1_ok ? relu2_f32_scalar(acc[mi][ni1][2] * sc1) : 0.0f,
                    r1_ok ? relu2_f32_scalar(acc[mi][ni1][3] * sc1) : 0.0f,
                    inv_in_sc2, pk0, pk1, sf
                );
                if (r1_ok && tid4 == 0u && c_blk + 16u <= out_dim) {
                    *reinterpret_cast<uint2*>(OutPk + static_cast<ulong>(pr1) * out_pk_stride + (c_blk >> 1)) = make_uint2(pk0, pk1);
                    OutSf[static_cast<ulong>(pr1) * out_sf_stride + (c_blk >> 4)] = sf;
                }
            }
        }
        return;
    }
    const bool aligned_bf16 = !IS_DOWN && ((out_dim & 1u) == 0u) && ((reinterpret_cast<size_t>(OutBf16) & 3u) == 0u);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint r0 = warp_m_base + static_cast<uint>(mi) * 16u + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint c0 = out_base + warp_n_base + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint c1 = c0 + 1u;
            if (r0 < cnt) {
                const uint pr = tg_pairs[r0];
                const float sc = tg_scale[r0];
                if (IS_DOWN) {
                    const ulong row_o = ATOMIC_OUT ? static_cast<ulong>(pr / p.top_k) : static_cast<ulong>(pr);
                    if (ATOMIC_OUT) {
                        const float v0 = acc[mi][ni][0] * sc;
                        const float v1 = acc[mi][ni][1] * sc;
                        if (c0 < out_dim && v0 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c0, v0);
                        if (c1 < out_dim && v1 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c1, v1);
                    } else {
                        if (c0 < out_dim) OutF32[row_o * out_dim + c0] = acc[mi][ni][0] * sc;
                        if (c1 < out_dim) OutF32[row_o * out_dim + c1] = acc[mi][ni][1] * sc;
                    }
                } else {
                    const float v0 = relu2_f32_scalar(acc[mi][ni][0] * sc);
                    const float v1 = relu2_f32_scalar(acc[mi][ni][1] * sc);
                    if (aligned_bf16 && c1 < out_dim) {
                        *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(pr) * out_dim + c0) =
                            tensa_f32x2_to_bf16x2(v0, v1);
                    } else {
                        if (c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(v0);
                        if (c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(v1);
                    }
                }
            }
            if (r1 < cnt) {
                const uint pr = tg_pairs[r1];
                const float sc = tg_scale[r1];
                if (IS_DOWN) {
                    const ulong row_o = ATOMIC_OUT ? static_cast<ulong>(pr / p.top_k) : static_cast<ulong>(pr);
                    if (ATOMIC_OUT) {
                        const float v2 = acc[mi][ni][2] * sc;
                        const float v3 = acc[mi][ni][3] * sc;
                        if (c0 < out_dim && v2 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c0, v2);
                        if (c1 < out_dim && v3 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c1, v3);
                    } else {
                        if (c0 < out_dim) OutF32[row_o * out_dim + c0] = acc[mi][ni][2] * sc;
                        if (c1 < out_dim) OutF32[row_o * out_dim + c1] = acc[mi][ni][3] * sc;
                    }
                } else {
                    const float v0 = relu2_f32_scalar(acc[mi][ni][2] * sc);
                    const float v1 = relu2_f32_scalar(acc[mi][ni][3] * sc);
                    if (aligned_bf16 && c1 < out_dim) {
                        *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(pr) * out_dim + c0) =
                            tensa_f32x2_to_bf16x2(v0, v1);
                    } else {
                        if (c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(v0);
                        if (c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(v1);
                    }
                }
            }
        }
    }
}

// High-occupancy 16x32x128 SM120a Pre-Quantized W4A4 Grouped CSR MoE for batched decode (B=4/8/16)
// and warm/medium prefill (T=4..255):
//   4 warps = 128 threads (2N x 2K warp-split-K), 3-stage cp.async (14.5 KiB SMEM -> 6 CTA/SM),
//   eliminates SIMT ALU bottleneck on cnt=3..16 experts and 4x M-padding waste of 32x64!
template <bool IS_DOWN, bool ATOMIC_OUT, bool OUT_FP4 = false>
__device__ __forceinline__ void nvfp4_moe_grouped_w4a4_preq_16x32_tc_impl(
    const uchar* ActPk,
    const uchar* ActSf,
    const float* ActRowScale,
    const uchar* W,
    const uchar* WS,
    const float* Amax,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    bf16_t* OutBf16,
    float* OutF32,
    Relu2MoeParams p,
    uint3 tgid,
    const float* InScale2 = nullptr,
    uchar* OutPk = nullptr,
    uchar* OutSf = nullptr,
    float* OutRowScale = nullptr
) {
    const uint simt_cnt = TileCount[0];
    const uint nax_cnt = TileCount[1];
    if (tgid.y >= nax_cnt) return;

    const uint out_dim = IS_DOWN ? p.hidden_dim : p.inter_dim;
    const uint k_dim = IS_DOWN ? p.inter_dim : p.hidden_dim;
    const uint out_base = tgid.x * 32u;
    if (out_base >= out_dim) return;

    const MlxMoeTile tile = Tiles[simt_cnt + tgid.y];
    const uint exp_id = tile.exp_id;
    const uint cnt = (tile.cnt < 16u) ? tile.cnt : 16u;
    const float w_outer = __ldg(Amax + exp_id) / p.outer_denom;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wn = warp_id & 1u;  // 0 -> cols 0..15, 1 -> cols 16..31
    const uint wk = warp_id >> 1;  // 0 -> k 0..63,    1 -> k 64..127
    const ulong packed_cols = static_cast<ulong>(k_dim >> 1);
    const ulong scale_cols = static_cast<ulong>(k_dim >> 4);

    __shared__ uint tg_pairs[16];
    __shared__ float tg_scale[16];
    if (tid < cnt) {
        const uint pr = SortedPairs[tile.start + tid];
        const ulong act_r = IS_DOWN ? static_cast<ulong>(pr) : static_cast<ulong>(pr / p.top_k);
        tg_pairs[tid] = pr;
        const float r_sc = __ldg(ActRowScale + act_r) * w_outer;
        tg_scale[tid] = IS_DOWN ? (__ldg(TopKW + pr) * r_sc) : r_sc;
        if (!IS_DOWN && OUT_FP4 && tgid.x == 0u) {
            const float is2 = (InScale2 != nullptr) ? __ldg(InScale2 + exp_id) : 1.0f;
            OutRowScale[pr] = (is2 > 0.0f) ? is2 : 1.0f;
        }
    }
    __syncthreads();

    constexpr uint BM = 16u;
    constexpr uint BN = 32u;
    constexpr uint BK = 128u;
    __shared__ uint4 sA[3][2][BM * 2u];
    __shared__ uint4 sB[3][2][BN * 2u];
    __shared__ uint sSA_blk[2][8][BM + 4u];
    __shared__ uint sSB_blk[2][8][BN + 4u];
    __shared__ float sRed[BM * BN];

    float acc[2][4] = {{0.f}};

    const uint num_k64 = k_dim >> 6;
    if (num_k64 == 0u) return;
    const uint num_k128 = (num_k64 + 1u) >> 1;

    // All 128 threads load B[32, 128]: 4 threads/row x 16B = 64B coalesced!
    const uint br = tid >> 2;  // 0..31
    const uint bc4 = tid & 3u;
    const uint b_kh = bc4 >> 1;
    const uint b_c2 = bc4 & 1u;
    const bool valid_b = (out_base + br < out_dim);
    const ulong w_row_idx = valid_b ? (static_cast<ulong>(exp_id) * out_dim + out_base + br) : 0ull;
    const uchar* w_base = W + w_row_idx * packed_cols;
    const uint sw_b = moe_w4a4_swizzle_c2(br, b_c2);

    // Threads 0..63 load A[16, 128]: 4 threads/row x 16B = 64B coalesced!
    const uint ar = tid >> 2;  // 0..15 for tid < 64
    const uint ac4 = tid & 3u;
    const uint a_kh = ac4 >> 1;
    const uint a_c2 = ac4 & 1u;
    const bool valid_a = (tid < 64u) && (ar < cnt);
    const ulong act_row = valid_a
        ? (IS_DOWN ? static_cast<ulong>(tg_pairs[ar]) : static_cast<ulong>(tg_pairs[ar] / p.top_k))
        : 0ull;
    const uchar* a_pk_base = ActPk + act_row * packed_cols;
    const uint sw_a = moe_w4a4_swizzle_c2(ar, a_c2);

    const bool a_aligned = ((reinterpret_cast<size_t>(ActPk) & 15u) == 0u) && ((packed_cols & 15ull) == 0ull);
    const bool w_aligned = ((reinterpret_cast<size_t>(W) & 15u) == 0u) && ((packed_cols & 15ull) == 0ull);

    // All 128 threads load 16 rows x 8 contiguous uints (32B full sector) per sweep!
    const uint sf_c8 = tid & 7u;
    const uint sf_r16 = tid >> 3;  // 0..15

    auto refill_scales = [&](uint kt128_base, uint blk_st) {
        const uint k64_idx = (kt128_base << 1) + sf_c8;
        const bool k_ok = (k64_idx < num_k64);
        const ulong s_byte = static_cast<ulong>(k64_idx) << 2;
        uint va = 0u;
        if (k_ok && (sf_r16 < cnt)) {
            const uint pr = tg_pairs[sf_r16];
            const ulong act_r = IS_DOWN ? static_cast<ulong>(pr) : static_cast<ulong>(pr / p.top_k);
            va = __ldg(reinterpret_cast<const uint*>(ActSf + act_r * scale_cols + s_byte));
        }
        sSA_blk[blk_st][sf_c8][sf_r16] = va;
#pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            const uint r = sf_r16 + it * 16u;
            uint vb = 0u;
            if (k_ok && (out_base + r < out_dim)) {
                const ulong ri = static_cast<ulong>(exp_id) * out_dim + out_base + r;
                vb = __ldg(reinterpret_cast<const uint*>(WS + ri * scale_cols + s_byte));
            }
            sSB_blk[blk_st][sf_c8][r] = vb;
        }
    };

    auto load_stage = [&](uint kt128, uint st) {
        const uint b_k64 = (kt128 << 1) + b_kh;
        const bool bk_ok = valid_b && (b_k64 < num_k64);
        const uint b_byte_off = (kt128 * (BK >> 1)) + (bc4 << 4);
        if (w_aligned) {
            tensa_cp_async_16_z(sB[st][b_kh] + sw_b, w_base + (bk_ok ? b_byte_off : 0u), bk_ok);
        } else if (bk_ok) {
            sB[st][b_kh][sw_b] = *reinterpret_cast<const uint4*>(w_base + b_byte_off);
        } else {
            sB[st][b_kh][sw_b] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64u) {
            const uint a_k64 = (kt128 << 1) + a_kh;
            const bool ak_ok = valid_a && (a_k64 < num_k64);
            const uint a_byte_off = (kt128 * (BK >> 1)) + (ac4 << 4);
            if (a_aligned) {
                tensa_cp_async_16_z(sA[st][a_kh] + sw_a, a_pk_base + (ak_ok ? a_byte_off : 0u), ak_ok);
            } else if (ak_ok) {
                sA[st][a_kh][sw_a] = *reinterpret_cast<const uint4*>(a_pk_base + a_byte_off);
            } else {
                sA[st][a_kh][sw_a] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if ((kt128 & 3u) == 0u) {
            refill_scales(kt128, (kt128 >> 2) & 1u);
        }
    };

    load_stage(0u, 0u);
    tensa_cp_async_commit();
    if (num_k128 > 1u) load_stage(1u, 1u);
    tensa_cp_async_commit();
    tensa_cp_async_wait<1>();
    __syncthreads();

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c2_off = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c2_off = mat & 1u;
    const uint sfa_row_off = (lane >> 2) + ((lane & 1u) << 3);
    const uint sfb_row_off = lane >> 2;
    const uint wn_base = wn * 16u;

    uint st = 0u;
    for (uint kt = 0u; kt < num_k128; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        if (kt + 2u < num_k128) load_stage(kt + 2u, st2);
        tensa_cp_async_commit();

        uint a0[4], bp[4];
        tensa_ldmatrix_x4(a0, sA[st][wk] + moe_w4a4_swizzle_c2(a_row_off, a_c2_off));
        tensa_ldmatrix_x4(bp, sB[st][wk] + moe_w4a4_swizzle_c2(wn_base + b_row_off, b_c2_off));
        const uint b0[2] = {bp[0], bp[1]};
        const uint b1[2] = {bp[2], bp[3]};
        const uint blk_st = (kt >> 2) & 1u;
        const uint blk_c = ((kt & 3u) << 1) | wk;
        const uint sfa0 = sSA_blk[blk_st][blk_c][sfa_row_off];
        const uint sfb0 = sSB_blk[blk_st][blk_c][wn_base + sfb_row_off];
        const uint sfb1 = sSB_blk[blk_st][blk_c][wn_base + 8u + sfb_row_off];
        tensa_mma_m16n8k64_nvfp4(acc[0], a0, b0, acc[0], sfa0, sfb0);
        tensa_mma_m16n8k64_nvfp4(acc[1], a0, b1, acc[1], sfa0, sfb1);

        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    if (wk == 1u) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint lc0 = wn_base + static_cast<uint>(ni) * 8u + tid4 * 2u;
            sRed[gid * BN + lc0] = acc[ni][0];
            sRed[gid * BN + lc0 + 1u] = acc[ni][1];
            sRed[(gid + 8u) * BN + lc0] = acc[ni][2];
            sRed[(gid + 8u) * BN + lc0 + 1u] = acc[ni][3];
        }
    }
    __syncthreads();

    if (wk == 0u) {
        const uint r0 = gid;
        const uint r1 = gid + 8u;
        if (!IS_DOWN && OUT_FP4) {
            const float is2 = (InScale2 != nullptr) ? __ldg(InScale2 + exp_id) : 1.0f;
            const float inv_in_sc2 = (is2 > 0.0f) ? (1.0f / is2) : 1.0f;
            const ulong out_pk_stride = static_cast<ulong>(out_dim >> 1);
            const ulong out_sf_stride = static_cast<ulong>(out_dim >> 4);
            const uint c_blk = out_base + wn_base;
            const uint lc0 = wn_base + tid4 * 2u;
            const uint lc1 = lc0 + 8u;
            const bool r0_ok = (r0 < cnt);
            const bool r1_ok = (r1 < cnt);
            const float sc0 = r0_ok ? tg_scale[r0] : 0.0f;
            const float sc1 = r1_ok ? tg_scale[r1] : 0.0f;
            uint pk0, pk1;
            uchar sf;
            tensa_warp4_quant_16_to_nvfp4(
                r0_ok ? relu2_f32_scalar((acc[0][0] + sRed[gid * BN + lc0]) * sc0) : 0.0f,
                r0_ok ? relu2_f32_scalar((acc[0][1] + sRed[gid * BN + lc0 + 1u]) * sc0) : 0.0f,
                r0_ok ? relu2_f32_scalar((acc[1][0] + sRed[gid * BN + lc1]) * sc0) : 0.0f,
                r0_ok ? relu2_f32_scalar((acc[1][1] + sRed[gid * BN + lc1 + 1u]) * sc0) : 0.0f,
                inv_in_sc2, pk0, pk1, sf
            );
            if (r0_ok && tid4 == 0u && c_blk + 16u <= out_dim) {
                const uint pr0 = tg_pairs[r0];
                *reinterpret_cast<uint2*>(OutPk + static_cast<ulong>(pr0) * out_pk_stride + (c_blk >> 1)) = make_uint2(pk0, pk1);
                OutSf[static_cast<ulong>(pr0) * out_sf_stride + (c_blk >> 4)] = sf;
            }
            tensa_warp4_quant_16_to_nvfp4(
                r1_ok ? relu2_f32_scalar((acc[0][2] + sRed[(gid + 8u) * BN + lc0]) * sc1) : 0.0f,
                r1_ok ? relu2_f32_scalar((acc[0][3] + sRed[(gid + 8u) * BN + lc0 + 1u]) * sc1) : 0.0f,
                r1_ok ? relu2_f32_scalar((acc[1][2] + sRed[(gid + 8u) * BN + lc1]) * sc1) : 0.0f,
                r1_ok ? relu2_f32_scalar((acc[1][3] + sRed[(gid + 8u) * BN + lc1 + 1u]) * sc1) : 0.0f,
                inv_in_sc2, pk0, pk1, sf
            );
            if (r1_ok && tid4 == 0u && c_blk + 16u <= out_dim) {
                const uint pr1 = tg_pairs[r1];
                *reinterpret_cast<uint2*>(OutPk + static_cast<ulong>(pr1) * out_pk_stride + (c_blk >> 1)) = make_uint2(pk0, pk1);
                OutSf[static_cast<ulong>(pr1) * out_sf_stride + (c_blk >> 4)] = sf;
            }
            return;
        }
        const bool aligned_bf16 = !IS_DOWN && ((out_dim & 1u) == 0u) && ((reinterpret_cast<size_t>(OutBf16) & 3u) == 0u);
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint lc0 = wn_base + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint c0 = out_base + lc0;
            const uint c1 = c0 + 1u;
            if (r0 < cnt) {
                const uint pr = tg_pairs[r0];
                const float sc = tg_scale[r0];
                const float v0 = (acc[ni][0] + sRed[gid * BN + lc0]) * sc;
                const float v1 = (acc[ni][1] + sRed[gid * BN + lc0 + 1u]) * sc;
                if (IS_DOWN) {
                    const ulong row_o = ATOMIC_OUT ? static_cast<ulong>(pr / p.top_k) : static_cast<ulong>(pr);
                    if (ATOMIC_OUT) {
                        if (c0 < out_dim && v0 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c0, v0);
                        if (c1 < out_dim && v1 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c1, v1);
                    } else {
                        if (c0 < out_dim) OutF32[row_o * out_dim + c0] = v0;
                        if (c1 < out_dim) OutF32[row_o * out_dim + c1] = v1;
                    }
                } else {
                    const float rv0 = relu2_f32_scalar(v0);
                    const float rv1 = relu2_f32_scalar(v1);
                    if (aligned_bf16 && c1 < out_dim) {
                        *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(pr) * out_dim + c0) =
                            tensa_f32x2_to_bf16x2(rv0, rv1);
                    } else {
                        if (c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(rv0);
                        if (c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(rv1);
                    }
                }
            }
            if (r1 < cnt) {
                const uint pr = tg_pairs[r1];
                const float sc = tg_scale[r1];
                const float v0 = (acc[ni][2] + sRed[(gid + 8u) * BN + lc0]) * sc;
                const float v1 = (acc[ni][3] + sRed[(gid + 8u) * BN + lc0 + 1u]) * sc;
                if (IS_DOWN) {
                    const ulong row_o = ATOMIC_OUT ? static_cast<ulong>(pr / p.top_k) : static_cast<ulong>(pr);
                    if (ATOMIC_OUT) {
                        if (c0 < out_dim && v0 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c0, v0);
                        if (c1 < out_dim && v1 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c1, v1);
                    } else {
                        if (c0 < out_dim) OutF32[row_o * out_dim + c0] = v0;
                        if (c1 < out_dim) OutF32[row_o * out_dim + c1] = v1;
                    }
                } else {
                    const float rv0 = relu2_f32_scalar(v0);
                    const float rv1 = relu2_f32_scalar(v1);
                    if (aligned_bf16 && c1 < out_dim) {
                        *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(pr) * out_dim + c0) =
                            tensa_f32x2_to_bf16x2(rv0, rv1);
                    } else {
                        if (c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(rv0);
                        if (c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(rv1);
                    }
                }
            }
        }
    }
}
TENSA_KERNEL_BOUNDS(256, 2) nvfp4_moe_up_relu2_csr_w4a4_preq_64x128_bf16(
    TENSA_GRID_PARAM,
    const uchar* XPk, const uchar* XSf, const float* XRowScale,
    const uchar* W1, const uchar* WS1, const float* Amax1,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    bf16_t* Inter, Relu2MoeParams p
) {
    nvfp4_moe_grouped_w4a4_preq_64x128_tc_impl<false, false>(
        XPk, XSf, XRowScale, W1, WS1, Amax1, Tiles, SortedPairs, TileCount,
        nullptr, Inter, nullptr, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_moe_down_csr_w4a4_preq_64x128_f32(
    TENSA_GRID_PARAM,
    const uchar* InterPk, const uchar* InterSf, const float* InterRowScale,
    const uchar* W2, const uchar* WS2, const float* Amax2,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    const float* TopKW, float* PartialOut, Relu2MoeParams p
) {
    nvfp4_moe_grouped_w4a4_preq_64x128_tc_impl<true, false>(
        InterPk, InterSf, InterRowScale, W2, WS2, Amax2, Tiles, SortedPairs, TileCount,
        TopKW, nullptr, PartialOut, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_moe_down_csr_w4a4_preq_64x128_atomic_f32(
    TENSA_GRID_PARAM,
    const uchar* InterPk, const uchar* InterSf, const float* InterRowScale,
    const uchar* W2, const uchar* WS2, const float* Amax2,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    const float* TopKW, float* OutF32, Relu2MoeParams p
) {
    nvfp4_moe_grouped_w4a4_preq_64x128_tc_impl<true, true>(
        InterPk, InterSf, InterRowScale, W2, WS2, Amax2, Tiles, SortedPairs, TileCount,
        TopKW, nullptr, OutF32, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_moe_up_relu2_csr_w4a4_preq_16x32_bf16(
    TENSA_GRID_PARAM,
    const uchar* XPk, const uchar* XSf, const float* XRowScale,
    const uchar* W1, const uchar* WS1, const float* Amax1,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    bf16_t* Inter, Relu2MoeParams p
) {
    nvfp4_moe_grouped_w4a4_preq_16x32_tc_impl<false, false>(
        XPk, XSf, XRowScale, W1, WS1, Amax1, Tiles, SortedPairs, TileCount,
        nullptr, Inter, nullptr, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_moe_down_csr_w4a4_preq_16x32_f32(
    TENSA_GRID_PARAM,
    const uchar* InterPk, const uchar* InterSf, const float* InterRowScale,
    const uchar* W2, const uchar* WS2, const float* Amax2,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    const float* TopKW, float* PartialOut, Relu2MoeParams p
) {
    nvfp4_moe_grouped_w4a4_preq_16x32_tc_impl<true, false>(
        InterPk, InterSf, InterRowScale, W2, WS2, Amax2, Tiles, SortedPairs, TileCount,
        TopKW, nullptr, PartialOut, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_moe_down_csr_w4a4_preq_16x32_atomic_f32(
    TENSA_GRID_PARAM,
    const uchar* InterPk, const uchar* InterSf, const float* InterRowScale,
    const uchar* W2, const uchar* WS2, const float* Amax2,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    const float* TopKW, float* OutF32, Relu2MoeParams p
) {
    nvfp4_moe_grouped_w4a4_preq_16x32_tc_impl<true, true>(
        InterPk, InterSf, InterRowScale, W2, WS2, Amax2, Tiles, SortedPairs, TileCount,
        TopKW, nullptr, OutF32, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_moe_up_relu2_fp4_csr_w4a4_preq_64x128(
    TENSA_GRID_PARAM,
    const uchar* XPk, const uchar* XSf, const float* XRowScale,
    const uchar* W1, const uchar* WS1, const float* Amax1, const float* InScale2,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    uchar* InterPk, uchar* InterSf, float* InterRowScale, Relu2MoeParams p
) {
    nvfp4_moe_grouped_w4a4_preq_64x128_tc_impl<false, false, true>(
        XPk, XSf, XRowScale, W1, WS1, Amax1, Tiles, SortedPairs, TileCount,
        nullptr, nullptr, nullptr, p, threadgroup_position_in_grid(),
        InScale2, InterPk, InterSf, InterRowScale
    );
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_moe_up_relu2_fp4_csr_w4a4_preq_16x32(
    TENSA_GRID_PARAM,
    const uchar* XPk, const uchar* XSf, const float* XRowScale,
    const uchar* W1, const uchar* WS1, const float* Amax1, const float* InScale2,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    uchar* InterPk, uchar* InterSf, float* InterRowScale, Relu2MoeParams p
) {
    nvfp4_moe_grouped_w4a4_preq_16x32_tc_impl<false, false, true>(
        XPk, XSf, XRowScale, W1, WS1, Amax1, Tiles, SortedPairs, TileCount,
        nullptr, nullptr, nullptr, p, threadgroup_position_in_grid(),
        InScale2, InterPk, InterSf, InterRowScale
    );
}

// Maximum-throughput 128x64x128 SM120a Pre-Quantized W4A4 Grouped CSR MoE for long prefill
// (`T >= 1024`, avg ~112 tok/expert): 8 warps = 256 threads (4M x 2N layout -> 32x32/warp =
// ONLY 32 accum regs -> 2+ CTA/SM!), 2-stage BK=128 cp.async (32 KiB SMEM, half the barriers,
// software-pipelined __ldg scales) + single-tile expert coverage (~1.35x vs 2.35x weight reads!).
// Grid: (ceil(out_dim / 64), nax_tile_bound, 1), Block: (256, 1, 1).
template <bool IS_DOWN, bool ATOMIC_OUT = false, bool OUT_FP4 = false>
__device__ __forceinline__ void nvfp4_moe_grouped_w4a4_preq_128x64_tc_impl(
    const uchar* ActPk,
    const uchar* ActSf,
    const float* ActRowScale,
    const uchar* W,
    const uchar* WS,
    const float* Amax,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    bf16_t* OutBf16,
    float* OutF32,
    Relu2MoeParams p,
    uint3 tgid,
    const float* InScale2 = nullptr,
    uchar* OutPk = nullptr,
    uchar* OutSf = nullptr,
    float* OutRowScale = nullptr
) {
    const uint simt_cnt = TileCount[0];
    const uint nax_cnt = TileCount[1];
    if (tgid.y >= nax_cnt) return;

    const uint out_dim = IS_DOWN ? p.hidden_dim : p.inter_dim;
    const uint k_dim = IS_DOWN ? p.inter_dim : p.hidden_dim;
    const uint out_base = tgid.x * 64u;
    if (out_base >= out_dim) return;

    const MlxMoeTile tile = Tiles[simt_cnt + tgid.y];
    const uint exp_id = tile.exp_id;
    const uint cnt = (tile.cnt < 128u) ? tile.cnt : 128u;
    const float w_outer = __ldg(Amax + exp_id) / p.outer_denom;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const ulong packed_cols = static_cast<ulong>(k_dim >> 1);
    const ulong scale_cols = static_cast<ulong>(k_dim >> 4);

    __shared__ uint tg_pairs[128];
    __shared__ float tg_scale[128];
    if (tid < cnt) {
        const uint pr = SortedPairs[tile.start + tid];
        const ulong act_r = IS_DOWN ? static_cast<ulong>(pr) : static_cast<ulong>(pr / p.top_k);
        tg_pairs[tid] = pr;
        const float r_sc = __ldg(ActRowScale + act_r) * w_outer;
        tg_scale[tid] = IS_DOWN ? (__ldg(TopKW + pr) * r_sc) : r_sc;
        if (!IS_DOWN && OUT_FP4 && tgid.x == 0u) {
            const float is2 = (InScale2 != nullptr) ? __ldg(InScale2 + exp_id) : 1.0f;
            OutRowScale[pr] = (is2 > 0.0f) ? is2 : 1.0f;
        }
    }
    __syncthreads();

    constexpr uint BK = 128u;
    __shared__ uint4 sA[2][2][128u * 2u];
    __shared__ uint4 sB[2][2][64u * 2u];
    __shared__ uint sSA_blk[2][4][128u + 4u];
    __shared__ uint sSB_blk[2][4][64u + 4u];

    // 4M x 2N warp layout: each warp computes 32x32 = 2x4 m16n8k64 FP4 MMAs (32 accum regs -> 2+ CTA/SM!)
    const uint warp_m_base = (warp_id >> 1) * 32u;
    const uint warp_n_base = (warp_id & 1u) * 32u;
    float acc[2][4][4] = {{{0.f}}};

    const uint num_k64 = k_dim >> 6;
    if (num_k64 == 0u) return;
    const uint num_k128 = (num_k64 + 1u) >> 1;

    // 256 threads = 64 rows x 4 uint4 (64B coalesced DMA per row!).
    const uint r64 = tid >> 2;  // 0..63
    const uint c4 = tid & 3u;   // 0..3
    const uint kh = c4 >> 1;    // 0 -> k 0..63, 1 -> k 64..127
    const uint c2 = c4 & 1u;    // 0..1

    const uint a_r0 = r64;
    const uint a_r1 = r64 + 64u;
    const bool valid_a0 = (a_r0 < cnt);
    const bool valid_a1 = (a_r1 < cnt);
    const ulong act_row0 = valid_a0
        ? (IS_DOWN ? static_cast<ulong>(tg_pairs[a_r0]) : static_cast<ulong>(tg_pairs[a_r0] / p.top_k))
        : 0ull;
    const ulong act_row1 = valid_a1
        ? (IS_DOWN ? static_cast<ulong>(tg_pairs[a_r1]) : static_cast<ulong>(tg_pairs[a_r1] / p.top_k))
        : 0ull;
    const uchar* a_pk0 = ActPk + act_row0 * packed_cols;
    const uchar* a_pk1 = ActPk + act_row1 * packed_cols;
    const uint sw_a0 = moe_w4a4_swizzle_c2(a_r0, c2);
    const uint sw_a1 = moe_w4a4_swizzle_c2(a_r1, c2);

    const bool valid_b = (out_base + r64 < out_dim);
    const ulong w_row_idx = valid_b ? (static_cast<ulong>(exp_id) * out_dim + out_base + r64) : 0ull;
    const uchar* w_base = W + w_row_idx * packed_cols;
    const uint sw_b = moe_w4a4_swizzle_c2(r64, c2);

    const bool a_aligned = ((reinterpret_cast<size_t>(ActPk) & 15u) == 0u) && ((packed_cols & 15ull) == 0ull);
    const bool w_aligned = ((reinterpret_cast<size_t>(W) & 15u) == 0u) && ((packed_cols & 15ull) == 0ull);

    const uchar* as_sf0 = valid_a0 ? (ActSf + act_row0 * scale_cols) : nullptr;
    const uchar* as_sf1 = valid_a1 ? (ActSf + act_row1 * scale_cols) : nullptr;
    const uchar* ws_sf = valid_b ? (WS + w_row_idx * scale_cols) : nullptr;

    auto fetch_scales_regs = [&](uint kt128_base, uint& va0, uint& va1, uint& vb) {
        const uint k64_idx = (kt128_base << 1) + c4;
        const bool k_ok = (k64_idx < num_k64);
        const ulong s_byte = static_cast<ulong>(k64_idx) << 2;
        va0 = (k_ok && as_sf0) ? __ldg(reinterpret_cast<const uint*>(as_sf0 + s_byte)) : 0u;
        va1 = (k_ok && as_sf1) ? __ldg(reinterpret_cast<const uint*>(as_sf1 + s_byte)) : 0u;
        vb = (k_ok && ws_sf) ? __ldg(reinterpret_cast<const uint*>(ws_sf + s_byte)) : 0u;
    };

    auto store_scales_smem = [&](uint blk_st, uint va0, uint va1, uint vb) {
        sSA_blk[blk_st][c4][a_r0] = va0;
        sSA_blk[blk_st][c4][a_r1] = va1;
        sSB_blk[blk_st][c4][r64] = vb;
    };

    auto load_stage = [&](uint kt128, uint st) {
        const bool k_ok = ((kt128 << 1) + kh) < num_k64;
        const uint byte_off = (kt128 * (BK >> 1)) + (c4 << 4);
        if (a_aligned) {
            tensa_cp_async_16_z(sA[st][kh] + sw_a0, a_pk0 + ((valid_a0 && k_ok) ? byte_off : 0u), valid_a0 && k_ok);
            tensa_cp_async_16_z(sA[st][kh] + sw_a1, a_pk1 + ((valid_a1 && k_ok) ? byte_off : 0u), valid_a1 && k_ok);
        } else {
            sA[st][kh][sw_a0] = (valid_a0 && k_ok) ? *reinterpret_cast<const uint4*>(a_pk0 + byte_off) : make_uint4(0u, 0u, 0u, 0u);
            sA[st][kh][sw_a1] = (valid_a1 && k_ok) ? *reinterpret_cast<const uint4*>(a_pk1 + byte_off) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (w_aligned) {
            tensa_cp_async_16_z(sB[st][kh] + sw_b, w_base + ((valid_b && k_ok) ? byte_off : 0u), valid_b && k_ok);
        } else if (valid_b && k_ok) {
            sB[st][kh][sw_b] = *reinterpret_cast<const uint4*>(w_base + byte_off);
        } else {
            sB[st][kh][sw_b] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    load_stage(0u, 0u);
    tensa_cp_async_commit();
    {
        uint va0, va1, vb;
        fetch_scales_regs(0u, va0, va1, vb);
        store_scales_smem(0u, va0, va1, vb);
    }
    tensa_cp_async_wait<0>();
    __syncthreads();

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c2_off = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c2_off = mat & 1u;
    const uint sfa_row_off = (lane >> 2) + ((lane & 1u) << 3);
    const uint sfb_row_off = lane >> 2;

    uint st = 0u;
    for (uint kt = 0u; kt < num_k128; ++kt) {
        const uint nxt = st ^ 1u;
        if (kt + 1u < num_k128) {
            load_stage(kt + 1u, nxt);
            tensa_cp_async_commit();
        }
        const uint blk_st = (kt >> 1) & 1u;
        const uint blk_base = (kt & 1u) << 1;
        const bool do_pref_sf = ((kt & 1u) == 0u) && (kt + 2u < num_k128);
        uint p_va0 = 0u, p_va1 = 0u, p_vb = 0u;
        if (do_pref_sf) {
            fetch_scales_regs(kt + 2u, p_va0, p_va1, p_vb);
        }

#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint blk_c = blk_base | ks;
            uint a0[4], a1[4];
            tensa_ldmatrix_x4(a0, sA[st][ks] + moe_w4a4_swizzle_c2(warp_m_base + a_row_off, a_c2_off));
            tensa_ldmatrix_x4(a1, sA[st][ks] + moe_w4a4_swizzle_c2(warp_m_base + 16u + a_row_off, a_c2_off));
            const uint sfa0 = sSA_blk[blk_st][blk_c][warp_m_base + sfa_row_off];
            const uint sfa1 = sSA_blk[blk_st][blk_c][warp_m_base + 16u + sfa_row_off];

            uint bp0[4], bp1[4];
            tensa_ldmatrix_x4(bp0, sB[st][ks] + moe_w4a4_swizzle_c2(warp_n_base + b_row_off, b_c2_off));
            tensa_ldmatrix_x4(bp1, sB[st][ks] + moe_w4a4_swizzle_c2(warp_n_base + 16u + b_row_off, b_c2_off));
            const uint b0[2] = {bp0[0], bp0[1]};
            const uint b1[2] = {bp0[2], bp0[3]};
            const uint b2[2] = {bp1[0], bp1[1]};
            const uint b3[2] = {bp1[2], bp1[3]};
            const uint sfb0 = sSB_blk[blk_st][blk_c][warp_n_base + 0u + sfb_row_off];
            const uint sfb1 = sSB_blk[blk_st][blk_c][warp_n_base + 8u + sfb_row_off];
            const uint sfb2 = sSB_blk[blk_st][blk_c][warp_n_base + 16u + sfb_row_off];
            const uint sfb3 = sSB_blk[blk_st][blk_c][warp_n_base + 24u + sfb_row_off];

            tensa_mma_m16n8k64_nvfp4(acc[0][0], a0, b0, acc[0][0], sfa0, sfb0);
            tensa_mma_m16n8k64_nvfp4(acc[1][0], a1, b0, acc[1][0], sfa1, sfb0);
            tensa_mma_m16n8k64_nvfp4(acc[0][1], a0, b1, acc[0][1], sfa0, sfb1);
            tensa_mma_m16n8k64_nvfp4(acc[1][1], a1, b1, acc[1][1], sfa1, sfb1);
            tensa_mma_m16n8k64_nvfp4(acc[0][2], a0, b2, acc[0][2], sfa0, sfb2);
            tensa_mma_m16n8k64_nvfp4(acc[1][2], a1, b2, acc[1][2], sfa1, sfb2);
            tensa_mma_m16n8k64_nvfp4(acc[0][3], a0, b3, acc[0][3], sfa0, sfb3);
            tensa_mma_m16n8k64_nvfp4(acc[1][3], a1, b3, acc[1][3], sfa1, sfb3);
        }

        if (do_pref_sf) {
            store_scales_smem(blk_st ^ 1u, p_va0, p_va1, p_vb);
        }
        if (kt + 1u < num_k128) {
            tensa_cp_async_wait<0>();
            __syncthreads();
        }
        st = nxt;
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    if (!IS_DOWN && OUT_FP4) {
        const float is2 = (InScale2 != nullptr) ? __ldg(InScale2 + exp_id) : 1.0f;
        const float inv_in_sc2 = (is2 > 0.0f) ? (1.0f / is2) : 1.0f;
        const ulong out_pk_stride = static_cast<ulong>(out_dim >> 1);
        const ulong out_sf_stride = static_cast<ulong>(out_dim >> 4);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const uint r0 = warp_m_base + static_cast<uint>(mi) * 16u + gid;
            const uint r1 = r0 + 8u;
            const bool r0_ok = (r0 < cnt);
            const bool r1_ok = (r1 < cnt);
            const float sc0 = r0_ok ? tg_scale[r0] : 0.0f;
            const float sc1 = r1_ok ? tg_scale[r1] : 0.0f;
            const uint pr0 = r0_ok ? tg_pairs[r0] : 0u;
            const uint pr1 = r1_ok ? tg_pairs[r1] : 0u;
#pragma unroll
            for (int ng = 0; ng < 2; ++ng) {
                const uint c_blk = out_base + warp_n_base + static_cast<uint>(ng) * 16u;
                const int ni0 = ng * 2;
                const int ni1 = ni0 + 1;
                uint pk0, pk1;
                uchar sf;
                tensa_warp4_quant_16_to_nvfp4(
                    r0_ok ? relu2_f32_scalar(acc[mi][ni0][0] * sc0) : 0.0f,
                    r0_ok ? relu2_f32_scalar(acc[mi][ni0][1] * sc0) : 0.0f,
                    r0_ok ? relu2_f32_scalar(acc[mi][ni1][0] * sc0) : 0.0f,
                    r0_ok ? relu2_f32_scalar(acc[mi][ni1][1] * sc0) : 0.0f,
                    inv_in_sc2, pk0, pk1, sf
                );
                if (r0_ok && tid4 == 0u && c_blk + 16u <= out_dim) {
                    *reinterpret_cast<uint2*>(OutPk + static_cast<ulong>(pr0) * out_pk_stride + (c_blk >> 1)) = make_uint2(pk0, pk1);
                    OutSf[static_cast<ulong>(pr0) * out_sf_stride + (c_blk >> 4)] = sf;
                }
                tensa_warp4_quant_16_to_nvfp4(
                    r1_ok ? relu2_f32_scalar(acc[mi][ni0][2] * sc1) : 0.0f,
                    r1_ok ? relu2_f32_scalar(acc[mi][ni0][3] * sc1) : 0.0f,
                    r1_ok ? relu2_f32_scalar(acc[mi][ni1][2] * sc1) : 0.0f,
                    r1_ok ? relu2_f32_scalar(acc[mi][ni1][3] * sc1) : 0.0f,
                    inv_in_sc2, pk0, pk1, sf
                );
                if (r1_ok && tid4 == 0u && c_blk + 16u <= out_dim) {
                    *reinterpret_cast<uint2*>(OutPk + static_cast<ulong>(pr1) * out_pk_stride + (c_blk >> 1)) = make_uint2(pk0, pk1);
                    OutSf[static_cast<ulong>(pr1) * out_sf_stride + (c_blk >> 4)] = sf;
                }
            }
        }
        return;
    }
    const bool aligned_bf16 = !IS_DOWN && ((out_dim & 1u) == 0u) && ((reinterpret_cast<size_t>(OutBf16) & 3u) == 0u);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint r0 = warp_m_base + static_cast<uint>(mi) * 16u + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint c0 = out_base + warp_n_base + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint c1 = c0 + 1u;
            if (r0 < cnt) {
                const uint pr = tg_pairs[r0];
                const float sc = tg_scale[r0];
                if (IS_DOWN) {
                    const ulong row_o = ATOMIC_OUT ? static_cast<ulong>(pr / p.top_k) : static_cast<ulong>(pr);
                    if (ATOMIC_OUT) {
                        const float v0 = acc[mi][ni][0] * sc;
                        const float v1 = acc[mi][ni][1] * sc;
                        if (c0 < out_dim && v0 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c0, v0);
                        if (c1 < out_dim && v1 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c1, v1);
                    } else {
                        if (c0 < out_dim) OutF32[row_o * out_dim + c0] = acc[mi][ni][0] * sc;
                        if (c1 < out_dim) OutF32[row_o * out_dim + c1] = acc[mi][ni][1] * sc;
                    }
                } else {
                    const float v0 = relu2_f32_scalar(acc[mi][ni][0] * sc);
                    const float v1 = relu2_f32_scalar(acc[mi][ni][1] * sc);
                    if (aligned_bf16 && c1 < out_dim) {
                        *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(pr) * out_dim + c0) =
                            tensa_f32x2_to_bf16x2(v0, v1);
                    } else {
                        if (c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(v0);
                        if (c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(v1);
                    }
                }
            }
            if (r1 < cnt) {
                const uint pr = tg_pairs[r1];
                const float sc = tg_scale[r1];
                if (IS_DOWN) {
                    const ulong row_o = ATOMIC_OUT ? static_cast<ulong>(pr / p.top_k) : static_cast<ulong>(pr);
                    if (ATOMIC_OUT) {
                        const float v2 = acc[mi][ni][2] * sc;
                        const float v3 = acc[mi][ni][3] * sc;
                        if (c0 < out_dim && v2 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c0, v2);
                        if (c1 < out_dim && v3 != 0.0f) tensa_red_add_f32(OutF32 + row_o * out_dim + c1, v3);
                    } else {
                        if (c0 < out_dim) OutF32[row_o * out_dim + c0] = acc[mi][ni][2] * sc;
                        if (c1 < out_dim) OutF32[row_o * out_dim + c1] = acc[mi][ni][3] * sc;
                    }
                } else {
                    const float v0 = relu2_f32_scalar(acc[mi][ni][2] * sc);
                    const float v1 = relu2_f32_scalar(acc[mi][ni][3] * sc);
                    if (aligned_bf16 && c1 < out_dim) {
                        *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(pr) * out_dim + c0) =
                            tensa_f32x2_to_bf16x2(v0, v1);
                    } else {
                        if (c0 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(v0);
                        if (c1 < out_dim) OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(v1);
                    }
                }
            }
        }
    }
}
TENSA_KERNEL_BOUNDS(256, 2) nvfp4_moe_up_relu2_fp4_csr_w4a4_preq_128x64(
    TENSA_GRID_PARAM,
    const uchar* XPk, const uchar* XSf, const float* XRowScale,
    const uchar* W1, const uchar* WS1, const float* Amax1, const float* InScale2,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    uchar* InterPk, uchar* InterSf, float* InterRowScale, Relu2MoeParams p
) {
    nvfp4_moe_grouped_w4a4_preq_128x64_tc_impl<false, false, true>(
        XPk, XSf, XRowScale, W1, WS1, Amax1, Tiles, SortedPairs, TileCount,
        nullptr, nullptr, nullptr, p, threadgroup_position_in_grid(),
        InScale2, InterPk, InterSf, InterRowScale
    );
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_moe_up_relu2_csr_w4a4_preq_128x64_bf16(
    TENSA_GRID_PARAM,
    const uchar* XPk, const uchar* XSf, const float* XRowScale,
    const uchar* W1, const uchar* WS1, const float* Amax1,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    bf16_t* Inter, Relu2MoeParams p
) {
    nvfp4_moe_grouped_w4a4_preq_128x64_tc_impl<false, false>(
        XPk, XSf, XRowScale, W1, WS1, Amax1, Tiles, SortedPairs, TileCount,
        nullptr, Inter, nullptr, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_moe_down_csr_w4a4_preq_128x64_f32(
    TENSA_GRID_PARAM,
    const uchar* InterPk, const uchar* InterSf, const float* InterRowScale,
    const uchar* W2, const uchar* WS2, const float* Amax2,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    const float* TopKW, float* PartialOut, Relu2MoeParams p
) {
    nvfp4_moe_grouped_w4a4_preq_128x64_tc_impl<true, false>(
        InterPk, InterSf, InterRowScale, W2, WS2, Amax2, Tiles, SortedPairs, TileCount,
        TopKW, nullptr, PartialOut, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_moe_down_csr_w4a4_preq_128x64_atomic_f32(
    TENSA_GRID_PARAM,
    const uchar* InterPk, const uchar* InterSf, const float* InterRowScale,
    const uchar* W2, const uchar* WS2, const float* Amax2,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    const float* TopKW, float* OutF32, Relu2MoeParams p
) {
    nvfp4_moe_grouped_w4a4_preq_128x64_tc_impl<true, true>(
        InterPk, InterSf, InterRowScale, W2, WS2, Amax2, Tiles, SortedPairs, TileCount,
        TopKW, nullptr, OutF32, p, threadgroup_position_in_grid()
    );
}
#endif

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

TENSA_KERNEL mlx_moe_down_shared_add_4b_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uchar* W2Q,
    const bf16_t* S2,
    const bf16_t* Z2,
    const uint* TopKIdx,
    const float* TopKW,
    const bf16_t* SharedInter,
    const uchar* ShW2Q,
    const bf16_t* ShS2,
    const bf16_t* ShZ2,
    bf16_t* Hidden,
    MoeDownSharedAddParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint tid = threadIdx.x;
    uint sgitg = tid >> 5;
    uint lane = tid & 31u;
    uint row0 = (tgid.x * 4u + sgitg) * 2u;
    uint tok = tgid.y;
    if (row0 >= p.hidden_dim || tok >= p.num_tokens) return;

    uint r0 = row0;
    uint r1 = (row0 + 1u < p.hidden_dim) ? (row0 + 1u) : (p.hidden_dim - 1u);
    uint g_shift = static_cast<uint>(__ffs(static_cast<int>(p.group_size)) - 1);
    uint n_grps = p.inter_dim >> g_shift;
    ulong packed_cols = static_cast<ulong>(p.inter_dim >> 1);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw = TopKW[pair_idx];
        ulong base0 = static_cast<ulong>(exp_id) * p.hidden_dim + r0;
        ulong base1 = static_cast<ulong>(exp_id) * p.hidden_dim + r1;
        const bf16_t* ir = Inter + static_cast<ulong>(pair_idx) * p.inter_dim;
        const uchar* w0 = W2Q + base0 * packed_cols;
        const uchar* w1 = W2Q + base1 * packed_cols;
        const bf16_t* s0 = S2 + base0 * n_grps;
        const bf16_t* s1 = S2 + base1 * n_grps;
        const bf16_t* z0 = Z2 + base0 * n_grps;
        const bf16_t* z1 = Z2 + base1 * n_grps;

        float k0_acc = 0.0f;
        float k1_acc = 0.0f;
        for (uint c = lane * 2u; c < p.inter_dim; c += 64u) {
            uint g = c >> g_shift;
            float a0 = bf16_to_f32(__ldg(ir + c));
            float a1 = bf16_to_f32(__ldg(ir + c + 1u));
            uchar b0 = __ldg(w0 + (c >> 1));
            uchar b1 = __ldg(w1 + (c >> 1));
            float sc0 = bf16_to_f32(__ldg(s0 + g));
            float zr0 = bf16_to_f32(__ldg(z0 + g));
            float sc1 = bf16_to_f32(__ldg(s1 + g));
            float zr1 = bf16_to_f32(__ldg(z1 + g));
            k0_acc = fmaf(a0, fmaf(static_cast<float>(b0 & 0xFu), sc0, zr0),
                     fmaf(a1, fmaf(static_cast<float>(b0 >> 4), sc0, zr0), k0_acc));
            k1_acc = fmaf(a0, fmaf(static_cast<float>(b1 & 0xFu), sc1, zr1),
                     fmaf(a1, fmaf(static_cast<float>(b1 >> 4), sc1, zr1), k1_acc));
        }
        sum0 = fmaf(k0_acc, rw, sum0);
        sum1 = fmaf(k1_acc, rw, sum1);
    }

    if (p.shared_inter_dim > 0u) {
        uint sg_shift = static_cast<uint>(__ffs(static_cast<int>(p.shared_group_size)) - 1);
        uint sh_grps = p.shared_inter_dim >> sg_shift;
        ulong sh_pk_cols = static_cast<ulong>(p.shared_inter_dim >> 1);
        const bf16_t* sh_x = SharedInter + static_cast<ulong>(tok) * p.shared_inter_dim;
        const uchar* sw0 = ShW2Q + static_cast<ulong>(r0) * sh_pk_cols;
        const uchar* sw1 = ShW2Q + static_cast<ulong>(r1) * sh_pk_cols;
        const bf16_t* ss0 = ShS2 + static_cast<ulong>(r0) * sh_grps;
        const bf16_t* ss1 = ShS2 + static_cast<ulong>(r1) * sh_grps;
        const bf16_t* sz0 = ShZ2 + static_cast<ulong>(r0) * sh_grps;
        const bf16_t* sz1 = ShZ2 + static_cast<ulong>(r1) * sh_grps;

        float sh0 = 0.0f;
        float sh1 = 0.0f;
        for (uint c = lane * 2u; c < p.shared_inter_dim; c += 64u) {
            uint g = c >> sg_shift;
            float a0 = bf16_to_f32(__ldg(sh_x + c));
            float a1 = bf16_to_f32(__ldg(sh_x + c + 1u));
            uchar b0 = __ldg(sw0 + (c >> 1));
            uchar b1 = __ldg(sw1 + (c >> 1));
            float sc0 = bf16_to_f32(__ldg(ss0 + g));
            float zr0 = bf16_to_f32(__ldg(sz0 + g));
            float sc1 = bf16_to_f32(__ldg(ss1 + g));
            float zr1 = bf16_to_f32(__ldg(sz1 + g));
            sh0 = fmaf(a0, fmaf(static_cast<float>(b0 & 0xFu), sc0, zr0),
                  fmaf(a1, fmaf(static_cast<float>(b0 >> 4), sc0, zr0), sh0));
            sh1 = fmaf(a0, fmaf(static_cast<float>(b1 & 0xFu), sc1, zr1),
                  fmaf(a1, fmaf(static_cast<float>(b1 >> 4), sc1, zr1), sh1));
        }
        sum0 += sh0;
        sum1 += sh1;
    }

    float tot0 = simd_sum(sum0);
    float tot1 = simd_sum(sum1);
    if (lane == 0u) {
        ulong h_base = static_cast<ulong>(tok) * p.hidden_dim;
        Hidden[h_base + row0] = f32_to_bf16(bf16_to_f32(Hidden[h_base + row0]) + tot0);
        if (row0 + 1u < p.hidden_dim) {
            Hidden[h_base + row0 + 1u] = f32_to_bf16(bf16_to_f32(Hidden[h_base + row0 + 1u]) + tot1);
        }
    }
}

TENSA_KERNEL bf16_moe_down_shared_add_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const bf16_t* W2,
    const uint* TopKIdx,
    const float* TopKW,
    const bf16_t* SharedInter,
    const bf16_t* ShW2,
    bf16_t* Hidden,
    MoeDownSharedAddParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint tid = threadIdx.x;
    uint sgitg = tid >> 5;
    uint lane = tid & 31u;
    uint row = tgid.x * 4u + sgitg;
    uint tok = tgid.y;
    if (row >= p.hidden_dim || tok >= p.num_tokens) return;

    float sum = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw = TopKW[pair_idx];
        const bf16_t* ir = Inter + static_cast<ulong>(pair_idx) * p.inter_dim;
        const bf16_t* wr = W2 + (static_cast<ulong>(exp_id) * p.hidden_dim + row) * p.inter_dim;
        float acc = 0.0f;
        for (uint c = lane; c < p.inter_dim; c += 32u) {
            acc = fmaf(bf16_to_f32(__ldg(ir + c)), bf16_to_f32(__ldg(wr + c)), acc);
        }
        sum = fmaf(acc, rw, sum);
    }

    if (p.shared_inter_dim > 0u) {
        const bf16_t* sh_x = SharedInter + static_cast<ulong>(tok) * p.shared_inter_dim;
        const bf16_t* sw = ShW2 + static_cast<ulong>(row) * p.shared_inter_dim;
        float sh_acc = 0.0f;
        for (uint c = lane; c < p.shared_inter_dim; c += 32u) {
            sh_acc = fmaf(bf16_to_f32(__ldg(sh_x + c)), bf16_to_f32(__ldg(sw + c)), sh_acc);
        }
        sum += sh_acc;
    }

    float tot = simd_sum(sum);
    if (lane == 0u) {
        ulong idx = static_cast<ulong>(tok) * p.hidden_dim + row;
        Hidden[idx] = f32_to_bf16(bf16_to_f32(Hidden[idx]) + tot);
    }
}

// ============================================================================
// 8. Marlin Tile-Repacked MLX-Affine Q4 Stacked-Expert ReLU^2 MoE (SM80+):
//    Reuses the exact `tensa-ops` `repack_affine_marlin_2d` per-expert tile layout:
//      - WMarlin:  [E, N/16, K/64, 32] x uint4 (512B coalesced burst per warp)
//      - SbMarlin: [E, N/16, K/64, 8]  x uint4 (128B coalesced burst per warp)
//    - B=1 / small-T (`1 <= T <= 4`): `mlx_moe_marlin_{up_relu2,down_combine}_b1_*`
//      with 100% coalesced 512B bursts + zero-I2F magic float + direct atomic Down.
//    - Batched / prefill (`T >= 2`): `mlx_moe_marlin_{up_relu2,down}_csr_32x64_*`
//      using 4-warp 32x64x64 `mma.sync.m16n8k16.bf16`, ZERO `sB` SMEM, ZERO `PartialOut`,
//      and ZERO `reduce_pairs` launch!
// ============================================================================
namespace tensa_mlx_marlin_moe {

__device__ __forceinline__ void dot_q4_marlin_k64_n16(
    const uint* x2_k0,
    const uint* x2_k1,
    uint4 q,
    uint4 sb,
    uint tid4,
    float& acc0,
    float& acc1
) {
    float d00 = 0.0f, d10 = 0.0f, xs0 = 0.0f;
    float d01 = 0.0f, d11 = 0.0f, xs1 = 0.0f;
#pragma unroll
    for (uint sub = 0u; sub < 4u; ++sub) {
        const uint xv0 = __ldg(x2_k0 + (sub << 2) + tid4);
        const float a0 = bf16_to_f32(static_cast<ushort>(xv0 & 0xFFFFu));
        const float a1 = bf16_to_f32(static_cast<ushort>(xv0 >> 16));
        xs0 += a0 + a1;
        const uint b0 = (q.x >> (sub << 3)) & 0xFFu;
        const uint b1 = (q.z >> (sub << 3)) & 0xFFu;
        d00 = fmaf(a0, __uint_as_float(0x41800000u | ((b0 & 0x0Fu) << 19)),
              fmaf(a1, __uint_as_float(0x41800000u | ((b0 & 0xF0u) << 15)), d00));
        d10 = fmaf(a0, __uint_as_float(0x41800000u | ((b1 & 0x0Fu) << 19)),
              fmaf(a1, __uint_as_float(0x41800000u | ((b1 & 0xF0u) << 15)), d10));

        const uint xv1 = __ldg(x2_k1 + (sub << 2) + tid4);
        const float c0 = bf16_to_f32(static_cast<ushort>(xv1 & 0xFFFFu));
        const float c1 = bf16_to_f32(static_cast<ushort>(xv1 >> 16));
        xs1 += c0 + c1;
        const uint e0 = (q.y >> (sub << 3)) & 0xFFu;
        const uint e1 = (q.w >> (sub << 3)) & 0xFFu;
        d01 = fmaf(c0, __uint_as_float(0x41800000u | ((e0 & 0x0Fu) << 19)),
              fmaf(c1, __uint_as_float(0x41800000u | ((e0 & 0xF0u) << 15)), d01));
        d11 = fmaf(c0, __uint_as_float(0x41800000u | ((e1 & 0x0Fu) << 19)),
              fmaf(c1, __uint_as_float(0x41800000u | ((e1 & 0xF0u) << 15)), d11));
    }
    const float sc00 = bf16_to_f32(static_cast<ushort>(sb.x & 0xFFFFu));
    const float sc01 = bf16_to_f32(static_cast<ushort>(sb.y & 0xFFFFu));
    const float sc10 = bf16_to_f32(static_cast<ushort>(sb.z & 0xFFFFu));
    const float sc11 = bf16_to_f32(static_cast<ushort>(sb.w & 0xFFFFu));
    acc0 = fmaf(d00, sc00, fmaf(xs0, fmaf(-16.0f, sc00, bf16_to_f32(static_cast<ushort>(sb.x >> 16))), acc0));
    acc0 = fmaf(d01, sc01, fmaf(xs1, fmaf(-16.0f, sc01, bf16_to_f32(static_cast<ushort>(sb.y >> 16))), acc0));
    acc1 = fmaf(d10, sc10, fmaf(xs0, fmaf(-16.0f, sc10, bf16_to_f32(static_cast<ushort>(sb.z >> 16))), acc1));
    acc1 = fmaf(d11, sc11, fmaf(xs1, fmaf(-16.0f, sc11, bf16_to_f32(static_cast<ushort>(sb.w >> 16))), acc1));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint dequant_q4_byte_bf16x2(uint b_byte, float sc, float zr_adj) {
    const float f0 = fmaf(__uint_as_float(0x41800000u | ((b_byte & 0x0Fu) << 19)), sc, zr_adj);
    const float f1 = fmaf(__uint_as_float(0x41800000u | ((b_byte & 0xF0u) << 15)), sc, zr_adj);
    return tensa_f32x2_to_bf16x2(f0, f1);
}

__device__ __forceinline__ void mma_q4_k64_n16_mi2(
    const uint4* sA_k0,
    const uint4* sA_k1,
    uint4 q,
    uint4 sb,
    uint lane,
    float (&c)[2][2][4]
) {
    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    auto run_k32 = [&](const uint4* sA_k, uint q0, uint q1, uint sb0, uint sb1) {
        const float sc0 = bf16_to_f32(static_cast<ushort>(sb0 & 0xFFFFu));
        const float zr0 = fmaf(-16.0f, sc0, bf16_to_f32(static_cast<ushort>(sb0 >> 16)));
        const float sc1 = bf16_to_f32(static_cast<ushort>(sb1 & 0xFFFFu));
        const float zr1 = fmaf(-16.0f, sc1, bf16_to_f32(static_cast<ushort>(sb1 >> 16)));

        uint a0[4], a1[4];
        tensa_ldmatrix_x4(a0, sA_k + tensa_swizzle_c4(a_row_off, a_c4_off));
        tensa_ldmatrix_x4(a1, sA_k + tensa_swizzle_c4(16u + a_row_off, a_c4_off));
        const uint b0_0[2] = {
            dequant_q4_byte_bf16x2(q0 & 0xFFu, sc0, zr0),
            dequant_q4_byte_bf16x2((q0 >> 8) & 0xFFu, sc0, zr0)
        };
        const uint b1_0[2] = {
            dequant_q4_byte_bf16x2(q1 & 0xFFu, sc1, zr1),
            dequant_q4_byte_bf16x2((q1 >> 8) & 0xFFu, sc1, zr1)
        };
        tensa_mma_m16n8k16_bf16(c[0][0], a0, b0_0, c[0][0]);
        tensa_mma_m16n8k16_bf16(c[0][1], a0, b1_0, c[0][1]);
        tensa_mma_m16n8k16_bf16(c[1][0], a1, b0_0, c[1][0]);
        tensa_mma_m16n8k16_bf16(c[1][1], a1, b1_0, c[1][1]);

        tensa_ldmatrix_x4(a0, sA_k + tensa_swizzle_c4(a_row_off, 2u + a_c4_off));
        tensa_ldmatrix_x4(a1, sA_k + tensa_swizzle_c4(16u + a_row_off, 2u + a_c4_off));
        const uint b0_1[2] = {
            dequant_q4_byte_bf16x2((q0 >> 16) & 0xFFu, sc0, zr0),
            dequant_q4_byte_bf16x2((q0 >> 24) & 0xFFu, sc0, zr0)
        };
        const uint b1_1[2] = {
            dequant_q4_byte_bf16x2((q1 >> 16) & 0xFFu, sc1, zr1),
            dequant_q4_byte_bf16x2((q1 >> 24) & 0xFFu, sc1, zr1)
        };
        tensa_mma_m16n8k16_bf16(c[0][0], a0, b0_1, c[0][0]);
        tensa_mma_m16n8k16_bf16(c[0][1], a0, b1_1, c[0][1]);
        tensa_mma_m16n8k16_bf16(c[1][0], a1, b0_1, c[1][0]);
        tensa_mma_m16n8k16_bf16(c[1][1], a1, b1_1, c[1][1]);
    };

    run_k32(sA_k0, q.x, q.z, sb.x, sb.z);
    run_k32(sA_k1, q.y, q.w, sb.y, sb.w);
}
#endif

template <bool IS_DOWN>
__device__ __forceinline__ void csr_32x64_impl(
    const bf16_t* Act,
    const uint4* WMarlin,
    const uint4* SbMarlin,
    const MlxMoeTile* Tiles,
    const uint* SortedPairs,
    const uint* TileCount,
    const float* TopKW,
    bf16_t* OutBf16,
    float* OutF32,
    Relu2MoeParams p,
    uint3 tgid
) {
    const uint simt_cnt = TileCount[0];
    const uint nax_cnt = TileCount[1];
    if (tgid.y >= nax_cnt) return;

    const uint out_dim = IS_DOWN ? p.hidden_dim : p.inter_dim;
    const uint k_dim = IS_DOWN ? p.inter_dim : p.hidden_dim;
    const uint total_n16 = out_dim >> 4;
    const uint num_kt = k_dim >> 6;
    const uint out_base = tgid.x * 64u;
    if (out_base >= out_dim || num_kt == 0u) return;

    const MlxMoeTile tile = Tiles[simt_cnt + tgid.y];
    const uint exp_id = tile.exp_id;
    const uint cnt = (tile.cnt < 32u) ? tile.cnt : 32u;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint nt = (out_base >> 4) + warp_id;
    const bool nt_ok = (nt < total_n16);

    __shared__ uint tg_pairs[32];
    __shared__ float tg_rw[32];
    if (tid < cnt) {
        const uint pr = SortedPairs[tile.start + tid];
        tg_pairs[tid] = pr;
        if (IS_DOWN) tg_rw[tid] = TopKW[pr];
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint BM = 32u;
    __shared__ uint4 sA[2][2][BM * 4u];

    float c[2][2][4];
#pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            c[mi][ni][0] = 0.0f; c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f; c[mi][ni][3] = 0.0f;
        }
    }

    const bool a_aligned = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(Act) & 15u) == 0u);
    auto load_a = [&](uint kt, uint st) {
        const uint k0 = kt << 6;
#pragma unroll
        for (uint e = tid; e < BM * 8u; e += 128u) {
            const uint ar = e >> 3;
            const uint ac8 = e & 7u;
            const uint a_kh = ac8 >> 2;
            const uint a_c4 = ac8 & 3u;
            const uint a_off = ac8 << 3;
            const bool r_ok = (ar < cnt);
            const ulong act_row = r_ok
                ? (IS_DOWN ? static_cast<ulong>(tg_pairs[ar]) : static_cast<ulong>(tg_pairs[ar] / p.top_k))
                : 0ull;
            const bf16_t* x_row = Act + act_row * k_dim;
            const uint sw = tensa_swizzle_c4(ar, a_c4);
            if (a_aligned) {
                tensa_cp_async_16_z(
                    sA[st][a_kh] + sw,
                    x_row + (r_ok ? (k0 + a_off) : 0u),
                    r_ok
                );
            } else {
                ushort tmp[8];
                if (r_ok) {
#pragma unroll
                    for (uint i = 0u; i < 8u; ++i) tmp[i] = __ldg(x_row + k0 + a_off + i);
                } else {
#pragma unroll
                    for (uint i = 0u; i < 8u; ++i) tmp[i] = 0u;
                }
                sA[st][a_kh][sw] = *reinterpret_cast<const uint4*>(tmp);
            }
        }
    };

    const ulong tile_base = (static_cast<ulong>(exp_id) * total_n16 + (nt_ok ? nt : 0u)) * num_kt;
    const uint4* w_base = WMarlin + tile_base * 32ull;
    const uint4* sb_base = SbMarlin + tile_base * 8ull;

    load_a(0u, 0u);
    tensa_cp_async_commit();
    uint4 cur_sb = make_uint4(0u, 0u, 0u, 0u);
    uint4 cur_q = make_uint4(0u, 0u, 0u, 0u);
    if (nt_ok) {
        cur_sb = __ldg(sb_base + gid);
        cur_q = __ldg(w_base + lane);
    }
    tensa_cp_async_wait<0>();
    __syncthreads();

    uint cur = 0u;
    for (uint kt = 0u; kt < num_kt; ++kt) {
        const uint nxt = cur ^ 1u;
        uint4 nxt_sb = make_uint4(0u, 0u, 0u, 0u);
        uint4 nxt_q = make_uint4(0u, 0u, 0u, 0u);
        if (kt + 1u < num_kt) {
            load_a(kt + 1u, nxt);
            tensa_cp_async_commit();
            if (nt_ok) {
                nxt_sb = __ldg(sb_base + static_cast<ulong>(kt + 1u) * 8ull + gid);
                nxt_q = __ldg(w_base + static_cast<ulong>(kt + 1u) * 32ull + lane);
            }
        }
        if (nt_ok) {
            mma_q4_k64_n16_mi2(sA[cur][0], sA[cur][1], cur_q, cur_sb, lane, c);
        }
        if (kt + 1u < num_kt) {
            cur_sb = nxt_sb;
            cur_q = nxt_q;
            tensa_cp_async_wait<0>();
            __syncthreads();
        }
        cur = nxt;
    }

    if (nt_ok) {
        const uint c0_base = nt << 4;
#pragma unroll
        for (uint mi = 0u; mi < 2u; ++mi) {
            const uint r0 = mi * 16u + gid;
            const uint r1 = r0 + 8u;
#pragma unroll
            for (uint ni = 0u; ni < 2u; ++ni) {
                const uint c0 = c0_base + ni * 8u + tid4 * 2u;
                const uint c1 = c0 + 1u;
                if (r0 < cnt) {
                    const uint pr = tg_pairs[r0];
                    if constexpr (IS_DOWN) {
                        const uint tok = pr / p.top_k;
                        const float rw = tg_rw[r0];
                        const float v0 = c[mi][ni][0] * rw;
                        const float v1 = c[mi][ni][1] * rw;
                        if (v0 != 0.0f) tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + c0, v0);
                        if (v1 != 0.0f) tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + c1, v1);
                    } else {
                        OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(relu2_f32_scalar(c[mi][ni][0]));
                        OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(relu2_f32_scalar(c[mi][ni][1]));
                    }
                }
                if (r1 < cnt) {
                    const uint pr = tg_pairs[r1];
                    if constexpr (IS_DOWN) {
                        const uint tok = pr / p.top_k;
                        const float rw = tg_rw[r1];
                        const float v0 = c[mi][ni][2] * rw;
                        const float v1 = c[mi][ni][3] * rw;
                        if (v0 != 0.0f) tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + c0, v0);
                        if (v1 != 0.0f) tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + c1, v1);
                    } else {
                        OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(relu2_f32_scalar(c[mi][ni][2]));
                        OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(relu2_f32_scalar(c[mi][ni][3]));
                    }
                }
            }
        }
    }
#else
    if (!nt_ok) return;
    const ulong tile_base = (static_cast<ulong>(exp_id) * total_n16 + nt) * num_kt;
    const uint4* w_base = WMarlin + tile_base * 32ull;
    const uint4* sb_base = SbMarlin + tile_base * 8ull;
    for (uint ti = 0u; ti < cnt; ++ti) {
        const uint pr = tg_pairs[ti];
        const ulong a_row = IS_DOWN ? static_cast<ulong>(pr) : static_cast<ulong>(pr / p.top_k);
        const uint* a_u32 = reinterpret_cast<const uint*>(Act + a_row * k_dim);
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint kt = 0u; kt < num_kt; ++kt) {
            const uint4 q = __ldg(w_base + static_cast<ulong>(kt) * 32ull + lane);
            const uint4 sb = __ldg(sb_base + static_cast<ulong>(kt) * 8ull + gid);
            dot_q4_marlin_k64_n16(a_u32 + (kt << 5), a_u32 + (kt << 5) + 16u, q, sb, tid4, acc0, acc1);
        }
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
        if (tid4 == 0u) {
            const uint c0 = (nt << 4) + gid;
            const uint c1 = c0 + 8u;
            if constexpr (IS_DOWN) {
                const uint tok = pr / p.top_k;
                const float rw = tg_rw[ti];
                if (acc0 * rw != 0.0f) tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + c0, acc0 * rw);
                if (acc1 * rw != 0.0f) tensa_red_add_f32(OutF32 + static_cast<ulong>(tok) * out_dim + c1, acc1 * rw);
            } else {
                OutBf16[static_cast<ulong>(pr) * out_dim + c0] = f32_to_bf16(relu2_f32_scalar(acc0));
                OutBf16[static_cast<ulong>(pr) * out_dim + c1] = f32_to_bf16(relu2_f32_scalar(acc1));
            }
        }
    }
#endif
}

}  // namespace tensa_mlx_marlin_moe

TENSA_KERNEL_BOUNDS(128, 4) mlx_moe_marlin_up_relu2_b1_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uint4* W1m, const uint4* Sb1m,
    const uint* TopKIdx, bf16_t* Inter, Relu2MoeParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint n_tile = tgid.x;
    const uint pair = tgid.y;
    const uint total_n16 = p.inter_dim >> 4;
    if (n_tile >= total_n16 || pair >= p.num_tokens * p.top_k) return;

    const uint exp_id = TopKIdx[pair];
    if (exp_id >= p.num_experts) return;

    const uint tid = thread_index_in_threadgroup();
    const uint wk = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint num_k64 = p.hidden_dim >> 6;
    const uint tok = pair / p.top_k;

    const uint* a_row = reinterpret_cast<const uint*>(X + static_cast<ulong>(tok) * p.hidden_dim);
    const ulong tile_base = (static_cast<ulong>(exp_id) * total_n16 + n_tile) * num_k64;
    const uint4* w_base = W1m + tile_base * 32ull;
    const uint4* sb_base = Sb1m + tile_base * 8ull;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint kt = wk; kt < num_k64; kt += 4u) {
        const uint4 q = __ldg(w_base + static_cast<ulong>(kt) * 32ull + lane);
        const uint4 sb = __ldg(sb_base + static_cast<ulong>(kt) * 8ull + gid);
        tensa_mlx_marlin_moe::dot_q4_marlin_k64_n16(
            a_row + (kt << 5), a_row + (kt << 5) + 16u, q, sb, tid4, acc0, acc1
        );
    }
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

    __shared__ float sRed[3][16];
    if (wk > 0u && tid4 == 0u) {
        sRed[wk - 1u][gid] = acc0;
        sRed[wk - 1u][gid + 8u] = acc1;
    }
    __syncthreads();
    if (wk == 0u && tid4 == 0u) {
        const float v0 = relu2_f32_scalar(acc0 + sRed[0][gid] + sRed[1][gid] + sRed[2][gid]);
        const float v1 = relu2_f32_scalar(acc1 + sRed[0][gid + 8u] + sRed[1][gid + 8u] + sRed[2][gid + 8u]);
        bf16_t* dst = Inter + static_cast<ulong>(pair) * p.inter_dim + (n_tile << 4);
        dst[gid] = f32_to_bf16(v0);
        dst[gid + 8u] = f32_to_bf16(v1);
    }
}

TENSA_KERNEL_BOUNDS(128, 4) mlx_moe_marlin_down_combine_b1_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter, const uint4* W2m, const uint4* Sb2m,
    const uint* TopKIdx, const float* TopKW, float* OutF32, Relu2MoeParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint n_tile = tgid.x;
    const uint pair = tgid.y;
    const uint total_n16 = p.hidden_dim >> 4;
    if (n_tile >= total_n16 || pair >= p.num_tokens * p.top_k) return;

    const uint exp_id = TopKIdx[pair];
    if (exp_id >= p.num_experts) return;

    const uint tid = thread_index_in_threadgroup();
    const uint wk = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint num_k64 = p.inter_dim >> 6;
    const uint tok = pair / p.top_k;

    const uint* a_row = reinterpret_cast<const uint*>(Inter + static_cast<ulong>(pair) * p.inter_dim);
    const ulong tile_base = (static_cast<ulong>(exp_id) * total_n16 + n_tile) * num_k64;
    const uint4* w_base = W2m + tile_base * 32ull;
    const uint4* sb_base = Sb2m + tile_base * 8ull;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint kt = wk; kt < num_k64; kt += 4u) {
        const uint4 q = __ldg(w_base + static_cast<ulong>(kt) * 32ull + lane);
        const uint4 sb = __ldg(sb_base + static_cast<ulong>(kt) * 8ull + gid);
        tensa_mlx_marlin_moe::dot_q4_marlin_k64_n16(
            a_row + (kt << 5), a_row + (kt << 5) + 16u, q, sb, tid4, acc0, acc1
        );
    }
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

    __shared__ float sRed[3][16];
    if (wk > 0u && tid4 == 0u) {
        sRed[wk - 1u][gid] = acc0;
        sRed[wk - 1u][gid + 8u] = acc1;
    }
    __syncthreads();
    if (wk == 0u && tid4 == 0u) {
        const float rw = __ldg(TopKW + pair);
        const float v0 = (acc0 + sRed[0][gid] + sRed[1][gid] + sRed[2][gid]) * rw;
        const float v1 = (acc1 + sRed[0][gid + 8u] + sRed[1][gid + 8u] + sRed[2][gid + 8u]) * rw;
        float* dst = OutF32 + static_cast<ulong>(tok) * p.hidden_dim + (n_tile << 4);
        if (v0 != 0.0f) tensa_red_add_f32(dst + gid, v0);
        if (v1 != 0.0f) tensa_red_add_f32(dst + gid + 8u, v1);
    }
}

TENSA_KERNEL_BOUNDS(128, 4) mlx_moe_marlin_up_relu2_csr_32x64_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uint4* W1m, const uint4* Sb1m,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    bf16_t* Inter, Relu2MoeParams p
) {
    tensa_mlx_marlin_moe::csr_32x64_impl<false>(
        X, W1m, Sb1m, Tiles, SortedPairs, TileCount, nullptr, Inter, nullptr, p,
        threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 4) mlx_moe_marlin_down_csr_32x64_atomic_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter, const uint4* W2m, const uint4* Sb2m,
    const MlxMoeTile* Tiles, const uint* SortedPairs, const uint* TileCount,
    const float* TopKW, float* OutF32, Relu2MoeParams p
) {
    tensa_mlx_marlin_moe::csr_32x64_impl<true>(
        Inter, W2m, Sb2m, Tiles, SortedPairs, TileCount, TopKW, nullptr, OutF32, p,
        threadgroup_position_in_grid()
    );
}
