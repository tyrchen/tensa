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

__device__ __forceinline__ float moe_fp4_nibble_f32(uint nib) {
    uint mag = nib & 7u;
    float val = (mag == 0u) ? 0.0f
              : (mag == 1u) ? 0.5f
              : (mag == 2u) ? 1.0f
              : (mag == 3u) ? 1.5f
              : (mag == 4u) ? 2.0f
              : (mag == 5u) ? 3.0f
              : (mag == 6u) ? 4.0f : 6.0f;
    return ((nib & 8u) != 0u) ? -val : val;
}

__device__ __forceinline__ float4 moe_decode_fp4_u16_f32(ushort pk) {
    return make_float4(
        moe_fp4_nibble_f32(pk & 15u),
        moe_fp4_nibble_f32((pk >> 4u) & 15u),
        moe_fp4_nibble_f32((pk >> 8u) & 15u),
        moe_fp4_nibble_f32((pk >> 12u) & 15u)
    );
}

__device__ __forceinline__ float moe_e4m3_to_f32(uchar b) {
    uint sign = static_cast<uint>(b & 0x80u) << 24u;
    uint exp = (static_cast<uint>(b) >> 3u) & 0x0Fu;
    uint mant = static_cast<uint>(b) & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return (sign != 0u) ? -v : v;
    }
    if (exp == 15u && mant == 7u) return __int_as_float(0x7fc00000);
    return __uint_as_float(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

__device__ __forceinline__ float moe_ue8m0_to_f32(uchar e) {
    if (e == 0u) return __uint_as_float(0x00400000u);
    if (e == 255u) return __int_as_float(0x7fc00000);
    return __uint_as_float(static_cast<uint>(e) << 23u);
}

TENSA_KERNEL moe_sigmoid_bias_router_f32(
    TENSA_GRID_PARAM,
    const float* Logits,
    const float* Bias,
    uint* TopKIdx,
    float* TopKW,
    MoeSigmoidRouterParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint t = tgid.x;
    if (t >= p.num_tokens || p.num_experts == 0u || p.num_experts > 256u
        || p.top_k == 0u || p.top_k > 16u || p.top_k > p.num_experts) {
        return;
    }

    const float* lr = Logits + static_cast<ulong>(t) * p.num_experts;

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
            uint win_e = cand;
            for (int off = 16; off > 0; off >>= 1) {
                uint other = __shfl_xor_sync(0xFFFFFFFFu, win_e, off);
                win_e = (other < win_e) ? other : win_e;
            }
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
            ulong out_base = static_cast<ulong>(t) * p.top_k;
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
            for (uint j = 0u; j < g_size; ++j) choice[base + j] = 0.0f;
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
    ulong out_base = static_cast<ulong>(t) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        TopKIdx[out_base + k] = sel_idx[k];
        TopKW[out_base + k] = sel_w[k] * mult;
    }
}

TENSA_KERNEL moe_linear_sigmoid_bias_router_bf16(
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
    for (uint e = sgitg; e < p.num_experts; e += 8u) {
        const bf16_t* wr = GateW + static_cast<ulong>(e) * p.hidden_dim;
        float acc = 0.0f;
        for (uint c = lane; c < p.hidden_dim; c += 32u) {
            acc = fmaf(bf16_to_f32(xr[c]), bf16_to_f32(wr[c]), acc);
        }
        float s = simd_sum(acc);
        if (lane == 0u) tg_logits[e] = s;
    }
    __syncthreads();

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
            uint win_e = cand;
            for (int off = 16; off > 0; off >>= 1) {
                uint other = __shfl_xor_sync(0xFFFFFFFFu, win_e, off);
                win_e = (other < win_e) ? other : win_e;
            }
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
            ulong out_base = static_cast<ulong>(t) * p.top_k;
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
            for (uint j = 0u; j < g_size; ++j) choice[base + j] = 0.0f;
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
    ulong out_base = static_cast<ulong>(t) * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        TopKIdx[out_base + k] = sel_idx[k];
        TopKW[out_base + k] = sel_w[k] * mult;
    }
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
    float acc = 0.0f;
    for (uint k = lane; k < p.hidden_dim; k += 32u) {
        acc = fmaf(bf16_to_f32(xr[k]), bf16_to_f32(wr[k]), acc);
    }
    float total = simd_sum(acc);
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
        float acc = 0.0f;
        for (uint c = lane; c < p.inter_dim; c += 32u) {
            acc = fmaf(bf16_to_f32(ir[c]), bf16_to_f32(wr[c]), acc);
        }
        sum = fmaf(simd_sum(acc), rw, sum);
    }
    if (lane == 0u) {
        Out[static_cast<ulong>(tok) * p.hidden_dim + out_row] = sum;
    }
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
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        float sc = moe_e4m3_to_f32(s_row[blk]);
        uint k0 = blk << 4;
        const ushort* wp = w_row + (blk << 2);
        float bdot = tensa_dot4(bf16x4_to_f32x4(x_row + k0),       moe_decode_fp4_u16_f32(wp[0]))
                   + tensa_dot4(bf16x4_to_f32x4(x_row + k0 + 4u),  moe_decode_fp4_u16_f32(wp[1]))
                   + tensa_dot4(bf16x4_to_f32x4(x_row + k0 + 8u),  moe_decode_fp4_u16_f32(wp[2]))
                   + tensa_dot4(bf16x4_to_f32x4(x_row + k0 + 12u), moe_decode_fp4_u16_f32(wp[3]));
        acc = fmaf(bdot, sc, acc);
    }
    float total = simd_sum(acc) * outer_scale;
    if (lane == 0u) {
        Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(relu2_f32_scalar(total));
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
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        float sc = moe_e4m3_to_f32(s_row[blk]);
        uint k0 = blk << 4;
        const ushort* wp = w_row + (blk << 2);
        float4 w0 = moe_decode_fp4_u16_f32(wp[0]);
        float4 w1 = moe_decode_fp4_u16_f32(wp[1]);
        float4 w2 = moe_decode_fp4_u16_f32(wp[2]);
        float4 w3 = moe_decode_fp4_u16_f32(wp[3]);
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
            float4 wv = make_float4(
                moe_e4m3_to_f32(w_row[k0 + q]),
                moe_e4m3_to_f32(w_row[k0 + q + 1u]),
                moe_e4m3_to_f32(w_row[k0 + q + 2u]),
                moe_e4m3_to_f32(w_row[k0 + q + 3u])
            );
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
    for (uint oct = lane; oct < num_octs; oct += 32u) {
        uint k0 = oct << 3;
        uint g = k0 >> g_shift;
        float4 a0 = bf16x4_to_f32x4(xr + k0);
        float4 a1 = bf16x4_to_f32x4(xr + k0 + 4u);
        float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
        uint pk0 = *reinterpret_cast<const uint*>(w0 + (oct << 2));
        uint pk1 = *reinterpret_cast<const uint*>(w1 + (oct << 2));
        acc0 = fmaf(moe_q4_dot8(pk0, a0, a1), bf16_to_f32(s0[g]), fmaf(xsum, bf16_to_f32(z0[g]), acc0));
        acc1 = fmaf(moe_q4_dot8(pk1, a0, a1), bf16_to_f32(s1[g]), fmaf(xsum, bf16_to_f32(z1[g]), acc1));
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
        for (uint oct = lane; oct < num_octs; oct += 32u) {
            uint c0 = oct << 3;
            uint g = c0 >> g_shift;
            float4 a0 = bf16x4_to_f32x4(ir + c0);
            float4 a1 = bf16x4_to_f32x4(ir + c0 + 4u);
            float xsum = ((a0.x + a0.y) + (a0.z + a0.w)) + ((a1.x + a1.y) + (a1.z + a1.w));
            uint pk0 = *reinterpret_cast<const uint*>(w0 + (oct << 2));
            uint pk1 = *reinterpret_cast<const uint*>(w1 + (oct << 2));
            k0_acc = fmaf(moe_q4_dot8(pk0, a0, a1), bf16_to_f32(s0[g]), fmaf(xsum, bf16_to_f32(z0[g]), k0_acc));
            k1_acc = fmaf(moe_q4_dot8(pk1, a0, a1), bf16_to_f32(s1[g]), fmaf(xsum, bf16_to_f32(z1[g]), k1_acc));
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
    __shared__ uint tg_simt_off[256];
    __shared__ uint tg_nax_off[256];
    __shared__ uint tg_topk_chunk[1024];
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

    if (tid == 0u) {
        uint pair_running = 0u;
        uint simt_running = 0u;
        uint nax_running = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            uint c = tg_cnt[e];
            tg_exp_start[e] = pair_running;
            tg_simt_off[e] = simt_running;
            tg_nax_off[e] = nax_running;
            pair_running += c;
            if (p.pad0 != 0u) {
                uint full32 = c >> 5u;
                uint rem = c & 31u;
                nax_running += full32 + ((rem >= 3u) ? 1u : 0u);
                simt_running += (rem == 1u || rem == 2u) ? 1u : 0u;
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
            uint full32 = c >> 5u;
            uint rem = c & 31u;
            uint nax_base = simt_total + tg_nax_off[e];
            for (uint k = 0u; k < full32; ++k) {
                Tiles[nax_base + k] = { e, base + (k << 5u), 32u, 0u };
            }
            uint tail_start = base + (full32 << 5u);
            if (rem >= 3u) {
                Tiles[nax_base + full32] = { e, tail_start, rem, 0u };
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

    uint e0 = tid;
    uint e1 = tid + 128u;
    bool has0 = (e0 < p.num_experts) && (tg_cnt[e0] != 0u);
    bool has1 = (e1 < p.num_experts) && (tg_cnt[e1] != 0u);
    uint cur0 = has0 ? tg_exp_start[e0] : 0u;
    uint cur1 = has1 ? tg_exp_start[e1] : 0u;
    for (uint base_p = 0u; base_p < pairs; base_p += 1024u) {
        uint chunk = (pairs - base_p < 1024u) ? (pairs - base_p) : 1024u;
        for (uint i = tid; i < chunk; i += 128u) {
            tg_topk_chunk[i] = TopKIdx[base_p + i];
        }
        __syncthreads();
        if (has0 || has1) {
            for (uint i = 0u; i < chunk; ++i) {
                uint e = tg_topk_chunk[i];
                if (has0 && e == e0) SortedPairs[cur0++] = base_p + i;
                if (has1 && e == e1) SortedPairs[cur1++] = base_p + i;
            }
        }
        __syncthreads();
    }
}

TENSA_KERNEL mlx_moe_up_relu2_grouped_4b_bf16(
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
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint tile_limit = (p.pad0 != 0u) ? TileCount[0] : TileCount[2];
    uint tile_idx = tgid.y;
    if (tile_idx >= tile_limit) return;

    uint sub_id = (sgitg << 2) + (lane >> 3);
    uint sub_lane = lane & 7u;
    uint inter_row = tgid.x * 16u + sub_id;
    if (inter_row >= p.inter_dim) return;

    MlxMoeTile tile = Tiles[tile_idx];
    uint exp_id = tile.exp_id;
    uint cnt = (tile.cnt < 8u) ? tile.cnt : 8u;
    uint g_shift = moe_ctz_u32(p.group_size);
    uint n_grps = p.hidden_dim >> g_shift;
    ulong row_idx = static_cast<ulong>(exp_id) * p.inter_dim + inter_row;
    const uchar* wq_row = W1Q + row_idx * (p.hidden_dim >> 1);
    const bf16_t* sc_row = S1 + row_idx * n_grps;
    const bf16_t* zr_row = Z1 + row_idx * n_grps;

    uint pairs_local[8];
    uint toks_local[8];
    for (uint ti = 0u; ti < cnt; ++ti) {
        uint pr = SortedPairs[tile.start + ti];
        pairs_local[ti] = pr;
        toks_local[ti] = pr / p.top_k;
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint num_octs = p.hidden_dim >> 3;
    for (uint oct = sub_lane; oct < num_octs; oct += 8u) {
        uint k0 = oct << 3;
        uint g = k0 >> g_shift;
        float sc = bf16_to_f32(sc_row[g]);
        float zr = bf16_to_f32(zr_row[g]);
        uint pk = *reinterpret_cast<const uint*>(wq_row + (oct << 2));
        float4 w0 = make_float4(
            fmaf(static_cast<float>(pk & 15u), sc, zr),
            fmaf(static_cast<float>((pk >> 4u) & 15u), sc, zr),
            fmaf(static_cast<float>((pk >> 8u) & 15u), sc, zr),
            fmaf(static_cast<float>((pk >> 12u) & 15u), sc, zr)
        );
        float4 w1 = make_float4(
            fmaf(static_cast<float>((pk >> 16u) & 15u), sc, zr),
            fmaf(static_cast<float>((pk >> 20u) & 15u), sc, zr),
            fmaf(static_cast<float>((pk >> 24u) & 15u), sc, zr),
            fmaf(static_cast<float>((pk >> 28u) & 15u), sc, zr)
        );
        for (uint ti = 0u; ti < cnt; ++ti) {
            const bf16_t* xr = X + static_cast<ulong>(toks_local[ti]) * p.hidden_dim + k0;
            acc[ti] += tensa_dot4(bf16x4_to_f32x4(xr), w0) + tensa_dot4(bf16x4_to_f32x4(xr + 4u), w1);
        }
    }
    for (uint ti = 0u; ti < cnt; ++ti) {
        float total = moe_sub8_sum(acc[ti]);
        if (sub_lane == 0u) {
            Inter[static_cast<ulong>(pairs_local[ti]) * p.inter_dim + inter_row] =
                f32_to_bf16(relu2_f32_scalar(total));
        }
    }
}

TENSA_KERNEL mlx_moe_down_grouped_4b_f32(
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
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint tile_limit = (p.pad0 != 0u) ? TileCount[0] : TileCount[2];
    uint tile_idx = tgid.y;
    if (tile_idx >= tile_limit) return;

    uint sub_id = (sgitg << 2) + (lane >> 3);
    uint sub_lane = lane & 7u;
    uint out_row = tgid.x * 16u + sub_id;
    if (out_row >= p.hidden_dim) return;

    MlxMoeTile tile = Tiles[tile_idx];
    uint exp_id = tile.exp_id;
    uint cnt = (tile.cnt < 8u) ? tile.cnt : 8u;
    uint g_shift = moe_ctz_u32(p.group_size);
    uint n_grps = p.inter_dim >> g_shift;
    ulong row_idx = static_cast<ulong>(exp_id) * p.hidden_dim + out_row;
    const uchar* wq_row = W2Q + row_idx * (p.inter_dim >> 1);
    const bf16_t* sc_row = S2 + row_idx * n_grps;
    const bf16_t* zr_row = Z2 + row_idx * n_grps;

    uint pairs_local[8];
    for (uint ti = 0u; ti < cnt; ++ti) {
        pairs_local[ti] = SortedPairs[tile.start + ti];
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint num_octs = p.inter_dim >> 3;
    for (uint oct = sub_lane; oct < num_octs; oct += 8u) {
        uint k0 = oct << 3;
        uint g = k0 >> g_shift;
        float sc = bf16_to_f32(sc_row[g]);
        float zr = bf16_to_f32(zr_row[g]);
        uint pk = *reinterpret_cast<const uint*>(wq_row + (oct << 2));
        float4 w0 = make_float4(
            fmaf(static_cast<float>(pk & 15u), sc, zr),
            fmaf(static_cast<float>((pk >> 4u) & 15u), sc, zr),
            fmaf(static_cast<float>((pk >> 8u) & 15u), sc, zr),
            fmaf(static_cast<float>((pk >> 12u) & 15u), sc, zr)
        );
        float4 w1 = make_float4(
            fmaf(static_cast<float>((pk >> 16u) & 15u), sc, zr),
            fmaf(static_cast<float>((pk >> 20u) & 15u), sc, zr),
            fmaf(static_cast<float>((pk >> 24u) & 15u), sc, zr),
            fmaf(static_cast<float>((pk >> 28u) & 15u), sc, zr)
        );
        for (uint ti = 0u; ti < cnt; ++ti) {
            const bf16_t* ir = Inter + static_cast<ulong>(pairs_local[ti]) * p.inter_dim + k0;
            acc[ti] += tensa_dot4(bf16x4_to_f32x4(ir), w0) + tensa_dot4(bf16x4_to_f32x4(ir + 4u), w1);
        }
    }
    for (uint ti = 0u; ti < cnt; ++ti) {
        uint pair_idx = pairs_local[ti];
        float total = moe_sub8_sum(acc[ti]) * TopKW[pair_idx];
        if (sub_lane == 0u) {
            PartialOut[static_cast<ulong>(pair_idx) * p.hidden_dim + out_row] = total;
        }
    }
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
