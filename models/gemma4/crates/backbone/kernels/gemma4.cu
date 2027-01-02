// Native NVIDIA CUDA SM80+ compute kernels for Gemma 4 Strands Decider v2
// (E2B / E4B / 12B / 31B, `clade:RFC-135`).
//
// Dense BF16 GEMM/GEMV is delegated directly to `tensa-ops` (`TENSA_OPS_CUDA_BUNDLE`,
// 146 TFLOPS SM80 Tensor Core `bf16_gemm_nax` + 1.58 TB/s vectorized `bf16_gemv`).
// Vision SDPA (`head_dim == 64`) uses a register-resident SM80 Tensor Core FlashAttention-2
// kernel (`mma.sync.aligned.m16n8k16`, BQ=64, BK=32, zero SMEM for S/P).
// Every kernel matches `tensa-cuda::CommandBatch` ABI via `common.cuh` (`TENSA_GRID_PARAM`).

#include "common.cuh"

struct RmsNormParams {
    uint s;
    uint d;
    uint has_weight;
    float eps;
};

struct ResidualAddRmsNormParams {
    uint s;
    uint d;
    float eps;
    float scalar;
    float out_lo;
    float out_hi;
    uint _pad0;
    uint _pad1;
};

struct EmbedGatherParams {
    uint s;
    uint d;
    uint vocab;
    float scale;
};

struct PleCombineParams {
    uint s;
    uint num_layers;
    uint ple_dim;
    float eps;
    float ctx_scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct QkvNormRopeSplitParams {
    uint s;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint k_eq_v;
    float eps;
    uint _pad0;
    uint _pad1;
};

struct PrefixBidirSdpaParams {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint split;
    float scale;
    uint _pad;
};

struct BidirWindowSdpaParams {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint sliding_window;
    float scale;
    uint _pad;
};

struct SharedPrefixSdpaParams {
    uint total_q_tokens;
    uint state_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    float scale;
    uint _pad0;
    uint _pad1;
};

struct ElemParams {
    uint count;
    float scalar;
    uint _pad0;
    uint _pad1;
};

struct GegluSplitParams {
    uint m;
    uint inter;
    uint _pad0;
    uint _pad1;
};

struct ClampParams {
    uint count;
    float lo;
    float hi;
    uint _pad;
};

struct GatherRowsParams {
    uint num_rows;
    uint width;
    uint src_layer_stride;
    uint dst_layer_stride;
};

struct VisionPosAddParams {
    uint patch_w;
    uint patch_h;
    uint hidden_size;
    uint pos_table_len;
};

struct VisionRope2dParams {
    uint patch_w;
    uint patch_h;
    uint heads;
    uint head_dim;
};

struct VisionSdpaParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    float scale;
};

struct RmsNormClampedParams {
    uint s;
    uint d;
    float eps;
    float in_lo;
    float in_hi;
    float out_lo;
    float out_hi;
    uint _pad;
};

struct VisionQkvSplitParams {
    uint patch_w;
    uint patch_h;
    uint heads;
    uint head_dim;
    float eps;
    float q_lo;
    float q_hi;
    float k_lo;
    float k_hi;
    float v_lo;
    float v_hi;
    uint _pad;
};

struct VisionGegluSplitParams {
    uint m;
    uint inter;
    float gate_lo;
    float gate_hi;
    float up_lo;
    float up_hi;
    float out_lo;
    float out_hi;
};

struct VisionPoolParams {
    uint patch_w;
    uint patch_h;
    uint kernel_sz;
    uint hidden_size;
    float root_hidden;
    uint standardize;
    uint _pad0;
    uint _pad1;
};

__device__ __forceinline__ float clamp_f(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float gelu_pytorch_tanh_clamped(float x) {
    float x3 = x * x * x;
    float inner = fmaf(0.044715f, x3, x) * 0.7978845608028654f;
    inner = clamp_f(inner, -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ uint2 f32x4_to_bf16x4(float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return make_uint2(tensa_f32x2_to_bf16x2(v.x, v.y), tensa_f32x2_to_bf16x2(v.z, v.w));
#else
    return make_uint2(
        static_cast<uint>(f32_to_bf16(v.x)) | (static_cast<uint>(f32_to_bf16(v.y)) << 16),
        static_cast<uint>(f32_to_bf16(v.z)) | (static_cast<uint>(f32_to_bf16(v.w)) << 16)
    );
#endif
}

__device__ __forceinline__ float tg_sum_256(float val, uint tid, float* sg_sums, float& out_sum) {
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ssum = simd_sum(val);
    if (lane == 0u) sg_sums[sg] = ssum;
    __syncthreads();
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_sums[lane] : 0.0f);
        if (lane == 0u) out_sum = tot;
    }
    __syncthreads();
    return out_sum;
}

__device__ __forceinline__ float tg_inv_rms_256(
    float sq, uint tid, uint d, float eps, float* sg_sums, float& out_sum
) {
    return rsqrtf(tg_sum_256(sq, tid, sg_sums, out_sum) / float(d) + eps);
}

__device__ __forceinline__ float bf16x8_sum_sq(uint4 xv, float sq) {
    float v0 = bf16_to_f32(xv.x & 0xffffu), v1 = bf16_to_f32(xv.x >> 16);
    float v2 = bf16_to_f32(xv.y & 0xffffu), v3 = bf16_to_f32(xv.y >> 16);
    float v4 = bf16_to_f32(xv.z & 0xffffu), v5 = bf16_to_f32(xv.z >> 16);
    float v6 = bf16_to_f32(xv.w & 0xffffu), v7 = bf16_to_f32(xv.w >> 16);
    return fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
           fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, fmaf(v7, v7, sq))))))));
}

__device__ __forceinline__ void f32x4_fma(float4& a, float alpha, float w, float4 v) {
    a.x = fmaf(a.x, alpha, w * v.x);
    a.y = fmaf(a.y, alpha, w * v.y);
    a.z = fmaf(a.z, alpha, w * v.z);
    a.w = fmaf(a.w, alpha, w * v.w);
}

__device__ __forceinline__ bool bf16_is_nan(ushort raw) {
    return ((raw & 0x7F80u) == 0x7F80u) && ((raw & 0x007Fu) != 0u);
}

// ---------------------------------------------------------------------------
// 1. Gemma 4 RMSNorm + Clamped RMSNorm
// ---------------------------------------------------------------------------

TENSA_KERNEL rmsnorm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ w,
    bf16_t* __restrict__ out,
    RmsNormParams p
) {
    uint s = threadgroup_position_in_grid().y;
    uint tid = thread_index_in_threadgroup();
    if (s >= p.s) return;
    ulong base = static_cast<ulong>(s) * static_cast<ulong>(p.d);

    const bf16_t* xr = x + base;
    bf16_t* outr = out + base;
    const bool vec8 = ((p.d & 7u) == 0u)
        && ((reinterpret_cast<size_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(outr) & 15u) == 0u)
        && (p.has_weight == 0u || (reinterpret_cast<size_t>(w) & 15u) == 0u);

    float sq = 0.0f;
    if (vec8) {
        const uint d8 = p.d >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        for (uint i = tid; i < d8; i += 256u) sq = bf16x8_sum_sq(__ldg(x4 + i), sq);
    } else {
        for (uint i = tid; i < p.d; i += 256u) {
            float v = bf16_to_f32(__ldg(xr + i));
            sq = fmaf(v, v, sq);
        }
    }
    __shared__ float sg_sums[8];
    __shared__ float tot_s;
    float ir = tg_inv_rms_256(sq, tid, p.d, p.eps, sg_sums, tot_s);

    if (vec8) {
        const uint d8 = p.d >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const uint4* w4 = reinterpret_cast<const uint4*>(w);
        uint4* o4 = reinterpret_cast<uint4*>(outr);
        for (uint i = tid; i < d8; i += 256u) {
            const uint4 xv = __ldg(x4 + i);
            const uint4 wv = (p.has_weight != 0u) ? __ldg(w4 + i)
                : make_uint4(0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u);
            auto sc2 = [&](uint xu, uint wu) -> uint {
                return tensa_f32x2_to_bf16x2(
                    bf16_to_f32(xu & 0xffffu) * ir * bf16_to_f32(wu & 0xffffu),
                    bf16_to_f32(xu >> 16) * ir * bf16_to_f32(wu >> 16)
                );
            };
            o4[i] = make_uint4(sc2(xv.x, wv.x), sc2(xv.y, wv.y), sc2(xv.z, wv.z), sc2(xv.w, wv.w));
        }
    } else {
        for (uint i = tid; i < p.d; i += 256u) {
            float v = bf16_to_f32(xr[i]) * ir;
            if (p.has_weight != 0u) v *= bf16_to_f32(__ldg(w + i));
            outr[i] = f32_to_bf16(v);
        }
    }
}

TENSA_KERNEL rmsnorm_clamped_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ w,
    bf16_t* __restrict__ out,
    RmsNormClampedParams p
) {
    uint s = threadgroup_position_in_grid().y;
    uint tid = thread_index_in_threadgroup();
    if (s >= p.s) return;
    ulong base = static_cast<ulong>(s) * static_cast<ulong>(p.d);

    float sq = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float v = bf16_to_f32(f32_to_bf16(clamp_f(bf16_to_f32(__ldg(x + base + i)), p.in_lo, p.in_hi)));
        sq = fmaf(v, v, sq);
    }
    __shared__ float sg_sums[8];
    __shared__ float tot_s;
    float ir = tg_inv_rms_256(sq, tid, p.d, p.eps, sg_sums, tot_s);

    for (uint i = tid; i < p.d; i += 256u) {
        float xc = bf16_to_f32(f32_to_bf16(clamp_f(bf16_to_f32(x[base + i]), p.in_lo, p.in_hi)));
        float v = bf16_to_f32(f32_to_bf16(xc * ir * bf16_to_f32(__ldg(w + i))));
        out[base + i] = f32_to_bf16(clamp_f(v, p.out_lo, p.out_hi));
    }
}

// ---------------------------------------------------------------------------
// 2. Fused Residual Add + RMSNorm (+ optional post-norm clamp)
// ---------------------------------------------------------------------------

TENSA_KERNEL residual_add_rmsnorm_bf16(
    TENSA_GRID_PARAM,
    bf16_t* __restrict__ hidden,
    const bf16_t* __restrict__ delta,
    const bf16_t* __restrict__ w,
    bf16_t* __restrict__ out,
    ResidualAddRmsNormParams p
) {
    uint s = threadgroup_position_in_grid().y;
    uint tid = thread_index_in_threadgroup();
    if (s >= p.s) return;
    ulong base = static_cast<ulong>(s) * static_cast<ulong>(p.d);

    bf16_t* hr = hidden + base;
    const bf16_t* dr = delta + base;
    bf16_t* outr = out + base;
    const bool vec8 = ((p.d & 7u) == 0u)
        && ((reinterpret_cast<size_t>(hr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(dr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(outr) & 15u) == 0u);

    float sq = 0.0f;
    if (vec8) {
        const uint d8 = p.d >> 3;
        uint4* h4 = reinterpret_cast<uint4*>(hr);
        const uint4* d4 = reinterpret_cast<const uint4*>(dr);
        auto add2 = [&](uint hu, uint du) -> uint {
            bf16_t b0 = f32_to_bf16((bf16_to_f32(hu & 0xffffu) + bf16_to_f32(du & 0xffffu)) * p.scalar);
            bf16_t b1 = f32_to_bf16((bf16_to_f32(hu >> 16) + bf16_to_f32(du >> 16)) * p.scalar);
            return static_cast<uint>(b0) | (static_cast<uint>(b1) << 16);
        };
        for (uint i = tid; i < d8; i += 256u) {
            const uint4 hv = h4[i], dv = __ldg(d4 + i);
            uint4 hn = make_uint4(add2(hv.x, dv.x), add2(hv.y, dv.y), add2(hv.z, dv.z), add2(hv.w, dv.w));
            h4[i] = hn;
            sq = bf16x8_sum_sq(hn, sq);
        }
    } else {
        for (uint i = tid; i < p.d; i += 256u) {
            bf16_t h_new = f32_to_bf16((bf16_to_f32(hr[i]) + bf16_to_f32(__ldg(dr + i))) * p.scalar);
            hr[i] = h_new;
            float v = bf16_to_f32(h_new);
            sq = fmaf(v, v, sq);
        }
    }
    __shared__ float sg_sums[8];
    __shared__ float tot_s;
    float ir = tg_inv_rms_256(sq, tid, p.d, p.eps, sg_sums, tot_s);

    if (vec8) {
        const uint d8 = p.d >> 3;
        const uint4* h4 = reinterpret_cast<const uint4*>(hr);
        const uint4* w4 = reinterpret_cast<const uint4*>(w);
        uint4* o4 = reinterpret_cast<uint4*>(outr);
        auto nc2 = [&](uint hu, uint wu) -> uint {
            auto nc = [&](bf16_t hb, bf16_t wb) -> bf16_t {
                float v = bf16_to_f32(f32_to_bf16(bf16_to_f32(hb) * ir * bf16_to_f32(wb)));
                return f32_to_bf16(clamp_f(v, p.out_lo, p.out_hi));
            };
            return static_cast<uint>(nc(hu & 0xffffu, wu & 0xffffu)) | (static_cast<uint>(nc(hu >> 16, wu >> 16)) << 16);
        };
        for (uint i = tid; i < d8; i += 256u) {
            const uint4 hv = h4[i], wv = __ldg(w4 + i);
            o4[i] = make_uint4(nc2(hv.x, wv.x), nc2(hv.y, wv.y), nc2(hv.z, wv.z), nc2(hv.w, wv.w));
        }
    } else {
        for (uint i = tid; i < p.d; i += 256u) {
            float v = bf16_to_f32(f32_to_bf16(bf16_to_f32(hr[i]) * ir * bf16_to_f32(__ldg(w + i))));
            outr[i] = f32_to_bf16(clamp_f(v, p.out_lo, p.out_hi));
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Scaled BF16 Embedding Gather
// ---------------------------------------------------------------------------

TENSA_KERNEL embed_gather_scaled_bf16(
    TENSA_GRID_PARAM,
    const uint* __restrict__ token_ids,
    const bf16_t* __restrict__ table,
    bf16_t* __restrict__ out,
    EmbedGatherParams p
) {
    uint3 gid = thread_position_in_grid();
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.d || s >= p.s) return;
    uint tok = token_ids[s];
    float v = (tok < p.vocab)
        ? (bf16_to_f32(__ldg(table + static_cast<ulong>(tok) * static_cast<ulong>(p.d) + d)) * p.scale)
        : 0.0f;
    out[static_cast<ulong>(s) * static_cast<ulong>(p.d) + d] = f32_to_bf16(v);
}

// ---------------------------------------------------------------------------
// 4. Fused PLE Scale + RMSNorm + Optional Combine + Layer-Major [L, S, P] Transpose
// ---------------------------------------------------------------------------

template <bool COMBINE_TOK>
__device__ __forceinline__ void ple_norm_transpose_impl(
    const bf16_t* __restrict__ ctx_ple,
    const bf16_t* __restrict__ tok_ple,
    const bf16_t* __restrict__ norm_w,
    bf16_t* __restrict__ out_layer_major,
    PleCombineParams p,
    uint l,
    uint s,
    uint tid
) {
    if (l >= p.num_layers || s >= p.s) return;
    ulong in_base = (static_cast<ulong>(s) * static_cast<ulong>(p.num_layers) + l) * static_cast<ulong>(p.ple_dim);
    ulong out_base = (static_cast<ulong>(l) * static_cast<ulong>(p.s) + s) * static_cast<ulong>(p.ple_dim);

    float sq = 0.0f;
    for (uint i = tid; i < p.ple_dim; i += 256u) {
        float c = bf16_to_f32(f32_to_bf16(bf16_to_f32(__ldg(ctx_ple + in_base + i)) * p.ctx_scale));
        sq = fmaf(c, c, sq);
    }
    __shared__ float sg_sums[8];
    __shared__ float tot_s;
    float ir = tg_inv_rms_256(sq, tid, p.ple_dim, p.eps, sg_sums, tot_s);

    constexpr float INV_SQRT2 = 0.7071067811865476f;
    for (uint i = tid; i < p.ple_dim; i += 256u) {
        float c = bf16_to_f32(f32_to_bf16(bf16_to_f32(__ldg(ctx_ple + in_base + i)) * p.ctx_scale));
        bf16_t normed = f32_to_bf16(c * ir * bf16_to_f32(__ldg(norm_w + i)));
        if constexpr (COMBINE_TOK) {
            out_layer_major[out_base + i] = f32_to_bf16((bf16_to_f32(normed) + bf16_to_f32(__ldg(tok_ple + in_base + i))) * INV_SQRT2);
        } else {
            out_layer_major[out_base + i] = normed;
        }
    }
}

TENSA_KERNEL ple_combine_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ ctx_ple,
    const bf16_t* __restrict__ tok_ple,
    const bf16_t* __restrict__ norm_w,
    bf16_t* __restrict__ out_layer_major,
    PleCombineParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    ple_norm_transpose_impl<true>(ctx_ple, tok_ple, norm_w, out_layer_major, p, tgid.y, tgid.z, thread_index_in_threadgroup());
}

TENSA_KERNEL ple_proj_only_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ ctx_ple,
    const bf16_t* __restrict__ norm_w,
    bf16_t* __restrict__ out_layer_major,
    PleCombineParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    ple_norm_transpose_impl<false>(ctx_ple, nullptr, norm_w, out_layer_major, p, tgid.y, tgid.z, thread_index_in_threadgroup());
}

// ---------------------------------------------------------------------------
// 5. Fused Text QKV Split + Per-Head Norm + RoPE (Shared by Split, Write-KV & Batched)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void qkv_norm_rope_head_store(
    const float* vec,
    const bf16_t* __restrict__ norm_w,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    bf16_t* out_rot,
    bf16_t* out_v_opt,
    uint pos,
    uint half_d,
    float ir,
    bool write_v,
    uint tid
) {
    for (uint i = tid; i < half_d; i += 256u) {
        float r0 = vec[i], r1 = vec[half_d + i];
        float x0 = bf16_to_f32(f32_to_bf16(r0 * ir * bf16_to_f32(__ldg(norm_w + i))));
        float x1 = bf16_to_f32(f32_to_bf16(r1 * ir * bf16_to_f32(__ldg(norm_w + half_d + i))));
        float c = __ldg(cos_tbl + static_cast<ulong>(pos) * static_cast<ulong>(half_d) + i);
        float sn = __ldg(sin_tbl + static_cast<ulong>(pos) * static_cast<ulong>(half_d) + i);
        out_rot[i] = f32_to_bf16(x0 * c - x1 * sn);
        out_rot[half_d + i] = f32_to_bf16(x1 * c + x0 * sn);
        if (write_v) {
            out_v_opt[i] = f32_to_bf16(r0 * ir);
            out_v_opt[half_d + i] = f32_to_bf16(r1 * ir);
        }
    }
}

__device__ __forceinline__ void q_norm_rope_core(
    const bf16_t* __restrict__ q_in,
    const bf16_t* __restrict__ q_norm_w,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    bf16_t* __restrict__ q_out,
    uint h,
    uint s_idx,
    uint pos,
    uint n_heads,
    uint hd,
    float eps,
    uint tid
) {
    ulong base = (static_cast<ulong>(s_idx) * static_cast<ulong>(n_heads) + static_cast<ulong>(h)) * static_cast<ulong>(hd);
    __shared__ float vec[512];
    __shared__ float sg_sums[8];
    __shared__ float tot_s;
    float sq = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        float v = bf16_to_f32(__ldg(q_in + base + i));
        vec[i] = v;
        sq = fmaf(v, v, sq);
    }
    float ir = tg_inv_rms_256(sq, tid, hd, eps, sg_sums, tot_s);
    qkv_norm_rope_head_store(vec, q_norm_w, cos_tbl, sin_tbl, q_out + base, nullptr, pos, hd >> 1, ir, false, tid);
}

__device__ __forceinline__ void qkv_norm_rope_core(
    const bf16_t* __restrict__ qkv,
    const bf16_t* __restrict__ q_norm_w,
    const bf16_t* __restrict__ k_norm_w,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    bf16_t* q_out,
    bf16_t* k_dst,
    bf16_t* v_dst,
    uint h_slot,
    uint s_idx,
    uint pos,
    uint kv_row,
    uint n_heads,
    uint kv_heads,
    uint hd,
    uint k_eq_v,
    float eps,
    uint tid
) {
    uint total_heads = n_heads + ((k_eq_v != 0u) ? kv_heads : (2u * kv_heads));
    ulong in_base = (static_cast<ulong>(s_idx) * static_cast<ulong>(total_heads) + static_cast<ulong>(h_slot)) * static_cast<ulong>(hd);
    __shared__ float vec[512];
    __shared__ float sg_sums[8];
    __shared__ float tot_s;
    float sq = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        float v = bf16_to_f32(__ldg(qkv + in_base + i));
        vec[i] = v;
        sq = fmaf(v, v, sq);
    }
    float ir = tg_inv_rms_256(sq, tid, hd, eps, sg_sums, tot_s);

    uint half_d = hd >> 1;
    if (h_slot < n_heads) {
        ulong out_base = (static_cast<ulong>(s_idx) * static_cast<ulong>(n_heads) + static_cast<ulong>(h_slot)) * static_cast<ulong>(hd);
        qkv_norm_rope_head_store(vec, q_norm_w, cos_tbl, sin_tbl, q_out + out_base, nullptr, pos, half_d, ir, false, tid);
    } else if (h_slot < n_heads + kv_heads) {
        uint kvh = h_slot - n_heads;
        ulong out_base = (static_cast<ulong>(kv_row) * static_cast<ulong>(kv_heads) + static_cast<ulong>(kvh)) * static_cast<ulong>(hd);
        qkv_norm_rope_head_store(vec, k_norm_w, cos_tbl, sin_tbl, k_dst + out_base, v_dst + out_base, pos, half_d, ir, k_eq_v != 0u, tid);
    } else {
        uint kvh = h_slot - n_heads - kv_heads;
        ulong out_base = (static_cast<ulong>(kv_row) * static_cast<ulong>(kv_heads) + static_cast<ulong>(kvh)) * static_cast<ulong>(hd);
        for (uint i = tid; i < hd; i += 256u) v_dst[out_base + i] = f32_to_bf16(vec[i] * ir);
    }
}

TENSA_KERNEL qkv_norm_rope_split_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ qkv,
    const bf16_t* __restrict__ q_norm_w,
    const bf16_t* __restrict__ k_norm_w,
    const uint* __restrict__ pos_ids,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    bf16_t* __restrict__ q_out,
    bf16_t* __restrict__ k_out,
    bf16_t* __restrict__ v_out,
    QkvNormRopeSplitParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint total_heads = p.n_heads + ((p.k_eq_v != 0u) ? p.kv_heads : (2u * p.kv_heads));
    if (tgid.x >= total_heads || tgid.y >= p.s) return;
    qkv_norm_rope_core(
        qkv, q_norm_w, k_norm_w, cos_tbl, sin_tbl, q_out, k_out, v_out,
        tgid.x, tgid.y, pos_ids[tgid.y], tgid.y,
        p.n_heads, p.kv_heads, p.head_dim, p.k_eq_v, p.eps, thread_index_in_threadgroup()
    );
}

// ---------------------------------------------------------------------------
// 6. Elementwise Split-GeGLU, Clamp, Residual Add, Scale, Row Gather
// ---------------------------------------------------------------------------

TENSA_KERNEL geglu_split_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ gate_up,
    bf16_t* __restrict__ out,
    GegluSplitParams p
) {
    uint3 gid = thread_position_in_grid();
    uint i = gid.x;
    uint m = gid.y;
    if (i >= p.inter || m >= p.m) return;
    ulong row2 = static_cast<ulong>(m) * static_cast<ulong>(p.inter) * 2ull;
    float g = bf16_to_f32(__ldg(gate_up + row2 + i));
    float u = bf16_to_f32(__ldg(gate_up + row2 + p.inter + i));
    out[static_cast<ulong>(m) * p.inter + i] = f32_to_bf16(gelu_pytorch_tanh_clamped(g) * u);
}

TENSA_KERNEL clamp_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ x,
    bf16_t* __restrict__ out,
    ClampParams p
) {
    uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    out[gid] = f32_to_bf16(clamp_f(bf16_to_f32(__ldg(x + gid)), p.lo, p.hi));
}

TENSA_KERNEL residual_add_scaled_bf16(
    TENSA_GRID_PARAM,
    bf16_t* __restrict__ hidden,
    const bf16_t* __restrict__ delta,
    ElemParams p
) {
    uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    hidden[gid] = f32_to_bf16((bf16_to_f32(hidden[gid]) + bf16_to_f32(__ldg(delta + gid))) * p.scalar);
}

TENSA_KERNEL scale_inplace_bf16(
    TENSA_GRID_PARAM,
    bf16_t* __restrict__ x,
    ElemParams p
) {
    uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    x[gid] = f32_to_bf16(bf16_to_f32(x[gid]) * p.scalar);
}

TENSA_KERNEL gather_rows_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ src,
    const uint* __restrict__ row_indices,
    bf16_t* __restrict__ dst,
    GatherRowsParams p
) {
    uint3 gid = thread_position_in_grid();
    uint col = gid.x;
    uint r = gid.y;
    uint slice = gid.z;
    if (col >= p.width || r >= p.num_rows) return;
    uint src_row = row_indices[r];
    ulong src_idx = static_cast<ulong>(slice) * p.src_layer_stride + static_cast<ulong>(src_row) * p.width + col;
    ulong dst_idx = static_cast<ulong>(slice) * p.dst_layer_stride + static_cast<ulong>(r) * p.width + col;
    dst[dst_idx] = src[src_idx];
}

// ---------------------------------------------------------------------------
// 7. Zero-Barrier L2-Cached GQA-Native SDPA Helpers (`prefix_bidir`, `bidir_window`,
//    `shared_prefix`, `causal_ring`)
// ---------------------------------------------------------------------------

template <bool RING_MOD>
__device__ __forceinline__ void sdpa_warp_scan_range(
    const float4 (&q_reg)[4],
    const bf16_t* __restrict__ k_src,
    const bf16_t* __restrict__ v_src,
    uint k_start,
    uint k_end,
    uint ring_capacity,
    uint kv_heads,
    uint kvh,
    uint head_dim,
    uint v4_per_lane,
    float scale,
    float4 (&acc)[4],
    float& m_max,
    float& l_sum,
    bool& has_any,
    uint lane
) {
    for (uint ki = k_start; ki < k_end; ++ki) {
        uint phys = (RING_MOD && ring_capacity > 0u) ? (ki % ring_capacity) : ki;
        ulong kv_off = (static_cast<ulong>(phys) * kv_heads + kvh) * head_dim;
        const bf16_t* k_ptr = k_src + kv_off;
        const bf16_t* v_ptr = v_src + kv_off;

        float dot_val = 0.0f;
        for (uint j = 0u; j < v4_per_lane; ++j) {
            dot_val += tensa_dot4(q_reg[j], bf16x4_to_f32x4(k_ptr + (lane + j * 32u) * 4u));
        }
        float score = simd_sum(dot_val) * scale;
        float m_new = has_any ? fmaxf(m_max, score) : score;
        float alpha = has_any ? expf(m_max - m_new) : 0.0f;
        float w = expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, w);
        m_max = m_new;
        has_any = true;

        for (uint j = 0u; j < v4_per_lane; ++j) {
            f32x4_fma(acc[j], alpha, w, bf16x4_to_f32x4(v_ptr + (lane + j * 32u) * 4u));
        }
    }
}

__device__ __forceinline__ void sdpa_warp_init_q(
    const bf16_t* __restrict__ q,
    uint q_idx,
    uint h,
    uint n_heads,
    uint head_dim,
    uint v4_per_lane,
    uint lane,
    float4 (&q_reg)[4],
    float4 (&acc)[4]
) {
    const bf16_t* q_ptr = q + (static_cast<ulong>(q_idx) * n_heads + h) * head_dim;
    for (uint j = 0u; j < v4_per_lane; ++j) {
        q_reg[j] = bf16x4_to_f32x4(q_ptr + (lane + j * 32u) * 4u);
        acc[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

__device__ __forceinline__ void sdpa_warp_store_o(
    bf16_t* __restrict__ out,
    uint q_idx,
    uint h,
    uint n_heads,
    uint head_dim,
    uint v4_per_lane,
    uint lane,
    const float4 (&acc)[4],
    float l_sum
) {
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint2* o_ptr = reinterpret_cast<uint2*>(out + (static_cast<ulong>(q_idx) * n_heads + h) * head_dim);
    for (uint j = 0u; j < v4_per_lane; ++j) {
        o_ptr[lane + j * 32u] = f32x4_to_bf16x4(
            make_float4(acc[j].x * inv_l, acc[j].y * inv_l, acc[j].z * inv_l, acc[j].w * inv_l)
        );
    }
}

TENSA_KERNEL prefix_bidir_sdpa_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    PrefixBidirSdpaParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x;
    uint q_idx = tgid.y * 4u + threadIdx.y;
    uint h = tgid.z;
    if (q_idx >= p.q_len || h >= p.n_heads) return;
    uint kvh = h / (p.n_heads / p.kv_heads);
    uint v4_per_lane = p.head_dim >> 7;
    float4 q_reg[4], acc[4];
    sdpa_warp_init_q(q, q_idx, h, p.n_heads, p.head_dim, v4_per_lane, lane, q_reg, acc);
    uint k_end = (p.split > 0u && q_idx < p.split) ? p.split : p.kv_len;
    float m_max = -1e30f, l_sum = 0.0f;
    bool has_any = false;
    sdpa_warp_scan_range<false>(
        q_reg, k, v, 0u, k_end, 0u, p.kv_heads, kvh, p.head_dim, v4_per_lane, p.scale,
        acc, m_max, l_sum, has_any, lane
    );
    sdpa_warp_store_o(out, q_idx, h, p.n_heads, p.head_dim, v4_per_lane, lane, acc, l_sum);
}

TENSA_KERNEL bidir_window_sdpa_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    BidirWindowSdpaParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x;
    uint q_idx = tgid.y * 4u + threadIdx.y;
    uint h = tgid.z;
    if (q_idx >= p.q_len || h >= p.n_heads) return;
    uint kvh = h / (p.n_heads / p.kv_heads);
    uint v4_per_lane = p.head_dim >> 7;
    float4 q_reg[4], acc[4];
    sdpa_warp_init_q(q, q_idx, h, p.n_heads, p.head_dim, v4_per_lane, lane, q_reg, acc);
    uint k_start = (p.sliding_window > 0u && q_idx > p.sliding_window) ? (q_idx - p.sliding_window) : 0u;
    uint k_end = (p.sliding_window > 0u) ? min(p.kv_len, q_idx + p.sliding_window + 1u) : p.kv_len;
    float m_max = -1e30f, l_sum = 0.0f;
    bool has_any = false;
    sdpa_warp_scan_range<false>(
        q_reg, k, v, k_start, k_end, 0u, p.kv_heads, kvh, p.head_dim, v4_per_lane, p.scale,
        acc, m_max, l_sum, has_any, lane
    );
    sdpa_warp_store_o(out, q_idx, h, p.n_heads, p.head_dim, v4_per_lane, lane, acc, l_sum);
}

TENSA_KERNEL shared_prefix_sdpa_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k_state,
    const bf16_t* __restrict__ v_state,
    const bf16_t* __restrict__ k_q,
    const bf16_t* __restrict__ v_q,
    const uint* __restrict__ q_owner,
    const uint* __restrict__ q_starts,
    const uint* __restrict__ q_lens,
    bf16_t* __restrict__ out,
    SharedPrefixSdpaParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x;
    uint q_idx = tgid.y * 4u + threadIdx.y;
    uint h = tgid.z;
    if (q_idx >= p.total_q_tokens || h >= p.n_heads) return;
    uint kvh = h / (p.n_heads / p.kv_heads);
    uint v4_per_lane = p.head_dim >> 7;
    float4 q_reg[4], acc[4];
    sdpa_warp_init_q(q, q_idx, h, p.n_heads, p.head_dim, v4_per_lane, lane, q_reg, acc);
    float m_max = -1e30f, l_sum = 0.0f;
    bool has_any = false;
    sdpa_warp_scan_range<false>(
        q_reg, k_state, v_state, 0u, p.state_len, 0u, p.kv_heads, kvh, p.head_dim, v4_per_lane, p.scale,
        acc, m_max, l_sum, has_any, lane
    );
    uint owner = q_owner[q_idx];
    uint q_start = q_starts[owner];
    sdpa_warp_scan_range<false>(
        q_reg, k_q, v_q, q_start, q_start + q_lens[owner], 0u, p.kv_heads, kvh, p.head_dim, v4_per_lane, p.scale,
        acc, m_max, l_sum, has_any, lane
    );
    sdpa_warp_store_o(out, q_idx, h, p.n_heads, p.head_dim, v4_per_lane, lane, acc, l_sum);
}

// ---------------------------------------------------------------------------
// 11. Gemma 4 Vision Tower Fused Kernels + SM80 Tensor Core FlashAttention-2
// ---------------------------------------------------------------------------

TENSA_KERNEL vision_patch_pos_add_bf16(
    TENSA_GRID_PARAM,
    bf16_t* __restrict__ hidden,
    const bf16_t* __restrict__ pos_table,
    VisionPosAddParams p
) {
    uint3 gid = thread_position_in_grid();
    uint d = gid.x;
    uint patch = gid.y;
    uint num_patches = p.patch_w * p.patch_h;
    if (d >= p.hidden_size || patch >= num_patches) return;

    uint px = patch % p.patch_w;
    uint py = patch / p.patch_w;
    ulong axis_stride = static_cast<ulong>(p.pos_table_len) * p.hidden_size;
    float ex = bf16_to_f32(__ldg(pos_table + static_cast<ulong>(px) * p.hidden_size + d));
    float ey = bf16_to_f32(__ldg(pos_table + axis_stride + static_cast<ulong>(py) * p.hidden_size + d));
    ulong h_idx = static_cast<ulong>(patch) * p.hidden_size + d;
    hidden[h_idx] = f32_to_bf16(bf16_to_f32(hidden[h_idx]) + bf16_to_f32(f32_to_bf16(ex + ey)));
}

// Fused Vision QKV output-clamp + per-head RMSNorm + 2D Axial RoPE + Split
// Block: (32, 3, 1), Grid: (heads, patch_w * patch_h, 1)
TENSA_KERNEL vision_qkv_clamp_norm_rope_split_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ qkv,
    const bf16_t* __restrict__ q_norm_w,
    const bf16_t* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    bf16_t* __restrict__ q_out,
    bf16_t* __restrict__ k_out,
    bf16_t* __restrict__ v_out,
    VisionQkvSplitParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x;
    uint sg_id = threadIdx.y;
    uint h = tgid.x;
    uint patch = tgid.y;
    uint num_patches = p.patch_w * p.patch_h;
    if (h >= p.heads || patch >= num_patches || sg_id >= 3u) return;

    uint hd = p.head_dim;
    uint total_heads = p.heads * 3u;
    uint h_slot = sg_id * p.heads + h;
    ulong in_base = (static_cast<ulong>(patch) * total_heads + h_slot) * hd;
    // Head-major layout `[H, N, hd]` for contiguous cache-line L2 loads in FlashAttention-2
    ulong out_base = (static_cast<ulong>(h) * num_patches + patch) * hd;

    float lo = (sg_id == 0u) ? p.q_lo : ((sg_id == 1u) ? p.k_lo : p.v_lo);
    float hi = (sg_id == 0u) ? p.q_hi : ((sg_id == 1u) ? p.k_hi : p.v_hi);

    float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        uint c = lane + j * 32u;
        if (c < hd) {
            float v = bf16_to_f32(f32_to_bf16(clamp_f(bf16_to_f32(__ldg(qkv + in_base + c)), lo, hi)));
            vals[j] = v;
            sq = fmaf(v, v, sq);
        }
    }
    float inv_rms = rsqrtf(simd_sum(sq) / float(hd) + p.eps);

    if (sg_id == 2u) {
        for (uint j = 0u; j < 4u; ++j) {
            uint c = lane + j * 32u;
            if (c < hd) v_out[out_base + c] = f32_to_bf16(vals[j] * inv_rms);
        }
        return;
    }

    __shared__ float buf[3][128];
    const bf16_t* nw = (sg_id == 0u) ? q_norm_w : k_norm_w;
    for (uint j = 0u; j < 4u; ++j) {
        uint c = lane + j * 32u;
        if (c < hd) {
            buf[sg_id][c] = bf16_to_f32(f32_to_bf16(vals[j] * inv_rms * bf16_to_f32(__ldg(nw + c))));
        }
    }
    __syncwarp();

    uint spatial_dim = hd >> 1;
    uint quarter = spatial_dim >> 1;
    uint px = patch % p.patch_w;
    uint py = patch / p.patch_w;
    bf16_t* dst = (sg_id == 0u) ? q_out : k_out;
    if (lane < quarter) {
        float freq = __ldg(inv_freq + lane);
        float cx, sx, cy, sy;
        sincosf(float(px) * freq, &sx, &cx);
        sincosf(float(py) * freq, &sy, &cy);

        float x0 = buf[sg_id][lane];
        float x1 = buf[sg_id][quarter + lane];
        dst[out_base + lane] = f32_to_bf16(x0 * cx - x1 * sx);
        dst[out_base + quarter + lane] = f32_to_bf16(x1 * cx + x0 * sx);

        float y0 = buf[sg_id][spatial_dim + lane];
        float y1 = buf[sg_id][spatial_dim + quarter + lane];
        dst[out_base + spatial_dim + lane] = f32_to_bf16(y0 * cy - y1 * sy);
        dst[out_base + spatial_dim + quarter + lane] = f32_to_bf16(y1 * cy + y0 * sy);
    }
}

TENSA_KERNEL vision_geglu_clamped_split_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ gate_up,
    bf16_t* __restrict__ out,
    VisionGegluSplitParams p
) {
    uint3 gid = thread_position_in_grid();
    uint i = gid.x;
    uint m = gid.y;
    if (i >= p.inter || m >= p.m) return;
    ulong row2 = static_cast<ulong>(m) * static_cast<ulong>(p.inter) * 2ull;
    float g = bf16_to_f32(f32_to_bf16(clamp_f(bf16_to_f32(__ldg(gate_up + row2 + i)), p.gate_lo, p.gate_hi)));
    float u = bf16_to_f32(f32_to_bf16(clamp_f(bf16_to_f32(__ldg(gate_up + row2 + p.inter + i)), p.up_lo, p.up_hi)));
    float act = bf16_to_f32(f32_to_bf16(gelu_pytorch_tanh_clamped(g) * u));
    out[static_cast<ulong>(m) * p.inter + i] = f32_to_bf16(clamp_f(act, p.out_lo, p.out_hi));
}

TENSA_KERNEL vision_rope_2d_bf16(
    TENSA_GRID_PARAM,
    bf16_t* __restrict__ x,
    const float* __restrict__ inv_freq,
    VisionRope2dParams p
) {
    uint3 gid = thread_position_in_grid();
    uint spatial_dim = p.head_dim >> 1;
    uint quarter = spatial_dim >> 1;
    uint j = gid.x;
    uint h = gid.y;
    uint patch = gid.z;
    uint num_patches = p.patch_w * p.patch_h;
    if (j >= quarter || h >= p.heads || patch >= num_patches) return;

    uint px = patch % p.patch_w;
    uint py = patch / p.patch_w;
    float freq = __ldg(inv_freq + j);
    float cx, sx, cy, sy;
    sincosf(float(px) * freq, &sx, &cx);
    sincosf(float(py) * freq, &sy, &cy);

    ulong base = (static_cast<ulong>(patch) * p.heads + h) * p.head_dim;
    float x0 = bf16_to_f32(x[base + j]);
    float x1 = bf16_to_f32(x[base + quarter + j]);
    x[base + j] = f32_to_bf16(x0 * cx - x1 * sx);
    x[base + quarter + j] = f32_to_bf16(x1 * cx + x0 * sx);

    float y0 = bf16_to_f32(x[base + spatial_dim + j]);
    float y1 = bf16_to_f32(x[base + spatial_dim + quarter + j]);
    x[base + spatial_dim + j] = f32_to_bf16(y0 * cy - y1 * sy);
    x[base + spatial_dim + quarter + j] = f32_to_bf16(y1 * cy + y0 * sy);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// SM80+ Tensor Core FlashAttention-2 Bidirectional ViT SDPA (`head_dim == 64`):
// 4 warps = 128 threads, BQ = 64 (16 queries/warp), BK = 32.
// Q[16,64], S[16,32], P[16,32], and O[16,64] stay 100% in registers; only sK[32,64] and
// sV[32,64] (8 KiB total) touch shared memory!
// Block: (128, 1, 1), Grid: (1, ceil(seq_len / 64), n_heads)
TENSA_KERNEL_BOUNDS(128, 4) vision_bidir_sdpa_d64_nax_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    VisionSdpaParams p
) {
    constexpr uint BQ = 64u;
    constexpr uint BK = 32u;
    constexpr uint D = 64u;
    uint3 tgid = threadgroup_position_in_grid();
    uint tid = thread_index_in_threadgroup();
    uint warp_id = tid >> 5;
    uint lane = tid & 31u;
    uint gid = lane >> 2;   // 0..7
    uint tid4 = lane & 3u;  // 0..3

    uint h = tgid.z;
    uint q0 = tgid.y * BQ;
    if (h >= p.n_heads || q0 >= p.seq_len) return;

    ulong head_stride = static_cast<ulong>(p.seq_len) * D;
    const bf16_t* q_head = q + static_cast<ulong>(h) * head_stride;
    const bf16_t* k_head = k + static_cast<ulong>(h) * head_stride;
    const bf16_t* v_head = v + static_cast<ulong>(h) * head_stride;

    // Load warp's Q[16, 64] into 4 x m16n8k16 A-fragments once (100% register resident!)
    uint q_frag[4][4];
    uint wr0 = q0 + warp_id * 16u + gid;
    uint wr1 = wr0 + 8u;
#pragma unroll
    for (uint kt = 0u; kt < 4u; ++kt) {
        uint c0 = kt * 16u + tid4 * 2u;
        uint c1 = c0 + 8u;
        if (wr0 < p.seq_len) {
            const bf16_t* qp0 = q_head + static_cast<ulong>(wr0) * D;
            q_frag[kt][0] = tensa_pack_bf16x2(__ldg(qp0 + c0), __ldg(qp0 + c0 + 1u));
            q_frag[kt][2] = tensa_pack_bf16x2(__ldg(qp0 + c1), __ldg(qp0 + c1 + 1u));
        } else {
            q_frag[kt][0] = 0u;
            q_frag[kt][2] = 0u;
        }
        if (wr1 < p.seq_len) {
            const bf16_t* qp1 = q_head + static_cast<ulong>(wr1) * D;
            q_frag[kt][1] = tensa_pack_bf16x2(__ldg(qp1 + c0), __ldg(qp1 + c0 + 1u));
            q_frag[kt][3] = tensa_pack_bf16x2(__ldg(qp1 + c1), __ldg(qp1 + c1 + 1u));
        } else {
            q_frag[kt][1] = 0u;
            q_frag[kt][3] = 0u;
        }
    }

    float o_acc[8][4];
#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }
    float m_row0 = -1e30f, m_row1 = -1e30f;
    float l_row0 = 0.0f, l_row1 = 0.0f;

    __shared__ bf16_t sK[BK * D];
    __shared__ bf16_t sV[BK * D];

    for (uint k0 = 0u; k0 < p.seq_len; k0 += BK) {
        uint tile_len = min(BK, p.seq_len - k0);
        // 128 threads asynchronously load contiguous [32, 64] K and V tiles via cp.async!
#pragma unroll
        for (uint step = 0u; step < 2u; ++step) {
            uint idx = tid + step * 128u;
            uint row = idx >> 3;
            uint col8 = (idx & 7u) << 3;
            bool pred = (row < tile_len);
            ulong kv_off = static_cast<ulong>(k0 + (pred ? row : 0u)) * D + col8;
            tensa_cp_async_16_z(sK + row * D + col8, k_head + kv_off, pred);
            tensa_cp_async_16_z(sV + row * D + col8, v_head + kv_off, pred);
        }
        tensa_cp_async_commit();
        tensa_cp_async_wait_all();
        __syncthreads();

        // 1. Tensor Core S[16, 32] = Q[16, 64] @ K[32, 64]^T
        float s_acc[4][4];
#pragma unroll
        for (uint nt = 0u; nt < 4u; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
        }
#pragma unroll
        for (uint kt = 0u; kt < 4u; ++kt) {
            uint kc0 = kt * 16u + tid4 * 2u;
            uint kc1 = kc0 + 8u;
#pragma unroll
            for (uint nt = 0u; nt < 4u; ++nt) {
                uint kr = nt * 8u + gid;
                uint b_frag[2];
                b_frag[0] = tensa_pack_bf16x2(sK[kr * D + kc0], sK[kr * D + kc0 + 1u]);
                b_frag[1] = tensa_pack_bf16x2(sK[kr * D + kc1], sK[kr * D + kc1 + 1u]);
                tensa_mma_m16n8k16_bf16(s_acc[nt], q_frag[kt], b_frag, s_acc[nt]);
            }
        }

        // 2. Register-local online softmax across the 4 lanes owning each row!
        float tmax0 = -1e30f;
        float tmax1 = -1e30f;
#pragma unroll
        for (uint nt = 0u; nt < 4u; ++nt) {
            uint col0 = nt * 8u + tid4 * 2u;
            uint col1 = col0 + 1u;
            s_acc[nt][0] = (k0 + col0 < p.seq_len) ? (s_acc[nt][0] * p.scale) : -1e30f;
            s_acc[nt][1] = (k0 + col1 < p.seq_len) ? (s_acc[nt][1] * p.scale) : -1e30f;
            s_acc[nt][2] = (k0 + col0 < p.seq_len) ? (s_acc[nt][2] * p.scale) : -1e30f;
            s_acc[nt][3] = (k0 + col1 < p.seq_len) ? (s_acc[nt][3] * p.scale) : -1e30f;
            tmax0 = fmaxf(tmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            tmax1 = fmaxf(tmax1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        // Reduce across the 4 lanes in the same row group (xor 1, xor 2)
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(TENSA_FULL_MASK, tmax0, 1));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(TENSA_FULL_MASK, tmax0, 2));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(TENSA_FULL_MASK, tmax1, 1));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(TENSA_FULL_MASK, tmax1, 2));

        float m_new0 = (k0 == 0u) ? tmax0 : fmaxf(m_row0, tmax0);
        float m_new1 = (k0 == 0u) ? tmax1 : fmaxf(m_row1, tmax1);
        float alpha0 = (k0 == 0u) ? 0.0f : expf(m_row0 - m_new0);
        float alpha1 = (k0 == 0u) ? 0.0f : expf(m_row1 - m_new1);
        m_row0 = m_new0;
        m_row1 = m_new1;

        float tsum0 = 0.0f;
        float tsum1 = 0.0f;
        uint p_frag[2][4];
#pragma unroll
        for (uint nt = 0u; nt < 4u; ++nt) {
            uint col0 = nt * 8u + tid4 * 2u;
            uint col1 = col0 + 1u;
            float p00 = (k0 + col0 < p.seq_len) ? expf(s_acc[nt][0] - m_new0) : 0.0f;
            float p01 = (k0 + col1 < p.seq_len) ? expf(s_acc[nt][1] - m_new0) : 0.0f;
            float p10 = (k0 + col0 < p.seq_len) ? expf(s_acc[nt][2] - m_new1) : 0.0f;
            float p11 = (k0 + col1 < p.seq_len) ? expf(s_acc[nt][3] - m_new1) : 0.0f;
            tsum0 += p00 + p01;
            tsum1 += p10 + p11;
            uint kt = nt >> 1;
            uint sub = (nt & 1u) << 1;
            p_frag[kt][sub + 0u] = tensa_f32x2_to_bf16x2(p00, p01);
            p_frag[kt][sub + 1u] = tensa_f32x2_to_bf16x2(p10, p11);
        }
        tsum0 += __shfl_xor_sync(TENSA_FULL_MASK, tsum0, 1);
        tsum0 += __shfl_xor_sync(TENSA_FULL_MASK, tsum0, 2);
        tsum1 += __shfl_xor_sync(TENSA_FULL_MASK, tsum1, 1);
        tsum1 += __shfl_xor_sync(TENSA_FULL_MASK, tsum1, 2);
        l_row0 = fmaf(l_row0, alpha0, tsum0);
        l_row1 = fmaf(l_row1, alpha1, tsum1);

        // Rescale running O accumulator
#pragma unroll
        for (uint nt = 0u; nt < 8u; ++nt) {
            o_acc[nt][0] *= alpha0;
            o_acc[nt][1] *= alpha0;
            o_acc[nt][2] *= alpha1;
            o_acc[nt][3] *= alpha1;
        }

        // 3. Tensor Core O[16, 64] += P[16, 32] @ V[32, 64]
#pragma unroll
        for (uint kt = 0u; kt < 2u; ++kt) {
            uint vk0 = kt * 16u + tid4 * 2u;
            uint vk1 = vk0 + 8u;
#pragma unroll
            for (uint nt = 0u; nt < 8u; ++nt) {
                uint vc = nt * 8u + gid;
                uint b_frag[2];
                b_frag[0] = tensa_pack_bf16x2(sV[vk0 * D + vc], sV[(vk0 + 1u) * D + vc]);
                b_frag[1] = tensa_pack_bf16x2(sV[vk1 * D + vc], sV[(vk1 + 1u) * D + vc]);
                tensa_mma_m16n8k16_bf16(o_acc[nt], p_frag[kt], b_frag, o_acc[nt]);
            }
        }
        __syncthreads();
    }

    float inv0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    float inv1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        uint col = nt * 8u + tid4 * 2u;
        if (wr0 < p.seq_len) {
            bf16_t* dst0 = out + (static_cast<ulong>(wr0) * p.n_heads + h) * D + col;
            *reinterpret_cast<uint*>(dst0) = tensa_f32x2_to_bf16x2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
        }
        if (wr1 < p.seq_len) {
            bf16_t* dst1 = out + (static_cast<ulong>(wr1) * p.n_heads + h) * D + col;
            *reinterpret_cast<uint*>(dst1) = tensa_f32x2_to_bf16x2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
        }
    }
}
#endif

// Portable fallback tiled ViT SDPA (`head_dim == 64`)
TENSA_KERNEL vision_bidir_sdpa_d64_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    VisionSdpaParams p
) {
    constexpr uint BK = 32u;
    constexpr uint Q_PER_SG = 4u;
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x;
    uint sg_id = threadIdx.y;
    uint h = tgid.z;
    if (h >= p.n_heads) return;

    ulong head_stride = static_cast<ulong>(p.seq_len) * 64ull;
    const bf16_t* q_head = q + static_cast<ulong>(h) * head_stride;
    const bf16_t* k_head = k + static_cast<ulong>(h) * head_stride;
    const bf16_t* v_head = v + static_cast<ulong>(h) * head_stride;

    uint q_base = tgid.y * 32u + sg_id * Q_PER_SG;
    float2 q_reg[Q_PER_SG];
    float2 acc[Q_PER_SG];
    float m_max[Q_PER_SG];
    float l_sum[Q_PER_SG];
    bool valid[Q_PER_SG];

    for (uint r = 0u; r < Q_PER_SG; ++r) {
        uint qi = q_base + r;
        valid[r] = (qi < p.seq_len);
        acc[r] = make_float2(0.0f, 0.0f);
        m_max[r] = -1e30f;
        l_sum[r] = 0.0f;
        if (valid[r]) {
            ulong q_off = static_cast<ulong>(qi) * 64ull;
            q_reg[r] = make_float2(bf16_to_f32(__ldg(q_head + q_off + lane)), bf16_to_f32(__ldg(q_head + q_off + 32u + lane)));
        } else {
            q_reg[r] = make_float2(0.0f, 0.0f);
        }
    }

    __shared__ bf16_t sK[BK * 64u];
    __shared__ bf16_t sV[BK * 64u];
    uint tid = sg_id * 32u + lane;
    bool has_any = false;

    for (uint k0 = 0u; k0 < p.seq_len; k0 += BK) {
        uint tile_len = min(BK, p.seq_len - k0);
        if (tid < tile_len * 8u) {
            uint row = tid >> 3;
            uint col8 = (tid & 7u) << 3;
            ulong kv_off = static_cast<ulong>(k0 + row) * 64ull + col8;
            *reinterpret_cast<uint4*>(sK + row * 64u + col8) = __ldg(reinterpret_cast<const uint4*>(k_head + kv_off));
            *reinterpret_cast<uint4*>(sV + row * 64u + col8) = __ldg(reinterpret_cast<const uint4*>(v_head + kv_off));
        }
        __syncthreads();

        for (uint ki = 0u; ki < tile_len; ++ki) {
            uint row_off = ki * 64u;
            float2 kv = make_float2(bf16_to_f32(sK[row_off + lane]), bf16_to_f32(sK[row_off + 32u + lane]));
            float2 vv = make_float2(bf16_to_f32(sV[row_off + lane]), bf16_to_f32(sV[row_off + 32u + lane]));
            for (uint r = 0u; r < Q_PER_SG; ++r) {
                float dot_val = fmaf(q_reg[r].x, kv.x, q_reg[r].y * kv.y);
                float score = simd_sum(dot_val) * p.scale;
                float m_new = has_any ? fmaxf(m_max[r], score) : score;
                float alpha = has_any ? expf(m_max[r] - m_new) : 0.0f;
                float w = expf(score - m_new);
                l_sum[r] = fmaf(l_sum[r], alpha, w);
                m_max[r] = m_new;
                acc[r].x = fmaf(acc[r].x, alpha, w * vv.x);
                acc[r].y = fmaf(acc[r].y, alpha, w * vv.y);
            }
            has_any = true;
        }
        __syncthreads();
    }

    for (uint r = 0u; r < Q_PER_SG; ++r) {
        if (valid[r]) {
            float inv_l = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
            ulong o_off = (static_cast<ulong>(q_base + r) * p.n_heads + h) * 64ull;
            out[o_off + lane] = f32_to_bf16(acc[r].x * inv_l);
            out[o_off + 32u + lane] = f32_to_bf16(acc[r].y * inv_l);
        }
    }
}

TENSA_KERNEL vision_bidir_sdpa_general_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    VisionSdpaParams p
) {
    constexpr uint BK = 32u;
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x;
    uint sg_id = threadIdx.y;
    uint h = tgid.z;
    if (h >= p.n_heads) return;

    uint q_idx = tgid.y * 8u + sg_id;
    bool active = (q_idx < p.seq_len);
    uint hd = p.head_dim;
    ulong head_stride = static_cast<ulong>(p.seq_len) * hd;
    const bf16_t* q_head = q + static_cast<ulong>(h) * head_stride;
    const bf16_t* k_head = k + static_cast<ulong>(h) * head_stride;
    const bf16_t* v_head = v + static_cast<ulong>(h) * head_stride;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        ulong q_off = static_cast<ulong>(q_idx) * hd;
        for (uint j = 0u; j < 4u; ++j) {
            uint c = lane + j * 32u;
            if (c < hd) q_reg[j] = bf16_to_f32(__ldg(q_head + q_off + c));
        }
    }

    __shared__ bf16_t sK[BK * 128u];
    __shared__ bf16_t sV[BK * 128u];
    uint tid = sg_id * 32u + lane;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    bool has_any = false;

    for (uint k0 = 0u; k0 < p.seq_len; k0 += BK) {
        uint tile_len = min(BK, p.seq_len - k0);
        for (uint idx = tid; idx < tile_len * hd; idx += 256u) {
            uint row = idx / hd;
            uint col = idx % hd;
            ulong kv_off = static_cast<ulong>(k0 + row) * hd + col;
            sK[row * hd + col] = __ldg(k_head + kv_off);
            sV[row * hd + col] = __ldg(v_head + kv_off);
        }
        __syncthreads();

        if (active) {
            for (uint ki = 0u; ki < tile_len; ++ki) {
                uint row_off = ki * hd;
                float dot_val = 0.0f;
                for (uint j = 0u; j < 4u; ++j) {
                    uint c = lane + j * 32u;
                    if (c < hd) dot_val = fmaf(q_reg[j], bf16_to_f32(sK[row_off + c]), dot_val);
                }
                float score = simd_sum(dot_val) * p.scale;
                float m_new = has_any ? fmaxf(m_max, score) : score;
                float alpha = has_any ? expf(m_max - m_new) : 0.0f;
                float w = expf(score - m_new);
                l_sum = fmaf(l_sum, alpha, w);
                m_max = m_new;
                has_any = true;
                for (uint j = 0u; j < 4u; ++j) {
                    uint c = lane + j * 32u;
                    if (c < hd) acc[j] = fmaf(acc[j], alpha, w * bf16_to_f32(sV[row_off + c]));
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        ulong o_off = (static_cast<ulong>(q_idx) * p.n_heads + h) * hd;
        for (uint j = 0u; j < 4u; ++j) {
            uint c = lane + j * 32u;
            if (c < hd) out[o_off + c] = f32_to_bf16(acc[j] * inv_l);
        }
    }
}

TENSA_KERNEL vision_pool_scale_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ hidden,
    const float* __restrict__ std_bias,
    const float* __restrict__ std_scale,
    bf16_t* __restrict__ out,
    VisionPoolParams p
) {
    uint3 gid = thread_position_in_grid();
    uint d = gid.x;
    uint soft_idx = gid.y;
    uint soft_w = p.patch_w / p.kernel_sz;
    uint soft_h = p.patch_h / p.kernel_sz;
    uint num_soft = soft_w * soft_h;
    if (d >= p.hidden_size || soft_idx >= num_soft) return;

    uint sx = soft_idx % soft_w;
    uint sy = soft_idx / soft_w;
    uint py0 = sy * p.kernel_sz;
    uint px0 = sx * p.kernel_sz;

    float sum = 0.0f;
    for (uint dy = 0u; dy < p.kernel_sz; ++dy) {
        for (uint dx = 0u; dx < p.kernel_sz; ++dx) {
            uint patch = (py0 + dy) * p.patch_w + (px0 + dx);
            sum += bf16_to_f32(__ldg(hidden + static_cast<ulong>(patch) * p.hidden_size + d));
        }
    }
    float k2 = float(p.kernel_sz * p.kernel_sz);
    float pooled = bf16_to_f32(f32_to_bf16(sum / k2)) * p.root_hidden;
    if (p.standardize != 0u) {
        pooled = (pooled - __ldg(std_bias + d)) * __ldg(std_scale + d);
    }
    out[static_cast<ulong>(soft_idx) * p.hidden_size + d] = f32_to_bf16(pooled);
}

// ---------------------------------------------------------------------------
// 12. MQA-8 SM80+ Tensor Core FlashAttention-2 for Text Decider SDPA (D=256/512)
// Processes ALL 8 query heads of 1 query simultaneously per CTA (128 threads = 4 warps
// splitting D), sharing a single cp.async K/V load (8x less K/V VRAM traffic + full TC MMA!).
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <uint D>
__device__ __forceinline__ void mqa8_tc_sdpa_range(
    const uint (&q_frag)[D / 64][4],
    const bf16_t* __restrict__ k_src,
    const bf16_t* __restrict__ v_src,
    uint range_start,
    uint range_end,
    float scale,
    bf16_t* sK,
    bf16_t* sV,
    float (&sS)[4][128],
    float (&o_acc)[D / 32][4],
    float& m_row,
    float& l_row,
    bool& has_any,
    uint tid,
    uint warp_id,
    uint gid,
    uint tid4
) {
    constexpr uint BK = 16u;
    constexpr uint D_PER_WARP = D / 4u;
    constexpr uint KT_STEPS = D_PER_WARP / 16u;
    constexpr uint O_TILES = D_PER_WARP / 8u;
    constexpr uint VEC8_PER_ROW = D / 8u;
    constexpr uint TOTAL_VEC8 = BK * VEC8_PER_ROW;
    constexpr uint CP_STEPS = TOTAL_VEC8 / 128u;
    uint d_base = warp_id * D_PER_WARP;

    for (uint k0 = range_start; k0 < range_end; k0 += BK) {
        uint tile_len = min(BK, range_end - k0);
#pragma unroll
        for (uint step = 0u; step < CP_STEPS; ++step) {
            uint idx = tid + step * 128u;
            uint row = idx / VEC8_PER_ROW;
            uint col8 = (idx % VEC8_PER_ROW) * 8u;
            bool pred = (row < tile_len);
            ulong kv_off = static_cast<ulong>(k0 + (pred ? row : 0u)) * D + col8;
            tensa_cp_async_16_z(sK + row * D + col8, k_src + kv_off, pred);
            tensa_cp_async_16_z(sV + row * D + col8, v_src + kv_off, pred);
        }
        tensa_cp_async_commit();
        tensa_cp_async_wait_all();
        __syncthreads();

        // 1. Partial S[8, 16] = Q[8, D/4] @ K[16, D/4]^T on SM80 Tensor Cores
        float s_part[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (uint kt = 0u; kt < KT_STEPS; ++kt) {
            uint kc0 = d_base + kt * 16u + tid4 * 2u;
            uint kc1 = kc0 + 8u;
#pragma unroll
            for (uint nt = 0u; nt < 2u; ++nt) {
                uint kr = nt * 8u + gid;
                uint b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint*>(sK + kr * D + kc0);
                b_frag[1] = *reinterpret_cast<const uint*>(sK + kr * D + kc1);
                tensa_mma_m16n8k16_bf16(s_part[nt], q_frag[kt], b_frag, s_part[nt]);
            }
        }
        uint col0 = tid4 * 2u;
        uint col1 = col0 + 1u;
        uint col2 = 8u + col0;
        uint col3 = 8u + col1;
        sS[warp_id][gid * 16u + col0] = s_part[0][0];
        sS[warp_id][gid * 16u + col1] = s_part[0][1];
        sS[warp_id][gid * 16u + col2] = s_part[1][0];
        sS[warp_id][gid * 16u + col3] = s_part[1][1];
        __syncthreads();

        // 2. Reduce partial S across the 4 D-split warps + register-local online softmax
        float sc0 = (col0 < tile_len)
            ? ((sS[0][gid * 16u + col0] + sS[1][gid * 16u + col0] + sS[2][gid * 16u + col0] + sS[3][gid * 16u + col0]) * scale)
            : -1e30f;
        float sc1 = (col1 < tile_len)
            ? ((sS[0][gid * 16u + col1] + sS[1][gid * 16u + col1] + sS[2][gid * 16u + col1] + sS[3][gid * 16u + col1]) * scale)
            : -1e30f;
        float sc2 = (col2 < tile_len)
            ? ((sS[0][gid * 16u + col2] + sS[1][gid * 16u + col2] + sS[2][gid * 16u + col2] + sS[3][gid * 16u + col2]) * scale)
            : -1e30f;
        float sc3 = (col3 < tile_len)
            ? ((sS[0][gid * 16u + col3] + sS[1][gid * 16u + col3] + sS[2][gid * 16u + col3] + sS[3][gid * 16u + col3]) * scale)
            : -1e30f;

        float tmax = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
        tmax = fmaxf(tmax, __shfl_xor_sync(TENSA_FULL_MASK, tmax, 1));
        tmax = fmaxf(tmax, __shfl_xor_sync(TENSA_FULL_MASK, tmax, 2));

        float m_new = has_any ? fmaxf(m_row, tmax) : tmax;
        float alpha = has_any ? expf(m_row - m_new) : 0.0f;
        m_row = m_new;
        has_any = true;

        float p0 = (col0 < tile_len) ? expf(sc0 - m_new) : 0.0f;
        float p1 = (col1 < tile_len) ? expf(sc1 - m_new) : 0.0f;
        float p2 = (col2 < tile_len) ? expf(sc2 - m_new) : 0.0f;
        float p3 = (col3 < tile_len) ? expf(sc3 - m_new) : 0.0f;
        float tsum = (p0 + p1) + (p2 + p3);
        tsum += __shfl_xor_sync(TENSA_FULL_MASK, tsum, 1);
        tsum += __shfl_xor_sync(TENSA_FULL_MASK, tsum, 2);
        l_row = fmaf(l_row, alpha, tsum);

        uint p_frag[4] = {
            tensa_f32x2_to_bf16x2(p0, p1),
            0u,
            tensa_f32x2_to_bf16x2(p2, p3),
            0u
        };

#pragma unroll
        for (uint nt = 0u; nt < O_TILES; ++nt) {
            o_acc[nt][0] *= alpha;
            o_acc[nt][1] *= alpha;
        }

        // 3. Tensor Core O_acc[8, D/4] += P[8, 16] @ V[16, D/4]
        uint vk0 = tid4 * 2u;
        uint vk1 = vk0 + 8u;
#pragma unroll
        for (uint nt = 0u; nt < O_TILES; ++nt) {
            uint vc = d_base + nt * 8u + gid;
            uint b_frag[2];
            b_frag[0] = tensa_pack_bf16x2(sV[vk0 * D + vc], sV[(vk0 + 1u) * D + vc]);
            b_frag[1] = tensa_pack_bf16x2(sV[vk1 * D + vc], sV[(vk1 + 1u) * D + vc]);
            tensa_mma_m16n8k16_bf16(o_acc[nt], p_frag, b_frag, o_acc[nt]);
        }
        __syncthreads();
    }
}

template <uint D, bool SHARED_PREFIX>
__device__ __forceinline__ void mqa8_tc_sdpa_dispatch(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k0,
    const bf16_t* __restrict__ v0,
    const bf16_t* __restrict__ k1,
    const bf16_t* __restrict__ v1,
    const uint* __restrict__ q_owner,
    const uint* __restrict__ q_starts,
    const uint* __restrict__ q_lens,
    bf16_t* __restrict__ out,
    uint q_len,
    uint range0_end,
    float scale,
    uint q_idx
) {
    if (q_idx >= q_len) return;
    constexpr uint D_PER_WARP = D / 4u;
    constexpr uint KT_STEPS = D_PER_WARP / 16u;
    constexpr uint O_TILES = D_PER_WARP / 8u;
    uint tid = thread_index_in_threadgroup();
    uint warp_id = tid >> 5;
    uint lane = tid & 31u;
    uint gid = lane >> 2;
    uint tid4 = lane & 3u;
    uint d_base = warp_id * D_PER_WARP;

    const bf16_t* q_row = q + (static_cast<ulong>(q_idx) * 8ull + gid) * D + d_base;
    uint q_frag[KT_STEPS][4];
#pragma unroll
    for (uint kt = 0u; kt < KT_STEPS; ++kt) {
        uint c0 = kt * 16u + tid4 * 2u;
        q_frag[kt][0] = __ldg(reinterpret_cast<const uint*>(q_row + c0));
        q_frag[kt][1] = 0u;
        q_frag[kt][2] = __ldg(reinterpret_cast<const uint*>(q_row + c0 + 8u));
        q_frag[kt][3] = 0u;
    }

    float o_acc[O_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < O_TILES; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
    float m_row = -1e30f;
    float l_row = 0.0f;
    bool has_any = false;

    __shared__ bf16_t sK[16u * D];
    __shared__ bf16_t sV[16u * D];
    __shared__ float sS[4][128];

    mqa8_tc_sdpa_range<D>(
        q_frag, k0, v0, 0u, range0_end, scale, sK, sV, sS, o_acc, m_row, l_row, has_any,
        tid, warp_id, gid, tid4
    );
    if constexpr (SHARED_PREFIX) {
        uint owner = __ldg(q_owner + q_idx);
        uint q_start = __ldg(q_starts + owner);
        uint q_end = q_start + __ldg(q_lens + owner);
        mqa8_tc_sdpa_range<D>(
            q_frag, k1, v1, q_start, q_end, scale, sK, sV, sS, o_acc, m_row, l_row, has_any,
            tid, warp_id, gid, tid4
        );
    }

    float inv_l = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
    bf16_t* o_row = out + (static_cast<ulong>(q_idx) * 8ull + gid) * D + d_base;
#pragma unroll
    for (uint nt = 0u; nt < O_TILES; ++nt) {
        uint col = nt * 8u + tid4 * 2u;
        *reinterpret_cast<uint*>(o_row + col) =
            tensa_f32x2_to_bf16x2(o_acc[nt][0] * inv_l, o_acc[nt][1] * inv_l);
    }
}

TENSA_KERNEL_BOUNDS(128, 2) prefix_bidir_sdpa_mqa8_d256_tc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    PrefixBidirSdpaParams p
) {
    uint q_idx = threadgroup_position_in_grid().y;
    uint k_limit = (p.split > 0u && q_idx < p.split) ? p.split : p.kv_len;
    mqa8_tc_sdpa_dispatch<256u, false>(q, k, v, nullptr, nullptr, nullptr, nullptr, nullptr, out, p.q_len, k_limit, p.scale, q_idx);
}

TENSA_KERNEL_BOUNDS(128, 1) prefix_bidir_sdpa_mqa8_d512_tc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    PrefixBidirSdpaParams p
) {
    uint q_idx = threadgroup_position_in_grid().y;
    uint k_limit = (p.split > 0u && q_idx < p.split) ? p.split : p.kv_len;
    mqa8_tc_sdpa_dispatch<512u, false>(q, k, v, nullptr, nullptr, nullptr, nullptr, nullptr, out, p.q_len, k_limit, p.scale, q_idx);
}

TENSA_KERNEL_BOUNDS(128, 2) shared_prefix_sdpa_mqa8_d256_tc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k_state,
    const bf16_t* __restrict__ v_state,
    const bf16_t* __restrict__ k_q,
    const bf16_t* __restrict__ v_q,
    const uint* __restrict__ q_owner,
    const uint* __restrict__ q_starts,
    const uint* __restrict__ q_lens,
    bf16_t* __restrict__ out,
    SharedPrefixSdpaParams p
) {
    mqa8_tc_sdpa_dispatch<256u, true>(q, k_state, v_state, k_q, v_q, q_owner, q_starts, q_lens, out, p.total_q_tokens, p.state_len, p.scale, threadgroup_position_in_grid().y);
}

TENSA_KERNEL_BOUNDS(128, 1) shared_prefix_sdpa_mqa8_d512_tc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k_state,
    const bf16_t* __restrict__ v_state,
    const bf16_t* __restrict__ k_q,
    const bf16_t* __restrict__ v_q,
    const uint* __restrict__ q_owner,
    const uint* __restrict__ q_starts,
    const uint* __restrict__ q_lens,
    bf16_t* __restrict__ out,
    SharedPrefixSdpaParams p
) {
    mqa8_tc_sdpa_dispatch<512u, true>(q, k_state, v_state, k_q, v_q, q_owner, q_starts, q_lens, out, p.total_q_tokens, p.state_len, p.scale, threadgroup_position_in_grid().y);
}
#endif

// ---------------------------------------------------------------------------
// 13. Training Backward Helpers (Static LoRA Engine, `clade:DES-466` Phase 2)
// ---------------------------------------------------------------------------

struct ColSliceParams {
    uint rows;
    uint full_cols;
    uint sub_cols;
    uint col_offset;
    float alpha;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct ScatterSingleRowParams {
    uint s;
    uint d;
    uint target_row;
    uint _pad;
};

TENSA_KERNEL add_cols_bf16(
    TENSA_GRID_PARAM,
    bf16_t* __restrict__ dst,
    const bf16_t* __restrict__ src,
    ColSliceParams p
) {
    uint3 gid = thread_position_in_grid();
    uint c = gid.x;
    uint r = gid.y;
    if (c >= p.sub_cols || r >= p.rows) {
        return;
    }
    size_t dst_idx = (size_t)r * (size_t)p.full_cols + (size_t)(p.col_offset + c);
    size_t src_idx = (size_t)r * (size_t)p.sub_cols + (size_t)c;
    dst[dst_idx] = f32_to_bf16(fmaf(p.alpha, bf16_to_f32(src[src_idx]), bf16_to_f32(dst[dst_idx])));
}

TENSA_KERNEL extract_cols_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ src,
    bf16_t* __restrict__ dst,
    ColSliceParams p
) {
    uint3 gid = thread_position_in_grid();
    uint c = gid.x;
    uint r = gid.y;
    if (c >= p.sub_cols || r >= p.rows) {
        return;
    }
    size_t src_idx = (size_t)r * (size_t)p.full_cols + (size_t)(p.col_offset + c);
    size_t dst_idx = (size_t)r * (size_t)p.sub_cols + (size_t)c;
    dst[dst_idx] = src[src_idx];
}

TENSA_KERNEL qkv_norm_rope_split_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ qkv,
    const bf16_t* __restrict__ q_norm_w,
    const bf16_t* __restrict__ k_norm_w,
    const uint* __restrict__ pos_ids,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const bf16_t* __restrict__ dq_rope,
    const float* __restrict__ dk_rope_f32,
    const float* __restrict__ dv_norm_f32,
    bf16_t* __restrict__ d_qkv,
    QkvNormRopeSplitParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint tid = thread_index_in_threadgroup();
    uint h_slot = tgid.x;
    uint s = tgid.y;
    uint total_heads = p.n_heads + ((p.k_eq_v != 0u) ? p.kv_heads : (2u * p.kv_heads));
    if (h_slot >= total_heads || s >= p.s) {
        return;
    }

    uint hd = p.head_dim;
    uint half_d = hd >> 1;
    size_t in_base = ((size_t)s * (size_t)total_heads + (size_t)h_slot) * (size_t)hd;

    __shared__ float vec[512];
    __shared__ float dy_buf[512];
    __shared__ float sg_a[8];
    __shared__ float tot_s;

    float sq = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        float v = bf16_to_f32(qkv[in_base + i]);
        vec[i] = v;
        sq = fmaf(v, v, sq);
    }
    float ir = tg_inv_rms_256(sq, tid, hd, p.eps, sg_a, tot_s);

    if (h_slot < p.n_heads) {
        uint pos = pos_ids[s];
        size_t q_base = ((size_t)s * (size_t)p.n_heads + (size_t)h_slot) * (size_t)hd;
        for (uint i = tid; i < half_d; i += 256u) {
            float d0 = bf16_to_f32(dq_rope[q_base + i]);
            float d1 = bf16_to_f32(dq_rope[q_base + half_d + i]);
            float c = cos_tbl[(size_t)pos * (size_t)half_d + (size_t)i];
            float sn = sin_tbl[(size_t)pos * (size_t)half_d + (size_t)i];
            dy_buf[i] = fmaf(d0, c, d1 * sn);
            dy_buf[half_d + i] = fmaf(d1, c, -d0 * sn);
        }
        __syncthreads();

        float dot_q = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            dot_q = fmaf(dy_buf[i] * bf16_to_f32(q_norm_w[i]), vec[i], dot_q);
        }
        float ca = (tg_sum_256(dot_q, tid, sg_a, tot_s) / (float)hd) * ir * ir;
        for (uint i = tid; i < hd; i += 256u) {
            d_qkv[in_base + i] = f32_to_bf16(ir * (dy_buf[i] * bf16_to_f32(q_norm_w[i]) - ca * vec[i]));
        }
    } else if (h_slot < p.n_heads + p.kv_heads) {
        uint kvh = h_slot - p.n_heads;
        uint pos = pos_ids[s];
        size_t kv_base = ((size_t)s * (size_t)p.kv_heads + (size_t)kvh) * (size_t)hd;
        for (uint i = tid; i < half_d; i += 256u) {
            float d0 = dk_rope_f32[kv_base + i];
            float d1 = dk_rope_f32[kv_base + half_d + i];
            float c = cos_tbl[(size_t)pos * (size_t)half_d + (size_t)i];
            float sn = sin_tbl[(size_t)pos * (size_t)half_d + (size_t)i];
            dy_buf[i] = fmaf(d0, c, d1 * sn);
            dy_buf[half_d + i] = fmaf(d1, c, -d0 * sn);
        }
        __syncthreads();

        float dot_k = 0.0f;
        float dot_v = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            dot_k = fmaf(dy_buf[i] * bf16_to_f32(k_norm_w[i]), vec[i], dot_k);
            if (p.k_eq_v != 0u) dot_v = fmaf(dv_norm_f32[kv_base + i], vec[i], dot_v);
        }
        float ck = (tg_sum_256(dot_k, tid, sg_a, tot_s) / (float)hd) * ir * ir;
        float cv = (p.k_eq_v != 0u) ? ((tg_sum_256(dot_v, tid, sg_a, tot_s) / (float)hd) * ir * ir) : 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            float out = ir * (dy_buf[i] * bf16_to_f32(k_norm_w[i]) - ck * vec[i]);
            if (p.k_eq_v != 0u) out += ir * (dv_norm_f32[kv_base + i] - cv * vec[i]);
            d_qkv[in_base + i] = f32_to_bf16(out);
        }
    } else {
        uint kvh = h_slot - p.n_heads - p.kv_heads;
        size_t kv_base = ((size_t)s * (size_t)p.kv_heads + (size_t)kvh) * (size_t)hd;
        float dot_v = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            dot_v = fmaf(dv_norm_f32[kv_base + i], vec[i], dot_v);
        }
        float cv = (tg_sum_256(dot_v, tid, sg_a, tot_s) / (float)hd) * ir * ir;
        for (uint i = tid; i < hd; i += 256u) {
            d_qkv[in_base + i] = f32_to_bf16(ir * (dv_norm_f32[kv_base + i] - cv * vec[i]));
        }
    }
}

TENSA_KERNEL ple_gate_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ pg_raw,
    const bf16_t* __restrict__ ple_in,
    const bf16_t* __restrict__ d_pg_act,
    bf16_t* __restrict__ d_pg_raw,
    ElemParams p
) {
    uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    float g = bf16_to_f32(pg_raw[gid]);
    float u = bf16_to_f32(ple_in[gid]);
    float dy = bf16_to_f32(d_pg_act[gid]);

    const float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float K = 0.044715f;
    float g2 = g * g;
    float inner_raw = fmaf(K, g2 * g, g) * SQRT_2_OVER_PI;
    float inner = fminf(fmaxf(inner_raw, -15.0f), 15.0f);
    float t = tanhf(inner);
    float sech2 = (inner_raw > -15.0f && inner_raw < 15.0f) ? (1.0f - t * t) : 0.0f;
    float d_inner = SQRT_2_OVER_PI * fmaf(3.0f * K, g2, 1.0f);
    float gelu_grad = 0.5f * (1.0f + t) + 0.5f * g * sech2 * d_inner;

    d_pg_raw[gid] = f32_to_bf16(dy * u * gelu_grad);
}

TENSA_KERNEL scatter_single_row_zero_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ src_row,
    bf16_t* __restrict__ dst,
    ScatterSingleRowParams p
) {
    uint3 gid = thread_position_in_grid();
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.d || row >= p.s) {
        return;
    }
    dst[(size_t)row * (size_t)p.d + (size_t)col] =
        (row == p.target_row) ? src_row[col] : f32_to_bf16(0.0f);
}

// ===========================================================================
// Causal Ring-KV Backbone & GPU Histogram Sampling Kernels (`clade:DES-479`)
// ===========================================================================

struct RmsNormResidualAddRmsNormParams {
    uint s;
    uint d;
    float eps;
    float scalar;
};

struct RmsNormResidualAddScaledParams {
    uint s;
    uint d;
    float eps;
    float scalar;
};

struct QNormRopeParams {
    uint s;
    uint n_heads;
    uint head_dim;
    uint start_pos;
    float eps;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct QkvWriteKvParams {
    uint s;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint k_eq_v;
    uint start_pos;
    uint ring_capacity;
    float eps;
};

struct CausalRingSdpaParams {
    uint q_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint query_start_pos;
    uint sliding_window;
    uint ring_capacity;
    float scale;
};

struct CausalRingSdpaSplitParams {
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint q_pos;
    uint sliding_window;
    uint ring_capacity;
    uint num_splits;
    float scale;
};

struct GemmaSampleParams {
    uint vocab;
    uint top_k;
    float softcap;
    float inv_temp;
    float top_p;
    float draw;
    uint _pad0;
    uint _pad1;
};

template <bool SECOND_NORM>
__device__ __forceinline__ void rmsnorm_residual_add_impl(
    bf16_t* __restrict__ hidden,
    const bf16_t* __restrict__ delta,
    const bf16_t* __restrict__ post_w,
    const bf16_t* __restrict__ pre_w,
    bf16_t* __restrict__ out,
    uint s_count,
    uint d,
    float eps,
    float scalar,
    uint s,
    uint tid
) {
    if (s >= s_count) return;
    ulong base = static_cast<ulong>(s) * static_cast<ulong>(d);

    __shared__ float sg_sums[8];
    __shared__ float tot_s;
    float sq_delta = 0.0f;
    const bool vec8 = ((d & 7u) == 0u) && (d <= 8192u)
        && ((reinterpret_cast<size_t>(hidden + base) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(delta + base) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(post_w) & 15u) == 0u)
        && (!SECOND_NORM
            || (((reinterpret_cast<size_t>(pre_w) & 15u) == 0u)
                && ((reinterpret_cast<size_t>(out + base) & 15u) == 0u)));
    if (vec8) {
        const uint d8 = d >> 3;
        const uint4* d4 = reinterpret_cast<const uint4*>(delta + base);
        uint4* h4 = reinterpret_cast<uint4*>(hidden + base);
        const uint4* pw4 = reinterpret_cast<const uint4*>(post_w);

        uint4 dv[4];
#pragma unroll
        for (uint it = 0u; it < 4u; ++it) {
            uint idx = tid + (it << 8);
            if (idx < d8) {
                uint4 v = __ldg(d4 + idx);
                dv[it] = v;
                sq_delta = bf16x8_sum_sq(v, sq_delta);
            }
        }
        float id = tg_inv_rms_256(sq_delta, tid, d, eps, sg_sums, tot_s);

        float sq_h = 0.0f;
        uint4 hv[4];
        auto upd2 = [&](uint du, uint pu, uint hu) -> uint {
            float nd0 = bf16_to_f32(f32_to_bf16(bf16_to_f32(du & 0xFFFFu) * id * bf16_to_f32(pu & 0xFFFFu)));
            float nd1 = bf16_to_f32(f32_to_bf16(bf16_to_f32(du >> 16) * id * bf16_to_f32(pu >> 16)));
            bf16_t hn0 = f32_to_bf16((bf16_to_f32(hu & 0xFFFFu) + nd0) * scalar);
            bf16_t hn1 = f32_to_bf16((bf16_to_f32(hu >> 16) + nd1) * scalar);
            return static_cast<uint>(hn0) | (static_cast<uint>(hn1) << 16);
        };
#pragma unroll
        for (uint it = 0u; it < 4u; ++it) {
            uint idx = tid + (it << 8);
            if (idx < d8) {
                uint4 v = dv[it], pw = __ldg(pw4 + idx), h_in = h4[idx];
                uint4 h_new = make_uint4(upd2(v.x, pw.x, h_in.x), upd2(v.y, pw.y, h_in.y),
                                         upd2(v.z, pw.z, h_in.z), upd2(v.w, pw.w, h_in.w));
                h4[idx] = h_new;
                if (SECOND_NORM) {
                    hv[it] = h_new;
                    sq_h = bf16x8_sum_sq(h_new, sq_h);
                }
            }
        }
        if (SECOND_NORM) {
            const uint4* pr4 = reinterpret_cast<const uint4*>(pre_w);
            uint4* o4 = reinterpret_cast<uint4*>(out + base);
            float ih = tg_inv_rms_256(sq_h, tid, d, eps, sg_sums, tot_s);
            auto norm2 = [&](uint hu, uint wu) -> uint {
                return tensa_f32x2_to_bf16x2(
                    bf16_to_f32(hu & 0xFFFFu) * ih * bf16_to_f32(wu & 0xFFFFu),
                    bf16_to_f32(hu >> 16) * ih * bf16_to_f32(wu >> 16)
                );
            };
#pragma unroll
            for (uint it = 0u; it < 4u; ++it) {
                uint idx = tid + (it << 8);
                if (idx < d8) {
                    uint4 h_new = hv[it], pr = __ldg(pr4 + idx);
                    o4[idx] = make_uint4(norm2(h_new.x, pr.x), norm2(h_new.y, pr.y),
                                         norm2(h_new.z, pr.z), norm2(h_new.w, pr.w));
                }
            }
        }
        return;
    }

    for (uint i = tid; i < d; i += 256u) {
        float v = bf16_to_f32(__ldg(delta + base + i));
        sq_delta = fmaf(v, v, sq_delta);
    }
    float id = tg_inv_rms_256(sq_delta, tid, d, eps, sg_sums, tot_s);

    float sq_h = 0.0f;
    for (uint i = tid; i < d; i += 256u) {
        bf16_t nd = f32_to_bf16(bf16_to_f32(__ldg(delta + base + i)) * id * bf16_to_f32(__ldg(post_w + i)));
        bf16_t hn = f32_to_bf16((bf16_to_f32(hidden[base + i]) + bf16_to_f32(nd)) * scalar);
        hidden[base + i] = hn;
        if (SECOND_NORM) {
            float hf = bf16_to_f32(hn);
            sq_h = fmaf(hf, hf, sq_h);
        }
    }
    if (SECOND_NORM) {
        float ih = tg_inv_rms_256(sq_h, tid, d, eps, sg_sums, tot_s);
        for (uint i = tid; i < d; i += 256u) {
            out[base + i] = f32_to_bf16(bf16_to_f32(hidden[base + i]) * ih * bf16_to_f32(__ldg(pre_w + i)));
        }
    }
}

TENSA_KERNEL rmsnorm_residual_add_rmsnorm_bf16(
    TENSA_GRID_PARAM,
    bf16_t* __restrict__ hidden,
    const bf16_t* __restrict__ delta,
    const bf16_t* __restrict__ post_w,
    const bf16_t* __restrict__ pre_w,
    bf16_t* __restrict__ out,
    RmsNormResidualAddRmsNormParams p
) {
    rmsnorm_residual_add_impl<true>(
        hidden, delta, post_w, pre_w, out, p.s, p.d, p.eps, p.scalar,
        threadgroup_position_in_grid().y, thread_index_in_threadgroup()
    );
}

TENSA_KERNEL rmsnorm_residual_add_scaled_bf16(
    TENSA_GRID_PARAM,
    bf16_t* __restrict__ hidden,
    const bf16_t* __restrict__ delta,
    const bf16_t* __restrict__ post_w,
    RmsNormResidualAddScaledParams p
) {
    rmsnorm_residual_add_impl<false>(
        hidden, delta, post_w, nullptr, nullptr, p.s, p.d, p.eps, p.scalar,
        threadgroup_position_in_grid().y, thread_index_in_threadgroup()
    );
}

TENSA_KERNEL q_norm_rope_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q_in,
    const bf16_t* __restrict__ q_norm_w,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    bf16_t* __restrict__ q_out,
    QNormRopeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    if (tgid.x >= p.n_heads || tgid.y >= p.s) return;
    q_norm_rope_core(
        q_in, q_norm_w, cos_tbl, sin_tbl, q_out,
        tgid.x, tgid.y, p.start_pos + tgid.y, p.n_heads, p.head_dim, p.eps,
        thread_index_in_threadgroup()
    );
}

TENSA_KERNEL qkv_norm_rope_write_kv_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ qkv,
    const bf16_t* __restrict__ q_norm_w,
    const bf16_t* __restrict__ k_norm_w,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    bf16_t* __restrict__ q_out,
    bf16_t* __restrict__ k_cache,
    bf16_t* __restrict__ v_cache,
    QkvWriteKvParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint total_heads = p.n_heads + ((p.k_eq_v != 0u) ? p.kv_heads : (2u * p.kv_heads));
    if (tgid.x >= total_heads || tgid.y >= p.s) return;
    uint pos = p.start_pos + tgid.y;
    uint phys_row = (p.ring_capacity > 0u) ? (pos % p.ring_capacity) : pos;
    qkv_norm_rope_core(
        qkv, q_norm_w, k_norm_w, cos_tbl, sin_tbl, q_out, k_cache, v_cache,
        tgid.x, tgid.y, pos, phys_row, p.n_heads, p.kv_heads, p.head_dim, p.k_eq_v, p.eps,
        thread_index_in_threadgroup()
    );
}

TENSA_KERNEL causal_ring_sdpa_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k_cache,
    const bf16_t* __restrict__ v_cache,
    bf16_t* __restrict__ out,
    CausalRingSdpaParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x;
    uint q_idx = tgid.y * 4u + threadIdx.y;
    uint h = tgid.z;
    if (q_idx >= p.q_len || h >= p.n_heads) return;
    uint kvh = h / (p.n_heads / p.kv_heads);
    uint v4_per_lane = p.head_dim >> 7;
    float4 q_reg[4], acc[4];
    sdpa_warp_init_q(q, q_idx, h, p.n_heads, p.head_dim, v4_per_lane, lane, q_reg, acc);
    uint k_end = p.query_start_pos + q_idx + 1u;
    uint k_start = (p.sliding_window > 0u && k_end > p.sliding_window) ? (k_end - p.sliding_window) : 0u;
    float m_max = -1e30f, l_sum = 0.0f;
    bool has_any = false;
    sdpa_warp_scan_range<true>(
        q_reg, k_cache, v_cache, k_start, k_end, p.ring_capacity, p.kv_heads, kvh, p.head_dim,
        v4_per_lane, p.scale, acc, m_max, l_sum, has_any, lane
    );
    sdpa_warp_store_o(out, q_idx, h, p.n_heads, p.head_dim, v4_per_lane, lane, acc, l_sum);
}

template <uint V4>
__device__ __forceinline__ void causal_ring_sdpa_split_core(
    const bf16_t* __restrict__ q_ptr,
    const bf16_t* __restrict__ k_cache,
    const bf16_t* __restrict__ v_cache,
    float4* acc_out,
    uint s_begin,
    uint s_end,
    uint ring_cap,
    uint kv_heads,
    uint kvh,
    float scale_log2,
    uint lane,
    float& m_max,
    float& l_sum
) {
    constexpr ulong HD = static_cast<ulong>(V4) * 128ull;
    uint phys = (ring_cap > 0u) ? (s_begin % ring_cap) : s_begin;
    float4 q_reg[V4], acc[V4];
#pragma unroll
    for (uint j = 0u; j < V4; ++j) {
        q_reg[j] = bf16x4_to_f32x4(q_ptr + (lane + j * 32u) * 4u);
        acc[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (uint ki = s_begin; ki < s_end; ++ki) {
        ulong kv_off = (static_cast<ulong>(phys) * static_cast<ulong>(kv_heads) + static_cast<ulong>(kvh)) * HD;
        const bf16_t* k_ptr = k_cache + kv_off;
        const bf16_t* v_ptr = v_cache + kv_off;
        float dot_val = 0.0f;
#pragma unroll
        for (uint j = 0u; j < V4; ++j) {
            dot_val += tensa_dot4(q_reg[j], bf16x4_to_f32x4(k_ptr + (lane + j * 32u) * 4u));
        }
        float score = simd_sum(dot_val) * scale_log2;
        float m_new = (ki == s_begin) ? score : fmaxf(m_max, score);
        float alpha = (ki == s_begin) ? 0.0f : exp2f(m_max - m_new);
        float w = exp2f(score - m_new);
        l_sum = fmaf(l_sum, alpha, w);
        m_max = m_new;
#pragma unroll
        for (uint j = 0u; j < V4; ++j) {
            f32x4_fma(acc[j], alpha, w, bf16x4_to_f32x4(v_ptr + (lane + j * 32u) * 4u));
        }
        phys += 1u;
        if (ring_cap > 0u && phys == ring_cap) phys = 0u;
    }
#pragma unroll
    for (uint j = 0u; j < V4; ++j) acc_out[lane + j * 32u] = acc[j];
}

__device__ __forceinline__ void causal_ring_sdpa_split_dispatch(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k_cache,
    const bf16_t* __restrict__ v_cache,
    float* __restrict__ partials,
    uint q_pos,
    uint ring_cap,
    CausalRingSdpaSplitParams p,
    uint split,
    uint kvh
) {
    constexpr float LOG2E = 1.4426950408889634f;
    uint lane = threadIdx.x;
    uint k_end = q_pos + 1u;
    uint k_start = (p.sliding_window > 0u && k_end > p.sliding_window) ? (k_end - p.sliding_window) : 0u;
    uint total = k_end - k_start;
    uint per_split = (total + p.num_splits - 1u) / p.num_splits;
    uint s_begin = k_start + split * per_split;
    uint s_end = min(s_begin + per_split, k_end);

    uint gqa_ratio = p.n_heads / p.kv_heads;
    ulong stride = static_cast<ulong>(p.head_dim + 4u);
    uint v4_per_lane = p.head_dim >> 7;
    float scale_log2 = p.scale * LOG2E;

    for (uint gh = threadIdx.y; gh < gqa_ratio; gh += blockDim.y) {
        uint h = kvh * gqa_ratio + gh;
        float* p_out = partials + (static_cast<ulong>(h) * static_cast<ulong>(p.num_splits) + static_cast<ulong>(split)) * stride;
        if (s_begin >= s_end) {
            if (lane == 0u) { p_out[0] = -1e30f; p_out[1] = 0.0f; p_out[2] = 0.0f; p_out[3] = 0.0f; }
            continue;
        }
        const bf16_t* q_ptr = q + static_cast<ulong>(h) * static_cast<ulong>(p.head_dim);
        float4* acc_out = reinterpret_cast<float4*>(p_out + 4u);
        float m_max = -1e30f, l_sum = 0.0f;
        if (v4_per_lane == 2u) {
            causal_ring_sdpa_split_core<2u>(q_ptr, k_cache, v_cache, acc_out, s_begin, s_end, ring_cap, p.kv_heads, kvh, scale_log2, lane, m_max, l_sum);
        } else if (v4_per_lane == 4u) {
            causal_ring_sdpa_split_core<4u>(q_ptr, k_cache, v_cache, acc_out, s_begin, s_end, ring_cap, p.kv_heads, kvh, scale_log2, lane, m_max, l_sum);
        } else {
            causal_ring_sdpa_split_core<1u>(q_ptr, k_cache, v_cache, acc_out, s_begin, s_end, ring_cap, p.kv_heads, kvh, scale_log2, lane, m_max, l_sum);
        }
        if (lane == 0u) { p_out[0] = m_max; p_out[1] = l_sum; p_out[2] = 0.0f; p_out[3] = 0.0f; }
    }
}

TENSA_KERNEL causal_ring_sdpa_split_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k_cache,
    const bf16_t* __restrict__ v_cache,
    float* __restrict__ partials,
    CausalRingSdpaSplitParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    if (tgid.x >= p.num_splits || tgid.y >= p.kv_heads) return;
    causal_ring_sdpa_split_dispatch(q, k_cache, v_cache, partials, p.q_pos, p.ring_capacity, p, tgid.x, tgid.y);
}

template <uint V4>
__device__ __forceinline__ void causal_ring_sdpa_reduce_core(
    const float* __restrict__ h_base,
    bf16_t* __restrict__ o_ptr,
    uint num_splits,
    ulong stride,
    uint lane
) {
    float m_max = -1e30f, l_sum = 0.0f;
    float4 acc[V4];
#pragma unroll
    for (uint j = 0u; j < V4; ++j) acc[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint sp = 0u; sp < num_splits; ++sp) {
        const float* p_in = h_base + static_cast<ulong>(sp) * stride;
        float ls = p_in[1];
        if (ls <= 0.0f) continue;
        float ms = p_in[0];
        float m_new = (l_sum == 0.0f) ? ms : fmaxf(m_max, ms);
        float a_prev = (l_sum == 0.0f) ? 0.0f : exp2f(m_max - m_new);
        float a_cur = exp2f(ms - m_new);
        l_sum = fmaf(l_sum, a_prev, ls * a_cur);
        m_max = m_new;
        const float4* src_v = reinterpret_cast<const float4*>(p_in + 4u);
#pragma unroll
        for (uint j = 0u; j < V4; ++j) f32x4_fma(acc[j], a_prev, a_cur, src_v[lane + j * 32u]);
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint2* o4 = reinterpret_cast<uint2*>(o_ptr);
#pragma unroll
    for (uint j = 0u; j < V4; ++j) {
        o4[lane + j * 32u] = f32x4_to_bf16x4(
            make_float4(acc[j].x * inv_l, acc[j].y * inv_l, acc[j].z * inv_l, acc[j].w * inv_l)
        );
    }
}

__device__ __forceinline__ void causal_ring_sdpa_reduce_dispatch(
    const float* __restrict__ partials,
    bf16_t* __restrict__ o_ptr,
    uint h,
    CausalRingSdpaSplitParams p
) {
    ulong stride = static_cast<ulong>(p.head_dim + 4u);
    const float* h_base = partials + static_cast<ulong>(h) * static_cast<ulong>(p.num_splits) * stride;
    uint v4_per_lane = p.head_dim >> 7;
    uint lane = threadIdx.x;
    if (v4_per_lane == 2u) {
        causal_ring_sdpa_reduce_core<2u>(h_base, o_ptr, p.num_splits, stride, lane);
    } else if (v4_per_lane == 4u) {
        causal_ring_sdpa_reduce_core<4u>(h_base, o_ptr, p.num_splits, stride, lane);
    } else {
        causal_ring_sdpa_reduce_core<1u>(h_base, o_ptr, p.num_splits, stride, lane);
    }
}

TENSA_KERNEL causal_ring_sdpa_split_reduce_bf16(
    TENSA_GRID_PARAM,
    const float* __restrict__ partials,
    bf16_t* __restrict__ out,
    CausalRingSdpaSplitParams p
) {
    uint h = threadgroup_position_in_grid().y;
    if (h >= p.n_heads) return;
    causal_ring_sdpa_reduce_dispatch(partials, out + static_cast<ulong>(h) * static_cast<ulong>(p.head_dim), h, p);
}

__device__ __forceinline__ uint bf16_bits_to_order_key(ushort raw) {
    return ((raw & 0x8000u) != 0u) ? (static_cast<uint>((~raw) & 0xFFFFu)) : (static_cast<uint>(raw | 0x8000u));
}

__device__ __forceinline__ ushort order_key_to_bf16_bits(uint key) {
    return ((key & 0x8000u) != 0u) ? static_cast<ushort>(key & 0x7FFFu) : static_cast<ushort>((~key) & 0xFFFFu);
}

__device__ __forceinline__ float order_key_to_bf16_f32(uint key) {
    return __uint_as_float(static_cast<uint>(order_key_to_bf16_bits(key)) << 16);
}

__device__ __forceinline__ float apply_softcap_f32(float v, float cap) {
    if (cap > 0.0f) {
        float x = fminf(fmaxf(v / cap, -15.0f), 15.0f);
        return cap * tanhf(x);
    }
    return v;
}

__device__ __forceinline__ uint compute_hist_cutoff_key(uint max_key, float softcap, float inv_temp) {
    if (max_key == 0u) return 0u;
    float max_v = order_key_to_bf16_f32(max_key);
    if (!isfinite(max_v)) return max_key;
    float max_sc = apply_softcap_f32(max_v, softcap);
    float cut_sc = max_sc - 24.0f / fmaxf(inv_temp, 1e-6f);
    float cut_raw;
    if (softcap > 0.0f) {
        if (cut_sc <= -softcap * 0.9999f) return 0u;
        cut_raw = softcap * atanhf(fminf(fmaxf(cut_sc / softcap, -0.9999f), 0.9999f));
    } else {
        cut_raw = cut_sc;
    }
    if (!isfinite(cut_raw)) return 0u;
    ushort cut_bits = static_cast<ushort>(__float_as_uint(cut_raw) >> 16);
    uint k = bf16_bits_to_order_key(cut_bits);
    return (k > 2u) ? (k - 2u) : 0u;
}

// Match Metal: exclude denied IDs via the histogram's BF16 NaN skip while leaving
// allowed logits untouched so greedy ordering and f32 softcap sampling stay exact.
TENSA_KERNEL gemma_mask_logits(
    TENSA_GRID_PARAM,
    bf16_t* __restrict__ logits,
    const uint* __restrict__ mask,
    GemmaSampleParams p
) {
    uint id = thread_position_in_grid().x;
    if (id >= p.vocab) return;
    if ((mask[id >> 5] & (1u << (id & 31u))) == 0u) {
        logits[id] = 0x7fc0u;
    }
}

TENSA_KERNEL gemma_hist_max(
    TENSA_GRID_PARAM,
    const ushort* __restrict__ logits,
    uint* __restrict__ hist,
    GemmaSampleParams p
) {
    uint tgid = threadgroup_position_in_grid().x;
    uint tid = threadIdx.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    uint local_max = 0u;
    uint stride = 64u * 256u;
    for (uint i = tgid * 256u + tid; i < p.vocab; i += stride) {
        ushort r = __ldg(logits + i);
        if (!bf16_is_nan(r)) {
            uint k = bf16_bits_to_order_key(r);
            if (k > local_max) local_max = k;
        }
    }
    __shared__ uint sg_max[8];
    for (int off = 16; off > 0; off >>= 1) {
        uint o = __shfl_down_sync(0xffffffffu, local_max, off);
        if (o > local_max) local_max = o;
    }
    if (lane == 0u) sg_max[sg] = local_max;
    __syncthreads();
    if (sg == 0u) {
        uint v = (lane < 8u) ? sg_max[lane] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            uint o = __shfl_down_sync(0xffffffffu, v, off);
            if (o > v) v = o;
        }
        if (lane == 0u && v > 0u) {
            atomicMax(hist + 65536, v);
        }
    }
}

TENSA_KERNEL gemma_hist_count(
    TENSA_GRID_PARAM,
    const ushort* __restrict__ logits,
    uint* __restrict__ hist,
    GemmaSampleParams p
) {
    uint base = thread_position_in_grid().x * 4u;
    if (base >= p.vocab) return;
    uint max_key = hist[65536];
    uint cutoff = compute_hist_cutoff_key(max_key, p.softcap, p.inv_temp);
    uint end = (base + 4u < p.vocab) ? (base + 4u) : p.vocab;
    for (uint idx = base; idx < end; ++idx) {
        ushort raw = __ldg(logits + idx);
        if (!bf16_is_nan(raw)) {
            uint k = bf16_bits_to_order_key(raw);
            if (k >= cutoff) atomicAdd(hist + k, 1u);
        }
    }
}

TENSA_KERNEL gemma_hist_sample(
    TENSA_GRID_PARAM,
    const ushort* __restrict__ logits,
    const uint* __restrict__ hist,
    uint* __restrict__ out_token,
    GemmaSampleParams p
) {
    __shared__ uint block_sum[256];
    __shared__ uint chosen_bin;
    __shared__ uint rank_in_bin;
    __shared__ uint chunk_counts[256];
    uint tid = threadIdx.x;

    uint bsum = 0u;
    uint base_bin = tid * 256u;
    const uint4* hist4 = reinterpret_cast<const uint4*>(hist + base_bin);
#pragma unroll 4
    for (uint i = 0u; i < 64u; ++i) {
        uint4 v = __ldg(hist4 + i);
        bsum += v.x + v.y + v.z + v.w;
    }
    block_sum[tid] = bsum;
    __syncthreads();

    if (tid == 0u) {
        uint k_limit = (p.top_k == 0u || p.top_k > p.vocab) ? p.vocab : p.top_k;
        uint max_bin = 0u;
        bool has_any = false;
        uint k_bin = 0u;
        uint k_bin_take = 0u;
        uint acc_k = 0u;

        for (int blk = 255; blk >= 0; --blk) {
            uint bs = block_sum[blk];
            if (bs == 0u) continue;
            uint hi = static_cast<uint>(blk) * 256u + 255u;
            uint lo = static_cast<uint>(blk) * 256u;
            for (int b = static_cast<int>(hi); b >= static_cast<int>(lo); --b) {
                uint c = hist[static_cast<uint>(b)];
                if (c == 0u) continue;
                if (!has_any) {
                    max_bin = static_cast<uint>(b);
                    has_any = true;
                }
                uint remain = k_limit - acc_k;
                if (c >= remain) {
                    k_bin = static_cast<uint>(b);
                    k_bin_take = remain;
                    acc_k = k_limit;
                    blk = -1;
                    break;
                }
                acc_k += c;
                k_bin = static_cast<uint>(b);
                k_bin_take = c;
            }
        }

        if (!has_any) {
            chosen_bin = 0u;
            rank_in_bin = 0u;
        } else {
            float max_sc = apply_softcap_f32(order_key_to_bf16_f32(max_bin), p.softcap);
            if (!isfinite(max_sc)) {
                uint take = (max_bin == k_bin) ? k_bin_take : hist[max_bin];
                uint r = static_cast<uint>(floorf(fminf(fmaxf(p.draw, 0.0f), 0.9999999f) * float(max(take, 1u))));
                chosen_bin = max_bin;
                rank_in_bin = (take > 0u) ? min(r, take - 1u) : 0u;
            } else {
            constexpr float LOG2E = 1.4426950408889634f;
            const float inv_temp_log2e = p.inv_temp * LOG2E;
            auto bin_weight = [&](uint b) -> float {
                float sc = apply_softcap_f32(order_key_to_bf16_f32(b), p.softcap);
                return tensa_exp2f((sc - max_sc) * inv_temp_log2e);
            };

            float total_w = 0.0f;
            for (int blk = static_cast<int>(max_bin >> 8); blk >= static_cast<int>(k_bin >> 8); --blk) {
                if (block_sum[blk] == 0u) continue;
                uint hi = min(max_bin, static_cast<uint>(blk) * 256u + 255u);
                uint lo = max(k_bin, static_cast<uint>(blk) * 256u);
                for (int b = static_cast<int>(hi); b >= static_cast<int>(lo); --b) {
                    uint bu = static_cast<uint>(b);
                    uint c = __ldg(hist + bu);
                    if (c == 0u) continue;
                    total_w += bin_weight(bu) * float((bu == k_bin) ? k_bin_take : c);
                }
            }

            float p_cut = fminf(fmaxf(p.top_p, 0.0f), 1.0f);
            float nucleus_target = (p_cut > 0.0f && p_cut < 1.0f) ? (total_w * p_cut) : total_w;
            float eff_w = 0.0f;
            uint p_bin = k_bin, p_bin_take = k_bin_take;
            for (int blk = static_cast<int>(max_bin >> 8); blk >= static_cast<int>(k_bin >> 8); --blk) {
                if (block_sum[blk] == 0u) continue;
                uint hi = min(max_bin, static_cast<uint>(blk) * 256u + 255u);
                uint lo = max(k_bin, static_cast<uint>(blk) * 256u);
                for (int b = static_cast<int>(hi); b >= static_cast<int>(lo); --b) {
                    uint bu = static_cast<uint>(b);
                    uint c = __ldg(hist + bu);
                    if (c == 0u) continue;
                    uint take = (bu == k_bin) ? k_bin_take : c;
                    float w = bin_weight(bu);
                    float bw = w * float(take);
                    if (eff_w + bw >= nucleus_target) {
                        uint need_cnt = min(max((w > 0.0f) ? static_cast<uint>(ceilf(fmaxf(nucleus_target - eff_w, 0.0f) / w)) : 1u, 1u), take);
                        eff_w += w * float(need_cnt);
                        p_bin = bu;
                        p_bin_take = need_cnt;
                        blk = -1;
                        break;
                    }
                    eff_w += bw;
                    p_bin = bu;
                    p_bin_take = take;
                }
            }

            float target = fminf(fmaxf(p.draw, 0.0f), 0.9999999f) * eff_w;
            float run_w = 0.0f;
            chosen_bin = max_bin;
            rank_in_bin = 0u;
            for (int blk = static_cast<int>(max_bin >> 8); blk >= static_cast<int>(p_bin >> 8); --blk) {
                if (block_sum[blk] == 0u) continue;
                uint hi = min(max_bin, static_cast<uint>(blk) * 256u + 255u);
                uint lo = max(p_bin, static_cast<uint>(blk) * 256u);
                for (int b = static_cast<int>(hi); b >= static_cast<int>(lo); --b) {
                    uint bu = static_cast<uint>(b);
                    uint c = __ldg(hist + bu);
                    if (c == 0u) continue;
                    uint take = (bu == p_bin) ? p_bin_take : c;
                    float w = bin_weight(bu);
                    float bw = w * float(take);
                    if (run_w + bw > target || bu == p_bin) {
                        uint r = (w > 0.0f) ? static_cast<uint>(floorf(fmaxf(target - run_w, 0.0f) / w)) : 0u;
                        chosen_bin = bu;
                        rank_in_bin = min(r, take - 1u);
                        blk = -1;
                        break;
                    }
                    run_w += bw;
                }
            }
            }
        }
    }
    __syncthreads();

    // Parallel deterministic lookup of the `rank_in_bin`-th token matching `chosen_bin`
    // using vectorized `uint4` (8 BF16s/load) direct `target_raw` comparisons and caching
    // the first matching index to skip the second scan whenever `local_cnt == 1` (`clade:RES-312`).
    uint target_bin = chosen_bin;
    ushort target_raw = order_key_to_bf16_bits(target_bin);
    uint target_rank = rank_in_bin;
    uint chunk = (((p.vocab + 255u) / 256u) + 7u) & ~7u;
    uint start = min(tid * chunk, p.vocab);
    uint end = min(start + chunk, p.vocab);
    uint local_cnt = 0u;
    uint first_match = 0xFFFFFFFFu;
    bool vec8 = ((reinterpret_cast<size_t>(logits) & 15u) == 0u);
    uint idx = start;
    if (vec8 && end >= start + 8u) {
        uint end8 = start + ((end - start) & ~7u);
        for (; idx < end8; idx += 8u) {
            uint4 pack = __ldg(reinterpret_cast<const uint4*>(logits + idx));
            uint words[4] = { pack.x, pack.y, pack.z, pack.w };
#pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                ushort lo = static_cast<ushort>(words[w] & 0xFFFFu);
                ushort hi = static_cast<ushort>(words[w] >> 16);
                if (lo == target_raw) {
                    if (local_cnt == 0u) first_match = idx + w * 2u;
                    local_cnt += 1u;
                }
                if (hi == target_raw) {
                    if (local_cnt == 0u) first_match = idx + w * 2u + 1u;
                    local_cnt += 1u;
                }
            }
        }
    }
    for (; idx < end; ++idx) {
        ushort raw = __ldg(logits + idx);
        if (raw == target_raw) {
            if (local_cnt == 0u) first_match = idx;
            local_cnt += 1u;
        }
    }
    chunk_counts[tid] = local_cnt;
    __syncthreads();

    uint before = 0u;
    for (uint i = 0u; i < tid; ++i) {
        before += chunk_counts[i];
    }
    if (target_rank >= before && target_rank < before + local_cnt) {
        if (target_rank == before) {
            out_token[0] = first_match;
            return;
        }
        uint seen = before;
        for (uint j = start; j < end; ++j) {
            if (__ldg(logits + j) == target_raw) {
                if (seen == target_rank) {
                    out_token[0] = j;
                    return;
                }
                seen += 1u;
            }
        }
    } else if (tid == 0u && before + local_cnt == 0u) {
        uint total = 0u;
        for (uint i = 0u; i < 256u; ++i) total += chunk_counts[i];
        if (total == 0u) out_token[0] = 0u;
    }
}

// ============================================================================
// Blackwell SM120 / SM80+ Gemma 4 Tensor Core FA2 Prefill (`clade:DES-541` #I6)
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

template <uint HD, uint BK, bool SHARED_KV_TILE>
__device__ __forceinline__ void causal_ring_sdpa_tc_impl(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k_cache,
    const bf16_t* __restrict__ v_cache,
    bf16_t* __restrict__ out,
    CausalRingSdpaParams p,
    const uint3 tgid
) {
    constexpr uint BQ = 64u;
    constexpr uint D_PAD = HD + 8u;
    constexpr uint K_D_STEPS = HD / 16u;
    constexpr uint D_TILES = HD / 8u;
    constexpr uint N_TILES = BK / 8u;
    constexpr uint K_STEPS = BK / 16u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint q_start = tgid.y * BQ;
    const uint h = tgid.z;
    if (q_start >= p.q_len || h >= p.n_heads) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;

    const uint gqa_ratio = p.n_heads / p.kv_heads;
    const uint kvh = h / gqa_ratio;
    const ulong q_stride = static_cast<ulong>(p.n_heads) * HD;
    const ulong kv_stride = static_cast<ulong>(p.kv_heads) * HD;
    const ulong q_h_off = static_cast<ulong>(h) * HD;
    const ulong kv_h_off = static_cast<ulong>(kvh) * HD;
    const float scale_log2e = p.scale * LOG2E;

    const uint wq_base = q_start + warp_id * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;
    const uint pos0 = p.query_start_pos + gr0;
    const uint pos1 = p.query_start_pos + gr1;
    const uint r0_kmin = (p.sliding_window > 0u && pos0 + 1u > p.sliding_window) ? (pos0 + 1u - p.sliding_window) : 0u;
    const uint r1_kmin = (p.sliding_window > 0u && pos1 + 1u > p.sliding_window) ? (pos1 + 1u - p.sliding_window) : 0u;

    // Block-level K range across all 64 Q rows in this CTA.
    const uint last_q = min(q_start + BQ - 1u, p.q_len - 1u);
    const uint blk_k_end = p.query_start_pos + last_q + 1u;
    const uint first_pos = p.query_start_pos + q_start;
    const uint blk_k_start = (p.sliding_window > 0u && first_pos + 1u > p.sliding_window)
        ? (first_pos + 1u - p.sliding_window)
        : 0u;

    uint q_frag[K_D_STEPS][4];
    auto load_q2 = [&](uint gr, uint d) -> uint {
        if (gr >= p.q_len) return 0u;
        const bf16_t* row = q + static_cast<ulong>(gr) * q_stride + q_h_off + d;
        return __ldg(reinterpret_cast<const uint*>(row));
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        q_frag[dk][0] = load_q2(gr0, d0);
        q_frag[dk][1] = load_q2(gr1, d0);
        q_frag[dk][2] = load_q2(gr0, d1);
        q_frag[dk][3] = load_q2(gr1, d1);
    }

    __shared__ __align__(16) ushort sK[BK * D_PAD];
    __shared__ __align__(16) ushort sV_buf[SHARED_KV_TILE ? 1u : (BK * D_PAD)];
    __shared__ uint sPhys[BK];
    ushort* sV = SHARED_KV_TILE ? sK : sV_buf;

    float o_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    constexpr uint HD8 = HD >> 3;
    const uint k_base_aligned = (blk_k_start / BK) * BK;
    for (uint k0 = k_base_aligned; k0 < blk_k_end; k0 += BK) {
        if (tid < BK) {
            const uint ki = k0 + tid;
            sPhys[tid] = (ki < blk_k_end) ? ((p.ring_capacity > 0u) ? (ki % p.ring_capacity) : ki) : 0xffffffffu;
        }
        __syncthreads();

        // Load K tile (128-bit uint4 = 8 BF16 elements per load).
        for (uint idx = tid; idx < BK * HD8; idx += 128u) {
            const uint lk = idx / HD8;
            const uint ld8 = idx - lk * HD8;
            const uint phys = sPhys[lk];
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            if (phys != 0xffffffffu) {
                const bf16_t* kp = k_cache + static_cast<ulong>(phys) * kv_stride + kv_h_off + (ld8 << 3);
                kv = __ldg(reinterpret_cast<const uint4*>(kp));
            }
            *reinterpret_cast<uint4*>(sK + lk * D_PAD + (ld8 << 3)) = kv;
            if constexpr (!SHARED_KV_TILE) {
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (phys != 0xffffffffu) {
                    const bf16_t* vp = v_cache + static_cast<ulong>(phys) * kv_stride + kv_h_off + (ld8 << 3);
                    vv = __ldg(reinterpret_cast<const uint4*>(vp));
                }
                *reinterpret_cast<uint4*>(sV + lk * D_PAD + (ld8 << 3)) = vv;
            }
        }
        __syncthreads();

        float s_acc[N_TILES][4];
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
        }
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                uint bf[2];
                tensa_ldmatrix_x2(bf, sK + (ni * 8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(s_acc[ni], q_frag[dk], bf, s_acc[ni]);
            }
        }

        float m0_blk = -INFINITY;
        float m1_blk = -INFINITY;
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            const uint c0 = k0 + ni * 8u + tid4 * 2u;
            const uint c1 = c0 + 1u;
            const bool ok00 = (c0 <= pos0) && (c0 >= r0_kmin);
            const bool ok01 = (c1 <= pos0) && (c1 >= r0_kmin);
            const bool ok10 = (c0 <= pos1) && (c0 >= r1_kmin);
            const bool ok11 = (c1 <= pos1) && (c1 >= r1_kmin);
            s_acc[ni][0] = ok00 ? (s_acc[ni][0] * scale_log2e) : -INFINITY;
            s_acc[ni][1] = ok01 ? (s_acc[ni][1] * scale_log2e) : -INFINITY;
            s_acc[ni][2] = ok10 ? (s_acc[ni][2] * scale_log2e) : -INFINITY;
            s_acc[ni][3] = ok11 ? (s_acc[ni][3] * scale_log2e) : -INFINITY;
            m0_blk = fmaxf(m0_blk, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            m1_blk = fmaxf(m1_blk, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 1));
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 2));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 1));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 2));

        const float m0_new = fmaxf(m0, m0_blk);
        const float m1_new = fmaxf(m1, m1_blk);
        const float alpha0 = (m0 > -INFINITY && m0_new > -INFINITY) ? tensa_exp2f(m0 - m0_new) : 0.0f;
        const float alpha1 = (m1 > -INFINITY && m1_new > -INFINITY) ? tensa_exp2f(m1 - m1_new) : 0.0f;
        if (k0 > k_base_aligned && (alpha0 < 1.0f || alpha1 < 1.0f)) {
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1;
            }
        }
        l0 *= alpha0;
        l1 *= alpha1;

        uint p_frag[K_STEPS][4];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint n0 = kt * 2u;
            const uint n1 = n0 + 1u;
            const float p00 = (m0_new > -INFINITY && s_acc[n0][0] > -INFINITY) ? tensa_exp2f(s_acc[n0][0] - m0_new) : 0.0f;
            const float p01 = (m0_new > -INFINITY && s_acc[n0][1] > -INFINITY) ? tensa_exp2f(s_acc[n0][1] - m0_new) : 0.0f;
            const float p10 = (m1_new > -INFINITY && s_acc[n0][2] > -INFINITY) ? tensa_exp2f(s_acc[n0][2] - m1_new) : 0.0f;
            const float p11 = (m1_new > -INFINITY && s_acc[n0][3] > -INFINITY) ? tensa_exp2f(s_acc[n0][3] - m1_new) : 0.0f;
            const float q00 = (m0_new > -INFINITY && s_acc[n1][0] > -INFINITY) ? tensa_exp2f(s_acc[n1][0] - m0_new) : 0.0f;
            const float q01 = (m0_new > -INFINITY && s_acc[n1][1] > -INFINITY) ? tensa_exp2f(s_acc[n1][1] - m0_new) : 0.0f;
            const float q10 = (m1_new > -INFINITY && s_acc[n1][2] > -INFINITY) ? tensa_exp2f(s_acc[n1][2] - m1_new) : 0.0f;
            const float q11 = (m1_new > -INFINITY && s_acc[n1][3] > -INFINITY) ? tensa_exp2f(s_acc[n1][3] - m1_new) : 0.0f;
            sum0 += (p00 + p01) + (q00 + q01);
            sum1 += (p10 + p11) + (q10 + q11);
            p_frag[kt][0] = tensa_f32x2_to_bf16x2(p00, p01);
            p_frag[kt][1] = tensa_f32x2_to_bf16x2(p10, p11);
            p_frag[kt][2] = tensa_f32x2_to_bf16x2(q00, q01);
            p_frag[kt][3] = tensa_f32x2_to_bf16x2(q10, q11);
        }
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 1);
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 2);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 1);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 2);
        m0 = m0_new;
        m1 = m1_new;
        l0 += sum0;
        l1 += sum1;

        if constexpr (SHARED_KV_TILE) {
            __syncthreads();
            for (uint idx = tid; idx < BK * HD8; idx += 128u) {
                const uint lk = idx / HD8;
                const uint ld8 = idx - lk * HD8;
                const uint phys = sPhys[lk];
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (phys != 0xffffffffu) {
                    const bf16_t* vp = v_cache + static_cast<ulong>(phys) * kv_stride + kv_h_off + (ld8 << 3);
                    vv = __ldg(reinterpret_cast<const uint4*>(vp));
                }
                *reinterpret_cast<uint4*>(sV + lk * D_PAD + (ld8 << 3)) = vv;
            }
            __syncthreads();
        }

#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint v_row = kt * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                uint bf[2];
                tensa_ldmatrix_x2_trans(bf, sV + v_row * D_PAD + nt * 8u);
                tensa_mma_m16n8k16_bf16(o_acc[nt], p_frag[kt], bf, o_acc[nt]);
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        if (gr0 < p.q_len) {
            bf16_t* dst = out + static_cast<ulong>(gr0) * q_stride + q_h_off + gd0;
            *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
        }
        if (gr1 < p.q_len) {
            bf16_t* dst = out + static_cast<ulong>(gr1) * q_stride + q_h_off + gd0;
            *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 2) causal_ring_sdpa_tc_d128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k_cache,
    const bf16_t* __restrict__ v_cache,
    bf16_t* __restrict__ out,
    CausalRingSdpaParams p
) { causal_ring_sdpa_tc_impl<128u, 64u, false>(q, k_cache, v_cache, out, p, threadgroup_position_in_grid()); }

TENSA_KERNEL_BOUNDS(128, 2) causal_ring_sdpa_tc_d256_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k_cache,
    const bf16_t* __restrict__ v_cache,
    bf16_t* __restrict__ out,
    CausalRingSdpaParams p
) { causal_ring_sdpa_tc_impl<256u, 32u, false>(q, k_cache, v_cache, out, p, threadgroup_position_in_grid()); }

TENSA_KERNEL_BOUNDS(128, 2) causal_ring_sdpa_tc_d512_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k_cache,
    const bf16_t* __restrict__ v_cache,
    bf16_t* __restrict__ out,
    CausalRingSdpaParams p
) { causal_ring_sdpa_tc_impl<512u, 16u, true>(q, k_cache, v_cache, out, p, threadgroup_position_in_grid()); }

#endif  // __CUDA_ARCH__ >= 800

// ---------------------------------------------------------------------------
// Pointer-Table Batched Decode Kernels (`1 <= B <= 16`) eliminating `3 * B`
// per-slot launches per layer across all 60 layers of Gemma 4 31B.
// ---------------------------------------------------------------------------

struct GemmaPtrTable16 {
    ulong ptrs[16];
};

struct GemmaU32Table16 {
    uint vals[16];
};

TENSA_KERNEL q_norm_rope_batched_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q_in,
    const bf16_t* __restrict__ q_norm_w,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    bf16_t* __restrict__ q_out,
    QNormRopeParams p,
    GemmaU32Table16 pos_tbl
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint h = tgid.x, bi = tgid.y;
    if (h >= p.n_heads || bi >= p.s || bi >= 16u) return;
    q_norm_rope_core(
        q_in, q_norm_w, cos_tbl, sin_tbl, q_out,
        h, bi, tensa_select_u32_16(pos_tbl.vals, bi), p.n_heads, p.head_dim, p.eps,
        thread_index_in_threadgroup()
    );
}

TENSA_KERNEL qkv_norm_rope_write_kv_batched_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ qkv,
    const bf16_t* __restrict__ q_norm_w,
    const bf16_t* __restrict__ k_norm_w,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    bf16_t* __restrict__ q_out,
    QkvWriteKvParams p,
    GemmaPtrTable16 k_ptrs,
    GemmaPtrTable16 v_ptrs,
    GemmaU32Table16 pos_tbl,
    GemmaU32Table16 ring_tbl
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint h_slot = tgid.x, bi = tgid.y;
    uint total_heads = p.n_heads + ((p.k_eq_v != 0u) ? p.kv_heads : (2u * p.kv_heads));
    if (h_slot >= total_heads || bi >= p.s || bi >= 16u) return;
    uint pos = tensa_select_u32_16(pos_tbl.vals, bi);
    uint ring_cap = tensa_select_u32_16(ring_tbl.vals, bi);
    uint phys_row = (ring_cap > 0u) ? (pos % ring_cap) : pos;
    bf16_t* k_cache = reinterpret_cast<bf16_t*>(tensa_select_u64_16(k_ptrs.ptrs, bi));
    bf16_t* v_cache = reinterpret_cast<bf16_t*>(tensa_select_u64_16(v_ptrs.ptrs, bi));
    qkv_norm_rope_core(
        qkv, q_norm_w, k_norm_w, cos_tbl, sin_tbl, q_out, k_cache, v_cache,
        h_slot, bi, pos, phys_row, p.n_heads, p.kv_heads, p.head_dim, p.k_eq_v, p.eps,
        thread_index_in_threadgroup()
    );
}

TENSA_KERNEL causal_ring_sdpa_split_batched_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* __restrict__ q_all,
    float* __restrict__ partials_all,
    CausalRingSdpaSplitParams p,
    uint partial_slot_floats,
    GemmaPtrTable16 k_ptrs,
    GemmaPtrTable16 v_ptrs,
    GemmaU32Table16 pos_tbl,
    GemmaU32Table16 ring_tbl
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint split = tgid.x, kvh = tgid.y, bi = tgid.z;
    if (split >= p.num_splits || kvh >= p.kv_heads || bi >= p.q_pos || bi >= 16u) return;
    const bf16_t* k_cache = reinterpret_cast<const bf16_t*>(tensa_select_u64_16(k_ptrs.ptrs, bi));
    const bf16_t* v_cache = reinterpret_cast<const bf16_t*>(tensa_select_u64_16(v_ptrs.ptrs, bi));
    const bf16_t* q = q_all + static_cast<ulong>(bi) * static_cast<ulong>(p.n_heads) * static_cast<ulong>(p.head_dim);
    float* partials = partials_all + static_cast<ulong>(bi) * static_cast<ulong>(partial_slot_floats);
    causal_ring_sdpa_split_dispatch(
        q, k_cache, v_cache, partials,
        tensa_select_u32_16(pos_tbl.vals, bi), tensa_select_u32_16(ring_tbl.vals, bi),
        p, split, kvh
    );
}

TENSA_KERNEL causal_ring_sdpa_split_reduce_batched_bf16(
    TENSA_GRID_PARAM,
    const float* __restrict__ partials_all,
    bf16_t* __restrict__ out_all,
    CausalRingSdpaSplitParams p,
    uint partial_slot_floats
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint bi = tgid.x, h = tgid.y;
    if (bi >= p.q_pos || bi >= 16u || h >= p.n_heads) return;
    const float* partials = partials_all + static_cast<ulong>(bi) * static_cast<ulong>(partial_slot_floats);
    bf16_t* o_ptr = out_all + (static_cast<ulong>(bi) * static_cast<ulong>(p.n_heads) + static_cast<ulong>(h)) * static_cast<ulong>(p.head_dim);
    causal_ring_sdpa_reduce_dispatch(partials, o_ptr, h, p);
}
