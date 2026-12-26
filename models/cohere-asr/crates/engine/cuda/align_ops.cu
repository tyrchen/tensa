#include "common.cuh"

// ============================================================================
// FP32 Alignment Heads: CTC Word Timestamp Head + Dilated Word Boundary Head
// Matches `_keep_in_fp32_modules_strict = ["alignment_head"]`
// ============================================================================

/// Projects encoder hidden state [T_enc, D_enc] (bf16) through CTC head [V, D_enc] (bf16) + bias -> [T_enc, V] (f32).
TENSA_KERNEL ctc_head_bf16_to_f32(
    TENSA_GRID_PARAM,
    const bfloat* h,
    const bfloat* w,
    const bfloat* bias,
    float* out,
    uint t_enc,
    uint d_enc,
    uint vocab
) {
    const uint3 gid = thread_position_in_grid();
    const uint v = gid.x;
    const uint t = gid.y;
    if (v >= vocab || t >= t_enc) return;

    const bfloat* hr = h + static_cast<ulong>(t) * static_cast<ulong>(d_enc);
    const bfloat* wr = w + static_cast<ulong>(v) * static_cast<ulong>(d_enc);
    float acc = static_cast<float>(bias[v]);
    const uint d4 = d_enc / 4u;
    for (uint i = 0; i < d4; ++i) {
        const uint b = i * 4u;
        const float4 hv = make_float4(
            static_cast<float>(hr[b]),
            static_cast<float>(hr[b + 1u]),
            static_cast<float>(hr[b + 2u]),
            static_cast<float>(hr[b + 3u])
        );
        const float4 wv = make_float4(
            static_cast<float>(wr[b]),
            static_cast<float>(wr[b + 1u]),
            static_cast<float>(wr[b + 2u]),
            static_cast<float>(wr[b + 3u])
        );
        acc += tensa_dot4(hv, wv);
    }
    for (uint i = d4 * 4u; i < d_enc; ++i) {
        acc = fmaf(static_cast<float>(hr[i]), static_cast<float>(wr[i]), acc);
    }
    out[static_cast<ulong>(t) * static_cast<ulong>(vocab) + static_cast<ulong>(v)] = acc;
}

/// Fused CohereAsrV2AlignmentHeadProjector:
///   out[t_mel, c] = (enc_proj(h18[t_mel / 8])[c] + sub[t_mel % 8, c])  [if t_mel / 8 < T_enc else 0]
///                 + mel_proj_conv1d(mel, k=5, p=2)[t_mel, c]
/// Layout: out is [T_mel, C_align] (row-major, FP32).
TENSA_KERNEL boundary_projector_f32(
    TENSA_GRID_PARAM,
    const bfloat* h18,       // [T_enc, D_enc]
    const bfloat* enc_w,     // [C_align, D_enc]
    const bfloat* enc_b,     // [C_align]
    const bfloat* sub,       // [subsampling_factor, C_align]
    const float* mel,        // [T_mel, num_mel_bins]
    const bfloat* mel_w,     // [C_align, num_mel_bins, 5]
    const bfloat* mel_b,     // [C_align]
    float* out,              // [T_mel, C_align]
    uint t_mel,
    uint t_enc,
    uint d_enc,
    uint num_mel,
    uint c_align,
    uint sub_factor
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint tm = gid.y;
    if (c >= c_align || tm >= t_mel) return;

    // 1. Encoder projection + subframe embedding
    const uint te = tm / sub_factor;
    const uint sf = tm % sub_factor;
    float enc_val = 0.0f;
    if (te < t_enc) {
        const bfloat* hr = h18 + static_cast<ulong>(te) * static_cast<ulong>(d_enc);
        const bfloat* wr = enc_w + static_cast<ulong>(c) * static_cast<ulong>(d_enc);
        enc_val = static_cast<float>(enc_b[c]) + static_cast<float>(sub[static_cast<ulong>(sf) * static_cast<ulong>(c_align) + static_cast<ulong>(c)]);
        for (uint d = 0; d < d_enc; ++d) {
            enc_val = fmaf(static_cast<float>(hr[d]), static_cast<float>(wr[d]), enc_val);
        }
    }

    // 2. Mel Conv1d (in=num_mel, out=c_align, k=5, pad=2)
    float mel_val = static_cast<float>(mel_b[c]);
    const bfloat* mw_c = mel_w + static_cast<ulong>(c) * static_cast<ulong>(num_mel) * 5u;
    for (int k = 0; k < 5; ++k) {
        const int ti = static_cast<int>(tm) + k - 2;
        if (ti < 0 || ti >= static_cast<int>(t_mel)) continue;
        const float* mr = mel + static_cast<ulong>(ti) * static_cast<ulong>(num_mel);
        for (uint m = 0; m < num_mel; ++m) {
            mel_val = fmaf(mr[m], static_cast<float>(mw_c[static_cast<ulong>(m) * 5u + static_cast<ulong>(k)]), mel_val);
        }
    }

    out[static_cast<ulong>(tm) * static_cast<ulong>(c_align) + static_cast<ulong>(c)] = enc_val + mel_val;
}

/// Exact MaskedGroupNorm(num_groups=1) over [0 .. valid_t) x [0 .. C).
/// Single threadgroup (256 threads) computes global mean & unbiased=False var, then normalizes.
/// Input/Output layout: [T_mel, C] (FP32). Masked frames (t >= valid_t) are set to 0.
TENSA_KERNEL masked_groupnorm1_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const bfloat* weight,
    const bfloat* bias,
    float* out,
    uint t_mel,
    uint valid_t,
    uint c_dim
) {
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = threads_per_threadgroup().x;

    __shared__ float s_sum[256];
    __shared__ float s_sq[256];

    const ulong total_valid = static_cast<ulong>(valid_t) * static_cast<ulong>(c_dim);
    float local_sum = 0.0f;
    for (ulong i = tid; i < total_valid; i += tg_size) {
        local_sum += x[i];
    }
    s_sum[tid] = local_sum;
    __syncthreads();
    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }
    const float mean = (total_valid > 0u) ? (s_sum[0] / static_cast<float>(total_valid)) : 0.0f;

    float local_sq = 0.0f;
    for (ulong i = tid; i < total_valid; i += tg_size) {
        const float d = x[i] - mean;
        local_sq = fmaf(d, d, local_sq);
    }
    s_sq[tid] = local_sq;
    __syncthreads();
    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) s_sq[tid] += s_sq[tid + stride];
        __syncthreads();
    }
    const float var = (total_valid > 0u) ? (s_sq[0] / static_cast<float>(total_valid)) : 0.0f;
    const float inv_std = rsqrtf(var + 1e-5f);

    const ulong total_all = static_cast<ulong>(t_mel) * static_cast<ulong>(c_dim);
    for (ulong i = tid; i < total_all; i += tg_size) {
        const uint t = static_cast<uint>(i / c_dim);
        const uint c = static_cast<uint>(i % c_dim);
        if (t >= valid_t) {
            out[i] = 0.0f;
        } else {
            out[i] = fmaf((x[i] - mean) * inv_std, static_cast<float>(weight[c]), static_cast<float>(bias[c]));
        }
    }
}

/// Dilated Conv1d(C -> C, k=5, dilation=d, padding=2*d) + exact GELU.
/// Input/Output: [T_mel, C] (FP32), Weight: [C, C, 5] (bf16), Bias: [C] (bf16).
TENSA_KERNEL boundary_dilated_conv_gelu_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const bfloat* w,
    const bfloat* bias,
    float* out,
    uint t_mel,
    uint c_dim,
    uint dilation
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint tm = gid.y;
    if (co >= c_dim || tm >= t_mel) return;

    const bfloat* w_co = w + static_cast<ulong>(co) * static_cast<ulong>(c_dim) * 5u;
    float acc = static_cast<float>(bias[co]);
    const int pad = static_cast<int>(2u * dilation);
    for (int k = 0; k < 5; ++k) {
        const int ti = static_cast<int>(tm) + k * static_cast<int>(dilation) - pad;
        if (ti < 0 || ti >= static_cast<int>(t_mel)) continue;
        const float* xr = x + static_cast<ulong>(ti) * static_cast<ulong>(c_dim);
        for (uint ci = 0; ci < c_dim; ++ci) {
            acc = fmaf(xr[ci], static_cast<float>(w_co[static_cast<ulong>(ci) * 5u + static_cast<ulong>(k)]), acc);
        }
    }
    out[static_cast<ulong>(tm) * static_cast<ulong>(c_dim) + static_cast<ulong>(co)] = tensa_gelu_exact_f32(acc);
}

/// Pointwise 1x1 Conv1d(C_in -> C_out) with optional residual addition and optional valid_t mask.
/// Input: [T_mel, C_in] (FP32), Weight: [C_out, C_in, 1] (bf16), Bias: [C_out] (bf16),
/// Residual: [T_mel, C_out] (FP32), Output: [T_mel, C_out] (FP32).
TENSA_KERNEL boundary_pw_conv_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const bfloat* w,
    const bfloat* bias,
    const float* residual,
    float* out,
    uint t_mel,
    uint valid_t,
    uint c_in,
    uint c_out,
    uint add_residual,
    uint apply_mask
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint tm = gid.y;
    if (co >= c_out || tm >= t_mel) return;

    const ulong out_idx = static_cast<ulong>(tm) * static_cast<ulong>(c_out) + static_cast<ulong>(co);
    if (apply_mask != 0u && tm >= valid_t) {
        out[out_idx] = 0.0f;
        return;
    }

    const float* xr = x + static_cast<ulong>(tm) * static_cast<ulong>(c_in);
    const bfloat* wr = w + static_cast<ulong>(co) * static_cast<ulong>(c_in);
    float acc = static_cast<float>(bias[co]);
    for (uint ci = 0; ci < c_in; ++ci) {
        acc = fmaf(xr[ci], static_cast<float>(wr[ci]), acc);
    }
    if (add_residual != 0u) {
        acc += residual[out_idx];
    }
    out[out_idx] = acc;
}

// ============================================================================
// Accelerated Alignment Head Kernels (SM80 TC CTC + Pre-projected Boundary)
// ============================================================================

/// Tiled SM80 BF16 Tensor Core CTC head (`[T_enc, D_enc]` bf16 -> `[T_enc, V]` exact FP32).
/// Grid: (ceil(V / 64), ceil(T_enc / 32), 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) ctc_head_tiled_f32(
    TENSA_GRID_PARAM,
    const bfloat* h,
    const bfloat* w,
    const bfloat* bias,
    float* out,
    uint t_enc,
    uint d_enc,
    uint vocab
) {
    constexpr uint BM = 32u, BN = 64u, BK = 32u;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= t_enc || col0 >= vocab) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ ushort sA[BM * BK];
    __shared__ ushort sB[BN * BK];

    const uint warp_m = (sg >> 1) * 16u;
    const uint warp_n = (sg & 1u) * 32u;
    const uint g = lane >> 2;
    const uint t4 = lane & 3u;

    float c[4][4];
#pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
        c[ni][0] = 0.0f; c[ni][1] = 0.0f; c[ni][2] = 0.0f; c[ni][3] = 0.0f;
    }

    for (uint k0 = 0u; k0 < d_enc; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            const uint r = idx >> 5;
            const uint k = idx & 31u;
            const uint gr = row0 + r;
            const uint gk = k0 + k;
            sA[idx] = (gr < t_enc && gk < d_enc)
                ? reinterpret_cast<const ushort*>(h)[static_cast<ulong>(gr) * d_enc + gk]
                : 0u;
        }
        for (uint idx = tid; idx < BN * BK; idx += 128u) {
            const uint r = idx >> 5;
            const uint k = idx & 31u;
            const uint gc = col0 + r;
            const uint gk = k0 + k;
            sB[idx] = (gc < vocab && gk < d_enc)
                ? reinterpret_cast<const ushort*>(w)[static_cast<ulong>(gc) * d_enc + gk]
                : 0u;
        }
        __syncthreads();

#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint ko = ks * 16u;
            const uint ar0 = warp_m + g;
            const uint ar1 = warp_m + g + 8u;
            uint a_reg[4];
            a_reg[0] = static_cast<uint>(sA[ar0 * BK + ko + 2u * t4])
                     | (static_cast<uint>(sA[ar0 * BK + ko + 2u * t4 + 1u]) << 16);
            a_reg[1] = static_cast<uint>(sA[ar1 * BK + ko + 2u * t4])
                     | (static_cast<uint>(sA[ar1 * BK + ko + 2u * t4 + 1u]) << 16);
            a_reg[2] = static_cast<uint>(sA[ar0 * BK + ko + 8u + 2u * t4])
                     | (static_cast<uint>(sA[ar0 * BK + ko + 8u + 2u * t4 + 1u]) << 16);
            a_reg[3] = static_cast<uint>(sA[ar1 * BK + ko + 8u + 2u * t4])
                     | (static_cast<uint>(sA[ar1 * BK + ko + 8u + 2u * t4 + 1u]) << 16);
#pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                const uint br = warp_n + ni * 8u + g;
                uint b_reg[2];
                b_reg[0] = static_cast<uint>(sB[br * BK + ko + 2u * t4])
                         | (static_cast<uint>(sB[br * BK + ko + 2u * t4 + 1u]) << 16);
                b_reg[1] = static_cast<uint>(sB[br * BK + ko + 8u + 2u * t4])
                         | (static_cast<uint>(sB[br * BK + ko + 8u + 2u * t4 + 1u]) << 16);
                tensa_mma_m16n8k16_bf16(c[ni], a_reg, b_reg, c[ni]);
            }
        }
        __syncthreads();
    }

    const uint gm0 = row0 + warp_m + g;
    const uint gm1 = gm0 + 8u;
#pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
        const uint gn0 = col0 + warp_n + ni * 8u + 2u * t4;
        const uint gn1 = gn0 + 1u;
        if (gm0 < t_enc && gn0 < vocab) out[static_cast<ulong>(gm0) * vocab + gn0] = c[ni][0] + static_cast<float>(bias[gn0]);
        if (gm0 < t_enc && gn1 < vocab) out[static_cast<ulong>(gm0) * vocab + gn1] = c[ni][1] + static_cast<float>(bias[gn1]);
        if (gm1 < t_enc && gn0 < vocab) out[static_cast<ulong>(gm1) * vocab + gn0] = c[ni][2] + static_cast<float>(bias[gn0]);
        if (gm1 < t_enc && gn1 < vocab) out[static_cast<ulong>(gm1) * vocab + gn1] = c[ni][3] + static_cast<float>(bias[gn1]);
    }
#else
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint r = idx / BN;
        const uint col = idx % BN;
        const uint gr = row0 + r;
        const uint gc = col0 + col;
        if (gr >= t_enc || gc >= vocab) continue;
        float acc = static_cast<float>(bias[gc]);
        const bfloat* hr = h + static_cast<ulong>(gr) * d_enc;
        const bfloat* wr = w + static_cast<ulong>(gc) * d_enc;
        for (uint k = 0u; k < d_enc; ++k) {
            acc = fmaf(static_cast<float>(hr[k]), static_cast<float>(wr[k]), acc);
        }
        out[static_cast<ulong>(gr) * vocab + gc] = acc;
    }
#endif
}

TENSA_KERNEL boundary_enc_proj_f32(
    TENSA_GRID_PARAM,
    const bfloat* h18,
    const bfloat* enc_w,
    const bfloat* enc_b,
    float* enc_proj,
    uint t_enc,
    uint d_enc,
    uint c_align
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint c = tgid.x;
    const uint te = tgid.y;
    if (c >= c_align || te >= t_enc) return;

    const bfloat* hr = h18 + static_cast<ulong>(te) * static_cast<ulong>(d_enc);
    const bfloat* wr = enc_w + static_cast<ulong>(c) * static_cast<ulong>(d_enc);
    float acc = 0.0f;
    for (uint d = lane; d < d_enc; d += 32u) {
        acc = fmaf(static_cast<float>(hr[d]), static_cast<float>(wr[d]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        enc_proj[static_cast<ulong>(te) * static_cast<ulong>(c_align) + static_cast<ulong>(c)] =
            acc + static_cast<float>(enc_b[c]);
    }
}

TENSA_KERNEL boundary_projector_preproj_f32(
    TENSA_GRID_PARAM,
    const float* enc_proj,
    const bfloat* sub,
    const float* mel,
    const bfloat* mel_w_t,
    const bfloat* mel_b,
    float* out,
    uint t_mel,
    uint t_enc,
    uint num_mel,
    uint c_align,
    uint sub_factor
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint tm = gid.y;
    if (c >= c_align || tm >= t_mel) return;

    const uint te = tm / sub_factor;
    const uint sf = tm % sub_factor;
    const float enc_val = (te < t_enc)
        ? (enc_proj[static_cast<ulong>(te) * static_cast<ulong>(c_align) + static_cast<ulong>(c)]
           + static_cast<float>(sub[static_cast<ulong>(sf) * static_cast<ulong>(c_align) + static_cast<ulong>(c)]))
        : 0.0f;

    float mel_val = static_cast<float>(mel_b[c]);
    const bfloat* mw_c = mel_w_t + static_cast<ulong>(c) * 5ul * static_cast<ulong>(num_mel);
    const uint m4 = num_mel >> 2;
    for (int k = 0; k < 5; ++k) {
        const int ti = static_cast<int>(tm) + k - 2;
        if (ti < 0 || ti >= static_cast<int>(t_mel)) continue;
        const float* mr = mel + static_cast<ulong>(ti) * static_cast<ulong>(num_mel);
        const bfloat* wk = mw_c + static_cast<ulong>(k) * static_cast<ulong>(num_mel);
        for (uint i = 0u; i < m4; ++i) {
            const uint b = i << 2;
            const float4 mv = *reinterpret_cast<const float4*>(mr + b);
            const uint2 wv = __ldg(reinterpret_cast<const uint2*>(wk + b));
            mel_val = fmaf(mv.x, bf16_to_f32(wv.x & 0xffffu),
                      fmaf(mv.y, bf16_to_f32(wv.x >> 16),
                      fmaf(mv.z, bf16_to_f32(wv.y & 0xffffu),
                      fmaf(mv.w, bf16_to_f32(wv.y >> 16), mel_val))));
        }
        for (uint m = m4 << 2; m < num_mel; ++m) {
            mel_val = fmaf(mr[m], static_cast<float>(wk[m]), mel_val);
        }
    }
    out[static_cast<ulong>(tm) * static_cast<ulong>(c_align) + static_cast<ulong>(c)] = enc_val + mel_val;
}

TENSA_KERNEL boundary_dilated_conv_gelu_v4_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const bfloat* w_t,
    const bfloat* bias,
    float* out,
    uint t_mel,
    uint c_dim,
    uint dilation
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint tm = gid.y;
    if (co >= c_dim || tm >= t_mel) return;

    const bfloat* w_co = w_t + static_cast<ulong>(co) * 5ul * static_cast<ulong>(c_dim);
    float acc = static_cast<float>(bias[co]);
    const int pad = static_cast<int>(2u * dilation);
    const uint c4 = c_dim >> 2;
    for (int k = 0; k < 5; ++k) {
        const int ti = static_cast<int>(tm) + k * static_cast<int>(dilation) - pad;
        if (ti < 0 || ti >= static_cast<int>(t_mel)) continue;
        const float* xr = x + static_cast<ulong>(ti) * static_cast<ulong>(c_dim);
        const bfloat* wk = w_co + static_cast<ulong>(k) * static_cast<ulong>(c_dim);
        for (uint i = 0u; i < c4; ++i) {
            const uint b = i << 2;
            const float4 xv = *reinterpret_cast<const float4*>(xr + b);
            const uint2 wv = __ldg(reinterpret_cast<const uint2*>(wk + b));
            acc = fmaf(xv.x, bf16_to_f32(wv.x & 0xffffu),
                  fmaf(xv.y, bf16_to_f32(wv.x >> 16),
                  fmaf(xv.z, bf16_to_f32(wv.y & 0xffffu),
                  fmaf(xv.w, bf16_to_f32(wv.y >> 16), acc))));
        }
        for (uint ci = c4 << 2; ci < c_dim; ++ci) {
            acc = fmaf(xr[ci], static_cast<float>(wk[ci]), acc);
        }
    }
    out[static_cast<ulong>(tm) * static_cast<ulong>(c_dim) + static_cast<ulong>(co)] = tensa_gelu_exact_f32(acc);
}

TENSA_KERNEL boundary_pw_conv_v4_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const bfloat* w,
    const bfloat* bias,
    const float* residual,
    float* out,
    uint t_mel,
    uint valid_t,
    uint c_in,
    uint c_out,
    uint add_residual,
    uint apply_mask
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint tm = gid.y;
    if (co >= c_out || tm >= t_mel) return;

    const ulong out_idx = static_cast<ulong>(tm) * static_cast<ulong>(c_out) + static_cast<ulong>(co);
    if (apply_mask != 0u && tm >= valid_t) {
        out[out_idx] = 0.0f;
        return;
    }

    const float* xr = x + static_cast<ulong>(tm) * static_cast<ulong>(c_in);
    const bfloat* wr = w + static_cast<ulong>(co) * static_cast<ulong>(c_in);
    float acc = static_cast<float>(bias[co]);
    const uint c4 = c_in >> 2;
    for (uint i = 0u; i < c4; ++i) {
        const uint b = i << 2;
        const float4 xv = *reinterpret_cast<const float4*>(xr + b);
        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(wr + b));
        acc = fmaf(xv.x, bf16_to_f32(wv.x & 0xffffu),
              fmaf(xv.y, bf16_to_f32(wv.x >> 16),
              fmaf(xv.z, bf16_to_f32(wv.y & 0xffffu),
              fmaf(xv.w, bf16_to_f32(wv.y >> 16), acc))));
    }
    for (uint ci = c4 << 2; ci < c_in; ++ci) {
        acc = fmaf(xr[ci], static_cast<float>(wr[ci]), acc);
    }
    if (add_residual != 0u) {
        acc += residual[out_idx];
    }
    out[out_idx] = acc;
}
