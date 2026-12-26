#include "common.cuh"

// ============================================================================
// ACE-Music EAR-VAE2 SpecDecoder CUDA Kernels (mirrors shaders/decoder_ops.metal)
// ============================================================================

namespace ace_decoder_detail {

__device__ __forceinline__ float4 f16x4_to_f32x4(const ushort* p) {
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
    return make_float4(
        f16_to_f32(static_cast<ushort>(raw.x & 0xffffu)),
        f16_to_f32(static_cast<ushort>(raw.x >> 16)),
        f16_to_f32(static_cast<ushort>(raw.y & 0xffffu)),
        f16_to_f32(static_cast<ushort>(raw.y >> 16))
    );
}

}  // namespace ace_decoder_detail

// 1D SnakeBeta activation in FP32: out[t, c] = x + inv_beta[c] * sin(x * alpha[c])^2.
// Grid: (channels, seq_len, 1).
TENSA_KERNEL snake_beta_1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* alpha,
    const float* inv_beta,
    float* out,
    uint seq_len,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= channels || t >= seq_len) return;
    const ulong idx = static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    const float xv = x[idx];
    const float s = sinf(xv * alpha[c]);
    out[idx] = fmaf(inv_beta[c], s * s, xv);
}

// 1D pointwise Conv1d (k = 1, FP32): out[t, c_out] = dot(x[t, :], w[c_out, :]) + bias[c_out].
// Grid: (c_out, seq_len, 1).
TENSA_KERNEL conv1d_k1_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* weight,
    const float* bias,
    float* out,
    uint seq_len,
    uint c_in,
    uint c_out,
    uint has_bias
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint t = gid.y;
    if (co >= c_out || t >= seq_len) return;

    const float* x_row = x + static_cast<ulong>(t) * static_cast<ulong>(c_in);
    const float* w_row = weight + static_cast<ulong>(co) * static_cast<ulong>(c_in);
    float acc = (has_bias != 0u) ? bias[co] : 0.0f;

    const bool vec4_ok = ((c_in & 3u) == 0u)
        && ((reinterpret_cast<size_t>(x_row) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w_row) & 15u) == 0u);
    if (vec4_ok) {
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const uint vec_n = c_in >> 2u;
        for (uint v = 0u; v < vec_n; ++v) {
            acc += tensa_dot4(__ldg(x4 + v), __ldg(w4 + v));
        }
    } else {
        for (uint ci = 0u; ci < c_in; ++ci) {
            acc = fmaf(x_row[ci], w_row[ci], acc);
        }
    }
    out[static_cast<ulong>(t) * static_cast<ulong>(c_out) + static_cast<ulong>(co)] = acc;
}

// Elementwise FP32 residual add: out[i] = a[i] + b[i] (safe in-place).
// Grid: (count, 1, 1).
TENSA_KERNEL add_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* out,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    out[gid] = a[gid] + b[gid];
}

// Converts FP32 buffer to FP16.
// Grid: (count, 1, 1).
TENSA_KERNEL f32_to_f16(
    TENSA_GRID_PARAM,
    const float* src,
    ushort* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = f32_to_f16(src[gid]);
}

// Converts FP16 buffer to FP32.
// Grid: (count, 1, 1).
TENSA_KERNEL f16_to_f32(
    TENSA_GRID_PARAM,
    const ushort* src,
    float* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = f16_to_f32(src[gid]);
}

// Transposes EAR-VAE2 1D bottleneck FP32 [T, C, F] into 2D NHWC FP16 [T, F, C].
// Grid: (channels, freq_bins, time_len).
TENSA_KERNEL bottleneck_to_nhwc_f16(
    TENSA_GRID_PARAM,
    const float* src,
    ushort* dst,
    uint time_len,
    uint channels,
    uint freq_bins
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint f = gid.y;
    const uint t = gid.z;
    if (c >= channels || f >= freq_bins || t >= time_len) return;

    const ulong src_idx = (static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c))
        * static_cast<ulong>(freq_bins) + static_cast<ulong>(f);
    const ulong dst_idx = (static_cast<ulong>(t) * static_cast<ulong>(freq_bins) + static_cast<ulong>(f))
        * static_cast<ulong>(channels) + static_cast<ulong>(c);
    dst[dst_idx] = f32_to_f16(src[src_idx]);
}

// 2D SnakeBeta activation in NHWC [T, F, C] (FP16 I/O, FP32 math, per-frequency alpha/inv_beta).
// Grid: (channels, freq_bins, time_len).
TENSA_KERNEL snake_beta_2d_f16(
    TENSA_GRID_PARAM,
    const ushort* x,
    const float* alpha,
    const float* inv_beta,
    ushort* out,
    uint time_len,
    uint freq_bins,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint f = gid.y;
    const uint t = gid.z;
    if (c >= channels || f >= freq_bins || t >= time_len) return;

    const ulong idx = (static_cast<ulong>(t) * static_cast<ulong>(freq_bins) + static_cast<ulong>(f))
        * static_cast<ulong>(channels) + static_cast<ulong>(c);
    const float xv = f16_to_f32(x[idx]);
    const float s = sinf(xv * alpha[f]);
    out[idx] = f32_to_f16(fmaf(inv_beta[f], s * s, xv));
}

// Direct 2D convolution (stride=(1,1), NHWC [T, F, C_in] -> [T, F, C_out], FP16 I/O, FP32 acc).
// Grid: (c_out, freq_bins, time_len).
TENSA_KERNEL conv2d_direct_f16(
    TENSA_GRID_PARAM,
    const ushort* x,
    const ushort* weight,
    const float* bias,
    ushort* out,
    uint time_len,
    uint freq_bins,
    uint c_in,
    uint c_out,
    uint k_t,
    uint k_f,
    uint pad_t,
    uint pad_f,
    uint has_bias
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint of = gid.y;
    const uint ot = gid.z;
    if (co >= c_out || of >= freq_bins || ot >= time_len) return;

    float acc = (has_bias != 0u) ? bias[co] : 0.0f;
    const ulong w_co_base = static_cast<ulong>(co) * static_cast<ulong>(k_t)
        * static_cast<ulong>(k_f) * static_cast<ulong>(c_in);
    const bool vec4_ok = ((c_in & 3u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(weight) & 7u) == 0u);
    const uint vec_n = c_in >> 2u;

    for (uint kt = 0u; kt < k_t; ++kt) {
        int it = static_cast<int>(ot) + static_cast<int>(kt) - static_cast<int>(pad_t);
        if (it < 0 || static_cast<uint>(it) >= time_len) continue;
        for (uint kf = 0u; kf < k_f; ++kf) {
            int if_idx = static_cast<int>(of) + static_cast<int>(kf) - static_cast<int>(pad_f);
            if (if_idx < 0 || static_cast<uint>(if_idx) >= freq_bins) continue;

            const ulong x_base = (static_cast<ulong>(static_cast<uint>(it)) * static_cast<ulong>(freq_bins)
                + static_cast<ulong>(static_cast<uint>(if_idx))) * static_cast<ulong>(c_in);
            const ulong w_base = w_co_base + (static_cast<ulong>(kt) * static_cast<ulong>(k_f)
                + static_cast<ulong>(kf)) * static_cast<ulong>(c_in);
            if (vec4_ok) {
                const ushort* xp = x + x_base;
                const ushort* wp = weight + w_base;
                for (uint v = 0u; v < vec_n; ++v) {
                    acc += tensa_dot4(
                        ace_decoder_detail::f16x4_to_f32x4(xp + v * 4u),
                        ace_decoder_detail::f16x4_to_f32x4(wp + v * 4u)
                    );
                }
            } else {
                for (uint ci = 0u; ci < c_in; ++ci) {
                    acc = fmaf(f16_to_f32(x[x_base + ci]), f16_to_f32(weight[w_base + ci]), acc);
                }
            }
        }
    }

    const ulong o_idx = (static_cast<ulong>(ot) * static_cast<ulong>(freq_bins)
        + static_cast<ulong>(of)) * static_cast<ulong>(c_out) + static_cast<ulong>(co);
    out[o_idx] = f32_to_f16(acc);
}

// Phase-grouped 2D transposed convolution (FP16 I/O, FP32 acc) with optional fused shortcut add.
// Grid: (c_out, out_f, out_t).
TENSA_KERNEL conv_transpose2d_phase_f16(
    TENSA_GRID_PARAM,
    const ushort* x,
    const ushort* weight,
    const float* bias,
    const ushort* shortcut,
    ushort* out,
    uint in_t,
    uint in_f,
    uint c_in,
    uint c_out,
    uint k_t,
    uint k_f,
    uint stride_t,
    uint stride_f,
    uint pad_t,
    uint pad_f,
    uint has_bias,
    uint has_shortcut
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint of = gid.y;
    const uint ot = gid.z;
    const uint out_t = in_t * stride_t;
    const uint out_f = in_f * stride_f;
    if (co >= c_out || of >= out_f || ot >= out_t) return;

    float acc = (has_bias != 0u) ? bias[co] : 0.0f;
    const ulong w_co_base = static_cast<ulong>(co) * static_cast<ulong>(k_t)
        * static_cast<ulong>(k_f) * static_cast<ulong>(c_in);
    const bool vec4_ok = ((c_in & 3u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(weight) & 7u) == 0u);
    const uint vec_n = c_in >> 2u;

    const uint pt = (ot + pad_t) % stride_t;
    const uint pf = (of + pad_f) % stride_f;

    for (uint kt = pt; kt < k_t; kt += stride_t) {
        int num_t = static_cast<int>(ot) + static_cast<int>(pad_t) - static_cast<int>(kt);
        if (num_t < 0) continue;
        const uint it = static_cast<uint>(num_t) / stride_t;
        if (it >= in_t) continue;

        for (uint kf = pf; kf < k_f; kf += stride_f) {
            int num_f = static_cast<int>(of) + static_cast<int>(pad_f) - static_cast<int>(kf);
            if (num_f < 0) continue;
            const uint if_idx = static_cast<uint>(num_f) / stride_f;
            if (if_idx >= in_f) continue;

            const ulong x_base = (static_cast<ulong>(it) * static_cast<ulong>(in_f)
                + static_cast<ulong>(if_idx)) * static_cast<ulong>(c_in);
            const ulong w_base = w_co_base + (static_cast<ulong>(kt) * static_cast<ulong>(k_f)
                + static_cast<ulong>(kf)) * static_cast<ulong>(c_in);
            if (vec4_ok) {
                const ushort* xp = x + x_base;
                const ushort* wp = weight + w_base;
                for (uint v = 0u; v < vec_n; ++v) {
                    acc += tensa_dot4(
                        ace_decoder_detail::f16x4_to_f32x4(xp + v * 4u),
                        ace_decoder_detail::f16x4_to_f32x4(wp + v * 4u)
                    );
                }
            } else {
                for (uint ci = 0u; ci < c_in; ++ci) {
                    acc = fmaf(f16_to_f32(x[x_base + ci]), f16_to_f32(weight[w_base + ci]), acc);
                }
            }
        }
    }

    if (has_shortcut != 0u) {
        const uint st = ot / stride_t;
        const uint sf = of / stride_f;
        const ulong s_idx = (static_cast<ulong>(st) * static_cast<ulong>(in_f)
            + static_cast<ulong>(sf)) * static_cast<ulong>(c_out) + static_cast<ulong>(co);
        acc += f16_to_f32(shortcut[s_idx]);
    }

    const ulong o_idx = (static_cast<ulong>(ot) * static_cast<ulong>(out_f)
        + static_cast<ulong>(of)) * static_cast<ulong>(c_out) + static_cast<ulong>(co);
    out[o_idx] = f32_to_f16(acc);
}

// ============================================================================
// High-Throughput EAR-VAE2 SpecDecoder CUDA SM80+ FP16 Tensor Core Kernels
// ============================================================================

TENSA_KERNEL split_stereo_nhwc_f16(
    TENSA_GRID_PARAM,
    const ushort* src,
    ushort* left_out,
    ushort* right_out,
    uint spatial_len,
    uint split_ch
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint m = gid.y;
    if (c >= split_ch || m >= spatial_len) return;
    const ulong dst_idx = static_cast<ulong>(m) * static_cast<ulong>(split_ch) + static_cast<ulong>(c);
    const ulong src_base = static_cast<ulong>(m) * static_cast<ulong>(2u * split_ch);
    left_out[dst_idx] = src[src_base + static_cast<ulong>(c)];
    right_out[dst_idx] = src[src_base + static_cast<ulong>(split_ch) + static_cast<ulong>(c)];
}

/// SM80+ FP16 Tensor Core Implicit-GEMM Conv2d (`BM=32, BN=64, BK=32`, FP32 accumulate).
/// Grid: `(ceil(C_out / 64), ceil(T * F / 32), 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 4) conv2d_im2col_tc_f16(
    TENSA_GRID_PARAM,
    const ushort* x,
    const ushort* weight,
    const float* bias,
    ushort* out,
    uint time_len,
    uint freq_bins,
    uint c_in,
    uint c_out,
    uint k_t,
    uint k_f,
    uint pad_t,
    uint pad_f,
    uint has_bias
) {
    constexpr uint BM = 32u, BN = 64u, BK = 32u;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint m_dim = time_len * freq_bins;
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= c_out) return;

    const ulong w_co_stride = static_cast<ulong>(k_t) * static_cast<ulong>(k_f) * static_cast<ulong>(c_in);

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

    const uint r_load = tid >> 2;
    const uint c_load = (tid & 3u) << 3;
    const uint gm_load = row0 + r_load;
    const uint ot_load = (gm_load < m_dim) ? (gm_load / freq_bins) : 0u;
    const uint of_load = (gm_load < m_dim) ? (gm_load % freq_bins) : 0u;

    for (uint kt = 0u; kt < k_t; ++kt) {
        const int it = static_cast<int>(ot_load) + static_cast<int>(kt) - static_cast<int>(pad_t);
        const bool t_ok = (gm_load < m_dim) && (it >= 0) && (static_cast<uint>(it) < time_len);
        for (uint kf = 0u; kf < k_f; ++kf) {
            const int if_i = static_cast<int>(of_load) + static_cast<int>(kf) - static_cast<int>(pad_f);
            const bool valid_px = t_ok && (if_i >= 0) && (static_cast<uint>(if_i) < freq_bins);
            const ushort* x_px = valid_px
                ? (x + (static_cast<ulong>(static_cast<uint>(it)) * freq_bins + static_cast<ulong>(static_cast<uint>(if_i))) * c_in)
                : nullptr;
            const ulong tap_off = (static_cast<ulong>(kt) * k_f + kf) * c_in;

            for (uint c0 = 0u; c0 < c_in; c0 += BK) {
                for (uint i = 0u; i < 8u; ++i) {
                    const uint gk = c0 + c_load + i;
                    sA[r_load * BK + c_load + i] = (valid_px && gk < c_in) ? __ldg(x_px + gk) : 0u;
                }
                for (uint s = 0u; s < 2u; ++s) {
                    const uint rb = r_load + s * 32u;
                    const uint gc = col0 + rb;
                    const ushort* wp = (gc < c_out) ? (weight + static_cast<ulong>(gc) * w_co_stride + tap_off) : nullptr;
                    for (uint i = 0u; i < 8u; ++i) {
                        const uint gk = c0 + c_load + i;
                        sB[rb * BK + c_load + i] = (wp && gk < c_in) ? __ldg(wp + gk) : 0u;
                    }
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
                        tensa_mma_m16n8k16_f16(c[ni], a_reg, b_reg, c[ni]);
                    }
                }
                __syncthreads();
            }
        }
    }

    const uint gm0 = row0 + warp_m + g;
    const uint gm1 = gm0 + 8u;
#pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
        const uint gn0 = col0 + warp_n + ni * 8u + 2u * t4;
        const uint gn1 = gn0 + 1u;
        const float b0 = (has_bias != 0u && gn0 < c_out) ? bias[gn0] : 0.0f;
        const float b1 = (has_bias != 0u && gn1 < c_out) ? bias[gn1] : 0.0f;
        if (gm0 < m_dim && gn0 < c_out) out[static_cast<ulong>(gm0) * c_out + gn0] = f32_to_f16(c[ni][0] + b0);
        if (gm0 < m_dim && gn1 < c_out) out[static_cast<ulong>(gm0) * c_out + gn1] = f32_to_f16(c[ni][1] + b1);
        if (gm1 < m_dim && gn0 < c_out) out[static_cast<ulong>(gm1) * c_out + gn0] = f32_to_f16(c[ni][2] + b0);
        if (gm1 < m_dim && gn1 < c_out) out[static_cast<ulong>(gm1) * c_out + gn1] = f32_to_f16(c[ni][3] + b1);
    }
#else
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint r = idx / BN, col = idx % BN;
        const uint gm = row0 + r, gc = col0 + col;
        if (gm >= m_dim || gc >= c_out) continue;
        const uint ot = gm / freq_bins, of = gm % freq_bins;
        float acc = (has_bias != 0u) ? bias[gc] : 0.0f;
        for (uint kt = 0u; kt < k_t; ++kt) {
            int it = static_cast<int>(ot) + static_cast<int>(kt) - static_cast<int>(pad_t);
            if (it < 0 || static_cast<uint>(it) >= time_len) continue;
            for (uint kf = 0u; kf < k_f; ++kf) {
                int if_i = static_cast<int>(of) + static_cast<int>(kf) - static_cast<int>(pad_f);
                if (if_i < 0 || static_cast<uint>(if_i) >= freq_bins) continue;
                const ushort* xp = x + (static_cast<ulong>(static_cast<uint>(it)) * freq_bins + static_cast<uint>(if_i)) * c_in;
                const ushort* wp = weight + static_cast<ulong>(gc) * w_co_stride + (static_cast<ulong>(kt) * k_f + kf) * c_in;
                for (uint ci = 0u; ci < c_in; ++ci) acc = fmaf(f16_to_f32(xp[ci]), f16_to_f32(wp[ci]), acc);
            }
        }
        out[static_cast<ulong>(gm) * c_out + gc] = f32_to_f16(acc);
    }
#endif
}

/// SM80+ FP16 Tensor Core Phase-Grouped Implicit-GEMM ConvTranspose2d with fused shortcut add.
/// Grid: `(ceil(C_out / 64), ceil(in_t * in_f / 32), stride_t * stride_f)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 4) conv_transpose2d_phase_tc_f16(
    TENSA_GRID_PARAM,
    const ushort* x,
    const ushort* weight,
    const float* bias,
    const ushort* shortcut,
    ushort* out,
    uint in_t,
    uint in_f,
    uint c_in,
    uint c_out,
    uint k_t,
    uint k_f,
    uint stride_t,
    uint stride_f,
    uint pad_t,
    uint pad_f,
    uint has_bias,
    uint has_shortcut
) {
    constexpr uint BM = 32u, BN = 64u, BK = 32u;
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint in_spatial = in_t * in_f;
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    const uint phase_id = tgid.z;
    const uint pt_out = phase_id / stride_f;
    const uint pf_out = phase_id % stride_f;
    if (row0 >= in_spatial || col0 >= c_out || pt_out >= stride_t) return;

    const ulong w_co_stride = static_cast<ulong>(k_t) * static_cast<ulong>(k_f) * static_cast<ulong>(c_in);
    const uint kt_start = (pt_out + pad_t) % stride_t;
    const uint kf_start = (pf_out + pad_f) % stride_f;
    const uint out_f = in_f * stride_f;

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

    const uint r_load = tid >> 2;
    const uint c_load = (tid & 3u) << 3;
    const uint gm_load = row0 + r_load;
    const uint base_it = (gm_load < in_spatial) ? (gm_load / in_f) : 0u;
    const uint base_if = (gm_load < in_spatial) ? (gm_load % in_f) : 0u;

    for (uint kt = kt_start; kt < k_t; kt += stride_t) {
        const int dt = (static_cast<int>(pt_out) + static_cast<int>(pad_t) - static_cast<int>(kt)) / static_cast<int>(stride_t);
        const int it = static_cast<int>(base_it) + dt;
        const bool t_ok = (gm_load < in_spatial) && (it >= 0) && (static_cast<uint>(it) < in_t);
        for (uint kf = kf_start; kf < k_f; kf += stride_f) {
            const int df = (static_cast<int>(pf_out) + static_cast<int>(pad_f) - static_cast<int>(kf)) / static_cast<int>(stride_f);
            const int if_i = static_cast<int>(base_if) + df;
            const bool valid_px = t_ok && (if_i >= 0) && (static_cast<uint>(if_i) < in_f);
            const ushort* x_px = valid_px
                ? (x + (static_cast<ulong>(static_cast<uint>(it)) * in_f + static_cast<ulong>(static_cast<uint>(if_i))) * c_in)
                : nullptr;
            const ulong tap_off = (static_cast<ulong>(kt) * k_f + kf) * c_in;

            for (uint c0 = 0u; c0 < c_in; c0 += BK) {
                for (uint i = 0u; i < 8u; ++i) {
                    const uint gk = c0 + c_load + i;
                    sA[r_load * BK + c_load + i] = (valid_px && gk < c_in) ? __ldg(x_px + gk) : 0u;
                }
                for (uint s = 0u; s < 2u; ++s) {
                    const uint rb = r_load + s * 32u;
                    const uint gc = col0 + rb;
                    const ushort* wp = (gc < c_out) ? (weight + static_cast<ulong>(gc) * w_co_stride + tap_off) : nullptr;
                    for (uint i = 0u; i < 8u; ++i) {
                        const uint gk = c0 + c_load + i;
                        sB[rb * BK + c_load + i] = (wp && gk < c_in) ? __ldg(wp + gk) : 0u;
                    }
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
                        tensa_mma_m16n8k16_f16(c[ni], a_reg, b_reg, c[ni]);
                    }
                }
                __syncthreads();
            }
        }
    }

    auto store_px = [&](uint gm, uint gn, float val) {
        if (gm < in_spatial && gn < c_out) {
            if (has_bias != 0u) val += bias[gn];
            if (has_shortcut != 0u) val += f16_to_f32(shortcut[static_cast<ulong>(gm) * c_out + gn]);
            const uint ot = (gm / in_f) * stride_t + pt_out;
            const uint of = (gm % in_f) * stride_f + pf_out;
            out[(static_cast<ulong>(ot) * out_f + of) * c_out + gn] = f32_to_f16(val);
        }
    };
    const uint gm0 = row0 + warp_m + g;
    const uint gm1 = gm0 + 8u;
#pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
        const uint gn0 = col0 + warp_n + ni * 8u + 2u * t4;
        const uint gn1 = gn0 + 1u;
        store_px(gm0, gn0, c[ni][0]);
        store_px(gm0, gn1, c[ni][1]);
        store_px(gm1, gn0, c[ni][2]);
        store_px(gm1, gn1, c[ni][3]);
    }
#else
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint r = idx / BN, col = idx % BN;
        const uint gm = row0 + r, gc = col0 + col;
        if (gm >= in_spatial || gc >= c_out) continue;
        float acc = (has_bias != 0u) ? bias[gc] : 0.0f;
        const uint bi = gm / in_f, bf = gm % in_f;
        for (uint kt = kt_start; kt < k_t; kt += stride_t) {
            int it = static_cast<int>(bi) + (static_cast<int>(pt_out) + static_cast<int>(pad_t) - static_cast<int>(kt)) / static_cast<int>(stride_t);
            if (it < 0 || static_cast<uint>(it) >= in_t) continue;
            for (uint kf = kf_start; kf < k_f; kf += stride_f) {
                int if_i = static_cast<int>(bf) + (static_cast<int>(pf_out) + static_cast<int>(pad_f) - static_cast<int>(kf)) / static_cast<int>(stride_f);
                if (if_i < 0 || static_cast<uint>(if_i) >= in_f) continue;
                const ushort* xp = x + (static_cast<ulong>(static_cast<uint>(it)) * in_f + static_cast<uint>(if_i)) * c_in;
                const ushort* wp = weight + static_cast<ulong>(gc) * w_co_stride + (static_cast<ulong>(kt) * k_f + kf) * c_in;
                for (uint ci = 0u; ci < c_in; ++ci) acc = fmaf(f16_to_f32(xp[ci]), f16_to_f32(wp[ci]), acc);
            }
        }
        if (has_shortcut != 0u) acc += f16_to_f32(shortcut[static_cast<ulong>(gm) * c_out + gc]);
        const uint ot = bi * stride_t + pt_out;
        const uint of = bf * stride_f + pf_out;
        out[(static_cast<ulong>(ot) * out_f + of) * c_out + gc] = f32_to_f16(acc);
    }
#endif
}
