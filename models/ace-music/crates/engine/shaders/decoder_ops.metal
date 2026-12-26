#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// EAR-VAE2 SpecDecoder Metal Kernels (`clade:DES-438`, `clade:RES-186` §5):
// - 1D Bottleneck (FP32): SnakeBeta1d + pointwise Conv1d
// - 2D Spectrogram Upsampler (FP16 weights/acts, FP32 accumulate, NHWC [T, F, C]):
//   per-frequency SnakeBeta2d, direct Conv2d (1x1/3x3/7x7), and phase-grouped
//   stride-1 ConvTranspose2d with fused nearest-upsample shortcut add.
// ============================================================================

/// 1D SnakeBeta activation in FP32: `out[t, c] = x + inv_beta[c] * sin(x * alpha[c])^2`.
/// Safe in-place (`x == out`).
/// Grid: `(channels, seq_len, 1)`.
kernel void snake_beta_1d_f32(
    device const float* x [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* inv_beta [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= channels || t >= seq_len) return;
    ulong idx = (ulong)t * (ulong)channels + (ulong)c;
    float xv = x[idx];
    float s = sin(xv * alpha[c]);
    out[idx] = fma(inv_beta[c], s * s, xv);
}

/// 1D pointwise Conv1d (`k = 1`, FP32): `out[t, c_out] = dot(x[t, :], w[c_out, :]) + bias[c_out]`.
/// Grid: `(c_out, seq_len, 1)`.
kernel void conv1d_k1_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& c_in [[buffer(5)]],
    constant uint& c_out [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint co = gid.x;
    uint t = gid.y;
    if (co >= c_out || t >= seq_len) return;

    device const float* x_row = x + (ulong)t * (ulong)c_in;
    device const float* w_row = weight + (ulong)co * (ulong)c_in;
    float acc = (has_bias != 0u) ? bias[co] : 0.0f;
    uint ci = 0u;
    if ((c_in & 3u) == 0u) {
        float4 acc4 = float4(0.0f);
        device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
        device const float4* w4 = reinterpret_cast<device const float4*>(w_row);
        uint vec_n = c_in >> 2u;
        for (uint v = 0u; v < vec_n; ++v) {
            acc4 = fma(x4[v], w4[v], acc4);
        }
        acc += (acc4.x + acc4.y) + (acc4.z + acc4.w);
    } else {
        for (; ci < c_in; ++ci) {
            acc = fma(x_row[ci], w_row[ci], acc);
        }
    }
    out[(ulong)t * (ulong)c_out + (ulong)co] = acc;
}

/// Elementwise FP32 residual add: `out[i] = a[i] + b[i]` (safe in-place).
/// Grid: `(count, 1, 1)`.
kernel void add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = a[gid] + b[gid];
}

/// Converts FP32 buffer to FP16 (`half`).
/// Grid: `(count, 1, 1)`.
kernel void f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = half(src[gid]);
}

/// Converts FP16 (`half`) buffer to FP32.
/// Grid: `(count, 1, 1)`.
kernel void f16_to_f32(
    device const half* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = float(src[gid]);
}

/// Transposes EAR-VAE2 1D bottleneck FP32 output `[T, C * F]` (ordered `[T, C, F]`) into 2D NHWC
/// FP16 `[T, F, C]` (`clade:RES-186` §5.1, `audio_decoder_model.py:286`).
/// Grid: `(channels, freq_bins, time_len)`.
kernel void bottleneck_to_nhwc_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& time_len [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    constant uint& freq_bins [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint f = gid.y;
    uint t = gid.z;
    if (c >= channels || f >= freq_bins || t >= time_len) return;

    ulong src_idx = ((ulong)t * (ulong)channels + (ulong)c) * (ulong)freq_bins + (ulong)f;
    ulong dst_idx = ((ulong)t * (ulong)freq_bins + (ulong)f) * (ulong)channels + (ulong)c;
    dst[dst_idx] = half(src[src_idx]);
}

/// 2D SnakeBeta activation in NHWC `[T, F, C]` (FP16 I/O, FP32 math).
/// Per `clade:RES-186` §5.1, `alpha[F]` and `inv_beta[F]` are per-frequency-bin (shared across `C`).
/// Safe in-place (`x == out`).
/// Grid: `(channels, freq_bins, time_len)`.
kernel void snake_beta_2d_f16(
    device const half* x [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* inv_beta [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& time_len [[buffer(4)]],
    constant uint& freq_bins [[buffer(5)]],
    constant uint& channels [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint f = gid.y;
    uint t = gid.z;
    if (c >= channels || f >= freq_bins || t >= time_len) return;

    ulong idx = ((ulong)t * (ulong)freq_bins + (ulong)f) * (ulong)channels + (ulong)c;
    float xv = float(x[idx]);
    float s = sin(xv * alpha[f]);
    out[idx] = half(fma(inv_beta[f], s * s, xv));
}

/// Direct 2D convolution (`stride = (1, 1)`, NHWC `[T, F, C_in]` -> `[T, F, C_out]`, FP16 I/O,
/// FP32 accumulate). Weight layout matches native safetensors `[C_out, K_t, K_f, C_in]`.
/// Grid: `(c_out, freq_bins, time_len)`.
kernel void conv2d_direct_f16(
    device const half* x [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& time_len [[buffer(4)]],
    constant uint& freq_bins [[buffer(5)]],
    constant uint& c_in [[buffer(6)]],
    constant uint& c_out [[buffer(7)]],
    constant uint& k_t [[buffer(8)]],
    constant uint& k_f [[buffer(9)]],
    constant uint& pad_t [[buffer(10)]],
    constant uint& pad_f [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint co = gid.x;
    uint of = gid.y;
    uint ot = gid.z;
    if (co >= c_out || of >= freq_bins || ot >= time_len) return;

    float acc = (has_bias != 0u) ? bias[co] : 0.0f;
    ulong w_co_base = (ulong)co * (ulong)k_t * (ulong)k_f * (ulong)c_in;
    bool vec4_ok = ((c_in & 3u) == 0u);
    uint vec_n = c_in >> 2u;
    float4 acc4 = float4(0.0f);

    for (uint kt = 0u; kt < k_t; ++kt) {
        int it = int(ot) + int(kt) - int(pad_t);
        if (it < 0 || uint(it) >= time_len) continue;
        for (uint kf = 0u; kf < k_f; ++kf) {
            int if_idx = int(of) + int(kf) - int(pad_f);
            if (if_idx < 0 || uint(if_idx) >= freq_bins) continue;

            ulong x_base = ((ulong)uint(it) * (ulong)freq_bins + (ulong)uint(if_idx)) * (ulong)c_in;
            ulong w_base = w_co_base + ((ulong)kt * (ulong)k_f + (ulong)kf) * (ulong)c_in;
            if (vec4_ok) {
                device const half4* x4 = reinterpret_cast<device const half4*>(x + x_base);
                device const half4* w4 = reinterpret_cast<device const half4*>(weight + w_base);
                for (uint v = 0u; v < vec_n; ++v) {
                    acc4 = fma(float4(x4[v]), float4(w4[v]), acc4);
                }
            } else {
                for (uint ci = 0u; ci < c_in; ++ci) {
                    acc = fma(float(x[x_base + ci]), float(weight[w_base + ci]), acc);
                }
            }
        }
    }
    if (vec4_ok) {
        acc += (acc4.x + acc4.y) + (acc4.z + acc4.w);
    }

    ulong o_idx = ((ulong)ot * (ulong)freq_bins + (ulong)of) * (ulong)c_out + (ulong)co;
    out[o_idx] = half(acc);
}

/// Phase-grouped 2D transposed convolution (`ConvTranspose2d`, zero wasted zero-insertion
/// multiplies, FP16 I/O, FP32 accumulate) with optional fused nearest-neighbor shortcut add.
///
/// Input: `x[in_t, in_f, c_in]`, weight: `[c_out, k_t, k_f, c_in]` (native MLX/safetensors NHWC),
/// Output: `out[out_t, out_f, c_out]` where `out_t = in_t * stride_t`, `out_f = in_f * stride_f`.
/// For each `(ot, of)`, only kernel taps `(kt, kf)` matching phase `(ot + pad_t) % stride_t` and
/// `(of + pad_f) % stride_f` are visited (`kt += stride_t`, `kf += stride_f`).
/// Grid: `(c_out, out_f, out_t)`.
kernel void conv_transpose2d_phase_f16(
    device const half* x [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const half* shortcut [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant uint& in_t [[buffer(5)]],
    constant uint& in_f [[buffer(6)]],
    constant uint& c_in [[buffer(7)]],
    constant uint& c_out [[buffer(8)]],
    constant uint& k_t [[buffer(9)]],
    constant uint& k_f [[buffer(10)]],
    constant uint& stride_t [[buffer(11)]],
    constant uint& stride_f [[buffer(12)]],
    constant uint& pad_t [[buffer(13)]],
    constant uint& pad_f [[buffer(14)]],
    constant uint& has_bias [[buffer(15)]],
    constant uint& has_shortcut [[buffer(16)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint co = gid.x;
    uint of = gid.y;
    uint ot = gid.z;
    uint out_t = in_t * stride_t;
    uint out_f = in_f * stride_f;
    if (co >= c_out || of >= out_f || ot >= out_t) return;

    float acc = (has_bias != 0u) ? bias[co] : 0.0f;
    ulong w_co_base = (ulong)co * (ulong)k_t * (ulong)k_f * (ulong)c_in;
    bool vec4_ok = ((c_in & 3u) == 0u);
    uint vec_n = c_in >> 2u;
    float4 acc4 = float4(0.0f);

    // Exact phase taps: `ot + pad_t = it * stride_t + kt` => `kt ≡ (ot + pad_t) mod stride_t`.
    uint pt = (ot + pad_t) % stride_t;
    uint pf = (of + pad_f) % stride_f;

    for (uint kt = pt; kt < k_t; kt += stride_t) {
        int num_t = int(ot) + int(pad_t) - int(kt);
        if (num_t < 0) continue;
        uint it = uint(num_t) / stride_t;
        if (it >= in_t) continue;

        for (uint kf = pf; kf < k_f; kf += stride_f) {
            int num_f = int(of) + int(pad_f) - int(kf);
            if (num_f < 0) continue;
            uint if_idx = uint(num_f) / stride_f;
            if (if_idx >= in_f) continue;

            ulong x_base = ((ulong)it * (ulong)in_f + (ulong)if_idx) * (ulong)c_in;
            ulong w_base = w_co_base + ((ulong)kt * (ulong)k_f + (ulong)kf) * (ulong)c_in;
            if (vec4_ok) {
                device const half4* x4 = reinterpret_cast<device const half4*>(x + x_base);
                device const half4* w4 = reinterpret_cast<device const half4*>(weight + w_base);
                for (uint v = 0u; v < vec_n; ++v) {
                    acc4 = fma(float4(x4[v]), float4(w4[v]), acc4);
                }
            } else {
                for (uint ci = 0u; ci < c_in; ++ci) {
                    acc = fma(float(x[x_base + ci]), float(weight[w_base + ci]), acc);
                }
            }
        }
    }
    if (vec4_ok) {
        acc += (acc4.x + acc4.y) + (acc4.z + acc4.w);
    }

    if (has_shortcut != 0u) {
        uint st = ot / stride_t;
        uint sf = of / stride_f;
        ulong s_idx = ((ulong)st * (ulong)in_f + (ulong)sf) * (ulong)c_out + (ulong)co;
        acc += float(shortcut[s_idx]);
    }

    ulong o_idx = ((ulong)ot * (ulong)out_f + (ulong)of) * (ulong)c_out + (ulong)co;
    out[o_idx] = half(acc);
}

// ============================================================================
// High-Throughput EAR-VAE2 SpecDecoder Kernels:
// - GPU stereo split (`split_stereo_nhwc_f16`)
// - Tiled FP16 Implicit-GEMM Conv2d & Phase-Grouped ConvTranspose2d
//   (Metal 4 NAX hardware tensor_ops + portable Metal 3 simdgroup_float8x8)
// ============================================================================

/// Splits `[T, F, 2*C]` NHWC FP16 into contiguous `left[T, F, C]` and `right[T, F, C]`.
/// Grid: `(C, T * F, 1)`.
kernel void split_stereo_nhwc_f16(
    device const half* src [[buffer(0)]],
    device half* left_out [[buffer(1)]],
    device half* right_out [[buffer(2)]],
    constant uint& spatial_len [[buffer(3)]],
    constant uint& split_ch [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint m = gid.y;
    if (c >= split_ch || m >= spatial_len) return;
    ulong dst_idx = (ulong)m * (ulong)split_ch + (ulong)c;
    ulong src_base = (ulong)m * (ulong)(2u * split_ch);
    left_out[dst_idx] = src[src_base + (ulong)c];
    right_out[dst_idx] = src[src_base + (ulong)split_ch + (ulong)c];
}

/// Portable Metal 3 tiled `simdgroup_float8x8` Implicit-GEMM Conv2d (FP16 I/O, FP32 acc).
/// Handles both 1x1 and general K_t x K_f stride-1 convolutions.
/// Grid: `(ceil(C_out / 32), ceil(T*F / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void conv2d_im2col_m3_f16(
    device const half* x [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& time_len [[buffer(4)]],
    constant uint& freq_bins [[buffer(5)]],
    constant uint& c_in [[buffer(6)]],
    constant uint& c_out [[buffer(7)]],
    constant uint& k_t [[buffer(8)]],
    constant uint& k_f [[buffer(9)]],
    constant uint& pad_t [[buffer(10)]],
    constant uint& pad_f [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u, BN = 32u, BK = 32u, BK_PAD = 36u;
    uint m_dim = time_len * freq_bins;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= c_out) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;
    ulong w_co_stride = (ulong)k_t * (ulong)k_f * (ulong)c_in;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kt = 0u; kt < k_t; ++kt) {
        for (uint kf = 0u; kf < k_f; ++kf) {
            ulong tap_off = ((ulong)kt * (ulong)k_f + (ulong)kf) * (ulong)c_in;
            for (uint c0 = 0u; c0 < c_in; c0 += BK) {
                for (uint idx = tid * 4u; idx < BM * BK; idx += 128u * 4u) {
                    uint r = idx / BK;
                    uint c = idx % BK;
                    uint gm = row0 + r;
                    uint gc = col0 + r;
                    threadgroup float* da = sA + r * BK_PAD + c;
                    if (gm < m_dim) {
                        uint ot = gm / freq_bins;
                        uint of = gm % freq_bins;
                        int it = int(ot) + int(kt) - int(pad_t);
                        int if_i = int(of) + int(kf) - int(pad_f);
                        if (it >= 0 && uint(it) < time_len && if_i >= 0 && uint(if_i) < freq_bins) {
                            device const half* xp = x + ((ulong)uint(it) * (ulong)freq_bins + (ulong)uint(if_i)) * (ulong)c_in + (c0 + c);
                            if (c0 + c + 4u <= c_in) {
                                *reinterpret_cast<threadgroup float4*>(da) = float4(*reinterpret_cast<device const half4*>(xp));
                            } else {
                                for (uint i = 0u; i < 4u; ++i) da[i] = (c0 + c + i < c_in) ? float(xp[i]) : 0.0f;
                            }
                        } else {
                            *reinterpret_cast<threadgroup float4*>(da) = float4(0.0f);
                        }
                    } else {
                        *reinterpret_cast<threadgroup float4*>(da) = float4(0.0f);
                    }

                    threadgroup float* db = sB + r * BK_PAD + c;
                    if (gc < c_out) {
                        device const half* wp = weight + (ulong)gc * w_co_stride + tap_off + (c0 + c);
                        if (c0 + c + 4u <= c_in) {
                            *reinterpret_cast<threadgroup float4*>(db) = float4(*reinterpret_cast<device const half4*>(wp));
                        } else {
                            for (uint i = 0u; i < 4u; ++i) db[i] = (c0 + c + i < c_in) ? float(wp[i]) : 0.0f;
                        }
                    } else {
                        *reinterpret_cast<threadgroup float4*>(db) = float4(0.0f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < BK; kk += 8u) {
                    simdgroup_float8x8 a0, a1, b0, b1;
                    simdgroup_load(a0, sA + (sg_m * 16u + 0u) * BK_PAD + kk, BK_PAD);
                    simdgroup_load(a1, sA + (sg_m * 16u + 8u) * BK_PAD + kk, BK_PAD);
                    simdgroup_load(b0, sB + (sg_n * 16u + 0u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                    simdgroup_load(b1, sB + (sg_n * 16u + 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                    simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                    simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                    simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    simdgroup_store(acc00, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc01, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 8u), BN);
    simdgroup_store(acc10, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc11, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gm = row0 + r;
        uint gc = col0 + c;
        if (gm < m_dim && gc < c_out) {
            float v = sA[idx];
            if (has_bias != 0u) v += bias[gc];
            out[(ulong)gm * (ulong)c_out + (ulong)gc] = half(v);
        }
    }
}

/// Portable Metal 3 tiled `simdgroup_float8x8` Phase-Grouped Implicit-GEMM ConvTranspose2d
/// with fused bias + nearest-neighbor shortcut addition.
/// Grid: `(ceil(C_out / 32), ceil(in_t * in_f / 32), stride_t * stride_f)`, TG: `(128, 1, 1)`.
kernel void conv_transpose2d_phase_m3_f16(
    device const half* x [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const half* shortcut [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant uint& in_t [[buffer(5)]],
    constant uint& in_f [[buffer(6)]],
    constant uint& c_in [[buffer(7)]],
    constant uint& c_out [[buffer(8)]],
    constant uint& k_t [[buffer(9)]],
    constant uint& k_f [[buffer(10)]],
    constant uint& stride_t [[buffer(11)]],
    constant uint& stride_f [[buffer(12)]],
    constant uint& pad_t [[buffer(13)]],
    constant uint& pad_f [[buffer(14)]],
    constant uint& has_bias [[buffer(15)]],
    constant uint& has_shortcut [[buffer(16)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u, BN = 32u, BK = 32u, BK_PAD = 36u;
    uint in_spatial = in_t * in_f;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    uint phase_id = tgid.z;
    uint pt_out = phase_id / stride_f;
    uint pf_out = phase_id % stride_f;
    if (row0 >= in_spatial || col0 >= c_out || pt_out >= stride_t) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;
    ulong w_co_stride = (ulong)k_t * (ulong)k_f * (ulong)c_in;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint kt_start = (pt_out + pad_t) % stride_t;
    uint kf_start = (pf_out + pad_f) % stride_f;

    for (uint kt = kt_start; kt < k_t; kt += stride_t) {
        int dt = (int(pt_out) + int(pad_t) - int(kt)) / int(stride_t);
        for (uint kf = kf_start; kf < k_f; kf += stride_f) {
            int df = (int(pf_out) + int(pad_f) - int(kf)) / int(stride_f);
            ulong tap_off = ((ulong)kt * (ulong)k_f + (ulong)kf) * (ulong)c_in;
            for (uint c0 = 0u; c0 < c_in; c0 += BK) {
                for (uint idx = tid * 4u; idx < BM * BK; idx += 128u * 4u) {
                    uint r = idx / BK;
                    uint c = idx % BK;
                    uint gm = row0 + r;
                    uint gc = col0 + r;
                    threadgroup float* da = sA + r * BK_PAD + c;
                    if (gm < in_spatial) {
                        int it = int(gm / in_f) + dt;
                        int if_i = int(gm % in_f) + df;
                        if (it >= 0 && uint(it) < in_t && if_i >= 0 && uint(if_i) < in_f) {
                            device const half* xp = x + ((ulong)uint(it) * (ulong)in_f + (ulong)uint(if_i)) * (ulong)c_in + (c0 + c);
                            if (c0 + c + 4u <= c_in) {
                                *reinterpret_cast<threadgroup float4*>(da) = float4(*reinterpret_cast<device const half4*>(xp));
                            } else {
                                for (uint i = 0u; i < 4u; ++i) da[i] = (c0 + c + i < c_in) ? float(xp[i]) : 0.0f;
                            }
                        } else {
                            *reinterpret_cast<threadgroup float4*>(da) = float4(0.0f);
                        }
                    } else {
                        *reinterpret_cast<threadgroup float4*>(da) = float4(0.0f);
                    }

                    threadgroup float* db = sB + r * BK_PAD + c;
                    if (gc < c_out) {
                        device const half* wp = weight + (ulong)gc * w_co_stride + tap_off + (c0 + c);
                        if (c0 + c + 4u <= c_in) {
                            *reinterpret_cast<threadgroup float4*>(db) = float4(*reinterpret_cast<device const half4*>(wp));
                        } else {
                            for (uint i = 0u; i < 4u; ++i) db[i] = (c0 + c + i < c_in) ? float(wp[i]) : 0.0f;
                        }
                    } else {
                        *reinterpret_cast<threadgroup float4*>(db) = float4(0.0f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0u; kk < BK; kk += 8u) {
                    simdgroup_float8x8 a0, a1, b0, b1;
                    simdgroup_load(a0, sA + (sg_m * 16u + 0u) * BK_PAD + kk, BK_PAD);
                    simdgroup_load(a1, sA + (sg_m * 16u + 8u) * BK_PAD + kk, BK_PAD);
                    simdgroup_load(b0, sB + (sg_n * 16u + 0u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                    simdgroup_load(b1, sB + (sg_n * 16u + 8u) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                    simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                    simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                    simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    simdgroup_store(acc00, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc01, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 8u), BN);
    simdgroup_store(acc10, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc11, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_f = in_f * stride_f;
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gm = row0 + r;
        uint gc = col0 + c;
        if (gm < in_spatial && gc < c_out) {
            float v = sA[idx];
            if (has_bias != 0u) v += bias[gc];
            if (has_shortcut != 0u) v += float(shortcut[(ulong)gm * (ulong)c_out + (ulong)gc]);
            uint ot = (gm / in_f) * stride_t + pt_out;
            uint of = (gm % in_f) * stride_f + pf_out;
            out[((ulong)ot * (ulong)out_f + (ulong)of) * (ulong)c_out + (ulong)gc] = half(v);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Direct-device Metal 4 NAX 1x1 FP16 Conv2d GEMM (`BM=64, BN=64, BK=32`, FP32 acc).
/// Grid: `(ceil(C_out / 64), ceil(T*F / 64), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void conv2d_k1_nax_f16(
    device const half* x [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& c_in [[buffer(5)]],
    constant uint& c_out [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u, BN = 64u, BK = 32u;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= c_out) return;

    int m_rem = int(min(BM, m_dim - row0));
    int n_rem = int(min(BN, c_out - col0));

    using DevHalfT = metal::tensor<device half, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevHalfT, DevHalfT, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device half* x_base = const_cast<device half*>(x) + size_t(row0) * size_t(c_in);
    device half* w_base = const_cast<device half*>(weight) + size_t(col0) * size_t(c_in);
    for (uint k0 = 0u; k0 < c_in; k0 += BK) {
        int k_rem = int(min(BK, c_in - k0));
        auto tA = DevHalfT(x_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(c_in)});
        auto tB = DevHalfT(w_base + k0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, int(c_in)});
        mm.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < m_dim && gn < c_out) {
                float v = cT[i];
                if (has_bias != 0u) v += bias[gn];
                out[size_t(gm) * size_t(c_out) + size_t(gn)] = half(v);
            }
        }
    }
}

/// Metal 4 NAX Implicit-GEMM Conv2d (`BM=32, BN=64, BK=32`, FP16 I/O, FP32 acc).
/// Stages only `sA[32*32]` (2 KiB) in threadgroup memory and reads weights directly from device
/// memory via NAX `DevHalfT` (zero weight staging).
/// Grid: `(ceil(C_out / 64), ceil(T*F / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void conv2d_im2col_nax_f16(
    device const half* x [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& time_len [[buffer(4)]],
    constant uint& freq_bins [[buffer(5)]],
    constant uint& c_in [[buffer(6)]],
    constant uint& c_out [[buffer(7)]],
    constant uint& k_t [[buffer(8)]],
    constant uint& k_f [[buffer(9)]],
    constant uint& pad_t [[buffer(10)]],
    constant uint& pad_f [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 32u, BN = 64u, BK = 32u;
    uint m_dim = time_len * freq_bins;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= c_out) return;

    int n_rem = int(min(BN, c_out - col0));
    ulong w_co_stride = (ulong)k_t * (ulong)k_f * (ulong)c_in;

    threadgroup half sA[BM * BK];
    using TgHalfT  = metal::tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    using DevHalfT = metal::tensor<device half, dextents<int, 2>, tensor_inline>;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<TgHalfT, DevHalfT, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device half* w_col_base = const_cast<device half*>(weight) + size_t(col0) * size_t(w_co_stride);
    uint r_load = tid >> 2;        // 0..31 (1 row per 4 threads)
    uint c_load = (tid & 3u) << 3; // 0, 8, 16, 24 (8 halfs/thread = 32 halfs/row)
    uint gm_load = row0 + r_load;
    uint ot_load = (gm_load < m_dim) ? (gm_load / freq_bins) : 0u;
    uint of_load = (gm_load < m_dim) ? (gm_load % freq_bins) : 0u;

    for (uint kt = 0u; kt < k_t; ++kt) {
        int it = int(ot_load) + int(kt) - int(pad_t);
        bool t_ok = (gm_load < m_dim) && (it >= 0) && (uint(it) < time_len);
        for (uint kf = 0u; kf < k_f; ++kf) {
            int if_i = int(of_load) + int(kf) - int(pad_f);
            bool valid_px = t_ok && (if_i >= 0) && (uint(if_i) < freq_bins);
            device const half* x_px = valid_px
                ? (x + ((ulong)uint(it) * (ulong)freq_bins + (ulong)uint(if_i)) * (ulong)c_in)
                : nullptr;
            device half* w_tap_base = w_col_base + size_t((kt * k_f + kf) * c_in);

            for (uint c0 = 0u; c0 < c_in; c0 += BK) {
                int k_rem = int(min(BK, c_in - c0));
                threadgroup half* dst = sA + r_load * BK + c_load;
                if (valid_px && (c0 + c_load + 8u <= c_in)) {
                    *reinterpret_cast<threadgroup half4*>(dst) =
                        *reinterpret_cast<device const half4*>(x_px + c0 + c_load);
                    *reinterpret_cast<threadgroup half4*>(dst + 4u) =
                        *reinterpret_cast<device const half4*>(x_px + c0 + c_load + 4u);
                } else if (valid_px) {
                    for (uint i = 0u; i < 8u; ++i) {
                        dst[i] = (c0 + c_load + i < c_in) ? x_px[c0 + c_load + i] : half(0.0f);
                    }
                } else {
                    *reinterpret_cast<threadgroup half4*>(dst) = half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto tA = TgHalfT(sA, dextents<int, 2>(k_rem, int(BM)), array<int, 2>{1, int(BK)});
                auto tB = DevHalfT(w_tap_base + c0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, int(w_co_stride)});
                mm.run(tA, tB, cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < m_dim && gn < c_out) {
                float v = cT[i];
                if (has_bias != 0u) v += bias[gn];
                out[size_t(gm) * size_t(c_out) + size_t(gn)] = half(v);
            }
        }
    }
}

/// Metal 4 NAX Phase-Grouped Implicit-GEMM ConvTranspose2d (`BM=32, BN=64, BK=32`) with fused
/// bias + nearest-neighbor shortcut addition.
/// Grid: `(ceil(C_out / 64), ceil(in_t * in_f / 32), stride_t * stride_f)`, TG: `(128, 1, 1)`.
kernel void conv_transpose2d_phase_nax_f16(
    device const half* x [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const half* shortcut [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant uint& in_t [[buffer(5)]],
    constant uint& in_f [[buffer(6)]],
    constant uint& c_in [[buffer(7)]],
    constant uint& c_out [[buffer(8)]],
    constant uint& k_t [[buffer(9)]],
    constant uint& k_f [[buffer(10)]],
    constant uint& stride_t [[buffer(11)]],
    constant uint& stride_f [[buffer(12)]],
    constant uint& pad_t [[buffer(13)]],
    constant uint& pad_f [[buffer(14)]],
    constant uint& has_bias [[buffer(15)]],
    constant uint& has_shortcut [[buffer(16)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 32u, BN = 64u, BK = 32u;
    uint in_spatial = in_t * in_f;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    uint phase_id = tgid.z;
    uint pt_out = phase_id / stride_f;
    uint pf_out = phase_id % stride_f;
    if (row0 >= in_spatial || col0 >= c_out || pt_out >= stride_t) return;

    int n_rem = int(min(BN, c_out - col0));
    ulong w_co_stride = (ulong)k_t * (ulong)k_f * (ulong)c_in;

    threadgroup half sA[BM * BK];
    using TgHalfT  = metal::tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    using DevHalfT = metal::tensor<device half, dextents<int, 2>, tensor_inline>;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<TgHalfT, DevHalfT, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device half* w_col_base = const_cast<device half*>(weight) + size_t(col0) * size_t(w_co_stride);
    uint r_load = tid >> 2;
    uint c_load = (tid & 3u) << 3;
    uint gm_load = row0 + r_load;
    uint base_it = (gm_load < in_spatial) ? (gm_load / in_f) : 0u;
    uint base_if = (gm_load < in_spatial) ? (gm_load % in_f) : 0u;

    uint kt_start = (pt_out + pad_t) % stride_t;
    uint kf_start = (pf_out + pad_f) % stride_f;

    for (uint kt = kt_start; kt < k_t; kt += stride_t) {
        int dt = (int(pt_out) + int(pad_t) - int(kt)) / int(stride_t);
        int it = int(base_it) + dt;
        bool t_ok = (gm_load < in_spatial) && (it >= 0) && (uint(it) < in_t);
        for (uint kf = kf_start; kf < k_f; kf += stride_f) {
            int df = (int(pf_out) + int(pad_f) - int(kf)) / int(stride_f);
            int if_i = int(base_if) + df;
            bool valid_px = t_ok && (if_i >= 0) && (uint(if_i) < in_f);
            device const half* x_px = valid_px
                ? (x + ((ulong)uint(it) * (ulong)in_f + (ulong)uint(if_i)) * (ulong)c_in)
                : nullptr;
            device half* w_tap_base = w_col_base + size_t((kt * k_f + kf) * c_in);

            for (uint c0 = 0u; c0 < c_in; c0 += BK) {
                int k_rem = int(min(BK, c_in - c0));
                threadgroup half* dst = sA + r_load * BK + c_load;
                if (valid_px && (c0 + c_load + 8u <= c_in)) {
                    *reinterpret_cast<threadgroup half4*>(dst) =
                        *reinterpret_cast<device const half4*>(x_px + c0 + c_load);
                    *reinterpret_cast<threadgroup half4*>(dst + 4u) =
                        *reinterpret_cast<device const half4*>(x_px + c0 + c_load + 4u);
                } else if (valid_px) {
                    for (uint i = 0u; i < 8u; ++i) {
                        dst[i] = (c0 + c_load + i < c_in) ? x_px[c0 + c_load + i] : half(0.0f);
                    }
                } else {
                    *reinterpret_cast<threadgroup half4*>(dst) = half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto tA = TgHalfT(sA, dextents<int, 2>(k_rem, int(BM)), array<int, 2>{1, int(BK)});
                auto tB = DevHalfT(w_tap_base + c0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, int(w_co_stride)});
                mm.run(tA, tB, cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    uint out_f = in_f * stride_f;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < in_spatial && gn < c_out) {
                float v = cT[i];
                if (has_bias != 0u) v += bias[gn];
                if (has_shortcut != 0u) v += float(shortcut[size_t(gm) * size_t(c_out) + size_t(gn)]);
                uint ot = (gm / in_f) * stride_t + pt_out;
                uint of = (gm % in_f) * stride_f + pf_out;
                out[((ulong)ot * (ulong)out_f + (ulong)of) * (ulong)c_out + (ulong)gn] = half(v);
            }
        }
    }
}
#endif
