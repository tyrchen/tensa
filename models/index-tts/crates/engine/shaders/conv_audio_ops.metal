#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Audio, Conv1d, Conv2d, ConvTranspose1d, BigVGAN Fused Kaiser-Snake,
// CampPlus Pooling, and BWE Spectrum Head Kernels (Native FP32)
// ============================================================================

/// Depthwise 1D convolution (`groups == channels`, `stride == 1`) with inline zero-padding:
/// - `x`: `[B, T_in, C]`
/// - `w`: `[C, K]`
/// - `y`: `[B, T_out, C]`
/// `ti = to * stride + k * dilation - pad_left`; out-of-range reads 0.
/// Grid: `(C, T_out, B)`.
kernel void dw_conv1d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& t_in [[buffer(5)]],
    constant uint& t_out [[buffer(6)]],
    constant uint& channels [[buffer(7)]],
    constant uint& kernel_size [[buffer(8)]],
    constant uint& stride [[buffer(9)]],
    constant uint& dilation [[buffer(10)]],
    constant int& pad_left [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint to = gid.y;
    uint b = gid.z;
    if (c >= channels || to >= t_out || b >= batch) return;

    device const float* xb = x + ulong(b) * ulong(t_in) * ulong(channels);
    device const float* w_c = w + ulong(c) * ulong(kernel_size);
    float acc = (has_bias != 0) ? bias[c] : 0.0f;

    for (uint k = 0; k < kernel_size; ++k) {
        int ti = int(to * stride + k * dilation) - pad_left;
        if (ti >= 0 && uint(ti) < t_in) {
            acc = fma(xb[ulong(ti) * ulong(channels) + ulong(c)], w_c[k], acc);
        }
    }
    y[(ulong(b) * ulong(t_out) + ulong(to)) * ulong(channels) + ulong(c)] = acc;
}

/// General 1D im2col for channel-last `[B, T_in, C_in]` -> `[B * T_out, K * C_in]` with inline
/// zero-padding so dense 1D convolutions (`groups == 1`) execute via `f32_gemm_nax` / `f32_gemm`:
/// - `x`: `[B, T_in, C_in]`
/// - `col`: `[B * T_out, K * C_in]`
/// Grid: `(K * C_in, T_out, B)`.
kernel void im2col_1d_f32(
    device const float* x [[buffer(0)]],
    device float* col [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& t_in [[buffer(3)]],
    constant uint& t_out [[buffer(4)]],
    constant uint& c_in [[buffer(5)]],
    constant uint& kernel_size [[buffer(6)]],
    constant uint& stride [[buffer(7)]],
    constant uint& dilation [[buffer(8)]],
    constant int& pad_left [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint kc = gid.x;
    uint to = gid.y;
    uint b = gid.z;
    uint total_kc = kernel_size * c_in;
    if (kc >= total_kc || to >= t_out || b >= batch) return;

    uint k = kc / c_in;
    uint c = kc - k * c_in;
    int ti = int(to * stride + k * dilation) - pad_left;
    float val = 0.0f;
    if (ti >= 0 && uint(ti) < t_in) {
        val = x[(ulong(b) * ulong(t_in) + ulong(ti)) * ulong(c_in) + ulong(c)];
    }
    col[(ulong(b) * ulong(t_out) + ulong(to)) * ulong(total_kc) + ulong(kc)] = val;
}

/// General dense or grouped 1D convolution in channel-last layout with inline zero-padding:
/// - `x`: `[B, T_in, C_in]`
/// - `w`: `[C_out, K, C_in / groups]`
/// - `y`: `[B, T_out, C_out]`
/// Grid: `(ceil(C_out / 4), T_out, B)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void conv1d_general_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& t_in [[buffer(5)]],
    constant uint& t_out [[buffer(6)]],
    constant uint& c_in [[buffer(7)]],
    constant uint& c_out [[buffer(8)]],
    constant uint& kernel_size [[buffer(9)]],
    constant uint& stride [[buffer(10)]],
    constant uint& dilation [[buffer(11)]],
    constant int& pad_left [[buffer(12)]],
    constant uint& groups [[buffer(13)]],
    constant uint& has_bias [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint co = tgid.x * 4 + sgitg;
    uint to = tgid.y;
    uint b = tgid.z;
    if (co >= c_out || to >= t_out || b >= batch) return;

    uint c_in_g = c_in / groups;
    uint c_out_g = c_out / groups;
    uint g = co / c_out_g;
    uint ci_base = g * c_in_g;

    device const float* xb = x + ulong(b) * ulong(t_in) * ulong(c_in);
    device const float* w_co = w + ulong(co) * ulong(kernel_size) * ulong(c_in_g);
    float acc = 0.0f;

    bool vec_aligned = ((c_in_g & 3u) == 0u) && ((c_in & 3u) == 0u) &&
        ((((ulong)xb | (ulong)w_co) & 15ul) == 0ul);

    for (uint k = 0; k < kernel_size; ++k) {
        int ti = int(to * stride + k * dilation) - pad_left;
        if (ti < 0 || uint(ti) >= t_in) continue;
        device const float* x_ti = xb + ulong(ti) * ulong(c_in) + ulong(ci_base);
        device const float* w_k = w_co + ulong(k) * ulong(c_in_g);
        if (vec_aligned) {
            uint c4 = c_in_g / 4;
            for (uint i = lane; i < c4; i += 32) {
                uint base = i * 4;
                float4 xv = *reinterpret_cast<device const float4*>(x_ti + base);
                float4 wv = *reinterpret_cast<device const float4*>(w_k + base);
                acc += dot(xv, wv);
            }
        } else {
            for (uint ci = lane; ci < c_in_g; ci += 32) {
                acc = fma(x_ti[ci], w_k[ci], acc);
            }
        }
    }

    acc = simd_sum(acc);
    if (lane == 0) {
        if (has_bias != 0) acc += bias[co];
        y[(ulong(b) * ulong(t_out) + ulong(to)) * ulong(c_out) + ulong(co)] = acc;
    }
}

/// Hardware-accelerated tiled FP32 general 1D convolution (`groups == 1`) using
/// 32x32x32 threadgroup tiling and Apple Silicon `simdgroup_float8x8` Implicit-GEMM
/// (`32x` weight reuse across `T_out`).
/// Grid: `(ceil(C_out / 32), ceil(T_out / 32), B)`, Threadgroup: `(128, 1, 1)`.
kernel void conv1d_tiled_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& t_in [[buffer(5)]],
    constant uint& t_out [[buffer(6)]],
    constant uint& c_in [[buffer(7)]],
    constant uint& c_out [[buffer(8)]],
    constant uint& kernel_size [[buffer(9)]],
    constant uint& stride [[buffer(10)]],
    constant uint& dilation [[buffer(11)]],
    constant int& pad_left [[buffer(12)]],
    constant uint& has_bias [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 36;

    uint t0 = tgid.y * BM;
    uint co0 = tgid.x * BN;
    uint b = tgid.z;
    if (t0 >= t_out || co0 >= c_out || b >= batch) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float* xb = x + ulong(b) * ulong(t_in) * ulong(c_in);
    bool x_vec = ((c_in & 3u) == 0u) && ((((ulong)xb) & 15ul) == 0ul);
    bool w_vec = ((c_in & 3u) == 0u) && ((((ulong)w) & 15ul) == 0ul);

    for (uint k = 0; k < kernel_size; ++k) {
        int k_off = int(k * dilation) - pad_left;
        for (uint ci0 = 0; ci0 < c_in; ci0 += BK) {
            bool full_ci = (ci0 + BK <= c_in);
            for (uint idx = tid * 4u; idx < BM * BK; idx += 128u * 4u) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint to = t0 + r;
                uint co = co0 + r;

                threadgroup float* dst_a = sA + r * BK_PAD + c;
                if (to < t_out) {
                    int ti = int(to * stride) + k_off;
                    if (ti >= 0 && uint(ti) < t_in) {
                        device const float* xp = xb + ulong(ti) * ulong(c_in) + ulong(ci0 + c);
                        if (full_ci && x_vec) {
                            *reinterpret_cast<threadgroup float4*>(dst_a) =
                                *reinterpret_cast<device const float4*>(xp);
                        } else {
                            #pragma clang loop unroll(full)
                            for (uint i = 0; i < 4u; ++i) {
                                uint gci = ci0 + c + i;
                                dst_a[i] = (gci < c_in) ? xp[i] : 0.0f;
                            }
                        }
                    } else {
                        *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
                    }
                } else {
                    *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
                }

                threadgroup float* dst_b = sB + r * BK_PAD + c;
                if (co < c_out) {
                    device const float* wp = w + (ulong(co) * ulong(kernel_size) + ulong(k)) * ulong(c_in) + ulong(ci0 + c);
                    if (full_ci && w_vec) {
                        *reinterpret_cast<threadgroup float4*>(dst_b) =
                            *reinterpret_cast<device const float4*>(wp);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4u; ++i) {
                            uint gci = ci0 + c + i;
                            dst_b[i] = (gci < c_in) ? wp[i] : 0.0f;
                        }
                    }
                } else {
                    *reinterpret_cast<threadgroup float4*>(dst_b) = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < BK; kk += 8u) {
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

    simdgroup_store(acc00, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc01, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 8u), BN);
    simdgroup_store(acc10, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc11, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* yb = y + ulong(b) * ulong(t_out) * ulong(c_out);
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint to = t0 + r;
        uint co = co0 + c;
        if (to < t_out && co < c_out) {
            float v = sA[idx];
            if (has_bias != 0u) v += bias[co];
            yb[ulong(to) * ulong(c_out) + ulong(co)] = v;
        }
    }
}

/// Hardware-accelerated phase-grouped FP32 `conv_transpose1d` using 32x32x32
/// `simdgroup_float8x8` Implicit-GEMM (`32x` weight reuse across phase-aligned `t_out`).
/// Grid: `(ceil(C_out / 32), ceil(num_q / 32), B * stride)`, Threadgroup: `(128, 1, 1)`.
kernel void conv_transpose1d_tiled_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& t_in [[buffer(5)]],
    constant uint& t_out_len [[buffer(6)]],
    constant uint& left_skip [[buffer(7)]],
    constant uint& c_in [[buffer(8)]],
    constant uint& c_out [[buffer(9)]],
    constant uint& kernel_size [[buffer(10)]],
    constant uint& stride [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 36;

    uint b = tgid.z / stride;
    uint phase = tgid.z % stride;
    uint co0 = tgid.x * BN;
    if (b >= batch || co0 >= c_out) return;

    uint q_min = left_skip / stride;
    uint q_base = q_min + tgid.y * BM;
    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float* xb = x + ulong(b) * ulong(t_in) * ulong(c_in);
    bool x_vec = ((c_in & 3u) == 0u) && ((((ulong)xb) & 15ul) == 0ul);
    bool w_vec = ((c_in & 3u) == 0u) && ((((ulong)w) & 15ul) == 0ul);

    for (uint k = phase; k < kernel_size; k += stride) {
        uint j = k / stride;
        for (uint ci0 = 0; ci0 < c_in; ci0 += BK) {
            bool full_ci = (ci0 + BK <= c_in);
            for (uint idx = tid * 4u; idx < BM * BK; idx += 128u * 4u) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint q = q_base + r;
                uint t_raw = q * stride + phase;
                uint co = co0 + r;

                threadgroup float* dst_a = sA + r * BK_PAD + c;
                if (t_raw >= left_skip && (t_raw - left_skip) < t_out_len && q >= j && (q - j) < t_in) {
                    device const float* xp = xb + ulong(q - j) * ulong(c_in) + ulong(ci0 + c);
                    if (full_ci && x_vec) {
                        *reinterpret_cast<threadgroup float4*>(dst_a) =
                            *reinterpret_cast<device const float4*>(xp);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4u; ++i) {
                            uint gci = ci0 + c + i;
                            dst_a[i] = (gci < c_in) ? xp[i] : 0.0f;
                        }
                    }
                } else {
                    *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
                }

                threadgroup float* dst_b = sB + r * BK_PAD + c;
                if (co < c_out) {
                    device const float* wp = w + (ulong(co) * ulong(kernel_size) + ulong(k)) * ulong(c_in) + ulong(ci0 + c);
                    if (full_ci && w_vec) {
                        *reinterpret_cast<threadgroup float4*>(dst_b) =
                            *reinterpret_cast<device const float4*>(wp);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4u; ++i) {
                            uint gci = ci0 + c + i;
                            dst_b[i] = (gci < c_in) ? wp[i] : 0.0f;
                        }
                    }
                } else {
                    *reinterpret_cast<threadgroup float4*>(dst_b) = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < BK; kk += 8u) {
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

    simdgroup_store(acc00, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc01, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 8u), BN);
    simdgroup_store(acc10, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc11, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* yb = y + ulong(b) * ulong(t_out_len) * ulong(c_out);
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint t_raw = (q_base + r) * stride + phase;
        uint co = co0 + c;
        if (t_raw >= left_skip && (t_raw - left_skip) < t_out_len && co < c_out) {
            uint out_idx = t_raw - left_skip;
            float v = sA[idx];
            if (has_bias != 0u) v += bias[co];
            yb[ulong(out_idx) * ulong(c_out) + ulong(co)] = v;
        }
    }
}

/// 1D transposed convolution with integrated `[left_skip .. left_skip + t_out_len)` slicing:
/// - `x`: `[B, T_in, C_in]`
/// - `w`: `[C_out, K, C_in]` (unflipped kernel index where `t_raw = t_in * stride + k`)
/// - `y`: `[B, T_out, C_out]`
/// Grid: `(ceil(C_out / 4), T_out, B)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void conv_transpose1d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& t_in [[buffer(5)]],
    constant uint& t_out_len [[buffer(6)]],
    constant uint& left_skip [[buffer(7)]],
    constant uint& c_in [[buffer(8)]],
    constant uint& c_out [[buffer(9)]],
    constant uint& kernel_size [[buffer(10)]],
    constant uint& stride [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint co = tgid.x * 4 + sgitg;
    uint out_idx = tgid.y;
    uint b = tgid.z;
    if (co >= c_out || out_idx >= t_out_len || b >= batch) return;

    uint t_raw = left_skip + out_idx;
    device const float* xb = x + ulong(b) * ulong(t_in) * ulong(c_in);
    device const float* w_co = w + ulong(co) * ulong(kernel_size) * ulong(c_in);
    float acc = 0.0f;

    uint k_start = t_raw % stride;
    for (uint k = k_start; k < kernel_size; k += stride) {
        if (t_raw < k) continue;
        uint ti = (t_raw - k) / stride;
        if (ti >= t_in) continue;
        device const float* x_ti = xb + ulong(ti) * ulong(c_in);
        device const float* w_k = w_co + ulong(k) * ulong(c_in);

        bool vec_aligned = ((c_in & 3u) == 0u) &&
            ((((ulong)x_ti | (ulong)w_k) & 15ul) == 0ul);
        if (vec_aligned) {
            uint c4 = c_in / 4;
            for (uint i = lane; i < c4; i += 32) {
                uint base = i * 4;
                float4 xv = *reinterpret_cast<device const float4*>(x_ti + base);
                float4 wv = *reinterpret_cast<device const float4*>(w_k + base);
                acc += dot(xv, wv);
            }
        } else {
            for (uint i = lane; i < c_in; i += 32) {
                acc = fma(x_ti[i], w_k[i], acc);
            }
        }
    }

    acc = simd_sum(acc);
    if (lane == 0) {
        if (has_bias != 0) acc += bias[co];
        y[(ulong(b) * ulong(t_out_len) + ulong(out_idx)) * ulong(c_out) + ulong(co)] = acc;
    }
}

/// Fused BigVGAN `Activation1d` first half:
/// `EdgePad(3, 3)` + 6-tap polyphase 2x Kaiser-Sinc upsample + `SnakeBeta` activation.
/// - `x`: `[B, T, C]`
/// - `w_up_even`, `w_up_odd`: `[6]` each (precomputed from `2 * rev(base_filter_12)`)
/// - `exp_alpha`, `inv_beta`: `[C]`
/// - `y`: `[B, 2 * T, C]`
/// Grid: `(C, 2 * T, B)`.
kernel void kaiser_upsample_2x_snake_f32(
    device const float* x [[buffer(0)]],
    device const float* w_up_even [[buffer(1)]],
    device const float* w_up_odd [[buffer(2)]],
    device const float* exp_alpha [[buffer(3)]],
    device const float* inv_beta [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant uint& batch [[buffer(6)]],
    constant uint& t_in [[buffer(7)]],
    constant uint& channels [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t_out = gid.y;
    uint b = gid.z;
    if (c >= channels || t_out >= 2 * t_in || b >= batch) return;

    device const float* xb = x + ulong(b) * ulong(t_in) * ulong(channels);
    uint t_base = t_out >> 1;
    bool is_odd = (t_out & 1u) != 0u;
    device const float* filt = is_odd ? w_up_odd : w_up_even;
    // Matches BigVGAN: EdgePad(3,3); even uses xp[t_base + k], odd uses xp[t_base + 1 + k]
    // where xp[idx] = x[clamp(idx - 3, 0, t_in - 1)]
    int start = int(t_base) + (is_odd ? -2 : -3);
    int max_t = int(t_in) - 1;

    float v = 0.0f;
    #pragma clang loop unroll(full)
    for (int k = 0; k < 6; ++k) {
        int ti = clamp(start + k, 0, max_t);
        v = fma(xb[ulong(ti) * ulong(channels) + ulong(c)], filt[k], v);
    }

    float s = precise::sin(v * exp_alpha[c]);
    float act = fma(inv_beta[c], s * s, v);
    y[(ulong(b) * ulong(2 * t_in) + ulong(t_out)) * ulong(channels) + ulong(c)] = act;
}

/// Fused BigVGAN `Activation1d` second half:
/// `EdgePad(5, 6)` + 12-tap stride-2 Kaiser-Sinc downsample.
/// - `x`: `[B, 2 * T, C]`
/// - `w_dn`: `[12]` (`base_filter_12`)
/// - `y`: `[B, T, C]`
/// Grid: `(C, T, B)`.
kernel void kaiser_downsample_2x_f32(
    device const float* x [[buffer(0)]],
    device const float* w_dn [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& t_out [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint to = gid.y;
    uint b = gid.z;
    if (c >= channels || to >= t_out || b >= batch) return;

    uint t_in = t_out * 2;
    device const float* xb = x + ulong(b) * ulong(t_in) * ulong(channels);
    int start = int(to * 2) - 5;
    int max_t = int(t_in) - 1;

    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (int k = 0; k < 12; ++k) {
        int ti = clamp(start + k, 0, max_t);
        acc = fma(xb[ulong(ti) * ulong(channels) + ulong(c)], w_dn[k], acc);
    }
    y[(ulong(b) * ulong(t_out) + ulong(to)) * ulong(channels) + ulong(c)] = acc;
}

/// Fully fused BigVGAN `Activation1d(SnakeBeta)`:
/// `EdgePad(3,3) + 6-tap 2x Kaiser-Sinc upsample + SnakeBeta + EdgePad(5,6) + 12-tap 2x downsample`
/// computed entirely in threadgroup memory with zero `2*T*C` intermediate DRAM traffic.
/// Grid: `(ceil(C / 32), ceil(T / 32), B)` threadgroups, Threadgroup: `(32, 8, 1)`.
kernel void kaiser_act1d_f32(
    device const float* x [[buffer(0)]],
    device const float* w_up_even [[buffer(1)]],
    device const float* w_up_odd [[buffer(2)]],
    device const float* w_dn [[buffer(3)]],
    device const float* exp_alpha [[buffer(4)]],
    device const float* inv_beta [[buffer(5)]],
    device float* y [[buffer(6)]],
    constant uint& batch [[buffer(7)]],
    constant uint& t_len [[buffer(8)]],
    constant uint& channels [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    constexpr uint BT = 32u;
    constexpr uint BC = 32u;
    constexpr uint NX = BT + 12u;      // 44 input frames covering [t0 - 6 .. t0 + 37]
    constexpr uint NU = 2u * BT + 10u; // 74 upsampled frames covering [2*t0 - 5 .. 2*t0 + 68]

    uint b = tgid.z;
    uint c = tgid.x * BC + tid.x;
    uint t0 = tgid.y * BT;
    if (b >= batch || t0 >= t_len) return;

    bool valid_c = (c < channels);
    int max_x = int(t_len) - 1;
    int max_u = int(2u * t_len) - 1;
    int x_base = int(t0) - 6;
    int u_base = int(2u * t0) - 5;

    device const float* xb = x + ulong(b) * ulong(t_len) * ulong(channels);
    device float* yb = y + ulong(b) * ulong(t_len) * ulong(channels);

    threadgroup float sX[NX][BC];
    threadgroup float sU[NU][BC];

    // 1. Coalesced load of NX=44 input frames into sX
    for (uint xi = tid.y; xi < NX; xi += 8u) {
        if (valid_c) {
            int ti = clamp(x_base + int(xi), 0, max_x);
            sX[xi][tid.x] = xb[ulong(ti) * ulong(channels) + ulong(c)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Upsample 2x + SnakeBeta into sU (zero DRAM traffic)
    float ea = valid_c ? exp_alpha[c] : 0.0f;
    float ib = valid_c ? inv_beta[c] : 0.0f;
    float we[6];
    float wo[6];
    #pragma clang loop unroll(full)
    for (int k = 0; k < 6; ++k) {
        we[k] = w_up_even[k];
        wo[k] = w_up_odd[k];
    }

    for (uint ui = tid.y; ui < NU; ui += 8u) {
        if (valid_c) {
            int u_clamped = clamp(u_base + int(ui), 0, max_u);
            int t_base = u_clamped >> 1;
            bool is_odd = (u_clamped & 1) != 0;
            int start = t_base + (is_odd ? -2 : -3);
            float v = 0.0f;
            #pragma clang loop unroll(full)
            for (int k = 0; k < 6; ++k) {
                int ti = clamp(start + k, 0, max_x);
                int xi = ti - x_base;
                v = fma(sX[xi][tid.x], is_odd ? wo[k] : we[k], v);
            }
            float s = precise::sin(v * ea);
            sU[ui][tid.x] = fma(ib, s * s, v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Downsample 2x from sU directly to global y (coalesced write)
    float wd[12];
    #pragma clang loop unroll(full)
    for (int k = 0; k < 12; ++k) {
        wd[k] = w_dn[k];
    }
    for (uint ti_local = tid.y; ti_local < BT; ti_local += 8u) {
        uint to = t0 + ti_local;
        if (valid_c && to < t_len) {
            uint u0 = 2u * ti_local;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 12u; ++k) {
                acc = fma(sU[u0 + k][tid.x], wd[k], acc);
            }
            yb[ulong(to) * ulong(channels) + ulong(c)] = acc;
        }
    }
}

/// General NHWC 2D convolution in native FP32:
/// - `x`: `[B, H_in, W_in, C_in]`
/// - `w`: `[C_out, Kh, Kw, C_in]`
/// - `y`: `[B, H_out, W_out, C_out]`
/// Grid: `(C_out, H_out * W_out, B)`.
kernel void conv2d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& h_in [[buffer(5)]],
    constant uint& w_in [[buffer(6)]],
    constant uint& h_out [[buffer(7)]],
    constant uint& w_out [[buffer(8)]],
    constant uint& c_in [[buffer(9)]],
    constant uint& c_out [[buffer(10)]],
    constant uint& kh [[buffer(11)]],
    constant uint& kw [[buffer(12)]],
    constant uint& stride_h [[buffer(13)]],
    constant uint& stride_w [[buffer(14)]],
    constant int& pad_h [[buffer(15)]],
    constant int& pad_w [[buffer(16)]],
    constant uint& has_bias [[buffer(17)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint co = gid.x;
    uint hw = gid.y;
    uint b = gid.z;
    if (co >= c_out || hw >= h_out * w_out || b >= batch) return;

    uint ho = hw / w_out;
    uint wo = hw % w_out;

    device const float* xb = x + ulong(b) * ulong(h_in) * ulong(w_in) * ulong(c_in);
    device const float* w_co = w + ulong(co) * ulong(kh * kw * c_in);
    float acc = (has_bias != 0) ? bias[co] : 0.0f;

    for (uint ky = 0; ky < kh; ++ky) {
        int hi = int(ho * stride_h + ky) - pad_h;
        if (hi < 0 || uint(hi) >= h_in) continue;
        for (uint kx = 0; kx < kw; ++kx) {
            int wi = int(wo * stride_w + kx) - pad_w;
            if (wi < 0 || uint(wi) >= w_in) continue;
            device const float* x_px = xb + (ulong(hi) * ulong(w_in) + ulong(wi)) * ulong(c_in);
            device const float* w_px = w_co + (ulong(ky) * ulong(kw) + ulong(kx)) * ulong(c_in);
            for (uint ci = 0; ci < c_in; ++ci) {
                acc = fma(x_px[ci], w_px[ci], acc);
            }
        }
    }
    y[(ulong(b) * ulong(h_out * w_out) + ulong(hw)) * ulong(c_out) + ulong(co)] = acc;
}

/// Fused CampPlus `CamLayer` context pooling:
/// `out[b, t, c] = global_mean(x[b, :, c]) + seg_mean_100(x[b, seg_of(t), c])`.
/// Grid: `(C, B, 1)` threadgroups, Threadgroup: `(1, 1, 1)` (or `(C, T, B)` with 2-pass; here
/// `C <= 1024, T <= 3000`, so 1 thread per `(c, b)` computes exact `global_mean` and per-segment
/// mean in a single O(T) pass!).
kernel void campplus_context_pool_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& time [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    constant uint& seg_len [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint b = gid.y;
    if (c >= channels || b >= batch || time == 0) return;

    device const float* xb = x + ulong(b) * ulong(time) * ulong(channels);
    device float* ob = out + ulong(b) * ulong(time) * ulong(channels);

    float global_sum = 0.0f;
    for (uint t = 0; t < time; ++t) {
        global_sum += xb[ulong(t) * ulong(channels) + ulong(c)];
    }
    float global_mean = global_sum / float(time);

    for (uint seg_start = 0; seg_start < time; seg_start += seg_len) {
        uint seg_end = min(seg_start + seg_len, time);
        float seg_sum = 0.0f;
        for (uint t = seg_start; t < seg_end; ++t) {
            seg_sum += xb[ulong(t) * ulong(channels) + ulong(c)];
        }
        float val = global_mean + seg_sum / float(seg_end - seg_start);
        for (uint t = seg_start; t < seg_end; ++t) {
            ob[ulong(t) * ulong(channels) + ulong(c)] = val;
        }
    }
}

/// CampPlus unbiased `StatsPool(ddof=1)` over `[B, T, C]` -> `[B, 2 * C]` (mean || std).
/// Grid: `(C, B, 1)`.
kernel void stats_pool_ddof1_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& time [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint b = gid.y;
    if (c >= channels || b >= batch || time == 0) return;

    device const float* xb = x + ulong(b) * ulong(time) * ulong(channels);
    float sum = 0.0f;
    for (uint t = 0; t < time; ++t) {
        sum += xb[ulong(t) * ulong(channels) + ulong(c)];
    }
    float mean = sum / float(time);

    float sq_sum = 0.0f;
    for (uint t = 0; t < time; ++t) {
        float d = xb[ulong(t) * ulong(channels) + ulong(c)] - mean;
        sq_sum = fma(d, d, sq_sum);
    }
    float denom = (time > 1) ? float(time - 1) : 1.0f;
    float std_val = sqrt(max(sq_sum / denom, 0.0f));

    ulong base = ulong(b) * ulong(2 * channels);
    out[base + ulong(c)] = mean;
    out[base + ulong(channels + c)] = std_val;
}

/// Fused BWE spectrum head: splits `in[T, 2 * bins]` into `log_mag` & `phase`,
/// computes `mag = min(exp(log_mag), mag_ceil)`, `real = mag * cos(phase)`, `imag = mag * sin(phase)`.
/// Grid: `(bins, T, 1)`.
kernel void bwe_spec_head_f32(
    device const float* inp [[buffer(0)]],
    device float* out_real [[buffer(1)]],
    device float* out_imag [[buffer(2)]],
    constant uint& frames [[buffer(3)]],
    constant uint& bins [[buffer(4)]],
    constant float& mag_ceil [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint bin = gid.x;
    uint t = gid.y;
    if (bin >= bins || t >= frames) return;
    ulong in_base = ulong(t) * ulong(2 * bins);
    float log_mag = inp[in_base + ulong(bin)];
    float phase = inp[in_base + ulong(bins + bin)];
    float mag = min(exp(min(log_mag, 20.0f)), mag_ceil);
    ulong out_idx = ulong(t) * ulong(bins) + ulong(bin);
    out_real[out_idx] = mag * precise::cos(phase);
    out_imag[out_idx] = mag * precise::sin(phase);
}

/// CampPlus FCM layout permute: `[B, H, T, C] -> [B, T, C * H]` (matching `transpose(0,3,1,2).reshape(B,C*H,T).transpose(0,2,1)`).
/// Grid: `(C * H, T, B)`.
kernel void fcm_flatten_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& h_dim [[buffer(3)]],
    constant uint& t_dim [[buffer(4)]],
    constant uint& c_dim [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint ch = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    uint total_ch = c_dim * h_dim;
    if (ch >= total_ch || t >= t_dim || b >= batch) return;
    uint c = ch / h_dim;
    uint h = ch % h_dim;
    ulong src_idx = ((ulong(b) * ulong(h_dim) + ulong(h)) * ulong(t_dim) + ulong(t)) * ulong(c_dim) + ulong(c);
    ulong dst_idx = (ulong(b) * ulong(t_dim) + ulong(t)) * ulong(total_ch) + ulong(ch);
    dst[dst_idx] = src[src_idx];
}
