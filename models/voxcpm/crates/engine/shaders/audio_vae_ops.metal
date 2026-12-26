#include <metal_stdlib>
using namespace metal;

// ============================================================================
// AudioVAE V2 Native FP32 Compute Kernels (Channel-Last [T, C] layout)
// ============================================================================

/// Pads or concatenates causal left context:
/// - If `has_prev == 0`: zero-pads `left_len` frames on the left of `x[t_in, C]`.
/// - If `has_prev != 0`: concatenates `prev[left_len, C]` + `x[t_in, C]` -> `dst[left_len + t_in, C]`.
kernel void pad_or_concat_left_f32(
    device const float* prev [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& left_len [[buffer(3)]],
    constant uint& t_in [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    constant uint& has_prev [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint total_t = left_len + t_in;
    if (c >= channels || t >= total_t) return;
    ulong dst_idx = (ulong)t * (ulong)channels + (ulong)c;
    if (t < left_len) {
        dst[dst_idx] = (has_prev != 0) ? prev[dst_idx] : 0.0f;
    } else {
        dst[dst_idx] = x[(ulong)(t - left_len) * (ulong)channels + (ulong)c];
    }
}

/// Copies the last `tail_len` frames of `src[src_len, C]` into `dst[tail_len, C]`.
kernel void slice_time_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& start_t [[buffer(2)]],
    constant uint& out_len [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= channels || t >= out_len) return;
    dst[(ulong)t * (ulong)channels + (ulong)c] =
        src[(ulong)(start_t + t) * (ulong)channels + (ulong)c];
}

/// Depthwise 1D convolution (`groups == channels`, `stride == 1`, weight `[C, K, 1]`).
/// Input `x` is already left-padded to length `t_out + (K - 1) * dilation`.
kernel void dw_conv1d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_out [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    constant uint& kernel_size [[buffer(6)]],
    constant uint& dilation [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= channels || t >= t_out) return;

    device const float* w_c = w + (ulong)c * (ulong)kernel_size;
    float acc = (has_bias != 0) ? bias[c] : 0.0f;
    for (uint k = 0; k < kernel_size; ++k) {
        uint ti = t + k * dilation;
        acc = fma(x[(ulong)ti * (ulong)channels + (ulong)c], w_c[k], acc);
    }
    y[(ulong)t * (ulong)channels + (ulong)c] = acc;
}

/// Pointwise 1D convolution (`K == 1, stride == 1, dilation == 1, groups == 1`):
/// `Y[T, C_out] = X[T, C_in] @ W[C_out, C_in]^T + bias[C_out]`.
/// Tiled 16x16x16 threadgroup GEMM in FP32.
kernel void conv1d_k1_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_len [[buffer(4)]],
    constant uint& c_in [[buffer(5)]],
    constant uint& c_out [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]
) {
    constexpr uint TILE = 16;
    threadgroup float sA[TILE][TILE];
    threadgroup float sB[TILE][TILE];

    uint row = tgid.y * TILE + lid.y;
    uint col = tgid.x * TILE + lid.x;

    float acc = 0.0f;
    for (uint k0 = 0; k0 < c_in; k0 += TILE) {
        uint ka = k0 + lid.x;
        uint kb = k0 + lid.y;
        sA[lid.y][lid.x] = (row < t_len && ka < c_in) ? x[(ulong)row * (ulong)c_in + (ulong)ka] : 0.0f;
        // Load W[col_tile, kb]: thread (lid.x, lid.y) loads col = tgid.x*TILE + lid.x, k = k0 + lid.y
        sB[lid.y][lid.x] = (col < c_out && kb < c_in) ? w[(ulong)col * (ulong)c_in + (ulong)kb] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; ++k) {
            acc = fma(sA[lid.y][k], sB[k][lid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < t_len && col < c_out) {
        if (has_bias != 0) acc += bias[col];
        y[(ulong)row * (ulong)c_out + (ulong)col] = acc;
    }
}

/// Hardware-accelerated `simdgroup_float8x8` pointwise 1D convolution (`K == 1, stride == 1`):
/// `Y[T, C_out] = X[T, C_in] @ W[C_out, C_in]^T + bias[C_out]`.
/// Grid: `(ceil(c_out / 32), ceil(t_len / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void conv1d_k1_sg_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_len [[buffer(4)]],
    constant uint& c_in [[buffer(5)]],
    constant uint& c_out [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 36;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= t_len || col0 >= c_out) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool aligned4 = ((c_in & 3u) == 0u);
    for (uint k0 = 0; k0 < c_in; k0 += BK) {
        bool full_k = (k0 + BK <= c_in);
        for (uint idx = tid * 4u; idx < BM * BK; idx += 128u * 4u) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row0 + r;
            uint gc = col0 + r;
            threadgroup float* da = sA + r * BK_PAD + c;
            if (gr < t_len) {
                device const float* xp = x + (ulong)gr * (ulong)c_in + (ulong)(k0 + c);
                if (full_k && aligned4) {
                    *reinterpret_cast<threadgroup float4*>(da) = *reinterpret_cast<device const float4*>(xp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        da[i] = (gk < c_in) ? xp[i] : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(da) = float4(0.0f);
            }

            threadgroup float* db = sB + r * BK_PAD + c;
            if (gc < c_out) {
                device const float* wp = w + (ulong)gc * (ulong)c_in + (ulong)(k0 + c);
                if (full_k && aligned4) {
                    *reinterpret_cast<threadgroup float4*>(db) = *reinterpret_cast<device const float4*>(wp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        db[i] = (gk < c_in) ? wp[i] : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(db) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16 + 0) * BK_PAD + kk, BK_PAD);
            simdgroup_load(a1, sA + (sg_m * 16 + 8) * BK_PAD + kk, BK_PAD);
            simdgroup_load(b0, sB + (sg_n * 16 + 0) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_n * 16 + 8) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, sA + (sg_m * 16 + 0) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc01, sA + (sg_m * 16 + 0) * BN + (sg_n * 16 + 8), BN);
    simdgroup_store(acc10, sA + (sg_m * 16 + 8) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc11, sA + (sg_m * 16 + 8) * BN + (sg_n * 16 + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < t_len && gc < c_out) {
            float v = sA[idx];
            if (has_bias != 0) v += bias[gc];
            y[(ulong)gr * (ulong)c_out + (ulong)gc] = v;
        }
    }
}

/// Implicit-GEMM `simdgroup_float8x8` 1D transposed convolution grouped by phase `p = t_raw % stride`:
/// Reuses weights across 32 consecutive time frames per threadgroup.
/// Grid: `(ceil(c_out / 32), ceil(num_q / 32), stride)`, Threadgroup: `(128, 1, 1)`.
kernel void conv_transpose1d_tiled_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_in [[buffer(4)]],
    constant uint& t_out_len [[buffer(5)]],
    constant uint& left_skip [[buffer(6)]],
    constant uint& c_in [[buffer(7)]],
    constant uint& c_out [[buffer(8)]],
    constant uint& kernel_size [[buffer(9)]],
    constant uint& stride [[buffer(10)]],
    constant uint& has_bias [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 36;

    uint phase = tgid.z;
    if (phase >= stride) return;
    uint q_min = left_skip / stride;
    uint q_max = (left_skip + t_out_len - 1u) / stride;
    uint num_q = q_max - q_min + 1u;

    uint q0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (q0 >= num_q || col0 >= c_out) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool aligned4 = ((c_in & 3u) == 0u);
    uint tap = 0u;
    for (uint k = phase; k < kernel_size; k += stride, ++tap) {
        for (uint ci0 = 0; ci0 < c_in; ci0 += BK) {
            bool full_k = (ci0 + BK <= c_in);
            for (uint idx = tid * 4u; idx < BM * BK; idx += 128u * 4u) {
                uint r = idx / BK;
                uint c = idx % BK;

                threadgroup float* da = sA + r * BK_PAD + c;
                uint q_val = q_min + q0 + r;
                if (q0 + r < num_q && q_val >= tap && (q_val - tap) < t_in) {
                    uint ti = q_val - tap;
                    device const float* xp = x + (ulong)ti * (ulong)c_in + (ulong)(ci0 + c);
                    if (full_k && aligned4) {
                        *reinterpret_cast<threadgroup float4*>(da) = *reinterpret_cast<device const float4*>(xp);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4; ++i) {
                            uint gk = ci0 + c + i;
                            da[i] = (gk < c_in) ? xp[i] : 0.0f;
                        }
                    }
                } else {
                    *reinterpret_cast<threadgroup float4*>(da) = float4(0.0f);
                }

                uint gc = col0 + r;
                threadgroup float* db = sB + r * BK_PAD + c;
                if (gc < c_out) {
                    device const float* wp = w + ((ulong)gc * (ulong)kernel_size + (ulong)k) * (ulong)c_in + (ulong)(ci0 + c);
                    if (full_k && aligned4) {
                        *reinterpret_cast<threadgroup float4*>(db) = *reinterpret_cast<device const float4*>(wp);
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4; ++i) {
                            uint gk = ci0 + c + i;
                            db[i] = (gk < c_in) ? wp[i] : 0.0f;
                        }
                    }
                } else {
                    *reinterpret_cast<threadgroup float4*>(db) = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < BK; kk += 8) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sA + (sg_m * 16 + 0) * BK_PAD + kk, BK_PAD);
                simdgroup_load(a1, sA + (sg_m * 16 + 8) * BK_PAD + kk, BK_PAD);
                simdgroup_load(b0, sB + (sg_n * 16 + 0) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_load(b1, sB + (sg_n * 16 + 8) * BK_PAD + kk, BK_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(acc00, sA + (sg_m * 16 + 0) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc01, sA + (sg_m * 16 + 0) * BN + (sg_n * 16 + 8), BN);
    simdgroup_store(acc10, sA + (sg_m * 16 + 8) * BN + (sg_n * 16 + 0), BN);
    simdgroup_store(acc11, sA + (sg_m * 16 + 8) * BN + (sg_n * 16 + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gc = col0 + c;
        if (q0 + r < num_q && gc < c_out) {
            uint t_raw = (q_min + q0 + r) * stride + phase;
            if (t_raw >= left_skip && t_raw < left_skip + t_out_len) {
                float v = sA[idx];
                if (has_bias != 0) v += bias[gc];
                y[(ulong)(t_raw - left_skip) * (ulong)c_out + (ulong)gc] = v;
            }
        }
    }
}

/// General dense or grouped 1D convolution in MLX channel-last layout:
/// - `x`: `[t_in, c_in]` (already padded)
/// - `w`: `[c_out, K, c_in_per_group]`
/// - `y`: `[t_out, c_out]`
/// Grid: `(ceil(c_out / 4), t_out, 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 simdgroups = 4 c_out/tg).
kernel void conv1d_general_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_out [[buffer(4)]],
    constant uint& c_in [[buffer(5)]],
    constant uint& c_out [[buffer(6)]],
    constant uint& kernel_size [[buffer(7)]],
    constant uint& stride [[buffer(8)]],
    constant uint& dilation [[buffer(9)]],
    constant uint& groups [[buffer(10)]],
    constant uint& has_bias [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint co = tgid.x * 4 + sgitg;
    uint to = tgid.y;
    if (co >= c_out || to >= t_out) return;

    uint c_in_g = c_in / groups;
    uint c_out_g = c_out / groups;
    uint g = co / c_out_g;
    uint ci_base = g * c_in_g;

    device const float* w_co = w + (ulong)co * (ulong)kernel_size * (ulong)c_in_g;
    float acc = 0.0f;

    for (uint k = 0; k < kernel_size; ++k) {
        uint ti = to * stride + k * dilation;
        device const float* x_ti = x + (ulong)ti * (ulong)c_in + (ulong)ci_base;
        device const float* w_k = w_co + (ulong)k * (ulong)c_in_g;
        for (uint ci = lane; ci < c_in_g; ci += 32) {
            acc = fma(x_ti[ci], w_k[ci], acc);
        }
    }

    acc = simd_sum(acc);
    if (lane == 0) {
        if (has_bias != 0) acc += bias[co];
        y[(ulong)to * (ulong)c_out + (ulong)co] = acc;
    }
}

/// 1D transposed convolution matching MLX `conv_transpose1d(x, w, stride, pad=0, dilation=1)`
/// with integrated `[left_skip .. left_skip + t_out_len)` slicing and optional bias:
/// - `x`: `[t_in, c_in]`
/// - `w`: `[c_out, K, c_in]` (MLX layout; note MLX conv_transpose1d uses unflipped kernel index
///   `k` where `t_out_raw = t_in * stride + k`, verified against MLX parity test)
/// - `y`: `[t_out_len, c_out]`
/// Grid: `(ceil(c_out / 4), t_out_len, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void conv_transpose1d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_in [[buffer(4)]],
    constant uint& t_out_len [[buffer(5)]],
    constant uint& left_skip [[buffer(6)]],
    constant uint& c_in [[buffer(7)]],
    constant uint& c_out [[buffer(8)]],
    constant uint& kernel_size [[buffer(9)]],
    constant uint& stride [[buffer(10)]],
    constant uint& has_bias [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint co = tgid.x * 4 + sgitg;
    uint out_idx = tgid.y;
    if (co >= c_out || out_idx >= t_out_len) return;

    uint t_raw = left_skip + out_idx;
    device const float* w_co = w + (ulong)co * (ulong)kernel_size * (ulong)c_in;
    float acc = 0.0f;

    uint k_start = t_raw % stride;
    for (uint k = k_start; k < kernel_size; k += stride) {
        if (t_raw < k) continue;
        uint ti = (t_raw - k) / stride;
        if (ti >= t_in) continue;
        device const float* x_ti = x + (ulong)ti * (ulong)c_in;
        device const float* w_k = w_co + (ulong)k * (ulong)c_in;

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
        y[(ulong)out_idx * (ulong)c_out + (ulong)co] = acc;
    }
}

/// Periodic Snake1d activation: `y[t, c] = x[t, c] + inv_alpha[c] * sin(alpha[c] * x[t, c])^2`.
kernel void snake1d_f32(
    device const float* x [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* inv_alpha [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_len [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= channels || t >= t_len) return;
    ulong idx = (ulong)t * (ulong)channels + (ulong)c;
    float v = x[idx];
    float s = precise::sin(alpha[c] * v);
    y[idx] = fma(inv_alpha[c], s * s, v);
}

/// Sample-rate FiLM conditioning (`scale_bias`): `y[t, c] = x[t, c] * scale[sr_idx, c] + bias[sr_idx, c]`.
kernel void sr_cond_scale_bias_f32(
    device const float* x [[buffer(0)]],
    device const float* scale_embed [[buffer(1)]],
    device const float* bias_embed [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& t_len [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    constant uint& sr_idx [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= channels || t >= t_len) return;
    ulong idx = (ulong)t * (ulong)channels + (ulong)c;
    ulong emb_idx = (ulong)sr_idx * (ulong)channels + (ulong)c;
    y[idx] = fma(x[idx], scale_embed[emb_idx], bias_embed[emb_idx]);
}

/// Sample-rate additive conditioning: `y[t, c] = x[t, c] + cond[sr_idx, c]`.
kernel void sr_cond_add_f32(
    device const float* x [[buffer(0)]],
    device const float* cond_embed [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& t_len [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    constant uint& sr_idx [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= channels || t >= t_len) return;
    ulong idx = (ulong)t * (ulong)channels + (ulong)c;
    y[idx] = x[idx] + cond_embed[(ulong)sr_idx * (ulong)channels + (ulong)c];
}

/// Sample-rate concat conditioning: `y[t, 0..C] = x[t, c]`, `y[t, C..C+D] = cond[sr_idx, d]`.
kernel void sr_cond_concat_f32(
    device const float* x [[buffer(0)]],
    device const float* cond_embed [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& t_len [[buffer(3)]],
    constant uint& c_in [[buffer(4)]],
    constant uint& cond_dim [[buffer(5)]],
    constant uint& sr_idx [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint total = c_in + cond_dim;
    uint c = gid.x;
    uint t = gid.y;
    if (c >= total || t >= t_len) return;
    ulong dst = (ulong)t * (ulong)total + (ulong)c;
    if (c < c_in) {
        y[dst] = x[(ulong)t * (ulong)c_in + (ulong)c];
    } else {
        y[dst] = cond_embed[(ulong)sr_idx * (ulong)cond_dim + (ulong)(c - c_in)];
    }
}

/// Elementwise F32 addition: `dst[i] = a[i] + b[i]`.
kernel void add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = a[gid] + b[gid];
}

/// Elementwise F32 tanh: `dst[i] = tanh(x[i])`.
kernel void tanh_f32(
    device const float* x [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = precise::tanh(clamp(x[gid], -20.0f, 20.0f));
}

/// NoiseBlock broadcast multiply-add: `dst[t, c] = x[t, c] + noise[t] * h[t, c]`.
kernel void noise_block_f32(
    device const float* x [[buffer(0)]],
    device const float* h [[buffer(1)]],
    device const float* noise [[buffer(2)]],
    device float* dst [[buffer(3)]],
    constant uint& t_len [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= channels || t >= t_len) return;
    ulong idx = (ulong)t * (ulong)channels + (ulong)c;
    dst[idx] = fma(noise[t], h[idx], x[idx]);
}
