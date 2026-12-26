#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// Native FP16 ASR Kernels (SenseVoice-Small & Paraformer-Large)
// ============================================================================

/// Casts FP32 buffer to FP16.
kernel void f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = half(src[gid]);
}

/// Casts FP16 buffer to FP32.
kernel void f16_to_f32(
    device const half* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = float(src[gid]);
}

/// FP16 matrix-vector multiply with FP32 accumulation and optional FP32/FP16 bias:
/// `y[n] = half(dot(x[0..K], W[n, 0..K]) + bias_f32[n])`.
/// Grid: `(ceil(N / 4), 1, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void f16_gemv(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const float* bias_f32 [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant uint& k_dim [[buffer(4)]],
    constant uint& n_dim [[buffer(5)]],
    constant uint& has_bias [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= n_dim) return;

    device const half* w_row = w + ulong(row) * ulong(k_dim);
    float acc = 0.0f;

    bool vec_aligned = ((k_dim & 3u) == 0u) && ((((ulong)x | (ulong)w_row) & 7ul) == 0ul);
    if (vec_aligned) {
        uint k4 = k_dim / 4;
        for (uint i = tiisg; i < k4; i += 32) {
            uint base = i * 4;
            float4 xv = float4(*reinterpret_cast<device const half4*>(x + base));
            float4 wv = float4(*reinterpret_cast<device const half4*>(w_row + base));
            acc += dot(xv, wv);
        }
    } else {
        for (uint i = tiisg; i < k_dim; i += 32) {
            acc = fma(float(x[i]), float(w_row[i]), acc);
        }
    }
    acc = simd_sum(acc);
    if (tiisg == 0) {
        if (has_bias != 0) acc += bias_f32[row];
        y[row] = half(acc);
    }
}

/// Hardware-accelerated portable FP16 GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T + bias_f32[N]`)
/// with FP32 `simdgroup_float8x8` accumulation.
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void f16_gemm(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const float* bias_f32 [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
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
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool x_aligned = ((k_dim & 3u) == 0u) && ((((ulong)x) & 7ul) == 0ul);
    bool w_aligned = ((k_dim & 3u) == 0u) && ((((ulong)w) & 7ul) == 0ul);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        bool full_k = (k0 + BK <= k_dim);
        for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row0 + r;
            uint gc = col0 + r;

            threadgroup float* dst_a = sA + r * BK_PAD + c;
            if (gr < m_dim) {
                device const half* xp = x + ulong(gr) * ulong(k_dim) + ulong(k0 + c);
                if (full_k && x_aligned) {
                    *reinterpret_cast<threadgroup float4*>(dst_a) =
                        float4(*reinterpret_cast<device const half4*>(xp));
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        dst_a[i] = (gk < k_dim) ? float(xp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
            }

            threadgroup float* dst_b = sB + r * BK_PAD + c;
            if (gc < n_dim) {
                device const half* wp = w + ulong(gc) * ulong(k_dim) + ulong(k0 + c);
                if (full_k && w_aligned) {
                    *reinterpret_cast<threadgroup float4*>(dst_b) =
                        float4(*reinterpret_cast<device const half4*>(wp));
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        dst_b[i] = (gk < k_dim) ? float(wp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_b) = float4(0.0f);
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

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < m_dim && gc < n_dim) {
            float v = sA[idx];
            if (has_bias != 0) v += bias_f32[gc];
            y[ulong(gr) * ulong(n_dim) + ulong(gc)] = half(v);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX FP16 GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T + bias_f32[N]`).
kernel void f16_gemm_nax(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const float* bias_f32 [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    threadgroup half sA[BM * BK];
    threadgroup half sB[BN * BK];

    if ((k_dim % BK) == 0 && ((((ulong)x | (ulong)w) & 7ul) == 0ul)) {
        constexpr auto desc = matmul2d_descriptor(
            int(BM), int(BN), int(BK),
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> mm;
        auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
        auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(sB, dextents<int, 2>(BK, BN));
        auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        bool full_m = (row0 + BM <= m_dim);
        bool full_n = (col0 + BN <= n_dim);

        for (uint k0 = 0; k0 < k_dim; k0 += BK) {
            for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gc = col0 + r;
                if (full_m || gr < m_dim) {
                    *reinterpret_cast<threadgroup half4*>(sA + idx) =
                        *reinterpret_cast<device const half4*>(x + ulong(gr) * ulong(k_dim) + ulong(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup half4*>(sA + idx) = half4(half(0.0f));
                }
                if (full_n || gc < n_dim) {
                    *reinterpret_cast<threadgroup half4*>(sB + idx) =
                        *reinterpret_cast<device const half4*>(w + ulong(gc) * ulong(k_dim) + ulong(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup half4*>(sB + idx) = half4(half(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float sC[BM * BN];
        auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sC, dextents<int, 2>(BN, BM));
        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BM * BN; idx += 128) {
            uint r = idx / BN;
            uint c = idx % BN;
            uint gr = row0 + r;
            uint gc = col0 + c;
            if (gr < m_dim && gc < n_dim) {
                float v = sC[idx];
                if (has_bias != 0) v += bias_f32[gc];
                y[ulong(gr) * ulong(n_dim) + ulong(gc)] = half(v);
            }
        }
        return;
    }

    uint sg_row = sgitg * 8;
    uint c = lane;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint k = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + k;
            sA[idx] = (gr < m_dim && gk < k_dim) ? x[ulong(gr) * ulong(k_dim) + ulong(gk)] : half(0.0f);
            uint gc = col0 + r;
            sB[idx] = (gc < n_dim && gk < k_dim) ? w[ulong(gc) * ulong(k_dim) + ulong(gk)] : half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col0 + c < n_dim) {
            for (uint k = 0; k < BK; ++k) {
                float bv = float(sB[c * BK + k]);
                #pragma clang loop unroll(full)
                for (uint r = 0; r < 8; ++r) {
                    acc[r] = fma(float(sA[(sg_row + r) * BK + k]), bv, acc[r]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col0 + c < n_dim) {
        float bval = (has_bias != 0) ? bias_f32[col0 + c] : 0.0f;
        for (uint r = 0; r < 8; ++r) {
            uint gr = row0 + sg_row + r;
            if (gr < m_dim) {
                y[ulong(gr) * ulong(n_dim) + ulong(col0 + c)] = half(acc[r] + bval);
            }
        }
    }
}
#endif

/// FP16 LayerNorm with FP32 accumulation and FP32 `(weight, bias)`.
/// Grid: `(rows, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void layernorm_f16(
    device const half* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& cols [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= rows) return;
    device const half* xr = x + ulong(tgid) * ulong(cols);
    device half* yr = y + ulong(tgid) * ulong(cols);

    float local_sum = 0.0f;
    for (uint c = tid; c < cols; c += 128) local_sum += float(xr[c]);
    local_sum = simd_sum(local_sum);
    threadgroup float shared_sum[4];
    threadgroup float shared_var[4];
    if (lane == 0) shared_sum[sgitg] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (shared_sum[0] + shared_sum[1] + shared_sum[2] + shared_sum[3]) / float(cols);

    float local_var = 0.0f;
    for (uint c = tid; c < cols; c += 128) {
        float d = float(xr[c]) - mean;
        local_var = fma(d, d, local_var);
    }
    local_var = simd_sum(local_var);
    if (lane == 0) shared_var[sgitg] = local_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = precise::rsqrt((shared_var[0] + shared_var[1] + shared_var[2] + shared_var[3]) / float(cols) + eps);

    for (uint c = tid; c < cols; c += 128) {
        yr[c] = half(fma((float(xr[c]) - mean) * inv_std, weight[c], bias[c]));
    }
}

/// FP16 bidirectional/cross MHA SDPA with FP32 online softmax and optional key mask (`u8`: 1=keep, 0=mask).
/// Grid: `(H, L_q, B)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void sdpa_full_f16(
    device const half* q [[buffer(0)]],
    device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]],
    device const uchar* key_mask [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& l_q [[buffer(6)]],
    constant uint& l_k [[buffer(7)]],
    constant uint& num_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    constant uint& has_mask [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    uint b = tgid.z;
    if (head >= num_heads || q_pos >= l_q || b >= batch) return;

    uint row_stride = num_heads * head_dim;
    ulong b_q_base = ulong(b) * ulong(l_q) * ulong(row_stride);
    ulong b_kv_base = ulong(b) * ulong(l_k) * ulong(row_stride);
    device const uchar* mask_row = key_mask + ulong(b) * ulong(l_k);
    device const half* q_ptr = q + b_q_base + ulong(q_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);

    float q_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? float(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;
    bool first = true;

    for (uint k_pos = 0; k_pos < l_k; ++k_pos) {
        if (has_mask != 0 && mask_row[k_pos] == 0) continue;
        ulong kv_off = b_kv_base + ulong(k_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
        device const half* k_ptr = k + kv_off;
        float dot_val = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) dot_val = fma(q_reg[j], float(k_ptr[d]), dot_val);
        }
        float score = simd_sum(dot_val) * scale;
        float new_max = first ? score : max(running_max, score);
        float alpha = first ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_sum = fma(running_sum, alpha, w);
        running_max = new_max;
        first = false;

        device const half* v_ptr = v + kv_off;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) acc[j] = fma(acc[j], alpha, w * float(v_ptr[d]));
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device half* out_ptr = out + b_q_base + ulong(q_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) out_ptr[d] = half(acc[j] * inv_sum);
    }
}

/// Depthwise 1D convolution in FP16 for SANM FSMN memory block (`k = 11`, symmetric zero-pad,
/// optional residual add of `x`).
/// Grid: `(C, T, B)`.
kernel void dw_conv1d_fsmn_f16(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& time [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    constant uint& kernel_size [[buffer(6)]],
    constant int& pad_left [[buffer(7)]],
    constant uint& add_residual [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (c >= channels || t >= time || b >= batch) return;

    device const half* xb = x + ulong(b) * ulong(time) * ulong(channels);
    device const half* wc = w + ulong(c) * ulong(kernel_size);
    float acc = 0.0f;
    for (uint k = 0; k < kernel_size; ++k) {
        int ti = int(t) + int(k) - pad_left;
        if (ti >= 0 && uint(ti) < time) {
            acc = fma(float(xb[ulong(ti) * ulong(channels) + ulong(c)]), float(wc[k]), acc);
        }
    }
    ulong idx = (ulong(b) * ulong(time) + ulong(t)) * ulong(channels) + ulong(c);
    if (add_residual != 0) acc += float(x[idx]);
    y[idx] = half(acc);
}

/// Elementwise FP16 ops: mode 0=relu, 1=add(a+b), 2=mul(a*b), 3=scale(a*alpha), 4=sigmoid.
kernel void elem_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant uint& mode [[buffer(4)]],
    constant float& alpha [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float av = float(a[gid]);
    float out = av;
    switch (mode) {
        case 0: out = max(av, 0.0f); break;
        case 1: out = av + float(b[gid]); break;
        case 2: out = av * float(b[gid]); break;
        case 3: out = av * alpha; break;
        case 4: out = 1.0f / (1.0f + exp(-av)); break;
        default: break;
    }
    dst[gid] = half(out);
}

/// Row-wise argmax over FP16 `[rows, cols]` -> `out_idx[rows]` (u32).
kernel void argmax_f16(
    device const half* x [[buffer(0)]],
    device uint* out_idx [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= rows) return;
    device const half* xr = x + ulong(tgid) * ulong(cols);

    float best_val = -INFINITY;
    uint best_i = 0;
    for (uint c = tid; c < cols; c += 128) {
        float v = float(xr[c]);
        if (v > best_val) {
            best_val = v;
            best_i = c;
        }
    }

    threadgroup float s_val[128];
    threadgroup uint s_idx[128];
    s_val[tid] = best_val;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            uint oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out_idx[tgid] = s_idx[0];
    }
}

/// Splits `[rows, 2 * dim]` FP16 tensor along last axis into `a[rows, dim]` and `b[rows, dim]`.
kernel void split_2_f16(
    device const half* src [[buffer(0)]],
    device half* a [[buffer(1)]],
    device half* b [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint r = gid.y;
    if (d >= dim || r >= rows) return;
    ulong dst_idx = ulong(r) * ulong(dim) + ulong(d);
    ulong src_base = ulong(r) * ulong(dim * 2) + ulong(d);
    a[dst_idx] = src[src_base];
    b[dst_idx] = src[src_base + dim];
}

/// Splits `[rows, 3 * dim]` FP16 tensor along last axis into `a`, `b`, `c` (`[rows, dim]`).
kernel void split_3_f16(
    device const half* src [[buffer(0)]],
    device half* a [[buffer(1)]],
    device half* b [[buffer(2)]],
    device half* c [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint r = gid.y;
    if (d >= dim || r >= rows) return;
    ulong dst_idx = ulong(r) * ulong(dim) + ulong(d);
    ulong src_base = ulong(r) * ulong(dim * 3) + ulong(d);
    a[dst_idx] = src[src_base];
    b[dst_idx] = src[src_base + dim];
    c[dst_idx] = src[src_base + dim * 2];
}

/// Masks padded frames in `[rows, cols]` FP16 tensor using `mask[rows]` (`u8`: 1=keep, 0=zero).
kernel void mask_frames_f16(
    device const half* x [[buffer(0)]],
    device const uchar* mask [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= cols || r >= rows) return;
    ulong idx = ulong(r) * ulong(cols) + ulong(c);
    dst[idx] = (mask[r] != 0) ? x[idx] : half(0.0f);
}

/// 1D im2col (`k=3, stride=1, pad=1`) on `[B, T, C]` FP16 -> `[B, T, 3 * C]` FP16.
kernel void im2col_k3_f16(
    device const half* x [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& time [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (c >= channels || t >= time || b >= batch) return;
    device const half* xb = x + ulong(b) * ulong(time) * ulong(channels);
    ulong row_base = (ulong(b) * ulong(time) + ulong(t)) * ulong(channels * 3);
    dst[row_base + c] = (t > 0) ? xb[ulong(t - 1) * ulong(channels) + ulong(c)] : half(0.0f);
    dst[row_base + channels + c] = xb[ulong(t) * ulong(channels) + ulong(c)];
    dst[row_base + channels * 2 + c] =
        (t + 1 < time) ? xb[ulong(t + 1) * ulong(channels) + ulong(c)] : half(0.0f);
}

/// Batched FP16 matrix multiply (`C[b, m, n] = sum_k A[b, m, k] * B[b, k, n]`) with FP32 acc.
kernel void batched_bmm_nn_f16(
    device const half* a [[buffer(0)]],
    device const half* b_mat [[buffer(1)]],
    device half* c [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint n = gid.x;
    uint m = gid.y;
    uint b = gid.z;
    if (n >= n_dim || m >= m_dim || b >= batch) return;
    device const half* a_row = a + (ulong(b) * ulong(m_dim) + ulong(m)) * ulong(k_dim);
    device const half* b_base = b_mat + ulong(b) * ulong(k_dim) * ulong(n_dim) + ulong(n);
    float acc = 0.0f;
    for (uint k = 0; k < k_dim; ++k) {
        acc = fma(float(a_row[k]), float(b_base[ulong(k) * ulong(n_dim)]), acc);
    }
    c[(ulong(b) * ulong(m_dim) + ulong(m)) * ulong(n_dim) + ulong(n)] = half(acc);
}

/// Fused SenseVoice CTC emission log-probabilities for selected columns:
/// `out_f32[b, t_text, j] = float(logits[b, tag_frames + t_text, cols[j]]) - logsumexp(row)`.
/// Grid: `(text_t, batch, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void sensevoice_ctc_emissions_f16(
    device const half* logits [[buffer(0)]],
    device const uint* cols [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& total_t [[buffer(4)]],
    constant uint& tag_frames [[buffer(5)]],
    constant uint& vocab [[buffer(6)]],
    constant uint& num_cols [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t_text = tgid.x;
    uint b = tgid.y;
    uint text_t = total_t - tag_frames;
    if (t_text >= text_t || b >= batch) return;

    ulong row = ulong(b) * ulong(total_t) + ulong(tag_frames + t_text);
    device const half* xr = logits + row * ulong(vocab);

    float local_max = -INFINITY;
    for (uint v = tid; v < vocab; v += 128) {
        local_max = max(local_max, float(xr[v]));
    }
    local_max = simd_max(local_max);
    threadgroup float shared_max[4];
    threadgroup float shared_sum[4];
    if (lane == 0) shared_max[sgitg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = max(max(shared_max[0], shared_max[1]), max(shared_max[2], shared_max[3]));

    float local_sum = 0.0f;
    for (uint v = tid; v < vocab; v += 128) {
        local_sum += exp(float(xr[v]) - row_max);
    }
    local_sum = simd_sum(local_sum);
    if (lane == 0) shared_sum[sgitg] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lse = row_max + log(shared_sum[0] + shared_sum[1] + shared_sum[2] + shared_sum[3]);

    device float* dst = out_f32 + (ulong(b) * ulong(text_t) + ulong(t_text)) * ulong(num_cols);
    for (uint j = tid; j < num_cols; j += 128) {
        uint col_id = cols[j];
        dst[j] = (col_id < vocab) ? (float(xr[col_id]) - lse) : -INFINITY;
    }
}

/// Depthwise 1D convolution in FP32 for FSMN-VAD (`causal`, optional residual add of `x`).
kernel void dw_conv1d_fsmn_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& time [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    constant uint& kernel_size [[buffer(6)]],
    constant int& pad_left [[buffer(7)]],
    constant uint& add_residual [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (c >= channels || t >= time || b >= batch) return;

    device const float* xb = x + ulong(b) * ulong(time) * ulong(channels);
    device const float* wc = w + ulong(c) * ulong(kernel_size);
    float acc = 0.0f;
    for (uint k = 0; k < kernel_size; ++k) {
        int ti = int(t) + int(k) - pad_left;
        if (ti >= 0 && uint(ti) < time) {
            acc = fma(xb[ulong(ti) * ulong(channels) + ulong(c)], wc[k], acc);
        }
    }
    ulong idx = (ulong(b) * ulong(time) + ulong(t)) * ulong(channels) + ulong(c);
    if (add_residual != 0) acc += x[idx];
    y[idx] = acc;
}

/// FP32 bidirectional/cross MHA SDPA with online softmax and optional key mask (`u8`: 1=keep, 0=mask).
/// Grid: `(H, L_q, B)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void asr_sdpa_full_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const uchar* key_mask [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& l_q [[buffer(6)]],
    constant uint& l_k [[buffer(7)]],
    constant uint& num_heads [[buffer(8)]],
    constant uint& head_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    constant uint& has_mask [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = tgid.x;
    uint q_pos = tgid.y;
    uint b = tgid.z;
    if (head >= num_heads || q_pos >= l_q || b >= batch) return;

    uint row_stride = num_heads * head_dim;
    ulong b_q_base = ulong(b) * ulong(l_q) * ulong(row_stride);
    ulong b_kv_base = ulong(b) * ulong(l_k) * ulong(row_stride);
    device const uchar* mask_row = key_mask + ulong(b) * ulong(l_k);
    device const float* q_ptr = q + b_q_base + ulong(q_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);

    float q_reg[8];
    float acc[8];
    uint n_iters = (head_dim + 31) / 32;
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;
    bool first = true;

    for (uint k_pos = 0; k_pos < l_k; ++k_pos) {
        if (has_mask != 0 && mask_row[k_pos] == 0) continue;
        ulong kv_off = b_kv_base + ulong(k_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
        device const float* k_ptr = k + kv_off;
        float dot_val = 0.0f;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) dot_val = fma(q_reg[j], k_ptr[d], dot_val);
        }
        float score = simd_sum(dot_val) * scale;
        float new_max = first ? score : max(running_max, score);
        float alpha = first ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_sum = fma(running_sum, alpha, w);
        running_max = new_max;
        first = false;

        device const float* v_ptr = v + kv_off;
        for (uint j = 0; j < n_iters; ++j) {
            uint d = j * 32 + lane;
            if (d < head_dim) acc[j] = fma(acc[j], alpha, w * v_ptr[d]);
        }
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    device float* out_ptr = out + b_q_base + ulong(q_pos) * ulong(row_stride) + ulong(head) * ulong(head_dim);
    for (uint j = 0; j < n_iters; ++j) {
        uint d = j * 32 + lane;
        if (d < head_dim) out_ptr[d] = acc[j] * inv_sum;
    }
}

/// Splits FP32 `[rows, 2 * dim]` into `a[rows, dim]` and `b[rows, dim]`.
kernel void split_2_f32(
    device const float* src [[buffer(0)]],
    device float* a [[buffer(1)]],
    device float* b [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint r = gid.y;
    if (d >= dim || r >= rows) return;
    ulong dst_idx = ulong(r) * ulong(dim) + ulong(d);
    ulong src_base = ulong(r) * ulong(dim * 2) + ulong(d);
    a[dst_idx] = src[src_base];
    b[dst_idx] = src[src_base + dim];
}

/// Splits FP32 `[rows, 3 * dim]` into `a`, `b`, `c` (`[rows, dim]`).
kernel void split_3_f32(
    device const float* src [[buffer(0)]],
    device float* a [[buffer(1)]],
    device float* b [[buffer(2)]],
    device float* c [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint r = gid.y;
    if (d >= dim || r >= rows) return;
    ulong dst_idx = ulong(r) * ulong(dim) + ulong(d);
    ulong src_base = ulong(r) * ulong(dim * 3) + ulong(d);
    a[dst_idx] = src[src_base];
    b[dst_idx] = src[src_base + dim];
    c[dst_idx] = src[src_base + dim * 2];
}

/// Masks padded frames in `[rows, cols]` FP32 tensor using `mask[rows]` (`u8`: 1=keep, 0=zero).
kernel void mask_frames_f32(
    device const float* x [[buffer(0)]],
    device const uchar* mask [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= cols || r >= rows) return;
    ulong idx = ulong(r) * ulong(cols) + ulong(c);
    dst[idx] = (mask[r] != 0) ? x[idx] : 0.0f;
}

/// 1D im2col (`k=3, stride=1, pad=1`) on `[B, T, C]` FP32 -> `[B, T, 3 * C]` FP32.
kernel void im2col_k3_f32(
    device const float* x [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& time [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (c >= channels || t >= time || b >= batch) return;
    device const float* xb = x + ulong(b) * ulong(time) * ulong(channels);
    ulong row_base = (ulong(b) * ulong(time) + ulong(t)) * ulong(channels * 3);
    dst[row_base + c] = (t > 0) ? xb[ulong(t - 1) * ulong(channels) + ulong(c)] : 0.0f;
    dst[row_base + channels + c] = xb[ulong(t) * ulong(channels) + ulong(c)];
    dst[row_base + channels * 2 + c] =
        (t + 1 < time) ? xb[ulong(t + 1) * ulong(channels) + ulong(c)] : 0.0f;
}

/// Batched FP32 matrix multiply (`C[b, m, n] = sum_k A[b, m, k] * B[b, k, n]`).
kernel void batched_bmm_nn_f32(
    device const float* a [[buffer(0)]],
    device const float* b_mat [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint n = gid.x;
    uint m = gid.y;
    uint b = gid.z;
    if (n >= n_dim || m >= m_dim || b >= batch) return;
    device const float* a_row = a + (ulong(b) * ulong(m_dim) + ulong(m)) * ulong(k_dim);
    device const float* b_base = b_mat + ulong(b) * ulong(k_dim) * ulong(n_dim) + ulong(n);
    float acc = 0.0f;
    for (uint k = 0; k < k_dim; ++k) {
        acc = fma(a_row[k], b_base[ulong(k) * ulong(n_dim)], acc);
    }
    c[(ulong(b) * ulong(m_dim) + ulong(m)) * ulong(n_dim) + ulong(n)] = acc;
}

/// Row-wise argmax over FP32 `[rows, cols]` -> `out_idx[rows]` (u32).
kernel void asr_argmax_f32(
    device const float* x [[buffer(0)]],
    device uint* out_idx [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tgid >= rows) return;
    device const float* xr = x + ulong(tgid) * ulong(cols);

    float best_val = -INFINITY;
    uint best_i = 0;
    for (uint c = tid; c < cols; c += 128) {
        float v = xr[c];
        if (v > best_val) {
            best_val = v;
            best_i = c;
        }
    }

    threadgroup float s_val[128];
    threadgroup uint s_idx[128];
    s_val[tid] = best_val;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            uint oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_idx[tgid] = s_idx[0];
}

/// Fused SenseVoice CTC emission log-probabilities for FP32 logits.
kernel void sensevoice_ctc_emissions_f32(
    device const float* logits [[buffer(0)]],
    device const uint* cols [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& total_t [[buffer(4)]],
    constant uint& tag_frames [[buffer(5)]],
    constant uint& vocab [[buffer(6)]],
    constant uint& num_cols [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t_text = tgid.x;
    uint b = tgid.y;
    uint text_t = total_t - tag_frames;
    if (t_text >= text_t || b >= batch) return;

    ulong row = ulong(b) * ulong(total_t) + ulong(tag_frames + t_text);
    device const float* xr = logits + row * ulong(vocab);

    float local_max = -INFINITY;
    for (uint v = tid; v < vocab; v += 128) {
        local_max = max(local_max, xr[v]);
    }
    local_max = simd_max(local_max);
    threadgroup float shared_max[4];
    threadgroup float shared_sum[4];
    if (lane == 0) shared_max[sgitg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = max(max(shared_max[0], shared_max[1]), max(shared_max[2], shared_max[3]));

    float local_sum = 0.0f;
    for (uint v = tid; v < vocab; v += 128) {
        local_sum += exp(xr[v] - row_max);
    }
    local_sum = simd_sum(local_sum);
    if (lane == 0) shared_sum[sgitg] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lse = row_max + log(shared_sum[0] + shared_sum[1] + shared_sum[2] + shared_sum[3]);

    device float* dst = out_f32 + (ulong(b) * ulong(text_t) + ulong(t_text)) * ulong(num_cols);
    for (uint j = tid; j < num_cols; j += 128) {
        uint col_id = cols[j];
        dst[j] = (col_id < vocab) ? (xr[col_id] - lse) : -INFINITY;
    }
}
