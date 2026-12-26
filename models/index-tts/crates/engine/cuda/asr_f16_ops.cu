#include "common.cuh"

// ============================================================================
// IndexTTS-2.5 Native FP16 & FP32 ASR CUDA Kernels (SenseVoice-Small & Paraformer-Large)
// (mirrors shaders/asr_f16_ops.metal)
// Includes SM80+ FP16 Tensor Core MMA (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32)
// with register-blocked fallback for pre-Ampere GPUs.
// ============================================================================

namespace itts_asr_detail {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint pack_f16x2(ushort lo, ushort hi) {
    return static_cast<uint>(lo) | (static_cast<uint>(hi) << 16);
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float (&d)[4],
    const uint (&a)[4],
    const uint (&b)[2],
    const float (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}
#endif

__device__ __forceinline__ void f16_gemm_32x32_impl(
    const ushort* x,
    const ushort* w,
    const float* bias_f32,
    ushort* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint3 tgid
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint BK_PAD = 40u;

    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    __shared__ ushort sA[BM * BK_PAD];
    __shared__ ushort sB[BN * BK_PAD];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint sg_m = sgitg >> 1;
    const uint sg_n = sgitg & 1u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint a_r0 = sg_m * 16u + gid;
    const uint a_r1 = a_r0 + 8u;
    const uint b_r0 = sg_n * 16u + gid;
    const uint b_r1 = b_r0 + 8u;
    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#else
    (void)sgitg;
    (void)lane;
    const uint r_base = (tid >> 4) << 2;
    const uint c_base = (tid & 15u) << 1;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#endif

    const bool x_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool w_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(w) & 15u) == 0u);

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        const bool full_k = (k0 + BK <= k_dim);
        const uint r = tid >> 2;
        const uint c = (tid & 3u) << 3;
        const uint gr = row0 + r;
        const uint gc = col0 + r;

        ushort* dst_a = sA + r * BK_PAD + c;
        if (gr < m_dim) {
            const ushort* xp = x + static_cast<ulong>(gr) * static_cast<ulong>(k_dim) + (k0 + c);
            if (full_k && x_vec) {
                *reinterpret_cast<uint4*>(dst_a) = __ldg(reinterpret_cast<const uint4*>(xp));
            } else {
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    dst_a[i] = (k0 + c + i < k_dim) ? __ldg(xp + i) : 0u;
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dst_a) = make_uint4(0u, 0u, 0u, 0u);
        }

        ushort* dst_b = sB + r * BK_PAD + c;
        if (gc < n_dim) {
            const ushort* wp = w + static_cast<ulong>(gc) * static_cast<ulong>(k_dim) + (k0 + c);
            if (full_k && w_vec) {
                *reinterpret_cast<uint4*>(dst_b) = __ldg(reinterpret_cast<const uint4*>(wp));
            } else {
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    dst_b[i] = (k0 + c + i < k_dim) ? __ldg(wp + i) : 0u;
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dst_b) = make_uint4(0u, 0u, 0u, 0u);
        }

        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
        for (uint kk = 0u; kk < BK; kk += 16u) {
            const uint k_lo = kk + tid4 * 2u;
            const uint k_hi = k_lo + 8u;

            uint a[4];
            a[0] = pack_f16x2(sA[a_r0 * BK_PAD + k_lo], sA[a_r0 * BK_PAD + k_lo + 1u]);
            a[1] = pack_f16x2(sA[a_r1 * BK_PAD + k_lo], sA[a_r1 * BK_PAD + k_lo + 1u]);
            a[2] = pack_f16x2(sA[a_r0 * BK_PAD + k_hi], sA[a_r0 * BK_PAD + k_hi + 1u]);
            a[3] = pack_f16x2(sA[a_r1 * BK_PAD + k_hi], sA[a_r1 * BK_PAD + k_hi + 1u]);

            uint b0[2];
            b0[0] = pack_f16x2(sB[b_r0 * BK_PAD + k_lo], sB[b_r0 * BK_PAD + k_lo + 1u]);
            b0[1] = pack_f16x2(sB[b_r0 * BK_PAD + k_hi], sB[b_r0 * BK_PAD + k_hi + 1u]);
            mma_m16n8k16_f16(c0, a, b0, c0);

            uint b1[2];
            b1[0] = pack_f16x2(sB[b_r1 * BK_PAD + k_lo], sB[b_r1 * BK_PAD + k_lo + 1u]);
            b1[1] = pack_f16x2(sB[b_r1 * BK_PAD + k_hi], sB[b_r1 * BK_PAD + k_hi + 1u]);
            mma_m16n8k16_f16(c1, a, b1, c1);
        }
#else
#pragma unroll
        for (uint kk = 0u; kk < BK; ++kk) {
            const float b0 = f16_to_f32(sB[(c_base + 0u) * BK_PAD + kk]);
            const float b1 = f16_to_f32(sB[(c_base + 1u) * BK_PAD + kk]);
#pragma unroll
            for (uint dr = 0u; dr < 4u; ++dr) {
                const float av = f16_to_f32(sA[(r_base + dr) * BK_PAD + kk]);
                acc[dr * 2u + 0u] = fmaf(av, b0, acc[dr * 2u + 0u]);
                acc[dr * 2u + 1u] = fmaf(av, b1, acc[dr * 2u + 1u]);
            }
        }
#endif
        __syncthreads();
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint r0 = row0 + a_r0;
    const uint r1 = row0 + a_r1;
    const uint cb0 = col0 + sg_n * 16u + tid4 * 2u;
    const uint cb1 = cb0 + 8u;
    auto write_elem = [&](uint r, uint c, float v) {
        if (r < m_dim && c < n_dim) {
            if (has_bias != 0u) v += bias_f32[c];
            y[static_cast<ulong>(r) * static_cast<ulong>(n_dim) + static_cast<ulong>(c)] =
                f32_to_f16(v);
        }
    };
    write_elem(r0, cb0,      c0[0]);
    write_elem(r0, cb0 + 1u, c0[1]);
    write_elem(r1, cb0,      c0[2]);
    write_elem(r1, cb0 + 1u, c0[3]);
    write_elem(r0, cb1,      c1[0]);
    write_elem(r0, cb1 + 1u, c1[1]);
    write_elem(r1, cb1,      c1[2]);
    write_elem(r1, cb1 + 1u, c1[3]);
#else
#pragma unroll
    for (uint dr = 0u; dr < 4u; ++dr) {
        const uint gr = row0 + r_base + dr;
        if (gr >= m_dim) continue;
#pragma unroll
        for (uint dc = 0u; dc < 2u; ++dc) {
            const uint gc = col0 + c_base + dc;
            if (gc >= n_dim) continue;
            float v = acc[dr * 2u + dc];
            if (has_bias != 0u) v += bias_f32[gc];
            y[static_cast<ulong>(gr) * static_cast<ulong>(n_dim) + static_cast<ulong>(gc)] =
                f32_to_f16(v);
        }
    }
#endif
}

}  // namespace itts_asr_detail

// Casts FP32 buffer to FP16.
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

// Casts FP16 buffer to FP32.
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

// FP16 matrix-vector multiply with FP32 accumulation and optional FP32 bias.
// Grid: (ceil(N / 4), 1, 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL f16_gemv(
    TENSA_GRID_PARAM,
    const ushort* x,
    const ushort* w,
    const float* bias_f32,
    ushort* y,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint tiisg = thread_index_in_simdgroup();
    const uint row = tgid * 4u + sgitg;
    if (row >= n_dim) return;

    const ushort* w_row = w + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
    float acc = 0.0f;

    const bool vec8 = ((k_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w_row) & 15u) == 0u);
    if (vec8) {
        const uint k8 = k_dim >> 3;
        const uint4* xv4 = reinterpret_cast<const uint4*>(x);
        const uint4* wv4 = reinterpret_cast<const uint4*>(w_row);
        for (uint i = tiisg; i < k8; i += 32u) {
            uint4 xr = __ldg(xv4 + i);
            uint4 wr = __ldg(wv4 + i);
            acc = fmaf(f16_to_f32(xr.x & 0xffffu), f16_to_f32(wr.x & 0xffffu), acc);
            acc = fmaf(f16_to_f32(xr.x >> 16),     f16_to_f32(wr.x >> 16),     acc);
            acc = fmaf(f16_to_f32(xr.y & 0xffffu), f16_to_f32(wr.y & 0xffffu), acc);
            acc = fmaf(f16_to_f32(xr.y >> 16),     f16_to_f32(wr.y >> 16),     acc);
            acc = fmaf(f16_to_f32(xr.z & 0xffffu), f16_to_f32(wr.z & 0xffffu), acc);
            acc = fmaf(f16_to_f32(xr.z >> 16),     f16_to_f32(wr.z >> 16),     acc);
            acc = fmaf(f16_to_f32(xr.w & 0xffffu), f16_to_f32(wr.w & 0xffffu), acc);
            acc = fmaf(f16_to_f32(xr.w >> 16),     f16_to_f32(wr.w >> 16),     acc);
        }
    } else {
        for (uint i = tiisg; i < k_dim; i += 32u) {
            acc = fmaf(f16_to_f32(__ldg(x + i)), f16_to_f32(__ldg(w_row + i)), acc);
        }
    }
    acc = simd_sum(acc);
    if (tiisg == 0u) {
        if (has_bias != 0u) acc += bias_f32[row];
        y[row] = f32_to_f16(acc);
    }
}

// FP16 GEMM (Y[M, N] = X[M, K] @ W[N, K]^T + bias_f32[N]).
// Grid: (ceil(N / 32), ceil(M / 32), 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL f16_gemm(
    TENSA_GRID_PARAM,
    const ushort* x,
    const ushort* w,
    const float* bias_f32,
    ushort* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    itts_asr_detail::f16_gemm_32x32_impl(
        x, w, bias_f32, y, m_dim, k_dim, n_dim, has_bias, threadgroup_position_in_grid()
    );
}

// Tensor Core FP16 GEMM entry point (matches f16_gemm_nax ABI).
TENSA_KERNEL f16_gemm_nax(
    TENSA_GRID_PARAM,
    const ushort* x,
    const ushort* w,
    const float* bias_f32,
    ushort* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    itts_asr_detail::f16_gemm_32x32_impl(
        x, w, bias_f32, y, m_dim, k_dim, n_dim, has_bias, threadgroup_position_in_grid()
    );
}

// FP16 LayerNorm with FP32 accumulation and FP32 (weight, bias).
// Grid: (rows, 1, 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL layernorm_f16(
    TENSA_GRID_PARAM,
    const ushort* x,
    const float* weight,
    const float* bias,
    ushort* y,
    uint rows,
    uint cols,
    float eps
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (tgid >= rows) return;

    const ushort* xr = x + static_cast<ulong>(tgid) * static_cast<ulong>(cols);
    ushort* yr = y + static_cast<ulong>(tgid) * static_cast<ulong>(cols);

    float local_sum = 0.0f;
    for (uint c = tid; c < cols; c += 128u) local_sum += f16_to_f32(xr[c]);
    local_sum = simd_sum(local_sum);
    __shared__ float shared_sum[4];
    __shared__ float shared_var[4];
    if (lane == 0u) shared_sum[sgitg] = local_sum;
    __syncthreads();
    const float mean = (shared_sum[0] + shared_sum[1] + shared_sum[2] + shared_sum[3])
        / static_cast<float>(cols);

    float local_var = 0.0f;
    for (uint c = tid; c < cols; c += 128u) {
        float d = f16_to_f32(xr[c]) - mean;
        local_var = fmaf(d, d, local_var);
    }
    local_var = simd_sum(local_var);
    if (lane == 0u) shared_var[sgitg] = local_var;
    __syncthreads();
    const float inv_std = rsqrtf(
        (shared_var[0] + shared_var[1] + shared_var[2] + shared_var[3]) / static_cast<float>(cols) + eps
    );

    for (uint c = tid; c < cols; c += 128u) {
        yr[c] = f32_to_f16(fmaf((f16_to_f32(xr[c]) - mean) * inv_std, weight[c], bias[c]));
    }
}

// FP16 bidirectional/cross MHA SDPA with FP32 online softmax and optional u8 key mask.
// Grid: (H, L_q, B) blocks, Block: (32, 1, 1).
TENSA_KERNEL sdpa_full_f16(
    TENSA_GRID_PARAM,
    const ushort* q,
    const ushort* k,
    const ushort* v,
    const uchar* key_mask,
    ushort* out,
    uint batch,
    uint l_q,
    uint l_k,
    uint num_heads,
    uint head_dim,
    float scale,
    uint has_mask
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint head = tgid.x;
    const uint q_pos = tgid.y;
    const uint b = tgid.z;
    if (head >= num_heads || q_pos >= l_q || b >= batch) return;

    const uint row_stride = num_heads * head_dim;
    const ulong b_q_base = static_cast<ulong>(b) * static_cast<ulong>(l_q) * static_cast<ulong>(row_stride);
    const ulong b_kv_base = static_cast<ulong>(b) * static_cast<ulong>(l_k) * static_cast<ulong>(row_stride);
    const uchar* mask_row = key_mask + static_cast<ulong>(b) * static_cast<ulong>(l_k);
    const ushort* q_ptr = q + b_q_base + static_cast<ulong>(q_pos) * static_cast<ulong>(row_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);

    float q_reg[8];
    float acc[8];
    const uint n_iters = (head_dim + 31u) / 32u;
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        q_reg[j] = (d < head_dim) ? f16_to_f32(q_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;
    bool first = true;

    for (uint k_pos = 0u; k_pos < l_k; ++k_pos) {
        if (has_mask != 0u && mask_row[k_pos] == 0u) continue;
        const ulong kv_off = b_kv_base + static_cast<ulong>(k_pos) * static_cast<ulong>(row_stride)
            + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
        const ushort* k_ptr = k + kv_off;
        float dot_val = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) dot_val = fmaf(q_reg[j], f16_to_f32(k_ptr[d]), dot_val);
        }
        const float score = simd_sum(dot_val) * scale;
        const float new_max = first ? score : fmaxf(running_max, score);
        const float alpha = first ? 0.0f : expf(running_max - new_max);
        const float w = expf(score - new_max);
        running_sum = fmaf(running_sum, alpha, w);
        running_max = new_max;
        first = false;

        const ushort* v_ptr = v + kv_off;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) acc[j] = fmaf(acc[j], alpha, w * f16_to_f32(v_ptr[d]));
        }
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    ushort* out_ptr = out + b_q_base + static_cast<ulong>(q_pos) * static_cast<ulong>(row_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        if (d < head_dim) out_ptr[d] = f32_to_f16(acc[j] * inv_sum);
    }
}

// Depthwise 1D convolution in FP16 for SANM FSMN memory block.
// Grid: (C, T, B).
TENSA_KERNEL dw_conv1d_fsmn_f16(
    TENSA_GRID_PARAM,
    const ushort* x,
    const ushort* w,
    ushort* y,
    uint batch,
    uint time,
    uint channels,
    uint kernel_size,
    int pad_left,
    uint add_residual
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= channels || t >= time || b >= batch) return;

    const ushort* xb = x + static_cast<ulong>(b) * static_cast<ulong>(time) * static_cast<ulong>(channels);
    const ushort* wc = w + static_cast<ulong>(c) * static_cast<ulong>(kernel_size);
    float acc = 0.0f;
    for (uint k = 0u; k < kernel_size; ++k) {
        int ti = static_cast<int>(t) + static_cast<int>(k) - pad_left;
        if (ti >= 0 && static_cast<uint>(ti) < time) {
            acc = fmaf(
                f16_to_f32(xb[static_cast<ulong>(ti) * static_cast<ulong>(channels) + static_cast<ulong>(c)]),
                f16_to_f32(wc[k]),
                acc
            );
        }
    }
    const ulong idx = (static_cast<ulong>(b) * static_cast<ulong>(time) + static_cast<ulong>(t))
        * static_cast<ulong>(channels) + static_cast<ulong>(c);
    if (add_residual != 0u) acc += f16_to_f32(x[idx]);
    y[idx] = f32_to_f16(acc);
}

// Elementwise FP16 ops: mode 0=relu, 1=add(a+b), 2=mul(a*b), 3=scale(a*alpha), 4=sigmoid.
TENSA_KERNEL elem_f16(
    TENSA_GRID_PARAM,
    const ushort* a,
    const ushort* b,
    ushort* dst,
    uint count,
    uint mode,
    float alpha
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float av = f16_to_f32(a[gid]);
    float out = av;
    switch (mode) {
        case 0u: out = fmaxf(av, 0.0f); break;
        case 1u: out = av + f16_to_f32(b[gid]); break;
        case 2u: out = av * f16_to_f32(b[gid]); break;
        case 3u: out = av * alpha; break;
        case 4u: out = 1.0f / (1.0f + expf(-av)); break;
        default: break;
    }
    dst[gid] = f32_to_f16(out);
}

// Row-wise argmax over FP16 [rows, cols] -> out_idx[rows] (u32).
// Grid: (rows, 1, 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL argmax_f16(
    TENSA_GRID_PARAM,
    const ushort* x,
    uint* out_idx,
    uint rows,
    uint cols
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    if (tgid >= rows) return;

    const ushort* xr = x + static_cast<ulong>(tgid) * static_cast<ulong>(cols);
    float best_val = -INFINITY;
    uint best_i = 0u;
    for (uint c = tid; c < cols; c += 128u) {
        float v = f16_to_f32(xr[c]);
        if (v > best_val) {
            best_val = v;
            best_i = c;
        }
    }

    __shared__ float s_val[128];
    __shared__ uint s_idx[128];
    s_val[tid] = best_val;
    s_idx[tid] = best_i;
    __syncthreads();

    for (uint stride = 64u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            uint oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out_idx[tgid] = s_idx[0];
    }
}

// Splits [rows, 2 * dim] FP16 tensor into a[rows, dim] and b[rows, dim].
TENSA_KERNEL split_2_f16(
    TENSA_GRID_PARAM,
    const ushort* src,
    ushort* a,
    ushort* b,
    uint rows,
    uint dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint r = gid.y;
    if (d >= dim || r >= rows) return;
    const ulong dst_idx = static_cast<ulong>(r) * static_cast<ulong>(dim) + static_cast<ulong>(d);
    const ulong src_base = static_cast<ulong>(r) * static_cast<ulong>(dim * 2u) + static_cast<ulong>(d);
    a[dst_idx] = src[src_base];
    b[dst_idx] = src[src_base + dim];
}

// Splits [rows, 3 * dim] FP16 tensor into a, b, c ([rows, dim]).
TENSA_KERNEL split_3_f16(
    TENSA_GRID_PARAM,
    const ushort* src,
    ushort* a,
    ushort* b,
    ushort* c,
    uint rows,
    uint dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint r = gid.y;
    if (d >= dim || r >= rows) return;
    const ulong dst_idx = static_cast<ulong>(r) * static_cast<ulong>(dim) + static_cast<ulong>(d);
    const ulong src_base = static_cast<ulong>(r) * static_cast<ulong>(dim * 3u) + static_cast<ulong>(d);
    a[dst_idx] = src[src_base];
    b[dst_idx] = src[src_base + dim];
    c[dst_idx] = src[src_base + dim * 2u];
}

// Masks padded frames in [rows, cols] FP16 tensor using mask[rows] (u8: 1=keep, 0=zero).
TENSA_KERNEL mask_frames_f16(
    TENSA_GRID_PARAM,
    const ushort* x,
    const uchar* mask,
    ushort* dst,
    uint rows,
    uint cols
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= cols || r >= rows) return;
    const ulong idx = static_cast<ulong>(r) * static_cast<ulong>(cols) + static_cast<ulong>(c);
    dst[idx] = (mask[r] != 0u) ? x[idx] : 0u;
}

// 1D im2col (k=3, stride=1, pad=1) on [B, T, C] FP16 -> [B, T, 3 * C] FP16.
TENSA_KERNEL im2col_k3_f16(
    TENSA_GRID_PARAM,
    const ushort* x,
    ushort* dst,
    uint batch,
    uint time,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= channels || t >= time || b >= batch) return;
    const ushort* xb = x + static_cast<ulong>(b) * static_cast<ulong>(time) * static_cast<ulong>(channels);
    const ulong row_base = (static_cast<ulong>(b) * static_cast<ulong>(time) + static_cast<ulong>(t))
        * static_cast<ulong>(channels * 3u);
    dst[row_base + c] = (t > 0u)
        ? xb[static_cast<ulong>(t - 1u) * static_cast<ulong>(channels) + static_cast<ulong>(c)]
        : 0u;
    dst[row_base + channels + c] =
        xb[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)];
    dst[row_base + channels * 2u + c] = (t + 1u < time)
        ? xb[static_cast<ulong>(t + 1u) * static_cast<ulong>(channels) + static_cast<ulong>(c)]
        : 0u;
}

// Batched FP16 matrix multiply (C[b, m, n] = sum_k A[b, m, k] * B[b, k, n]) with FP32 acc.
TENSA_KERNEL batched_bmm_nn_f16(
    TENSA_GRID_PARAM,
    const ushort* a,
    const ushort* b_mat,
    ushort* c,
    uint batch,
    uint m_dim,
    uint k_dim,
    uint n_dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint n = gid.x;
    const uint m = gid.y;
    const uint b = gid.z;
    if (n >= n_dim || m >= m_dim || b >= batch) return;
    const ushort* a_row = a + (static_cast<ulong>(b) * static_cast<ulong>(m_dim)
        + static_cast<ulong>(m)) * static_cast<ulong>(k_dim);
    const ushort* b_base = b_mat + static_cast<ulong>(b) * static_cast<ulong>(k_dim)
        * static_cast<ulong>(n_dim) + static_cast<ulong>(n);
    float acc = 0.0f;
    for (uint k = 0u; k < k_dim; ++k) {
        acc = fmaf(f16_to_f32(a_row[k]), f16_to_f32(b_base[static_cast<ulong>(k) * static_cast<ulong>(n_dim)]), acc);
    }
    c[(static_cast<ulong>(b) * static_cast<ulong>(m_dim) + static_cast<ulong>(m))
        * static_cast<ulong>(n_dim) + static_cast<ulong>(n)] = f32_to_f16(acc);
}

// Fused SenseVoice CTC emission log-probabilities for selected columns (FP16 logits).
// Grid: (text_t, batch, 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL sensevoice_ctc_emissions_f16(
    TENSA_GRID_PARAM,
    const ushort* logits,
    const uint* cols,
    float* out_f32,
    uint batch,
    uint total_t,
    uint tag_frames,
    uint vocab,
    uint num_cols
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint t_text = tgid.x;
    const uint b = tgid.y;
    const uint text_t = total_t - tag_frames;
    if (t_text >= text_t || b >= batch) return;

    const ulong row = static_cast<ulong>(b) * static_cast<ulong>(total_t)
        + static_cast<ulong>(tag_frames + t_text);
    const ushort* xr = logits + row * static_cast<ulong>(vocab);

    float local_max = -INFINITY;
    for (uint v = tid; v < vocab; v += 128u) {
        local_max = fmaxf(local_max, f16_to_f32(xr[v]));
    }
    local_max = simd_max(local_max);
    __shared__ float shared_max[4];
    __shared__ float shared_sum[4];
    if (lane == 0u) shared_max[sgitg] = local_max;
    __syncthreads();
    const float row_max = fmaxf(fmaxf(shared_max[0], shared_max[1]), fmaxf(shared_max[2], shared_max[3]));

    float local_sum = 0.0f;
    for (uint v = tid; v < vocab; v += 128u) {
        local_sum += expf(f16_to_f32(xr[v]) - row_max);
    }
    local_sum = simd_sum(local_sum);
    if (lane == 0u) shared_sum[sgitg] = local_sum;
    __syncthreads();
    const float lse = row_max + logf(shared_sum[0] + shared_sum[1] + shared_sum[2] + shared_sum[3]);

    float* dst = out_f32 + (static_cast<ulong>(b) * static_cast<ulong>(text_t)
        + static_cast<ulong>(t_text)) * static_cast<ulong>(num_cols);
    for (uint j = tid; j < num_cols; j += 128u) {
        uint col_id = cols[j];
        dst[j] = (col_id < vocab) ? (f16_to_f32(xr[col_id]) - lse) : -INFINITY;
    }
}

// Depthwise 1D convolution in FP32 for FSMN-VAD (causal/symmetric, optional residual).
// Grid: (C, T, B).
TENSA_KERNEL dw_conv1d_fsmn_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    float* y,
    uint batch,
    uint time,
    uint channels,
    uint kernel_size,
    int pad_left,
    uint add_residual
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= channels || t >= time || b >= batch) return;

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(time) * static_cast<ulong>(channels);
    const float* wc = w + static_cast<ulong>(c) * static_cast<ulong>(kernel_size);
    float acc = 0.0f;
    for (uint k = 0u; k < kernel_size; ++k) {
        int ti = static_cast<int>(t) + static_cast<int>(k) - pad_left;
        if (ti >= 0 && static_cast<uint>(ti) < time) {
            acc = fmaf(xb[static_cast<ulong>(ti) * static_cast<ulong>(channels) + static_cast<ulong>(c)], wc[k], acc);
        }
    }
    const ulong idx = (static_cast<ulong>(b) * static_cast<ulong>(time) + static_cast<ulong>(t))
        * static_cast<ulong>(channels) + static_cast<ulong>(c);
    if (add_residual != 0u) acc += x[idx];
    y[idx] = acc;
}

// FP32 bidirectional/cross MHA SDPA with online softmax and optional u8 key mask.
// Grid: (H, L_q, B) blocks, Block: (32, 1, 1).
TENSA_KERNEL asr_sdpa_full_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const uchar* key_mask,
    float* out,
    uint batch,
    uint l_q,
    uint l_k,
    uint num_heads,
    uint head_dim,
    float scale,
    uint has_mask
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint head = tgid.x;
    const uint q_pos = tgid.y;
    const uint b = tgid.z;
    if (head >= num_heads || q_pos >= l_q || b >= batch) return;

    const uint row_stride = num_heads * head_dim;
    const ulong b_q_base = static_cast<ulong>(b) * static_cast<ulong>(l_q) * static_cast<ulong>(row_stride);
    const ulong b_kv_base = static_cast<ulong>(b) * static_cast<ulong>(l_k) * static_cast<ulong>(row_stride);
    const uchar* mask_row = key_mask + static_cast<ulong>(b) * static_cast<ulong>(l_k);
    const float* q_ptr = q + b_q_base + static_cast<ulong>(q_pos) * static_cast<ulong>(row_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);

    float q_reg[8];
    float acc[8];
    const uint n_iters = (head_dim + 31u) / 32u;
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;
    bool first = true;

    for (uint k_pos = 0u; k_pos < l_k; ++k_pos) {
        if (has_mask != 0u && mask_row[k_pos] == 0u) continue;
        const ulong kv_off = b_kv_base + static_cast<ulong>(k_pos) * static_cast<ulong>(row_stride)
            + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
        const float* k_ptr = k + kv_off;
        float dot_val = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) dot_val = fmaf(q_reg[j], k_ptr[d], dot_val);
        }
        const float score = simd_sum(dot_val) * scale;
        const float new_max = first ? score : fmaxf(running_max, score);
        const float alpha = first ? 0.0f : expf(running_max - new_max);
        const float w = expf(score - new_max);
        running_sum = fmaf(running_sum, alpha, w);
        running_max = new_max;
        first = false;

        const float* v_ptr = v + kv_off;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) acc[j] = fmaf(acc[j], alpha, w * v_ptr[d]);
        }
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    float* out_ptr = out + b_q_base + static_cast<ulong>(q_pos) * static_cast<ulong>(row_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        if (d < head_dim) out_ptr[d] = acc[j] * inv_sum;
    }
}

// Splits FP32 [rows, 2 * dim] into a[rows, dim] and b[rows, dim].
TENSA_KERNEL split_2_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* a,
    float* b,
    uint rows,
    uint dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint r = gid.y;
    if (d >= dim || r >= rows) return;
    const ulong dst_idx = static_cast<ulong>(r) * static_cast<ulong>(dim) + static_cast<ulong>(d);
    const ulong src_base = static_cast<ulong>(r) * static_cast<ulong>(dim * 2u) + static_cast<ulong>(d);
    a[dst_idx] = src[src_base];
    b[dst_idx] = src[src_base + dim];
}

// Splits FP32 [rows, 3 * dim] into a, b, c ([rows, dim]).
TENSA_KERNEL split_3_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* a,
    float* b,
    float* c,
    uint rows,
    uint dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint r = gid.y;
    if (d >= dim || r >= rows) return;
    const ulong dst_idx = static_cast<ulong>(r) * static_cast<ulong>(dim) + static_cast<ulong>(d);
    const ulong src_base = static_cast<ulong>(r) * static_cast<ulong>(dim * 3u) + static_cast<ulong>(d);
    a[dst_idx] = src[src_base];
    b[dst_idx] = src[src_base + dim];
    c[dst_idx] = src[src_base + dim * 2u];
}

// Masks padded frames in [rows, cols] FP32 tensor using mask[rows] (u8: 1=keep, 0=zero).
TENSA_KERNEL mask_frames_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const uchar* mask,
    float* dst,
    uint rows,
    uint cols
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= cols || r >= rows) return;
    const ulong idx = static_cast<ulong>(r) * static_cast<ulong>(cols) + static_cast<ulong>(c);
    dst[idx] = (mask[r] != 0u) ? x[idx] : 0.0f;
}

// 1D im2col (k=3, stride=1, pad=1) on [B, T, C] FP32 -> [B, T, 3 * C] FP32.
TENSA_KERNEL im2col_k3_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* dst,
    uint batch,
    uint time,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= channels || t >= time || b >= batch) return;
    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(time) * static_cast<ulong>(channels);
    const ulong row_base = (static_cast<ulong>(b) * static_cast<ulong>(time) + static_cast<ulong>(t))
        * static_cast<ulong>(channels * 3u);
    dst[row_base + c] = (t > 0u)
        ? xb[static_cast<ulong>(t - 1u) * static_cast<ulong>(channels) + static_cast<ulong>(c)]
        : 0.0f;
    dst[row_base + channels + c] =
        xb[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)];
    dst[row_base + channels * 2u + c] = (t + 1u < time)
        ? xb[static_cast<ulong>(t + 1u) * static_cast<ulong>(channels) + static_cast<ulong>(c)]
        : 0.0f;
}

// Batched FP32 matrix multiply (C[b, m, n] = sum_k A[b, m, k] * B[b, k, n]).
TENSA_KERNEL batched_bmm_nn_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b_mat,
    float* c,
    uint batch,
    uint m_dim,
    uint k_dim,
    uint n_dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint n = gid.x;
    const uint m = gid.y;
    const uint b = gid.z;
    if (n >= n_dim || m >= m_dim || b >= batch) return;
    const float* a_row = a + (static_cast<ulong>(b) * static_cast<ulong>(m_dim)
        + static_cast<ulong>(m)) * static_cast<ulong>(k_dim);
    const float* b_base = b_mat + static_cast<ulong>(b) * static_cast<ulong>(k_dim)
        * static_cast<ulong>(n_dim) + static_cast<ulong>(n);
    float acc = 0.0f;
    for (uint k = 0u; k < k_dim; ++k) {
        acc = fmaf(a_row[k], b_base[static_cast<ulong>(k) * static_cast<ulong>(n_dim)], acc);
    }
    c[(static_cast<ulong>(b) * static_cast<ulong>(m_dim) + static_cast<ulong>(m))
        * static_cast<ulong>(n_dim) + static_cast<ulong>(n)] = acc;
}

// Row-wise argmax over FP32 [rows, cols] -> out_idx[rows] (u32).
// Grid: (rows, 1, 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL asr_argmax_f32(
    TENSA_GRID_PARAM,
    const float* x,
    uint* out_idx,
    uint rows,
    uint cols
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    if (tgid >= rows) return;

    const float* xr = x + static_cast<ulong>(tgid) * static_cast<ulong>(cols);
    float best_val = -INFINITY;
    uint best_i = 0u;
    for (uint c = tid; c < cols; c += 128u) {
        float v = xr[c];
        if (v > best_val) {
            best_val = v;
            best_i = c;
        }
    }

    __shared__ float s_val[128];
    __shared__ uint s_idx[128];
    s_val[tid] = best_val;
    s_idx[tid] = best_i;
    __syncthreads();

    for (uint stride = 64u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            uint oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) out_idx[tgid] = s_idx[0];
}

// Fused SenseVoice CTC emission log-probabilities for FP32 logits.
// Grid: (text_t, batch, 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL sensevoice_ctc_emissions_f32(
    TENSA_GRID_PARAM,
    const float* logits,
    const uint* cols,
    float* out_f32,
    uint batch,
    uint total_t,
    uint tag_frames,
    uint vocab,
    uint num_cols
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint t_text = tgid.x;
    const uint b = tgid.y;
    const uint text_t = total_t - tag_frames;
    if (t_text >= text_t || b >= batch) return;

    const ulong row = static_cast<ulong>(b) * static_cast<ulong>(total_t)
        + static_cast<ulong>(tag_frames + t_text);
    const float* xr = logits + row * static_cast<ulong>(vocab);

    float local_max = -INFINITY;
    for (uint v = tid; v < vocab; v += 128u) {
        local_max = fmaxf(local_max, xr[v]);
    }
    local_max = simd_max(local_max);
    __shared__ float shared_max[4];
    __shared__ float shared_sum[4];
    if (lane == 0u) shared_max[sgitg] = local_max;
    __syncthreads();
    const float row_max = fmaxf(fmaxf(shared_max[0], shared_max[1]), fmaxf(shared_max[2], shared_max[3]));

    float local_sum = 0.0f;
    for (uint v = tid; v < vocab; v += 128u) {
        local_sum += expf(xr[v] - row_max);
    }
    local_sum = simd_sum(local_sum);
    if (lane == 0u) shared_sum[sgitg] = local_sum;
    __syncthreads();
    const float lse = row_max + logf(shared_sum[0] + shared_sum[1] + shared_sum[2] + shared_sum[3]);

    float* dst = out_f32 + (static_cast<ulong>(b) * static_cast<ulong>(text_t)
        + static_cast<ulong>(t_text)) * static_cast<ulong>(num_cols);
    for (uint j = tid; j < num_cols; j += 128u) {
        uint col_id = cols[j];
        dst[j] = (col_id < vocab) ? (xr[col_id] - lse) : -INFINITY;
    }
}
