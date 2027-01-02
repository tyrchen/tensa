#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// Block-wise Normalized Regular Hadamard Transform (ConvRot activation hook)
// Matches `comfy_kitchen/tensor/int8_utils.py::_build_hadamard`:
//   H_4 = [[ 1,  1,  1, -1],
//          [ 1,  1, -1,  1],
//          [ 1, -1,  1,  1],
//          [-1,  1,  1,  1]]
//   H_G = (H_4 \otimes ... \otimes H_4) / sqrt(G)  for G = 4^k (G = 256 -> 4 radix-4 stages)
// ============================================================================

static inline void fwht_shared_inplace(
    threadgroup float* buf,
    uint group_size,
    uint tid,
    uint tg_size
) {
    bool is_pow4 = (group_size >= 4u)
        && ((group_size & (group_size - 1u)) == 0u)
        && ((group_size & 0x55555555u) != 0u);
    if (is_pow4) {
        uint quad_g = group_size >> 2;
        for (uint stride = 1u; stride < group_size; stride <<= 2) {
            uint mask = stride - 1u;
            for (uint p = tid; p < quad_g; p += tg_size) {
                uint b_idx = p / stride;
                uint off = p & mask;
                uint i0 = (b_idx * (stride << 2)) + off;
                uint i1 = i0 + stride;
                uint i2 = i1 + stride;
                uint i3 = i2 + stride;
                float a = buf[i0], b = buf[i1], c = buf[i2], d = buf[i3];
                float s = (a + b) + (c + d);
                buf[i0] = s - 2.0f * d;
                buf[i1] = s - 2.0f * c;
                buf[i2] = s - 2.0f * b;
                buf[i3] = s - 2.0f * a;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint half_g = group_size >> 1;
        for (uint stride = 1u; stride < group_size; stride <<= 1) {
            uint mask = stride - 1u;
            for (uint p = tid; p < half_g; p += tg_size) {
                uint b_idx = p / stride;
                uint off = p & mask;
                uint i0 = (b_idx * (stride << 1)) + off;
                uint i1 = i0 + stride;
                float a = buf[i0], b = buf[i1];
                buf[i0] = a + b;
                buf[i1] = a - b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/// Applies normalized block-wise Regular Hadamard transform (`H_4^{\otimes k} / sqrt(group_size)`)
/// along the K dimension of `x[M, K]` (BF16) -> `y[M, K]` (BF16). Safe for in-place (`x == y`).
kernel void fwht_block_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant uint& m_dim [[buffer(2)]],
    constant uint& k_dim [[buffer(3)]],
    constant uint& group_size [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]]
) {
    uint blk = tgid.x;
    uint row = tgid.y;
    uint tg_size = tg_dims.x;
    uint num_blocks = k_dim / group_size;
    if (row >= m_dim || blk >= num_blocks) return;

    threadgroup float buf[1024];

    ulong base = (ulong)row * (ulong)k_dim + (ulong)blk * (ulong)group_size;
    for (uint i = tid; i < group_size; i += tg_size) {
        buf[i] = float(x[base + i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    fwht_shared_inplace(buf, group_size, tid, tg_size);

    float inv_sqrt = rsqrt(float(group_size));
    for (uint i = tid; i < group_size; i += tg_size) {
        y[base + i] = bfloat(buf[i] * inv_sqrt);
    }
}

/// Fused `gelu_approx` + Block-wise Normalized Regular Hadamard Transform (`H_4^{\otimes k}`).
kernel void gelu_fwht_block_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant uint& m_dim [[buffer(2)]],
    constant uint& k_dim [[buffer(3)]],
    constant uint& group_size [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]]
) {
    uint blk = tgid.x;
    uint row = tgid.y;
    uint tg_size = tg_dims.x;
    uint num_blocks = k_dim / group_size;
    if (row >= m_dim || blk >= num_blocks) return;

    threadgroup float buf[1024];
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;

    ulong base = (ulong)row * (ulong)k_dim + (ulong)blk * (ulong)group_size;
    for (uint i = tid; i < group_size; i += tg_size) {
        float v = float(x[base + i]);
        float inner = clamp(SQRT_2_OVER_PI * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
        buf[i] = 0.5f * v * (1.0f + tanh(inner));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    fwht_shared_inplace(buf, group_size, tid, tg_size);

    float inv_sqrt = rsqrt(float(group_size));
    for (uint i = tid; i < group_size; i += tg_size) {
        y[base + i] = bfloat(buf[i] * inv_sqrt);
    }
}

/// Fused RMSNorm + AdaLN modulation + Block-wise Regular Hadamard Transform (`H_4^{\otimes k}`).
kernel void rmsnorm_adaln_fwht_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* scale [[buffer(1)]],
    device const bfloat* shift [[buffer(2)]],
    device bfloat* y_rot [[buffer(3)]],
    device bfloat* y_norm [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant uint& group_size [[buffer(7)]],
    constant uint& per_row_mod [[buffer(8)]],
    constant uint& write_norm [[buffer(9)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device const bfloat* x_row = x + (ulong)row * (ulong)dim;
    device bfloat* yr_row = y_rot + (ulong)row * (ulong)dim;
    device bfloat* yn_row = y_norm + (ulong)row * (ulong)dim;
    ulong mod_base = (per_row_mod != 0u) ? (ulong)row * (ulong)dim : 0ul;
    device const bfloat* sc = scale + mod_base;
    device const bfloat* sh = shift + mod_base;

    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        float v = float(x_row[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    threadgroup float buf[1024];
    if (lane == 0u) sg_sums[sgitg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) sg_sums[0] = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    float inv_sqrt = rsqrt(float(group_size));
    uint num_blocks = dim / group_size;

    for (uint blk = 0u; blk < num_blocks; ++blk) {
        uint base = blk * group_size;
        for (uint i = tid; i < group_size; i += 256u) {
            uint d = base + i;
            float out_v = fma(float(x_row[d]) * inv_rms, 1.0f + float(sc[d]), float(sh[d]));
            bfloat bf_v = bfloat(out_v);
            if (write_norm != 0u) yn_row[d] = bf_v;
            buf[i] = float(bf_v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        fwht_shared_inplace(buf, group_size, tid, 256u);

        for (uint i = tid; i < group_size; i += 256u) {
            yr_row[base + i] = bfloat(buf[i] * inv_sqrt);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/// Pure affine AdaLN modulation WITHOUT normalization: `y[r, d] = x[r, d] * (1.0 + scale[d]) + shift[d]`.
kernel void affine_mod_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* scale [[buffer(1)]],
    device const bfloat* shift [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& num_rows [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint r = gid.y;
    if (d >= dim || r >= num_rows) return;
    ulong idx = (ulong)r * (ulong)dim + (ulong)d;
    y[idx] = bfloat(fma(float(x[idx]), 1.0f + float(scale[d]), float(shift[d])));
}

/// Approximate GELU (tanh approximation matching PyTorch `gelu-approximate`).
kernel void gelu_approx_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float v = float(x[gid]);
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    float inner = clamp(SQRT_2_OVER_PI * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
    y[gid] = bfloat(0.5f * v * (1.0f + tanh(inner)));
}

/// Embedding table lookup with scaling and zero-fill for out-of-range token IDs.
kernel void embed_lookup_bf16(
    device const uint* token_ids [[buffer(0)]],
    device const bfloat* table [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant uint& vocab_size [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    if (d >= dim || t >= seq_len) return;
    uint tok = token_ids[t];
    float v = (tok < vocab_size) ? float(table[(ulong)tok * (ulong)dim + (ulong)d]) * scale : 0.0f;
    out[(ulong)t * (ulong)dim + (ulong)d] = bfloat(v);
}

/// FeatureExtractorV2 scatter: RMSNorms per token, zeros masked rows, scatters to `[seq_len, dim * num_layers]`.
kernel void scatter_layer_rms_bf16(
    device const bfloat* x [[buffer(0)]],
    device const uint* mask [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& num_layers [[buffer(4)]],
    constant uint& layer_idx [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint valid = mask[row];
    device const bfloat* x_row = x + (ulong)row * (ulong)dim;
    ulong out_row_base = (ulong)row * (ulong)dim * (ulong)num_layers;

    if (valid == 0) {
        for (uint d = tid; d < dim; d += 256) {
            out[out_row_base + (ulong)d * (ulong)num_layers + (ulong)layer_idx] = bfloat(0.0f);
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256) {
        float v = float(x_row[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    if (lane == 0) sg_sums[sgitg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = (lane < 8) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0) sg_sums[0] = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (uint d = tid; d < dim; d += 256) {
        float v = float(x_row[d]) * inv_rms;
        out[out_row_base + (ulong)d * (ulong)num_layers + (ulong)layer_idx] = bfloat(v);
    }
}

// ============================================================================
// INT8 Rowwise / ConvRot GEMV & GEMM (Metal 3 portable + Metal 4 NAX)
// Y[M, N] = (X[M, K] @ W_int8[N, K]^T) * scale[N] + bias[N]
// ============================================================================

/// INT8 GEMV (`M == 1`): 4 simdgroups per threadgroup (4 output rows/tg).
/// Grid: `(ceil(N / 4), 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void int8_gemv(
    device const bfloat* x [[buffer(0)]],
    device const char* w [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= n_dim) return;

    device const char* w_row = w + (ulong)row * (ulong)k_dim;
    float acc = 0.0f;

    uint k4 = k_dim / 4;
    bool aligned = ((k_dim & 3u) == 0u) && (((ulong)x & 7ul) == 0ul) && (((ulong)w_row & 3ul) == 0ul);
    if (aligned) {
        for (uint i = lane; i < k4; i += 32) {
            uint base = i * 4;
            bfloat4 xb = *reinterpret_cast<device const bfloat4*>(x + base);
            char4 wb = *reinterpret_cast<device const char4*>(w_row + base);
            acc += dot(float4(xb), float4(wb));
        }
    } else {
        for (uint i = lane; i < k_dim; i += 32) {
            acc = fma(float(x[i]), float(w_row[i]), acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        float val = acc * scale[row];
        if (has_bias != 0) val += float(bias[row]);
        y[row] = bfloat(val);
    }
}

/// Portable Metal 3 tiled INT8 GEMM (`Y[M, N] = (X[M, K] @ W[N, K]^T) * scale[N] + bias[N]`).
/// Uses 32x32 threadgroup tiling with `simdgroup_float8x8` (4 simdgroups -> 4x 16x16 quadrants).
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void int8_gemm_m3(
    device const bfloat* x [[buffer(0)]],
    device const char* w [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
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
    threadgroup float sA[BM * BK];
    threadgroup float sB[BK * BN]; // Transposed tile: sB[k * BN + n]

    uint sg_r = (sgitg >> 1) * 16;
    uint sg_c = (sgitg & 1) * 16;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc[i][j] = simdgroup_float8x8(0.0f);
        }
    }

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        // Load sA[BM, BK] and sB[BK, BN] (from W[BN, BK])
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + c;
            sA[idx] = (gr < m_dim && gk < k_dim)
                ? float(x[(ulong)gr * (ulong)k_dim + (ulong)gk])
                : 0.0f;

            uint gn = col0 + r; // reuse r as local N index, c as local K index
            sB[c * BN + r] = (gn < n_dim && gk < k_dim)
                ? float(w[(ulong)gn * (ulong)k_dim + (ulong)gk])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_r + 0) * BK + kk, BK);
            simdgroup_load(a1, sA + (sg_r + 8) * BK + kk, BK);
            simdgroup_load(b0, sB + kk * BN + (sg_c + 0), BN);
            simdgroup_load(b1, sB + kk * BN + (sg_c + 8), BN);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sC[BM * BN];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], sC + (sg_r + i * 8) * BN + (sg_c + j * 8), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < m_dim && gc < n_dim) {
            float val = sC[idx] * scale[gc];
            if (has_bias != 0) val += float(bias[gc]);
            y[(ulong)gr * (ulong)n_dim + (ulong)gc] = bfloat(val);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX Direct-Device Mixed-Precision INT8-weight GEMM (32x32, dynamic_length K):
/// Hardware NAX tensor-DMA streams 1-byte `int8_t` weights and `bfloat` activations directly
/// from Unified Memory into Apple M5 Neural Accelerators with FP32 accumulation — ZERO
/// threadgroup SRAM, ZERO K-loop barriers, and register-direct `scale` + `bias` epilogue!
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void int8_gemm_nax_32(
    device bfloat* x [[buffer(0)]],
    device int8_t* w [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), dynamic_length_v<int>,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(x, dextents<int, 2>(k_dim, m_dim));
    auto tB = tensor<device int8_t, dextents<int, 2>, tensor_inline>(w, dextents<int, 2>(k_dim, n_dim));
    auto sA = tA.slice(0, int(row0));
    auto sB = tB.slice(0, int(col0));
    auto cT = mm.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    mm.run(sA, sB, cT);

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gc = col0 + uint(coord[0]);
            uint gr = row0 + uint(coord[1]);
            if (gr < m_dim && gc < n_dim) {
                float val = cT[i] * scale[gc];
                if (has_bias != 0) val += float(bias[gc]);
                y[(ulong)gr * (ulong)n_dim + (ulong)gc] = bfloat(val);
            }
        }
    }
}

/// High-throughput Metal 4 NAX Direct-Device Mixed-Precision INT8-weight GEMM (64x64):
/// Streams `bfloat` activations and native `int8_t` weights directly into Apple M5 NAX
/// with ZERO threadgroup memory and ZERO K-loop barriers!
/// Grid: `(ceil(N / 64), ceil(M / 64), 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void int8_gemm_nax_64(
    device bfloat* x [[buffer(0)]],
    device int8_t* w [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64;
    constexpr uint BN = 64;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), dynamic_length_v<int>,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(x, dextents<int, 2>(k_dim, m_dim));
    auto tB = tensor<device int8_t, dextents<int, 2>, tensor_inline>(w, dextents<int, 2>(k_dim, n_dim));
    auto sA = tA.slice(0, int(row0));
    auto sB = tB.slice(0, int(col0));
    auto cT = mm.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    mm.run(sA, sB, cT);

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gc = col0 + uint(coord[0]);
            uint gr = row0 + uint(coord[1]);
            if (gr < m_dim && gc < n_dim) {
                float val = cT[i] * scale[gc];
                if (has_bias != 0) val += float(bias[gc]);
                y[(ulong)gr * (ulong)n_dim + (ulong)gc] = bfloat(val);
            }
        }
    }
}
#endif
