// Native Metal 4 high-bandwidth BF16 GEMV/GEMM + affine Q4/Q8 kernels for Unlimited-SVG (`clade:DES-401`).
//
// Kernels:
//   - `bf16_gemv`:            M == 1 high-bandwidth BF16 matrix-vector product (optional bias)
//   - `bf16_gemm`:            M >= 1 tiled BF16 GEMM (uses Metal 4 NAX matmul2d when available,
//                             with Metal 3.2 simdgroup_matrix fallback; optional bias)
//   - `requantize_bf16_q8`:   Load-time GPU affine 8-bit group-64 quantization
//   - `requantize_bf16_q4`:   Load-time GPU affine 4-bit group-64 quantization
//   - `qmv_affine_8b/4b`:     High-bandwidth S == 1 quantized matvec (Q8/Q4, g=64)
//   - `qmm_affine_8b/4b`:     Batched M >= 1 quantized matmul (Q8/Q4, g=64)

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;

struct DenseParams {
    uint M;
    uint N;
    uint K;
    uint has_bias;
};

struct QuantParams {
    uint M;
    uint N;
    uint K;
    uint G; // group size (64)
};

// ---------------------------------------------------------------------------
// 1. High-bandwidth BF16 GEMV: Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N])
//    Optimized for M == 1..4 (decode / lm_head). 4 rows/simdgroup, 4 simdgroups/TG.
//    Grid: (32, ceil(N / 4), M), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void bf16_gemv(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant DenseParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4;
    uint n0 = gid.y * NR;
    uint m = gid.z;
    if (n0 >= p.N || m >= p.M) {
        return;
    }

    const device bfloat* xm = X + size_t(m) * size_t(p.K);
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    const device bfloat* w_rows[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        w_rows[r] = W + size_t(min(n0 + r, p.N - 1)) * size_t(p.K);
    }

    uint k_vec_end = (p.K / 256) * 256;
    for (uint k = lane * 8; k < k_vec_end; k += 256) {
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xm + k);
        bfloat4 x0 = xp[0];
        bfloat4 x1 = xp[1];
        float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
        float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            const device bfloat4* wp = reinterpret_cast<const device bfloat4*>(w_rows[r] + k);
            bfloat4 w0 = wp[0];
            bfloat4 w1 = wp[1];
            acc[r] = fma(xv0, float(w0.x), fma(xv1, float(w0.y), fma(xv2, float(w0.z),
                     fma(xv3, float(w0.w), fma(xv4, float(w1.x), fma(xv5, float(w1.y),
                     fma(xv6, float(w1.z), fma(xv7, float(w1.w), acc[r]))))))));
        }
    }

    for (uint k = k_vec_end + lane; k < p.K; k += 32) {
        float xv = float(xm[k]);
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            acc[r] = fma(xv, float(w_rows[r][k]), acc[r]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float val = simd_sum(acc[r]);
        uint n = n0 + r;
        if (lane == 0 && n < p.N) {
            if (p.has_bias != 0) {
                val += float(bias[n]);
            }
            Y[size_t(m) * size_t(p.N) + size_t(n)] = bfloat(val);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Direct-Device Metal 4 NAX BF16 GEMM (BM=32/64, BN=32/64, BK=64, zero TG/barriers)
//    with Metal 3.2 simdgroup_float8x8 fallback.
// ---------------------------------------------------------------------------

#if __METAL_VERSION__ >= 400
template <uint BM, uint BN, uint BK>
static inline void usvg_bf16_gemm_nax_impl(
    const device bfloat* X,
    const device bfloat* W,
    const device bfloat* bias,
    device bfloat* Y,
    constant DenseParams& p,
    uint2 tgid
) {
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) {
        return;
    }

    int m_rem = int(min(BM, p.M - row0));
    int n_rem = int(min(BN, p.N - col0));

    using DevBf16T = tensor<device bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16T, DevBf16T, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    device bfloat* x_base = const_cast<device bfloat*>(X) + size_t(row0) * size_t(p.K);
    device bfloat* w_base = const_cast<device bfloat*>(W) + size_t(col0) * size_t(p.K);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        int k_rem = int(min(BK, p.K - k0));
        auto tA = DevBf16T(x_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(p.K)});
        auto tB = DevBf16T(w_base + k0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, int(p.K)});
        mm.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < p.M && gn < p.N) {
                float v = cT[i];
                if (p.has_bias != 0) {
                    v += float(bias[gn]);
                }
                Y[size_t(gm) * size_t(p.N) + size_t(gn)] = bfloat(v);
            }
        }
    }
}

/// Grid: (ceil(N / 64), ceil(M / 64), 1), TG: (128, 1, 1).
kernel void bf16_gemm_nax64(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant DenseParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    usvg_bf16_gemm_nax_impl<64, 64, 64>(X, W, bias, Y, p, tgid);
}
#endif

/// Grid: (ceil(N / 32), ceil(M / 32), 1), TG: (128, 1, 1).
kernel void bf16_gemm(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant DenseParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
#if __METAL_VERSION__ >= 400
    usvg_bf16_gemm_nax_impl<32, 32, 64>(X, W, bias, Y, p, tgid.xy);
#else
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 36;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) {
        return;
    }

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint k = idx % BK;
            uint gr = row0 + r;
            uint gn = col0 + r;
            uint gk = k0 + k;
            sA[r * BK_PAD + k] = (gr < p.M && gk < p.K) ? float(X[size_t(gr) * size_t(p.K) + size_t(gk)]) : 0.0f;
            sB[r * BK_PAD + k] = (gn < p.N && gk < p.K) ? float(W[size_t(gn) * size_t(p.K) + size_t(gk)]) : 0.0f;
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
        uint gm = row0 + r;
        uint gn = col0 + c;
        if (gm < p.M && gn < p.N) {
            float v = sA[idx];
            if (p.has_bias != 0) v += float(bias[gn]);
            Y[size_t(gm) * size_t(p.N) + size_t(gn)] = bfloat(v);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 3. Load-time GPU Affine Quantization (group_size = 64):
//    w_hat = scale * q + bias, q in [0, 2^BITS - 1]
//    Grid: (N_groups, N_rows, 1), Threadgroup: (32, 1, 1) — 1 simdgroup per group of 64.
// ---------------------------------------------------------------------------

struct RequantParams {
    uint rows;
    uint cols; // multiple of 64
};

kernel void requantize_bf16_q8(
    const device bfloat* src [[buffer(0)]],
    device uchar* q_out [[buffer(1)]],
    device bfloat* scales_out [[buffer(2)]],
    device bfloat* biases_out [[buffer(3)]],
    constant RequantParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint g = tgid.x;
    uint r = tgid.y;
    uint n_groups = p.cols / 64;
    if (g >= n_groups || r >= p.rows) {
        return;
    }

    size_t base = size_t(r) * size_t(p.cols) + size_t(g) * 64;
    float v0 = float(src[base + lane * 2]);
    float v1 = float(src[base + lane * 2 + 1]);
    float mn = simd_min(min(v0, v1));
    float mx = simd_max(max(v0, v1));

    float scale = (mx - mn) / 255.0f;
    float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    uchar q0 = uchar(clamp(rint((v0 - mn) * inv_scale), 0.0f, 255.0f));
    uchar q1 = uchar(clamp(rint((v1 - mn) * inv_scale), 0.0f, 255.0f));

    q_out[base + lane * 2] = q0;
    q_out[base + lane * 2 + 1] = q1;
    if (lane == 0) {
        size_t gidx = size_t(r) * size_t(n_groups) + size_t(g);
        scales_out[gidx] = bfloat(scale);
        biases_out[gidx] = bfloat(mn);
    }
}

kernel void requantize_bf16_q4(
    const device bfloat* src [[buffer(0)]],
    device uchar* q_out [[buffer(1)]],
    device bfloat* scales_out [[buffer(2)]],
    device bfloat* biases_out [[buffer(3)]],
    constant RequantParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint g = tgid.x;
    uint r = tgid.y;
    uint n_groups = p.cols / 64;
    if (g >= n_groups || r >= p.rows) {
        return;
    }

    size_t base = size_t(r) * size_t(p.cols) + size_t(g) * 64;
    float v0 = float(src[base + lane * 2]);
    float v1 = float(src[base + lane * 2 + 1]);
    float mn = simd_min(min(v0, v1));
    float mx = simd_max(max(v0, v1));

    float scale = (mx - mn) / 15.0f;
    float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    uchar q0 = uchar(clamp(rint((v0 - mn) * inv_scale), 0.0f, 15.0f));
    uchar q1 = uchar(clamp(rint((v1 - mn) * inv_scale), 0.0f, 15.0f));

    // Pack 2 nibbles into 1 byte (low nibble = even index, high nibble = odd index).
    q_out[size_t(r) * size_t(p.cols / 2) + size_t(g) * 32 + lane] = (q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4);
    if (lane == 0) {
        size_t gidx = size_t(r) * size_t(n_groups) + size_t(g);
        scales_out[gidx] = bfloat(scale);
        biases_out[gidx] = bfloat(mn);
    }
}

// ---------------------------------------------------------------------------
// 4. High-bandwidth Affine Quantized GEMV (Q8 & Q4, G = 64):
//    Y[M, N] = X[M, K] @ dequant(W_q[N, K])^T
//    Grid: (32, ceil(N / 4), M), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void qmv_affine_8b(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W_q [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4;
    uint n0 = gid.y * NR;
    uint m = gid.z;
    if (n0 >= p.N || m >= p.M) {
        return;
    }

    uint n_groups = p.K / 64;
    const device bfloat* xm = X + size_t(m) * size_t(p.K);
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = lane >> 3; g < n_groups; g += 4) {
        uint sub = (lane & 7u) * 8; // 0, 8, ..., 56 inside the 64-element group
        uint k = g * 64 + sub;
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xm + k);
        bfloat4 x0 = xp[0];
        bfloat4 x1 = xp[1];
        float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
        float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
        float xsum = (xv0 + xv1 + xv2 + xv3) + (xv4 + xv5 + xv6 + xv7);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            uint row = min(n0 + r, p.N - 1);
            const device uchar4* wp = reinterpret_cast<const device uchar4*>(W_q + size_t(row) * size_t(p.K) + size_t(k));
            uchar4 a = wp[0];
            uchar4 b = wp[1];
            float dot = fma(xv0, float(a.x), fma(xv1, float(a.y), fma(xv2, float(a.z),
                        fma(xv3, float(a.w), fma(xv4, float(b.x), fma(xv5, float(b.y),
                        fma(xv6, float(b.z), xv7 * float(b.w))))))));
            size_t gidx = size_t(row) * size_t(n_groups) + size_t(g);
            acc[r] = fma(float(scales[gidx]), dot, fma(float(biases[gidx]), xsum, acc[r]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float val = simd_sum(acc[r]);
        uint n = n0 + r;
        if (lane == 0 && n < p.N) {
            Y[size_t(m) * size_t(p.N) + size_t(n)] = bfloat(val);
        }
    }
}

kernel void qmv_affine_4b(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W_q [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4;
    uint n0 = gid.y * NR;
    uint m = gid.z;
    if (n0 >= p.N || m >= p.M) {
        return;
    }

    uint n_groups = p.K / 64;
    uint k_bytes = p.K / 2;
    const device bfloat* xm = X + size_t(m) * size_t(p.K);
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = lane >> 3; g < n_groups; g += 4) {
        uint sub = (lane & 7u) * 8;
        uint k = g * 64 + sub;
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xm + k);
        bfloat4 x0 = xp[0];
        bfloat4 x1 = xp[1];
        float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
        float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
        float xsum = (xv0 + xv1 + xv2 + xv3) + (xv4 + xv5 + xv6 + xv7);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            uint row = min(n0 + r, p.N - 1);
            uint packed = *reinterpret_cast<const device uint*>(W_q + size_t(row) * size_t(k_bytes) + size_t(k >> 1));
            float dot = fma(xv0, float( packed        & 0xFu),
                        fma(xv1, float((packed >>  4) & 0xFu),
                        fma(xv2, float((packed >>  8) & 0xFu),
                        fma(xv3, float((packed >> 12) & 0xFu),
                        fma(xv4, float((packed >> 16) & 0xFu),
                        fma(xv5, float((packed >> 20) & 0xFu),
                        fma(xv6, float((packed >> 24) & 0xFu),
                            xv7 * float((packed >> 28) & 0xFu))))))));
            size_t gidx = size_t(row) * size_t(n_groups) + size_t(g);
            acc[r] = fma(float(scales[gidx]), dot, fma(float(biases[gidx]), xsum, acc[r]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float val = simd_sum(acc[r]);
        uint n = n0 + r;
        if (lane == 0 && n < p.N) {
            Y[size_t(m) * size_t(p.N) + size_t(n)] = bfloat(val);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Tiled Affine Quantized GEMM (Q8 & Q4, G = 64, BM=32, BN=32, BK=64)
//    Dequantizes 32 rows x 64 cols of W_q into TG once per K-group (32x weight reuse!)
//    and multiplies directly against X via Metal 4 NAX (or Metal 3 simdgroup_float8x8).
//    Grid: (ceil(N / 32), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
// ---------------------------------------------------------------------------

template <int BITS>
static inline void usvg_qmm_affine_impl(
    const device bfloat* X,
    const device uchar* W_q,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat* Y,
    constant QuantParams& p,
    uint2 tgid,
    uint sgitg,
    uint lane,
#if __METAL_VERSION__ >= 400
    threadgroup bfloat* sB
#else
    threadgroup float* sA,
    threadgroup float* sB
#endif
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 64;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) {
        return;
    }

    uint tid = sgitg * 32u + lane;
    uint n_groups = p.K / 64u;
    uint k_bytes = (BITS == 8) ? p.K : (p.K >> 1);

#if __METAL_VERSION__ >= 400
    int m_rem = int(min(BM, p.M - row0));
    int n_rem = int(min(BN, p.N - col0));

    using DevBf16T = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16T = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16T, TgBf16T, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    device bfloat* x_base = const_cast<device bfloat*>(X) + size_t(row0) * size_t(p.K);
    auto tB = TgBf16T(sB, dextents<int, 2>(int(BK), n_rem), array<int, 2>{1, int(BK)});

    // 128 threads = 32 rows x 4 chunks of 16 elements (1 chunk per thread -> 2048 elems/K-step!)
    uint r = tid >> 2;          // 0..31
    uint chunk = (tid & 3u) << 4; // 0, 16, 32, 48
    uint gn = col0 + r;

    for (uint g = 0; g < n_groups; ++g) {
        uint k0 = g * BK;
        threadgroup bfloat* dst_b = sB + r * BK + chunk;
        if (gn < p.N) {
            size_t gidx = size_t(gn) * size_t(n_groups) + size_t(g);
            float sc = float(scales[gidx]);
            float zr = float(biases[gidx]);
            if (BITS == 8) {
                const device uchar4* qp = reinterpret_cast<const device uchar4*>(
                    W_q + size_t(gn) * size_t(k_bytes) + size_t(k0 + chunk)
                );
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    uchar4 qv = qp[j];
                    dst_b[j * 4 + 0] = bfloat(fma(float(qv.x), sc, zr));
                    dst_b[j * 4 + 1] = bfloat(fma(float(qv.y), sc, zr));
                    dst_b[j * 4 + 2] = bfloat(fma(float(qv.z), sc, zr));
                    dst_b[j * 4 + 3] = bfloat(fma(float(qv.w), sc, zr));
                }
            } else {
                const device uint* qp = reinterpret_cast<const device uint*>(
                    W_q + size_t(gn) * size_t(k_bytes) + size_t((k0 + chunk) >> 1)
                );
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 2; ++j) {
                    uint pv = qp[j];
                    dst_b[j * 8 + 0] = bfloat(fma(float( pv        & 0xFu), sc, zr));
                    dst_b[j * 8 + 1] = bfloat(fma(float((pv >>  4) & 0xFu), sc, zr));
                    dst_b[j * 8 + 2] = bfloat(fma(float((pv >>  8) & 0xFu), sc, zr));
                    dst_b[j * 8 + 3] = bfloat(fma(float((pv >> 12) & 0xFu), sc, zr));
                    dst_b[j * 8 + 4] = bfloat(fma(float((pv >> 16) & 0xFu), sc, zr));
                    dst_b[j * 8 + 5] = bfloat(fma(float((pv >> 20) & 0xFu), sc, zr));
                    dst_b[j * 8 + 6] = bfloat(fma(float((pv >> 24) & 0xFu), sc, zr));
                    dst_b[j * 8 + 7] = bfloat(fma(float((pv >> 28) & 0xFu), sc, zr));
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 16; ++j) dst_b[j] = bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = DevBf16T(x_base + k0, dextents<int, 2>(int(BK), m_rem), array<int, 2>{1, int(p.K)});
        mm.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn_out = col0 + uint(coord[0]);
            if (gm < p.M && gn_out < p.N) {
                Y[size_t(gm) * size_t(p.N) + size_t(gn_out)] = bfloat(cT[i]);
            }
        }
    }
#else
    constexpr uint BK_STEP = 32;
    constexpr uint BK_PAD = 36;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.K; k0 += BK_STEP) {
        uint g = k0 >> 6;
        for (uint idx = tid; idx < BM * BK_STEP; idx += 128u) {
            uint r = idx / BK_STEP;
            uint k = idx % BK_STEP;
            uint gm = row0 + r;
            uint gn = col0 + r;
            uint gk = k0 + k;
            sA[r * BK_PAD + k] = (gm < p.M) ? float(X[size_t(gm) * size_t(p.K) + size_t(gk)]) : 0.0f;
            float wv = 0.0f;
            if (gn < p.N) {
                size_t gidx = size_t(gn) * size_t(n_groups) + size_t(g);
                float sc = float(scales[gidx]);
                float zr = float(biases[gidx]);
                if (BITS == 8) {
                    wv = fma(float(W_q[size_t(gn) * size_t(k_bytes) + size_t(gk)]), sc, zr);
                } else {
                    uchar pv = W_q[size_t(gn) * size_t(k_bytes) + size_t(gk >> 1)];
                    uint q = ((gk & 1u) == 0u) ? (pv & 0xFu) : (pv >> 4);
                    wv = fma(float(q), sc, zr);
                }
            }
            sB[r * BK_PAD + k] = wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK_STEP; kk += 8) {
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
        uint gm = row0 + r;
        uint gn = col0 + c;
        if (gm < p.M && gn < p.N) {
            Y[size_t(gm) * size_t(p.N) + size_t(gn)] = bfloat(sA[idx]);
        }
    }
#endif
}

kernel void qmm_affine_8b(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W_q [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
#if __METAL_VERSION__ >= 400
    threadgroup bfloat sB[32 * 64];
    usvg_qmm_affine_impl<8>(X, W_q, scales, biases, Y, p, tgid, sgitg, lane, sB);
#else
    threadgroup float sA[32 * 36];
    threadgroup float sB[32 * 36];
    usvg_qmm_affine_impl<8>(X, W_q, scales, biases, Y, p, tgid, sgitg, lane, sA, sB);
#endif
}

kernel void qmm_affine_4b(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W_q [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant QuantParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
#if __METAL_VERSION__ >= 400
    threadgroup bfloat sB[32 * 64];
    usvg_qmm_affine_impl<4>(X, W_q, scales, biases, Y, p, tgid, sgitg, lane, sB);
#else
    threadgroup float sA[32 * 36];
    threadgroup float sB[32 * 36];
    usvg_qmm_affine_impl<4>(X, W_q, scales, biases, Y, p, tgid, sgitg, lane, sA, sB);
#endif
}
