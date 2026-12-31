#include "tensa_bf16_compat.h"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// Dense BF16 GEMV / GEMM (Metal 2.4 & 3.1 simdgroup_matrix + Metal 4 NAX)
// ============================================================================

/// BF16 matrix-vector multiply: y[n] = dot(x[0..K], W[n, 0..K]) + bias[n] (optional).
/// Grid: (ceil(N / 4), 1, 1), Threadgroup: (128, 1, 1) (4 simdgroups = 4 rows/tg).
kernel void bf16_gemv(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* w [[buffer(1)]],
    device const bf16_t* bias [[buffer(2)]],
    device bf16_t* y [[buffer(3)]],
    constant uint& k_dim [[buffer(4)]],
    constant uint& n_dim [[buffer(5)]],
    constant uint& has_bias [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= n_dim) return;

    device const bf16_t* w_row = w + (ulong)row * (ulong)k_dim;
    float acc = 0.0f;

    bool vec_aligned = ((k_dim & 7u) == 0u) &&
        ((((ulong)x | (ulong)w_row) & 7ul) == 0ul);
    if (vec_aligned) {
        uint k8 = k_dim >> 3;
        for (uint i = tiisg; i < k8; i += 32) {
            uint base = i << 3;
            float4 xa = bf16x4_to_f32x4(x + base);
            float4 xb = bf16x4_to_f32x4(x + base + 4);
            float4 wa = bf16x4_to_f32x4(w_row + base);
            float4 wb = bf16x4_to_f32x4(w_row + base + 4);
            acc += dot(xa, wa) + dot(xb, wb);
        }
    } else if (((k_dim & 3u) == 0u) && ((((ulong)x | (ulong)w_row) & 7ul) == 0ul)) {
        uint k4 = k_dim >> 2;
        for (uint i = tiisg; i < k4; i += 32) {
            uint base = i << 2;
            float4 xv = bf16x4_to_f32x4(x + base);
            float4 wv = bf16x4_to_f32x4(w_row + base);
            acc += dot(xv, wv);
        }
    } else {
        for (uint i = tiisg; i < k_dim; i += 32) {
            acc = fma(bf16_to_f32(x[i]), bf16_to_f32(w_row[i]), acc);
        }
    }
    acc = simd_sum(acc);
    if (tiisg == 0) {
        if (has_bias != 0) acc += bf16_to_f32(bias[row]);
        y[row] = f32_to_bf16(acc);
    }
}

/// Register-tiled small-M BF16 GEMV (`2 <= M <= 4`): reads each weight row ONCE across all M
/// input vectors (zero threadgroup memory, zero barriers).
/// Grid: (ceil(N / 8), 1, 1), Threadgroup: (128, 1, 1) (4 simdgroups x 2 rows = 8 rows/tg).
kernel void bf16_gemv_smallm(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* w [[buffer(1)]],
    device const bf16_t* bias [[buffer(2)]],
    device bf16_t* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4 + sgitg) * 2;
    if (row0 >= n_dim) return;
    uint r0 = row0;
    uint r1 = min(row0 + 1, n_dim - 1);

    device const bf16_t* w0_row = w + (ulong)r0 * (ulong)k_dim;
    device const bf16_t* w1_row = w + (ulong)r1 * (ulong)k_dim;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    bool vec_aligned = ((k_dim & 7u) == 0u) &&
        ((((ulong)x | (ulong)w0_row | (ulong)w1_row) & 7ul) == 0ul);
    if (vec_aligned) {
        uint k8 = k_dim >> 3;
        for (uint i = tiisg; i < k8; i += 32) {
            uint base = i << 3;
            float4 w0a = bf16x4_to_f32x4(w0_row + base);
            float4 w0b = bf16x4_to_f32x4(w0_row + base + 4);
            float4 w1a = bf16x4_to_f32x4(w1_row + base);
            float4 w1b = bf16x4_to_f32x4(w1_row + base + 4);
            for (uint m = 0; m < m_dim; ++m) {
                device const bf16_t* xm = x + (ulong)m * (ulong)k_dim + base;
                float4 xa = bf16x4_to_f32x4(xm);
                float4 xb = bf16x4_to_f32x4(xm + 4);
                acc0[m] += dot(xa, w0a) + dot(xb, w0b);
                acc1[m] += dot(xa, w1a) + dot(xb, w1b);
            }
        }
    } else {
        for (uint i = tiisg; i < k_dim; i += 32) {
            float w0v = bf16_to_f32(w0_row[i]);
            float w1v = bf16_to_f32(w1_row[i]);
            for (uint m = 0; m < m_dim; ++m) {
                float xv = bf16_to_f32(x[(ulong)m * (ulong)k_dim + i]);
                acc0[m] = fma(xv, w0v, acc0[m]);
                acc1[m] = fma(xv, w1v, acc1[m]);
            }
        }
    }

    for (uint m = 0; m < m_dim; ++m) {
        float s0 = simd_sum(acc0[m]);
        float s1 = simd_sum(acc1[m]);
        if (tiisg == 0) {
            if (has_bias != 0) {
                s0 += bf16_to_f32(bias[r0]);
                s1 += bf16_to_f32(bias[r1]);
            }
            ulong y_base = (ulong)m * (ulong)n_dim;
            y[y_base + row0] = f32_to_bf16(s0);
            if (row0 + 1 < n_dim) y[y_base + row0 + 1] = f32_to_bf16(s1);
        }
    }
}

/// Portable tiled BF16 GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]`) parameterized by
/// output tile `(BM = SM * 16, BN = SN * 16)` across 4 simdgroups (`2x2`, 128 threads/tg).
/// - Metal 3.1+ (macOS 14+, M1–M5): stages native `bfloat` in threadgroup memory (half the
///   shared-memory footprint and zero BF16->FP32 conversion on load) and uses hardware
///   `simdgroup_bfloat8x8` inputs with FP32 `simdgroup_float8x8` accumulators.
/// - Metal 2.4 / 3.0 (macOS 12–13, M1–M2): stages FP32 in threadgroup memory with
///   `simdgroup_float8x8` inputs and FP32 accumulators.
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
constexpr constant uint BF16_GEMM_BK_PAD = 40;
typedef bfloat4 bf16_tg_vec_t;
#else
constexpr constant uint BF16_GEMM_BK_PAD = 36;
typedef float4 bf16_tg_vec_t;
#endif

template <uint SM, uint SN>
static inline void bf16_gemm_tiled_impl(
    device const bf16_t* x,
    device const bf16_t* w,
    device const bf16_t* bias,
    device bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint2 tgid,
    uint sgitg,
    uint lane,
    threadgroup bf16_tg_vec_t* sA_v4,
    threadgroup bf16_tg_vec_t* sB_v4
) {
    constexpr uint BM = SM * 16;
    constexpr uint BN = SN * 16;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = BF16_GEMM_BK_PAD;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32 + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    simdgroup_float8x8 acc[SM][SN];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < SM; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < SN; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    bool x_aligned = ((k_dim & 3u) == 0u) && ((((ulong)x) & 7ul) == 0ul);
    bool w_aligned = ((k_dim & 3u) == 0u) && ((((ulong)w) & 7ul) == 0ul);

    // 128 threads loading BK=32 in 4-element chunks: 8 threads/row -> 16 rows per step.
    uint r_base = tid >> 3;
    uint c_off = (tid & 7u) << 2;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
    threadgroup bfloat* sA = reinterpret_cast<threadgroup bfloat*>(sA_v4);
    threadgroup bfloat* sB = reinterpret_cast<threadgroup bfloat*>(sB_v4);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        bool full_k = (k0 + BK <= k_dim);
        #pragma clang loop unroll(full)
        for (uint step = 0; step < BM; step += 16) {
            uint r = r_base + step;
            uint gr = row0 + r;
            threadgroup bfloat* dst_a = sA + r * BK_PAD + c_off;
            if (gr < m_dim) {
                device const bfloat* xp = x + ulong(gr) * ulong(k_dim) + ulong(k0 + c_off);
                if (full_k && x_aligned) {
                    *reinterpret_cast<threadgroup bfloat4*>(dst_a) =
                        *reinterpret_cast<device const bfloat4*>(xp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c_off + i;
                        dst_a[i] = (gk < k_dim) ? xp[i] : bfloat(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup bfloat4*>(dst_a) = bfloat4(bfloat(0.0f));
            }
        }
        #pragma clang loop unroll(full)
        for (uint step = 0; step < BN; step += 16) {
            uint r = r_base + step;
            uint gc = col0 + r;
            threadgroup bfloat* dst_b = sB + r * BK_PAD + c_off;
            if (gc < n_dim) {
                device const bfloat* wp = w + ulong(gc) * ulong(k_dim) + ulong(k0 + c_off);
                if (full_k && w_aligned) {
                    *reinterpret_cast<threadgroup bfloat4*>(dst_b) =
                        *reinterpret_cast<device const bfloat4*>(wp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c_off + i;
                        dst_b[i] = (gk < k_dim) ? wp[i] : bfloat(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup bfloat4*>(dst_b) = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_bfloat8x8 a[SM];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < SM; ++i) {
                simdgroup_load(a[i], sA + (sg_m * (SM * 8) + i * 8) * BK_PAD + kk, BK_PAD);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < SN; ++j) {
                simdgroup_bfloat8x8 bj;
                simdgroup_load(
                    bj,
                    sB + (sg_n * (SN * 8) + j * 8) * BK_PAD + kk,
                    BK_PAD,
                    ulong2(0, 0),
                    true
                );
                #pragma clang loop unroll(full)
                for (uint i = 0; i < SM; ++i) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], bj, acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse `sB_v4` (8-byte aligned, >= 32 * 40 * 2 = 2560 B >= 4 * 64 * 4 = 1024 B) as
    // per-simdgroup 8x8 FP32 staging buffer (zero cross-simdgroup barriers in epilogue).
    threadgroup float* my_tile = reinterpret_cast<threadgroup float*>(sB_v4) + sgitg * 64;
#else
    threadgroup float* sA = reinterpret_cast<threadgroup float*>(sA_v4);
    threadgroup float* sB = reinterpret_cast<threadgroup float*>(sB_v4);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        bool full_k = (k0 + BK <= k_dim);
        #pragma clang loop unroll(full)
        for (uint step = 0; step < BM; step += 16) {
            uint r = r_base + step;
            uint gr = row0 + r;
            threadgroup float* dst_a = sA + r * BK_PAD + c_off;
            if (gr < m_dim) {
                device const bf16_t* xp = x + ulong(gr) * ulong(k_dim) + ulong(k0 + c_off);
                if (full_k && x_aligned) {
                    *reinterpret_cast<threadgroup float4*>(dst_a) = bf16x4_to_f32x4(xp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c_off + i;
                        dst_a[i] = (gk < k_dim) ? bf16_to_f32(xp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
            }
        }
        #pragma clang loop unroll(full)
        for (uint step = 0; step < BN; step += 16) {
            uint r = r_base + step;
            uint gc = col0 + r;
            threadgroup float* dst_b = sB + r * BK_PAD + c_off;
            if (gc < n_dim) {
                device const bf16_t* wp = w + ulong(gc) * ulong(k_dim) + ulong(k0 + c_off);
                if (full_k && w_aligned) {
                    *reinterpret_cast<threadgroup float4*>(dst_b) = bf16x4_to_f32x4(wp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c_off + i;
                        dst_b[i] = (gk < k_dim) ? bf16_to_f32(wp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_b) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[SM];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < SM; ++i) {
                simdgroup_load(a[i], sA + (sg_m * (SM * 8) + i * 8) * BK_PAD + kk, BK_PAD);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < SN; ++j) {
                simdgroup_float8x8 bj;
                simdgroup_load(
                    bj,
                    sB + (sg_n * (SN * 8) + j * 8) * BK_PAD + kk,
                    BK_PAD,
                    ulong2(0, 0),
                    true
                );
                #pragma clang loop unroll(full)
                for (uint i = 0; i < SM; ++i) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], bj, acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* my_tile = sB + sgitg * 64;
#endif

    #pragma clang loop unroll(full)
    for (uint i = 0; i < SM; ++i) {
        uint br = row0 + sg_m * (SM * 8) + i * 8;
        if (br >= m_dim) continue;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < SN; ++j) {
            uint bc = col0 + sg_n * (SN * 8) + j * 8;
            if (bc >= n_dim) continue;
            simdgroup_store(acc[i][j], my_tile, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint e = lane; e < 64; e += 32) {
                uint gr = br + (e >> 3);
                uint gc = bc + (e & 7u);
                if (gr < m_dim && gc < n_dim) {
                    float v = my_tile[e];
                    if (has_bias != 0) v += bf16_to_f32(bias[gc]);
                    y[ulong(gr) * ulong(n_dim) + ulong(gc)] = f32_to_bf16(v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/// Hardware-accelerated portable BF16 GEMM (`32x32x32` tile).
/// Grid: (ceil(N / 32), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* w [[buffer(1)]],
    device const bf16_t* bias [[buffer(2)]],
    device bf16_t* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bf16_tg_vec_t sA_v4[32 * (BF16_GEMM_BK_PAD / 4)];
    threadgroup bf16_tg_vec_t sB_v4[32 * (BF16_GEMM_BK_PAD / 4)];
    bf16_gemm_tiled_impl<2, 2>(
        x, w, bias, y, m_dim, k_dim, n_dim, has_bias, tgid, sgitg, lane, sA_v4, sB_v4
    );
}

/// Hardware-accelerated portable BF16 GEMM (`32x64x32` tile, medium-M prefill on M1–M4).
/// Grid: (ceil(N / 64), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm_bm32_bn64(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* w [[buffer(1)]],
    device const bf16_t* bias [[buffer(2)]],
    device bf16_t* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bf16_tg_vec_t sA_v4[32 * (BF16_GEMM_BK_PAD / 4)];
    threadgroup bf16_tg_vec_t sB_v4[64 * (BF16_GEMM_BK_PAD / 4)];
    bf16_gemm_tiled_impl<2, 4>(
        x, w, bias, y, m_dim, k_dim, n_dim, has_bias, tgid, sgitg, lane, sA_v4, sB_v4
    );
}

/// Hardware-accelerated portable BF16 GEMM (`64x64x32` tile, large-M prefill on M1–M4).
/// Grid: (ceil(N / 64), ceil(M / 64), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm_bm64(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* w [[buffer(1)]],
    device const bf16_t* bias [[buffer(2)]],
    device bf16_t* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bf16_tg_vec_t sA_v4[64 * (BF16_GEMM_BK_PAD / 4)];
    threadgroup bf16_tg_vec_t sB_v4[64 * (BF16_GEMM_BK_PAD / 4)];
    bf16_gemm_tiled_impl<4, 4>(
        x, w, bias, y, m_dim, k_dim, n_dim, has_bias, tgid, sgitg, lane, sA_v4, sB_v4
    );
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Direct-device Metal 4 NAX BF16 GEMM (`Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]`) with zero
/// threadgroup staging and zero barriers inside the K-reduction loop.
template <uint BM, uint BN, uint BK>
static inline void bf16_gemm_nax_direct_impl(
    device const bfloat* x,
    device const bfloat* w,
    device const bfloat* bias,
    device bfloat* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint2 tgid
) {
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    int m_rem = int(min(BM, m_dim - row0));
    int n_rem = int(min(BN, n_dim - col0));

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, // transpose_left
        true,  // transpose_right: W is [N, K] row-major
        true,  // relaxed_precision for full-rate M5 NAX throughput
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    device bfloat* x_base = const_cast<device bfloat*>(x) + size_t(row0) * size_t(k_dim);
    device bfloat* w_base = const_cast<device bfloat*>(w) + size_t(col0) * size_t(k_dim);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        int k_rem = int(min(BK, k_dim - k0));
        auto tA = DevBf16Tensor(x_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(k_dim)});
        auto tB = DevBf16Tensor(w_base + k0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, int(k_dim)});
        mm.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < m_dim && gn < n_dim) {
                float v = cT[i];
                if (has_bias != 0) {
                    v += float(bias[gn]);
                }
                y[size_t(gm) * size_t(n_dim) + size_t(gn)] = bfloat(v);
            }
        }
    }
}

/// 4-way intra-threadgroup Split-K direct-device Metal 4 NAX BF16 GEMM for small-M / narrow-N
/// projections (`execution_simdgroup` per K-slice, zero K-loop barriers, 1 final reduction).
template <uint BM, uint BN, uint BK>
static inline void bf16_gemm_nax_splitk_impl(
    device const bfloat* x,
    device const bfloat* w,
    device const bfloat* bias,
    device bfloat* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint2 tgid,
    uint sgitg,
    uint lane,
    threadgroup float* partial
) {
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    int m_rem = int(min(BM, m_dim - row0));
    int n_rem = int(min(BN, n_dim - col0));

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false,
        true,
        true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    device bfloat* x_base = const_cast<device bfloat*>(x) + size_t(row0) * size_t(k_dim);
    device bfloat* w_base = const_cast<device bfloat*>(w) + size_t(col0) * size_t(k_dim);

    for (uint k0 = sgitg * BK; k0 < k_dim; k0 += 4u * BK) {
        int k_rem = int(min(BK, k_dim - k0));
        auto tA = DevBf16Tensor(x_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(k_dim)});
        auto tB = DevBf16Tensor(w_base + k0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, int(k_dim)});
        mm.run(tA, tB, cT);
    }

    constexpr uint TILE = BM * BN;
    uint sg_off = sgitg * TILE;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            partial[sg_off + uint(coord[1]) * BN + uint(coord[0])] = cT[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tid = sgitg * 32u + lane;
    for (uint idx = tid; idx < TILE; idx += 128u) {
        uint lm = idx / BN;
        uint ln = idx % BN;
        uint gm = row0 + lm;
        uint gn = col0 + ln;
        if (gm < m_dim && gn < n_dim) {
            float v = partial[idx]
                    + partial[TILE + idx]
                    + partial[2u * TILE + idx]
                    + partial[3u * TILE + idx];
            if (has_bias != 0) {
                v += float(bias[gn]);
            }
            y[size_t(gm) * size_t(n_dim) + size_t(gn)] = bfloat(v);
        }
    }
}

/// Medium-M (`33 <= M <= 48`) 4-way Split-K Metal 4 NAX BF16 GEMM (`48x16x64` per TG, 12 KB SRAM).
/// Eliminates the 28% dead-row waste of `BM=64` for `M=46` (GroovaMusic CFG DiT) while launching
/// `ceil(N / 16)` threadgroups with zero K-loop barriers.
kernel void bf16_gemm_nax_splitk_bm48(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float partial[4 * 48 * 16];
    bf16_gemm_nax_splitk_impl<48, 16, 64>(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, tgid, sgitg, lane, partial);
}

/// Medium-M (`33 <= M <= 48`) Metal 4 NAX BF16 GEMM (`48x64x64` direct device tensors, zero barriers).
kernel void bf16_gemm_nax_bm48(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    bf16_gemm_nax_direct_impl<48, 64, 64>(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, tgid);
}

/// Medium-M / Narrow-N 4-way Split-K Metal 4 NAX BF16 GEMM (64x16x64 per TG).
/// Keeps all `33 <= M <= 64` rows in ONE tile-row (single W read!) while launching `ceil(N / 16)`
/// threadgroups to saturate all GPU cores on narrow-N projections (`o_proj`, `down_proj`).
/// Grid: (ceil(N / 16), ceil(M / 64), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm_nax_splitk_bm64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float partial[4 * 64 * 16];
    bf16_gemm_nax_splitk_impl<64, 16, 64>(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, tgid, sgitg, lane, partial);
}

/// Very-Large-M Metal 4 NAX BF16 GEMM (64x64x64 direct device tensors, zero barriers).
/// Doubles weight reuse vs 32x64 for large-M DiT / Encoder / Prefill workloads (`M >= 64`).
/// Grid: (ceil(N / 64), ceil(M / 64), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm_nax_bm64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    bf16_gemm_nax_direct_impl<64, 64, 64>(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, tgid);
}

/// Large-M Metal 4 NAX BF16 GEMM (32x64x64 direct device tensors, zero barriers).
/// Grid: (ceil(N / 64), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm_nax(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    bf16_gemm_nax_direct_impl<32, 64, 64>(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, tgid);
}

/// Medium-M / Medium-N Metal 4 NAX BF16 GEMM (32x32x64 direct device tensors, zero barriers).
/// Ideal when `17 <= M <= 32` so all rows fit in ONE tile-row and W is read exactly once!
/// Grid: (ceil(N / 32), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm_nax_bm32_bn32(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    bf16_gemm_nax_direct_impl<32, 32, 64>(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, tgid);
}

/// Medium-M / Narrow-N 4-way Split-K Metal 4 NAX BF16 GEMM (32x16x64 per TG).
/// Keeps all M <= 32 rows in ONE tile-row (single W read!) while saturating GPU cores for narrow N.
/// Grid: (ceil(N / 16), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm_nax_splitk_bm32(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float partial[4 * 32 * 16];
    bf16_gemm_nax_splitk_impl<32, 16, 64>(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, tgid, sgitg, lane, partial);
}

/// Small-M Metal 4 NAX BF16 GEMM (16x64x64 direct device tensors, zero barriers).
/// Grid: (ceil(N / 64), ceil(M / 16), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm_nax_bm16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    bf16_gemm_nax_direct_impl<16, 64, 64>(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, tgid);
}

/// Small-M / Narrow-N 4-way Split-K Metal 4 NAX BF16 GEMM (16x16x64 per TG).
/// Grid: (ceil(N / 16), ceil(M / 16), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm_nax_splitk_bm16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float partial[4 * 16 * 16];
    bf16_gemm_nax_splitk_impl<16, 16, 64>(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, tgid, sgitg, lane, partial);
}

/// Tiny-M 4-way Split-K Metal 4 NAX BF16 GEMM (8x16x64 per TG, e.g. LocEnc M=5, MTP M=7..8).
/// Grid: (ceil(N / 16), ceil(M / 8), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm_nax_splitk_bm8(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float partial[4 * 8 * 16];
    bf16_gemm_nax_splitk_impl<8, 16, 64>(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, tgid, sgitg, lane, partial);
}

/// Tiny-M 4-way Split-K Metal 4 NAX BF16 GEMM writing full FP32 output (8x16x64 per TG).
/// Gives single-pass NAX bandwidth on `M=5..8` LM Head (922 MB read ONCE) with ZERO BF16
/// logit truncation error.
/// Grid: (ceil(N / 16), ceil(M / 8), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm_nax_splitk_bm8_f32(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& m_dim [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 8, BN = 16, BK = 64, TILE = BM * BN;
    threadgroup float partial[4 * TILE];

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    int m_rem = int(min(BM, m_dim - row0));
    int n_rem = int(min(BN, n_dim - col0));

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false,
        true,
        true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    device bfloat* x_base = const_cast<device bfloat*>(x) + size_t(row0) * size_t(k_dim);
    device bfloat* w_base = const_cast<device bfloat*>(w) + size_t(col0) * size_t(k_dim);

    for (uint k0 = sgitg * BK; k0 < k_dim; k0 += 4u * BK) {
        int k_rem = int(min(BK, k_dim - k0));
        auto tA = DevBf16Tensor(x_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(k_dim)});
        auto tB = DevBf16Tensor(w_base + k0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, int(k_dim)});
        mm.run(tA, tB, cT);
    }

    uint sg_off = sgitg * TILE;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            partial[sg_off + uint(coord[1]) * BN + uint(coord[0])] = cT[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tid = sgitg * 32u + lane;
    for (uint idx = tid; idx < TILE; idx += 128u) {
        uint lm = idx / BN;
        uint ln = idx % BN;
        uint gm = row0 + lm;
        uint gn = col0 + ln;
        if (gm < m_dim && gn < n_dim) {
            float v = partial[idx]
                    + partial[TILE + idx]
                    + partial[2u * TILE + idx]
                    + partial[3u * TILE + idx];
            if (has_bias != 0) {
                v += float(bias[gn]);
            }
            y[size_t(gm) * size_t(n_dim) + size_t(gn)] = v;
        }
    }
}
#endif

// ============================================================================
// MLX Affine Quantized QMV / QMM (4-, 5-, 6- and 8-bit, group_size in {32, 64, 128})
// ============================================================================

/// M == 1 8-bit MLX affine quantized matvec: y[n] = dot(x, dequant(W[n])) + bias[n].
/// 4 rows/simdgroup (`NR = 4`, 16 rows/TG) reading `x` once, parallel-across-groups.
/// Grid: (ceil(N / 16), 1, 1), Threadgroup: (128, 1, 1).
kernel void qmv_affine_8b(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device const bf16_t* bias [[buffer(4)]],
    device bf16_t* y [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4 + sgitg) * 4;
    if (row0 >= n_dim) return;

    uint num_groups = k_dim / group_size;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    uint r0 = row0;
    uint r1 = min(row0 + 1, n_dim - 1);
    uint r2 = min(row0 + 2, n_dim - 1);
    uint r3 = min(row0 + 3, n_dim - 1);

    device const uchar* w0_row = wq + (ulong)r0 * (ulong)k_dim;
    device const uchar* w1_row = wq + (ulong)r1 * (ulong)k_dim;
    device const uchar* w2_row = wq + (ulong)r2 * (ulong)k_dim;
    device const uchar* w3_row = wq + (ulong)r3 * (ulong)k_dim;

    device const bf16_t* s0_row = scales + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* s1_row = scales + (ulong)r1 * (ulong)num_groups;
    device const bf16_t* s2_row = scales + (ulong)r2 * (ulong)num_groups;
    device const bf16_t* s3_row = scales + (ulong)r3 * (ulong)num_groups;

    device const bf16_t* z0_row = zeros + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* z1_row = zeros + (ulong)r1 * (ulong)num_groups;
    device const bf16_t* z2_row = zeros + (ulong)r2 * (ulong)num_groups;
    device const bf16_t* z3_row = zeros + (ulong)r3 * (ulong)num_groups;

    // Parallel-across-groups fast path (100% active lanes, 8 elements/lane, 4 rows/simdgroup).
    // For group_size == 64: 8 lanes/group => 4 groups/step across 32 lanes (zero idle lanes!).
    // For group_size == 32: 4 lanes/group => 8 groups/step across 32 lanes.
    // For group_size == 128: 16 lanes/group => 2 groups/step across 32 lanes.
    bool ptrs_aligned = ((((ulong)x) & 7ul) == 0ul) && ((((ulong)wq) & 3ul) == 0ul);
    if (ptrs_aligned && (group_size == 64u || group_size == 32u || group_size == 128u)) {
        uint lanes_per_grp = group_size >> 3;
        uint grps_per_step = 32u / lanes_per_grp;
        uint g_sub = tiisg / lanes_per_grp;
        uint l_off = (tiisg & (lanes_per_grp - 1u)) << 3;
        for (uint g = g_sub; g < num_groups; g += grps_per_step) {
            float sc0 = bf16_to_f32(s0_row[g]), zr0 = bf16_to_f32(z0_row[g]);
            float sc1 = bf16_to_f32(s1_row[g]), zr1 = bf16_to_f32(z1_row[g]);
            float sc2 = bf16_to_f32(s2_row[g]), zr2 = bf16_to_f32(z2_row[g]);
            float sc3 = bf16_to_f32(s3_row[g]), zr3 = bf16_to_f32(z3_row[g]);
            uint idx = g * group_size + l_off;
            float4 xa = bf16x4_to_f32x4(x + idx);
            float4 xb = bf16x4_to_f32x4(x + idx + 4u);
            float xsum = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
            uchar4 q0a = *reinterpret_cast<device const uchar4*>(w0_row + idx);
            uchar4 q0b = *reinterpret_cast<device const uchar4*>(w0_row + idx + 4u);
            uchar4 q1a = *reinterpret_cast<device const uchar4*>(w1_row + idx);
            uchar4 q1b = *reinterpret_cast<device const uchar4*>(w1_row + idx + 4u);
            uchar4 q2a = *reinterpret_cast<device const uchar4*>(w2_row + idx);
            uchar4 q2b = *reinterpret_cast<device const uchar4*>(w2_row + idx + 4u);
            uchar4 q3a = *reinterpret_cast<device const uchar4*>(w3_row + idx);
            uchar4 q3b = *reinterpret_cast<device const uchar4*>(w3_row + idx + 4u);
            acc0 = fma(dot(xa, float4(q0a)) + dot(xb, float4(q0b)), sc0, fma(xsum, zr0, acc0));
            acc1 = fma(dot(xa, float4(q1a)) + dot(xb, float4(q1b)), sc1, fma(xsum, zr1, acc1));
            acc2 = fma(dot(xa, float4(q2a)) + dot(xb, float4(q2b)), sc2, fma(xsum, zr2, acc2));
            acc3 = fma(dot(xa, float4(q3a)) + dot(xb, float4(q3b)), sc3, fma(xsum, zr3, acc3));
        }
    } else {
        for (uint g = 0; g < num_groups; ++g) {
            float sc0 = bf16_to_f32(s0_row[g]), zr0 = bf16_to_f32(z0_row[g]);
            float sc1 = bf16_to_f32(s1_row[g]), zr1 = bf16_to_f32(z1_row[g]);
            float sc2 = bf16_to_f32(s2_row[g]), zr2 = bf16_to_f32(z2_row[g]);
            float sc3 = bf16_to_f32(s3_row[g]), zr3 = bf16_to_f32(z3_row[g]);
            uint k0 = g * group_size;
            for (uint kk = tiisg; kk < group_size; kk += 32) {
                uint idx = k0 + kk;
                float xv = bf16_to_f32(x[idx]);
                acc0 = fma(xv, fma(float(w0_row[idx]), sc0, zr0), acc0);
                acc1 = fma(xv, fma(float(w1_row[idx]), sc1, zr1), acc1);
                acc2 = fma(xv, fma(float(w2_row[idx]), sc2, zr2), acc2);
                acc3 = fma(xv, fma(float(w3_row[idx]), sc3, zr3), acc3);
            }
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (tiisg == 0) {
        if (has_bias != 0) {
            acc0 += bf16_to_f32(bias[r0]);
            acc1 += bf16_to_f32(bias[r1]);
            acc2 += bf16_to_f32(bias[r2]);
            acc3 += bf16_to_f32(bias[r3]);
        }
        y[row0] = f32_to_bf16(acc0);
        if (row0 + 1 < n_dim) y[row0 + 1] = f32_to_bf16(acc1);
        if (row0 + 2 < n_dim) y[row0 + 2] = f32_to_bf16(acc2);
        if (row0 + 3 < n_dim) y[row0 + 3] = f32_to_bf16(acc3);
    }
}

/// 2-way ILP dot-product of 8 packed 4-bit nibbles in one `uint` against `(xa, xb)`.
inline float tensa_q4_dot8_ilp(uint packed, float4 xa, float4 xb) {
    float d0 = fma(float((packed      ) & 0xFu), xa.x,
               fma(float((packed >>  8) & 0xFu), xa.z,
               fma(float((packed >> 16) & 0xFu), xb.x,
                   float((packed >> 24) & 0xFu) * xb.z)));
    float d1 = fma(float((packed >>  4) & 0xFu), xa.y,
               fma(float((packed >> 12) & 0xFu), xa.w,
               fma(float((packed >> 20) & 0xFu), xb.y,
                   float((packed >> 28) & 0xFu) * xb.w)));
    return d0 + d1;
}

inline float4 tensa_tg_bf16x4_to_f32x4(const threadgroup bf16_t* p) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
    return float4(*reinterpret_cast<const threadgroup bfloat4*>(p));
#else
    return float4(bf16_to_f32(p[0]), bf16_to_f32(p[1]), bf16_to_f32(p[2]), bf16_to_f32(p[3]));
#endif
}

/// M == 1 4-bit MLX affine quantized matvec: y[n] = dot(x, dequant(W[n])) + bias[n].
/// 4 rows/simdgroup (`NR = 4`, 16 rows/TG), zero TG SRAM for maximum Apple Silicon occupancy,
/// 128-bit `uint4` (32-nibble) coalesced weight loads, and 2-way ILP FMA.
/// Grid: (ceil(N / 16), 1, 1), Threadgroup: (128, 1, 1).
kernel void qmv_affine_4b(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device const bf16_t* bias [[buffer(4)]],
    device bf16_t* y [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4u + sgitg) * 4u;
    if (row0 >= n_dim) return;

    uint g_shift = ctz(group_size);
    uint num_groups = k_dim >> g_shift;
    uint packed_cols = k_dim >> 1;

    uint r0 = row0;
    uint r1 = min(row0 + 1u, n_dim - 1u);
    uint r2 = min(row0 + 2u, n_dim - 1u);
    uint r3 = min(row0 + 3u, n_dim - 1u);

    device const uchar* w0_row = wq + (ulong)r0 * (ulong)packed_cols;
    device const uchar* w1_row = wq + (ulong)r1 * (ulong)packed_cols;
    device const uchar* w2_row = wq + (ulong)r2 * (ulong)packed_cols;
    device const uchar* w3_row = wq + (ulong)r3 * (ulong)packed_cols;

    device const bf16_t* s0_row = scales + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* s1_row = scales + (ulong)r1 * (ulong)num_groups;
    device const bf16_t* s2_row = scales + (ulong)r2 * (ulong)num_groups;
    device const bf16_t* s3_row = scales + (ulong)r3 * (ulong)num_groups;

    device const bf16_t* z0_row = zeros + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* z1_row = zeros + (ulong)r1 * (ulong)num_groups;
    device const bf16_t* z2_row = zeros + (ulong)r2 * (ulong)num_groups;
    device const bf16_t* z3_row = zeros + (ulong)r3 * (ulong)num_groups;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    // 128-bit (`uint4` = 32 nibbles/lane, 1024 K/iter) two-half fast path for group_size >= 64:
    // halves scale/zero loads & loop steps with zero TG SRAM and zero register spill.
    if (group_size >= 64u && k_dim >= 512u && (k_dim & 31u) == 0u
        && (((ulong)wq & 15ul) == 0ul) && ((((ulong)x) & 7ul) == 0ul)) {
        for (uint k_base = 0u; k_base < k_dim; k_base += 1024u) {
            uint k_idx = k_base + (tiisg << 5);
            if (k_idx < k_dim) {
                uint p_idx = k_idx >> 1;
                uint g = k_idx >> g_shift;

                uint4 p0 = *reinterpret_cast<device const uint4*>(w0_row + p_idx);
                uint4 p1 = *reinterpret_cast<device const uint4*>(w1_row + p_idx);
                uint4 p2 = *reinterpret_cast<device const uint4*>(w2_row + p_idx);
                uint4 p3 = *reinterpret_cast<device const uint4*>(w3_row + p_idx);

                float4 x0 = bf16x4_to_f32x4(x + k_idx);
                float4 x1 = bf16x4_to_f32x4(x + k_idx + 4u);
                float4 x2 = bf16x4_to_f32x4(x + k_idx + 8u);
                float4 x3 = bf16x4_to_f32x4(x + k_idx + 12u);
                float xsum = ((x0.x + x0.y) + (x0.z + x0.w))
                           + ((x1.x + x1.y) + (x1.z + x1.w))
                           + ((x2.x + x2.y) + (x2.z + x2.w))
                           + ((x3.x + x3.y) + (x3.z + x3.w));
                float d0 = tensa_q4_dot8_ilp(p0.x, x0, x1) + tensa_q4_dot8_ilp(p0.y, x2, x3);
                float d1 = tensa_q4_dot8_ilp(p1.x, x0, x1) + tensa_q4_dot8_ilp(p1.y, x2, x3);
                float d2 = tensa_q4_dot8_ilp(p2.x, x0, x1) + tensa_q4_dot8_ilp(p2.y, x2, x3);
                float d3 = tensa_q4_dot8_ilp(p3.x, x0, x1) + tensa_q4_dot8_ilp(p3.y, x2, x3);

                x0 = bf16x4_to_f32x4(x + k_idx + 16u);
                x1 = bf16x4_to_f32x4(x + k_idx + 20u);
                x2 = bf16x4_to_f32x4(x + k_idx + 24u);
                x3 = bf16x4_to_f32x4(x + k_idx + 28u);
                xsum += ((x0.x + x0.y) + (x0.z + x0.w))
                      + ((x1.x + x1.y) + (x1.z + x1.w))
                      + ((x2.x + x2.y) + (x2.z + x2.w))
                      + ((x3.x + x3.y) + (x3.z + x3.w));
                d0 += tensa_q4_dot8_ilp(p0.z, x0, x1) + tensa_q4_dot8_ilp(p0.w, x2, x3);
                d1 += tensa_q4_dot8_ilp(p1.z, x0, x1) + tensa_q4_dot8_ilp(p1.w, x2, x3);
                d2 += tensa_q4_dot8_ilp(p2.z, x0, x1) + tensa_q4_dot8_ilp(p2.w, x2, x3);
                d3 += tensa_q4_dot8_ilp(p3.z, x0, x1) + tensa_q4_dot8_ilp(p3.w, x2, x3);

                acc0 = fma(d0, bf16_to_f32(s0_row[g]), fma(xsum, bf16_to_f32(z0_row[g]), acc0));
                acc1 = fma(d1, bf16_to_f32(s1_row[g]), fma(xsum, bf16_to_f32(z1_row[g]), acc1));
                acc2 = fma(d2, bf16_to_f32(s2_row[g]), fma(xsum, bf16_to_f32(z2_row[g]), acc2));
                acc3 = fma(d3, bf16_to_f32(s3_row[g]), fma(xsum, bf16_to_f32(z3_row[g]), acc3));
            }
        }
    } else if (group_size >= 64u && k_dim >= 512u && (k_dim & 15u) == 0u && ((((ulong)x | (ulong)wq) & 7ul) == 0ul)) {
        for (uint k_base = 0u; k_base < k_dim; k_base += 512u) {
            uint k_idx = k_base + (tiisg << 4);
            if (k_idx < k_dim) {
                float4 x0 = bf16x4_to_f32x4(x + k_idx);
                float4 x1 = bf16x4_to_f32x4(x + k_idx + 4u);
                float4 x2 = bf16x4_to_f32x4(x + k_idx + 8u);
                float4 x3 = bf16x4_to_f32x4(x + k_idx + 12u);
                float xsum = ((x0.x + x0.y) + (x0.z + x0.w))
                           + ((x1.x + x1.y) + (x1.z + x1.w))
                           + ((x2.x + x2.y) + (x2.z + x2.w))
                           + ((x3.x + x3.y) + (x3.z + x3.w));
                uint p_idx = k_idx >> 1;
                uint g = k_idx >> g_shift;

                uint2 p0 = *reinterpret_cast<device const uint2*>(w0_row + p_idx);
                uint2 p1 = *reinterpret_cast<device const uint2*>(w1_row + p_idx);
                uint2 p2 = *reinterpret_cast<device const uint2*>(w2_row + p_idx);
                uint2 p3 = *reinterpret_cast<device const uint2*>(w3_row + p_idx);

                float d0 = tensa_q4_dot8_ilp(p0.x, x0, x1) + tensa_q4_dot8_ilp(p0.y, x2, x3);
                float d1 = tensa_q4_dot8_ilp(p1.x, x0, x1) + tensa_q4_dot8_ilp(p1.y, x2, x3);
                float d2 = tensa_q4_dot8_ilp(p2.x, x0, x1) + tensa_q4_dot8_ilp(p2.y, x2, x3);
                float d3 = tensa_q4_dot8_ilp(p3.x, x0, x1) + tensa_q4_dot8_ilp(p3.y, x2, x3);

                acc0 = fma(d0, bf16_to_f32(s0_row[g]), fma(xsum, bf16_to_f32(z0_row[g]), acc0));
                acc1 = fma(d1, bf16_to_f32(s1_row[g]), fma(xsum, bf16_to_f32(z1_row[g]), acc1));
                acc2 = fma(d2, bf16_to_f32(s2_row[g]), fma(xsum, bf16_to_f32(z2_row[g]), acc2));
                acc3 = fma(d3, bf16_to_f32(s3_row[g]), fma(xsum, bf16_to_f32(z3_row[g]), acc3));
            }
        }
    } else {
        for (uint k_base = 0u; k_base < k_dim; k_base += 256u) {
            uint k_idx = k_base + (tiisg << 3);
            if (k_idx < k_dim) {
                float4 xa = bf16x4_to_f32x4(x + k_idx);
                float4 xb = bf16x4_to_f32x4(x + k_idx + 4u);
                float xsum = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                uint p_idx = k_idx >> 1;
                uint g = k_idx >> g_shift;

                uint p0 = *reinterpret_cast<device const uint*>(w0_row + p_idx);
                uint p1 = *reinterpret_cast<device const uint*>(w1_row + p_idx);
                uint p2 = *reinterpret_cast<device const uint*>(w2_row + p_idx);
                uint p3 = *reinterpret_cast<device const uint*>(w3_row + p_idx);

                acc0 = fma(tensa_q4_dot8_ilp(p0, xa, xb), bf16_to_f32(s0_row[g]), fma(xsum, bf16_to_f32(z0_row[g]), acc0));
                acc1 = fma(tensa_q4_dot8_ilp(p1, xa, xb), bf16_to_f32(s1_row[g]), fma(xsum, bf16_to_f32(z1_row[g]), acc1));
                acc2 = fma(tensa_q4_dot8_ilp(p2, xa, xb), bf16_to_f32(s2_row[g]), fma(xsum, bf16_to_f32(z2_row[g]), acc2));
                acc3 = fma(tensa_q4_dot8_ilp(p3, xa, xb), bf16_to_f32(s3_row[g]), fma(xsum, bf16_to_f32(z3_row[g]), acc3));
            }
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (tiisg == 0u) {
        if (has_bias != 0u) {
            acc0 += bf16_to_f32(bias[r0]);
            acc1 += bf16_to_f32(bias[r1]);
            acc2 += bf16_to_f32(bias[r2]);
            acc3 += bf16_to_f32(bias[r3]);
        }
        y[row0] = f32_to_bf16(acc0);
        if (row0 + 1u < n_dim) y[row0 + 1u] = f32_to_bf16(acc1);
        if (row0 + 2u < n_dim) y[row0 + 2u] = f32_to_bf16(acc2);
        if (row0 + 3u < n_dim) y[row0 + 3u] = f32_to_bf16(acc3);
    }
}

/// High-occupancy M == 1 4-bit MLX affine quantized matvec: 2 rows/simdgroup (`NR = 2`, 8 rows/TG),
/// zero TG SRAM for maximum Apple Silicon occupancy, and 128-bit `uint4` (32-nibble) loads.
/// Grid: `(ceil(N / 8), 1, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmv_affine_4b_nr2(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device const bf16_t* bias [[buffer(4)]],
    device bf16_t* y [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;

    uint g_shift = ctz(group_size);
    uint num_groups = k_dim >> g_shift;
    uint packed_cols = k_dim >> 1;

    uint r0 = row0;
    uint r1 = min(row0 + 1u, n_dim - 1u);

    device const uchar* w0_row = wq + (ulong)r0 * (ulong)packed_cols;
    device const uchar* w1_row = wq + (ulong)r1 * (ulong)packed_cols;
    device const bf16_t* s0_row = scales + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* s1_row = scales + (ulong)r1 * (ulong)num_groups;
    device const bf16_t* z0_row = zeros + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* z1_row = zeros + (ulong)r1 * (ulong)num_groups;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (group_size >= 64u && k_dim >= 512u && (k_dim & 31u) == 0u
        && (((ulong)wq & 15ul) == 0ul) && ((((ulong)x) & 7ul) == 0ul)) {
        for (uint k_base = 0u; k_base < k_dim; k_base += 1024u) {
            uint k_idx = k_base + (tiisg << 5);
            if (k_idx < k_dim) {
                uint p_idx = k_idx >> 1;
                uint g = k_idx >> g_shift;

                uint4 p0 = *reinterpret_cast<device const uint4*>(w0_row + p_idx);
                uint4 p1 = *reinterpret_cast<device const uint4*>(w1_row + p_idx);

                float4 x0 = bf16x4_to_f32x4(x + k_idx);
                float4 x1 = bf16x4_to_f32x4(x + k_idx + 4u);
                float4 x2 = bf16x4_to_f32x4(x + k_idx + 8u);
                float4 x3 = bf16x4_to_f32x4(x + k_idx + 12u);
                float xsum = ((x0.x + x0.y) + (x0.z + x0.w))
                           + ((x1.x + x1.y) + (x1.z + x1.w))
                           + ((x2.x + x2.y) + (x2.z + x2.w))
                           + ((x3.x + x3.y) + (x3.z + x3.w));
                float d0 = tensa_q4_dot8_ilp(p0.x, x0, x1) + tensa_q4_dot8_ilp(p0.y, x2, x3);
                float d1 = tensa_q4_dot8_ilp(p1.x, x0, x1) + tensa_q4_dot8_ilp(p1.y, x2, x3);

                x0 = bf16x4_to_f32x4(x + k_idx + 16u);
                x1 = bf16x4_to_f32x4(x + k_idx + 20u);
                x2 = bf16x4_to_f32x4(x + k_idx + 24u);
                x3 = bf16x4_to_f32x4(x + k_idx + 28u);
                xsum += ((x0.x + x0.y) + (x0.z + x0.w))
                      + ((x1.x + x1.y) + (x1.z + x1.w))
                      + ((x2.x + x2.y) + (x2.z + x2.w))
                      + ((x3.x + x3.y) + (x3.z + x3.w));
                d0 += tensa_q4_dot8_ilp(p0.z, x0, x1) + tensa_q4_dot8_ilp(p0.w, x2, x3);
                d1 += tensa_q4_dot8_ilp(p1.z, x0, x1) + tensa_q4_dot8_ilp(p1.w, x2, x3);

                acc0 = fma(d0, bf16_to_f32(s0_row[g]), fma(xsum, bf16_to_f32(z0_row[g]), acc0));
                acc1 = fma(d1, bf16_to_f32(s1_row[g]), fma(xsum, bf16_to_f32(z1_row[g]), acc1));
            }
        }
    } else if (group_size >= 64u && k_dim >= 512u && (k_dim & 15u) == 0u && ((((ulong)x | (ulong)wq) & 7ul) == 0ul)) {
        for (uint k_base = 0u; k_base < k_dim; k_base += 512u) {
            uint k_idx = k_base + (tiisg << 4);
            if (k_idx < k_dim) {
                float4 x0 = bf16x4_to_f32x4(x + k_idx);
                float4 x1 = bf16x4_to_f32x4(x + k_idx + 4u);
                float4 x2 = bf16x4_to_f32x4(x + k_idx + 8u);
                float4 x3 = bf16x4_to_f32x4(x + k_idx + 12u);
                float xsum = ((x0.x + x0.y) + (x0.z + x0.w))
                           + ((x1.x + x1.y) + (x1.z + x1.w))
                           + ((x2.x + x2.y) + (x2.z + x2.w))
                           + ((x3.x + x3.y) + (x3.z + x3.w));
                uint p_idx = k_idx >> 1;
                uint g = k_idx >> g_shift;

                uint2 p0 = *reinterpret_cast<device const uint2*>(w0_row + p_idx);
                uint2 p1 = *reinterpret_cast<device const uint2*>(w1_row + p_idx);

                float d0 = tensa_q4_dot8_ilp(p0.x, x0, x1) + tensa_q4_dot8_ilp(p0.y, x2, x3);
                float d1 = tensa_q4_dot8_ilp(p1.x, x0, x1) + tensa_q4_dot8_ilp(p1.y, x2, x3);

                acc0 = fma(d0, bf16_to_f32(s0_row[g]), fma(xsum, bf16_to_f32(z0_row[g]), acc0));
                acc1 = fma(d1, bf16_to_f32(s1_row[g]), fma(xsum, bf16_to_f32(z1_row[g]), acc1));
            }
        }
    } else {
        for (uint k_base = 0u; k_base < k_dim; k_base += 256u) {
            uint k_idx = k_base + (tiisg << 3);
            if (k_idx < k_dim) {
                float4 xa = bf16x4_to_f32x4(x + k_idx);
                float4 xb = bf16x4_to_f32x4(x + k_idx + 4u);
                float xsum = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                uint p_idx = k_idx >> 1;
                uint g = k_idx >> g_shift;

                uint p0 = *reinterpret_cast<device const uint*>(w0_row + p_idx);
                uint p1 = *reinterpret_cast<device const uint*>(w1_row + p_idx);

                acc0 = fma(tensa_q4_dot8_ilp(p0, xa, xb), bf16_to_f32(s0_row[g]), fma(xsum, bf16_to_f32(z0_row[g]), acc0));
                acc1 = fma(tensa_q4_dot8_ilp(p1, xa, xb), bf16_to_f32(s1_row[g]), fma(xsum, bf16_to_f32(z1_row[g]), acc1));
            }
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (tiisg == 0u) {
        if (has_bias != 0u) {
            acc0 += bf16_to_f32(bias[r0]);
            acc1 += bf16_to_f32(bias[r1]);
        }
        y[row0] = f32_to_bf16(acc0);
        if (row0 + 1u < n_dim) y[row0 + 1u] = f32_to_bf16(acc1);
    }
}

/// Persistent large-vocab 4-bit LM-head matvec writing BF16 logits with `x_s[4096]` TG SRAM cache,
/// `NR = 4` rows/SG, and 128-bit `uint4` weight loads (eliminates 16K-TG launch overhead).
/// Grid: `(num_tgs, 1, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmv_lm_head_logits_4b(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device bf16_t* y [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& group_size [[buffer(7)]],
    constant uint& num_tgs [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    threadgroup uint2 x_s_u2[2048];
    threadgroup bf16_t* x_s = reinterpret_cast<threadgroup bf16_t*>(x_s_u2);
    if (tgid >= num_tgs) return;

    uint tid = sgitg * 32u + tiisg;
    bool use_xs = (k_dim <= 4096u) && ((k_dim & 3u) == 0u) && (((ulong)x & 7ul) == 0ul);
    if (use_xs) {
        for (uint i = tid * 4u; i < k_dim; i += 128u * 4u) {
            *reinterpret_cast<threadgroup uint2*>(x_s + i) =
                *reinterpret_cast<device const uint2*>(x + i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint g_shift = ctz(group_size);
    uint num_groups = k_dim >> g_shift;
    uint packed_cols = k_dim >> 1;
    uint chunk = (((n_dim + num_tgs - 1u) / num_tgs) + 15u) & ~15u;
    uint start = tgid * chunk;
    uint end = min(start + chunk, n_dim);
    bool use_u4 = (group_size >= 64u)
        && (k_dim >= 512u)
        && ((k_dim & 31u) == 0u)
        && (((ulong)wq & 15ul) == 0ul)
        && (((ulong)x & 7ul) == 0ul);
    bool use_u2 = (group_size >= 64u)
        && (k_dim >= 512u)
        && ((k_dim & 15u) == 0u)
        && ((((ulong)x | (ulong)wq) & 7ul) == 0ul);

    for (uint row0 = start + sgitg * 4u; row0 < end; row0 += 16u) {
        uint r0 = row0;
        uint r1 = min(row0 + 1u, n_dim - 1u);
        uint r2 = min(row0 + 2u, n_dim - 1u);
        uint r3 = min(row0 + 3u, n_dim - 1u);

        device const uchar* w0 = wq + (ulong)r0 * (ulong)packed_cols;
        device const uchar* w1 = wq + (ulong)r1 * (ulong)packed_cols;
        device const uchar* w2 = wq + (ulong)r2 * (ulong)packed_cols;
        device const uchar* w3 = wq + (ulong)r3 * (ulong)packed_cols;

        device const bf16_t* s0 = scales + (ulong)r0 * (ulong)num_groups;
        device const bf16_t* s1 = scales + (ulong)r1 * (ulong)num_groups;
        device const bf16_t* s2 = scales + (ulong)r2 * (ulong)num_groups;
        device const bf16_t* s3 = scales + (ulong)r3 * (ulong)num_groups;

        device const bf16_t* z0 = zeros + (ulong)r0 * (ulong)num_groups;
        device const bf16_t* z1 = zeros + (ulong)r1 * (ulong)num_groups;
        device const bf16_t* z2 = zeros + (ulong)r2 * (ulong)num_groups;
        device const bf16_t* z3 = zeros + (ulong)r3 * (ulong)num_groups;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (use_u4) {
            for (uint k_base = 0u; k_base < k_dim; k_base += 1024u) {
                uint k_idx = k_base + (tiisg << 5);
                if (k_idx < k_dim) {
                    uint p_idx = k_idx >> 1;
                    uint g = k_idx >> g_shift;

                    uint4 p0 = *reinterpret_cast<device const uint4*>(w0 + p_idx);
                    uint4 p1 = *reinterpret_cast<device const uint4*>(w1 + p_idx);
                    uint4 p2 = *reinterpret_cast<device const uint4*>(w2 + p_idx);
                    uint4 p3 = *reinterpret_cast<device const uint4*>(w3 + p_idx);

                    float4 x0 = use_xs ? tensa_tg_bf16x4_to_f32x4(x_s + k_idx) : bf16x4_to_f32x4(x + k_idx);
                    float4 x1 = use_xs ? tensa_tg_bf16x4_to_f32x4(x_s + k_idx + 4u) : bf16x4_to_f32x4(x + k_idx + 4u);
                    float4 x2 = use_xs ? tensa_tg_bf16x4_to_f32x4(x_s + k_idx + 8u) : bf16x4_to_f32x4(x + k_idx + 8u);
                    float4 x3 = use_xs ? tensa_tg_bf16x4_to_f32x4(x_s + k_idx + 12u) : bf16x4_to_f32x4(x + k_idx + 12u);
                    float xsum = ((x0.x + x0.y) + (x0.z + x0.w))
                               + ((x1.x + x1.y) + (x1.z + x1.w))
                               + ((x2.x + x2.y) + (x2.z + x2.w))
                               + ((x3.x + x3.y) + (x3.z + x3.w));
                    float d0 = tensa_q4_dot8_ilp(p0.x, x0, x1) + tensa_q4_dot8_ilp(p0.y, x2, x3);
                    float d1 = tensa_q4_dot8_ilp(p1.x, x0, x1) + tensa_q4_dot8_ilp(p1.y, x2, x3);
                    float d2 = tensa_q4_dot8_ilp(p2.x, x0, x1) + tensa_q4_dot8_ilp(p2.y, x2, x3);
                    float d3 = tensa_q4_dot8_ilp(p3.x, x0, x1) + tensa_q4_dot8_ilp(p3.y, x2, x3);

                    x0 = use_xs ? tensa_tg_bf16x4_to_f32x4(x_s + k_idx + 16u) : bf16x4_to_f32x4(x + k_idx + 16u);
                    x1 = use_xs ? tensa_tg_bf16x4_to_f32x4(x_s + k_idx + 20u) : bf16x4_to_f32x4(x + k_idx + 20u);
                    x2 = use_xs ? tensa_tg_bf16x4_to_f32x4(x_s + k_idx + 24u) : bf16x4_to_f32x4(x + k_idx + 24u);
                    x3 = use_xs ? tensa_tg_bf16x4_to_f32x4(x_s + k_idx + 28u) : bf16x4_to_f32x4(x + k_idx + 28u);
                    xsum += ((x0.x + x0.y) + (x0.z + x0.w))
                          + ((x1.x + x1.y) + (x1.z + x1.w))
                          + ((x2.x + x2.y) + (x2.z + x2.w))
                          + ((x3.x + x3.y) + (x3.z + x3.w));
                    d0 += tensa_q4_dot8_ilp(p0.z, x0, x1) + tensa_q4_dot8_ilp(p0.w, x2, x3);
                    d1 += tensa_q4_dot8_ilp(p1.z, x0, x1) + tensa_q4_dot8_ilp(p1.w, x2, x3);
                    d2 += tensa_q4_dot8_ilp(p2.z, x0, x1) + tensa_q4_dot8_ilp(p2.w, x2, x3);
                    d3 += tensa_q4_dot8_ilp(p3.z, x0, x1) + tensa_q4_dot8_ilp(p3.w, x2, x3);

                    acc0 = fma(d0, bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(z0[g]), acc0));
                    acc1 = fma(d1, bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(z1[g]), acc1));
                    acc2 = fma(d2, bf16_to_f32(s2[g]), fma(xsum, bf16_to_f32(z2[g]), acc2));
                    acc3 = fma(d3, bf16_to_f32(s3[g]), fma(xsum, bf16_to_f32(z3[g]), acc3));
                }
            }
        } else if (use_u2) {
            for (uint k_base = 0u; k_base < k_dim; k_base += 512u) {
                uint k_idx = k_base + (tiisg << 4);
                if (k_idx < k_dim) {
                    float4 x0 = use_xs ? tensa_tg_bf16x4_to_f32x4(x_s + k_idx) : bf16x4_to_f32x4(x + k_idx);
                    float4 x1 = use_xs ? tensa_tg_bf16x4_to_f32x4(x_s + k_idx + 4u) : bf16x4_to_f32x4(x + k_idx + 4u);
                    float4 x2 = use_xs ? tensa_tg_bf16x4_to_f32x4(x_s + k_idx + 8u) : bf16x4_to_f32x4(x + k_idx + 8u);
                    float4 x3 = use_xs ? tensa_tg_bf16x4_to_f32x4(x_s + k_idx + 12u) : bf16x4_to_f32x4(x + k_idx + 12u);
                    float xsum = ((x0.x + x0.y) + (x0.z + x0.w))
                               + ((x1.x + x1.y) + (x1.z + x1.w))
                               + ((x2.x + x2.y) + (x2.z + x2.w))
                               + ((x3.x + x3.y) + (x3.z + x3.w));
                    uint p_idx = k_idx >> 1;
                    uint g = k_idx >> g_shift;

                    uint2 p0 = *reinterpret_cast<device const uint2*>(w0 + p_idx);
                    uint2 p1 = *reinterpret_cast<device const uint2*>(w1 + p_idx);
                    uint2 p2 = *reinterpret_cast<device const uint2*>(w2 + p_idx);
                    uint2 p3 = *reinterpret_cast<device const uint2*>(w3 + p_idx);

                    float d0 = tensa_q4_dot8_ilp(p0.x, x0, x1) + tensa_q4_dot8_ilp(p0.y, x2, x3);
                    float d1 = tensa_q4_dot8_ilp(p1.x, x0, x1) + tensa_q4_dot8_ilp(p1.y, x2, x3);
                    float d2 = tensa_q4_dot8_ilp(p2.x, x0, x1) + tensa_q4_dot8_ilp(p2.y, x2, x3);
                    float d3 = tensa_q4_dot8_ilp(p3.x, x0, x1) + tensa_q4_dot8_ilp(p3.y, x2, x3);

                    acc0 = fma(d0, bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(z0[g]), acc0));
                    acc1 = fma(d1, bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(z1[g]), acc1));
                    acc2 = fma(d2, bf16_to_f32(s2[g]), fma(xsum, bf16_to_f32(z2[g]), acc2));
                    acc3 = fma(d3, bf16_to_f32(s3[g]), fma(xsum, bf16_to_f32(z3[g]), acc3));
                }
            }
        } else {
            for (uint k_base = 0u; k_base < k_dim; k_base += 256u) {
                uint k_idx = k_base + (tiisg << 3);
                if (k_idx < k_dim) {
                    float4 xa = bf16x4_to_f32x4(x + k_idx);
                    float4 xb = bf16x4_to_f32x4(x + k_idx + 4u);
                    float xsum = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                    uint p_idx = k_idx >> 1;
                    uint g = k_idx >> g_shift;

                    uint p0 = *reinterpret_cast<device const uint*>(w0 + p_idx);
                    uint p1 = *reinterpret_cast<device const uint*>(w1 + p_idx);
                    uint p2 = *reinterpret_cast<device const uint*>(w2 + p_idx);
                    uint p3 = *reinterpret_cast<device const uint*>(w3 + p_idx);

                    acc0 = fma(tensa_q4_dot8_ilp(p0, xa, xb), bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(z0[g]), acc0));
                    acc1 = fma(tensa_q4_dot8_ilp(p1, xa, xb), bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(z1[g]), acc1));
                    acc2 = fma(tensa_q4_dot8_ilp(p2, xa, xb), bf16_to_f32(s2[g]), fma(xsum, bf16_to_f32(z2[g]), acc2));
                    acc3 = fma(tensa_q4_dot8_ilp(p3, xa, xb), bf16_to_f32(s3[g]), fma(xsum, bf16_to_f32(z3[g]), acc3));
                }
            }
        }

        float t0 = simd_sum(acc0);
        float t1 = simd_sum(acc1);
        float t2 = simd_sum(acc2);
        float t3 = simd_sum(acc3);
        if (tiisg == 0u) {
            y[row0] = f32_to_bf16(t0);
            if (row0 + 1u < end) y[row0 + 1u] = f32_to_bf16(t1);
            if (row0 + 2u < end) y[row0 + 2u] = f32_to_bf16(t2);
            if (row0 + 3u < end) y[row0 + 3u] = f32_to_bf16(t3);
        }
    }
}

/// Register-tiled small-M 8-bit MLX affine QMV (`2 <= M <= 4`): reads quantized weights, scales,
/// and zeros ONCE across all M vectors (100% active lanes, zero threadgroup memory).
/// Grid: (ceil(N / 8), 1, 1), Threadgroup: (128, 1, 1) (4 simdgroups x 2 rows = 8 rows/tg).
kernel void qmv_affine_8b_smallm(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device const bf16_t* bias [[buffer(4)]],
    device bf16_t* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4 + sgitg) * 2;
    if (row0 >= n_dim) return;

    uint num_groups = k_dim / group_size;
    uint r0 = row0;
    uint r1 = min(row0 + 1, n_dim - 1);

    device const uchar* w0_row = wq + (ulong)r0 * (ulong)k_dim;
    device const uchar* w1_row = wq + (ulong)r1 * (ulong)k_dim;
    device const bf16_t* s0_row = scales + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* s1_row = scales + (ulong)r1 * (ulong)num_groups;
    device const bf16_t* z0_row = zeros + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* z1_row = zeros + (ulong)r1 * (ulong)num_groups;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    bool ptrs_aligned = ((k_dim & 7u) == 0u) && ((((ulong)x) & 7ul) == 0ul) && ((((ulong)wq) & 3ul) == 0ul);
    if (ptrs_aligned && (group_size == 64u || group_size == 32u || group_size == 128u)) {
        uint lanes_per_grp = group_size >> 3;
        uint grps_per_step = 32u / lanes_per_grp;
        uint g_sub = tiisg / lanes_per_grp;
        uint l_off = (tiisg & (lanes_per_grp - 1u)) << 3;
        for (uint g = g_sub; g < num_groups; g += grps_per_step) {
            float sc0 = bf16_to_f32(s0_row[g]), zr0 = bf16_to_f32(z0_row[g]);
            float sc1 = bf16_to_f32(s1_row[g]), zr1 = bf16_to_f32(z1_row[g]);
            uint idx = g * group_size + l_off;
            float4 q0a = float4(*reinterpret_cast<device const uchar4*>(w0_row + idx));
            float4 q0b = float4(*reinterpret_cast<device const uchar4*>(w0_row + idx + 4u));
            float4 q1a = float4(*reinterpret_cast<device const uchar4*>(w1_row + idx));
            float4 q1b = float4(*reinterpret_cast<device const uchar4*>(w1_row + idx + 4u));
            for (uint m = 0; m < m_dim; ++m) {
                device const bf16_t* xm = x + (ulong)m * (ulong)k_dim + idx;
                float4 xa = bf16x4_to_f32x4(xm);
                float4 xb = bf16x4_to_f32x4(xm + 4u);
                float xsum = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
                acc0[m] = fma(dot(xa, q0a) + dot(xb, q0b), sc0, fma(xsum, zr0, acc0[m]));
                acc1[m] = fma(dot(xa, q1a) + dot(xb, q1b), sc1, fma(xsum, zr1, acc1[m]));
            }
        }
    } else {
        for (uint g = 0; g < num_groups; ++g) {
            float sc0 = bf16_to_f32(s0_row[g]), zr0 = bf16_to_f32(z0_row[g]);
            float sc1 = bf16_to_f32(s1_row[g]), zr1 = bf16_to_f32(z1_row[g]);
            uint k0 = g * group_size;
            for (uint kk = tiisg; kk < group_size; kk += 32) {
                uint idx = k0 + kk;
                float w0v = fma(float(w0_row[idx]), sc0, zr0);
                float w1v = fma(float(w1_row[idx]), sc1, zr1);
                for (uint m = 0; m < m_dim; ++m) {
                    float xv = bf16_to_f32(x[(ulong)m * (ulong)k_dim + idx]);
                    acc0[m] = fma(xv, w0v, acc0[m]);
                    acc1[m] = fma(xv, w1v, acc1[m]);
                }
            }
        }
    }

    for (uint m = 0; m < m_dim; ++m) {
        float s0 = simd_sum(acc0[m]);
        float s1 = simd_sum(acc1[m]);
        if (tiisg == 0) {
            if (has_bias != 0) {
                s0 += bf16_to_f32(bias[r0]);
                s1 += bf16_to_f32(bias[r1]);
            }
            ulong y_base = (ulong)m * (ulong)n_dim;
            y[y_base + row0] = f32_to_bf16(s0);
            if (row0 + 1 < n_dim) y[y_base + row0 + 1] = f32_to_bf16(s1);
        }
    }
}

/// Register-tiled small-M 4-bit MLX affine QMV (`2 <= M <= 4`): unpacks nibbles ONCE across all M
/// vectors (100% active lanes, zero threadgroup memory).
/// Grid: (ceil(N / 8), 1, 1), Threadgroup: (128, 1, 1) (4 simdgroups x 2 rows = 8 rows/tg).
kernel void qmv_affine_4b_smallm(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device const bf16_t* bias [[buffer(4)]],
    device bf16_t* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4 + sgitg) * 2;
    if (row0 >= n_dim) return;

    uint num_groups = k_dim / group_size;
    uint packed_cols = k_dim >> 1;
    uint packed_group = group_size >> 1;

    uint r0 = row0;
    uint r1 = min(row0 + 1, n_dim - 1);

    device const uchar* w0_row = wq + (ulong)r0 * (ulong)packed_cols;
    device const uchar* w1_row = wq + (ulong)r1 * (ulong)packed_cols;
    device const bf16_t* s0_row = scales + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* s1_row = scales + (ulong)r1 * (ulong)num_groups;
    device const bf16_t* z0_row = zeros + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* z1_row = zeros + (ulong)r1 * (ulong)num_groups;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint g_shift = ctz(group_size);
    bool ptrs_aligned = ((k_dim & 7u) == 0u) && ((((ulong)x) & 7ul) == 0ul) && ((((ulong)wq) & 3ul) == 0ul);
    if (group_size >= 64u && k_dim >= 512u && (k_dim & 31u) == 0u
        && (((ulong)wq & 15ul) == 0ul) && ((((ulong)x) & 7ul) == 0ul)) {
        // 128-bit uint4 fast path: identical FP32 accumulation order to `qmv_affine_4b_nr2` and
        // `qmv_lm_head_logits_4b` so M=2..=4 speculative verify is bitwise-identical to M=1 AND
        // amortizes every 128-bit weight load across all M tokens!
        for (uint k_base = 0u; k_base < k_dim; k_base += 1024u) {
            uint k_idx = k_base + (tiisg << 5);
            if (k_idx < k_dim) {
                uint p_idx = k_idx >> 1;
                uint g = k_idx >> g_shift;
                float sc0 = bf16_to_f32(s0_row[g]), zr0 = bf16_to_f32(z0_row[g]);
                float sc1 = bf16_to_f32(s1_row[g]), zr1 = bf16_to_f32(z1_row[g]);
                uint4 p0 = *reinterpret_cast<device const uint4*>(w0_row + p_idx);
                uint4 p1 = *reinterpret_cast<device const uint4*>(w1_row + p_idx);

                for (uint m = 0u; m < m_dim; ++m) {
                    device const bf16_t* xm = x + (ulong)m * (ulong)k_dim + k_idx;
                    float4 x0 = bf16x4_to_f32x4(xm);
                    float4 x1 = bf16x4_to_f32x4(xm + 4u);
                    float4 x2 = bf16x4_to_f32x4(xm + 8u);
                    float4 x3 = bf16x4_to_f32x4(xm + 12u);
                    float xsum = ((x0.x + x0.y) + (x0.z + x0.w))
                               + ((x1.x + x1.y) + (x1.z + x1.w))
                               + ((x2.x + x2.y) + (x2.z + x2.w))
                               + ((x3.x + x3.y) + (x3.z + x3.w));
                    float d0 = tensa_q4_dot8_ilp(p0.x, x0, x1) + tensa_q4_dot8_ilp(p0.y, x2, x3);
                    float d1 = tensa_q4_dot8_ilp(p1.x, x0, x1) + tensa_q4_dot8_ilp(p1.y, x2, x3);

                    x0 = bf16x4_to_f32x4(xm + 16u);
                    x1 = bf16x4_to_f32x4(xm + 20u);
                    x2 = bf16x4_to_f32x4(xm + 24u);
                    x3 = bf16x4_to_f32x4(xm + 28u);
                    xsum += ((x0.x + x0.y) + (x0.z + x0.w))
                          + ((x1.x + x1.y) + (x1.z + x1.w))
                          + ((x2.x + x2.y) + (x2.z + x2.w))
                          + ((x3.x + x3.y) + (x3.z + x3.w));
                    d0 += tensa_q4_dot8_ilp(p0.z, x0, x1) + tensa_q4_dot8_ilp(p0.w, x2, x3);
                    d1 += tensa_q4_dot8_ilp(p1.z, x0, x1) + tensa_q4_dot8_ilp(p1.w, x2, x3);

                    acc0[m] = fma(d0, sc0, fma(xsum, zr0, acc0[m]));
                    acc1[m] = fma(d1, sc1, fma(xsum, zr1, acc1[m]));
                }
            }
        }
    } else if (ptrs_aligned && (group_size == 64u || group_size == 32u || group_size == 128u)) {
        uint lanes_per_grp = group_size >> 3;
        uint grps_per_step = 32u / lanes_per_grp;
        uint g_sub = tiisg / lanes_per_grp;
        uint p_off = (tiisg & (lanes_per_grp - 1u)) << 2;
        for (uint g = g_sub; g < num_groups; g += grps_per_step) {
            float sc0 = bf16_to_f32(s0_row[g]), zr0 = bf16_to_f32(z0_row[g]);
            float sc1 = bf16_to_f32(s1_row[g]), zr1 = bf16_to_f32(z1_row[g]);
            uint p_idx = g * packed_group + p_off;
            uint k_idx = p_idx << 1;

            uchar4 p0 = *reinterpret_cast<device const uchar4*>(w0_row + p_idx);
            uchar4 p1 = *reinterpret_cast<device const uchar4*>(w1_row + p_idx);
            float4 q0a = float4(float(p0.x & 0xFu), float(p0.x >> 4), float(p0.y & 0xFu), float(p0.y >> 4));
            float4 q0b = float4(float(p0.z & 0xFu), float(p0.z >> 4), float(p0.w & 0xFu), float(p0.w >> 4));
            float4 q1a = float4(float(p1.x & 0xFu), float(p1.x >> 4), float(p1.y & 0xFu), float(p1.y >> 4));
            float4 q1b = float4(float(p1.z & 0xFu), float(p1.z >> 4), float(p1.w & 0xFu), float(p1.w >> 4));

            for (uint m = 0; m < m_dim; ++m) {
                device const bf16_t* xm = x + (ulong)m * (ulong)k_dim + k_idx;
                float4 xa = bf16x4_to_f32x4(xm);
                float4 xb = bf16x4_to_f32x4(xm + 4u);
                float xsum = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
                acc0[m] = fma(dot(xa, q0a) + dot(xb, q0b), sc0, fma(xsum, zr0, acc0[m]));
                acc1[m] = fma(dot(xa, q1a) + dot(xb, q1b), sc1, fma(xsum, zr1, acc1[m]));
            }
        }
    } else {
        for (uint g = 0; g < num_groups; ++g) {
            float sc0 = bf16_to_f32(s0_row[g]), zr0 = bf16_to_f32(z0_row[g]);
            float sc1 = bf16_to_f32(s1_row[g]), zr1 = bf16_to_f32(z1_row[g]);
            uint p0_base = g * packed_group;
            for (uint pp = tiisg; pp < packed_group; pp += 32) {
                uint p_idx = p0_base + pp;
                uint k_idx = p_idx << 1;
                uchar b0 = w0_row[p_idx];
                uchar b1 = w1_row[p_idx];
                float w0l = fma(float(b0 & 0xFu), sc0, zr0), w0h = fma(float(b0 >> 4), sc0, zr0);
                float w1l = fma(float(b1 & 0xFu), sc1, zr1), w1h = fma(float(b1 >> 4), sc1, zr1);
                for (uint m = 0; m < m_dim; ++m) {
                    ulong x_off = (ulong)m * (ulong)k_dim + k_idx;
                    float x0 = bf16_to_f32(x[x_off]);
                    float x1 = bf16_to_f32(x[x_off + 1]);
                    acc0[m] = fma(x0, w0l, fma(x1, w0h, acc0[m]));
                    acc1[m] = fma(x0, w1l, fma(x1, w1h, acc1[m]));
                }
            }
        }
    }

    for (uint m = 0; m < m_dim; ++m) {
        float s0 = simd_sum(acc0[m]);
        float s1 = simd_sum(acc1[m]);
        if (tiisg == 0) {
            if (has_bias != 0) {
                s0 += bf16_to_f32(bias[r0]);
                s1 += bf16_to_f32(bias[r1]);
            }
            ulong y_base = (ulong)m * (ulong)n_dim;
            y[y_base + row0] = f32_to_bf16(s0);
            if (row0 + 1 < n_dim) y[y_base + row0 + 1] = f32_to_bf16(s1);
        }
    }
}

// MLX stores the low bit first. A group starts on a byte boundary even at
// 5/6 bits. Read the second byte only when the code straddles a byte.
inline uint tensa_affine_code(device const uchar* w, ulong index, uint bits) {
    ulong bit = index * bits;
    uint shift = uint(bit & 7);
    uint word = w[bit >> 3];
    if (shift + bits > 8) word |= uint(w[(bit >> 3) + 1]) << 8;
    return (word >> shift) & ((1u << bits) - 1);
}

// Four aligned codes occupy at most three bytes (Q5 starts at bit 0 or 4).
template <uint Bits>
inline float4 tensa_unpack4(device const uchar* w, ulong index) {
    ulong bit = index * Bits;
    device const uchar* p = w + (bit >> 3);
    uint word = (uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16)) >> uint(bit & 7);
    return float4((uint4(word) >> uint4(0, Bits, 2 * Bits, 3 * Bits)) & ((1u << Bits) - 1));
}

/// Portable Q5/Q6/Q8 GEMM with 32x32x32 tiles and simdgroup_float8x8.
/// Grid: (ceil(N / 32), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
template <uint Bits>
kernel void qmm_affine(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device const bf16_t* bias [[buffer(4)]],
    device bf16_t* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    constant uint& out_stride [[buffer(11)]],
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
    uint num_groups = k_dim / group_size;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool x_aligned = ((k_dim & 3u) == 0u) && ((((ulong)x) & 7ul) == 0ul);
    bool w_aligned = ((k_dim & 3u) == 0u) && (Bits != 8 || ((((ulong)wq) & 3ul) == 0ul));

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        bool full_k = (k0 + BK <= k_dim);
        uint g_tile = k0 / group_size;
        for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row0 + r;
            uint gc = col0 + r;

            threadgroup float* dst_a = sA + r * BK_PAD + c;
            if (gr < m_dim) {
                device const bf16_t* xp = x + ulong(gr) * ulong(k_dim) + ulong(k0 + c);
                if (full_k && x_aligned) {
                    *reinterpret_cast<threadgroup float4*>(dst_a) = bf16x4_to_f32x4(xp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        dst_a[i] = (gk < k_dim) ? bf16_to_f32(xp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
            }

            threadgroup float* dst_b = sB + r * BK_PAD + c;
            if (gc < n_dim) {
                if (full_k && w_aligned && group_size >= BK) {
                    float sc = bf16_to_f32(scales[ulong(gc) * ulong(num_groups) + ulong(g_tile)]);
                    float zr = bf16_to_f32(zeros[ulong(gc) * ulong(num_groups) + ulong(g_tile)]);
                    ulong offset = ulong(gc) * k_dim + k0 + c;
                    float4 qv = Bits == 8
                        ? float4(*reinterpret_cast<device const uchar4*>(wq + offset))
                        : tensa_unpack4<Bits>(wq, offset);
                    *reinterpret_cast<threadgroup float4*>(dst_b) = fma(qv, sc, zr);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        if (gk < k_dim) {
                            uint g = gk / group_size;
                            float sc = bf16_to_f32(scales[ulong(gc) * ulong(num_groups) + ulong(g)]);
                            float zr = bf16_to_f32(zeros[ulong(gc) * ulong(num_groups) + ulong(g)]);
                            dst_b[i] = fma(float(tensa_affine_code(wq, ulong(gc) * k_dim + gk, Bits)), sc, zr);
                        } else {
                            dst_b[i] = 0.0f;
                        }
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
            if (has_bias != 0) v += bf16_to_f32(bias[gc]);
            y[ulong(gr) * ulong(out_stride) + ulong(gc)] = f32_to_bf16(v);
        }
    }
}


#define TENSA_AFFINE_GEMM(B) \
    template [[host_name("qmm_affine_" #B "b")]] kernel void qmm_affine<B>( \
        device const bf16_t*, device const uchar*, device const bf16_t*, device const bf16_t*, \
        device const bf16_t*, device bf16_t*, constant uint&, constant uint&, constant uint&, \
        constant uint&, constant uint&, constant uint&, uint2, uint, uint);
TENSA_AFFINE_GEMM(5)
TENSA_AFFINE_GEMM(6)
TENSA_AFFINE_GEMM(8)
#undef TENSA_AFFINE_GEMM

/// Hardware-accelerated portable 4-bit MLX affine quantized GEMM using 32x32x32 threadgroup
/// tiling and Apple Silicon `simdgroup_float8x8` (works on M1–M5 across Metal 2.4 & 3.1).
/// Grid: (ceil(N / 32), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
kernel void qmm_affine_4b(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device const bf16_t* bias [[buffer(4)]],
    device bf16_t* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    constant uint& out_stride [[buffer(11)]],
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
    uint num_groups = k_dim / group_size;
    uint packed_cols = k_dim >> 1;

    threadgroup float sA[BM * BK_PAD];
    threadgroup float sB[BN * BK_PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool x_aligned = ((k_dim & 3u) == 0u) && ((((ulong)x) & 7ul) == 0ul);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        bool full_k = (k0 + BK <= k_dim);
        uint g_tile = k0 / group_size;
        for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row0 + r;
            uint gc = col0 + r;

            threadgroup float* dst_a = sA + r * BK_PAD + c;
            if (gr < m_dim) {
                device const bf16_t* xp = x + ulong(gr) * ulong(k_dim) + ulong(k0 + c);
                if (full_k && x_aligned) {
                    *reinterpret_cast<threadgroup float4*>(dst_a) = bf16x4_to_f32x4(xp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        dst_a[i] = (gk < k_dim) ? bf16_to_f32(xp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
            }

            threadgroup float* dst_b = sB + r * BK_PAD + c;
            if (gc < n_dim) {
                if (full_k && group_size >= BK) {
                    float sc = bf16_to_f32(scales[ulong(gc) * ulong(num_groups) + ulong(g_tile)]);
                    float zr = bf16_to_f32(zeros[ulong(gc) * ulong(num_groups) + ulong(g_tile)]);
                    device const uchar* wp =
                        wq + ulong(gc) * ulong(packed_cols) + ulong((k0 + c) >> 1);
                    uchar b0 = wp[0];
                    uchar b1 = wp[1];
                    *reinterpret_cast<threadgroup float4*>(dst_b) = fma(
                        float4(float(b0 & 0xFu), float(b0 >> 4), float(b1 & 0xFu), float(b1 >> 4)),
                        sc,
                        zr
                    );
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c + i;
                        if (gk < k_dim) {
                            uint g = gk / group_size;
                            float sc = bf16_to_f32(scales[ulong(gc) * ulong(num_groups) + ulong(g)]);
                            float zr = bf16_to_f32(zeros[ulong(gc) * ulong(num_groups) + ulong(g)]);
                            uchar bv = wq[ulong(gc) * ulong(packed_cols) + ulong(gk >> 1)];
                            uint q = ((gk & 1u) == 0u) ? uint(bv & 0xFu) : uint(bv >> 4);
                            dst_b[i] = fma(float(q), sc, zr);
                        } else {
                            dst_b[i] = 0.0f;
                        }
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
            if (has_bias != 0) v += bf16_to_f32(bias[gc]);
            y[ulong(gr) * ulong(out_stride) + ulong(gc)] = f32_to_bf16(v);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX 8-bit affine quantized GEMM (32x32x32 tiles, dequantized into threadgroup BF16).
kernel void qmm_nax_8b(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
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
    uint num_groups = k_dim / group_size;
    threadgroup bfloat sA[BM * BK];
    threadgroup bfloat sB[BN * BK];

    if ((k_dim % BK) == 0) {
        constexpr auto desc = matmul2d_descriptor(
            int(BM), int(BN), int(BK),
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> mm;
        auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
        auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB, dextents<int, 2>(BK, BN));
        auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        bool full_m = (row0 + BM <= m_dim);
        bool full_n = (col0 + BN <= n_dim);

        for (uint k0 = 0; k0 < k_dim; k0 += BK) {
            uint g = k0 / group_size;
            for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gc = col0 + r;
                if (full_m || gr < m_dim) {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) =
                        *reinterpret_cast<device const bfloat4*>(x + ulong(gr) * ulong(k_dim) + ulong(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) = bfloat4(bfloat(0.0f));
                }
                if (full_n || gc < n_dim) {
                    float sc = float(scales[ulong(gc) * ulong(num_groups) + ulong(g)]);
                    float zr = float(zeros[ulong(gc) * ulong(num_groups) + ulong(g)]);
                    uchar4 qv = *reinterpret_cast<device const uchar4*>(wq + ulong(gc) * ulong(k_dim) + ulong(k0 + c));
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) = bfloat4(float4(
                        fma(float(qv.x), sc, zr),
                        fma(float(qv.y), sc, zr),
                        fma(float(qv.z), sc, zr),
                        fma(float(qv.w), sc, zr)
                    ));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) = bfloat4(bfloat(0.0f));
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
                if (has_bias != 0) v += float(bias[gc]);
                y[ulong(gr) * ulong(n_dim) + ulong(gc)] = bfloat(v);
            }
        }
        return;
    }

    // Boundary-safe fallback for trailing partial M/N tiles.
    uint sg_row = sgitg * 8;
    uint c = lane;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        uint g = k0 / group_size;
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint k = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + k;
            sA[idx] = (gr < m_dim && gk < k_dim) ? x[ulong(gr) * ulong(k_dim) + ulong(gk)] : bfloat(0.0f);
            uint gc = col0 + r;
            if (gc < n_dim && gk < k_dim) {
                float sc = float(scales[ulong(gc) * ulong(num_groups) + ulong(g)]);
                float zr = float(zeros[ulong(gc) * ulong(num_groups) + ulong(g)]);
                sB[idx] = bfloat(fma(float(wq[ulong(gc) * ulong(k_dim) + ulong(gk)]), sc, zr));
            } else {
                sB[idx] = bfloat(0.0f);
            }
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
        float bval = (has_bias != 0) ? float(bias[col0 + c]) : 0.0f;
        for (uint r = 0; r < 8; ++r) {
            uint gr = row0 + sg_row + r;
            if (gr < m_dim) {
                y[ulong(gr) * ulong(n_dim) + ulong(col0 + c)] = bfloat(acc[r] + bval);
            }
        }
    }
}

/// Metal 4 NAX 4-bit affine quantized GEMM (32x32x64 fast path when K % 64 == 0 & G >= 64,
/// 32x32x32 fallback otherwise).
kernel void qmm_nax_4b(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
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
    uint num_groups = k_dim / group_size;
    uint packed_cols = k_dim >> 1;

    // Shared 8 KB TG SRAM across all paths (`sA_raw` aliases `sC` after the K loop).
    threadgroup uint4 sA_raw[BM * 64 / 8];
    threadgroup uint4 sB_raw[BN * 64 / 8];

    // High-throughput 32x32x64 NAX path: 128 threads load 16 elems/thread (`uint2` = 16 nibbles,
    // 1 scale/zero per 16 elems, 2x fewer K iterations & barriers, 8 KB total TG SRAM via sA/sC alias).
    if ((k_dim & 63u) == 0u && group_size >= 64u && ((((ulong)x | (ulong)wq) & 7ul) == 0ul)) {
        constexpr uint BK64 = 64;
        threadgroup bfloat* sA64 = reinterpret_cast<threadgroup bfloat*>(sA_raw);
        threadgroup bfloat* sB64 = reinterpret_cast<threadgroup bfloat*>(sB_raw);

        constexpr auto desc64 = matmul2d_descriptor(
            int(BM), int(BN), int(BK64),
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc64, execution_simdgroups<4>> mm64;
        auto tA64 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA64, dextents<int, 2>(BK64, BM));
        auto tB64 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB64, dextents<int, 2>(BK64, BN));
        auto cT64 = mm64.get_destination_cooperative_tensor<decltype(tA64), decltype(tB64), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT64.get_capacity(); ++i) {
            if (cT64.is_valid_element(i)) cT64[i] = 0.0f;
        }

        bool full_m = (row0 + BM <= m_dim);
        bool full_n = (col0 + BN <= n_dim);
        uint r = tid >> 2;
        uint c = (tid & 3u) << 4;
        uint gr = row0 + r;
        uint gc = col0 + r;
        uint dst_off = r * BK64 + c;
        uint g_shift = ctz(group_size);
        bool valid_m = full_m || (gr < m_dim);
        bool valid_n = full_n || (gc < n_dim);
        device const bfloat* x_row = valid_m ? (x + ulong(gr) * ulong(k_dim)) : x;
        device const uchar* w_row = valid_n ? (wq + ulong(gc) * ulong(packed_cols)) : wq;
        device const bfloat* s_row = valid_n ? (scales + ulong(gc) * ulong(num_groups)) : scales;
        device const bfloat* z_row = valid_n ? (zeros + ulong(gc) * ulong(num_groups)) : zeros;

        for (uint k0 = 0; k0 < k_dim; k0 += BK64) {
            uint gk = k0 + c;
            if (valid_m) {
                device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(x_row + gk);
                threadgroup bfloat4* ap = reinterpret_cast<threadgroup bfloat4*>(sA64 + dst_off);
                ap[0] = xp[0];
                ap[1] = xp[1];
                ap[2] = xp[2];
                ap[3] = xp[3];
            } else {
                threadgroup bfloat4* ap = reinterpret_cast<threadgroup bfloat4*>(sA64 + dst_off);
                ap[0] = bfloat4(bfloat(0.0f));
                ap[1] = bfloat4(bfloat(0.0f));
                ap[2] = bfloat4(bfloat(0.0f));
                ap[3] = bfloat4(bfloat(0.0f));
            }
            if (valid_n) {
                uint g = k0 >> g_shift;
                float sc = float(s_row[g]);
                float zr = float(z_row[g]);
                uint2 pk = *reinterpret_cast<device const uint2*>(w_row + (gk >> 1));
                threadgroup bfloat4* bp = reinterpret_cast<threadgroup bfloat4*>(sB64 + dst_off);
                bp[0] = bfloat4(float4(
                    fma(float( pk.x        & 0xFu), sc, zr),
                    fma(float((pk.x >>  4) & 0xFu), sc, zr),
                    fma(float((pk.x >>  8) & 0xFu), sc, zr),
                    fma(float((pk.x >> 12) & 0xFu), sc, zr)
                ));
                bp[1] = bfloat4(float4(
                    fma(float((pk.x >> 16) & 0xFu), sc, zr),
                    fma(float((pk.x >> 20) & 0xFu), sc, zr),
                    fma(float((pk.x >> 24) & 0xFu), sc, zr),
                    fma(float((pk.x >> 28) & 0xFu), sc, zr)
                ));
                bp[2] = bfloat4(float4(
                    fma(float( pk.y        & 0xFu), sc, zr),
                    fma(float((pk.y >>  4) & 0xFu), sc, zr),
                    fma(float((pk.y >>  8) & 0xFu), sc, zr),
                    fma(float((pk.y >> 12) & 0xFu), sc, zr)
                ));
                bp[3] = bfloat4(float4(
                    fma(float((pk.y >> 16) & 0xFu), sc, zr),
                    fma(float((pk.y >> 20) & 0xFu), sc, zr),
                    fma(float((pk.y >> 24) & 0xFu), sc, zr),
                    fma(float((pk.y >> 28) & 0xFu), sc, zr)
                ));
            } else {
                threadgroup bfloat4* bp = reinterpret_cast<threadgroup bfloat4*>(sB64 + dst_off);
                bp[0] = bfloat4(bfloat(0.0f));
                bp[1] = bfloat4(bfloat(0.0f));
                bp[2] = bfloat4(bfloat(0.0f));
                bp[3] = bfloat4(bfloat(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm64.run(tA64, tB64, cT64);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Reuse `sA_raw` (4096 B == 32 * 32 * sizeof(float)) for sC -> keeps TG SRAM at 8 KB!
        threadgroup float* sC64 = reinterpret_cast<threadgroup float*>(sA_raw);
        auto tC64 = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sC64, dextents<int, 2>(BN, BM));
        cT64.store(tC64);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < BM * BN; idx += 128) {
            uint orow = idx / BN;
            uint ocol = idx % BN;
            uint ogr = row0 + orow;
            uint ogc = col0 + ocol;
            if (ogr < m_dim && ogc < n_dim) {
                float v = sC64[idx];
                if (has_bias != 0) v += float(bias[ogc]);
                y[ulong(ogr) * ulong(n_dim) + ulong(ogc)] = bfloat(v);
            }
        }
        return;
    }

    threadgroup bfloat* sA = reinterpret_cast<threadgroup bfloat*>(sA_raw);
    threadgroup bfloat* sB = reinterpret_cast<threadgroup bfloat*>(sB_raw);

    if ((k_dim % BK) == 0) {
        constexpr auto desc = matmul2d_descriptor(
            int(BM), int(BN), int(BK),
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<4>> mm;
        auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
        auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB, dextents<int, 2>(BK, BN));
        auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        bool full_m = (row0 + BM <= m_dim);
        bool full_n = (col0 + BN <= n_dim);

        for (uint k0 = 0; k0 < k_dim; k0 += BK) {
            uint g = k0 / group_size;
            for (uint idx = tid * 4; idx < BM * BK; idx += 128 * 4) {
                uint r = idx / BK;
                uint c = idx % BK;
                uint gr = row0 + r;
                uint gc = col0 + r;
                if (full_m || gr < m_dim) {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) =
                        *reinterpret_cast<device const bfloat4*>(x + ulong(gr) * ulong(k_dim) + ulong(k0 + c));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sA + idx) = bfloat4(bfloat(0.0f));
                }
                if (full_n || gc < n_dim) {
                    float sc = float(scales[ulong(gc) * ulong(num_groups) + ulong(g)]);
                    float zr = float(zeros[ulong(gc) * ulong(num_groups) + ulong(g)]);
                    device const uchar* wp = wq + ulong(gc) * ulong(packed_cols) + ulong((k0 + c) >> 1);
                    uchar b0 = wp[0];
                    uchar b1 = wp[1];
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) = bfloat4(float4(
                        fma(float(b0 & 0xFu), sc, zr),
                        fma(float(b0 >> 4), sc, zr),
                        fma(float(b1 & 0xFu), sc, zr),
                        fma(float(b1 >> 4), sc, zr)
                    ));
                } else {
                    *reinterpret_cast<threadgroup bfloat4*>(sB + idx) = bfloat4(bfloat(0.0f));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(tA, tB, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* sC = reinterpret_cast<threadgroup float*>(sA_raw);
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
                if (has_bias != 0) v += float(bias[gc]);
                y[ulong(gr) * ulong(n_dim) + ulong(gc)] = bfloat(v);
            }
        }
        return;
    }

    uint sg_row = sgitg * 8;
    uint c = lane;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        uint g = k0 / group_size;
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint k = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + k;
            sA[idx] = (gr < m_dim && gk < k_dim) ? x[ulong(gr) * ulong(k_dim) + ulong(gk)] : bfloat(0.0f);
            uint gc = col0 + r;
            if (gc < n_dim && gk < k_dim) {
                float sc = float(scales[ulong(gc) * ulong(num_groups) + ulong(g)]);
                float zr = float(zeros[ulong(gc) * ulong(num_groups) + ulong(g)]);
                uchar bv = wq[ulong(gc) * ulong(packed_cols) + ulong(gk >> 1)];
                uint q = ((gk & 1u) == 0u) ? uint(bv & 0xFu) : uint(bv >> 4);
                sB[idx] = bfloat(fma(float(q), sc, zr));
            } else {
                sB[idx] = bfloat(0.0f);
            }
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
        float bval = (has_bias != 0) ? float(bias[col0 + c]) : 0.0f;
        for (uint r = 0; r < 8; ++r) {
            uint gr = row0 + sg_row + r;
            if (gr < m_dim) {
                y[ulong(gr) * ulong(n_dim) + ulong(col0 + c)] = bfloat(acc[r] + bval);
            }
        }
    }
}

/// High-arithmetic-intensity Metal 4 NAX 4-bit affine quantized GEMM (`BM=32, BN=64, BK=64`):
/// doubles `sA` reuse vs `32x32x64`, loads 32 nibbles (`uint4`) + 1 scale/zero per thread per
/// K-step, and aliases `sC` (8 KB) over `sB_raw` (8 KB) to keep total TG SRAM at 12 KB.
/// Requires `K % 64 == 0 && group_size >= 64`.
/// Grid: `(ceil(N / 64), ceil(M / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmm_nax_4b_bn64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 64;
    constexpr uint BK = 64;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32u + lane;
    uint g_shift = ctz(group_size);
    uint num_groups = k_dim >> g_shift;
    uint packed_cols = k_dim >> 1;

    threadgroup uint4 sA_raw[BM * BK / 8];
    threadgroup uint4 sB_raw[BN * BK / 8];
    threadgroup bfloat* sA = reinterpret_cast<threadgroup bfloat*>(sA_raw);
    threadgroup bfloat* sB = reinterpret_cast<threadgroup bfloat*>(sB_raw);

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
    auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB, dextents<int, 2>(BK, BN));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint ar = tid >> 2;
    uint ac = (tid & 3u) << 4;
    uint gr = row0 + ar;
    bool valid_m = (gr < m_dim);
    uint a_off = ar * BK + ac;
    device const bfloat* x_row = valid_m ? (x + ulong(gr) * ulong(k_dim)) : x;

    uint br = tid >> 1;
    uint bc = (tid & 1u) << 5;
    uint gc = col0 + br;
    bool valid_n = (gc < n_dim);
    uint b_off = br * BK + bc;
    device const uchar* w_row = valid_n ? (wq + ulong(gc) * ulong(packed_cols)) : wq;
    device const bfloat* s_row = valid_n ? (scales + ulong(gc) * ulong(num_groups)) : scales;
    device const bfloat* z_row = valid_n ? (zeros + ulong(gc) * ulong(num_groups)) : zeros;
    bool w_u4_aligned = (((ulong)wq & 15ul) == 0ul);

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        threadgroup bfloat4* ap = reinterpret_cast<threadgroup bfloat4*>(sA + a_off);
        if (valid_m) {
            device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(x_row + k0 + ac);
            ap[0] = xp[0];
            ap[1] = xp[1];
            ap[2] = xp[2];
            ap[3] = xp[3];
        } else {
            ap[0] = bfloat4(bfloat(0.0f));
            ap[1] = bfloat4(bfloat(0.0f));
            ap[2] = bfloat4(bfloat(0.0f));
            ap[3] = bfloat4(bfloat(0.0f));
        }

        threadgroup bfloat4* bp = reinterpret_cast<threadgroup bfloat4*>(sB + b_off);
        if (valid_n) {
            uint g = k0 >> g_shift;
            float sc = float(s_row[g]);
            float zr = float(z_row[g]);
            device const uchar* wp = w_row + ((k0 + bc) >> 1);
            uint4 pk;
            if (w_u4_aligned) {
                pk = *reinterpret_cast<device const uint4*>(wp);
            } else {
                uint2 lo = *reinterpret_cast<device const uint2*>(wp);
                uint2 hi = *reinterpret_cast<device const uint2*>(wp + 8u);
                pk = uint4(lo.x, lo.y, hi.x, hi.y);
            }
            const uchar4 mask4 = uchar4(0x0Fu);
            const uchar4 sh4 = uchar4(4u);
            uchar4 b0 = as_type<uchar4>(pk.x);
            float4 l0 = fma(float4(b0 & mask4), sc, zr);
            float4 h0 = fma(float4(b0 >> sh4), sc, zr);
            bp[0] = bfloat4(float4(l0.x, h0.x, l0.y, h0.y));
            bp[1] = bfloat4(float4(l0.z, h0.z, l0.w, h0.w));
            uchar4 b1 = as_type<uchar4>(pk.y);
            float4 l1 = fma(float4(b1 & mask4), sc, zr);
            float4 h1 = fma(float4(b1 >> sh4), sc, zr);
            bp[2] = bfloat4(float4(l1.x, h1.x, l1.y, h1.y));
            bp[3] = bfloat4(float4(l1.z, h1.z, l1.w, h1.w));
            uchar4 b2 = as_type<uchar4>(pk.z);
            float4 l2 = fma(float4(b2 & mask4), sc, zr);
            float4 h2 = fma(float4(b2 >> sh4), sc, zr);
            bp[4] = bfloat4(float4(l2.x, h2.x, l2.y, h2.y));
            bp[5] = bfloat4(float4(l2.z, h2.z, l2.w, h2.w));
            uchar4 b3 = as_type<uchar4>(pk.w);
            float4 l3 = fma(float4(b3 & mask4), sc, zr);
            float4 h3 = fma(float4(b3 >> sh4), sc, zr);
            bp[6] = bfloat4(float4(l3.x, h3.x, l3.y, h3.y));
            bp[7] = bfloat4(float4(l3.z, h3.z, l3.w, h3.w));
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) bp[i] = bfloat4(bfloat(0.0f));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Alias `sC` (32 * 64 * 4 = 8192 B) over `sB_raw` (8192 B) -> 12 KB total TG SRAM!
    threadgroup float* sC = reinterpret_cast<threadgroup float*>(sB_raw);
    auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sC, dextents<int, 2>(BN, BM));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint orow = idx / BN;
        uint ocol = idx % BN;
        uint ogr = row0 + orow;
        uint ogc = col0 + ocol;
        if (ogr < m_dim && ogc < n_dim) {
            float v = sC[idx];
            if (has_bias != 0u) v += float(bias[ogc]);
            y[ulong(ogr) * ulong(n_dim) + ulong(ogc)] = bfloat(v);
        }
    }
}

/// Metal 4 NAX 8-bit MLX affine `32x64x64` (`BM=32, BN=64, BK=64`) matmul (`clade:DES-597`):
/// doubles `sA` reuse vs `32x32x32`, halves K-loop barriers, loads 32 bytes (`2x uint4`) + 1
/// scale/zero per thread per K-step, and aliases `sC` (8 KB) over `sB_raw` (8 KB) -> 12 KB SRAM.
/// Requires `K % 64 == 0 && group_size >= 64`.
/// Grid: `(ceil(N / 64), ceil(M / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmm_nax_8b_bn64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 64;
    constexpr uint BK = 64;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32u + lane;
    uint g_shift = ctz(group_size);
    uint num_groups = k_dim >> g_shift;

    threadgroup uint4 sA_raw[BM * BK / 8];
    threadgroup uint4 sB_raw[BN * BK / 8];
    threadgroup bfloat* sA = reinterpret_cast<threadgroup bfloat*>(sA_raw);
    threadgroup bfloat* sB = reinterpret_cast<threadgroup bfloat*>(sB_raw);

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sA, dextents<int, 2>(BK, BM));
    auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sB, dextents<int, 2>(BK, BN));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint ar = tid >> 2;
    uint ac = (tid & 3u) << 4;
    uint gr = row0 + ar;
    bool valid_m = (gr < m_dim);
    uint a_off = ar * BK + ac;
    device const bfloat* x_row = valid_m ? (x + ulong(gr) * ulong(k_dim)) : x;

    uint br = tid >> 1;
    uint bc = (tid & 1u) << 5;
    uint gc = col0 + br;
    bool valid_n = (gc < n_dim);
    uint b_off = br * BK + bc;
    device const uchar* w_row = valid_n ? (wq + ulong(gc) * ulong(k_dim)) : wq;
    device const bfloat* s_row = valid_n ? (scales + ulong(gc) * ulong(num_groups)) : scales;
    device const bfloat* z_row = valid_n ? (zeros + ulong(gc) * ulong(num_groups)) : zeros;

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        threadgroup bfloat4* ap = reinterpret_cast<threadgroup bfloat4*>(sA + a_off);
        if (valid_m) {
            device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(x_row + k0 + ac);
            ap[0] = xp[0];
            ap[1] = xp[1];
            ap[2] = xp[2];
            ap[3] = xp[3];
        } else {
            ap[0] = bfloat4(bfloat(0.0f));
            ap[1] = bfloat4(bfloat(0.0f));
            ap[2] = bfloat4(bfloat(0.0f));
            ap[3] = bfloat4(bfloat(0.0f));
        }

        threadgroup bfloat4* bp = reinterpret_cast<threadgroup bfloat4*>(sB + b_off);
        if (valid_n) {
            uint g = k0 >> g_shift;
            float sc = float(s_row[g]);
            float zr = float(z_row[g]);
            device const uchar4* wp = reinterpret_cast<device const uchar4*>(w_row + k0 + bc);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                uchar4 q = wp[i];
                bp[i] = bfloat4(fma(float4(q), sc, zr));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) bp[i] = bfloat4(bfloat(0.0f));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sC = reinterpret_cast<threadgroup float*>(sB_raw);
    auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(sC, dextents<int, 2>(BN, BM));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint orow = idx / BN;
        uint ocol = idx % BN;
        uint ogr = row0 + orow;
        uint ogc = col0 + ocol;
        if (ogr < m_dim && ogc < n_dim) {
            float v = sC[idx];
            if (has_bias != 0u) v += float(bias[ogc]);
            y[ulong(ogr) * ulong(n_dim) + ulong(ogc)] = bfloat(v);
        }
    }
}

static inline void qmm_dequant_4b_32(
    device const uchar* wp,
    bool w_u4_aligned,
    float sc,
    float zr,
    threadgroup bfloat4* bp
) {
    uint4 pk;
    if (w_u4_aligned) {
        pk = *reinterpret_cast<device const uint4*>(wp);
    } else {
        uint2 lo = *reinterpret_cast<device const uint2*>(wp);
        uint2 hi = *reinterpret_cast<device const uint2*>(wp + 8u);
        pk = uint4(lo.x, lo.y, hi.x, hi.y);
    }
    const uchar4 mask4 = uchar4(0x0Fu);
    const uchar4 sh4 = uchar4(4u);
    uchar4 b0 = as_type<uchar4>(pk.x);
    float4 l0 = fma(float4(b0 & mask4), sc, zr);
    float4 h0 = fma(float4(b0 >> sh4), sc, zr);
    bp[0] = bfloat4(float4(l0.x, h0.x, l0.y, h0.y));
    bp[1] = bfloat4(float4(l0.z, h0.z, l0.w, h0.w));
    uchar4 b1 = as_type<uchar4>(pk.y);
    float4 l1 = fma(float4(b1 & mask4), sc, zr);
    float4 h1 = fma(float4(b1 >> sh4), sc, zr);
    bp[2] = bfloat4(float4(l1.x, h1.x, l1.y, h1.y));
    bp[3] = bfloat4(float4(l1.z, h1.z, l1.w, h1.w));
    uchar4 b2 = as_type<uchar4>(pk.z);
    float4 l2 = fma(float4(b2 & mask4), sc, zr);
    float4 h2 = fma(float4(b2 >> sh4), sc, zr);
    bp[4] = bfloat4(float4(l2.x, h2.x, l2.y, h2.y));
    bp[5] = bfloat4(float4(l2.z, h2.z, l2.w, h2.w));
    uchar4 b3 = as_type<uchar4>(pk.w);
    float4 l3 = fma(float4(b3 & mask4), sc, zr);
    float4 h3 = fma(float4(b3 >> sh4), sc, zr);
    bp[6] = bfloat4(float4(l3.x, h3.x, l3.y, h3.y));
    bp[7] = bfloat4(float4(l3.z, h3.z, l3.w, h3.w));
}

static inline void qmm_dequant_8b_32(
    device const uchar* wp,
    float sc,
    float zr,
    threadgroup bfloat4* bp
) {
    device const uchar4* q4 = reinterpret_cast<device const uchar4*>(wp);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        bp[i] = bfloat4(fma(float4(q4[i]), sc, zr));
    }
}

/// Zero-barrier per-simdgroup Metal 4.1 NAX affine Q4/Q8 GEMM (`BM=64, BN=64, BK=64`, `BN_SG=16`).
/// - Direct `DevBf16Tensor` for `tA` (zero `sA` copy, zero `sA` SRAM).
/// - Single M-tile for all `M <= 64` (halves weight DRAM reads and dequant ALU vs `BM=32`).
/// - Independent `execution_simdgroup` per 16-col slice -> zero `threadgroup_barrier` in K-loop
///   and only 8 KB total TG SRAM (`4 x 2 KB`), with direct cooperative-tensor stores to `y`.
/// Grid: `(ceil(N / 64), ceil(M / 64), 1)`, Threadgroup: `(128, 1, 1)`.
template <uint BITS, uint BM>
static inline void qmm_nax_sg_impl(
    device const bfloat* x,
    device const uchar* wq,
    device const bfloat* scales,
    device const bfloat* zeros,
    device const bfloat* bias,
    device bfloat* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias,
    uint2 tgid,
    uint sgitg,
    uint lane,
    threadgroup bfloat* sB_sg
) {
    constexpr uint BN_SG = 16u;
    constexpr uint BK = 64u;

    uint row0 = tgid.y * BM;
    uint col0_sg = tgid.x * 64u + sgitg * BN_SG;
    if (row0 >= m_dim || col0_sg >= n_dim) return;

    int m_rem = int(min(BM, m_dim - row0));
    uint g_shift = ctz(group_size);
    uint num_groups = k_dim >> g_shift;
    uint row_stride = (BITS == 4u) ? (k_dim >> 1) : k_dim;
    bool w_u4_aligned = (((ulong)wq & 15ul) == 0ul);

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN_SG), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> mm;
    auto tB = TgBf16Tensor(sB_sg, dextents<int, 2>(int(BK), int(BN_SG)));
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, TgBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint br = lane >> 1;
    uint bc = (lane & 1u) << 5;
    uint gc = col0_sg + br;
    bool valid_n = (gc < n_dim);
    threadgroup bfloat4* bp = reinterpret_cast<threadgroup bfloat4*>(sB_sg + br * BK + bc);
    device const uchar* w_row = valid_n ? (wq + ulong(gc) * ulong(row_stride)) : wq;
    device const bfloat* s_row = valid_n ? (scales + ulong(gc) * ulong(num_groups)) : scales;
    device const bfloat* z_row = valid_n ? (zeros + ulong(gc) * ulong(num_groups)) : zeros;
    device bfloat* x_base = const_cast<device bfloat*>(x) + size_t(row0) * size_t(k_dim);

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        if (valid_n) {
            uint g = k0 >> g_shift;
            float sc = float(s_row[g]);
            float zr = float(z_row[g]);
            if (BITS == 4u) {
                qmm_dequant_4b_32(w_row + ((k0 + bc) >> 1), w_u4_aligned, sc, zr, bp);
            } else {
                qmm_dequant_8b_32(w_row + (k0 + bc), sc, zr, bp);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) bp[i] = bfloat4(bfloat(0.0f));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = DevBf16Tensor(x_base + k0, dextents<int, 2>(int(BK), m_rem), array<int, 2>{1, int(k_dim)});
        mm.run(tA, tB, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0_sg + uint(coord[0]);
            if (gm < m_dim && gn < n_dim) {
                float v = cT[i];
                if (has_bias != 0u) v += float(bias[gn]);
                y[size_t(gm) * size_t(n_dim) + size_t(gn)] = bfloat(v);
            }
        }
    }
}

/// 4-way intra-threadgroup Split-K Metal 4.1 NAX affine Q4/Q8 GEMM (`BM=64, BN=16, BK=64`).
/// Eliminates tail stalls on narrow-N / large-K projections (`o_proj`, `down_proj` N=1536, K=6144)
/// with zero `threadgroup_barrier` inside the K-loop and 16 KB aliased TG SRAM.
/// Grid: `(ceil(N / 16), ceil(M / 64), 1)`, Threadgroup: `(128, 1, 1)`.
template <uint BITS, uint BM>
static inline void qmm_nax_splitk_impl(
    device const bfloat* x,
    device const uchar* wq,
    device const bfloat* scales,
    device const bfloat* zeros,
    device const bfloat* bias,
    device bfloat* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias,
    uint2 tgid,
    uint sgitg,
    uint lane,
    threadgroup float* shared_f32
) {
    constexpr uint BN = 16u;
    constexpr uint BK = 64u;
    constexpr uint TILE = BM * BN;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    int m_rem = int(min(BM, m_dim - row0));
    uint g_shift = ctz(group_size);
    uint num_groups = k_dim >> g_shift;
    uint row_stride = (BITS == 4u) ? (k_dim >> 1) : k_dim;
    bool w_u4_aligned = (((ulong)wq & 15ul) == 0ul);

    // 16 KB shared buffer: holds 4 x 2 KB `sB_sg` during K-loop, then 4 x 4 KB `partial` at end.
    threadgroup bfloat* sB_sg = reinterpret_cast<threadgroup bfloat*>(shared_f32) + sgitg * (BN * BK);

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroup> mm;
    auto tB = TgBf16Tensor(sB_sg, dextents<int, 2>(int(BK), int(BN)));
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, TgBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint br = lane >> 1;
    uint bc = (lane & 1u) << 5;
    uint gc = col0 + br;
    bool valid_n = (gc < n_dim);
    threadgroup bfloat4* bp = reinterpret_cast<threadgroup bfloat4*>(sB_sg + br * BK + bc);
    device const uchar* w_row = valid_n ? (wq + ulong(gc) * ulong(row_stride)) : wq;
    device const bfloat* s_row = valid_n ? (scales + ulong(gc) * ulong(num_groups)) : scales;
    device const bfloat* z_row = valid_n ? (zeros + ulong(gc) * ulong(num_groups)) : zeros;
    device bfloat* x_base = const_cast<device bfloat*>(x) + size_t(row0) * size_t(k_dim);

    for (uint k0 = sgitg * BK; k0 < k_dim; k0 += 4u * BK) {
        if (valid_n) {
            uint g = k0 >> g_shift;
            float sc = float(s_row[g]);
            float zr = float(z_row[g]);
            if (BITS == 4u) {
                qmm_dequant_4b_32(w_row + ((k0 + bc) >> 1), w_u4_aligned, sc, zr, bp);
            } else {
                qmm_dequant_8b_32(w_row + (k0 + bc), sc, zr, bp);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) bp[i] = bfloat4(bfloat(0.0f));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = DevBf16Tensor(x_base + k0, dextents<int, 2>(int(BK), m_rem), array<int, 2>{1, int(k_dim)});
        mm.run(tA, tB, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = sgitg * TILE;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            shared_f32[sg_off + uint(coord[1]) * BN + uint(coord[0])] = cT[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tid = sgitg * 32u + lane;
    for (uint idx = tid; idx < TILE; idx += 128u) {
        uint lm = idx / BN;
        uint ln = idx % BN;
        uint gm = row0 + lm;
        uint gn = col0 + ln;
        if (gm < m_dim && gn < n_dim) {
            float v = shared_f32[idx]
                    + shared_f32[TILE + idx]
                    + shared_f32[2u * TILE + idx]
                    + shared_f32[3u * TILE + idx];
            if (has_bias != 0u) v += float(bias[gn]);
            y[size_t(gm) * size_t(n_dim) + size_t(gn)] = bfloat(v);
        }
    }
}

kernel void qmm_nax_4b_m64_sg(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint4 sB_all[4][16 * 64 / 8];
    qmm_nax_sg_impl<4u, 64u>(
        x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, tgid, sgitg, lane,
        reinterpret_cast<threadgroup bfloat*>(sB_all[sgitg])
    );
}

kernel void qmm_nax_8b_m64_sg(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint4 sB_all[4][16 * 64 / 8];
    qmm_nax_sg_impl<8u, 64u>(
        x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, tgid, sgitg, lane,
        reinterpret_cast<threadgroup bfloat*>(sB_all[sgitg])
    );
}

kernel void qmm_nax_4b_m48_sg(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint4 sB_all[4][16 * 64 / 8];
    qmm_nax_sg_impl<4u, 48u>(
        x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, tgid, sgitg, lane,
        reinterpret_cast<threadgroup bfloat*>(sB_all[sgitg])
    );
}

kernel void qmm_nax_8b_m48_sg(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint4 sB_all[4][16 * 64 / 8];
    qmm_nax_sg_impl<8u, 48u>(
        x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, tgid, sgitg, lane,
        reinterpret_cast<threadgroup bfloat*>(sB_all[sgitg])
    );
}

kernel void qmm_nax_4b_m64_splitk(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared_f32[4 * 64 * 16];
    qmm_nax_splitk_impl<4u, 64u>(
        x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, tgid, sgitg, lane,
        shared_f32
    );
}

kernel void qmm_nax_8b_m64_splitk(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared_f32[4 * 64 * 16];
    qmm_nax_splitk_impl<8u, 64u>(
        x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, tgid, sgitg, lane,
        shared_f32
    );
}

kernel void qmm_nax_4b_m48_splitk(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared_f32[4 * 48 * 16];
    qmm_nax_splitk_impl<4u, 48u>(
        x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, tgid, sgitg, lane,
        shared_f32
    );
}

kernel void qmm_nax_8b_m48_splitk(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared_f32[4 * 48 * 16];
    qmm_nax_splitk_impl<8u, 48u>(
        x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, tgid, sgitg, lane,
        shared_f32
    );
}

kernel void qmm_nax_4b_m32_sg(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint4 sB_all[4][16 * 64 / 8];
    qmm_nax_sg_impl<4u, 32u>(
        x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, tgid, sgitg, lane,
        reinterpret_cast<threadgroup bfloat*>(sB_all[sgitg])
    );
}

kernel void qmm_nax_8b_m32_sg(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint4 sB_all[4][16 * 64 / 8];
    qmm_nax_sg_impl<8u, 32u>(
        x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, tgid, sgitg, lane,
        reinterpret_cast<threadgroup bfloat*>(sB_all[sgitg])
    );
}

kernel void qmm_nax_4b_m32_splitk(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared_f32[4 * 32 * 16];
    qmm_nax_splitk_impl<4u, 32u>(
        x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, tgid, sgitg, lane,
        shared_f32
    );
}

kernel void qmm_nax_8b_m32_splitk(
    device const bfloat* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device const bfloat* zeros [[buffer(3)]],
    device const bfloat* bias [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant uint& m_dim [[buffer(6)]],
    constant uint& k_dim [[buffer(7)]],
    constant uint& n_dim [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float shared_f32[4 * 32 * 16];
    qmm_nax_splitk_impl<8u, 32u>(
        x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, tgid, sgitg, lane,
        shared_f32
    );
}
#endif

// ============================================================================
// Embedding Lookups (Dense BF16 + MLX Affine 8-bit / 4-bit)
// ============================================================================

kernel void embed_lookup_bf16(
    device const int* ids [[buffer(0)]],
    device const bf16_t* table [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& seq_len [[buffer(3)]],
    constant uint& embed_dim [[buffer(4)]],
    constant uint& vocab_size [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= seq_len || col >= embed_dim) return;
    int raw_id = ids[row];
    uint id = (raw_id >= 0 && uint(raw_id) < vocab_size) ? uint(raw_id) : 0u;
    float v = bf16_to_f32(table[(ulong)id * (ulong)embed_dim + (ulong)col]) * scale;
    out[(ulong)row * (ulong)embed_dim + (ulong)col] = f32_to_bf16(v);
}

kernel void embed_lookup_q8(
    device const int* ids [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device bf16_t* out [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& embed_dim [[buffer(6)]],
    constant uint& vocab_size [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= seq_len || col >= embed_dim) return;
    int raw_id = ids[row];
    uint id = (raw_id >= 0 && uint(raw_id) < vocab_size) ? uint(raw_id) : 0u;
    uint num_groups = embed_dim / group_size;
    uint g = col / group_size;
    float sc = bf16_to_f32(scales[(ulong)id * (ulong)num_groups + (ulong)g]);
    float zr = bf16_to_f32(zeros[(ulong)id * (ulong)num_groups + (ulong)g]);
    uchar q = wq[(ulong)id * (ulong)embed_dim + (ulong)col];
    out[(ulong)row * (ulong)embed_dim + (ulong)col] = f32_to_bf16(fma(float(q), sc, zr) * scale);
}

kernel void embed_lookup_q4(
    device const int* ids [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device bf16_t* out [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& embed_dim [[buffer(6)]],
    constant uint& vocab_size [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= seq_len || col >= embed_dim) return;
    int raw_id = ids[row];
    uint id = (raw_id >= 0 && uint(raw_id) < vocab_size) ? uint(raw_id) : 0u;
    uint num_groups = embed_dim / group_size;
    uint packed_cols = embed_dim >> 1;
    uint g = col / group_size;
    float sc = bf16_to_f32(scales[(ulong)id * (ulong)num_groups + (ulong)g]);
    float zr = bf16_to_f32(zeros[(ulong)id * (ulong)num_groups + (ulong)g]);
    uchar bv = wq[(ulong)id * (ulong)packed_cols + (ulong)(col >> 1)];
    uint q = ((col & 1u) == 0u) ? uint(bv & 0xFu) : uint(bv >> 4);
    out[(ulong)row * (ulong)embed_dim + (ulong)col] = f32_to_bf16(fma(float(q), sc, zr) * scale);
}

// ============================================================================
// Normalization, Activations, Elementwise, Layout & CFM Helpers
// ============================================================================

/// Per-row RMSNorm: y = weight * (x * rsqrt(mean(x^2) + eps)).
kernel void rmsnorm_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* weight [[buffer(1)]],
    device bf16_t* y [[buffer(2)]],
    constant uint& d_dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float partial[8];
    uint sg = tid / 32;
    uint lane = tid % 32;

    device const bf16_t* xr = x + (ulong)row * (ulong)d_dim;
    device bf16_t* yr = y + (ulong)row * (ulong)d_dim;

    float sum_sq = 0.0f;
    for (uint i = tid; i < d_dim; i += tg_size) {
        float v = bf16_to_f32(xr[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0) partial[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sg = (tg_size + 31) / 32;
    if (tid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < num_sg; ++s) total += partial[s];
        partial[0] = rsqrt(total / float(d_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = partial[0];

    for (uint i = tid; i < d_dim; i += tg_size) {
        yr[i] = f32_to_bf16(bf16_to_f32(weight[i]) * (bf16_to_f32(xr[i]) * inv_rms));
    }
}

/// Fused scaled residual add + RMSNorm:
///   `res_out[r, c] = a[r, c] + scale * b[r, c]`
///   `norm_out[r, c] = weight[c] * rmsnorm(res_out[r], eps)`
/// `res_out` may safely alias `a`.
kernel void add_rmsnorm_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device const bf16_t* weight [[buffer(2)]],
    device bf16_t* res_out [[buffer(3)]],
    device bf16_t* norm_out [[buffer(4)]],
    constant float& scale [[buffer(5)]],
    constant uint& d_dim [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float partial[8];
    uint sg = tid / 32;
    uint lane = tid % 32;

    ulong base = (ulong)row * (ulong)d_dim;
    device const bf16_t* ar = a + base;
    device const bf16_t* br = b + base;
    device bf16_t* rr = res_out + base;
    device bf16_t* nr = norm_out + base;

    float sum_sq = 0.0f;
    // Register-cache up to 8 elements/thread (`d_dim <= 2048` at `tg_size == 256`), eliminating
    // the second global memory read of `res_out` on hot Transformer hidden sizes (1536, 2048).
    if (d_dim <= tg_size * 8u) {
        float cached[8];
        uint n_local = 0u;
        for (uint i = tid; i < d_dim; i += tg_size) {
            float v = fma(scale, bf16_to_f32(br[i]), bf16_to_f32(ar[i]));
            bf16_t vb = f32_to_bf16(v);
            rr[i] = vb;
            // Cache the BF16-rounded residual so the register-cached fast path stays
            // bit-exact with the `d_dim > tg_size * 8` branch and unfused add + rmsnorm.
            cached[n_local++] = bf16_to_f32(vb);
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0) partial[sg] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint num_sg = (tg_size + 31) / 32;
        if (tid == 0) {
            float total = 0.0f;
            for (uint s = 0; s < num_sg; ++s) total += partial[s];
            partial[0] = rsqrt(total / float(d_dim) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = partial[0];

        uint idx = 0u;
        for (uint i = tid; i < d_dim; i += tg_size) {
            nr[i] = f32_to_bf16(bf16_to_f32(weight[i]) * (cached[idx++] * inv_rms));
        }
    } else {
        for (uint i = tid; i < d_dim; i += tg_size) {
            float v = fma(scale, bf16_to_f32(br[i]), bf16_to_f32(ar[i]));
            rr[i] = f32_to_bf16(v);
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0) partial[sg] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint num_sg = (tg_size + 31) / 32;
        if (tid == 0) {
            float total = 0.0f;
            for (uint s = 0; s < num_sg; ++s) total += partial[s];
            partial[0] = rsqrt(total / float(d_dim) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = partial[0];

        for (uint i = tid; i < d_dim; i += tg_size) {
            nr[i] = f32_to_bf16(bf16_to_f32(weight[i]) * (bf16_to_f32(rr[i]) * inv_rms));
        }
    }
}

/// Fused split SwiGLU from concatenated `[rows, 2 * inter]` Gate+Up output:
///   `out[r, c] = silu(gate_up[r, c]) * gate_up[r, inter + c]`.
kernel void swiglu_split_bf16(
    device const bf16_t* gate_up [[buffer(0)]],
    device bf16_t* out [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& inter [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= inter || r >= rows) return;
    ulong src_base = (ulong)r * (ulong)(inter * 2u);
    float g = bf16_to_f32(gate_up[src_base + (ulong)c]);
    float u = bf16_to_f32(gate_up[src_base + (ulong)(inter + c)]);
    // Keep precise::exp to maintain bit-exact parity with swiglu_bf16 and CUDA/CPU paths.
    float s = (g >= -80.0f) ? (g / (1.0f + precise::exp(-g))) : 0.0f;
    out[(ulong)r * (ulong)inter + (ulong)c] = f32_to_bf16(s * u);
}

kernel void swiglu_bf16(
    device const bf16_t* gate [[buffer(0)]],
    device const bf16_t* up [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float g = bf16_to_f32(gate[gid]);
    // Clamp negative exponent input so exp(-g) never overflows to +inf under -ffast-math.
    float s = (g >= -80.0f) ? (g / (1.0f + precise::exp(-g))) : 0.0f;
    out[gid] = f32_to_bf16(s * bf16_to_f32(up[gid]));
}

kernel void geglu_bf16(
    device const bf16_t* gate [[buffer(0)]],
    device const bf16_t* up [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float K = 0.044715f;
    float g = bf16_to_f32(gate[gid]);
    float inner = clamp(fma(K, g * g * g, g) * SQRT_2_OVER_PI, -15.0f, 15.0f);
    float gelu = 0.5f * g * (1.0f + tanh(inner));
    out[gid] = f32_to_bf16(gelu * bf16_to_f32(up[gid]));
}

kernel void geglu_bwd_bf16(
    device const bf16_t* gate [[buffer(0)]],
    device const bf16_t* up [[buffer(1)]],
    device const bf16_t* dy [[buffer(2)]],
    device bf16_t* d_gate [[buffer(3)]],
    device bf16_t* d_up [[buffer(4)]],
    constant uint& count [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float K = 0.044715f;
    float g = bf16_to_f32(gate[gid]);
    float u = bf16_to_f32(up[gid]);
    float dyv = bf16_to_f32(dy[gid]);
    float g2 = g * g;
    float inner_raw = fma(K, g2 * g, g) * SQRT_2_OVER_PI;
    float inner = clamp(inner_raw, -15.0f, 15.0f);
    float t = tanh(inner);
    float gelu = 0.5f * g * (1.0f + t);
    float sech2 = (inner_raw > -15.0f && inner_raw < 15.0f) ? (1.0f - t * t) : 0.0f;
    float d_inner = SQRT_2_OVER_PI * fma(3.0f * K, g2, 1.0f);
    float gelu_grad = 0.5f * (1.0f + t) + 0.5f * g * sech2 * d_inner;
    d_gate[gid] = f32_to_bf16(dyv * u * gelu_grad);
    d_up[gid] = f32_to_bf16(dyv * gelu);
}

kernel void silu_bf16(
    device const bf16_t* x [[buffer(0)]],
    device bf16_t* out [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float v = bf16_to_f32(x[gid]);
    float s = (v >= -80.0f) ? (v / (1.0f + precise::exp(-v))) : 0.0f;
    out[gid] = f32_to_bf16(s);
}

/// Finite Scalar Quantization nonlinearity: round(tanh(x) * scale) / scale.

kernel void add_scaled_bf16(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device bf16_t* dst [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = f32_to_bf16(fma(scale, bf16_to_f32(b[gid]), bf16_to_f32(a[gid])));
}

/// Row-wise masked blend: dst[r, c] = mask_a[r] * a[r, c] + mask_b[r] * b[r, c].

kernel void f32_to_bf16(
    device const float* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = f32_to_bf16(src[gid]);
}

/// Casts BF16 to F32.
kernel void bf16_to_f32(
    device const bf16_t* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = bf16_to_f32(src[gid]);
}

// ============================================================================
// OCP FP8 E4M3FN (`torch.float8_e4m3fn`) Dequantization & On-the-Fly GEMV/GEMM
// ============================================================================

static inline float fp8_e4m3_to_f32(uchar bits) {
    uint sign = (uint(bits) & 0x80u) << 24;
    uint exp  = (uint(bits) >> 3) & 0x0Fu;
    uint mant = uint(bits) & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return as_type<float>(sign | 0x7FC00000u);
    }
    if (exp == 0u) {
        // Subnormal: mant * 2^-9 (= mant * 0.001953125f), exact in FP32 and preserves -0.0.
        float mag = float(mant) * 0.001953125f;
        return as_type<float>(sign | as_type<uint>(mag));
    }
    return as_type<float>(sign | ((exp + 120u) << 23) | (mant << 20));
}

/// Elementwise F8E4M3 -> BF16 dequantization (`scale_mode`: 0 = per-tensor, 1 = per-row `[rows]`).
kernel void fp8_e4m3_to_bf16(
    device const uchar* src [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device bf16_t* dst [[buffer(2)]],
    constant uint& k_dim [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    constant uint& scale_mode [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float sc = (scale_mode == 0u) ? scales[0] : scales[gid / k_dim];
    dst[gid] = f32_to_bf16(fp8_e4m3_to_f32(src[gid]) * sc);
}

/// Elementwise F8E4M3 -> F32 dequantization (`scale_mode`: 0 = per-tensor, 1 = per-row `[rows]`).
kernel void fp8_e4m3_to_f32(
    device const uchar* src [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& k_dim [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    constant uint& scale_mode [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float sc = (scale_mode == 0u) ? scales[0] : scales[gid / k_dim];
    dst[gid] = fp8_e4m3_to_f32(src[gid]) * sc;
}

/// On-the-fly FP8 E4M3 GEMV (`M == 1`): `y[n] = (dot(x, W_fp8[n]) * scale) + bias[n]`.
/// Grid: (ceil(N / 4), 1, 1), Threadgroup: (128, 1, 1).
kernel void fp8_gemv_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const bf16_t* bias [[buffer(3)]],
    device bf16_t* y [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& has_bias [[buffer(7)]],
    constant uint& scale_mode [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sgitg;
    if (row >= n_dim) return;

    device const uchar* w_row = w + (ulong)row * (ulong)k_dim;
    float acc = 0.0f;
    uint k4 = k_dim >> 2;
    for (uint i = tiisg; i < k4; i += 32u) {
        uint base = i << 2;
        float4 xv = bf16x4_to_f32x4(x + base);
        float4 wv = float4(
            fp8_e4m3_to_f32(w_row[base]),
            fp8_e4m3_to_f32(w_row[base + 1u]),
            fp8_e4m3_to_f32(w_row[base + 2u]),
            fp8_e4m3_to_f32(w_row[base + 3u])
        );
        acc += dot(xv, wv);
    }
    for (uint i = (k4 << 2) + tiisg; i < k_dim; i += 32u) {
        acc = fma(bf16_to_f32(x[i]), fp8_e4m3_to_f32(w_row[i]), acc);
    }
    acc = simd_sum(acc);
    if (tiisg == 0u) {
        float sc = (scale_mode == 0u) ? scales[0] : scales[row];
        float v = acc * sc;
        if (has_bias != 0u) v += bf16_to_f32(bias[row]);
        y[row] = f32_to_bf16(v);
    }
}

/// Tiled on-the-fly FP8 E4M3 GEMM (`Y[M, N] = (X[M, K] @ W_fp8[N, K]^T) * scale + bias[N]`):
/// reads 1-byte FP8 weights directly from global memory and decodes on-the-fly into threadgroup
/// memory (`bfloat4` on Metal 3.1+ `simdgroup_bfloat8x8`; `float4` on Metal 2.4/3.0).
template <uint SM, uint SN>
static inline void fp8_gemm_tiled_impl(
    device const bf16_t* x,
    device const uchar* w,
    device const float* scales,
    device const bf16_t* bias,
    device bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint scale_mode,
    uint2 tgid,
    uint sgitg,
    uint lane,
    threadgroup bf16_tg_vec_t* sA_v4,
    threadgroup bf16_tg_vec_t* sB_v4
) {
    constexpr uint BM = SM * 16;
    constexpr uint BN = SN * 16;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = BF16_GEMM_BK_PAD;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    simdgroup_float8x8 acc[SM][SN];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < SM; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < SN; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    bool x_aligned = ((k_dim & 3u) == 0u) && ((((ulong)x) & 7ul) == 0ul);
    uint r_base = tid >> 3;
    uint c_off = (tid & 7u) << 2;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
    threadgroup bfloat* sA = reinterpret_cast<threadgroup bfloat*>(sA_v4);
    threadgroup bfloat* sB = reinterpret_cast<threadgroup bfloat*>(sB_v4);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        bool full_k = (k0 + BK <= k_dim);
        #pragma clang loop unroll(full)
        for (uint step = 0; step < BM; step += 16) {
            uint r = r_base + step;
            uint gr = row0 + r;
            threadgroup bfloat* dst_a = sA + r * BK_PAD + c_off;
            if (gr < m_dim) {
                device const bfloat* xp = x + ulong(gr) * ulong(k_dim) + ulong(k0 + c_off);
                if (full_k && x_aligned) {
                    *reinterpret_cast<threadgroup bfloat4*>(dst_a) =
                        *reinterpret_cast<device const bfloat4*>(xp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c_off + i;
                        dst_a[i] = (gk < k_dim) ? xp[i] : bfloat(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup bfloat4*>(dst_a) = bfloat4(bfloat(0.0f));
            }
        }
        #pragma clang loop unroll(full)
        for (uint step = 0; step < BN; step += 16) {
            uint r = r_base + step;
            uint gc = col0 + r;
            threadgroup bfloat* dst_b = sB + r * BK_PAD + c_off;
            if (gc < n_dim) {
                device const uchar* wp = w + ulong(gc) * ulong(k_dim) + ulong(k0 + c_off);
                if (full_k) {
                    dst_b[0] = bfloat(fp8_e4m3_to_f32(wp[0]));
                    dst_b[1] = bfloat(fp8_e4m3_to_f32(wp[1]));
                    dst_b[2] = bfloat(fp8_e4m3_to_f32(wp[2]));
                    dst_b[3] = bfloat(fp8_e4m3_to_f32(wp[3]));
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c_off + i;
                        dst_b[i] = (gk < k_dim) ? bfloat(fp8_e4m3_to_f32(wp[i])) : bfloat(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup bfloat4*>(dst_b) = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_bfloat8x8 a[SM];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < SM; ++i) {
                simdgroup_load(a[i], sA + (sg_m * (SM * 8) + i * 8) * BK_PAD + kk, BK_PAD);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < SN; ++j) {
                simdgroup_bfloat8x8 bj;
                simdgroup_load(
                    bj,
                    sB + (sg_n * (SN * 8) + j * 8) * BK_PAD + kk,
                    BK_PAD,
                    ulong2(0, 0),
                    true
                );
                #pragma clang loop unroll(full)
                for (uint i = 0; i < SM; ++i) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], bj, acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* my_tile = reinterpret_cast<threadgroup float*>(sB_v4) + sgitg * 64;
#else
    threadgroup float* sA = reinterpret_cast<threadgroup float*>(sA_v4);
    threadgroup float* sB = reinterpret_cast<threadgroup float*>(sB_v4);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        bool full_k = (k0 + BK <= k_dim);
        #pragma clang loop unroll(full)
        for (uint step = 0; step < BM; step += 16) {
            uint r = r_base + step;
            uint gr = row0 + r;
            threadgroup float* dst_a = sA + r * BK_PAD + c_off;
            if (gr < m_dim) {
                device const bf16_t* xp = x + ulong(gr) * ulong(k_dim) + ulong(k0 + c_off);
                if (full_k && x_aligned) {
                    *reinterpret_cast<threadgroup float4*>(dst_a) = bf16x4_to_f32x4(xp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c_off + i;
                        dst_a[i] = (gk < k_dim) ? bf16_to_f32(xp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_a) = float4(0.0f);
            }
        }
        #pragma clang loop unroll(full)
        for (uint step = 0; step < BN; step += 16) {
            uint r = r_base + step;
            uint gc = col0 + r;
            threadgroup float* dst_b = sB + r * BK_PAD + c_off;
            if (gc < n_dim) {
                device const uchar* wp = w + ulong(gc) * ulong(k_dim) + ulong(k0 + c_off);
                if (full_k) {
                    dst_b[0] = fp8_e4m3_to_f32(wp[0]);
                    dst_b[1] = fp8_e4m3_to_f32(wp[1]);
                    dst_b[2] = fp8_e4m3_to_f32(wp[2]);
                    dst_b[3] = fp8_e4m3_to_f32(wp[3]);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        uint gk = k0 + c_off + i;
                        dst_b[i] = (gk < k_dim) ? fp8_e4m3_to_f32(wp[i]) : 0.0f;
                    }
                }
            } else {
                *reinterpret_cast<threadgroup float4*>(dst_b) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[SM];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < SM; ++i) {
                simdgroup_load(a[i], sA + (sg_m * (SM * 8) + i * 8) * BK_PAD + kk, BK_PAD);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < SN; ++j) {
                simdgroup_float8x8 bj;
                simdgroup_load(
                    bj,
                    sB + (sg_n * (SN * 8) + j * 8) * BK_PAD + kk,
                    BK_PAD,
                    ulong2(0, 0),
                    true
                );
                #pragma clang loop unroll(full)
                for (uint i = 0; i < SM; ++i) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], bj, acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* my_tile = sB + sgitg * 64;
#endif

    float tensor_scale = (scale_mode == 0u) ? scales[0] : 1.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < SM; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < SN; ++j) {
            simdgroup_store(acc[i][j], my_tile, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint base_r = row0 + sg_m * (SM * 8) + i * 8;
            uint base_c = col0 + sg_n * (SN * 8) + j * 8;
            for (uint elem = lane; elem < 64u; elem += 32u) {
                uint rr = base_r + (elem >> 3);
                uint cc = base_c + (elem & 7u);
                if (rr < m_dim && cc < n_dim) {
                    float sc = (scale_mode == 0u) ? tensor_scale : scales[cc];
                    float v = my_tile[elem] * sc;
                    if (has_bias != 0u) v += bf16_to_f32(bias[cc]);
                    y[ulong(rr) * ulong(n_dim) + ulong(cc)] = f32_to_bf16(v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void fp8_gemm_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const bf16_t* bias [[buffer(3)]],
    device bf16_t* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    constant uint& scale_mode [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bf16_tg_vec_t sA_v4[32 * (BF16_GEMM_BK_PAD / 4)];
    threadgroup bf16_tg_vec_t sB_v4[32 * (BF16_GEMM_BK_PAD / 4)];
    fp8_gemm_tiled_impl<2, 2>(
        x, w, scales, bias, y, m_dim, k_dim, n_dim, has_bias, scale_mode, tgid, sgitg, lane,
        sA_v4, sB_v4
    );
}

kernel void fp8_gemm_bf16_bm64(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const bf16_t* bias [[buffer(3)]],
    device bf16_t* y [[buffer(4)]],
    constant uint& m_dim [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    constant uint& scale_mode [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bf16_tg_vec_t sA_v4[64 * (BF16_GEMM_BK_PAD / 4)];
    threadgroup bf16_tg_vec_t sB_v4[64 * (BF16_GEMM_BK_PAD / 4)];
    fp8_gemm_tiled_impl<4, 4>(
        x, w, scales, bias, y, m_dim, k_dim, n_dim, has_bias, scale_mode, tgid, sgitg, lane,
        sA_v4, sB_v4
    );
}

// ============================================================================
// Fused Single-Token Quantized Gate+Up GeGLU (`clade:DES-479`)
// ============================================================================

inline float tensa_gelu_tanh_f32(float g) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float K = 0.044715f;
    float inner = clamp(fma(K, g * g * g, g) * SQRT_2_OVER_PI, -15.0f, 15.0f);
    return 0.5f * g * (1.0f + tanh(inner));
}

/// Fused M == 1 8-bit MLX affine gate+up projection + GeGLU:
/// `w` stores `[gate (0..N); up (N..2*N)]`, `y[n] = gelu_tanh(bf16(gate[n])) * bf16(up[n])`.
/// 2 output rows / simdgroup (8 output rows / TG).
/// Grid: `(ceil(N / 8), 1, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmv_geglu_8b(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device bf16_t* y [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& group_size [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;

    uint num_groups = k_dim / group_size;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, n_dim - 1u);
    uint u0 = r0 + n_dim;
    uint u1 = r1 + n_dim;

    device const uchar* wg0 = wq + (ulong)r0 * (ulong)k_dim;
    device const uchar* wg1 = wq + (ulong)r1 * (ulong)k_dim;
    device const uchar* wu0 = wq + (ulong)u0 * (ulong)k_dim;
    device const uchar* wu1 = wq + (ulong)u1 * (ulong)k_dim;

    device const bf16_t* sg0 = scales + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* sg1 = scales + (ulong)r1 * (ulong)num_groups;
    device const bf16_t* su0 = scales + (ulong)u0 * (ulong)num_groups;
    device const bf16_t* su1 = scales + (ulong)u1 * (ulong)num_groups;

    device const bf16_t* zg0 = zeros + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* zg1 = zeros + (ulong)r1 * (ulong)num_groups;
    device const bf16_t* zu0 = zeros + (ulong)u0 * (ulong)num_groups;
    device const bf16_t* zu1 = zeros + (ulong)u1 * (ulong)num_groups;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;

    bool ptrs_aligned = ((((ulong)x) & 7ul) == 0ul) && ((((ulong)wq) & 3ul) == 0ul);
    if (ptrs_aligned && (group_size == 64u || group_size == 32u || group_size == 128u)) {
        uint lanes_per_grp = group_size >> 3;
        uint grps_per_step = 32u / lanes_per_grp;
        uint g_sub = tiisg / lanes_per_grp;
        uint l_off = (tiisg & (lanes_per_grp - 1u)) << 3;
        for (uint g = g_sub; g < num_groups; g += grps_per_step) {
            uint idx = g * group_size + l_off;
            float4 xa = bf16x4_to_f32x4(x + idx);
            float4 xb = bf16x4_to_f32x4(x + idx + 4u);
            float xsum = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);

            uchar4 qg0a = *reinterpret_cast<device const uchar4*>(wg0 + idx);
            uchar4 qg0b = *reinterpret_cast<device const uchar4*>(wg0 + idx + 4u);
            uchar4 qg1a = *reinterpret_cast<device const uchar4*>(wg1 + idx);
            uchar4 qg1b = *reinterpret_cast<device const uchar4*>(wg1 + idx + 4u);
            uchar4 qu0a = *reinterpret_cast<device const uchar4*>(wu0 + idx);
            uchar4 qu0b = *reinterpret_cast<device const uchar4*>(wu0 + idx + 4u);
            uchar4 qu1a = *reinterpret_cast<device const uchar4*>(wu1 + idx);
            uchar4 qu1b = *reinterpret_cast<device const uchar4*>(wu1 + idx + 4u);

            ga0 = fma(dot(xa, float4(qg0a)) + dot(xb, float4(qg0b)), bf16_to_f32(sg0[g]), fma(xsum, bf16_to_f32(zg0[g]), ga0));
            ga1 = fma(dot(xa, float4(qg1a)) + dot(xb, float4(qg1b)), bf16_to_f32(sg1[g]), fma(xsum, bf16_to_f32(zg1[g]), ga1));
            ua0 = fma(dot(xa, float4(qu0a)) + dot(xb, float4(qu0b)), bf16_to_f32(su0[g]), fma(xsum, bf16_to_f32(zu0[g]), ua0));
            ua1 = fma(dot(xa, float4(qu1a)) + dot(xb, float4(qu1b)), bf16_to_f32(su1[g]), fma(xsum, bf16_to_f32(zu1[g]), ua1));
        }
    } else {
        for (uint g = 0u; g < num_groups; ++g) {
            float gsc0 = bf16_to_f32(sg0[g]), gzr0 = bf16_to_f32(zg0[g]);
            float gsc1 = bf16_to_f32(sg1[g]), gzr1 = bf16_to_f32(zg1[g]);
            float usc0 = bf16_to_f32(su0[g]), uzr0 = bf16_to_f32(zu0[g]);
            float usc1 = bf16_to_f32(su1[g]), uzr1 = bf16_to_f32(zu1[g]);
            uint k0 = g * group_size;
            for (uint kk = tiisg; kk < group_size; kk += 32u) {
                uint idx = k0 + kk;
                float xv = bf16_to_f32(x[idx]);
                ga0 = fma(xv, fma(float(wg0[idx]), gsc0, gzr0), ga0);
                ga1 = fma(xv, fma(float(wg1[idx]), gsc1, gzr1), ga1);
                ua0 = fma(xv, fma(float(wu0[idx]), usc0, uzr0), ua0);
                ua1 = fma(xv, fma(float(wu1[idx]), usc1, uzr1), ua1);
            }
        }
    }

    ga0 = simd_sum(ga0);
    ga1 = simd_sum(ga1);
    ua0 = simd_sum(ua0);
    ua1 = simd_sum(ua1);
    if (tiisg == 0u) {
        float g0 = bf16_to_f32(f32_to_bf16(ga0));
        float u0_v = bf16_to_f32(f32_to_bf16(ua0));
        y[row0] = f32_to_bf16(tensa_gelu_tanh_f32(g0) * u0_v);
        if (row0 + 1u < n_dim) {
            float g1 = bf16_to_f32(f32_to_bf16(ga1));
            float u1_v = bf16_to_f32(f32_to_bf16(ua1));
            y[row0 + 1u] = f32_to_bf16(tensa_gelu_tanh_f32(g1) * u1_v);
        }
    }
}

/// Fused M == 1 4-bit MLX affine gate+up projection + GeGLU:
/// `w` stores `[gate (0..N); up (N..2*N)]`, `y[n] = gelu_tanh(bf16(gate[n])) * bf16(up[n])`.
/// 2 output rows / simdgroup (8 output rows / TG) with 64-bit (`uint2`, 16-nibble) coalesced
/// loads and 2-way ILP FMA.
/// Grid: `(ceil(N / 8), 1, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmv_geglu_4b(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device bf16_t* y [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    constant uint& n_dim [[buffer(6)]],
    constant uint& group_size [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;

    uint g_shift = ctz(group_size);
    uint num_groups = k_dim >> g_shift;
    uint packed_cols = k_dim >> 1;
    uint r0 = row0;
    uint r1 = min(row0 + 1u, n_dim - 1u);
    ulong up_w_off = (ulong)n_dim * (ulong)packed_cols;
    ulong up_sb_off = (ulong)n_dim * (ulong)num_groups;

    device const uchar* wg0 = wq + (ulong)r0 * (ulong)packed_cols;
    device const uchar* wg1 = wq + (ulong)r1 * (ulong)packed_cols;
    device const uchar* wu0 = wg0 + up_w_off;
    device const uchar* wu1 = wg1 + up_w_off;

    device const bf16_t* sg0 = scales + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* sg1 = scales + (ulong)r1 * (ulong)num_groups;
    device const bf16_t* su0 = sg0 + up_sb_off;
    device const bf16_t* su1 = sg1 + up_sb_off;

    device const bf16_t* zg0 = zeros + (ulong)r0 * (ulong)num_groups;
    device const bf16_t* zg1 = zeros + (ulong)r1 * (ulong)num_groups;
    device const bf16_t* zu0 = zg0 + up_sb_off;
    device const bf16_t* zu1 = zg1 + up_sb_off;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;

    if (group_size >= 64u && k_dim >= 512u && (k_dim & 15u) == 0u && ((((ulong)x | (ulong)wq) & 7ul) == 0ul)) {
        for (uint k_base = 0u; k_base < k_dim; k_base += 512u) {
            uint k_idx = k_base + (tiisg << 4);
            if (k_idx < k_dim) {
                float4 x0 = bf16x4_to_f32x4(x + k_idx);
                float4 x1 = bf16x4_to_f32x4(x + k_idx + 4u);
                float4 x2 = bf16x4_to_f32x4(x + k_idx + 8u);
                float4 x3 = bf16x4_to_f32x4(x + k_idx + 12u);
                float xsum = ((x0.x + x0.y) + (x0.z + x0.w))
                           + ((x1.x + x1.y) + (x1.z + x1.w))
                           + ((x2.x + x2.y) + (x2.z + x2.w))
                           + ((x3.x + x3.y) + (x3.z + x3.w));
                uint p_idx = k_idx >> 1;
                uint g = k_idx >> g_shift;

                uint2 pg0 = *reinterpret_cast<device const uint2*>(wg0 + p_idx);
                uint2 pg1 = *reinterpret_cast<device const uint2*>(wg1 + p_idx);
                uint2 pu0 = *reinterpret_cast<device const uint2*>(wu0 + p_idx);
                uint2 pu1 = *reinterpret_cast<device const uint2*>(wu1 + p_idx);

                float dg0 = tensa_q4_dot8_ilp(pg0.x, x0, x1) + tensa_q4_dot8_ilp(pg0.y, x2, x3);
                float dg1 = tensa_q4_dot8_ilp(pg1.x, x0, x1) + tensa_q4_dot8_ilp(pg1.y, x2, x3);
                float du0 = tensa_q4_dot8_ilp(pu0.x, x0, x1) + tensa_q4_dot8_ilp(pu0.y, x2, x3);
                float du1 = tensa_q4_dot8_ilp(pu1.x, x0, x1) + tensa_q4_dot8_ilp(pu1.y, x2, x3);

                ga0 = fma(dg0, bf16_to_f32(sg0[g]), fma(xsum, bf16_to_f32(zg0[g]), ga0));
                ga1 = fma(dg1, bf16_to_f32(sg1[g]), fma(xsum, bf16_to_f32(zg1[g]), ga1));
                ua0 = fma(du0, bf16_to_f32(su0[g]), fma(xsum, bf16_to_f32(zu0[g]), ua0));
                ua1 = fma(du1, bf16_to_f32(su1[g]), fma(xsum, bf16_to_f32(zu1[g]), ua1));
            }
        }
    } else {
        for (uint k_base = 0u; k_base < k_dim; k_base += 256u) {
            uint k_idx = k_base + (tiisg << 3);
            if (k_idx < k_dim) {
                float4 xa = bf16x4_to_f32x4(x + k_idx);
                float4 xb = bf16x4_to_f32x4(x + k_idx + 4u);
                float xsum = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                uint p_idx = k_idx >> 1;
                uint g = k_idx >> g_shift;

                uint pg0 = *reinterpret_cast<device const uint*>(wg0 + p_idx);
                uint pg1 = *reinterpret_cast<device const uint*>(wg1 + p_idx);
                uint pu0 = *reinterpret_cast<device const uint*>(wu0 + p_idx);
                uint pu1 = *reinterpret_cast<device const uint*>(wu1 + p_idx);

                ga0 = fma(tensa_q4_dot8_ilp(pg0, xa, xb), bf16_to_f32(sg0[g]), fma(xsum, bf16_to_f32(zg0[g]), ga0));
                ga1 = fma(tensa_q4_dot8_ilp(pg1, xa, xb), bf16_to_f32(sg1[g]), fma(xsum, bf16_to_f32(zg1[g]), ga1));
                ua0 = fma(tensa_q4_dot8_ilp(pu0, xa, xb), bf16_to_f32(su0[g]), fma(xsum, bf16_to_f32(zu0[g]), ua0));
                ua1 = fma(tensa_q4_dot8_ilp(pu1, xa, xb), bf16_to_f32(su1[g]), fma(xsum, bf16_to_f32(zu1[g]), ua1));
            }
        }
    }

    ga0 = simd_sum(ga0);
    ga1 = simd_sum(ga1);
    ua0 = simd_sum(ua0);
    ua1 = simd_sum(ua1);
    if (tiisg == 0u) {
        float g0 = bf16_to_f32(f32_to_bf16(ga0));
        float u0_v = bf16_to_f32(f32_to_bf16(ua0));
        y[row0] = f32_to_bf16(tensa_gelu_tanh_f32(g0) * u0_v);
        if (row0 + 1u < n_dim) {
            float g1 = bf16_to_f32(f32_to_bf16(ga1));
            float u1_v = bf16_to_f32(f32_to_bf16(ua1));
            y[row0 + 1u] = f32_to_bf16(tensa_gelu_tanh_f32(g1) * u1_v);
        }
    }
}

/// Fused M == 1 4-bit MLX affine PLE gate + GeGLU multiply (`NR = 1`, 4 rows/TG -> 64 TGs for N=256):
/// `y[n] = gelu_tanh(bf16(dot(x, dequant(W[n])))) * bf16(mul_in[n])`.
/// Grid: `(ceil(N / 4), 1, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmv_geglu_mul_4b(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device const bf16_t* mul_in [[buffer(4)]],
    device bf16_t* y [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sgitg;
    if (row >= n_dim) return;

    uint g_shift = ctz(group_size);
    uint num_groups = k_dim >> g_shift;
    uint packed_cols = k_dim >> 1;

    device const uchar* w_row = wq + (ulong)row * (ulong)packed_cols;
    device const bf16_t* s_row = scales + (ulong)row * (ulong)num_groups;
    device const bf16_t* z_row = zeros + (ulong)row * (ulong)num_groups;
    float acc = 0.0f;

    if (group_size >= 64u && k_dim >= 512u && (k_dim & 15u) == 0u && ((((ulong)x | (ulong)wq) & 7ul) == 0ul)) {
        for (uint k_base = 0u; k_base < k_dim; k_base += 512u) {
            uint k_idx = k_base + (tiisg << 4);
            if (k_idx < k_dim) {
                float4 x0 = bf16x4_to_f32x4(x + k_idx);
                float4 x1 = bf16x4_to_f32x4(x + k_idx + 4u);
                float4 x2 = bf16x4_to_f32x4(x + k_idx + 8u);
                float4 x3 = bf16x4_to_f32x4(x + k_idx + 12u);
                float xsum = ((x0.x + x0.y) + (x0.z + x0.w))
                           + ((x1.x + x1.y) + (x1.z + x1.w))
                           + ((x2.x + x2.y) + (x2.z + x2.w))
                           + ((x3.x + x3.y) + (x3.z + x3.w));
                uint p_idx = k_idx >> 1;
                uint g = k_idx >> g_shift;
                uint2 p = *reinterpret_cast<device const uint2*>(w_row + p_idx);
                float d = tensa_q4_dot8_ilp(p.x, x0, x1) + tensa_q4_dot8_ilp(p.y, x2, x3);
                acc = fma(d, bf16_to_f32(s_row[g]), fma(xsum, bf16_to_f32(z_row[g]), acc));
            }
        }
    } else {
        for (uint k_base = 0u; k_base < k_dim; k_base += 256u) {
            uint k_idx = k_base + (tiisg << 3);
            if (k_idx < k_dim) {
                float4 xa = bf16x4_to_f32x4(x + k_idx);
                float4 xb = bf16x4_to_f32x4(x + k_idx + 4u);
                float xsum = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                uint p_idx = k_idx >> 1;
                uint g = k_idx >> g_shift;
                uint p = *reinterpret_cast<device const uint*>(w_row + p_idx);
                acc = fma(tensa_q4_dot8_ilp(p, xa, xb), bf16_to_f32(s_row[g]), fma(xsum, bf16_to_f32(z_row[g]), acc));
            }
        }
    }

    acc = simd_sum(acc);
    if (tiisg == 0u) {
        float g_val = bf16_to_f32(f32_to_bf16(acc));
        float m_val = bf16_to_f32(mul_in[row]);
        y[row] = f32_to_bf16(tensa_gelu_tanh_f32(g_val) * m_val);
    }
}

/// Fused M == 1 8-bit MLX affine PLE gate + GeGLU multiply (`NR = 1`, 4 rows/TG -> 64 TGs for N=256):
/// `y[n] = gelu_tanh(bf16(dot(x, dequant(W[n])))) * bf16(mul_in[n])`.
/// Grid: `(ceil(N / 4), 1, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmv_geglu_mul_8b(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device const bf16_t* mul_in [[buffer(4)]],
    device bf16_t* y [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sgitg;
    if (row >= n_dim) return;

    uint g_shift = ctz(group_size);
    uint num_groups = k_dim >> g_shift;
    device const uchar* w_row = wq + (ulong)row * (ulong)k_dim;
    device const bf16_t* s_row = scales + (ulong)row * (ulong)num_groups;
    device const bf16_t* z_row = zeros + (ulong)row * (ulong)num_groups;
    float acc = 0.0f;

    for (uint k_base = 0u; k_base < k_dim; k_base += 256u) {
        uint k_idx = k_base + (tiisg << 3);
        if (k_idx < k_dim) {
            float4 xa = bf16x4_to_f32x4(x + k_idx);
            float4 xb = bf16x4_to_f32x4(x + k_idx + 4u);
            float xsum = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
            uint g = k_idx >> g_shift;
            uchar4 wa = *reinterpret_cast<device const uchar4*>(w_row + k_idx);
            uchar4 wb = *reinterpret_cast<device const uchar4*>(w_row + k_idx + 4u);
            float d = dot(xa, float4(wa)) + dot(xb, float4(wb));
            acc = fma(d, bf16_to_f32(s_row[g]), fma(xsum, bf16_to_f32(z_row[g]), acc));
        }
    }

    acc = simd_sum(acc);
    if (tiisg == 0u) {
        float g_val = bf16_to_f32(f32_to_bf16(acc));
        float m_val = bf16_to_f32(mul_in[row]);
        y[row] = f32_to_bf16(tensa_gelu_tanh_f32(g_val) * m_val);
    }
}

// ============================================================================
// Fused LM-Head Matvec + Tile-Local Argmax (`clade:DES-479`)
// Avoids materializing `[vocab]` logits in device memory during greedy decode.
// ============================================================================

inline void tensa_tg_argmax_reduce_4(
    float best_v,
    uint best_i,
    uint sgitg,
    uint tiisg,
    uint tgid,
    device float* partial_vals,
    device uint* partial_idxs,
    threadgroup float* tg_vals,
    threadgroup uint* tg_idxs
) {
    if (tiisg == 0u) {
        tg_vals[sgitg] = best_v;
        tg_idxs[sgitg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u && tiisg == 0u) {
        float bv = tg_vals[0];
        uint bi = tg_idxs[0];
        #pragma clang loop unroll(full)
        for (uint g = 1u; g < 4u; ++g) {
            float v = tg_vals[g];
            uint idx = tg_idxs[g];
            if (v > bv || (v == bv && idx < bi)) {
                bv = v;
                bi = idx;
            }
        }
        partial_vals[tgid] = bv;
        partial_idxs[tgid] = bi;
    }
}

/// Fused BF16 LM-head matvec + per-TG argmax reduction.
/// Grid: `(num_tgs, 1, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmv_lm_head_argmax_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* w [[buffer(1)]],
    device float* partial_vals [[buffer(2)]],
    device uint* partial_idxs [[buffer(3)]],
    constant uint& k_dim [[buffer(4)]],
    constant uint& n_dim [[buffer(5)]],
    constant uint& num_tgs [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_vals[4];
    threadgroup uint tg_idxs[4];
    if (tgid >= num_tgs) return;

    uint chunk = (n_dim + num_tgs - 1u) / num_tgs;
    uint start = tgid * chunk;
    uint end = min(start + chunk, n_dim);

    float best_v = -INFINITY;
    uint best_i = 0xffffffffu;
    bool vec4 = ((k_dim & 3u) == 0u) && ((((ulong)x) & 7ul) == 0ul) && ((((ulong)w) & 7ul) == 0ul);

    for (uint row = start + sgitg; row < end; row += 4u) {
        device const bf16_t* wr = w + (ulong)row * (ulong)k_dim;
        float acc = 0.0f;
        if (vec4) {
            for (uint k = tiisg * 4u; k < k_dim; k += 128u) {
                acc += dot(bf16x4_to_f32x4(x + k), bf16x4_to_f32x4(wr + k));
            }
        } else {
            for (uint k = tiisg; k < k_dim; k += 32u) {
                acc = fma(bf16_to_f32(x[k]), bf16_to_f32(wr[k]), acc);
            }
        }
        float total = simd_sum(acc);
        if (tiisg == 0u) {
            float rounded = bf16_to_f32(f32_to_bf16(total));
            if (rounded > best_v || (rounded == best_v && row < best_i)) {
                best_v = rounded;
                best_i = row;
            }
        }
    }

    tensa_tg_argmax_reduce_4(best_v, best_i, sgitg, tiisg, tgid, partial_vals, partial_idxs, tg_vals, tg_idxs);
}

/// Fused 8-bit affine LM-head matvec + per-TG argmax reduction.
/// Grid: `(num_tgs, 1, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmv_lm_head_argmax_8b(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device float* partial_vals [[buffer(4)]],
    device uint* partial_idxs [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant uint& num_tgs [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_vals[4];
    threadgroup uint tg_idxs[4];
    if (tgid >= num_tgs) return;

    uint num_groups = k_dim / group_size;
    uint chunk = (n_dim + num_tgs - 1u) / num_tgs;
    uint start = tgid * chunk;
    uint end = min(start + chunk, n_dim);

    float best_v = -INFINITY;
    uint best_i = 0xffffffffu;
    bool fast_grp = ((((ulong)x) & 7ul) == 0ul)
        && ((((ulong)wq) & 3ul) == 0ul)
        && (group_size == 64u || group_size == 32u || group_size == 128u);

    for (uint row = start + sgitg; row < end; row += 4u) {
        device const uchar* wr = wq + (ulong)row * (ulong)k_dim;
        device const bf16_t* sr = scales + (ulong)row * (ulong)num_groups;
        device const bf16_t* zr = zeros + (ulong)row * (ulong)num_groups;
        float acc = 0.0f;
        if (fast_grp) {
            uint lanes_per_grp = group_size >> 3;
            uint grps_per_step = 32u / lanes_per_grp;
            uint g_sub = tiisg / lanes_per_grp;
            uint l_off = (tiisg & (lanes_per_grp - 1u)) << 3;
            for (uint g = g_sub; g < num_groups; g += grps_per_step) {
                uint idx = g * group_size + l_off;
                float4 xa = bf16x4_to_f32x4(x + idx);
                float4 xb = bf16x4_to_f32x4(x + idx + 4u);
                float xsum = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
                uchar4 qa = *reinterpret_cast<device const uchar4*>(wr + idx);
                uchar4 qb = *reinterpret_cast<device const uchar4*>(wr + idx + 4u);
                acc = fma(dot(xa, float4(qa)) + dot(xb, float4(qb)), bf16_to_f32(sr[g]), fma(xsum, bf16_to_f32(zr[g]), acc));
            }
        } else {
            for (uint g = 0u; g < num_groups; ++g) {
                float sc = bf16_to_f32(sr[g]), z = bf16_to_f32(zr[g]);
                uint k0 = g * group_size;
                for (uint kk = tiisg; kk < group_size; kk += 32u) {
                    uint idx = k0 + kk;
                    acc = fma(bf16_to_f32(x[idx]), fma(float(wr[idx]), sc, z), acc);
                }
            }
        }
        float total = simd_sum(acc);
        if (tiisg == 0u) {
            float rounded = bf16_to_f32(f32_to_bf16(total));
            if (rounded > best_v || (rounded == best_v && row < best_i)) {
                best_v = rounded;
                best_i = row;
            }
        }
    }

    tensa_tg_argmax_reduce_4(best_v, best_i, sgitg, tiisg, tgid, partial_vals, partial_idxs, tg_vals, tg_idxs);
}

/// Fused 4-bit affine LM-head matvec + per-TG argmax reduction (`NR = 4` rows/SG + TG SRAM `x_s`
/// cache + 64-bit `uint2` 16-nibble coalesced weight loads).
/// Grid: `(num_tgs, 1, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void qmv_lm_head_argmax_4b(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* wq [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* zeros [[buffer(3)]],
    device float* partial_vals [[buffer(4)]],
    device uint* partial_idxs [[buffer(5)]],
    constant uint& k_dim [[buffer(6)]],
    constant uint& n_dim [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant uint& num_tgs [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]
) {
    threadgroup bf16_t x_s[4096];
    threadgroup float tg_vals[4];
    threadgroup uint tg_idxs[4];
    if (tgid >= num_tgs) return;

    uint tid = sgitg * 32u + tiisg;
    bool use_xs = (k_dim <= 4096u) && ((k_dim & 3u) == 0u);
    if (use_xs) {
        for (uint i = tid * 4u; i < k_dim; i += 128u * 4u) {
            *reinterpret_cast<threadgroup uint2*>(x_s + i) =
                *reinterpret_cast<device const uint2*>(x + i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint g_shift = ctz(group_size);
    uint num_groups = k_dim >> g_shift;
    uint packed_cols = k_dim >> 1;
    uint chunk = (((n_dim + num_tgs - 1u) / num_tgs) + 15u) & ~15u;
    uint start = tgid * chunk;
    uint end = min(start + chunk, n_dim);

    float best_v = -INFINITY;
    uint best_i = 0xffffffffu;
    bool use_u2 = (group_size >= 64u)
        && ((k_dim & 15u) == 0u)
        && ((((ulong)x | (ulong)wq) & 7ul) == 0ul);

    for (uint row0 = start + sgitg * 4u; row0 < end; row0 += 16u) {
        uint r0 = row0;
        uint r1 = min(row0 + 1u, n_dim - 1u);
        uint r2 = min(row0 + 2u, n_dim - 1u);
        uint r3 = min(row0 + 3u, n_dim - 1u);

        device const uchar* w0 = wq + (ulong)r0 * (ulong)packed_cols;
        device const uchar* w1 = wq + (ulong)r1 * (ulong)packed_cols;
        device const uchar* w2 = wq + (ulong)r2 * (ulong)packed_cols;
        device const uchar* w3 = wq + (ulong)r3 * (ulong)packed_cols;

        device const bf16_t* s0 = scales + (ulong)r0 * (ulong)num_groups;
        device const bf16_t* s1 = scales + (ulong)r1 * (ulong)num_groups;
        device const bf16_t* s2 = scales + (ulong)r2 * (ulong)num_groups;
        device const bf16_t* s3 = scales + (ulong)r3 * (ulong)num_groups;

        device const bf16_t* z0 = zeros + (ulong)r0 * (ulong)num_groups;
        device const bf16_t* z1 = zeros + (ulong)r1 * (ulong)num_groups;
        device const bf16_t* z2 = zeros + (ulong)r2 * (ulong)num_groups;
        device const bf16_t* z3 = zeros + (ulong)r3 * (ulong)num_groups;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (use_u2) {
            for (uint k_base = 0u; k_base < k_dim; k_base += 512u) {
                uint k_idx = k_base + (tiisg << 4);
                if (k_idx < k_dim) {
                    float4 x0, x1, x2, x3;
                    if (use_xs) {
                        x0 = float4(bf16_to_f32(x_s[k_idx]), bf16_to_f32(x_s[k_idx + 1u]), bf16_to_f32(x_s[k_idx + 2u]), bf16_to_f32(x_s[k_idx + 3u]));
                        x1 = float4(bf16_to_f32(x_s[k_idx + 4u]), bf16_to_f32(x_s[k_idx + 5u]), bf16_to_f32(x_s[k_idx + 6u]), bf16_to_f32(x_s[k_idx + 7u]));
                        x2 = float4(bf16_to_f32(x_s[k_idx + 8u]), bf16_to_f32(x_s[k_idx + 9u]), bf16_to_f32(x_s[k_idx + 10u]), bf16_to_f32(x_s[k_idx + 11u]));
                        x3 = float4(bf16_to_f32(x_s[k_idx + 12u]), bf16_to_f32(x_s[k_idx + 13u]), bf16_to_f32(x_s[k_idx + 14u]), bf16_to_f32(x_s[k_idx + 15u]));
                    } else {
                        x0 = bf16x4_to_f32x4(x + k_idx);
                        x1 = bf16x4_to_f32x4(x + k_idx + 4u);
                        x2 = bf16x4_to_f32x4(x + k_idx + 8u);
                        x3 = bf16x4_to_f32x4(x + k_idx + 12u);
                    }
                    float xsum = ((x0.x + x0.y) + (x0.z + x0.w))
                               + ((x1.x + x1.y) + (x1.z + x1.w))
                               + ((x2.x + x2.y) + (x2.z + x2.w))
                               + ((x3.x + x3.y) + (x3.z + x3.w));
                    uint p_idx = k_idx >> 1;
                    uint g = k_idx >> g_shift;

                    uint2 p0 = *reinterpret_cast<device const uint2*>(w0 + p_idx);
                    uint2 p1 = *reinterpret_cast<device const uint2*>(w1 + p_idx);
                    uint2 p2 = *reinterpret_cast<device const uint2*>(w2 + p_idx);
                    uint2 p3 = *reinterpret_cast<device const uint2*>(w3 + p_idx);

                    float d0 = tensa_q4_dot8_ilp(p0.x, x0, x1) + tensa_q4_dot8_ilp(p0.y, x2, x3);
                    float d1 = tensa_q4_dot8_ilp(p1.x, x0, x1) + tensa_q4_dot8_ilp(p1.y, x2, x3);
                    float d2 = tensa_q4_dot8_ilp(p2.x, x0, x1) + tensa_q4_dot8_ilp(p2.y, x2, x3);
                    float d3 = tensa_q4_dot8_ilp(p3.x, x0, x1) + tensa_q4_dot8_ilp(p3.y, x2, x3);

                    acc0 = fma(d0, bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(z0[g]), acc0));
                    acc1 = fma(d1, bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(z1[g]), acc1));
                    acc2 = fma(d2, bf16_to_f32(s2[g]), fma(xsum, bf16_to_f32(z2[g]), acc2));
                    acc3 = fma(d3, bf16_to_f32(s3[g]), fma(xsum, bf16_to_f32(z3[g]), acc3));
                }
            }
        } else {
            for (uint k_base = 0u; k_base < k_dim; k_base += 256u) {
                uint k_idx = k_base + (tiisg << 3);
                if (k_idx < k_dim) {
                    float4 xa = bf16x4_to_f32x4(x + k_idx);
                    float4 xb = bf16x4_to_f32x4(x + k_idx + 4u);
                    float xsum = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));
                    uint p_idx = k_idx >> 1;
                    uint g = k_idx >> g_shift;

                    uint p0 = *reinterpret_cast<device const uint*>(w0 + p_idx);
                    uint p1 = *reinterpret_cast<device const uint*>(w1 + p_idx);
                    uint p2 = *reinterpret_cast<device const uint*>(w2 + p_idx);
                    uint p3 = *reinterpret_cast<device const uint*>(w3 + p_idx);

                    acc0 = fma(tensa_q4_dot8_ilp(p0, xa, xb), bf16_to_f32(s0[g]), fma(xsum, bf16_to_f32(z0[g]), acc0));
                    acc1 = fma(tensa_q4_dot8_ilp(p1, xa, xb), bf16_to_f32(s1[g]), fma(xsum, bf16_to_f32(z1[g]), acc1));
                    acc2 = fma(tensa_q4_dot8_ilp(p2, xa, xb), bf16_to_f32(s2[g]), fma(xsum, bf16_to_f32(z2[g]), acc2));
                    acc3 = fma(tensa_q4_dot8_ilp(p3, xa, xb), bf16_to_f32(s3[g]), fma(xsum, bf16_to_f32(z3[g]), acc3));
                }
            }
        }

        float t0 = simd_sum(acc0);
        float t1 = simd_sum(acc1);
        float t2 = simd_sum(acc2);
        float t3 = simd_sum(acc3);
        if (tiisg == 0u) {
            float vals[4] = {t0, t1, t2, t3};
            for (uint r = 0u; r < 4u; ++r) {
                uint row = row0 + r;
                if (row < end) {
                    float rounded = bf16_to_f32(f32_to_bf16(vals[r]));
                    if (rounded > best_v || (rounded == best_v && row < best_i)) {
                        best_v = rounded;
                        best_i = row;
                    }
                }
            }
        }
    }

    tensa_tg_argmax_reduce_4(best_v, best_i, sgitg, tiisg, tgid, partial_vals, partial_idxs, tg_vals, tg_idxs);
}

/// Final single-threadgroup reduction of LM-head partial argmax pairs into `out_idx[0]`.
/// Grid: `(1, 1, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void argmax_reduce_partials_f32(
    device const float* partial_vals [[buffer(0)]],
    device const uint* partial_idxs [[buffer(1)]],
    device uint* out_idx [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_vals[256];
    threadgroup uint s_idxs[256];

    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint i = tid; i < count; i += 256u) {
        float v = partial_vals[i];
        uint idx = partial_idxs[i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    s_vals[tid] = bv;
    s_idxs[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            float ov = s_vals[tid + stride];
            uint oi = s_idxs[tid + stride];
            float cv = s_vals[tid];
            uint ci = s_idxs[tid];
            if (ov > cv || (ov == cv && oi < ci)) {
                s_vals[tid] = ov;
                s_idxs[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_idx[0] = (s_idxs[0] == 0xffffffffu) ? 0u : s_idxs[0];
    }
}

// Packed Q5/Q6 forward kernels. One SIMD group reduces a row, consuming eight
// codes per lane. The aligned blocks never span two affine groups.
template <uint Bits>
inline float tensa_packed_dot(
    device const bf16_t* x, device const uchar* w, device const bf16_t* scales,
    device const bf16_t* biases, uint row, uint k, uint gs, uint lane
) {
    float acc = 0.0f;
    ulong base = ulong(row) * k;
    uint shift = ctz(gs);
    if ((((ulong)x) & 7ul) == 0ul) {
        for (uint i = lane * 8; i < k; i += 256) {
            float4 a = bf16x4_to_f32x4(x + i);
            float4 b = bf16x4_to_f32x4(x + i + 4);
            float4 qa = tensa_unpack4<Bits>(w, base + i);
            float4 qb = tensa_unpack4<Bits>(w, base + i + 4);
            float sum = (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
            ulong g = (base + i) >> shift;
            acc = fma(dot(a, qa) + dot(b, qb), bf16_to_f32(scales[g]),
                      fma(sum, bf16_to_f32(biases[g]), acc));
        }
    } else {
        for (uint i = lane; i < k; i += 32) {
            ulong idx = base + i;
            ulong g = idx >> shift;
            float q = float(tensa_affine_code(w, idx, Bits));
            float weight = fma(q, bf16_to_f32(scales[g]), bf16_to_f32(biases[g]));
            acc = fma(bf16_to_f32(x[i]), weight, acc);
        }
    }
    return simd_sum(acc);
}

inline float tensa_q56_dot(
    device const bf16_t* x, device const uchar* w, device const bf16_t* scales,
    device const bf16_t* biases, uint row, uint k, uint gs, uint lane, uint bits
) {
    return bits == 5 ? tensa_packed_dot<5>(x, w, scales, biases, row, k, gs, lane)
                     : tensa_packed_dot<6>(x, w, scales, biases, row, k, gs, lane);
}

kernel void qmv_affine_packed(
    device const bf16_t* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]], device const bf16_t* biases [[buffer(3)]],
    device bf16_t* out [[buffer(4)]], constant uint& k [[buffer(5)]],
    constant uint& n [[buffer(6)]], constant uint& gs [[buffer(7)]],
    constant uint& bits [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg.x * 4 + sg;
    if (row >= n) return;
    float v = tensa_q56_dot(x + ulong(tg.y) * k, w, scales, biases, row, k, gs, lane, bits);
    if (lane == 0) out[ulong(tg.y) * n + row] = f32_to_bf16(v);
}

kernel void embed_lookup_packed(
    device const int* ids [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]], device const bf16_t* biases [[buffer(3)]],
    device bf16_t* out [[buffer(4)]], constant uint& seq [[buffer(5)]],
    constant uint& dim [[buffer(6)]], constant uint& vocab [[buffer(7)]],
    constant uint& gs [[buffer(8)]], constant float& scale [[buffer(9)]],
    constant uint& bits [[buffer(10)]], uint2 pos [[thread_position_in_grid]]
) {
    if (pos.y >= seq || pos.x >= dim) return;
    uint id = uint(ids[pos.y]);
    ulong index = ulong(id < vocab ? id : 0u) * dim + pos.x;
    ulong g = index >> ctz(gs);
    float q = float(tensa_affine_code(w, index, bits));
    out[ulong(pos.y) * dim + pos.x] = f32_to_bf16(
        fma(q, bf16_to_f32(scales[g]), bf16_to_f32(biases[g])) * scale);
}

// gate+up uses stacked rows, whereas the PLE gate multiplies an external activation.
kernel void qmv_geglu_packed(
    device const bf16_t* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]], device const bf16_t* biases [[buffer(3)]],
    device const bf16_t* mul [[buffer(4)]], device bf16_t* out [[buffer(5)]],
    constant uint& k [[buffer(6)]], constant uint& n [[buffer(7)]],
    constant uint& gs [[buffer(8)]], constant uint& bits [[buffer(9)]],
    constant uint& external [[buffer(10)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg * 4 + sg;
    if (row >= n) return;
    float gate = tensa_q56_dot(x, w, scales, biases, row, k, gs, lane, bits);
    bf16_t up = external ? mul[row]
        : f32_to_bf16(tensa_q56_dot(x, w, scales, biases, row + n, k, gs, lane, bits));
    if (lane == 0) out[row] = f32_to_bf16(
        tensa_gelu_tanh_f32(bf16_to_f32(f32_to_bf16(gate))) * bf16_to_f32(up));
}

kernel void qmv_lm_head_argmax_packed(
    device const bf16_t* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]], device const bf16_t* biases [[buffer(3)]],
    device float* vals [[buffer(4)]], device uint* idxs [[buffer(5)]],
    constant uint& k [[buffer(6)]], constant uint& n [[buffer(7)]],
    constant uint& gs [[buffer(8)]], constant uint& count [[buffer(9)]],
    constant uint& bits [[buffer(10)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_vals[4];
    threadgroup uint tg_idxs[4];
    if (tg >= count) return;
    float best = -INFINITY;
    uint idx = 0xffffffffu;
    for (uint row = 4 * tg + sg; row < n; row += 4 * count) {
        float score = bf16_to_f32(f32_to_bf16(tensa_q56_dot(x, w, scales, biases, row, k, gs, lane, bits)));
        if (score > best || (score == best && row < idx)) {
            best = score;
            idx = row;
        }
    }
    tensa_tg_argmax_reduce_4(best, idx, sg, lane, tg, vals, idxs, tg_vals, tg_idxs);
}

// ============================================================================
// Unified Marlin Affine Q4/Q8 Tile-Repacked GEMV/GEMM (`[N_pad/16, K_pad/64, ...]`)
// Matches the exact tile layout produced by `repack_affine_marlin_2d` in `tensa-ops`.
// Grid: (n_pad / 16, m_dim, 1), TG: (32, 1, 1) (1 simdgroup owns one N=16 tile).
// ============================================================================
struct MarlinAffineParams {
    uint m_dim;
    uint n_dim;
    uint k_dim;
    uint n_pad;
    uint k_pad;
    uint bits;
    uint group_size;
    uint pad0;
};

inline float marlin_q4_dot_k32(
    const device bf16_t* x_row,
    uint k0,
    uint k_dim,
    uint tid4,
    uint packed_u32,
    uint sb_word
) {
    float sc = as_type<float>((sb_word & 0xFFFFu) << 16);
    float zr = as_type<float>(sb_word & 0xFFFF0000u);
    float acc = 0.0f;
    for (uint sub = 0u; sub < 4u; ++sub) {
        uint k_even = k0 + (sub << 3) + (tid4 << 1);
        uint byte_v = (packed_u32 >> (sub << 3)) & 0xFFu;
        if (k_even < k_dim) {
            float w0 = fma(float(byte_v & 0xFu), sc, zr);
            acc = fma(bf16_to_f32(x_row[k_even]), w0, acc);
        }
        if (k_even + 1u < k_dim) {
            float w1 = fma(float(byte_v >> 4), sc, zr);
            acc = fma(bf16_to_f32(x_row[k_even + 1u]), w1, acc);
        }
    }
    return acc;
}

kernel void marlin_affine_q4_gemm_bf16(
    const device bf16_t* X [[buffer(0)]],
    const device uint4* WMarlin [[buffer(1)]],
    const device uint4* SbMarlin [[buffer(2)]],
    device bf16_t* Y [[buffer(3)]],
    constant MarlinAffineParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint nt = tgid.x;
    uint m = tgid.y;
    uint num_nt = p.n_pad >> 4;
    uint num_kt = p.k_pad >> 6;
    if (nt >= num_nt || m >= p.m_dim) return;

    uint gid = lane >> 2;
    uint tid4 = lane & 3u;
    uint r0 = (nt << 4) + gid;
    uint r1 = r0 + 8u;
    const device bf16_t* x_row = X + ulong(m) * p.k_dim;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint kt = 0u; kt < num_kt; ++kt) {
        ulong tile_idx = ulong(nt) * num_kt + kt;
        uint4 q = WMarlin[tile_idx * 32ul + lane];
        uint4 sb = SbMarlin[tile_idx * 8ul + gid];
        uint k_base = kt << 6;
        acc0 += marlin_q4_dot_k32(x_row, k_base, p.k_dim, tid4, q.x, sb.x);
        acc0 += marlin_q4_dot_k32(x_row, k_base + 32u, p.k_dim, tid4, q.y, sb.y);
        acc1 += marlin_q4_dot_k32(x_row, k_base, p.k_dim, tid4, q.z, sb.z);
        acc1 += marlin_q4_dot_k32(x_row, k_base + 32u, p.k_dim, tid4, q.w, sb.w);
    }

    // Reduce across the 4 tid4 lanes sharing the same gid (lanes gid*4 + 0..3).
    acc0 += simd_shuffle_xor(acc0, 1u);
    acc0 += simd_shuffle_xor(acc0, 2u);
    acc1 += simd_shuffle_xor(acc1, 1u);
    acc1 += simd_shuffle_xor(acc1, 2u);

    if (tid4 == 0u) {
        ulong y_base = ulong(m) * p.n_dim;
        if (r0 < p.n_dim) Y[y_base + r0] = f32_to_bf16(acc0);
        if (r1 < p.n_dim) Y[y_base + r1] = f32_to_bf16(acc1);
    }
}

inline float marlin_q8_dot_k32(
    const device bf16_t* x_row,
    uint k0,
    uint k_dim,
    uint tid4,
    uint w_sub0,
    uint w_sub1,
    uint sb_word
) {
    float sc = as_type<float>((sb_word & 0xFFFFu) << 16);
    float zr = as_type<float>(sb_word & 0xFFFF0000u);
    float acc = 0.0f;
    uint ks[4] = {
        k0 + (tid4 << 1),
        k0 + 8u + (tid4 << 1),
        k0 + 16u + (tid4 << 1),
        k0 + 24u + (tid4 << 1)
    };
    uint pairs[4] = {
        w_sub0 & 0xFFFFu,
        w_sub0 >> 16,
        w_sub1 & 0xFFFFu,
        w_sub1 >> 16
    };
    for (uint s = 0u; s < 4u; ++s) {
        uint ke = ks[s];
        uint pr = pairs[s];
        if (ke < k_dim) {
            acc = fma(bf16_to_f32(x_row[ke]), fma(float(pr & 0xFFu), sc, zr), acc);
        }
        if (ke + 1u < k_dim) {
            acc = fma(bf16_to_f32(x_row[ke + 1u]), fma(float((pr >> 8) & 0xFFu), sc, zr), acc);
        }
    }
    return acc;
}

kernel void marlin_affine_q8_gemm_bf16(
    const device bf16_t* X [[buffer(0)]],
    const device uint4* WMarlin [[buffer(1)]],
    const device uint4* SbMarlin [[buffer(2)]],
    device bf16_t* Y [[buffer(3)]],
    constant MarlinAffineParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint nt = tgid.x;
    uint m = tgid.y;
    uint num_nt = p.n_pad >> 4;
    uint num_kt = p.k_pad >> 6;
    if (nt >= num_nt || m >= p.m_dim) return;

    uint gid = lane >> 2;
    uint tid4 = lane & 3u;
    uint r0 = (nt << 4) + gid;
    uint r1 = r0 + 8u;
    const device bf16_t* x_row = X + ulong(m) * p.k_dim;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint kt = 0u; kt < num_kt; ++kt) {
        ulong tile_idx = ulong(nt) * num_kt + kt;
        uint4 q0 = WMarlin[(tile_idx * 2ul) * 32ul + lane];
        uint4 q1 = WMarlin[(tile_idx * 2ul + 1ul) * 32ul + lane];
        uint4 sb = SbMarlin[tile_idx * 8ul + gid];
        uint k_base = kt << 6;
        acc0 += marlin_q8_dot_k32(x_row, k_base, p.k_dim, tid4, q0.x, q0.y, sb.x);
        acc0 += marlin_q8_dot_k32(x_row, k_base + 32u, p.k_dim, tid4, q1.x, q1.y, sb.y);
        acc1 += marlin_q8_dot_k32(x_row, k_base, p.k_dim, tid4, q0.z, q0.w, sb.z);
        acc1 += marlin_q8_dot_k32(x_row, k_base + 32u, p.k_dim, tid4, q1.z, q1.w, sb.w);
    }

    acc0 += simd_shuffle_xor(acc0, 1u);
    acc0 += simd_shuffle_xor(acc0, 2u);
    acc1 += simd_shuffle_xor(acc1, 1u);
    acc1 += simd_shuffle_xor(acc1, 2u);

    if (tid4 == 0u) {
        ulong y_base = ulong(m) * p.n_dim;
        if (r0 < p.n_dim) Y[y_base + r0] = f32_to_bf16(acc0);
        if (r1 < p.n_dim) Y[y_base + r1] = f32_to_bf16(acc1);
    }
}
