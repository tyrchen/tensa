// Native Metal 4 high-bandwidth affine quantized matrix kernels (`clade:DES-398`, `clade:RFC-69`).
//
// Tuned for Apple M5 Pro (20 GPU cores, ~350+ GB/s LPDDR5X, Metal 4 NAX `mpp::tensor_ops::matmul2d`):
//   - `qmv_affine_{3,4,6,8}b`:          S == 1 high-bandwidth QMV (zero /G divide, 2-way ILP FMA)
//   - `qmv_narrow_{3,4,6,8}b`:          S == 1 narrow-N QMV (NR=1 for N <= 512 & K >= 4096 -> 65 TGs)
//   - `qmm_m{2,3,4}_{3,4,6,8}b`:        Compile-time specialized MTP Verify (M = 2, 3, 4; zero spill!)
//   - `qmm_small_m_{3,4,6,8}b`:         Generic 5 <= M <= 8 batched decode
//   - `qmm_tiled_{3,4,6,8}b`:             M >= 9 Prefill (BM=64, BN=64, BK=64, execution_simdgroups<4> NAX!)

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;

struct QuantParams {
    uint M;
    uint N;
    uint K;
    uint G; // group_size (64 or 128)
};

// ---------------------------------------------------------------------------
// Bit-exact vectorized MLX affine dequantizers (`k_idx % 8 == 0`, `BITS in {3, 4, 6, 8}`).
// ---------------------------------------------------------------------------

template <int BITS>
inline void load_8_weights(
    const device uchar* row_bytes,
    uint k_idx,
    thread float (&w)[8]
);

template <>
inline void load_8_weights<8>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    const device uchar4* p = reinterpret_cast<const device uchar4*>(row_bytes + k_idx);
    uchar4 a = p[0];
    uchar4 b = p[1];
    w[0] = float(a.x); w[1] = float(a.y); w[2] = float(a.z); w[3] = float(a.w);
    w[4] = float(b.x); w[5] = float(b.y); w[6] = float(b.z); w[7] = float(b.w);
}

template <>
inline void load_8_weights<4>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    uint packed = *reinterpret_cast<const device uint*>(row_bytes + (k_idx >> 1));
    w[0] = float((packed      ) & 0xFu);
    w[1] = float((packed >>  4) & 0xFu);
    w[2] = float((packed >>  8) & 0xFu);
    w[3] = float((packed >> 12) & 0xFu);
    w[4] = float((packed >> 16) & 0xFu);
    w[5] = float((packed >> 20) & 0xFu);
    w[6] = float((packed >> 24) & 0xFu);
    w[7] = float((packed >> 28) & 0xFu);
}

template <>
inline void load_8_weights<6>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    const device ushort* p16 = reinterpret_cast<const device ushort*>(row_bytes + (k_idx >> 2) * 3);
    uint w0 = uint(p16[0]);
    uint w1 = uint(p16[1]);
    uint w2 = uint(p16[2]);
    w[0] = float( w0 & 0x3Fu);
    w[1] = float((w0 >> 6) & 0x3Fu);
    w[2] = float(((w0 >> 12) | (w1 << 4)) & 0x3Fu);
    w[3] = float((w1 >> 2) & 0x3Fu);
    w[4] = float((w1 >> 8) & 0x3Fu);
    w[5] = float(((w1 >> 14) | (w2 << 2)) & 0x3Fu);
    w[6] = float((w2 >> 4) & 0x3Fu);
    w[7] = float((w2 >> 10) & 0x3Fu);
}

template <>
inline void load_8_weights<3>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    const device uchar* p = row_bytes + (k_idx >> 3) * 3;
    uint bits24 = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
    w[0] = float((bits24      ) & 0x7u);
    w[1] = float((bits24 >>  3) & 0x7u);
    w[2] = float((bits24 >>  6) & 0x7u);
    w[3] = float((bits24 >>  9) & 0x7u);
    w[4] = float((bits24 >> 12) & 0x7u);
    w[5] = float((bits24 >> 15) & 0x7u);
    w[6] = float((bits24 >> 18) & 0x7u);
    w[7] = float((bits24 >> 21) & 0x7u);
}

// 2-way ILP dot-product helper breaking serial 7-FMA chains on Apple Silicon GPU.
inline float dot8_ilp(const thread float (&w)[8], const thread float (&x)[8]) {
    float d0 = fma(w[0], x[0], fma(w[2], x[2], fma(w[4], x[4], w[6] * x[6])));
    float d1 = fma(w[1], x[1], fma(w[3], x[3], fma(w[5], x[5], w[7] * x[7])));
    return d0 + d1;
}

// ---------------------------------------------------------------------------
// 1. S == 1 High-Bandwidth QMV (templated on NR = 1 or 4 rows/simdgroup)
// ---------------------------------------------------------------------------

template <int BITS, uint NR>
inline void qmv_affine_impl(
    const device bfloat* x,
    const device uchar* w_q,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat* y,
    constant QuantParams& p,
    uint lane,
    uint sg_id
) {
    uint row0 = sg_id * NR;
    if (row0 >= p.N) {
        return;
    }

    uint K = p.K;
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;

    float acc[NR];
    const device uchar* w_rows[NR];
    const device bfloat* s_rows[NR];
    const device bfloat* b_rows[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        acc[r] = 0.0f;
        uint row = min(row0 + r, p.N - 1);
        w_rows[r] = w_q + size_t(row) * row_stride_bytes;
        s_rows[r] = scales + size_t(row) * size_t(n_groups);
        b_rows[r] = biases + size_t(row) * size_t(n_groups);
    }

    for (uint k_base = 0; k_base < K; k_base += 256) {
        uint k_idx = k_base + lane * 8;
        if (k_idx < K) {
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x + k_idx);
            bfloat4 x0 = xp[0], x1 = xp[1];
            float xv[8] = {
                float(x0.x), float(x0.y), float(x0.z), float(x0.w),
                float(x1.x), float(x1.y), float(x1.z), float(x1.w)
            };
            float x_sum = ((xv[0] + xv[1]) + (xv[2] + xv[3]))
                        + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
            uint g_idx = k_idx >> g_shift;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                float wv[8];
                load_8_weights<BITS>(w_rows[r], k_idx, wv);
                float dot = dot8_ilp(wv, xv);
                float sc = float(s_rows[r][g_idx]);
                float bi = float(b_rows[r][g_idx]);
                acc[r] = fma(dot, sc, fma(x_sum, bi, acc[r]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float total = simd_sum(acc[r]);
        if (lane == 0 && (row0 + r) < p.N) {
            y[row0 + r] = bfloat(total);
        }
    }
}

#define DEFINE_QMV_KERNELS(BITS)                                                  \
    kernel void qmv_affine_##BITS##b(                                             \
        const device bfloat* x [[buffer(0)]],                                     \
        const device uchar* w_q [[buffer(1)]],                                    \
        const device bfloat* scales [[buffer(2)]],                                \
        const device bfloat* biases [[buffer(3)]],                                \
        device bfloat* y [[buffer(4)]],                                           \
        constant QuantParams& p [[buffer(5)]],                                    \
        uint lane [[thread_index_in_simdgroup]],                                  \
        uint2 gid [[thread_position_in_grid]]                                     \
    ) {                                                                           \
        qmv_affine_impl<BITS, 4>(x, w_q, scales, biases, y, p, lane, gid.y);      \
    }                                                                             \
    kernel void qmv_narrow_##BITS##b(                                             \
        const device bfloat* x [[buffer(0)]],                                     \
        const device uchar* w_q [[buffer(1)]],                                    \
        const device bfloat* scales [[buffer(2)]],                                \
        const device bfloat* biases [[buffer(3)]],                                \
        device bfloat* y [[buffer(4)]],                                           \
        constant QuantParams& p [[buffer(5)]],                                    \
        uint lane [[thread_index_in_simdgroup]],                                  \
        uint2 gid [[thread_position_in_grid]]                                     \
    ) {                                                                           \
        qmv_affine_impl<BITS, 1>(x, w_q, scales, biases, y, p, lane, gid.y);      \
    }

DEFINE_QMV_KERNELS(8)
DEFINE_QMV_KERNELS(6)
DEFINE_QMV_KERNELS(4)
DEFINE_QMV_KERNELS(3)

// ---------------------------------------------------------------------------
// 2. Compile-time Specialized Small-M Multi-Row QMM (`M = 2, 3, 4` MTP Verify!)
//    Zero register spill: 8 weights/lane, `>> g_shift` (no integer division), 2-way ILP FMA.
// ---------------------------------------------------------------------------

template <int BITS, uint M_FIXED, uint NR>
inline void qmm_fixed_m_impl(
    const device bfloat* x,
    const device uchar* w_q,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat* y,
    constant QuantParams& p,
    uint lane,
    uint sg_id
) {
    uint row0 = sg_id * NR;
    if (row0 >= p.N) {
        return;
    }
    uint K = p.K;
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;

    float acc[NR][M_FIXED];
    const device uchar* w_rows[NR];
    const device bfloat* s_rows[NR];
    const device bfloat* b_rows[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M_FIXED; ++m) {
            acc[r][m] = 0.0f;
        }
        uint row = min(row0 + r, p.N - 1);
        w_rows[r] = w_q + size_t(row) * row_stride_bytes;
        s_rows[r] = scales + size_t(row) * size_t(n_groups);
        b_rows[r] = biases + size_t(row) * size_t(n_groups);
    }

    for (uint k_base = 0; k_base < K; k_base += 256) {
        uint k_idx = k_base + lane * 8;
        if (k_idx < K) {
            float xv[M_FIXED][8];
            float x_sum[M_FIXED];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M_FIXED; ++m) {
                const device bfloat4* xp =
                    reinterpret_cast<const device bfloat4*>(x + size_t(m) * size_t(K) + k_idx);
                bfloat4 x0 = xp[0];
                bfloat4 x1 = xp[1];
                xv[m][0] = float(x0.x); xv[m][1] = float(x0.y);
                xv[m][2] = float(x0.z); xv[m][3] = float(x0.w);
                xv[m][4] = float(x1.x); xv[m][5] = float(x1.y);
                xv[m][6] = float(x1.z); xv[m][7] = float(x1.w);
                x_sum[m] = ((xv[m][0] + xv[m][1]) + (xv[m][2] + xv[m][3]))
                         + ((xv[m][4] + xv[m][5]) + (xv[m][6] + xv[m][7]));
            }
            uint g_idx = k_idx >> g_shift;

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                float wv[8];
                load_8_weights<BITS>(w_rows[r], k_idx, wv);
                float sc = float(s_rows[r][g_idx]);
                float bi = float(b_rows[r][g_idx]);
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M_FIXED; ++m) {
                    float dot = dot8_ilp(wv, xv[m]);
                    acc[r][m] = fma(dot, sc, fma(x_sum[m], bi, acc[r][m]));
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        uint row = row0 + r;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M_FIXED; ++m) {
            float total = simd_sum(acc[r][m]);
            if (lane == 0 && row < p.N) {
                y[size_t(m) * size_t(p.N) + row] = bfloat(total);
            }
        }
    }
}

// Generic M >= 5 small-M weight-reusing kernel (NR = 2, chunks of 8 tokens -> supports any M <= 32).
template <int BITS>
inline void qmm_small_m_impl(
    const device bfloat* x,
    const device uchar* w_q,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat* y,
    constant QuantParams& p,
    uint lane,
    uint sg_id
) {
    constexpr uint NR = 2;
    uint row0 = sg_id * NR;
    if (row0 >= p.N) {
        return;
    }
    uint K = p.K;
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;

    const device uchar* w_rows[NR];
    const device bfloat* s_rows[NR];
    const device bfloat* b_rows[NR];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        uint row = min(row0 + r, p.N - 1);
        w_rows[r] = w_q + size_t(row) * row_stride_bytes;
        s_rows[r] = scales + size_t(row) * size_t(n_groups);
        b_rows[r] = biases + size_t(row) * size_t(n_groups);
    }

    for (uint m0 = 0u; m0 < p.M; m0 += 8u) {
        uint mc = min(8u, p.M - m0);
        float acc[NR][8];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            #pragma clang loop unroll(full)
            for (uint m = 0; m < 8; ++m) {
                acc[r][m] = 0.0f;
            }
        }

        for (uint k_base = 0; k_base < K; k_base += 256) {
            uint k_idx = k_base + lane * 8;
            if (k_idx < K) {
                uint g_idx = k_idx >> g_shift;
                float wv[NR][8];
                float sc[NR];
                float bi[NR];
                #pragma clang loop unroll(full)
                for (uint r = 0; r < NR; ++r) {
                    load_8_weights<BITS>(w_rows[r], k_idx, wv[r]);
                    sc[r] = float(s_rows[r][g_idx]);
                    bi[r] = float(b_rows[r][g_idx]);
                }
                // Static unroll over 0..8 keeps `acc[NR][8]` 100% in hardware registers (zero stack spill!).
                #pragma clang loop unroll(full)
                for (uint m = 0; m < 8; ++m) {
                    if (m < mc) {
                        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(
                            x + size_t(m0 + m) * size_t(K) + k_idx
                        );
                        bfloat4 x0 = xp[0], x1 = xp[1];
                        float xv[8] = {
                            float(x0.x), float(x0.y), float(x0.z), float(x0.w),
                            float(x1.x), float(x1.y), float(x1.z), float(x1.w)
                        };
                        float xs = ((xv[0] + xv[1]) + (xv[2] + xv[3]))
                                 + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
                        #pragma clang loop unroll(full)
                        for (uint r = 0; r < NR; ++r) {
                            float dot = dot8_ilp(wv[r], xv);
                            acc[r][m] = fma(dot, sc[r], fma(xs, bi[r], acc[r][m]));
                        }
                    }
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            uint row = row0 + r;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < 8; ++m) {
                if (m < mc) {
                    float total = simd_sum(acc[r][m]);
                    if (lane == 0 && row < p.N) {
                        y[size_t(m0 + m) * size_t(p.N) + row] = bfloat(total);
                    }
                }
            }
        }
    }
}

#define DEFINE_SMALL_M_KERNELS(BITS)                                               \
    kernel void qmm_m2_##BITS##b(                                                  \
        const device bfloat* x [[buffer(0)]],                                      \
        const device uchar* w_q [[buffer(1)]],                                     \
        const device bfloat* scales [[buffer(2)]],                                 \
        const device bfloat* biases [[buffer(3)]],                                 \
        device bfloat* y [[buffer(4)]],                                            \
        constant QuantParams& p [[buffer(5)]],                                     \
        uint lane [[thread_index_in_simdgroup]],                                   \
        uint2 gid [[thread_position_in_grid]]                                      \
    ) {                                                                            \
        qmm_fixed_m_impl<BITS, 2, 4>(x, w_q, scales, biases, y, p, lane, gid.y);   \
    }                                                                              \
    kernel void qmm_m3_##BITS##b(                                                  \
        const device bfloat* x [[buffer(0)]],                                      \
        const device uchar* w_q [[buffer(1)]],                                     \
        const device bfloat* scales [[buffer(2)]],                                 \
        const device bfloat* biases [[buffer(3)]],                                 \
        device bfloat* y [[buffer(4)]],                                            \
        constant QuantParams& p [[buffer(5)]],                                     \
        uint lane [[thread_index_in_simdgroup]],                                   \
        uint2 gid [[thread_position_in_grid]]                                      \
    ) {                                                                            \
        qmm_fixed_m_impl<BITS, 3, 4>(x, w_q, scales, biases, y, p, lane, gid.y);   \
    }                                                                              \
    kernel void qmm_m4_##BITS##b(                                                  \
        const device bfloat* x [[buffer(0)]],                                      \
        const device uchar* w_q [[buffer(1)]],                                     \
        const device bfloat* scales [[buffer(2)]],                                 \
        const device bfloat* biases [[buffer(3)]],                                 \
        device bfloat* y [[buffer(4)]],                                            \
        constant QuantParams& p [[buffer(5)]],                                     \
        uint lane [[thread_index_in_simdgroup]],                                   \
        uint2 gid [[thread_position_in_grid]]                                      \
    ) {                                                                            \
        qmm_fixed_m_impl<BITS, 4, 2>(x, w_q, scales, biases, y, p, lane, gid.y);   \
    }                                                                              \
    kernel void qmm_small_m_##BITS##b(                                             \
        const device bfloat* x [[buffer(0)]],                                      \
        const device uchar* w_q [[buffer(1)]],                                     \
        const device bfloat* scales [[buffer(2)]],                                 \
        const device bfloat* biases [[buffer(3)]],                                 \
        device bfloat* y [[buffer(4)]],                                            \
        constant QuantParams& p [[buffer(5)]],                                     \
        uint lane [[thread_index_in_simdgroup]],                                   \
        uint2 gid [[thread_position_in_grid]]                                      \
    ) {                                                                            \
        qmm_small_m_impl<BITS>(x, w_q, scales, biases, y, p, lane, gid.y);         \
    }

DEFINE_SMALL_M_KERNELS(8)
DEFINE_SMALL_M_KERNELS(6)
DEFINE_SMALL_M_KERNELS(4)
DEFINE_SMALL_M_KERNELS(3)

// ---------------------------------------------------------------------------
// 3. Large-M Metal 4 NAX Quantized MatMul (`M >= 9`, Prefill, `clade:RFC-69`)
//    Tile: BM = 64, BN = 64, BK = 64 (= G = 64!); 4 simdgroups (2x2 of 32x32).
//    - `BK = 64` halves threadgroup barriers AND halves scale/bias loads per G=64 group!
//    - 128-bit `uint4` dequant loads for 4b/8b (2 threads/row -> 32 weights/thread, 1 scale load!)
//    - `As[64*72] + Bs[64*72]` = 18.4 KiB threadgroup SRAM with `matmul2d<16, 32, 16>`
//      (8 NAX ops per barrier, zero register spill!).
//    - Full interior tiles use native cooperative `c.store()` / coalesced writeback!
//    Grid (threadgroups): (ceil(N / 64), ceil(M / 64), 1), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

constant constexpr uint NAX_BM = 64;
constant constexpr uint NAX_BN = 64;
constant constexpr uint NAX_BK = 64;
constant constexpr uint NAX_B_STRIDE = NAX_BK + 8; // 72 bf16 = 144B -> 9.2 KiB Bs (3 TGs/core!)

template <int BITS>
inline void dequant_b_32_fast(
    const device uchar* wr,
    uint gk0,
    float sc,
    float bi,
    threadgroup bfloat4* dst4
);

template <>
inline void dequant_b_32_fast<4>(
    const device uchar* wr,
    uint gk0,
    float sc,
    float bi,
    threadgroup bfloat4* dst4
) {
    uint4 p4 = *reinterpret_cast<const device uint4*>(wr + (gk0 >> 1));
    uint words[4] = {p4.x, p4.y, p4.z, p4.w};
    #pragma clang loop unroll(full)
    for (uint ch = 0; ch < 4; ++ch) {
        uint w = words[ch];
        dst4[ch * 2] = bfloat4(
            bfloat(fma(float((w      ) & 0xFu), sc, bi)),
            bfloat(fma(float((w >>  4) & 0xFu), sc, bi)),
            bfloat(fma(float((w >>  8) & 0xFu), sc, bi)),
            bfloat(fma(float((w >> 12) & 0xFu), sc, bi))
        );
        dst4[ch * 2 + 1] = bfloat4(
            bfloat(fma(float((w >> 16) & 0xFu), sc, bi)),
            bfloat(fma(float((w >> 20) & 0xFu), sc, bi)),
            bfloat(fma(float((w >> 24) & 0xFu), sc, bi)),
            bfloat(fma(float((w >> 28) & 0xFu), sc, bi))
        );
    }
}

template <>
inline void dequant_b_32_fast<8>(
    const device uchar* wr,
    uint gk0,
    float sc,
    float bi,
    threadgroup bfloat4* dst4
) {
    const device uchar4* p = reinterpret_cast<const device uchar4*>(wr + gk0);
    #pragma clang loop unroll(full)
    for (uint ch = 0; ch < 8; ++ch) {
        uchar4 u = p[ch];
        dst4[ch] = bfloat4(
            bfloat(fma(float(u.x), sc, bi)),
            bfloat(fma(float(u.y), sc, bi)),
            bfloat(fma(float(u.z), sc, bi)),
            bfloat(fma(float(u.w), sc, bi))
        );
    }
}

template <>
inline void dequant_b_32_fast<6>(
    const device uchar* wr,
    uint gk0,
    float sc,
    float bi,
    threadgroup bfloat4* dst4
) {
    // 32 weights * 6 bits = 24 bytes = 6 aligned `uint`s!
    const device uint* p32 = reinterpret_cast<const device uint*>(wr + (gk0 >> 4) * 12);
    #pragma clang loop unroll(full)
    for (uint half_i = 0; half_i < 2; ++half_i) {
        uint u0 = p32[half_i * 3 + 0];
        uint u1 = p32[half_i * 3 + 1];
        uint u2 = p32[half_i * 3 + 2];
        dst4[half_i * 4 + 0] = bfloat4(
            bfloat(fma(float( u0        & 0x3Fu), sc, bi)),
            bfloat(fma(float((u0 >>  6) & 0x3Fu), sc, bi)),
            bfloat(fma(float((u0 >> 12) & 0x3Fu), sc, bi)),
            bfloat(fma(float((u0 >> 18) & 0x3Fu), sc, bi))
        );
        dst4[half_i * 4 + 1] = bfloat4(
            bfloat(fma(float((u0 >> 24) & 0x3Fu), sc, bi)),
            bfloat(fma(float(((u0 >> 30) | (u1 << 2)) & 0x3Fu), sc, bi)),
            bfloat(fma(float((u1 >>  4) & 0x3Fu), sc, bi)),
            bfloat(fma(float((u1 >> 10) & 0x3Fu), sc, bi))
        );
        dst4[half_i * 4 + 2] = bfloat4(
            bfloat(fma(float((u1 >> 16) & 0x3Fu), sc, bi)),
            bfloat(fma(float((u1 >> 22) & 0x3Fu), sc, bi)),
            bfloat(fma(float(((u1 >> 28) | (u2 << 4)) & 0x3Fu), sc, bi)),
            bfloat(fma(float((u2 >>  2) & 0x3Fu), sc, bi))
        );
        dst4[half_i * 4 + 3] = bfloat4(
            bfloat(fma(float((u2 >>  8) & 0x3Fu), sc, bi)),
            bfloat(fma(float((u2 >> 14) & 0x3Fu), sc, bi)),
            bfloat(fma(float((u2 >> 20) & 0x3Fu), sc, bi)),
            bfloat(fma(float((u2 >> 26) & 0x3Fu), sc, bi))
        );
    }
}

template <>
inline void dequant_b_32_fast<3>(
    const device uchar* wr,
    uint gk0,
    float sc,
    float bi,
    threadgroup bfloat4* dst4
) {
    // 32 weights * 3 bits = 12 bytes = 3 aligned `uint`s!
    const device uint* p32 = reinterpret_cast<const device uint*>(wr + (gk0 >> 3) * 3);
    uint u0 = p32[0], u1 = p32[1], u2 = p32[2];
    uint b0 = u0 & 0xFFFFFFu;
    uint b1 = (u0 >> 24) | ((u1 & 0xFFFFu) << 8);
    uint b2 = (u1 >> 16) | ((u2 & 0xFFu) << 16);
    uint b3 = u2 >> 8;
    uint bs[4] = {b0, b1, b2, b3};
    #pragma clang loop unroll(full)
    for (uint ch = 0; ch < 4; ++ch) {
        uint v = bs[ch];
        dst4[ch * 2] = bfloat4(
            bfloat(fma(float((v      ) & 7u), sc, bi)),
            bfloat(fma(float((v >>  3) & 7u), sc, bi)),
            bfloat(fma(float((v >>  6) & 7u), sc, bi)),
            bfloat(fma(float((v >>  9) & 7u), sc, bi))
        );
        dst4[ch * 2 + 1] = bfloat4(
            bfloat(fma(float((v >> 12) & 7u), sc, bi)),
            bfloat(fma(float((v >> 15) & 7u), sc, bi)),
            bfloat(fma(float((v >> 18) & 7u), sc, bi)),
            bfloat(fma(float((v >> 21) & 7u), sc, bi))
        );
    }
}

template <int BITS, uint BM>
inline void qmm_nax_impl(
    device bfloat* x,
    const device uchar* w_q,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat* y,
    constant QuantParams& p,
    uint2 tgid,
    uint lane,
    uint sg_idx,
    threadgroup bfloat* Bs
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310 && __METAL_VERSION__ < 400
    , threadgroup bfloat* As
#endif
) {
    constexpr uint BN = NAX_BN;
    constexpr uint BK = NAX_BK;
    constexpr uint B_STRIDE = NAX_B_STRIDE;

    uint m_block = tgid.y * BM;
    uint n_block = tgid.x * BN;
    uint tid = sg_idx * 32 + lane; // 0..127

    uint K = p.K;
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;
    int m_rem = (m_block < p.M) ? int(min(BM, p.M - m_block)) : 0;

#if __METAL_VERSION__ >= 400
    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), 64, 64,
        false, // transpose_left
        true,  // transpose_right: B is [64, 64] row-major (N x K)
        true,  // relaxed_precision
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> mm_op;
    auto c = mm_op.template get_destination_cooperative_tensor<DevBf16Tensor, TgBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            c[i] = 0.0f;
        }
    }
#elif defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
    constexpr uint SG_M_TILES = (BM >= 16u) ? (BM / 16u) : 1u;
    constexpr uint SG_N_TILES = 4u; // 4 * 8 = 32 cols per simdgroup (2x2 simdgroups -> 64 cols)
    uint sg_m = (BM >= 16u) ? ((sg_idx >> 1) * (SG_M_TILES * 8u)) : 0u;
    uint sg_n = (sg_idx & 1u) * 32u;
    simdgroup_float8x8 acc_sg[SG_M_TILES][SG_N_TILES];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < SG_M_TILES; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < SG_N_TILES; ++j) {
            acc_sg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    uint a_r_base = tid >> 4;        // 0..7 (16 threads/row -> 64 bfloats = 128 B coalesced)
    uint a_c_off = (tid & 15u) << 2; // 0, 4, ..., 60
#else
    constexpr uint SG_ROWS = (BM + 1u) / 2u;
    uint sg_m = (sg_idx >> 1) * SG_ROWS;
    uint sg_n = (sg_idx & 1) * 32;
    float acc_fb[SG_ROWS];
    for (uint m = 0; m < SG_ROWS; ++m) {
        acc_fb[m] = 0.0f;
    }
#endif

    // Hoist per-thread B-row base pointers out of the K loop.
    uint b_row = tid >> 1;          // 0..63
    uint b_col0 = (tid & 1) * 32;   // 0 or 32
    uint gn_b = n_block + b_row;
    bool b_valid = (gn_b < p.N);
    const device uchar* b_wr = b_valid ? (w_q + size_t(gn_b) * row_stride_bytes) : w_q;
    const device bfloat* b_sr = b_valid ? (scales + size_t(gn_b) * size_t(n_groups)) : scales;
    const device bfloat* b_br = b_valid ? (biases + size_t(gn_b) * size_t(n_groups)) : biases;
    threadgroup bfloat4* b_dst4 =
        reinterpret_cast<threadgroup bfloat4*>(Bs + b_row * B_STRIDE + b_col0);

    for (uint k_base = 0; k_base < K; k_base += BK) {
        uint gk_b = k_base + b_col0;
        if (b_valid && gk_b < K) {
            uint g_idx = gk_b >> g_shift;
            dequant_b_32_fast<BITS>(b_wr, gk_b, float(b_sr[g_idx]), float(b_br[g_idx]), b_dst4);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) {
                b_dst4[j] = bfloat4(bfloat(0.0f));
            }
        }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310 && __METAL_VERSION__ < 400
        #pragma clang loop unroll(full)
        for (uint step = 0u; step < BM; step += 8u) {
            uint r = a_r_base + step;
            uint gm = m_block + r;
            threadgroup bfloat4* dst_a4 =
                reinterpret_cast<threadgroup bfloat4*>(As + r * B_STRIDE + a_c_off);
            if (gm < p.M && (k_base + a_c_off + 3u) < K) {
                *dst_a4 = *reinterpret_cast<const device bfloat4*>(
                    x + size_t(gm) * size_t(K) + k_base + a_c_off
                );
            } else {
                *dst_a4 = bfloat4(bfloat(0.0f));
            }
        }
#endif

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (m_rem > 0) {
#if __METAL_VERSION__ >= 400
            auto a_sub = DevBf16Tensor(
                x + size_t(m_block) * size_t(K) + k_base,
                dextents<int, 2>(64, m_rem),
                array<int, 2>{1, int(K)}
            );
            auto b_sub = TgBf16Tensor(
                Bs,
                dextents<int, 2>(64, 64),
                array<int, 2>{1, int(B_STRIDE)}
            );
            mm_op.run(a_sub, b_sub, c);
#elif defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_bfloat8x8 a_frag[SG_M_TILES];
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < SG_M_TILES; ++i) {
                    simdgroup_load(
                        a_frag[i],
                        As + (sg_m + i * 8u) * B_STRIDE + kk,
                        B_STRIDE
                    );
                }
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < SG_N_TILES; ++j) {
                    simdgroup_bfloat8x8 b_frag;
                    simdgroup_load(
                        b_frag,
                        Bs + (sg_n + j * 8u) * B_STRIDE + kk,
                        B_STRIDE,
                        ulong2(0, 0),
                        true
                    );
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < SG_M_TILES; ++i) {
                        simdgroup_multiply_accumulate(
                            acc_sg[i][j], a_frag[i], b_frag, acc_sg[i][j]
                        );
                    }
                }
            }
#else
            uint bn_local = sg_n + lane;
            const threadgroup bfloat* br = Bs + bn_local * B_STRIDE;
            for (uint m = 0; m < SG_ROWS; ++m) {
                uint gm = m_block + sg_m + m;
                if (gm < p.M) {
                    float s = acc_fb[m];
                    const device bfloat* ar = x + size_t(gm) * size_t(K) + k_base;
                    for (uint kk = 0; kk < BK; ++kk) {
                        s = fma(float(ar[kk]), float(br[kk]), s);
                    }
                    acc_fb[m] = s;
                }
            }
#endif
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Coalesced epilogue writeback (reuses `Bs` SRAM on full tiles, direct scatter on edge tiles).
    if (m_rem > 0) {
#if __METAL_VERSION__ >= 400
        if ((m_block + BM <= p.M) && (n_block + BN <= p.N)) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < c.get_capacity(); ++i) {
                if (c.is_valid_element(i)) {
                    auto coord = c.get_multidimensional_index(i);
                    Bs[uint(coord[1]) * 64 + uint(coord[0])] = bfloat(c[i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint total_v4 = (BM * 64u) >> 2; // BM * 16 bfloat4s
            for (uint idx = tid; idx < total_v4; idx += 128u) {
                uint o_row = idx >> 4;        // 0..BM-1
                uint o_col4 = idx & 15u;      // 0..15
                const threadgroup bfloat4* src4 =
                    reinterpret_cast<const threadgroup bfloat4*>(Bs + o_row * 64u);
                device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
                    y + size_t(m_block + o_row) * size_t(p.N) + n_block
                );
                dst4[o_col4] = src4[o_col4];
            }
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < c.get_capacity(); ++i) {
                if (c.is_valid_element(i)) {
                    auto coord = c.get_multidimensional_index(i);
                    uint gn = n_block + uint(coord[0]);
                    uint gm = m_block + uint(coord[1]);
                    if (gm < p.M && gn < p.N) {
                        y[size_t(gm) * size_t(p.N) + gn] = bfloat(c[i]);
                    }
                }
            }
        }
#elif defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
        threadgroup float* my_tile = reinterpret_cast<threadgroup float*>(Bs) + sg_idx * 64u;
        bool write_sg = (BM >= 16u) || (sg_idx < 2u);
        if (write_sg) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < SG_M_TILES; ++i) {
                uint r_tile = m_block + sg_m + i * 8u;
                if (r_tile >= p.M) {
                    continue;
                }
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < SG_N_TILES; ++j) {
                    uint c_tile = n_block + sg_n + j * 8u;
                    if (c_tile >= p.N) {
                        continue;
                    }
                    simdgroup_store(acc_sg[i][j], my_tile, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    uint r0 = lane >> 3;
                    uint c0 = lane & 7u;
                    uint gm0 = r_tile + r0;
                    uint gm1 = r_tile + r0 + 4u;
                    uint gn = c_tile + c0;
                    if (gn < p.N) {
                        if (gm0 < p.M) {
                            y[size_t(gm0) * size_t(p.N) + gn] = bfloat(my_tile[lane]);
                        }
                        if (gm1 < p.M) {
                            y[size_t(gm1) * size_t(p.N) + gn] = bfloat(my_tile[lane + 32u]);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
#else
        uint gn = n_block + sg_n + lane;
        if (gn < p.N) {
            for (uint m = 0; m < SG_ROWS; ++m) {
                uint gm = m_block + sg_m + m;
                if (gm < p.M) {
                    y[size_t(gm) * size_t(p.N) + gn] = bfloat(acc_fb[m]);
                }
            }
        }
#endif
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310 && __METAL_VERSION__ < 400
#define DEFINE_QMM_NAX_KERNEL(BITS)                                                    \
    kernel void qmm_tiled_##BITS##b(                                                   \
        device bfloat* x [[buffer(0)]],                                                \
        const device uchar* w_q [[buffer(1)]],                                         \
        const device bfloat* scales [[buffer(2)]],                                     \
        const device bfloat* biases [[buffer(3)]],                                     \
        device bfloat* y [[buffer(4)]],                                                \
        constant QuantParams& p [[buffer(5)]],                                         \
        uint2 tgid [[threadgroup_position_in_grid]],                                   \
        uint lane [[thread_index_in_simdgroup]],                                       \
        uint sg_idx [[simdgroup_index_in_threadgroup]]                                 \
    ) {                                                                                \
        alignas(16) threadgroup bfloat Bs[NAX_BN * NAX_B_STRIDE];                      \
        alignas(16) threadgroup bfloat As[NAX_BM * NAX_B_STRIDE];                      \
        qmm_nax_impl<BITS, NAX_BM>(                                                    \
            x, w_q, scales, biases, y, p, tgid, lane, sg_idx, Bs, As                   \
        );                                                                             \
    }                                                                                  \
    kernel void qmm_nax16_##BITS##b(                                                   \
        device bfloat* x [[buffer(0)]],                                                \
        const device uchar* w_q [[buffer(1)]],                                         \
        const device bfloat* scales [[buffer(2)]],                                     \
        const device bfloat* biases [[buffer(3)]],                                     \
        device bfloat* y [[buffer(4)]],                                                \
        constant QuantParams& p [[buffer(5)]],                                         \
        uint2 tgid [[threadgroup_position_in_grid]],                                   \
        uint lane [[thread_index_in_simdgroup]],                                       \
        uint sg_idx [[simdgroup_index_in_threadgroup]]                                 \
    ) {                                                                                \
        threadgroup bfloat Bs[NAX_BN * NAX_B_STRIDE];                                  \
        threadgroup bfloat As[16u * NAX_B_STRIDE];                                     \
        qmm_nax_impl<BITS, 16u>(                                                       \
            x, w_q, scales, biases, y, p, tgid, lane, sg_idx, Bs, As                   \
        );                                                                             \
    }                                                                                  \
    kernel void qmm_nax8_##BITS##b(                                                    \
        device bfloat* x [[buffer(0)]],                                                \
        const device uchar* w_q [[buffer(1)]],                                         \
        const device bfloat* scales [[buffer(2)]],                                     \
        const device bfloat* biases [[buffer(3)]],                                     \
        device bfloat* y [[buffer(4)]],                                                \
        constant QuantParams& p [[buffer(5)]],                                         \
        uint2 tgid [[threadgroup_position_in_grid]],                                   \
        uint lane [[thread_index_in_simdgroup]],                                       \
        uint sg_idx [[simdgroup_index_in_threadgroup]]                                 \
    ) {                                                                                \
        threadgroup bfloat Bs[NAX_BN * NAX_B_STRIDE];                                  \
        threadgroup bfloat As[8u * NAX_B_STRIDE];                                      \
        qmm_nax_impl<BITS, 8u>(                                                        \
            x, w_q, scales, biases, y, p, tgid, lane, sg_idx, Bs, As                   \
        );                                                                             \
    }
#else
#define DEFINE_QMM_NAX_KERNEL(BITS)                                                    \
    kernel void qmm_tiled_##BITS##b(                                                   \
        device bfloat* x [[buffer(0)]],                                                \
        const device uchar* w_q [[buffer(1)]],                                         \
        const device bfloat* scales [[buffer(2)]],                                     \
        const device bfloat* biases [[buffer(3)]],                                     \
        device bfloat* y [[buffer(4)]],                                                \
        constant QuantParams& p [[buffer(5)]],                                         \
        uint2 tgid [[threadgroup_position_in_grid]],                                   \
        uint lane [[thread_index_in_simdgroup]],                                       \
        uint sg_idx [[simdgroup_index_in_threadgroup]]                                 \
    ) {                                                                                \
        threadgroup bfloat Bs[NAX_BN * NAX_B_STRIDE];                                  \
        qmm_nax_impl<BITS, NAX_BM>(                                                    \
            x, w_q, scales, biases, y, p, tgid, lane, sg_idx, Bs                       \
        );                                                                             \
    }                                                                                  \
    kernel void qmm_nax16_##BITS##b(                                                   \
        device bfloat* x [[buffer(0)]],                                                \
        const device uchar* w_q [[buffer(1)]],                                         \
        const device bfloat* scales [[buffer(2)]],                                     \
        const device bfloat* biases [[buffer(3)]],                                     \
        device bfloat* y [[buffer(4)]],                                                \
        constant QuantParams& p [[buffer(5)]],                                         \
        uint2 tgid [[threadgroup_position_in_grid]],                                   \
        uint lane [[thread_index_in_simdgroup]],                                       \
        uint sg_idx [[simdgroup_index_in_threadgroup]]                                 \
    ) {                                                                                \
        threadgroup bfloat Bs[NAX_BN * NAX_B_STRIDE];                                  \
        qmm_nax_impl<BITS, 16u>(                                                       \
            x, w_q, scales, biases, y, p, tgid, lane, sg_idx, Bs                       \
        );                                                                             \
    }                                                                                  \
    kernel void qmm_nax8_##BITS##b(                                                    \
        device bfloat* x [[buffer(0)]],                                                \
        const device uchar* w_q [[buffer(1)]],                                         \
        const device bfloat* scales [[buffer(2)]],                                     \
        const device bfloat* biases [[buffer(3)]],                                     \
        device bfloat* y [[buffer(4)]],                                                \
        constant QuantParams& p [[buffer(5)]],                                         \
        uint2 tgid [[threadgroup_position_in_grid]],                                   \
        uint lane [[thread_index_in_simdgroup]],                                       \
        uint sg_idx [[simdgroup_index_in_threadgroup]]                                 \
    ) {                                                                                \
        threadgroup bfloat Bs[NAX_BN * NAX_B_STRIDE];                                  \
        qmm_nax_impl<BITS, 8u>(                                                        \
            x, w_q, scales, biases, y, p, tgid, lane, sg_idx, Bs                       \
        );                                                                             \
    }
#endif

DEFINE_QMM_NAX_KERNEL(8)
DEFINE_QMM_NAX_KERNEL(6)
DEFINE_QMM_NAX_KERNEL(4)
DEFINE_QMM_NAX_KERNEL(3)

// ---------------------------------------------------------------------------
// 4. Narrow-N Intra-TG 4-Way Split-K Metal 4 NAX QMM (`5 <= M <= 16`, `32 <= N < 1024`)
//    Targets `hc.down` (`N = 260, K = 8192`, 81 layers/step!): `BN = 16` launches 17 TGs x 4
//    independent NAX simdgroups (splitting K by 4 with ZERO `threadgroup_barrier` inside the K
//    loop and ZERO global Split-K buffers!), reducing into `Bs` once at epilogue.
//    Grid (threadgroups): (ceil(N / 16), ceil(M / BM), 1), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

template <int BITS, uint BM>
inline void qmm_nax_narrow_impl(
    device bfloat* x,
    const device uchar* w_q,
    const device bfloat* scales,
    const device bfloat* biases,
    device bfloat* y,
    constant QuantParams& p,
    uint2 tgid,
    uint lane,
    uint sg_idx,
    threadgroup bfloat* Bs
) {
    constexpr uint BN = 16u;
    constexpr uint BK = 64u;
    constexpr uint B_STRIDE = 72u; // 16 * 72 * 2 = 2304 B per simdgroup -> 9216 B total

    uint m_block = tgid.y * BM;
    uint n_block = tgid.x * BN;
    uint tid = sg_idx * 32u + lane; // 0..127
    uint K = p.K;
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;
    int m_rem = (m_block < p.M) ? int(min(BM, p.M - m_block)) : 0;

    threadgroup bfloat* my_bs = Bs + sg_idx * (BN * B_STRIDE);
    uint b_row = lane >> 1;          // 0..15
    uint b_col0 = (lane & 1u) * 32u; // 0 or 32
    uint gn_b = n_block + b_row;
    bool b_valid = (gn_b < p.N);
    const device uchar* b_wr = b_valid ? (w_q + size_t(gn_b) * row_stride_bytes) : w_q;
    const device bfloat* b_sr = b_valid ? (scales + size_t(gn_b) * size_t(n_groups)) : scales;
    const device bfloat* b_br = b_valid ? (biases + size_t(gn_b) * size_t(n_groups)) : biases;
    threadgroup bfloat4* b_dst4 =
        reinterpret_cast<threadgroup bfloat4*>(my_bs + b_row * B_STRIDE + b_col0);

#if __METAL_VERSION__ >= 400
    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), 16, 64,
        false, // transpose_left
        true,  // transpose_right: B is [16, 64] row-major (N x K)
        true,  // relaxed_precision
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm_op;
    auto c = mm_op.template get_destination_cooperative_tensor<DevBf16Tensor, TgBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            c[i] = 0.0f;
        }
    }

    for (uint k_base = sg_idx * BK; k_base < K; k_base += 4u * BK) {
        uint gk_b = k_base + b_col0;
        if (b_valid && gk_b < K) {
            uint g_idx = gk_b >> g_shift;
            dequant_b_32_fast<BITS>(b_wr, gk_b, float(b_sr[g_idx]), float(b_br[g_idx]), b_dst4);
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                b_dst4[j] = bfloat4(bfloat(0.0f));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (m_rem > 0) {
            auto a_sub = DevBf16Tensor(
                x + size_t(m_block) * size_t(K) + k_base,
                dextents<int, 2>(64, m_rem),
                array<int, 2>{1, int(K)}
            );
            auto b_sub = TgBf16Tensor(
                my_bs,
                dextents<int, 2>(64, 16),
                array<int, 2>{1, int(B_STRIDE)}
            );
            mm_op.run(a_sub, b_sub, c);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse `Bs` (`9216 B`) as `float partial[4][BM * 16]` (`<= 4096 B`) for final 4-way Split-K sum.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* partial = reinterpret_cast<threadgroup float*>(Bs);
    uint sg_off = sg_idx * (BM * BN);
    #pragma clang loop unroll(full)
    for (int i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto coord = c.get_multidimensional_index(i);
            partial[sg_off + uint(coord[1]) * BN + uint(coord[0])] = c[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (m_rem > 0) {
        uint tile_elems = BM * BN;
        for (uint idx = tid; idx < tile_elems; idx += 128u) {
            uint lm = idx >> 4;
            uint ln = idx & 15u;
            uint gm = m_block + lm;
            uint gn = n_block + ln;
            if (gm < p.M && gn < p.N) {
                float sum = partial[0u * tile_elems + idx]
                          + partial[1u * tile_elems + idx]
                          + partial[2u * tile_elems + idx]
                          + partial[3u * tile_elems + idx];
                y[size_t(gm) * size_t(p.N) + gn] = bfloat(sum);
            }
        }
    }
#else
    // Portable Metal 3.2 fallback: unused on pre-M5 GPUs (`nax_cb_qmm == false`).
    (void)x; (void)y; (void)b_wr; (void)b_sr; (void)b_br; (void)b_dst4; (void)m_rem; (void)tid;
#endif
}

#define DEFINE_QMM_NAX_NARROW_KERNEL(BITS)                                             \
    kernel void qmm_nax8_narrow_##BITS##b(                                             \
        device bfloat* x [[buffer(0)]],                                                \
        const device uchar* w_q [[buffer(1)]],                                         \
        const device bfloat* scales [[buffer(2)]],                                     \
        const device bfloat* biases [[buffer(3)]],                                     \
        device bfloat* y [[buffer(4)]],                                                \
        constant QuantParams& p [[buffer(5)]],                                         \
        uint2 tgid [[threadgroup_position_in_grid]],                                   \
        uint lane [[thread_index_in_simdgroup]],                                       \
        uint sg_idx [[simdgroup_index_in_threadgroup]]                                 \
    ) {                                                                                \
        threadgroup bfloat Bs[4 * 16 * 72];                                            \
        qmm_nax_narrow_impl<BITS, 8u>(                                                 \
            x, w_q, scales, biases, y, p, tgid, lane, sg_idx, Bs                       \
        );                                                                             \
    }                                                                                  \
    kernel void qmm_nax16_narrow_##BITS##b(                                            \
        device bfloat* x [[buffer(0)]],                                                \
        const device uchar* w_q [[buffer(1)]],                                         \
        const device bfloat* scales [[buffer(2)]],                                     \
        const device bfloat* biases [[buffer(3)]],                                     \
        device bfloat* y [[buffer(4)]],                                                \
        constant QuantParams& p [[buffer(5)]],                                         \
        uint2 tgid [[threadgroup_position_in_grid]],                                   \
        uint lane [[thread_index_in_simdgroup]],                                       \
        uint sg_idx [[simdgroup_index_in_threadgroup]]                                 \
    ) {                                                                                \
        threadgroup bfloat Bs[4 * 16 * 72];                                            \
        qmm_nax_narrow_impl<BITS, 16u>(                                                \
            x, w_q, scales, biases, y, p, tgid, lane, sg_idx, Bs                       \
        );                                                                             \
    }

DEFINE_QMM_NAX_NARROW_KERNEL(8)
DEFINE_QMM_NAX_NARROW_KERNEL(6)
DEFINE_QMM_NAX_NARROW_KERNEL(4)
DEFINE_QMM_NAX_NARROW_KERNEL(3)

// ---------------------------------------------------------------------------
// 7. Fused `lm_head` + Stage-1 Tile-Argmax (`S = 1..=8`, M1–M5+ portable, `clade:DES-476` P2)
//    Eliminates writing `[S, 248320]` BF16 logits to HBM (-1 MB at S=1, -8 MB at S=8!) and
//    replaces `[lm_head -> barrier -> argmax_stage1 -> barrier -> argmax_stage2]` with
//    `[lm_head_argmax_stage1 -> barrier -> argmax_stage2]`.
//    ZERO cross-TG atomics: relies strictly on explicit hardware `batch.barrier()` before Stage 2!
//    Grid (threadgroups): (nb, 1, 1) with `nb <= 256`, Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

template <int BITS>
inline void qmv_lm_head_argmax_impl(
    const device bfloat* x,
    const device uchar* w_q,
    const device bfloat* scales,
    const device bfloat* biases,
    device float* partial_vals,
    device uint* partial_idxs,
    constant QuantParams& p,
    uint lane,
    uint sg_idx,
    uint tgid_x,
    uint nb,
    threadgroup bfloat* x_s,
    threadgroup float* tg_vals,
    threadgroup uint* tg_idxs
) {
    constexpr uint NR = 4;
    uint K = p.K;
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_stride_bytes = (size_t(K) * size_t(BITS)) >> 3;
    uint tid = sg_idx * 32u + lane;

    // Cache `x[0..K]` once in TG SRAM (4 KB for K=2048) so all ~60 row iterations read 1-cycle
    // SRAM instead of re-fetching `x` from L1/L2!
    bool use_xs = (K <= 2048u);
    if (use_xs) {
        for (uint i = tid * 4u; i < K; i += 128u * 4u) {
            *reinterpret_cast<threadgroup bfloat4*>(x_s + i) =
                *reinterpret_cast<const device bfloat4*>(x + i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Contiguous row slice `[start, end)` per TG for 100% sequential DRAM/SLC prefetching!
    uint chunk = (((p.N + nb - 1u) / nb) + 15u) & ~15u;
    uint start = tgid_x * chunk;
    uint end = min(start + chunk, p.N);

    float best_v = -INFINITY;
    uint best_i = p.N;

    for (uint row0 = start + sg_idx * NR; row0 < end; row0 += 4u * NR) {
        float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
        const device uchar* w_rows[NR];
        const device bfloat* s_rows[NR];
        const device bfloat* b_rows[NR];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NR; ++r) {
            uint row = min(row0 + r, p.N - 1u);
            w_rows[r] = w_q + size_t(row) * row_stride_bytes;
            s_rows[r] = scales + size_t(row) * size_t(n_groups);
            b_rows[r] = biases + size_t(row) * size_t(n_groups);
        }

        for (uint k_base = 0u; k_base < K; k_base += 256u) {
            uint k_idx = k_base + lane * 8u;
            if (k_idx < K) {
                bfloat4 x0, x1;
                if (use_xs) {
                    const threadgroup bfloat4* xp = reinterpret_cast<const threadgroup bfloat4*>(x_s + k_idx);
                    x0 = xp[0]; x1 = xp[1];
                } else {
                    const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x + k_idx);
                    x0 = xp[0]; x1 = xp[1];
                }
                float xv[8] = {
                    float(x0.x), float(x0.y), float(x0.z), float(x0.w),
                    float(x1.x), float(x1.y), float(x1.z), float(x1.w)
                };
                float x_sum = ((xv[0] + xv[1]) + (xv[2] + xv[3]))
                            + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
                uint g_idx = k_idx >> g_shift;
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < NR; ++r) {
                    float wv[8];
                    load_8_weights<BITS>(w_rows[r], k_idx, wv);
                    float dot = dot8_ilp(wv, xv);
                    float sc = float(s_rows[r][g_idx]);
                    float bi = float(b_rows[r][g_idx]);
                    acc[r] = fma(dot, sc, fma(x_sum, bi, acc[r]));
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint r = 0u; r < NR; ++r) {
            float total = simd_sum(acc[r]);
            uint row = row0 + r;
            if (lane == 0u && row < end) {
                float rounded = float(bfloat(total));
                if (rounded > best_v || (rounded == best_v && row < best_i)) {
                    best_v = rounded;
                    best_i = row;
                }
            }
        }
    }

    if (lane == 0u) {
        tg_vals[sg_idx] = best_v;
        tg_idxs[sg_idx] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_idx == 0u && lane == 0u) {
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
        partial_vals[tgid_x] = bv;
        partial_idxs[tgid_x] = bi;
    }
}

#define DEFINE_LM_HEAD_ARGMAX_KERNELS(BITS)                                            \
    kernel void qmv_lm_head_argmax_##BITS##b(                                          \
        const device bfloat* x [[buffer(0)]],                                          \
        const device uchar* w_q [[buffer(1)]],                                         \
        const device bfloat* scales [[buffer(2)]],                                     \
        const device bfloat* biases [[buffer(3)]],                                     \
        device float* partial_vals [[buffer(4)]],                                      \
        device uint* partial_idxs [[buffer(5)]],                                       \
        constant QuantParams& p [[buffer(6)]],                                         \
        uint lane [[thread_index_in_simdgroup]],                                       \
        uint sg_idx [[simdgroup_index_in_threadgroup]],                                \
        uint tgid_x [[threadgroup_position_in_grid]],                                  \
        uint num_tgs_x [[threadgroups_per_grid]]                                       \
    ) {                                                                                \
        threadgroup bfloat x_s[2048];                                                  \
        threadgroup float tg_vals[4];                                                  \
        threadgroup uint tg_idxs[4];                                                   \
        qmv_lm_head_argmax_impl<BITS>(                                                 \
            x, w_q, scales, biases, partial_vals, partial_idxs, p,                     \
            lane, sg_idx, tgid_x, num_tgs_x, x_s, tg_vals, tg_idxs                     \
        );                                                                             \
    }

DEFINE_LM_HEAD_ARGMAX_KERNELS(8)
DEFINE_LM_HEAD_ARGMAX_KERNELS(6)
DEFINE_LM_HEAD_ARGMAX_KERNELS(4)

// ---------------------------------------------------------------------------
// 8. Dynamic LoRA Hot-Mount Inference Kernels (M1-M5+ portable, `clade:DES-478` V5-P4)
//    Stage 1: `mid[S, R] = x[S, K] @ A[R, K]^T` (FP32 accumulation)
//    Stage 2: `y[s, col_offset + n] += scale * sum_r mid[s, r] * B[n, r]` (in-place BF16 add)
// ---------------------------------------------------------------------------

struct LoraParams {
    uint s;
    uint in_dim;
    uint rank;
    uint out_dim;
    uint out_stride;
    uint col_offset;
    float scale;
    uint _pad0;
};

kernel void lora_project_a_bf16_native(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* a [[buffer(1)]],
    device float* mid [[buffer(2)]],
    constant LoraParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_idx [[simdgroup_index_in_threadgroup]]
) {
    uint s_idx = tgid.z;
    uint r_idx = tgid.y * 4u + sg_idx;
    if (s_idx >= p.s || r_idx >= p.rank) {
        return;
    }
    const device bfloat* x_row = x + size_t(s_idx) * size_t(p.in_dim);
    const device bfloat* a_row = a + size_t(r_idx) * size_t(p.in_dim);
    float acc = 0.0f;
    uint k4_end = p.in_dim & ~3u;
    for (uint k = lane * 4u; k < k4_end; k += 128u) {
        bfloat4 xv = *reinterpret_cast<const device bfloat4*>(x_row + k);
        bfloat4 av = *reinterpret_cast<const device bfloat4*>(a_row + k);
        acc = fma(float(xv.x), float(av.x), acc);
        acc = fma(float(xv.y), float(av.y), acc);
        acc = fma(float(xv.z), float(av.z), acc);
        acc = fma(float(xv.w), float(av.w), acc);
    }
    for (uint k = k4_end + lane; k < p.in_dim; k += 32u) {
        acc = fma(float(x_row[k]), float(a_row[k]), acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        mid[size_t(s_idx) * size_t(p.rank) + r_idx] = total;
    }
}

kernel void lora_add_b_bf16_native(
    const device float* mid [[buffer(0)]],
    const device bfloat* b [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant LoraParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_mid[256];
    uint s_idx = tgid.y;
    bool use_smem = (p.rank <= 256u);
    if (use_smem && s_idx < p.s && tid < p.rank) {
        s_mid[tid] = mid[size_t(s_idx) * size_t(p.rank) + tid];
    }
    if (use_smem) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint n_idx = tgid.x * 256u + tid;
    if (s_idx >= p.s || n_idx >= p.out_dim) {
        return;
    }
    const device bfloat* b_row = b + size_t(n_idx) * size_t(p.rank);
    const device float* mid_row = mid + size_t(s_idx) * size_t(p.rank);
    float delta = 0.0f;
    if (use_smem) {
        for (uint r = 0u; r < p.rank; ++r) {
            delta = fma(s_mid[r], float(b_row[r]), delta);
        }
    } else {
        for (uint r = 0u; r < p.rank; ++r) {
            delta = fma(mid_row[r], float(b_row[r]), delta);
        }
    }
    size_t y_off = size_t(s_idx) * size_t(p.out_stride) + size_t(p.col_offset) + size_t(n_idx);
    y[y_off] = bfloat(fma(delta, p.scale, float(y[y_off])));
}
