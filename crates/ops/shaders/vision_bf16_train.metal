#include "tensa_bf16_compat.h"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// Shared Native BF16 NHWC 2D Vision & Diffusion Training Kernels (Apple Metal)
//
// Portable across Metal 2.4 (stub/scalar), Metal 3.1+ (native `bfloat` +
// `simdgroup_bfloat8x8`), and Metal 4.0+ (M5+ NAX `matmul2d` Tensor Units).
// Mirrors `cuda/vision_bf16_train.cu` with identical buffer & parameter ABI.
// ============================================================================

inline ushort vbf16_to_u16(bf16_t v) {
    return as_type<ushort>(v);
}

inline bf16_t vbf16_from_u16(ushort u) {
    return as_type<bf16_t>(u);
}

inline uint vbf16_pack2(float a, float b) {
    return uint(vbf16_to_u16(f32_to_bf16(a))) | (uint(vbf16_to_u16(f32_to_bf16(b))) << 16u);
}

inline float vbf16_unpack_lo(uint packed) {
    return bf16_to_f32(vbf16_from_u16(ushort(packed & 0xffffu)));
}

inline float vbf16_unpack_hi(uint packed) {
    return bf16_to_f32(vbf16_from_u16(ushort(packed >> 16u)));
}

inline float vbf16_sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float vbf16_silu_f32(float x) {
    return (x >= -80.0f) ? (x / (1.0f + exp(-x))) : 0.0f;
}

// Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7 in FP32).
inline float vbf16_erf_f32(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                  - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp(-ax * ax);
    return sign * y;
}

inline float vbf16_gelu_exact_f32(float x) {
    return 0.5f * x * (1.0f + vbf16_erf_f32(x * 0.7071067811865475f));
}

inline float vbf16_apply_act(float v, uint act_mode) {
    if (act_mode == 1u) return vbf16_silu_f32(v);
    if (act_mode == 2u) return max(v, 0.0f);
    if (act_mode == 3u) return vbf16_sigmoid_f32(v);
    if (act_mode == 4u) return tanh(clamp(v, -15.0f, 15.0f));
    return v;
}

inline float vbf16_act_deriv(float x, uint act_mode) {
    if (act_mode == 1u) {
        float s = vbf16_sigmoid_f32(x);
        return s * (1.0f + x * (1.0f - s));
    }
    if (act_mode == 2u) return (x > 0.0f) ? 1.0f : 0.0f;
    if (act_mode == 3u) {
        float s = vbf16_sigmoid_f32(x);
        return s * (1.0f - s);
    }
    if (act_mode == 4u) {
        float t = tanh(clamp(x, -15.0f, 15.0f));
        return 1.0f - t * t;
    }
    return 1.0f;
}

inline void vbf16_atomic_add_f32(device atomic_uint* addr, float val) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 300
    atomic_fetch_add_explicit(
        reinterpret_cast<device atomic_float*>(addr),
        val,
        memory_order_relaxed
    );
#else
    uint old_bits = atomic_load_explicit(addr, memory_order_relaxed);
    while (true) {
        float next_val = as_type<float>(old_bits) + val;
        uint new_bits = as_type<uint>(next_val);
        if (atomic_compare_exchange_weak_explicit(
                addr, &old_bits, new_bits, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
#endif
}

inline void vbf16_tg_atomic_add_f32(threadgroup atomic_uint* addr, float val) {
    uint old_bits = atomic_load_explicit(addr, memory_order_relaxed);
    while (true) {
        float next_val = as_type<float>(old_bits) + val;
        uint new_bits = as_type<uint>(next_val);
        if (atomic_compare_exchange_weak_explicit(
                addr, &old_bits, new_bits, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Parameter structs (byte-identical to `crates/ops/src/vision_bf16_train*.rs`)
// ---------------------------------------------------------------------------

struct Vbf16GemmParams {
    uint m;
    uint k;
    uint n;
    uint has_bias;
    float alpha;
    float beta;
    uint _pad0;
    uint _pad1;
};

struct Vbf16Im2ColParams {
    uint batch;
    uint c_in;
    uint h_in;
    uint w_in;
    uint h_out;
    uint w_out;
    uint kh;
    uint kw;
    uint sh;
    uint sw;
    uint ph;
    uint pw;
};

struct Vbf16Col2ImParams {
    uint batch;
    uint c_in;
    uint h_in;
    uint w_in;
    uint h_out;
    uint w_out;
    uint kh;
    uint kw;
    uint sh;
    uint sw;
    uint ph;
    uint pw;
    float beta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Vbf16DeformParams {
    uint batch;
    uint c_in;
    uint h;
    uint w;
    float l1_scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Vbf16GroupNormParams {
    uint batch;
    uint channels;
    uint hw;
    uint num_groups;
    float eps;
    uint has_affine;
    uint act_mode;
    float beta;
};

struct Vbf16GroupNormAddBiasParams {
    uint batch;
    uint channels;
    uint hw;
    uint num_groups;
    float eps;
    uint has_affine;
    uint act_mode;
    float beta_x;
    float beta_p;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Vbf16MultiSplitParams {
    uint rows;
    uint dim;
    uint ways;
    uint _pad0;
};

struct Vbf16LayerNormParams {
    uint rows;
    uint cols;
    float eps;
    uint has_affine;
    float beta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Vbf16ActParams {
    uint count;
    uint act_mode;
    float beta;
    float scale;
};

struct Vbf16GeGluParams {
    uint rows;
    uint half_dim;
};

struct Vbf16SdpaParams {
    uint batch;
    uint num_heads;
    uint q_len;
    uint k_len;
    uint head_dim;
    float scale;
};

struct Vbf16SpatialParams {
    uint batch;
    uint channels;
    uint h;
    uint w;
    uint scale_factor;
    float beta;
    uint _pad0;
    uint _pad1;
};

struct Vbf16ModParams {
    uint batch;
    uint channels;
    uint hw;
    uint mode;
    float beta_x;
    float beta_p;
    uint _pad0;
    uint _pad1;
};

struct Vbf16ConcatParams {
    uint batch;
    uint c_a;
    uint c_b;
    uint hw;
    float beta_a;
    float beta_b;
    uint _pad0;
    uint _pad1;
};

struct Vbf16ImplicitConvParams {
    uint batch;
    uint c_in;
    uint c_out;
    uint h;
    uint w;
    uint has_bias;
    uint act_mode;
    float alpha;
    float beta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Vbf16DualConvParams {
    uint batch;
    uint c_in;
    uint c_out;
    uint rank;
    uint h;
    uint w;
    uint has_bias;
    float beta_dx;
};

// Zero helper uniquely named to avoid duplicate symbol collision with `train_bf16.metal::zero_u32`
// while still working when `train-vision` is built without the `train` feature.
kernel void vbf16_zero_u32(
    device uint* dst [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = 0u;
}

// ============================================================================
// 1. BF16 GEMM Suite:
//    - Portable scalar fallbacks (`vbf16_gemm_{nt,nn,tn_f32}_acc`)
//    - Metal 3.1+ `simdgroup_bfloat8x8` tiled (`vbf16_gemm_{nt,nn,tn_f32}_tiled`)
//    - Metal 4.0+ NAX direct-device `matmul2d` (`vbf16_gemm_{nt,nn,tn_f32}_nax[_bm64]`)
// ============================================================================

kernel void vbf16_gemm_nt_acc(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device const bf16_t* bias [[buffer(2)]],
    device bf16_t* c [[buffer(3)]],
    constant Vbf16GemmParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.m || col >= p.n) return;
    device const bf16_t* a_row = a + ulong(row) * ulong(p.k);
    device const bf16_t* b_row = b + ulong(col) * ulong(p.k);
    float acc = 0.0f;
    if (((p.k & 7u) == 0u) && ((((ulong)a_row | (ulong)b_row) & 7ul) == 0ul)) {
        uint k8 = p.k >> 3;
        for (uint i = 0u; i < k8; ++i) {
            uint base = i << 3;
            acc += dot(bf16x4_to_f32x4(a_row + base), bf16x4_to_f32x4(b_row + base))
                 + dot(bf16x4_to_f32x4(a_row + base + 4u), bf16x4_to_f32x4(b_row + base + 4u));
        }
    } else {
        for (uint i = 0u; i < p.k; ++i) {
            acc = fma(bf16_to_f32(a_row[i]), bf16_to_f32(b_row[i]), acc);
        }
    }
    float out = p.alpha * acc;
    if (p.has_bias != 0u) {
        out += bf16_to_f32(bias[col]);
    }
    ulong idx = ulong(row) * ulong(p.n) + ulong(col);
    if (p.beta != 0.0f) {
        out = fma(p.beta, bf16_to_f32(c[idx]), out);
    }
    c[idx] = f32_to_bf16(out);
}

kernel void vbf16_gemm_nn_acc(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device bf16_t* c [[buffer(2)]],
    constant Vbf16GemmParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.m || col >= p.n) return;
    device const bf16_t* a_row = a + ulong(row) * ulong(p.k);
    float acc = 0.0f;
    for (uint i = 0u; i < p.k; ++i) {
        acc = fma(bf16_to_f32(a_row[i]), bf16_to_f32(b[ulong(i) * ulong(p.n) + ulong(col)]), acc);
    }
    ulong idx = ulong(row) * ulong(p.n) + ulong(col);
    float out = p.alpha * acc;
    if (p.beta != 0.0f) {
        out = fma(p.beta, bf16_to_f32(c[idx]), out);
    }
    c[idx] = f32_to_bf16(out);
}

kernel void vbf16_gemm_tn_f32_acc(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant Vbf16GemmParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.m || col >= p.n) return;
    float acc = 0.0f;
    for (uint i = 0u; i < p.k; ++i) {
        acc = fma(
            bf16_to_f32(a[ulong(i) * ulong(p.m) + ulong(row)]),
            bf16_to_f32(b[ulong(i) * ulong(p.n) + ulong(col)]),
            acc
        );
    }
    ulong idx = ulong(row) * ulong(p.n) + ulong(col);
    float out = p.alpha * acc;
    if (p.beta != 0.0f) {
        out = fma(p.beta, c[idx], out);
    }
    c[idx] = out;
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
// Metal 3.1+ `simdgroup_bfloat8x8` tiled GEMMs (`32x32x32`, 4 simdgroups = 128 threads/tg).

/// `C_bf16[M, N] = beta * C + alpha * A[M, K] @ B[N, K]^T + optional bias[N]`.
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void vbf16_gemm_nt_tiled(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* c [[buffer(3)]],
    constant Vbf16GemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint PAD = 40u;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup bfloat4 sA_v4[BM * (PAD / 4u)];
    threadgroup bfloat4 sB_v4[BN * (PAD / 4u)];
    threadgroup bfloat* sA = reinterpret_cast<threadgroup bfloat*>(sA_v4);
    threadgroup bfloat* sB = reinterpret_cast<threadgroup bfloat*>(sB_v4);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool a_al = ((p.k & 3u) == 0u) && ((((ulong)a) & 7ul) == 0ul);
    bool b_al = ((p.k & 3u) == 0u) && ((((ulong)b) & 7ul) == 0ul);
    uint r_base = tid >> 3;
    uint c_off = (tid & 7u) << 2;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        bool full_k = (k0 + BK <= p.k);
        #pragma clang loop unroll(full)
        for (uint step = 0u; step < BM; step += 16u) {
            uint r = r_base + step;
            uint gr = row0 + r;
            threadgroup bfloat* dst_a = sA + r * PAD + c_off;
            if (gr < p.m) {
                device const bfloat* ap = a + ulong(gr) * ulong(p.k) + ulong(k0 + c_off);
                if (full_k && a_al) {
                    *reinterpret_cast<threadgroup bfloat4*>(dst_a) =
                        *reinterpret_cast<device const bfloat4*>(ap);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        uint gk = k0 + c_off + i;
                        dst_a[i] = (gk < p.k) ? ap[i] : bfloat(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup bfloat4*>(dst_a) = bfloat4(bfloat(0.0f));
            }

            uint gc = col0 + r;
            threadgroup bfloat* dst_b = sB + r * PAD + c_off;
            if (gc < p.n) {
                device const bfloat* bp = b + ulong(gc) * ulong(p.k) + ulong(k0 + c_off);
                if (full_k && b_al) {
                    *reinterpret_cast<threadgroup bfloat4*>(dst_b) =
                        *reinterpret_cast<device const bfloat4*>(bp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        uint gk = k0 + c_off + i;
                        dst_b[i] = (gk < p.k) ? bp[i] : bfloat(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup bfloat4*>(dst_b) = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_bfloat8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16u + 0u) * PAD + kk, PAD);
            simdgroup_load(a1, sA + (sg_m * 16u + 8u) * PAD + kk, PAD);
            simdgroup_load(b0, sB + (sg_n * 16u + 0u) * PAD + kk, PAD, ulong2(0, 0), true);
            simdgroup_load(b1, sB + (sg_n * 16u + 8u) * PAD + kk, PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* my_tile = reinterpret_cast<threadgroup float*>(sB_v4) + sgitg * 64u;
    simdgroup_float8x8 tiles[2][2] = {{acc00, acc01}, {acc10, acc11}};
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        uint br = row0 + sg_m * 16u + i * 8u;
        if (br >= p.m) continue;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            uint bc = col0 + sg_n * 16u + j * 8u;
            if (bc >= p.n) continue;
            simdgroup_store(tiles[i][j], my_tile, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint e = lane; e < 64u; e += 32u) {
                uint gr = br + (e >> 3);
                uint gc = bc + (e & 7u);
                if (gr < p.m && gc < p.n) {
                    float v = p.alpha * my_tile[e];
                    if (p.has_bias != 0u) v += float(bias[gc]);
                    ulong idx = ulong(gr) * ulong(p.n) + ulong(gc);
                    if (p.beta != 0.0f) v = fma(p.beta, float(c[idx]), v);
                    c[idx] = bfloat(v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/// `C_bf16[M, N] = beta * C + alpha * A[M, K] @ B[K, N]`.
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void vbf16_gemm_nn_tiled(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* c [[buffer(2)]],
    constant Vbf16GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint PAD = 40u;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup bfloat4 sA_v4[BM * (PAD / 4u)];
    threadgroup bfloat4 sB_v4[BK * (PAD / 4u)];
    threadgroup bfloat* sA = reinterpret_cast<threadgroup bfloat*>(sA_v4);
    threadgroup bfloat* sB = reinterpret_cast<threadgroup bfloat*>(sB_v4);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool a_al = ((p.k & 3u) == 0u) && ((((ulong)a) & 7ul) == 0ul);
    bool b_al = ((p.n & 3u) == 0u) && ((((ulong)b) & 7ul) == 0ul);
    uint r_base = tid >> 3;
    uint c_off = (tid & 7u) << 2;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        bool full_k = (k0 + BK <= p.k);
        bool full_n = (col0 + BN <= p.n);
        #pragma clang loop unroll(full)
        for (uint step = 0u; step < BM; step += 16u) {
            uint r = r_base + step;
            uint gr = row0 + r;
            threadgroup bfloat* dst_a = sA + r * PAD + c_off;
            if (gr < p.m) {
                device const bfloat* ap = a + ulong(gr) * ulong(p.k) + ulong(k0 + c_off);
                if (full_k && a_al) {
                    *reinterpret_cast<threadgroup bfloat4*>(dst_a) =
                        *reinterpret_cast<device const bfloat4*>(ap);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        uint gk = k0 + c_off + i;
                        dst_a[i] = (gk < p.k) ? ap[i] : bfloat(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup bfloat4*>(dst_a) = bfloat4(bfloat(0.0f));
            }

            uint gk = k0 + r;
            threadgroup bfloat* dst_b = sB + r * PAD + c_off;
            if (gk < p.k) {
                device const bfloat* bp = b + ulong(gk) * ulong(p.n) + ulong(col0 + c_off);
                if (full_n && b_al) {
                    *reinterpret_cast<threadgroup bfloat4*>(dst_b) =
                        *reinterpret_cast<device const bfloat4*>(bp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        uint gc = col0 + c_off + i;
                        dst_b[i] = (gc < p.n) ? bp[i] : bfloat(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup bfloat4*>(dst_b) = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_bfloat8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16u + 0u) * PAD + kk, PAD);
            simdgroup_load(a1, sA + (sg_m * 16u + 8u) * PAD + kk, PAD);
            simdgroup_load(b0, sB + kk * PAD + (sg_n * 16u + 0u), PAD);
            simdgroup_load(b1, sB + kk * PAD + (sg_n * 16u + 8u), PAD);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* my_tile = reinterpret_cast<threadgroup float*>(sB_v4) + sgitg * 64u;
    simdgroup_float8x8 tiles[2][2] = {{acc00, acc01}, {acc10, acc11}};
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        uint br = row0 + sg_m * 16u + i * 8u;
        if (br >= p.m) continue;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            uint bc = col0 + sg_n * 16u + j * 8u;
            if (bc >= p.n) continue;
            simdgroup_store(tiles[i][j], my_tile, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint e = lane; e < 64u; e += 32u) {
                uint gr = br + (e >> 3);
                uint gc = bc + (e & 7u);
                if (gr < p.m && gc < p.n) {
                    float v = p.alpha * my_tile[e];
                    ulong idx = ulong(gr) * ulong(p.n) + ulong(gc);
                    if (p.beta != 0.0f) v = fma(p.beta, float(c[idx]), v);
                    c[idx] = bfloat(v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/// `C_f32[M, N] = beta * C_f32 + alpha * A[K, M]^T @ B[K, N]`.
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void vbf16_gemm_tn_f32_tiled(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant Vbf16GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint PAD = 40u;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup bfloat4 sA_v4[BM * (PAD / 4u)];
    threadgroup bfloat4 sB_v4[BK * (PAD / 4u)];
    threadgroup bfloat* sA = reinterpret_cast<threadgroup bfloat*>(sA_v4);
    threadgroup bfloat* sB = reinterpret_cast<threadgroup bfloat*>(sB_v4);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    bool b_al = ((p.n & 3u) == 0u) && ((((ulong)b) & 7ul) == 0ul);
    uint r_base = tid >> 3;
    uint c_off = (tid & 7u) << 2;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        bool full_n = (col0 + BN <= p.n);
        #pragma clang loop unroll(full)
        for (uint step = 0u; step < BK; step += 16u) {
            uint kk = r_base + step;
            uint gk = k0 + kk;
            // Coalesced load of A[gk, row0 + c_off..+4], stored transposed into sA[m_loc, kk].
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                uint ml = c_off + i;
                uint gm = row0 + ml;
                sA[ml * PAD + kk] = (gk < p.k && gm < p.m)
                    ? a[ulong(gk) * ulong(p.m) + ulong(gm)]
                    : bfloat(0.0f);
            }

            threadgroup bfloat* dst_b = sB + kk * PAD + c_off;
            if (gk < p.k) {
                device const bfloat* bp = b + ulong(gk) * ulong(p.n) + ulong(col0 + c_off);
                if (full_n && b_al) {
                    *reinterpret_cast<threadgroup bfloat4*>(dst_b) =
                        *reinterpret_cast<device const bfloat4*>(bp);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < 4u; ++i) {
                        uint gc = col0 + c_off + i;
                        dst_b[i] = (gc < p.n) ? bp[i] : bfloat(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<threadgroup bfloat4*>(dst_b) = bfloat4(bfloat(0.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_bfloat8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sA + (sg_m * 16u + 0u) * PAD + kk, PAD);
            simdgroup_load(a1, sA + (sg_m * 16u + 8u) * PAD + kk, PAD);
            simdgroup_load(b0, sB + kk * PAD + (sg_n * 16u + 0u), PAD);
            simdgroup_load(b1, sB + kk * PAD + (sg_n * 16u + 8u), PAD);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* my_tile = reinterpret_cast<threadgroup float*>(sB_v4) + sgitg * 64u;
    simdgroup_float8x8 tiles[2][2] = {{acc00, acc01}, {acc10, acc11}};
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        uint br = row0 + sg_m * 16u + i * 8u;
        if (br >= p.m) continue;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 2u; ++j) {
            uint bc = col0 + sg_n * 16u + j * 8u;
            if (bc >= p.n) continue;
            simdgroup_store(tiles[i][j], my_tile, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint e = lane; e < 64u; e += 32u) {
                uint gr = br + (e >> 3);
                uint gc = bc + (e & 7u);
                if (gr < p.m && gc < p.n) {
                    float v = p.alpha * my_tile[e];
                    ulong idx = ulong(gr) * ulong(p.n) + ulong(gc);
                    if (p.beta != 0.0f) v = fma(p.beta, c[idx], v);
                    c[idx] = v;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
#endif // __METAL_VERSION__ >= 310

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Metal 4.0+ Direct-Device NAX BF16 GEMMs (zero SMEM staging, zero K-loop barriers).

template <uint BM, uint BN, uint BK>
static inline void vbf16_gemm_nt_nax_impl(
    device const bfloat* a,
    device const bfloat* b,
    device const bfloat* bias,
    device bfloat* c,
    constant Vbf16GemmParams& p,
    uint2 tgid
) {
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, // A is [M, K]
        true,  // B is [N, K] -> transposed to [K, N]
        true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device bfloat* a_base = const_cast<device bfloat*>(a) + size_t(row0) * size_t(p.k);
    device bfloat* b_base = const_cast<device bfloat*>(b) + size_t(col0) * size_t(p.k);
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        int k_rem = int(min(BK, p.k - k0));
        auto tA = DevBf16Tensor(a_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(p.k)});
        auto tB = DevBf16Tensor(b_base + k0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, int(p.k)});
        mm.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < p.m && gn < p.n) {
                float v = p.alpha * cT[i];
                if (p.has_bias != 0u) v += float(bias[gn]);
                size_t idx = size_t(gm) * size_t(p.n) + size_t(gn);
                if (p.beta != 0.0f) v = fma(p.beta, float(c[idx]), v);
                c[idx] = bfloat(v);
            }
        }
    }
}

template <uint BM, uint BN, uint BK>
static inline void vbf16_gemm_nn_nax_impl(
    device const bfloat* a,
    device const bfloat* b,
    device bfloat* c,
    constant Vbf16GemmParams& p,
    uint2 tgid
) {
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, // A is [M, K]
        false, // B is [K, N]
        true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device bfloat* a_base = const_cast<device bfloat*>(a) + size_t(row0) * size_t(p.k);
    device bfloat* b_base = const_cast<device bfloat*>(b) + size_t(col0);
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        int k_rem = int(min(BK, p.k - k0));
        auto tA = DevBf16Tensor(a_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(p.k)});
        auto tB = DevBf16Tensor(b_base + size_t(k0) * size_t(p.n), dextents<int, 2>(n_rem, k_rem), array<int, 2>{1, int(p.n)});
        mm.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < p.m && gn < p.n) {
                float v = p.alpha * cT[i];
                size_t idx = size_t(gm) * size_t(p.n) + size_t(gn);
                if (p.beta != 0.0f) v = fma(p.beta, float(c[idx]), v);
                c[idx] = bfloat(v);
            }
        }
    }
}

template <uint BM, uint BN, uint BK>
static inline void vbf16_gemm_tn_f32_nax_impl(
    device const bfloat* a,
    device const bfloat* b,
    device float* c,
    constant Vbf16GemmParams& p,
    uint2 tgid
) {
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        true,  // A is [K, M] -> transposed to [M, K]
        false, // B is [K, N]
        true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device bfloat* a_base = const_cast<device bfloat*>(a) + size_t(row0);
    device bfloat* b_base = const_cast<device bfloat*>(b) + size_t(col0);
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        int k_rem = int(min(BK, p.k - k0));
        auto tA = DevBf16Tensor(a_base + size_t(k0) * size_t(p.m), dextents<int, 2>(m_rem, k_rem), array<int, 2>{1, int(p.m)});
        auto tB = DevBf16Tensor(b_base + size_t(k0) * size_t(p.n), dextents<int, 2>(n_rem, k_rem), array<int, 2>{1, int(p.n)});
        mm.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < p.m && gn < p.n) {
                float v = p.alpha * cT[i];
                size_t idx = size_t(gm) * size_t(p.n) + size_t(gn);
                if (p.beta != 0.0f) v = fma(p.beta, c[idx], v);
                c[idx] = v;
            }
        }
    }
}

kernel void vbf16_gemm_nt_nax(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* c [[buffer(3)]],
    constant Vbf16GemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    vbf16_gemm_nt_nax_impl<32u, 64u, 64u>(a, b, bias, c, p, tgid);
}

kernel void vbf16_gemm_nt_nax_bm64(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* c [[buffer(3)]],
    constant Vbf16GemmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    vbf16_gemm_nt_nax_impl<64u, 64u, 64u>(a, b, bias, c, p, tgid);
}

kernel void vbf16_gemm_nn_nax(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* c [[buffer(2)]],
    constant Vbf16GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    vbf16_gemm_nn_nax_impl<32u, 64u, 64u>(a, b, c, p, tgid);
}

kernel void vbf16_gemm_nn_nax_bm64(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* c [[buffer(2)]],
    constant Vbf16GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    vbf16_gemm_nn_nax_impl<64u, 64u, 64u>(a, b, c, p, tgid);
}

kernel void vbf16_gemm_tn_f32_nax(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant Vbf16GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    vbf16_gemm_tn_f32_nax_impl<32u, 64u, 64u>(a, b, c, p, tgid);
}

kernel void vbf16_gemm_tn_f32_nax_bm64(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant Vbf16GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    vbf16_gemm_tn_f32_nax_impl<64u, 64u, 64u>(a, b, c, p, tgid);
}

template <uint BM, uint BN, uint BK>
inline void vbf16_gemm_tn_f32_nax_splitk_impl(
    device const bfloat* a,
    device const bfloat* b,
    device atomic_uint* c,
    constant Vbf16GemmParams& p,
    uint3 tgid
) {
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    uint split_k = max(p._pad0, 1u);
    uint k_blocks_total = (p.k + BK - 1u) / BK;
    uint k_blocks_per_split = (k_blocks_total + split_k - 1u) / split_k;
    uint k_start = tgid.z * k_blocks_per_split * BK;
    if (k_start >= p.k) return;
    uint k_end = min(p.k, k_start + k_blocks_per_split * BK);

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        true,  // A is [K, M] -> transposed to [M, K]
        false, // B is [K, N]
        true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device bfloat* a_base = const_cast<device bfloat*>(a) + size_t(row0);
    device bfloat* b_base = const_cast<device bfloat*>(b) + size_t(col0);
    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        int k_rem = int(min(BK, k_end - k0));
        auto tA = DevBf16Tensor(a_base + size_t(k0) * size_t(p.m), dextents<int, 2>(m_rem, k_rem), array<int, 2>{1, int(p.m)});
        auto tB = DevBf16Tensor(b_base + size_t(k0) * size_t(p.n), dextents<int, 2>(n_rem, k_rem), array<int, 2>{1, int(p.n)});
        mm.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < p.m && gn < p.n) {
                vbf16_atomic_add_f32(c + size_t(gm) * size_t(p.n) + size_t(gn), p.alpha * cT[i]);
            }
        }
    }
}

kernel void vbf16_gemm_tn_f32_nax_splitk(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device atomic_uint* c [[buffer(2)]],
    constant Vbf16GemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    vbf16_gemm_tn_f32_nax_splitk_impl<32u, 64u, 64u>(a, b, c, p, tgid);
}

kernel void vbf16_gemm_tn_f32_nax_bm64_splitk(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device atomic_uint* c [[buffer(2)]],
    constant Vbf16GemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    vbf16_gemm_tn_f32_nax_splitk_impl<64u, 64u, 64u>(a, b, c, p, tgid);
}
#endif // __METAL_VERSION__ >= 400

// ============================================================================
// 2. Coalesced NHWC BF16 im2col & col2im (`[B, H, W, C] <-> [B*Ho*Wo, kh*kw*C]`)
//    Vectorized 128-bit `uint4` (8xBF16) when `c_in % 8 == 0`.
// ============================================================================

kernel void vbf16_im2col_nhwc_vec8(
    device const bf16_t* x [[buffer(0)]],
    device bf16_t* col [[buffer(1)]],
    constant Vbf16Im2ColParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c_vec = p.c_in >> 3;
    uint taps = p.kh * p.kw;
    uint k_vec = taps * c_vec;
    uint kv_idx = gid.x;
    uint ow = gid.y;
    uint boh = gid.z;
    if (kv_idx >= k_vec || ow >= p.w_out || boh >= p.batch * p.h_out) return;

    uint tap = kv_idx / c_vec;
    uint cv = kv_idx - tap * c_vec;
    uint kh_i = tap / p.kw;
    uint kw_i = tap - kh_i * p.kw;
    uint b = boh / p.h_out;
    uint oh = boh - b * p.h_out;

    int ih = int(oh * p.sh + kh_i) - int(p.ph);
    int iw = int(ow * p.sw + kw_i) - int(p.pw);

    uint4 val = uint4(0u);
    if (ih >= 0 && ih < int(p.h_in) && iw >= 0 && iw < int(p.w_in)) {
        ulong x_pix = (ulong(b) * ulong(p.h_in) + ulong(ih)) * ulong(p.w_in) + ulong(iw);
        device const uint4* xp = reinterpret_cast<device const uint4*>(x + x_pix * ulong(p.c_in));
        val = xp[cv];
    }
    ulong row = ulong(boh) * ulong(p.w_out) + ulong(ow);
    device uint4* dst = reinterpret_cast<device uint4*>(col + row * (ulong(taps) * ulong(p.c_in)));
    dst[kv_idx] = val;
}

kernel void vbf16_im2col_nhwc_scalar(
    device const bf16_t* x [[buffer(0)]],
    device bf16_t* col [[buffer(1)]],
    constant Vbf16Im2ColParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint taps = p.kh * p.kw;
    uint k_dim = taps * p.c_in;
    uint k_idx = gid.x;
    uint ow = gid.y;
    uint boh = gid.z;
    if (k_idx >= k_dim || ow >= p.w_out || boh >= p.batch * p.h_out) return;

    uint tap = k_idx / p.c_in;
    uint c = k_idx - tap * p.c_in;
    uint kh_i = tap / p.kw;
    uint kw_i = tap - kh_i * p.kw;
    uint b = boh / p.h_out;
    uint oh = boh - b * p.h_out;

    int ih = int(oh * p.sh + kh_i) - int(p.ph);
    int iw = int(ow * p.sw + kw_i) - int(p.pw);

    bf16_t val = vbf16_from_u16(0u);
    if (ih >= 0 && ih < int(p.h_in) && iw >= 0 && iw < int(p.w_in)) {
        ulong x_pix = (ulong(b) * ulong(p.h_in) + ulong(ih)) * ulong(p.w_in) + ulong(iw);
        val = x[x_pix * ulong(p.c_in) + ulong(c)];
    }
    ulong row = ulong(boh) * ulong(p.w_out) + ulong(ow);
    col[row * ulong(k_dim) + ulong(k_idx)] = val;
}

kernel void vbf16_col2im_nhwc_vec8(
    device const bf16_t* dcol [[buffer(0)]],
    device bf16_t* dx [[buffer(1)]],
    constant Vbf16Col2ImParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c_vec = p.c_in >> 3;
    uint cv = gid.x;
    uint iw = gid.y;
    uint bih = gid.z;
    if (cv >= c_vec || iw >= p.w_in || bih >= p.batch * p.h_in) return;

    uint b = bih / p.h_in;
    uint ih = bih - b * p.h_in;
    ulong k_dim = ulong(p.kh * p.kw) * ulong(p.c_in);
    ulong b_row_base = ulong(b) * ulong(p.h_out) * ulong(p.w_out);

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    for (uint kh_i = 0u; kh_i < p.kh; ++kh_i) {
        int h_num = int(ih + p.ph) - int(kh_i);
        if (h_num < 0 || (h_num % int(p.sh)) != 0) continue;
        uint oh = uint(h_num / int(p.sh));
        if (oh >= p.h_out) continue;
        for (uint kw_i = 0u; kw_i < p.kw; ++kw_i) {
            int w_num = int(iw + p.pw) - int(kw_i);
            if (w_num < 0 || (w_num % int(p.sw)) != 0) continue;
            uint ow = uint(w_num / int(p.sw));
            if (ow >= p.w_out) continue;
            uint tap = kh_i * p.kw + kw_i;
            ulong row = b_row_base + ulong(oh) * ulong(p.w_out) + ulong(ow);
            device const bf16_t* src = dcol + row * k_dim + ulong(tap) * ulong(p.c_in) + ulong(cv << 3);
            acc0 += bf16x4_to_f32x4(src);
            acc1 += bf16x4_to_f32x4(src + 4u);
        }
    }

    ulong x_pix = ulong(bih) * ulong(p.w_in) + ulong(iw);
    device bf16_t* dst_p = dx + x_pix * ulong(p.c_in) + ulong(cv << 3);
    if (p.beta != 0.0f) {
        acc0 = fma(float4(p.beta), bf16x4_to_f32x4(dst_p), acc0);
        acc1 = fma(float4(p.beta), bf16x4_to_f32x4(dst_p + 4u), acc1);
    }
    *reinterpret_cast<device uint4*>(dst_p) = uint4(
        vbf16_pack2(acc0.x, acc0.y),
        vbf16_pack2(acc0.z, acc0.w),
        vbf16_pack2(acc1.x, acc1.y),
        vbf16_pack2(acc1.z, acc1.w)
    );
}

kernel void vbf16_col2im_nhwc_scalar(
    device const bf16_t* dcol [[buffer(0)]],
    device bf16_t* dx [[buffer(1)]],
    constant Vbf16Col2ImParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint iw = gid.y;
    uint bih = gid.z;
    if (c >= p.c_in || iw >= p.w_in || bih >= p.batch * p.h_in) return;

    uint b = bih / p.h_in;
    uint ih = bih - b * p.h_in;
    ulong k_dim = ulong(p.kh * p.kw) * ulong(p.c_in);
    ulong b_row_base = ulong(b) * ulong(p.h_out) * ulong(p.w_out);

    float acc = 0.0f;
    for (uint kh_i = 0u; kh_i < p.kh; ++kh_i) {
        int h_num = int(ih + p.ph) - int(kh_i);
        if (h_num < 0 || (h_num % int(p.sh)) != 0) continue;
        uint oh = uint(h_num / int(p.sh));
        if (oh >= p.h_out) continue;
        for (uint kw_i = 0u; kw_i < p.kw; ++kw_i) {
            int w_num = int(iw + p.pw) - int(kw_i);
            if (w_num < 0 || (w_num % int(p.sw)) != 0) continue;
            uint ow = uint(w_num / int(p.sw));
            if (ow >= p.w_out) continue;
            uint tap = kh_i * p.kw + kw_i;
            ulong row = b_row_base + ulong(oh) * ulong(p.w_out) + ulong(ow);
            acc += bf16_to_f32(dcol[row * k_dim + ulong(tap) * ulong(p.c_in) + ulong(c)]);
        }
    }
    ulong idx = (ulong(bih) * ulong(p.w_in) + ulong(iw)) * ulong(p.c_in) + ulong(c);
    if (p.beta != 0.0f) {
        acc = fma(p.beta, bf16_to_f32(dx[idx]), acc);
    }
    dx[idx] = f32_to_bf16(acc);
}

// ============================================================================
// 3. Coalesced NHWC Deformable 3x3 Conv (offset `[B, H, W, 18]`)
// ============================================================================

kernel void vbf16_deform_im2col_nhwc_3x3(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* offset [[buffer(1)]],
    device bf16_t* col [[buffer(2)]],
    constant Vbf16DeformParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint ow = gid.y;
    uint boh = gid.z;
    if (c >= p.c_in || ow >= p.w || boh >= p.batch * p.h) return;

    uint b = boh / p.h;
    uint oh = boh - b * p.h;
    ulong pix = ulong(boh) * ulong(p.w) + ulong(ow);
    device const bf16_t* off_p = offset + pix * 18ul;
    device const bf16_t* x_b = x + ulong(b) * ulong(p.h) * ulong(p.w) * ulong(p.c_in);
    device bf16_t* col_row = col + pix * (9ul * ulong(p.c_in));
    int ih_max = int(p.h);
    int iw_max = int(p.w);

    for (uint tap = 0u; tap < 9u; ++tap) {
        int kh_i = int(tap / 3u) - 1;
        int kw_i = int(tap % 3u) - 1;
        float dy = bf16_to_f32(off_p[tap * 2u]);
        float dx_o = bf16_to_f32(off_p[tap * 2u + 1u]);
        float py = float(int(oh) + kh_i) + dy;
        float px = float(int(ow) + kw_i) + dx_o;
        float val = 0.0f;
        if (py > -1.0f && py < float(ih_max) && px > -1.0f && px < float(iw_max)) {
            int y0 = int(floor(py));
            int x0 = int(floor(px));
            int y1 = y0 + 1;
            int x1 = x0 + 1;
            float ly = py - float(y0);
            float lx = px - float(x0);
            float hy = 1.0f - ly;
            float hx = 1.0f - lx;
            if (y0 >= 0 && y0 < ih_max) {
                ulong r0 = ulong(y0) * ulong(p.w);
                if (x0 >= 0 && x0 < iw_max) {
                    val = fma(hy * hx, bf16_to_f32(x_b[(r0 + ulong(x0)) * ulong(p.c_in) + ulong(c)]), val);
                }
                if (x1 >= 0 && x1 < iw_max) {
                    val = fma(hy * lx, bf16_to_f32(x_b[(r0 + ulong(x1)) * ulong(p.c_in) + ulong(c)]), val);
                }
            }
            if (y1 >= 0 && y1 < ih_max) {
                ulong r1 = ulong(y1) * ulong(p.w);
                if (x0 >= 0 && x0 < iw_max) {
                    val = fma(ly * hx, bf16_to_f32(x_b[(r1 + ulong(x0)) * ulong(p.c_in) + ulong(c)]), val);
                }
                if (x1 >= 0 && x1 < iw_max) {
                    val = fma(ly * lx, bf16_to_f32(x_b[(r1 + ulong(x1)) * ulong(p.c_in) + ulong(c)]), val);
                }
            }
        }
        col_row[ulong(tap) * ulong(p.c_in) + ulong(c)] = f32_to_bf16(val);
    }
}

kernel void vbf16_deform_im2col_nhwc_3x3_vec2(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* offset [[buffer(1)]],
    device bf16_t* col [[buffer(2)]],
    constant Vbf16DeformParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c2 = gid.x;
    uint ow = gid.y;
    uint boh = gid.z;
    uint c_pairs = p.c_in >> 1;
    if (c2 >= c_pairs || ow >= p.w || boh >= p.batch * p.h) return;

    uint b = boh / p.h;
    uint oh = boh - b * p.h;
    ulong pix = ulong(boh) * ulong(p.w) + ulong(ow);
    device const bf16_t* off_p = offset + pix * 18ul;
    device const uint* x_b = reinterpret_cast<device const uint*>(
        x + ulong(b) * ulong(p.h) * ulong(p.w) * ulong(p.c_in)
    );
    device uint* col_row = reinterpret_cast<device uint*>(col + pix * (9ul * ulong(p.c_in)));
    int ih_max = int(p.h);
    int iw_max = int(p.w);

    for (uint tap = 0u; tap < 9u; ++tap) {
        int kh_i = int(tap / 3u) - 1;
        int kw_i = int(tap % 3u) - 1;
        float py = float(int(oh) + kh_i) + bf16_to_f32(off_p[tap * 2u]);
        float px = float(int(ow) + kw_i) + bf16_to_f32(off_p[tap * 2u + 1u]);
        float v0 = 0.0f;
        float v1 = 0.0f;
        if (py > -1.0f && py < float(ih_max) && px > -1.0f && px < float(iw_max)) {
            int y0 = int(floor(py));
            int x0 = int(floor(px));
            int y1 = y0 + 1;
            int x1 = x0 + 1;
            float ly = py - float(y0);
            float lx = px - float(x0);
            float hy = 1.0f - ly;
            float hx = 1.0f - lx;
            if (y0 >= 0 && y0 < ih_max) {
                ulong r0 = ulong(y0) * ulong(p.w);
                if (x0 >= 0 && x0 < iw_max) {
                    uint raw = x_b[(r0 + ulong(x0)) * ulong(c_pairs) + ulong(c2)];
                    v0 = fma(hy * hx, vbf16_unpack_lo(raw), v0);
                    v1 = fma(hy * hx, vbf16_unpack_hi(raw), v1);
                }
                if (x1 >= 0 && x1 < iw_max) {
                    uint raw = x_b[(r0 + ulong(x1)) * ulong(c_pairs) + ulong(c2)];
                    v0 = fma(hy * lx, vbf16_unpack_lo(raw), v0);
                    v1 = fma(hy * lx, vbf16_unpack_hi(raw), v1);
                }
            }
            if (y1 >= 0 && y1 < ih_max) {
                ulong r1 = ulong(y1) * ulong(p.w);
                if (x0 >= 0 && x0 < iw_max) {
                    uint raw = x_b[(r1 + ulong(x0)) * ulong(c_pairs) + ulong(c2)];
                    v0 = fma(ly * hx, vbf16_unpack_lo(raw), v0);
                    v1 = fma(ly * hx, vbf16_unpack_hi(raw), v1);
                }
                if (x1 >= 0 && x1 < iw_max) {
                    uint raw = x_b[(r1 + ulong(x1)) * ulong(c_pairs) + ulong(c2)];
                    v0 = fma(ly * lx, vbf16_unpack_lo(raw), v0);
                    v1 = fma(ly * lx, vbf16_unpack_hi(raw), v1);
                }
            }
        }
        col_row[ulong(tap) * ulong(c_pairs) + ulong(c2)] = vbf16_pack2(v0, v1);
    }
}

kernel void vbf16_deform_col2im_nhwc_3x3_dx(
    device const bf16_t* dcol [[buffer(0)]],
    device const bf16_t* offset [[buffer(1)]],
    device atomic_uint* dx_f32 [[buffer(2)]],
    constant Vbf16DeformParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint ow = gid.y;
    uint boh = gid.z;
    if (c >= p.c_in || ow >= p.w || boh >= p.batch * p.h) return;

    uint b = boh / p.h;
    uint oh = boh - b * p.h;
    ulong pix = ulong(boh) * ulong(p.w) + ulong(ow);
    device const bf16_t* off_p = offset + pix * 18ul;
    device const bf16_t* dcol_row = dcol + pix * (9ul * ulong(p.c_in));
    device atomic_uint* dx_b = dx_f32 + ulong(b) * ulong(p.h) * ulong(p.w) * ulong(p.c_in);
    int ih_max = int(p.h);
    int iw_max = int(p.w);

    for (uint tap = 0u; tap < 9u; ++tap) {
        float g = bf16_to_f32(dcol_row[ulong(tap) * ulong(p.c_in) + ulong(c)]);
        if (g == 0.0f) continue;
        int kh_i = int(tap / 3u) - 1;
        int kw_i = int(tap % 3u) - 1;
        float py = float(int(oh) + kh_i) + bf16_to_f32(off_p[tap * 2u]);
        float px = float(int(ow) + kw_i) + bf16_to_f32(off_p[tap * 2u + 1u]);
        if (py <= -1.0f || py >= float(ih_max) || px <= -1.0f || px >= float(iw_max)) {
            continue;
        }
        int y0 = int(floor(py));
        int x0 = int(floor(px));
        int y1 = y0 + 1;
        int x1 = x0 + 1;
        float ly = py - float(y0);
        float lx = px - float(x0);
        float hy = 1.0f - ly;
        float hx = 1.0f - lx;
        if (y0 >= 0 && y0 < ih_max) {
            ulong r0 = ulong(y0) * ulong(p.w);
            if (x0 >= 0 && x0 < iw_max) vbf16_atomic_add_f32(dx_b + (r0 + ulong(x0)) * ulong(p.c_in) + ulong(c), g * hy * hx);
            if (x1 >= 0 && x1 < iw_max) vbf16_atomic_add_f32(dx_b + (r0 + ulong(x1)) * ulong(p.c_in) + ulong(c), g * hy * lx);
        }
        if (y1 >= 0 && y1 < ih_max) {
            ulong r1 = ulong(y1) * ulong(p.w);
            if (x0 >= 0 && x0 < iw_max) vbf16_atomic_add_f32(dx_b + (r1 + ulong(x0)) * ulong(p.c_in) + ulong(c), g * ly * hx);
            if (x1 >= 0 && x1 < iw_max) vbf16_atomic_add_f32(dx_b + (r1 + ulong(x1)) * ulong(p.c_in) + ulong(c), g * ly * lx);
        }
    }
}

// Grid: `(9, w, batch * h)`, Threadgroup: `(32, 1, 1)`.
kernel void vbf16_deform_col2im_nhwc_3x3_offset(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* offset [[buffer(1)]],
    device const bf16_t* dcol [[buffer(2)]],
    device bf16_t* d_offset [[buffer(3)]],
    constant Vbf16DeformParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint tap = tgid.x;
    uint ow = tgid.y;
    uint boh = tgid.z;
    if (tap >= 9u || ow >= p.w || boh >= p.batch * p.h) return;

    uint b = boh / p.h;
    uint oh = boh - b * p.h;
    ulong pix = ulong(boh) * ulong(p.w) + ulong(ow);
    device const bf16_t* off_p = offset + pix * 18ul;
    float off_y = bf16_to_f32(off_p[tap * 2u]);
    float off_x = bf16_to_f32(off_p[tap * 2u + 1u]);
    int kh_i = int(tap / 3u) - 1;
    int kw_i = int(tap % 3u) - 1;
    float py = float(int(oh) + kh_i) + off_y;
    float px = float(int(ow) + kw_i) + off_x;
    int ih_max = int(p.h);
    int iw_max = int(p.w);

    float acc_y = 0.0f;
    float acc_x = 0.0f;
    if (py > -1.0f && py < float(ih_max) && px > -1.0f && px < float(iw_max)) {
        int y0 = int(floor(py));
        int x0 = int(floor(px));
        int y1 = y0 + 1;
        int x1 = x0 + 1;
        float ly = py - float(y0);
        float lx = px - float(x0);
        float hy = 1.0f - ly;
        float hx = 1.0f - lx;
        bool y0_ok = (y0 >= 0 && y0 < ih_max);
        bool y1_ok = (y1 >= 0 && y1 < ih_max);
        bool x0_ok = (x0 >= 0 && x0 < iw_max);
        bool x1_ok = (x1 >= 0 && x1 < iw_max);

        device const bf16_t* x_b = x + ulong(b) * ulong(p.h) * ulong(p.w) * ulong(p.c_in);
        device const bf16_t* dcol_t = dcol + pix * (9ul * ulong(p.c_in)) + ulong(tap) * ulong(p.c_in);
        ulong r00 = (ulong(max(y0, 0)) * ulong(p.w) + ulong(max(x0, 0))) * ulong(p.c_in);
        ulong r01 = (ulong(max(y0, 0)) * ulong(p.w) + ulong(max(x1, 0))) * ulong(p.c_in);
        ulong r10 = (ulong(max(y1, 0)) * ulong(p.w) + ulong(max(x0, 0))) * ulong(p.c_in);
        ulong r11 = (ulong(max(y1, 0)) * ulong(p.w) + ulong(max(x1, 0))) * ulong(p.c_in);

        for (uint c = lane; c < p.c_in; c += 32u) {
            float g = bf16_to_f32(dcol_t[c]);
            float v00 = (y0_ok && x0_ok) ? bf16_to_f32(x_b[r00 + c]) : 0.0f;
            float v01 = (y0_ok && x1_ok) ? bf16_to_f32(x_b[r01 + c]) : 0.0f;
            float v10 = (y1_ok && x0_ok) ? bf16_to_f32(x_b[r10 + c]) : 0.0f;
            float v11 = (y1_ok && x1_ok) ? bf16_to_f32(x_b[r11 + c]) : 0.0f;
            acc_y = fma(g, hx * (v10 - v00) + lx * (v11 - v01), acc_y);
            acc_x = fma(g, hy * (v01 - v00) + ly * (v11 - v10), acc_x);
        }
    }
    acc_y = simd_sum(acc_y);
    acc_x = simd_sum(acc_x);
    if (lane == 0u) {
        if (p.l1_scale != 0.0f) {
            acc_y += p.l1_scale * ((off_y > 0.0f) ? 1.0f : ((off_y < 0.0f) ? -1.0f : 0.0f));
            acc_x += p.l1_scale * ((off_x > 0.0f) ? 1.0f : ((off_x < 0.0f) ? -1.0f : 0.0f));
        }
        d_offset[pix * 18ul + tap * 2u] = f32_to_bf16(acc_y);
        d_offset[pix * 18ul + tap * 2u + 1u] = f32_to_bf16(acc_x);
    }
}

// ============================================================================
// 4. Vectorized Fused NHWC GroupNorm (+ Optional AddBias) + Activation (FP32 stats)
//    Grid: `(num_groups, batch, 1)`, Threadgroup: `(256, 1, 1)`.
// ============================================================================

template <bool HAS_ADD_BIAS>
static inline void vbf16_group_norm_nhwc_fwd_impl(
    device const bf16_t* x,
    device const bf16_t* add_bias,
    device const float* weight,
    device const float* bias,
    device bf16_t* y,
    device float* mean_out,
    device float* rstd_out,
    uint batch,
    uint channels,
    uint hw,
    uint num_groups,
    float eps,
    uint has_affine,
    uint act_mode,
    uint2 tgid,
    uint tid,
    threadgroup float* s_w,
    threadgroup float* s_b,
    threadgroup float* s_add,
    threadgroup float* s_sum,
    threadgroup float* s_sq
) {
    uint g = tgid.x;
    uint b = tgid.y;
    if (g >= num_groups || b >= batch) return;

    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint c_per_g = channels / num_groups;
    uint c_base = g * c_per_g;
    uint total = hw * c_per_g;
    device const bf16_t* x_b = x + ulong(b) * ulong(hw) * ulong(channels);
    device bf16_t* y_b = y + ulong(b) * ulong(hw) * ulong(channels);

    bool use_smem_c = (c_per_g <= 64u);
    if (use_smem_c && tid < c_per_g) {
        uint c = c_base + tid;
        s_w[tid] = (has_affine != 0u) ? weight[c] : 1.0f;
        s_b[tid] = (has_affine != 0u) ? bias[c] : 0.0f;
        if (HAS_ADD_BIAS) {
            s_add[tid] = bf16_to_f32(add_bias[ulong(b) * ulong(channels) + ulong(c)]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool align16 = ((c_per_g & 7u) == 0u) && use_smem_c
        && ((((ulong)(x_b + c_base)) & 15ul) == 0ul)
        && ((((ulong)(y_b + c_base)) & 15ul) == 0ul);
    bool align8 = !align16 && ((c_per_g & 3u) == 0u) && use_smem_c
        && ((((ulong)(x_b + c_base)) & 7ul) == 0ul)
        && ((((ulong)(y_b + c_base)) & 7ul) == 0ul);

    float sum = 0.0f;
    float sum_sq = 0.0f;
    if (align16) {
        uint n_vec = c_per_g >> 3;
        uint tot_v = hw * n_vec;
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            uint pix = (n_vec == 1u) ? idx : ((n_vec == 2u) ? (idx >> 1) : (idx / n_vec));
            uint vc = (n_vec == 1u) ? 0u : ((n_vec == 2u) ? (idx & 1u) : (idx - pix * n_vec));
            uint lc = vc << 3;
            device const bf16_t* xp = x_b + ulong(pix) * ulong(channels) + ulong(c_base + lc);
            float4 v0 = bf16x4_to_f32x4(xp);
            float4 v1 = bf16x4_to_f32x4(xp + 4u);
            if (HAS_ADD_BIAS) {
                v0 += float4(s_add[lc], s_add[lc + 1u], s_add[lc + 2u], s_add[lc + 3u]);
                v1 += float4(s_add[lc + 4u], s_add[lc + 5u], s_add[lc + 6u], s_add[lc + 7u]);
            }
            sum += (v0.x + v0.y) + (v0.z + v0.w) + (v1.x + v1.y) + (v1.z + v1.w);
            sum_sq += dot(v0, v0) + dot(v1, v1);
        }
    } else if (align8) {
        uint n_vec = c_per_g >> 2;
        uint tot_v = hw * n_vec;
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            uint pix = (n_vec == 1u) ? idx : (idx / n_vec);
            uint vc = (n_vec == 1u) ? 0u : (idx - pix * n_vec);
            uint lc = vc << 2;
            device const bf16_t* xp = x_b + ulong(pix) * ulong(channels) + ulong(c_base + lc);
            float4 v0 = bf16x4_to_f32x4(xp);
            if (HAS_ADD_BIAS) {
                v0 += float4(s_add[lc], s_add[lc + 1u], s_add[lc + 2u], s_add[lc + 3u]);
            }
            sum += (v0.x + v0.y) + (v0.z + v0.w);
            sum_sq += dot(v0, v0);
        }
    } else {
        for (uint idx = tid; idx < total; idx += 256u) {
            uint pix = idx / c_per_g;
            uint lc = idx - pix * c_per_g;
            float v = bf16_to_f32(x_b[ulong(pix) * ulong(channels) + ulong(c_base + lc)]);
            if (HAS_ADD_BIAS) {
                v += bf16_to_f32(add_bias[ulong(b) * ulong(channels) + ulong(c_base + lc)]);
            }
            sum += v;
            sum_sq = fma(v, v, sum_sq);
        }
    }
    sum = simd_sum(sum);
    sum_sq = simd_sum(sum_sq);

    if (lane == 0u) {
        s_sum[warp] = sum;
        s_sq[warp] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float ws = simd_sum((lane < 8u) ? s_sum[lane] : 0.0f);
        float wq = simd_sum((lane < 8u) ? s_sq[lane] : 0.0f);
        if (lane == 0u) {
            float inv = 1.0f / float(total);
            float mean = ws * inv;
            float var = max(wq * inv - mean * mean, 0.0f);
            float rstd = rsqrt(var + eps);
            s_sum[0] = mean;
            s_sq[0] = rstd;
            ulong stat_idx = ulong(b) * ulong(num_groups) + ulong(g);
            mean_out[stat_idx] = mean;
            rstd_out[stat_idx] = rstd;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0];
    float rstd = s_sq[0];

    if (align16) {
        uint n_vec = c_per_g >> 3;
        uint tot_v = hw * n_vec;
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            uint pix = (n_vec == 1u) ? idx : ((n_vec == 2u) ? (idx >> 1) : (idx / n_vec));
            uint vc = (n_vec == 1u) ? 0u : ((n_vec == 2u) ? (idx & 1u) : (idx - pix * n_vec));
            uint lc = vc << 3;
            ulong off = ulong(pix) * ulong(channels) + ulong(c_base + lc);
            float4 v0 = bf16x4_to_f32x4(x_b + off);
            float4 v1 = bf16x4_to_f32x4(x_b + off + 4u);
            if (HAS_ADD_BIAS) {
                v0 += float4(s_add[lc], s_add[lc + 1u], s_add[lc + 2u], s_add[lc + 3u]);
                v1 += float4(s_add[lc + 4u], s_add[lc + 5u], s_add[lc + 6u], s_add[lc + 7u]);
            }
            float4 w0 = float4(s_w[lc], s_w[lc + 1u], s_w[lc + 2u], s_w[lc + 3u]);
            float4 b0 = float4(s_b[lc], s_b[lc + 1u], s_b[lc + 2u], s_b[lc + 3u]);
            float4 w1 = float4(s_w[lc + 4u], s_w[lc + 5u], s_w[lc + 6u], s_w[lc + 7u]);
            float4 b1 = float4(s_b[lc + 4u], s_b[lc + 5u], s_b[lc + 6u], s_b[lc + 7u]);
            v0 = fma((v0 - mean) * rstd, w0, b0);
            v1 = fma((v1 - mean) * rstd, w1, b1);
            if (act_mode != 0u) {
                v0 = float4(
                    vbf16_apply_act(v0.x, act_mode), vbf16_apply_act(v0.y, act_mode),
                    vbf16_apply_act(v0.z, act_mode), vbf16_apply_act(v0.w, act_mode)
                );
                v1 = float4(
                    vbf16_apply_act(v1.x, act_mode), vbf16_apply_act(v1.y, act_mode),
                    vbf16_apply_act(v1.z, act_mode), vbf16_apply_act(v1.w, act_mode)
                );
            }
            *reinterpret_cast<device uint4*>(y_b + off) = uint4(
                vbf16_pack2(v0.x, v0.y), vbf16_pack2(v0.z, v0.w),
                vbf16_pack2(v1.x, v1.y), vbf16_pack2(v1.z, v1.w)
            );
        }
    } else if (align8) {
        uint n_vec = c_per_g >> 2;
        uint tot_v = hw * n_vec;
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            uint pix = (n_vec == 1u) ? idx : (idx / n_vec);
            uint vc = (n_vec == 1u) ? 0u : (idx - pix * n_vec);
            uint lc = vc << 2;
            ulong off = ulong(pix) * ulong(channels) + ulong(c_base + lc);
            float4 v0 = bf16x4_to_f32x4(x_b + off);
            if (HAS_ADD_BIAS) {
                v0 += float4(s_add[lc], s_add[lc + 1u], s_add[lc + 2u], s_add[lc + 3u]);
            }
            float4 w0 = float4(s_w[lc], s_w[lc + 1u], s_w[lc + 2u], s_w[lc + 3u]);
            float4 b0 = float4(s_b[lc], s_b[lc + 1u], s_b[lc + 2u], s_b[lc + 3u]);
            v0 = fma((v0 - mean) * rstd, w0, b0);
            if (act_mode != 0u) {
                v0 = float4(
                    vbf16_apply_act(v0.x, act_mode), vbf16_apply_act(v0.y, act_mode),
                    vbf16_apply_act(v0.z, act_mode), vbf16_apply_act(v0.w, act_mode)
                );
            }
            *reinterpret_cast<device uint2*>(y_b + off) = uint2(
                vbf16_pack2(v0.x, v0.y), vbf16_pack2(v0.z, v0.w)
            );
        }
    } else {
        for (uint idx = tid; idx < total; idx += 256u) {
            uint pix = idx / c_per_g;
            uint lc = idx - pix * c_per_g;
            uint c = c_base + lc;
            ulong off = ulong(pix) * ulong(channels) + ulong(c);
            float xv = bf16_to_f32(x_b[off]);
            if (HAS_ADD_BIAS) {
                xv += bf16_to_f32(add_bias[ulong(b) * ulong(channels) + ulong(c)]);
            }
            float v = (xv - mean) * rstd;
            if (has_affine != 0u) {
                v = fma(v, weight[c], bias[c]);
            }
            v = vbf16_apply_act(v, act_mode);
            y_b[off] = f32_to_bf16(v);
        }
    }
}

template <bool HAS_ADD_BIAS>
static inline void vbf16_group_norm_nhwc_bwd_impl(
    device const bf16_t* x,
    device const bf16_t* add_bias,
    device const bf16_t* dy,
    device const float* mean_in,
    device const float* rstd_in,
    device const float* weight,
    device const float* bias,
    device bf16_t* dx,
    device bf16_t* d_add_bias,
    uint batch,
    uint channels,
    uint hw,
    uint num_groups,
    uint has_affine,
    uint act_mode,
    float beta_x,
    float beta_p,
    uint2 tgid,
    uint tid,
    threadgroup float* s_w,
    threadgroup float* s_b,
    threadgroup float* s_add,
    threadgroup atomic_uint* s_dadd,
    threadgroup float* s1,
    threadgroup float* s2
) {
    uint g = tgid.x;
    uint b = tgid.y;
    if (g >= num_groups || b >= batch) return;

    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint c_per_g = channels / num_groups;
    uint c_base = g * c_per_g;
    uint total = hw * c_per_g;
    ulong stat_idx = ulong(b) * ulong(num_groups) + ulong(g);
    float mean = mean_in[stat_idx];
    float rstd = rstd_in[stat_idx];
    device const bf16_t* x_b = x + ulong(b) * ulong(hw) * ulong(channels);
    device const bf16_t* dy_b = dy + ulong(b) * ulong(hw) * ulong(channels);
    device bf16_t* dx_b = dx + ulong(b) * ulong(hw) * ulong(channels);

    bool use_smem_c = (c_per_g <= 64u);
    if (use_smem_c && tid < c_per_g) {
        uint c = c_base + tid;
        s_w[tid] = (has_affine != 0u) ? weight[c] : 1.0f;
        s_b[tid] = (has_affine != 0u) ? bias[c] : 0.0f;
        if (HAS_ADD_BIAS) {
            s_add[tid] = bf16_to_f32(add_bias[ulong(b) * ulong(channels) + ulong(c)]);
            atomic_store_explicit(&s_dadd[tid], 0u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool align16 = ((c_per_g & 7u) == 0u) && use_smem_c
        && ((((ulong)(x_b + c_base)) & 15ul) == 0ul)
        && ((((ulong)(dy_b + c_base)) & 15ul) == 0ul)
        && ((((ulong)(dx_b + c_base)) & 15ul) == 0ul);

    float d1 = 0.0f;
    float d2 = 0.0f;
    if (align16) {
        uint n_vec = c_per_g >> 3;
        uint tot_v = hw * n_vec;
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            uint pix = (n_vec == 1u) ? idx : ((n_vec == 2u) ? (idx >> 1) : (idx / n_vec));
            uint vc = (n_vec == 1u) ? 0u : ((n_vec == 2u) ? (idx & 1u) : (idx - pix * n_vec));
            uint lc = vc << 3;
            ulong off = ulong(pix) * ulong(channels) + ulong(c_base + lc);
            float4 xv0 = bf16x4_to_f32x4(x_b + off);
            float4 xv1 = bf16x4_to_f32x4(x_b + off + 4u);
            float4 dv0 = bf16x4_to_f32x4(dy_b + off);
            float4 dv1 = bf16x4_to_f32x4(dy_b + off + 4u);
            float xs[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
            float ds[8] = {dv0.x, dv0.y, dv0.z, dv0.w, dv1.x, dv1.y, dv1.z, dv1.w};
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                uint ck = lc + k;
                float xv = xs[k];
                if (HAS_ADD_BIAS) xv += s_add[ck];
                float xh = (xv - mean) * rstd;
                float w = s_w[ck];
                float gv = ds[k];
                if (act_mode != 0u) gv *= vbf16_act_deriv(fma(xh, w, s_b[ck]), act_mode);
                float gw = gv * w;
                d1 += gw;
                d2 = fma(gw, xh, d2);
            }
        }
    } else {
        for (uint idx = tid; idx < total; idx += 256u) {
            uint pix = idx / c_per_g;
            uint lc = idx - pix * c_per_g;
            uint c = c_base + lc;
            ulong off = ulong(pix) * ulong(channels) + ulong(c);
            float xv = bf16_to_f32(x_b[off]);
            if (HAS_ADD_BIAS) {
                xv += bf16_to_f32(add_bias[ulong(b) * ulong(channels) + ulong(c)]);
            }
            float x_hat = (xv - mean) * rstd;
            float w = (has_affine != 0u) ? weight[c] : 1.0f;
            float g_val = bf16_to_f32(dy_b[off]);
            if (act_mode != 0u) {
                float bv = (has_affine != 0u) ? bias[c] : 0.0f;
                g_val *= vbf16_act_deriv(fma(x_hat, w, bv), act_mode);
            }
            float gw = g_val * w;
            d1 += gw;
            d2 = fma(gw, x_hat, d2);
        }
    }
    d1 = simd_sum(d1);
    d2 = simd_sum(d2);

    if (lane == 0u) {
        s1[warp] = d1;
        s2[warp] = d2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float w1 = simd_sum((lane < 8u) ? s1[lane] : 0.0f);
        float w2 = simd_sum((lane < 8u) ? s2[lane] : 0.0f);
        if (lane == 0u) {
            float inv = 1.0f / float(total);
            s1[0] = w1 * inv;
            s2[0] = w2 * inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m_d1 = s1[0];
    float m_d2 = s2[0];

    if (align16) {
        uint n_vec = c_per_g >> 3;
        uint tot_v = hw * n_vec;
        float dadd_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint idx = tid; idx < tot_v; idx += 256u) {
            uint pix = (n_vec == 1u) ? idx : ((n_vec == 2u) ? (idx >> 1) : (idx / n_vec));
            uint vc = (n_vec == 1u) ? 0u : ((n_vec == 2u) ? (idx & 1u) : (idx - pix * n_vec));
            uint lc = vc << 3;
            ulong off = ulong(pix) * ulong(channels) + ulong(c_base + lc);
            float4 xv0 = bf16x4_to_f32x4(x_b + off);
            float4 xv1 = bf16x4_to_f32x4(x_b + off + 4u);
            float4 dv0 = bf16x4_to_f32x4(dy_b + off);
            float4 dv1 = bf16x4_to_f32x4(dy_b + off + 4u);
            float4 ox0 = (beta_x != 0.0f) ? bf16x4_to_f32x4(dx_b + off) : float4(0.0f);
            float4 ox1 = (beta_x != 0.0f) ? bf16x4_to_f32x4(dx_b + off + 4u) : float4(0.0f);
            float xs[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
            float ds[8] = {dv0.x, dv0.y, dv0.z, dv0.w, dv1.x, dv1.y, dv1.z, dv1.w};
            float os[8] = {ox0.x, ox0.y, ox0.z, ox0.w, ox1.x, ox1.y, ox1.z, ox1.w};
            float gs[8];
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                uint ck = lc + k;
                float xv = xs[k];
                if (HAS_ADD_BIAS) xv += s_add[ck];
                float xh = (xv - mean) * rstd;
                float w = s_w[ck];
                float gv = ds[k];
                if (act_mode != 0u) gv *= vbf16_act_deriv(fma(xh, w, s_b[ck]), act_mode);
                float g_out = rstd * (gv * w - m_d1 - xh * m_d2);
                if (HAS_ADD_BIAS) {
                    if (n_vec <= 2u) {
                        dadd_reg[k] += g_out;
                    } else {
                        vbf16_tg_atomic_add_f32(&s_dadd[ck], g_out);
                    }
                }
                if (beta_x != 0.0f) g_out = fma(beta_x, os[k], g_out);
                gs[k] = g_out;
            }
            *reinterpret_cast<device uint4*>(dx_b + off) = uint4(
                vbf16_pack2(gs[0], gs[1]), vbf16_pack2(gs[2], gs[3]),
                vbf16_pack2(gs[4], gs[5]), vbf16_pack2(gs[6], gs[7])
            );
        }
        if (HAS_ADD_BIAS) {
            if (n_vec == 1u) {
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) {
                    float ws = simd_sum(dadd_reg[k]);
                    if (lane == 0u) vbf16_tg_atomic_add_f32(&s_dadd[k], ws);
                }
            } else if (n_vec == 2u) {
                uint vc = tid & 1u;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) {
                    float ws = dadd_reg[k];
                    ws += simd_shuffle_xor(ws, 2u);
                    ws += simd_shuffle_xor(ws, 4u);
                    ws += simd_shuffle_xor(ws, 8u);
                    ws += simd_shuffle_xor(ws, 16u);
                    if (lane < 2u) vbf16_tg_atomic_add_f32(&s_dadd[vc * 8u + k], ws);
                }
            }
        }
    } else {
        for (uint idx = tid; idx < total; idx += 256u) {
            uint pix = idx / c_per_g;
            uint lc = idx - pix * c_per_g;
            uint c = c_base + lc;
            ulong off = ulong(pix) * ulong(channels) + ulong(c);
            float xv = bf16_to_f32(x_b[off]);
            if (HAS_ADD_BIAS) {
                xv += bf16_to_f32(add_bias[ulong(b) * ulong(channels) + ulong(c)]);
            }
            float x_hat = (xv - mean) * rstd;
            float w = (has_affine != 0u) ? weight[c] : 1.0f;
            float g_val = bf16_to_f32(dy_b[off]);
            if (act_mode != 0u) {
                float bv = (has_affine != 0u) ? bias[c] : 0.0f;
                g_val *= vbf16_act_deriv(fma(x_hat, w, bv), act_mode);
            }
            float grad = rstd * (g_val * w - m_d1 - x_hat * m_d2);
            if (HAS_ADD_BIAS && use_smem_c) {
                vbf16_tg_atomic_add_f32(&s_dadd[lc], grad);
            }
            if (beta_x != 0.0f) {
                grad = fma(beta_x, bf16_to_f32(dx_b[off]), grad);
            }
            dx_b[off] = f32_to_bf16(grad);
        }
    }

    if (HAS_ADD_BIAS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (use_smem_c && tid < c_per_g) {
            ulong po = ulong(b) * ulong(channels) + ulong(c_base + tid);
            float val = as_type<float>(atomic_load_explicit(&s_dadd[tid], memory_order_relaxed));
            if (beta_p != 0.0f) {
                val = fma(beta_p, bf16_to_f32(d_add_bias[po]), val);
            }
            d_add_bias[po] = f32_to_bf16(val);
        }
    }
}

kernel void vbf16_group_norm_nhwc_fwd(
    device const bf16_t* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device bf16_t* y [[buffer(3)]],
    device float* mean_out [[buffer(4)]],
    device float* rstd_out [[buffer(5)]],
    constant Vbf16GroupNormParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[64];
    threadgroup float s_b[64];
    threadgroup float s_add[1];
    threadgroup float s_sum[8];
    threadgroup float s_sq[8];
    vbf16_group_norm_nhwc_fwd_impl<false>(
        x, nullptr, weight, bias, y, mean_out, rstd_out,
        p.batch, p.channels, p.hw, p.num_groups, p.eps, p.has_affine, p.act_mode, tgid, tid,
        s_w, s_b, s_add, s_sum, s_sq
    );
}

kernel void vbf16_group_norm_nhwc_bwd(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* dy [[buffer(1)]],
    device const float* mean_in [[buffer(2)]],
    device const float* rstd_in [[buffer(3)]],
    device const float* weight [[buffer(4)]],
    device const float* bias [[buffer(5)]],
    device bf16_t* dx [[buffer(6)]],
    constant Vbf16GroupNormParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[64];
    threadgroup float s_b[64];
    threadgroup float s_add[1];
    threadgroup atomic_uint s_dadd[1];
    threadgroup float s1[8];
    threadgroup float s2[8];
    vbf16_group_norm_nhwc_bwd_impl<false>(
        x, nullptr, dy, mean_in, rstd_in, weight, bias, dx, nullptr,
        p.batch, p.channels, p.hw, p.num_groups, p.has_affine, p.act_mode,
        p.beta, 0.0f, tgid, tid, s_w, s_b, s_add, s_dadd, s1, s2
    );
}

kernel void vbf16_group_norm_add_bias_nhwc_fwd(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* add_bias [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device bf16_t* y [[buffer(4)]],
    device float* mean_out [[buffer(5)]],
    device float* rstd_out [[buffer(6)]],
    constant Vbf16GroupNormAddBiasParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[64];
    threadgroup float s_b[64];
    threadgroup float s_add[64];
    threadgroup float s_sum[8];
    threadgroup float s_sq[8];
    vbf16_group_norm_nhwc_fwd_impl<true>(
        x, add_bias, weight, bias, y, mean_out, rstd_out,
        p.batch, p.channels, p.hw, p.num_groups, p.eps, p.has_affine, p.act_mode, tgid, tid,
        s_w, s_b, s_add, s_sum, s_sq
    );
}

kernel void vbf16_group_norm_add_bias_nhwc_bwd(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* add_bias [[buffer(1)]],
    device const bf16_t* dy [[buffer(2)]],
    device const float* mean_in [[buffer(3)]],
    device const float* rstd_in [[buffer(4)]],
    device const float* weight [[buffer(5)]],
    device const float* bias [[buffer(6)]],
    device bf16_t* dx [[buffer(7)]],
    device bf16_t* d_add_bias [[buffer(8)]],
    constant Vbf16GroupNormAddBiasParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_w[64];
    threadgroup float s_b[64];
    threadgroup float s_add[64];
    threadgroup atomic_uint s_dadd[64];
    threadgroup float s1[8];
    threadgroup float s2[8];
    vbf16_group_norm_nhwc_bwd_impl<true>(
        x, add_bias, dy, mean_in, rstd_in, weight, bias, dx, d_add_bias,
        p.batch, p.channels, p.hw, p.num_groups, p.has_affine, p.act_mode,
        p.beta_x, p.beta_p, tgid, tid, s_w, s_b, s_add, s_dadd, s1, s2
    );
}

// ============================================================================
// 5. Native BF16 LayerNorm (fwd & bwd, FP32 stats) + Single-Simdgroup `vec8`
// ============================================================================

// Grid: `(rows, 1, 1)`, Threadgroup: `(32, 1, 1)`.
kernel void vbf16_layernorm_fwd_warp_vec8(
    device const bf16_t* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device bf16_t* y [[buffer(3)]],
    device float* mean_out [[buffer(4)]],
    device float* rstd_out [[buffer(5)]],
    constant Vbf16LayerNormParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    uint n_vec = p.cols >> 3;
    device const bf16_t* xr = x + ulong(row) * ulong(p.cols);
    device bf16_t* yr = y + ulong(row) * ulong(p.cols);

    float4 v0_r[4];
    float4 v1_r[4];
    uint n_iters = 0u;
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (uint v = lane; v < n_vec; v += 32u) {
        float4 a = bf16x4_to_f32x4(xr + (v << 3));
        float4 b = bf16x4_to_f32x4(xr + (v << 3) + 4u);
        v0_r[n_iters] = a;
        v1_r[n_iters] = b;
        sum += (a.x + a.y) + (a.z + a.w) + (b.x + b.y) + (b.z + b.w);
        sum_sq += dot(a, a) + dot(b, b);
        ++n_iters;
    }
    sum = simd_sum(sum);
    sum_sq = simd_sum(sum_sq);
    float inv = 1.0f / float(p.cols);
    float mean = sum * inv;
    float var = max(sum_sq * inv - mean * mean, 0.0f);
    float rstd = rsqrt(var + p.eps);
    if (lane == 0u) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }
    uint it = 0u;
    for (uint v = lane; v < n_vec; v += 32u) {
        uint c0 = v << 3;
        float4 a = (v0_r[it] - mean) * rstd;
        float4 b = (v1_r[it] - mean) * rstd;
        if (p.has_affine != 0u) {
            a = fma(a, *reinterpret_cast<device const float4*>(weight + c0),
                       *reinterpret_cast<device const float4*>(bias + c0));
            b = fma(b, *reinterpret_cast<device const float4*>(weight + c0 + 4u),
                       *reinterpret_cast<device const float4*>(bias + c0 + 4u));
        }
        *reinterpret_cast<device uint4*>(yr + c0) = uint4(
            vbf16_pack2(a.x, a.y), vbf16_pack2(a.z, a.w),
            vbf16_pack2(b.x, b.y), vbf16_pack2(b.z, b.w)
        );
        ++it;
    }
}

// Grid: `(rows, 1, 1)`, Threadgroup: `(32, 1, 1)`.
kernel void vbf16_layernorm_bwd_warp_vec8(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* dy [[buffer(1)]],
    device const float* mean_in [[buffer(2)]],
    device const float* rstd_in [[buffer(3)]],
    device const float* weight [[buffer(4)]],
    device bf16_t* dx [[buffer(5)]],
    constant Vbf16LayerNormParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    uint n_vec = p.cols >> 3;
    float mean = mean_in[row];
    float rstd = rstd_in[row];
    device const bf16_t* xr = x + ulong(row) * ulong(p.cols);
    device const bf16_t* dyr = dy + ulong(row) * ulong(p.cols);
    device bf16_t* dxr = dx + ulong(row) * ulong(p.cols);

    float4 xh0_r[4], xh1_r[4];
    float4 gw0_r[4], gw1_r[4];
    uint n_iters = 0u;
    float d1 = 0.0f;
    float d2 = 0.0f;
    for (uint v = lane; v < n_vec; v += 32u) {
        uint c0 = v << 3;
        float4 xh0 = (bf16x4_to_f32x4(xr + c0) - mean) * rstd;
        float4 xh1 = (bf16x4_to_f32x4(xr + c0 + 4u) - mean) * rstd;
        float4 w0 = (p.has_affine != 0u) ? *reinterpret_cast<device const float4*>(weight + c0) : float4(1.0f);
        float4 w1 = (p.has_affine != 0u) ? *reinterpret_cast<device const float4*>(weight + c0 + 4u) : float4(1.0f);
        float4 gw0 = bf16x4_to_f32x4(dyr + c0) * w0;
        float4 gw1 = bf16x4_to_f32x4(dyr + c0 + 4u) * w1;
        xh0_r[n_iters] = xh0;
        xh1_r[n_iters] = xh1;
        gw0_r[n_iters] = gw0;
        gw1_r[n_iters] = gw1;
        d1 += (gw0.x + gw0.y) + (gw0.z + gw0.w) + (gw1.x + gw1.y) + (gw1.z + gw1.w);
        d2 += dot(gw0, xh0) + dot(gw1, xh1);
        ++n_iters;
    }
    float inv = 1.0f / float(p.cols);
    float m1 = simd_sum(d1) * inv;
    float m2 = simd_sum(d2) * inv;

    uint it = 0u;
    for (uint v = lane; v < n_vec; v += 32u) {
        uint c0 = v << 3;
        float4 g0 = rstd * (gw0_r[it] - m1 - xh0_r[it] * m2);
        float4 g1 = rstd * (gw1_r[it] - m1 - xh1_r[it] * m2);
        if (p.beta != 0.0f) {
            g0 = fma(float4(p.beta), bf16x4_to_f32x4(dxr + c0), g0);
            g1 = fma(float4(p.beta), bf16x4_to_f32x4(dxr + c0 + 4u), g1);
        }
        *reinterpret_cast<device uint4*>(dxr + c0) = uint4(
            vbf16_pack2(g0.x, g0.y), vbf16_pack2(g0.z, g0.w),
            vbf16_pack2(g1.x, g1.y), vbf16_pack2(g1.z, g1.w)
        );
        ++it;
    }
}

// Grid: `(rows, 1, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void vbf16_layernorm_fwd(
    device const bf16_t* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device bf16_t* y [[buffer(3)]],
    device float* mean_out [[buffer(4)]],
    device float* rstd_out [[buffer(5)]],
    constant Vbf16LayerNormParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    device const bf16_t* xr = x + ulong(row) * ulong(p.cols);
    device bf16_t* yr = y + ulong(row) * ulong(p.cols);

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) {
        float v = bf16_to_f32(xr[c]);
        sum += v;
        sum_sq = fma(v, v, sum_sq);
    }
    sum = simd_sum(sum);
    sum_sq = simd_sum(sum_sq);
    threadgroup float s_sum[8];
    threadgroup float s_sq[8];
    if (lane == 0u) {
        s_sum[warp] = sum;
        s_sq[warp] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float ws = simd_sum((lane < 8u) ? s_sum[lane] : 0.0f);
        float wq = simd_sum((lane < 8u) ? s_sq[lane] : 0.0f);
        if (lane == 0u) {
            float inv = 1.0f / float(p.cols);
            float mean = ws * inv;
            float var = max(wq * inv - mean * mean, 0.0f);
            float rstd = rsqrt(var + p.eps);
            s_sum[0] = mean;
            s_sq[0] = rstd;
            mean_out[row] = mean;
            rstd_out[row] = rstd;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0];
    float rstd = s_sq[0];
    for (uint c = tid; c < p.cols; c += 256u) {
        float v = (bf16_to_f32(xr[c]) - mean) * rstd;
        if (p.has_affine != 0u) {
            v = fma(v, weight[c], bias[c]);
        }
        yr[c] = f32_to_bf16(v);
    }
}

// Grid: `(rows, 1, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void vbf16_layernorm_bwd(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* dy [[buffer(1)]],
    device const float* mean_in [[buffer(2)]],
    device const float* rstd_in [[buffer(3)]],
    device const float* weight [[buffer(4)]],
    device bf16_t* dx [[buffer(5)]],
    constant Vbf16LayerNormParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    float mean = mean_in[row];
    float rstd = rstd_in[row];
    device const bf16_t* xr = x + ulong(row) * ulong(p.cols);
    device const bf16_t* dyr = dy + ulong(row) * ulong(p.cols);
    device bf16_t* dxr = dx + ulong(row) * ulong(p.cols);

    float d1 = 0.0f;
    float d2 = 0.0f;
    for (uint c = tid; c < p.cols; c += 256u) {
        float x_hat = (bf16_to_f32(xr[c]) - mean) * rstd;
        float w = (p.has_affine != 0u) ? weight[c] : 1.0f;
        float gw = bf16_to_f32(dyr[c]) * w;
        d1 += gw;
        d2 = fma(gw, x_hat, d2);
    }
    d1 = simd_sum(d1);
    d2 = simd_sum(d2);
    threadgroup float s1[8];
    threadgroup float s2[8];
    if (lane == 0u) {
        s1[warp] = d1;
        s2[warp] = d2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float w1 = simd_sum((lane < 8u) ? s1[lane] : 0.0f);
        float w2 = simd_sum((lane < 8u) ? s2[lane] : 0.0f);
        if (lane == 0u) {
            float inv = 1.0f / float(p.cols);
            s1[0] = w1 * inv;
            s2[0] = w2 * inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m1 = s1[0];
    float m2 = s2[0];
    for (uint c = tid; c < p.cols; c += 256u) {
        float x_hat = (bf16_to_f32(xr[c]) - mean) * rstd;
        float w = (p.has_affine != 0u) ? weight[c] : 1.0f;
        float grad = rstd * (bf16_to_f32(dyr[c]) * w - m1 - x_hat * m2);
        if (p.beta != 0.0f) {
            grad = fma(p.beta, bf16_to_f32(dxr[c]), grad);
        }
        dxr[c] = f32_to_bf16(grad);
    }
}

// ============================================================================
// 6. Native BF16 Elementwise, Spatial NHWC, Timestep & Loss Kernels
// ============================================================================

kernel void vbf16_act_fwd(
    device const bf16_t* x [[buffer(0)]],
    device bf16_t* y [[buffer(1)]],
    constant Vbf16ActParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.count) return;
    y[idx] = f32_to_bf16(vbf16_apply_act(bf16_to_f32(x[idx]), p.act_mode));
}

kernel void vbf16_act_bwd(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* dy [[buffer(1)]],
    device bf16_t* dx [[buffer(2)]],
    constant Vbf16ActParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.count) return;
    float g = bf16_to_f32(dy[idx]) * vbf16_act_deriv(bf16_to_f32(x[idx]), p.act_mode);
    if (p.beta != 0.0f) {
        g = fma(p.beta, bf16_to_f32(dx[idx]), g);
    }
    dx[idx] = f32_to_bf16(g);
}

kernel void vbf16_geglu_fwd(
    device const bf16_t* x [[buffer(0)]],
    device bf16_t* y [[buffer(1)]],
    constant Vbf16GeGluParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint row = gid.y;
    if (c >= p.half_dim || row >= p.rows) return;
    ulong in_off = ulong(row) * ulong(2u * p.half_dim);
    float v = bf16_to_f32(x[in_off + ulong(c)]);
    float g = bf16_to_f32(x[in_off + ulong(p.half_dim + c)]);
    y[ulong(row) * ulong(p.half_dim) + ulong(c)] = f32_to_bf16(v * vbf16_gelu_exact_f32(g));
}

kernel void vbf16_geglu_bwd(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* dy [[buffer(1)]],
    device bf16_t* dx [[buffer(2)]],
    constant Vbf16GeGluParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint row = gid.y;
    if (c >= p.half_dim || row >= p.rows) return;
    ulong in_off = ulong(row) * ulong(2u * p.half_dim);
    float v = bf16_to_f32(x[in_off + ulong(c)]);
    float g = bf16_to_f32(x[in_off + ulong(p.half_dim + c)]);
    float dout = bf16_to_f32(dy[ulong(row) * ulong(p.half_dim) + ulong(c)]);
    constexpr float INV_SQRT_2 = 0.7071067811865475f;
    constexpr float INV_SQRT_2PI = 0.3989422804014327f;
    float cdf = 0.5f * (1.0f + vbf16_erf_f32(g * INV_SQRT_2));
    float pdf = INV_SQRT_2PI * exp(-0.5f * g * g);
    float gelu = g * cdf;
    float dgelu = cdf + g * pdf;
    dx[in_off + ulong(c)] = f32_to_bf16(dout * gelu);
    dx[in_off + ulong(p.half_dim + c)] = f32_to_bf16(dout * v * dgelu);
}

kernel void vbf16_geglu_fwd_vec8(
    device const bf16_t* x [[buffer(0)]],
    device bf16_t* y [[buffer(1)]],
    constant Vbf16GeGluParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint half_v = p.half_dim >> 3;
    uint cv = gid.x;
    uint row = gid.y;
    if (cv >= half_v || row >= p.rows) return;
    ulong in_off = ulong(row) * ulong(2u * p.half_dim);
    uint c0 = cv << 3;
    float4 v0 = bf16x4_to_f32x4(x + in_off + ulong(c0));
    float4 v1 = bf16x4_to_f32x4(x + in_off + ulong(c0 + 4u));
    float4 g0 = bf16x4_to_f32x4(x + in_off + ulong(p.half_dim + c0));
    float4 g1 = bf16x4_to_f32x4(x + in_off + ulong(p.half_dim + c0 + 4u));
    *reinterpret_cast<device uint4*>(y + ulong(row) * ulong(p.half_dim) + ulong(c0)) = uint4(
        vbf16_pack2(v0.x * vbf16_gelu_exact_f32(g0.x), v0.y * vbf16_gelu_exact_f32(g0.y)),
        vbf16_pack2(v0.z * vbf16_gelu_exact_f32(g0.z), v0.w * vbf16_gelu_exact_f32(g0.w)),
        vbf16_pack2(v1.x * vbf16_gelu_exact_f32(g1.x), v1.y * vbf16_gelu_exact_f32(g1.y)),
        vbf16_pack2(v1.z * vbf16_gelu_exact_f32(g1.z), v1.w * vbf16_gelu_exact_f32(g1.w))
    );
}

kernel void vbf16_geglu_bwd_vec8(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* dy [[buffer(1)]],
    device bf16_t* dx [[buffer(2)]],
    constant Vbf16GeGluParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint half_v = p.half_dim >> 3;
    uint cv = gid.x;
    uint row = gid.y;
    if (cv >= half_v || row >= p.rows) return;
    ulong in_off = ulong(row) * ulong(2u * p.half_dim);
    uint c0 = cv << 3;
    float4 v0 = bf16x4_to_f32x4(x + in_off + ulong(c0));
    float4 v1 = bf16x4_to_f32x4(x + in_off + ulong(c0 + 4u));
    float4 g0 = bf16x4_to_f32x4(x + in_off + ulong(p.half_dim + c0));
    float4 g1 = bf16x4_to_f32x4(x + in_off + ulong(p.half_dim + c0 + 4u));
    float4 d0 = bf16x4_to_f32x4(dy + ulong(row) * ulong(p.half_dim) + ulong(c0));
    float4 d1 = bf16x4_to_f32x4(dy + ulong(row) * ulong(p.half_dim) + ulong(c0 + 4u));
    float vs[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float gs[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    float ds[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
    float dv_out[8];
    float dg_out[8];
    constexpr float INV_SQRT_2 = 0.7071067811865475f;
    constexpr float INV_SQRT_2PI = 0.3989422804014327f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        float g = gs[k];
        float cdf = 0.5f * (1.0f + vbf16_erf_f32(g * INV_SQRT_2));
        float pdf = INV_SQRT_2PI * exp(-0.5f * g * g);
        dv_out[k] = ds[k] * (g * cdf);
        dg_out[k] = ds[k] * vs[k] * (cdf + g * pdf);
    }
    *reinterpret_cast<device uint4*>(dx + in_off + ulong(c0)) = uint4(
        vbf16_pack2(dv_out[0], dv_out[1]), vbf16_pack2(dv_out[2], dv_out[3]),
        vbf16_pack2(dv_out[4], dv_out[5]), vbf16_pack2(dv_out[6], dv_out[7])
    );
    *reinterpret_cast<device uint4*>(dx + in_off + ulong(p.half_dim + c0)) = uint4(
        vbf16_pack2(dg_out[0], dg_out[1]), vbf16_pack2(dg_out[2], dg_out[3]),
        vbf16_pack2(dg_out[4], dg_out[5]), vbf16_pack2(dg_out[6], dg_out[7])
    );
}

kernel void vbf16_add_scaled_vec8(
    device const bf16_t* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    constant Vbf16ActParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    uint n8 = p.count >> 3;
    if (idx >= n8) return;
    ulong base = ulong(idx) << 3;
    float4 o0 = (p.scale != 0.0f) ? (float4(p.scale) * bf16x4_to_f32x4(src + base)) : float4(0.0f);
    float4 o1 = (p.scale != 0.0f) ? (float4(p.scale) * bf16x4_to_f32x4(src + base + 4u)) : float4(0.0f);
    if (p.beta != 0.0f) {
        o0 = fma(float4(p.beta), bf16x4_to_f32x4(dst + base), o0);
        o1 = fma(float4(p.beta), bf16x4_to_f32x4(dst + base + 4u), o1);
    }
    *reinterpret_cast<device uint4*>(dst + base) = uint4(
        vbf16_pack2(o0.x, o0.y), vbf16_pack2(o0.z, o0.w),
        vbf16_pack2(o1.x, o1.y), vbf16_pack2(o1.z, o1.w)
    );
}

kernel void vbf16_split_qkv_vec8(
    device const bf16_t* src [[buffer(0)]],
    device bf16_t* dst0 [[buffer(1)]],
    device bf16_t* dst1 [[buffer(2)]],
    device bf16_t* dst2 [[buffer(3)]],
    constant Vbf16MultiSplitParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint dv = p.dim >> 3;
    uint c = gid.x;
    uint row = gid.y;
    if (c >= dv || row >= p.rows) return;
    ulong sbase = ulong(row) * (ulong(p.ways) * ulong(dv));
    ulong dbase = ulong(row) * ulong(dv);
    device const uint4* sp = reinterpret_cast<device const uint4*>(src);
    reinterpret_cast<device uint4*>(dst0)[dbase + ulong(c)] = sp[sbase + ulong(c)];
    reinterpret_cast<device uint4*>(dst1)[dbase + ulong(c)] = sp[sbase + ulong(dv) + ulong(c)];
    if (p.ways >= 3u) {
        reinterpret_cast<device uint4*>(dst2)[dbase + ulong(c)] = sp[sbase + 2ul * ulong(dv) + ulong(c)];
    }
}

kernel void vbf16_concat_qkv_vec8(
    device const bf16_t* src0 [[buffer(0)]],
    device const bf16_t* src1 [[buffer(1)]],
    device const bf16_t* src2 [[buffer(2)]],
    device bf16_t* dst [[buffer(3)]],
    constant Vbf16MultiSplitParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint dv = p.dim >> 3;
    uint c = gid.x;
    uint row = gid.y;
    if (c >= dv || row >= p.rows) return;
    ulong dbase = ulong(row) * (ulong(p.ways) * ulong(dv));
    ulong sbase = ulong(row) * ulong(dv);
    device uint4* dp = reinterpret_cast<device uint4*>(dst);
    dp[dbase + ulong(c)] = reinterpret_cast<device const uint4*>(src0)[sbase + ulong(c)];
    dp[dbase + ulong(dv) + ulong(c)] = reinterpret_cast<device const uint4*>(src1)[sbase + ulong(c)];
    if (p.ways >= 3u) {
        dp[dbase + 2ul * ulong(dv) + ulong(c)] = reinterpret_cast<device const uint4*>(src2)[sbase + ulong(c)];
    }
}

kernel void vbf16_add_scaled(
    device const bf16_t* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    constant Vbf16ActParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.count) return;
    float out = (p.scale != 0.0f) ? (p.scale * bf16_to_f32(src[idx])) : 0.0f;
    if (p.beta != 0.0f) {
        out = fma(p.beta, bf16_to_f32(dst[idx]), out);
    }
    dst[idx] = f32_to_bf16(out);
}

kernel void vbf16_add_f32_to_bf16(
    device const float* src_f32 [[buffer(0)]],
    device bf16_t* dst_bf16 [[buffer(1)]],
    constant Vbf16ActParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.count) return;
    float out = p.scale * src_f32[idx];
    if (p.beta != 0.0f) {
        out = fma(p.beta, bf16_to_f32(dst_bf16[idx]), out);
    }
    dst_bf16[idx] = f32_to_bf16(out);
}

kernel void vbf16_channel_modulate_nhwc_fwd(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* param [[buffer(1)]],
    device bf16_t* y [[buffer(2)]],
    constant Vbf16ModParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint pix = gid.y;
    uint b = gid.z;
    if (c >= p.channels || pix >= p.hw || b >= p.batch) return;
    ulong off = (ulong(b) * ulong(p.hw) + ulong(pix)) * ulong(p.channels) + ulong(c);
    float xv = bf16_to_f32(x[off]);
    float out = xv;
    if (p.mode == 0u) {
        out = xv + bf16_to_f32(param[ulong(b) * ulong(p.channels) + ulong(c)]);
    } else if (p.mode == 1u) {
        out = xv * bf16_to_f32(param[ulong(b) * ulong(p.channels) + ulong(c)]);
    } else {
        ulong pbase = ulong(b) * ulong(2u * p.channels);
        float sc = bf16_to_f32(param[pbase + ulong(c)]);
        float sh = bf16_to_f32(param[pbase + ulong(p.channels + c)]);
        out = fma(xv, 1.0f + sc, sh);
    }
    y[off] = f32_to_bf16(out);
}

// Grid: `(channels, batch, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void vbf16_channel_modulate_nhwc_bwd(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* param [[buffer(1)]],
    device const bf16_t* dy [[buffer(2)]],
    device bf16_t* dx [[buffer(3)]],
    device bf16_t* dparam [[buffer(4)]],
    constant Vbf16ModParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x;
    uint b = tgid.y;
    if (c >= p.channels || b >= p.batch) return;
    uint lane = tid & 31u;
    uint warp = tid >> 5;

    float pv0 = (p.mode == 0u) ? 1.0f
        : (p.mode == 1u)
            ? bf16_to_f32(param[ulong(b) * ulong(p.channels) + ulong(c)])
            : (1.0f + bf16_to_f32(param[ulong(b) * ulong(2u * p.channels) + ulong(c)]));
    ulong b_base = ulong(b) * ulong(p.hw) * ulong(p.channels);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint pix = tid; pix < p.hw; pix += 256u) {
        ulong off = b_base + ulong(pix) * ulong(p.channels) + ulong(c);
        float g = bf16_to_f32(dy[off]);
        float gx = g * pv0;
        if (p.beta_x != 0.0f) {
            gx = fma(p.beta_x, bf16_to_f32(dx[off]), gx);
        }
        dx[off] = f32_to_bf16(gx);
        if (p.mode == 0u) {
            acc0 += g;
        } else if (p.mode == 1u) {
            acc0 = fma(g, bf16_to_f32(x[off]), acc0);
        } else {
            acc0 = fma(g, bf16_to_f32(x[off]), acc0);
            acc1 += g;
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    threadgroup float s0[8];
    threadgroup float s1[8];
    if (lane == 0u) {
        s0[warp] = acc0;
        s1[warp] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float w0 = simd_sum((lane < 8u) ? s0[lane] : 0.0f);
        float w1 = simd_sum((lane < 8u) ? s1[lane] : 0.0f);
        if (lane == 0u) {
            if (p.mode <= 1u) {
                ulong po = ulong(b) * ulong(p.channels) + ulong(c);
                if (p.beta_p != 0.0f) w0 = fma(p.beta_p, bf16_to_f32(dparam[po]), w0);
                dparam[po] = f32_to_bf16(w0);
            } else {
                ulong pbase = ulong(b) * ulong(2u * p.channels);
                if (p.beta_p != 0.0f) {
                    w0 = fma(p.beta_p, bf16_to_f32(dparam[pbase + ulong(c)]), w0);
                    w1 = fma(p.beta_p, bf16_to_f32(dparam[pbase + ulong(p.channels + c)]), w1);
                }
                dparam[pbase + ulong(c)] = f32_to_bf16(w0);
                dparam[pbase + ulong(p.channels + c)] = f32_to_bf16(w1);
            }
        }
    }
}

kernel void vbf16_concat_channels_nhwc(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b_in [[buffer(1)]],
    device bf16_t* out [[buffer(2)]],
    constant Vbf16ConcatParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c_tot = p.c_a + p.c_b;
    uint c = gid.x;
    uint pix = gid.y;
    uint b = gid.z;
    if (c >= c_tot || pix >= p.hw || b >= p.batch) return;
    ulong bpix = ulong(b) * ulong(p.hw) + ulong(pix);
    bf16_t v = (c < p.c_a)
        ? a[bpix * ulong(p.c_a) + ulong(c)]
        : b_in[bpix * ulong(p.c_b) + ulong(c - p.c_a)];
    out[bpix * ulong(c_tot) + ulong(c)] = v;
}

kernel void vbf16_split_channels_nhwc(
    device const bf16_t* src [[buffer(0)]],
    device bf16_t* dst_a [[buffer(1)]],
    device bf16_t* dst_b [[buffer(2)]],
    constant Vbf16ConcatParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c_tot = p.c_a + p.c_b;
    uint c = gid.x;
    uint pix = gid.y;
    uint b = gid.z;
    if (c >= c_tot || pix >= p.hw || b >= p.batch) return;
    ulong bpix = ulong(b) * ulong(p.hw) + ulong(pix);
    float v = bf16_to_f32(src[bpix * ulong(c_tot) + ulong(c)]);
    if (c < p.c_a) {
        ulong idx = bpix * ulong(p.c_a) + ulong(c);
        dst_a[idx] = f32_to_bf16((p.beta_a != 0.0f) ? fma(p.beta_a, bf16_to_f32(dst_a[idx]), v) : v);
    } else {
        ulong idx = bpix * ulong(p.c_b) + ulong(c - p.c_a);
        dst_b[idx] = f32_to_bf16((p.beta_b != 0.0f) ? fma(p.beta_b, bf16_to_f32(dst_b[idx]), v) : v);
    }
}

kernel void vbf16_upsample_nearest_nhwc_fwd(
    device const bf16_t* x [[buffer(0)]],
    device bf16_t* y [[buffer(1)]],
    constant Vbf16SpatialParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint s = p.scale_factor;
    uint ho = p.h * s;
    uint wo = p.w * s;
    uint c = gid.x;
    uint ow = gid.y;
    uint boh = gid.z;
    if (c >= p.channels || ow >= wo || boh >= p.batch * ho) return;
    uint b = boh / ho;
    uint oh = boh - b * ho;
    uint ih = oh / s;
    uint iw = ow / s;
    ulong src_off = ((ulong(b) * ulong(p.h) + ulong(ih)) * ulong(p.w) + ulong(iw)) * ulong(p.channels) + ulong(c);
    ulong dst_off = (ulong(boh) * ulong(wo) + ulong(ow)) * ulong(p.channels) + ulong(c);
    y[dst_off] = x[src_off];
}

kernel void vbf16_upsample_nearest_nhwc_bwd(
    device const bf16_t* dy [[buffer(0)]],
    device bf16_t* dx [[buffer(1)]],
    constant Vbf16SpatialParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint s = p.scale_factor;
    uint c = gid.x;
    uint iw = gid.y;
    uint bih = gid.z;
    if (c >= p.channels || iw >= p.w || bih >= p.batch * p.h) return;
    uint b = bih / p.h;
    uint ih = bih - b * p.h;
    uint ho = p.h * s;
    uint wo = p.w * s;
    float sum = 0.0f;
    for (uint dh = 0u; dh < s; ++dh) {
        ulong row_base = (ulong(b) * ulong(ho) + ulong(ih * s + dh)) * ulong(wo);
        for (uint dw = 0u; dw < s; ++dw) {
            sum += bf16_to_f32(dy[(row_base + ulong(iw * s + dw)) * ulong(p.channels) + ulong(c)]);
        }
    }
    ulong dst_off = (ulong(bih) * ulong(p.w) + ulong(iw)) * ulong(p.channels) + ulong(c);
    if (p.beta != 0.0f) {
        sum = fma(p.beta, bf16_to_f32(dx[dst_off]), sum);
    }
    dx[dst_off] = f32_to_bf16(sum);
}

kernel void vbf16_avg_pool2d_2x2_nhwc_fwd(
    device const bf16_t* x [[buffer(0)]],
    device bf16_t* y [[buffer(1)]],
    constant Vbf16SpatialParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint ho = p.h >> 1;
    uint wo = p.w >> 1;
    uint c = gid.x;
    uint ow = gid.y;
    uint boh = gid.z;
    if (c >= p.channels || ow >= wo || boh >= p.batch * ho) return;
    uint b = boh / ho;
    uint oh = boh - b * ho;
    ulong r0 = (ulong(b) * ulong(p.h) + ulong(oh << 1)) * ulong(p.w) + ulong(ow << 1);
    ulong r1 = r0 + ulong(p.w);
    float s = bf16_to_f32(x[r0 * ulong(p.channels) + ulong(c)])
        + bf16_to_f32(x[(r0 + 1ul) * ulong(p.channels) + ulong(c)])
        + bf16_to_f32(x[r1 * ulong(p.channels) + ulong(c)])
        + bf16_to_f32(x[(r1 + 1ul) * ulong(p.channels) + ulong(c)]);
    y[(ulong(boh) * ulong(wo) + ulong(ow)) * ulong(p.channels) + ulong(c)] = f32_to_bf16(0.25f * s);
}

kernel void vbf16_avg_pool2d_2x2_nhwc_bwd(
    device const bf16_t* dy [[buffer(0)]],
    device bf16_t* dx [[buffer(1)]],
    constant Vbf16SpatialParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint iw = gid.y;
    uint bih = gid.z;
    if (c >= p.channels || iw >= p.w || bih >= p.batch * p.h) return;
    uint b = bih / p.h;
    uint ih = bih - b * p.h;
    uint ho = p.h >> 1;
    uint wo = p.w >> 1;
    uint oh = ih >> 1;
    uint ow = iw >> 1;
    float g = 0.25f * bf16_to_f32(dy[((ulong(b) * ulong(ho) + ulong(oh)) * ulong(wo) + ulong(ow)) * ulong(p.channels) + ulong(c)]);
    ulong dst_off = (ulong(bih) * ulong(p.w) + ulong(iw)) * ulong(p.channels) + ulong(c);
    if (p.beta != 0.0f) {
        g = fma(p.beta, bf16_to_f32(dx[dst_off]), g);
    }
    dx[dst_off] = f32_to_bf16(g);
}

// Grid: `(channels, batch, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void vbf16_adaptive_avg_pool2d_1x1_nhwc_fwd(
    device const bf16_t* x [[buffer(0)]],
    device bf16_t* y [[buffer(1)]],
    constant Vbf16SpatialParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint c = tgid.x;
    uint b = tgid.y;
    if (c >= p.channels || b >= p.batch) return;
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint hw = p.h * p.w;
    device const bf16_t* xb = x + ulong(b) * ulong(hw) * ulong(p.channels);
    float sum = 0.0f;
    for (uint pix = tid; pix < hw; pix += 256u) {
        sum += bf16_to_f32(xb[ulong(pix) * ulong(p.channels) + ulong(c)]);
    }
    sum = simd_sum(sum);
    threadgroup float sm[8];
    if (lane == 0u) sm[warp] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float w = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) {
            y[ulong(b) * ulong(p.channels) + ulong(c)] = f32_to_bf16(w / float(hw));
        }
    }
}

kernel void vbf16_adaptive_avg_pool2d_1x1_nhwc_bwd(
    device const bf16_t* dy [[buffer(0)]],
    device bf16_t* dx [[buffer(1)]],
    constant Vbf16SpatialParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint hw = p.h * p.w;
    uint c = gid.x;
    uint pix = gid.y;
    uint b = gid.z;
    if (c >= p.channels || pix >= hw || b >= p.batch) return;
    float g = bf16_to_f32(dy[ulong(b) * ulong(p.channels) + ulong(c)]) / float(hw);
    ulong off = (ulong(b) * ulong(hw) + ulong(pix)) * ulong(p.channels) + ulong(c);
    if (p.beta != 0.0f) {
        g = fma(p.beta, bf16_to_f32(dx[off]), g);
    }
    dx[off] = f32_to_bf16(g);
}

kernel void vbf16_sinusoidal_temb(
    device const float* timesteps [[buffer(0)]],
    device bf16_t* out [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint half_d = dim >> 1;
    uint i = gid.x;
    uint b = gid.y;
    if (i >= half_d || b >= batch) return;
    float t = timesteps[b];
    float exponent = -9.210340371976184f * float(i) / float(half_d);
    float angle = t * exp(exponent);
    ulong base = ulong(b) * ulong(dim);
    out[base + ulong(i)] = f32_to_bf16(cos(angle));
    out[base + ulong(half_d + i)] = f32_to_bf16(sin(angle));
}

// Grid: `(blocks, 1, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void vbf16_weighted_mse_loss_bwd(
    device const bf16_t* pred [[buffer(0)]],
    device const bf16_t* target [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device bf16_t* d_pred [[buffer(3)]],
    device float* partial_sq [[buffer(4)]],
    constant uint& count [[buffer(5)]],
    constant uint& has_weights [[buffer(6)]],
    uint block_idx [[threadgroup_position_in_grid]],
    uint num_blocks [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    float grad_scale = 2.0f / float(count);
    uint stride = num_blocks * 256u;

    float acc = 0.0f;
    for (uint idx = block_idx * 256u + tid; idx < count; idx += stride) {
        float diff = bf16_to_f32(pred[idx]) - bf16_to_f32(target[idx]);
        float w = (has_weights != 0u) ? weights[idx] : 1.0f;
        acc = fma(w, diff * diff, acc);
        d_pred[idx] = f32_to_bf16(grad_scale * w * diff);
    }
    acc = simd_sum(acc);
    threadgroup float sm[8];
    if (lane == 0u) sm[warp] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float w = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) {
            partial_sq[block_idx] = w;
        }
    }
}

// Grid: `(blocks, 1, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void vbf16_abs_sum(
    device const bf16_t* x [[buffer(0)]],
    device float* partial_sum [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint block_idx [[threadgroup_position_in_grid]],
    uint num_blocks [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint stride = num_blocks * 256u;

    float acc = 0.0f;
    for (uint idx = block_idx * 256u + tid; idx < count; idx += stride) {
        acc += fabs(bf16_to_f32(x[idx]));
    }
    acc = simd_sum(acc);
    threadgroup float sm[8];
    if (lane == 0u) sm[warp] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float w = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) {
            partial_sum[block_idx] = w;
        }
    }
}

// ============================================================================
// 7A. SDPA Delta & Portable Fallbacks (`head_dim > 256` / Metal 2.4)
// ============================================================================

// Grid: `(q_len, batch * num_heads, 1)`, Threadgroup: `(32, 1, 1)`.
kernel void vbf16_mha_sdpa_bwd_delta(
    device const bf16_t* out [[buffer(0)]],
    device const bf16_t* dout [[buffer(1)]],
    device float* delta_out [[buffer(2)]],
    constant Vbf16SdpaParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    uint qi = tgid.x;
    uint bh = tgid.y;
    if (qi >= p.q_len || bh >= p.batch * p.num_heads) return;
    uint b = bh / p.num_heads;
    uint h = bh - b * p.num_heads;
    ulong inner = ulong(p.num_heads) * ulong(p.head_dim);
    ulong base = (ulong(b) * ulong(p.q_len) + ulong(qi)) * inner + ulong(h) * ulong(p.head_dim);
    float acc = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        acc = fma(bf16_to_f32(out[base + d]), bf16_to_f32(dout[base + d]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        delta_out[ulong(bh) * ulong(p.q_len) + ulong(qi)] = acc;
    }
}

// Grid: `(q_len, batch * num_heads, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void vbf16_mha_sdpa_fwd_fallback(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    device float* lse_out [[buffer(4)]],
    constant Vbf16SdpaParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint qi = tgid.x;
    uint bh = tgid.y;
    if (qi >= p.q_len || bh >= p.batch * p.num_heads) return;
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint b = bh / p.num_heads;
    uint h = bh - b * p.num_heads;
    ulong inner = ulong(p.num_heads) * ulong(p.head_dim);
    device const bf16_t* q_row = q + (ulong(b) * ulong(p.q_len) + ulong(qi)) * inner + ulong(h) * ulong(p.head_dim);
    device const bf16_t* k_base = k + ulong(b) * ulong(p.k_len) * inner + ulong(h) * ulong(p.head_dim);
    device const bf16_t* v_base = v + ulong(b) * ulong(p.k_len) * inner + ulong(h) * ulong(p.head_dim);
    device bf16_t* o_row = out + (ulong(b) * ulong(p.q_len) + ulong(qi)) * inner + ulong(h) * ulong(p.head_dim);

    threadgroup float s_q[512];
    threadgroup float s_o[512];
    threadgroup float s_red[4];
    for (uint d = tid; d < p.head_dim; d += 128u) {
        s_q[d] = bf16_to_f32(q_row[d]);
        s_o[d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (uint ki = 0u; ki < p.k_len; ++ki) {
        device const bf16_t* k_row = k_base + ulong(ki) * inner;
        float dot_v = 0.0f;
        for (uint d = tid; d < p.head_dim; d += 128u) {
            dot_v = fma(s_q[d], bf16_to_f32(k_row[d]), dot_v);
        }
        dot_v = simd_sum(dot_v);
        if (lane == 0u) s_red[warp] = dot_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float w = simd_sum((lane < 4u) ? s_red[lane] : 0.0f);
            if (lane == 0u) s_red[0] = w * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = s_red[0];
        float m_new = max(m_max, sc);
        float alpha = (m_max > -INFINITY) ? exp(m_max - m_new) : 0.0f;
        float w_k = exp(sc - m_new);
        l_sum = l_sum * alpha + w_k;
        m_max = m_new;
        device const bf16_t* v_row = v_base + ulong(ki) * inner;
        for (uint d = tid; d < p.head_dim; d += 128u) {
            s_o[d] = fma(w_k, bf16_to_f32(v_row[d]), s_o[d] * alpha);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (tid == 0u) {
        lse_out[ulong(bh) * ulong(p.q_len) + ulong(qi)] = (l_sum > 0.0f) ? (m_max + log(l_sum)) : -INFINITY;
    }
    for (uint d = tid; d < p.head_dim; d += 128u) {
        o_row[d] = f32_to_bf16(s_o[d] * inv_l);
    }
}

// Grid: `(q_len, batch * num_heads, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void vbf16_mha_sdpa_bwd_dq_fallback(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device const bf16_t* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device bf16_t* dq [[buffer(6)]],
    constant Vbf16SdpaParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint qi = tgid.x;
    uint bh = tgid.y;
    if (qi >= p.q_len || bh >= p.batch * p.num_heads) return;
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint b = bh / p.num_heads;
    uint h = bh - b * p.num_heads;
    ulong inner = ulong(p.num_heads) * ulong(p.head_dim);
    ulong q_off = (ulong(b) * ulong(p.q_len) + ulong(qi)) * inner + ulong(h) * ulong(p.head_dim);
    device const bf16_t* k_base = k + ulong(b) * ulong(p.k_len) * inner + ulong(h) * ulong(p.head_dim);
    device const bf16_t* v_base = v + ulong(b) * ulong(p.k_len) * inner + ulong(h) * ulong(p.head_dim);
    float lse_q = lse[ulong(bh) * ulong(p.q_len) + ulong(qi)];
    float del_q = delta[ulong(bh) * ulong(p.q_len) + ulong(qi)];

    threadgroup float s_q[512];
    threadgroup float s_do[512];
    threadgroup float s_dq[512];
    threadgroup float s_red1[4];
    threadgroup float s_red2[4];
    for (uint d = tid; d < p.head_dim; d += 128u) {
        s_q[d] = bf16_to_f32(q[q_off + d]);
        s_do[d] = bf16_to_f32(dout[q_off + d]);
        s_dq[d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ki = 0u; ki < p.k_len; ++ki) {
        device const bf16_t* k_row = k_base + ulong(ki) * inner;
        device const bf16_t* v_row = v_base + ulong(ki) * inner;
        float qk = 0.0f;
        float dp = 0.0f;
        for (uint d = tid; d < p.head_dim; d += 128u) {
            qk = fma(s_q[d], bf16_to_f32(k_row[d]), qk);
            dp = fma(s_do[d], bf16_to_f32(v_row[d]), dp);
        }
        qk = simd_sum(qk);
        dp = simd_sum(dp);
        if (lane == 0u) {
            s_red1[warp] = qk;
            s_red2[warp] = dp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float w1 = simd_sum((lane < 4u) ? s_red1[lane] : 0.0f);
            float w2 = simd_sum((lane < 4u) ? s_red2[lane] : 0.0f);
            if (lane == 0u) {
                float prob = exp(w1 * p.scale - lse_q);
                s_red1[0] = prob * (w2 - del_q) * p.scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ds = s_red1[0];
        for (uint d = tid; d < p.head_dim; d += 128u) {
            s_dq[d] = fma(ds, bf16_to_f32(k_row[d]), s_dq[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint d = tid; d < p.head_dim; d += 128u) {
        dq[q_off + d] = f32_to_bf16(s_dq[d]);
    }
}

// Grid: `(k_len, batch * num_heads, 1)`, Threadgroup: `(128, 1, 1)`.
kernel void vbf16_mha_sdpa_bwd_dkv_fallback(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device const bf16_t* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device bf16_t* dk [[buffer(6)]],
    device bf16_t* dv [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint ki = tgid.x;
    uint bh = tgid.y;
    if (ki >= p.k_len || bh >= p.batch * p.num_heads) return;
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint b = bh / p.num_heads;
    uint h = bh - b * p.num_heads;
    ulong inner = ulong(p.num_heads) * ulong(p.head_dim);
    ulong kv_off = (ulong(b) * ulong(p.k_len) + ulong(ki)) * inner + ulong(h) * ulong(p.head_dim);
    device const bf16_t* q_base = q + ulong(b) * ulong(p.q_len) * inner + ulong(h) * ulong(p.head_dim);
    device const bf16_t* do_base = dout + ulong(b) * ulong(p.q_len) * inner + ulong(h) * ulong(p.head_dim);
    device const float* lse_b = lse + ulong(bh) * ulong(p.q_len);
    device const float* del_b = delta + ulong(bh) * ulong(p.q_len);

    threadgroup float s_k[512];
    threadgroup float s_v[512];
    threadgroup float s_dk[512];
    threadgroup float s_dv[512];
    threadgroup float s_red1[4];
    threadgroup float s_red2[4];
    for (uint d = tid; d < p.head_dim; d += 128u) {
        s_k[d] = bf16_to_f32(k[kv_off + d]);
        s_v[d] = bf16_to_f32(v[kv_off + d]);
        s_dk[d] = 0.0f;
        s_dv[d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint qi = 0u; qi < p.q_len; ++qi) {
        device const bf16_t* q_row = q_base + ulong(qi) * inner;
        device const bf16_t* do_row = do_base + ulong(qi) * inner;
        float qk = 0.0f;
        float dp = 0.0f;
        for (uint d = tid; d < p.head_dim; d += 128u) {
            qk = fma(bf16_to_f32(q_row[d]), s_k[d], qk);
            dp = fma(bf16_to_f32(do_row[d]), s_v[d], dp);
        }
        qk = simd_sum(qk);
        dp = simd_sum(dp);
        if (lane == 0u) {
            s_red1[warp] = qk;
            s_red2[warp] = dp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float w1 = simd_sum((lane < 4u) ? s_red1[lane] : 0.0f);
            float w2 = simd_sum((lane < 4u) ? s_red2[lane] : 0.0f);
            if (lane == 0u) {
                float prob = exp(w1 * p.scale - lse_b[qi]);
                s_red1[0] = prob;
                s_red2[0] = prob * (w2 - del_b[qi]) * p.scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float prob = s_red1[0];
        float ds = s_red2[0];
        for (uint d = tid; d < p.head_dim; d += 128u) {
            s_dv[d] = fma(prob, bf16_to_f32(do_row[d]), s_dv[d]);
            s_dk[d] = fma(ds, bf16_to_f32(q_row[d]), s_dk[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint d = tid; d < p.head_dim; d += 128u) {
        dk[kv_off + d] = f32_to_bf16(s_dk[d]);
        dv[kv_off + d] = f32_to_bf16(s_dv[d]);
    }
}

// ============================================================================
// 7B. Native BF16 FlashAttention-2 (Metal 4 NAX `matmul2d` & Metal 3 `simdgroup_bfloat8x8`)
// ============================================================================

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

template <uint MAX_D, uint BD, uint D_CHUNKS>
static inline void vbf16_fa2_fwd_nax_impl(
    device const bfloat* q,
    device const bfloat* k,
    device const bfloat* v,
    device bfloat* out,
    device float* lse_out,
    constant Vbf16SdpaParams& p,
    uint3 tgid,
    uint sg_id,
    uint lane,
    threadgroup float* sS,
    threadgroup bfloat* sP,
    threadgroup float* sAlpha,
    threadgroup float* sInvL,
    threadgroup uint* sNeedRescale
) {
    constexpr uint BQ = 64u;
    constexpr uint BK = 32u;

    uint q0 = tgid.y * BQ;
    uint bh = tgid.z;
    if (q0 >= p.q_len || bh >= p.batch * p.num_heads) return;

    uint b = bh / p.num_heads;
    uint h = bh - b * p.num_heads;
    uint hd = p.head_dim;
    size_t inner_dim = size_t(p.num_heads) * size_t(hd);
    int q_rem = int(min(BQ, p.q_len - q0));

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgF32Tensor = metal::tensor<threadgroup float, dextents<int, 2>, tensor_inline>;
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc_qk = matmul2d_descriptor(
        int(BQ), int(BK), int(BD),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        int(BQ), int(BD), int(BK),
        false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> mm_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> mm_pv;

    auto tS = TgF32Tensor(sS, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});
    auto tP = TgBf16Tensor(sP, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});

    auto cO0 = mm_pv.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cO1 = mm_pv.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cO2 = mm_pv.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cO3 = mm_pv.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            cO0[i] = 0.0f;
            if (D_CHUNKS > 1u) cO1[i] = 0.0f;
            if (D_CHUNKS > 2u) cO2[i] = 0.0f;
            if (D_CHUNKS > 3u) cO3[i] = 0.0f;
        }
    }

    float m_row[16];
    float l_row[16];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 16u; ++r) {
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
    }

    size_t q_batch = size_t(b) * size_t(p.q_len) * inner_dim + size_t(h) * size_t(hd);
    size_t kv_batch = size_t(b) * size_t(p.k_len) * inner_dim + size_t(h) * size_t(hd);
    device bfloat* q_base = const_cast<device bfloat*>(q) + q_batch + size_t(q0) * inner_dim;
    device bfloat* k_head = const_cast<device bfloat*>(k) + kv_batch;
    device bfloat* v_head = const_cast<device bfloat*>(v) + kv_batch;

    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        int k_rem = int(min(BK, p.k_len - k0));
        auto cS = mm_qk.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] = 0.0f;
        }
        device bfloat* k_tile = k_head + size_t(k0) * inner_dim;
        #pragma clang loop unroll(full)
        for (uint dc = 0u; dc < D_CHUNKS; ++dc) {
            uint d0 = dc * BD;
            if (d0 < hd) {
                int d_rem = int(min(BD, hd - d0));
                auto tQ = DevBf16Tensor(q_base + d0, dextents<int, 2>(d_rem, q_rem), array<int, 2>{1, int(inner_dim)});
                auto tK = DevBf16Tensor(k_tile + d0, dextents<int, 2>(d_rem, k_rem), array<int, 2>{1, int(inner_dim)});
                mm_qk.run(tQ, tK, cS);
            }
        }
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint local_need = 0u;
        for (uint r = 0u; r < 16u; ++r) {
            uint row = sg_id * 16u + r;
            uint gq = q0 + row;
            if (gq < p.q_len) {
                bool valid = (lane < uint(k_rem));
                float sc = valid ? (sS[row * BK + lane] * p.scale) : -INFINITY;
                float tile_max = simd_max(sc);
                float pmax = m_row[r];
                float nmax = max(pmax, tile_max);
                float alpha = (pmax > -INFINITY && nmax > -INFINITY) ? exp(pmax - nmax) : 0.0f;
                float pv = (valid && nmax > -INFINITY) ? exp(sc - nmax) : 0.0f;
                sP[row * BK + lane] = bfloat(pv);
                l_row[r] = fma(l_row[r], alpha, simd_sum(pv));
                m_row[r] = nmax;
                if (lane == 0u) {
                    sAlpha[row] = alpha;
                    if (alpha < 1.0f) local_need = 1u;
                }
            } else {
                sP[row * BK + lane] = bfloat(0.0f);
                if (lane == 0u) sAlpha[row] = 1.0f;
            }
        }
        if (lane == 0u) sNeedRescale[sg_id] = local_need;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > 0u && ((sNeedRescale[0] | sNeedRescale[1] | sNeedRescale[2] | sNeedRescale[3]) != 0u)) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    uint row = uint(cO0.get_multidimensional_index(i)[1]);
                    float a = sAlpha[row];
                    cO0[i] *= a;
                    if (D_CHUNKS > 1u) cO1[i] *= a;
                    if (D_CHUNKS > 2u) cO2[i] *= a;
                    if (D_CHUNKS > 3u) cO3[i] *= a;
                }
            }
        }

        device bfloat* v_tile = v_head + size_t(k0) * inner_dim;
        {
            int d_rem = int(min(BD, hd));
            auto tV0 = DevBf16Tensor(v_tile, dextents<int, 2>(d_rem, k_rem), array<int, 2>{1, int(inner_dim)});
            mm_pv.run(tP, tV0, cO0);
        }
        if (D_CHUNKS > 1u && BD < hd) {
            int d_rem = int(min(BD, hd - BD));
            auto tV1 = DevBf16Tensor(v_tile + BD, dextents<int, 2>(d_rem, k_rem), array<int, 2>{1, int(inner_dim)});
            mm_pv.run(tP, tV1, cO1);
        }
        if (D_CHUNKS > 2u && 2u * BD < hd) {
            int d_rem = int(min(BD, hd - 2u * BD));
            auto tV2 = DevBf16Tensor(v_tile + 2u * BD, dextents<int, 2>(d_rem, k_rem), array<int, 2>{1, int(inner_dim)});
            mm_pv.run(tP, tV2, cO2);
        }
        if (D_CHUNKS > 3u && 3u * BD < hd) {
            int d_rem = int(min(BD, hd - 3u * BD));
            auto tV3 = DevBf16Tensor(v_tile + 3u * BD, dextents<int, 2>(d_rem, k_rem), array<int, 2>{1, int(inner_dim)});
            mm_pv.run(tP, tV3, cO3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        size_t stat_b = size_t(bh) * size_t(p.q_len);
        for (uint r = 0u; r < 16u; ++r) {
            uint row = sg_id * 16u + r;
            uint gq = q0 + row;
            sInvL[row] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
            if (gq < p.q_len) {
                lse_out[stat_b + size_t(gq)] = (l_row[r] > 0.0f) ? (m_row[r] + log(l_row[r])) : -INFINITY;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* o_base = out + q_batch + size_t(q0) * inner_dim;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto coord = cO0.get_multidimensional_index(i);
            uint row = uint(coord[1]);
            uint col = uint(coord[0]);
            if (q0 + row < p.q_len) {
                float inv = sInvL[row];
                size_t roff = size_t(row) * inner_dim;
                if (col < hd) o_base[roff + size_t(col)] = bfloat(cO0[i] * inv);
                if (D_CHUNKS > 1u && (BD + col) < hd) o_base[roff + size_t(BD + col)] = bfloat(cO1[i] * inv);
                if (D_CHUNKS > 2u && (2u * BD + col) < hd) o_base[roff + size_t(2u * BD + col)] = bfloat(cO2[i] * inv);
                if (D_CHUNKS > 3u && (3u * BD + col) < hd) o_base[roff + size_t(3u * BD + col)] = bfloat(cO3[i] * inv);
            }
        }
    }
}

kernel void vbf16_mha_sdpa_fa2_d32_lse(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device float* lse_out [[buffer(4)]],
    constant Vbf16SdpaParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sS[64u * 32u];
    threadgroup bfloat sP[64u * 32u];
    threadgroup float sAlpha[64u];
    threadgroup float sInvL[64u];
    threadgroup uint sNeedRescale[4u];
    vbf16_fa2_fwd_nax_impl<32u, 32u, 1u>(q, k, v, out, lse_out, p, tgid, sg_id, lane, sS, sP, sAlpha, sInvL, sNeedRescale);
}

kernel void vbf16_mha_sdpa_fa2_d64_lse(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device float* lse_out [[buffer(4)]],
    constant Vbf16SdpaParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sS[64u * 32u];
    threadgroup bfloat sP[64u * 32u];
    threadgroup float sAlpha[64u];
    threadgroup float sInvL[64u];
    threadgroup uint sNeedRescale[4u];
    vbf16_fa2_fwd_nax_impl<64u, 64u, 1u>(q, k, v, out, lse_out, p, tgid, sg_id, lane, sS, sP, sAlpha, sInvL, sNeedRescale);
}

kernel void vbf16_mha_sdpa_fa2_d128_lse(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device float* lse_out [[buffer(4)]],
    constant Vbf16SdpaParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sS[64u * 32u];
    threadgroup bfloat sP[64u * 32u];
    threadgroup float sAlpha[64u];
    threadgroup float sInvL[64u];
    threadgroup uint sNeedRescale[4u];
    vbf16_fa2_fwd_nax_impl<128u, 64u, 2u>(q, k, v, out, lse_out, p, tgid, sg_id, lane, sS, sP, sAlpha, sInvL, sNeedRescale);
}

kernel void vbf16_mha_sdpa_fa2_d256_lse(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device float* lse_out [[buffer(4)]],
    constant Vbf16SdpaParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sS[64u * 32u];
    threadgroup bfloat sP[64u * 32u];
    threadgroup float sAlpha[64u];
    threadgroup float sInvL[64u];
    threadgroup uint sNeedRescale[4u];
    vbf16_fa2_fwd_nax_impl<256u, 64u, 4u>(q, k, v, out, lse_out, p, tgid, sg_id, lane, sS, sP, sAlpha, sInvL, sNeedRescale);
}

// Single-pass Metal 4 NAX FlashAttention-2 Backward dQ + fused delta (reuses forward `lse_in`).
// Grid: `(1, ceil(q_len / BQ), batch * num_heads)`, Threadgroup: `(128, 1, 1)`.
template <uint MAX_D, uint BQ, uint BD, uint D_CHUNKS>
static inline void vbf16_fa2_bwd_dq_nax_impl(
    device const bfloat* q,
    device const bfloat* k,
    device const bfloat* v,
    device const bfloat* out,
    device const bfloat* dout,
    device const float* lse_in,
    device bfloat* dq,
    device float* delta_out,
    constant Vbf16SdpaParams& p,
    uint3 tgid,
    uint sg_id,
    uint lane,
    threadgroup float* sS,
    threadgroup float* sDP,
    threadgroup bfloat* sDS
) {
    constexpr uint BK = 32u;
    constexpr uint ROWS_PER_SG = BQ / 4u;

    uint q0 = tgid.y * BQ;
    uint bh = tgid.z;
    if (q0 >= p.q_len || bh >= p.batch * p.num_heads) return;

    uint b = bh / p.num_heads;
    uint h = bh - b * p.num_heads;
    uint hd = p.head_dim;
    size_t inner_dim = size_t(p.num_heads) * size_t(hd);
    int q_rem = int(min(BQ, p.q_len - q0));

    size_t q_batch = size_t(b) * size_t(p.q_len) * inner_dim + size_t(h) * size_t(hd);
    size_t kv_batch = size_t(b) * size_t(p.k_len) * inner_dim + size_t(h) * size_t(hd);
    size_t stat_base = size_t(bh) * size_t(p.q_len);

    device bfloat* q_base = const_cast<device bfloat*>(q) + q_batch + size_t(q0) * inner_dim;
    device bfloat* do_base = const_cast<device bfloat*>(dout) + q_batch + size_t(q0) * inner_dim;
    device const bfloat* o_base = out + q_batch + size_t(q0) * inner_dim;
    device bfloat* k_head = const_cast<device bfloat*>(k) + kv_batch;
    device bfloat* v_head = const_cast<device bfloat*>(v) + kv_batch;

    float delta_row[ROWS_PER_SG];
    float lse_row[ROWS_PER_SG];
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        uint row = sg_id * ROWS_PER_SG + r;
        uint gq = q0 + row;
        float d_dot = 0.0f;
        if (gq < p.q_len) {
            device const bfloat* do_ptr = do_base + size_t(row) * inner_dim;
            device const bfloat* o_ptr = o_base + size_t(row) * inner_dim;
            for (uint c = lane; c < hd; c += 32u) {
                d_dot = fma(float(do_ptr[c]), float(o_ptr[c]), d_dot);
            }
            lse_row[r] = lse_in[stat_base + size_t(gq)];
        } else {
            lse_row[r] = INFINITY;
        }
        delta_row[r] = simd_sum(d_dot);
        if (lane == 0u && gq < p.q_len) {
            delta_out[stat_base + size_t(gq)] = delta_row[r];
        }
    }

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgF32Tensor = metal::tensor<threadgroup float, dextents<int, 2>, tensor_inline>;
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc_qk = matmul2d_descriptor(
        int(BQ), int(BK), int(BD),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc_dsk = matmul2d_descriptor(
        int(BQ), int(BD), int(BK),
        false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> mm_qk;
    matmul2d<desc_dsk, execution_simdgroups<4>> mm_dsk;

    auto tS = TgF32Tensor(sS, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});
    auto tDP = TgF32Tensor(sDP, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});
    auto tDS = TgBf16Tensor(sDS, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});

    auto cDQ0 = mm_dsk.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cDQ1 = mm_dsk.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cDQ2 = mm_dsk.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cDQ3 = mm_dsk.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cDQ0.get_capacity(); ++i) {
        if (cDQ0.is_valid_element(i)) {
            cDQ0[i] = 0.0f;
            if (D_CHUNKS > 1u) cDQ1[i] = 0.0f;
            if (D_CHUNKS > 2u) cDQ2[i] = 0.0f;
            if (D_CHUNKS > 3u) cDQ3[i] = 0.0f;
        }
    }

    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        int k_rem = int(min(BK, p.k_len - k0));
        auto cS = mm_qk.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
        auto cDP = mm_qk.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                cS[i] = 0.0f;
                cDP[i] = 0.0f;
            }
        }
        device bfloat* k_tile = k_head + size_t(k0) * inner_dim;
        device bfloat* v_tile = v_head + size_t(k0) * inner_dim;
        #pragma clang loop unroll(full)
        for (uint dc = 0u; dc < D_CHUNKS; ++dc) {
            uint d0 = dc * BD;
            if (d0 < hd) {
                int d_rem = int(min(BD, hd - d0));
                auto tQ = DevBf16Tensor(q_base + d0, dextents<int, 2>(d_rem, q_rem), array<int, 2>{1, int(inner_dim)});
                auto tK = DevBf16Tensor(k_tile + d0, dextents<int, 2>(d_rem, k_rem), array<int, 2>{1, int(inner_dim)});
                auto tDO = DevBf16Tensor(do_base + d0, dextents<int, 2>(d_rem, q_rem), array<int, 2>{1, int(inner_dim)});
                auto tV = DevBf16Tensor(v_tile + d0, dextents<int, 2>(d_rem, k_rem), array<int, 2>{1, int(inner_dim)});
                mm_qk.run(tQ, tK, cS);
                mm_qk.run(tDO, tV, cDP);
            }
        }
        cS.store(tS);
        cDP.store(tDP);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            uint row = sg_id * ROWS_PER_SG + r;
            uint gq = q0 + row;
            float ds = 0.0f;
            if (gq < p.q_len && lane < uint(k_rem)) {
                float prob = exp(sS[row * BK + lane] * p.scale - lse_row[r]);
                ds = prob * (sDP[row * BK + lane] - delta_row[r]) * p.scale;
            }
            sDS[row * BK + lane] = bfloat(ds);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            int d_rem = int(min(BD, hd));
            auto tK0 = DevBf16Tensor(k_tile, dextents<int, 2>(d_rem, k_rem), array<int, 2>{1, int(inner_dim)});
            mm_dsk.run(tDS, tK0, cDQ0);
        }
        if (D_CHUNKS > 1u && BD < hd) {
            int d_rem = int(min(BD, hd - BD));
            auto tK1 = DevBf16Tensor(k_tile + BD, dextents<int, 2>(d_rem, k_rem), array<int, 2>{1, int(inner_dim)});
            mm_dsk.run(tDS, tK1, cDQ1);
        }
        if (D_CHUNKS > 2u && 2u * BD < hd) {
            int d_rem = int(min(BD, hd - 2u * BD));
            auto tK2 = DevBf16Tensor(k_tile + 2u * BD, dextents<int, 2>(d_rem, k_rem), array<int, 2>{1, int(inner_dim)});
            mm_dsk.run(tDS, tK2, cDQ2);
        }
        if (D_CHUNKS > 3u && 3u * BD < hd) {
            int d_rem = int(min(BD, hd - 3u * BD));
            auto tK3 = DevBf16Tensor(k_tile + 3u * BD, dextents<int, 2>(d_rem, k_rem), array<int, 2>{1, int(inner_dim)});
            mm_dsk.run(tDS, tK3, cDQ3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device bfloat* dq_base = dq + q_batch + size_t(q0) * inner_dim;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cDQ0.get_capacity(); ++i) {
        if (cDQ0.is_valid_element(i)) {
            auto coord = cDQ0.get_multidimensional_index(i);
            uint row = uint(coord[1]);
            uint col = uint(coord[0]);
            if (q0 + row < p.q_len) {
                size_t roff = size_t(row) * inner_dim;
                if (col < hd) dq_base[roff + size_t(col)] = bfloat(cDQ0[i]);
                if (D_CHUNKS > 1u && (BD + col) < hd) dq_base[roff + size_t(BD + col)] = bfloat(cDQ1[i]);
                if (D_CHUNKS > 2u && (2u * BD + col) < hd) dq_base[roff + size_t(2u * BD + col)] = bfloat(cDQ2[i]);
                if (D_CHUNKS > 3u && (3u * BD + col) < hd) dq_base[roff + size_t(3u * BD + col)] = bfloat(cDQ3[i]);
            }
        }
    }
}

kernel void vbf16_mha_sdpa_bwd_dq_d32(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* out [[buffer(3)]],
    device const bfloat* dout [[buffer(4)]],
    device const float* lse_in [[buffer(5)]],
    device bfloat* dq [[buffer(6)]],
    device float* delta_out [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sS[64u * 32u];
    threadgroup float sDP[64u * 32u];
    threadgroup bfloat sDS[64u * 32u];
    vbf16_fa2_bwd_dq_nax_impl<32u, 64u, 32u, 1u>(q, k, v, out, dout, lse_in, dq, delta_out, p, tgid, sg_id, lane, sS, sDP, sDS);
}

kernel void vbf16_mha_sdpa_bwd_dq_d64(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* out [[buffer(3)]],
    device const bfloat* dout [[buffer(4)]],
    device const float* lse_in [[buffer(5)]],
    device bfloat* dq [[buffer(6)]],
    device float* delta_out [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sS[64u * 32u];
    threadgroup float sDP[64u * 32u];
    threadgroup bfloat sDS[64u * 32u];
    vbf16_fa2_bwd_dq_nax_impl<64u, 64u, 64u, 1u>(q, k, v, out, dout, lse_in, dq, delta_out, p, tgid, sg_id, lane, sS, sDP, sDS);
}

kernel void vbf16_mha_sdpa_bwd_dq_d128(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* out [[buffer(3)]],
    device const bfloat* dout [[buffer(4)]],
    device const float* lse_in [[buffer(5)]],
    device bfloat* dq [[buffer(6)]],
    device float* delta_out [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sS[64u * 32u];
    threadgroup float sDP[64u * 32u];
    threadgroup bfloat sDS[64u * 32u];
    vbf16_fa2_bwd_dq_nax_impl<128u, 64u, 64u, 2u>(q, k, v, out, dout, lse_in, dq, delta_out, p, tgid, sg_id, lane, sS, sDP, sDS);
}

kernel void vbf16_mha_sdpa_bwd_dq_d256(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* out [[buffer(3)]],
    device const bfloat* dout [[buffer(4)]],
    device const float* lse_in [[buffer(5)]],
    device bfloat* dq [[buffer(6)]],
    device float* delta_out [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sS[32u * 32u];
    threadgroup float sDP[32u * 32u];
    threadgroup bfloat sDS[32u * 32u];
    vbf16_fa2_bwd_dq_nax_impl<256u, 32u, 64u, 4u>(q, k, v, out, dout, lse_in, dq, delta_out, p, tgid, sg_id, lane, sS, sDP, sDS);
}

// Metal 4 NAX FlashAttention-2 Backward dK/dV (+ optional Split-Q into FP32 scratch).
// Grid: `(split_q, ceil(k_len / 32), batch * num_heads)`, Threadgroup: `(128, 1, 1)`.
template <uint MAX_D, uint BD, uint D_CHUNKS, bool SPLIT_Q>
static inline void vbf16_fa2_bwd_dkv_nax_impl(
    device const bfloat* q,
    device const bfloat* k,
    device const bfloat* v,
    device const bfloat* dout,
    device const float* lse,
    device const float* delta,
    device bfloat* dk_bf16,
    device bfloat* dv_bf16,
    device atomic_uint* dk_f32,
    device atomic_uint* dv_f32,
    constant Vbf16SdpaParams& p,
    uint3 tgid,
    uint sg_id,
    uint lane,
    uint split_count,
    threadgroup float* sST,
    threadgroup float* sDPT,
    threadgroup bfloat* sPT,
    threadgroup bfloat* sDST
) {
    constexpr uint BK = 32u;
    constexpr uint BQ = 64u;

    uint split_id = SPLIT_Q ? tgid.x : 0u;
    uint k0 = tgid.y * BK;
    uint bh = tgid.z;
    if (k0 >= p.k_len || bh >= p.batch * p.num_heads) return;

    uint q_chunk = SPLIT_Q ? (((p.q_len + split_count - 1u) / split_count + BQ - 1u) / BQ * BQ) : p.q_len;
    uint q_begin = SPLIT_Q ? (split_id * q_chunk) : 0u;
    uint q_end = SPLIT_Q ? min(q_begin + q_chunk, p.q_len) : p.q_len;
    if (q_begin >= q_end) return;

    uint b = bh / p.num_heads;
    uint h = bh - b * p.num_heads;
    uint hd = p.head_dim;
    size_t inner_dim = size_t(p.num_heads) * size_t(hd);
    int k_rem = int(min(BK, p.k_len - k0));

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgF32Tensor = metal::tensor<threadgroup float, dextents<int, 2>, tensor_inline>;
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    constexpr auto desc_kq = matmul2d_descriptor(
        int(BK), int(BQ), int(BD),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc_acc = matmul2d_descriptor(
        int(BK), int(BD), int(BQ),
        false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_kq, execution_simdgroups<4>> mm_kq;
    matmul2d<desc_acc, execution_simdgroups<4>> mm_acc;

    auto tST = TgF32Tensor(sST, dextents<int, 2>(int(BQ), int(BK)), array<int, 2>{1, int(BQ)});
    auto tDPT = TgF32Tensor(sDPT, dextents<int, 2>(int(BQ), int(BK)), array<int, 2>{1, int(BQ)});
    auto tPT = TgBf16Tensor(sPT, dextents<int, 2>(int(BQ), int(BK)), array<int, 2>{1, int(BQ)});
    auto tDST = TgBf16Tensor(sDST, dextents<int, 2>(int(BQ), int(BK)), array<int, 2>{1, int(BQ)});

    auto cDK0 = mm_acc.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cDK1 = mm_acc.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cDK2 = mm_acc.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cDK3 = mm_acc.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cDV0 = mm_acc.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cDV1 = mm_acc.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cDV2 = mm_acc.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cDV3 = mm_acc.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cDK0.get_capacity(); ++i) {
        if (cDK0.is_valid_element(i)) {
            cDK0[i] = 0.0f; cDV0[i] = 0.0f;
            if (D_CHUNKS > 1u) { cDK1[i] = 0.0f; cDV1[i] = 0.0f; }
            if (D_CHUNKS > 2u) { cDK2[i] = 0.0f; cDV2[i] = 0.0f; }
            if (D_CHUNKS > 3u) { cDK3[i] = 0.0f; cDV3[i] = 0.0f; }
        }
    }

    size_t q_batch = size_t(b) * size_t(p.q_len) * inner_dim + size_t(h) * size_t(hd);
    size_t kv_batch = size_t(b) * size_t(p.k_len) * inner_dim + size_t(h) * size_t(hd);
    size_t stat_base = size_t(bh) * size_t(p.q_len);

    device bfloat* q_head = const_cast<device bfloat*>(q) + q_batch;
    device bfloat* do_head = const_cast<device bfloat*>(dout) + q_batch;
    device bfloat* k_base = const_cast<device bfloat*>(k) + kv_batch + size_t(k0) * inner_dim;
    device bfloat* v_base = const_cast<device bfloat*>(v) + kv_batch + size_t(k0) * inner_dim;

    for (uint q0 = q_begin; q0 < q_end; q0 += BQ) {
        int q_rem = int(min(BQ, q_end - q0));
        auto cST = mm_kq.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
        auto cDPT = mm_kq.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cST.get_capacity(); ++i) {
            if (cST.is_valid_element(i)) {
                cST[i] = 0.0f;
                cDPT[i] = 0.0f;
            }
        }
        device bfloat* q_tile = q_head + size_t(q0) * inner_dim;
        device bfloat* do_tile = do_head + size_t(q0) * inner_dim;
        #pragma clang loop unroll(full)
        for (uint dc = 0u; dc < D_CHUNKS; ++dc) {
            uint d0 = dc * BD;
            if (d0 < hd) {
                int d_rem = int(min(BD, hd - d0));
                auto tK = DevBf16Tensor(k_base + d0, dextents<int, 2>(d_rem, k_rem), array<int, 2>{1, int(inner_dim)});
                auto tQ = DevBf16Tensor(q_tile + d0, dextents<int, 2>(d_rem, q_rem), array<int, 2>{1, int(inner_dim)});
                auto tV = DevBf16Tensor(v_base + d0, dextents<int, 2>(d_rem, k_rem), array<int, 2>{1, int(inner_dim)});
                auto tDO = DevBf16Tensor(do_tile + d0, dextents<int, 2>(d_rem, q_rem), array<int, 2>{1, int(inner_dim)});
                mm_kq.run(tK, tQ, cST);
                mm_kq.run(tV, tDO, cDPT);
            }
        }
        cST.store(tST);
        cDPT.store(tDPT);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gq0 = q0 + lane;
        uint gq1 = q0 + 32u + lane;
        float lse0 = (gq0 < q_end) ? lse[stat_base + size_t(gq0)] : 0.0f;
        float del0 = (gq0 < q_end) ? delta[stat_base + size_t(gq0)] : 0.0f;
        float lse1 = (gq1 < q_end) ? lse[stat_base + size_t(gq1)] : 0.0f;
        float del1 = (gq1 < q_end) ? delta[stat_base + size_t(gq1)] : 0.0f;

        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_id * 8u + r;
            uint gk = k0 + row;
            float p0 = 0.0f, ds0 = 0.0f;
            float p1 = 0.0f, ds1 = 0.0f;
            if (gk < p.k_len && gq0 < q_end) {
                p0 = exp(sST[row * BQ + lane] * p.scale - lse0);
                ds0 = p0 * (sDPT[row * BQ + lane] - del0) * p.scale;
            }
            if (gk < p.k_len && gq1 < q_end) {
                p1 = exp(sST[row * BQ + 32u + lane] * p.scale - lse1);
                ds1 = p1 * (sDPT[row * BQ + 32u + lane] - del1) * p.scale;
            }
            sPT[row * BQ + lane] = bfloat(p0);
            sPT[row * BQ + 32u + lane] = bfloat(p1);
            sDST[row * BQ + lane] = bfloat(ds0);
            sDST[row * BQ + 32u + lane] = bfloat(ds1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            int d_rem = int(min(BD, hd));
            auto tQ0 = DevBf16Tensor(q_tile, dextents<int, 2>(d_rem, q_rem), array<int, 2>{1, int(inner_dim)});
            auto tDO0 = DevBf16Tensor(do_tile, dextents<int, 2>(d_rem, q_rem), array<int, 2>{1, int(inner_dim)});
            mm_acc.run(tDST, tQ0, cDK0);
            mm_acc.run(tPT, tDO0, cDV0);
        }
        if (D_CHUNKS > 1u && BD < hd) {
            int d_rem = int(min(BD, hd - BD));
            auto tQ1 = DevBf16Tensor(q_tile + BD, dextents<int, 2>(d_rem, q_rem), array<int, 2>{1, int(inner_dim)});
            auto tDO1 = DevBf16Tensor(do_tile + BD, dextents<int, 2>(d_rem, q_rem), array<int, 2>{1, int(inner_dim)});
            mm_acc.run(tDST, tQ1, cDK1);
            mm_acc.run(tPT, tDO1, cDV1);
        }
        if (D_CHUNKS > 2u && 2u * BD < hd) {
            int d_rem = int(min(BD, hd - 2u * BD));
            auto tQ2 = DevBf16Tensor(q_tile + 2u * BD, dextents<int, 2>(d_rem, q_rem), array<int, 2>{1, int(inner_dim)});
            auto tDO2 = DevBf16Tensor(do_tile + 2u * BD, dextents<int, 2>(d_rem, q_rem), array<int, 2>{1, int(inner_dim)});
            mm_acc.run(tDST, tQ2, cDK2);
            mm_acc.run(tPT, tDO2, cDV2);
        }
        if (D_CHUNKS > 3u && 3u * BD < hd) {
            int d_rem = int(min(BD, hd - 3u * BD));
            auto tQ3 = DevBf16Tensor(q_tile + 3u * BD, dextents<int, 2>(d_rem, q_rem), array<int, 2>{1, int(inner_dim)});
            auto tDO3 = DevBf16Tensor(do_tile + 3u * BD, dextents<int, 2>(d_rem, q_rem), array<int, 2>{1, int(inner_dim)});
            mm_acc.run(tDST, tQ3, cDK3);
            mm_acc.run(tPT, tDO3, cDV3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (SPLIT_Q) {
        device atomic_uint* dkb = dk_f32 + kv_batch + size_t(k0) * inner_dim;
        device atomic_uint* dvb = dv_f32 + kv_batch + size_t(k0) * inner_dim;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cDK0.get_capacity(); ++i) {
            if (cDK0.is_valid_element(i)) {
                auto coord = cDK0.get_multidimensional_index(i);
                uint row = uint(coord[1]);
                uint col = uint(coord[0]);
                if (k0 + row < p.k_len) {
                    size_t roff = size_t(row) * inner_dim;
                    if (col < hd) {
                        vbf16_atomic_add_f32(dkb + roff + size_t(col), cDK0[i]);
                        vbf16_atomic_add_f32(dvb + roff + size_t(col), cDV0[i]);
                    }
                    if (D_CHUNKS > 1u && (BD + col) < hd) {
                        vbf16_atomic_add_f32(dkb + roff + size_t(BD + col), cDK1[i]);
                        vbf16_atomic_add_f32(dvb + roff + size_t(BD + col), cDV1[i]);
                    }
                    if (D_CHUNKS > 2u && (2u * BD + col) < hd) {
                        vbf16_atomic_add_f32(dkb + roff + size_t(2u * BD + col), cDK2[i]);
                        vbf16_atomic_add_f32(dvb + roff + size_t(2u * BD + col), cDV2[i]);
                    }
                    if (D_CHUNKS > 3u && (3u * BD + col) < hd) {
                        vbf16_atomic_add_f32(dkb + roff + size_t(3u * BD + col), cDK3[i]);
                        vbf16_atomic_add_f32(dvb + roff + size_t(3u * BD + col), cDV3[i]);
                    }
                }
            }
        }
    } else {
        device bfloat* dkb = dk_bf16 + kv_batch + size_t(k0) * inner_dim;
        device bfloat* dvb = dv_bf16 + kv_batch + size_t(k0) * inner_dim;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cDK0.get_capacity(); ++i) {
            if (cDK0.is_valid_element(i)) {
                auto coord = cDK0.get_multidimensional_index(i);
                uint row = uint(coord[1]);
                uint col = uint(coord[0]);
                if (k0 + row < p.k_len) {
                    size_t roff = size_t(row) * inner_dim;
                    if (col < hd) {
                        dkb[roff + size_t(col)] = bfloat(cDK0[i]);
                        dvb[roff + size_t(col)] = bfloat(cDV0[i]);
                    }
                    if (D_CHUNKS > 1u && (BD + col) < hd) {
                        dkb[roff + size_t(BD + col)] = bfloat(cDK1[i]);
                        dvb[roff + size_t(BD + col)] = bfloat(cDV1[i]);
                    }
                    if (D_CHUNKS > 2u && (2u * BD + col) < hd) {
                        dkb[roff + size_t(2u * BD + col)] = bfloat(cDK2[i]);
                        dvb[roff + size_t(2u * BD + col)] = bfloat(cDV2[i]);
                    }
                    if (D_CHUNKS > 3u && (3u * BD + col) < hd) {
                        dkb[roff + size_t(3u * BD + col)] = bfloat(cDK3[i]);
                        dvb[roff + size_t(3u * BD + col)] = bfloat(cDV3[i]);
                    }
                }
            }
        }
    }
}

kernel void vbf16_mha_sdpa_bwd_dkv_d32(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device bfloat* dk [[buffer(6)]],
    device bfloat* dv [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sST[32u * 64u];
    threadgroup float sDPT[32u * 64u];
    threadgroup bfloat sPT[32u * 64u];
    threadgroup bfloat sDST[32u * 64u];
    vbf16_fa2_bwd_dkv_nax_impl<32u, 32u, 1u, false>(
        q, k, v, dout, lse, delta, dk, dv, nullptr, nullptr, p, tgid, sg_id, lane, 1u,
        sST, sDPT, sPT, sDST
    );
}

kernel void vbf16_mha_sdpa_bwd_dkv_d64(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device bfloat* dk [[buffer(6)]],
    device bfloat* dv [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sST[32u * 64u];
    threadgroup float sDPT[32u * 64u];
    threadgroup bfloat sPT[32u * 64u];
    threadgroup bfloat sDST[32u * 64u];
    vbf16_fa2_bwd_dkv_nax_impl<64u, 64u, 1u, false>(
        q, k, v, dout, lse, delta, dk, dv, nullptr, nullptr, p, tgid, sg_id, lane, 1u,
        sST, sDPT, sPT, sDST
    );
}

kernel void vbf16_mha_sdpa_bwd_dkv_d128(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device bfloat* dk [[buffer(6)]],
    device bfloat* dv [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sST[32u * 64u];
    threadgroup float sDPT[32u * 64u];
    threadgroup bfloat sPT[32u * 64u];
    threadgroup bfloat sDST[32u * 64u];
    vbf16_fa2_bwd_dkv_nax_impl<128u, 64u, 2u, false>(
        q, k, v, dout, lse, delta, dk, dv, nullptr, nullptr, p, tgid, sg_id, lane, 1u,
        sST, sDPT, sPT, sDST
    );
}

kernel void vbf16_mha_sdpa_bwd_dkv_d128_splitq(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device atomic_uint* dk_f32 [[buffer(6)]],
    device atomic_uint* dv_f32 [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    constant uint& split_count [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sST[32u * 64u];
    threadgroup float sDPT[32u * 64u];
    threadgroup bfloat sPT[32u * 64u];
    threadgroup bfloat sDST[32u * 64u];
    vbf16_fa2_bwd_dkv_nax_impl<128u, 64u, 2u, true>(
        q, k, v, dout, lse, delta, nullptr, nullptr, dk_f32, dv_f32, p, tgid, sg_id, lane, split_count,
        sST, sDPT, sPT, sDST
    );
}

kernel void vbf16_mha_sdpa_bwd_dkv_d256(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device bfloat* dk [[buffer(6)]],
    device bfloat* dv [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sST[32u * 64u];
    threadgroup float sDPT[32u * 64u];
    threadgroup bfloat sPT[32u * 64u];
    threadgroup bfloat sDST[32u * 64u];
    vbf16_fa2_bwd_dkv_nax_impl<256u, 64u, 4u, false>(
        q, k, v, dout, lse, delta, dk, dv, nullptr, nullptr, p, tgid, sg_id, lane, 1u,
        sST, sDPT, sPT, sDST
    );
}

kernel void vbf16_mha_sdpa_bwd_dkv_d256_splitq(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device atomic_uint* dk_f32 [[buffer(6)]],
    device atomic_uint* dv_f32 [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    constant uint& split_count [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sST[32u * 64u];
    threadgroup float sDPT[32u * 64u];
    threadgroup bfloat sPT[32u * 64u];
    threadgroup bfloat sDST[32u * 64u];
    vbf16_fa2_bwd_dkv_nax_impl<256u, 64u, 4u, true>(
        q, k, v, dout, lse, delta, nullptr, nullptr, dk_f32, dv_f32, p, tgid, sg_id, lane, split_count,
        sST, sDPT, sPT, sDST
    );
}

#elif defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
// Metal 3.1/3.2 `simdgroup_bfloat8x8` FlashAttention-2 (`d32/d64/d128/d256`) for M2–M4 GPUs.
// Matches the exact same dispatch grid `(1, ceil(q_len/64), bh)` / `(split_q, ceil(k_len/32), bh)`
// and `TG = (128, 1, 1)` as Metal 4 NAX!

template <uint MAX_D, uint BQ_SUB, uint BK>
static inline void vbf16_fa2_fwd_m3_impl(
    device const bfloat* q,
    device const bfloat* k,
    device const bfloat* v,
    device bfloat* out,
    device float* lse_out,
    constant Vbf16SdpaParams& p,
    uint3 tgid,
    uint sg_id,
    uint lane,
    threadgroup bfloat* sQ,
    threadgroup bfloat* sKV,
    threadgroup float* sS,
    threadgroup bfloat* sP
) {
    constexpr uint BQ_OUTER = 64u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint P_PAD = BK + 8u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint K_TILES = BK / 8u;

    uint q_tile_base = tgid.y * BQ_OUTER;
    uint bh = tgid.z;
    if (q_tile_base >= p.q_len || bh >= p.batch * p.num_heads) return;

    uint tid = sg_id * 32u + lane;
    uint b = bh / p.num_heads;
    uint h = bh - b * p.num_heads;
    uint hd = p.head_dim;
    ulong inner_dim = ulong(p.num_heads) * ulong(hd);
    ulong q_batch = ulong(b) * ulong(p.q_len) * inner_dim + ulong(h) * ulong(hd);
    ulong kv_batch = ulong(b) * ulong(p.k_len) * inner_dim + ulong(h) * ulong(hd);
    ulong stat_b = ulong(bh) * ulong(p.q_len);

    constexpr uint SG_ROWS = BQ_SUB / 4u; // 16 for BQ_SUB=64, 8 for BQ_SUB=32
    constexpr uint M_TILES = SG_ROWS / 8u;
    uint sg_q0 = sg_id * SG_ROWS;

    for (uint q_sub = 0u; q_sub < BQ_OUTER; q_sub += BQ_SUB) {
        uint q0 = q_tile_base + q_sub;
        if (q0 >= p.q_len) break;

        for (uint idx = tid; idx < BQ_SUB * MAX_D; idx += 128u) {
            uint r = idx / MAX_D;
            uint d = idx - r * MAX_D;
            uint gq = q0 + r;
            sQ[r * D_PAD + d] = (gq < p.q_len && d < hd)
                ? q[q_batch + ulong(gq) * inner_dim + ulong(d)] : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_row[SG_ROWS];
        float l_row[SG_ROWS];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < SG_ROWS; ++r) {
            m_row[r] = -INFINITY;
            l_row[r] = 0.0f;
        }
        simdgroup_float8x8 o_acc[M_TILES][D_TILES];
        #pragma clang loop unroll(full)
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            #pragma clang loop unroll(full)
            for (uint di = 0u; di < D_TILES; ++di) {
                o_acc[mi][di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
            uint k_rem = min(BK, p.k_len - k0);
            for (uint idx = tid; idx < BK * MAX_D; idx += 128u) {
                uint r = idx / MAX_D;
                uint d = idx - r * MAX_D;
                sKV[r * D_PAD + d] = (r < k_rem && d < hd)
                    ? k[kv_batch + ulong(k0 + r) * inner_dim + ulong(d)] : bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                simdgroup_float8x8 s_acc[K_TILES];
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < K_TILES; ++ki) {
                    s_acc[ki] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
                for (uint di = 0u; di < D_TILES; ++di) {
                    simdgroup_bfloat8x8 qm;
                    simdgroup_load(qm, sQ + (sg_q0 + mi * 8u) * D_PAD + di * 8u, D_PAD);
                    #pragma clang loop unroll(full)
                    for (uint ki = 0u; ki < K_TILES; ++ki) {
                        simdgroup_bfloat8x8 km;
                        simdgroup_load(km, sKV + ki * 8u * D_PAD + di * 8u, D_PAD, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s_acc[ki], qm, km, s_acc[ki]);
                    }
                }
                #pragma clang loop unroll(full)
                for (uint ki = 0u; ki < K_TILES; ++ki) {
                    simdgroup_store(s_acc[ki], sS + (sg_q0 + mi * 8u) * BK + ki * 8u, BK);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float alpha_r[SG_ROWS];
            bool any_scale = false;
            for (uint r = 0u; r < SG_ROWS; ++r) {
                uint row = sg_q0 + r;
                uint gq = q0 + row;
                bool valid = (gq < p.q_len) && (lane < k_rem);
                float sc = valid ? (sS[row * BK + lane] * p.scale) : -INFINITY;
                float tmax = simd_max(sc);
                float pmax = m_row[r];
                float nmax = max(pmax, tmax);
                float a = (pmax > -INFINITY && nmax > -INFINITY) ? exp(pmax - nmax) : 0.0f;
                float pv = (valid && nmax > -INFINITY) ? exp(sc - nmax) : 0.0f;
                if (lane < BK) sP[row * P_PAD + lane] = bfloat(pv);
                l_row[r] = fma(l_row[r], a, simd_sum(pv));
                m_row[r] = nmax;
                alpha_r[r] = a;
                if (k0 > 0u && a < 1.0f) any_scale = true;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Load V into sKV
            for (uint idx = tid; idx < BK * MAX_D; idx += 128u) {
                uint r = idx / MAX_D;
                uint d = idx - r * MAX_D;
                sKV[r * D_PAD + d] = (r < k_rem && d < hd)
                    ? v[kv_batch + ulong(k0 + r) * inner_dim + ulong(d)] : bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (any_scale) {
                #pragma clang loop unroll(full)
                for (uint mi = 0u; mi < M_TILES; ++mi) {
                    for (uint di = 0u; di < D_TILES; ++di) {
                        simdgroup_store(o_acc[mi][di], sS + (sg_q0 + mi * 8u) * BK, BK);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint e = lane; e < 64u; e += 32u) {
                            uint lr = e >> 3;
                            uint lc = e & 7u;
                            sS[(sg_q0 + mi * 8u + lr) * BK + lc] *= alpha_r[mi * 8u + lr];
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        simdgroup_load(o_acc[mi][di], sS + (sg_q0 + mi * 8u) * BK, BK);
                    }
                }
            }

            #pragma clang loop unroll(full)
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                for (uint ki = 0u; ki < K_TILES; ++ki) {
                    simdgroup_bfloat8x8 pm;
                    simdgroup_load(pm, sP + (sg_q0 + mi * 8u) * P_PAD + ki * 8u, P_PAD);
                    for (uint di = 0u; di < D_TILES; ++di) {
                        simdgroup_bfloat8x8 vm;
                        simdgroup_load(vm, sKV + ki * 8u * D_PAD + di * 8u, D_PAD);
                        simdgroup_multiply_accumulate(o_acc[mi][di], pm, vm, o_acc[mi][di]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0u) {
            for (uint r = 0u; r < SG_ROWS; ++r) {
                uint gq = q0 + sg_q0 + r;
                if (gq < p.q_len) {
                    lse_out[stat_b + ulong(gq)] = (l_row[r] > 0.0f) ? (m_row[r] + log(l_row[r])) : -INFINITY;
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            for (uint di = 0u; di < D_TILES; ++di) {
                simdgroup_store(o_acc[mi][di], sS + (sg_q0 + mi * 8u) * BK, BK);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = lane; e < 64u; e += 32u) {
                    uint lr = e >> 3;
                    uint lc = e & 7u;
                    uint gq = q0 + sg_q0 + mi * 8u + lr;
                    uint gd = di * 8u + lc;
                    if (gq < p.q_len && gd < hd) {
                        float inv = (l_row[mi * 8u + lr] > 0.0f) ? (1.0f / l_row[mi * 8u + lr]) : 0.0f;
                        out[q_batch + ulong(gq) * inner_dim + ulong(gd)] =
                            bfloat(sS[(sg_q0 + mi * 8u + lr) * BK + lc] * inv);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void vbf16_mha_sdpa_fa2_d32_lse(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device float* lse_out [[buffer(4)]],
    constant Vbf16SdpaParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sQ[64u * 40u];
    threadgroup bfloat sKV[32u * 40u];
    threadgroup float sS[64u * 32u];
    threadgroup bfloat sP[64u * 40u];
    vbf16_fa2_fwd_m3_impl<32u, 64u, 32u>(q, k, v, out, lse_out, p, tgid, sg_id, lane, sQ, sKV, sS, sP);
}

kernel void vbf16_mha_sdpa_fa2_d64_lse(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device float* lse_out [[buffer(4)]],
    constant Vbf16SdpaParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sQ[64u * 72u];
    threadgroup bfloat sKV[32u * 72u];
    threadgroup float sS[64u * 32u];
    threadgroup bfloat sP[64u * 40u];
    vbf16_fa2_fwd_m3_impl<64u, 64u, 32u>(q, k, v, out, lse_out, p, tgid, sg_id, lane, sQ, sKV, sS, sP);
}

kernel void vbf16_mha_sdpa_fa2_d128_lse(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device float* lse_out [[buffer(4)]],
    constant Vbf16SdpaParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sQ[64u * 136u];
    threadgroup bfloat sKV[16u * 136u];
    threadgroup float sS[64u * 16u];
    threadgroup bfloat sP[64u * 24u];
    vbf16_fa2_fwd_m3_impl<128u, 64u, 16u>(q, k, v, out, lse_out, p, tgid, sg_id, lane, sQ, sKV, sS, sP);
}

kernel void vbf16_mha_sdpa_fa2_d256_lse(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device float* lse_out [[buffer(4)]],
    constant Vbf16SdpaParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sQ[32u * 264u];
    threadgroup bfloat sKV[16u * 264u];
    threadgroup float sS[32u * 16u];
    threadgroup bfloat sP[32u * 24u];
    vbf16_fa2_fwd_m3_impl<256u, 32u, 16u>(q, k, v, out, lse_out, p, tgid, sg_id, lane, sQ, sKV, sS, sP);
}

// Metal 3 `simdgroup_bfloat8x8` FlashAttention-2 Backward dQ (`BQ_OUTER in {64, 32}`, `TG=128`).
template <uint MAX_D, uint BQ_OUTER, uint BQ_SUB>
static inline void vbf16_fa2_bwd_dq_m3_impl(
    device const bfloat* q,
    device const bfloat* k,
    device const bfloat* v,
    device const bfloat* out,
    device const bfloat* dout,
    device const float* lse_in,
    device bfloat* dq,
    device float* delta_out,
    constant Vbf16SdpaParams& p,
    uint3 tgid,
    uint sg_id,
    uint lane,
    threadgroup bfloat* sQ,
    threadgroup bfloat* sDO,
    threadgroup bfloat* sKV,
    threadgroup float* sS,
    threadgroup float* sDP,
    threadgroup bfloat* sDS
) {
    constexpr uint BK = 16u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint P_PAD = BK + 8u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint SG_ROWS = BQ_SUB / 4u;
    constexpr uint M_TILES = SG_ROWS / 8u;

    uint q_tile_base = tgid.y * BQ_OUTER;
    uint bh = tgid.z;
    if (q_tile_base >= p.q_len || bh >= p.batch * p.num_heads) return;

    uint tid = sg_id * 32u + lane;
    uint b = bh / p.num_heads;
    uint h = bh - b * p.num_heads;
    uint hd = p.head_dim;
    ulong inner_dim = ulong(p.num_heads) * ulong(hd);
    ulong q_batch = ulong(b) * ulong(p.q_len) * inner_dim + ulong(h) * ulong(hd);
    ulong kv_batch = ulong(b) * ulong(p.k_len) * inner_dim + ulong(h) * ulong(hd);
    ulong stat_b = ulong(bh) * ulong(p.q_len);

    uint sg_q0 = sg_id * SG_ROWS;

    for (uint q_sub = 0u; q_sub < BQ_OUTER; q_sub += BQ_SUB) {
        uint q0 = q_tile_base + q_sub;
        if (q0 >= p.q_len) break;

        for (uint idx = tid; idx < BQ_SUB * MAX_D; idx += 128u) {
            uint r = idx / MAX_D;
            uint d = idx - r * MAX_D;
            uint gq = q0 + r;
            bool ok = (gq < p.q_len && d < hd);
            ulong off = q_batch + ulong(gq) * inner_dim + ulong(d);
            sQ[r * D_PAD + d] = ok ? q[off] : bfloat(0.0f);
            sDO[r * D_PAD + d] = ok ? dout[off] : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float del_r[SG_ROWS];
        float lse_r[SG_ROWS];
        for (uint r = 0u; r < SG_ROWS; ++r) {
            uint row = sg_q0 + r;
            uint gq = q0 + row;
            float acc = 0.0f;
            if (gq < p.q_len) {
                ulong off = q_batch + ulong(gq) * inner_dim;
                for (uint d = lane; d < hd; d += 32u) {
                    acc = fma(float(sDO[row * D_PAD + d]), float(out[off + ulong(d)]), acc);
                }
                lse_r[r] = lse_in[stat_b + ulong(gq)];
            } else {
                lse_r[r] = INFINITY;
            }
            del_r[r] = simd_sum(acc);
            if (lane == 0u && gq < p.q_len) {
                delta_out[stat_b + ulong(gq)] = del_r[r];
            }
        }

        simdgroup_float8x8 dq_acc[M_TILES][D_TILES];
        #pragma clang loop unroll(full)
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            for (uint di = 0u; di < D_TILES; ++di) {
                dq_acc[mi][di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
            uint k_rem = min(BK, p.k_len - k0);
            // 1. Load V -> dP = dO @ V^T
            for (uint idx = tid; idx < BK * MAX_D; idx += 128u) {
                uint r = idx / MAX_D;
                uint d = idx - r * MAX_D;
                sKV[r * D_PAD + d] = (r < k_rem && d < hd)
                    ? v[kv_batch + ulong(k0 + r) * inner_dim + ulong(d)] : bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                simdgroup_float8x8 dp0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 dp1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint di = 0u; di < D_TILES; ++di) {
                    simdgroup_bfloat8x8 dm, v0, v1;
                    simdgroup_load(dm, sDO + (sg_q0 + mi * 8u) * D_PAD + di * 8u, D_PAD);
                    simdgroup_load(v0, sKV + di * 8u, D_PAD, ulong2(0, 0), true);
                    simdgroup_load(v1, sKV + 8u * D_PAD + di * 8u, D_PAD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(dp0, dm, v0, dp0);
                    simdgroup_multiply_accumulate(dp1, dm, v1, dp1);
                }
                simdgroup_store(dp0, sDP + (sg_q0 + mi * 8u) * BK, BK);
                simdgroup_store(dp1, sDP + (sg_q0 + mi * 8u) * BK + 8u, BK);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Load K -> S = Q @ K^T, compute dS, accumulate dQ += dS @ K
            for (uint idx = tid; idx < BK * MAX_D; idx += 128u) {
                uint r = idx / MAX_D;
                uint d = idx - r * MAX_D;
                sKV[r * D_PAD + d] = (r < k_rem && d < hd)
                    ? k[kv_batch + ulong(k0 + r) * inner_dim + ulong(d)] : bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint di = 0u; di < D_TILES; ++di) {
                    simdgroup_bfloat8x8 qm, k0m, k1m;
                    simdgroup_load(qm, sQ + (sg_q0 + mi * 8u) * D_PAD + di * 8u, D_PAD);
                    simdgroup_load(k0m, sKV + di * 8u, D_PAD, ulong2(0, 0), true);
                    simdgroup_load(k1m, sKV + 8u * D_PAD + di * 8u, D_PAD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s0, qm, k0m, s0);
                    simdgroup_multiply_accumulate(s1, qm, k1m, s1);
                }
                simdgroup_store(s0, sS + (sg_q0 + mi * 8u) * BK, BK);
                simdgroup_store(s1, sS + (sg_q0 + mi * 8u) * BK + 8u, BK);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = lane; idx < SG_ROWS * BK; idx += 32u) {
                uint lr = idx / BK;
                uint lc = idx - lr * BK;
                uint row = sg_q0 + lr;
                uint gq = q0 + row;
                float ds = 0.0f;
                if (gq < p.q_len && lc < k_rem) {
                    float prob = exp(sS[row * BK + lc] * p.scale - lse_r[lr]);
                    ds = prob * (sDP[row * BK + lc] - del_r[lr]) * p.scale;
                }
                sDS[row * P_PAD + lc] = bfloat(ds);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                simdgroup_bfloat8x8 ds0, ds1;
                simdgroup_load(ds0, sDS + (sg_q0 + mi * 8u) * P_PAD, P_PAD);
                simdgroup_load(ds1, sDS + (sg_q0 + mi * 8u) * P_PAD + 8u, P_PAD);
                for (uint di = 0u; di < D_TILES; ++di) {
                    simdgroup_bfloat8x8 k0m, k1m;
                    simdgroup_load(k0m, sKV + di * 8u, D_PAD);
                    simdgroup_load(k1m, sKV + 8u * D_PAD + di * 8u, D_PAD);
                    simdgroup_multiply_accumulate(dq_acc[mi][di], ds0, k0m, dq_acc[mi][di]);
                    simdgroup_multiply_accumulate(dq_acc[mi][di], ds1, k1m, dq_acc[mi][di]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            for (uint di = 0u; di < D_TILES; ++di) {
                simdgroup_store(dq_acc[mi][di], sS + (sg_q0 + mi * 8u) * BK, BK);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = lane; e < 64u; e += 32u) {
                    uint lr = e >> 3;
                    uint lc = e & 7u;
                    uint gq = q0 + sg_q0 + mi * 8u + lr;
                    uint gd = di * 8u + lc;
                    if (gq < p.q_len && gd < hd) {
                        dq[q_batch + ulong(gq) * inner_dim + ulong(gd)] =
                            bfloat(sS[(sg_q0 + mi * 8u + lr) * BK + lc]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void vbf16_mha_sdpa_bwd_dq_d32(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* out [[buffer(3)]],
    device const bfloat* dout [[buffer(4)]],
    device const float* lse_in [[buffer(5)]],
    device bfloat* dq [[buffer(6)]],
    device float* delta_out [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sQ[64u * 40u];
    threadgroup bfloat sDO[64u * 40u];
    threadgroup bfloat sKV[16u * 40u];
    threadgroup float sS[64u * 16u];
    threadgroup float sDP[64u * 16u];
    threadgroup bfloat sDS[64u * 24u];
    vbf16_fa2_bwd_dq_m3_impl<32u, 64u, 64u>(
        q, k, v, out, dout, lse_in, dq, delta_out, p, tgid, sg_id, lane, sQ, sDO, sKV, sS, sDP, sDS
    );
}

kernel void vbf16_mha_sdpa_bwd_dq_d64(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* out [[buffer(3)]],
    device const bfloat* dout [[buffer(4)]],
    device const float* lse_in [[buffer(5)]],
    device bfloat* dq [[buffer(6)]],
    device float* delta_out [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sQ[64u * 72u];
    threadgroup bfloat sDO[64u * 72u];
    threadgroup bfloat sKV[16u * 72u];
    threadgroup float sS[64u * 16u];
    threadgroup float sDP[64u * 16u];
    threadgroup bfloat sDS[64u * 24u];
    vbf16_fa2_bwd_dq_m3_impl<64u, 64u, 64u>(
        q, k, v, out, dout, lse_in, dq, delta_out, p, tgid, sg_id, lane, sQ, sDO, sKV, sS, sDP, sDS
    );
}

kernel void vbf16_mha_sdpa_bwd_dq_d128(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* out [[buffer(3)]],
    device const bfloat* dout [[buffer(4)]],
    device const float* lse_in [[buffer(5)]],
    device bfloat* dq [[buffer(6)]],
    device float* delta_out [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sQ[32u * 136u];
    threadgroup bfloat sDO[32u * 136u];
    threadgroup bfloat sKV[16u * 136u];
    threadgroup float sS[32u * 16u];
    threadgroup float sDP[32u * 16u];
    threadgroup bfloat sDS[32u * 24u];
    vbf16_fa2_bwd_dq_m3_impl<128u, 64u, 32u>(
        q, k, v, out, dout, lse_in, dq, delta_out, p, tgid, sg_id, lane, sQ, sDO, sKV, sS, sDP, sDS
    );
}

kernel void vbf16_mha_sdpa_bwd_dq_d256(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* out [[buffer(3)]],
    device const bfloat* dout [[buffer(4)]],
    device const float* lse_in [[buffer(5)]],
    device bfloat* dq [[buffer(6)]],
    device float* delta_out [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // Register-resident per-row Metal 3 fallback for d256 (0 bytes SMEM; M5 uses Metal 4 NAX!).
    constexpr uint BQ = 32u;
    uint q0 = tgid.y * BQ;
    uint bh = tgid.z;
    if (q0 >= p.q_len || bh >= p.batch * p.num_heads) return;
    uint b = bh / p.num_heads;
    uint h = bh - b * p.num_heads;
    uint hd = p.head_dim;
    ulong inner_dim = ulong(p.num_heads) * ulong(hd);
    ulong q_batch = ulong(b) * ulong(p.q_len) * inner_dim + ulong(h) * ulong(hd);
    ulong kv_batch = ulong(b) * ulong(p.k_len) * inner_dim + ulong(h) * ulong(hd);
    ulong stat_b = ulong(bh) * ulong(p.q_len);
    for (uint r = sg_id; r < BQ; r += 4u) {
        uint gq = q0 + r;
        if (gq >= p.q_len) continue;
        ulong q_off = q_batch + ulong(gq) * inner_dim;
        float del = 0.0f;
        float q_reg[8];
        float do_reg[8];
        float dq_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint c = 0u; c < 8u; ++c) {
            uint d = lane + c * 32u;
            q_reg[c] = (d < hd) ? float(q[q_off + ulong(d)]) : 0.0f;
            do_reg[c] = (d < hd) ? float(dout[q_off + ulong(d)]) : 0.0f;
            float ov = (d < hd) ? float(out[q_off + ulong(d)]) : 0.0f;
            del = fma(do_reg[c], ov, del);
        }
        del = simd_sum(del);
        if (lane == 0u) delta_out[stat_b + ulong(gq)] = del;
        float lse_q = lse_in[stat_b + ulong(gq)];
        for (uint ki = 0u; ki < p.k_len; ++ki) {
            ulong kv_off = kv_batch + ulong(ki) * inner_dim;
            float qk = 0.0f;
            float dp = 0.0f;
            float k_reg[8];
            for (uint c = 0u; c < 8u; ++c) {
                uint d = lane + c * 32u;
                k_reg[c] = (d < hd) ? float(k[kv_off + ulong(d)]) : 0.0f;
                float vv = (d < hd) ? float(v[kv_off + ulong(d)]) : 0.0f;
                qk = fma(q_reg[c], k_reg[c], qk);
                dp = fma(do_reg[c], vv, dp);
            }
            qk = simd_sum(qk);
            dp = simd_sum(dp);
            float ds = exp(qk * p.scale - lse_q) * (dp - del) * p.scale;
            for (uint c = 0u; c < 8u; ++c) {
                dq_reg[c] = fma(ds, k_reg[c], dq_reg[c]);
            }
        }
        for (uint c = 0u; c < 8u; ++c) {
            uint d = lane + c * 32u;
            if (d < hd) dq[q_off + ulong(d)] = bfloat(dq_reg[c]);
        }
    }
}

// Metal 3 `simdgroup_bfloat8x8` FlashAttention-2 Backward dK/dV (`BK_OUTER = 32`, `TG = 128`).
template <uint MAX_D, uint BK_SUB, bool SPLIT_Q>
static inline void vbf16_fa2_bwd_dkv_m3_impl(
    device const bfloat* q,
    device const bfloat* k,
    device const bfloat* v,
    device const bfloat* dout,
    device const float* lse,
    device const float* delta,
    device bfloat* dk_bf16,
    device bfloat* dv_bf16,
    device atomic_uint* dk_f32,
    device atomic_uint* dv_f32,
    constant Vbf16SdpaParams& p,
    uint3 tgid,
    uint sg_id,
    uint lane,
    uint split_count,
    threadgroup bfloat* sK,
    threadgroup bfloat* sV,
    threadgroup bfloat* sQDO,
    threadgroup float* sST,
    threadgroup float* sDPT,
    threadgroup bfloat* sPT,
    threadgroup bfloat* sDST,
    threadgroup float* sQLse,
    threadgroup float* sQDel
) {
    constexpr uint BK_OUTER = 32u;
    constexpr uint BQ = 16u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint P_PAD = BQ + 8u;
    constexpr uint D_TILES = MAX_D / 8u;

    uint split_id = SPLIT_Q ? tgid.x : 0u;
    uint k_tile_base = tgid.y * BK_OUTER;
    uint bh = tgid.z;
    if (k_tile_base >= p.k_len || bh >= p.batch * p.num_heads) return;

    uint q_chunk = SPLIT_Q ? (((p.q_len + split_count - 1u) / split_count + BQ - 1u) / BQ * BQ) : p.q_len;
    uint q_begin = SPLIT_Q ? (split_id * q_chunk) : 0u;
    uint q_end = SPLIT_Q ? min(q_begin + q_chunk, p.q_len) : p.q_len;
    if (q_begin >= q_end) return;

    uint tid = sg_id * 32u + lane;
    uint b = bh / p.num_heads;
    uint h = bh - b * p.num_heads;
    uint hd = p.head_dim;
    ulong inner_dim = ulong(p.num_heads) * ulong(hd);
    ulong q_batch = ulong(b) * ulong(p.q_len) * inner_dim + ulong(h) * ulong(hd);
    ulong kv_batch = ulong(b) * ulong(p.k_len) * inner_dim + ulong(h) * ulong(hd);
    ulong stat_b = ulong(bh) * ulong(p.q_len);

    // When BK_SUB == 32: 4 simdgroups each own 8 K-rows (all D_TILES).
    // When BK_SUB == 16 (d256): 2x2 simdgroups: sg_k = sg_id >> 1 (8 K-rows), sg_d = sg_id & 1 (half D_TILES).
    constexpr uint SG_D_SPLIT = (BK_SUB == 16u) ? 2u : 1u;
    constexpr uint MY_D_TILES = D_TILES / SG_D_SPLIT;
    uint sg_k = (BK_SUB == 16u) ? (sg_id >> 1) : sg_id;
    uint sg_d = (BK_SUB == 16u) ? (sg_id & 1u) : 0u;
    uint sg_k0 = sg_k * 8u;
    uint d_tile0 = sg_d * MY_D_TILES;

    for (uint k_sub = 0u; k_sub < BK_OUTER; k_sub += BK_SUB) {
        uint k0 = k_tile_base + k_sub;
        if (k0 >= p.k_len) break;

        for (uint idx = tid; idx < BK_SUB * MAX_D; idx += 128u) {
            uint r = idx / MAX_D;
            uint d = idx - r * MAX_D;
            uint gk = k0 + r;
            bool ok = (gk < p.k_len && d < hd);
            ulong off = kv_batch + ulong(gk) * inner_dim + ulong(d);
            sK[r * D_PAD + d] = ok ? k[off] : bfloat(0.0f);
            sV[r * D_PAD + d] = ok ? v[off] : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dk_acc[MY_D_TILES];
        simdgroup_float8x8 dv_acc[MY_D_TILES];
        for (uint di = 0u; di < MY_D_TILES; ++di) {
            dk_acc[di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            dv_acc[di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint q0 = q_begin; q0 < q_end; q0 += BQ) {
            uint q_rem = min(BQ, q_end - q0);
            if (tid < BQ) {
                uint gq = q0 + tid;
                sQLse[tid] = (tid < q_rem) ? lse[stat_b + ulong(gq)] : 0.0f;
                sQDel[tid] = (tid < q_rem) ? delta[stat_b + ulong(gq)] : 0.0f;
            }
            // 1. Load Q -> S^T = K @ Q^T -> P^T
            for (uint idx = tid; idx < BQ * MAX_D; idx += 128u) {
                uint r = idx / MAX_D;
                uint d = idx - r * MAX_D;
                sQDO[r * D_PAD + d] = (r < q_rem && d < hd)
                    ? q[q_batch + ulong(q0 + r) * inner_dim + ulong(d)] : bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_d == 0u) {
                simdgroup_float8x8 st0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 st1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint di = 0u; di < D_TILES; ++di) {
                    simdgroup_bfloat8x8 km, q0m, q1m;
                    simdgroup_load(km, sK + sg_k0 * D_PAD + di * 8u, D_PAD);
                    simdgroup_load(q0m, sQDO + di * 8u, D_PAD, ulong2(0, 0), true);
                    simdgroup_load(q1m, sQDO + 8u * D_PAD + di * 8u, D_PAD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(st0, km, q0m, st0);
                    simdgroup_multiply_accumulate(st1, km, q1m, st1);
                }
                simdgroup_store(st0, sST + sg_k0 * BQ, BQ);
                simdgroup_store(st1, sST + sg_k0 * BQ + 8u, BQ);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 8u * BQ; idx += 32u) {
                    uint lr = idx / BQ;
                    uint lc = idx - lr * BQ;
                    uint row = sg_k0 + lr;
                    float pv = (k0 + row < p.k_len && lc < q_rem)
                        ? exp(sST[row * BQ + lc] * p.scale - sQLse[lc]) : 0.0f;
                    sST[row * BQ + lc] = pv;
                    sPT[row * P_PAD + lc] = bfloat(pv);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Load dO -> dP^T = V @ dO^T -> dS^T, and dV += P^T @ dO
            for (uint idx = tid; idx < BQ * MAX_D; idx += 128u) {
                uint r = idx / MAX_D;
                uint d = idx - r * MAX_D;
                sQDO[r * D_PAD + d] = (r < q_rem && d < hd)
                    ? dout[q_batch + ulong(q0 + r) * inner_dim + ulong(d)] : bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_d == 0u) {
                simdgroup_float8x8 dpt0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 dpt1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint di = 0u; di < D_TILES; ++di) {
                    simdgroup_bfloat8x8 vm, do0m, do1m;
                    simdgroup_load(vm, sV + sg_k0 * D_PAD + di * 8u, D_PAD);
                    simdgroup_load(do0m, sQDO + di * 8u, D_PAD, ulong2(0, 0), true);
                    simdgroup_load(do1m, sQDO + 8u * D_PAD + di * 8u, D_PAD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(dpt0, vm, do0m, dpt0);
                    simdgroup_multiply_accumulate(dpt1, vm, do1m, dpt1);
                }
                simdgroup_store(dpt0, sDPT + sg_k0 * BQ, BQ);
                simdgroup_store(dpt1, sDPT + sg_k0 * BQ + 8u, BQ);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 8u * BQ; idx += 32u) {
                    uint lr = idx / BQ;
                    uint lc = idx - lr * BQ;
                    uint row = sg_k0 + lr;
                    float ds = (k0 + row < p.k_len && lc < q_rem)
                        ? (sST[row * BQ + lc] * (sDPT[row * BQ + lc] - sQDel[lc]) * p.scale) : 0.0f;
                    sDST[row * P_PAD + lc] = bfloat(ds);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_bfloat8x8 p0, p1;
            simdgroup_load(p0, sPT + sg_k0 * P_PAD, P_PAD);
            simdgroup_load(p1, sPT + sg_k0 * P_PAD + 8u, P_PAD);
            for (uint di = 0u; di < MY_D_TILES; ++di) {
                uint d0 = (d_tile0 + di) * 8u;
                simdgroup_bfloat8x8 do0m, do1m;
                simdgroup_load(do0m, sQDO + d0, D_PAD);
                simdgroup_load(do1m, sQDO + 8u * D_PAD + d0, D_PAD);
                simdgroup_multiply_accumulate(dv_acc[di], p0, do0m, dv_acc[di]);
                simdgroup_multiply_accumulate(dv_acc[di], p1, do1m, dv_acc[di]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Reload Q -> dK += dS^T @ Q
            for (uint idx = tid; idx < BQ * MAX_D; idx += 128u) {
                uint r = idx / MAX_D;
                uint d = idx - r * MAX_D;
                sQDO[r * D_PAD + d] = (r < q_rem && d < hd)
                    ? q[q_batch + ulong(q0 + r) * inner_dim + ulong(d)] : bfloat(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_bfloat8x8 ds0, ds1;
            simdgroup_load(ds0, sDST + sg_k0 * P_PAD, P_PAD);
            simdgroup_load(ds1, sDST + sg_k0 * P_PAD + 8u, P_PAD);
            for (uint di = 0u; di < MY_D_TILES; ++di) {
                uint d0 = (d_tile0 + di) * 8u;
                simdgroup_bfloat8x8 q0m, q1m;
                simdgroup_load(q0m, sQDO + d0, D_PAD);
                simdgroup_load(q1m, sQDO + 8u * D_PAD + d0, D_PAD);
                simdgroup_multiply_accumulate(dk_acc[di], ds0, q0m, dk_acc[di]);
                simdgroup_multiply_accumulate(dk_acc[di], ds1, q1m, dk_acc[di]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Reuse sST/sDPT as per-simdgroup 8x8 scratch (each simdgroup uses its own 8x8 slot!).
        // For BK_SUB=32: 4 simdgroups -> slots at sg_id*64 in sST (32*16 = 512 floats >= 256).
        // For BK_SUB=16: 4 simdgroups -> slots at sg_id*64 in sST (16*16 = 256 floats >= 256).
        threadgroup float* dk_slot = sST + sg_id * 64u;
        threadgroup float* dv_slot = sDPT + sg_id * 64u;
        for (uint di = 0u; di < MY_D_TILES; ++di) {
            simdgroup_store(dk_acc[di], dk_slot, 8u);
            simdgroup_store(dv_acc[di], dv_slot, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint d0 = (d_tile0 + di) * 8u;
            for (uint e = lane; e < 64u; e += 32u) {
                uint lr = e >> 3;
                uint lc = e & 7u;
                uint gk = k0 + sg_k0 + lr;
                uint gd = d0 + lc;
                if (gk < p.k_len && gd < hd) {
                    ulong off = kv_batch + ulong(gk) * inner_dim + ulong(gd);
                    if (SPLIT_Q) {
                        vbf16_atomic_add_f32(dk_f32 + off, dk_slot[e]);
                        vbf16_atomic_add_f32(dv_f32 + off, dv_slot[e]);
                    } else {
                        dk_bf16[off] = bfloat(dk_slot[e]);
                        dv_bf16[off] = bfloat(dv_slot[e]);
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void vbf16_mha_sdpa_bwd_dkv_d32(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device bfloat* dk [[buffer(6)]],
    device bfloat* dv [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sK[32u * 40u];
    threadgroup bfloat sV[32u * 40u];
    threadgroup bfloat sQDO[16u * 40u];
    threadgroup float sST[32u * 16u];
    threadgroup float sDPT[32u * 16u];
    threadgroup bfloat sPT[32u * 24u];
    threadgroup bfloat sDST[32u * 24u];
    threadgroup float sQLse[16u];
    threadgroup float sQDel[16u];
    vbf16_fa2_bwd_dkv_m3_impl<32u, 32u, false>(
        q, k, v, dout, lse, delta, dk, dv, nullptr, nullptr, p, tgid, sg_id, lane, 1u,
        sK, sV, sQDO, sST, sDPT, sPT, sDST, sQLse, sQDel
    );
}

kernel void vbf16_mha_sdpa_bwd_dkv_d64(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device bfloat* dk [[buffer(6)]],
    device bfloat* dv [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sK[32u * 72u];
    threadgroup bfloat sV[32u * 72u];
    threadgroup bfloat sQDO[16u * 72u];
    threadgroup float sST[32u * 16u];
    threadgroup float sDPT[32u * 16u];
    threadgroup bfloat sPT[32u * 24u];
    threadgroup bfloat sDST[32u * 24u];
    threadgroup float sQLse[16u];
    threadgroup float sQDel[16u];
    vbf16_fa2_bwd_dkv_m3_impl<64u, 32u, false>(
        q, k, v, dout, lse, delta, dk, dv, nullptr, nullptr, p, tgid, sg_id, lane, 1u,
        sK, sV, sQDO, sST, sDPT, sPT, sDST, sQLse, sQDel
    );
}

kernel void vbf16_mha_sdpa_bwd_dkv_d128(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device bfloat* dk [[buffer(6)]],
    device bfloat* dv [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sK[32u * 136u];
    threadgroup bfloat sV[32u * 136u];
    threadgroup bfloat sQDO[16u * 136u];
    threadgroup float sST[32u * 16u];
    threadgroup float sDPT[32u * 16u];
    threadgroup bfloat sPT[32u * 24u];
    threadgroup bfloat sDST[32u * 24u];
    threadgroup float sQLse[16u];
    threadgroup float sQDel[16u];
    vbf16_fa2_bwd_dkv_m3_impl<128u, 32u, false>(
        q, k, v, dout, lse, delta, dk, dv, nullptr, nullptr, p, tgid, sg_id, lane, 1u,
        sK, sV, sQDO, sST, sDPT, sPT, sDST, sQLse, sQDel
    );
}

kernel void vbf16_mha_sdpa_bwd_dkv_d128_splitq(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device atomic_uint* dk_f32 [[buffer(6)]],
    device atomic_uint* dv_f32 [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    constant uint& split_count [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sK[32u * 136u];
    threadgroup bfloat sV[32u * 136u];
    threadgroup bfloat sQDO[16u * 136u];
    threadgroup float sST[32u * 16u];
    threadgroup float sDPT[32u * 16u];
    threadgroup bfloat sPT[32u * 24u];
    threadgroup bfloat sDST[32u * 24u];
    threadgroup float sQLse[16u];
    threadgroup float sQDel[16u];
    vbf16_fa2_bwd_dkv_m3_impl<128u, 32u, true>(
        q, k, v, dout, lse, delta, nullptr, nullptr, dk_f32, dv_f32, p, tgid, sg_id, lane, split_count,
        sK, sV, sQDO, sST, sDPT, sPT, sDST, sQLse, sQDel
    );
}

kernel void vbf16_mha_sdpa_bwd_dkv_d256(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device bfloat* dk [[buffer(6)]],
    device bfloat* dv [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sK[16u * 264u];
    threadgroup bfloat sV[16u * 264u];
    threadgroup bfloat sQDO[16u * 264u];
    threadgroup float sST[16u * 16u];
    threadgroup float sDPT[16u * 16u];
    threadgroup bfloat sPT[16u * 24u];
    threadgroup bfloat sDST[16u * 24u];
    threadgroup float sQLse[16u];
    threadgroup float sQDel[16u];
    vbf16_fa2_bwd_dkv_m3_impl<256u, 16u, false>(
        q, k, v, dout, lse, delta, dk, dv, nullptr, nullptr, p, tgid, sg_id, lane, 1u,
        sK, sV, sQDO, sST, sDPT, sPT, sDST, sQLse, sQDel
    );
}

kernel void vbf16_mha_sdpa_bwd_dkv_d256_splitq(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device atomic_uint* dk_f32 [[buffer(6)]],
    device atomic_uint* dv_f32 [[buffer(7)]],
    constant Vbf16SdpaParams& p [[buffer(8)]],
    constant uint& split_count [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sK[16u * 264u];
    threadgroup bfloat sV[16u * 264u];
    threadgroup bfloat sQDO[16u * 264u];
    threadgroup float sST[16u * 16u];
    threadgroup float sDPT[16u * 16u];
    threadgroup bfloat sPT[16u * 24u];
    threadgroup bfloat sDST[16u * 24u];
    threadgroup float sQLse[16u];
    threadgroup float sQDel[16u];
    vbf16_fa2_bwd_dkv_m3_impl<256u, 16u, true>(
        q, k, v, dout, lse, delta, nullptr, nullptr, dk_f32, dv_f32, p, tgid, sg_id, lane, split_count,
        sK, sV, sQDO, sST, sDPT, sPT, sDST, sQLse, sQDel
    );
}

#endif // Metal 4 / Metal 3 FA2

// ============================================================================
// 8. Metal 4 NAX Zero-Materialization Implicit GEMM 3x3 s1 p1 NHWC BF16 Conv2d
//    - Forward (`vbf16_conv2d_3x3_s1_nhwc_implicit_fwd`)
//    - Dual-Branch LoRA Forward (`vbf16_conv2d_3x3_s1_nhwc_implicit_fwd_dual`)
//    - Backward dX (`vbf16_conv2d_3x3_s1_nhwc_implicit_bwd_dx`)
//    - Dual-Branch Backward dX (`vbf16_conv2d_3x3_s1_nhwc_implicit_bwd_dx_dual`)
//    - Backward dW (`vbf16_conv2d_3x3_s1_nhwc_implicit_bwd_dw`)
//    Eliminates 9x `im2col`/`col2im` memory traffic; streams weights directly via NAX!
// ============================================================================

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

// Grid: `(ceil(c_out / 64), ceil(w / 8), batch * ceil(h / 8))`, Threadgroup: `(128, 1, 1)`.
kernel void vbf16_conv2d_3x3_s1_nhwc_implicit_fwd(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w_nhwc [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant Vbf16ImplicitConvParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;

    uint n0 = tgid.x * BN;
    uint w0 = tgid.y * 8u;
    uint th_blocks = (p.h + 7u) >> 3;
    uint b = tgid.z / th_blocks;
    uint h0 = (tgid.z - b * th_blocks) * 8u;
    if (n0 >= p.c_out || w0 >= p.w || b >= p.batch || h0 >= p.h) return;

    int n_rem = int(min(BN, p.c_out - n0));

    // 10x10 spatial halo x 64 channels (12.8 KiB) + 64x64 gathered tap tile (8.2 KiB) = 21 KiB.
    threadgroup bfloat4 sHalo4[100u * 16u];
    threadgroup bfloat4 sA4[64u * 16u];
    threadgroup bfloat* sA = reinterpret_cast<threadgroup bfloat*>(sA4);

    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device const bfloat* x_b = x + size_t(b) * size_t(p.h) * size_t(p.w) * size_t(p.c_in);
    size_t w_row_stride = 9ul * size_t(p.c_in);
    device bfloat* w_base = const_cast<device bfloat*>(w_nhwc) + size_t(n0) * w_row_stride;

    for (uint ic0 = 0u; ic0 < p.c_in; ic0 += BK) {
        uint ic_rem = min(BK, p.c_in - ic0);
        uint ic_rem4 = ic_rem >> 2;
        bool full_c4 = ((p.c_in & 3u) == 0u) && ((ic_rem & 3u) == 0u);

        // Load 10x10 halo x ic_rem into sHalo4 (1600 bfloat4 / 128 threads = 12.5/thread).
        for (uint idx = tid; idx < 100u * 16u; idx += 128u) {
            uint pix = idx >> 4;
            uint c4 = idx & 15u;
            uint hh = pix / 10u;
            uint hw_i = pix - hh * 10u;
            int gh = int(h0 + hh) - 1;
            int gw = int(w0 + hw_i) - 1;
            bfloat4 val = bfloat4(bfloat(0.0f));
            if (gh >= 0 && gh < int(p.h) && gw >= 0 && gw < int(p.w) && c4 < ic_rem4 && full_c4) {
                size_t x_off = (size_t(gh) * size_t(p.w) + size_t(gw)) * size_t(p.c_in) + size_t(ic0 + (c4 << 2));
                val = *reinterpret_cast<device const bfloat4*>(x_b + x_off);
            } else if (gh >= 0 && gh < int(p.h) && gw >= 0 && gw < int(p.w) && (c4 << 2) < ic_rem) {
                size_t base = (size_t(gh) * size_t(p.w) + size_t(gw)) * size_t(p.c_in) + size_t(ic0 + (c4 << 2));
                uint rem = ic_rem - (c4 << 2);
                val = bfloat4(
                    x_b[base],
                    (rem > 1u) ? x_b[base + 1u] : bfloat(0.0f),
                    (rem > 2u) ? x_b[base + 2u] : bfloat(0.0f),
                    (rem > 3u) ? x_b[base + 3u] : bfloat(0.0f)
                );
            }
            sHalo4[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint tap = 0u; tap < 9u; ++tap) {
            uint kh = tap / 3u;
            uint kw = tap - kh * 3u;
            for (uint idx = tid; idx < 64u * 16u; idx += 128u) {
                uint m_loc = idx >> 4;
                uint c4 = idx & 15u;
                uint lh = m_loc >> 3;
                uint lw = m_loc & 7u;
                uint halo_pix = (lh + kh) * 10u + (lw + kw);
                sA4[idx] = sHalo4[halo_pix * 16u + c4];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto tA = TgBf16Tensor(sA, dextents<int, 2>(int(ic_rem), int(BM)), array<int, 2>{1, int(BK)});
            auto tW = DevBf16Tensor(
                w_base + size_t(tap) * size_t(p.c_in) + size_t(ic0),
                dextents<int, 2>(int(ic_rem), n_rem),
                array<int, 2>{1, int(w_row_stride)}
            );
            mm.run(tA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device bfloat* y_b = y + size_t(b) * size_t(p.h) * size_t(p.w) * size_t(p.c_out);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint m_loc = uint(coord[1]);
            uint n_loc = uint(coord[0]);
            uint oh = h0 + (m_loc >> 3);
            uint ow = w0 + (m_loc & 7u);
            uint oc = n0 + n_loc;
            if (oh < p.h && ow < p.w && oc < p.c_out) {
                size_t y_off = (size_t(oh) * size_t(p.w) + size_t(ow)) * size_t(p.c_out) + size_t(oc);
                float v = p.alpha * cT[i];
                if (p.has_bias != 0u) v += float(bias[oc]);
                if (p.beta != 0.0f) v = fma(p.beta, float(y_b[y_off]), v);
                if (p.act_mode != 0u) v = vbf16_apply_act(v, p.act_mode);
                y_b[y_off] = bfloat(v);
            }
        }
    }
}

// Grid: `(ceil(c_out / 64), ceil(w / 8), batch * ceil(h / 8))`, Threadgroup: `(128, 1, 1)`.
kernel void vbf16_conv2d_3x3_s1_nhwc_implicit_fwd_dual(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w_nhwc [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device const bfloat* lora_a_nhwc [[buffer(3)]],
    device bfloat* y_out [[buffer(4)]],
    device bfloat* h_out [[buffer(5)]],
    constant Vbf16DualConvParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;

    uint bx = tgid.x;
    uint n0 = bx * BN;
    uint w0 = tgid.y * 8u;
    uint th_blocks = (p.h + 7u) >> 3;
    uint b = tgid.z / th_blocks;
    uint h0 = (tgid.z - b * th_blocks) * 8u;
    if (n0 >= p.c_out || w0 >= p.w || b >= p.batch || h0 >= p.h) return;

    bool do_lora = (bx == 0u && p.rank > 0u && p.rank <= 64u);
    int n_rem = int(min(BN, p.c_out - n0));
    int r_rem = int(min(BN, p.rank));

    threadgroup bfloat4 sHalo4[100u * 16u];
    threadgroup bfloat4 sA4[64u * 16u];
    threadgroup bfloat* sA = reinterpret_cast<threadgroup bfloat*>(sA4);

    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cY = mm.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cH = mm.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cY.get_capacity(); ++i) {
        if (cY.is_valid_element(i)) {
            cY[i] = 0.0f;
            cH[i] = 0.0f;
        }
    }

    device const bfloat* x_b = x + size_t(b) * size_t(p.h) * size_t(p.w) * size_t(p.c_in);
    size_t w_row_stride = 9ul * size_t(p.c_in);
    device bfloat* w_base = const_cast<device bfloat*>(w_nhwc) + size_t(n0) * w_row_stride;
    device bfloat* la_base = const_cast<device bfloat*>(lora_a_nhwc);

    for (uint ic0 = 0u; ic0 < p.c_in; ic0 += BK) {
        uint ic_rem = min(BK, p.c_in - ic0);
        uint ic_rem4 = ic_rem >> 2;
        bool full_c4 = ((p.c_in & 3u) == 0u) && ((ic_rem & 3u) == 0u);

        for (uint idx = tid; idx < 100u * 16u; idx += 128u) {
            uint pix = idx >> 4;
            uint c4 = idx & 15u;
            uint hh = pix / 10u;
            uint hw_i = pix - hh * 10u;
            int gh = int(h0 + hh) - 1;
            int gw = int(w0 + hw_i) - 1;
            bfloat4 val = bfloat4(bfloat(0.0f));
            if (gh >= 0 && gh < int(p.h) && gw >= 0 && gw < int(p.w) && c4 < ic_rem4 && full_c4) {
                size_t x_off = (size_t(gh) * size_t(p.w) + size_t(gw)) * size_t(p.c_in) + size_t(ic0 + (c4 << 2));
                val = *reinterpret_cast<device const bfloat4*>(x_b + x_off);
            } else if (gh >= 0 && gh < int(p.h) && gw >= 0 && gw < int(p.w) && (c4 << 2) < ic_rem) {
                size_t base = (size_t(gh) * size_t(p.w) + size_t(gw)) * size_t(p.c_in) + size_t(ic0 + (c4 << 2));
                uint rem = ic_rem - (c4 << 2);
                val = bfloat4(
                    x_b[base],
                    (rem > 1u) ? x_b[base + 1u] : bfloat(0.0f),
                    (rem > 2u) ? x_b[base + 2u] : bfloat(0.0f),
                    (rem > 3u) ? x_b[base + 3u] : bfloat(0.0f)
                );
            }
            sHalo4[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint tap = 0u; tap < 9u; ++tap) {
            uint kh = tap / 3u;
            uint kw = tap - kh * 3u;
            for (uint idx = tid; idx < 64u * 16u; idx += 128u) {
                uint m_loc = idx >> 4;
                uint c4 = idx & 15u;
                uint lh = m_loc >> 3;
                uint lw = m_loc & 7u;
                sA4[idx] = sHalo4[((lh + kh) * 10u + (lw + kw)) * 16u + c4];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto tA = TgBf16Tensor(sA, dextents<int, 2>(int(ic_rem), int(BM)), array<int, 2>{1, int(BK)});
            auto tW = DevBf16Tensor(
                w_base + size_t(tap) * size_t(p.c_in) + size_t(ic0),
                dextents<int, 2>(int(ic_rem), n_rem),
                array<int, 2>{1, int(w_row_stride)}
            );
            mm.run(tA, tW, cY);
            if (do_lora) {
                auto tLA = DevBf16Tensor(
                    la_base + size_t(tap) * size_t(p.c_in) + size_t(ic0),
                    dextents<int, 2>(int(ic_rem), r_rem),
                    array<int, 2>{1, int(w_row_stride)}
                );
                mm.run(tA, tLA, cH);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device bfloat* y_b = y_out + size_t(b) * size_t(p.h) * size_t(p.w) * size_t(p.c_out);
    device bfloat* h_b = h_out + size_t(b) * size_t(p.h) * size_t(p.w) * size_t(p.rank);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cY.get_capacity(); ++i) {
        if (cY.is_valid_element(i)) {
            auto coord = cY.get_multidimensional_index(i);
            uint m_loc = uint(coord[1]);
            uint n_loc = uint(coord[0]);
            uint oh = h0 + (m_loc >> 3);
            uint ow = w0 + (m_loc & 7u);
            if (oh < p.h && ow < p.w) {
                uint oc = n0 + n_loc;
                if (oc < p.c_out) {
                    float v = cY[i];
                    if (p.has_bias != 0u) v += float(bias[oc]);
                    y_b[(size_t(oh) * size_t(p.w) + size_t(ow)) * size_t(p.c_out) + size_t(oc)] = bfloat(v);
                }
                if (do_lora && n_loc < p.rank) {
                    h_b[(size_t(oh) * size_t(p.w) + size_t(ow)) * size_t(p.rank) + size_t(n_loc)] = bfloat(cH[i]);
                }
            }
        }
    }
}

// Grid: `(ceil(c_in / 64), ceil(w / 8), batch * ceil(h / 8))`, Threadgroup: `(128, 1, 1)`.
kernel void vbf16_conv2d_3x3_s1_nhwc_implicit_bwd_dx(
    device const bfloat* dy [[buffer(0)]],
    device const bfloat* w_nhwc [[buffer(1)]],
    device bfloat* dx [[buffer(2)]],
    constant Vbf16ImplicitConvParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;

    uint ic_base = tgid.x * BN;
    uint w0 = tgid.y * 8u;
    uint th_blocks = (p.h + 7u) >> 3;
    uint b = tgid.z / th_blocks;
    uint h0 = (tgid.z - b * th_blocks) * 8u;
    if (ic_base >= p.c_in || w0 >= p.w || b >= p.batch || h0 >= p.h) return;

    int ic_rem = int(min(BN, p.c_in - ic_base));

    threadgroup bfloat4 sHalo4[100u * 16u];
    threadgroup bfloat4 sA4[64u * 16u];
    threadgroup bfloat* sA = reinterpret_cast<threadgroup bfloat*>(sA4);

    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device const bfloat* dy_b = dy + size_t(b) * size_t(p.h) * size_t(p.w) * size_t(p.c_out);
    size_t w_row_stride = 9ul * size_t(p.c_in);

    for (uint oc0 = 0u; oc0 < p.c_out; oc0 += BK) {
        uint oc_rem = min(BK, p.c_out - oc0);
        uint oc_rem4 = oc_rem >> 2;
        bool full_c4 = ((p.c_out & 3u) == 0u) && ((oc_rem & 3u) == 0u);

        for (uint idx = tid; idx < 100u * 16u; idx += 128u) {
            uint pix = idx >> 4;
            uint c4 = idx & 15u;
            uint hh = pix / 10u;
            uint hw_i = pix - hh * 10u;
            int gh = int(h0 + hh) - 1;
            int gw = int(w0 + hw_i) - 1;
            bfloat4 val = bfloat4(bfloat(0.0f));
            if (gh >= 0 && gh < int(p.h) && gw >= 0 && gw < int(p.w) && c4 < oc_rem4 && full_c4) {
                size_t goff = (size_t(gh) * size_t(p.w) + size_t(gw)) * size_t(p.c_out) + size_t(oc0 + (c4 << 2));
                val = *reinterpret_cast<device const bfloat4*>(dy_b + goff);
            } else if (gh >= 0 && gh < int(p.h) && gw >= 0 && gw < int(p.w) && (c4 << 2) < oc_rem) {
                size_t base = (size_t(gh) * size_t(p.w) + size_t(gw)) * size_t(p.c_out) + size_t(oc0 + (c4 << 2));
                uint rem = oc_rem - (c4 << 2);
                val = bfloat4(
                    dy_b[base],
                    (rem > 1u) ? dy_b[base + 1u] : bfloat(0.0f),
                    (rem > 2u) ? dy_b[base + 2u] : bfloat(0.0f),
                    (rem > 3u) ? dy_b[base + 3u] : bfloat(0.0f)
                );
            }
            sHalo4[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* w_oc_base = const_cast<device bfloat*>(w_nhwc) + size_t(oc0) * w_row_stride;
        #pragma clang loop unroll(full)
        for (uint ftap = 0u; ftap < 9u; ++ftap) {
            uint fkh = ftap / 3u;
            uint fkw = ftap - fkh * 3u;
            for (uint idx = tid; idx < 64u * 16u; idx += 128u) {
                uint m_loc = idx >> 4;
                uint c4 = idx & 15u;
                uint lh = m_loc >> 3;
                uint lw = m_loc & 7u;
                sA4[idx] = sHalo4[((lh + fkh) * 10u + (lw + fkw)) * 16u + c4];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint w_tap = 8u - ftap;
            auto tA = TgBf16Tensor(sA, dextents<int, 2>(int(oc_rem), int(BM)), array<int, 2>{1, int(BK)});
            auto tW = DevBf16Tensor(
                w_oc_base + size_t(w_tap) * size_t(p.c_in) + size_t(ic_base),
                dextents<int, 2>(ic_rem, int(oc_rem)),
                array<int, 2>{1, int(w_row_stride)}
            );
            mm.run(tA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device bfloat* dx_b = dx + size_t(b) * size_t(p.h) * size_t(p.w) * size_t(p.c_in);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint m_loc = uint(coord[1]);
            uint n_loc = uint(coord[0]);
            uint ih = h0 + (m_loc >> 3);
            uint iw = w0 + (m_loc & 7u);
            uint gic = ic_base + n_loc;
            if (ih < p.h && iw < p.w && gic < p.c_in) {
                size_t dx_off = (size_t(ih) * size_t(p.w) + size_t(iw)) * size_t(p.c_in) + size_t(gic);
                float v = p.alpha * cT[i];
                if (p.beta != 0.0f) v = fma(p.beta, float(dx_b[dx_off]), v);
                dx_b[dx_off] = bfloat(v);
            }
        }
    }
}

// Grid: `(ceil(c_in / 64), ceil(w / 8), batch * ceil(h / 8))`, Threadgroup: `(128, 1, 1)`.
kernel void vbf16_conv2d_3x3_s1_nhwc_implicit_bwd_dx_dual(
    device const bfloat* dy [[buffer(0)]],
    device const bfloat* w_nhwc [[buffer(1)]],
    device const bfloat* dh [[buffer(2)]],
    device const bfloat* lora_a_nhwc [[buffer(3)]],
    device bfloat* dx [[buffer(4)]],
    constant Vbf16DualConvParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;

    uint ic_base = tgid.x * BN;
    uint w0 = tgid.y * 8u;
    uint th_blocks = (p.h + 7u) >> 3;
    uint b = tgid.z / th_blocks;
    uint h0 = (tgid.z - b * th_blocks) * 8u;
    if (ic_base >= p.c_in || w0 >= p.w || b >= p.batch || h0 >= p.h) return;

    int ic_rem = int(min(BN, p.c_in - ic_base));
    size_t w_row_stride = 9ul * size_t(p.c_in);

    threadgroup bfloat4 sHalo4[100u * 16u];
    threadgroup bfloat4 sA4[64u * 16u];
    threadgroup bfloat* sA = reinterpret_cast<threadgroup bfloat*>(sA4);

    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    for (uint branch = 0u; branch < 2u; ++branch) {
        uint c_grad = (branch == 0u) ? p.c_out : p.rank;
        if (c_grad == 0u) continue;
        device const bfloat* grad_in = (branch == 0u) ? dy : dh;
        device const bfloat* filt = (branch == 0u) ? w_nhwc : lora_a_nhwc;
        device const bfloat* gb = grad_in + size_t(b) * size_t(p.h) * size_t(p.w) * size_t(c_grad);

        for (uint oc0 = 0u; oc0 < c_grad; oc0 += BK) {
            uint oc_rem = min(BK, c_grad - oc0);
            uint oc_rem4 = oc_rem >> 2;
            bool full_c4 = ((c_grad & 3u) == 0u) && ((oc_rem & 3u) == 0u);

            for (uint idx = tid; idx < 100u * 16u; idx += 128u) {
                uint pix = idx >> 4;
                uint c4 = idx & 15u;
                uint hh = pix / 10u;
                uint hw_i = pix - hh * 10u;
                int gh = int(h0 + hh) - 1;
                int gw = int(w0 + hw_i) - 1;
                bfloat4 val = bfloat4(bfloat(0.0f));
                if (gh >= 0 && gh < int(p.h) && gw >= 0 && gw < int(p.w) && c4 < oc_rem4 && full_c4) {
                    size_t goff = (size_t(gh) * size_t(p.w) + size_t(gw)) * size_t(c_grad) + size_t(oc0 + (c4 << 2));
                    val = *reinterpret_cast<device const bfloat4*>(gb + goff);
                } else if (gh >= 0 && gh < int(p.h) && gw >= 0 && gw < int(p.w) && (c4 << 2) < oc_rem) {
                    size_t base = (size_t(gh) * size_t(p.w) + size_t(gw)) * size_t(c_grad) + size_t(oc0 + (c4 << 2));
                    uint rem = oc_rem - (c4 << 2);
                    val = bfloat4(
                        gb[base],
                        (rem > 1u) ? gb[base + 1u] : bfloat(0.0f),
                        (rem > 2u) ? gb[base + 2u] : bfloat(0.0f),
                        (rem > 3u) ? gb[base + 3u] : bfloat(0.0f)
                    );
                }
                sHalo4[idx] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device bfloat* f_oc_base = const_cast<device bfloat*>(filt) + size_t(oc0) * w_row_stride;
            #pragma clang loop unroll(full)
            for (uint ftap = 0u; ftap < 9u; ++ftap) {
                uint fkh = ftap / 3u;
                uint fkw = ftap - fkh * 3u;
                for (uint idx = tid; idx < 64u * 16u; idx += 128u) {
                    uint m_loc = idx >> 4;
                    uint c4 = idx & 15u;
                    uint lh = m_loc >> 3;
                    uint lw = m_loc & 7u;
                    sA4[idx] = sHalo4[((lh + fkh) * 10u + (lw + fkw)) * 16u + c4];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint w_tap = 8u - ftap;
                auto tA = TgBf16Tensor(sA, dextents<int, 2>(int(oc_rem), int(BM)), array<int, 2>{1, int(BK)});
                auto tW = DevBf16Tensor(
                    f_oc_base + size_t(w_tap) * size_t(p.c_in) + size_t(ic_base),
                    dextents<int, 2>(ic_rem, int(oc_rem)),
                    array<int, 2>{1, int(w_row_stride)}
                );
                mm.run(tA, tW, cT);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    device bfloat* dx_b = dx + size_t(b) * size_t(p.h) * size_t(p.w) * size_t(p.c_in);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint m_loc = uint(coord[1]);
            uint n_loc = uint(coord[0]);
            uint ih = h0 + (m_loc >> 3);
            uint iw = w0 + (m_loc & 7u);
            uint gic = ic_base + n_loc;
            if (ih < p.h && iw < p.w && gic < p.c_in) {
                size_t dx_off = (size_t(ih) * size_t(p.w) + size_t(iw)) * size_t(p.c_in) + size_t(gic);
                float v = cT[i];
                if (p.beta_dx != 0.0f) v = fma(p.beta_dx, float(dx_b[dx_off]), v);
                dx_b[dx_off] = bfloat(v);
            }
        }
    }
}

// Grid: `(ceil(c_in / 64), 9 * ceil(c_out / 64), batch)`, Threadgroup: `(128, 1, 1)`.
kernel void vbf16_conv2d_3x3_s1_nhwc_implicit_bwd_dw(
    device const bfloat* dy [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device atomic_uint* dw_f32 [[buffer(2)]],
    constant Vbf16ImplicitConvParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;

    uint ic0 = tgid.x * BN;
    uint oc_blocks = (p.c_out + 63u) >> 6;
    uint tap = tgid.y / oc_blocks;
    uint oc0 = (tgid.y - tap * oc_blocks) * BM;
    uint b = tgid.z;
    if (ic0 >= p.c_in || tap >= 9u || oc0 >= p.c_out || b >= p.batch) return;

    int oc_rem = int(min(BM, p.c_out - oc0));
    int ic_rem = int(min(BN, p.c_in - ic0));
    int kh_off = int(tap / 3u) - 1;
    int kw_off = int(tap % 3u) - 1;

    threadgroup bfloat4 sX4[BK * 16u];
    threadgroup bfloat* sX = reinterpret_cast<threadgroup bfloat*>(sX4);

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        true,  // dY[K=pix, M=oc] -> transposed to [M, K]
        false, // sX[K=pix, N=ic]
        true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, TgBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint hw = p.h * p.w;
    device bfloat* dy_b = const_cast<device bfloat*>(dy) + size_t(b) * size_t(hw) * size_t(p.c_out) + size_t(oc0);
    device const bfloat* x_b = x + size_t(b) * size_t(hw) * size_t(p.c_in);
    uint ic_rem4 = uint(ic_rem) >> 2;
    bool full_c4 = ((p.c_in & 3u) == 0u) && ((uint(ic_rem) & 3u) == 0u);

    for (uint pix0 = 0u; pix0 < hw; pix0 += BK) {
        uint p_rem = min(BK, hw - pix0);
        for (uint idx = tid; idx < BK * 16u; idx += 128u) {
            uint lp = idx >> 4;
            uint c4 = idx & 15u;
            bfloat4 val = bfloat4(bfloat(0.0f));
            if (lp < p_rem) {
                uint pix = pix0 + lp;
                uint oh = pix / p.w;
                uint ow = pix - oh * p.w;
                int ih = int(oh) + kh_off;
                int iw = int(ow) + kw_off;
                if (ih >= 0 && ih < int(p.h) && iw >= 0 && iw < int(p.w)) {
                    size_t x_pix = size_t(ih) * size_t(p.w) + size_t(iw);
                    if (c4 < ic_rem4 && full_c4) {
                        val = *reinterpret_cast<device const bfloat4*>(x_b + x_pix * size_t(p.c_in) + size_t(ic0 + (c4 << 2)));
                    } else if ((c4 << 2) < uint(ic_rem)) {
                        size_t base = x_pix * size_t(p.c_in) + size_t(ic0 + (c4 << 2));
                        uint rem = uint(ic_rem) - (c4 << 2);
                        val = bfloat4(
                            x_b[base],
                            (rem > 1u) ? x_b[base + 1u] : bfloat(0.0f),
                            (rem > 2u) ? x_b[base + 2u] : bfloat(0.0f),
                            (rem > 3u) ? x_b[base + 3u] : bfloat(0.0f)
                        );
                    }
                }
            }
            sX4[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tDY = DevBf16Tensor(
            dy_b + size_t(pix0) * size_t(p.c_out),
            dextents<int, 2>(oc_rem, int(p_rem)),
            array<int, 2>{1, int(p.c_out)}
        );
        auto tX = TgBf16Tensor(sX, dextents<int, 2>(ic_rem, int(p_rem)), array<int, 2>{1, int(BN)});
        mm.run(tDY, tX, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    size_t w_row_stride = 9ul * size_t(p.c_in);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint oc = oc0 + uint(coord[1]);
            uint ic = ic0 + uint(coord[0]);
            if (oc < p.c_out && ic < p.c_in) {
                size_t dst_off = size_t(oc) * w_row_stride + size_t(tap) * size_t(p.c_in) + size_t(ic);
                vbf16_atomic_add_f32(dw_f32 + dst_off, p.alpha * cT[i]);
            }
        }
    }
}
#endif // __METAL_VERSION__ >= 400

// ============================================================================
// 9. Device-Side Zero-Sync Optimizer Control (Grad Norm Clip + Fused AdamW/EMA/BF16)
// ============================================================================

// Grid: `(1, 1, 1)`, Threadgroup: `(256, 1, 1)`.
kernel void vbf16_reduce_grad_norm_clip(
    device const float* partial_sq [[buffer(0)]],
    device float* step_ctrl_f32 [[buffer(1)]],
    constant uint& blocks [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    float sum = 0.0f;
    for (uint i = tid; i < blocks; i += 256u) {
        sum += partial_sq[i];
    }
    sum = simd_sum(sum);
    threadgroup float sm[8];
    if (lane == 0u) sm[warp] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float w = simd_sum((lane < 8u) ? sm[lane] : 0.0f);
        if (lane == 0u) {
            float inv_acc = step_ctrl_f32[5];
            float max_norm = step_ctrl_f32[4];
            float raw_gnorm = sqrt(max(w, 0.0f)) * inv_acc;
            float clip = (max_norm > 0.0f && raw_gnorm > max_norm)
                ? (max_norm / (raw_gnorm + 1e-6f))
                : 1.0f;
            step_ctrl_f32[8] = raw_gnorm;
            step_ctrl_f32[9] = inv_acc * clip;
        }
    }
}

// Grid: `(count, 1, 1)` threads, Threadgroup: `(256, 1, 1)`.
kernel void vbf16_adamw_ema_sync_bf16_dev_ctrl(
    device float* params_f32 [[buffer(0)]],
    device float* grads_f32 [[buffer(1)]],
    device float* m_f32 [[buffer(2)]],
    device float* v_f32 [[buffer(3)]],
    device float* ema_f32 [[buffer(4)]],
    device bf16_t* params_bf16 [[buffer(5)]],
    device const float* step_ctrl_f32 [[buffer(6)]],
    constant uint& count [[buffer(7)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= count) return;
    float lr = step_ctrl_f32[0];
    float wd = step_ctrl_f32[1];
    float bc1 = step_ctrl_f32[2];
    float bc2 = step_ctrl_f32[3];
    float ema_decay = step_ctrl_f32[6];
    float eff_scale = step_ctrl_f32[9];
    float g = grads_f32[idx] * eff_scale;
    grads_f32[idx] = 0.0f;

    float w = params_f32[idx];
    float m = fma(0.9f, m_f32[idx], 0.1f * g);
    float v = fma(0.999f, v_f32[idx], 0.001f * g * g);
    m_f32[idx] = m;
    v_f32[idx] = v;
    float m_hat = m / bc1;
    float v_hat = v / bc2;
    w = w * (1.0f - lr * wd) - lr * (m_hat / (sqrt(v_hat) + 1e-8f));
    params_f32[idx] = w;
    params_bf16[idx] = f32_to_bf16(w);
    ema_f32[idx] = fma(ema_decay, ema_f32[idx], (1.0f - ema_decay) * w);
}
