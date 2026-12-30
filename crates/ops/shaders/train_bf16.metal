// Shared BF16 / FP32 training backward & optimizer compute kernels for `tensa-ops`
// (`clade:DES-466`, Phase 1).
//
// Compiles across Metal 2.4, Metal 3.1/3.2, and Metal 4.0 NAX tiers:
// 1. `bf16_gemm_nn` (+ `bf16_gemm_nn_nax`): Y[M, N] = beta * Y + alpha * A[M, K] @ B[K, N]
// 2. `bf16_gemm_tn_f32` (+ `bf16_gemm_tn_f32_nax`): C_f32[M, N] = beta * C + alpha * A[K, M]^T @ B[K, N]
// 3. `rmsnorm_bwd_bf16`: exact FP32-reduced RMSNorm input gradient (weighted or parameter-free)
// 4. `rope_bwd_bf16`: exact inverse half-split RoPE (`partial_rotary_factor` compatible)
// 5. `geglu_split_bwd_bf16` & `swiglu_split_bwd_bf16`: fused split-MLP activation backward
// 6. `sdpa_bwd_dq_lse_bf16` + `sdpa_bwd_dkv_bf16`: 2-pass atomic-free FP32-accumulated SDPA backward
//    supporting FullBidir / Causal / SlidingCausal / PrefixBidir, GQA, and KV-Sharing accumulation
// 7. `readout_ce_bwd_bf16`: fused softcap + temperature + entropy + CE / Linear / Score(CE+EMD^2)
// 8. `adamw_step_f32` + `grad_norm_sq_f32`: fused FP32 AdamW + optional BF16 sync + grad norm

#include "tensa_bf16_compat.h"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ---------------------------------------------------------------------------
// Parameter structs (byte-identical to Rust `crates/ops/src/train.rs` & CUDA `train_bf16.cu`)
// ---------------------------------------------------------------------------

struct GemmTrainParams {
    uint m;
    uint k;
    uint n;
    float alpha;
    float beta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct RmsNormBwdParams {
    uint s;
    uint d;
    uint has_weight;
    float eps;
    float beta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct RopeBwdParams {
    uint s;
    uint heads;
    uint head_dim;
    uint _pad;
};

struct GatedSplitBwdParams {
    uint m;
    uint inter;
    uint _pad0;
    uint _pad1;
};

/// Attention mask mode:
/// - `0`: Full bidirectional (`0..kv_len`)
/// - `1`: Causal (`0..=qi`)
/// - `2`: Sliding causal (`max(0, qi + 1 - window)..=qi`)
/// - `3`: Prefix bidirectional (`qi < split ? 0..split : 0..kv_len`)
struct SdpaBwdParams {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint mask_mode;
    uint split_or_window;
    uint accumulate_kv;
    float scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

/// Readout/CE loss mode:
/// - `0`: CrossEntropy (`target[r]` = class index, weighted by `weight[r]`)
/// - `1`: Linear surrogate (`weight[r]` = coefficient `dL / d(logprob[target[r]])`)
/// - `2`: Score CE + `0.5 * EMD^2` (`target[r]` = ordinal class index, weighted by `weight[r]`)
struct ReadoutCeBwdParams {
    uint rows;
    uint vocab;
    uint mode;
    float softcap;
    float temperature;
    float emd_weight;
    uint _pad0;
    uint _pad1;
};

struct QuantTrainParams {
    uint m;
    uint n;
    uint k;
    uint group_size;
    float alpha;
    float beta;
    uint _pad0;
    uint _pad1;
};

struct CceTileParams {
    uint rows;
    uint chunk_v;
    uint v_offset;
    uint mode;
    float softcap;
    float temperature;
    uint is_first;
    uint _pad;
    float log_z_target;
    float log_z_scale;
    float label_smoothing;
    uint total_vocab;
};

struct SdpaFwdParams {
    uint q_len;
    uint kv_len;
    uint n_heads;
    uint kv_heads;
    uint head_dim;
    uint q_pos_offset;
    float scale;
    uint _pad;
};

struct CopyRowsParams {
    uint rows;
    uint cols;
    uint src_row_off;
    uint dst_row_off;
};

struct AdamWStepParams {
    uint count;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    float grad_scale;
    float bc1;
    float bc2;
    uint zero_grad;
    uint sync_bf16;
    uint _pad;
};

// ============================================================================
// 1. General-Transpose BF16 GEMM (`NN` for dX, `TN -> F32` for weight grads dA/dB)
// ============================================================================

/// Portable tiled `Y[M, N] = beta * Y + alpha * A[M, K] @ B[K, N]` (all row-major BF16, FP32 acc).
/// Tile: BM=32, BN=32, BK=16; Threadgroup: (16, 16, 1) (256 threads, each computes 2x2 outputs).
/// Grid (threadgroups): (ceil(N / 32), ceil(M / 32), 1).
kernel void bf16_gemm_nn(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device bf16_t* y [[buffer(2)]],
    constant GemmTrainParams& p [[buffer(3)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 16u;
    threadgroup float sA[BM][BK + 1u];
    threadgroup float sB[BK][BN + 1u];

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    uint tr = tid.y;
    uint tc = tid.x;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        // Load sA[32][16] (2 rows per thread)
        for (uint dr = 0u; dr < 2u; ++dr) {
            uint lr = tr * 2u + dr;
            uint gr = row0 + lr;
            uint gk = k0 + tc;
            sA[lr][tc] = (gr < p.m && gk < p.k)
                ? bf16_to_f32(a[size_t(gr) * size_t(p.k) + size_t(gk)])
                : 0.0f;
        }
        // Load sB[16][32] (2 cols per thread)
        for (uint dc = 0u; dc < 2u; ++dc) {
            uint lc = tc * 2u + dc;
            uint gk = k0 + tr;
            uint gc = col0 + lc;
            sB[tr][lc] = (gk < p.k && gc < p.n)
                ? bf16_to_f32(b[size_t(gk) * size_t(p.n) + size_t(gc)])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint r0 = tr * 2u;
        uint c0 = tc * 2u;
        for (uint kk = 0u; kk < BK; ++kk) {
            float a0 = sA[r0][kk];
            float a1 = sA[r0 + 1u][kk];
            float b0 = sB[kk][c0];
            float b1 = sB[kk][c0 + 1u];
            c00 = fma(a0, b0, c00);
            c01 = fma(a0, b1, c01);
            c10 = fma(a1, b0, c10);
            c11 = fma(a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float vals[2][2] = {{c00, c01}, {c10, c11}};
    for (uint dr = 0u; dr < 2u; ++dr) {
        uint gr = row0 + tr * 2u + dr;
        if (gr >= p.m) continue;
        for (uint dc = 0u; dc < 2u; ++dc) {
            uint gc = col0 + tc * 2u + dc;
            if (gc >= p.n) continue;
            size_t idx = size_t(gr) * size_t(p.n) + size_t(gc);
            float out = p.alpha * vals[dr][dc];
            if (p.beta != 0.0f) {
                out = fma(p.beta, bf16_to_f32(y[idx]), out);
            }
            y[idx] = f32_to_bf16(out);
        }
    }
}

/// Portable tiled `C_f32[M, N] = beta * C_f32 + alpha * A[K, M]^T @ B[K, N]` (FP32 output).
/// Tile: BM=32, BN=32, BK=16; Threadgroup: (16, 16, 1).
/// Grid (threadgroups): (ceil(N / 32), ceil(M / 32), 1).
kernel void bf16_gemm_tn_f32(
    device const bf16_t* a [[buffer(0)]],
    device const bf16_t* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant GemmTrainParams& p [[buffer(3)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 16u;
    threadgroup float sA[BK][BM + 1u];
    threadgroup float sB[BK][BN + 1u];

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    uint tr = tid.y;
    uint tc = tid.x;

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        // Load A[k0 + tr, row0 + lc] (coalesced along M!)
        uint gk = k0 + tr;
        for (uint dm = 0u; dm < 2u; ++dm) {
            uint lm = tc * 2u + dm;
            uint gm = row0 + lm;
            sA[tr][lm] = (gk < p.k && gm < p.m)
                ? bf16_to_f32(a[size_t(gk) * size_t(p.m) + size_t(gm)])
                : 0.0f;
        }
        // Load B[k0 + tr, col0 + ln] (coalesced along N!)
        for (uint dn = 0u; dn < 2u; ++dn) {
            uint ln = tc * 2u + dn;
            uint gn = col0 + ln;
            sB[tr][ln] = (gk < p.k && gn < p.n)
                ? bf16_to_f32(b[size_t(gk) * size_t(p.n) + size_t(gn)])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint r0 = tr * 2u;
        uint c0 = tc * 2u;
        for (uint kk = 0u; kk < BK; ++kk) {
            float a0 = sA[kk][r0];
            float a1 = sA[kk][r0 + 1u];
            float b0 = sB[kk][c0];
            float b1 = sB[kk][c0 + 1u];
            c00 = fma(a0, b0, c00);
            c01 = fma(a0, b1, c01);
            c10 = fma(a1, b0, c10);
            c11 = fma(a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float vals[2][2] = {{c00, c01}, {c10, c11}};
    for (uint dr = 0u; dr < 2u; ++dr) {
        uint gm = row0 + tr * 2u + dr;
        if (gm >= p.m) continue;
        for (uint dc = 0u; dc < 2u; ++dc) {
            uint gn = col0 + tc * 2u + dc;
            if (gn >= p.n) continue;
            size_t idx = size_t(gm) * size_t(p.n) + size_t(gn);
            float out = p.alpha * vals[dr][dc];
            if (p.beta != 0.0f) {
                out = fma(p.beta, c[idx], out);
            }
            c[idx] = out;
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX direct-device `Y[M, N] = beta * Y + alpha * A[M, K] @ B[K, N]`.
/// Grid (threadgroups): (ceil(N / 64), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm_nn_nax(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant GemmTrainParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, // transpose_left: A is [M, K]
        false, // transpose_right: B is [K, N]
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
                size_t idx = size_t(gm) * size_t(p.n) + size_t(gn);
                float v = p.alpha * cT[i];
                if (p.beta != 0.0f) v = fma(p.beta, float(y[idx]), v);
                y[idx] = bfloat(v);
            }
        }
    }
}

/// Metal 4 NAX 64x64 direct-device `Y[M, N] = beta * Y + alpha * A[M, K] @ B[K, N]`.
/// Doubles arithmetic intensity on B along M (matches forward `bf16_gemm_nax_bm64` ~22 TFLOPS).
/// Grid (threadgroups): (ceil(N / 64), ceil(M / 64), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm_nn_nax_bm64(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant GemmTrainParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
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
                size_t idx = size_t(gm) * size_t(p.n) + size_t(gn);
                float v = p.alpha * cT[i];
                if (p.beta != 0.0f) v = fma(p.beta, float(y[idx]), v);
                y[idx] = bfloat(v);
            }
        }
    }
}
#endif

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
/// Bandwidth-saturated Split-K `bfloat4` GEMV NN for `M == 1` (`N % 4 == 0`):
/// `y[0, n] = beta * y[0, n] + alpha * sum_{k=0..K} a[k] * b[k, n]`.
/// Threadgroup: (8, 32, 1) = 256 threads (8 coalesced `bfloat4` = 32 cols x 32 K-workers).
/// Grid (threadgroups): (ceil(N / 32), 1, 1).
kernel void bf16_gemv_nn_vec4(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant GemmTrainParams& p [[buffer(3)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint col4 = tgid.x * 8u + tid.x;
    uint n4 = p.n >> 2;
    uint ty = tid.y;
    float4 acc = float4(0.0f);

    if (col4 < n4) {
        const device bfloat4* b4 = reinterpret_cast<const device bfloat4*>(b);
        uint k = ty;
        // 4x unrolled K loop for full bandwidth saturation on coalesced rows of B[k, N]
        for (; k + 96u < p.k; k += 128u) {
            float a0 = float(a[k]);
            float a1 = float(a[k + 32u]);
            float a2 = float(a[k + 64u]);
            float a3 = float(a[k + 96u]);
            acc = fma(float4(a0), float4(b4[size_t(k) * size_t(n4) + size_t(col4)]), acc);
            acc = fma(float4(a1), float4(b4[size_t(k + 32u) * size_t(n4) + size_t(col4)]), acc);
            acc = fma(float4(a2), float4(b4[size_t(k + 64u) * size_t(n4) + size_t(col4)]), acc);
            acc = fma(float4(a3), float4(b4[size_t(k + 96u) * size_t(n4) + size_t(col4)]), acc);
        }
        for (; k < p.k; k += 32u) {
            float av = float(a[k]);
            acc = fma(float4(av), float4(b4[size_t(k) * size_t(n4) + size_t(col4)]), acc);
        }
    }

    threadgroup float4 sAcc[32][8];
    sAcc[ty][tid.x] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ty == 0u && col4 < n4) {
        float4 tot = sAcc[0][tid.x];
        for (uint r = 1u; r < 32u; ++r) {
            tot += sAcc[r][tid.x];
        }
        float4 out = tot * p.alpha;
        device bfloat4* y4 = reinterpret_cast<device bfloat4*>(y);
        if (p.beta != 0.0f) {
            out = fma(float4(p.beta), float4(y4[col4]), out);
        }
        y4[col4] = bfloat4(out);
    }
}

/// Zero-barrier coalesced `bfloat4` GEMV NN for `M == 1` and small `K` (e.g. LoRA `dx += du @ A`
/// with `K = rank <= 64`, `N % 4 == 0`). 1 thread per 4 output cols -> zero SMEM, zero barriers.
kernel void bf16_gemv_nn_smallk_vec4(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant GemmTrainParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint n4 = p.n >> 2;
    if (gid >= n4) return;
    const device bfloat4* b4 = reinterpret_cast<const device bfloat4*>(b);
    float4 acc = float4(0.0f);
    for (uint k = 0u; k < p.k; ++k) {
        acc = fma(float4(float(a[k])), float4(b4[size_t(k) * size_t(n4) + size_t(gid)]), acc);
    }
    float4 out = acc * p.alpha;
    device bfloat4* y4 = reinterpret_cast<device bfloat4*>(y);
    if (p.beta != 0.0f) {
        out = fma(float4(p.beta), float4(y4[gid]), out);
    }
    y4[gid] = bfloat4(out);
}
#endif

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

/// Metal 4 NAX direct-device `C_f32[M, N] = beta * C_f32 + alpha * A[K, M]^T @ B[K, N]`.
/// Grid (threadgroups): (ceil(N / 64), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
kernel void bf16_gemm_tn_f32_nax(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant GemmTrainParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));

    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        true,  // transpose_left: A is [K, M], transposed -> [M, K]
        false, // transpose_right: B is [K, N]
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
                size_t idx = size_t(gm) * size_t(p.n) + size_t(gn);
                float v = p.alpha * cT[i];
                if (p.beta != 0.0f) v = fma(p.beta, c[idx], v);
                c[idx] = v;
            }
        }
    }
}
#endif

// ============================================================================
// 2. RMSNorm Backward (Weighted or Parameter-Free, Exact FP32 Reductions)
//    Grid (threadgroups): (1, S, 1), Threadgroup: (256, 1, 1)
// ============================================================================

kernel void rmsnorm_bwd_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* w [[buffer(1)]],
    device const bf16_t* dy [[buffer(2)]],
    device bf16_t* dx [[buffer(3)]],
    constant RmsNormBwdParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.y;
    if (s >= p.s) return;
    size_t base = size_t(s) * size_t(p.d);

    float sq = 0.0f;
    float dot_dy_w_x = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float xv = bf16_to_f32(x[base + i]);
        float dyv = bf16_to_f32(dy[base + i]);
        float wv = (p.has_weight != 0u) ? bf16_to_f32(w[i]) : 1.0f;
        sq = fma(xv, xv, sq);
        dot_dy_w_x = fma(dyv * wv, xv, dot_dy_w_x);
    }

    threadgroup float sg_sq[8];
    threadgroup float sg_dot[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float s_sq = simd_sum(sq);
    float s_dot = simd_sum(dot_dy_w_x);
    if (lane == 0u) {
        sg_sq[sg] = s_sq;
        sg_dot[sg] = s_dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float inv_rms_s;
    threadgroup float coeff_s;
    if (sg == 0u) {
        float tot_sq = simd_sum((lane < 8u) ? sg_sq[lane] : 0.0f);
        float tot_dot = simd_sum((lane < 8u) ? sg_dot[lane] : 0.0f);
        if (lane == 0u) {
            float ir = rsqrt(tot_sq / float(p.d) + p.eps);
            inv_rms_s = ir;
            coeff_s = (tot_dot / float(p.d)) * ir * ir;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ir = inv_rms_s;
    float coeff = coeff_s;
    for (uint i = tid; i < p.d; i += 256u) {
        float xv = bf16_to_f32(x[base + i]);
        float dyv = bf16_to_f32(dy[base + i]);
        float wv = (p.has_weight != 0u) ? bf16_to_f32(w[i]) : 1.0f;
        float out = ir * (dyv * wv - coeff * xv);
        if (p.beta != 0.0f) {
            out = fma(p.beta, bf16_to_f32(dx[base + i]), out);
        }
        dx[base + i] = f32_to_bf16(out);
    }
}

// ============================================================================
// 3. Inverse Half-Split RoPE Backward (`R(-theta) = R(theta)^T`)
//    Grid (threads): (head_dim / 2, heads, s)
// ============================================================================

kernel void rope_bwd_bf16(
    device const bf16_t* dy [[buffer(0)]],
    device const uint* pos_ids [[buffer(1)]],
    device const float* cos_tbl [[buffer(2)]],
    device const float* sin_tbl [[buffer(3)]],
    device bf16_t* dx [[buffer(4)]],
    constant RopeBwdParams& p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim >> 1;
    uint i = gid.x;
    uint h = gid.y;
    uint s = gid.z;
    if (i >= half_d || h >= p.heads || s >= p.s) return;

    uint pos = pos_ids[s];
    float c = cos_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
    float sn = sin_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
    size_t base = (size_t(s) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim);
    float dy0 = bf16_to_f32(dy[base + i]);
    float dy1 = bf16_to_f32(dy[base + half_d + i]);
    // Forward:  y0 = x0*c - x1*sn,  y1 = x1*c + x0*sn
    // Backward: dx0 = dy0*c + dy1*sn, dx1 = dy1*c - dy0*sn
    dx[base + i] = f32_to_bf16(fma(dy0, c, dy1 * sn));
    dx[base + half_d + i] = f32_to_bf16(fma(dy1, c, -dy0 * sn));
}

// ============================================================================
// 4. Fused Split-GeGLU (`gelu_pytorch_tanh`) & Split-SwiGLU (`silu`) Backward
//    Reads `gate_up[M, 2*inter]` & `dy[M, inter]`; writes `d_gate_up[M, 2*inter]`.
//    Grid (threads): (inter, M, 1)
// ============================================================================

kernel void geglu_split_bwd_bf16(
    device const bf16_t* gate_up [[buffer(0)]],
    device const bf16_t* dy [[buffer(1)]],
    device bf16_t* d_gate_up [[buffer(2)]],
    constant GatedSplitBwdParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint m = gid.y;
    if (i >= p.inter || m >= p.m) return;

    size_t row2 = size_t(m) * size_t(p.inter) * 2u;
    float g = bf16_to_f32(gate_up[row2 + size_t(i)]);
    float u = bf16_to_f32(gate_up[row2 + size_t(p.inter) + size_t(i)]);
    float dyv = bf16_to_f32(dy[size_t(m) * size_t(p.inter) + size_t(i)]);

    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float K = 0.044715f;
    float g2 = g * g;
    float inner_raw = fma(K, g2 * g, g) * SQRT_2_OVER_PI;
    float inner = clamp(inner_raw, -15.0f, 15.0f);
    float t = tanh(inner);
    float gelu_val = 0.5f * g * (1.0f + t);
    float sech2 = (inner_raw > -15.0f && inner_raw < 15.0f) ? (1.0f - t * t) : 0.0f;
    float d_inner = SQRT_2_OVER_PI * fma(3.0f * K, g2, 1.0f);
    float gelu_grad = 0.5f * (1.0f + t) + 0.5f * g * sech2 * d_inner;

    d_gate_up[row2 + size_t(i)] = f32_to_bf16(dyv * u * gelu_grad);
    d_gate_up[row2 + size_t(p.inter) + size_t(i)] = f32_to_bf16(dyv * gelu_val);
}

kernel void swiglu_split_bwd_bf16(
    device const bf16_t* gate_up [[buffer(0)]],
    device const bf16_t* dy [[buffer(1)]],
    device bf16_t* d_gate_up [[buffer(2)]],
    constant GatedSplitBwdParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint m = gid.y;
    if (i >= p.inter || m >= p.m) return;

    size_t row2 = size_t(m) * size_t(p.inter) * 2u;
    float g = bf16_to_f32(gate_up[row2 + size_t(i)]);
    float u = bf16_to_f32(gate_up[row2 + size_t(p.inter) + size_t(i)]);
    float dyv = bf16_to_f32(dy[size_t(m) * size_t(p.inter) + size_t(i)]);

    float sig = (g >= -80.0f) ? (1.0f / (1.0f + exp(-g))) : 0.0f;
    float silu_val = g * sig;
    float silu_grad = sig * (1.0f + g * (1.0f - sig));

    d_gate_up[row2 + size_t(i)] = f32_to_bf16(dyv * u * silu_grad);
    d_gate_up[row2 + size_t(p.inter) + size_t(i)] = f32_to_bf16(dyv * silu_val);
}

// ============================================================================
// 5. Two-Pass Atomic-Free FP32-Accumulated SDPA Backward
//    Supports head_dim <= 512, GQA, FullBidir / Causal / SlidingCausal / PrefixBidir,
//    and FP32 KV-Sharing gradient accumulation (`accumulate_kv != 0`).
// ============================================================================

inline uint2 sdpa_k_range(uint qi, constant SdpaBwdParams& p) {
    if (p.mask_mode == 1u) {
        return uint2(0u, min(qi + 1u, p.kv_len));
    }
    if (p.mask_mode == 2u) {
        uint w = max(p.split_or_window, 1u);
        uint start = (qi + 1u > w) ? (qi + 1u - w) : 0u;
        return uint2(start, min(qi + 1u, p.kv_len));
    }
    if (p.mask_mode == 3u) {
        uint end = (p.split_or_window > 0u && qi < p.split_or_window) ? min(p.split_or_window, p.kv_len) : p.kv_len;
        return uint2(0u, end);
    }
    return uint2(0u, p.kv_len);
}

inline uint2 sdpa_q_range(uint kj, constant SdpaBwdParams& p) {
    if (p.mask_mode == 1u) {
        return uint2(min(kj, p.q_len), p.q_len);
    }
    if (p.mask_mode == 2u) {
        uint w = max(p.split_or_window, 1u);
        uint start = min(kj, p.q_len);
        uint end = min(kj + w, p.q_len);
        return uint2(start, end);
    }
    if (p.mask_mode == 3u) {
        uint start = (p.split_or_window > 0u && kj >= p.split_or_window) ? min(p.split_or_window, p.q_len) : 0u;
        return uint2(start, p.q_len);
    }
    return uint2(0u, p.q_len);
}

/// Pass A: Computes exact FP32 `lse[q_len, n_heads]`, `delta[q_len, n_heads]`, and `dq[q_len, n_heads, D]`.
/// Grid (threadgroups): (1, q_len, n_heads), Threadgroup: (256, 1, 1).
kernel void sdpa_bwd_dq_lse_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device const bf16_t* o [[buffer(3)]],
    device const bf16_t* do_in [[buffer(4)]],
    device bf16_t* dq [[buffer(5)]],
    device float* lse_out [[buffer(6)]],
    device float* delta_out [[buffer(7)]],
    constant SdpaBwdParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint qi = tgid.y;
    uint h = tgid.z;
    if (qi >= p.q_len || h >= p.n_heads) return;

    uint hd = p.head_dim;
    uint gqa_ratio = p.n_heads / p.kv_heads;
    uint kvh = h / gqa_ratio;
    size_t q_off = (size_t(qi) * size_t(p.n_heads) + size_t(h)) * size_t(hd);

    threadgroup float q_s[512];
    threadgroup float do_s[512];
    threadgroup float dq_s[512];
    threadgroup float sg_buf[8];
    threadgroup float shared_scalar;

    uint lane = tid & 31u;
    uint sg = tid >> 5;

    float d_dot = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        float qv = bf16_to_f32(q[q_off + i]);
        float ov = bf16_to_f32(o[q_off + i]);
        float dov = bf16_to_f32(do_in[q_off + i]);
        q_s[i] = qv;
        do_s[i] = dov;
        dq_s[i] = 0.0f;
        d_dot = fma(dov, ov, d_dot);
    }
    float s_d = simd_sum(d_dot);
    if (lane == 0u) sg_buf[sg] = s_d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) shared_scalar = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float delta_val = shared_scalar;

    uint2 kr = sdpa_k_range(qi, p);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    // Online softmax pass for exact FP32 LSE.
    for (uint kj = kr.x; kj < kr.y; ++kj) {
        size_t kv_off = (size_t(kj) * size_t(p.kv_heads) + size_t(kvh)) * size_t(hd);
        float dot_qk = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            dot_qk = fma(q_s[i], bf16_to_f32(k[kv_off + i]), dot_qk);
        }
        float sq = simd_sum(dot_qk);
        if (lane == 0u) sg_buf[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
            if (lane == 0u) shared_scalar = tot * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = shared_scalar;
        float m_new = (kj == kr.x) ? score : max(m_max, score);
        float alpha = (kj == kr.x) ? 0.0f : exp(m_max - m_new);
        l_sum = fma(l_sum, alpha, exp(score - m_new));
        m_max = m_new;
    }

    float lse_val = (kr.y > kr.x) ? (m_max + log(l_sum)) : 0.0f;
    if (tid == 0u) {
        size_t stat_idx = size_t(qi) * size_t(p.n_heads) + size_t(h);
        lse_out[stat_idx] = lse_val;
        delta_out[stat_idx] = delta_val;
    }

    // Second pass: accumulate dQ in FP32.
    for (uint kj = kr.x; kj < kr.y; ++kj) {
        size_t kv_off = (size_t(kj) * size_t(p.kv_heads) + size_t(kvh)) * size_t(hd);
        float dot_qk = 0.0f;
        float dot_dov = 0.0f;
        for (uint i = tid; i < hd; i += 256u) {
            dot_qk = fma(q_s[i], bf16_to_f32(k[kv_off + i]), dot_qk);
            dot_dov = fma(do_s[i], bf16_to_f32(v[kv_off + i]), dot_dov);
        }
        threadgroup float sg_dp[8];
        float s1 = simd_sum(dot_qk);
        float s2 = simd_sum(dot_dov);
        if (lane == 0u) {
            sg_buf[sg] = s1;
            sg_dp[sg] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot_qk = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
            float tot_dp = simd_sum((lane < 8u) ? sg_dp[lane] : 0.0f);
            if (lane == 0u) {
                float prob = exp(tot_qk * p.scale - lse_val);
                shared_scalar = prob * (tot_dp - delta_val) * p.scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ds = shared_scalar;
        for (uint i = tid; i < hd; i += 256u) {
            dq_s[i] = fma(ds, bf16_to_f32(k[kv_off + i]), dq_s[i]);
        }
    }

    for (uint i = tid; i < hd; i += 256u) {
        dq[q_off + i] = f32_to_bf16(dq_s[i]);
    }
}

/// Pass B: Computes exact FP32 `dk_f32[kv_len, kv_heads, D]` and `dv_f32[kv_len, kv_heads, D]`
/// (zero atomics, native GQA reduction, optional `accumulate_kv != 0` for KV-sharing layers).
/// Grid (threadgroups): (1, kv_len, kv_heads), Threadgroup: (256, 1, 1).
kernel void sdpa_bwd_dkv_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device const bf16_t* do_in [[buffer(3)]],
    device const float* lse_in [[buffer(4)]],
    device const float* delta_in [[buffer(5)]],
    device float* dk_f32 [[buffer(6)]],
    device float* dv_f32 [[buffer(7)]],
    constant SdpaBwdParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint kj = tgid.y;
    uint kvh = tgid.z;
    if (kj >= p.kv_len || kvh >= p.kv_heads) return;

    uint hd = p.head_dim;
    uint gqa_ratio = p.n_heads / p.kv_heads;
    uint h_start = kvh * gqa_ratio;
    uint h_end = h_start + gqa_ratio;
    size_t kv_off = (size_t(kj) * size_t(p.kv_heads) + size_t(kvh)) * size_t(hd);

    threadgroup float k_s[512];
    threadgroup float v_s[512];
    threadgroup float dk_s[512];
    threadgroup float dv_s[512];
    threadgroup float sg_qk[8];
    threadgroup float sg_dp[8];
    threadgroup float prob_s;
    threadgroup float ds_s;

    uint lane = tid & 31u;
    uint sg = tid >> 5;

    for (uint i = tid; i < hd; i += 256u) {
        k_s[i] = bf16_to_f32(k[kv_off + i]);
        v_s[i] = bf16_to_f32(v[kv_off + i]);
        dk_s[i] = 0.0f;
        dv_s[i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint2 qr = sdpa_q_range(kj, p);
    for (uint h = h_start; h < h_end; ++h) {
        for (uint qi = qr.x; qi < qr.y; ++qi) {
            size_t q_off = (size_t(qi) * size_t(p.n_heads) + size_t(h)) * size_t(hd);
            float dot_qk = 0.0f;
            float dot_dov = 0.0f;
            for (uint i = tid; i < hd; i += 256u) {
                dot_qk = fma(bf16_to_f32(q[q_off + i]), k_s[i], dot_qk);
                dot_dov = fma(bf16_to_f32(do_in[q_off + i]), v_s[i], dot_dov);
            }
            float s1 = simd_sum(dot_qk);
            float s2 = simd_sum(dot_dov);
            if (lane == 0u) {
                sg_qk[sg] = s1;
                sg_dp[sg] = s2;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot_qk = simd_sum((lane < 8u) ? sg_qk[lane] : 0.0f);
                float tot_dp = simd_sum((lane < 8u) ? sg_dp[lane] : 0.0f);
                if (lane == 0u) {
                    size_t stat_idx = size_t(qi) * size_t(p.n_heads) + size_t(h);
                    float prob = exp(tot_qk * p.scale - lse_in[stat_idx]);
                    prob_s = prob;
                    ds_s = prob * (tot_dp - delta_in[stat_idx]) * p.scale;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float prob = prob_s;
            float ds = ds_s;
            for (uint i = tid; i < hd; i += 256u) {
                dv_s[i] = fma(prob, bf16_to_f32(do_in[q_off + i]), dv_s[i]);
                dk_s[i] = fma(ds, bf16_to_f32(q[q_off + i]), dk_s[i]);
            }
        }
    }

    for (uint i = tid; i < hd; i += 256u) {
        if (p.accumulate_kv != 0u) {
            dk_f32[kv_off + i] += dk_s[i];
            dv_f32[kv_off + i] += dv_s[i];
        } else {
            dk_f32[kv_off + i] = dk_s[i];
            dv_f32[kv_off + i] = dv_s[i];
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
/// Zero-barrier register-resident `bfloat4` SDPA backward Pass A (`head_dim in {128, 256, 384, 512}`).
/// 1 simdgroup (32 lanes) per `(qi, h)`, 4 simdgroups per threadgroup -> ZERO barriers, ZERO SMEM.
/// Grid (threadgroups): (1, ceil(q_len / 4), n_heads), Threadgroup: (32, 4, 1).
kernel void sdpa_bwd_dq_lse_bf16_vec4(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* o [[buffer(3)]],
    device const bfloat* do_in [[buffer(4)]],
    device bfloat* dq [[buffer(5)]],
    device float* lse_out [[buffer(6)]],
    device float* delta_out [[buffer(7)]],
    constant SdpaBwdParams& p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint qi = tgid.y * 4u + sg_id;
    uint h = tgid.z;
    if (qi >= p.q_len || h >= p.n_heads) return;

    uint hd = p.head_dim;
    uint v4_per_lane = (hd >> 2) >> 5;
    uint gqa_ratio = p.n_heads / p.kv_heads;
    uint kvh = h / gqa_ratio;
    size_t q_off = (size_t(qi) * size_t(p.n_heads) + size_t(h)) * size_t(hd);

    const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(q + q_off);
    const device bfloat4* o4 = reinterpret_cast<const device bfloat4*>(o + q_off);
    const device bfloat4* do4 = reinterpret_cast<const device bfloat4*>(do_in + q_off);

    float4 q_reg[4];
    float4 do_reg[4];
    float4 dq_reg[4];
    float d_dot = 0.0f;
    for (uint j = 0u; j < v4_per_lane; ++j) {
        uint idx = lane + j * 32u;
        q_reg[j] = float4(q4[idx]);
        do_reg[j] = float4(do4[idx]);
        float4 ov = float4(o4[idx]);
        dq_reg[j] = float4(0.0f);
        d_dot += dot(do_reg[j], ov);
    }
    float delta_val = simd_sum(d_dot);

    uint2 kr = sdpa_k_range(qi, p);
    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (uint kj = kr.x; kj < kr.y; ++kj) {
        size_t kv_off = (size_t(kj) * size_t(p.kv_heads) + size_t(kvh)) * size_t(hd);
        const device bfloat4* k4 = reinterpret_cast<const device bfloat4*>(k + kv_off);
        float dot_qk = 0.0f;
        for (uint j = 0u; j < v4_per_lane; ++j) {
            dot_qk += dot(q_reg[j], float4(k4[lane + j * 32u]));
        }
        float score = simd_sum(dot_qk) * p.scale;
        float m_new = (kj == kr.x) ? score : max(m_max, score);
        float alpha = (kj == kr.x) ? 0.0f : exp(m_max - m_new);
        l_sum = fma(l_sum, alpha, exp(score - m_new));
        m_max = m_new;
    }

    float lse_val = (kr.y > kr.x) ? (m_max + log(l_sum)) : 0.0f;
    if (lane == 0u) {
        size_t stat_idx = size_t(qi) * size_t(p.n_heads) + size_t(h);
        lse_out[stat_idx] = lse_val;
        delta_out[stat_idx] = delta_val;
    }

    for (uint kj = kr.x; kj < kr.y; ++kj) {
        size_t kv_off = (size_t(kj) * size_t(p.kv_heads) + size_t(kvh)) * size_t(hd);
        const device bfloat4* k4 = reinterpret_cast<const device bfloat4*>(k + kv_off);
        const device bfloat4* v4 = reinterpret_cast<const device bfloat4*>(v + kv_off);
        float dot_qk = 0.0f;
        float dot_dov = 0.0f;
        float4 k_tmp[4];
        for (uint j = 0u; j < v4_per_lane; ++j) {
            uint idx = lane + j * 32u;
            k_tmp[j] = float4(k4[idx]);
            dot_qk += dot(q_reg[j], k_tmp[j]);
            dot_dov += dot(do_reg[j], float4(v4[idx]));
        }
        float score = simd_sum(dot_qk) * p.scale;
        float dp = simd_sum(dot_dov);
        float prob = exp(score - lse_val);
        float ds = prob * (dp - delta_val) * p.scale;
        for (uint j = 0u; j < v4_per_lane; ++j) {
            dq_reg[j] = fma(ds, k_tmp[j], dq_reg[j]);
        }
    }

    device bfloat4* dq4 = reinterpret_cast<device bfloat4*>(dq + q_off);
    for (uint j = 0u; j < v4_per_lane; ++j) {
        dq4[lane + j * 32u] = bfloat4(dq_reg[j]);
    }
}

/// Zero-barrier register-resident `bfloat4` SDPA backward Pass B (`head_dim in {128, 256, 384, 512}`).
/// 1 simdgroup (32 lanes) per `(kj, kvh)`, 4 simdgroups per threadgroup -> ZERO barriers, ZERO SMEM.
/// Grid (threadgroups): (1, ceil(kv_len / 4), kv_heads), Threadgroup: (32, 4, 1).
kernel void sdpa_bwd_dkv_bf16_vec4(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* do_in [[buffer(3)]],
    device const float* lse_in [[buffer(4)]],
    device const float* delta_in [[buffer(5)]],
    device float* dk_f32 [[buffer(6)]],
    device float* dv_f32 [[buffer(7)]],
    constant SdpaBwdParams& p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint kj = tgid.y * 4u + sg_id;
    uint kvh = tgid.z;
    if (kj >= p.kv_len || kvh >= p.kv_heads) return;

    uint hd = p.head_dim;
    uint v4_per_lane = (hd >> 2) >> 5;
    uint gqa_ratio = p.n_heads / p.kv_heads;
    uint h_start = kvh * gqa_ratio;
    uint h_end = h_start + gqa_ratio;
    size_t kv_off = (size_t(kj) * size_t(p.kv_heads) + size_t(kvh)) * size_t(hd);

    const device bfloat4* k4 = reinterpret_cast<const device bfloat4*>(k + kv_off);
    const device bfloat4* v4 = reinterpret_cast<const device bfloat4*>(v + kv_off);

    float4 k_reg[4];
    float4 v_reg[4];
    float4 dk_reg[4];
    float4 dv_reg[4];
    for (uint j = 0u; j < v4_per_lane; ++j) {
        uint idx = lane + j * 32u;
        k_reg[j] = float4(k4[idx]);
        v_reg[j] = float4(v4[idx]);
        dk_reg[j] = float4(0.0f);
        dv_reg[j] = float4(0.0f);
    }

    uint2 qr = sdpa_q_range(kj, p);
    for (uint h = h_start; h < h_end; ++h) {
        for (uint qi = qr.x; qi < qr.y; ++qi) {
            size_t q_off = (size_t(qi) * size_t(p.n_heads) + size_t(h)) * size_t(hd);
            const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(q + q_off);
            const device bfloat4* do4 = reinterpret_cast<const device bfloat4*>(do_in + q_off);
            float dot_qk = 0.0f;
            float dot_dov = 0.0f;
            float4 q_tmp[4];
            float4 do_tmp[4];
            for (uint j = 0u; j < v4_per_lane; ++j) {
                uint idx = lane + j * 32u;
                q_tmp[j] = float4(q4[idx]);
                do_tmp[j] = float4(do4[idx]);
                dot_qk += dot(q_tmp[j], k_reg[j]);
                dot_dov += dot(do_tmp[j], v_reg[j]);
            }
            size_t stat_idx = size_t(qi) * size_t(p.n_heads) + size_t(h);
            float prob = exp(simd_sum(dot_qk) * p.scale - lse_in[stat_idx]);
            float ds = prob * (simd_sum(dot_dov) - delta_in[stat_idx]) * p.scale;
            for (uint j = 0u; j < v4_per_lane; ++j) {
                dk_reg[j] = fma(ds, q_tmp[j], dk_reg[j]);
                dv_reg[j] = fma(prob, do_tmp[j], dv_reg[j]);
            }
        }
    }

    device float4* dk4 = reinterpret_cast<device float4*>(dk_f32 + kv_off);
    device float4* dv4 = reinterpret_cast<device float4*>(dv_f32 + kv_off);
    for (uint j = 0u; j < v4_per_lane; ++j) {
        uint idx = lane + j * 32u;
        if (p.accumulate_kv != 0u) {
            dk4[idx] = dk4[idx] + dk_reg[j];
            dv4[idx] = dv4[idx] + dv_reg[j];
        } else {
            dk4[idx] = dk_reg[j];
            dv4[idx] = dv_reg[j];
        }
    }
}
#endif

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX FlashAttention-2 SDPA backward Pass A (`head_dim in {64, 128, 256, 384, 512}`).
/// Computes exact FP32 `lse`, `delta`, and `dq` via direct-device `matmul2d` (`BQ=32, BK=64`).
/// Grid (threadgroups): (ceil(head_dim / 256), ceil(q_len / 32), n_heads), Threadgroup: (128, 1, 1).
kernel void sdpa_bwd_dq_lse_nax_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* o [[buffer(3)]],
    device const bfloat* do_in [[buffer(4)]],
    device bfloat* dq [[buffer(5)]],
    device float* lse_out [[buffer(6)]],
    device float* delta_out [[buffer(7)]],
    constant SdpaBwdParams& p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 64u;
    constexpr uint BD = 64u;

    uint d_chunk_base = tgid.x * 256u;
    uint q0 = tgid.y * BQ;
    uint h = tgid.z;
    if (d_chunk_base >= p.head_dim || q0 >= p.q_len || h >= p.n_heads) return;

    uint hd = p.head_dim;
    uint gqa_ratio = p.n_heads / p.kv_heads;
    uint kvh = h / gqa_ratio;
    size_t q_stride = size_t(p.n_heads) * size_t(hd);
    size_t kv_stride = size_t(p.kv_heads) * size_t(hd);
    uint d_out_chunks = min(4u, (hd - d_chunk_base) / BD);
    int q_rem = int(min(BQ, p.q_len - q0));

    // Compute delta[row] = dot(dO[gq, h], O[gq, h]) across 8 rows per simdgroup.
    float delta_row[8];
    float m_row[8];
    float l_row[8];
    uint k_tile_min = p.kv_len;
    uint k_tile_max = 0u;
    for (uint r = 0u; r < 8u; ++r) {
        uint gq = q0 + sg_id * 8u + r;
        m_row[r] = -1e30f;
        l_row[r] = 0.0f;
        if (gq < p.q_len) {
            uint2 kr = sdpa_k_range(gq, p);
            k_tile_min = min(k_tile_min, kr.x);
            k_tile_max = max(k_tile_max, kr.y);
            size_t roff = size_t(gq) * q_stride + size_t(h) * size_t(hd);
            float d_dot = 0.0f;
            for (uint c = lane; c < hd; c += 32u) {
                d_dot = fma(float(do_in[roff + c]), float(o[roff + c]), d_dot);
            }
            delta_row[r] = simd_sum(d_dot);
        } else {
            delta_row[r] = 0.0f;
        }
    }
    // Synchronize k_tile_min / k_tile_max across all 4 simdgroups
    threadgroup uint sKBounds[8];
    if (lane == 0u) {
        sKBounds[sg_id] = k_tile_min;
        sKBounds[4u + sg_id] = k_tile_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint k_start_all = min(min(sKBounds[0], sKBounds[1]), min(sKBounds[2], sKBounds[3]));
    uint k_end_all = max(max(sKBounds[4], sKBounds[5]), max(sKBounds[6], sKBounds[7]));
    k_start_all = (k_start_all / BK) * BK;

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

    threadgroup float sS[BQ * BK];
    threadgroup float sDP[BQ * BK];
    threadgroup bfloat sDS[BQ * BK];
    auto tS = TgF32Tensor(sS, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});
    auto tDP = TgF32Tensor(sDP, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});
    auto tDS = TgBf16Tensor(sDS, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});

    device bfloat* q_base = const_cast<device bfloat*>(q) + size_t(q0) * q_stride + size_t(h) * size_t(hd);
    device bfloat* do_base = const_cast<device bfloat*>(do_in) + size_t(q0) * q_stride + size_t(h) * size_t(hd);
    device bfloat* k_head = const_cast<device bfloat*>(k) + size_t(kvh) * size_t(hd);
    device bfloat* v_head = const_cast<device bfloat*>(v) + size_t(kvh) * size_t(hd);

    // Sub-pass 1: exact FP32 LSE via NAX `Q @ K^T`
    for (uint k0 = k_start_all; k0 < k_end_all; k0 += BK) {
        int k_rem = int(min(BK, k_end_all - k0));
        auto cS = mm_qk.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] = 0.0f;
        }
        device bfloat* k_tile = k_head + size_t(k0) * kv_stride;
        for (uint d0 = 0u; d0 < hd; d0 += BD) {
            auto tQ = DevBf16Tensor(q_base + d0, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(q_stride)});
            auto tK = DevBf16Tensor(k_tile + d0, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(kv_stride)});
            mm_qk.run(tQ, tK, cS);
        }
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_id * 8u + r;
            uint gq = q0 + row;
            if (gq >= p.q_len) continue;
            uint2 kr = sdpa_k_range(gq, p);
            uint gk0 = k0 + lane;
            uint gk1 = k0 + 32u + lane;
            bool v0 = (gk0 >= kr.x && gk0 < kr.y);
            bool v1 = (gk1 >= kr.x && gk1 < kr.y);
            float sc0 = v0 ? (sS[row * BK + lane] * p.scale) : -1e30f;
            float sc1 = v1 ? (sS[row * BK + 32u + lane] * p.scale) : -1e30f;
            float tile_max = simd_max(max(sc0, sc1));
            if (tile_max > -1e29f) {
                float m_new = max(m_row[r], tile_max);
                float alpha = (m_row[r] > -1e29f) ? exp(m_row[r] - m_new) : 0.0f;
                float pv0 = v0 ? exp(sc0 - m_new) : 0.0f;
                float pv1 = v1 ? exp(sc1 - m_new) : 0.0f;
                l_row[r] = fma(l_row[r], alpha, simd_sum(pv0 + pv1));
                m_row[r] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float lse_row[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint gq = q0 + sg_id * 8u + r;
        float lv = (l_row[r] > 0.0f) ? (m_row[r] + log(l_row[r])) : 0.0f;
        lse_row[r] = lv;
        if (tgid.x == 0u && lane == 0u && gq < p.q_len) {
            size_t stat_idx = size_t(gq) * size_t(p.n_heads) + size_t(h);
            lse_out[stat_idx] = lv;
            delta_out[stat_idx] = delta_row[r];
        }
    }

    // Sub-pass 2: accumulate `dQ[32, d_out_chunks*64] += dS[32, 64] @ K[64, d_out_chunks*64]`
    auto cDQ0 = mm_dsk.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cDQ1 = mm_dsk.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cDQ2 = mm_dsk.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    auto cDQ3 = mm_dsk.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cDQ0.get_capacity(); ++i) {
        if (cDQ0.is_valid_element(i)) {
            cDQ0[i] = 0.0f;
            cDQ1[i] = 0.0f;
            cDQ2[i] = 0.0f;
            cDQ3[i] = 0.0f;
        }
    }

    for (uint k0 = k_start_all; k0 < k_end_all; k0 += BK) {
        int k_rem = int(min(BK, k_end_all - k0));
        auto cS = mm_qk.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
        auto cDP = mm_qk.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                cS[i] = 0.0f;
                cDP[i] = 0.0f;
            }
        }
        device bfloat* k_tile = k_head + size_t(k0) * kv_stride;
        device bfloat* v_tile = v_head + size_t(k0) * kv_stride;
        for (uint d0 = 0u; d0 < hd; d0 += BD) {
            auto tQ = DevBf16Tensor(q_base + d0, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(q_stride)});
            auto tK = DevBf16Tensor(k_tile + d0, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(kv_stride)});
            auto tDO = DevBf16Tensor(do_base + d0, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(q_stride)});
            auto tV = DevBf16Tensor(v_tile + d0, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(kv_stride)});
            mm_qk.run(tQ, tK, cS);
            mm_qk.run(tDO, tV, cDP);
        }
        cS.store(tS);
        cDP.store(tDP);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_id * 8u + r;
            uint gq = q0 + row;
            uint2 kr = (gq < p.q_len) ? sdpa_k_range(gq, p) : uint2(0u, 0u);
            uint gk0 = k0 + lane;
            uint gk1 = k0 + 32u + lane;
            float ds0 = 0.0f;
            float ds1 = 0.0f;
            if (gq < p.q_len && gk0 >= kr.x && gk0 < kr.y) {
                float prob = exp(sS[row * BK + lane] * p.scale - lse_row[r]);
                ds0 = prob * (sDP[row * BK + lane] - delta_row[r]) * p.scale;
            }
            if (gq < p.q_len && gk1 >= kr.x && gk1 < kr.y) {
                float prob = exp(sS[row * BK + 32u + lane] * p.scale - lse_row[r]);
                ds1 = prob * (sDP[row * BK + 32u + lane] - delta_row[r]) * p.scale;
            }
            sDS[row * BK + lane] = bfloat(ds0);
            sDS[row * BK + 32u + lane] = bfloat(ds1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* k_out_tile = k_tile + d_chunk_base;
        {
            auto tK0 = DevBf16Tensor(k_out_tile, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(kv_stride)});
            mm_dsk.run(tDS, tK0, cDQ0);
        }
        if (d_out_chunks > 1u) {
            auto tK1 = DevBf16Tensor(k_out_tile + BD, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(kv_stride)});
            mm_dsk.run(tDS, tK1, cDQ1);
        }
        if (d_out_chunks > 2u) {
            auto tK2 = DevBf16Tensor(k_out_tile + 2u * BD, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(kv_stride)});
            mm_dsk.run(tDS, tK2, cDQ2);
        }
        if (d_out_chunks > 3u) {
            auto tK3 = DevBf16Tensor(k_out_tile + 3u * BD, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(kv_stride)});
            mm_dsk.run(tDS, tK3, cDQ3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device bfloat* dq_base = dq + size_t(q0) * q_stride + size_t(h) * size_t(hd) + d_chunk_base;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cDQ0.get_capacity(); ++i) {
        if (cDQ0.is_valid_element(i)) {
            auto coord = cDQ0.get_multidimensional_index(i);
            uint row = uint(coord[1]);
            uint col = uint(coord[0]);
            if (q0 + row < p.q_len) {
                size_t roff = size_t(row) * q_stride + size_t(col);
                dq_base[roff] = bfloat(cDQ0[i]);
                if (d_out_chunks > 1u) dq_base[roff + BD] = bfloat(cDQ1[i]);
                if (d_out_chunks > 2u) dq_base[roff + 2u * BD] = bfloat(cDQ2[i]);
                if (d_out_chunks > 3u) dq_base[roff + 3u * BD] = bfloat(cDQ3[i]);
            }
        }
    }
}

/// Metal 4 NAX FlashAttention-2 SDPA backward Pass B (`head_dim in {64, 128, 256, 384, 512}`).
/// Computes atomic-free FP32 `dk_f32` and `dv_f32` via direct-device `matmul2d` (`BK=16, BQ=64`),
/// with native GQA reduction and optional `accumulate_kv != 0` for KV-sharing layers.
/// Grid (threadgroups): (ceil(head_dim / 256), ceil(kv_len / 16), kv_heads), Threadgroup: (128, 1, 1).
kernel void sdpa_bwd_dkv_nax_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* do_in [[buffer(3)]],
    device const float* lse_in [[buffer(4)]],
    device const float* delta_in [[buffer(5)]],
    device float* dk_f32 [[buffer(6)]],
    device float* dv_f32 [[buffer(7)]],
    constant SdpaBwdParams& p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BK = 16u;
    constexpr uint BQ = 64u;
    constexpr uint BD = 64u;

    uint d_chunk_base = tgid.x * 256u;
    uint k0 = tgid.y * BK;
    uint kvh = tgid.z;
    if (d_chunk_base >= p.head_dim || k0 >= p.kv_len || kvh >= p.kv_heads) return;

    uint hd = p.head_dim;
    uint gqa_ratio = p.n_heads / p.kv_heads;
    uint h_start = kvh * gqa_ratio;
    uint h_end = h_start + gqa_ratio;
    size_t q_stride = size_t(p.n_heads) * size_t(hd);
    size_t kv_stride = size_t(p.kv_heads) * size_t(hd);
    uint d_out_chunks = min(4u, (hd - d_chunk_base) / BD);
    int k_rem = int(min(BK, p.kv_len - k0));

    uint q_start_all = p.q_len;
    uint q_end_all = 0u;
    for (uint r = 0u; r < BK; ++r) {
        uint gk = k0 + r;
        if (gk < p.kv_len) {
            uint2 qr = sdpa_q_range(gk, p);
            q_start_all = min(q_start_all, qr.x);
            q_end_all = max(q_end_all, qr.y);
        }
    }
    q_start_all = (q_start_all / BQ) * BQ;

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

    threadgroup float sST[BK * BQ];
    threadgroup float sDPT[BK * BQ];
    threadgroup bfloat sPT[BK * BQ];
    threadgroup bfloat sDST[BK * BQ];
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
            cDK0[i] = 0.0f; cDK1[i] = 0.0f; cDK2[i] = 0.0f; cDK3[i] = 0.0f;
            cDV0[i] = 0.0f; cDV1[i] = 0.0f; cDV2[i] = 0.0f; cDV3[i] = 0.0f;
        }
    }

    device bfloat* k_base = const_cast<device bfloat*>(k) + size_t(k0) * kv_stride + size_t(kvh) * size_t(hd);
    device bfloat* v_base = const_cast<device bfloat*>(v) + size_t(k0) * kv_stride + size_t(kvh) * size_t(hd);

    for (uint h = h_start; h < h_end; ++h) {
        device bfloat* q_head = const_cast<device bfloat*>(q) + size_t(h) * size_t(hd);
        device bfloat* do_head = const_cast<device bfloat*>(do_in) + size_t(h) * size_t(hd);

        for (uint q0 = q_start_all; q0 < q_end_all; q0 += BQ) {
            int q_rem = int(min(BQ, q_end_all - q0));
            auto cST = mm_kq.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
            auto cDPT = mm_kq.template get_destination_cooperative_tensor<DevBf16Tensor, DevBf16Tensor, float>();
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < cST.get_capacity(); ++i) {
                if (cST.is_valid_element(i)) {
                    cST[i] = 0.0f;
                    cDPT[i] = 0.0f;
                }
            }
            device bfloat* q_tile = q_head + size_t(q0) * q_stride;
            device bfloat* do_tile = do_head + size_t(q0) * q_stride;
            for (uint d0 = 0u; d0 < hd; d0 += BD) {
                auto tK = DevBf16Tensor(k_base + d0, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(kv_stride)});
                auto tQ = DevBf16Tensor(q_tile + d0, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(q_stride)});
                auto tV = DevBf16Tensor(v_base + d0, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(kv_stride)});
                auto tDO = DevBf16Tensor(do_tile + d0, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(q_stride)});
                mm_kq.run(tK, tQ, cST);
                mm_kq.run(tV, tDO, cDPT);
            }
            cST.store(tST);
            cDPT.store(tDPT);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 4 rows per simdgroup (BK=16), 2 query cols per lane (BQ=64)
            uint gq0 = q0 + lane;
            uint gq1 = q0 + 32u + lane;
            float lse0 = (gq0 < p.q_len) ? lse_in[size_t(gq0) * size_t(p.n_heads) + size_t(h)] : 0.0f;
            float del0 = (gq0 < p.q_len) ? delta_in[size_t(gq0) * size_t(p.n_heads) + size_t(h)] : 0.0f;
            float lse1 = (gq1 < p.q_len) ? lse_in[size_t(gq1) * size_t(p.n_heads) + size_t(h)] : 0.0f;
            float del1 = (gq1 < p.q_len) ? delta_in[size_t(gq1) * size_t(p.n_heads) + size_t(h)] : 0.0f;

            for (uint r = 0u; r < 4u; ++r) {
                uint row = sg_id * 4u + r;
                uint gk = k0 + row;
                uint2 qr = (gk < p.kv_len) ? sdpa_q_range(gk, p) : uint2(0u, 0u);
                float p0 = 0.0f, ds0 = 0.0f;
                float p1 = 0.0f, ds1 = 0.0f;
                if (gk < p.kv_len && gq0 >= qr.x && gq0 < qr.y) {
                    p0 = exp(sST[row * BQ + lane] * p.scale - lse0);
                    ds0 = p0 * (sDPT[row * BQ + lane] - del0) * p.scale;
                }
                if (gk < p.kv_len && gq1 >= qr.x && gq1 < qr.y) {
                    p1 = exp(sST[row * BQ + 32u + lane] * p.scale - lse1);
                    ds1 = p1 * (sDPT[row * BQ + 32u + lane] - del1) * p.scale;
                }
                sPT[row * BQ + lane] = bfloat(p0);
                sPT[row * BQ + 32u + lane] = bfloat(p1);
                sDST[row * BQ + lane] = bfloat(ds0);
                sDST[row * BQ + 32u + lane] = bfloat(ds1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device bfloat* q_out = q_tile + d_chunk_base;
            device bfloat* do_out = do_tile + d_chunk_base;
            {
                auto tQ0 = DevBf16Tensor(q_out, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(q_stride)});
                auto tDO0 = DevBf16Tensor(do_out, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(q_stride)});
                mm_acc.run(tDST, tQ0, cDK0);
                mm_acc.run(tPT, tDO0, cDV0);
            }
            if (d_out_chunks > 1u) {
                auto tQ1 = DevBf16Tensor(q_out + BD, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(q_stride)});
                auto tDO1 = DevBf16Tensor(do_out + BD, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(q_stride)});
                mm_acc.run(tDST, tQ1, cDK1);
                mm_acc.run(tPT, tDO1, cDV1);
            }
            if (d_out_chunks > 2u) {
                auto tQ2 = DevBf16Tensor(q_out + 2u * BD, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(q_stride)});
                auto tDO2 = DevBf16Tensor(do_out + 2u * BD, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(q_stride)});
                mm_acc.run(tDST, tQ2, cDK2);
                mm_acc.run(tPT, tDO2, cDV2);
            }
            if (d_out_chunks > 3u) {
                auto tQ3 = DevBf16Tensor(q_out + 3u * BD, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(q_stride)});
                auto tDO3 = DevBf16Tensor(do_out + 3u * BD, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(q_stride)});
                mm_acc.run(tDST, tQ3, cDK3);
                mm_acc.run(tPT, tDO3, cDV3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device float* dk_base = dk_f32 + size_t(k0) * kv_stride + size_t(kvh) * size_t(hd) + d_chunk_base;
    device float* dv_base = dv_f32 + size_t(k0) * kv_stride + size_t(kvh) * size_t(hd) + d_chunk_base;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cDK0.get_capacity(); ++i) {
        if (cDK0.is_valid_element(i)) {
            auto coord = cDK0.get_multidimensional_index(i);
            uint row = uint(coord[1]);
            uint col = uint(coord[0]);
            if (k0 + row < p.kv_len) {
                size_t roff = size_t(row) * kv_stride + size_t(col);
                if (p.accumulate_kv != 0u) {
                    dk_base[roff] += cDK0[i];
                    dv_base[roff] += cDV0[i];
                    if (d_out_chunks > 1u) { dk_base[roff + BD] += cDK1[i]; dv_base[roff + BD] += cDV1[i]; }
                    if (d_out_chunks > 2u) { dk_base[roff + 2u * BD] += cDK2[i]; dv_base[roff + 2u * BD] += cDV2[i]; }
                    if (d_out_chunks > 3u) { dk_base[roff + 3u * BD] += cDK3[i]; dv_base[roff + 3u * BD] += cDV3[i]; }
                } else {
                    dk_base[roff] = cDK0[i];
                    dv_base[roff] = cDV0[i];
                    if (d_out_chunks > 1u) { dk_base[roff + BD] = cDK1[i]; dv_base[roff + BD] = cDV1[i]; }
                    if (d_out_chunks > 2u) { dk_base[roff + 2u * BD] = cDK2[i]; dv_base[roff + 2u * BD] = cDV2[i]; }
                    if (d_out_chunks > 3u) { dk_base[roff + 3u * BD] = cDK3[i]; dv_base[roff + 3u * BD] = cDV3[i]; }
                }
            }
        }
    }
}
#endif

// ============================================================================
// 6. Fused Softcapped Readout / Cross-Entropy / Linear / Score(CE+EMD^2) Backward
//    Grid (threadgroups): (1, rows, 1), Threadgroup: (256, 1, 1)
// ============================================================================

inline float apply_softcap(float z, float c) {
    return (c > 0.0f) ? (tanh(z / c) * c) : z;
}

inline float softcap_deriv(float z, float c) {
    if (c <= 0.0f) return 1.0f;
    float t = tanh(z / c);
    return 1.0f - t * t;
}

kernel void readout_ce_bwd_bf16(
    device const bf16_t* logits_raw [[buffer(0)]],
    device const uint* targets [[buffer(1)]],
    device const float* row_weights [[buffer(2)]],
    device bf16_t* d_logits_raw [[buffer(3)]],
    device float* loss_out [[buffer(4)]],
    device float* logprob_out [[buffer(5)]],
    device float* entropy_out [[buffer(6)]],
    constant ReadoutCeBwdParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint r = tgid.y;
    if (r >= p.rows) return;
    size_t base = size_t(r) * size_t(p.vocab);
    uint target = targets[r];
    if (target == 0xFFFFFFFFu || target >= p.vocab) {
        if (tid == 0u) {
            loss_out[r] = 0.0f;
            logprob_out[r] = 0.0f;
            entropy_out[r] = 0.0f;
        }
        for (uint j = tid; j < p.vocab; j += 256u) {
            d_logits_raw[base + j] = f32_to_bf16(0.0f);
        }
        return;
    }
    float rw = row_weights[r];
    float inv_t = 1.0f / p.temperature;

    threadgroup float sg_buf[8];
    threadgroup float row_max_s;
    threadgroup float row_sum_s;
    threadgroup float row_ent_s;

    uint lane = tid & 31u;
    uint sg = tid >> 5;

    // 1. Row max of scaled softcapped logits
    float local_max = -1e30f;
    for (uint j = tid; j < p.vocab; j += 256u) {
        float s = apply_softcap(bf16_to_f32(logits_raw[base + j]), p.softcap) * inv_t;
        local_max = max(local_max, s);
    }
    float sm = simd_max(local_max);
    if (lane == 0u) sg_buf[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = simd_max((lane < 8u) ? sg_buf[lane] : -1e30f);
        if (lane == 0u) row_max_s = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = row_max_s;

    // 2. Sum of exp and unnormalized entropy term
    float local_sum = 0.0f;
    float local_s_exp = 0.0f;
    for (uint j = tid; j < p.vocab; j += 256u) {
        float s = apply_softcap(bf16_to_f32(logits_raw[base + j]), p.softcap) * inv_t;
        float e = exp(s - rmax);
        local_sum += e;
        local_s_exp = fma(e, s - rmax, local_s_exp);
    }
    float ss = simd_sum(local_sum);
    float se = simd_sum(local_s_exp);
    threadgroup float sg_ent[8];
    if (lane == 0u) {
        sg_buf[sg] = ss;
        sg_ent[sg] = se;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot_s = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        float tot_e = simd_sum((lane < 8u) ? sg_ent[lane] : 0.0f);
        if (lane == 0u) {
            row_sum_s = tot_s;
            row_ent_s = log(tot_s) - tot_e / tot_s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = 1.0f / row_sum_s;
    float lse = rmax + log(row_sum_s);

    if (p.mode == 2u && p.vocab <= 256u) {
        // Exact ordinal Score loss: CE + emd_weight * mean_k (CDF_k - 1[k >= target])^2
        threadgroup float probs_s[256];
        threadgroup float suffix_s[256];
        threadgroup float dot_ps_s;
        threadgroup float emd_loss_s;

        if (tid < p.vocab) {
            float s = apply_softcap(bf16_to_f32(logits_raw[base + tid]), p.softcap) * inv_t;
            probs_s[tid] = exp(s - rmax) * inv_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float cdf = 0.0f;
            float emd_sq = 0.0f;
            float g_cdf[256];
            for (uint j = 0u; j < p.vocab; ++j) {
                cdf += probs_s[j];
                float truth = (j >= target) ? 1.0f : 0.0f;
                float diff = cdf - truth;
                emd_sq += diff * diff;
                g_cdf[j] = (2.0f * p.emd_weight / float(p.vocab)) * diff;
            }
            float acc = 0.0f;
            float dot_ps = 0.0f;
            for (int j = int(p.vocab) - 1; j >= 0; --j) {
                acc += g_cdf[j];
                suffix_s[j] = acc;
                dot_ps = fma(probs_s[j], acc, dot_ps);
            }
            dot_ps_s = dot_ps;
            emd_loss_s = p.emd_weight * (emd_sq / float(p.vocab));
            float z_t = apply_softcap(bf16_to_f32(logits_raw[base + target]), p.softcap) * inv_t;
            float lp = z_t - lse;
            logprob_out[r] = lp;
            entropy_out[r] = row_ent_s;
            loss_out[r] = rw * (-lp + emd_loss_s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < p.vocab) {
            float z_raw = bf16_to_f32(logits_raw[base + tid]);
            float ind = (tid == target) ? 1.0f : 0.0f;
            float d_s = (probs_s[tid] - ind) + probs_s[tid] * (suffix_s[tid] - dot_ps_s);
            float d_z = rw * d_s * inv_t * softcap_deriv(z_raw, p.softcap);
            d_logits_raw[base + tid] = f32_to_bf16(d_z);
        }
        return;
    }

    // Mode 0: CrossEntropy (`rw * (-logprob[target])`, dL/d(s_j) = rw * (p_j - 1[j==target]))
    // Mode 1: Linear surrogate (`rw * logprob[target]`, dL/d(s_j) = rw * (1[j==target] - p_j))
    float sign = (p.mode == 1u) ? -1.0f : 1.0f;
    if (tid == 0u) {
        float z_t = apply_softcap(bf16_to_f32(logits_raw[base + target]), p.softcap) * inv_t;
        float lp = z_t - lse;
        logprob_out[r] = lp;
        entropy_out[r] = row_ent_s;
        loss_out[r] = (p.mode == 1u) ? (rw * lp) : (rw * (-lp));
    }

    for (uint j = tid; j < p.vocab; j += 256u) {
        float z_raw = bf16_to_f32(logits_raw[base + j]);
        float s = apply_softcap(z_raw, p.softcap) * inv_t;
        float prob = exp(s - rmax) * inv_sum;
        float ind = (j == target) ? 1.0f : 0.0f;
        float d_s = sign * rw * (prob - ind);
        float d_z = d_s * inv_t * softcap_deriv(z_raw, p.softcap);
        d_logits_raw[base + j] = f32_to_bf16(d_z);
    }
}

// ============================================================================
// 7. Fused FP32 AdamW Step (+ Optional Zero-Grad & BF16 Sync) + Grad Norm Sq
// ============================================================================

/// Grid (threads): (count, 1, 1), Threadgroup: (256, 1, 1)
kernel void adamw_step_f32(
    device float* param_f32 [[buffer(0)]],
    device float* grad_f32 [[buffer(1)]],
    device float* m_f32 [[buffer(2)]],
    device float* v_f32 [[buffer(3)]],
    device bf16_t* param_bf16 [[buffer(4)]],
    constant AdamWStepParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float g = grad_f32[gid] * p.grad_scale;
    float mi = fma(p.beta1, m_f32[gid], (1.0f - p.beta1) * g);
    float vi = fma(p.beta2, v_f32[gid], (1.0f - p.beta2) * g * g);
    m_f32[gid] = mi;
    v_f32[gid] = vi;

    float m_hat = mi / p.bc1;
    float v_hat = vi / p.bc2;
    float w = param_f32[gid];
    if (p.weight_decay > 0.0f) {
        w -= p.lr * p.weight_decay * w;
    }
    w -= p.lr * m_hat / (sqrt(v_hat) + p.eps);
    param_f32[gid] = w;

    if (p.zero_grad != 0u) {
        grad_f32[gid] = 0.0f;
    }
    if (p.sync_bf16 != 0u) {
        param_bf16[gid] = f32_to_bf16(w);
    }
}

/// Block-wise 8-bit quantized AdamW step (`BLOCK_SIZE = 256`, `clade:RES-233` P3):
/// - First moment `m` stored as signed `int8` (`[-127, 127]`) + per-block FP32 `m_absmax`.
/// - Second moment `sqrt(v)` stored as unsigned `uint8` (`[0, 255]`) + per-block FP32 `v_absmax`
///   (storing `sqrt(v)` preserves linear RMS dynamic range and guarantees `v >= 0`).
/// - Compresses optimizer momentum/variance state by `3.94x` (`8.0 -> 2.03 B/param`).
/// Grid (threadgroups): (ceil(count / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void adamw_step_q8_f32(
    device float* param_f32 [[buffer(0)]],
    device float* grad_f32 [[buffer(1)]],
    device char* m_q8 [[buffer(2)]],
    device float* m_absmax [[buffer(3)]],
    device uchar* v_q8 [[buffer(4)]],
    device float* v_absmax [[buffer(5)]],
    device bf16_t* param_bf16 [[buffer(6)]],
    constant AdamWStepParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    uint idx = tgid * 256u + tid;
    float m_sc_old = m_absmax[tgid] * (1.0f / 127.0f);
    float v_sc_old = v_absmax[tgid] * (1.0f / 255.0f);

    float mi = 0.0f;
    float svi = 0.0f;
    if (idx < p.count) {
        float m_prev = float(m_q8[idx]) * m_sc_old;
        float sv_prev = float(v_q8[idx]) * v_sc_old;
        float v_prev = sv_prev * sv_prev;

        float g = grad_f32[idx] * p.grad_scale;
        mi = fma(p.beta1, m_prev, (1.0f - p.beta1) * g);
        float vi = fma(p.beta2, v_prev, (1.0f - p.beta2) * g * g);
        svi = sqrt(max(vi, 0.0f));

        float m_hat = mi / p.bc1;
        float v_hat = vi / p.bc2;
        float w = param_f32[idx];
        if (p.weight_decay > 0.0f) {
            w -= p.lr * p.weight_decay * w;
        }
        w -= p.lr * m_hat / (sqrt(v_hat) + p.eps);
        param_f32[idx] = w;

        if (p.zero_grad != 0u) {
            grad_f32[idx] = 0.0f;
        }
        if (p.sync_bf16 != 0u) {
            param_bf16[idx] = f32_to_bf16(w);
        }
    }

    threadgroup float sg_m[8];
    threadgroup float sg_v[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float wm = simd_max(abs(mi));
    float wv = simd_max(svi);
    if (lane == 0u) {
        sg_m[sg] = wm;
        sg_v[sg] = wv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float bm = simd_max((lane < 8u) ? sg_m[lane] : 0.0f);
        float bv = simd_max((lane < 8u) ? sg_v[lane] : 0.0f);
        if (lane == 0u) {
            sg_m[0] = bm;
            sg_v[0] = bv;
            m_absmax[tgid] = bm;
            v_absmax[tgid] = bv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (idx < p.count) {
        float m_max = sg_m[0];
        float v_max = sg_v[0];
        int mq = (m_max > 0.0f) ? clamp(int(rint(mi * (127.0f / m_max))), -127, 127) : 0;
        int vq = (v_max > 0.0f) ? clamp(int(rint(svi * (255.0f / v_max))), 0, 255) : 0;
        m_q8[idx] = char(mq);
        v_q8[idx] = uchar(vq);
    }
}

/// Partial sum-of-squares reduction for global L2 gradient norm clipping.
/// Grid (threadgroups): (num_blocks, 1, 1), Threadgroup: (256, 1, 1).
kernel void grad_norm_sq_f32(
    device const float* grad_f32 [[buffer(0)]],
    device float* partial_sq [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]]
) {
    float acc = 0.0f;
    uint stride = num_tgs * 256u;
    for (uint i = tgid * 256u + tid; i < count; i += stride) {
        float g = grad_f32[i];
        acc = fma(g, g, acc);
    }
    threadgroup float sg_buf[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float s = simd_sum(acc);
    if (lane == 0u) sg_buf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) partial_sq[tgid] = tot;
    }
}

// ============================================================================
// 8. Zero-Materialization Fused QLoRA Affine Q4/Q8 Forward (NT) & Backward (NN)
//    (`clade:RES-233`, P1: Metal 4 NAX + portable fallback, zero HBM dequant)
// ============================================================================

template <int BITS>
static inline void qtrain_load8(device const uchar* row_bytes, uint k_idx, thread float (&w)[8]);

template <>
inline void qtrain_load8<4>(device const uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    uint packed = *reinterpret_cast<device const uint*>(row_bytes + (k_idx >> 1));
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
inline void qtrain_load8<8>(device const uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    device const uchar4* p4 = reinterpret_cast<device const uchar4*>(row_bytes + k_idx);
    uchar4 a = p4[0];
    uchar4 b = p4[1];
    w[0] = float(a.x); w[1] = float(a.y); w[2] = float(a.z); w[3] = float(a.w);
    w[4] = float(b.x); w[5] = float(b.y); w[6] = float(b.z); w[7] = float(b.w);
}

template <int BITS>
static inline float qtrain_load1(device const uchar* row_bytes, uint k_idx) {
    if (BITS == 4) {
        uchar b = row_bytes[k_idx >> 1];
        return float(((k_idx & 1u) == 0u) ? (b & 0xFu) : (b >> 4));
    }
    return float(row_bytes[k_idx]);
}

/// Fast small-M (`1 <= M <= 4`) fused QLoRA forward `Y[M, N] = beta*Y + alpha * X[M, K] @ W[N, K]^T`.
/// Grid (threadgroups): (ceil(N / 4), 1, 1), Threadgroup: (128, 1, 1).
template <int BITS>
static inline void qmv_nt_impl(
    device const bf16_t* x,
    device const uchar* w_q,
    device const bf16_t* scales,
    device const bf16_t* biases,
    device bf16_t* y,
    constant QuantTrainParams& p,
    uint tid,
    uint tgid_x
) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint row = tgid_x * 4u + sg;
    if (row >= p.n) return;

    uint g_shift = ctz(p.group_size);
    uint n_groups = p.k >> g_shift;
    size_t row_bytes = (size_t(p.k) * size_t(BITS)) >> 3;
    device const uchar* w_row = w_q + size_t(row) * row_bytes;
    device const bf16_t* s_row = scales + size_t(row) * size_t(n_groups);
    device const bf16_t* b_row = biases + size_t(row) * size_t(n_groups);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k_base = 0u; k_base < p.k; k_base += 256u) {
        uint k_idx = k_base + lane * 8u;
        if (k_idx < p.k) {
            float wv[8];
            qtrain_load8<BITS>(w_row, k_idx, wv);
            uint g_idx = k_idx >> g_shift;
            float sc = bf16_to_f32(s_row[g_idx]);
            float bi = bf16_to_f32(b_row[g_idx]);
            for (uint mi = 0u; mi < p.m; ++mi) {
                device const bf16_t* xp = x + size_t(mi) * size_t(p.k) + size_t(k_idx);
                float xv[8];
                float xsum = 0.0f;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) {
                    xv[i] = bf16_to_f32(xp[i]);
                    xsum += xv[i];
                }
                float d0 = fma(wv[0], xv[0], fma(wv[2], xv[2], fma(wv[4], xv[4], wv[6] * xv[6])));
                float d1 = fma(wv[1], xv[1], fma(wv[3], xv[3], fma(wv[5], xv[5], wv[7] * xv[7])));
                acc[mi] = fma(d0 + d1, sc, fma(xsum, bi, acc[mi]));
            }
        }
    }

    for (uint mi = 0u; mi < p.m; ++mi) {
        float tot = simd_sum(acc[mi]);
        if (lane == 0u) {
            size_t idx = size_t(mi) * size_t(p.n) + size_t(row);
            float out = p.alpha * tot;
            if (p.beta != 0.0f) {
                out = fma(p.beta, bf16_to_f32(y[idx]), out);
            }
            y[idx] = f32_to_bf16(out);
        }
    }
}

kernel void qmv_nt_4b_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* biases [[buffer(3)]],
    device bf16_t* y [[buffer(4)]],
    constant QuantTrainParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    qmv_nt_impl<4>(x, w_q, scales, biases, y, p, tid, tgid.x);
}

kernel void qmv_nt_8b_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* biases [[buffer(3)]],
    device bf16_t* y [[buffer(4)]],
    constant QuantTrainParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    qmv_nt_impl<8>(x, w_q, scales, biases, y, p, tid, tgid.x);
}

/// Fast `M == 1` fused QLoRA backward `dX[1, K] = beta*dX + alpha * dY[1, N] @ dequant(W[N, K])`.
/// Grid (threadgroups): (ceil(K / 64), 1, 1), Threadgroup: (8, 32, 1).
template <int BITS>
static inline void qmv_nn_impl(
    device const bf16_t* dy,
    device const uchar* w_q,
    device const bf16_t* scales,
    device const bf16_t* biases,
    device bf16_t* dx,
    constant QuantTrainParams& p,
    uint2 tid,
    uint tgid_x,
    threadgroup float* sAcc
) {
    uint tx = tid.x;
    uint ty = tid.y;
    uint k_base = tgid_x * 64u + tx * 8u;
    uint g_shift = ctz(p.group_size);
    uint n_groups = p.k >> g_shift;
    size_t row_bytes = (size_t(p.k) * size_t(BITS)) >> 3;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (k_base < p.k) {
        uint g_idx = k_base >> g_shift;
        for (uint n = ty; n < p.n; n += 32u) {
            float dyv = bf16_to_f32(dy[n]);
            float sc = bf16_to_f32(scales[size_t(n) * size_t(n_groups) + size_t(g_idx)]);
            float bi = bf16_to_f32(biases[size_t(n) * size_t(n_groups) + size_t(g_idx)]);
            float dy_sc = dyv * sc;
            float dy_bi = dyv * bi;
            float wv[8];
            qtrain_load8<BITS>(w_q + size_t(n) * row_bytes, k_base, wv);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                acc[i] = fma(dy_sc, wv[i], acc[i] + dy_bi);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        sAcc[ty * 64u + tx * 8u + i] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ty == 0u && k_base < p.k) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            float tot = 0.0f;
            for (uint r = 0u; r < 32u; ++r) {
                tot += sAcc[r * 64u + tx * 8u + i];
            }
            float out = p.alpha * tot;
            if (p.beta != 0.0f) {
                out = fma(p.beta, bf16_to_f32(dx[k_base + i]), out);
            }
            dx[k_base + i] = f32_to_bf16(out);
        }
    }
}

kernel void qmv_nn_4b_bf16(
    device const bf16_t* dy [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* biases [[buffer(3)]],
    device bf16_t* dx [[buffer(4)]],
    constant QuantTrainParams& p [[buffer(5)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float sAcc[32u * 64u];
    qmv_nn_impl<4>(dy, w_q, scales, biases, dx, p, tid, tgid.x, sAcc);
}

kernel void qmv_nn_8b_bf16(
    device const bf16_t* dy [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* biases [[buffer(3)]],
    device bf16_t* dx [[buffer(4)]],
    constant QuantTrainParams& p [[buffer(5)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup float sAcc[32u * 64u];
    qmv_nn_impl<8>(dy, w_q, scales, biases, dx, p, tid, tgid.x, sAcc);
}

/// Fused zero-materialization QLoRA forward `Y[M, N] = beta*Y + alpha * X[M, K] @ dequant(W[N, K])^T`.
/// Grid (threadgroups): (ceil(N / 64), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
template <int BITS>
static inline void qmm_nt_nax_impl(
    device const bfloat* x,
    device const uchar* w_q,
    device const bfloat* scales,
    device const bfloat* biases,
    device bfloat* y,
    constant QuantTrainParams& p,
    uint tid,
    uint2 tgid,
    threadgroup bfloat* sW
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    uint g_shift = ctz(p.group_size);
    uint n_groups = p.k >> g_shift;
    size_t row_bytes = (size_t(p.k) * size_t(BITS)) >> 3;

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));
    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, // X: [M, K]
        true,  // W: [N, K] transposed -> [K, N]
        true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, TgBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device bfloat* x_base = const_cast<device bfloat*>(x) + size_t(row0) * size_t(p.k);

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        int k_rem = int(min(BK, p.k - k0));
        uint g_idx = k0 >> g_shift;
        uint ln = tid >> 1;
        uint k_half = (tid & 1u) * 16u;
        uint gn = col0 + ln;
        if (gn < p.n) {
            float sc = float(scales[size_t(gn) * size_t(n_groups) + size_t(g_idx)]);
            float bi = float(biases[size_t(gn) * size_t(n_groups) + size_t(g_idx)]);
            device const uchar* wr = w_q + size_t(gn) * row_bytes;
            float w0[8], w1[8];
            qtrain_load8<BITS>(wr, k0 + k_half, w0);
            qtrain_load8<BITS>(wr, k0 + k_half + 8u, w1);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                sW[ln * BK + k_half + i] = bfloat(fma(sc, w0[i], bi));
                sW[ln * BK + k_half + 8u + i] = bfloat(fma(sc, w1[i], bi));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 16u; ++i) {
                sW[ln * BK + k_half + i] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tX = DevBf16Tensor(
            x_base + k0,
            dextents<int, 2>(k_rem, m_rem),
            array<int, 2>{1, int(p.k)}
        );
        auto tW = TgBf16Tensor(
            sW,
            dextents<int, 2>(k_rem, n_rem),
            array<int, 2>{1, int(BK)}
        );
        mm.run(tX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < p.m && gn < p.n) {
                size_t idx = size_t(gm) * size_t(p.n) + size_t(gn);
                float v = p.alpha * cT[i];
                if (p.beta != 0.0f) v = fma(p.beta, float(y[idx]), v);
                y[idx] = bfloat(v);
            }
        }
    }
}
#else
template <int BITS>
static inline void qmm_nt_portable_impl(
    device const bf16_t* x,
    device const uchar* w_q,
    device const bf16_t* scales,
    device const bf16_t* biases,
    device bf16_t* y,
    constant QuantTrainParams& p,
    uint tid,
    uint2 tgid,
    threadgroup float* sX,
    threadgroup float* sW
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint BK_P = BK + 1u;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    uint g_shift = ctz(p.group_size);
    uint n_groups = p.k >> g_shift;
    size_t row_bytes = (size_t(p.k) * size_t(BITS)) >> 3;

    uint tr = tid >> 3;
    uint tc = tid & 7u;
    float acc[2][8];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r)
        for (uint c = 0u; c < 8u; ++c)
            acc[r][c] = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            uint lr = idx >> 5;
            uint lk = idx & 31u;
            uint gr = row0 + lr;
            uint gk = k0 + lk;
            sX[lr * BK_P + lk] = (gr < p.m && gk < p.k) ? bf16_to_f32(x[size_t(gr) * size_t(p.k) + size_t(gk)]) : 0.0f;
        }
        uint g_idx = k0 >> g_shift;
        for (uint idx = tid; idx < BN * BK; idx += 128u) {
            uint ln = idx >> 5;
            uint lk = idx & 31u;
            uint gn = col0 + ln;
            uint gk = k0 + lk;
            if (gn < p.n && gk < p.k) {
                float sc = bf16_to_f32(scales[size_t(gn) * size_t(n_groups) + size_t(g_idx)]);
                float bi = bf16_to_f32(biases[size_t(gn) * size_t(n_groups) + size_t(g_idx)]);
                float q = qtrain_load1<BITS>(w_q + size_t(gn) * row_bytes, gk);
                sW[ln * BK_P + lk] = fma(sc, q, bi);
            } else {
                sW[ln * BK_P + lk] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < BK; ++kk) {
            float x0 = sX[(tr * 2u) * BK_P + kk];
            float x1 = sX[(tr * 2u + 1u) * BK_P + kk];
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 8u; ++c) {
                float wv = sW[(tc * 8u + c) * BK_P + kk];
                acc[0][c] = fma(x0, wv, acc[0][c]);
                acc[1][c] = fma(x1, wv, acc[1][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < 2u; ++r) {
        uint gm = row0 + tr * 2u + r;
        if (gm >= p.m) continue;
        for (uint c = 0u; c < 8u; ++c) {
            uint gn = col0 + tc * 8u + c;
            if (gn >= p.n) continue;
            size_t idx = size_t(gm) * size_t(p.n) + size_t(gn);
            float v = p.alpha * acc[r][c];
            if (p.beta != 0.0f) v = fma(p.beta, bf16_to_f32(y[idx]), v);
            y[idx] = f32_to_bf16(v);
        }
    }
}
#endif

kernel void qmm_nt_4b_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* biases [[buffer(3)]],
    device bf16_t* y [[buffer(4)]],
    constant QuantTrainParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    threadgroup bfloat sW[64u * 32u];
    qmm_nt_nax_impl<4>(x, w_q, scales, biases, y, p, tid, tgid, sW);
#else
    threadgroup float sX[32u * 33u];
    threadgroup float sW[64u * 33u];
    qmm_nt_portable_impl<4>(x, w_q, scales, biases, y, p, tid, tgid, sX, sW);
#endif
}

kernel void qmm_nt_8b_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* biases [[buffer(3)]],
    device bf16_t* y [[buffer(4)]],
    constant QuantTrainParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    threadgroup bfloat sW[64u * 32u];
    qmm_nt_nax_impl<8>(x, w_q, scales, biases, y, p, tid, tgid, sW);
#else
    threadgroup float sX[32u * 33u];
    threadgroup float sW[64u * 33u];
    qmm_nt_portable_impl<8>(x, w_q, scales, biases, y, p, tid, tgid, sX, sW);
#endif
}

/// Fused zero-materialization QLoRA backward `dX[M, K] = beta*dX + alpha * dY[M, N] @ dequant(W[N, K])`.
/// Grid (threadgroups): (ceil(K / 64), ceil(M / 32), 1), Threadgroup: (128, 1, 1).
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
template <int BITS>
static inline void qmm_nn_nax_impl(
    device const bfloat* dy,
    device const uchar* w_q,
    device const bfloat* scales,
    device const bfloat* biases,
    device bfloat* dx,
    constant QuantTrainParams& p,
    uint tid,
    uint2 tgid,
    threadgroup bfloat* sW
) {
    constexpr uint BM = 32u;
    constexpr uint BK_OUT = 64u;
    constexpr uint BN_RED = 32u;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BK_OUT;
    if (row0 >= p.m || col0 >= p.k) return;

    uint g_shift = ctz(p.group_size);
    uint n_groups = p.k >> g_shift;
    size_t row_bytes = (size_t(p.k) * size_t(BITS)) >> 3;

    int m_rem = int(min(BM, p.m - row0));
    int k_out_rem = int(min(BK_OUT, p.k - col0));
    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BK_OUT), int(BN_RED),
        false, // dY: [M, N]
        false, // W:  [N, K]
        true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevBf16Tensor, TgBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device bfloat* dy_base = const_cast<device bfloat*>(dy) + size_t(row0) * size_t(p.n);

    for (uint n0 = 0u; n0 < p.n; n0 += BN_RED) {
        int n_rem = int(min(BN_RED, p.n - n0));
        uint ln = tid >> 2;
        uint k_off = (tid & 3u) * 16u;
        uint gn = n0 + ln;
        uint gk = col0 + k_off;
        if (gn < p.n && gk < p.k) {
            uint g_idx = gk >> g_shift;
            float sc = float(scales[size_t(gn) * size_t(n_groups) + size_t(g_idx)]);
            float bi = float(biases[size_t(gn) * size_t(n_groups) + size_t(g_idx)]);
            device const uchar* wr = w_q + size_t(gn) * row_bytes;
            float w0[8], w1[8];
            qtrain_load8<BITS>(wr, gk, w0);
            qtrain_load8<BITS>(wr, gk + 8u, w1);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                sW[ln * BK_OUT + k_off + i] = bfloat(fma(sc, w0[i], bi));
                sW[ln * BK_OUT + k_off + 8u + i] = bfloat(fma(sc, w1[i], bi));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 16u; ++i) {
                sW[ln * BK_OUT + k_off + i] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tDY = DevBf16Tensor(
            dy_base + n0,
            dextents<int, 2>(n_rem, m_rem),
            array<int, 2>{1, int(p.n)}
        );
        auto tW = TgBf16Tensor(
            sW,
            dextents<int, 2>(k_out_rem, n_rem),
            array<int, 2>{1, int(BK_OUT)}
        );
        mm.run(tDY, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gk = col0 + uint(coord[0]);
            if (gm < p.m && gk < p.k) {
                size_t idx = size_t(gm) * size_t(p.k) + size_t(gk);
                float v = p.alpha * cT[i];
                if (p.beta != 0.0f) v = fma(p.beta, float(dx[idx]), v);
                dx[idx] = bfloat(v);
            }
        }
    }
}
#else
template <int BITS>
static inline void qmm_nn_portable_impl(
    device const bf16_t* dy,
    device const uchar* w_q,
    device const bf16_t* scales,
    device const bf16_t* biases,
    device bf16_t* dx,
    constant QuantTrainParams& p,
    uint tid,
    uint2 tgid,
    threadgroup float* sDY,
    threadgroup float* sW
) {
    constexpr uint BM = 32u;
    constexpr uint BK_OUT = 64u;
    constexpr uint BN_RED = 32u;
    constexpr uint BN_P = BN_RED + 1u;
    constexpr uint BK_P = BK_OUT + 1u;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BK_OUT;
    if (row0 >= p.m || col0 >= p.k) return;

    uint g_shift = ctz(p.group_size);
    uint n_groups = p.k >> g_shift;
    size_t row_bytes = (size_t(p.k) * size_t(BITS)) >> 3;

    uint tr = tid >> 3;
    uint tc = tid & 7u;
    float acc[2][8];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 2u; ++r)
        for (uint c = 0u; c < 8u; ++c)
            acc[r][c] = 0.0f;

    for (uint n0 = 0u; n0 < p.n; n0 += BN_RED) {
        for (uint idx = tid; idx < BM * BN_RED; idx += 128u) {
            uint lr = idx >> 5;
            uint ln = idx & 31u;
            uint gr = row0 + lr;
            uint gn = n0 + ln;
            sDY[lr * BN_P + ln] = (gr < p.m && gn < p.n) ? bf16_to_f32(dy[size_t(gr) * size_t(p.n) + size_t(gn)]) : 0.0f;
        }
        for (uint idx = tid; idx < BN_RED * BK_OUT; idx += 128u) {
            uint ln = idx >> 6;
            uint lk = idx & 63u;
            uint gn = n0 + ln;
            uint gk = col0 + lk;
            if (gn < p.n && gk < p.k) {
                uint g_idx = gk >> g_shift;
                float sc = bf16_to_f32(scales[size_t(gn) * size_t(n_groups) + size_t(g_idx)]);
                float bi = bf16_to_f32(biases[size_t(gn) * size_t(n_groups) + size_t(g_idx)]);
                float q = qtrain_load1<BITS>(w_q + size_t(gn) * row_bytes, gk);
                sW[ln * BK_P + lk] = fma(sc, q, bi);
            } else {
                sW[ln * BK_P + lk] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint nn = 0u; nn < BN_RED; ++nn) {
            float d0 = sDY[(tr * 2u) * BN_P + nn];
            float d1 = sDY[(tr * 2u + 1u) * BN_P + nn];
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 8u; ++c) {
                float wv = sW[nn * BK_P + tc * 8u + c];
                acc[0][c] = fma(d0, wv, acc[0][c]);
                acc[1][c] = fma(d1, wv, acc[1][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < 2u; ++r) {
        uint gm = row0 + tr * 2u + r;
        if (gm >= p.m) continue;
        for (uint c = 0u; c < 8u; ++c) {
            uint gk = col0 + tc * 8u + c;
            if (gk >= p.k) continue;
            size_t idx = size_t(gm) * size_t(p.k) + size_t(gk);
            float v = p.alpha * acc[r][c];
            if (p.beta != 0.0f) v = fma(p.beta, bf16_to_f32(dx[idx]), v);
            dx[idx] = f32_to_bf16(v);
        }
    }
}
#endif

kernel void qmm_nn_4b_bf16(
    device const bf16_t* dy [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* biases [[buffer(3)]],
    device bf16_t* dx [[buffer(4)]],
    constant QuantTrainParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    threadgroup bfloat sW[32u * 64u];
    qmm_nn_nax_impl<4>(dy, w_q, scales, biases, dx, p, tid, tgid, sW);
#else
    threadgroup float sDY[32u * 33u];
    threadgroup float sW[32u * 65u];
    qmm_nn_portable_impl<4>(dy, w_q, scales, biases, dx, p, tid, tgid, sDY, sW);
#endif
}

kernel void qmm_nn_8b_bf16(
    device const bf16_t* dy [[buffer(0)]],
    device const uchar* w_q [[buffer(1)]],
    device const bf16_t* scales [[buffer(2)]],
    device const bf16_t* biases [[buffer(3)]],
    device bf16_t* dx [[buffer(4)]],
    constant QuantTrainParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    threadgroup bfloat sW[32u * 64u];
    qmm_nn_nax_impl<8>(dy, w_q, scales, biases, dx, p, tid, tgid, sW);
#else
    threadgroup float sDY[32u * 33u];
    threadgroup float sW[32u * 65u];
    qmm_nn_portable_impl<8>(dy, w_q, scales, biases, dx, p, tid, tgid, sDY, sW);
#endif
}

// ============================================================================
// 9. Apple Cut Cross-Entropy (CCE) Chunked Large-Vocab LM-Head Loss Helpers
//    (`clade:RES-233`, P1: ~1 MiB peak logit scratch for V=151,936+ / S=4,096+)
// ============================================================================

/// Pass 1 tile update: folds `z_tile[rows, chunk_v]` into running FP32 `(row_max, row_sum, target_logit)`.
/// Grid (threadgroups): (1, rows, 1), Threadgroup: (256, 1, 1).
kernel void cce_lse_update_bf16(
    device const bf16_t* z_tile [[buffer(0)]],
    device const uint* targets [[buffer(1)]],
    device float* row_max [[buffer(2)]],
    device float* row_sum [[buffer(3)]],
    device float* target_logit [[buffer(4)]],
    device float* row_logit_sum [[buffer(5)]],
    constant CceTileParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint r = tgid.y;
    if (r >= p.rows) return;
    uint target = targets[r];
    if (target == 0xFFFFFFFFu) {
        if (tid == 0u && p.is_first != 0u) {
            row_max[r] = 0.0f;
            row_sum[r] = 1.0f;
            target_logit[r] = 0.0f;
            row_logit_sum[r] = 0.0f;
        }
        return;
    }

    float inv_t = 1.0f / p.temperature;
    size_t base = size_t(r) * size_t(p.chunk_v);
    float lmax = -1e30f;
    for (uint j = tid; j < p.chunk_v; j += 256u) {
        float s = apply_softcap(bf16_to_f32(z_tile[base + j]), p.softcap) * inv_t;
        lmax = max(lmax, s);
    }

    threadgroup float sg_buf[8];
    threadgroup float tile_max_s;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float sm = simd_max(lmax);
    if (lane == 0u) sg_buf[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = simd_max((lane < 8u) ? sg_buf[lane] : -1e30f);
        if (lane == 0u) tile_max_s = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tm = tile_max_s;

    float lsum = 0.0f;
    float lsum_logit = 0.0f;
    bool track_sum = p.label_smoothing > 0.0f;
    for (uint j = tid; j < p.chunk_v; j += 256u) {
        float s = apply_softcap(bf16_to_f32(z_tile[base + j]), p.softcap) * inv_t;
        lsum += exp(s - tm);
        if (track_sum) lsum_logit += s;
    }
    float ss = simd_sum(lsum);
    if (lane == 0u) sg_buf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot_s = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) {
            if (p.is_first != 0u) {
                row_max[r] = tm;
                row_sum[r] = tot_s;
                target_logit[r] = 0.0f;
            } else {
                float pm = row_max[r];
                float ps = row_sum[r];
                float nm = max(pm, tm);
                row_max[r] = nm;
                row_sum[r] = ps * exp(pm - nm) + tot_s * exp(tm - nm);
            }
            if (target >= p.v_offset && target < p.v_offset + p.chunk_v) {
                float z_t = bf16_to_f32(z_tile[base + size_t(target - p.v_offset)]);
                target_logit[r] = apply_softcap(z_t, p.softcap) * inv_t;
            }
        }
    }
    if (track_sum) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sl = simd_sum(lsum_logit);
        if (lane == 0u) sg_buf[sg] = sl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot_l = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
            if (lane == 0u) {
                if (p.is_first != 0u) {
                    row_logit_sum[r] = tot_l;
                } else {
                    row_logit_sum[r] += tot_l;
                }
            }
        }
    } else if (tid == 0u && p.is_first != 0u) {
        row_logit_sum[r] = 0.0f;
    }
}

/// Finalizes per-row LSE, log-prob, and scalar loss after sweeping all vocab tiles.
/// Grid (threads): (rows, 1, 1), Threadgroup: (min(rows, 256), 1, 1).
kernel void cce_loss_finalize_f32(
    device const float* row_max [[buffer(0)]],
    device const float* row_sum [[buffer(1)]],
    device const float* target_logit [[buffer(2)]],
    device const uint* targets [[buffer(3)]],
    device const float* row_weights [[buffer(4)]],
    device float* lse_out [[buffer(5)]],
    device float* logprob_out [[buffer(6)]],
    device float* loss_out [[buffer(7)]],
    device const float* row_logit_sum [[buffer(8)]],
    constant CceTileParams& p [[buffer(9)]],
    uint r [[thread_position_in_grid]]
) {
    if (r >= p.rows) return;
    if (targets[r] == 0xFFFFFFFFu) {
        lse_out[r] = 0.0f;
        logprob_out[r] = 0.0f;
        loss_out[r] = 0.0f;
        return;
    }
    float lse = row_max[r] + log(max(row_sum[r], 1e-30f));
    float lp = target_logit[r] - lse;
    float rw = row_weights[r];
    lse_out[r] = lse;
    logprob_out[r] = lp;
    float ce_loss;
    if (p.mode == 1u) {
        ce_loss = rw * lp;
    } else if (p.label_smoothing > 0.0f && p.total_vocab > 0u) {
        float mean_s = row_logit_sum[r] / float(p.total_vocab);
        float lp_smooth = (1.0f - p.label_smoothing) * lp + p.label_smoothing * (mean_s - lse);
        ce_loss = rw * (-lp_smooth);
    } else {
        ce_loss = rw * (-lp);
    }
    float logz_loss = 0.0f;
    if (p.log_z_scale != 0.0f) {
        float diff = lse - p.log_z_target;
        logz_loss = p.log_z_scale * diff * diff;
    }
    loss_out[r] = ce_loss + logz_loss;
}

/// Pass 2 in-place tile gradient: overwrites `z_tile[rows, chunk_v]` with exact `d_logits_raw`.
/// Grid (threads): (chunk_v, rows, 1), Threadgroup: (min(chunk_v, 256), 1, 1).
kernel void cce_dlogits_tile_bf16(
    device bf16_t* z_tile [[buffer(0)]],
    device const float* lse [[buffer(1)]],
    device const uint* targets [[buffer(2)]],
    device const float* row_weights [[buffer(3)]],
    constant CceTileParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint r = gid.y;
    if (j >= p.chunk_v || r >= p.rows) return;
    size_t idx = size_t(r) * size_t(p.chunk_v) + size_t(j);
    uint target = targets[r];
    if (target == 0xFFFFFFFFu) {
        z_tile[idx] = f32_to_bf16(0.0f);
        return;
    }
    float inv_t = 1.0f / p.temperature;
    float z_raw = bf16_to_f32(z_tile[idx]);
    float s = apply_softcap(z_raw, p.softcap) * inv_t;
    float lse_r = lse[r];
    float prob = exp(s - lse_r);
    float ind = ((p.v_offset + j) == target) ? 1.0f : 0.0f;
    float sign = (p.mode == 1u) ? -1.0f : 1.0f;
    float eps = (p.mode == 0u) ? p.label_smoothing : 0.0f;
    float base_coeff = sign * row_weights[r] * inv_t;
    float tgt_coeff = base_coeff * (1.0f - eps);
    float smooth_term = (eps > 0.0f && p.total_vocab > 0u)
        ? (base_coeff * (eps / float(p.total_vocab)))
        : 0.0f;
    float prob_coeff = base_coeff + ((p.log_z_scale != 0.0f)
        ? (2.0f * p.log_z_scale * (lse_r - p.log_z_target) * inv_t)
        : 0.0f);
    float d_z = (prob_coeff * prob - tgt_coeff * ind - smooth_term)
        * softcap_deriv(z_raw, p.softcap);
    z_tile[idx] = f32_to_bf16(d_z);
}

// ============================================================================
// 11. Backend-Neutral Causal LM Forward & Utility Helpers (Stage A)
// ============================================================================

/// Forward Half-Split RoPE (`y0 = x0*c - x1*sn`, `y1 = x1*c + x0*sn`).
/// Grid (threads): (head_dim / 2, heads, s).
kernel void rope_fwd_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const uint* pos_ids [[buffer(1)]],
    device const float* cos_tbl [[buffer(2)]],
    device const float* sin_tbl [[buffer(3)]],
    device bf16_t* y [[buffer(4)]],
    constant RopeBwdParams& p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint half_d = p.head_dim >> 1;
    uint i = gid.x;
    uint h = gid.y;
    uint s = gid.z;
    if (i >= half_d || h >= p.heads || s >= p.s) return;

    uint pos = pos_ids[s];
    float c = cos_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
    float sn = sin_tbl[size_t(pos) * size_t(half_d) + size_t(i)];
    size_t base = (size_t(s) * size_t(p.heads) + size_t(h)) * size_t(p.head_dim);
    float x0 = bf16_to_f32(x[base + i]);
    float x1 = bf16_to_f32(x[base + half_d + i]);
    y[base + i] = f32_to_bf16(fma(x0, c, -x1 * sn));
    y[base + half_d + i] = f32_to_bf16(fma(x1, c, x0 * sn));
}

/// Warp-synchronous online-softmax Causal GQA SDPA Forward (supports both full prefill
/// `q_pos_offset=0` and KV-cached single-token decode `q_len=1, q_pos_offset=pos`).
/// Supports `head_dim <= 256`. Grid (threadgroups): (n_heads, q_len, 1), TG: (32, 1, 1).
kernel void sdpa_fwd_causal_bf16(
    device const bf16_t* q [[buffer(0)]],
    device const bf16_t* k [[buffer(1)]],
    device const bf16_t* v [[buffer(2)]],
    device bf16_t* out [[buffer(3)]],
    device float* lse_out [[buffer(4)]],
    constant SdpaFwdParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qi = tgid.y;
    if (h >= p.n_heads || qi >= p.q_len) return;

    uint kv_h = h / (p.n_heads / p.kv_heads);
    uint hd = p.head_dim;
    uint k_limit = min(p.kv_len, p.q_pos_offset + qi + 1u);

    size_t q_base = (size_t(qi) * size_t(p.n_heads) + size_t(h)) * size_t(hd);
    float q_reg[8];
    float acc[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        q_reg[r] = (d < hd) ? bf16_to_f32(q[q_base + d]) : 0.0f;
        acc[r] = 0.0f;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;
    for (uint kj = 0u; kj < k_limit; ++kj) {
        size_t kv_base = (size_t(kj) * size_t(p.kv_heads) + size_t(kv_h)) * size_t(hd);
        float dot = 0.0f;
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                dot = fma(q_reg[r], bf16_to_f32(k[kv_base + d]), dot);
            }
        }
        float score = simd_sum(dot) * p.scale;
        float m_new = max(m_val, score);
        float alpha = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
        float w = exp(score - m_new);
        l_val = l_val * alpha + w;
        m_val = m_new;
        for (uint r = 0u; r < 8u; ++r) {
            uint d = lane + r * 32u;
            if (d < hd) {
                acc[r] = fma(acc[r], alpha, w * bf16_to_f32(v[kv_base + d]));
            }
        }
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    for (uint r = 0u; r < 8u; ++r) {
        uint d = lane + r * 32u;
        if (d < hd) {
            out[q_base + d] = f32_to_bf16(acc[r] * inv_l);
        }
    }
    if (lane == 0u) {
        lse_out[size_t(qi) * size_t(p.n_heads) + size_t(h)] =
            (l_val > 0.0f) ? (m_val + log(max(l_val, 1e-30f))) : 0.0f;
    }
}

/// Adds per-column BF16 bias in-place: `y[r, c] += bias[c]`.
/// Grid (threads): (cols, rows, 1).
kernel void bias_add_rows_bf16(
    device bf16_t* y [[buffer(0)]],
    device const bf16_t* bias [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= cols || r >= rows) return;
    size_t idx = size_t(r) * size_t(cols) + size_t(c);
    y[idx] = f32_to_bf16(bf16_to_f32(y[idx]) + bf16_to_f32(bias[c]));
}

/// Zeros `count` u32 words on GPU. Grid (threads): (count, 1, 1).
kernel void zero_u32(
    device uint* dst [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = 0u;
}

/// Copies `rows` contiguous rows of `cols` BF16 elements from `src[src_row_off..]` to
/// `dst[dst_row_off..]`. Grid (threads): (cols, rows, 1).
kernel void copy_rows_bf16(
    device const bf16_t* src [[buffer(0)]],
    device bf16_t* dst [[buffer(1)]],
    constant CopyRowsParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= p.cols || r >= p.rows) return;
    dst[size_t(p.dst_row_off + r) * size_t(p.cols) + size_t(c)] =
        src[size_t(p.src_row_off + r) * size_t(p.cols) + size_t(c)];
}

/// Separate-buffer SwiGLU backward: `y = silu(gate) * up`.
/// Grid (threads): (count, 1, 1).
kernel void swiglu_bwd_bf16(
    device const bf16_t* gate [[buffer(0)]],
    device const bf16_t* up [[buffer(1)]],
    device const bf16_t* dy [[buffer(2)]],
    device bf16_t* d_gate [[buffer(3)]],
    device bf16_t* d_up [[buffer(4)]],
    constant uint& count [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float g = bf16_to_f32(gate[gid]);
    float u = bf16_to_f32(up[gid]);
    float d = bf16_to_f32(dy[gid]);
    float sig = (g >= -80.0f) ? (1.0f / (1.0f + precise::exp(-g))) : 0.0f;
    float silu = g * sig;
    float dsilu = sig * (1.0f + g * (1.0f - sig));
    d_gate[gid] = f32_to_bf16(d * u * dsilu);
    d_up[gid] = f32_to_bf16(d * silu);
}

// ============================================================================
// 12. Full-Parameter Weight Gradient Kernels (M0-PR2, `clade:DES-497`)
//     Zero-atomic deterministic FP32 reductions for RMSNorm dW, Bias dB,
//     and Embedding scatter-add dTable.
// ============================================================================

struct BiasBwdParams {
    uint rows;
    uint cols;
    float beta;
    uint _pad;
};

struct EmbedBwdParams {
    uint seq_len;
    uint embed_dim;
    uint vocab_size;
    float scale;
};

/// Computes per-row inverse RMS `inv_rms[r] = rsqrt(mean(x[r]^2) + eps)` in FP32.
/// Grid (threadgroups): (1, s, 1), Threadgroup: (256, 1, 1).
kernel void rmsnorm_inv_rms_bf16(
    device const bf16_t* x [[buffer(0)]],
    device float* inv_rms_out [[buffer(1)]],
    constant RmsNormBwdParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid.y;
    if (s >= p.s) return;
    size_t base = size_t(s) * size_t(p.d);
    float sq = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float xv = bf16_to_f32(x[base + i]);
        sq = fma(xv, xv, sq);
    }
    threadgroup float sg_buf[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ss = simd_sum(sq);
    if (lane == 0u) sg_buf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms_out[s] = rsqrt(tot / float(p.d) + p.eps);
        }
    }
}

/// Zero-atomic deterministic RMSNorm weight gradient:
/// `dw_f32[j] = beta * dw_f32[j] + sum_{r=0..s-1} dy[r, j] * x[r, j] * inv_rms[r]`.
/// Grid (threadgroups): (d, 1, 1), Threadgroup: (64, 1, 1).
kernel void rmsnorm_bwd_dw_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const bf16_t* dy [[buffer(1)]],
    device const float* inv_rms [[buffer(2)]],
    device float* dw_f32 [[buffer(3)]],
    constant RmsNormBwdParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    uint j = tgid;
    if (j >= p.d) return;
    float acc = 0.0f;
    for (uint r = tid; r < p.s; r += 64u) {
        size_t idx = size_t(r) * size_t(p.d) + size_t(j);
        float xv = bf16_to_f32(x[idx]);
        float dyv = bf16_to_f32(dy[idx]);
        acc = fma(dyv * xv, inv_rms[r], acc);
    }
    threadgroup float sg_buf[2];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ss = simd_sum(acc);
    if (lane == 0u) sg_buf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = sg_buf[0] + sg_buf[1];
        dw_f32[j] = (p.beta == 0.0f) ? tot : fma(p.beta, dw_f32[j], tot);
    }
}

/// Zero-atomic deterministic row-sum bias gradient:
/// `db_f32[c] = beta * db_f32[c] + sum_{r=0..rows-1} dy[r, c]`.
/// Grid (threadgroups): (cols, 1, 1), Threadgroup: (64, 1, 1).
kernel void bias_bwd_f32(
    device const bf16_t* dy [[buffer(0)]],
    device float* db_f32 [[buffer(1)]],
    constant BiasBwdParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    uint c = tgid;
    if (c >= p.cols) return;
    float acc = 0.0f;
    for (uint r = tid; r < p.rows; r += 64u) {
        acc += bf16_to_f32(dy[size_t(r) * size_t(p.cols) + size_t(c)]);
    }
    threadgroup float sg_buf[2];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float ss = simd_sum(acc);
    if (lane == 0u) sg_buf[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = sg_buf[0] + sg_buf[1];
        db_f32[c] = (p.beta == 0.0f) ? tot : fma(p.beta, db_f32[c], tot);
    }
}

/// Zero-atomic deterministic embedding scatter-add backward (column-parallel, coalesced):
/// `d_table_f32[ids[s], d] += scale * dy[s, d]` for `0 <= ids[s] < vocab_size`.
/// Grid (threads): (embed_dim, 1, 1), Threadgroup: (min(embed_dim, 256), 1, 1).
kernel void embed_bwd_scatter_add_f32(
    device const int* ids [[buffer(0)]],
    device const bf16_t* dy [[buffer(1)]],
    device float* d_table_f32 [[buffer(2)]],
    constant EmbedBwdParams& p [[buffer(3)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.embed_dim) return;
    for (uint s = 0u; s < p.seq_len; ++s) {
        int tid = ids[s];
        if (tid >= 0 && uint(tid) < p.vocab_size) {
            float g = bf16_to_f32(dy[size_t(s) * size_t(p.embed_dim) + size_t(d)]) * p.scale;
            d_table_f32[size_t(uint(tid)) * size_t(p.embed_dim) + size_t(d)] += g;
        }
    }
}
