#include "common.cuh"

// ============================================================================
// Unlimited-SVG Load-Time GPU Online Affine Quantization (Group size = 64)
// (Core BF16 GEMV/GEMM/TensorCore, QMV/QMM, RMSNorm, Add+RMSNorm, Embed,
//  SwiGLU, Residual Add, and BF16->F32 kernels are shared via `tensa-ops`
//  `SharedDenseBf16Ops` and `SharedQuantOps`.)
// ============================================================================

struct RequantParams {
    uint rows;
    uint cols; // multiple of 64
};

TENSA_KERNEL requantize_bf16_q8(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    uchar* q_out,
    bf16_t* scales_out,
    bf16_t* biases_out,
    RequantParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint g = tgid.x;
    const uint r = tgid.y;
    const uint n_groups = p.cols / 64u;
    if (g >= n_groups || r >= p.rows) return;

    const ulong base = static_cast<ulong>(r) * static_cast<ulong>(p.cols) + static_cast<ulong>(g) * 64ull;
    const float v0 = bf16_to_f32(src[base + lane * 2u]);
    const float v1 = bf16_to_f32(src[base + lane * 2u + 1u]);
    const float mn = simd_min(fminf(v0, v1));
    const float mx = simd_max(fmaxf(v0, v1));

    const float scale = (mx - mn) / 255.0f;
    const float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    const uchar q0 = static_cast<uchar>(fminf(fmaxf(rintf((v0 - mn) * inv_scale), 0.0f), 255.0f));
    const uchar q1 = static_cast<uchar>(fminf(fmaxf(rintf((v1 - mn) * inv_scale), 0.0f), 255.0f));

    q_out[base + lane * 2u] = q0;
    q_out[base + lane * 2u + 1u] = q1;
    if (lane == 0u) {
        const ulong gidx = static_cast<ulong>(r) * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
        scales_out[gidx] = f32_to_bf16(scale);
        biases_out[gidx] = f32_to_bf16(mn);
    }
}

TENSA_KERNEL requantize_bf16_q4(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    uchar* q_out,
    bf16_t* scales_out,
    bf16_t* biases_out,
    RequantParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint g = tgid.x;
    const uint r = tgid.y;
    const uint n_groups = p.cols / 64u;
    if (g >= n_groups || r >= p.rows) return;

    const ulong base = static_cast<ulong>(r) * static_cast<ulong>(p.cols) + static_cast<ulong>(g) * 64ull;
    const float v0 = bf16_to_f32(src[base + lane * 2u]);
    const float v1 = bf16_to_f32(src[base + lane * 2u + 1u]);
    const float mn = simd_min(fminf(v0, v1));
    const float mx = simd_max(fmaxf(v0, v1));

    const float scale = (mx - mn) / 15.0f;
    const float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    const uchar q0 = static_cast<uchar>(fminf(fmaxf(rintf((v0 - mn) * inv_scale), 0.0f), 15.0f));
    const uchar q1 = static_cast<uchar>(fminf(fmaxf(rintf((v1 - mn) * inv_scale), 0.0f), 15.0f));

    q_out[static_cast<ulong>(r) * static_cast<ulong>(p.cols / 2u) + static_cast<ulong>(g) * 32ull + lane] =
        static_cast<uchar>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
    if (lane == 0u) {
        const ulong gidx = static_cast<ulong>(r) * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
        scales_out[gidx] = f32_to_bf16(scale);
        biases_out[gidx] = f32_to_bf16(mn);
    }
}
