#include "common.cuh"

// ============================================================================
// Cohere Transcribe Model-Specific Dense & Online Quantization CUDA Kernels
// (Core BF16 GEMV/GEMM/TensorCore, QMV/QMM, RMSNorm, SwiGLU, AddScaled, and
//  F32->BF16 kernels are shared via `tensa-ops` `SharedBf16Ops`.)
// ============================================================================

/// Adds bias[N] to every row of Y[M, N] in-place.
TENSA_KERNEL add_bias_rows_bf16(
    TENSA_GRID_PARAM,
    bfloat* y,
    const bfloat* bias,
    uint m_dim,
    uint n_dim
) {
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= n_dim || gid.y >= m_dim) return;
    const ulong idx = static_cast<ulong>(gid.y) * static_cast<ulong>(n_dim) + static_cast<ulong>(gid.x);
    y[idx] = bfloat(static_cast<float>(y[idx]) + static_cast<float>(bias[gid.x]));
}

// ============================================================================
// Load-time GPU Online Affine Quantization (Group size = 64)
// ============================================================================

TENSA_KERNEL requantize_bf16_q8(
    TENSA_GRID_PARAM,
    const bfloat* src,
    uchar* q_out,
    bfloat* scales,
    bfloat* zeros,
    uint n_rows,
    uint k_dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint g = gid.x;
    const uint row = gid.y;
    const uint num_groups = (k_dim + 63u) / 64u;
    if (row >= n_rows || g >= num_groups) return;

    const uint k0 = g * 64u;
    const uint k1 = (k0 + 64u < k_dim) ? (k0 + 64u) : k_dim;
    const bfloat* rptr = src + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
    float mn = 1e30f;
    float mx = -1e30f;
    for (uint k = k0; k < k1; ++k) {
        const float v = static_cast<float>(rptr[k]);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    const float scale = (mx - mn) / 255.0f;
    const float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    const ulong gidx = static_cast<ulong>(row) * static_cast<ulong>(num_groups) + static_cast<ulong>(g);
    scales[gidx] = bfloat(scale);
    zeros[gidx] = bfloat(mn);

    uchar* dst = q_out + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
    for (uint k = k0; k < k1; ++k) {
        const float q = fminf(fmaxf(rintf((static_cast<float>(rptr[k]) - mn) * inv_scale), 0.0f), 255.0f);
        dst[k] = static_cast<uchar>(q);
    }
}

TENSA_KERNEL requantize_bf16_q4(
    TENSA_GRID_PARAM,
    const bfloat* src,
    uchar* q_out,
    bfloat* scales,
    bfloat* zeros,
    uint n_rows,
    uint k_dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint g = gid.x;
    const uint row = gid.y;
    const uint num_groups = (k_dim + 63u) / 64u;
    if (row >= n_rows || g >= num_groups) return;

    const uint k0 = g * 64u;
    const uint k1 = (k0 + 64u < k_dim) ? (k0 + 64u) : k_dim;
    const bfloat* rptr = src + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
    float mn = 1e30f;
    float mx = -1e30f;
    for (uint k = k0; k < k1; ++k) {
        const float v = static_cast<float>(rptr[k]);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    const float scale = (mx - mn) / 15.0f;
    const float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    const ulong gidx = static_cast<ulong>(row) * static_cast<ulong>(num_groups) + static_cast<ulong>(g);
    scales[gidx] = bfloat(scale);
    zeros[gidx] = bfloat(mn);

    const uint packed_cols = (k_dim + 1u) / 2u;
    uchar* dst = q_out + static_cast<ulong>(row) * static_cast<ulong>(packed_cols);
    for (uint k = k0; k < k1; k += 2u) {
        const float q0 = fminf(fmaxf(rintf((static_cast<float>(rptr[k]) - mn) * inv_scale), 0.0f), 15.0f);
        const float q1 = (k + 1u < k1)
            ? fminf(fmaxf(rintf((static_cast<float>(rptr[k + 1u]) - mn) * inv_scale), 0.0f), 15.0f)
            : 0.0f;
        dst[k / 2u] = static_cast<uchar>(static_cast<uint>(q0) | (static_cast<uint>(q1) << 4));
    }
}
