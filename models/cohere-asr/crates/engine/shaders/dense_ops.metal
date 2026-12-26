#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Cohere Transcribe Model-Specific Dense & Online Quantization Kernels
// (Core BF16 GEMV/GEMM/NAX, QMV/QMM/NAX, RMSNorm, SwiGLU, AddScaled, and
//  F32->BF16 kernels are shared via `tensa-ops` `SharedBf16Ops`.)
// ============================================================================

/// Adds bias[N] to every row of Y[M, N] in-place.
kernel void add_bias_rows_bf16(
    device bfloat* y [[buffer(0)]],
    device const bfloat* bias [[buffer(1)]],
    constant uint& m_dim [[buffer(2)]],
    constant uint& n_dim [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= n_dim || gid.y >= m_dim) return;
    ulong idx = (ulong)gid.y * (ulong)n_dim + (ulong)gid.x;
    y[idx] = bfloat(float(y[idx]) + float(bias[gid.x]));
}

// ============================================================================
// Load-time GPU Online Affine Quantization (Group size = 64)
// ============================================================================

kernel void requantize_bf16_q8(
    device const bfloat* src [[buffer(0)]],
    device uchar* q_out [[buffer(1)]],
    device bfloat* scales [[buffer(2)]],
    device bfloat* zeros [[buffer(3)]],
    constant uint& n_rows [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint g = gid.x;
    uint row = gid.y;
    uint num_groups = (k_dim + 63) / 64;
    if (row >= n_rows || g >= num_groups) return;

    uint k0 = g * 64;
    uint k1 = min(k0 + 64, k_dim);
    device const bfloat* rptr = src + (ulong)row * (ulong)k_dim;
    float mn = 1e30f;
    float mx = -1e30f;
    for (uint k = k0; k < k1; ++k) {
        float v = float(rptr[k]);
        mn = min(mn, v);
        mx = max(mx, v);
    }
    float scale = (mx - mn) / 255.0f;
    float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    ulong gidx = (ulong)row * (ulong)num_groups + (ulong)g;
    scales[gidx] = bfloat(scale);
    zeros[gidx] = bfloat(mn);

    device uchar* dst = q_out + (ulong)row * (ulong)k_dim;
    for (uint k = k0; k < k1; ++k) {
        float q = clamp(rint((float(rptr[k]) - mn) * inv_scale), 0.0f, 255.0f);
        dst[k] = uchar(q);
    }
}

kernel void requantize_bf16_q4(
    device const bfloat* src [[buffer(0)]],
    device uchar* q_out [[buffer(1)]],
    device bfloat* scales [[buffer(2)]],
    device bfloat* zeros [[buffer(3)]],
    constant uint& n_rows [[buffer(4)]],
    constant uint& k_dim [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint g = gid.x;
    uint row = gid.y;
    uint num_groups = (k_dim + 63) / 64;
    if (row >= n_rows || g >= num_groups) return;

    uint k0 = g * 64;
    uint k1 = min(k0 + 64, k_dim);
    device const bfloat* rptr = src + (ulong)row * (ulong)k_dim;
    float mn = 1e30f;
    float mx = -1e30f;
    for (uint k = k0; k < k1; ++k) {
        float v = float(rptr[k]);
        mn = min(mn, v);
        mx = max(mx, v);
    }
    float scale = (mx - mn) / 15.0f;
    float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    ulong gidx = (ulong)row * (ulong)num_groups + (ulong)g;
    scales[gidx] = bfloat(scale);
    zeros[gidx] = bfloat(mn);

    uint packed_cols = (k_dim + 1) / 2;
    device uchar* dst = q_out + (ulong)row * (ulong)packed_cols;
    for (uint k = k0; k < k1; k += 2) {
        float q0 = clamp(rint((float(rptr[k]) - mn) * inv_scale), 0.0f, 15.0f);
        float q1 = (k + 1 < k1) ? clamp(rint((float(rptr[k + 1]) - mn) * inv_scale), 0.0f, 15.0f) : 0.0f;
        dst[k / 2] = uchar(uint(q0) | (uint(q1) << 4));
    }
}
