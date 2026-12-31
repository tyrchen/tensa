// Native Metal Load-Time GPU Online Affine Quantization (group_size = 64) (`clade:DES-401`).
// Core BF16 GEMV/GEMM/NAX, QMV/QMM/NAX, RMSNorm, Add+RMSNorm, Embed, SwiGLU, Residual Add, and
// BF16->F32 kernels are shared via `tensa-ops` (`SharedDenseBf16Ops` + `SharedQuantOps`).

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// ---------------------------------------------------------------------------
// Load-time GPU Affine Quantization (group_size = 64):
//   w_hat = scale * q + bias, q in [0, 2^BITS - 1]
//   Grid: (N_groups, N_rows, 1), Threadgroup: (32, 1, 1) — 1 simdgroup per group of 64.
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
