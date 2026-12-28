#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// Shared FP32 2D Vision & Diffusion Training/Backward Kernels (tensa-ops)
// Portable across Metal 2.4 / Metal 3.1+ / Metal 4.0 NAX.
// Mirrors `cuda/vision_train_f32.cu` with identical buffer & parameter ABI.
// ============================================================================

inline float vt_silu_deriv_f32(float x) {
    float s = 1.0f / (1.0f + exp(-x));
    return s * (1.0f + x * (1.0f - s));
}

inline float vt_erf_f32(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                  - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp(-ax * ax);
    return sign * y;
}

inline float vt_act_deriv_f32(float x, uint act_mode) {
    if (act_mode == 1u) return vt_silu_deriv_f32(x);
    if (act_mode == 2u) return (x > 0.0f) ? 1.0f : 0.0f;
    if (act_mode == 3u) {
        float s = 1.0f / (1.0f + exp(-x));
        return s * (1.0f - s);
    }
    if (act_mode == 4u) {
        float t = tanh(clamp(x, -15.0f, 15.0f));
        return 1.0f - t * t;
    }
    return 1.0f;
}

inline void vt_atomic_add_f32(device atomic_uint* addr, float val) {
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

struct F32GemmAccParams {
    uint m;
    uint k;
    uint n;
    float alpha;
    float beta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

/// FP32 GEMM NN: `C[M, N] = beta * C + alpha * A[M, K] @ B[K, N]`.
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void f32_gemm_nn(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant F32GemmAccParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 36;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * PAD];
    threadgroup float sB[BK * PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            uint r = idx / BK;
            uint cc = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + cc;
            sA[r * PAD + cc] = (gr < p.m && gk < p.k)
                ? a[ulong(gr) * ulong(p.k) + ulong(gk)] : 0.0f;

            uint kr = idx / BN;
            uint nc = idx % BN;
            uint gk2 = k0 + kr;
            uint gc = col0 + nc;
            sB[kr * PAD + nc] = (gk2 < p.k && gc < p.n)
                ? b[ulong(gk2) * ulong(p.n) + ulong(gc)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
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

    simdgroup_store(acc00, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc01, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 8u), BN);
    simdgroup_store(acc10, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc11, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN;
        uint cc = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + cc;
        if (gr < p.m && gc < p.n) {
            ulong off = ulong(gr) * ulong(p.n) + ulong(gc);
            float v = p.alpha * sA[idx];
            c[off] = (p.beta == 0.0f) ? v : fma(p.beta, c[off], v);
        }
    }
}

/// FP32 GEMM TN: `C[M, N] = beta * C + alpha * A[K, M]^T @ B[K, N]`.
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void f32_gemm_tn(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant F32GemmAccParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 36;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * PAD];
    threadgroup float sB[BK * PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            uint kk = idx / BM;
            uint mm = idx % BM;
            uint gk = k0 + kk;
            uint gm = row0 + mm;
            // Store transposed into sA[mm, kk] so inner loop is identical to NN.
            sA[mm * PAD + kk] = (gk < p.k && gm < p.m)
                ? a[ulong(gk) * ulong(p.m) + ulong(gm)] : 0.0f;

            uint nn = idx % BN;
            uint gn = col0 + nn;
            sB[kk * PAD + nn] = (gk < p.k && gn < p.n)
                ? b[ulong(gk) * ulong(p.n) + ulong(gn)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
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

    simdgroup_store(acc00, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc01, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 8u), BN);
    simdgroup_store(acc10, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc11, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN;
        uint cc = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + cc;
        if (gr < p.m && gc < p.n) {
            ulong off = ulong(gr) * ulong(p.n) + ulong(gc);
            float v = p.alpha * sA[idx];
            c[off] = (p.beta == 0.0f) ? v : fma(p.beta, c[off], v);
        }
    }
}

/// FP32 GEMM NT with alpha/beta accumulate: `C[M, N] = beta * C + alpha * A[M, K] @ B[N, K]^T`.
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void f32_gemm_nt_acc(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant F32GemmAccParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 36;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    uint tid = sgitg * 32u + lane;
    uint sg_m = sgitg >> 1;
    uint sg_n = sgitg & 1u;

    threadgroup float sA[BM * PAD];
    threadgroup float sB[BN * PAD];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            uint r = idx / BK;
            uint cc = idx % BK;
            uint gr = row0 + r;
            uint gc = col0 + r;
            uint gk = k0 + cc;
            sA[r * PAD + cc] = (gr < p.m && gk < p.k)
                ? a[ulong(gr) * ulong(p.k) + ulong(gk)] : 0.0f;
            sB[r * PAD + cc] = (gc < p.n && gk < p.k)
                ? b[ulong(gc) * ulong(p.k) + ulong(gk)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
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

    simdgroup_store(acc00, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc01, sA + (sg_m * 16u + 0u) * BN + (sg_n * 16u + 8u), BN);
    simdgroup_store(acc10, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 0u), BN);
    simdgroup_store(acc11, sA + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 8u), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint r = idx / BN;
        uint cc = idx % BN;
        uint gr = row0 + r;
        uint gc = col0 + cc;
        if (gr < p.m && gc < p.n) {
            ulong off = ulong(gr) * ulong(p.n) + ulong(gc);
            float v = p.alpha * sA[idx];
            c[off] = (p.beta == 0.0f) ? v : fma(p.beta, c[off], v);
        }
    }
}

struct Col2ImParams {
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

/// Atomic-free deterministic `col2im` gathering `d_col[B*Hout*Wout, Cin*kh*kw]` -> `d_x[B, Cin, Hin, Win]`.
kernel void col2im_nchw_f32(
    device const float* d_col [[buffer(0)]],
    device float* d_x [[buffer(1)]],
    constant Col2ImParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.batch) * ulong(p.c_in) * ulong(p.h_in) * ulong(p.w_in);
    if (ulong(gid) >= total) return;

    uint iw = uint(ulong(gid) % ulong(p.w_in));
    ulong tmp = ulong(gid) / ulong(p.w_in);
    uint ih = uint(tmp % ulong(p.h_in));
    tmp /= ulong(p.h_in);
    uint c = uint(tmp % ulong(p.c_in));
    uint b = uint(tmp / ulong(p.c_in));

    ulong k_dim = ulong(p.c_in) * ulong(p.kh) * ulong(p.kw);
    float acc = 0.0f;

    for (uint ky = 0u; ky < p.kh; ++ky) {
        int ty = int(ih + p.ph) - int(ky);
        if (ty < 0 || (ty % int(p.sh)) != 0) continue;
        uint oh = uint(ty / int(p.sh));
        if (oh >= p.h_out) continue;

        for (uint kx = 0u; kx < p.kw; ++kx) {
            int tx = int(iw + p.pw) - int(kx);
            if (tx < 0 || (tx % int(p.sw)) != 0) continue;
            uint ow = uint(tx / int(p.sw));
            if (ow >= p.w_out) continue;

            ulong row = (ulong(b) * ulong(p.h_out) + ulong(oh)) * ulong(p.w_out) + ulong(ow);
            ulong k_idx = (ulong(c) * ulong(p.kh) + ulong(ky)) * ulong(p.kw) + ulong(kx);
            acc += d_col[row * k_dim + k_idx];
        }
    }
    d_x[gid] = (p.beta == 0.0f) ? acc : fma(p.beta, d_x[gid], acc);
}

struct DeformCol2ImParams {
    uint batch;
    uint c_in;
    uint h;
    uint w;
    float l1_scale;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

/// Atomic-free 3x3 DeformConv2d offset gradient (`d_offset[B, 18, H, W]`) + optional L1 regularizer.
/// Grid: `(batch * 9 * h * w, 1, 1)` threads.
kernel void deform_col2im_3x3_offset_f32(
    device const float* x [[buffer(0)]],
    device const float* offset [[buffer(1)]],
    device const float* d_col [[buffer(2)]],
    device float* d_offset [[buffer(3)]],
    constant DeformCol2ImParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong hw = ulong(p.h) * ulong(p.w);
    ulong total = ulong(p.batch) * 9ul * hw;
    if (ulong(gid) >= total) return;

    uint pos = uint(ulong(gid) % hw);
    ulong tmp = ulong(gid) / hw;
    uint k9 = uint(tmp % 9ul);
    uint b = uint(tmp / 9ul);
    uint oh = pos / p.w;
    uint ow = pos % p.w;
    uint ky = k9 / 3u;
    uint kx = k9 % 3u;

    ulong off_y_idx = (ulong(b) * 18ul + ulong(2u * k9)) * hw + ulong(pos);
    ulong off_x_idx = off_y_idx + hw;
    float dy = offset[off_y_idx];
    float dx = offset[off_x_idx];

    float fy = float(int(oh + ky) - 1) + dy;
    float fx = float(int(ow + kx) - 1) + dx;

    float g_dy = 0.0f;
    float g_dx = 0.0f;
    if (fy > -1.0f && fy < float(p.h) && fx > -1.0f && fx < float(p.w)) {
        int y0 = int(floor(fy));
        int x0 = int(floor(fx));
        int y1 = y0 + 1;
        int x1 = x0 + 1;
        float ly = fy - float(y0);
        float lx = fx - float(x0);
        float hy = 1.0f - ly;
        float hx = 1.0f - lx;

        ulong row = ulong(b) * hw + ulong(pos);
        ulong k_dim = ulong(p.c_in) * 9ul;
        device const float* dc_row = d_col + row * k_dim;

        for (uint c = 0u; c < p.c_in; ++c) {
            device const float* x_plane = x + (ulong(b) * ulong(p.c_in) + ulong(c)) * hw;
            float v00 = (y0 >= 0 && x0 >= 0) ? x_plane[ulong(y0) * ulong(p.w) + ulong(x0)] : 0.0f;
            float v01 = (y0 >= 0 && x1 < int(p.w)) ? x_plane[ulong(y0) * ulong(p.w) + ulong(x1)] : 0.0f;
            float v10 = (y1 < int(p.h) && x0 >= 0) ? x_plane[ulong(y1) * ulong(p.w) + ulong(x0)] : 0.0f;
            float v11 = (y1 < int(p.h) && x1 < int(p.w)) ? x_plane[ulong(y1) * ulong(p.w) + ulong(x1)] : 0.0f;

            float dc = dc_row[ulong(c) * 9ul + ulong(k9)];
            float dv_dy = hx * (v10 - v00) + lx * (v11 - v01);
            float dv_dx = hy * (v01 - v00) + ly * (v11 - v10);
            g_dy = fma(dc, dv_dy, g_dy);
            g_dx = fma(dc, dv_dx, g_dx);
        }
    }
    if (p.l1_scale != 0.0f) {
        g_dy += (dy > 0.0f) ? p.l1_scale : ((dy < 0.0f) ? -p.l1_scale : 0.0f);
        g_dx += (dx > 0.0f) ? p.l1_scale : ((dx < 0.0f) ? -p.l1_scale : 0.0f);
    }
    d_offset[off_y_idx] = g_dy;
    d_offset[off_x_idx] = g_dx;
}

/// Bilinear scatter gradient `d_col[B*H*W, Cin*9]` -> `d_x[B, Cin, H, W]` (must be zero-initialized).
/// Grid: `(batch * c_in * 9 * h * w, 1, 1)` threads.
kernel void deform_col2im_3x3_dx_f32(
    device const float* offset [[buffer(0)]],
    device const float* d_col [[buffer(1)]],
    device atomic_uint* d_x [[buffer(2)]],
    constant DeformCol2ImParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong hw = ulong(p.h) * ulong(p.w);
    ulong k_dim = ulong(p.c_in) * 9ul;
    ulong total = ulong(p.batch) * hw * k_dim;
    if (ulong(gid) >= total) return;

    ulong row = ulong(gid) / k_dim;
    ulong k_idx = ulong(gid) - row * k_dim;
    uint k9 = uint(k_idx % 9ul);
    uint c = uint(k_idx / 9ul);
    uint pos = uint(row % hw);
    uint b = uint(row / hw);
    uint oh = pos / p.w;
    uint ow = pos % p.w;
    uint ky = k9 / 3u;
    uint kx = k9 % 3u;

    ulong off_y_idx = (ulong(b) * 18ul + ulong(2u * k9)) * hw + ulong(pos);
    float fy = float(int(oh + ky) - 1) + offset[off_y_idx];
    float fx = float(int(ow + kx) - 1) + offset[off_y_idx + hw];

    if (fy <= -1.0f || fy >= float(p.h) || fx <= -1.0f || fx >= float(p.w)) return;
    float dc = d_col[gid];
    if (dc == 0.0f) return;

    int y0 = int(floor(fy));
    int x0 = int(floor(fx));
    int y1 = y0 + 1;
    int x1 = x0 + 1;
    float ly = fy - float(y0);
    float lx = fx - float(x0);
    float hy = 1.0f - ly;
    float hx = 1.0f - lx;

    device atomic_uint* dx_plane = d_x + (ulong(b) * ulong(p.c_in) + ulong(c)) * hw;
    if (y0 >= 0 && x0 >= 0) vt_atomic_add_f32(dx_plane + ulong(y0) * ulong(p.w) + ulong(x0), dc * hy * hx);
    if (y0 >= 0 && x1 < int(p.w)) vt_atomic_add_f32(dx_plane + ulong(y0) * ulong(p.w) + ulong(x1), dc * hy * lx);
    if (y1 < int(p.h) && x0 >= 0) vt_atomic_add_f32(dx_plane + ulong(y1) * ulong(p.w) + ulong(x0), dc * ly * hx);
    if (y1 < int(p.h) && x1 < int(p.w)) vt_atomic_add_f32(dx_plane + ulong(y1) * ulong(p.w) + ulong(x1), dc * ly * lx);
}

struct GroupNormBwdParams {
    uint batch;
    uint channels;
    uint hw;
    uint num_groups;
    float eps;
    uint has_affine;
    float beta;
    uint _pad;
};

/// Exact FP32 GroupNorm / InstanceNorm2d backward (`d_x`, atomic-free per `(b, g)`).
/// Grid: `(batch * num_groups, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void group_norm_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device float* dx [[buffer(3)]],
    constant GroupNormBwdParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint total_groups = p.batch * p.num_groups;
    if (tgid >= total_groups) return;

    uint b = tgid / p.num_groups;
    uint g = tgid % p.num_groups;
    uint c_per_g = p.channels / p.num_groups;
    uint c0 = g * c_per_g;
    ulong n_elems = ulong(c_per_g) * ulong(p.hw);
    ulong base_off = (ulong(b) * ulong(p.channels) + ulong(c0)) * ulong(p.hw);
    device const float* xg = x + base_off;
    device const float* dyg = dy + base_off;
    device float* dxg = dx + base_off;

    threadgroup float s_red[4];

    float lsum = 0.0f;
    for (ulong i = ulong(tid); i < n_elems; i += 128ul) lsum += xg[i];
    lsum = simd_sum(lsum);
    if (lane == 0u) s_red[sgitg] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(n_elems);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lvar = 0.0f;
    for (ulong i = ulong(tid); i < n_elems; i += 128ul) {
        float d = xg[i] - mean;
        lvar = fma(d, d, lvar);
    }
    lvar = simd_sum(lvar);
    if (lane == 0u) s_red[sgitg] = lvar;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = precise::rsqrt((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(n_elems) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lc1 = 0.0f;
    float lc2 = 0.0f;
    for (ulong i = ulong(tid); i < n_elems; i += 128ul) {
        uint c = c0 + uint(i / ulong(p.hw));
        float gw = (p.has_affine != 0u) ? weight[c] : 1.0f;
        float gy = dyg[i] * gw;
        float xhat = (xg[i] - mean) * inv_std;
        lc1 = fma(gy, xhat, lc1);
        lc2 += gy;
    }
    lc1 = simd_sum(lc1);
    if (lane == 0u) s_red[sgitg] = lc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float c1 = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(n_elems);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    lc2 = simd_sum(lc2);
    if (lane == 0u) s_red[sgitg] = lc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float c2 = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(n_elems);

    for (ulong i = ulong(tid); i < n_elems; i += 128ul) {
        uint c = c0 + uint(i / ulong(p.hw));
        float gw = (p.has_affine != 0u) ? weight[c] : 1.0f;
        float gy = dyg[i] * gw;
        float xhat = (xg[i] - mean) * inv_std;
        float gx = inv_std * (gy - c2 - xhat * c1);
        dxg[i] = (p.beta == 0.0f) ? gx : fma(p.beta, dxg[i], gx);
    }
}

struct LayerNormBwdParams {
    uint rows;
    uint cols;
    float eps;
    uint has_affine;
    float beta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

/// Exact FP32 LayerNorm backward (`d_x`, atomic-free per row).
/// Grid: `(rows, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void layernorm_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device float* dx [[buffer(3)]],
    constant LayerNormBwdParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.rows) return;
    ulong row_off = ulong(tgid) * ulong(p.cols);
    device const float* xr = x + row_off;
    device const float* dyr = dy + row_off;
    device float* dxr = dx + row_off;

    threadgroup float s_red[4];

    float lsum = 0.0f;
    for (uint i = tid; i < p.cols; i += 128u) lsum += xr[i];
    lsum = simd_sum(lsum);
    if (lane == 0u) s_red[sgitg] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(p.cols);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lvar = 0.0f;
    for (uint i = tid; i < p.cols; i += 128u) {
        float d = xr[i] - mean;
        lvar = fma(d, d, lvar);
    }
    lvar = simd_sum(lvar);
    if (lane == 0u) s_red[sgitg] = lvar;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = precise::rsqrt((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(p.cols) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lc1 = 0.0f;
    float lc2 = 0.0f;
    for (uint i = tid; i < p.cols; i += 128u) {
        float gw = (p.has_affine != 0u) ? weight[i] : 1.0f;
        float gy = dyr[i] * gw;
        float xhat = (xr[i] - mean) * inv_std;
        lc1 = fma(gy, xhat, lc1);
        lc2 += gy;
    }
    lc1 = simd_sum(lc1);
    if (lane == 0u) s_red[sgitg] = lc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float c1 = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(p.cols);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    lc2 = simd_sum(lc2);
    if (lane == 0u) s_red[sgitg] = lc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float c2 = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(p.cols);

    for (uint i = tid; i < p.cols; i += 128u) {
        float gw = (p.has_affine != 0u) ? weight[i] : 1.0f;
        float gy = dyr[i] * gw;
        float xhat = (xr[i] - mean) * inv_std;
        float gx = inv_std * (gy - c2 - xhat * c1);
        dxr[i] = (p.beta == 0.0f) ? gx : fma(p.beta, dxr[i], gx);
    }
}

/// Computes per-group FP32 `(mean, inv_std)` for `GroupNorm` weight/bias backward (`[batch * num_groups]`).
/// Grid: `(batch * num_groups, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void group_norm_stats_f32(
    device const float* x [[buffer(0)]],
    device float* mean_out [[buffer(1)]],
    device float* inv_std_out [[buffer(2)]],
    constant GroupNormBwdParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint total_groups = p.batch * p.num_groups;
    if (tgid >= total_groups) return;
    uint b = tgid / p.num_groups;
    uint g = tgid % p.num_groups;
    uint c_per_g = p.channels / p.num_groups;
    ulong n_elems = ulong(c_per_g) * ulong(p.hw);
    ulong base_off = (ulong(b) * ulong(p.channels) + ulong(g * c_per_g)) * ulong(p.hw);
    device const float* xg = x + base_off;
    threadgroup float s_red[4];

    float lsum = 0.0f;
    for (ulong i = ulong(tid); i < n_elems; i += 128ul) lsum += xg[i];
    lsum = simd_sum(lsum);
    if (lane == 0u) s_red[sgitg] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(n_elems);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lvar = 0.0f;
    for (ulong i = ulong(tid); i < n_elems; i += 128ul) {
        float d = xg[i] - mean;
        lvar = fma(d, d, lvar);
    }
    lvar = simd_sum(lvar);
    if (lane == 0u) s_red[sgitg] = lvar;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = precise::rsqrt((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(n_elems) + p.eps);
    if (tid == 0u) {
        mean_out[tgid] = mean;
        inv_std_out[tgid] = inv_std;
    }
}

/// Zero-atomic deterministic GroupNorm affine parameter gradients `dw[C]` & `db[C]`.
/// Grid: `(channels, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void group_norm_bwd_dw_db_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device const float* mean_in [[buffer(2)]],
    device const float* inv_std_in [[buffer(3)]],
    device float* dw [[buffer(4)]],
    device float* db [[buffer(5)]],
    constant GroupNormBwdParams& p [[buffer(6)]],
    uint c [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (c >= p.channels) return;
    uint c_per_g = p.channels / p.num_groups;
    uint g = c / c_per_g;
    ulong total_bhw = ulong(p.batch) * ulong(p.hw);
    float ldw = 0.0f;
    float ldb = 0.0f;
    for (ulong idx = ulong(tid); idx < total_bhw; idx += 128ul) {
        uint b = uint(idx / ulong(p.hw));
        ulong s_off = idx - ulong(b) * ulong(p.hw);
        ulong off = (ulong(b) * ulong(p.channels) + ulong(c)) * ulong(p.hw) + s_off;
        uint bg = b * p.num_groups + g;
        float xhat = (x[off] - mean_in[bg]) * inv_std_in[bg];
        float g_out = dy[off];
        ldw = fma(g_out, xhat, ldw);
        ldb += g_out;
    }
    threadgroup float s_dw[4];
    threadgroup float s_db[4];
    ldw = simd_sum(ldw);
    ldb = simd_sum(ldb);
    if (lane == 0u) {
        s_dw[sgitg] = ldw;
        s_db[sgitg] = ldb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tdw = s_dw[0] + s_dw[1] + s_dw[2] + s_dw[3];
        float tdb = s_db[0] + s_db[1] + s_db[2] + s_db[3];
        dw[c] = (p.beta == 0.0f) ? tdw : fma(p.beta, dw[c], tdw);
        db[c] = (p.beta == 0.0f) ? tdb : fma(p.beta, db[c], tdb);
    }
}

/// Computes per-row FP32 `(mean, inv_std)` for `LayerNorm` weight/bias backward (`[rows]`).
/// Grid: `(rows, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void layernorm_stats_f32(
    device const float* x [[buffer(0)]],
    device float* mean_out [[buffer(1)]],
    device float* inv_std_out [[buffer(2)]],
    constant LayerNormBwdParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.rows) return;
    device const float* xr = x + ulong(tgid) * ulong(p.cols);
    threadgroup float s_red[4];

    float lsum = 0.0f;
    for (uint i = tid; i < p.cols; i += 128u) lsum += xr[i];
    lsum = simd_sum(lsum);
    if (lane == 0u) s_red[sgitg] = lsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(p.cols);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lvar = 0.0f;
    for (uint i = tid; i < p.cols; i += 128u) {
        float d = xr[i] - mean;
        lvar = fma(d, d, lvar);
    }
    lvar = simd_sum(lvar);
    if (lane == 0u) s_red[sgitg] = lvar;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = precise::rsqrt((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / float(p.cols) + p.eps);
    if (tid == 0u) {
        mean_out[tgid] = mean;
        inv_std_out[tgid] = inv_std;
    }
}

/// Zero-atomic deterministic LayerNorm affine parameter gradients `dw[cols]` & `db[cols]`.
/// Grid: `(cols, 1, 1)` threadgroups, Threadgroup: `(64, 1, 1)`.
kernel void layernorm_bwd_dw_db_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device const float* mean_in [[buffer(2)]],
    device const float* inv_std_in [[buffer(3)]],
    device float* dw [[buffer(4)]],
    device float* db [[buffer(5)]],
    constant LayerNormBwdParams& p [[buffer(6)]],
    uint c [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (c >= p.cols) return;
    float ldw = 0.0f;
    float ldb = 0.0f;
    for (uint r = tid; r < p.rows; r += 64u) {
        ulong off = ulong(r) * ulong(p.cols) + ulong(c);
        float xhat = (x[off] - mean_in[r]) * inv_std_in[r];
        float g_out = dy[off];
        ldw = fma(g_out, xhat, ldw);
        ldb += g_out;
    }
    threadgroup float s_dw[2];
    threadgroup float s_db[2];
    ldw = simd_sum(ldw);
    ldb = simd_sum(ldb);
    if (lane == 0u) {
        s_dw[sgitg] = ldw;
        s_db[sgitg] = ldb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tdw = s_dw[0] + s_dw[1];
        float tdb = s_db[0] + s_db[1];
        dw[c] = (p.beta == 0.0f) ? tdw : fma(p.beta, dw[c], tdw);
        db[c] = (p.beta == 0.0f) ? tdb : fma(p.beta, db[c], tdb);
    }
}

struct ActBwdParams {
    uint count;
    uint act_mode;
    float beta;
    uint _pad;
};

/// Elementwise activation backward (`SiLU/ReLU/Sigmoid/Tanh`) with optional `beta` accumulate.
kernel void vision_act_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant ActBwdParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float g = dy[gid] * vt_act_deriv_f32(x[gid], p.act_mode);
    dx[gid] = (p.beta == 0.0f) ? g : fma(p.beta, dx[gid], g);
}

struct GeGluBwdParams {
    uint rows;
    uint half_dim;
};

/// Exact GeGLU backward: `x[rows, 2*D]`, `dy[rows, D]` -> `dx[rows, 2*D]`.
kernel void vision_geglu_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device float* dx [[buffer(2)]],
    constant GeGluBwdParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.rows) * ulong(p.half_dim);
    if (ulong(gid) >= total) return;
    ulong row = ulong(gid) / ulong(p.half_dim);
    ulong col = ulong(gid) - row * ulong(p.half_dim);
    ulong base = row * ulong(p.half_dim) * 2ul;

    float val = x[base + col];
    float gate = x[base + ulong(p.half_dim) + col];
    float g_out = dy[gid];

    float cdf = 0.5f * (1.0f + vt_erf_f32(gate * 0.7071067811865475f));
    float pdf = 0.3989422804014327f * exp(-0.5f * gate * gate);
    float gelu = gate * cdf;
    float dgelu = cdf + gate * pdf;

    dx[base + col] = g_out * gelu;
    dx[base + ulong(p.half_dim) + col] = g_out * val * dgelu;
}

struct MhaSdpaBwdParams {
    uint batch;
    uint num_heads;
    uint q_len;
    uint k_len;
    uint head_dim;
    float scale;
};

/// Exact FP32 SDPA backward pass 1: computes `dQ`, `lse[B*H, q_len]`, `delta[B*H, q_len]`.
/// Grid: `(q_len, batch * num_heads, 1)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void mha_sdpa_bwd_dq_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* out [[buffer(3)]],
    device const float* dout [[buffer(4)]],
    device float* dq [[buffer(5)]],
    device float* lse [[buffer(6)]],
    device float* delta [[buffer(7)]],
    constant MhaSdpaBwdParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qi = tgid.x;
    uint bh = tgid.y;
    if (qi >= p.q_len || bh >= p.batch * p.num_heads) return;

    uint b = bh / p.num_heads;
    uint h = bh % p.num_heads;
    uint inner_dim = p.num_heads * p.head_dim;

    ulong q_off = (ulong(b) * ulong(p.q_len) + ulong(qi)) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* q_ptr = q + q_off;
    device const float* o_ptr = out + q_off;
    device const float* do_ptr = dout + q_off;
    device float* dq_ptr = dq + q_off;
    device const float* k_base = k + ulong(b) * ulong(p.k_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* v_base = v + ulong(b) * ulong(p.k_len) * ulong(inner_dim) + ulong(h * p.head_dim);

    float q_reg[16];
    float do_reg[16];
    float dq_acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint n_chunks = (p.head_dim + 31u) >> 5;

    float d_dot = 0.0f;
    for (uint c = 0u; c < n_chunks; ++c) {
        uint d = c * 32u + lane;
        if (d < p.head_dim) {
            q_reg[c] = q_ptr[d];
            do_reg[c] = do_ptr[d];
            d_dot = fma(do_reg[c], o_ptr[d], d_dot);
        } else {
            q_reg[c] = 0.0f;
            do_reg[c] = 0.0f;
        }
    }
    float d_i = simd_sum(d_dot);

    // Pass 1: exact log-sum-exp over k_len
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (uint ki = 0u; ki < p.k_len; ++ki) {
        device const float* k_ptr = k_base + ulong(ki) * ulong(inner_dim);
        float dot_val = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < p.head_dim) dot_val = fma(q_reg[c], k_ptr[d], dot_val);
        }
        float sc = simd_sum(dot_val) * p.scale;
        float m_new = max(m_max, sc);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        l_sum = fma(l_sum, alpha, exp(sc - m_new));
        m_max = m_new;
    }
    float lse_i = m_max + log(l_sum);
    if (lane == 0u) {
        ulong stat_idx = ulong(bh) * ulong(p.q_len) + ulong(qi);
        lse[stat_idx] = lse_i;
        delta[stat_idx] = d_i;
    }

    // Pass 2: accumulate dQ_i
    for (uint ki = 0u; ki < p.k_len; ++ki) {
        device const float* k_ptr = k_base + ulong(ki) * ulong(inner_dim);
        device const float* v_ptr = v_base + ulong(ki) * ulong(inner_dim);
        float qk = 0.0f;
        float dov = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < p.head_dim) {
                qk = fma(q_reg[c], k_ptr[d], qk);
                dov = fma(do_reg[c], v_ptr[d], dov);
            }
        }
        float sc = simd_sum(qk) * p.scale;
        float dp = simd_sum(dov);
        float pv = exp(sc - lse_i);
        float ds = pv * (dp - d_i) * p.scale;
        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < p.head_dim) {
                dq_acc[c] = fma(ds, k_ptr[d], dq_acc[c]);
            }
        }
    }

    for (uint c = 0u; c < n_chunks; ++c) {
        uint d = c * 32u + lane;
        if (d < p.head_dim) dq_ptr[d] = dq_acc[c];
    }
}

/// Exact FP32 SDPA backward pass 2: atomic-free `dK` & `dV` per key position.
/// Grid: `(k_len, batch * num_heads, 1)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void mha_sdpa_bwd_dkv_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device float* dk [[buffer(6)]],
    device float* dv [[buffer(7)]],
    constant MhaSdpaBwdParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint ki = tgid.x;
    uint bh = tgid.y;
    if (ki >= p.k_len || bh >= p.batch * p.num_heads) return;

    uint b = bh / p.num_heads;
    uint h = bh % p.num_heads;
    uint inner_dim = p.num_heads * p.head_dim;

    ulong k_off = (ulong(b) * ulong(p.k_len) + ulong(ki)) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* k_ptr = k + k_off;
    device const float* v_ptr = v + k_off;
    device float* dk_ptr = dk + k_off;
    device float* dv_ptr = dv + k_off;
    device const float* q_base = q + ulong(b) * ulong(p.q_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* do_base = dout + ulong(b) * ulong(p.q_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    ulong stat_base = ulong(bh) * ulong(p.q_len);

    float k_reg[16];
    float v_reg[16];
    float dk_acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float dv_acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint n_chunks = (p.head_dim + 31u) >> 5;

    for (uint c = 0u; c < n_chunks; ++c) {
        uint d = c * 32u + lane;
        k_reg[c] = (d < p.head_dim) ? k_ptr[d] : 0.0f;
        v_reg[c] = (d < p.head_dim) ? v_ptr[d] : 0.0f;
    }

    for (uint qi = 0u; qi < p.q_len; ++qi) {
        device const float* q_ptr = q_base + ulong(qi) * ulong(inner_dim);
        device const float* do_ptr = do_base + ulong(qi) * ulong(inner_dim);
        float qk = 0.0f;
        float dov = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < p.head_dim) {
                qk = fma(q_ptr[d], k_reg[c], qk);
                dov = fma(do_ptr[d], v_reg[c], dov);
            }
        }
        float sc = simd_sum(qk) * p.scale;
        float dp = simd_sum(dov);
        float pv = exp(sc - lse[stat_base + ulong(qi)]);
        float ds = pv * (dp - delta[stat_base + ulong(qi)]) * p.scale;

        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < p.head_dim) {
                dv_acc[c] = fma(pv, do_ptr[d], dv_acc[c]);
                dk_acc[c] = fma(ds, q_ptr[d], dk_acc[c]);
            }
        }
    }

    for (uint c = 0u; c < n_chunks; ++c) {
        uint d = c * 32u + lane;
        if (d < p.head_dim) {
            dk_ptr[d] = dk_acc[c];
            dv_ptr[d] = dv_acc[c];
        }
    }
}

struct UpsampleBwdParams {
    uint bc_count;
    uint h_in;
    uint w_in;
    uint h_out;
    uint w_out;
    float beta;
    uint _pad0;
    uint _pad1;
};

/// Atomic-free nearest-neighbor upsampling backward (matches `upsample_nearest_f32`).
kernel void upsample_nearest_bwd_f32(
    device const float* dy [[buffer(0)]],
    device float* dx [[buffer(1)]],
    constant UpsampleBwdParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.bc_count) * ulong(p.h_in) * ulong(p.w_in);
    if (ulong(gid) >= total) return;

    uint iw = uint(ulong(gid) % ulong(p.w_in));
    ulong tmp = ulong(gid) / ulong(p.w_in);
    uint ih = uint(tmp % ulong(p.h_in));
    ulong bc = tmp / ulong(p.h_in);

    // Output pixels `(oh, ow)` map to `(ih = oh * h_in / h_out, iw = ow * w_in / w_out)`.
    uint oh0 = (ih * p.h_out + p.h_in - 1u) / p.h_in;
    uint oh1 = min(p.h_out, ((ih + 1u) * p.h_out + p.h_in - 1u) / p.h_in);
    uint ow0 = (iw * p.w_out + p.w_in - 1u) / p.w_in;
    uint ow1 = min(p.w_out, ((iw + 1u) * p.w_out + p.w_in - 1u) / p.w_in);

    device const float* dy_plane = dy + bc * ulong(p.h_out) * ulong(p.w_out);
    float acc = 0.0f;
    for (uint oh = oh0; oh < oh1; ++oh) {
        if ((oh * p.h_in) / p.h_out != ih) continue;
        for (uint ow = ow0; ow < ow1; ++ow) {
            if ((ow * p.w_in) / p.w_out != iw) continue;
            acc += dy_plane[ulong(oh) * ulong(p.w_out) + ulong(ow)];
        }
    }
    dx[gid] = (p.beta == 0.0f) ? acc : fma(p.beta, dx[gid], acc);
}

/// Atomic-free bilinear upsampling backward (`align_corners=False`, matches `upsample_bilinear_f32`).
kernel void upsample_bilinear_bwd_f32(
    device const float* dy [[buffer(0)]],
    device float* dx [[buffer(1)]],
    constant UpsampleBwdParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.bc_count) * ulong(p.h_in) * ulong(p.w_in);
    if (ulong(gid) >= total) return;

    uint iw = uint(ulong(gid) % ulong(p.w_in));
    ulong tmp = ulong(gid) / ulong(p.w_in);
    uint ih = uint(tmp % ulong(p.h_in));
    ulong bc = tmp / ulong(p.h_in);

    float sy = float(p.h_in) / float(p.h_out);
    float sx = float(p.w_in) / float(p.w_out);
    float inv_sy = float(p.h_out) / float(p.h_in);
    float inv_sx = float(p.w_out) / float(p.w_in);

    int oh_lo = max(0, int(floor((float(ih) - 1.0f) * inv_sy)) - 1);
    int oh_hi = min(int(p.h_out), int(ceil((float(ih) + 1.0f) * inv_sy)) + 2);
    int ow_lo = max(0, int(floor((float(iw) - 1.0f) * inv_sx)) - 1);
    int ow_hi = min(int(p.w_out), int(ceil((float(iw) + 1.0f) * inv_sx)) + 2);

    device const float* dy_plane = dy + bc * ulong(p.h_out) * ulong(p.w_out);
    float acc = 0.0f;
    for (int oh = oh_lo; oh < oh_hi; ++oh) {
        float fy = (float(oh) + 0.5f) * sy - 0.5f;
        float fy_c = clamp(fy, 0.0f, float(p.h_in - 1u));
        uint y0 = uint(floor(fy_c));
        uint y1 = min(y0 + 1u, p.h_in - 1u);
        float ly = fy_c - float(y0);
        float wy = 0.0f;
        if (y0 == ih) wy += (1.0f - ly);
        if (y1 == ih) wy += ly;
        if (wy == 0.0f) continue;

        for (int ow = ow_lo; ow < ow_hi; ++ow) {
            float fx = (float(ow) + 0.5f) * sx - 0.5f;
            float fx_c = clamp(fx, 0.0f, float(p.w_in - 1u));
            uint x0 = uint(floor(fx_c));
            uint x1 = min(x0 + 1u, p.w_in - 1u);
            float lx = fx_c - float(x0);
            float wx = 0.0f;
            if (x0 == iw) wx += (1.0f - lx);
            if (x1 == iw) wx += lx;
            if (wx == 0.0f) continue;
            acc = fma(wy * wx, dy_plane[ulong(oh) * ulong(p.w_out) + ulong(ow)], acc);
        }
    }
    dx[gid] = (p.beta == 0.0f) ? acc : fma(p.beta, dx[gid], acc);
}

struct Pool2x2BwdParams {
    uint batch;
    uint channels;
    uint h_in;
    uint w_in;
    float beta;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

/// 2x2 stride-2 AvgPool2d backward (`d_x[b, c, ih, iw] = 0.25 * d_y[b, c, ih/2, iw/2]`).
kernel void avg_pool2d_2x2_bwd_f32(
    device const float* dy [[buffer(0)]],
    device float* dx [[buffer(1)]],
    constant Pool2x2BwdParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.batch) * ulong(p.channels) * ulong(p.h_in) * ulong(p.w_in);
    if (ulong(gid) >= total) return;

    uint iw = uint(ulong(gid) % ulong(p.w_in));
    ulong tmp = ulong(gid) / ulong(p.w_in);
    uint ih = uint(tmp % ulong(p.h_in));
    ulong bc = tmp / ulong(p.h_in);

    uint h_out = p.h_in / 2u;
    uint w_out = p.w_in / 2u;
    uint oh = ih >> 1;
    uint ow = iw >> 1;
    float v = (oh < h_out && ow < w_out)
        ? 0.25f * dy[(bc * ulong(h_out) + ulong(oh)) * ulong(w_out) + ulong(ow)]
        : 0.0f;
    dx[gid] = (p.beta == 0.0f) ? v : fma(p.beta, dx[gid], v);
}

struct GlobalPoolBwdParams {
    uint bc_count;
    uint hw;
    float beta;
    uint _pad;
};

/// AdaptiveAvgPool2d(1, 1) backward: broadcasts `dy[bc] / hw` into `dx[bc, hw]`.
kernel void adaptive_avg_pool2d_1x1_bwd_f32(
    device const float* dy [[buffer(0)]],
    device float* dx [[buffer(1)]],
    constant GlobalPoolBwdParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.bc_count) * ulong(p.hw);
    if (ulong(gid) >= total) return;
    ulong bc = ulong(gid) / ulong(p.hw);
    float v = dy[bc] / float(p.hw);
    dx[gid] = (p.beta == 0.0f) ? v : fma(p.beta, dx[gid], v);
}

struct PixelShuffleBwdParams {
    uint batch;
    uint c_out;
    uint h_in;
    uint w_in;
};

/// PixelShuffle(2) backward (`PixelUnshuffle(2)`): `dy[B, Cout, 2H, 2W]` -> `dx[B, Cout*4, H, W]`.
kernel void pixel_shuffle_2x_bwd_f32(
    device const float* dy [[buffer(0)]],
    device float* dx [[buffer(1)]],
    constant PixelShuffleBwdParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c_in = p.c_out * 4u;
    ulong total = ulong(p.batch) * ulong(c_in) * ulong(p.h_in) * ulong(p.w_in);
    if (ulong(gid) >= total) return;

    uint iw = uint(ulong(gid) % ulong(p.w_in));
    ulong tmp = ulong(gid) / ulong(p.w_in);
    uint ih = uint(tmp % ulong(p.h_in));
    tmp /= ulong(p.h_in);
    uint ci = uint(tmp % ulong(c_in));
    uint b = uint(tmp / ulong(c_in));

    uint co = ci >> 2;
    uint sub = ci & 3u;
    uint oh = ih * 2u + (sub >> 1);
    uint ow = iw * 2u + (sub & 1u);

    ulong src = ((ulong(b) * ulong(p.c_out) + ulong(co)) * ulong(p.h_in * 2u) + ulong(oh))
        * ulong(p.w_in * 2u) + ulong(ow);
    dx[gid] = dy[src];
}

struct ChannelModBwdParams {
    uint batch;
    uint channels;
    uint hw;
    uint mode; // 0: add, 1: scale, 2: FiLM
};

/// Backward of `channel_modulate_f32`: computes `dx[B, C, HW]` and `dparam[B, C or 2C]`.
/// Grid: `(batch * channels, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void channel_modulate_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* param [[buffer(1)]],
    device const float* dy [[buffer(2)]],
    device float* dx [[buffer(3)]],
    device float* dparam [[buffer(4)]],
    constant ChannelModBwdParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint total_bc = p.batch * p.channels;
    if (tgid >= total_bc) return;

    uint b = tgid / p.channels;
    uint c = tgid % p.channels;
    ulong base = ulong(tgid) * ulong(p.hw);

    float sc = 1.0f;
    if (p.mode == 1u) {
        sc = param[ulong(b) * ulong(p.channels) + ulong(c)];
    } else if (p.mode == 2u) {
        sc = 1.0f + param[ulong(b) * ulong(p.channels) * 2ul + ulong(c)];
    }

    float l_sum_dy = 0.0f;
    float l_sum_xdy = 0.0f;
    for (uint i = tid; i < p.hw; i += 128u) {
        float g = dy[base + ulong(i)];
        dx[base + ulong(i)] = (p.mode == 0u) ? g : (g * sc);
        l_sum_dy += g;
        if (p.mode != 0u) {
            l_sum_xdy = fma(x[base + ulong(i)], g, l_sum_xdy);
        }
    }

    threadgroup float s_dy[4];
    threadgroup float s_xdy[4];
    l_sum_dy = simd_sum(l_sum_dy);
    l_sum_xdy = simd_sum(l_sum_xdy);
    if (lane == 0u) {
        s_dy[sgitg] = l_sum_dy;
        s_xdy[sgitg] = l_sum_xdy;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float sum_dy = s_dy[0] + s_dy[1] + s_dy[2] + s_dy[3];
        float sum_xdy = s_xdy[0] + s_xdy[1] + s_xdy[2] + s_xdy[3];
        if (p.mode == 0u) {
            dparam[ulong(b) * ulong(p.channels) + ulong(c)] = sum_dy;
        } else if (p.mode == 1u) {
            dparam[ulong(b) * ulong(p.channels) + ulong(c)] = sum_xdy;
        } else {
            ulong p_base = ulong(b) * ulong(p.channels) * 2ul;
            dparam[p_base + ulong(c)] = sum_xdy;
            dparam[p_base + ulong(p.channels) + ulong(c)] = sum_dy;
        }
    }
}

struct SplitChannelsParams {
    uint batch;
    uint c1;
    uint c2;
    uint hw;
    float beta_a;
    float beta_b;
    uint _pad0;
    uint _pad1;
};

/// Backward of `concat_channels_f32`: splits `dy[B, C1+C2, HW]` into `da[B, C1, HW]` and `db[B, C2, HW]`.
kernel void split_channels_f32(
    device const float* dy [[buffer(0)]],
    device float* da [[buffer(1)]],
    device float* db [[buffer(2)]],
    constant SplitChannelsParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c_tot = p.c1 + p.c2;
    ulong total = ulong(p.batch) * ulong(c_tot) * ulong(p.hw);
    if (ulong(gid) >= total) return;

    uint pos = uint(ulong(gid) % ulong(p.hw));
    ulong tmp = ulong(gid) / ulong(p.hw);
    uint c = uint(tmp % ulong(c_tot));
    uint b = uint(tmp / ulong(c_tot));
    float g = dy[gid];

    if (c < p.c1) {
        ulong off = (ulong(b) * ulong(p.c1) + ulong(c)) * ulong(p.hw) + ulong(pos);
        da[off] = (p.beta_a == 0.0f) ? g : fma(p.beta_a, da[off], g);
    } else {
        ulong off = (ulong(b) * ulong(p.c2) + ulong(c - p.c1)) * ulong(p.hw) + ulong(pos);
        db[off] = (p.beta_b == 0.0f) ? g : fma(p.beta_b, db[off], g);
    }
}

struct MseLossParams {
    uint count;
    float grad_scale;
    uint _pad0;
    uint _pad1;
};

/// Computes `d_pred[i] = grad_scale * (pred[i] - target[i])` and partial squared-error sums.
/// Grid: `(num_blocks, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void mse_loss_bwd_f32(
    device const float* pred [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device float* d_pred [[buffer(2)]],
    device float* partial_sq [[buffer(3)]],
    constant MseLossParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]]
) {
    float acc = 0.0f;
    uint stride = num_tgs * 256u;
    for (uint i = tgid * 256u + tid; i < p.count; i += stride) {
        float diff = pred[i] - target[i];
        d_pred[i] = diff * p.grad_scale;
        acc = fma(diff, diff, acc);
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

/// Element-weighted MSE loss + gradient backward:
/// `d_pred[i] = grad_scale * weight[i] * (pred[i] - target[i])`,
/// `partial_sq[tgid] = sum(weight[i] * (pred[i] - target[i])^2)`.
kernel void weighted_mse_loss_bwd_f32(
    device const float* pred [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    device float* d_pred [[buffer(3)]],
    device float* partial_sq [[buffer(4)]],
    constant MseLossParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]]
) {
    float acc = 0.0f;
    uint stride = num_tgs * 256u;
    for (uint i = tgid * 256u + tid; i < p.count; i += stride) {
        float diff = pred[i] - target[i];
        float w = weight[i];
        float wdiff = w * diff;
        d_pred[i] = wdiff * p.grad_scale;
        acc = fma(wdiff, diff, acc);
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

/// Block-reduced L1 absolute sum: `partial_sum[tgid] = sum(|x[i]|)`.
kernel void abs_sum_f32(
    device const float* x [[buffer(0)]],
    device float* partial_sum [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]]
) {
    float acc = 0.0f;
    uint stride = num_tgs * 256u;
    for (uint i = tgid * 256u + tid; i < count; i += stride) {
        acc += fabs(x[i]);
    }
    threadgroup float sg_buf[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float s = simd_sum(acc);
    if (lane == 0u) sg_buf[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) partial_sum[tgid] = tot;
    }
}

struct EmaLerpParams {
    uint count;
    float decay;
};

/// In-place exponential moving average update: `ema[i] = decay * ema[i] + (1 - decay) * param[i]`.
kernel void ema_lerp_f32(
    device float* ema [[buffer(0)]],
    device const float* param [[buffer(1)]],
    constant EmaLerpParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    ema[gid] = fma(p.decay, ema[gid], (1.0f - p.decay) * param[gid]);
}

// ============================================================================
// Metal 4 NAX 64x64x32 Backward GEMMs (`nn`, `tn`, `nt_acc`) — zero SMEM / zero barriers
// ============================================================================
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX FP32 GEMM NN: `C[M, N] = beta * C + alpha * A[M, K] @ B[K, N]`.
/// Grid: `(ceil(N / 64), ceil(M / 64), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void f32_gemm_nn_nax(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant F32GemmAccParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));

    using DevF32Tensor = metal::tensor<device float, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevF32Tensor, DevF32Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device float* a_base = const_cast<device float*>(a) + size_t(row0) * size_t(p.k);
    device float* b_base = const_cast<device float*>(b) + size_t(col0);
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        int k_rem = int(min(BK, p.k - k0));
        auto tA = DevF32Tensor(a_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(p.k)});
        auto tB = DevF32Tensor(b_base + size_t(k0) * size_t(p.n), dextents<int, 2>(n_rem, k_rem), array<int, 2>{1, int(p.n)});
        mm.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < p.m && gn < p.n) {
                size_t off = size_t(gm) * size_t(p.n) + size_t(gn);
                float v = p.alpha * cT[i];
                c[off] = (p.beta == 0.0f) ? v : fma(p.beta, c[off], v);
            }
        }
    }
}

/// Metal 4 NAX FP32 GEMM TN: `C[M, N] = beta * C + alpha * A[K, M]^T @ B[K, N]`.
/// Grid: `(ceil(N / 64), ceil(M / 64), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void f32_gemm_tn_nax(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant F32GemmAccParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));

    using DevF32Tensor = metal::tensor<device float, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        true, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevF32Tensor, DevF32Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device float* a_base = const_cast<device float*>(a) + size_t(row0);
    device float* b_base = const_cast<device float*>(b) + size_t(col0);
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        int k_rem = int(min(BK, p.k - k0));
        auto tA = DevF32Tensor(a_base + size_t(k0) * size_t(p.m), dextents<int, 2>(m_rem, k_rem), array<int, 2>{1, int(p.m)});
        auto tB = DevF32Tensor(b_base + size_t(k0) * size_t(p.n), dextents<int, 2>(n_rem, k_rem), array<int, 2>{1, int(p.n)});
        mm.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < p.m && gn < p.n) {
                size_t off = size_t(gm) * size_t(p.n) + size_t(gn);
                float v = p.alpha * cT[i];
                c[off] = (p.beta == 0.0f) ? v : fma(p.beta, c[off], v);
            }
        }
    }
}

/// Metal 4 NAX FP32 GEMM NT: `C[M, N] = beta * C + alpha * A[M, K] @ B[N, K]^T`.
/// Grid: `(ceil(N / 64), ceil(M / 64), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void f32_gemm_nt_acc_nax(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant F32GemmAccParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;

    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    int m_rem = int(min(BM, p.m - row0));
    int n_rem = int(min(BN, p.n - col0));

    using DevF32Tensor = metal::tensor<device float, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<DevF32Tensor, DevF32Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    device float* a_base = const_cast<device float*>(a) + size_t(row0) * size_t(p.k);
    device float* b_base = const_cast<device float*>(b) + size_t(col0) * size_t(p.k);
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        int k_rem = int(min(BK, p.k - k0));
        auto tA = DevF32Tensor(a_base + k0, dextents<int, 2>(k_rem, m_rem), array<int, 2>{1, int(p.k)});
        auto tB = DevF32Tensor(b_base + k0, dextents<int, 2>(k_rem, n_rem), array<int, 2>{1, int(p.k)});
        mm.run(tA, tB, cT);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint gm = row0 + uint(coord[1]);
            uint gn = col0 + uint(coord[0]);
            if (gm < p.m && gn < p.n) {
                size_t off = size_t(gm) * size_t(p.n) + size_t(gn);
                float v = p.alpha * cT[i];
                c[off] = (p.beta == 0.0f) ? v : fma(p.beta, c[off], v);
            }
        }
    }
}
#endif

// ============================================================================
// Tiled FlashAttention-2 Exact FP32 Backward (`simdgroup_float8x8`, `head_dim <= 128`)
// 16x lower DRAM traffic vs untiled `mha_sdpa_bwd_{dq,dkv}_f32`.
// ============================================================================

/// Tiled FA2 SDPA backward pass 1: computes `lse`, `delta`, and `dQ` (`head_dim <= 128`,
/// `(head_dim & 7) == 0`).
/// Grid: `(ceil(q_len / 16), batch * num_heads, 1)` threadgroups, Threadgroup: `(64, 1, 1)`.
kernel void mha_sdpa_bwd_dq_fa2_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* out [[buffer(3)]],
    device const float* dout [[buffer(4)]],
    device float* dq [[buffer(5)]],
    device float* lse [[buffer(6)]],
    device float* delta [[buffer(7)]],
    constant MhaSdpaBwdParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ = 16u;
    constexpr uint BK = 16u;
    constexpr uint D_PAD = 132u;

    uint q_base = tgid.x * BQ;
    uint bh = tgid.y;
    if (q_base >= p.q_len || bh >= p.batch * p.num_heads) return;

    uint b = bh / p.num_heads;
    uint h = bh % p.num_heads;
    uint inner_dim = p.num_heads * p.head_dim;
    uint d_chunks = p.head_dim >> 3;
    uint d4 = p.head_dim >> 2;

    device const float* q_b = q + ulong(b) * ulong(p.q_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* o_b = out + ulong(b) * ulong(p.q_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* do_b = dout + ulong(b) * ulong(p.q_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device float* dq_b = dq + ulong(b) * ulong(p.q_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* k_b = k + ulong(b) * ulong(p.k_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* v_b = v + ulong(b) * ulong(p.k_len) * ulong(inner_dim) + ulong(h * p.head_dim);

    // Total SMEM: 3 * 16 * 132 * 4 + 2 * 16 * 16 * 4 + 256 = 27,648 B (< 32,768 B).
    threadgroup float sQ[BQ * D_PAD];
    threadgroup float sDO[BQ * D_PAD];
    threadgroup float sKV[BK * D_PAD];
    threadgroup float sS[BQ * BK];
    threadgroup float sDP[BQ * BK];
    threadgroup float sMax[BQ];
    threadgroup float sSum[BQ];
    threadgroup float sLse[BQ];
    threadgroup float sDelta[BQ];

    for (uint idx4 = tid; idx4 < BQ * d4; idx4 += 64u) {
        uint r = idx4 / d4;
        uint c4 = idx4 % d4;
        uint gq = q_base + r;
        threadgroup float4* dq_dst = reinterpret_cast<threadgroup float4*>(sQ + r * D_PAD + c4 * 4u);
        threadgroup float4* ddo_dst = reinterpret_cast<threadgroup float4*>(sDO + r * D_PAD + c4 * 4u);
        if (gq < p.q_len) {
            *dq_dst = *reinterpret_cast<device const float4*>(q_b + ulong(gq) * ulong(inner_dim) + ulong(c4 * 4u));
            *ddo_dst = *reinterpret_cast<device const float4*>(do_b + ulong(gq) * ulong(inner_dim) + ulong(c4 * 4u));
        } else {
            *dq_dst = float4(0.0f);
            *ddo_dst = float4(0.0f);
        }
    }
    if (tid < BQ) {
        sMax[tid] = -INFINITY;
        sSum[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_q0 = sg * 8u;

    // Compute delta_i = dot(dO_i, O_i) per row using the 2 simdgroups
    for (uint r = sg_q0; r < sg_q0 + 8u; ++r) {
        uint gq = q_base + r;
        float acc = 0.0f;
        if (gq < p.q_len) {
            device const float* op = o_b + ulong(gq) * ulong(inner_dim);
            for (uint d = lane; d < p.head_dim; d += 32u) {
                acc = fma(sDO[r * D_PAD + d], op[d], acc);
            }
        }
        float di = simd_sum(acc);
        if (lane == 0u) sDelta[r] = di;
    }

    // Pass 1: exact tiled log-sum-exp via simdgroup_float8x8
    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        uint k_lim = min(BK, p.k_len - k0);
        for (uint idx4 = tid; idx4 < BK * d4; idx4 += 64u) {
            uint r = idx4 / d4;
            uint c4 = idx4 % d4;
            uint gk = k0 + r;
            threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(sKV + r * D_PAD + c4 * 4u);
            if (r < k_lim) {
                *dst = *reinterpret_cast<device const float4*>(k_b + ulong(gk) * ulong(inner_dim) + ulong(c4 * 4u));
            } else {
                *dst = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dc = 0u; dc < d_chunks; ++dc) {
            uint d0 = dc * 8u;
            simdgroup_float8x8 q_m, k0_m, k1_m;
            simdgroup_load(q_m, sQ + sg_q0 * D_PAD + d0, D_PAD);
            simdgroup_load(k0_m, sKV + d0, D_PAD, ulong2(0, 0), true);
            simdgroup_load(k1_m, sKV + 8u * D_PAD + d0, D_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q_m, k0_m, s0);
            simdgroup_multiply_accumulate(s1, q_m, k1_m, s1);
        }
        simdgroup_store(s0, sS + sg_q0 * BK, BK);
        simdgroup_store(s1, sS + sg_q0 * BK + 8u, BK);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = sg_q0; r < sg_q0 + 8u; ++r) {
            uint gq = q_base + r;
            bool valid = (gq < p.q_len) && (lane < k_lim);
            float sc = valid ? (sS[r * BK + lane] * p.scale) : -INFINITY;
            float rmax = simd_max(sc);
            float pmax = sMax[r];
            float nmax = max(pmax, rmax);
            float alpha = (pmax == -INFINITY || nmax == -INFINITY) ? 0.0f : exp(pmax - nmax);
            float pv = (valid && nmax != -INFINITY) ? exp(sc - nmax) : 0.0f;
            float rsum = simd_sum(pv);
            if (lane == 0u) {
                sMax[r] = nmax;
                sSum[r] = fma(sSum[r], alpha, rsum);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < BQ) {
        uint gq = q_base + tid;
        float li = sMax[tid] + log(sSum[tid]);
        sLse[tid] = li;
        if (gq < p.q_len) {
            ulong stat_idx = ulong(bh) * ulong(p.q_len) + ulong(gq);
            lse[stat_idx] = li;
            delta[stat_idx] = sDelta[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: tiled dQ accumulation via simdgroup_float8x8
    simdgroup_float8x8 dq_acc[16];
    for (uint dc = 0u; dc < d_chunks; ++dc) {
        dq_acc[dc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        uint k_lim = min(BK, p.k_len - k0);
        // Load V -> compute dP = dO @ V^T
        for (uint idx4 = tid; idx4 < BK * d4; idx4 += 64u) {
            uint r = idx4 / d4;
            uint c4 = idx4 % d4;
            uint gk = k0 + r;
            threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(sKV + r * D_PAD + c4 * 4u);
            if (r < k_lim) {
                *dst = *reinterpret_cast<device const float4*>(v_b + ulong(gk) * ulong(inner_dim) + ulong(c4 * 4u));
            } else {
                *dst = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dp0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 dp1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dc = 0u; dc < d_chunks; ++dc) {
            uint d0 = dc * 8u;
            simdgroup_float8x8 do_m, v0_m, v1_m;
            simdgroup_load(do_m, sDO + sg_q0 * D_PAD + d0, D_PAD);
            simdgroup_load(v0_m, sKV + d0, D_PAD, ulong2(0, 0), true);
            simdgroup_load(v1_m, sKV + 8u * D_PAD + d0, D_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(dp0, do_m, v0_m, dp0);
            simdgroup_multiply_accumulate(dp1, do_m, v1_m, dp1);
        }
        simdgroup_store(dp0, sDP + sg_q0 * BK, BK);
        simdgroup_store(dp1, sDP + sg_q0 * BK + 8u, BK);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load K -> compute S = Q @ K^T, then dS = exp(S*scale - lse) * (dP - delta) * scale,
        // and immediately accumulate dQ += dS @ K while K stays hot in sKV!
        for (uint idx4 = tid; idx4 < BK * d4; idx4 += 64u) {
            uint r = idx4 / d4;
            uint c4 = idx4 % d4;
            uint gk = k0 + r;
            threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(sKV + r * D_PAD + c4 * 4u);
            if (r < k_lim) {
                *dst = *reinterpret_cast<device const float4*>(k_b + ulong(gk) * ulong(inner_dim) + ulong(c4 * 4u));
            } else {
                *dst = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dc = 0u; dc < d_chunks; ++dc) {
            uint d0 = dc * 8u;
            simdgroup_float8x8 q_m, k0_m, k1_m;
            simdgroup_load(q_m, sQ + sg_q0 * D_PAD + d0, D_PAD);
            simdgroup_load(k0_m, sKV + d0, D_PAD, ulong2(0, 0), true);
            simdgroup_load(k1_m, sKV + 8u * D_PAD + d0, D_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q_m, k0_m, s0);
            simdgroup_multiply_accumulate(s1, q_m, k1_m, s1);
        }
        simdgroup_store(s0, sS + sg_q0 * BK, BK);
        simdgroup_store(s1, sS + sg_q0 * BK + 8u, BK);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = lane; idx < 8u * BK; idx += 32u) {
            uint lr = idx / BK;
            uint lc = idx % BK;
            uint r = sg_q0 + lr;
            uint gq = q_base + r;
            float ds = 0.0f;
            if (gq < p.q_len && lc < k_lim) {
                float sc = sS[r * BK + lc] * p.scale;
                float pv = exp(sc - sLse[r]);
                ds = pv * (sDP[r * BK + lc] - sDelta[r]) * p.scale;
            }
            sS[r * BK + lc] = ds;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ds0, ds1;
        simdgroup_load(ds0, sS + sg_q0 * BK, BK);
        simdgroup_load(ds1, sS + sg_q0 * BK + 8u, BK);
        for (uint dc = 0u; dc < d_chunks; ++dc) {
            uint d0 = dc * 8u;
            simdgroup_float8x8 k0_m, k1_m;
            simdgroup_load(k0_m, sKV + d0, D_PAD);
            simdgroup_load(k1_m, sKV + 8u * D_PAD + d0, D_PAD);
            simdgroup_multiply_accumulate(dq_acc[dc], ds0, k0_m, dq_acc[dc]);
            simdgroup_multiply_accumulate(dq_acc[dc], ds1, k1_m, dq_acc[dc]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint dc0 = 0u; dc0 < d_chunks; dc0 += 2u) {
        uint cnt = min(2u, d_chunks - dc0);
        for (uint j = 0u; j < cnt; ++j) {
            simdgroup_store(dq_acc[dc0 + j], sS + sg_q0 * BK + j * 8u, BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint cols = cnt * 8u;
        uint d_base = dc0 * 8u;
        for (uint idx = lane; idx < 8u * cols; idx += 32u) {
            uint lr = idx / cols;
            uint lc = idx % cols;
            uint r = sg_q0 + lr;
            uint gq = q_base + r;
            if (gq < p.q_len) {
                dq_b[ulong(gq) * ulong(inner_dim) + ulong(d_base + lc)] = sS[r * BK + lc];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/// Tiled FA2 SDPA backward pass 2: atomic-free `dK` & `dV` (`head_dim <= 128`,
/// `(head_dim & 7) == 0`).
/// Grid: `(ceil(k_len / 16), batch * num_heads, 1)` threadgroups, Threadgroup: `(64, 1, 1)`.
kernel void mha_sdpa_bwd_dkv_fa2_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device float* dk [[buffer(6)]],
    device float* dv [[buffer(7)]],
    constant MhaSdpaBwdParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BK = 16u;
    constexpr uint BQ = 16u;
    constexpr uint D_PAD = 132u;

    uint k_base = tgid.x * BK;
    uint bh = tgid.y;
    if (k_base >= p.k_len || bh >= p.batch * p.num_heads) return;

    uint b = bh / p.num_heads;
    uint h = bh % p.num_heads;
    uint inner_dim = p.num_heads * p.head_dim;
    uint d_chunks = p.head_dim >> 3;
    uint d4 = p.head_dim >> 2;

    device const float* q_b = q + ulong(b) * ulong(p.q_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* do_b = dout + ulong(b) * ulong(p.q_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* k_b = k + ulong(b) * ulong(p.k_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* v_b = v + ulong(b) * ulong(p.k_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device float* dk_b = dk + ulong(b) * ulong(p.k_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device float* dv_b = dv + ulong(b) * ulong(p.k_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    ulong stat_base = ulong(bh) * ulong(p.q_len);

    // Total SMEM: 3 * 16 * 132 * 4 + 2 * 16 * 16 * 4 + 128 = 27,520 B (< 32,768 B).
    threadgroup float sK[BK * D_PAD];
    threadgroup float sV[BK * D_PAD];
    threadgroup float sQDO[BQ * D_PAD];
    threadgroup float sP[BK * BQ];   // P^T[k, q]
    threadgroup float sDS[BK * BQ];  // dS^T[k, q]
    threadgroup float sQLse[BQ];
    threadgroup float sQDelta[BQ];

    for (uint idx4 = tid; idx4 < BK * d4; idx4 += 64u) {
        uint r = idx4 / d4;
        uint c4 = idx4 % d4;
        uint gk = k_base + r;
        threadgroup float4* kd = reinterpret_cast<threadgroup float4*>(sK + r * D_PAD + c4 * 4u);
        threadgroup float4* vd = reinterpret_cast<threadgroup float4*>(sV + r * D_PAD + c4 * 4u);
        if (gk < p.k_len) {
            *kd = *reinterpret_cast<device const float4*>(k_b + ulong(gk) * ulong(inner_dim) + ulong(c4 * 4u));
            *vd = *reinterpret_cast<device const float4*>(v_b + ulong(gk) * ulong(inner_dim) + ulong(c4 * 4u));
        } else {
            *kd = float4(0.0f);
            *vd = float4(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_k0 = sg * 8u;
    simdgroup_float8x8 dk_acc[16];
    simdgroup_float8x8 dv_acc[16];
    for (uint dc = 0u; dc < d_chunks; ++dc) {
        dk_acc[dc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        dv_acc[dc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint q0 = 0u; q0 < p.q_len; q0 += BQ) {
        uint q_lim = min(BQ, p.q_len - q0);
        if (tid < BQ) {
            uint gq = q0 + tid;
            sQLse[tid] = (tid < q_lim) ? lse[stat_base + ulong(gq)] : 0.0f;
            sQDelta[tid] = (tid < q_lim) ? delta[stat_base + ulong(gq)] : 0.0f;
        }
        // 1. Load Q -> S^T = K @ Q^T -> P^T[k, q] = exp(S^T * scale - lse[q])
        for (uint idx4 = tid; idx4 < BQ * d4; idx4 += 64u) {
            uint r = idx4 / d4;
            uint c4 = idx4 % d4;
            uint gq = q0 + r;
            threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(sQDO + r * D_PAD + c4 * 4u);
            if (r < q_lim) {
                *dst = *reinterpret_cast<device const float4*>(q_b + ulong(gq) * ulong(inner_dim) + ulong(c4 * 4u));
            } else {
                *dst = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 st0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 st1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dc = 0u; dc < d_chunks; ++dc) {
            uint d0 = dc * 8u;
            simdgroup_float8x8 k_m, q0_m, q1_m;
            simdgroup_load(k_m, sK + sg_k0 * D_PAD + d0, D_PAD);
            simdgroup_load(q0_m, sQDO + d0, D_PAD, ulong2(0, 0), true);
            simdgroup_load(q1_m, sQDO + 8u * D_PAD + d0, D_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(st0, k_m, q0_m, st0);
            simdgroup_multiply_accumulate(st1, k_m, q1_m, st1);
        }
        simdgroup_store(st0, sP + sg_k0 * BQ, BQ);
        simdgroup_store(st1, sP + sg_k0 * BQ + 8u, BQ);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = lane; idx < 8u * BQ; idx += 32u) {
            uint lr = idx / BQ;
            uint lc = idx % BQ;
            uint r = sg_k0 + lr;
            uint gk = k_base + r;
            float pv = 0.0f;
            if (gk < p.k_len && lc < q_lim) {
                pv = exp(sP[r * BQ + lc] * p.scale - sQLse[lc]);
            }
            sP[r * BQ + lc] = pv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Load dO -> dP^T = V @ dO^T -> dS^T = P^T * (dP^T - delta) * scale, and dV += P^T @ dO
        for (uint idx4 = tid; idx4 < BQ * d4; idx4 += 64u) {
            uint r = idx4 / d4;
            uint c4 = idx4 % d4;
            uint gq = q0 + r;
            threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(sQDO + r * D_PAD + c4 * 4u);
            if (r < q_lim) {
                *dst = *reinterpret_cast<device const float4*>(do_b + ulong(gq) * ulong(inner_dim) + ulong(c4 * 4u));
            } else {
                *dst = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dpt0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 dpt1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dc = 0u; dc < d_chunks; ++dc) {
            uint d0 = dc * 8u;
            simdgroup_float8x8 v_m, do0_m, do1_m;
            simdgroup_load(v_m, sV + sg_k0 * D_PAD + d0, D_PAD);
            simdgroup_load(do0_m, sQDO + d0, D_PAD, ulong2(0, 0), true);
            simdgroup_load(do1_m, sQDO + 8u * D_PAD + d0, D_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(dpt0, v_m, do0_m, dpt0);
            simdgroup_multiply_accumulate(dpt1, v_m, do1_m, dpt1);
        }
        simdgroup_store(dpt0, sDS + sg_k0 * BQ, BQ);
        simdgroup_store(dpt1, sDS + sg_k0 * BQ + 8u, BQ);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = lane; idx < 8u * BQ; idx += 32u) {
            uint lr = idx / BQ;
            uint lc = idx % BQ;
            uint r = sg_k0 + lr;
            uint gk = k_base + r;
            float ds = 0.0f;
            if (gk < p.k_len && lc < q_lim) {
                ds = sP[r * BQ + lc] * (sDS[r * BQ + lc] - sQDelta[lc]) * p.scale;
            }
            sDS[r * BQ + lc] = ds;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 p0, p1;
        simdgroup_load(p0, sP + sg_k0 * BQ, BQ);
        simdgroup_load(p1, sP + sg_k0 * BQ + 8u, BQ);
        for (uint dc = 0u; dc < d_chunks; ++dc) {
            uint d0 = dc * 8u;
            simdgroup_float8x8 do0_m, do1_m;
            simdgroup_load(do0_m, sQDO + d0, D_PAD);
            simdgroup_load(do1_m, sQDO + 8u * D_PAD + d0, D_PAD);
            simdgroup_multiply_accumulate(dv_acc[dc], p0, do0_m, dv_acc[dc]);
            simdgroup_multiply_accumulate(dv_acc[dc], p1, do1_m, dv_acc[dc]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Reload L2-hot Q -> dK += dS^T @ Q
        for (uint idx4 = tid; idx4 < BQ * d4; idx4 += 64u) {
            uint r = idx4 / d4;
            uint c4 = idx4 % d4;
            uint gq = q0 + r;
            threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(sQDO + r * D_PAD + c4 * 4u);
            if (r < q_lim) {
                *dst = *reinterpret_cast<device const float4*>(q_b + ulong(gq) * ulong(inner_dim) + ulong(c4 * 4u));
            } else {
                *dst = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ds0, ds1;
        simdgroup_load(ds0, sDS + sg_k0 * BQ, BQ);
        simdgroup_load(ds1, sDS + sg_k0 * BQ + 8u, BQ);
        for (uint dc = 0u; dc < d_chunks; ++dc) {
            uint d0 = dc * 8u;
            simdgroup_float8x8 q0_m, q1_m;
            simdgroup_load(q0_m, sQDO + d0, D_PAD);
            simdgroup_load(q1_m, sQDO + 8u * D_PAD + d0, D_PAD);
            simdgroup_multiply_accumulate(dk_acc[dc], ds0, q0_m, dk_acc[dc]);
            simdgroup_multiply_accumulate(dk_acc[dc], ds1, q1_m, dk_acc[dc]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store dK and dV
    for (uint dc0 = 0u; dc0 < d_chunks; dc0 += 2u) {
        uint cnt = min(2u, d_chunks - dc0);
        for (uint j = 0u; j < cnt; ++j) {
            simdgroup_store(dk_acc[dc0 + j], sP + sg_k0 * BQ + j * 8u, BQ);
            simdgroup_store(dv_acc[dc0 + j], sDS + sg_k0 * BQ + j * 8u, BQ);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint cols = cnt * 8u;
        uint d_base = dc0 * 8u;
        for (uint idx = lane; idx < 8u * cols; idx += 32u) {
            uint lr = idx / cols;
            uint lc = idx % cols;
            uint r = sg_k0 + lr;
            uint gk = k_base + r;
            if (gk < p.k_len) {
                ulong off = ulong(gk) * ulong(inner_dim) + ulong(d_base + lc);
                dk_b[off] = sP[r * BQ + lc];
                dv_b[off] = sDS[r * BQ + lc];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// ============================================================================
// Metal 4 NAX Direct-Device FlashAttention-2 Exact FP32 Backward
// Supports any `head_dim % 64 == 0` (64, 128, 256, 384, 512) with 8-16 KB SMEM.
// ============================================================================

/// Metal 4 NAX FA2 SDPA backward pass 1: exact FP32 `lse`, `delta`, and `dQ`.
/// Grid: `(ceil(head_dim / 256), ceil(q_len / 32), batch * num_heads)`, Threadgroup: `(128, 1, 1)`.
kernel void mha_sdpa_bwd_dq_nax_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* out [[buffer(3)]],
    device const float* dout [[buffer(4)]],
    device float* dq [[buffer(5)]],
    device float* lse [[buffer(6)]],
    device float* delta [[buffer(7)]],
    constant MhaSdpaBwdParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 64u;
    constexpr uint BD = 64u;

    uint d_chunk_base = tgid.x * 256u;
    uint q0 = tgid.y * BQ;
    uint bh = tgid.z;
    if (d_chunk_base >= p.head_dim || q0 >= p.q_len || bh >= p.batch * p.num_heads) return;

    uint b = bh / p.num_heads;
    uint h = bh % p.num_heads;
    uint hd = p.head_dim;
    size_t inner_dim = size_t(p.num_heads) * size_t(hd);
    uint d_out_chunks = min(4u, (hd - d_chunk_base) / BD);
    int q_rem = int(min(BQ, p.q_len - q0));

    size_t q_batch_off = size_t(b) * size_t(p.q_len) * inner_dim + size_t(h * hd);
    size_t kv_batch_off = size_t(b) * size_t(p.k_len) * inner_dim + size_t(h * hd);
    device float* q_base = const_cast<device float*>(q) + q_batch_off + size_t(q0) * inner_dim;
    device float* do_base = const_cast<device float*>(dout) + q_batch_off + size_t(q0) * inner_dim;
    device const float* o_base = out + q_batch_off + size_t(q0) * inner_dim;
    device float* k_head = const_cast<device float*>(k) + kv_batch_off;
    device float* v_head = const_cast<device float*>(v) + kv_batch_off;

    float delta_row[8];
    float m_row[8];
    float l_row[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint row = sg_id * 8u + r;
        uint gq = q0 + row;
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
        float d_dot = 0.0f;
        if (gq < p.q_len) {
            device const float* do_ptr = do_base + size_t(row) * inner_dim;
            device const float* o_ptr = o_base + size_t(row) * inner_dim;
            for (uint c = lane; c < hd; c += 32u) {
                d_dot = fma(do_ptr[c], o_ptr[c], d_dot);
            }
        }
        delta_row[r] = simd_sum(d_dot);
    }

    using DevF32Tensor = metal::tensor<device float, dextents<int, 2>, tensor_inline>;
    using TgF32Tensor = metal::tensor<threadgroup float, dextents<int, 2>, tensor_inline>;

    constexpr auto desc_qk = matmul2d_descriptor(
        int(BQ), int(BK), int(BD),
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc_dsk = matmul2d_descriptor(
        int(BQ), int(BD), int(BK),
        false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> mm_qk;
    matmul2d<desc_dsk, execution_simdgroups<4>> mm_dsk;

    // 16 KB SMEM total (sS is overwritten in-place with dS)
    threadgroup float sS[BQ * BK];
    threadgroup float sDP[BQ * BK];
    auto tS = TgF32Tensor(sS, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});
    auto tDP = TgF32Tensor(sDP, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});

    // Pass 1: exact LSE via NAX Q @ K^T
    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        int k_rem = int(min(BK, p.k_len - k0));
        auto cS = mm_qk.template get_destination_cooperative_tensor<DevF32Tensor, DevF32Tensor, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] = 0.0f;
        }
        device float* k_tile = k_head + size_t(k0) * inner_dim;
        for (uint d0 = 0u; d0 < hd; d0 += BD) {
            auto tQ = DevF32Tensor(q_base + d0, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(inner_dim)});
            auto tK = DevF32Tensor(k_tile + d0, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(inner_dim)});
            mm_qk.run(tQ, tK, cS);
        }
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_id * 8u + r;
            uint gq = q0 + row;
            if (gq >= p.q_len) continue;
            bool v0 = (lane < uint(k_rem));
            bool v1 = (lane + 32u < uint(k_rem));
            float sc0 = v0 ? (sS[row * BK + lane] * p.scale) : -INFINITY;
            float sc1 = v1 ? (sS[row * BK + 32u + lane] * p.scale) : -INFINITY;
            float tile_max = simd_max(max(sc0, sc1));
            float pmax = m_row[r];
            float nmax = max(pmax, tile_max);
            float alpha = (pmax == -INFINITY || nmax == -INFINITY) ? 0.0f : exp(pmax - nmax);
            float pv0 = (v0 && nmax != -INFINITY) ? exp(sc0 - nmax) : 0.0f;
            float pv1 = (v1 && nmax != -INFINITY) ? exp(sc1 - nmax) : 0.0f;
            l_row[r] = fma(l_row[r], alpha, simd_sum(pv0 + pv1));
            m_row[r] = nmax;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float lse_row[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint gq = q0 + sg_id * 8u + r;
        float lv = (l_row[r] > 0.0f) ? (m_row[r] + log(l_row[r])) : 0.0f;
        lse_row[r] = lv;
        if (tgid.x == 0u && lane == 0u && gq < p.q_len) {
            size_t stat_idx = size_t(bh) * size_t(p.q_len) + size_t(gq);
            lse[stat_idx] = lv;
            delta[stat_idx] = delta_row[r];
        }
    }

    // Pass 2: accumulate dQ += dS @ K
    auto cDQ0 = mm_dsk.template get_destination_cooperative_tensor<TgF32Tensor, DevF32Tensor, float>();
    auto cDQ1 = mm_dsk.template get_destination_cooperative_tensor<TgF32Tensor, DevF32Tensor, float>();
    auto cDQ2 = mm_dsk.template get_destination_cooperative_tensor<TgF32Tensor, DevF32Tensor, float>();
    auto cDQ3 = mm_dsk.template get_destination_cooperative_tensor<TgF32Tensor, DevF32Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cDQ0.get_capacity(); ++i) {
        if (cDQ0.is_valid_element(i)) {
            cDQ0[i] = 0.0f;
            cDQ1[i] = 0.0f;
            cDQ2[i] = 0.0f;
            cDQ3[i] = 0.0f;
        }
    }

    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        int k_rem = int(min(BK, p.k_len - k0));
        auto cS = mm_qk.template get_destination_cooperative_tensor<DevF32Tensor, DevF32Tensor, float>();
        auto cDP = mm_qk.template get_destination_cooperative_tensor<DevF32Tensor, DevF32Tensor, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                cS[i] = 0.0f;
                cDP[i] = 0.0f;
            }
        }
        device float* k_tile = k_head + size_t(k0) * inner_dim;
        device float* v_tile = v_head + size_t(k0) * inner_dim;
        for (uint d0 = 0u; d0 < hd; d0 += BD) {
            auto tQ = DevF32Tensor(q_base + d0, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(inner_dim)});
            auto tK = DevF32Tensor(k_tile + d0, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(inner_dim)});
            auto tDO = DevF32Tensor(do_base + d0, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(inner_dim)});
            auto tV = DevF32Tensor(v_tile + d0, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(inner_dim)});
            mm_qk.run(tQ, tK, cS);
            mm_qk.run(tDO, tV, cDP);
        }
        cS.store(tS);
        cDP.store(tDP);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_id * 8u + r;
            uint gq = q0 + row;
            float ds0 = 0.0f;
            float ds1 = 0.0f;
            if (gq < p.q_len && lane < uint(k_rem)) {
                float prob = exp(sS[row * BK + lane] * p.scale - lse_row[r]);
                ds0 = prob * (sDP[row * BK + lane] - delta_row[r]) * p.scale;
            }
            if (gq < p.q_len && (lane + 32u) < uint(k_rem)) {
                float prob = exp(sS[row * BK + 32u + lane] * p.scale - lse_row[r]);
                ds1 = prob * (sDP[row * BK + 32u + lane] - delta_row[r]) * p.scale;
            }
            sS[row * BK + lane] = ds0;
            sS[row * BK + 32u + lane] = ds1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float* k_out_tile = k_tile + d_chunk_base;
        {
            auto tK0 = DevF32Tensor(k_out_tile, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(inner_dim)});
            mm_dsk.run(tS, tK0, cDQ0);
        }
        if (d_out_chunks > 1u) {
            auto tK1 = DevF32Tensor(k_out_tile + BD, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(inner_dim)});
            mm_dsk.run(tS, tK1, cDQ1);
        }
        if (d_out_chunks > 2u) {
            auto tK2 = DevF32Tensor(k_out_tile + 2u * BD, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(inner_dim)});
            mm_dsk.run(tS, tK2, cDQ2);
        }
        if (d_out_chunks > 3u) {
            auto tK3 = DevF32Tensor(k_out_tile + 3u * BD, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(inner_dim)});
            mm_dsk.run(tS, tK3, cDQ3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* dq_base = dq + q_batch_off + size_t(q0) * inner_dim + d_chunk_base;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cDQ0.get_capacity(); ++i) {
        if (cDQ0.is_valid_element(i)) {
            auto coord = cDQ0.get_multidimensional_index(i);
            uint row = uint(coord[1]);
            uint col = uint(coord[0]);
            if (q0 + row < p.q_len) {
                size_t roff = size_t(row) * inner_dim + size_t(col);
                dq_base[roff] = cDQ0[i];
                if (d_out_chunks > 1u) dq_base[roff + BD] = cDQ1[i];
                if (d_out_chunks > 2u) dq_base[roff + 2u * BD] = cDQ2[i];
                if (d_out_chunks > 3u) dq_base[roff + 3u * BD] = cDQ3[i];
            }
        }
    }
}

/// Metal 4 NAX FA2 SDPA backward pass 2: atomic-free exact FP32 `dK` and `dV`.
/// Grid: `(ceil(head_dim / 256), ceil(k_len / 16), batch * num_heads)`, Threadgroup: `(128, 1, 1)`.
kernel void mha_sdpa_bwd_dkv_nax_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* dout [[buffer(3)]],
    device const float* lse [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device float* dk [[buffer(6)]],
    device float* dv [[buffer(7)]],
    constant MhaSdpaBwdParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BK = 16u;
    constexpr uint BQ = 64u;
    constexpr uint BD = 64u;

    uint d_chunk_base = tgid.x * 256u;
    uint k0 = tgid.y * BK;
    uint bh = tgid.z;
    if (d_chunk_base >= p.head_dim || k0 >= p.k_len || bh >= p.batch * p.num_heads) return;

    uint b = bh / p.num_heads;
    uint h = bh % p.num_heads;
    uint hd = p.head_dim;
    size_t inner_dim = size_t(p.num_heads) * size_t(hd);
    uint d_out_chunks = min(4u, (hd - d_chunk_base) / BD);
    int k_rem = int(min(BK, p.k_len - k0));

    using DevF32Tensor = metal::tensor<device float, dextents<int, 2>, tensor_inline>;
    using TgF32Tensor = metal::tensor<threadgroup float, dextents<int, 2>, tensor_inline>;

    constexpr auto desc_kq = matmul2d_descriptor(
        int(BK), int(BQ), int(BD),
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc_acc = matmul2d_descriptor(
        int(BK), int(BD), int(BQ),
        false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_kq, execution_simdgroups<4>> mm_kq;
    matmul2d<desc_acc, execution_simdgroups<4>> mm_acc;

    // Only 8 KB SMEM total (in-place overwrite sST -> P^T, sDPT -> dS^T)
    threadgroup float sST[BK * BQ];
    threadgroup float sDPT[BK * BQ];
    auto tST = TgF32Tensor(sST, dextents<int, 2>(int(BQ), int(BK)), array<int, 2>{1, int(BQ)});
    auto tDPT = TgF32Tensor(sDPT, dextents<int, 2>(int(BQ), int(BK)), array<int, 2>{1, int(BQ)});

    auto cDK0 = mm_acc.template get_destination_cooperative_tensor<TgF32Tensor, DevF32Tensor, float>();
    auto cDK1 = mm_acc.template get_destination_cooperative_tensor<TgF32Tensor, DevF32Tensor, float>();
    auto cDK2 = mm_acc.template get_destination_cooperative_tensor<TgF32Tensor, DevF32Tensor, float>();
    auto cDK3 = mm_acc.template get_destination_cooperative_tensor<TgF32Tensor, DevF32Tensor, float>();
    auto cDV0 = mm_acc.template get_destination_cooperative_tensor<TgF32Tensor, DevF32Tensor, float>();
    auto cDV1 = mm_acc.template get_destination_cooperative_tensor<TgF32Tensor, DevF32Tensor, float>();
    auto cDV2 = mm_acc.template get_destination_cooperative_tensor<TgF32Tensor, DevF32Tensor, float>();
    auto cDV3 = mm_acc.template get_destination_cooperative_tensor<TgF32Tensor, DevF32Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cDK0.get_capacity(); ++i) {
        if (cDK0.is_valid_element(i)) {
            cDK0[i] = 0.0f; cDK1[i] = 0.0f; cDK2[i] = 0.0f; cDK3[i] = 0.0f;
            cDV0[i] = 0.0f; cDV1[i] = 0.0f; cDV2[i] = 0.0f; cDV3[i] = 0.0f;
        }
    }

    size_t q_batch_off = size_t(b) * size_t(p.q_len) * inner_dim + size_t(h * hd);
    size_t kv_batch_off = size_t(b) * size_t(p.k_len) * inner_dim + size_t(h * hd);
    size_t stat_base = size_t(bh) * size_t(p.q_len);
    device float* q_head = const_cast<device float*>(q) + q_batch_off;
    device float* do_head = const_cast<device float*>(dout) + q_batch_off;
    device float* k_base = const_cast<device float*>(k) + kv_batch_off + size_t(k0) * inner_dim;
    device float* v_base = const_cast<device float*>(v) + kv_batch_off + size_t(k0) * inner_dim;

    for (uint q0 = 0u; q0 < p.q_len; q0 += BQ) {
        int q_rem = int(min(BQ, p.q_len - q0));
        auto cST = mm_kq.template get_destination_cooperative_tensor<DevF32Tensor, DevF32Tensor, float>();
        auto cDPT = mm_kq.template get_destination_cooperative_tensor<DevF32Tensor, DevF32Tensor, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cST.get_capacity(); ++i) {
            if (cST.is_valid_element(i)) {
                cST[i] = 0.0f;
                cDPT[i] = 0.0f;
            }
        }
        device float* q_tile = q_head + size_t(q0) * inner_dim;
        device float* do_tile = do_head + size_t(q0) * inner_dim;
        for (uint d0 = 0u; d0 < hd; d0 += BD) {
            auto tK = DevF32Tensor(k_base + d0, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(inner_dim)});
            auto tQ = DevF32Tensor(q_tile + d0, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(inner_dim)});
            auto tV = DevF32Tensor(v_base + d0, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(inner_dim)});
            auto tDO = DevF32Tensor(do_tile + d0, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(inner_dim)});
            mm_kq.run(tK, tQ, cST);
            mm_kq.run(tV, tDO, cDPT);
        }
        cST.store(tST);
        cDPT.store(tDPT);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint gq0 = q0 + lane;
        uint gq1 = q0 + 32u + lane;
        float lse0 = (gq0 < p.q_len) ? lse[stat_base + size_t(gq0)] : 0.0f;
        float del0 = (gq0 < p.q_len) ? delta[stat_base + size_t(gq0)] : 0.0f;
        float lse1 = (gq1 < p.q_len) ? lse[stat_base + size_t(gq1)] : 0.0f;
        float del1 = (gq1 < p.q_len) ? delta[stat_base + size_t(gq1)] : 0.0f;

        for (uint r = 0u; r < 4u; ++r) {
            uint row = sg_id * 4u + r;
            uint gk = k0 + row;
            float p0 = 0.0f, ds0 = 0.0f;
            float p1 = 0.0f, ds1 = 0.0f;
            if (gk < p.k_len && gq0 < p.q_len) {
                p0 = exp(sST[row * BQ + lane] * p.scale - lse0);
                ds0 = p0 * (sDPT[row * BQ + lane] - del0) * p.scale;
            }
            if (gk < p.k_len && gq1 < p.q_len) {
                p1 = exp(sST[row * BQ + 32u + lane] * p.scale - lse1);
                ds1 = p1 * (sDPT[row * BQ + 32u + lane] - del1) * p.scale;
            }
            sST[row * BQ + lane] = p0;
            sST[row * BQ + 32u + lane] = p1;
            sDPT[row * BQ + lane] = ds0;
            sDPT[row * BQ + 32u + lane] = ds1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float* q_out = q_tile + d_chunk_base;
        device float* do_out = do_tile + d_chunk_base;
        {
            auto tQ0 = DevF32Tensor(q_out, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(inner_dim)});
            auto tDO0 = DevF32Tensor(do_out, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(inner_dim)});
            mm_acc.run(tDPT, tQ0, cDK0);
            mm_acc.run(tST, tDO0, cDV0);
        }
        if (d_out_chunks > 1u) {
            auto tQ1 = DevF32Tensor(q_out + BD, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(inner_dim)});
            auto tDO1 = DevF32Tensor(do_out + BD, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(inner_dim)});
            mm_acc.run(tDPT, tQ1, cDK1);
            mm_acc.run(tST, tDO1, cDV1);
        }
        if (d_out_chunks > 2u) {
            auto tQ2 = DevF32Tensor(q_out + 2u * BD, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(inner_dim)});
            auto tDO2 = DevF32Tensor(do_out + 2u * BD, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(inner_dim)});
            mm_acc.run(tDPT, tQ2, cDK2);
            mm_acc.run(tST, tDO2, cDV2);
        }
        if (d_out_chunks > 3u) {
            auto tQ3 = DevF32Tensor(q_out + 3u * BD, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(inner_dim)});
            auto tDO3 = DevF32Tensor(do_out + 3u * BD, dextents<int, 2>(int(BD), q_rem), array<int, 2>{1, int(inner_dim)});
            mm_acc.run(tDPT, tQ3, cDK3);
            mm_acc.run(tST, tDO3, cDV3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* dk_base = dk + kv_batch_off + size_t(k0) * inner_dim + d_chunk_base;
    device float* dv_base = dv + kv_batch_off + size_t(k0) * inner_dim + d_chunk_base;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cDK0.get_capacity(); ++i) {
        if (cDK0.is_valid_element(i)) {
            auto coord = cDK0.get_multidimensional_index(i);
            uint row = uint(coord[1]);
            uint col = uint(coord[0]);
            if (k0 + row < p.k_len) {
                size_t roff = size_t(row) * inner_dim + size_t(col);
                dk_base[roff] = cDK0[i];
                dv_base[roff] = cDV0[i];
                if (d_out_chunks > 1u) { dk_base[roff + BD] = cDK1[i]; dv_base[roff + BD] = cDV1[i]; }
                if (d_out_chunks > 2u) { dk_base[roff + 2u * BD] = cDK2[i]; dv_base[roff + 2u * BD] = cDV2[i]; }
                if (d_out_chunks > 3u) { dk_base[roff + 3u * BD] = cDK3[i]; dv_base[roff + 3u * BD] = cDV3[i]; }
            }
        }
    }
}
#endif
