#include "common.cuh"

// ============================================================================
// Shared FP32 2D Vision & Diffusion Training/Backward Kernels (CUDA)
// Mirrors `shaders/vision_train_f32.metal` with identical buffer & parameter ABI.
// ============================================================================

__device__ __forceinline__ float vt_silu_deriv_f32(float x) {
    const float s = 1.0f / (1.0f + expf(-x));
    return s * (1.0f + x * (1.0f - s));
}

__device__ __forceinline__ float vt_act_deriv_f32(float x, uint act_mode) {
    if (act_mode == 1u) return vt_silu_deriv_f32(x);
    if (act_mode == 2u) return (x > 0.0f) ? 1.0f : 0.0f;
    if (act_mode == 3u) {
        const float s = 1.0f / (1.0f + expf(-x));
        return s * (1.0f - s);
    }
    if (act_mode == 4u) {
        const float t = tanhf(x);
        return 1.0f - t * t;
    }
    return 1.0f;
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
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL f32_gemm_nn(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* c,
    F32GemmAccParams p
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 33;

    const uint row0 = blockIdx.y * BM;
    const uint col0 = blockIdx.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    const uint tid = threadIdx.x;
    const uint tr = tid / 16u;      // 0..7 -> 4 rows each
    const uint tc = tid % 16u;      // 0..15 -> 2 cols each

    __shared__ float sA[BM * PAD];
    __shared__ float sB[BK * PAD];

    float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            const uint r = idx / BK;
            const uint cc = idx % BK;
            const uint gr = row0 + r;
            const uint gk = k0 + cc;
            sA[r * PAD + cc] = (gr < p.m && gk < p.k)
                ? __ldg(a + static_cast<ulong>(gr) * p.k + gk) : 0.0f;

            const uint kr = idx / BN;
            const uint nc = idx % BN;
            const uint gk2 = k0 + kr;
            const uint gc = col0 + nc;
            sB[kr * PAD + nc] = (gk2 < p.k && gc < p.n)
                ? __ldg(b + static_cast<ulong>(gk2) * p.n + gc) : 0.0f;
        }
        __syncthreads();

        for (uint kk = 0u; kk < BK; ++kk) {
            const float b0 = sB[kk * PAD + tc * 2u + 0u];
            const float b1 = sB[kk * PAD + tc * 2u + 1u];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const float av = sA[(tr * 4u + i) * PAD + kk];
                acc[i][0] = fmaf(av, b0, acc[i][0]);
                acc[i][1] = fmaf(av, b1, acc[i][1]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint gr = row0 + tr * 4u + i;
        if (gr >= p.m) continue;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            const uint gc = col0 + tc * 2u + j;
            if (gc < p.n) {
                const ulong off = static_cast<ulong>(gr) * p.n + gc;
                const float v = p.alpha * acc[i][j];
                c[off] = (p.beta == 0.0f) ? v : fmaf(p.beta, c[off], v);
            }
        }
    }
}

/// FP32 GEMM TN: `C[M, N] = beta * C + alpha * A[K, M]^T @ B[K, N]`.
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL f32_gemm_tn(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* c,
    F32GemmAccParams p
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 33;

    const uint row0 = blockIdx.y * BM;
    const uint col0 = blockIdx.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    const uint tid = threadIdx.x;
    const uint tr = tid / 16u;
    const uint tc = tid % 16u;

    __shared__ float sA[BM * PAD];
    __shared__ float sB[BK * PAD];

    float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            const uint kk = idx / BM;
            const uint mm = idx % BM;
            const uint gk = k0 + kk;
            const uint gm = row0 + mm;
            sA[mm * PAD + kk] = (gk < p.k && gm < p.m)
                ? __ldg(a + static_cast<ulong>(gk) * p.m + gm) : 0.0f;

            const uint nn = idx % BN;
            const uint gn = col0 + nn;
            sB[kk * PAD + nn] = (gk < p.k && gn < p.n)
                ? __ldg(b + static_cast<ulong>(gk) * p.n + gn) : 0.0f;
        }
        __syncthreads();

        for (uint kk = 0u; kk < BK; ++kk) {
            const float b0 = sB[kk * PAD + tc * 2u + 0u];
            const float b1 = sB[kk * PAD + tc * 2u + 1u];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const float av = sA[(tr * 4u + i) * PAD + kk];
                acc[i][0] = fmaf(av, b0, acc[i][0]);
                acc[i][1] = fmaf(av, b1, acc[i][1]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint gr = row0 + tr * 4u + i;
        if (gr >= p.m) continue;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            const uint gc = col0 + tc * 2u + j;
            if (gc < p.n) {
                const ulong off = static_cast<ulong>(gr) * p.n + gc;
                const float v = p.alpha * acc[i][j];
                c[off] = (p.beta == 0.0f) ? v : fmaf(p.beta, c[off], v);
            }
        }
    }
}

/// FP32 GEMM NT with alpha/beta accumulate: `C[M, N] = beta * C + alpha * A[M, K] @ B[N, K]^T`.
/// Grid: `(ceil(N / 32), ceil(M / 32), 1)`, Block: `(128, 1, 1)`.
TENSA_KERNEL f32_gemm_nt_acc(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* c,
    F32GemmAccParams p
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint PAD = 33;

    const uint row0 = blockIdx.y * BM;
    const uint col0 = blockIdx.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    const uint tid = threadIdx.x;
    const uint tr = tid / 16u;
    const uint tc = tid % 16u;

    __shared__ float sA[BM * PAD];
    __shared__ float sB[BN * PAD];

    float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            const uint r = idx / BK;
            const uint cc = idx % BK;
            const uint gr = row0 + r;
            const uint gc = col0 + r;
            const uint gk = k0 + cc;
            sA[r * PAD + cc] = (gr < p.m && gk < p.k)
                ? __ldg(a + static_cast<ulong>(gr) * p.k + gk) : 0.0f;
            sB[r * PAD + cc] = (gc < p.n && gk < p.k)
                ? __ldg(b + static_cast<ulong>(gc) * p.k + gk) : 0.0f;
        }
        __syncthreads();

        for (uint kk = 0u; kk < BK; ++kk) {
            const float b0 = sB[(tc * 2u + 0u) * PAD + kk];
            const float b1 = sB[(tc * 2u + 1u) * PAD + kk];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const float av = sA[(tr * 4u + i) * PAD + kk];
                acc[i][0] = fmaf(av, b0, acc[i][0]);
                acc[i][1] = fmaf(av, b1, acc[i][1]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint gr = row0 + tr * 4u + i;
        if (gr >= p.m) continue;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            const uint gc = col0 + tc * 2u + j;
            if (gc < p.n) {
                const ulong off = static_cast<ulong>(gr) * p.n + gc;
                const float v = p.alpha * acc[i][j];
                c[off] = (p.beta == 0.0f) ? v : fmaf(p.beta, c[off], v);
            }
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

TENSA_KERNEL col2im_nchw_f32(
    TENSA_GRID_PARAM,
    const float* d_col,
    float* d_x,
    Col2ImParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.batch) * p.c_in * p.h_in * p.w_in;
    if (static_cast<ulong>(gid) >= total) return;

    const uint iw = static_cast<uint>(static_cast<ulong>(gid) % p.w_in);
    ulong tmp = static_cast<ulong>(gid) / p.w_in;
    const uint ih = static_cast<uint>(tmp % p.h_in);
    tmp /= p.h_in;
    const uint c = static_cast<uint>(tmp % p.c_in);
    const uint b = static_cast<uint>(tmp / p.c_in);

    const ulong k_dim = static_cast<ulong>(p.c_in) * p.kh * p.kw;
    float acc = 0.0f;

    for (uint ky = 0u; ky < p.kh; ++ky) {
        const int ty = static_cast<int>(ih + p.ph) - static_cast<int>(ky);
        if (ty < 0 || (ty % static_cast<int>(p.sh)) != 0) continue;
        const uint oh = static_cast<uint>(ty / static_cast<int>(p.sh));
        if (oh >= p.h_out) continue;

        for (uint kx = 0u; kx < p.kw; ++kx) {
            const int tx = static_cast<int>(iw + p.pw) - static_cast<int>(kx);
            if (tx < 0 || (tx % static_cast<int>(p.sw)) != 0) continue;
            const uint ow = static_cast<uint>(tx / static_cast<int>(p.sw));
            if (ow >= p.w_out) continue;

            const ulong row = (static_cast<ulong>(b) * p.h_out + oh) * p.w_out + ow;
            const ulong k_idx = (static_cast<ulong>(c) * p.kh + ky) * p.kw + kx;
            acc += __ldg(d_col + row * k_dim + k_idx);
        }
    }
    d_x[gid] = (p.beta == 0.0f) ? acc : fmaf(p.beta, d_x[gid], acc);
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

TENSA_KERNEL deform_col2im_3x3_offset_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* offset,
    const float* d_col,
    float* d_offset,
    DeformCol2ImParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong hw = static_cast<ulong>(p.h) * p.w;
    const ulong total = static_cast<ulong>(p.batch) * 9ul * hw;
    if (static_cast<ulong>(gid) >= total) return;

    const uint pos = static_cast<uint>(static_cast<ulong>(gid) % hw);
    ulong tmp = static_cast<ulong>(gid) / hw;
    const uint k9 = static_cast<uint>(tmp % 9ul);
    const uint b = static_cast<uint>(tmp / 9ul);
    const uint oh = pos / p.w;
    const uint ow = pos % p.w;
    const uint ky = k9 / 3u;
    const uint kx = k9 % 3u;

    const ulong off_y_idx = (static_cast<ulong>(b) * 18ul + 2u * k9) * hw + pos;
    const ulong off_x_idx = off_y_idx + hw;
    const float dy = __ldg(offset + off_y_idx);
    const float dx = __ldg(offset + off_x_idx);

    const float fy = static_cast<float>(static_cast<int>(oh + ky) - 1) + dy;
    const float fx = static_cast<float>(static_cast<int>(ow + kx) - 1) + dx;

    float g_dy = 0.0f;
    float g_dx = 0.0f;
    if (fy > -1.0f && fy < static_cast<float>(p.h) && fx > -1.0f && fx < static_cast<float>(p.w)) {
        const int y0 = static_cast<int>(floorf(fy));
        const int x0 = static_cast<int>(floorf(fx));
        const int y1 = y0 + 1;
        const int x1 = x0 + 1;
        const float ly = fy - static_cast<float>(y0);
        const float lx = fx - static_cast<float>(x0);
        const float hy = 1.0f - ly;
        const float hx = 1.0f - lx;

        const ulong row = static_cast<ulong>(b) * hw + pos;
        const ulong k_dim = static_cast<ulong>(p.c_in) * 9ul;
        const float* dc_row = d_col + row * k_dim;

        for (uint c = 0u; c < p.c_in; ++c) {
            const float* x_plane = x + (static_cast<ulong>(b) * p.c_in + c) * hw;
            const float v00 = (y0 >= 0 && x0 >= 0) ? __ldg(x_plane + static_cast<ulong>(y0) * p.w + x0) : 0.0f;
            const float v01 = (y0 >= 0 && x1 < static_cast<int>(p.w)) ? __ldg(x_plane + static_cast<ulong>(y0) * p.w + x1) : 0.0f;
            const float v10 = (y1 < static_cast<int>(p.h) && x0 >= 0) ? __ldg(x_plane + static_cast<ulong>(y1) * p.w + x0) : 0.0f;
            const float v11 = (y1 < static_cast<int>(p.h) && x1 < static_cast<int>(p.w)) ? __ldg(x_plane + static_cast<ulong>(y1) * p.w + x1) : 0.0f;

            const float dc = __ldg(dc_row + static_cast<ulong>(c) * 9ul + k9);
            g_dy = fmaf(dc, hx * (v10 - v00) + lx * (v11 - v01), g_dy);
            g_dx = fmaf(dc, hy * (v01 - v00) + ly * (v11 - v10), g_dx);
        }
    }
    if (p.l1_scale != 0.0f) {
        g_dy += (dy > 0.0f) ? p.l1_scale : ((dy < 0.0f) ? -p.l1_scale : 0.0f);
        g_dx += (dx > 0.0f) ? p.l1_scale : ((dx < 0.0f) ? -p.l1_scale : 0.0f);
    }
    d_offset[off_y_idx] = g_dy;
    d_offset[off_x_idx] = g_dx;
}

TENSA_KERNEL deform_col2im_3x3_dx_f32(
    TENSA_GRID_PARAM,
    const float* offset,
    const float* d_col,
    float* d_x,
    DeformCol2ImParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong hw = static_cast<ulong>(p.h) * p.w;
    const ulong k_dim = static_cast<ulong>(p.c_in) * 9ul;
    const ulong total = static_cast<ulong>(p.batch) * hw * k_dim;
    if (static_cast<ulong>(gid) >= total) return;

    const ulong row = static_cast<ulong>(gid) / k_dim;
    const ulong k_idx = static_cast<ulong>(gid) - row * k_dim;
    const uint k9 = static_cast<uint>(k_idx % 9ul);
    const uint c = static_cast<uint>(k_idx / 9ul);
    const uint pos = static_cast<uint>(row % hw);
    const uint b = static_cast<uint>(row / hw);
    const uint oh = pos / p.w;
    const uint ow = pos % p.w;
    const uint ky = k9 / 3u;
    const uint kx = k9 % 3u;

    const ulong off_y_idx = (static_cast<ulong>(b) * 18ul + 2u * k9) * hw + pos;
    const float fy = static_cast<float>(static_cast<int>(oh + ky) - 1) + __ldg(offset + off_y_idx);
    const float fx = static_cast<float>(static_cast<int>(ow + kx) - 1) + __ldg(offset + off_y_idx + hw);

    if (fy <= -1.0f || fy >= static_cast<float>(p.h) || fx <= -1.0f || fx >= static_cast<float>(p.w)) return;
    const float dc = __ldg(d_col + gid);
    if (dc == 0.0f) return;

    const int y0 = static_cast<int>(floorf(fy));
    const int x0 = static_cast<int>(floorf(fx));
    const int y1 = y0 + 1;
    const int x1 = x0 + 1;
    const float ly = fy - static_cast<float>(y0);
    const float lx = fx - static_cast<float>(x0);
    const float hy = 1.0f - ly;
    const float hx = 1.0f - lx;

    float* dx_plane = d_x + (static_cast<ulong>(b) * p.c_in + c) * hw;
    if (y0 >= 0 && x0 >= 0) atomicAdd(dx_plane + static_cast<ulong>(y0) * p.w + x0, dc * hy * hx);
    if (y0 >= 0 && x1 < static_cast<int>(p.w)) atomicAdd(dx_plane + static_cast<ulong>(y0) * p.w + x1, dc * hy * lx);
    if (y1 < static_cast<int>(p.h) && x0 >= 0) atomicAdd(dx_plane + static_cast<ulong>(y1) * p.w + x0, dc * ly * hx);
    if (y1 < static_cast<int>(p.h) && x1 < static_cast<int>(p.w)) atomicAdd(dx_plane + static_cast<ulong>(y1) * p.w + x1, dc * ly * lx);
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

TENSA_KERNEL_BOUNDS(256, 4) group_norm_bwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* dy,
    const float* weight,
    float* dx,
    GroupNormBwdParams p
) {
    const uint tgid = blockIdx.x;
    const uint total_groups = p.batch * p.num_groups;
    if (tgid >= total_groups) return;

    const uint tid = threadIdx.x;
    const uint nthreads = blockDim.x;
    const uint nwarps = nthreads >> 5;
    const uint sgitg = tid >> 5;
    const uint lane = tid & 31u;
    const uint b = tgid / p.num_groups;
    const uint g = tgid % p.num_groups;
    const uint c_per_g = p.channels / p.num_groups;
    const uint c0 = g * c_per_g;
    const ulong n_elems = static_cast<ulong>(c_per_g) * p.hw;
    const ulong base_off = (static_cast<ulong>(b) * p.channels + c0) * p.hw;
    const float* xg = x + base_off;
    const float* dyg = dy + base_off;
    float* dxg = dx + base_off;

    const bool vec4 = ((p.hw & 3u) == 0u)
        && ((reinterpret_cast<size_t>(xg) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(dyg) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(dxg) & 15u) == 0u);

    // Single-pass double-precision stats: cuts 4 full DRAM passes down to 2 vectorized passes.
    double lsum_x = 0.0;
    double lsum_x2 = 0.0;
    double lsum_gy = 0.0;
    double lsum_gyx = 0.0;

    if (vec4) {
        const ulong hw4 = static_cast<ulong>(p.hw) >> 2;
        const ulong n4 = n_elems >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xg);
        const float4* dy4 = reinterpret_cast<const float4*>(dyg);
        for (ulong i = tid; i < n4; i += nthreads) {
            const float4 vx = __ldg(x4 + i);
            const float4 vdy = __ldg(dy4 + i);
            const double gw = (p.has_affine != 0u)
                ? static_cast<double>(__ldg(weight + c0 + static_cast<uint>(i / hw4)))
                : 1.0;
            const double x0 = static_cast<double>(vx.x);
            const double x1 = static_cast<double>(vx.y);
            const double x2 = static_cast<double>(vx.z);
            const double x3 = static_cast<double>(vx.w);
            const double gy0 = static_cast<double>(vdy.x) * gw;
            const double gy1 = static_cast<double>(vdy.y) * gw;
            const double gy2 = static_cast<double>(vdy.z) * gw;
            const double gy3 = static_cast<double>(vdy.w) * gw;
            lsum_x += (x0 + x1) + (x2 + x3);
            lsum_x2 += (x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3);
            lsum_gy += (gy0 + gy1) + (gy2 + gy3);
            lsum_gyx += (gy0 * x0 + gy1 * x1) + (gy2 * x2 + gy3 * x3);
        }
    } else {
        for (ulong i = tid; i < n_elems; i += nthreads) {
            const uint c = c0 + static_cast<uint>(i / p.hw);
            const double gw = (p.has_affine != 0u) ? static_cast<double>(__ldg(weight + c)) : 1.0;
            const double xv = static_cast<double>(__ldg(xg + i));
            const double gy = static_cast<double>(__ldg(dyg + i)) * gw;
            lsum_x += xv;
            lsum_x2 += xv * xv;
            lsum_gy += gy;
            lsum_gyx += gy * xv;
        }
    }

    __shared__ double s_red[4][8];
    lsum_x = simd_sum(lsum_x);
    lsum_x2 = simd_sum(lsum_x2);
    lsum_gy = simd_sum(lsum_gy);
    lsum_gyx = simd_sum(lsum_gyx);
    if (lane == 0u) {
        s_red[0][sgitg] = lsum_x;
        s_red[1][sgitg] = lsum_x2;
        s_red[2][sgitg] = lsum_gy;
        s_red[3][sgitg] = lsum_gyx;
    }
    __syncthreads();

    double sx = 0.0, sx2 = 0.0, sgy = 0.0, sgyx = 0.0;
    for (uint w = 0u; w < nwarps; ++w) {
        sx += s_red[0][w];
        sx2 += s_red[1][w];
        sgy += s_red[2][w];
        sgyx += s_red[3][w];
    }
    const double inv_n = 1.0 / static_cast<double>(n_elems);
    const double mean_d = sx * inv_n;
    const double var_d = fmax(sx2 * inv_n - mean_d * mean_d, 0.0);
    const double inv_std_d = rsqrt(var_d + static_cast<double>(p.eps));
    const double c2_d = sgy * inv_n;
    const double c1_d = (sgyx * inv_n - mean_d * c2_d) * inv_std_d;

    const float mean = static_cast<float>(mean_d);
    const float inv_std = static_cast<float>(inv_std_d);
    const float c1 = static_cast<float>(c1_d);
    const float c2 = static_cast<float>(c2_d);
    const float c1_inv = c1 * inv_std;

    if (vec4) {
        const ulong hw4 = static_cast<ulong>(p.hw) >> 2;
        const ulong n4 = n_elems >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xg);
        const float4* dy4 = reinterpret_cast<const float4*>(dyg);
        float4* dx4 = reinterpret_cast<float4*>(dxg);
        for (ulong i = tid; i < n4; i += nthreads) {
            const float4 vx = __ldg(x4 + i);
            const float4 vdy = __ldg(dy4 + i);
            const float gw = (p.has_affine != 0u)
                ? __ldg(weight + c0 + static_cast<uint>(i / hw4))
                : 1.0f;
            const float gx0 = inv_std * (vdy.x * gw - c2 - (vx.x - mean) * c1_inv);
            const float gx1 = inv_std * (vdy.y * gw - c2 - (vx.y - mean) * c1_inv);
            const float gx2 = inv_std * (vdy.z * gw - c2 - (vx.z - mean) * c1_inv);
            const float gx3 = inv_std * (vdy.w * gw - c2 - (vx.w - mean) * c1_inv);
            if (p.beta == 0.0f) {
                dx4[i] = make_float4(gx0, gx1, gx2, gx3);
            } else {
                const float4 prev = dx4[i];
                dx4[i] = make_float4(
                    fmaf(p.beta, prev.x, gx0),
                    fmaf(p.beta, prev.y, gx1),
                    fmaf(p.beta, prev.z, gx2),
                    fmaf(p.beta, prev.w, gx3)
                );
            }
        }
    } else {
        for (ulong i = tid; i < n_elems; i += nthreads) {
            const uint c = c0 + static_cast<uint>(i / p.hw);
            const float gw = (p.has_affine != 0u) ? __ldg(weight + c) : 1.0f;
            const float gy = __ldg(dyg + i) * gw;
            const float xhat = (__ldg(xg + i) - mean) * inv_std;
            const float gx = inv_std * (gy - c2 - xhat * c1);
            dxg[i] = (p.beta == 0.0f) ? gx : fmaf(p.beta, dxg[i], gx);
        }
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

TENSA_KERNEL_BOUNDS(128, 4) layernorm_bwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* dy,
    const float* weight,
    float* dx,
    LayerNormBwdParams p
) {
    const uint tgid = blockIdx.x;
    if (tgid >= p.rows) return;
    const uint tid = threadIdx.x;
    const uint sgitg = tid >> 5;
    const uint lane = tid & 31u;
    const ulong row_off = static_cast<ulong>(tgid) * p.cols;
    const float* xr = x + row_off;
    const float* dyr = dy + row_off;
    float* dxr = dx + row_off;

    const bool vec4 = ((p.cols & 3u) == 0u)
        && ((reinterpret_cast<size_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(dyr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(dxr) & 15u) == 0u)
        && (p.has_affine == 0u || ((reinterpret_cast<size_t>(weight) & 15u) == 0u));

    double lsum_x = 0.0;
    double lsum_x2 = 0.0;
    double lsum_gy = 0.0;
    double lsum_gyx = 0.0;

    if (vec4) {
        const uint c4 = p.cols >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* dy4 = reinterpret_cast<const float4*>(dyr);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        for (uint i = tid; i < c4; i += 128u) {
            const float4 vx = __ldg(x4 + i);
            const float4 vdy = __ldg(dy4 + i);
            const float4 vw = (p.has_affine != 0u) ? __ldg(w4 + i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const double x0 = static_cast<double>(vx.x);
            const double x1 = static_cast<double>(vx.y);
            const double x2 = static_cast<double>(vx.z);
            const double x3 = static_cast<double>(vx.w);
            const double gy0 = static_cast<double>(vdy.x) * static_cast<double>(vw.x);
            const double gy1 = static_cast<double>(vdy.y) * static_cast<double>(vw.y);
            const double gy2 = static_cast<double>(vdy.z) * static_cast<double>(vw.z);
            const double gy3 = static_cast<double>(vdy.w) * static_cast<double>(vw.w);
            lsum_x += (x0 + x1) + (x2 + x3);
            lsum_x2 += (x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3);
            lsum_gy += (gy0 + gy1) + (gy2 + gy3);
            lsum_gyx += (gy0 * x0 + gy1 * x1) + (gy2 * x2 + gy3 * x3);
        }
    } else {
        for (uint i = tid; i < p.cols; i += 128u) {
            const double gw = (p.has_affine != 0u) ? static_cast<double>(__ldg(weight + i)) : 1.0;
            const double xv = static_cast<double>(__ldg(xr + i));
            const double gy = static_cast<double>(__ldg(dyr + i)) * gw;
            lsum_x += xv;
            lsum_x2 += xv * xv;
            lsum_gy += gy;
            lsum_gyx += gy * xv;
        }
    }

    __shared__ double s_red[4][4];
    lsum_x = simd_sum(lsum_x);
    lsum_x2 = simd_sum(lsum_x2);
    lsum_gy = simd_sum(lsum_gy);
    lsum_gyx = simd_sum(lsum_gyx);
    if (lane == 0u) {
        s_red[0][sgitg] = lsum_x;
        s_red[1][sgitg] = lsum_x2;
        s_red[2][sgitg] = lsum_gy;
        s_red[3][sgitg] = lsum_gyx;
    }
    __syncthreads();

    const double inv_n = 1.0 / static_cast<double>(p.cols);
    const double mean_d = (s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3]) * inv_n;
    const double var_d = fmax((s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3]) * inv_n - mean_d * mean_d, 0.0);
    const double inv_std_d = rsqrt(var_d + static_cast<double>(p.eps));
    const double c2_d = (s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3]) * inv_n;
    const double c1_d = ((s_red[3][0] + s_red[3][1] + s_red[3][2] + s_red[3][3]) * inv_n - mean_d * c2_d) * inv_std_d;

    const float mean = static_cast<float>(mean_d);
    const float inv_std = static_cast<float>(inv_std_d);
    const float c1 = static_cast<float>(c1_d);
    const float c2 = static_cast<float>(c2_d);
    const float c1_inv = c1 * inv_std;

    if (vec4) {
        const uint c4 = p.cols >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* dy4 = reinterpret_cast<const float4*>(dyr);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        float4* dx4 = reinterpret_cast<float4*>(dxr);
        for (uint i = tid; i < c4; i += 128u) {
            const float4 vx = __ldg(x4 + i);
            const float4 vdy = __ldg(dy4 + i);
            const float4 vw = (p.has_affine != 0u) ? __ldg(w4 + i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float gx0 = inv_std * (vdy.x * vw.x - c2 - (vx.x - mean) * c1_inv);
            const float gx1 = inv_std * (vdy.y * vw.y - c2 - (vx.y - mean) * c1_inv);
            const float gx2 = inv_std * (vdy.z * vw.z - c2 - (vx.z - mean) * c1_inv);
            const float gx3 = inv_std * (vdy.w * vw.w - c2 - (vx.w - mean) * c1_inv);
            if (p.beta == 0.0f) {
                dx4[i] = make_float4(gx0, gx1, gx2, gx3);
            } else {
                const float4 prev = dx4[i];
                dx4[i] = make_float4(
                    fmaf(p.beta, prev.x, gx0),
                    fmaf(p.beta, prev.y, gx1),
                    fmaf(p.beta, prev.z, gx2),
                    fmaf(p.beta, prev.w, gx3)
                );
            }
        }
    } else {
        for (uint i = tid; i < p.cols; i += 128u) {
            const float gw = (p.has_affine != 0u) ? __ldg(weight + i) : 1.0f;
            const float gy = __ldg(dyr + i) * gw;
            const float xhat = (__ldg(xr + i) - mean) * inv_std;
            const float gx = inv_std * (gy - c2 - xhat * c1);
            dxr[i] = (p.beta == 0.0f) ? gx : fmaf(p.beta, dxr[i], gx);
        }
    }
}

TENSA_KERNEL group_norm_stats_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* mean_out,
    float* inv_std_out,
    GroupNormBwdParams p
) {
    const uint tgid = blockIdx.x;
    const uint total_groups = p.batch * p.num_groups;
    if (tgid >= total_groups) return;
    const uint tid = threadIdx.x;
    const uint sgitg = tid >> 5;
    const uint lane = tid & 31u;
    const uint b = tgid / p.num_groups;
    const uint g = tgid % p.num_groups;
    const uint c_per_g = p.channels / p.num_groups;
    const ulong n_elems = static_cast<ulong>(c_per_g) * p.hw;
    const ulong base_off = (static_cast<ulong>(b) * p.channels + g * c_per_g) * p.hw;
    const float* xg = x + base_off;
    __shared__ float s_red[4];

    float lsum = 0.0f;
    for (ulong i = tid; i < n_elems; i += 128ul) lsum += __ldg(xg + i);
    lsum = simd_sum(lsum);
    if (lane == 0u) s_red[sgitg] = lsum;
    __syncthreads();
    const float mean = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(n_elems);
    __syncthreads();

    float lvar = 0.0f;
    for (ulong i = tid; i < n_elems; i += 128ul) {
        const float d = __ldg(xg + i) - mean;
        lvar = fmaf(d, d, lvar);
    }
    lvar = simd_sum(lvar);
    if (lane == 0u) s_red[sgitg] = lvar;
    __syncthreads();
    const float inv_std = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(n_elems) + p.eps);
    if (tid == 0u) {
        mean_out[tgid] = mean;
        inv_std_out[tgid] = inv_std;
    }
}

TENSA_KERNEL group_norm_bwd_dw_db_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* dy,
    const float* mean_in,
    const float* inv_std_in,
    float* dw,
    float* db,
    GroupNormBwdParams p
) {
    const uint c = blockIdx.x;
    if (c >= p.channels) return;
    const uint tid = threadIdx.x;
    const uint sgitg = tid >> 5;
    const uint lane = tid & 31u;
    const uint c_per_g = p.channels / p.num_groups;
    const uint g = c / c_per_g;
    const ulong total_bhw = static_cast<ulong>(p.batch) * p.hw;
    float ldw = 0.0f;
    float ldb = 0.0f;
    for (ulong idx = tid; idx < total_bhw; idx += 128ul) {
        const uint b = static_cast<uint>(idx / p.hw);
        const ulong s_off = idx - static_cast<ulong>(b) * p.hw;
        const ulong off = (static_cast<ulong>(b) * p.channels + c) * p.hw + s_off;
        const uint bg = b * p.num_groups + g;
        const float xhat = (__ldg(x + off) - __ldg(mean_in + bg)) * __ldg(inv_std_in + bg);
        const float g_out = __ldg(dy + off);
        ldw = fmaf(g_out, xhat, ldw);
        ldb += g_out;
    }
    __shared__ float s_dw[4];
    __shared__ float s_db[4];
    ldw = simd_sum(ldw);
    ldb = simd_sum(ldb);
    if (lane == 0u) {
        s_dw[sgitg] = ldw;
        s_db[sgitg] = ldb;
    }
    __syncthreads();
    if (tid == 0u) {
        const float tdw = s_dw[0] + s_dw[1] + s_dw[2] + s_dw[3];
        const float tdb = s_db[0] + s_db[1] + s_db[2] + s_db[3];
        dw[c] = (p.beta == 0.0f) ? tdw : fmaf(p.beta, dw[c], tdw);
        db[c] = (p.beta == 0.0f) ? tdb : fmaf(p.beta, db[c], tdb);
    }
}

TENSA_KERNEL layernorm_stats_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* mean_out,
    float* inv_std_out,
    LayerNormBwdParams p
) {
    const uint tgid = blockIdx.x;
    if (tgid >= p.rows) return;
    const uint tid = threadIdx.x;
    const uint sgitg = tid >> 5;
    const uint lane = tid & 31u;
    const float* xr = x + static_cast<ulong>(tgid) * p.cols;
    __shared__ float s_red[4];

    float lsum = 0.0f;
    for (uint i = tid; i < p.cols; i += 128u) lsum += __ldg(xr + i);
    lsum = simd_sum(lsum);
    if (lane == 0u) s_red[sgitg] = lsum;
    __syncthreads();
    const float mean = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(p.cols);
    __syncthreads();

    float lvar = 0.0f;
    for (uint i = tid; i < p.cols; i += 128u) {
        const float d = __ldg(xr + i) - mean;
        lvar = fmaf(d, d, lvar);
    }
    lvar = simd_sum(lvar);
    if (lane == 0u) s_red[sgitg] = lvar;
    __syncthreads();
    const float inv_std = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(p.cols) + p.eps);
    if (tid == 0u) {
        mean_out[tgid] = mean;
        inv_std_out[tgid] = inv_std;
    }
}

TENSA_KERNEL layernorm_bwd_dw_db_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* dy,
    const float* mean_in,
    const float* inv_std_in,
    float* dw,
    float* db,
    LayerNormBwdParams p
) {
    const uint c = blockIdx.x;
    if (c >= p.cols) return;
    const uint tid = threadIdx.x;
    const uint sgitg = tid >> 5;
    const uint lane = tid & 31u;
    float ldw = 0.0f;
    float ldb = 0.0f;
    for (uint r = tid; r < p.rows; r += 64u) {
        const ulong off = static_cast<ulong>(r) * p.cols + c;
        const float xhat = (__ldg(x + off) - __ldg(mean_in + r)) * __ldg(inv_std_in + r);
        const float g_out = __ldg(dy + off);
        ldw = fmaf(g_out, xhat, ldw);
        ldb += g_out;
    }
    __shared__ float s_dw[2];
    __shared__ float s_db[2];
    ldw = simd_sum(ldw);
    ldb = simd_sum(ldb);
    if (lane == 0u) {
        s_dw[sgitg] = ldw;
        s_db[sgitg] = ldb;
    }
    __syncthreads();
    if (tid == 0u) {
        const float tdw = s_dw[0] + s_dw[1];
        const float tdb = s_db[0] + s_db[1];
        dw[c] = (p.beta == 0.0f) ? tdw : fmaf(p.beta, dw[c], tdw);
        db[c] = (p.beta == 0.0f) ? tdb : fmaf(p.beta, db[c], tdb);
    }
}

struct ActBwdParams {
    uint count;
    uint act_mode;
    float beta;
    uint _pad;
};

TENSA_KERNEL vision_act_bwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* dy,
    float* dx,
    ActBwdParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    const float g = __ldg(dy + gid) * vt_act_deriv_f32(__ldg(x + gid), p.act_mode);
    dx[gid] = (p.beta == 0.0f) ? g : fmaf(p.beta, dx[gid], g);
}

struct GeGluBwdParams {
    uint rows;
    uint half_dim;
};

TENSA_KERNEL vision_geglu_bwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* dy,
    float* dx,
    GeGluBwdParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.rows) * p.half_dim;
    if (static_cast<ulong>(gid) >= total) return;
    const ulong row = static_cast<ulong>(gid) / p.half_dim;
    const ulong col = static_cast<ulong>(gid) - row * p.half_dim;
    const ulong base = row * p.half_dim * 2ul;

    const float val = __ldg(x + base + col);
    const float gate = __ldg(x + base + p.half_dim + col);
    const float g_out = __ldg(dy + gid);

    const float cdf = 0.5f * (1.0f + erff(gate * 0.7071067811865475f));
    const float pdf = 0.3989422804014327f * expf(-0.5f * gate * gate);
    const float gelu = gate * cdf;
    const float dgelu = cdf + gate * pdf;

    dx[base + col] = g_out * gelu;
    dx[base + p.half_dim + col] = g_out * val * dgelu;
}

struct MhaSdpaBwdParams {
    uint batch;
    uint num_heads;
    uint q_len;
    uint k_len;
    uint head_dim;
    float scale;
};

TENSA_KERNEL mha_sdpa_bwd_dq_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const float* out,
    const float* dout,
    float* dq,
    float* lse,
    float* delta,
    MhaSdpaBwdParams p
) {
    const uint qi = blockIdx.x;
    const uint bh = blockIdx.y;
    const uint lane = threadIdx.x;
    if (qi >= p.q_len || bh >= p.batch * p.num_heads) return;

    const uint b = bh / p.num_heads;
    const uint h = bh % p.num_heads;
    const uint inner_dim = p.num_heads * p.head_dim;

    const ulong q_off = (static_cast<ulong>(b) * p.q_len + qi) * inner_dim + h * p.head_dim;
    const float* q_ptr = q + q_off;
    const float* o_ptr = out + q_off;
    const float* do_ptr = dout + q_off;
    float* dq_ptr = dq + q_off;
    const float* k_base = k + static_cast<ulong>(b) * p.k_len * inner_dim + h * p.head_dim;
    const float* v_base = v + static_cast<ulong>(b) * p.k_len * inner_dim + h * p.head_dim;

    float q_reg[16];
    float do_reg[16];
    float dq_acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint n_chunks = (p.head_dim + 31u) >> 5;

    float d_dot = 0.0f;
    for (uint c = 0u; c < n_chunks; ++c) {
        const uint d = c * 32u + lane;
        if (d < p.head_dim) {
            q_reg[c] = __ldg(q_ptr + d);
            do_reg[c] = __ldg(do_ptr + d);
            d_dot = fmaf(do_reg[c], __ldg(o_ptr + d), d_dot);
        } else {
            q_reg[c] = 0.0f;
            do_reg[c] = 0.0f;
        }
    }
    const float d_i = simd_sum(d_dot);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    for (uint ki = 0u; ki < p.k_len; ++ki) {
        const float* k_ptr = k_base + static_cast<ulong>(ki) * inner_dim;
        float dot_val = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            const uint d = c * 32u + lane;
            if (d < p.head_dim) dot_val = fmaf(q_reg[c], __ldg(k_ptr + d), dot_val);
        }
        const float sc = simd_sum(dot_val) * p.scale;
        const float m_new = fmaxf(m_max, sc);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        l_sum = fmaf(l_sum, alpha, expf(sc - m_new));
        m_max = m_new;
    }
    const float lse_i = m_max + logf(l_sum);
    if (lane == 0u) {
        const ulong stat_idx = static_cast<ulong>(bh) * p.q_len + qi;
        lse[stat_idx] = lse_i;
        delta[stat_idx] = d_i;
    }

    for (uint ki = 0u; ki < p.k_len; ++ki) {
        const float* k_ptr = k_base + static_cast<ulong>(ki) * inner_dim;
        const float* v_ptr = v_base + static_cast<ulong>(ki) * inner_dim;
        float qk = 0.0f;
        float dov = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            const uint d = c * 32u + lane;
            if (d < p.head_dim) {
                qk = fmaf(q_reg[c], __ldg(k_ptr + d), qk);
                dov = fmaf(do_reg[c], __ldg(v_ptr + d), dov);
            }
        }
        const float sc = simd_sum(qk) * p.scale;
        const float dp = simd_sum(dov);
        const float pv = expf(sc - lse_i);
        const float ds = pv * (dp - d_i) * p.scale;
        for (uint c = 0u; c < n_chunks; ++c) {
            const uint d = c * 32u + lane;
            if (d < p.head_dim) dq_acc[c] = fmaf(ds, __ldg(k_ptr + d), dq_acc[c]);
        }
    }

    for (uint c = 0u; c < n_chunks; ++c) {
        const uint d = c * 32u + lane;
        if (d < p.head_dim) dq_ptr[d] = dq_acc[c];
    }
}

TENSA_KERNEL mha_sdpa_bwd_dkv_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const float* dout,
    const float* lse,
    const float* delta,
    float* dk,
    float* dv,
    MhaSdpaBwdParams p
) {
    const uint ki = blockIdx.x;
    const uint bh = blockIdx.y;
    const uint lane = threadIdx.x;
    if (ki >= p.k_len || bh >= p.batch * p.num_heads) return;

    const uint b = bh / p.num_heads;
    const uint h = bh % p.num_heads;
    const uint inner_dim = p.num_heads * p.head_dim;

    const ulong k_off = (static_cast<ulong>(b) * p.k_len + ki) * inner_dim + h * p.head_dim;
    const float* k_ptr = k + k_off;
    const float* v_ptr = v + k_off;
    float* dk_ptr = dk + k_off;
    float* dv_ptr = dv + k_off;
    const float* q_base = q + static_cast<ulong>(b) * p.q_len * inner_dim + h * p.head_dim;
    const float* do_base = dout + static_cast<ulong>(b) * p.q_len * inner_dim + h * p.head_dim;
    const ulong stat_base = static_cast<ulong>(bh) * p.q_len;

    float k_reg[16];
    float v_reg[16];
    float dk_acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float dv_acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint n_chunks = (p.head_dim + 31u) >> 5;

    for (uint c = 0u; c < n_chunks; ++c) {
        const uint d = c * 32u + lane;
        k_reg[c] = (d < p.head_dim) ? __ldg(k_ptr + d) : 0.0f;
        v_reg[c] = (d < p.head_dim) ? __ldg(v_ptr + d) : 0.0f;
    }

    for (uint qi = 0u; qi < p.q_len; ++qi) {
        const float* q_ptr = q_base + static_cast<ulong>(qi) * inner_dim;
        const float* do_ptr = do_base + static_cast<ulong>(qi) * inner_dim;
        float qk = 0.0f;
        float dov = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            const uint d = c * 32u + lane;
            if (d < p.head_dim) {
                qk = fmaf(__ldg(q_ptr + d), k_reg[c], qk);
                dov = fmaf(__ldg(do_ptr + d), v_reg[c], dov);
            }
        }
        const float sc = simd_sum(qk) * p.scale;
        const float dp = simd_sum(dov);
        const float pv = expf(sc - __ldg(lse + stat_base + qi));
        const float ds = pv * (dp - __ldg(delta + stat_base + qi)) * p.scale;
        for (uint c = 0u; c < n_chunks; ++c) {
            const uint d = c * 32u + lane;
            if (d < p.head_dim) {
                dv_acc[c] = fmaf(pv, __ldg(do_ptr + d), dv_acc[c]);
                dk_acc[c] = fmaf(ds, __ldg(q_ptr + d), dk_acc[c]);
            }
        }
    }

    for (uint c = 0u; c < n_chunks; ++c) {
        const uint d = c * 32u + lane;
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

TENSA_KERNEL upsample_nearest_bwd_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    float* dx,
    UpsampleBwdParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.bc_count) * p.h_in * p.w_in;
    if (static_cast<ulong>(gid) >= total) return;

    const uint iw = static_cast<uint>(static_cast<ulong>(gid) % p.w_in);
    ulong tmp = static_cast<ulong>(gid) / p.w_in;
    const uint ih = static_cast<uint>(tmp % p.h_in);
    const ulong bc = tmp / p.h_in;

    const uint oh0 = (ih * p.h_out + p.h_in - 1u) / p.h_in;
    const uint oh1 = min(p.h_out, ((ih + 1u) * p.h_out + p.h_in - 1u) / p.h_in);
    const uint ow0 = (iw * p.w_out + p.w_in - 1u) / p.w_in;
    const uint ow1 = min(p.w_out, ((iw + 1u) * p.w_out + p.w_in - 1u) / p.w_in);

    const float* dy_plane = dy + bc * static_cast<ulong>(p.h_out) * p.w_out;
    float acc = 0.0f;
    for (uint oh = oh0; oh < oh1; ++oh) {
        if ((oh * p.h_in) / p.h_out != ih) continue;
        for (uint ow = ow0; ow < ow1; ++ow) {
            if ((ow * p.w_in) / p.w_out != iw) continue;
            acc += __ldg(dy_plane + static_cast<ulong>(oh) * p.w_out + ow);
        }
    }
    dx[gid] = (p.beta == 0.0f) ? acc : fmaf(p.beta, dx[gid], acc);
}

TENSA_KERNEL upsample_bilinear_bwd_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    float* dx,
    UpsampleBwdParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.bc_count) * p.h_in * p.w_in;
    if (static_cast<ulong>(gid) >= total) return;

    const uint iw = static_cast<uint>(static_cast<ulong>(gid) % p.w_in);
    ulong tmp = static_cast<ulong>(gid) / p.w_in;
    const uint ih = static_cast<uint>(tmp % p.h_in);
    const ulong bc = tmp / p.h_in;

    const float sy = static_cast<float>(p.h_in) / static_cast<float>(p.h_out);
    const float sx = static_cast<float>(p.w_in) / static_cast<float>(p.w_out);
    const float inv_sy = static_cast<float>(p.h_out) / static_cast<float>(p.h_in);
    const float inv_sx = static_cast<float>(p.w_out) / static_cast<float>(p.w_in);

    const int oh_lo = max(0, static_cast<int>(floorf((static_cast<float>(ih) - 1.0f) * inv_sy)) - 1);
    const int oh_hi = min(static_cast<int>(p.h_out), static_cast<int>(ceilf((static_cast<float>(ih) + 1.0f) * inv_sy)) + 2);
    const int ow_lo = max(0, static_cast<int>(floorf((static_cast<float>(iw) - 1.0f) * inv_sx)) - 1);
    const int ow_hi = min(static_cast<int>(p.w_out), static_cast<int>(ceilf((static_cast<float>(iw) + 1.0f) * inv_sx)) + 2);

    const float* dy_plane = dy + bc * static_cast<ulong>(p.h_out) * p.w_out;
    float acc = 0.0f;
    for (int oh = oh_lo; oh < oh_hi; ++oh) {
        const float fy = (static_cast<float>(oh) + 0.5f) * sy - 0.5f;
        const float fy_c = fminf(fmaxf(fy, 0.0f), static_cast<float>(p.h_in - 1u));
        const uint y0 = static_cast<uint>(floorf(fy_c));
        const uint y1 = min(y0 + 1u, p.h_in - 1u);
        const float ly = fy_c - static_cast<float>(y0);
        float wy = 0.0f;
        if (y0 == ih) wy += (1.0f - ly);
        if (y1 == ih) wy += ly;
        if (wy == 0.0f) continue;

        for (int ow = ow_lo; ow < ow_hi; ++ow) {
            const float fx = (static_cast<float>(ow) + 0.5f) * sx - 0.5f;
            const float fx_c = fminf(fmaxf(fx, 0.0f), static_cast<float>(p.w_in - 1u));
            const uint x0 = static_cast<uint>(floorf(fx_c));
            const uint x1 = min(x0 + 1u, p.w_in - 1u);
            const float lx = fx_c - static_cast<float>(x0);
            float wx = 0.0f;
            if (x0 == iw) wx += (1.0f - lx);
            if (x1 == iw) wx += lx;
            if (wx == 0.0f) continue;
            acc = fmaf(wy * wx, __ldg(dy_plane + static_cast<ulong>(oh) * p.w_out + ow), acc);
        }
    }
    dx[gid] = (p.beta == 0.0f) ? acc : fmaf(p.beta, dx[gid], acc);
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

TENSA_KERNEL avg_pool2d_2x2_bwd_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    float* dx,
    Pool2x2BwdParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.batch) * p.channels * p.h_in * p.w_in;
    if (static_cast<ulong>(gid) >= total) return;

    const uint iw = static_cast<uint>(static_cast<ulong>(gid) % p.w_in);
    ulong tmp = static_cast<ulong>(gid) / p.w_in;
    const uint ih = static_cast<uint>(tmp % p.h_in);
    const ulong bc = tmp / p.h_in;

    const uint h_out = p.h_in / 2u;
    const uint w_out = p.w_in / 2u;
    const uint oh = ih >> 1;
    const uint ow = iw >> 1;
    const float v = (oh < h_out && ow < w_out)
        ? 0.25f * __ldg(dy + (bc * h_out + oh) * w_out + ow)
        : 0.0f;
    dx[gid] = (p.beta == 0.0f) ? v : fmaf(p.beta, dx[gid], v);
}

struct GlobalPoolBwdParams {
    uint bc_count;
    uint hw;
    float beta;
    uint _pad;
};

TENSA_KERNEL adaptive_avg_pool2d_1x1_bwd_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    float* dx,
    GlobalPoolBwdParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.bc_count) * p.hw;
    if (static_cast<ulong>(gid) >= total) return;
    const ulong bc = static_cast<ulong>(gid) / p.hw;
    const float v = __ldg(dy + bc) / static_cast<float>(p.hw);
    dx[gid] = (p.beta == 0.0f) ? v : fmaf(p.beta, dx[gid], v);
}

struct PixelShuffleBwdParams {
    uint batch;
    uint c_out;
    uint h_in;
    uint w_in;
};

TENSA_KERNEL pixel_shuffle_2x_bwd_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    float* dx,
    PixelShuffleBwdParams p
) {
    const uint gid = thread_position_in_grid().x;
    const uint c_in = p.c_out * 4u;
    const ulong total = static_cast<ulong>(p.batch) * c_in * p.h_in * p.w_in;
    if (static_cast<ulong>(gid) >= total) return;

    const uint iw = static_cast<uint>(static_cast<ulong>(gid) % p.w_in);
    ulong tmp = static_cast<ulong>(gid) / p.w_in;
    const uint ih = static_cast<uint>(tmp % p.h_in);
    tmp /= p.h_in;
    const uint ci = static_cast<uint>(tmp % c_in);
    const uint b = static_cast<uint>(tmp / c_in);

    const uint co = ci >> 2;
    const uint sub = ci & 3u;
    const uint oh = ih * 2u + (sub >> 1);
    const uint ow = iw * 2u + (sub & 1u);

    const ulong src = ((static_cast<ulong>(b) * p.c_out + co) * (p.h_in * 2u) + oh) * (p.w_in * 2u) + ow;
    dx[gid] = __ldg(dy + src);
}

struct ChannelModBwdParams {
    uint batch;
    uint channels;
    uint hw;
    uint mode;
};

TENSA_KERNEL channel_modulate_bwd_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* param,
    const float* dy,
    float* dx,
    float* dparam,
    ChannelModBwdParams p
) {
    const uint tgid = blockIdx.x;
    if (tgid >= p.batch * p.channels) return;
    const uint tid = threadIdx.x;
    const uint sgitg = tid >> 5;
    const uint lane = tid & 31u;
    const uint b = tgid / p.channels;
    const uint c = tgid % p.channels;
    const ulong base = static_cast<ulong>(tgid) * p.hw;

    float sc = 1.0f;
    if (p.mode == 1u) {
        sc = __ldg(param + static_cast<ulong>(b) * p.channels + c);
    } else if (p.mode == 2u) {
        sc = 1.0f + __ldg(param + static_cast<ulong>(b) * p.channels * 2ul + c);
    }

    float l_sum_dy = 0.0f;
    float l_sum_xdy = 0.0f;
    for (uint i = tid; i < p.hw; i += 128u) {
        const float g = __ldg(dy + base + i);
        dx[base + i] = (p.mode == 0u) ? g : (g * sc);
        l_sum_dy += g;
        if (p.mode != 0u) l_sum_xdy = fmaf(__ldg(x + base + i), g, l_sum_xdy);
    }

    __shared__ float s_dy[4];
    __shared__ float s_xdy[4];
    l_sum_dy = simd_sum(l_sum_dy);
    l_sum_xdy = simd_sum(l_sum_xdy);
    if (lane == 0u) {
        s_dy[sgitg] = l_sum_dy;
        s_xdy[sgitg] = l_sum_xdy;
    }
    __syncthreads();

    if (tid == 0u) {
        const float sum_dy = s_dy[0] + s_dy[1] + s_dy[2] + s_dy[3];
        const float sum_xdy = s_xdy[0] + s_xdy[1] + s_xdy[2] + s_xdy[3];
        if (p.mode == 0u) {
            dparam[static_cast<ulong>(b) * p.channels + c] = sum_dy;
        } else if (p.mode == 1u) {
            dparam[static_cast<ulong>(b) * p.channels + c] = sum_xdy;
        } else {
            const ulong p_base = static_cast<ulong>(b) * p.channels * 2ul;
            dparam[p_base + c] = sum_xdy;
            dparam[p_base + p.channels + c] = sum_dy;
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

TENSA_KERNEL split_channels_f32(
    TENSA_GRID_PARAM,
    const float* dy,
    float* da,
    float* db,
    SplitChannelsParams p
) {
    const uint gid = thread_position_in_grid().x;
    const uint c_tot = p.c1 + p.c2;
    const ulong total = static_cast<ulong>(p.batch) * c_tot * p.hw;
    if (static_cast<ulong>(gid) >= total) return;

    const uint pos = static_cast<uint>(static_cast<ulong>(gid) % p.hw);
    ulong tmp = static_cast<ulong>(gid) / p.hw;
    const uint c = static_cast<uint>(tmp % c_tot);
    const uint b = static_cast<uint>(tmp / c_tot);
    const float g = __ldg(dy + gid);

    if (c < p.c1) {
        const ulong off = (static_cast<ulong>(b) * p.c1 + c) * p.hw + pos;
        da[off] = (p.beta_a == 0.0f) ? g : fmaf(p.beta_a, da[off], g);
    } else {
        const ulong off = (static_cast<ulong>(b) * p.c2 + (c - p.c1)) * p.hw + pos;
        db[off] = (p.beta_b == 0.0f) ? g : fmaf(p.beta_b, db[off], g);
    }
}

struct MseLossParams {
    uint count;
    float grad_scale;
    uint _pad0;
    uint _pad1;
};

TENSA_KERNEL mse_loss_bwd_f32(
    TENSA_GRID_PARAM,
    const float* pred,
    const float* target,
    float* d_pred,
    float* partial_sq,
    MseLossParams p
) {
    const uint tid = threadIdx.x;
    const uint tgid = blockIdx.x;
    const uint num_tgs = gridDim.x;
    float acc = 0.0f;
    const uint stride = num_tgs * 256u;
    for (uint i = tgid * 256u + tid; i < p.count; i += stride) {
        const float diff = __ldg(pred + i) - __ldg(target + i);
        d_pred[i] = diff * p.grad_scale;
        acc = fmaf(diff, diff, acc);
    }
    __shared__ float sg_buf[8];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const float s = simd_sum(acc);
    if (lane == 0u) sg_buf[sg] = s;
    __syncthreads();
    if (sg == 0u) {
        const float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) partial_sq[tgid] = tot;
    }
}

/// Element-weighted MSE loss + gradient backward:
/// `d_pred[i] = grad_scale * weight[i] * (pred[i] - target[i])`,
/// `partial_sq[tgid] = sum(weight[i] * (pred[i] - target[i])^2)`.
TENSA_KERNEL weighted_mse_loss_bwd_f32(
    TENSA_GRID_PARAM,
    const float* pred,
    const float* target,
    const float* weight,
    float* d_pred,
    float* partial_sq,
    MseLossParams p
) {
    const uint tid = threadIdx.x;
    const uint tgid = blockIdx.x;
    const uint num_tgs = gridDim.x;
    float acc = 0.0f;
    const uint stride = num_tgs * 256u;
    for (uint i = tgid * 256u + tid; i < p.count; i += stride) {
        const float diff = __ldg(pred + i) - __ldg(target + i);
        const float w = __ldg(weight + i);
        const float wdiff = w * diff;
        d_pred[i] = wdiff * p.grad_scale;
        acc = fmaf(wdiff, diff, acc);
    }
    __shared__ float sg_buf[8];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const float s = simd_sum(acc);
    if (lane == 0u) sg_buf[sg] = s;
    __syncthreads();
    if (sg == 0u) {
        const float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) partial_sq[tgid] = tot;
    }
}

/// Block-reduced L1 absolute sum: `partial_sum[tgid] = sum(|x[i]|)`.
TENSA_KERNEL abs_sum_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* partial_sum,
    const uint count
) {
    const uint tid = threadIdx.x;
    const uint tgid = blockIdx.x;
    const uint num_tgs = gridDim.x;
    float acc = 0.0f;
    const uint stride = num_tgs * 256u;
    for (uint i = tgid * 256u + tid; i < count; i += stride) {
        acc += fabsf(__ldg(x + i));
    }
    __shared__ float sg_buf[8];
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const float s = simd_sum(acc);
    if (lane == 0u) sg_buf[sg] = s;
    __syncthreads();
    if (sg == 0u) {
        const float tot = simd_sum((lane < 8u) ? sg_buf[lane] : 0.0f);
        if (lane == 0u) partial_sum[tgid] = tot;
    }
}

struct EmaLerpParams {
    uint count;
    float decay;
};

TENSA_KERNEL ema_lerp_f32(
    TENSA_GRID_PARAM,
    float* ema,
    const float* param,
    EmaLerpParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    ema[gid] = fmaf(p.decay, ema[gid], (1.0f - p.decay) * __ldg(param + gid));
}

// ============================================================================
// SM75+ Tensor Core 64x64 Backward GEMMs (`nn`, `tn`, `nt_acc`)
// - SM80+ (Ampere/Ada/Hopper): TF32 Tensor Core `mma.m16n8k8.tf32` (64x64x16)
// - SM75 (Turing T4): Native FP16 Tensor Core `mma.m16n8k8.f16` (64x64x32, 65 TFLOPS)
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
template <int MODE>
__device__ __forceinline__ void vt_tc_gemm_64x64_impl(
    const float* a,
    const float* b,
    float* c,
    F32GemmAccParams p
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    const uint row0 = blockIdx.y * BM;
    const uint col0 = blockIdx.x * BN;
    if (row0 >= p.m || col0 >= p.n) return;

    const uint tid = threadIdx.x;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wm = warp_id >> 1;
    const uint wn = warp_id & 1u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.f;

#if __CUDA_ARCH__ >= 800
    constexpr uint BK = 16u;
    constexpr uint K_PAD = 20u;
    __shared__ float sA[BM * K_PAD];
    __shared__ float sB[BN * K_PAD];

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            const uint r = idx / BK;
            const uint kk = idx % BK;
            const uint gr = row0 + r;
            const uint gc = col0 + r;
            const uint gk = k0 + kk;
            float av = 0.f;
            if (gr < p.m && gk < p.k) {
                av = (MODE == 1)
                    ? __ldg(a + static_cast<ulong>(gk) * p.m + gr)
                    : __ldg(a + static_cast<ulong>(gr) * p.k + gk);
            }
            float bv = 0.f;
            if (gc < p.n && gk < p.k) {
                bv = (MODE == 2)
                    ? __ldg(b + static_cast<ulong>(gc) * p.k + gk)
                    : __ldg(b + static_cast<ulong>(gk) * p.n + gc);
            }
            sA[r * K_PAD + kk] = av;
            sB[r * K_PAD + kk] = bv;
        }
        __syncthreads();

#pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            unsigned int af[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint r_lo = wm * 32u + static_cast<uint>(mi) * 16u + gid;
                const uint r_hi = r_lo + 8u;
                af[mi][0] = tensa_f32_to_tf32(sA[r_lo * K_PAD + kk + tid4]);
                af[mi][1] = tensa_f32_to_tf32(sA[r_hi * K_PAD + kk + tid4]);
                af[mi][2] = tensa_f32_to_tf32(sA[r_lo * K_PAD + kk + tid4 + 4u]);
                af[mi][3] = tensa_f32_to_tf32(sA[r_hi * K_PAD + kk + tid4 + 4u]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint c_n = wn * 32u + static_cast<uint>(ni) * 8u + gid;
                const unsigned int b0 = tensa_f32_to_tf32(sB[c_n * K_PAD + kk + tid4]);
                const unsigned int b1 = tensa_f32_to_tf32(sB[c_n * K_PAD + kk + tid4 + 4u]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    tensa_mma_m16n8k8_tf32(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1
                    );
                }
            }
        }
        __syncthreads();
    }
#else
    constexpr uint BK = 32u;
    constexpr uint K_PAD = 36u;
    __shared__ ushort sA[BM * K_PAD];
    __shared__ ushort sB[BN * K_PAD];

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            const uint r = idx / BK;
            const uint kk = idx % BK;
            const uint gr = row0 + r;
            const uint gc = col0 + r;
            const uint gk = k0 + kk;
            float av = 0.f;
            if (gr < p.m && gk < p.k) {
                av = (MODE == 1)
                    ? __ldg(a + static_cast<ulong>(gk) * p.m + gr)
                    : __ldg(a + static_cast<ulong>(gr) * p.k + gk);
            }
            float bv = 0.f;
            if (gc < p.n && gk < p.k) {
                bv = (MODE == 2)
                    ? __ldg(b + static_cast<ulong>(gc) * p.k + gk)
                    : __ldg(b + static_cast<ulong>(gk) * p.n + gc);
            }
            sA[r * K_PAD + kk] = tensa_f32_to_tc_smem(av);
            sB[r * K_PAD + kk] = tensa_f32_to_tc_smem(bv);
        }
        __syncthreads();

#pragma unroll
        for (uint kk = 0u; kk < BK; kk += 16u) {
            const uint c0 = kk + tid4 * 2u;
            const uint c1 = c0 + 8u;
            uint af[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const ushort* ap0 = sA + (wm * 32u + static_cast<uint>(mi) * 16u + gid) * K_PAD;
                const ushort* ap1 = sA + (wm * 32u + static_cast<uint>(mi) * 16u + gid + 8u) * K_PAD;
                af[mi][0] = tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]);
                af[mi][1] = tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]);
                af[mi][2] = tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]);
                af[mi][3] = tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const ushort* bp = sB + (wn * 32u + static_cast<uint>(ni) * 8u + gid) * K_PAD;
                const uint bf[2] = {
                    tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                    tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                };
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    tensa_mma_m16n8k16_tc(acc[mi][ni], af[mi], bf, acc[mi][ni]);
                }
            }
        }
        __syncthreads();
    }
#endif

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint gr_lo = row0 + wm * 32u + static_cast<uint>(mi) * 16u + gid;
        const uint gr_hi = gr_lo + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint gc0 = col0 + wn * 32u + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint gc1 = gc0 + 1u;
            if (gr_lo < p.m) {
                float* dst = c + static_cast<ulong>(gr_lo) * p.n;
                if (gc0 < p.n) {
                    const float v = p.alpha * acc[mi][ni][0];
                    dst[gc0] = (p.beta == 0.f) ? v : fmaf(p.beta, dst[gc0], v);
                }
                if (gc1 < p.n) {
                    const float v = p.alpha * acc[mi][ni][1];
                    dst[gc1] = (p.beta == 0.f) ? v : fmaf(p.beta, dst[gc1], v);
                }
            }
            if (gr_hi < p.m) {
                float* dst = c + static_cast<ulong>(gr_hi) * p.n;
                if (gc0 < p.n) {
                    const float v = p.alpha * acc[mi][ni][2];
                    dst[gc0] = (p.beta == 0.f) ? v : fmaf(p.beta, dst[gc0], v);
                }
                if (gc1 < p.n) {
                    const float v = p.alpha * acc[mi][ni][3];
                    dst[gc1] = (p.beta == 0.f) ? v : fmaf(p.beta, dst[gc1], v);
                }
            }
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) f32_gemm_nn_nax(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* c,
    F32GemmAccParams p
) {
    vt_tc_gemm_64x64_impl<0>(a, b, c, p);
}

TENSA_KERNEL_BOUNDS(128, 4) f32_gemm_tn_nax(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* c,
    F32GemmAccParams p
) {
    vt_tc_gemm_64x64_impl<1>(a, b, c, p);
}

TENSA_KERNEL_BOUNDS(128, 4) f32_gemm_nt_acc_nax(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* c,
    F32GemmAccParams p
) {
    vt_tc_gemm_64x64_impl<2>(a, b, c, p);
}
#endif

// ============================================================================
// Tiled FlashAttention-2 Exact FP32 Backward (CUDA, 16x lower DRAM traffic)
// Symmetric ABI with `shaders/vision_train_f32.metal::mha_sdpa_bwd_{dq,dkv}_fa2_f32`.
// ============================================================================

TENSA_KERNEL mha_sdpa_bwd_dq_fa2_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const float* out,
    const float* dout,
    float* dq,
    float* lse,
    float* delta,
    MhaSdpaBwdParams p
) {
    constexpr uint BQ = 16u;
    constexpr uint BK = 16u;
    constexpr uint D_PAD = 132u;

    const uint q_base = blockIdx.x * BQ;
    const uint bh = blockIdx.y;
    if (q_base >= p.q_len || bh >= p.batch * p.num_heads) return;

    const uint tid = threadIdx.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint b = bh / p.num_heads;
    const uint h = bh % p.num_heads;
    const uint inner_dim = p.num_heads * p.head_dim;
    const uint n_chunks = (p.head_dim + 31u) >> 5;

    const float* q_b = q + static_cast<ulong>(b) * p.q_len * inner_dim + h * p.head_dim;
    const float* o_b = out + static_cast<ulong>(b) * p.q_len * inner_dim + h * p.head_dim;
    const float* do_b = dout + static_cast<ulong>(b) * p.q_len * inner_dim + h * p.head_dim;
    float* dq_b = dq + static_cast<ulong>(b) * p.q_len * inner_dim + h * p.head_dim;
    const float* k_b = k + static_cast<ulong>(b) * p.k_len * inner_dim + h * p.head_dim;
    const float* v_b = v + static_cast<ulong>(b) * p.k_len * inner_dim + h * p.head_dim;

    __shared__ float sK[BK * D_PAD];
    __shared__ float sV[BK * D_PAD];

    const uint sg_q0 = sg * 8u;
    float q_reg[8][4];
    float do_reg[8][4];
    float dq_acc[8][4];
    float m_max[8];
    float l_sum[8];
    float d_i[8];

    for (uint lr = 0u; lr < 8u; ++lr) {
        const uint gq = q_base + sg_q0 + lr;
        m_max[lr] = -INFINITY;
        l_sum[lr] = 0.0f;
        float d_dot = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            const uint d = c * 32u + lane;
            const bool ok = (gq < p.q_len && d < p.head_dim);
            q_reg[lr][c] = ok ? __ldg(q_b + static_cast<ulong>(gq) * inner_dim + d) : 0.0f;
            do_reg[lr][c] = ok ? __ldg(do_b + static_cast<ulong>(gq) * inner_dim + d) : 0.0f;
            const float ov = ok ? __ldg(o_b + static_cast<ulong>(gq) * inner_dim + d) : 0.0f;
            d_dot = fmaf(do_reg[lr][c], ov, d_dot);
            dq_acc[lr][c] = 0.0f;
        }
        d_i[lr] = simd_sum(d_dot);
    }

    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        const uint k_lim = min(BK, p.k_len - k0);
        for (uint idx = tid; idx < BK * p.head_dim; idx += 64u) {
            const uint r = idx / p.head_dim;
            const uint d = idx % p.head_dim;
            const uint gk = k0 + r;
            sK[r * D_PAD + d] = (r < k_lim)
                ? __ldg(k_b + static_cast<ulong>(gk) * inner_dim + d)
                : 0.0f;
        }
        __syncthreads();
        for (uint lr = 0u; lr < 8u; ++lr) {
            for (uint ki = 0u; ki < k_lim; ++ki) {
                float dot = 0.0f;
                for (uint c = 0u; c < n_chunks; ++c) {
                    const uint d = c * 32u + lane;
                    if (d < p.head_dim) dot = fmaf(q_reg[lr][c], sK[ki * D_PAD + d], dot);
                }
                const float sc = simd_sum(dot) * p.scale;
                const float mn = fmaxf(m_max[lr], sc);
                const float alpha = (m_max[lr] == -INFINITY) ? 0.0f : expf(m_max[lr] - mn);
                l_sum[lr] = fmaf(l_sum[lr], alpha, expf(sc - mn));
                m_max[lr] = mn;
            }
        }
        __syncthreads();
    }

    float lse_reg[8];
    for (uint lr = 0u; lr < 8u; ++lr) {
        lse_reg[lr] = m_max[lr] + logf(l_sum[lr]);
        const uint gq = q_base + sg_q0 + lr;
        if (lane == 0u && gq < p.q_len) {
            const ulong stat_idx = static_cast<ulong>(bh) * p.q_len + gq;
            lse[stat_idx] = lse_reg[lr];
            delta[stat_idx] = d_i[lr];
        }
    }

    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        const uint k_lim = min(BK, p.k_len - k0);
        for (uint idx = tid; idx < BK * p.head_dim; idx += 64u) {
            const uint r = idx / p.head_dim;
            const uint d = idx % p.head_dim;
            const uint gk = k0 + r;
            sK[r * D_PAD + d] = (r < k_lim) ? __ldg(k_b + static_cast<ulong>(gk) * inner_dim + d) : 0.0f;
            sV[r * D_PAD + d] = (r < k_lim) ? __ldg(v_b + static_cast<ulong>(gk) * inner_dim + d) : 0.0f;
        }
        __syncthreads();
        for (uint lr = 0u; lr < 8u; ++lr) {
            for (uint ki = 0u; ki < k_lim; ++ki) {
                float qk = 0.0f;
                float dov = 0.0f;
                for (uint c = 0u; c < n_chunks; ++c) {
                    const uint d = c * 32u + lane;
                    if (d < p.head_dim) {
                        qk = fmaf(q_reg[lr][c], sK[ki * D_PAD + d], qk);
                        dov = fmaf(do_reg[lr][c], sV[ki * D_PAD + d], dov);
                    }
                }
                const float sc = simd_sum(qk) * p.scale;
                const float dp = simd_sum(dov);
                const float pv = expf(sc - lse_reg[lr]);
                const float ds = pv * (dp - d_i[lr]) * p.scale;
                for (uint c = 0u; c < n_chunks; ++c) {
                    const uint d = c * 32u + lane;
                    if (d < p.head_dim) dq_acc[lr][c] = fmaf(ds, sK[ki * D_PAD + d], dq_acc[lr][c]);
                }
            }
        }
        __syncthreads();
    }

    for (uint lr = 0u; lr < 8u; ++lr) {
        const uint gq = q_base + sg_q0 + lr;
        if (gq < p.q_len) {
            for (uint c = 0u; c < n_chunks; ++c) {
                const uint d = c * 32u + lane;
                if (d < p.head_dim) dq_b[static_cast<ulong>(gq) * inner_dim + d] = dq_acc[lr][c];
            }
        }
    }
}

TENSA_KERNEL mha_sdpa_bwd_dkv_fa2_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const float* dout,
    const float* lse,
    const float* delta,
    float* dk,
    float* dv,
    MhaSdpaBwdParams p
) {
    constexpr uint BK = 16u;
    constexpr uint BQ = 16u;
    constexpr uint D_PAD = 132u;

    const uint k_base = blockIdx.x * BK;
    const uint bh = blockIdx.y;
    if (k_base >= p.k_len || bh >= p.batch * p.num_heads) return;

    const uint tid = threadIdx.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint b = bh / p.num_heads;
    const uint h = bh % p.num_heads;
    const uint inner_dim = p.num_heads * p.head_dim;
    const uint n_chunks = (p.head_dim + 31u) >> 5;

    const float* q_b = q + static_cast<ulong>(b) * p.q_len * inner_dim + h * p.head_dim;
    const float* do_b = dout + static_cast<ulong>(b) * p.q_len * inner_dim + h * p.head_dim;
    const float* k_b = k + static_cast<ulong>(b) * p.k_len * inner_dim + h * p.head_dim;
    const float* v_b = v + static_cast<ulong>(b) * p.k_len * inner_dim + h * p.head_dim;
    float* dk_b = dk + static_cast<ulong>(b) * p.k_len * inner_dim + h * p.head_dim;
    float* dv_b = dv + static_cast<ulong>(b) * p.k_len * inner_dim + h * p.head_dim;
    const ulong stat_base = static_cast<ulong>(bh) * p.q_len;

    __shared__ float sQ[BQ * D_PAD];
    __shared__ float sDO[BQ * D_PAD];
    __shared__ float sQLse[BQ];
    __shared__ float sQDelta[BQ];

    const uint sg_k0 = sg * 8u;
    float k_reg[8][4];
    float v_reg[8][4];
    float dk_acc[8][4];
    float dv_acc[8][4];

    for (uint lr = 0u; lr < 8u; ++lr) {
        const uint gk = k_base + sg_k0 + lr;
        for (uint c = 0u; c < 4u; ++c) {
            const uint d = c * 32u + lane;
            const bool ok = (gk < p.k_len && d < p.head_dim);
            k_reg[lr][c] = ok ? __ldg(k_b + static_cast<ulong>(gk) * inner_dim + d) : 0.0f;
            v_reg[lr][c] = ok ? __ldg(v_b + static_cast<ulong>(gk) * inner_dim + d) : 0.0f;
            dk_acc[lr][c] = 0.0f;
            dv_acc[lr][c] = 0.0f;
        }
    }

    for (uint q0 = 0u; q0 < p.q_len; q0 += BQ) {
        const uint q_lim = min(BQ, p.q_len - q0);
        if (tid < BQ) {
            const uint gq = q0 + tid;
            sQLse[tid] = (tid < q_lim) ? __ldg(lse + stat_base + gq) : 0.0f;
            sQDelta[tid] = (tid < q_lim) ? __ldg(delta + stat_base + gq) : 0.0f;
        }
        for (uint idx = tid; idx < BQ * p.head_dim; idx += 64u) {
            const uint r = idx / p.head_dim;
            const uint d = idx % p.head_dim;
            const uint gq = q0 + r;
            sQ[r * D_PAD + d] = (r < q_lim) ? __ldg(q_b + static_cast<ulong>(gq) * inner_dim + d) : 0.0f;
            sDO[r * D_PAD + d] = (r < q_lim) ? __ldg(do_b + static_cast<ulong>(gq) * inner_dim + d) : 0.0f;
        }
        __syncthreads();
        for (uint lr = 0u; lr < 8u; ++lr) {
            for (uint qi = 0u; qi < q_lim; ++qi) {
                float qk = 0.0f;
                float dov = 0.0f;
                for (uint c = 0u; c < n_chunks; ++c) {
                    const uint d = c * 32u + lane;
                    if (d < p.head_dim) {
                        qk = fmaf(sQ[qi * D_PAD + d], k_reg[lr][c], qk);
                        dov = fmaf(sDO[qi * D_PAD + d], v_reg[lr][c], dov);
                    }
                }
                const float sc = simd_sum(qk) * p.scale;
                const float dp = simd_sum(dov);
                const float pv = expf(sc - sQLse[qi]);
                const float ds = pv * (dp - sQDelta[qi]) * p.scale;
                for (uint c = 0u; c < n_chunks; ++c) {
                    const uint d = c * 32u + lane;
                    if (d < p.head_dim) {
                        dv_acc[lr][c] = fmaf(pv, sDO[qi * D_PAD + d], dv_acc[lr][c]);
                        dk_acc[lr][c] = fmaf(ds, sQ[qi * D_PAD + d], dk_acc[lr][c]);
                    }
                }
            }
        }
        __syncthreads();
    }

    for (uint lr = 0u; lr < 8u; ++lr) {
        const uint gk = k_base + sg_k0 + lr;
        if (gk < p.k_len) {
            for (uint c = 0u; c < n_chunks; ++c) {
                const uint d = c * 32u + lane;
                if (d < p.head_dim) {
                    const ulong off = static_cast<ulong>(gk) * inner_dim + d;
                    dk_b[off] = dk_acc[lr][c];
                    dv_b[off] = dv_acc[lr][c];
                }
            }
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// ============================================================================
// SM75+ Tensor Core FlashAttention-2 Exact-I/O FP32 Backward
// Symmetric Grid/Block ABI with `shaders/vision_train_f32.metal::mha_sdpa_bwd_{dq,dkv}_nax_f32`.
// ============================================================================

/// SM75+ Tensor Core FA2 SDPA backward pass 1: computes FP32 `lse`, `delta`, and `dQ`.
/// Grid: `(ceil(head_dim / 256), ceil(q_len / 32), batch * num_heads)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 2) mha_sdpa_bwd_dq_nax_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const float* out,
    const float* dout,
    float* dq,
    float* lse,
    float* delta,
    MhaSdpaBwdParams p
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint D_STEP = 64u;
    constexpr uint D_PAD = 68u;
    constexpr uint K_PAD = 36u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint d_start = tgid.x * 256u;
    const uint q_start = tgid.y * BQ;
    const uint bh = tgid.z;
    if (d_start >= p.head_dim || q_start >= p.q_len || bh >= p.batch * p.num_heads) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    const uint b = bh / p.num_heads;
    const uint h = bh % p.num_heads;
    const uint hd = p.head_dim;
    const uint d_chunk = min(256u, hd - d_start);
    const ulong inner_dim = static_cast<ulong>(p.num_heads) * hd;
    const ulong q_batch = static_cast<ulong>(b) * p.q_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong kv_batch = static_cast<ulong>(b) * p.k_len * inner_dim + static_cast<ulong>(h) * hd;

    __shared__ ushort sA[BQ * D_PAD];
    __shared__ ushort sB[BK * D_PAD];
    __shared__ ushort sK_T[128 * K_PAD];
    __shared__ ushort sDS[BQ * K_PAD];
    __shared__ float sS[BQ * K_PAD];
    __shared__ float sLse[BQ];
    __shared__ float sDelta[BQ];
    __shared__ float sRowMax[BQ];
    __shared__ float sRowSum[BQ];
#if __CUDA_ARCH__ < 800
    __shared__ float sWMax[4];
#endif

    for (uint r = warp_id; r < BQ; r += 4u) {
        uint qi = q_start + r;
        float acc = 0.0f;
        if (qi < p.q_len) {
            const float* o_row = out + q_batch + static_cast<ulong>(qi) * inner_dim;
            const float* do_row = dout + q_batch + static_cast<ulong>(qi) * inner_dim;
            for (uint d = lane; d < hd; d += 32u) {
                acc = fmaf(__ldg(o_row + d), __ldg(do_row + d), acc);
            }
        }
        float sum = simd_sum(acc);
        if (lane == 0u) {
            sDelta[r] = sum;
            sRowMax[r] = -INFINITY;
            sRowSum[r] = 0.0f;
            if (tgid.x == 0u && qi < p.q_len) {
                delta[static_cast<ulong>(bh) * p.q_len + qi] = sum;
            }
        }
    }
    __syncthreads();

    const uint wm_s = (warp_id >> 1) * 16u;
    const uint wn_s = (warp_id & 1u) * 16u;
    const uint wn_d = (warp_id & 1u) * 128u;

    // Pass 1: LSE via Tensor Core Q @ K^T
    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        float s_acc[2][4];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r)
                s_acc[ni][r] = 0.0f;

        for (uint dd = 0u; dd < hd; dd += D_STEP) {
            for (uint idx = tid; idx < BQ * D_STEP; idx += 128u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                uint qi = q_start + r;
                sA[r * D_PAD + c] = (qi < p.q_len && dd + c < hd)
                    ? tensa_f32_to_tc_smem(__ldg(q + q_batch + static_cast<ulong>(qi) * inner_dim + dd + c))
                    : 0u;
            }
            for (uint idx = tid; idx < BK * D_STEP; idx += 128u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                uint kj = k0 + r;
                sB[r * D_PAD + c] = (kj < p.k_len && dd + c < hd)
                    ? tensa_f32_to_tc_smem(__ldg(k + kv_batch + static_cast<ulong>(kj) * inner_dim + dd + c))
                    : 0u;
            }
            __syncthreads();

#pragma unroll
            for (uint kk = 0u; kk < D_STEP; kk += 16u) {
                uint c0 = kk + tid4 * 2u;
                uint c1 = c0 + 8u;
                const ushort* ap0 = sA + (wm_s + gid) * D_PAD;
                const ushort* ap1 = sA + (wm_s + gid + 8u) * D_PAD;
                uint af[4] = {
                    tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                    tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                    tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                    tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                };
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const ushort* bp = sB + (wn_s + static_cast<uint>(ni) * 8u + gid) * D_PAD;
                    uint bf[2] = {
                        tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                        tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                    };
                    tensa_mma_m16n8k16_tc(s_acc[ni], af, bf, s_acc[ni]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            uint r0 = wm_s + gid;
            uint r1 = r0 + 8u;
            uint c0 = wn_s + static_cast<uint>(ni) * 8u + tid4 * 2u;
            sS[r0 * K_PAD + c0] = s_acc[ni][0] * p.scale;
            sS[r0 * K_PAD + c0 + 1u] = s_acc[ni][1] * p.scale;
            sS[r1 * K_PAD + c0] = s_acc[ni][2] * p.scale;
            sS[r1 * K_PAD + c0 + 1u] = s_acc[ni][3] * p.scale;
        }
        __syncthreads();

        const uint k_lim = min(BK, p.k_len - k0);
        if (tid < BQ) {
            uint qi = q_start + tid;
            if (qi < p.q_len) {
                float m_cur = sRowMax[tid];
                float l_cur = sRowSum[tid];
                float m_blk = m_cur;
                for (uint c = 0u; c < k_lim; ++c) m_blk = fmaxf(m_blk, sS[tid * K_PAD + c]);
                if (m_blk > -INFINITY) {
                    float resc = (m_cur > -INFINITY) ? expf(m_cur - m_blk) : 0.0f;
                    l_cur *= resc;
                    for (uint c = 0u; c < k_lim; ++c) l_cur += expf(sS[tid * K_PAD + c] - m_blk);
                    sRowMax[tid] = m_blk;
                    sRowSum[tid] = l_cur;
                }
            }
        }
        __syncthreads();
    }

    if (tid < BQ) {
        uint qi = q_start + tid;
        float lv = (sRowSum[tid] > 0.0f) ? (sRowMax[tid] + logf(sRowSum[tid])) : -INFINITY;
        sLse[tid] = lv;
        if (tgid.x == 0u && qi < p.q_len) {
            lse[static_cast<ulong>(bh) * p.q_len + qi] = lv;
        }
    }
    __syncthreads();

    // Pass 2: accumulate dQ += dS @ K
    float dq_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt)
#pragma unroll
        for (int r = 0; r < 4; ++r)
            dq_acc[nt][r] = 0.0f;

    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        float s_acc[2][4];
        float dp_acc[2][4];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s_acc[ni][r] = 0.0f;
                dp_acc[ni][r] = 0.0f;
            }

        for (uint dd = 0u; dd < hd; dd += D_STEP) {
            for (uint idx = tid; idx < BQ * D_STEP; idx += 128u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                uint qi = q_start + r;
                sA[r * D_PAD + c] = (qi < p.q_len && dd + c < hd)
                    ? tensa_f32_to_tc_smem(__ldg(q + q_batch + static_cast<ulong>(qi) * inner_dim + dd + c))
                    : 0u;
            }
            for (uint idx = tid; idx < BK * D_STEP; idx += 128u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                uint kj = k0 + r;
                sB[r * D_PAD + c] = (kj < p.k_len && dd + c < hd)
                    ? tensa_f32_to_tc_smem(__ldg(k + kv_batch + static_cast<ulong>(kj) * inner_dim + dd + c))
                    : 0u;
            }
            __syncthreads();

#pragma unroll
            for (uint kk = 0u; kk < D_STEP; kk += 16u) {
                uint c0 = kk + tid4 * 2u;
                uint c1 = c0 + 8u;
                const ushort* ap0 = sA + (wm_s + gid) * D_PAD;
                const ushort* ap1 = sA + (wm_s + gid + 8u) * D_PAD;
                uint af[4] = {
                    tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                    tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                    tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                    tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                };
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const ushort* bp = sB + (wn_s + static_cast<uint>(ni) * 8u + gid) * D_PAD;
                    uint bf[2] = {
                        tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                        tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                    };
                    tensa_mma_m16n8k16_tc(s_acc[ni], af, bf, s_acc[ni]);
                }
            }
            __syncthreads();

            for (uint idx = tid; idx < BQ * D_STEP; idx += 128u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                uint qi = q_start + r;
                sA[r * D_PAD + c] = (qi < p.q_len && dd + c < hd)
                    ? tensa_f32_to_tc_smem(__ldg(dout + q_batch + static_cast<ulong>(qi) * inner_dim + dd + c))
                    : 0u;
            }
            for (uint idx = tid; idx < BK * D_STEP; idx += 128u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                uint kj = k0 + r;
                sB[r * D_PAD + c] = (kj < p.k_len && dd + c < hd)
                    ? tensa_f32_to_tc_smem(__ldg(v + kv_batch + static_cast<ulong>(kj) * inner_dim + dd + c))
                    : 0u;
            }
            __syncthreads();

#pragma unroll
            for (uint kk = 0u; kk < D_STEP; kk += 16u) {
                uint c0 = kk + tid4 * 2u;
                uint c1 = c0 + 8u;
                const ushort* ap0 = sA + (wm_s + gid) * D_PAD;
                const ushort* ap1 = sA + (wm_s + gid + 8u) * D_PAD;
                uint af[4] = {
                    tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                    tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                    tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                    tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                };
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const ushort* bp = sB + (wn_s + static_cast<uint>(ni) * 8u + gid) * D_PAD;
                    uint bf[2] = {
                        tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                        tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                    };
                    tensa_mma_m16n8k16_tc(dp_acc[ni], af, bf, dp_acc[ni]);
                }
            }
            __syncthreads();
        }

        uint r0 = wm_s + gid;
        uint r1 = r0 + 8u;
        uint qi0 = q_start + r0;
        uint qi1 = q_start + r1;
        float lse0 = sLse[r0], del0 = sDelta[r0];
        float lse1 = sLse[r1], del1 = sDelta[r1];
#if __CUDA_ARCH__ < 800
        float ds_vals[2][4];
        float ds_lmax = 0.0f;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            uint c0 = wn_s + static_cast<uint>(ni) * 8u + tid4 * 2u;
            uint kj0 = k0 + c0;
            uint kj1 = kj0 + 1u;
            ds_vals[ni][0] = (qi0 < p.q_len && kj0 < p.k_len) ? expf(s_acc[ni][0] * p.scale - lse0) * (dp_acc[ni][0] - del0) * p.scale : 0.0f;
            ds_vals[ni][1] = (qi0 < p.q_len && kj1 < p.k_len) ? expf(s_acc[ni][1] * p.scale - lse0) * (dp_acc[ni][1] - del0) * p.scale : 0.0f;
            ds_vals[ni][2] = (qi1 < p.q_len && kj0 < p.k_len) ? expf(s_acc[ni][2] * p.scale - lse1) * (dp_acc[ni][2] - del1) * p.scale : 0.0f;
            ds_vals[ni][3] = (qi1 < p.q_len && kj1 < p.k_len) ? expf(s_acc[ni][3] * p.scale - lse1) * (dp_acc[ni][3] - del1) * p.scale : 0.0f;
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) ds_lmax = fmaxf(ds_lmax, fabsf(ds_vals[ni][rr]));
        }
        float ds_bmax = tensa_sm75_block_max4(ds_lmax, warp_id, lane, sWMax);
        float sc_ds, inv_sc_ds;
        tensa_sm75_pow2_scale(ds_bmax, sc_ds, inv_sc_ds);
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            uint c0 = wn_s + static_cast<uint>(ni) * 8u + tid4 * 2u;
            sDS[r0 * K_PAD + c0] = tensa_f32_to_tc_smem(ds_vals[ni][0] * sc_ds);
            sDS[r0 * K_PAD + c0 + 1u] = tensa_f32_to_tc_smem(ds_vals[ni][1] * sc_ds);
            sDS[r1 * K_PAD + c0] = tensa_f32_to_tc_smem(ds_vals[ni][2] * sc_ds);
            sDS[r1 * K_PAD + c0 + 1u] = tensa_f32_to_tc_smem(ds_vals[ni][3] * sc_ds);
        }
#else
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            uint c0 = wn_s + static_cast<uint>(ni) * 8u + tid4 * 2u;
            uint kj0 = k0 + c0;
            uint kj1 = kj0 + 1u;
            float ds00 = (qi0 < p.q_len && kj0 < p.k_len) ? expf(s_acc[ni][0] * p.scale - lse0) * (dp_acc[ni][0] - del0) * p.scale : 0.0f;
            float ds01 = (qi0 < p.q_len && kj1 < p.k_len) ? expf(s_acc[ni][1] * p.scale - lse0) * (dp_acc[ni][1] - del0) * p.scale : 0.0f;
            float ds10 = (qi1 < p.q_len && kj0 < p.k_len) ? expf(s_acc[ni][2] * p.scale - lse1) * (dp_acc[ni][2] - del1) * p.scale : 0.0f;
            float ds11 = (qi1 < p.q_len && kj1 < p.k_len) ? expf(s_acc[ni][3] * p.scale - lse1) * (dp_acc[ni][3] - del1) * p.scale : 0.0f;
            sDS[r0 * K_PAD + c0] = tensa_f32_to_tc_smem(ds00);
            sDS[r0 * K_PAD + c0 + 1u] = tensa_f32_to_tc_smem(ds01);
            sDS[r1 * K_PAD + c0] = tensa_f32_to_tc_smem(ds10);
            sDS[r1 * K_PAD + c0 + 1u] = tensa_f32_to_tc_smem(ds11);
        }
#endif
        __syncthreads();

        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            uint d_half_off = half_idx * 128u;
            if (d_half_off >= d_chunk) break;
            for (uint idx = tid; idx < BK * 128u; idx += 128u) {
                uint lk = idx >> 7;
                uint ld = idx & 127u;
                uint kj = k0 + lk;
                uint gd = d_start + d_half_off + ld;
                sK_T[ld * K_PAD + lk] = (kj < p.k_len && gd < hd)
                    ? tensa_f32_to_tc_smem(__ldg(k + kv_batch + static_cast<ulong>(kj) * inner_dim + gd))
                    : 0u;
            }
            __syncthreads();

            if (wn_d == d_half_off) {
#if __CUDA_ARCH__ < 800
                float dq_k[16][4];
#pragma unroll
                for (int nt = 0; nt < 16; ++nt)
#pragma unroll
                    for (int rr = 0; rr < 4; ++rr)
                        dq_k[nt][rr] = 0.0f;
#endif
#pragma unroll
                for (uint kk = 0u; kk < BK; kk += 16u) {
                    uint c0 = kk + tid4 * 2u;
                    uint c1 = c0 + 8u;
                    const ushort* ap0 = sDS + (wm_s + gid) * K_PAD;
                    const ushort* ap1 = sDS + (wm_s + gid + 8u) * K_PAD;
                    uint af[4] = {
                        tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                        tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                        tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                        tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                    };
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        const ushort* bp = sK_T + (static_cast<uint>(nt) * 8u + gid) * K_PAD;
                        uint bf[2] = {
                            tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                            tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                        };
#if __CUDA_ARCH__ < 800
                        tensa_mma_m16n8k16_tc(dq_k[nt], af, bf, dq_k[nt]);
#else
                        tensa_mma_m16n8k16_tc(dq_acc[nt], af, bf, dq_acc[nt]);
#endif
                    }
                }
#if __CUDA_ARCH__ < 800
#pragma unroll
                for (int nt = 0; nt < 16; ++nt)
#pragma unroll
                    for (int rr = 0; rr < 4; ++rr)
                        dq_acc[nt][rr] = fmaf(dq_k[nt][rr], inv_sc_ds, dq_acc[nt][rr]);
#endif
            }
            __syncthreads();
        }
    }

    const uint gr0 = q_start + wm_s + gid;
    const uint gr1 = gr0 + 8u;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const uint gd0 = d_start + wn_d + static_cast<uint>(nt) * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < p.q_len) {
            float* dst = dq + q_batch + static_cast<ulong>(gr0) * inner_dim;
            if (gd0 < hd) dst[gd0] = dq_acc[nt][0];
            if (gd1 < hd) dst[gd1] = dq_acc[nt][1];
        }
        if (gr1 < p.q_len) {
            float* dst = dq + q_batch + static_cast<ulong>(gr1) * inner_dim;
            if (gd0 < hd) dst[gd0] = dq_acc[nt][2];
            if (gd1 < hd) dst[gd1] = dq_acc[nt][3];
        }
    }
}

/// SM75+ Tensor Core FA2 SDPA backward pass 2: atomic-free FP32 `dK` and `dV`.
/// Grid: `(ceil(head_dim / 256), ceil(k_len / 16), batch * num_heads)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 2) mha_sdpa_bwd_dkv_nax_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const float* dout,
    const float* lse,
    const float* delta,
    float* dk,
    float* dv,
    MhaSdpaBwdParams p
) {
    constexpr uint BK = 16u;
    constexpr uint BQ = 32u;
    constexpr uint D_STEP = 64u;
    constexpr uint D_PAD = 68u;
    constexpr uint Q_PAD = 36u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint d_start = tgid.x * 256u;
    const uint k_start = tgid.y * BK;
    const uint bh = tgid.z;
    if (d_start >= p.head_dim || k_start >= p.k_len || bh >= p.batch * p.num_heads) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    const uint b = bh / p.num_heads;
    const uint h = bh % p.num_heads;
    const uint hd = p.head_dim;
    const uint d_chunk = min(256u, hd - d_start);
    const ulong inner_dim = static_cast<ulong>(p.num_heads) * hd;
    const ulong q_batch = static_cast<ulong>(b) * p.q_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong kv_batch = static_cast<ulong>(b) * p.k_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong stat_base = static_cast<ulong>(bh) * p.q_len;

    __shared__ ushort sKV[BK * D_PAD];
    __shared__ ushort sQ[BQ * D_PAD];
    __shared__ ushort sB_T[256 * Q_PAD];
    __shared__ ushort sP_T[BK * Q_PAD];
    __shared__ ushort sDS_T[BK * Q_PAD];
#if __CUDA_ARCH__ < 800
    __shared__ float sWMax[4];
#endif

    float dk_acc[8][4];
    float dv_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            dk_acc[nt][r] = 0.0f;
            dv_acc[nt][r] = 0.0f;
        }

    const uint q_warp_off = warp_id * 8u;
    const uint w_d0 = warp_id * 64u;

    for (uint q0 = 0u; q0 < p.q_len; q0 += BQ) {
        float st_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dpt_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint dd = 0u; dd < hd; dd += D_STEP) {
            for (uint idx = tid; idx < BK * D_STEP; idx += 128u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                uint kj = k_start + r;
                sKV[r * D_PAD + c] = (kj < p.k_len && dd + c < hd)
                    ? tensa_f32_to_tc_smem(__ldg(k + kv_batch + static_cast<ulong>(kj) * inner_dim + dd + c))
                    : 0u;
            }
            for (uint idx = tid; idx < BQ * D_STEP; idx += 128u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                uint qi = q0 + r;
                sQ[r * D_PAD + c] = (qi < p.q_len && dd + c < hd)
                    ? tensa_f32_to_tc_smem(__ldg(q + q_batch + static_cast<ulong>(qi) * inner_dim + dd + c))
                    : 0u;
            }
            __syncthreads();

#pragma unroll
            for (uint kk = 0u; kk < D_STEP; kk += 16u) {
                uint c0 = kk + tid4 * 2u;
                uint c1 = c0 + 8u;
                const ushort* ap0 = sKV + gid * D_PAD;
                const ushort* ap1 = sKV + (gid + 8u) * D_PAD;
                uint af[4] = {
                    tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                    tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                    tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                    tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                };
                const ushort* bp = sQ + (q_warp_off + gid) * D_PAD;
                uint bf[2] = {
                    tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                    tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                };
                tensa_mma_m16n8k16_tc(st_acc, af, bf, st_acc);
            }
            __syncthreads();

            for (uint idx = tid; idx < BK * D_STEP; idx += 128u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                uint kj = k_start + r;
                sKV[r * D_PAD + c] = (kj < p.k_len && dd + c < hd)
                    ? tensa_f32_to_tc_smem(__ldg(v + kv_batch + static_cast<ulong>(kj) * inner_dim + dd + c))
                    : 0u;
            }
            for (uint idx = tid; idx < BQ * D_STEP; idx += 128u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                uint qi = q0 + r;
                sQ[r * D_PAD + c] = (qi < p.q_len && dd + c < hd)
                    ? tensa_f32_to_tc_smem(__ldg(dout + q_batch + static_cast<ulong>(qi) * inner_dim + dd + c))
                    : 0u;
            }
            __syncthreads();

#pragma unroll
            for (uint kk = 0u; kk < D_STEP; kk += 16u) {
                uint c0 = kk + tid4 * 2u;
                uint c1 = c0 + 8u;
                const ushort* ap0 = sKV + gid * D_PAD;
                const ushort* ap1 = sKV + (gid + 8u) * D_PAD;
                uint af[4] = {
                    tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                    tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                    tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                    tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                };
                const ushort* bp = sQ + (q_warp_off + gid) * D_PAD;
                uint bf[2] = {
                    tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                    tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                };
                tensa_mma_m16n8k16_tc(dpt_acc, af, bf, dpt_acc);
            }
            __syncthreads();
        }

        const uint kr0 = gid;
        const uint kr1 = gid + 8u;
        const uint kj0 = k_start + kr0;
        const uint kj1 = k_start + kr1;
        const uint qc0 = q_warp_off + tid4 * 2u;
        const uint qc1 = qc0 + 1u;
        const uint qi0 = q0 + qc0;
        const uint qi1 = q0 + qc1;
        float lse_q0 = (qi0 < p.q_len) ? __ldg(lse + stat_base + qi0) : 0.0f;
        float del_q0 = (qi0 < p.q_len) ? __ldg(delta + stat_base + qi0) : 0.0f;
        float lse_q1 = (qi1 < p.q_len) ? __ldg(lse + stat_base + qi1) : 0.0f;
        float del_q1 = (qi1 < p.q_len) ? __ldg(delta + stat_base + qi1) : 0.0f;

        float p00 = (kj0 < p.k_len && qi0 < p.q_len) ? expf(st_acc[0] * p.scale - lse_q0) : 0.0f;
        float p01 = (kj0 < p.k_len && qi1 < p.q_len) ? expf(st_acc[1] * p.scale - lse_q1) : 0.0f;
        float p10 = (kj1 < p.k_len && qi0 < p.q_len) ? expf(st_acc[2] * p.scale - lse_q0) : 0.0f;
        float p11 = (kj1 < p.k_len && qi1 < p.q_len) ? expf(st_acc[3] * p.scale - lse_q1) : 0.0f;

        float ds00 = p00 * (dpt_acc[0] - del_q0) * p.scale;
        float ds01 = p01 * (dpt_acc[1] - del_q1) * p.scale;
        float ds10 = p10 * (dpt_acc[2] - del_q0) * p.scale;
        float ds11 = p11 * (dpt_acc[3] - del_q1) * p.scale;

        sP_T[kr0 * Q_PAD + qc0] = tensa_f32_to_tc_smem(p00);
        sP_T[kr0 * Q_PAD + qc1] = tensa_f32_to_tc_smem(p01);
        sP_T[kr1 * Q_PAD + qc0] = tensa_f32_to_tc_smem(p10);
        sP_T[kr1 * Q_PAD + qc1] = tensa_f32_to_tc_smem(p11);
#if __CUDA_ARCH__ < 800
        float ds_lmax = fmaxf(fmaxf(fabsf(ds00), fabsf(ds01)), fmaxf(fabsf(ds10), fabsf(ds11)));
        float ds_bmax = tensa_sm75_block_max4(ds_lmax, warp_id, lane, sWMax);
        float sc_ds, inv_sc_ds;
        tensa_sm75_pow2_scale(ds_bmax, sc_ds, inv_sc_ds);
        sDS_T[kr0 * Q_PAD + qc0] = tensa_f32_to_tc_smem(ds00 * sc_ds);
        sDS_T[kr0 * Q_PAD + qc1] = tensa_f32_to_tc_smem(ds01 * sc_ds);
        sDS_T[kr1 * Q_PAD + qc0] = tensa_f32_to_tc_smem(ds10 * sc_ds);
        sDS_T[kr1 * Q_PAD + qc1] = tensa_f32_to_tc_smem(ds11 * sc_ds);
#else
        sDS_T[kr0 * Q_PAD + qc0] = tensa_f32_to_tc_smem(ds00);
        sDS_T[kr0 * Q_PAD + qc1] = tensa_f32_to_tc_smem(ds01);
        sDS_T[kr1 * Q_PAD + qc0] = tensa_f32_to_tc_smem(ds10);
        sDS_T[kr1 * Q_PAD + qc1] = tensa_f32_to_tc_smem(ds11);
#endif
        __syncthreads();

        for (uint idx = tid; idx < BQ * d_chunk; idx += 128u) {
            uint lq = idx / d_chunk;
            uint ld = idx % d_chunk;
            uint qi = q0 + lq;
            sB_T[ld * Q_PAD + lq] = (qi < p.q_len)
                ? tensa_f32_to_tc_smem(__ldg(dout + q_batch + static_cast<ulong>(qi) * inner_dim + d_start + ld))
                : 0u;
        }
        __syncthreads();

        if (w_d0 < d_chunk) {
#pragma unroll
            for (uint kk = 0u; kk < BQ; kk += 16u) {
                uint c0 = kk + tid4 * 2u;
                uint c1 = c0 + 8u;
                const ushort* ap0 = sP_T + gid * Q_PAD;
                const ushort* ap1 = sP_T + (gid + 8u) * Q_PAD;
                uint af[4] = {
                    tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                    tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                    tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                    tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                };
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint ld = w_d0 + static_cast<uint>(nt) * 8u + gid;
                    const ushort* bp = sB_T + min(ld, d_chunk - 1u) * Q_PAD;
                    uint bf[2] = {
                        tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                        tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                    };
                    tensa_mma_m16n8k16_tc(dv_acc[nt], af, bf, dv_acc[nt]);
                }
            }
        }
        __syncthreads();

        for (uint idx = tid; idx < BQ * d_chunk; idx += 128u) {
            uint lq = idx / d_chunk;
            uint ld = idx % d_chunk;
            uint qi = q0 + lq;
            sB_T[ld * Q_PAD + lq] = (qi < p.q_len)
                ? tensa_f32_to_tc_smem(__ldg(q + q_batch + static_cast<ulong>(qi) * inner_dim + d_start + ld))
                : 0u;
        }
        __syncthreads();

        if (w_d0 < d_chunk) {
#if __CUDA_ARCH__ < 800
            float dk_q[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                for (int rr = 0; rr < 4; ++rr)
                    dk_q[nt][rr] = 0.0f;
#endif
#pragma unroll
            for (uint kk = 0u; kk < BQ; kk += 16u) {
                uint c0 = kk + tid4 * 2u;
                uint c1 = c0 + 8u;
                const ushort* ap0 = sDS_T + gid * Q_PAD;
                const ushort* ap1 = sDS_T + (gid + 8u) * Q_PAD;
                uint af[4] = {
                    tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                    tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                    tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                    tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                };
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint ld = w_d0 + static_cast<uint>(nt) * 8u + gid;
                    const ushort* bp = sB_T + min(ld, d_chunk - 1u) * Q_PAD;
                    uint bf[2] = {
                        tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                        tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                    };
#if __CUDA_ARCH__ < 800
                    tensa_mma_m16n8k16_tc(dk_q[nt], af, bf, dk_q[nt]);
#else
                    tensa_mma_m16n8k16_tc(dk_acc[nt], af, bf, dk_acc[nt]);
#endif
                }
            }
#if __CUDA_ARCH__ < 800
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                for (int rr = 0; rr < 4; ++rr)
                    dk_acc[nt][rr] = fmaf(dk_q[nt][rr], inv_sc_ds, dk_acc[nt][rr]);
#endif
        }
        __syncthreads();
    }

    if (w_d0 < d_chunk) {
        const uint gr0 = k_start + gid;
        const uint gr1 = gr0 + 8u;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const uint gd0 = d_start + w_d0 + static_cast<uint>(nt) * 8u + tid4 * 2u;
            const uint gd1 = gd0 + 1u;
            if (gr0 < p.k_len) {
                ulong row_off = kv_batch + static_cast<ulong>(gr0) * inner_dim;
                if (gd0 < hd) { dk[row_off + gd0] = dk_acc[nt][0]; dv[row_off + gd0] = dv_acc[nt][0]; }
                if (gd1 < hd) { dk[row_off + gd1] = dk_acc[nt][1]; dv[row_off + gd1] = dv_acc[nt][1]; }
            }
            if (gr1 < p.k_len) {
                ulong row_off = kv_batch + static_cast<ulong>(gr1) * inner_dim;
                if (gd0 < hd) { dk[row_off + gd0] = dk_acc[nt][2]; dv[row_off + gd0] = dv_acc[nt][2]; }
                if (gd1 < hd) { dk[row_off + gd1] = dk_acc[nt][3]; dv[row_off + gd1] = dv_acc[nt][3]; }
            }
        }
    }
}
#endif

// ============================================================================
// A100/H100 Coalesced SMEM-Tiled Col2Im (3x3 s=1) & Register-Resident FA2 Bwd
// ============================================================================

/// Atomic-free 100%-coalesced 4-row SMEM gather-transpose `col2im` for `kh == 3, kw == 3, sh == 1,
/// sw == 1` (arbitrary `ph, pw`). Processes 4 output rows `ih..ih+3` per block so each `d_col` row
/// is read 1.5x instead of 3.0x from HBM3 (2x bandwidth reduction).
/// Grid: `(ceil(w_in / 32), ceil(c_in / 16), batch * ceil(h_in / 4))`, Block: `(256, 1, 1)`.
TENSA_KERNEL_BOUNDS(256, 4) col2im_nchw_3x3_s1_tiled_f32(
    TENSA_GRID_PARAM,
    const float* d_col,
    float* d_x,
    Col2ImParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint iw_base = tgid.x * 32u;
    const uint c_base = tgid.y * 16u;
    const uint h_tiles = (p.h_in + 3u) >> 2;
    const uint bh_tile = tgid.z;
    if (bh_tile >= p.batch * h_tiles || iw_base >= p.w_in || c_base >= p.c_in) return;

    const uint b = bh_tile / h_tiles;
    const uint ih_base = (bh_tile - b * h_tiles) << 2;
    const uint ih_valid = min(4u, p.h_in - ih_base);
    const uint c_valid = min(16u, p.c_in - c_base);
    const uint k_span = c_valid * 9u;
    const ulong k_dim = static_cast<ulong>(p.c_in) * 9ull;

    const uint tid = threadIdx.x;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint d_iw = lane;
    const uint d_c0 = warp_id;
    const uint d_c1 = warp_id + 8u;

    __shared__ float sRow[34][145];
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    const int ow_min = static_cast<int>(iw_base + p.pw) - 2;
    const int oh_min = static_cast<int>(ih_base + p.ph) - 2;
    const bool vec4_load = (k_span == 144u)
        && ((k_dim & 3ull) == 0ull)
        && ((reinterpret_cast<size_t>(d_col) & 15u) == 0u);

    // 4 output rows touch at most 6 consecutive `oh` rows (`oh_min .. oh_min + 5`).
    const uint oh_count = ih_valid + 2u;
    for (uint oh_s = 0u; oh_s < oh_count; ++oh_s) {
        const int oh_i = oh_min + static_cast<int>(oh_s);
        if (oh_i < 0 || oh_i >= static_cast<int>(p.h_out)) continue;
        const ulong row_h_base = (static_cast<ulong>(b) * p.h_out + static_cast<uint>(oh_i)) * p.w_out;

        if (vec4_load) {
            for (uint ow_s = warp_id; ow_s < 34u; ow_s += 8u) {
                const int ow_i = ow_min + static_cast<int>(ow_s);
                const bool ow_ok = (ow_i >= 0 && ow_i < static_cast<int>(p.w_out));
                const float4* src4 = ow_ok
                    ? reinterpret_cast<const float4*>(
                        d_col + (row_h_base + static_cast<uint>(ow_i)) * k_dim
                            + static_cast<ulong>(c_base) * 9ull)
                    : nullptr;
                float* dst_row = sRow[ow_s];
                for (uint q = lane; q < 36u; q += 32u) {
                    const float4 v = ow_ok ? __ldg(src4 + q) : make_float4(0.f, 0.f, 0.f, 0.f);
                    const uint kk = q * 4u;
                    dst_row[kk] = v.x;
                    dst_row[kk + 1u] = v.y;
                    dst_row[kk + 2u] = v.z;
                    dst_row[kk + 3u] = v.w;
                }
            }
        } else {
            for (uint ow_s = warp_id; ow_s < 34u; ow_s += 8u) {
                const int ow_i = ow_min + static_cast<int>(ow_s);
                const bool ow_ok = (ow_i >= 0 && ow_i < static_cast<int>(p.w_out));
                const ulong row_off = ow_ok
                    ? (row_h_base + static_cast<uint>(ow_i)) * k_dim + static_cast<ulong>(c_base) * 9ull
                    : 0ull;
                for (uint kk = lane; kk < k_span; kk += 32u) {
                    sRow[ow_s][kk] = ow_ok ? __ldg(d_col + row_off + kk) : 0.0f;
                }
            }
        }
        __syncthreads();

        if (iw_base + d_iw < p.w_in) {
            const uint s0 = d_iw + 2u;
            const uint s1 = d_iw + 1u;
            const uint s2 = d_iw;
#pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                // `ih = ih_base + r`, `ky = (ih + ph) - oh = r + 2 - oh_s`.
                const int ky_i = static_cast<int>(r) + 2 - static_cast<int>(oh_s);
                if (r < ih_valid && ky_i >= 0 && ky_i < 3) {
                    const uint ky = static_cast<uint>(ky_i);
                    if (d_c0 < c_valid) {
                        const uint k0 = d_c0 * 9u + ky * 3u;
                        acc0[r] += sRow[s0][k0] + sRow[s1][k0 + 1u] + sRow[s2][k0 + 2u];
                    }
                    if (d_c1 < c_valid) {
                        const uint k1 = d_c1 * 9u + ky * 3u;
                        acc1[r] += sRow[s0][k1] + sRow[s1][k1 + 1u] + sRow[s2][k1 + 2u];
                    }
                }
            }
        }
        __syncthreads();
    }

    const uint iw = iw_base + d_iw;
    if (iw < p.w_in) {
        const ulong b_off = static_cast<ulong>(b) * p.c_in;
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (r >= ih_valid) continue;
            const uint ih = ih_base + r;
            if (d_c0 < c_valid) {
                const ulong out0 = ((b_off + c_base + d_c0) * p.h_in + ih) * p.w_in + iw;
                d_x[out0] = (p.beta == 0.0f) ? acc0[r] : fmaf(p.beta, d_x[out0], acc0[r]);
            }
            if (d_c1 < c_valid) {
                const ulong out1 = ((b_off + c_base + d_c1) * p.h_in + ih) * p.w_in + iw;
                d_x[out1] = (p.beta == 0.0f) ? acc1[r] : fmaf(p.beta, d_x[out1], acc1[r]);
            }
        }
    }
}

/// Spatial-coalesced 3x3 `DeformConv2d` input gradient scatter (CUDA fast path).
/// Each block handles `32` contiguous spatial positions (`tx`) x `8` channels (`ty`):
/// - Loads all 18 offsets ONCE into SMEM (8x fewer offset loads, 100% coalesced)
/// - Coalesced load of `d_col[row, c_base*9 .. +72]` through 9 KiB SMEM
/// - Each warp (`ty = fixed channel c`) executes `atomicAdd` across 32 adjacent pixels in the SAME
///   channel plane -> L2-coalesced cache lines with near-zero intra-warp serialization!
/// Grid: `(ceil(hw / 32), ceil(c_in / 8), batch)`, Block: `(32, 8, 1)`.
TENSA_KERNEL_BOUNDS(256, 4) deform_col2im_3x3_dx_tiled_f32(
    TENSA_GRID_PARAM,
    const float* offset,
    const float* d_col,
    float* d_x,
    DeformCol2ImParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint hw = p.h * p.w;
    const uint pos_base = tgid.x * 32u;
    const uint c_base = tgid.y * 8u;
    const uint b = tgid.z;
    if (b >= p.batch || pos_base >= hw || c_base >= p.c_in) return;

    const uint tx = threadIdx.x;
    const uint ty = threadIdx.y;
    const uint tid = ty * 32u + tx;
    const uint pos = pos_base + tx;
    const bool pos_ok = (pos < hw);
    const uint c_valid = min(8u, p.c_in - c_base);
    const uint pos_valid = min(32u, hw - pos_base);
    const uint k_span = c_valid * 9u;
    const ulong k_dim = static_cast<ulong>(p.c_in) * 9ull;

    // 18 offsets x 32 spatial positions = 2,304 B SMEM.
    __shared__ float sOff[18][32];
    const ulong off_b = static_cast<ulong>(b) * 18ull * hw;
    for (uint ch = ty; ch < 18u; ch += 8u) {
        sOff[ch][tx] = pos_ok ? __ldg(offset + off_b + static_cast<ulong>(ch) * hw + pos) : 0.0f;
    }

    // Coalesced load of `d_col` rows into 32 x 73 SMEM (9,344 B).
    __shared__ float sDC[32][73];
    const ulong row_b = static_cast<ulong>(b) * hw + pos_base;
    const ulong k_base = static_cast<ulong>(c_base) * 9ull;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    for (uint dp = warp_id; dp < pos_valid; dp += 8u) {
        const float* src = d_col + (row_b + dp) * k_dim + k_base;
        for (uint kk = lane; kk < k_span; kk += 32u) {
            sDC[dp][kk] = __ldg(src + kk);
        }
    }
    __syncthreads();

    if (ty >= c_valid || !pos_ok) return;
    const uint oh = pos / p.w;
    const uint ow = pos - oh * p.w;
    float* dx_plane = d_x + (static_cast<ulong>(b) * p.c_in + (c_base + ty)) * hw;
    const uint col_off = ty * 9u;

#pragma unroll
    for (uint k9 = 0u; k9 < 9u; ++k9) {
        const float dc = sDC[tx][col_off + k9];
        if (dc == 0.0f) continue;
        const uint ky = k9 / 3u;
        const uint kx = k9 - ky * 3u;
        const float fy = static_cast<float>(static_cast<int>(oh + ky) - 1) + sOff[2u * k9][tx];
        const float fx = static_cast<float>(static_cast<int>(ow + kx) - 1) + sOff[2u * k9 + 1u][tx];
        if (fy <= -1.0f || fy >= static_cast<float>(p.h) || fx <= -1.0f || fx >= static_cast<float>(p.w)) {
            continue;
        }
        const int y0 = static_cast<int>(floorf(fy));
        const int x0 = static_cast<int>(floorf(fx));
        const int y1 = y0 + 1;
        const int x1 = x0 + 1;
        const float ly = fy - static_cast<float>(y0);
        const float lx = fx - static_cast<float>(x0);
        const float hy = 1.0f - ly;
        const float hx = 1.0f - lx;

        const float w00 = hy * hx;
        const float w01 = hy * lx;
        const float w10 = ly * hx;
        const float w11 = ly * lx;
        if (y0 >= 0 && x0 >= 0 && w00 != 0.0f) atomicAdd(dx_plane + static_cast<ulong>(y0) * p.w + x0, dc * w00);
        if (y0 >= 0 && x1 < static_cast<int>(p.w) && w01 != 0.0f) atomicAdd(dx_plane + static_cast<ulong>(y0) * p.w + x1, dc * w01);
        if (y1 < static_cast<int>(p.h) && x0 >= 0 && w10 != 0.0f) atomicAdd(dx_plane + static_cast<ulong>(y1) * p.w + x0, dc * w10);
        if (y1 < static_cast<int>(p.h) && x1 < static_cast<int>(p.w) && w11 != 0.0f) atomicAdd(dx_plane + static_cast<ulong>(y1) * p.w + x1, dc * w11);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
/// SM80+ register-resident 64x64 FA2 backward Pass 1: computes `delta` (and `lse` when
/// `HAS_LSE == false`) + `dQ` (`head_dim <= MAX_D`, `MAX_D in {32, 64, 128}`).
/// - `float4` vectorized global loads + `cvt.rn.bf16x2.f32`
/// - Row-major `sK` + `sV` (NO `sK_T`, only 2 barriers per K-tile) + `ldmatrix.x2` / `ldmatrix.x2.trans`
/// - Base-2 SFU `__exp2f`
/// - When `HAS_LSE == true`, skips Pass 1 completely (-33% compute!).
/// Grid: `(1, ceil(q_len / 64), batch * num_heads)`, Block: `(128, 1, 1)`.
template <uint MAX_D, bool HAS_LSE>
__device__ __forceinline__ void mha_sdpa_bwd_dq_reg_impl(
    const float* q,
    const float* k,
    const float* v,
    const float* out,
    const float* dout,
    float* dq,
    float* lse,
    float* delta,
    MhaSdpaBwdParams p,
    uint3 tgid
) {
    constexpr uint BQ = 64u;
    constexpr uint BK = 64u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;

    const uint q_start = tgid.y * BQ;
    const uint bh = tgid.z;
    if (q_start >= p.q_len || bh >= p.batch * p.num_heads) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;

    const uint b = bh / p.num_heads;
    const uint h = bh % p.num_heads;
    const uint hd = p.head_dim;
    const ulong inner_dim = static_cast<ulong>(p.num_heads) * hd;
    const ulong q_batch = static_cast<ulong>(b) * p.q_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong kv_batch = static_cast<ulong>(b) * p.k_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong stat_b = static_cast<ulong>(bh) * p.q_len;
    const float scale_log2e = p.scale * LOG2E;

    const uint wq_base = q_start + warp_id * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;

    uint q_frag[K_D_STEPS][4];
    uint do_frag[K_D_STEPS][4];
    float del0 = 0.0f;
    float del1 = 0.0f;

    auto load_row_pair = [&](uint gr, uint d, float& d_acc, uint& q_out, uint& do_out) {
        if (gr < p.q_len) {
            const float* qr = q + q_batch + static_cast<ulong>(gr) * inner_dim;
            const float* orow = out + q_batch + static_cast<ulong>(gr) * inner_dim;
            const float* dor = dout + q_batch + static_cast<ulong>(gr) * inner_dim;
            const float q0 = (d < hd) ? __ldg(qr + d) : 0.0f;
            const float q1 = (d + 1u < hd) ? __ldg(qr + d + 1u) : 0.0f;
            const float do0 = (d < hd) ? __ldg(dor + d) : 0.0f;
            const float do1 = (d + 1u < hd) ? __ldg(dor + d + 1u) : 0.0f;
            if (d < hd) d_acc = fmaf(do0, __ldg(orow + d), d_acc);
            if (d + 1u < hd) d_acc = fmaf(do1, __ldg(orow + d + 1u), d_acc);
            q_out = tensa_f32x2_to_bf16x2(q0, q1);
            do_out = tensa_f32x2_to_bf16x2(do0, do1);
        } else {
            q_out = 0u;
            do_out = 0u;
        }
    };

#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        load_row_pair(gr0, d0, del0, q_frag[dk][0], do_frag[dk][0]);
        load_row_pair(gr1, d0, del1, q_frag[dk][1], do_frag[dk][1]);
        load_row_pair(gr0, d1, del0, q_frag[dk][2], do_frag[dk][2]);
        load_row_pair(gr1, d1, del1, q_frag[dk][3], do_frag[dk][3]);
    }
    del0 += __shfl_xor_sync(TENSA_FULL_MASK, del0, 1);
    del0 += __shfl_xor_sync(TENSA_FULL_MASK, del0, 2);
    del1 += __shfl_xor_sync(TENSA_FULL_MASK, del1, 1);
    del1 += __shfl_xor_sync(TENSA_FULL_MASK, del1, 2);

    if (tid4 == 0u) {
        if (gr0 < p.q_len) delta[stat_b + gr0] = del0;
        if (gr1 < p.q_len) delta[stat_b + gr1] = del1;
    }

    __shared__ __align__(16) ushort sK[BK * D_PAD];
    __shared__ __align__(16) ushort sV[BK * D_PAD];

    const bool vec4_kv = ((hd & 3u) == 0u)
        && ((inner_dim & 3ull) == 0ull)
        && ((reinterpret_cast<size_t>(k + kv_batch) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(v + kv_batch) & 15u) == 0u);
    const uint d4_max = MAX_D >> 2;
    const uint hd4 = hd >> 2;

    float lse0_log2;
    float lse1_log2;
    if constexpr (HAS_LSE) {
        const float lse0 = (gr0 < p.q_len) ? __ldg(lse + stat_b + gr0) : 0.0f;
        const float lse1 = (gr1 < p.q_len) ? __ldg(lse + stat_b + gr1) : 0.0f;
        lse0_log2 = lse0 * LOG2E;
        lse1_log2 = lse1 * LOG2E;
    } else {
        float m0 = -INFINITY, m1 = -INFINITY;
        float l0 = 0.0f, l1 = 0.0f;
        for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
            if (vec4_kv) {
                for (uint idx = tid; idx < BK * d4_max; idx += 128u) {
                    const uint lk = idx / d4_max;
                    const uint ld4 = idx - lk * d4_max;
                    const uint gk = k0 + lk;
                    uint2 kp = make_uint2(0u, 0u);
                    if (gk < p.k_len && ld4 < hd4) {
                        const ulong off = kv_batch + static_cast<ulong>(gk) * inner_dim + (ld4 << 2);
                        const float4 kv = __ldg(reinterpret_cast<const float4*>(k + off));
                        kp.x = tensa_f32x2_to_bf16x2(kv.x, kv.y);
                        kp.y = tensa_f32x2_to_bf16x2(kv.z, kv.w);
                    }
                    *reinterpret_cast<uint2*>(sK + lk * D_PAD + (ld4 << 2)) = kp;
                }
            } else {
                for (uint idx = tid; idx < BK * MAX_D; idx += 128u) {
                    const uint lk = idx / MAX_D;
                    const uint ld = idx - lk * MAX_D;
                    const uint gk = k0 + lk;
                    sK[lk * D_PAD + ld] = (gk < p.k_len && ld < hd)
                        ? f32_to_bf16(__ldg(k + kv_batch + static_cast<ulong>(gk) * inner_dim + ld))
                        : 0u;
                }
            }
            __syncthreads();

            float s_acc[8][4];
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
            }
#pragma unroll
            for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
                const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    uint bf[2];
                    tensa_ldmatrix_x2(bf, sK + (static_cast<uint>(ni) * 8u + ldm_r8) * D_PAD + k_col);
                    tensa_mma_m16n8k16_bf16(s_acc[ni], q_frag[dk], bf, s_acc[ni]);
                }
            }
            float m0_b = -INFINITY, m1_b = -INFINITY;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const uint c0 = static_cast<uint>(ni) * 8u + tid4 * 2u;
                const uint c1 = c0 + 1u;
                const bool ok0 = (k0 + c0 < p.k_len);
                const bool ok1 = (k0 + c1 < p.k_len);
                s_acc[ni][0] = ok0 ? (s_acc[ni][0] * scale_log2e) : -INFINITY;
                s_acc[ni][1] = ok1 ? (s_acc[ni][1] * scale_log2e) : -INFINITY;
                s_acc[ni][2] = ok0 ? (s_acc[ni][2] * scale_log2e) : -INFINITY;
                s_acc[ni][3] = ok1 ? (s_acc[ni][3] * scale_log2e) : -INFINITY;
                m0_b = fmaxf(m0_b, fmaxf(s_acc[ni][0], s_acc[ni][1]));
                m1_b = fmaxf(m1_b, fmaxf(s_acc[ni][2], s_acc[ni][3]));
            }
            m0_b = fmaxf(m0_b, __shfl_xor_sync(TENSA_FULL_MASK, m0_b, 1));
            m0_b = fmaxf(m0_b, __shfl_xor_sync(TENSA_FULL_MASK, m0_b, 2));
            m1_b = fmaxf(m1_b, __shfl_xor_sync(TENSA_FULL_MASK, m1_b, 1));
            m1_b = fmaxf(m1_b, __shfl_xor_sync(TENSA_FULL_MASK, m1_b, 2));

            const float m0_n = fmaxf(m0, m0_b);
            const float m1_n = fmaxf(m1, m1_b);
            const float a0 = (m0 > -INFINITY && m0_n > -INFINITY) ? tensa_exp2f(m0 - m0_n) : 0.0f;
            const float a1 = (m1 > -INFINITY && m1_n > -INFINITY) ? tensa_exp2f(m1 - m1_n) : 0.0f;
            float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                if (m0_n > -INFINITY) {
                    if (s_acc[ni][0] > -INFINITY) sum0 += tensa_exp2f(s_acc[ni][0] - m0_n);
                    if (s_acc[ni][1] > -INFINITY) sum0 += tensa_exp2f(s_acc[ni][1] - m0_n);
                }
                if (m1_n > -INFINITY) {
                    if (s_acc[ni][2] > -INFINITY) sum1 += tensa_exp2f(s_acc[ni][2] - m1_n);
                    if (s_acc[ni][3] > -INFINITY) sum1 += tensa_exp2f(s_acc[ni][3] - m1_n);
                }
            }
            sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 1);
            sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 2);
            sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 1);
            sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 2);
            m0 = m0_n; m1 = m1_n;
            l0 = fmaf(l0, a0, sum0);
            l1 = fmaf(l1, a1, sum1);
            __syncthreads();
        }
        const float lse0 = (l0 > 0.0f) ? (m0 * LN2 + logf(l0)) : -INFINITY;
        const float lse1 = (l1 > 0.0f) ? (m1 * LN2 + logf(l1)) : -INFINITY;
        if (tid4 == 0u) {
            if (gr0 < p.q_len) lse[stat_b + gr0] = lse0;
            if (gr1 < p.q_len) lse[stat_b + gr1] = lse1;
        }
        lse0_log2 = lse0 * LOG2E;
        lse1_log2 = lse1 * LOG2E;
    }

    // Pass 2: compute dQ += dS @ K with BOTH sK and sV live in SMEM (only 2 barriers/K-tile!).
    float dq_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        dq_acc[nt][0] = 0.0f; dq_acc[nt][1] = 0.0f; dq_acc[nt][2] = 0.0f; dq_acc[nt][3] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        if (vec4_kv) {
            for (uint idx = tid; idx < BK * d4_max; idx += 128u) {
                const uint lk = idx / d4_max;
                const uint ld4 = idx - lk * d4_max;
                const uint gk = k0 + lk;
                uint2 kp = make_uint2(0u, 0u);
                uint2 vp = make_uint2(0u, 0u);
                if (gk < p.k_len && ld4 < hd4) {
                    const ulong off = kv_batch + static_cast<ulong>(gk) * inner_dim + (ld4 << 2);
                    const float4 kv = __ldg(reinterpret_cast<const float4*>(k + off));
                    const float4 vv = __ldg(reinterpret_cast<const float4*>(v + off));
                    kp.x = tensa_f32x2_to_bf16x2(kv.x, kv.y);
                    kp.y = tensa_f32x2_to_bf16x2(kv.z, kv.w);
                    vp.x = tensa_f32x2_to_bf16x2(vv.x, vv.y);
                    vp.y = tensa_f32x2_to_bf16x2(vv.z, vv.w);
                }
                const uint soff = lk * D_PAD + (ld4 << 2);
                *reinterpret_cast<uint2*>(sK + soff) = kp;
                *reinterpret_cast<uint2*>(sV + soff) = vp;
            }
        } else {
            for (uint idx = tid; idx < BK * MAX_D; idx += 128u) {
                const uint lk = idx / MAX_D;
                const uint ld = idx - lk * MAX_D;
                const uint gk = k0 + lk;
                const bool valid = (gk < p.k_len && ld < hd);
                const ulong off = kv_batch + static_cast<ulong>(gk) * inner_dim + ld;
                sK[lk * D_PAD + ld] = valid ? f32_to_bf16(__ldg(k + off)) : 0u;
                sV[lk * D_PAD + ld] = valid ? f32_to_bf16(__ldg(v + off)) : 0u;
            }
        }
        __syncthreads();

        float s_acc[8][4];
        float dp_acc[8][4];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
            dp_acc[ni][0] = 0.0f; dp_acc[ni][1] = 0.0f; dp_acc[ni][2] = 0.0f; dp_acc[ni][3] = 0.0f;
        }
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const uint r_off = (static_cast<uint>(ni) * 8u + ldm_r8) * D_PAD + k_col;
                uint kbf[2], vbf[2];
                tensa_ldmatrix_x2(kbf, sK + r_off);
                tensa_mma_m16n8k16_bf16(s_acc[ni], q_frag[dk], kbf, s_acc[ni]);
                tensa_ldmatrix_x2(vbf, sV + r_off);
                tensa_mma_m16n8k16_bf16(dp_acc[ni], do_frag[dk], vbf, dp_acc[ni]);
            }
        }

        uint ds_frag[4][4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int n0 = kt * 2;
            const int n1 = kt * 2 + 1;
            const uint c0a = static_cast<uint>(n0) * 8u + tid4 * 2u;
            const uint c1a = c0a + 1u;
            const uint c0b = static_cast<uint>(n1) * 8u + tid4 * 2u;
            const uint c1b = c0b + 1u;
            const float a00 = (gr0 < p.q_len && k0 + c0a < p.k_len) ? tensa_exp2f(s_acc[n0][0] * scale_log2e - lse0_log2) * (dp_acc[n0][0] - del0) * p.scale : 0.0f;
            const float a01 = (gr0 < p.q_len && k0 + c1a < p.k_len) ? tensa_exp2f(s_acc[n0][1] * scale_log2e - lse0_log2) * (dp_acc[n0][1] - del0) * p.scale : 0.0f;
            const float a10 = (gr1 < p.q_len && k0 + c0a < p.k_len) ? tensa_exp2f(s_acc[n0][2] * scale_log2e - lse1_log2) * (dp_acc[n0][2] - del1) * p.scale : 0.0f;
            const float a11 = (gr1 < p.q_len && k0 + c1a < p.k_len) ? tensa_exp2f(s_acc[n0][3] * scale_log2e - lse1_log2) * (dp_acc[n0][3] - del1) * p.scale : 0.0f;
            const float b00 = (gr0 < p.q_len && k0 + c0b < p.k_len) ? tensa_exp2f(s_acc[n1][0] * scale_log2e - lse0_log2) * (dp_acc[n1][0] - del0) * p.scale : 0.0f;
            const float b01 = (gr0 < p.q_len && k0 + c1b < p.k_len) ? tensa_exp2f(s_acc[n1][1] * scale_log2e - lse0_log2) * (dp_acc[n1][1] - del0) * p.scale : 0.0f;
            const float b10 = (gr1 < p.q_len && k0 + c0b < p.k_len) ? tensa_exp2f(s_acc[n1][2] * scale_log2e - lse1_log2) * (dp_acc[n1][2] - del1) * p.scale : 0.0f;
            const float b11 = (gr1 < p.q_len && k0 + c1b < p.k_len) ? tensa_exp2f(s_acc[n1][3] * scale_log2e - lse1_log2) * (dp_acc[n1][3] - del1) * p.scale : 0.0f;
            ds_frag[kt][0] = tensa_f32x2_to_bf16x2(a00, a01);
            ds_frag[kt][1] = tensa_f32x2_to_bf16x2(a10, a11);
            ds_frag[kt][2] = tensa_f32x2_to_bf16x2(b00, b01);
            ds_frag[kt][3] = tensa_f32x2_to_bf16x2(b10, b11);
        }

#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const uint k_row = static_cast<uint>(kt) * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                uint bf[2];
                tensa_ldmatrix_x2_trans(bf, sK + k_row * D_PAD + nt * 8u);
                tensa_mma_m16n8k16_bf16(dq_acc[nt], ds_frag[kt], bf, dq_acc[nt]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < p.q_len) {
            float* dst = dq + q_batch + static_cast<ulong>(gr0) * inner_dim;
            if (gd0 < hd) dst[gd0] = dq_acc[nt][0];
            if (gd1 < hd) dst[gd1] = dq_acc[nt][1];
        }
        if (gr1 < p.q_len) {
            float* dst = dq + q_batch + static_cast<ulong>(gr1) * inner_dim;
            if (gd0 < hd) dst[gd0] = dq_acc[nt][2];
            if (gd1 < hd) dst[gd1] = dq_acc[nt][3];
        }
    }
}

/// SM80+ zero-spill FA2 backward `dQ` specialized for `head_dim <= 256` (`BQ=32, BK=16`, 2 warps,
/// `sQ` + `sK` + `sV` = 33.8 KiB SMEM, ~212 regs/thread).
/// Grid: `(1, ceil(q_len / 32), batch * num_heads)`, Block: `(64, 1, 1)`.
template <bool HAS_LSE>
__device__ __forceinline__ void mha_sdpa_bwd_dq_d256_impl(
    const float* q,
    const float* k,
    const float* v,
    const float* out,
    const float* dout,
    float* dq,
    float* lse,
    float* delta,
    MhaSdpaBwdParams p,
    uint3 tgid
) {
    constexpr uint MAX_D = 256u;
    constexpr uint BQ = 32u;
    constexpr uint BK = 16u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;

    const uint q_start = tgid.y * BQ;
    const uint bh = tgid.z;
    if (q_start >= p.q_len || bh >= p.batch * p.num_heads) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm_q_c = (lane >> 4) * 8u;

    const uint b = bh / p.num_heads;
    const uint h = bh % p.num_heads;
    const uint hd = p.head_dim;
    const ulong inner_dim = static_cast<ulong>(p.num_heads) * hd;
    const ulong q_batch = static_cast<ulong>(b) * p.q_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong kv_batch = static_cast<ulong>(b) * p.k_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong stat_b = static_cast<ulong>(bh) * p.q_len;
    const float scale_log2e = p.scale * LOG2E;

    const uint wq_base = q_start + warp_id * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;

    __shared__ __align__(16) ushort sQ[BQ * D_PAD];
    __shared__ __align__(16) ushort sK[BK * D_PAD];
    __shared__ __align__(16) ushort sV[BK * D_PAD];

    // Load sQ cooperatively once (0 persistent registers for Q!).
    const bool vec4_q = ((hd & 3u) == 0u)
        && ((inner_dim & 3ull) == 0ull)
        && ((reinterpret_cast<size_t>(q + q_batch) & 15u) == 0u);
    const bool vec4_kv = ((hd & 3u) == 0u)
        && ((inner_dim & 3ull) == 0ull)
        && ((reinterpret_cast<size_t>(k + kv_batch) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(v + kv_batch) & 15u) == 0u);
    const uint d4_max = MAX_D >> 2;
    const uint hd4 = hd >> 2;

    if (vec4_q) {
        for (uint idx = tid; idx < BQ * d4_max; idx += 64u) {
            const uint lq = idx / d4_max;
            const uint ld4 = idx - lq * d4_max;
            const uint gq = q_start + lq;
            uint2 qp = make_uint2(0u, 0u);
            if (gq < p.q_len && ld4 < hd4) {
                const ulong off = q_batch + static_cast<ulong>(gq) * inner_dim + (ld4 << 2);
                const float4 qv = __ldg(reinterpret_cast<const float4*>(q + off));
                qp.x = tensa_f32x2_to_bf16x2(qv.x, qv.y);
                qp.y = tensa_f32x2_to_bf16x2(qv.z, qv.w);
            }
            *reinterpret_cast<uint2*>(sQ + lq * D_PAD + (ld4 << 2)) = qp;
        }
    } else {
        for (uint idx = tid; idx < BQ * MAX_D; idx += 64u) {
            const uint lq = idx / MAX_D;
            const uint ld = idx - lq * MAX_D;
            const uint gq = q_start + lq;
            sQ[lq * D_PAD + ld] = (gq < p.q_len && ld < hd)
                ? f32_to_bf16(__ldg(q + q_batch + static_cast<ulong>(gq) * inner_dim + ld))
                : 0u;
        }
    }

    uint do_frag[K_D_STEPS][4];
    float del0 = 0.0f;
    float del1 = 0.0f;
    auto load_do_pair = [&](uint gr, uint d, float& d_acc) -> uint {
        if (gr >= p.q_len) return 0u;
        const float* orow = out + q_batch + static_cast<ulong>(gr) * inner_dim;
        const float* dor = dout + q_batch + static_cast<ulong>(gr) * inner_dim;
        const float do0 = (d < hd) ? __ldg(dor + d) : 0.0f;
        const float do1 = (d + 1u < hd) ? __ldg(dor + d + 1u) : 0.0f;
        if (d < hd) d_acc = fmaf(do0, __ldg(orow + d), d_acc);
        if (d + 1u < hd) d_acc = fmaf(do1, __ldg(orow + d + 1u), d_acc);
        return tensa_f32x2_to_bf16x2(do0, do1);
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        do_frag[dk][0] = load_do_pair(gr0, d0, del0);
        do_frag[dk][1] = load_do_pair(gr1, d0, del1);
        do_frag[dk][2] = load_do_pair(gr0, d1, del0);
        do_frag[dk][3] = load_do_pair(gr1, d1, del1);
    }
    del0 += __shfl_xor_sync(TENSA_FULL_MASK, del0, 1);
    del0 += __shfl_xor_sync(TENSA_FULL_MASK, del0, 2);
    del1 += __shfl_xor_sync(TENSA_FULL_MASK, del1, 1);
    del1 += __shfl_xor_sync(TENSA_FULL_MASK, del1, 2);
    if (tid4 == 0u) {
        if (gr0 < p.q_len) delta[stat_b + gr0] = del0;
        if (gr1 < p.q_len) delta[stat_b + gr1] = del1;
    }
    __syncthreads();

    const uint q_warp_row = warp_id * 16u + ldm_r16;

    float lse0_log2;
    float lse1_log2;
    if constexpr (HAS_LSE) {
        lse0_log2 = ((gr0 < p.q_len) ? __ldg(lse + stat_b + gr0) : 0.0f) * LOG2E;
        lse1_log2 = ((gr1 < p.q_len) ? __ldg(lse + stat_b + gr1) : 0.0f) * LOG2E;
    } else {
        float m0 = -INFINITY, m1 = -INFINITY;
        float l0 = 0.0f, l1 = 0.0f;
        for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
            if (vec4_kv) {
                for (uint idx = tid; idx < BK * d4_max; idx += 64u) {
                    const uint lk = idx / d4_max;
                    const uint ld4 = idx - lk * d4_max;
                    const uint gk = k0 + lk;
                    uint2 kp = make_uint2(0u, 0u);
                    if (gk < p.k_len && ld4 < hd4) {
                        const ulong off = kv_batch + static_cast<ulong>(gk) * inner_dim + (ld4 << 2);
                        const float4 kv = __ldg(reinterpret_cast<const float4*>(k + off));
                        kp.x = tensa_f32x2_to_bf16x2(kv.x, kv.y);
                        kp.y = tensa_f32x2_to_bf16x2(kv.z, kv.w);
                    }
                    *reinterpret_cast<uint2*>(sK + lk * D_PAD + (ld4 << 2)) = kp;
                }
            } else {
                for (uint idx = tid; idx < BK * MAX_D; idx += 64u) {
                    const uint lk = idx / MAX_D;
                    const uint ld = idx - lk * MAX_D;
                    const uint gk = k0 + lk;
                    sK[lk * D_PAD + ld] = (gk < p.k_len && ld < hd)
                        ? f32_to_bf16(__ldg(k + kv_batch + static_cast<ulong>(gk) * inner_dim + ld))
                        : 0u;
                }
            }
            __syncthreads();

            float s_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
            for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
                uint qf[4];
                tensa_ldmatrix_x4(qf, sQ + q_warp_row * D_PAD + dk * 16u + ldm_q_c);
                const uint k_col = dk * 16u + ldm_sub * 8u;
                uint bf0[2], bf1[2];
                tensa_ldmatrix_x2(bf0, sK + ldm_r8 * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(s_acc[0], qf, bf0, s_acc[0]);
                tensa_ldmatrix_x2(bf1, sK + (8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(s_acc[1], qf, bf1, s_acc[1]);
            }
            float m0_b = -INFINITY, m1_b = -INFINITY;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint c0 = static_cast<uint>(ni) * 8u + tid4 * 2u;
                const uint c1 = c0 + 1u;
                s_acc[ni][0] = (k0 + c0 < p.k_len) ? (s_acc[ni][0] * scale_log2e) : -INFINITY;
                s_acc[ni][1] = (k0 + c1 < p.k_len) ? (s_acc[ni][1] * scale_log2e) : -INFINITY;
                s_acc[ni][2] = (k0 + c0 < p.k_len) ? (s_acc[ni][2] * scale_log2e) : -INFINITY;
                s_acc[ni][3] = (k0 + c1 < p.k_len) ? (s_acc[ni][3] * scale_log2e) : -INFINITY;
                m0_b = fmaxf(m0_b, fmaxf(s_acc[ni][0], s_acc[ni][1]));
                m1_b = fmaxf(m1_b, fmaxf(s_acc[ni][2], s_acc[ni][3]));
            }
            m0_b = fmaxf(m0_b, __shfl_xor_sync(TENSA_FULL_MASK, m0_b, 1));
            m0_b = fmaxf(m0_b, __shfl_xor_sync(TENSA_FULL_MASK, m0_b, 2));
            m1_b = fmaxf(m1_b, __shfl_xor_sync(TENSA_FULL_MASK, m1_b, 1));
            m1_b = fmaxf(m1_b, __shfl_xor_sync(TENSA_FULL_MASK, m1_b, 2));

            const float m0_n = fmaxf(m0, m0_b);
            const float m1_n = fmaxf(m1, m1_b);
            const float a0 = (m0 > -INFINITY && m0_n > -INFINITY) ? tensa_exp2f(m0 - m0_n) : 0.0f;
            const float a1 = (m1 > -INFINITY && m1_n > -INFINITY) ? tensa_exp2f(m1 - m1_n) : 0.0f;
            float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                if (m0_n > -INFINITY) {
                    if (s_acc[ni][0] > -INFINITY) sum0 += tensa_exp2f(s_acc[ni][0] - m0_n);
                    if (s_acc[ni][1] > -INFINITY) sum0 += tensa_exp2f(s_acc[ni][1] - m0_n);
                }
                if (m1_n > -INFINITY) {
                    if (s_acc[ni][2] > -INFINITY) sum1 += tensa_exp2f(s_acc[ni][2] - m1_n);
                    if (s_acc[ni][3] > -INFINITY) sum1 += tensa_exp2f(s_acc[ni][3] - m1_n);
                }
            }
            sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 1);
            sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 2);
            sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 1);
            sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 2);
            m0 = m0_n; m1 = m1_n;
            l0 = fmaf(l0, a0, sum0);
            l1 = fmaf(l1, a1, sum1);
            __syncthreads();
        }
        const float lse0 = (l0 > 0.0f) ? (m0 * LN2 + logf(l0)) : -INFINITY;
        const float lse1 = (l1 > 0.0f) ? (m1 * LN2 + logf(l1)) : -INFINITY;
        if (tid4 == 0u) {
            if (gr0 < p.q_len) lse[stat_b + gr0] = lse0;
            if (gr1 < p.q_len) lse[stat_b + gr1] = lse1;
        }
        lse0_log2 = lse0 * LOG2E;
        lse1_log2 = lse1 * LOG2E;
    }

    float dq_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        dq_acc[nt][0] = 0.0f; dq_acc[nt][1] = 0.0f; dq_acc[nt][2] = 0.0f; dq_acc[nt][3] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        if (vec4_kv) {
            for (uint idx = tid; idx < BK * d4_max; idx += 64u) {
                const uint lk = idx / d4_max;
                const uint ld4 = idx - lk * d4_max;
                const uint gk = k0 + lk;
                uint2 kp = make_uint2(0u, 0u);
                uint2 vp = make_uint2(0u, 0u);
                if (gk < p.k_len && ld4 < hd4) {
                    const ulong off = kv_batch + static_cast<ulong>(gk) * inner_dim + (ld4 << 2);
                    const float4 kv = __ldg(reinterpret_cast<const float4*>(k + off));
                    const float4 vv = __ldg(reinterpret_cast<const float4*>(v + off));
                    kp.x = tensa_f32x2_to_bf16x2(kv.x, kv.y);
                    kp.y = tensa_f32x2_to_bf16x2(kv.z, kv.w);
                    vp.x = tensa_f32x2_to_bf16x2(vv.x, vv.y);
                    vp.y = tensa_f32x2_to_bf16x2(vv.z, vv.w);
                }
                const uint soff = lk * D_PAD + (ld4 << 2);
                *reinterpret_cast<uint2*>(sK + soff) = kp;
                *reinterpret_cast<uint2*>(sV + soff) = vp;
            }
        } else {
            for (uint idx = tid; idx < BK * MAX_D; idx += 64u) {
                const uint lk = idx / MAX_D;
                const uint ld = idx - lk * MAX_D;
                const uint gk = k0 + lk;
                const bool valid = (gk < p.k_len && ld < hd);
                const ulong off = kv_batch + static_cast<ulong>(gk) * inner_dim + ld;
                sK[lk * D_PAD + ld] = valid ? f32_to_bf16(__ldg(k + off)) : 0u;
                sV[lk * D_PAD + ld] = valid ? f32_to_bf16(__ldg(v + off)) : 0u;
            }
        }
        __syncthreads();

        float s_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        float dp_acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            uint qf[4];
            tensa_ldmatrix_x4(qf, sQ + q_warp_row * D_PAD + dk * 16u + ldm_q_c);
            const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint r_off = (static_cast<uint>(ni) * 8u + ldm_r8) * D_PAD + k_col;
                uint kbf[2], vbf[2];
                tensa_ldmatrix_x2(kbf, sK + r_off);
                tensa_mma_m16n8k16_bf16(s_acc[ni], qf, kbf, s_acc[ni]);
                tensa_ldmatrix_x2(vbf, sV + r_off);
                tensa_mma_m16n8k16_bf16(dp_acc[ni], do_frag[dk], vbf, dp_acc[ni]);
            }
        }

        const uint c0a = tid4 * 2u;
        const uint c1a = c0a + 1u;
        const uint c0b = 8u + tid4 * 2u;
        const uint c1b = c0b + 1u;
        const float a00 = (gr0 < p.q_len && k0 + c0a < p.k_len) ? tensa_exp2f(s_acc[0][0] * scale_log2e - lse0_log2) * (dp_acc[0][0] - del0) * p.scale : 0.0f;
        const float a01 = (gr0 < p.q_len && k0 + c1a < p.k_len) ? tensa_exp2f(s_acc[0][1] * scale_log2e - lse0_log2) * (dp_acc[0][1] - del0) * p.scale : 0.0f;
        const float a10 = (gr1 < p.q_len && k0 + c0a < p.k_len) ? tensa_exp2f(s_acc[0][2] * scale_log2e - lse1_log2) * (dp_acc[0][2] - del1) * p.scale : 0.0f;
        const float a11 = (gr1 < p.q_len && k0 + c1a < p.k_len) ? tensa_exp2f(s_acc[0][3] * scale_log2e - lse1_log2) * (dp_acc[0][3] - del1) * p.scale : 0.0f;
        const float b00 = (gr0 < p.q_len && k0 + c0b < p.k_len) ? tensa_exp2f(s_acc[1][0] * scale_log2e - lse0_log2) * (dp_acc[1][0] - del0) * p.scale : 0.0f;
        const float b01 = (gr0 < p.q_len && k0 + c1b < p.k_len) ? tensa_exp2f(s_acc[1][1] * scale_log2e - lse0_log2) * (dp_acc[1][1] - del0) * p.scale : 0.0f;
        const float b10 = (gr1 < p.q_len && k0 + c0b < p.k_len) ? tensa_exp2f(s_acc[1][2] * scale_log2e - lse1_log2) * (dp_acc[1][2] - del1) * p.scale : 0.0f;
        const float b11 = (gr1 < p.q_len && k0 + c1b < p.k_len) ? tensa_exp2f(s_acc[1][3] * scale_log2e - lse1_log2) * (dp_acc[1][3] - del1) * p.scale : 0.0f;
        const uint ds_frag[4] = {
            tensa_f32x2_to_bf16x2(a00, a01),
            tensa_f32x2_to_bf16x2(a10, a11),
            tensa_f32x2_to_bf16x2(b00, b01),
            tensa_f32x2_to_bf16x2(b10, b11),
        };

#pragma unroll
        for (uint nt = 0u; nt < D_TILES; ++nt) {
            uint bf[2];
            tensa_ldmatrix_x2_trans(bf, sK + ldm_r16 * D_PAD + nt * 8u);
            tensa_mma_m16n8k16_bf16(dq_acc[nt], ds_frag, bf, dq_acc[nt]);
        }
        __syncthreads();
    }

#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < p.q_len) {
            float* dst = dq + q_batch + static_cast<ulong>(gr0) * inner_dim;
            if (gd0 < hd) dst[gd0] = dq_acc[nt][0];
            if (gd1 < hd) dst[gd1] = dq_acc[nt][1];
        }
        if (gr1 < p.q_len) {
            float* dst = dq + q_batch + static_cast<ulong>(gr1) * inner_dim;
            if (gd0 < hd) dst[gd0] = dq_acc[nt][2];
            if (gd1 < hd) dst[gd1] = dq_acc[nt][3];
        }
    }
}

/// SM80+ register-resident 64x64 FA2 backward Pass 2 (`dK` + `dV`) for `head_dim <= 64`
/// (4 warps, `float4` + `cvt.rn.bf16x2` + `ldmatrix.x2` / `ldmatrix.x2.trans` + `__exp2f`,
/// plus optional Split-Q parallelism when `gridDim.x > 1`).
/// Grid: `(split_q, ceil(k_len / 64), batch * num_heads)`, Block: `(128, 1, 1)`.
template <uint MAX_D>
__device__ __forceinline__ void mha_sdpa_bwd_dkv_reg_impl(
    const float* q,
    const float* k,
    const float* v,
    const float* dout,
    const float* lse,
    const float* delta,
    float* dk,
    float* dv,
    MhaSdpaBwdParams p,
    uint3 tgid
) {
    constexpr uint BK = 64u;
    constexpr uint BQ = 64u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint k_start = tgid.y * BK;
    const uint bh = tgid.z;
    if (k_start >= p.k_len || bh >= p.batch * p.num_heads) return;

    const uint split_q = gridDim.x;
    const uint split_id = blockIdx.x;
    const uint q_tiles = (p.q_len + BQ - 1u) / BQ;
    const uint tiles_per_split = (q_tiles + split_q - 1u) / split_q;
    const uint q_beg = split_id * tiles_per_split * BQ;
    const uint q_end = min(p.q_len, (split_id + 1u) * tiles_per_split * BQ);
    if (q_beg >= q_end) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;

    const uint b = bh / p.num_heads;
    const uint h = bh % p.num_heads;
    const uint hd = p.head_dim;
    const ulong inner_dim = static_cast<ulong>(p.num_heads) * hd;
    const ulong q_batch = static_cast<ulong>(b) * p.q_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong kv_batch = static_cast<ulong>(b) * p.k_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong stat_base = static_cast<ulong>(bh) * p.q_len;
    const float scale_log2e = p.scale * LOG2E;

    const uint wk_base = k_start + warp_id * 16u;
    const uint kr0 = wk_base + gid;
    const uint kr1 = kr0 + 8u;

    uint k_frag[K_D_STEPS][4];
    uint v_frag[K_D_STEPS][4];
    auto load_kv2 = [&](const float* base, uint gr, uint d) -> uint {
        if (gr >= p.k_len) return 0u;
        const float* row = base + kv_batch + static_cast<ulong>(gr) * inner_dim;
        const float lo = (d < hd) ? __ldg(row + d) : 0.0f;
        const float hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0.0f;
        return tensa_f32x2_to_bf16x2(lo, hi);
    };
#pragma unroll
    for (uint dk_i = 0u; dk_i < K_D_STEPS; ++dk_i) {
        const uint d0 = dk_i * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        k_frag[dk_i][0] = load_kv2(k, kr0, d0);
        k_frag[dk_i][1] = load_kv2(k, kr1, d0);
        k_frag[dk_i][2] = load_kv2(k, kr0, d1);
        k_frag[dk_i][3] = load_kv2(k, kr1, d1);
        v_frag[dk_i][0] = load_kv2(v, kr0, d0);
        v_frag[dk_i][1] = load_kv2(v, kr1, d0);
        v_frag[dk_i][2] = load_kv2(v, kr0, d1);
        v_frag[dk_i][3] = load_kv2(v, kr1, d1);
    }

    float dk_acc[D_TILES][4];
    float dv_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        dk_acc[nt][0] = 0.0f; dk_acc[nt][1] = 0.0f; dk_acc[nt][2] = 0.0f; dk_acc[nt][3] = 0.0f;
        dv_acc[nt][0] = 0.0f; dv_acc[nt][1] = 0.0f; dv_acc[nt][2] = 0.0f; dv_acc[nt][3] = 0.0f;
    }

    __shared__ __align__(16) ushort sQ[BQ * D_PAD];
    __shared__ __align__(16) ushort sDO[BQ * D_PAD];
    __shared__ float sLseLog2[BQ];
    __shared__ float sDelta[BQ];

    const bool vec4_q = ((hd & 3u) == 0u)
        && ((inner_dim & 3ull) == 0ull)
        && ((reinterpret_cast<size_t>(q + q_batch) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(dout + q_batch) & 15u) == 0u);
    const uint d4_max = MAX_D >> 2;
    const uint hd4 = hd >> 2;

    for (uint q0 = q_beg; q0 < q_end; q0 += BQ) {
        if (tid < BQ) {
            const uint gq = q0 + tid;
            sLseLog2[tid] = (gq < p.q_len) ? (__ldg(lse + stat_base + gq) * LOG2E) : 0.0f;
            sDelta[tid] = (gq < p.q_len) ? __ldg(delta + stat_base + gq) : 0.0f;
        }
        if (vec4_q) {
            for (uint idx = tid; idx < BQ * d4_max; idx += 128u) {
                const uint lq = idx / d4_max;
                const uint ld4 = idx - lq * d4_max;
                const uint gq = q0 + lq;
                uint2 qp = make_uint2(0u, 0u);
                uint2 dop = make_uint2(0u, 0u);
                if (gq < p.q_len && ld4 < hd4) {
                    const ulong off = q_batch + static_cast<ulong>(gq) * inner_dim + (ld4 << 2);
                    const float4 qv = __ldg(reinterpret_cast<const float4*>(q + off));
                    const float4 dov = __ldg(reinterpret_cast<const float4*>(dout + off));
                    qp.x = tensa_f32x2_to_bf16x2(qv.x, qv.y);
                    qp.y = tensa_f32x2_to_bf16x2(qv.z, qv.w);
                    dop.x = tensa_f32x2_to_bf16x2(dov.x, dov.y);
                    dop.y = tensa_f32x2_to_bf16x2(dov.z, dov.w);
                }
                const uint soff = lq * D_PAD + (ld4 << 2);
                *reinterpret_cast<uint2*>(sQ + soff) = qp;
                *reinterpret_cast<uint2*>(sDO + soff) = dop;
            }
        } else {
            for (uint idx = tid; idx < BQ * MAX_D; idx += 128u) {
                const uint lq = idx / MAX_D;
                const uint ld = idx - lq * MAX_D;
                const uint gq = q0 + lq;
                const bool valid = (gq < p.q_len && ld < hd);
                const ulong off = q_batch + static_cast<ulong>(gq) * inner_dim + ld;
                sQ[lq * D_PAD + ld] = valid ? f32_to_bf16(__ldg(q + off)) : 0u;
                sDO[lq * D_PAD + ld] = valid ? f32_to_bf16(__ldg(dout + off)) : 0u;
            }
        }
        __syncthreads();

        float st_acc[8][4];
        float dpt_acc[8][4];
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            st_acc[ni][0] = 0.0f; st_acc[ni][1] = 0.0f; st_acc[ni][2] = 0.0f; st_acc[ni][3] = 0.0f;
            dpt_acc[ni][0] = 0.0f; dpt_acc[ni][1] = 0.0f; dpt_acc[ni][2] = 0.0f; dpt_acc[ni][3] = 0.0f;
        }
#pragma unroll
        for (uint dk_i = 0u; dk_i < K_D_STEPS; ++dk_i) {
            const uint k_col = dk_i * 16u + ldm_sub * 8u;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const uint r_off = (static_cast<uint>(ni) * 8u + ldm_r8) * D_PAD + k_col;
                uint qbf[2], dbf[2];
                tensa_ldmatrix_x2(qbf, sQ + r_off);
                tensa_mma_m16n8k16_bf16(st_acc[ni], k_frag[dk_i], qbf, st_acc[ni]);
                tensa_ldmatrix_x2(dbf, sDO + r_off);
                tensa_mma_m16n8k16_bf16(dpt_acc[ni], v_frag[dk_i], dbf, dpt_acc[ni]);
            }
        }

        uint pt_frag[4][4];
        uint dst_frag[4][4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int n0 = kt * 2;
            const int n1 = kt * 2 + 1;
            const uint qc0a = static_cast<uint>(n0) * 8u + tid4 * 2u;
            const uint qc1a = qc0a + 1u;
            const uint qc0b = static_cast<uint>(n1) * 8u + tid4 * 2u;
            const uint qc1b = qc0b + 1u;
            const float l0a = sLseLog2[qc0a], d0a = sDelta[qc0a];
            const float l1a = sLseLog2[qc1a], d1a = sDelta[qc1a];
            const float l0b = sLseLog2[qc0b], d0b = sDelta[qc0b];
            const float l1b = sLseLog2[qc1b], d1b = sDelta[qc1b];
            const bool v0a = (q0 + qc0a < p.q_len);
            const bool v1a = (q0 + qc1a < p.q_len);
            const bool v0b = (q0 + qc0b < p.q_len);
            const bool v1b = (q0 + qc1b < p.q_len);

            const float p00 = (kr0 < p.k_len && v0a) ? tensa_exp2f(st_acc[n0][0] * scale_log2e - l0a) : 0.0f;
            const float p01 = (kr0 < p.k_len && v1a) ? tensa_exp2f(st_acc[n0][1] * scale_log2e - l1a) : 0.0f;
            const float p10 = (kr1 < p.k_len && v0a) ? tensa_exp2f(st_acc[n0][2] * scale_log2e - l0a) : 0.0f;
            const float p11 = (kr1 < p.k_len && v1a) ? tensa_exp2f(st_acc[n0][3] * scale_log2e - l1a) : 0.0f;
            const float q00 = (kr0 < p.k_len && v0b) ? tensa_exp2f(st_acc[n1][0] * scale_log2e - l0b) : 0.0f;
            const float q01 = (kr0 < p.k_len && v1b) ? tensa_exp2f(st_acc[n1][1] * scale_log2e - l1b) : 0.0f;
            const float q10 = (kr1 < p.k_len && v0b) ? tensa_exp2f(st_acc[n1][2] * scale_log2e - l0b) : 0.0f;
            const float q11 = (kr1 < p.k_len && v1b) ? tensa_exp2f(st_acc[n1][3] * scale_log2e - l1b) : 0.0f;

            pt_frag[kt][0] = tensa_f32x2_to_bf16x2(p00, p01);
            pt_frag[kt][1] = tensa_f32x2_to_bf16x2(p10, p11);
            pt_frag[kt][2] = tensa_f32x2_to_bf16x2(q00, q01);
            pt_frag[kt][3] = tensa_f32x2_to_bf16x2(q10, q11);

            dst_frag[kt][0] = tensa_f32x2_to_bf16x2(
                p00 * (dpt_acc[n0][0] - d0a) * p.scale,
                p01 * (dpt_acc[n0][1] - d1a) * p.scale);
            dst_frag[kt][1] = tensa_f32x2_to_bf16x2(
                p10 * (dpt_acc[n0][2] - d0a) * p.scale,
                p11 * (dpt_acc[n0][3] - d1a) * p.scale);
            dst_frag[kt][2] = tensa_f32x2_to_bf16x2(
                q00 * (dpt_acc[n1][0] - d0b) * p.scale,
                q01 * (dpt_acc[n1][1] - d1b) * p.scale);
            dst_frag[kt][3] = tensa_f32x2_to_bf16x2(
                q10 * (dpt_acc[n1][2] - d0b) * p.scale,
                q11 * (dpt_acc[n1][3] - d1b) * p.scale);
        }

#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const uint q_row = static_cast<uint>(kt) * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                const uint r_off = q_row * D_PAD + nt * 8u;
                uint qbf[2], dbf[2];
                tensa_ldmatrix_x2_trans(qbf, sQ + r_off);
                tensa_mma_m16n8k16_bf16(dk_acc[nt], dst_frag[kt], qbf, dk_acc[nt]);
                tensa_ldmatrix_x2_trans(dbf, sDO + r_off);
                tensa_mma_m16n8k16_bf16(dv_acc[nt], pt_frag[kt], dbf, dv_acc[nt]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (kr0 < p.k_len) {
            const ulong row_off = kv_batch + static_cast<ulong>(kr0) * inner_dim;
            if (split_q == 1u) {
                if (gd0 < hd) { dk[row_off + gd0] = dk_acc[nt][0]; dv[row_off + gd0] = dv_acc[nt][0]; }
                if (gd1 < hd) { dk[row_off + gd1] = dk_acc[nt][1]; dv[row_off + gd1] = dv_acc[nt][1]; }
            } else {
                if (gd0 < hd) { atomicAdd(dk + row_off + gd0, dk_acc[nt][0]); atomicAdd(dv + row_off + gd0, dv_acc[nt][0]); }
                if (gd1 < hd) { atomicAdd(dk + row_off + gd1, dk_acc[nt][1]); atomicAdd(dv + row_off + gd1, dv_acc[nt][1]); }
            }
        }
        if (kr1 < p.k_len) {
            const ulong row_off = kv_batch + static_cast<ulong>(kr1) * inner_dim;
            if (split_q == 1u) {
                if (gd0 < hd) { dk[row_off + gd0] = dk_acc[nt][2]; dv[row_off + gd0] = dv_acc[nt][2]; }
                if (gd1 < hd) { dk[row_off + gd1] = dk_acc[nt][3]; dv[row_off + gd1] = dv_acc[nt][3]; }
            } else {
                if (gd0 < hd) { atomicAdd(dk + row_off + gd0, dk_acc[nt][2]); atomicAdd(dv + row_off + gd0, dv_acc[nt][2]); }
                if (gd1 < hd) { atomicAdd(dk + row_off + gd1, dk_acc[nt][3]); atomicAdd(dv + row_off + gd1, dv_acc[nt][3]); }
            }
        }
    }
}

/// SM80+ 8-warp (256-thread) role-split zero-spill FA2 backward `dK` + `dV` for large `head_dim`
/// (`MAX_D = 128` with `BQ = 64` -> 44 KiB SMEM / ~160 regs; `MAX_D = 256` with `BQ = 32` -> 39
/// KiB SMEM / ~216 regs):
/// - Warps `0..3` (`role=0`) own `K` + `dV`: compute `S^T = K @ Q^T`, `P^T = exp2(...)`, publish
///   bank-conflict-free `sPT`, and accumulate `dV += P^T @ dO`.
/// - Warps `4..7` (`role=1`) own `V` + `dK`: compute `dP^T = V @ dO^T`, read `sPT`, compute
///   `dS^T = P^T * (dP^T - delta) * scale`, and accumulate `dK += dS^T @ Q`.
/// - ZERO duplicate FLOPs, ZERO register spills, ZERO `sQ_T`/`sDO_T`, plus Split-Q (`gridDim.x > 1`).
/// Grid: `(split_q, ceil(k_len / 64), batch * num_heads)`, Block: `(256, 1, 1)`.
template <uint MAX_D, uint BQ>
__device__ __forceinline__ void mha_sdpa_bwd_dkv_split_impl(
    const float* q,
    const float* k,
    const float* v,
    const float* dout,
    const float* lse,
    const float* delta,
    float* dk,
    float* dv,
    MhaSdpaBwdParams p,
    uint3 tgid
) {
    constexpr uint BK = 64u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint N_TILES = BQ / 8u;
    constexpr uint K_STEPS = BQ / 16u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint k_start = tgid.y * BK;
    const uint bh = tgid.z;
    if (k_start >= p.k_len || bh >= p.batch * p.num_heads) return;

    const uint split_q = gridDim.x;
    const uint split_id = blockIdx.x;
    const uint q_tiles = (p.q_len + BQ - 1u) / BQ;
    const uint tiles_per_split = (q_tiles + split_q - 1u) / split_q;
    const uint q_beg = split_id * tiles_per_split * BQ;
    const uint q_end = min(p.q_len, (split_id + 1u) * tiles_per_split * BQ);
    if (q_beg >= q_end) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;       // 0..7
    const uint role = warp_id >> 2;      // 0 = (K, dV), 1 = (V, dK)
    const uint w = warp_id & 3u;         // 0..3 -> 16 K-rows each
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r8 = lane & 7u;
    const uint ldm_sub = (lane >> 3) & 1u;
    const uint ldm_r16 = lane & 15u;

    const uint b = bh / p.num_heads;
    const uint h = bh % p.num_heads;
    const uint hd = p.head_dim;
    const ulong inner_dim = static_cast<ulong>(p.num_heads) * hd;
    const ulong q_batch = static_cast<ulong>(b) * p.q_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong kv_batch = static_cast<ulong>(b) * p.k_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong stat_base = static_cast<ulong>(bh) * p.q_len;
    const float scale_log2e = p.scale * LOG2E;

    const uint wk_base = k_start + w * 16u;
    const uint kr0 = wk_base + gid;
    const uint kr1 = kr0 + 8u;

    // Each warp holds ONLY its role's KV fragment (`K` for role 0, `V` for role 1) and ONLY its
    // role's accumulator (`dV` for role 0, `dK` for role 1) -> cuts register pressure in HALF!
    const float* my_kv_src = (role == 0u) ? k : v;
    uint kv_frag[K_D_STEPS][4];
    auto load_my_kv2 = [&](uint gr, uint d) -> uint {
        if (gr >= p.k_len) return 0u;
        const float* row = my_kv_src + kv_batch + static_cast<ulong>(gr) * inner_dim;
        const float lo = (d < hd) ? __ldg(row + d) : 0.0f;
        const float hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0.0f;
        return tensa_f32x2_to_bf16x2(lo, hi);
    };
#pragma unroll
    for (uint dk_i = 0u; dk_i < K_D_STEPS; ++dk_i) {
        const uint d0 = dk_i * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        kv_frag[dk_i][0] = load_my_kv2(kr0, d0);
        kv_frag[dk_i][1] = load_my_kv2(kr1, d0);
        kv_frag[dk_i][2] = load_my_kv2(kr0, d1);
        kv_frag[dk_i][3] = load_my_kv2(kr1, d1);
    }

    float out_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        out_acc[nt][0] = 0.0f; out_acc[nt][1] = 0.0f; out_acc[nt][2] = 0.0f; out_acc[nt][3] = 0.0f;
    }

    __shared__ __align__(16) ushort sQ[BQ * D_PAD];
    __shared__ __align__(16) ushort sDO[BQ * D_PAD];
    __shared__ uint sPT[4][K_STEPS][4][32];
    __shared__ float sLseLog2[BQ];
    __shared__ float sDelta[BQ];

    const bool vec4_q = ((hd & 3u) == 0u)
        && ((inner_dim & 3ull) == 0ull)
        && ((reinterpret_cast<size_t>(q + q_batch) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(dout + q_batch) & 15u) == 0u);
    const uint d4_max = MAX_D >> 2;
    const uint hd4 = hd >> 2;

    for (uint q0 = q_beg; q0 < q_end; q0 += BQ) {
        if (tid < BQ) {
            const uint gq = q0 + tid;
            sLseLog2[tid] = (gq < p.q_len) ? (__ldg(lse + stat_base + gq) * LOG2E) : 0.0f;
            sDelta[tid] = (gq < p.q_len) ? __ldg(delta + stat_base + gq) : 0.0f;
        }
        if (vec4_q) {
            for (uint idx = tid; idx < BQ * d4_max; idx += 256u) {
                const uint lq = idx / d4_max;
                const uint ld4 = idx - lq * d4_max;
                const uint gq = q0 + lq;
                uint2 qp = make_uint2(0u, 0u);
                uint2 dop = make_uint2(0u, 0u);
                if (gq < p.q_len && ld4 < hd4) {
                    const ulong off = q_batch + static_cast<ulong>(gq) * inner_dim + (ld4 << 2);
                    const float4 qv = __ldg(reinterpret_cast<const float4*>(q + off));
                    const float4 dov = __ldg(reinterpret_cast<const float4*>(dout + off));
                    qp.x = tensa_f32x2_to_bf16x2(qv.x, qv.y);
                    qp.y = tensa_f32x2_to_bf16x2(qv.z, qv.w);
                    dop.x = tensa_f32x2_to_bf16x2(dov.x, dov.y);
                    dop.y = tensa_f32x2_to_bf16x2(dov.z, dov.w);
                }
                const uint soff = lq * D_PAD + (ld4 << 2);
                *reinterpret_cast<uint2*>(sQ + soff) = qp;
                *reinterpret_cast<uint2*>(sDO + soff) = dop;
            }
        } else {
            for (uint idx = tid; idx < BQ * MAX_D; idx += 256u) {
                const uint lq = idx / MAX_D;
                const uint ld = idx - lq * MAX_D;
                const uint gq = q0 + lq;
                const bool valid = (gq < p.q_len && ld < hd);
                const ulong off = q_batch + static_cast<ulong>(gq) * inner_dim + ld;
                sQ[lq * D_PAD + ld] = valid ? f32_to_bf16(__ldg(q + off)) : 0u;
                sDO[lq * D_PAD + ld] = valid ? f32_to_bf16(__ldg(dout + off)) : 0u;
            }
        }
        __syncthreads();

        // Phase A (all 8 warps in parallel): role 0 computes S^T = K @ Q^T & publishes sPT;
        // role 1 computes dP^T = V @ dO^T.
        float mat_acc[N_TILES][4];
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            mat_acc[ni][0] = 0.0f; mat_acc[ni][1] = 0.0f; mat_acc[ni][2] = 0.0f; mat_acc[ni][3] = 0.0f;
        }
        const ushort* phase_a_src = (role == 0u) ? sQ : sDO;
#pragma unroll
        for (uint dk_i = 0u; dk_i < K_D_STEPS; ++dk_i) {
            const uint k_col = dk_i * 16u + ldm_sub * 8u;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                uint bf[2];
                tensa_ldmatrix_x2(bf, phase_a_src + (ni * 8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(mat_acc[ni], kv_frag[dk_i], bf, mat_acc[ni]);
            }
        }

        uint a_frag[K_STEPS][4];
        if (role == 0u) {
#pragma unroll
            for (uint kt = 0u; kt < K_STEPS; ++kt) {
                const uint n0 = kt * 2u;
                const uint n1 = n0 + 1u;
                const uint qc0a = n0 * 8u + tid4 * 2u;
                const uint qc1a = qc0a + 1u;
                const uint qc0b = n1 * 8u + tid4 * 2u;
                const uint qc1b = qc0b + 1u;
                const float l0a = sLseLog2[qc0a], l1a = sLseLog2[qc1a];
                const float l0b = sLseLog2[qc0b], l1b = sLseLog2[qc1b];
                const bool v0a = (q0 + qc0a < p.q_len);
                const bool v1a = (q0 + qc1a < p.q_len);
                const bool v0b = (q0 + qc0b < p.q_len);
                const bool v1b = (q0 + qc1b < p.q_len);
                const float p00 = (kr0 < p.k_len && v0a) ? tensa_exp2f(mat_acc[n0][0] * scale_log2e - l0a) : 0.0f;
                const float p01 = (kr0 < p.k_len && v1a) ? tensa_exp2f(mat_acc[n0][1] * scale_log2e - l1a) : 0.0f;
                const float p10 = (kr1 < p.k_len && v0a) ? tensa_exp2f(mat_acc[n0][2] * scale_log2e - l0a) : 0.0f;
                const float p11 = (kr1 < p.k_len && v1a) ? tensa_exp2f(mat_acc[n0][3] * scale_log2e - l1a) : 0.0f;
                const float q00 = (kr0 < p.k_len && v0b) ? tensa_exp2f(mat_acc[n1][0] * scale_log2e - l0b) : 0.0f;
                const float q01 = (kr0 < p.k_len && v1b) ? tensa_exp2f(mat_acc[n1][1] * scale_log2e - l1b) : 0.0f;
                const float q10 = (kr1 < p.k_len && v0b) ? tensa_exp2f(mat_acc[n1][2] * scale_log2e - l0b) : 0.0f;
                const float q11 = (kr1 < p.k_len && v1b) ? tensa_exp2f(mat_acc[n1][3] * scale_log2e - l1b) : 0.0f;
                const uint f0 = tensa_f32x2_to_bf16x2(p00, p01);
                const uint f1 = tensa_f32x2_to_bf16x2(p10, p11);
                const uint f2 = tensa_f32x2_to_bf16x2(q00, q01);
                const uint f3 = tensa_f32x2_to_bf16x2(q10, q11);
                a_frag[kt][0] = f0;
                a_frag[kt][1] = f1;
                a_frag[kt][2] = f2;
                a_frag[kt][3] = f3;
                sPT[w][kt][0][lane] = f0;
                sPT[w][kt][1][lane] = f1;
                sPT[w][kt][2][lane] = f2;
                sPT[w][kt][3][lane] = f3;
            }
        }
        __syncthreads();

        // Phase B (all 8 warps in parallel): role 1 computes dS^T from sPT & mat_acc, then
        // role 0 accumulates dV += P^T @ dO while role 1 accumulates dK += dS^T @ Q.
        if (role == 1u) {
#pragma unroll
            for (uint kt = 0u; kt < K_STEPS; ++kt) {
                const uint n0 = kt * 2u;
                const uint n1 = n0 + 1u;
                const uint qc0a = n0 * 8u + tid4 * 2u;
                const uint qc1a = qc0a + 1u;
                const uint qc0b = n1 * 8u + tid4 * 2u;
                const uint qc1b = qc0b + 1u;
                const float d0a = sDelta[qc0a], d1a = sDelta[qc1a];
                const float d0b = sDelta[qc0b], d1b = sDelta[qc1b];
                const uint f0 = sPT[w][kt][0][lane];
                const uint f1 = sPT[w][kt][1][lane];
                const uint f2 = sPT[w][kt][2][lane];
                const uint f3 = sPT[w][kt][3][lane];
                const float p00 = bf16_to_f32(static_cast<ushort>(f0 & 0xffffu));
                const float p01 = bf16_to_f32(static_cast<ushort>(f0 >> 16));
                const float p10 = bf16_to_f32(static_cast<ushort>(f1 & 0xffffu));
                const float p11 = bf16_to_f32(static_cast<ushort>(f1 >> 16));
                const float q00 = bf16_to_f32(static_cast<ushort>(f2 & 0xffffu));
                const float q01 = bf16_to_f32(static_cast<ushort>(f2 >> 16));
                const float q10 = bf16_to_f32(static_cast<ushort>(f3 & 0xffffu));
                const float q11 = bf16_to_f32(static_cast<ushort>(f3 >> 16));
                a_frag[kt][0] = tensa_f32x2_to_bf16x2(
                    p00 * (mat_acc[n0][0] - d0a) * p.scale,
                    p01 * (mat_acc[n0][1] - d1a) * p.scale);
                a_frag[kt][1] = tensa_f32x2_to_bf16x2(
                    p10 * (mat_acc[n0][2] - d0a) * p.scale,
                    p11 * (mat_acc[n0][3] - d1a) * p.scale);
                a_frag[kt][2] = tensa_f32x2_to_bf16x2(
                    q00 * (mat_acc[n1][0] - d0b) * p.scale,
                    q01 * (mat_acc[n1][1] - d1b) * p.scale);
                a_frag[kt][3] = tensa_f32x2_to_bf16x2(
                    q10 * (mat_acc[n1][2] - d0b) * p.scale,
                    q11 * (mat_acc[n1][3] - d1b) * p.scale);
            }
        }

        const ushort* phase_b_src = (role == 0u) ? sDO : sQ;
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint q_row = kt * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                uint bf[2];
                tensa_ldmatrix_x2_trans(bf, phase_b_src + q_row * D_PAD + nt * 8u);
                tensa_mma_m16n8k16_bf16(out_acc[nt], a_frag[kt], bf, out_acc[nt]);
            }
        }
        __syncthreads();
    }

    float* my_dst = (role == 0u) ? dv : dk;
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (kr0 < p.k_len) {
            const ulong row_off = kv_batch + static_cast<ulong>(kr0) * inner_dim;
            if (split_q == 1u) {
                if (gd0 < hd) my_dst[row_off + gd0] = out_acc[nt][0];
                if (gd1 < hd) my_dst[row_off + gd1] = out_acc[nt][1];
            } else {
                if (gd0 < hd) atomicAdd(my_dst + row_off + gd0, out_acc[nt][0]);
                if (gd1 < hd) atomicAdd(my_dst + row_off + gd1, out_acc[nt][1]);
            }
        }
        if (kr1 < p.k_len) {
            const ulong row_off = kv_batch + static_cast<ulong>(kr1) * inner_dim;
            if (split_q == 1u) {
                if (gd0 < hd) my_dst[row_off + gd0] = out_acc[nt][2];
                if (gd1 < hd) my_dst[row_off + gd1] = out_acc[nt][3];
            } else {
                if (gd0 < hd) atomicAdd(my_dst + row_off + gd0, out_acc[nt][2]);
                if (gd1 < hd) atomicAdd(my_dst + row_off + gd1, out_acc[nt][3]);
            }
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) mha_sdpa_bwd_dq_d32_nax_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* out, const float* dout,
    float* dq, float* lse, float* delta, MhaSdpaBwdParams p
) {
    mha_sdpa_bwd_dq_reg_impl<32u, false>(q, k, v, out, dout, dq, lse, delta, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) mha_sdpa_bwd_dq_d32_lse_nax_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* out, const float* dout,
    float* dq, float* lse, float* delta, MhaSdpaBwdParams p
) {
    mha_sdpa_bwd_dq_reg_impl<32u, true>(q, k, v, out, dout, dq, lse, delta, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 3) mha_sdpa_bwd_dq_d64_nax_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* out, const float* dout,
    float* dq, float* lse, float* delta, MhaSdpaBwdParams p
) {
    mha_sdpa_bwd_dq_reg_impl<64u, false>(q, k, v, out, dout, dq, lse, delta, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 3) mha_sdpa_bwd_dq_d64_lse_nax_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* out, const float* dout,
    float* dq, float* lse, float* delta, MhaSdpaBwdParams p
) {
    mha_sdpa_bwd_dq_reg_impl<64u, true>(q, k, v, out, dout, dq, lse, delta, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 2) mha_sdpa_bwd_dq_d128_nax_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* out, const float* dout,
    float* dq, float* lse, float* delta, MhaSdpaBwdParams p
) {
    mha_sdpa_bwd_dq_reg_impl<128u, false>(q, k, v, out, dout, dq, lse, delta, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 2) mha_sdpa_bwd_dq_d128_lse_nax_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* out, const float* dout,
    float* dq, float* lse, float* delta, MhaSdpaBwdParams p
) {
    mha_sdpa_bwd_dq_reg_impl<128u, true>(q, k, v, out, dout, dq, lse, delta, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(64, 4) mha_sdpa_bwd_dq_d256_nax_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* out, const float* dout,
    float* dq, float* lse, float* delta, MhaSdpaBwdParams p
) {
    mha_sdpa_bwd_dq_d256_impl<false>(q, k, v, out, dout, dq, lse, delta, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(64, 4) mha_sdpa_bwd_dq_d256_lse_nax_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* out, const float* dout,
    float* dq, float* lse, float* delta, MhaSdpaBwdParams p
) {
    mha_sdpa_bwd_dq_d256_impl<true>(q, k, v, out, dout, dq, lse, delta, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) mha_sdpa_bwd_dkv_d32_nax_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* dout,
    const float* lse, const float* delta, float* dk, float* dv, MhaSdpaBwdParams p
) {
    mha_sdpa_bwd_dkv_reg_impl<32u>(q, k, v, dout, lse, delta, dk, dv, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 3) mha_sdpa_bwd_dkv_d64_nax_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* dout,
    const float* lse, const float* delta, float* dk, float* dv, MhaSdpaBwdParams p
) {
    mha_sdpa_bwd_dkv_reg_impl<64u>(q, k, v, dout, lse, delta, dk, dv, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(256, 2) mha_sdpa_bwd_dkv_d128_nax_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* dout,
    const float* lse, const float* delta, float* dk, float* dv, MhaSdpaBwdParams p
) {
    mha_sdpa_bwd_dkv_split_impl<128u, 64u>(q, k, v, dout, lse, delta, dk, dv, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(256, 1) mha_sdpa_bwd_dkv_d256_nax_f32(
    TENSA_GRID_PARAM,
    const float* q, const float* k, const float* v, const float* dout,
    const float* lse, const float* delta, float* dk, float* dv, MhaSdpaBwdParams p
) {
    mha_sdpa_bwd_dkv_split_impl<256u, 32u>(q, k, v, dout, lse, delta, dk, dv, p, threadgroup_position_in_grid());
}
#endif
