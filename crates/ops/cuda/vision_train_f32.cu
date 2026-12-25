#include "common.cuh"

// ============================================================================
// Shared FP32 2D Vision & Diffusion Training/Backward Kernels (CUDA, clade:DES-491)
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

TENSA_KERNEL group_norm_bwd_f32(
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

    __shared__ float s_red[4];

    float lsum = 0.0f;
    for (ulong i = tid; i < n_elems; i += 128ul) lsum += __ldg(xg + i);
    lsum = simd_sum(lsum);
    if (lane == 0u) s_red[sgitg] = lsum;
    __syncthreads();
    const float mean = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(n_elems);

    float lvar = 0.0f;
    for (ulong i = tid; i < n_elems; i += 128ul) {
        const float d = __ldg(xg + i) - mean;
        lvar = fmaf(d, d, lvar);
    }
    lvar = simd_sum(lvar);
    if (lane == 0u) s_red[sgitg] = lvar;
    __syncthreads();
    const float inv_std = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(n_elems) + p.eps);

    float lc1 = 0.0f;
    float lc2 = 0.0f;
    for (ulong i = tid; i < n_elems; i += 128ul) {
        const uint c = c0 + static_cast<uint>(i / p.hw);
        const float gw = (p.has_affine != 0u) ? __ldg(weight + c) : 1.0f;
        const float gy = __ldg(dyg + i) * gw;
        const float xhat = (__ldg(xg + i) - mean) * inv_std;
        lc1 = fmaf(gy, xhat, lc1);
        lc2 += gy;
    }
    lc1 = simd_sum(lc1);
    if (lane == 0u) s_red[sgitg] = lc1;
    __syncthreads();
    const float c1 = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(n_elems);

    lc2 = simd_sum(lc2);
    if (lane == 0u) s_red[sgitg] = lc2;
    __syncthreads();
    const float c2 = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(n_elems);

    for (ulong i = tid; i < n_elems; i += 128ul) {
        const uint c = c0 + static_cast<uint>(i / p.hw);
        const float gw = (p.has_affine != 0u) ? __ldg(weight + c) : 1.0f;
        const float gy = __ldg(dyg + i) * gw;
        const float xhat = (__ldg(xg + i) - mean) * inv_std;
        const float gx = inv_std * (gy - c2 - xhat * c1);
        dxg[i] = (p.beta == 0.0f) ? gx : fmaf(p.beta, dxg[i], gx);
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

TENSA_KERNEL layernorm_bwd_f32(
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

    __shared__ float s_red[4];

    float lsum = 0.0f;
    for (uint i = tid; i < p.cols; i += 128u) lsum += __ldg(xr + i);
    lsum = simd_sum(lsum);
    if (lane == 0u) s_red[sgitg] = lsum;
    __syncthreads();
    const float mean = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(p.cols);

    float lvar = 0.0f;
    for (uint i = tid; i < p.cols; i += 128u) {
        const float d = __ldg(xr + i) - mean;
        lvar = fmaf(d, d, lvar);
    }
    lvar = simd_sum(lvar);
    if (lane == 0u) s_red[sgitg] = lvar;
    __syncthreads();
    const float inv_std = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(p.cols) + p.eps);

    float lc1 = 0.0f;
    float lc2 = 0.0f;
    for (uint i = tid; i < p.cols; i += 128u) {
        const float gw = (p.has_affine != 0u) ? __ldg(weight + i) : 1.0f;
        const float gy = __ldg(dyr + i) * gw;
        const float xhat = (__ldg(xr + i) - mean) * inv_std;
        lc1 = fmaf(gy, xhat, lc1);
        lc2 += gy;
    }
    lc1 = simd_sum(lc1);
    if (lane == 0u) s_red[sgitg] = lc1;
    __syncthreads();
    const float c1 = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(p.cols);

    lc2 = simd_sum(lc2);
    if (lane == 0u) s_red[sgitg] = lc2;
    __syncthreads();
    const float c2 = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) / static_cast<float>(p.cols);

    for (uint i = tid; i < p.cols; i += 128u) {
        const float gw = (p.has_affine != 0u) ? __ldg(weight + i) : 1.0f;
        const float gy = __ldg(dyr + i) * gw;
        const float xhat = (__ldg(xr + i) - mean) * inv_std;
        const float gx = inv_std * (gy - c2 - xhat * c1);
        dxr[i] = (p.beta == 0.0f) ? gx : fmaf(p.beta, dxr[i], gx);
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
