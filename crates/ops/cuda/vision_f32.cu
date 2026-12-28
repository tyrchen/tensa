#include "common.cuh"

// ============================================================================
// Shared FP32 2D Vision & Diffusion Compute Kernels (CUDA)
// Mirrors `shaders/vision_f32.metal` with identical buffer & parameter ABI.
// ============================================================================

__device__ __forceinline__ float vision_apply_act(float v, uint act_mode) {
    if (act_mode == 1u) return tensa_silu_f32(v);
    if (act_mode == 2u) return fmaxf(v, 0.0f);
    if (act_mode == 3u) return tensa_sigmoid_f32(v);
    if (act_mode == 4u) return tanhf(v);
    return v;
}

struct Im2ColParams {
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

TENSA_KERNEL im2col_nchw_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* col,
    Im2ColParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint k_dim = p.c_in * p.kh * p.kw;
    const uint bh = p.batch * p.h_out;
    const uint k_idx = gid.x;
    const uint ow = gid.y;
    const uint boh = gid.z;
    if (k_idx >= k_dim || ow >= p.w_out || boh >= bh) return;

    const uint kw_i = k_idx % p.kw;
    const uint tmp_k = k_idx / p.kw;
    const uint kh_i = tmp_k % p.kh;
    const uint c = tmp_k / p.kh;

    const uint oh = boh % p.h_out;
    const uint b = boh / p.h_out;

    const int ih = static_cast<int>(oh * p.sh + kh_i) - static_cast<int>(p.ph);
    const int iw = static_cast<int>(ow * p.sw + kw_i) - static_cast<int>(p.pw);

    float val = 0.0f;
    if (ih >= 0 && ih < static_cast<int>(p.h_in) && iw >= 0 && iw < static_cast<int>(p.w_in)) {
        const ulong x_idx = ((static_cast<ulong>(b) * static_cast<ulong>(p.c_in) + static_cast<ulong>(c))
            * static_cast<ulong>(p.h_in) + static_cast<ulong>(ih))
            * static_cast<ulong>(p.w_in) + static_cast<ulong>(iw);
        val = __ldg(x + x_idx);
    }
    const ulong row = static_cast<ulong>(boh) * static_cast<ulong>(p.w_out) + static_cast<ulong>(ow);
    col[row * static_cast<ulong>(k_dim) + static_cast<ulong>(k_idx)] = val;
}

TENSA_KERNEL im2col_nchw_f32_to_bf16(
    TENSA_GRID_PARAM,
    const float* x,
    bf16_t* col,
    Im2ColParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint k_dim = p.c_in * p.kh * p.kw;
    const uint bh = p.batch * p.h_out;
    const uint k_idx = gid.x;
    const uint ow = gid.y;
    const uint boh = gid.z;
    if (k_idx >= k_dim || ow >= p.w_out || boh >= bh) return;

    const uint kw_i = k_idx % p.kw;
    const uint tmp_k = k_idx / p.kw;
    const uint kh_i = tmp_k % p.kh;
    const uint c = tmp_k / p.kh;

    const uint oh = boh % p.h_out;
    const uint b = boh / p.h_out;

    const int ih = static_cast<int>(oh * p.sh + kh_i) - static_cast<int>(p.ph);
    const int iw = static_cast<int>(ow * p.sw + kw_i) - static_cast<int>(p.pw);

    float val = 0.0f;
    if (ih >= 0 && ih < static_cast<int>(p.h_in) && iw >= 0 && iw < static_cast<int>(p.w_in)) {
        const ulong x_idx = ((static_cast<ulong>(b) * static_cast<ulong>(p.c_in) + static_cast<ulong>(c))
            * static_cast<ulong>(p.h_in) + static_cast<ulong>(ih))
            * static_cast<ulong>(p.w_in) + static_cast<ulong>(iw);
        val = __ldg(x + x_idx);
    }
    const ulong row = static_cast<ulong>(boh) * static_cast<ulong>(p.w_out) + static_cast<ulong>(ow);
    col[row * static_cast<ulong>(k_dim) + static_cast<ulong>(k_idx)] = f32_to_bf16(val);
}

struct DeformIm2ColParams {
    uint batch;
    uint c_in;
    uint h;
    uint w;
};

__device__ __forceinline__ float bilinear_sample_nchw(
    const float* x_plane,
    uint h,
    uint w,
    float fy,
    float fx
) {
    if (fy <= -1.0f || fy >= static_cast<float>(h) || fx <= -1.0f || fx >= static_cast<float>(w)) {
        return 0.0f;
    }
    const int y0 = static_cast<int>(floorf(fy));
    const int x0 = static_cast<int>(floorf(fx));
    const int y1 = y0 + 1;
    const int x1 = x0 + 1;
    const float ly = fy - static_cast<float>(y0);
    const float lx = fx - static_cast<float>(x0);
    const float hy = 1.0f - ly;
    const float hx = 1.0f - lx;

    const float v00 = (y0 >= 0 && x0 >= 0) ? __ldg(x_plane + static_cast<ulong>(y0) * w + x0) : 0.0f;
    const float v01 = (y0 >= 0 && x1 < static_cast<int>(w)) ? __ldg(x_plane + static_cast<ulong>(y0) * w + x1) : 0.0f;
    const float v10 = (y1 < static_cast<int>(h) && x0 >= 0) ? __ldg(x_plane + static_cast<ulong>(y1) * w + x0) : 0.0f;
    const float v11 = (y1 < static_cast<int>(h) && x1 < static_cast<int>(w)) ? __ldg(x_plane + static_cast<ulong>(y1) * w + x1) : 0.0f;

    return hy * (hx * v00 + lx * v01) + ly * (hx * v10 + lx * v11);
}

TENSA_KERNEL deform_im2col_3x3_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* offset,
    float* col,
    DeformIm2ColParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong k_dim = static_cast<ulong>(p.c_in) * 9ull;
    const ulong hw = static_cast<ulong>(p.h) * static_cast<ulong>(p.w);
    const ulong total = static_cast<ulong>(p.batch) * hw * k_dim;
    if (static_cast<ulong>(gid) >= total) return;

    const ulong row = static_cast<ulong>(gid) / k_dim;
    const ulong k_idx = static_cast<ulong>(gid) - row * k_dim;

    const uint k_pos = static_cast<uint>(k_idx % 9ull);
    const uint c = static_cast<uint>(k_idx / 9ull);
    const uint kh_i = k_pos / 3u;
    const uint kw_i = k_pos % 3u;

    const uint ow = static_cast<uint>(row % static_cast<ulong>(p.w));
    const ulong tmp = row / static_cast<ulong>(p.w);
    const uint oh = static_cast<uint>(tmp % static_cast<ulong>(p.h));
    const uint b = static_cast<uint>(tmp / static_cast<ulong>(p.h));

    const ulong off_base = static_cast<ulong>(b) * 18ull * hw + static_cast<ulong>(oh) * p.w + ow;
    const float dy = __ldg(offset + off_base + static_cast<ulong>(2u * k_pos) * hw);
    const float dx = __ldg(offset + off_base + static_cast<ulong>(2u * k_pos + 1u) * hw);

    const float fy = static_cast<float>(static_cast<int>(oh) + static_cast<int>(kh_i) - 1) + dy;
    const float fx = static_cast<float>(static_cast<int>(ow) + static_cast<int>(kw_i) - 1) + dx;

    const float* x_plane = x + (static_cast<ulong>(b) * p.c_in + c) * hw;
    col[gid] = bilinear_sample_nchw(x_plane, p.h, p.w, fy, fx);
}

TENSA_KERNEL deform_im2col_3x3_f32_to_bf16(
    TENSA_GRID_PARAM,
    const float* x,
    const float* offset,
    bf16_t* col,
    DeformIm2ColParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong k_dim = static_cast<ulong>(p.c_in) * 9ull;
    const ulong hw = static_cast<ulong>(p.h) * static_cast<ulong>(p.w);
    const ulong total = static_cast<ulong>(p.batch) * hw * k_dim;
    if (static_cast<ulong>(gid) >= total) return;

    const ulong row = static_cast<ulong>(gid) / k_dim;
    const ulong k_idx = static_cast<ulong>(gid) - row * k_dim;

    const uint k_pos = static_cast<uint>(k_idx % 9ull);
    const uint c = static_cast<uint>(k_idx / 9ull);
    const uint kh_i = k_pos / 3u;
    const uint kw_i = k_pos % 3u;

    const uint ow = static_cast<uint>(row % static_cast<ulong>(p.w));
    const ulong tmp = row / static_cast<ulong>(p.w);
    const uint oh = static_cast<uint>(tmp % static_cast<ulong>(p.h));
    const uint b = static_cast<uint>(tmp / static_cast<ulong>(p.h));

    const ulong off_base = static_cast<ulong>(b) * 18ull * hw + static_cast<ulong>(oh) * p.w + ow;
    const float dy = __ldg(offset + off_base + static_cast<ulong>(2u * k_pos) * hw);
    const float dx = __ldg(offset + off_base + static_cast<ulong>(2u * k_pos + 1u) * hw);

    const float fy = static_cast<float>(static_cast<int>(oh) + static_cast<int>(kh_i) - 1) + dy;
    const float fx = static_cast<float>(static_cast<int>(ow) + static_cast<int>(kw_i) - 1) + dx;

    const float* x_plane = x + (static_cast<ulong>(b) * p.c_in + c) * hw;
    col[gid] = f32_to_bf16(bilinear_sample_nchw(x_plane, p.h, p.w, fy, fx));
}

struct LayoutPermuteParams {
    uint batch;
    uint channels;
    uint hw;
    uint act_mode;
};

TENSA_KERNEL nhwc_to_nchw_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    LayoutPermuteParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.batch) * p.channels * p.hw;
    if (static_cast<ulong>(gid) >= total) return;
    const uint pos = static_cast<uint>(static_cast<ulong>(gid) % p.hw);
    const ulong tmp = static_cast<ulong>(gid) / p.hw;
    const uint c = static_cast<uint>(tmp % p.channels);
    const uint b = static_cast<uint>(tmp / p.channels);

    const ulong src = (static_cast<ulong>(b) * p.hw + pos) * p.channels + c;
    y[gid] = vision_apply_act(__ldg(x + src), p.act_mode);
}

TENSA_KERNEL nhwc_bf16_to_nchw_f32(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    float* y,
    LayoutPermuteParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.batch) * p.channels * p.hw;
    if (static_cast<ulong>(gid) >= total) return;
    const uint pos = static_cast<uint>(static_cast<ulong>(gid) % p.hw);
    const ulong tmp = static_cast<ulong>(gid) / p.hw;
    const uint c = static_cast<uint>(tmp % p.channels);
    const uint b = static_cast<uint>(tmp / p.channels);

    const ulong src = (static_cast<ulong>(b) * p.hw + pos) * p.channels + c;
    y[gid] = vision_apply_act(bf16_to_f32(__ldg(x + src)), p.act_mode);
}

TENSA_KERNEL nchw_to_nhwc_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    LayoutPermuteParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.batch) * p.channels * p.hw;
    if (static_cast<ulong>(gid) >= total) return;
    const uint c = static_cast<uint>(static_cast<ulong>(gid) % p.channels);
    const ulong tmp = static_cast<ulong>(gid) / p.channels;
    const uint pos = static_cast<uint>(tmp % p.hw);
    const uint b = static_cast<uint>(tmp / p.hw);

    const ulong src = (static_cast<ulong>(b) * p.channels + c) * p.hw + pos;
    y[gid] = __ldg(x + src);
}

struct GroupNormParams {
    uint batch;
    uint channels;
    uint hw;
    uint num_groups;
    float eps;
    uint has_affine;
    uint act_mode;
    uint _pad;
};

TENSA_KERNEL_BOUNDS(256, 4) group_norm_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    GroupNormParams p
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint total_groups = p.batch * p.num_groups;
    if (tgid >= total_groups) return;

    const uint tid = thread_index_in_threadgroup();
    const uint nthreads = blockDim.x;
    const uint nwarps = nthreads >> 5;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint b = tgid / p.num_groups;
    const uint g = tgid % p.num_groups;
    const uint c_per_g = p.channels / p.num_groups;
    const uint c0 = g * c_per_g;
    const ulong n_elems = static_cast<ulong>(c_per_g) * p.hw;
    const ulong base_off = (static_cast<ulong>(b) * p.channels + c0) * p.hw;
    const float* xg = x + base_off;
    float* yg = y + base_off;

    const bool vec4 = ((p.hw & 3u) == 0u)
        && ((reinterpret_cast<size_t>(xg) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(yg) & 15u) == 0u);

    // Single-pass double-precision sum & sum_sq eliminates an entire DRAM pass over `x`.
    double local_sum = 0.0;
    double local_sq = 0.0;
    if (vec4) {
        const ulong n4 = n_elems >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xg);
        for (ulong i = tid; i < n4; i += nthreads) {
            const float4 v = __ldg(x4 + i);
            const double x0 = static_cast<double>(v.x);
            const double x1 = static_cast<double>(v.y);
            const double x2 = static_cast<double>(v.z);
            const double x3 = static_cast<double>(v.w);
            local_sum += (x0 + x1) + (x2 + x3);
            local_sq += (x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3);
        }
    } else {
        for (ulong i = tid; i < n_elems; i += nthreads) {
            const double v = static_cast<double>(__ldg(xg + i));
            local_sum += v;
            local_sq += v * v;
        }
    }
    local_sum = simd_sum(local_sum);
    local_sq = simd_sum(local_sq);
    __shared__ double s_sum[8];
    __shared__ double s_sq[8];
    if (lane == 0u) {
        s_sum[sgitg] = local_sum;
        s_sq[sgitg] = local_sq;
    }
    threadgroup_barrier_all();
    double tot_sum = 0.0;
    double tot_sq = 0.0;
    for (uint w = 0u; w < nwarps; ++w) {
        tot_sum += s_sum[w];
        tot_sq += s_sq[w];
    }
    const double inv_n = 1.0 / static_cast<double>(n_elems);
    const double mean_d = tot_sum * inv_n;
    const double var_d = fmax(tot_sq * inv_n - mean_d * mean_d, 0.0);
    const float mean = static_cast<float>(mean_d);
    const float inv_std = rsqrtf(static_cast<float>(var_d) + p.eps);

    if (vec4) {
        const ulong hw4 = static_cast<ulong>(p.hw) >> 2;
        const ulong n4 = n_elems >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xg);
        float4* y4 = reinterpret_cast<float4*>(yg);
        for (ulong i = tid; i < n4; i += nthreads) {
            const float4 vx = __ldg(x4 + i);
            float scale = inv_std;
            float shift = -mean * inv_std;
            if (p.has_affine != 0u) {
                const uint c = c0 + static_cast<uint>(i / hw4);
                const float wv = __ldg(weight + c);
                scale = inv_std * wv;
                shift = fmaf(-mean, scale, __ldg(bias + c));
            }
            y4[i] = make_float4(
                vision_apply_act(fmaf(vx.x, scale, shift), p.act_mode),
                vision_apply_act(fmaf(vx.y, scale, shift), p.act_mode),
                vision_apply_act(fmaf(vx.z, scale, shift), p.act_mode),
                vision_apply_act(fmaf(vx.w, scale, shift), p.act_mode)
            );
        }
    } else {
        for (ulong i = tid; i < n_elems; i += nthreads) {
            float v = (__ldg(xg + i) - mean) * inv_std;
            if (p.has_affine != 0u) {
                const uint c = c0 + static_cast<uint>(i / p.hw);
                v = fmaf(v, __ldg(weight + c), __ldg(bias + c));
            }
            yg[i] = vision_apply_act(v, p.act_mode);
        }
    }
}

struct ElemwiseActParams {
    uint count;
    uint act_mode;
};

TENSA_KERNEL vision_act_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    ElemwiseActParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    y[gid] = vision_apply_act(__ldg(x + gid), p.act_mode);
}

struct GeGluParams {
    uint rows;
    uint half_dim;
};

TENSA_KERNEL vision_geglu_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    GeGluParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.rows) * p.half_dim;
    if (static_cast<ulong>(gid) >= total) return;
    const ulong row = static_cast<ulong>(gid) / p.half_dim;
    const ulong col = static_cast<ulong>(gid) - row * p.half_dim;
    const ulong base = row * static_cast<ulong>(p.half_dim) * 2ull;
    const float val = __ldg(x + base + col);
    const float gate = __ldg(x + base + p.half_dim + col);
    y[gid] = val * tensa_gelu_exact_f32(gate);
}

struct Pool2x2Params {
    uint batch;
    uint channels;
    uint h_in;
    uint w_in;
};

TENSA_KERNEL avg_pool2d_2x2_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    Pool2x2Params p
) {
    const uint gid = thread_position_in_grid().x;
    const uint h_out = p.h_in / 2u;
    const uint w_out = p.w_in / 2u;
    const ulong total = static_cast<ulong>(p.batch) * p.channels * h_out * w_out;
    if (static_cast<ulong>(gid) >= total) return;

    const uint ow = static_cast<uint>(static_cast<ulong>(gid) % w_out);
    const ulong tmp = static_cast<ulong>(gid) / w_out;
    const uint oh = static_cast<uint>(tmp % h_out);
    const ulong bc = tmp / h_out;

    const ulong in_base = bc * static_cast<ulong>(p.h_in) * p.w_in;
    const ulong r0 = in_base + static_cast<ulong>(oh * 2u) * p.w_in + (ow * 2u);
    const ulong r1 = r0 + p.w_in;
    y[gid] = 0.25f * (__ldg(x + r0) + __ldg(x + r0 + 1ull) + __ldg(x + r1) + __ldg(x + r1 + 1ull));
}

struct GlobalPoolParams {
    uint bc_count;
    uint hw;
};

TENSA_KERNEL_BOUNDS(128, 4) adaptive_avg_pool2d_1x1_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    GlobalPoolParams p
) {
    const uint tgid = threadgroup_position_in_grid().x;
    if (tgid >= p.bc_count) return;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const float* xp = x + static_cast<ulong>(tgid) * p.hw;
    float s = 0.0f;
    for (uint i = tid; i < p.hw; i += 128u) {
        s += __ldg(xp + i);
    }
    s = simd_sum(s);
    __shared__ float sh[4];
    if (lane == 0u) sh[sgitg] = s;
    threadgroup_barrier_all();
    if (tid == 0u) {
        y[tgid] = (sh[0] + sh[1] + sh[2] + sh[3]) / static_cast<float>(p.hw);
    }
}

struct Resize2dParams {
    uint bc_count;
    uint h_in;
    uint w_in;
    uint h_out;
    uint w_out;
    uint clamp_01;
};

TENSA_KERNEL upsample_nearest_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    Resize2dParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.bc_count) * p.h_out * p.w_out;
    if (static_cast<ulong>(gid) >= total) return;
    const uint ow = static_cast<uint>(static_cast<ulong>(gid) % p.w_out);
    const ulong tmp = static_cast<ulong>(gid) / p.w_out;
    const uint oh = static_cast<uint>(tmp % p.h_out);
    const ulong bc = tmp / p.h_out;

    const uint ih = min((oh * p.h_in) / p.h_out, p.h_in - 1u);
    const uint iw = min((ow * p.w_in) / p.w_out, p.w_in - 1u);
    y[gid] = __ldg(x + (bc * p.h_in + ih) * p.w_in + iw);
}

TENSA_KERNEL upsample_bilinear_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    Resize2dParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.bc_count) * p.h_out * p.w_out;
    if (static_cast<ulong>(gid) >= total) return;
    const uint ow = static_cast<uint>(static_cast<ulong>(gid) % p.w_out);
    const ulong tmp = static_cast<ulong>(gid) / p.w_out;
    const uint oh = static_cast<uint>(tmp % p.h_out);
    const ulong bc = tmp / p.h_out;

    float sy = (static_cast<float>(oh) + 0.5f) * (static_cast<float>(p.h_in) / static_cast<float>(p.h_out)) - 0.5f;
    float sx = (static_cast<float>(ow) + 0.5f) * (static_cast<float>(p.w_in) / static_cast<float>(p.w_out)) - 0.5f;
    sy = fminf(fmaxf(sy, 0.0f), static_cast<float>(p.h_in - 1u));
    sx = fminf(fmaxf(sx, 0.0f), static_cast<float>(p.w_in - 1u));

    const uint y0 = static_cast<uint>(floorf(sy));
    const uint x0 = static_cast<uint>(floorf(sx));
    const uint y1 = min(y0 + 1u, p.h_in - 1u);
    const uint x1 = min(x0 + 1u, p.w_in - 1u);
    const float wy = sy - static_cast<float>(y0);
    const float wx = sx - static_cast<float>(x0);

    const float* xp = x + bc * static_cast<ulong>(p.h_in) * p.w_in;
    const float v00 = __ldg(xp + static_cast<ulong>(y0) * p.w_in + x0);
    const float v01 = __ldg(xp + static_cast<ulong>(y0) * p.w_in + x1);
    const float v10 = __ldg(xp + static_cast<ulong>(y1) * p.w_in + x0);
    const float v11 = __ldg(xp + static_cast<ulong>(y1) * p.w_in + x1);
    float v = (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);
    if (p.clamp_01 != 0u) v = fminf(fmaxf(v, 0.0f), 1.0f);
    y[gid] = v;
}

__device__ __forceinline__ float cubic_weight_a075(float x) {
    const float ax = fabsf(x);
    if (ax < 1.0f) {
        return (1.25f * ax - 2.25f) * ax * ax + 1.0f;
    } else if (ax < 2.0f) {
        return ((-0.75f * ax + 3.75f) * ax - 6.0f) * ax + 3.0f;
    }
    return 0.0f;
}

TENSA_KERNEL upsample_bicubic_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    Resize2dParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.bc_count) * p.h_out * p.w_out;
    if (static_cast<ulong>(gid) >= total) return;
    const uint ow = static_cast<uint>(static_cast<ulong>(gid) % p.w_out);
    const ulong tmp = static_cast<ulong>(gid) / p.w_out;
    const uint oh = static_cast<uint>(tmp % p.h_out);
    const ulong bc = tmp / p.h_out;

    const float sy = (static_cast<float>(oh) + 0.5f) * (static_cast<float>(p.h_in) / static_cast<float>(p.h_out)) - 0.5f;
    const float sx = (static_cast<float>(ow) + 0.5f) * (static_cast<float>(p.w_in) / static_cast<float>(p.w_out)) - 0.5f;
    const int iy = static_cast<int>(floorf(sy));
    const int ix = static_cast<int>(floorf(sx));
    const float fy = sy - static_cast<float>(iy);
    const float fx = sx - static_cast<float>(ix);

    const float wy[4] = {
        cubic_weight_a075(fy + 1.0f),
        cubic_weight_a075(fy),
        cubic_weight_a075(fy - 1.0f),
        cubic_weight_a075(fy - 2.0f),
    };
    const float wx[4] = {
        cubic_weight_a075(fx + 1.0f),
        cubic_weight_a075(fx),
        cubic_weight_a075(fx - 1.0f),
        cubic_weight_a075(fx - 2.0f),
    };

    const float* xp = x + bc * static_cast<ulong>(p.h_in) * p.w_in;
    float acc = 0.0f;
    for (int dy = 0; dy < 4; ++dy) {
        const int yy = max(0, min(iy + dy - 1, static_cast<int>(p.h_in) - 1));
        float row_acc = 0.0f;
        for (int dx = 0; dx < 4; ++dx) {
            const int xx = max(0, min(ix + dx - 1, static_cast<int>(p.w_in) - 1));
            row_acc = fmaf(wx[dx], __ldg(xp + static_cast<ulong>(yy) * p.w_in + xx), row_acc);
        }
        acc = fmaf(wy[dy], row_acc, acc);
    }
    if (p.clamp_01 != 0u) acc = fminf(fmaxf(acc, 0.0f), 1.0f);
    y[gid] = acc;
}

struct PixelShuffleParams {
    uint batch;
    uint c_out;
    uint h_in;
    uint w_in;
    uint act_mode;
};

TENSA_KERNEL pixel_shuffle_2x_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    PixelShuffleParams p
) {
    const uint gid = thread_position_in_grid().x;
    const uint h_out = p.h_in * 2u;
    const uint w_out = p.w_in * 2u;
    const ulong total = static_cast<ulong>(p.batch) * p.c_out * h_out * w_out;
    if (static_cast<ulong>(gid) >= total) return;

    const uint ow = static_cast<uint>(static_cast<ulong>(gid) % w_out);
    ulong tmp = static_cast<ulong>(gid) / w_out;
    const uint oh = static_cast<uint>(tmp % h_out);
    tmp /= h_out;
    const uint c = static_cast<uint>(tmp % p.c_out);
    const uint b = static_cast<uint>(tmp / p.c_out);

    const uint sub_y = oh & 1u;
    const uint sub_x = ow & 1u;
    const uint c_in = c * 4u + sub_y * 2u + sub_x;
    const uint ih = oh >> 1;
    const uint iw = ow >> 1;

    const ulong src = ((static_cast<ulong>(b) * (p.c_out * 4u) + c_in) * p.h_in + ih) * p.w_in + iw;
    y[gid] = vision_apply_act(__ldg(x + src), p.act_mode);
}

struct ChannelModParams {
    uint batch;
    uint channels;
    uint hw;
    uint mode;
    uint act_mode;
};

TENSA_KERNEL channel_modulate_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* param,
    float* y,
    ChannelModParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.batch) * p.channels * p.hw;
    if (static_cast<ulong>(gid) >= total) return;
    const ulong bc = static_cast<ulong>(gid) / p.hw;
    const uint c = static_cast<uint>(bc % p.channels);
    const uint b = static_cast<uint>(bc / p.channels);

    float v = __ldg(x + gid);
    if (p.mode == 0u) {
        v += __ldg(param + static_cast<ulong>(b) * p.channels + c);
    } else if (p.mode == 1u) {
        v *= __ldg(param + static_cast<ulong>(b) * p.channels + c);
    } else {
        const ulong p_base = static_cast<ulong>(b) * p.channels * 2ull;
        const float sc = __ldg(param + p_base + c);
        const float sh = __ldg(param + p_base + p.channels + c);
        v = fmaf(v, 1.0f + sc, sh);
    }
    y[gid] = vision_apply_act(v, p.act_mode);
}

struct ConcatChannelsParams {
    uint batch;
    uint c1;
    uint c2;
    uint hw;
};

TENSA_KERNEL concat_channels_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* y,
    ConcatChannelsParams p
) {
    const uint gid = thread_position_in_grid().x;
    const uint c_tot = p.c1 + p.c2;
    const ulong total = static_cast<ulong>(p.batch) * c_tot * p.hw;
    if (static_cast<ulong>(gid) >= total) return;
    const uint pos = static_cast<uint>(static_cast<ulong>(gid) % p.hw);
    const ulong tmp = static_cast<ulong>(gid) / p.hw;
    const uint c = static_cast<uint>(tmp % c_tot);
    const uint batch_i = static_cast<uint>(tmp / c_tot);

    if (c < p.c1) {
        y[gid] = __ldg(a + (static_cast<ulong>(batch_i) * p.c1 + c) * p.hw + pos);
    } else {
        y[gid] = __ldg(b + (static_cast<ulong>(batch_i) * p.c2 + (c - p.c1)) * p.hw + pos);
    }
}

struct AddScaledParams {
    uint count;
    float alpha;
    float beta;
};

TENSA_KERNEL add_scaled_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* y,
    AddScaledParams p
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= p.count) return;
    y[gid] = fmaf(p.alpha, __ldg(a + gid), p.beta * __ldg(b + gid));
}

struct MhaSdpaParams {
    uint batch;
    uint num_heads;
    uint q_len;
    uint k_len;
    uint head_dim;
    float scale;
};

TENSA_KERNEL_BOUNDS(32, 8) mha_sdpa_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    MhaSdpaParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint qi = tgid.x;
    const uint bh = tgid.y;
    if (qi >= p.q_len || bh >= p.batch * p.num_heads) return;

    const uint lane = thread_index_in_simdgroup();
    const uint b = bh / p.num_heads;
    const uint h = bh % p.num_heads;
    const uint inner_dim = p.num_heads * p.head_dim;

    const float* q_ptr = q + (static_cast<ulong>(b) * p.q_len + qi) * inner_dim + h * p.head_dim;
    const float* k_base = k + static_cast<ulong>(b) * p.k_len * inner_dim + h * p.head_dim;
    const float* v_base = v + static_cast<ulong>(b) * p.k_len * inner_dim + h * p.head_dim;
    float* o_ptr = out + (static_cast<ulong>(b) * p.q_len + qi) * inner_dim + h * p.head_dim;

    float q_reg[16];
    float acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint n_chunks = (p.head_dim + 31u) >> 5;
    for (uint c = 0u; c < n_chunks; ++c) {
        const uint d = c * 32u + lane;
        q_reg[c] = (d < p.head_dim) ? __ldg(q_ptr + d) : 0.0f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint ki = 0u; ki < p.k_len; ++ki) {
        const float* k_ptr = k_base + static_cast<ulong>(ki) * inner_dim;
        const float* v_ptr = v_base + static_cast<ulong>(ki) * inner_dim;

        float dot_val = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            const uint d = c * 32u + lane;
            if (d < p.head_dim) {
                dot_val = fmaf(q_reg[c], __ldg(k_ptr + d), dot_val);
            }
        }
        const float score = simd_sum(dot_val) * p.scale;

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float w = expf(score - m_new);
        l_sum = fmaf(l_sum, alpha, w);
        for (uint c = 0u; c < n_chunks; ++c) {
            const uint d = c * 32u + lane;
            if (d < p.head_dim) {
                acc[c] = fmaf(acc[c], alpha, w * __ldg(v_ptr + d));
            }
        }
        m_max = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint c = 0u; c < n_chunks; ++c) {
        const uint d = c * 32u + lane;
        if (d < p.head_dim) {
            o_ptr[d] = acc[c] * inv_l;
        }
    }
}

/// Exact FP32 tiled FlashAttention-2 (`head_dim <= 128`, `(head_dim & 7) == 0`).
/// Symmetric ABI with `shaders/vision_f32.metal::mha_sdpa_fa2_f32`:
/// Grid: `(ceil(q_len / 16), batch * num_heads, 1)` blocks, Block: `(64, 1, 1)`.
TENSA_KERNEL mha_sdpa_fa2_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    MhaSdpaParams p
) {
    constexpr uint BQ = 16u;
    constexpr uint BK = 32u;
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

    const float* q_b = q + static_cast<ulong>(b) * p.q_len * inner_dim + h * p.head_dim;
    const float* k_b = k + static_cast<ulong>(b) * p.k_len * inner_dim + h * p.head_dim;
    const float* v_b = v + static_cast<ulong>(b) * p.k_len * inner_dim + h * p.head_dim;
    float* o_b = out + static_cast<ulong>(b) * p.q_len * inner_dim + h * p.head_dim;

    __shared__ float sK[BK * D_PAD];

    const uint sg_q0 = sg * 8u;
    const uint n_chunks = (p.head_dim + 31u) >> 5;
    float q_reg[8][4];
    float o_acc[8][4];
    float m_max[8];
    float l_sum[8];

    for (uint lr = 0u; lr < 8u; ++lr) {
        const uint gq = q_base + sg_q0 + lr;
        m_max[lr] = -INFINITY;
        l_sum[lr] = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            const uint d = c * 32u + lane;
            q_reg[lr][c] = (gq < p.q_len && d < p.head_dim)
                ? __ldg(q_b + static_cast<ulong>(gq) * inner_dim + d)
                : 0.0f;
            o_acc[lr][c] = 0.0f;
        }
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

        float s_row[8];
        float p_w[8][BK];
        for (uint lr = 0u; lr < 8u; ++lr) {
            float tile_max = -INFINITY;
            for (uint ki = 0u; ki < k_lim; ++ki) {
                float dot = 0.0f;
                for (uint c = 0u; c < n_chunks; ++c) {
                    const uint d = c * 32u + lane;
                    if (d < p.head_dim) {
                        dot = fmaf(q_reg[lr][c], sK[ki * D_PAD + d], dot);
                    }
                }
                const float sc = simd_sum(dot) * p.scale;
                p_w[lr][ki] = sc;
                tile_max = fmaxf(tile_max, sc);
            }
            const float pmax = m_max[lr];
            const float nmax = fmaxf(pmax, tile_max);
            const float alpha = (pmax == -INFINITY || nmax == -INFINITY) ? 0.0f : expf(pmax - nmax);
            float rsum = 0.0f;
            for (uint ki = 0u; ki < k_lim; ++ki) {
                const float pv = (nmax != -INFINITY) ? expf(p_w[lr][ki] - nmax) : 0.0f;
                p_w[lr][ki] = pv;
                rsum += pv;
            }
            m_max[lr] = nmax;
            l_sum[lr] = fmaf(l_sum[lr], alpha, rsum);
            s_row[lr] = alpha;
        }
        __syncthreads();

        for (uint idx = tid; idx < BK * p.head_dim; idx += 64u) {
            const uint r = idx / p.head_dim;
            const uint d = idx % p.head_dim;
            const uint gk = k0 + r;
            sK[r * D_PAD + d] = (r < k_lim)
                ? __ldg(v_b + static_cast<ulong>(gk) * inner_dim + d)
                : 0.0f;
        }
        __syncthreads();

        for (uint lr = 0u; lr < 8u; ++lr) {
            const float alpha = s_row[lr];
            for (uint c = 0u; c < n_chunks; ++c) {
                o_acc[lr][c] *= alpha;
            }
            for (uint ki = 0u; ki < k_lim; ++ki) {
                const float pv = p_w[lr][ki];
                for (uint c = 0u; c < n_chunks; ++c) {
                    const uint d = c * 32u + lane;
                    if (d < p.head_dim) {
                        o_acc[lr][c] = fmaf(pv, sK[ki * D_PAD + d], o_acc[lr][c]);
                    }
                }
            }
        }
        __syncthreads();
    }

    for (uint lr = 0u; lr < 8u; ++lr) {
        const uint gq = q_base + sg_q0 + lr;
        if (gq < p.q_len) {
            const float inv = (l_sum[lr] > 0.0f) ? (1.0f / l_sum[lr]) : 0.0f;
            for (uint c = 0u; c < n_chunks; ++c) {
                const uint d = c * 32u + lane;
                if (d < p.head_dim) {
                    o_b[static_cast<ulong>(gq) * inner_dim + d] = o_acc[lr][c] * inv;
                }
            }
        }
    }
}

/// Exact FP32 tiled FlashAttention-2 for wider heads (`128 < head_dim <= 256`, `(head_dim & 7) == 0`).
/// Symmetric ABI with `shaders/vision_f32.metal::mha_sdpa_fa2_d256_f32`:
/// Grid: `(ceil(q_len / 8), batch * num_heads, 1)` blocks, Block: `(32, 1, 1)`.
TENSA_KERNEL mha_sdpa_fa2_d256_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    MhaSdpaParams p
) {
    constexpr uint BQ = 8u;
    constexpr uint BK = 16u;
    constexpr uint D_PAD = 260u;

    const uint q_base = blockIdx.x * BQ;
    const uint bh = blockIdx.y;
    if (q_base >= p.q_len || bh >= p.batch * p.num_heads) return;

    const uint lane = threadIdx.x;
    const uint b = bh / p.num_heads;
    const uint h = bh % p.num_heads;
    const uint inner_dim = p.num_heads * p.head_dim;

    const float* q_b = q + static_cast<ulong>(b) * p.q_len * inner_dim + h * p.head_dim;
    const float* k_b = k + static_cast<ulong>(b) * p.k_len * inner_dim + h * p.head_dim;
    const float* v_b = v + static_cast<ulong>(b) * p.k_len * inner_dim + h * p.head_dim;
    float* o_b = out + static_cast<ulong>(b) * p.q_len * inner_dim + h * p.head_dim;

    __shared__ float sKV[BK * D_PAD];

    const uint n_chunks = (p.head_dim + 31u) >> 5;
    float q_reg[8][8];
    float o_acc[8][8];
    float m_max[8];
    float l_sum[8];

    for (uint lr = 0u; lr < BQ; ++lr) {
        const uint gq = q_base + lr;
        m_max[lr] = -INFINITY;
        l_sum[lr] = 0.0f;
        for (uint c = 0u; c < 8u; ++c) {
            const uint d = c * 32u + lane;
            q_reg[lr][c] = (gq < p.q_len && d < p.head_dim)
                ? __ldg(q_b + static_cast<ulong>(gq) * inner_dim + d)
                : 0.0f;
            o_acc[lr][c] = 0.0f;
        }
    }

    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        const uint k_lim = min(BK, p.k_len - k0);
        for (uint idx = lane; idx < BK * p.head_dim; idx += 32u) {
            const uint r = idx / p.head_dim;
            const uint d = idx % p.head_dim;
            const uint gk = k0 + r;
            sKV[r * D_PAD + d] = (r < k_lim)
                ? __ldg(k_b + static_cast<ulong>(gk) * inner_dim + d)
                : 0.0f;
        }
        __syncwarp();

        float s_row[BQ];
        float p_w[BQ][BK];
        for (uint lr = 0u; lr < BQ; ++lr) {
            float tile_max = -INFINITY;
            for (uint ki = 0u; ki < k_lim; ++ki) {
                float dot = 0.0f;
                for (uint c = 0u; c < n_chunks; ++c) {
                    const uint d = c * 32u + lane;
                    if (d < p.head_dim) dot = fmaf(q_reg[lr][c], sKV[ki * D_PAD + d], dot);
                }
                const float sc = simd_sum(dot) * p.scale;
                p_w[lr][ki] = sc;
                tile_max = fmaxf(tile_max, sc);
            }
            const float pmax = m_max[lr];
            const float nmax = fmaxf(pmax, tile_max);
            const float alpha = (pmax == -INFINITY || nmax == -INFINITY) ? 0.0f : expf(pmax - nmax);
            float rsum = 0.0f;
            for (uint ki = 0u; ki < k_lim; ++ki) {
                const float pv = (nmax != -INFINITY) ? expf(p_w[lr][ki] - nmax) : 0.0f;
                p_w[lr][ki] = pv;
                rsum += pv;
            }
            m_max[lr] = nmax;
            l_sum[lr] = fmaf(l_sum[lr], alpha, rsum);
            s_row[lr] = alpha;
        }
        __syncwarp();

        for (uint idx = lane; idx < BK * p.head_dim; idx += 32u) {
            const uint r = idx / p.head_dim;
            const uint d = idx % p.head_dim;
            const uint gk = k0 + r;
            sKV[r * D_PAD + d] = (r < k_lim)
                ? __ldg(v_b + static_cast<ulong>(gk) * inner_dim + d)
                : 0.0f;
        }
        __syncwarp();

        for (uint lr = 0u; lr < BQ; ++lr) {
            const float alpha = s_row[lr];
            if (alpha < 1.0f) {
                for (uint c = 0u; c < n_chunks; ++c) o_acc[lr][c] *= alpha;
            }
            for (uint ki = 0u; ki < k_lim; ++ki) {
                const float pv = p_w[lr][ki];
                for (uint c = 0u; c < n_chunks; ++c) {
                    const uint d = c * 32u + lane;
                    if (d < p.head_dim) o_acc[lr][c] = fmaf(pv, sKV[ki * D_PAD + d], o_acc[lr][c]);
                }
            }
        }
        __syncwarp();
    }

    for (uint lr = 0u; lr < BQ; ++lr) {
        const uint gq = q_base + lr;
        if (gq < p.q_len) {
            const float inv = (l_sum[lr] > 0.0f) ? (1.0f / l_sum[lr]) : 0.0f;
            for (uint c = 0u; c < n_chunks; ++c) {
                const uint d = c * 32u + lane;
                if (d < p.head_dim) o_b[static_cast<ulong>(gq) * inner_dim + d] = o_acc[lr][c] * inv;
            }
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
/// SM75+ Tensor Core FlashAttention-2 FP32 forward (`head_dim % 64 == 0`).
/// Symmetric Grid/Block ABI with `shaders/vision_f32.metal::mha_sdpa_fa2_nax_f32`:
/// Grid: `(ceil(head_dim / 256), ceil(q_len / 32), batch * num_heads)`, Block: `(128, 1, 1)`.
TENSA_KERNEL_BOUNDS(128, 2) mha_sdpa_fa2_nax_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    MhaSdpaParams p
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

    __shared__ ushort sA[BQ * D_PAD];     // 4,352 B
    __shared__ ushort sB[BK * D_PAD];     // 4,352 B
    __shared__ ushort sV_T[128 * K_PAD];  // 9,216 B
    __shared__ ushort sP[BQ * K_PAD];     // 2,304 B
    __shared__ float sS[BQ * K_PAD];      // 4,608 B
    __shared__ float sRowMax[BQ];
    __shared__ float sRowSum[BQ];
    __shared__ float sAlpha[BQ];

    if (tid < BQ) {
        sRowMax[tid] = -INFINITY;
        sRowSum[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    __syncthreads();

    float o_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt)
#pragma unroll
        for (int r = 0; r < 4; ++r)
            o_acc[nt][r] = 0.0f;

    const uint wm_s = (warp_id >> 1) * 16u;
    const uint wn_s = (warp_id & 1u) * 16u;
    const uint wn_d = (warp_id & 1u) * 128u;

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
                float alpha = (m_cur > -INFINITY && m_blk > -INFINITY) ? expf(m_cur - m_blk) : 0.0f;
                l_cur *= alpha;
                for (uint c = 0u; c < BK; ++c) {
                    float pv = (c < k_lim && m_blk > -INFINITY) ? expf(sS[tid * K_PAD + c] - m_blk) : 0.0f;
                    sP[tid * K_PAD + c] = tensa_f32_to_tc_smem(pv);
                    l_cur += pv;
                }
                sRowMax[tid] = m_blk;
                sRowSum[tid] = l_cur;
                sAlpha[tid] = alpha;
            } else {
                for (uint c = 0u; c < BK; ++c) sP[tid * K_PAD + c] = 0u;
                sAlpha[tid] = 1.0f;
            }
        }
        __syncthreads();

        if (k0 > 0u) {
            const float a0 = sAlpha[wm_s + gid];
            const float a1 = sAlpha[wm_s + gid + 8u];
            if (a0 < 1.0f || a1 < 1.0f) {
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    o_acc[nt][0] *= a0;
                    o_acc[nt][1] *= a0;
                    o_acc[nt][2] *= a1;
                    o_acc[nt][3] *= a1;
                }
            }
        }

        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            uint d_half_off = half_idx * 128u;
            if (d_half_off >= d_chunk) break;
            for (uint idx = tid; idx < BK * 128u; idx += 128u) {
                uint lk = idx >> 7;
                uint ld = idx & 127u;
                uint kj = k0 + lk;
                uint gd = d_start + d_half_off + ld;
                sV_T[ld * K_PAD + lk] = (kj < p.k_len && gd < hd)
                    ? tensa_f32_to_tc_smem(__ldg(v + kv_batch + static_cast<ulong>(kj) * inner_dim + gd))
                    : 0u;
            }
            __syncthreads();

            if (wn_d == d_half_off) {
#pragma unroll
                for (uint kk = 0u; kk < BK; kk += 16u) {
                    uint c0 = kk + tid4 * 2u;
                    uint c1 = c0 + 8u;
                    const ushort* ap0 = sP + (wm_s + gid) * K_PAD;
                    const ushort* ap1 = sP + (wm_s + gid + 8u) * K_PAD;
                    uint af[4] = {
                        tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                        tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                        tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                        tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
                    };
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        const ushort* bp = sV_T + (static_cast<uint>(nt) * 8u + gid) * K_PAD;
                        uint bf[2] = {
                            tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                            tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                        };
                        tensa_mma_m16n8k16_tc(o_acc[nt], af, bf, o_acc[nt]);
                    }
                }
            }
            __syncthreads();
        }
    }

    const uint r0 = wm_s + gid;
    const uint r1 = r0 + 8u;
    const uint gr0 = q_start + r0;
    const uint gr1 = q_start + r1;
    const float inv0 = (sRowSum[r0] > 0.0f) ? (1.0f / sRowSum[r0]) : 0.0f;
    const float inv1 = (sRowSum[r1] > 0.0f) ? (1.0f / sRowSum[r1]) : 0.0f;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const uint gd0 = d_start + wn_d + static_cast<uint>(nt) * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < p.q_len) {
            float* dst = out + q_batch + static_cast<ulong>(gr0) * inner_dim;
            if (gd0 < hd) dst[gd0] = o_acc[nt][0] * inv0;
            if (gd1 < hd) dst[gd1] = o_acc[nt][1] * inv0;
        }
        if (gr1 < p.q_len) {
            float* dst = out + q_batch + static_cast<ulong>(gr1) * inner_dim;
            if (gd0 < hd) dst[gd0] = o_acc[nt][2] * inv1;
            if (gd1 < hd) dst[gd1] = o_acc[nt][3] * inv1;
        }
    }
}
#endif

TENSA_KERNEL nchw_f32_to_nhwc_bf16(
    TENSA_GRID_PARAM,
    const float* x,
    bf16_t* y,
    LayoutPermuteParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.batch) * static_cast<ulong>(p.channels) * static_cast<ulong>(p.hw);
    if (static_cast<ulong>(gid) >= total) return;
    const uint c = static_cast<uint>(static_cast<ulong>(gid) % static_cast<ulong>(p.channels));
    const ulong tmp = static_cast<ulong>(gid) / static_cast<ulong>(p.channels);
    const uint pos = static_cast<uint>(tmp % static_cast<ulong>(p.hw));
    const uint b = static_cast<uint>(tmp / static_cast<ulong>(p.hw));
    const ulong src = (static_cast<ulong>(b) * static_cast<ulong>(p.channels) + static_cast<ulong>(c))
        * static_cast<ulong>(p.hw) + static_cast<ulong>(pos);
    y[gid] = f32_to_bf16(__ldg(x + src));
}

TENSA_KERNEL group_norm_nhwc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const float* weight,
    const float* bias,
    bf16_t* y,
    GroupNormParams p
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint total_groups = p.batch * p.num_groups;
    if (tgid >= total_groups) return;

    const uint b = tgid / p.num_groups;
    const uint g = tgid % p.num_groups;
    const uint c_per_g = p.channels / p.num_groups;
    const uint c_start = g * c_per_g;
    const ulong group_elems = static_cast<ulong>(c_per_g) * static_cast<ulong>(p.hw);
    const ulong batch_base = static_cast<ulong>(b) * static_cast<ulong>(p.hw) * static_cast<ulong>(p.channels);

    __shared__ float s_sum[256];
    __shared__ float s_sq[256];

    float l_sum = 0.0f;
    float l_sq = 0.0f;
    for (ulong i = static_cast<ulong>(tid); i < group_elems; i += 256ull) {
        const uint lc = static_cast<uint>(i % static_cast<ulong>(c_per_g));
        const uint pos = static_cast<uint>(i / static_cast<ulong>(c_per_g));
        const float v = bf16_to_f32(__ldg(x + batch_base + static_cast<ulong>(pos) * static_cast<ulong>(p.channels) + static_cast<ulong>(c_start + lc)));
        l_sum += v;
        l_sq += v * v;
    }
    s_sum[tid] = l_sum;
    s_sq[tid] = l_sq;
    __syncthreads();

    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sq[tid] += s_sq[tid + s];
        }
        __syncthreads();
    }

    const float inv_n = 1.0f / static_cast<float>(group_elems);
    const float mean = s_sum[0] * inv_n;
    const float var = fmaxf(s_sq[0] * inv_n - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + p.eps);

    for (ulong i = static_cast<ulong>(tid); i < group_elems; i += 256ull) {
        const uint lc = static_cast<uint>(i % static_cast<ulong>(c_per_g));
        const uint pos = static_cast<uint>(i / static_cast<ulong>(c_per_g));
        const uint c = c_start + lc;
        const ulong idx = batch_base + static_cast<ulong>(pos) * static_cast<ulong>(p.channels) + static_cast<ulong>(c);
        float v = (bf16_to_f32(__ldg(x + idx)) - mean) * inv_std;
        if (p.has_affine != 0u) {
            v = v * __ldg(weight + c) + __ldg(bias + c);
        }
        y[idx] = f32_to_bf16(vision_apply_act(v, p.act_mode));
    }
}

struct ChannelModResParams {
    uint batch;
    uint channels;
    uint hw;
    uint mode;
    uint has_residual;
    uint act_mode;
};

TENSA_KERNEL channel_modulate_residual_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* param,
    const float* residual,
    float* y,
    ChannelModResParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.batch) * static_cast<ulong>(p.channels) * static_cast<ulong>(p.hw);
    if (static_cast<ulong>(gid) >= total) return;
    const ulong bc = static_cast<ulong>(gid) / static_cast<ulong>(p.hw);
    const uint c = static_cast<uint>(bc % static_cast<ulong>(p.channels));
    const uint b = static_cast<uint>(bc / static_cast<ulong>(p.channels));

    float v = __ldg(x + gid);
    if (p.mode == 0u) {
        v = v + __ldg(param + static_cast<ulong>(b) * static_cast<ulong>(p.channels) + static_cast<ulong>(c));
    } else if (p.mode == 1u) {
        v = v * __ldg(param + static_cast<ulong>(b) * static_cast<ulong>(p.channels) + static_cast<ulong>(c));
    } else {
        const ulong base = static_cast<ulong>(b) * static_cast<ulong>(2u * p.channels);
        const float scale = __ldg(param + base + static_cast<ulong>(c));
        const float shift = __ldg(param + base + static_cast<ulong>(p.channels) + static_cast<ulong>(c));
        v = v * (1.0f + scale) + shift;
    }
    if (p.has_residual != 0u) {
        v += __ldg(residual + gid);
    }
    y[gid] = vision_apply_act(v, p.act_mode);
}

TENSA_KERNEL channel_modulate_residual_nhwc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const float* param,
    const bf16_t* residual,
    bf16_t* y,
    ChannelModResParams p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.batch) * static_cast<ulong>(p.channels) * static_cast<ulong>(p.hw);
    if (static_cast<ulong>(gid) >= total) return;
    const uint c = static_cast<uint>(static_cast<ulong>(gid) % static_cast<ulong>(p.channels));
    const ulong tmp = static_cast<ulong>(gid) / static_cast<ulong>(p.channels);
    const uint b = static_cast<uint>(tmp / static_cast<ulong>(p.hw));

    float v = bf16_to_f32(__ldg(x + gid));
    if (p.mode == 0u) {
        v = v + __ldg(param + static_cast<ulong>(b) * static_cast<ulong>(p.channels) + static_cast<ulong>(c));
    } else if (p.mode == 1u) {
        v = v * __ldg(param + static_cast<ulong>(b) * static_cast<ulong>(p.channels) + static_cast<ulong>(c));
    } else {
        const ulong base = static_cast<ulong>(b) * static_cast<ulong>(2u * p.channels);
        const float scale = __ldg(param + base + static_cast<ulong>(c));
        const float shift = __ldg(param + base + static_cast<ulong>(p.channels) + static_cast<ulong>(c));
        v = v * (1.0f + scale) + shift;
    }
    if (p.has_residual != 0u) {
        v += bf16_to_f32(__ldg(residual + gid));
    }
    y[gid] = f32_to_bf16(vision_apply_act(v, p.act_mode));
}

struct DequantConvW8Params {
    uint c_out;
    uint k_dim;
};

TENSA_KERNEL dequant_conv_w8_to_bf16(
    TENSA_GRID_PARAM,
    const signed char* w_i8,
    const float* w_scale,
    bf16_t* w_bf16,
    DequantConvW8Params p
) {
    const uint gid = thread_position_in_grid().x;
    const ulong total = static_cast<ulong>(p.c_out) * static_cast<ulong>(p.k_dim);
    if (static_cast<ulong>(gid) >= total) return;
    const uint n = static_cast<uint>(static_cast<ulong>(gid) / static_cast<ulong>(p.k_dim));
    w_bf16[gid] = f32_to_bf16(static_cast<float>(static_cast<int>(__ldg(w_i8 + gid))) * __ldg(w_scale + n));
}

// ============================================================================
// A100/H100 Coalesced SMEM-Tiled Layout Permute, Im2Col & Register-Resident FA2
// ============================================================================

/// 32x32 SMEM bank-conflict-free coalesced transpose: NCHW `[B, C, HW]` -> NHWC `[B, HW, C]`.
/// Grid: `(ceil(hw / 32), ceil(channels / 32), batch)`, Block: `(32, 8, 1)`.
TENSA_KERNEL_BOUNDS(256, 4) nchw_to_nhwc_tiled_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    LayoutPermuteParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint pos_base = tgid.x * 32u;
    const uint c_base = tgid.y * 32u;
    const uint b = tgid.z;
    if (b >= p.batch || pos_base >= p.hw || c_base >= p.channels) return;

    __shared__ float sTile[32][33];
    const uint tx = threadIdx.x;
    const uint ty = threadIdx.y;

    const ulong x_b = static_cast<ulong>(b) * p.channels * p.hw;
    const uint r_pos = pos_base + tx;
    if (r_pos < p.hw) {
#pragma unroll
        for (uint i = 0u; i < 32u; i += 8u) {
            const uint dc = ty + i;
            const uint c = c_base + dc;
            if (c < p.channels) {
                sTile[dc][tx] = __ldg(x + x_b + static_cast<ulong>(c) * p.hw + r_pos);
            }
        }
    }
    __syncthreads();

    const ulong y_b = static_cast<ulong>(b) * p.hw * p.channels;
    const uint w_c = c_base + tx;
    if (w_c < p.channels) {
#pragma unroll
        for (uint i = 0u; i < 32u; i += 8u) {
            const uint dpos = ty + i;
            const uint pos = pos_base + dpos;
            if (pos < p.hw) {
                y[y_b + static_cast<ulong>(pos) * p.channels + w_c] = sTile[tx][dpos];
            }
        }
    }
}

/// 32x32 SMEM bank-conflict-free coalesced transpose with fused activation:
/// NHWC `[B, HW, C]` -> NCHW `[B, C, HW]`.
/// Grid: `(ceil(channels / 32), ceil(hw / 32), batch)`, Block: `(32, 8, 1)`.
TENSA_KERNEL_BOUNDS(256, 4) nhwc_to_nchw_tiled_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    LayoutPermuteParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint c_base = tgid.x * 32u;
    const uint pos_base = tgid.y * 32u;
    const uint b = tgid.z;
    if (b >= p.batch || c_base >= p.channels || pos_base >= p.hw) return;

    __shared__ float sTile[32][33];
    const uint tx = threadIdx.x;
    const uint ty = threadIdx.y;

    const ulong x_b = static_cast<ulong>(b) * p.hw * p.channels;
    const uint r_c = c_base + tx;
    if (r_c < p.channels) {
#pragma unroll
        for (uint i = 0u; i < 32u; i += 8u) {
            const uint dpos = ty + i;
            const uint pos = pos_base + dpos;
            if (pos < p.hw) {
                sTile[dpos][tx] = __ldg(x + x_b + static_cast<ulong>(pos) * p.channels + r_c);
            }
        }
    }
    __syncthreads();

    const ulong y_b = static_cast<ulong>(b) * p.channels * p.hw;
    const uint w_pos = pos_base + tx;
    if (w_pos < p.hw) {
#pragma unroll
        for (uint i = 0u; i < 32u; i += 8u) {
            const uint dc = ty + i;
            const uint c = c_base + dc;
            if (c < p.channels) {
                y[y_b + static_cast<ulong>(c) * p.hw + w_pos] =
                    vision_apply_act(sTile[tx][dc], p.act_mode);
            }
        }
    }
}

/// 32x32 SMEM coalesced NCHW FP32 -> NHWC BF16 transpose.
/// Grid: `(ceil(hw / 32), ceil(channels / 32), batch)`, Block: `(32, 8, 1)`.
TENSA_KERNEL_BOUNDS(256, 4) nchw_f32_to_nhwc_bf16_tiled(
    TENSA_GRID_PARAM,
    const float* x,
    bf16_t* y,
    LayoutPermuteParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint pos_base = tgid.x * 32u;
    const uint c_base = tgid.y * 32u;
    const uint b = tgid.z;
    if (b >= p.batch || pos_base >= p.hw || c_base >= p.channels) return;

    __shared__ bf16_t sTile[32][33];
    const uint tx = threadIdx.x;
    const uint ty = threadIdx.y;

    const ulong x_b = static_cast<ulong>(b) * p.channels * p.hw;
    const uint r_pos = pos_base + tx;
    if (r_pos < p.hw) {
#pragma unroll
        for (uint i = 0u; i < 32u; i += 8u) {
            const uint dc = ty + i;
            const uint c = c_base + dc;
            if (c < p.channels) {
                sTile[dc][tx] = f32_to_bf16(__ldg(x + x_b + static_cast<ulong>(c) * p.hw + r_pos));
            }
        }
    }
    __syncthreads();

    const ulong y_b = static_cast<ulong>(b) * p.hw * p.channels;
    const uint w_c = c_base + tx;
    if (w_c < p.channels) {
#pragma unroll
        for (uint i = 0u; i < 32u; i += 8u) {
            const uint dpos = ty + i;
            const uint pos = pos_base + dpos;
            if (pos < p.hw) {
                y[y_b + static_cast<ulong>(pos) * p.channels + w_c] = sTile[tx][dpos];
            }
        }
    }
}

/// 32x32 SMEM coalesced NHWC BF16 -> NCHW FP32 transpose with fused activation.
/// Grid: `(ceil(channels / 32), ceil(hw / 32), batch)`, Block: `(32, 8, 1)`.
TENSA_KERNEL_BOUNDS(256, 4) nhwc_bf16_to_nchw_f32_tiled(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    float* y,
    LayoutPermuteParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint c_base = tgid.x * 32u;
    const uint pos_base = tgid.y * 32u;
    const uint b = tgid.z;
    if (b >= p.batch || c_base >= p.channels || pos_base >= p.hw) return;

    __shared__ float sTile[32][33];
    const uint tx = threadIdx.x;
    const uint ty = threadIdx.y;

    const ulong x_b = static_cast<ulong>(b) * p.hw * p.channels;
    const uint r_c = c_base + tx;
    if (r_c < p.channels) {
#pragma unroll
        for (uint i = 0u; i < 32u; i += 8u) {
            const uint dpos = ty + i;
            const uint pos = pos_base + dpos;
            if (pos < p.hw) {
                sTile[dpos][tx] = bf16_to_f32(__ldg(x + x_b + static_cast<ulong>(pos) * p.channels + r_c));
            }
        }
    }
    __syncthreads();

    const ulong y_b = static_cast<ulong>(b) * p.channels * p.hw;
    const uint w_pos = pos_base + tx;
    if (w_pos < p.hw) {
#pragma unroll
        for (uint i = 0u; i < 32u; i += 8u) {
            const uint dc = ty + i;
            const uint c = c_base + dc;
            if (c < p.channels) {
                y[y_b + static_cast<ulong>(c) * p.hw + w_pos] =
                    vision_apply_act(sTile[tx][dc], p.act_mode);
            }
        }
    }
}

/// 32x32 SMEM coalesced general `im2col`: NCHW `[B, Cin, Hin, Win]` -> `[B*Hout*Wout, Cin*kh*kw]`.
/// Read phase coalesces across spatial pixels `pos` (fixed `(c, kh_i, kw_i)`);
/// write phase coalesces across `k_idx` (fixed `row`).
/// Grid: `(ceil(hw_out / 32), ceil(k_dim / 32), batch)`, Block: `(32, 8, 1)`.
TENSA_KERNEL_BOUNDS(256, 4) im2col_nchw_tiled_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* col,
    Im2ColParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint hw_out = p.h_out * p.w_out;
    const uint k_dim = p.c_in * p.kh * p.kw;
    const uint pos_base = tgid.x * 32u;
    const uint k_base = tgid.y * 32u;
    const uint b = tgid.z;
    if (b >= p.batch || pos_base >= hw_out || k_base >= k_dim) return;

    __shared__ float sTile[32][33];
    const uint tx = threadIdx.x;
    const uint ty = threadIdx.y;

    const uint r_pos = pos_base + tx;
    const bool pos_ok = (r_pos < hw_out);
    const uint oh = pos_ok ? (r_pos / p.w_out) : 0u;
    const uint ow = pos_ok ? (r_pos - oh * p.w_out) : 0u;
    const int ih0 = static_cast<int>(oh * p.sh) - static_cast<int>(p.ph);
    const int iw0 = static_cast<int>(ow * p.sw) - static_cast<int>(p.pw);
    const ulong x_b = static_cast<ulong>(b) * p.c_in;

#pragma unroll
    for (uint i = 0u; i < 32u; i += 8u) {
        const uint dk = ty + i;
        const uint k_idx = k_base + dk;
        if (k_idx < k_dim && pos_ok) {
            const uint kw_i = k_idx % p.kw;
            const uint tmp_k = k_idx / p.kw;
            const uint kh_i = tmp_k % p.kh;
            const uint c = tmp_k / p.kh;
            const int ih = ih0 + static_cast<int>(kh_i);
            const int iw = iw0 + static_cast<int>(kw_i);
            float val = 0.0f;
            if (ih >= 0 && ih < static_cast<int>(p.h_in) && iw >= 0 && iw < static_cast<int>(p.w_in)) {
                const ulong x_idx = ((x_b + c) * p.h_in + static_cast<uint>(ih)) * p.w_in + static_cast<uint>(iw);
                val = __ldg(x + x_idx);
            }
            sTile[dk][tx] = val;
        }
    }
    __syncthreads();

    const uint w_k = k_base + tx;
    if (w_k < k_dim) {
        const ulong row_b = static_cast<ulong>(b) * hw_out;
#pragma unroll
        for (uint i = 0u; i < 32u; i += 8u) {
            const uint dpos = ty + i;
            const uint pos = pos_base + dpos;
            if (pos < hw_out) {
                col[(row_b + pos) * k_dim + w_k] = sTile[tx][dpos];
            }
        }
    }
}

/// Specialized 3x3 stride=1 coalesced SMEM-halo `im2col` (any `ph, pw`):
/// loads each input pixel ONCE from HBM3 into a 3-row SMEM halo (9x fewer global reads than
/// general `im2col`) and writes 100%-coalesced `col[row, k_idx]` rows.
/// Grid: `(ceil(w_out / 32), ceil(c_in / 16), batch * h_out)`, Block: `(256, 1, 1)`.
TENSA_KERNEL_BOUNDS(256, 4) im2col_nchw_3x3_s1_tiled_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* col,
    Im2ColParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint ow_base = tgid.x * 32u;
    const uint c_base = tgid.y * 16u;
    const uint bh = tgid.z;
    if (bh >= p.batch * p.h_out || ow_base >= p.w_out || c_base >= p.c_in) return;

    const uint b = bh / p.h_out;
    const uint oh = bh - b * p.h_out;
    const uint c_valid = min(16u, p.c_in - c_base);
    const uint ow_valid = min(32u, p.w_out - ow_base);
    const uint k_span = c_valid * 9u;
    const ulong k_dim = static_cast<ulong>(p.c_in) * 9ull;

    const uint tid = threadIdx.x;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;

    // 3 input rows x 16 channels x 34 halo columns = 6,528 B SMEM (fits 16+ blocks/SM).
    __shared__ float sIn[3][16][34];

    const int iw_min = static_cast<int>(ow_base) - static_cast<int>(p.pw);
    const ulong b_off = static_cast<ulong>(b) * p.c_in;

    // Coalesced load: 8 warps load 3 * 16 = 48 (ky, dc) strips of 34 contiguous pixels.
    for (uint strip = warp_id; strip < 3u * c_valid; strip += 8u) {
        const uint ky = strip / c_valid;
        const uint dc = strip - ky * c_valid;
        const int ih = static_cast<int>(oh + ky) - static_cast<int>(p.ph);
        const bool h_ok = (ih >= 0 && ih < static_cast<int>(p.h_in));
        const ulong row_base = h_ok
            ? ((b_off + c_base + dc) * p.h_in + static_cast<uint>(ih)) * p.w_in
            : 0ull;
        for (uint dx = lane; dx < 34u; dx += 32u) {
            const int iw = iw_min + static_cast<int>(dx);
            sIn[ky][dc][dx] = (h_ok && iw >= 0 && iw < static_cast<int>(p.w_in))
                ? __ldg(x + row_base + static_cast<uint>(iw))
                : 0.0f;
        }
    }
    __syncthreads();

    // Coalesced write: 8 warps write 32 output rows along contiguous `k_idx` (`c_valid * 9`).
    const ulong row_h_base = (static_cast<ulong>(b) * p.h_out + oh) * p.w_out + ow_base;
    const ulong k_base_off = static_cast<ulong>(c_base) * 9ull;
    const bool vec4_ok = (k_span == 144u)
        && ((k_dim & 3ull) == 0ull)
        && ((reinterpret_cast<size_t>(col) & 15u) == 0u);
    if (vec4_ok) {
        for (uint dow = warp_id; dow < ow_valid; dow += 8u) {
            float4* dst4 = reinterpret_cast<float4*>(
                col + (row_h_base + dow) * k_dim + k_base_off);
            for (uint q = lane; q < 36u; q += 32u) {
                const uint k0 = q * 4u;
                float vals[4];
#pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint kk = k0 + j;
                    const uint dc = kk / 9u;
                    const uint rem = kk - dc * 9u;
                    const uint ky = rem / 3u;
                    const uint kx = rem - ky * 3u;
                    vals[j] = sIn[ky][dc][dow + kx];
                }
                dst4[q] = make_float4(vals[0], vals[1], vals[2], vals[3]);
            }
        }
    } else {
        for (uint dow = warp_id; dow < ow_valid; dow += 8u) {
            float* dst = col + (row_h_base + dow) * k_dim + k_base_off;
            for (uint kk = lane; kk < k_span; kk += 32u) {
                const uint dc = kk / 9u;
                const uint rem = kk - dc * 9u;
                const uint ky = rem / 3u;
                const uint kx = rem - ky * 3u;
                dst[kk] = sIn[ky][dc][dow + kx];
            }
        }
    }
}

/// 32x32 SMEM coalesced general `im2col` FP32 -> BF16.
/// Grid: `(ceil(hw_out / 32), ceil(k_dim / 32), batch)`, Block: `(32, 8, 1)`.
TENSA_KERNEL_BOUNDS(256, 4) im2col_nchw_tiled_f32_to_bf16(
    TENSA_GRID_PARAM,
    const float* x,
    bf16_t* col,
    Im2ColParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint hw_out = p.h_out * p.w_out;
    const uint k_dim = p.c_in * p.kh * p.kw;
    const uint pos_base = tgid.x * 32u;
    const uint k_base = tgid.y * 32u;
    const uint b = tgid.z;
    if (b >= p.batch || pos_base >= hw_out || k_base >= k_dim) return;

    __shared__ bf16_t sTile[32][33];
    const uint tx = threadIdx.x;
    const uint ty = threadIdx.y;

    const uint r_pos = pos_base + tx;
    const bool pos_ok = (r_pos < hw_out);
    const uint oh = pos_ok ? (r_pos / p.w_out) : 0u;
    const uint ow = pos_ok ? (r_pos - oh * p.w_out) : 0u;
    const int ih0 = static_cast<int>(oh * p.sh) - static_cast<int>(p.ph);
    const int iw0 = static_cast<int>(ow * p.sw) - static_cast<int>(p.pw);
    const ulong x_b = static_cast<ulong>(b) * p.c_in;

#pragma unroll
    for (uint i = 0u; i < 32u; i += 8u) {
        const uint dk = ty + i;
        const uint k_idx = k_base + dk;
        if (k_idx < k_dim && pos_ok) {
            const uint kw_i = k_idx % p.kw;
            const uint tmp_k = k_idx / p.kw;
            const uint kh_i = tmp_k % p.kh;
            const uint c = tmp_k / p.kh;
            const int ih = ih0 + static_cast<int>(kh_i);
            const int iw = iw0 + static_cast<int>(kw_i);
            float val = 0.0f;
            if (ih >= 0 && ih < static_cast<int>(p.h_in) && iw >= 0 && iw < static_cast<int>(p.w_in)) {
                const ulong x_idx = ((x_b + c) * p.h_in + static_cast<uint>(ih)) * p.w_in + static_cast<uint>(iw);
                val = __ldg(x + x_idx);
            }
            sTile[dk][tx] = f32_to_bf16(val);
        }
    }
    __syncthreads();

    const uint w_k = k_base + tx;
    if (w_k < k_dim) {
        const ulong row_b = static_cast<ulong>(b) * hw_out;
#pragma unroll
        for (uint i = 0u; i < 32u; i += 8u) {
            const uint dpos = ty + i;
            const uint pos = pos_base + dpos;
            if (pos < hw_out) {
                col[(row_b + pos) * k_dim + w_k] = sTile[tx][dpos];
            }
        }
    }
}

/// Coalesced warp-shared-offset 3x3 `deform_im2col` (CUDA fast path).
/// Each block handles `32` spatial positions (`tx`) x `8` channels (`ty`), loading the 18 offsets
/// ONCE into SMEM (8x fewer offset reads), sampling `x` with L1 locality, and transposing into
/// SMEM for 100%-coalesced writes to `col[row, c*9 + k9]`.
/// Grid: `(ceil(hw / 32), ceil(c_in / 8), batch)`, Block: `(32, 8, 1)`.
TENSA_KERNEL_BOUNDS(256, 4) deform_im2col_3x3_tiled_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* offset,
    float* col,
    DeformIm2ColParams p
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
    const uint oh = pos_ok ? (pos / p.w) : 0u;
    const uint ow = pos_ok ? (pos - oh * p.w) : 0u;
    const uint c_valid = min(8u, p.c_in - c_base);
    const uint pos_valid = min(32u, hw - pos_base);
    const ulong k_dim = static_cast<ulong>(p.c_in) * 9ull;

    // 18 offsets x 32 spatial positions = 2,304 B SMEM.
    __shared__ float sOff[18][32];
    const ulong off_b = static_cast<ulong>(b) * 18ull * hw;
    for (uint ch = ty; ch < 18u; ch += 8u) {
        sOff[ch][tx] = pos_ok ? __ldg(offset + off_b + static_cast<ulong>(ch) * hw + pos) : 0.0f;
    }
    __syncthreads();

    // 32 spatial rows x 72 cols (8 channels * 9 taps) padded to 73 = 9,344 B SMEM.
    __shared__ float sCol[32][73];
    if (ty < c_valid && pos_ok) {
        const float* x_plane = x + (static_cast<ulong>(b) * p.c_in + (c_base + ty)) * hw;
        const uint col_off = ty * 9u;
#pragma unroll
        for (uint k9 = 0u; k9 < 9u; ++k9) {
            const uint kh_i = k9 / 3u;
            const uint kw_i = k9 - kh_i * 3u;
            const float fy = static_cast<float>(static_cast<int>(oh + kh_i) - 1) + sOff[2u * k9][tx];
            const float fx = static_cast<float>(static_cast<int>(ow + kw_i) - 1) + sOff[2u * k9 + 1u][tx];
            sCol[tx][col_off + k9] = bilinear_sample_nchw(x_plane, p.h, p.w, fy, fx);
        }
    }
    __syncthreads();

    // 8 warps write `pos_valid` rows contiguously along `k_idx = c_base*9 .. + c_valid*9`.
    const uint k_span = c_valid * 9u;
    const ulong row_b = static_cast<ulong>(b) * hw + pos_base;
    const ulong k_base = static_cast<ulong>(c_base) * 9ull;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    for (uint dp = warp_id; dp < pos_valid; dp += 8u) {
        float* dst = col + (row_b + dp) * k_dim + k_base;
        for (uint kk = lane; kk < k_span; kk += 32u) {
            dst[kk] = sCol[dp][kk];
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
/// SM80+ (Ampere/Ada/Hopper) register-resident FlashAttention-2 forward (`head_dim <= MAX_D`,
/// `BQ = 64`, `BK` in `{32, 64}`):
/// - `float4` vectorized global loads + single-instruction SM80+ `cvt.rn.bf16x2.f32`
/// - Row-major `sK`/`sV` with hardware `ldmatrix.x2` & `ldmatrix.x2.trans` (zero `sV_T` transpose)
/// - Base-2 SFU `__exp2f` softmax (8x faster than IEEE `expf`)
/// - Optional `lse_out` write (`WRITE_LSE=true`) to eliminate Pass 1 of FlashAttention-2 backward.
/// Grid: `(1, ceil(q_len / 64), batch * num_heads)`, Block: `(128, 1, 1)`.
template <uint MAX_D, uint BK, bool WRITE_LSE>
__device__ __forceinline__ void mha_sdpa_fa2_reg_impl(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    float* lse_out,
    MhaSdpaParams p,
    uint3 tgid
) {
    constexpr uint BQ = 64u;
    constexpr uint D_PAD = MAX_D + 8u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint D_TILES = MAX_D / 8u;
    constexpr uint N_TILES = BK / 8u;
    constexpr uint K_STEPS = BK / 16u;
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
    const float scale_log2e = p.scale * LOG2E;

    const uint wq_base = q_start + warp_id * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;

    uint q_frag[K_D_STEPS][4];
    auto load_q2 = [&](uint gr, uint d) -> uint {
        if (gr >= p.q_len) return 0u;
        const float* row = q + q_batch + static_cast<ulong>(gr) * inner_dim;
        const float lo = (d < hd) ? __ldg(row + d) : 0.0f;
        const float hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0.0f;
        return tensa_f32x2_to_bf16x2(lo, hi);
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        q_frag[dk][0] = load_q2(gr0, d0);
        q_frag[dk][1] = load_q2(gr1, d0);
        q_frag[dk][2] = load_q2(gr0, d1);
        q_frag[dk][3] = load_q2(gr1, d1);
    }

    __shared__ __align__(16) ushort sK[BK * D_PAD];
    __shared__ __align__(16) ushort sV[BK * D_PAD];

    const bool vec4_kv = ((hd & 3u) == 0u)
        && ((inner_dim & 3ull) == 0ull)
        && ((reinterpret_cast<size_t>(k + kv_batch) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(v + kv_batch) & 15u) == 0u);
    const uint d4_max = MAX_D >> 2;
    const uint hd4 = hd >> 2;

    float o_acc[D_TILES][4];
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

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

        float s_acc[N_TILES][4];
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            s_acc[ni][0] = 0.0f;
            s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f;
            s_acc[ni][3] = 0.0f;
        }

#pragma unroll
        for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
            const uint k_col = dk * 16u + ldm_sub * 8u;
#pragma unroll
            for (uint ni = 0u; ni < N_TILES; ++ni) {
                uint bf[2];
                tensa_ldmatrix_x2(bf, sK + (ni * 8u + ldm_r8) * D_PAD + k_col);
                tensa_mma_m16n8k16_bf16(s_acc[ni], q_frag[dk], bf, s_acc[ni]);
            }
        }

        float m0_blk = -INFINITY;
        float m1_blk = -INFINITY;
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            const uint c0 = ni * 8u + tid4 * 2u;
            const uint c1 = c0 + 1u;
            const bool ok0 = (k0 + c0 < p.k_len);
            const bool ok1 = (k0 + c1 < p.k_len);
            s_acc[ni][0] = ok0 ? (s_acc[ni][0] * scale_log2e) : -INFINITY;
            s_acc[ni][1] = ok1 ? (s_acc[ni][1] * scale_log2e) : -INFINITY;
            s_acc[ni][2] = ok0 ? (s_acc[ni][2] * scale_log2e) : -INFINITY;
            s_acc[ni][3] = ok1 ? (s_acc[ni][3] * scale_log2e) : -INFINITY;
            m0_blk = fmaxf(m0_blk, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            m1_blk = fmaxf(m1_blk, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 1));
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 2));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 1));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 2));

        const float m0_new = fmaxf(m0, m0_blk);
        const float m1_new = fmaxf(m1, m1_blk);
        const float alpha0 = (m0 > -INFINITY && m0_new > -INFINITY) ? tensa_exp2f(m0 - m0_new) : 0.0f;
        const float alpha1 = (m1 > -INFINITY && m1_new > -INFINITY) ? tensa_exp2f(m1 - m1_new) : 0.0f;
        if (k0 > 0u && (alpha0 < 1.0f || alpha1 < 1.0f)) {
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                o_acc[nt][0] *= alpha0;
                o_acc[nt][1] *= alpha0;
                o_acc[nt][2] *= alpha1;
                o_acc[nt][3] *= alpha1;
            }
        }
        l0 *= alpha0;
        l1 *= alpha1;

        uint p_frag[K_STEPS][4];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint n0 = kt * 2u;
            const uint n1 = n0 + 1u;
            const float p00 = (m0_new > -INFINITY && s_acc[n0][0] > -INFINITY) ? tensa_exp2f(s_acc[n0][0] - m0_new) : 0.0f;
            const float p01 = (m0_new > -INFINITY && s_acc[n0][1] > -INFINITY) ? tensa_exp2f(s_acc[n0][1] - m0_new) : 0.0f;
            const float p10 = (m1_new > -INFINITY && s_acc[n0][2] > -INFINITY) ? tensa_exp2f(s_acc[n0][2] - m1_new) : 0.0f;
            const float p11 = (m1_new > -INFINITY && s_acc[n0][3] > -INFINITY) ? tensa_exp2f(s_acc[n0][3] - m1_new) : 0.0f;
            const float q00 = (m0_new > -INFINITY && s_acc[n1][0] > -INFINITY) ? tensa_exp2f(s_acc[n1][0] - m0_new) : 0.0f;
            const float q01 = (m0_new > -INFINITY && s_acc[n1][1] > -INFINITY) ? tensa_exp2f(s_acc[n1][1] - m0_new) : 0.0f;
            const float q10 = (m1_new > -INFINITY && s_acc[n1][2] > -INFINITY) ? tensa_exp2f(s_acc[n1][2] - m1_new) : 0.0f;
            const float q11 = (m1_new > -INFINITY && s_acc[n1][3] > -INFINITY) ? tensa_exp2f(s_acc[n1][3] - m1_new) : 0.0f;
            sum0 += (p00 + p01) + (q00 + q01);
            sum1 += (p10 + p11) + (q10 + q11);
            p_frag[kt][0] = tensa_f32x2_to_bf16x2(p00, p01);
            p_frag[kt][1] = tensa_f32x2_to_bf16x2(p10, p11);
            p_frag[kt][2] = tensa_f32x2_to_bf16x2(q00, q01);
            p_frag[kt][3] = tensa_f32x2_to_bf16x2(q10, q11);
        }
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 1);
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 2);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 1);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 2);
        m0 = m0_new;
        m1 = m1_new;
        l0 += sum0;
        l1 += sum1;

#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint v_row = kt * 16u + ldm_r16;
#pragma unroll
            for (uint nt = 0u; nt < D_TILES; ++nt) {
                uint bf[2];
                tensa_ldmatrix_x2_trans(bf, sV + v_row * D_PAD + nt * 8u);
                tensa_mma_m16n8k16_bf16(o_acc[nt], p_frag[kt], bf, o_acc[nt]);
            }
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if constexpr (WRITE_LSE) {
        if (tid4 == 0u) {
            const ulong stat_b = static_cast<ulong>(bh) * p.q_len;
            if (gr0 < p.q_len) lse_out[stat_b + gr0] = (l0 > 0.0f) ? (m0 * LN2 + logf(l0)) : -INFINITY;
            if (gr1 < p.q_len) lse_out[stat_b + gr1] = (l1 > 0.0f) ? (m1 * LN2 + logf(l1)) : -INFINITY;
        }
    }
#pragma unroll
    for (uint nt = 0u; nt < D_TILES; ++nt) {
        const uint gd0 = nt * 8u + tid4 * 2u;
        const uint gd1 = gd0 + 1u;
        if (gr0 < p.q_len) {
            float* dst = out + q_batch + static_cast<ulong>(gr0) * inner_dim;
            if (gd0 < hd) dst[gd0] = o_acc[nt][0] * inv0;
            if (gd1 < hd) dst[gd1] = o_acc[nt][1] * inv0;
        }
        if (gr1 < p.q_len) {
            float* dst = out + q_batch + static_cast<ulong>(gr1) * inner_dim;
            if (gd0 < hd) dst[gd0] = o_acc[nt][2] * inv1;
            if (gd1 < hd) dst[gd1] = o_acc[nt][3] * inv1;
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) mha_sdpa_fa2_d32_nax_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    MhaSdpaParams p
) {
    mha_sdpa_fa2_reg_impl<32u, 64u, false>(q, k, v, out, nullptr, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) mha_sdpa_fa2_d64_nax_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    MhaSdpaParams p
) {
    mha_sdpa_fa2_reg_impl<64u, 64u, false>(q, k, v, out, nullptr, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 2) mha_sdpa_fa2_d128_nax_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    MhaSdpaParams p
) {
    mha_sdpa_fa2_reg_impl<128u, 64u, false>(q, k, v, out, nullptr, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 2) mha_sdpa_fa2_d256_nax_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    MhaSdpaParams p
) {
    mha_sdpa_fa2_reg_impl<256u, 32u, false>(q, k, v, out, nullptr, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) mha_sdpa_fa2_d32_lse_nax_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    float* lse_out,
    MhaSdpaParams p
) {
    mha_sdpa_fa2_reg_impl<32u, 64u, true>(q, k, v, out, lse_out, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) mha_sdpa_fa2_d64_lse_nax_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    float* lse_out,
    MhaSdpaParams p
) {
    mha_sdpa_fa2_reg_impl<64u, 64u, true>(q, k, v, out, lse_out, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 2) mha_sdpa_fa2_d128_lse_nax_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    float* lse_out,
    MhaSdpaParams p
) {
    mha_sdpa_fa2_reg_impl<128u, 64u, true>(q, k, v, out, lse_out, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 2) mha_sdpa_fa2_d256_lse_nax_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    float* lse_out,
    MhaSdpaParams p
) {
    mha_sdpa_fa2_reg_impl<256u, 32u, true>(q, k, v, out, lse_out, p, threadgroup_position_in_grid());
}
#endif
