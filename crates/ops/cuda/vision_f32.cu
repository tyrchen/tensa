#include "common.cuh"

// ============================================================================
// Shared FP32 2D Vision & Diffusion Compute Kernels (CUDA, clade:DES-491)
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

TENSA_KERNEL_BOUNDS(128, 4) group_norm_f32(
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

    float local_sum = 0.0f;
    for (ulong i = tid; i < n_elems; i += 128ull) {
        local_sum += __ldg(xg + i);
    }
    local_sum = simd_sum(local_sum);
    __shared__ float s_sum[4];
    __shared__ float s_var[4];
    if (lane == 0u) s_sum[sgitg] = local_sum;
    threadgroup_barrier_all();
    const float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / static_cast<float>(n_elems);

    float local_var = 0.0f;
    for (ulong i = tid; i < n_elems; i += 128ull) {
        const float d = __ldg(xg + i) - mean;
        local_var = fmaf(d, d, local_var);
    }
    local_var = simd_sum(local_var);
    if (lane == 0u) s_var[sgitg] = local_var;
    threadgroup_barrier_all();
    const float var = (s_var[0] + s_var[1] + s_var[2] + s_var[3]) / static_cast<float>(n_elems);
    const float inv_std = rsqrtf(var + p.eps);

    for (ulong i = tid; i < n_elems; i += 128ull) {
        float v = (__ldg(xg + i) - mean) * inv_std;
        if (p.has_affine != 0u) {
            const uint c = c0 + static_cast<uint>(i / p.hw);
            v = fmaf(v, __ldg(weight + c), __ldg(bias + c));
        }
        yg[i] = vision_apply_act(v, p.act_mode);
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
