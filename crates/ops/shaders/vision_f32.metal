#include "tensa_bf16_compat.h"
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// Shared FP32 2D Vision & Diffusion Compute Kernels (tensa-ops)
// Portable across Metal 2.4 / Metal 3.1+ / Metal 4.0 NAX.
// Mirrors `cuda/vision_f32.cu` with identical buffer & parameter ABI.
// ============================================================================

inline float vision_silu_f32(float x) {
    return (x >= -80.0f) ? (x / (1.0f + exp(-x))) : 0.0f;
}

inline float vision_sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7 in FP32).
inline float vision_erf_f32(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                  - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp(-ax * ax);
    return sign * y;
}

inline float vision_gelu_exact_f32(float x) {
    return 0.5f * x * (1.0f + vision_erf_f32(x * 0.7071067811865475f));
}

inline float vision_apply_act(float v, uint act_mode) {
    if (act_mode == 1u) return vision_silu_f32(v);
    if (act_mode == 2u) return max(v, 0.0f);
    if (act_mode == 3u) return vision_sigmoid_f32(v);
    if (act_mode == 4u) return tanh(clamp(v, -15.0f, 15.0f));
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

/// Unfolds NCHW `[B, Cin, Hin, Win]` into row-major `[B * Hout * Wout, Cin * kh * kw]`.
/// Grid: `(k_dim, w_out, batch * h_out)` threads — coalesced contiguous writes along `k_dim`.
kernel void im2col_nchw_f32(
    device const float* x [[buffer(0)]],
    device float* col [[buffer(1)]],
    constant Im2ColParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint k_dim = p.c_in * p.kh * p.kw;
    uint bh = p.batch * p.h_out;
    uint k_idx = gid.x;
    uint ow = gid.y;
    uint boh = gid.z;
    if (k_idx >= k_dim || ow >= p.w_out || boh >= bh) return;

    uint kw_i = k_idx % p.kw;
    uint tmp_k = k_idx / p.kw;
    uint kh_i = tmp_k % p.kh;
    uint c = tmp_k / p.kh;

    uint oh = boh % p.h_out;
    uint b = boh / p.h_out;

    int ih = int(oh * p.sh + kh_i) - int(p.ph);
    int iw = int(ow * p.sw + kw_i) - int(p.pw);

    float val = 0.0f;
    if (ih >= 0 && ih < int(p.h_in) && iw >= 0 && iw < int(p.w_in)) {
        ulong x_idx = ((ulong(b) * ulong(p.c_in) + ulong(c)) * ulong(p.h_in) + ulong(ih))
            * ulong(p.w_in) + ulong(iw);
        val = x[x_idx];
    }
    ulong row = ulong(boh) * ulong(p.w_out) + ulong(ow);
    col[row * ulong(k_dim) + ulong(k_idx)] = val;
}

/// Unfolds NCHW FP32 `[B, Cin, Hin, Win]` directly into BF16 row-major
/// `[B * Hout * Wout, Cin * kh * kw]` for Tensor Core / Metal 4 NAX BF16 GEMM.
kernel void im2col_nchw_f32_to_bf16(
    device const float* x [[buffer(0)]],
    device bf16_t* col [[buffer(1)]],
    constant Im2ColParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint k_dim = p.c_in * p.kh * p.kw;
    uint bh = p.batch * p.h_out;
    uint k_idx = gid.x;
    uint ow = gid.y;
    uint boh = gid.z;
    if (k_idx >= k_dim || ow >= p.w_out || boh >= bh) return;

    uint kw_i = k_idx % p.kw;
    uint tmp_k = k_idx / p.kw;
    uint kh_i = tmp_k % p.kh;
    uint c = tmp_k / p.kh;

    uint oh = boh % p.h_out;
    uint b = boh / p.h_out;

    int ih = int(oh * p.sh + kh_i) - int(p.ph);
    int iw = int(ow * p.sw + kw_i) - int(p.pw);

    float val = 0.0f;
    if (ih >= 0 && ih < int(p.h_in) && iw >= 0 && iw < int(p.w_in)) {
        ulong x_idx = ((ulong(b) * ulong(p.c_in) + ulong(c)) * ulong(p.h_in) + ulong(ih))
            * ulong(p.w_in) + ulong(iw);
        val = x[x_idx];
    }
    ulong row = ulong(boh) * ulong(p.w_out) + ulong(ow);
    col[row * ulong(k_dim) + ulong(k_idx)] = f32_to_bf16(val);
}

struct DeformIm2ColParams {
    uint batch;
    uint c_in;
    uint h;
    uint w;
};

inline float bilinear_sample_nchw(
    device const float* x_plane,
    uint h,
    uint w,
    float fy,
    float fx
) {
    if (fy <= -1.0f || fy >= float(h) || fx <= -1.0f || fx >= float(w)) {
        return 0.0f;
    }
    int y0 = int(floor(fy));
    int x0 = int(floor(fx));
    int y1 = y0 + 1;
    int x1 = x0 + 1;
    float ly = fy - float(y0);
    float lx = fx - float(x0);
    float hy = 1.0f - ly;
    float hx = 1.0f - lx;

    float v00 = (y0 >= 0 && x0 >= 0) ? x_plane[ulong(y0) * ulong(w) + ulong(x0)] : 0.0f;
    float v01 = (y0 >= 0 && x1 < int(w)) ? x_plane[ulong(y0) * ulong(w) + ulong(x1)] : 0.0f;
    float v10 = (y1 < int(h) && x0 >= 0) ? x_plane[ulong(y1) * ulong(w) + ulong(x0)] : 0.0f;
    float v11 = (y1 < int(h) && x1 < int(w)) ? x_plane[ulong(y1) * ulong(w) + ulong(x1)] : 0.0f;

    return hy * (hx * v00 + lx * v01) + ly * (hx * v10 + lx * v11);
}

/// Unfolds NCHW `[B, Cin, H, W]` with `offset[B, 18, H, W]` for `torchvision.ops.DeformConv2d`
/// (`3x3, stride=1, pad=1, dilation=1, groups=1, mask=None`) into `[B * H * W, Cin * 9]`.
kernel void deform_im2col_3x3_f32(
    device const float* x [[buffer(0)]],
    device const float* offset [[buffer(1)]],
    device float* col [[buffer(2)]],
    constant DeformIm2ColParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong k_dim = ulong(p.c_in) * 9ul;
    ulong hw = ulong(p.h) * ulong(p.w);
    ulong total = ulong(p.batch) * hw * k_dim;
    if (ulong(gid) >= total) return;

    ulong row = ulong(gid) / k_dim;
    ulong k_idx = ulong(gid) - row * k_dim;

    uint k_pos = uint(k_idx % 9ul);
    uint c = uint(k_idx / 9ul);
    uint kh_i = k_pos / 3u;
    uint kw_i = k_pos % 3u;

    uint ow = uint(row % ulong(p.w));
    ulong tmp = row / ulong(p.w);
    uint oh = uint(tmp % ulong(p.h));
    uint b = uint(tmp / ulong(p.h));

    ulong off_base = ulong(b) * 18ul * hw + ulong(oh) * ulong(p.w) + ulong(ow);
    float dy = offset[off_base + ulong(2u * k_pos) * hw];
    float dx = offset[off_base + ulong(2u * k_pos + 1u) * hw];

    float fy = float(int(oh) + int(kh_i) - 1) + dy;
    float fx = float(int(ow) + int(kw_i) - 1) + dx;

    device const float* x_plane = x + (ulong(b) * ulong(p.c_in) + ulong(c)) * hw;
    col[gid] = bilinear_sample_nchw(x_plane, p.h, p.w, fy, fx);
}

/// Unfolds NCHW FP32 `[B, Cin, H, W]` with `offset[B, 18, H, W]` directly into BF16
/// `[B * H * W, Cin * 9]` for Tensor Core / Metal 4 NAX BF16 deformable convolution.
kernel void deform_im2col_3x3_f32_to_bf16(
    device const float* x [[buffer(0)]],
    device const float* offset [[buffer(1)]],
    device bf16_t* col [[buffer(2)]],
    constant DeformIm2ColParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong k_dim = ulong(p.c_in) * 9ul;
    ulong hw = ulong(p.h) * ulong(p.w);
    ulong total = ulong(p.batch) * hw * k_dim;
    if (ulong(gid) >= total) return;

    ulong row = ulong(gid) / k_dim;
    ulong k_idx = ulong(gid) - row * k_dim;

    uint k_pos = uint(k_idx % 9ul);
    uint c = uint(k_idx / 9ul);
    uint kh_i = k_pos / 3u;
    uint kw_i = k_pos % 3u;

    uint ow = uint(row % ulong(p.w));
    ulong tmp = row / ulong(p.w);
    uint oh = uint(tmp % ulong(p.h));
    uint b = uint(tmp / ulong(p.h));

    ulong off_base = ulong(b) * 18ul * hw + ulong(oh) * ulong(p.w) + ulong(ow);
    float dy = offset[off_base + ulong(2u * k_pos) * hw];
    float dx = offset[off_base + ulong(2u * k_pos + 1u) * hw];

    float fy = float(int(oh) + int(kh_i) - 1) + dy;
    float fx = float(int(ow) + int(kw_i) - 1) + dx;

    device const float* x_plane = x + (ulong(b) * ulong(p.c_in) + ulong(c)) * hw;
    col[gid] = f32_to_bf16(bilinear_sample_nchw(x_plane, p.h, p.w, fy, fx));
}

struct LayoutPermuteParams {
    uint batch;
    uint channels;
    uint hw;
    uint act_mode;
};

/// Permutes `[B, H*W, C]` -> `[B, C, H*W]` with optional fused activation (`act_mode`).
kernel void nhwc_to_nchw_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant LayoutPermuteParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.batch) * ulong(p.channels) * ulong(p.hw);
    if (ulong(gid) >= total) return;
    uint pos = uint(ulong(gid) % ulong(p.hw));
    ulong tmp = ulong(gid) / ulong(p.hw);
    uint c = uint(tmp % ulong(p.channels));
    uint b = uint(tmp / ulong(p.channels));

    ulong src = (ulong(b) * ulong(p.hw) + ulong(pos)) * ulong(p.channels) + ulong(c);
    y[gid] = vision_apply_act(x[src], p.act_mode);
}

/// Permutes BF16 `[B, H*W, C]` -> FP32 `[B, C, H*W]` with optional fused activation (`act_mode`).
kernel void nhwc_bf16_to_nchw_f32(
    device const bf16_t* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant LayoutPermuteParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.batch) * ulong(p.channels) * ulong(p.hw);
    if (ulong(gid) >= total) return;
    uint pos = uint(ulong(gid) % ulong(p.hw));
    ulong tmp = ulong(gid) / ulong(p.hw);
    uint c = uint(tmp % ulong(p.channels));
    uint b = uint(tmp / ulong(p.channels));

    ulong src = (ulong(b) * ulong(p.hw) + ulong(pos)) * ulong(p.channels) + ulong(c);
    y[gid] = vision_apply_act(bf16_to_f32(x[src]), p.act_mode);
}

/// Permutes `[B, C, H*W]` -> `[B, H*W, C]`.
kernel void nchw_to_nhwc_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant LayoutPermuteParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.batch) * ulong(p.channels) * ulong(p.hw);
    if (ulong(gid) >= total) return;
    uint c = uint(ulong(gid) % ulong(p.channels));
    ulong tmp = ulong(gid) / ulong(p.channels);
    uint pos = uint(tmp % ulong(p.hw));
    uint b = uint(tmp / ulong(p.hw));

    ulong src = (ulong(b) * ulong(p.channels) + ulong(c)) * ulong(p.hw) + ulong(pos);
    y[gid] = x[src];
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

/// GroupNorm (also supports InstanceNorm2d when `num_groups == channels, has_affine == 0`)
/// over NCHW `[B, C, H*W]`, with optional fused activation.
/// Grid: `(B * num_groups, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void group_norm_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant GroupNormParams& p [[buffer(4)]],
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
    device float* yg = y + base_off;

    float local_sum = 0.0f;
    for (ulong i = ulong(tid); i < n_elems; i += 128ul) {
        local_sum += xg[i];
    }
    local_sum = simd_sum(local_sum);
    threadgroup float s_sum[4];
    threadgroup float s_var[4];
    if (lane == 0u) s_sum[sgitg] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) / float(n_elems);

    float local_var = 0.0f;
    for (ulong i = ulong(tid); i < n_elems; i += 128ul) {
        float d = xg[i] - mean;
        local_var = fma(d, d, local_var);
    }
    local_var = simd_sum(local_var);
    if (lane == 0u) s_var[sgitg] = local_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = (s_var[0] + s_var[1] + s_var[2] + s_var[3]) / float(n_elems);
    float inv_std = precise::rsqrt(var + p.eps);

    for (ulong i = ulong(tid); i < n_elems; i += 128ul) {
        float v = (xg[i] - mean) * inv_std;
        if (p.has_affine != 0u) {
            uint c = c0 + uint(i / ulong(p.hw));
            v = fma(v, weight[c], bias[c]);
        }
        yg[i] = vision_apply_act(v, p.act_mode);
    }
}

struct ElemwiseActParams {
    uint count;
    uint act_mode;
};

/// Elementwise activation: `0=identity, 1=silu, 2=relu, 3=sigmoid, 4=tanh`.
kernel void vision_act_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant ElemwiseActParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    y[gid] = vision_apply_act(x[gid], p.act_mode);
}

struct GeGluParams {
    uint rows;
    uint half_dim;
};

/// Interleaved-row exact GeGLU: `x[rows, 2*D] -> y[rows, D]`, `y = x_val * gelu_exact(x_gate)`.
kernel void vision_geglu_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant GeGluParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.rows) * ulong(p.half_dim);
    if (ulong(gid) >= total) return;
    ulong row = ulong(gid) / ulong(p.half_dim);
    ulong col = ulong(gid) - row * ulong(p.half_dim);
    ulong base = row * ulong(p.half_dim) * 2ul;
    float val = x[base + col];
    float gate = x[base + ulong(p.half_dim) + col];
    y[gid] = val * vision_gelu_exact_f32(gate);
}

struct Pool2x2Params {
    uint batch;
    uint channels;
    uint h_in;
    uint w_in;
};

/// 2x2 stride-2 AvgPool2d over NCHW `[B, C, Hin, Win] -> [B, C, Hin/2, Win/2]`.
kernel void avg_pool2d_2x2_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant Pool2x2Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint h_out = p.h_in / 2u;
    uint w_out = p.w_in / 2u;
    ulong total = ulong(p.batch) * ulong(p.channels) * ulong(h_out) * ulong(w_out);
    if (ulong(gid) >= total) return;

    uint ow = uint(ulong(gid) % ulong(w_out));
    ulong tmp = ulong(gid) / ulong(w_out);
    uint oh = uint(tmp % ulong(h_out));
    ulong bc = tmp / ulong(h_out);

    ulong in_base = bc * ulong(p.h_in) * ulong(p.w_in);
    ulong r0 = in_base + ulong(oh * 2u) * ulong(p.w_in) + ulong(ow * 2u);
    ulong r1 = r0 + ulong(p.w_in);
    y[gid] = 0.25f * (x[r0] + x[r0 + 1ul] + x[r1] + x[r1 + 1ul]);
}

struct GlobalPoolParams {
    uint bc_count;
    uint hw;
};

/// AdaptiveAvgPool2d(1, 1) over `[B*C, H*W] -> [B*C]`.
/// Grid: `(B*C, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void adaptive_avg_pool2d_1x1_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant GlobalPoolParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.bc_count) return;
    device const float* xp = x + ulong(tgid) * ulong(p.hw);
    float s = 0.0f;
    for (uint i = tid; i < p.hw; i += 128u) {
        s += xp[i];
    }
    s = simd_sum(s);
    threadgroup float sh[4];
    if (lane == 0u) sh[sgitg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        y[tgid] = (sh[0] + sh[1] + sh[2] + sh[3]) / float(p.hw);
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

/// Exact nearest-neighbor 2D resize matching PyTorch `F.interpolate(..., mode='nearest')`.
kernel void upsample_nearest_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant Resize2dParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.bc_count) * ulong(p.h_out) * ulong(p.w_out);
    if (ulong(gid) >= total) return;
    uint ow = uint(ulong(gid) % ulong(p.w_out));
    ulong tmp = ulong(gid) / ulong(p.w_out);
    uint oh = uint(tmp % ulong(p.h_out));
    ulong bc = tmp / ulong(p.h_out);

    uint ih = min((oh * p.h_in) / p.h_out, p.h_in - 1u);
    uint iw = min((ow * p.w_in) / p.w_out, p.w_in - 1u);
    y[gid] = x[(bc * ulong(p.h_in) + ulong(ih)) * ulong(p.w_in) + ulong(iw)];
}

/// Exact bilinear 2D resize matching PyTorch `F.interpolate(..., mode='bilinear', align_corners=False)`.
kernel void upsample_bilinear_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant Resize2dParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.bc_count) * ulong(p.h_out) * ulong(p.w_out);
    if (ulong(gid) >= total) return;
    uint ow = uint(ulong(gid) % ulong(p.w_out));
    ulong tmp = ulong(gid) / ulong(p.w_out);
    uint oh = uint(tmp % ulong(p.h_out));
    ulong bc = tmp / ulong(p.h_out);

    float sy = (float(oh) + 0.5f) * (float(p.h_in) / float(p.h_out)) - 0.5f;
    float sx = (float(ow) + 0.5f) * (float(p.w_in) / float(p.w_out)) - 0.5f;
    sy = clamp(sy, 0.0f, float(p.h_in - 1u));
    sx = clamp(sx, 0.0f, float(p.w_in - 1u));

    uint y0 = uint(floor(sy));
    uint x0 = uint(floor(sx));
    uint y1 = min(y0 + 1u, p.h_in - 1u);
    uint x1 = min(x0 + 1u, p.w_in - 1u);
    float wy = sy - float(y0);
    float wx = sx - float(x0);

    device const float* xp = x + bc * ulong(p.h_in) * ulong(p.w_in);
    float v00 = xp[ulong(y0) * ulong(p.w_in) + ulong(x0)];
    float v01 = xp[ulong(y0) * ulong(p.w_in) + ulong(x1)];
    float v10 = xp[ulong(y1) * ulong(p.w_in) + ulong(x0)];
    float v11 = xp[ulong(y1) * ulong(p.w_in) + ulong(x1)];
    float v = (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);
    if (p.clamp_01 != 0u) v = clamp(v, 0.0f, 1.0f);
    y[gid] = v;
}

inline float cubic_weight_a075(float x) {
    float ax = fabs(x);
    if (ax < 1.0f) {
        return (1.25f * ax - 2.25f) * ax * ax + 1.0f;
    } else if (ax < 2.0f) {
        return ((-0.75f * ax + 3.75f) * ax - 6.0f) * ax + 3.0f;
    }
    return 0.0f;
}

/// Exact bicubic 2D resize matching PyTorch `F.interpolate(..., mode='bicubic', align_corners=False)`
/// (Keys cubic convolution with `a = -0.75`), with optional `[0, 1]` clamp.
kernel void upsample_bicubic_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant Resize2dParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.bc_count) * ulong(p.h_out) * ulong(p.w_out);
    if (ulong(gid) >= total) return;
    uint ow = uint(ulong(gid) % ulong(p.w_out));
    ulong tmp = ulong(gid) / ulong(p.w_out);
    uint oh = uint(tmp % ulong(p.h_out));
    ulong bc = tmp / ulong(p.h_out);

    float sy = (float(oh) + 0.5f) * (float(p.h_in) / float(p.h_out)) - 0.5f;
    float sx = (float(ow) + 0.5f) * (float(p.w_in) / float(p.w_out)) - 0.5f;
    int iy = int(floor(sy));
    int ix = int(floor(sx));
    float fy = sy - float(iy);
    float fx = sx - float(ix);

    float wy[4] = {
        cubic_weight_a075(fy + 1.0f),
        cubic_weight_a075(fy),
        cubic_weight_a075(fy - 1.0f),
        cubic_weight_a075(fy - 2.0f),
    };
    float wx[4] = {
        cubic_weight_a075(fx + 1.0f),
        cubic_weight_a075(fx),
        cubic_weight_a075(fx - 1.0f),
        cubic_weight_a075(fx - 2.0f),
    };

    device const float* xp = x + bc * ulong(p.h_in) * ulong(p.w_in);
    float acc = 0.0f;
    for (int dy = 0; dy < 4; ++dy) {
        int yy = clamp(iy + dy - 1, 0, int(p.h_in) - 1);
        float row_acc = 0.0f;
        for (int dx = 0; dx < 4; ++dx) {
            int xx = clamp(ix + dx - 1, 0, int(p.w_in) - 1);
            row_acc = fma(wx[dx], xp[ulong(yy) * ulong(p.w_in) + ulong(xx)], row_acc);
        }
        acc = fma(wy[dy], row_acc, acc);
    }
    if (p.clamp_01 != 0u) acc = clamp(acc, 0.0f, 1.0f);
    y[gid] = acc;
}

struct PixelShuffleParams {
    uint batch;
    uint c_out;
    uint h_in;
    uint w_in;
    uint act_mode;
};

/// 2x PixelShuffle: `[B, 4*Cout, Hin, Win] -> [B, Cout, 2*Hin, 2*Win]` with optional fused act.
kernel void pixel_shuffle_2x_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant PixelShuffleParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint h_out = p.h_in * 2u;
    uint w_out = p.w_in * 2u;
    ulong total = ulong(p.batch) * ulong(p.c_out) * ulong(h_out) * ulong(w_out);
    if (ulong(gid) >= total) return;

    uint ow = uint(ulong(gid) % ulong(w_out));
    ulong tmp = ulong(gid) / ulong(w_out);
    uint oh = uint(tmp % ulong(h_out));
    tmp /= ulong(h_out);
    uint c = uint(tmp % ulong(p.c_out));
    uint b = uint(tmp / ulong(p.c_out));

    uint sub_y = oh & 1u;
    uint sub_x = ow & 1u;
    uint c_in = c * 4u + sub_y * 2u + sub_x;
    uint ih = oh >> 1;
    uint iw = ow >> 1;

    ulong src = ((ulong(b) * ulong(p.c_out * 4u) + ulong(c_in)) * ulong(p.h_in) + ulong(ih))
        * ulong(p.w_in) + ulong(iw);
    y[gid] = vision_apply_act(x[src], p.act_mode);
}

struct ChannelModParams {
    uint batch;
    uint channels;
    uint hw;
    uint mode; // 0: x + param[b, c], 1: x * param[b, c], 2: x * (1 + param[b, c]) + param[b, C + c]
    uint act_mode;
};

/// Per-(batch, channel) broadcast bias / scale / FiLM modulation over NCHW `[B, C, H*W]`.
kernel void channel_modulate_f32(
    device const float* x [[buffer(0)]],
    device const float* param [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant ChannelModParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.batch) * ulong(p.channels) * ulong(p.hw);
    if (ulong(gid) >= total) return;
    ulong bc = ulong(gid) / ulong(p.hw);
    uint c = uint(bc % ulong(p.channels));
    uint b = uint(bc / ulong(p.channels));

    float v = x[gid];
    if (p.mode == 0u) {
        v += param[ulong(b) * ulong(p.channels) + ulong(c)];
    } else if (p.mode == 1u) {
        v *= param[ulong(b) * ulong(p.channels) + ulong(c)];
    } else {
        ulong p_base = ulong(b) * ulong(p.channels) * 2ul;
        float sc = param[p_base + ulong(c)];
        float sh = param[p_base + ulong(p.channels) + ulong(c)];
        v = fma(v, 1.0f + sc, sh);
    }
    y[gid] = vision_apply_act(v, p.act_mode);
}

struct ConcatChannelsParams {
    uint batch;
    uint c1;
    uint c2;
    uint hw;
};

/// Concatenates `a[B, C1, HW]` and `b[B, C2, HW]` along channel dim -> `y[B, C1 + C2, HW]`.
kernel void concat_channels_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant ConcatChannelsParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c_tot = p.c1 + p.c2;
    ulong total = ulong(p.batch) * ulong(c_tot) * ulong(p.hw);
    if (ulong(gid) >= total) return;
    uint pos = uint(ulong(gid) % ulong(p.hw));
    ulong tmp = ulong(gid) / ulong(p.hw);
    uint c = uint(tmp % ulong(c_tot));
    uint batch_i = uint(tmp / ulong(c_tot));

    if (c < p.c1) {
        y[gid] = a[(ulong(batch_i) * ulong(p.c1) + ulong(c)) * ulong(p.hw) + ulong(pos)];
    } else {
        y[gid] = b[(ulong(batch_i) * ulong(p.c2) + ulong(c - p.c1)) * ulong(p.hw) + ulong(pos)];
    }
}

struct AddScaledParams {
    uint count;
    float alpha;
    float beta;
};

/// Elementwise linear combination `y[i] = alpha * a[i] + beta * b[i]`.
kernel void add_scaled_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant AddScaledParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    y[gid] = fma(p.alpha, a[gid], p.beta * b[gid]);
}

struct MhaSdpaParams {
    uint batch;
    uint num_heads;
    uint q_len;
    uint k_len;
    uint head_dim;
    float scale;
};

/// Exact FP32 online-softmax Multi-Head Scaled Dot-Product Attention (supports Self & Cross Attn):
/// `Q[B, q_len, H * D]`, `K[B, k_len, H * D]`, `V[B, k_len, H * D]` -> `Out[B, q_len, H * D]`.
/// Grid: `(q_len, batch * num_heads, 1)` threadgroups, Threadgroup: `(32, 1, 1)` (1 simdgroup/query).
kernel void mha_sdpa_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MhaSdpaParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qi = tgid.x;
    uint bh = tgid.y;
    if (qi >= p.q_len || bh >= p.batch * p.num_heads) return;

    uint b = bh / p.num_heads;
    uint h = bh % p.num_heads;
    uint inner_dim = p.num_heads * p.head_dim;

    device const float* q_ptr = q + (ulong(b) * ulong(p.q_len) + ulong(qi)) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* k_base = k + ulong(b) * ulong(p.k_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* v_base = v + ulong(b) * ulong(p.k_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device float* o_ptr = out + (ulong(b) * ulong(p.q_len) + ulong(qi)) * ulong(inner_dim) + ulong(h * p.head_dim);

    // Up to 16 elements per lane -> supports head_dim up to 512 (e.g., diffusion UNet mid-blocks).
    float q_reg[16];
    float acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint n_chunks = (p.head_dim + 31u) >> 5;
    for (uint c = 0u; c < n_chunks; ++c) {
        uint d = c * 32u + lane;
        q_reg[c] = (d < p.head_dim) ? q_ptr[d] : 0.0f;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (uint ki = 0u; ki < p.k_len; ++ki) {
        device const float* k_ptr = k_base + ulong(ki) * ulong(inner_dim);
        device const float* v_ptr = v_base + ulong(ki) * ulong(inner_dim);

        float dot_val = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < p.head_dim) {
                dot_val = fma(q_reg[c], k_ptr[d], dot_val);
            }
        }
        float score = simd_sum(dot_val) * p.scale;

        float m_new = max(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        float w = exp(score - m_new);
        l_sum = fma(l_sum, alpha, w);
        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < p.head_dim) {
                acc[c] = fma(acc[c], alpha, w * v_ptr[d]);
            }
        }
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint c = 0u; c < n_chunks; ++c) {
        uint d = c * 32u + lane;
        if (d < p.head_dim) {
            o_ptr[d] = acc[c] * inv_l;
        }
    }
}

/// Exact FP32 tiled FlashAttention-2 using Apple Silicon `simdgroup_float8x8` (`head_dim <= 128`,
/// `(head_dim & 7) == 0`). Zero precision loss vs `mha_sdpa_f32`, `float4` vectorized global
/// loads, zero-barrier skip when row-max is unchanged, and 4-chunk batched output rescaling.
/// Grid: `(ceil(q_len / 16), batch * num_heads, 1)` threadgroups, Threadgroup: `(64, 1, 1)`.
kernel void mha_sdpa_fa2_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MhaSdpaParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ = 16u;
    constexpr uint BK = 32u;
    constexpr uint D_PAD = 132u; // 128 + 4 float padding (16B aligned)

    uint q_base = tgid.x * BQ;
    uint bh = tgid.y;
    if (q_base >= p.q_len || bh >= p.batch * p.num_heads) return;

    uint b = bh / p.num_heads;
    uint h = bh % p.num_heads;
    uint inner_dim = p.num_heads * p.head_dim;
    uint d_chunks = p.head_dim >> 3;
    uint d4 = p.head_dim >> 2;

    device const float* q_b = q + ulong(b) * ulong(p.q_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* k_b = k + ulong(b) * ulong(p.k_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* v_b = v + ulong(b) * ulong(p.k_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device float* o_b = out + ulong(b) * ulong(p.q_len) * ulong(inner_dim) + ulong(h * p.head_dim);

    // Total threadgroup memory: 8448 + 16896 + 2048 + 2048 + 192 = 29,632 B (< 32,768 B).
    threadgroup float sQ[BQ * D_PAD];
    threadgroup float sK[BK * D_PAD];
    threadgroup float sS[BQ * BK];
    threadgroup float sP[BQ * BK];
    threadgroup float sMax[BQ];
    threadgroup float sSum[BQ];
    threadgroup float sAlpha[BQ];

    for (uint idx4 = tid; idx4 < BQ * d4; idx4 += 64u) {
        uint r = idx4 / d4;
        uint c4 = idx4 % d4;
        uint gq = q_base + r;
        threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(sQ + r * D_PAD + c4 * 4u);
        if (gq < p.q_len) {
            *dst = *reinterpret_cast<device const float4*>(q_b + ulong(gq) * ulong(inner_dim) + ulong(c4 * 4u));
        } else {
            *dst = float4(0.0f);
        }
    }
    if (tid < BQ) {
        sMax[tid] = -INFINITY;
        sSum[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_q0 = sg * 8u;
    simdgroup_float8x8 o_acc[16];
    for (uint dc = 0u; dc < d_chunks; ++dc) {
        o_acc[dc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        uint k_lim = min(BK, p.k_len - k0);
        for (uint idx4 = tid; idx4 < BK * d4; idx4 += 64u) {
            uint r = idx4 / d4;
            uint c4 = idx4 % d4;
            uint gk = k0 + r;
            threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(sK + r * D_PAD + c4 * 4u);
            if (r < k_lim) {
                *dst = *reinterpret_cast<device const float4*>(k_b + ulong(gk) * ulong(inner_dim) + ulong(c4 * 4u));
            } else {
                *dst = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_mat[4];
        #pragma clang loop unroll(full)
        for (uint ni = 0u; ni < 4u; ++ni) {
            s_mat[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint dc = 0u; dc < d_chunks; ++dc) {
            uint d0 = dc * 8u;
            simdgroup_float8x8 q_m;
            simdgroup_load(q_m, sQ + sg_q0 * D_PAD + d0, D_PAD);
            #pragma clang loop unroll(full)
            for (uint ni = 0u; ni < 4u; ++ni) {
                simdgroup_float8x8 k_m;
                simdgroup_load(k_m, sK + (ni * 8u) * D_PAD + d0, D_PAD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_mat[ni], q_m, k_m, s_mat[ni]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint ni = 0u; ni < 4u; ++ni) {
            simdgroup_store(s_mat[ni], sS + sg_q0 * BK + ni * 8u, BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float min_alpha = 1.0f;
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
            sP[r * BK + lane] = pv;
            min_alpha = min(min_alpha, alpha);
            if (lane == 0u) {
                sMax[r] = nmax;
                sSum[r] = fma(sSum[r], alpha, rsum);
                sAlpha[r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx4 = tid; idx4 < BK * d4; idx4 += 64u) {
            uint r = idx4 / d4;
            uint c4 = idx4 % d4;
            uint gk = k0 + r;
            threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(sK + r * D_PAD + c4 * 4u);
            if (r < k_lim) {
                *dst = *reinterpret_cast<device const float4*>(v_b + ulong(gk) * ulong(inner_dim) + ulong(c4 * 4u));
            } else {
                *dst = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Skip rescaling completely when all 8 rows in this simdgroup keep their running max
        // (alpha == 1.0f); otherwise batch 4x 8x8 blocks per pass across the 8x32 `sS` slab.
        if (k0 > 0u && min_alpha < 1.0f) {
            for (uint dc0 = 0u; dc0 < d_chunks; dc0 += 4u) {
                uint cnt = min(4u, d_chunks - dc0);
                for (uint j = 0u; j < cnt; ++j) {
                    simdgroup_store(o_acc[dc0 + j], sS + sg_q0 * BK + j * 8u, BK);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint cols = cnt * 8u;
                for (uint idx = lane; idx < 8u * cols; idx += 32u) {
                    uint lr = idx / cols;
                    uint lc = idx % cols;
                    sS[(sg_q0 + lr) * BK + lc] *= sAlpha[sg_q0 + lr];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = 0u; j < cnt; ++j) {
                    simdgroup_load(o_acc[dc0 + j], sS + sg_q0 * BK + j * 8u, BK);
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint ki = 0u; ki < 4u; ++ki) {
            simdgroup_float8x8 p_m;
            simdgroup_load(p_m, sP + sg_q0 * BK + ki * 8u, BK);
            for (uint dc = 0u; dc < d_chunks; ++dc) {
                simdgroup_float8x8 v_m;
                simdgroup_load(v_m, sK + (ki * 8u) * D_PAD + dc * 8u, D_PAD);
                simdgroup_multiply_accumulate(o_acc[dc], p_m, v_m, o_acc[dc]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint dc0 = 0u; dc0 < d_chunks; dc0 += 4u) {
        uint cnt = min(4u, d_chunks - dc0);
        for (uint j = 0u; j < cnt; ++j) {
            simdgroup_store(o_acc[dc0 + j], sS + sg_q0 * BK + j * 8u, BK);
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
                float inv = (sSum[r] > 0.0f) ? (1.0f / sSum[r]) : 0.0f;
                o_b[ulong(gq) * ulong(inner_dim) + ulong(d_base + lc)] = sS[(sg_q0 + lr) * BK + lc] * inv;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/// Exact FP32 tiled FlashAttention-2 for wider heads (`128 < head_dim <= 256`, `(head_dim & 7) == 0`).
/// Uses `BQ=8, BK=16` (1 simdgroup = 32 threads, 25.5 KB SMEM < 32 KB) with `simdgroup_float8x8`.
/// Grid: `(ceil(q_len / 8), batch * num_heads, 1)` threadgroups, Threadgroup: `(32, 1, 1)`.
kernel void mha_sdpa_fa2_d256_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MhaSdpaParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ = 8u;
    constexpr uint BK = 16u;
    constexpr uint D_PAD = 260u; // 256 + 4 float padding (16B aligned)

    uint q_base = tgid.x * BQ;
    uint bh = tgid.y;
    if (q_base >= p.q_len || bh >= p.batch * p.num_heads) return;

    uint b = bh / p.num_heads;
    uint h = bh % p.num_heads;
    uint inner_dim = p.num_heads * p.head_dim;
    uint d_chunks = p.head_dim >> 3;
    uint d4 = p.head_dim >> 2;

    device const float* q_b = q + ulong(b) * ulong(p.q_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* k_b = k + ulong(b) * ulong(p.k_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device const float* v_b = v + ulong(b) * ulong(p.k_len) * ulong(inner_dim) + ulong(h * p.head_dim);
    device float* o_b = out + ulong(b) * ulong(p.q_len) * ulong(inner_dim) + ulong(h * p.head_dim);

    // Total SMEM: 8*260*4 + 16*260*4 + 8*16*4 + 8*16*4 + 96 = 26,080 B (< 32,768 B).
    threadgroup float sQ[BQ * D_PAD];
    threadgroup float sKV[BK * D_PAD];
    threadgroup float sS[BQ * BK];
    threadgroup float sP[BQ * BK];
    threadgroup float sMax[BQ];
    threadgroup float sSum[BQ];
    threadgroup float sAlpha[BQ];

    for (uint idx4 = lane; idx4 < BQ * d4; idx4 += 32u) {
        uint r = idx4 / d4;
        uint c4 = idx4 % d4;
        uint gq = q_base + r;
        threadgroup float4* dst = reinterpret_cast<threadgroup float4*>(sQ + r * D_PAD + c4 * 4u);
        if (gq < p.q_len) {
            *dst = *reinterpret_cast<device const float4*>(q_b + ulong(gq) * ulong(inner_dim) + ulong(c4 * 4u));
        } else {
            *dst = float4(0.0f);
        }
    }
    if (lane < BQ) {
        sMax[lane] = -INFINITY;
        sSum[lane] = 0.0f;
        sAlpha[lane] = 1.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o_acc[32];
    for (uint dc = 0u; dc < d_chunks; ++dc) {
        o_acc[dc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
        uint k_lim = min(BK, p.k_len - k0);
        for (uint idx4 = lane; idx4 < BK * d4; idx4 += 32u) {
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
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dc = 0u; dc < d_chunks; ++dc) {
            uint d0 = dc * 8u;
            simdgroup_float8x8 q_m, k0_m, k1_m;
            simdgroup_load(q_m, sQ + d0, D_PAD);
            simdgroup_load(k0_m, sKV + d0, D_PAD, ulong2(0, 0), true);
            simdgroup_load(k1_m, sKV + 8u * D_PAD + d0, D_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q_m, k0_m, s0);
            simdgroup_multiply_accumulate(s1, q_m, k1_m, s1);
        }
        simdgroup_store(s0, sS, BK);
        simdgroup_store(s1, sS + 8u, BK);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float min_alpha = 1.0f;
        for (uint r = 0u; r < BQ; ++r) {
            uint gq = q_base + r;
            bool valid = (gq < p.q_len) && (lane < k_lim);
            float sc = valid ? (sS[r * BK + lane] * p.scale) : -INFINITY;
            float rmax = simd_max(sc);
            float pmax = sMax[r];
            float nmax = max(pmax, rmax);
            float alpha = (pmax == -INFINITY || nmax == -INFINITY) ? 0.0f : exp(pmax - nmax);
            float pv = (valid && nmax != -INFINITY) ? exp(sc - nmax) : 0.0f;
            float rsum = simd_sum(pv);
            if (lane < BK) sP[r * BK + lane] = pv;
            min_alpha = min(min_alpha, alpha);
            if (lane == 0u) {
                sMax[r] = nmax;
                sSum[r] = fma(sSum[r], alpha, rsum);
                sAlpha[r] = alpha;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx4 = lane; idx4 < BK * d4; idx4 += 32u) {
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
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > 0u && min_alpha < 1.0f) {
            for (uint dc0 = 0u; dc0 < d_chunks; dc0 += 2u) {
                uint cnt = min(2u, d_chunks - dc0);
                for (uint j = 0u; j < cnt; ++j) {
                    simdgroup_store(o_acc[dc0 + j], sS + j * 8u, BK);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint cols = cnt * 8u;
                for (uint idx = lane; idx < BQ * cols; idx += 32u) {
                    uint lr = idx / cols;
                    uint lc = idx % cols;
                    sS[lr * BK + lc] *= sAlpha[lr];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = 0u; j < cnt; ++j) {
                    simdgroup_load(o_acc[dc0 + j], sS + j * 8u, BK);
                }
            }
        }

        simdgroup_float8x8 p0, p1;
        simdgroup_load(p0, sP, BK);
        simdgroup_load(p1, sP + 8u, BK);
        for (uint dc = 0u; dc < d_chunks; ++dc) {
            uint d0 = dc * 8u;
            simdgroup_float8x8 v0, v1;
            simdgroup_load(v0, sKV + d0, D_PAD);
            simdgroup_load(v1, sKV + 8u * D_PAD + d0, D_PAD);
            simdgroup_multiply_accumulate(o_acc[dc], p0, v0, o_acc[dc]);
            simdgroup_multiply_accumulate(o_acc[dc], p1, v1, o_acc[dc]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint dc0 = 0u; dc0 < d_chunks; dc0 += 2u) {
        uint cnt = min(2u, d_chunks - dc0);
        for (uint j = 0u; j < cnt; ++j) {
            simdgroup_store(o_acc[dc0 + j], sS + j * 8u, BK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint cols = cnt * 8u;
        uint d_base = dc0 * 8u;
        for (uint idx = lane; idx < BQ * cols; idx += 32u) {
            uint lr = idx / cols;
            uint lc = idx % cols;
            uint gq = q_base + lr;
            if (gq < p.q_len) {
                float inv = (sSum[lr] > 0.0f) ? (1.0f / sSum[lr]) : 0.0f;
                o_b[ulong(gq) * ulong(inner_dim) + ulong(d_base + lc)] = sS[lr * BK + lc] * inv;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Metal 4 NAX FlashAttention-2 FP32 forward (`head_dim % 64 == 0`, e.g. 64/128/256/512).
/// Direct-device `matmul2d` (`BQ=32, BK=64, BD=64`, 16 KB SMEM, in-register online softmax
/// rescaling with zero SMEM round-trip for `O`).
/// Grid: `(ceil(head_dim / 256), ceil(q_len / 32), batch * num_heads)`, Threadgroup: `(128, 1, 1)`.
kernel void mha_sdpa_fa2_nax_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MhaSdpaParams& p [[buffer(4)]],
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

    using DevF32Tensor = metal::tensor<device float, dextents<int, 2>, tensor_inline>;
    using TgF32Tensor = metal::tensor<threadgroup float, dextents<int, 2>, tensor_inline>;

    constexpr auto desc_qk = matmul2d_descriptor(
        int(BQ), int(BK), int(BD),
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        int(BQ), int(BD), int(BK),
        false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> mm_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> mm_pv;

    // 16 KB SMEM total -> high occupancy on Apple Silicon
    threadgroup float sS[BQ * BK];
    threadgroup float sP[BQ * BK];
    threadgroup float sAlpha[BQ];
    threadgroup float sInvL[BQ];
    threadgroup uint sNeedRescale[4];
    auto tS = TgF32Tensor(sS, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});
    auto tP = TgF32Tensor(sP, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});

    auto cO0 = mm_pv.template get_destination_cooperative_tensor<TgF32Tensor, DevF32Tensor, float>();
    auto cO1 = mm_pv.template get_destination_cooperative_tensor<TgF32Tensor, DevF32Tensor, float>();
    auto cO2 = mm_pv.template get_destination_cooperative_tensor<TgF32Tensor, DevF32Tensor, float>();
    auto cO3 = mm_pv.template get_destination_cooperative_tensor<TgF32Tensor, DevF32Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            cO0[i] = 0.0f;
            cO1[i] = 0.0f;
            cO2[i] = 0.0f;
            cO3[i] = 0.0f;
        }
    }

    float m_row[8];
    float l_row[8];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        m_row[r] = -INFINITY;
        l_row[r] = 0.0f;
    }

    size_t q_batch_off = size_t(b) * size_t(p.q_len) * inner_dim + size_t(h * hd);
    size_t kv_batch_off = size_t(b) * size_t(p.k_len) * inner_dim + size_t(h * hd);
    device float* q_base = const_cast<device float*>(q) + q_batch_off + size_t(q0) * inner_dim;
    device float* k_head = const_cast<device float*>(k) + kv_batch_off;
    device float* v_head = const_cast<device float*>(v) + kv_batch_off;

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

        uint local_need = 0u;
        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_id * 8u + r;
            uint gq = q0 + row;
            if (gq < p.q_len) {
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
                sP[row * BK + lane] = pv0;
                sP[row * BK + 32u + lane] = pv1;
                l_row[r] = fma(l_row[r], alpha, simd_sum(pv0 + pv1));
                m_row[r] = nmax;
                if (lane == 0u) {
                    sAlpha[row] = alpha;
                    if (alpha < 1.0f) local_need = 1u;
                }
            } else {
                sP[row * BK + lane] = 0.0f;
                sP[row * BK + 32u + lane] = 0.0f;
                if (lane == 0u) sAlpha[row] = 1.0f;
            }
        }
        if (lane == 0u) sNeedRescale[sg_id] = local_need;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > 0u && ((sNeedRescale[0] | sNeedRescale[1] | sNeedRescale[2] | sNeedRescale[3]) != 0u)) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    uint row = uint(cO0.get_multidimensional_index(i)[1]);
                    float a = sAlpha[row];
                    cO0[i] *= a;
                    if (d_out_chunks > 1u) cO1[i] *= a;
                    if (d_out_chunks > 2u) cO2[i] *= a;
                    if (d_out_chunks > 3u) cO3[i] *= a;
                }
            }
        }

        device float* v_out_tile = v_head + size_t(k0) * inner_dim + d_chunk_base;
        {
            auto tV0 = DevF32Tensor(v_out_tile, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(inner_dim)});
            mm_pv.run(tP, tV0, cO0);
        }
        if (d_out_chunks > 1u) {
            auto tV1 = DevF32Tensor(v_out_tile + BD, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(inner_dim)});
            mm_pv.run(tP, tV1, cO1);
        }
        if (d_out_chunks > 2u) {
            auto tV2 = DevF32Tensor(v_out_tile + 2u * BD, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(inner_dim)});
            mm_pv.run(tP, tV2, cO2);
        }
        if (d_out_chunks > 3u) {
            auto tV3 = DevF32Tensor(v_out_tile + 3u * BD, dextents<int, 2>(int(BD), k_rem), array<int, 2>{1, int(inner_dim)});
            mm_pv.run(tP, tV3, cO3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_id * 8u + r;
            sInvL[row] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* o_base = out + q_batch_off + size_t(q0) * inner_dim + d_chunk_base;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto coord = cO0.get_multidimensional_index(i);
            uint row = uint(coord[1]);
            uint col = uint(coord[0]);
            if (q0 + row < p.q_len) {
                float inv = sInvL[row];
                size_t roff = size_t(row) * inner_dim + size_t(col);
                o_base[roff] = cO0[i] * inv;
                if (d_out_chunks > 1u) o_base[roff + BD] = cO1[i] * inv;
                if (d_out_chunks > 2u) o_base[roff + 2u * BD] = cO2[i] * inv;
                if (d_out_chunks > 3u) o_base[roff + 3u * BD] = cO3[i] * inv;
            }
        }
    }
}
#endif

// ============================================================================
// P1 + P2 Vision Accelerators:
// - NHWC-BF16 resident layout/norm/modulation primitives
// - Fused ChannelModulate + Residual + Activation (eliminates 3 memory sweeps)
// - Per-channel INT8 weight dequantization fallback + Metal 4 NAX W8A16 & BF16
//   zero-im2col Implicit-GEMM Conv2d (0 bytes intermediate im2col/gemm scratch!)
// ============================================================================

/// Permutes NCHW FP32 `[B, C, H*W]` -> NHWC BF16 `[B, H*W, C]` in one coalesced pass.
kernel void nchw_f32_to_nhwc_bf16(
    device const float* x [[buffer(0)]],
    device bf16_t* y [[buffer(1)]],
    constant LayoutPermuteParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.batch) * ulong(p.channels) * ulong(p.hw);
    if (ulong(gid) >= total) return;
    uint c = uint(ulong(gid) % ulong(p.channels));
    ulong tmp = ulong(gid) / ulong(p.channels);
    uint pos = uint(tmp % ulong(p.hw));
    uint b = uint(tmp / ulong(p.hw));
    ulong src = (ulong(b) * ulong(p.channels) + ulong(c)) * ulong(p.hw) + ulong(pos);
    y[gid] = f32_to_bf16(x[src]);
}

/// GroupNorm operating directly on NHWC BF16 `[B, H*W, C]` with FP32 reduction, optional FP32
/// affine `(weight, bias)`, and fused `VisionActivation`. One threadgroup (256 threads) per
/// `(batch, group)`.
kernel void group_norm_nhwc_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device bf16_t* y [[buffer(3)]],
    constant GroupNormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint total_groups = p.batch * p.num_groups;
    if (tgid >= total_groups) return;
    uint b = tgid / p.num_groups;
    uint g = tgid % p.num_groups;
    uint c_per_g = p.channels / p.num_groups;
    uint c_start = g * c_per_g;
    ulong group_elems = ulong(c_per_g) * ulong(p.hw);
    ulong batch_base = ulong(b) * ulong(p.hw) * ulong(p.channels);

    threadgroup float s_sum[256];
    threadgroup float s_sq[256];

    float l_sum = 0.0f;
    float l_sq = 0.0f;
    for (ulong i = ulong(tid); i < group_elems; i += 256ul) {
        uint lc = uint(i % ulong(c_per_g));
        uint pos = uint(i / ulong(c_per_g));
        float v = bf16_to_f32(x[batch_base + ulong(pos) * ulong(p.channels) + ulong(c_start + lc)]);
        l_sum += v;
        l_sq += v * v;
    }
    s_sum[tid] = l_sum;
    s_sq[tid] = l_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sq[tid] += s_sq[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_n = 1.0f / float(group_elems);
    float mean = s_sum[0] * inv_n;
    float var = max(s_sq[0] * inv_n - mean * mean, 0.0f);
    float inv_std = rsqrt(var + p.eps);

    for (ulong i = ulong(tid); i < group_elems; i += 256ul) {
        uint lc = uint(i % ulong(c_per_g));
        uint pos = uint(i / ulong(c_per_g));
        uint c = c_start + lc;
        ulong idx = batch_base + ulong(pos) * ulong(p.channels) + ulong(c);
        float v = (bf16_to_f32(x[idx]) - mean) * inv_std;
        if (p.has_affine != 0u) {
            v = v * weight[c] + bias[c];
        }
        y[idx] = f32_to_bf16(vision_apply_act(v, p.act_mode));
    }
}

struct ChannelModResParams {
    uint batch;
    uint channels;
    uint hw;
    uint mode;         // 0=AddBias, 1=MulScale, 2=FiLM
    uint has_residual;
    uint act_mode;
};

/// Fused NCHW FP32 `y = act(modulate(x, param, mode) + residual)` collapsing 3 full-tensor
/// memory passes (`channel_modulate` + `add_scaled` + `activation`) into 1 dispatch.
kernel void channel_modulate_residual_f32(
    device const float* x [[buffer(0)]],
    device const float* param [[buffer(1)]],
    device const float* residual [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant ChannelModResParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.batch) * ulong(p.channels) * ulong(p.hw);
    if (ulong(gid) >= total) return;
    ulong bc = ulong(gid) / ulong(p.hw);
    uint c = uint(bc % ulong(p.channels));
    uint b = uint(bc / ulong(p.channels));

    float v = x[gid];
    if (p.mode == 0u) {
        v = v + param[ulong(b) * ulong(p.channels) + ulong(c)];
    } else if (p.mode == 1u) {
        v = v * param[ulong(b) * ulong(p.channels) + ulong(c)];
    } else {
        ulong base = ulong(b) * ulong(2u * p.channels);
        float scale = param[base + ulong(c)];
        float shift = param[base + ulong(p.channels) + ulong(c)];
        v = v * (1.0f + scale) + shift;
    }
    if (p.has_residual != 0u) {
        v += residual[gid];
    }
    y[gid] = vision_apply_act(v, p.act_mode);
}

/// Fused NHWC BF16 `y = act(modulate(x, param, mode) + residual)` operating directly in NHWC BF16.
kernel void channel_modulate_residual_nhwc_bf16(
    device const bf16_t* x [[buffer(0)]],
    device const float* param [[buffer(1)]],
    device const bf16_t* residual [[buffer(2)]],
    device bf16_t* y [[buffer(3)]],
    constant ChannelModResParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.batch) * ulong(p.channels) * ulong(p.hw);
    if (ulong(gid) >= total) return;
    uint c = uint(ulong(gid) % ulong(p.channels));
    ulong tmp = ulong(gid) / ulong(p.channels);
    uint b = uint(tmp / ulong(p.hw));

    float v = bf16_to_f32(x[gid]);
    if (p.mode == 0u) {
        v = v + param[ulong(b) * ulong(p.channels) + ulong(c)];
    } else if (p.mode == 1u) {
        v = v * param[ulong(b) * ulong(p.channels) + ulong(c)];
    } else {
        ulong base = ulong(b) * ulong(2u * p.channels);
        float scale = param[base + ulong(c)];
        float shift = param[base + ulong(p.channels) + ulong(c)];
        v = v * (1.0f + scale) + shift;
    }
    if (p.has_residual != 0u) {
        v += bf16_to_f32(residual[gid]);
    }
    y[gid] = f32_to_bf16(vision_apply_act(v, p.act_mode));
}

struct DequantConvW8Params {
    uint c_out;
    uint k_dim;
};

/// Dequantizes per-output-channel symmetric INT8 conv weights `[Cout, K]` + `scale[Cout]` to BF16
/// for portable Metal 2/3 & CUDA fallback paths.
kernel void dequant_conv_w8_to_bf16(
    device const char* w_i8 [[buffer(0)]],
    device const float* w_scale [[buffer(1)]],
    device bf16_t* w_bf16 [[buffer(2)]],
    constant DequantConvW8Params& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = ulong(p.c_out) * ulong(p.k_dim);
    if (ulong(gid) >= total) return;
    uint n = uint(ulong(gid) / ulong(p.k_dim));
    w_bf16[gid] = f32_to_bf16(float(int(w_i8[gid])) * w_scale[n]);
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
struct ImplicitConvParams {
    uint batch;
    uint c_in;
    uint c_out;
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
    uint has_bias;
    uint has_residual;
    uint act_mode;
};

/// Zero-im2col Metal 4 NAX Implicit-GEMM 2D Convolution (`BM x BN x BK` tile, 128 threads = 4
/// simdgroups, `BK = 64` native M5 NAX K-tile).
/// - Eliminates the 9x global `im2col` buffer write+read AND the `nhwc_to_nchw` transpose pass.
/// - Consumes standard `[Cout, Cin, kh, kw]` weights without offline repacking:
///   * For BF16 weights (`!IS_W8`): streams `w_bf16` DIRECTLY from device memory via
///     `DevBf16Tensor` (zero `sB` threadgroup staging, 100% coalesced hardware NAX prefetch!).
///   * For W8A16 (`IS_W8`): coalesced contiguous `int8` loads into `sB` with exact FP32 per-channel
///     `w_scale[c_out]` multiplication in the register epilogue.
/// - Fuses `bias`, optional `residual`, and `VisionActivation` directly in registers.
template <uint BM, uint BN, uint BK, bool IS_NHWC, bool IS_W8>
static inline void conv2d_implicit_nax_impl(
    device const float* x_nchw,
    device const bfloat* x_nhwc,
    device const bfloat* w_bf16,
    device const char* w_i8,
    device const float* w_scale,
    device const bfloat* bias,
    device const float* res_nchw,
    device const bfloat* res_nhwc,
    device float* y_nchw,
    device bfloat* y_nhwc,
    constant ImplicitConvParams& p,
    uint2 tgid,
    uint tid,
    threadgroup uint* s_b,
    threadgroup uint* s_oh,
    threadgroup uint* s_ow,
    threadgroup uint* s_c,
    threadgroup uint* s_kh,
    threadgroup uint* s_kw,
    threadgroup bfloat* sA,
    threadgroup bfloat* sB
) {
    uint hw_out = p.h_out * p.w_out;
    uint m_dim = p.batch * hw_out;
    uint row0 = tgid.y * BM;
    uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= p.c_out) return;

    uint m_rem = min(BM, m_dim - row0);
    uint n_rem = min(BN, p.c_out - col0);
    uint khw = p.kh * p.kw;
    uint k_dim = p.c_in * khw;
    ulong hw_in = ulong(p.h_in) * ulong(p.w_in);
    ulong hw_out_ul = ulong(hw_out);
    bool is_1x1 = (p.kh == 1u && p.kw == 1u);

    // Precompute spatial (b, oh, ow) once per threadgroup to avoid integer div inside K-loop.
    if (tid < BM) {
        uint gm = row0 + tid;
        if (gm < m_dim) {
            uint b = gm / hw_out;
            uint rem = gm - b * hw_out;
            uint oh = rem / p.w_out;
            uint ow = rem - oh * p.w_out;
            s_b[tid] = b;
            s_oh[tid] = oh;
            s_ow[tid] = ow;
        } else {
            s_b[tid] = 0u;
            s_oh[tid] = 0u;
            s_ow[tid] = 0u;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    using TgBf16Tensor = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using DevBf16Tensor = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        int(BM), int(BN), int(BK),
        false, // transpose_left
        true,  // transpose_right: W / sB is [N, K] row-major
        true,  // relaxed_precision for full-rate M5 NAX throughput
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto cT = mm.template get_destination_cooperative_tensor<TgBf16Tensor, DevBf16Tensor, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    constexpr uint A_ELEMS = BM * BK;
    constexpr uint B_ELEMS = BN * BK;
    device bfloat* w_base = IS_W8 ? nullptr : (const_cast<device bfloat*>(w_bf16) + size_t(col0) * size_t(k_dim));

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        uint k_rem = min(BK, k_dim - k0);

        // Precompute (c, kh_i, kw_i) ONCE per k_loc (only BK threads, zero div inside load loop!)
        if (tid < BK) {
            uint k_idx = k0 + tid;
            if (tid < k_rem) {
                if (is_1x1) {
                    s_c[tid] = k_idx;
                    s_kh[tid] = 0u;
                    s_kw[tid] = 0u;
                } else {
                    uint c = k_idx / khw;
                    uint rem_k = k_idx - c * khw;
                    uint kh_i = rem_k / p.kw;
                    uint kw_i = rem_k - kh_i * p.kw;
                    s_c[tid] = c;
                    s_kh[tid] = kh_i;
                    s_kw[tid] = kw_i;
                }
            } else {
                s_c[tid] = 0u;
                s_kh[tid] = 0u;
                s_kw[tid] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Cooperative tile load into sA[BM, BK] — ZERO integer division inside loop!
        for (uint idx = tid; idx < A_ELEMS; idx += 128u) {
            uint m_loc;
            uint k_loc;
            if (IS_NHWC && is_1x1) {
                k_loc = idx & (BK - 1u);
                m_loc = idx / BK;
            } else {
                // Contiguous threads along m_loc (ow) give coalesced 128B cache-line loads in NCHW!
                m_loc = idx & (BM - 1u);
                k_loc = idx / BM;
            }
            bfloat v = bfloat(0.0f);
            if (m_loc < m_rem && k_loc < k_rem) {
                uint c = s_c[k_loc];
                int ih = int(s_oh[m_loc] * p.sh + s_kh[k_loc]) - int(p.ph);
                int iw = int(s_ow[m_loc] * p.sw + s_kw[k_loc]) - int(p.pw);
                if (ih >= 0 && ih < int(p.h_in) && iw >= 0 && iw < int(p.w_in)) {
                    uint b = s_b[m_loc];
                    if (IS_NHWC) {
                        ulong x_idx = ((ulong(b) * hw_in + ulong(ih) * ulong(p.w_in) + ulong(iw))
                            * ulong(p.c_in) + ulong(c));
                        v = x_nhwc[x_idx];
                    } else {
                        ulong x_idx = ((ulong(b) * ulong(p.c_in) + ulong(c)) * hw_in
                            + ulong(ih) * ulong(p.w_in) + ulong(iw));
                        v = bfloat(x_nchw[x_idx]);
                    }
                }
            }
            sA[m_loc * BK + k_loc] = v;
        }

        if (IS_W8) {
            // Contiguous 1-byte INT8 coalesced loads along k_loc into sB[BN, BK]
            for (uint idx = tid; idx < B_ELEMS; idx += 128u) {
                uint k_loc = idx & (BK - 1u);
                uint n_loc = idx / BK;
                bfloat v = bfloat(0.0f);
                if (n_loc < n_rem && k_loc < k_rem) {
                    uint gn = col0 + n_loc;
                    v = bfloat(int(w_i8[ulong(gn) * ulong(k_dim) + ulong(k0 + k_loc)]));
                }
                sB[n_loc * BK + k_loc] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = TgBf16Tensor(sA, dextents<int, 2>(int(BK), int(BM)), array<int, 2>{1, int(BK)});
            auto tB = TgBf16Tensor(sB, dextents<int, 2>(int(BK), int(BN)), array<int, 2>{1, int(BK)});
            mm.run(tA, tB, cT);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Direct device tensor weight streaming: ZERO sB staging!
            auto tA = TgBf16Tensor(sA, dextents<int, 2>(int(k_rem), int(m_rem)), array<int, 2>{1, int(BK)});
            auto tB = DevBf16Tensor(w_base + k0, dextents<int, 2>(int(k_rem), int(n_rem)), array<int, 2>{1, int(k_dim)});
            mm.run(tA, tB, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Register epilogue: optional per-channel INT8 scale, bias, residual add, activation -> store.
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coord = cT.get_multidimensional_index(i);
            uint m_loc = uint(coord[1]);
            uint n_loc = uint(coord[0]);
            if (m_loc < m_rem && n_loc < n_rem) {
                uint gn = col0 + n_loc;
                float v = cT[i];
                if (IS_W8) {
                    v *= w_scale[gn];
                }
                if (p.has_bias != 0u) {
                    v += float(bias[gn]);
                }
                if (IS_NHWC) {
                    ulong y_idx = ulong(row0 + m_loc) * ulong(p.c_out) + ulong(gn);
                    if (p.has_residual != 0u) {
                        v += float(res_nhwc[y_idx]);
                    }
                    y_nhwc[y_idx] = bfloat(vision_apply_act(v, p.act_mode));
                } else {
                    uint b = s_b[m_loc];
                    uint oh = s_oh[m_loc];
                    uint ow = s_ow[m_loc];
                    ulong y_idx = ((ulong(b) * ulong(p.c_out) + ulong(gn)) * hw_out_ul
                        + ulong(oh) * ulong(p.w_out) + ulong(ow));
                    if (p.has_residual != 0u) {
                        v += res_nchw[y_idx];
                    }
                    y_nchw[y_idx] = vision_apply_act(v, p.act_mode);
                }
            }
        }
    }
}

/// Zero-im2col Metal 4 NAX BF16-weight Conv2d (`NCHW FP32` in/out, `64x64x64`, direct device W).
kernel void conv2d_implicit_nax_bf16(
    device const float* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant ImplicitConvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint s_b[64];
    threadgroup uint s_oh[64];
    threadgroup uint s_ow[64];
    threadgroup uint s_c[64];
    threadgroup uint s_kh[64];
    threadgroup uint s_kw[64];
    threadgroup bfloat sA[64 * 64];
    conv2d_implicit_nax_impl<64u, 64u, 64u, false, false>(
        x, nullptr, w, nullptr, nullptr, bias, residual, nullptr, y, nullptr, p, tgid, tid,
        s_b, s_oh, s_ow, s_c, s_kh, s_kw, sA, nullptr
    );
}

/// Narrow-channel Zero-im2col Metal 4 NAX BF16-weight Conv2d (`NCHW FP32`, `64x32x64`, direct W).
kernel void conv2d_implicit_nax_bf16_bn32(
    device const float* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant ImplicitConvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint s_b[64];
    threadgroup uint s_oh[64];
    threadgroup uint s_ow[64];
    threadgroup uint s_c[64];
    threadgroup uint s_kh[64];
    threadgroup uint s_kw[64];
    threadgroup bfloat sA[64 * 64];
    conv2d_implicit_nax_impl<64u, 32u, 64u, false, false>(
        x, nullptr, w, nullptr, nullptr, bias, residual, nullptr, y, nullptr, p, tgid, tid,
        s_b, s_oh, s_ow, s_c, s_kh, s_kw, sA, nullptr
    );
}

/// Zero-im2col Metal 4 NAX BF16-resident Conv2d (`NHWC BF16`, `64x64x64`, direct W).
kernel void conv2d_implicit_nhwc_nax_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* bias [[buffer(2)]],
    device const bfloat* residual [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant ImplicitConvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint s_b[64];
    threadgroup uint s_oh[64];
    threadgroup uint s_ow[64];
    threadgroup uint s_c[64];
    threadgroup uint s_kh[64];
    threadgroup uint s_kw[64];
    threadgroup bfloat sA[64 * 64];
    conv2d_implicit_nax_impl<64u, 64u, 64u, true, false>(
        nullptr, x, w, nullptr, nullptr, bias, nullptr, residual, nullptr, y, p, tgid, tid,
        s_b, s_oh, s_ow, s_c, s_kh, s_kw, sA, nullptr
    );
}

/// Zero-im2col Metal 4 NAX W8A16 per-channel INT8-weight Conv2d (`NCHW FP32`, `64x64x32`, 8 KiB).
kernel void conv2d_implicit_nax_w8a16(
    device const float* x [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scale [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device const float* residual [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant ImplicitConvParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint s_b[64];
    threadgroup uint s_oh[64];
    threadgroup uint s_ow[64];
    threadgroup uint s_c[32];
    threadgroup uint s_kh[32];
    threadgroup uint s_kw[32];
    threadgroup bfloat sA[64 * 32];
    threadgroup bfloat sB[64 * 32];
    conv2d_implicit_nax_impl<64u, 64u, 32u, false, true>(
        x, nullptr, nullptr, w_i8, w_scale, bias, residual, nullptr, y, nullptr, p, tgid, tid,
        s_b, s_oh, s_ow, s_c, s_kh, s_kw, sA, sB
    );
}

/// Narrow-channel Zero-im2col Metal 4 NAX W8A16 Conv2d (`NCHW FP32`, `64x32x32`, 6 KiB).
kernel void conv2d_implicit_nax_w8a16_bn32(
    device const float* x [[buffer(0)]],
    device const char* w_i8 [[buffer(1)]],
    device const float* w_scale [[buffer(2)]],
    device const bfloat* bias [[buffer(3)]],
    device const float* residual [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant ImplicitConvParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint s_b[64];
    threadgroup uint s_oh[64];
    threadgroup uint s_ow[64];
    threadgroup uint s_c[32];
    threadgroup uint s_kh[32];
    threadgroup uint s_kw[32];
    threadgroup bfloat sA[64 * 32];
    threadgroup bfloat sB[32 * 32];
    conv2d_implicit_nax_impl<64u, 32u, 32u, false, true>(
        x, nullptr, nullptr, w_i8, w_scale, bias, residual, nullptr, y, nullptr, p, tgid, tid,
        s_b, s_oh, s_ow, s_c, s_kh, s_kw, sA, sB
    );
}
#endif
