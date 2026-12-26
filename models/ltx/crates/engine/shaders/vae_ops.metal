#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Pure-Metal FP32 Video VAE (3D Conv), Spatial Upscaler, Audio VAE (2D Causal),
// and BigVGAN v2 Stereo Vocoder (1D Conv / TransposeConv / SnakeBeta) Kernels
// ============================================================================

/// 3D Convolution in FP32: `x[C_in, T, H, W]`, `w[C_out, C_in, kt, kh, kw]`, `bias[C_out]`
/// -> `y[C_out, T, H, W]`.
/// `temporal_pad_mode`:
///   - `0`: symmetric zero padding `(kt/2, kt/2)` (standard `nn.Conv3d`, e.g. `LatentUpsampler`)
///   - `1`: symmetric edge-frame replicate padding `(kt/2, kt/2)` (`CausalConv3d(causal=False)`)
///   - `2`: causal edge-frame replicate padding `(kt-1, 0)` (`CausalConv3d(causal=True)`)
/// Grid: `(W, H, C_out * T)` threads.
kernel void conv3d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& c_in [[buffer(4)]],
    constant uint& c_out [[buffer(5)]],
    constant uint& t_dim [[buffer(6)]],
    constant uint& h_dim [[buffer(7)]],
    constant uint& w_dim [[buffer(8)]],
    constant uint& kt [[buffer(9)]],
    constant uint& kh [[buffer(10)]],
    constant uint& kw [[buffer(11)]],
    constant uint& temporal_pad_mode [[buffer(12)]],
    constant uint& has_bias [[buffer(13)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint ow = gid.x;
    uint oh = gid.y;
    uint ct = gid.z;
    if (ow >= w_dim || oh >= h_dim || ct >= c_out * t_dim) return;

    uint oc = ct / t_dim;
    uint ot = ct % t_dim;

    int pad_t = (temporal_pad_mode == 2u) ? int(kt - 1) : int(kt / 2);
    int pad_h = int(kh / 2);
    int pad_w = int(kw / 2);

    float acc = (has_bias != 0) ? bias[oc] : 0.0f;
    ulong w_oc_base = (ulong)oc * (ulong)c_in * (ulong)(kt * kh * kw);
    ulong hw = (ulong)h_dim * (ulong)w_dim;
    ulong thw = (ulong)t_dim * hw;

    if (kt == 3u && kh == 3u && kw == 3u) {
        int it_idx[3];
        bool it_valid[3];
        for (uint dt = 0; dt < 3; ++dt) {
            int it = int(ot) + int(dt) - pad_t;
            if (it < 0) {
                if (temporal_pad_mode != 0u) { it = 0; it_valid[dt] = true; }
                else { it_valid[dt] = false; }
            } else if (it >= int(t_dim)) {
                if (temporal_pad_mode != 0u) { it = int(t_dim) - 1; it_valid[dt] = true; }
                else { it_valid[dt] = false; }
            } else {
                it_valid[dt] = true;
            }
            it_idx[dt] = it;
        }
        int ih_idx[3];
        bool ih_valid[3];
        for (uint dh = 0; dh < 3; ++dh) {
            int ih = int(oh) + int(dh) - 1;
            ih_valid[dh] = (ih >= 0 && ih < int(h_dim));
            ih_idx[dh] = ih;
        }
        int iw_idx[3];
        bool iw_valid[3];
        for (uint dw = 0; dw < 3; ++dw) {
            int iw = int(ow) + int(dw) - 1;
            iw_valid[dw] = (iw >= 0 && iw < int(w_dim));
            iw_idx[dw] = iw;
        }

        for (uint ic = 0; ic < c_in; ++ic) {
            ulong x_ic_base = (ulong)ic * thw;
            ulong w_ic_base = w_oc_base + (ulong)ic * 27ul;
            #pragma clang loop unroll(full)
            for (uint dt = 0; dt < 3; ++dt) {
                if (!it_valid[dt]) continue;
                ulong x_t_base = x_ic_base + (ulong)it_idx[dt] * hw;
                ulong w_t_base = w_ic_base + (ulong)dt * 9ul;
                #pragma clang loop unroll(full)
                for (uint dh = 0; dh < 3; ++dh) {
                    if (!ih_valid[dh]) continue;
                    ulong x_h_base = x_t_base + (ulong)ih_idx[dh] * (ulong)w_dim;
                    ulong w_h_base = w_t_base + (ulong)dh * 3ul;
                    if (iw_valid[0]) acc = fma(x[x_h_base + (ulong)iw_idx[0]], w[w_h_base + 0ul], acc);
                    if (iw_valid[1]) acc = fma(x[x_h_base + (ulong)iw_idx[1]], w[w_h_base + 1ul], acc);
                    if (iw_valid[2]) acc = fma(x[x_h_base + (ulong)iw_idx[2]], w[w_h_base + 2ul], acc);
                }
            }
        }
    } else {
        for (uint ic = 0; ic < c_in; ++ic) {
            ulong x_ic_base = (ulong)ic * thw;
            ulong w_ic_base = w_oc_base + (ulong)ic * (ulong)(kt * kh * kw);
            for (uint dt = 0; dt < kt; ++dt) {
                int it = int(ot) + int(dt) - pad_t;
                if (it < 0) {
                    if (temporal_pad_mode != 0u) {
                        it = 0;
                    } else {
                        continue;
                    }
                }
                if (it >= int(t_dim)) {
                    if (temporal_pad_mode != 0u) {
                        it = int(t_dim) - 1;
                    } else {
                        continue;
                    }
                }
                ulong x_t_base = x_ic_base + (ulong)it * hw;
                ulong w_t_base = w_ic_base + (ulong)dt * (ulong)(kh * kw);
                for (uint dh = 0; dh < kh; ++dh) {
                    int ih = int(oh) + int(dh) - pad_h;
                    if (ih < 0 || ih >= int(h_dim)) continue;
                    ulong x_h_base = x_t_base + (ulong)ih * (ulong)w_dim;
                    ulong w_h_base = w_t_base + (ulong)dh * (ulong)kw;
                    for (uint dw = 0; dw < kw; ++dw) {
                        int iw = int(ow) + int(dw) - pad_w;
                        if (iw < 0 || iw >= int(w_dim)) continue;
                        acc = fma(x[x_h_base + (ulong)iw], w[w_h_base + (ulong)dw], acc);
                    }
                }
            }
        }
    }

    y[(ulong)oc * thw + (ulong)ot * hw + (ulong)oh * (ulong)w_dim + (ulong)ow] = acc;
}

/// 2D Convolution in FP32: `x[B, C_in, H, W]`, `w[C_out, C_in, kh, kw]`, `bias[C_out]`
/// -> `y[B, C_out, H, W]`. Supports `causal_h != 0` (pad `(kh-1, 0)` on H for LTX Audio VAE).
/// Grid: `(W, H, B * C_out)` threads.
kernel void conv2d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& c_in [[buffer(5)]],
    constant uint& c_out [[buffer(6)]],
    constant uint& h_dim [[buffer(7)]],
    constant uint& w_dim [[buffer(8)]],
    constant uint& kh [[buffer(9)]],
    constant uint& kw [[buffer(10)]],
    constant uint& causal_h [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint ow = gid.x;
    uint oh = gid.y;
    uint bc = gid.z;
    if (ow >= w_dim || oh >= h_dim || bc >= batch * c_out) return;

    uint b = bc / c_out;
    uint oc = bc % c_out;

    int pad_h = (causal_h != 0) ? int(kh - 1) : int(kh / 2);
    int pad_w = int(kw / 2);

    float acc = (has_bias != 0) ? bias[oc] : 0.0f;
    ulong hw = (ulong)h_dim * (ulong)w_dim;
    ulong x_b_base = (ulong)b * (ulong)c_in * hw;
    ulong w_oc_base = (ulong)oc * (ulong)c_in * (ulong)(kh * kw);

    for (uint ic = 0; ic < c_in; ++ic) {
        ulong x_ic = x_b_base + (ulong)ic * hw;
        ulong w_ic = w_oc_base + (ulong)ic * (ulong)(kh * kw);
        for (uint dh = 0; dh < kh; ++dh) {
            int ih = int(oh) + int(dh) - pad_h;
            if (ih < 0 || ih >= int(h_dim)) continue;
            for (uint dw = 0; dw < kw; ++dw) {
                int iw = int(ow) + int(dw) - pad_w;
                if (iw < 0 || iw >= int(w_dim)) continue;
                acc = fma(x[x_ic + (ulong)ih * (ulong)w_dim + (ulong)iw], w[w_ic + (ulong)(dh * kw + dw)], acc);
            }
        }
    }

    y[(ulong)b * (ulong)c_out * hw + (ulong)oc * hw + (ulong)oh * (ulong)w_dim + (ulong)ow] = acc;
}

/// Dilated 1D Convolution in FP32 (BigVGAN v2): `x[C_in, L]`, `w[C_out, C_in, K]`, `bias[C_out]`
/// -> `y[C_out, L]` with symmetric zero padding `((K - 1) * dilation) / 2`.
/// Grid: `(L, C_out, 1)` threads.
kernel void conv1d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& c_in [[buffer(4)]],
    constant uint& c_out [[buffer(5)]],
    constant uint& len [[buffer(6)]],
    constant uint& k_size [[buffer(7)]],
    constant uint& dilation [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint pos = gid.x;
    uint oc = gid.y;
    if (pos >= len || oc >= c_out) return;

    int pad = int(((k_size - 1) * dilation) / 2);
    float acc = (has_bias != 0) ? bias[oc] : 0.0f;
    ulong w_oc = (ulong)oc * (ulong)c_in * (ulong)k_size;

    for (uint ic = 0; ic < c_in; ++ic) {
        ulong x_ic = (ulong)ic * (ulong)len;
        ulong w_ic = w_oc + (ulong)ic * (ulong)k_size;
        for (uint k = 0; k < k_size; ++k) {
            int ip = int(pos) + int(k * dilation) - pad;
            if (ip < 0 || ip >= int(len)) continue;
            acc = fma(x[x_ic + (ulong)ip], w[w_ic + (ulong)k], acc);
        }
    }
    y[(ulong)oc * (ulong)len + (ulong)pos] = acc;
}

/// 1D Transposed Convolution in FP32 (BigVGAN v2 upsampler):
/// `x[C_in, L_in]`, `w[C_in, C_out, K]`, `bias[C_out]` -> `y[C_out, L_out]`
/// where `L_out = L_in * stride`, `pad = (K - stride) / 2`.
/// Grid: `(L_out, C_out, 1)` threads.
kernel void transpose_conv1d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& c_in [[buffer(4)]],
    constant uint& c_out [[buffer(5)]],
    constant uint& l_in [[buffer(6)]],
    constant uint& l_out [[buffer(7)]],
    constant uint& k_size [[buffer(8)]],
    constant uint& stride [[buffer(9)]],
    constant uint& pad [[buffer(10)]],
    constant uint& has_bias [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint op = gid.x;
    uint oc = gid.y;
    if (op >= l_out || oc >= c_out) return;

    float acc = (has_bias != 0) ? bias[oc] : 0.0f;
    for (uint k = 0; k < k_size; ++k) {
        int num = int(op) + int(pad) - int(k);
        if (num < 0 || (num % int(stride)) != 0) continue;
        int ip = num / int(stride);
        if (ip < 0 || ip >= int(l_in)) continue;
        for (uint ic = 0; ic < c_in; ++ic) {
            ulong w_idx = ((ulong)ic * (ulong)c_out + (ulong)oc) * (ulong)k_size + (ulong)k;
            acc = fma(x[(ulong)ic * (ulong)l_in + (ulong)ip], w[w_idx], acc);
        }
    }
    y[(ulong)oc * (ulong)l_out + (ulong)op] = acc;
}

/// PixelNorm across channels `C` at every spatial-temporal position `s in [0..spatial)`:
/// `y[c, s] = x[c, s] * rsqrt(mean_c(x[c, s]^2) + eps)`.
/// Grid: `(spatial, 1, 1)` threads.
kernel void pixel_norm_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& channels [[buffer(2)]],
    constant uint& spatial [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint s [[thread_position_in_grid]]
) {
    if (s >= spatial) return;
    float sum_sq = 0.0f;
    for (uint c = 0; c < channels; ++c) {
        float v = x[(ulong)c * (ulong)spatial + (ulong)s];
        sum_sq = fma(v, v, sum_sq);
    }
    float inv_rms = rsqrt(sum_sq / float(channels) + eps);
    for (uint c = 0; c < channels; ++c) {
        ulong idx = (ulong)c * (ulong)spatial + (ulong)s;
        y[idx] = x[idx] * inv_rms;
    }
}

/// GroupNorm over `[C, spatial]` FP32 with learned affine `weight[C]` and `bias[C]`.
/// Grid: `(num_groups, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void group_norm_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    constant uint& spatial [[buffer(5)]],
    constant uint& num_groups [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint grp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (grp >= num_groups) return;
    uint cpg = channels / num_groups;
    uint c0 = grp * cpg;
    ulong elems = (ulong)cpg * (ulong)spatial;

    float sum = 0.0f;
    for (ulong idx = tid; idx < elems; idx += 256) {
        uint c = c0 + uint(idx / spatial);
        ulong s = idx % spatial;
        sum += x[(ulong)c * (ulong)spatial + s];
    }
    sum = simd_sum(sum);
    threadgroup float sg[8];
    if (lane == 0) sg[sgitg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float t = simd_sum((lane < 8) ? sg[lane] : 0.0f);
        if (lane == 0) sg[0] = t / float(elems);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sg[0];

    float var = 0.0f;
    for (ulong idx = tid; idx < elems; idx += 256) {
        uint c = c0 + uint(idx / spatial);
        ulong s = idx % spatial;
        float d = x[(ulong)c * (ulong)spatial + s] - mean;
        var = fma(d, d, var);
    }
    var = simd_sum(var);
    if (lane == 0) sg[sgitg] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float t = simd_sum((lane < 8) ? sg[lane] : 0.0f);
        if (lane == 0) sg[0] = rsqrt(t / float(elems) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = sg[0];

    for (ulong idx = tid; idx < elems; idx += 256) {
        uint c = c0 + uint(idx / spatial);
        ulong s = idx % spatial;
        ulong pos = (ulong)c * (ulong)spatial + s;
        float norm = (x[pos] - mean) * inv_std;
        y[pos] = fma(norm, weight[c], bias[c]);
    }
}

/// FP32 SiLU activation (safe in-place).
kernel void silu_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float v = x[gid];
    y[gid] = v / (1.0f + exp(-v));
}

/// FP32 elementwise residual add: `out = a + b` (safe in-place).
kernel void add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    out[gid] = a[gid] + b[gid];
}

/// BigVGAN v2 SnakeBeta activation in FP32 (log-scale alpha/beta parameters):
/// `y[c, t] = x[c, t] + (1 / (exp(beta[c]) + 1e-9)) * sin^2(exp(alpha[c]) * x[c, t])`.
/// Grid: `(L, C, 1)` threads.
kernel void snake_beta_f32(
    device const float* x [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    constant uint& len [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint t = gid.x;
    uint c = gid.y;
    if (t >= len || c >= channels) return;
    ulong idx = (ulong)c * (ulong)len + (ulong)t;
    float v = x[idx];
    float a = exp(alpha[c]);
    float b = exp(beta[c]);
    float s = sin(a * v);
    y[idx] = v + (s * s) / (b + 1e-9f);
}

/// 3D Depth-to-Space rearrangement matching LTX-2 `DepthToSpaceUpsample`:
/// `x[c_out * st * sh * sw, T, H, W]` -> `y[c_out, T_out, H * sh, W * sw]`
/// where channel packing order is `(c_out, st, sh, sw)` and `trim_first_t != 0` drops
/// output frame 0 when `st > 1` (`T_out = T * st - 1`).
/// Grid: `(W * sw, H * sh, c_out * T_out)` threads.
kernel void depth_to_space_3d_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& c_out [[buffer(2)]],
    constant uint& t_in [[buffer(3)]],
    constant uint& h_in [[buffer(4)]],
    constant uint& w_in [[buffer(5)]],
    constant uint& st [[buffer(6)]],
    constant uint& sh [[buffer(7)]],
    constant uint& sw [[buffer(8)]],
    constant uint& trim_first_t [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint w_out = w_in * sw;
    uint h_out = h_in * sh;
    uint t_offset = (trim_first_t != 0 && st > 1) ? (st - 1) : 0u;
    uint t_out = t_in * st - t_offset;

    uint ow = gid.x;
    uint oh = gid.y;
    uint ct = gid.z;
    if (ow >= w_out || oh >= h_out || ct >= c_out * t_out) return;

    uint oc = ct / t_out;
    uint ot = ct % t_out;
    uint full_t = ot + t_offset;

    uint it = full_t / st;
    uint rt = full_t % st;
    uint ih = oh / sh;
    uint rh = oh % sh;
    uint iw = ow / sw;
    uint rw = ow % sw;

    uint ic = ((oc * st + rt) * sh + rh) * sw + rw;
    ulong in_idx = (((ulong)ic * (ulong)t_in + (ulong)it) * (ulong)h_in + (ulong)ih) * (ulong)w_in + (ulong)iw;
    ulong out_idx = (((ulong)oc * (ulong)t_out + (ulong)ot) * (ulong)h_out + (ulong)oh) * (ulong)w_out + (ulong)ow;
    y[out_idx] = x[in_idx];
}

// ============================================================================
// P0.1: High-Throughput Channels-Last [T, H, W, C] BF16 Video VAE Kernels
// ============================================================================

/// Extracts a 3x3x3 im2col patch matrix `col[m_count, 27 * c_in]` (BF16) from a
/// Channels-Last tensor `x[t_dim, h_dim, w_dim, c_in]` (BF16) for flattened output
/// pixel indices `m in [m_start, m_start + m_count)` where `m = (ot * h_dim + oh) * w_dim + ow`.
///
/// Channel packing inside each row matches weights permuted to `[C_out, 3, 3, 3, C_in]`,
/// enabling 100% coalesced `bfloat4` copies and direct Metal 4 NAX BF16 GEMM dispatch.
/// `temporal_pad_mode`: 0 = zero, 1 = symmetric edge-replicate, 2 = causal edge-replicate.
/// Grid: `(c_in, 27, m_count)` threads (or `(c_in/4, 27, m_count)` vectorized when `c_in % 4 == 0`).
kernel void im2col_3d_nhwc_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* col [[buffer(1)]],
    constant uint& t_dim [[buffer(2)]],
    constant uint& h_dim [[buffer(3)]],
    constant uint& w_dim [[buffer(4)]],
    constant uint& c_in [[buffer(5)]],
    constant uint& m_start [[buffer(6)]],
    constant uint& m_count [[buffer(7)]],
    constant uint& temporal_pad_mode [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint local_m = gid.z;
    uint tap = gid.y;
    uint c_vec = gid.x;
    uint c4 = c_in >> 2;
    if (local_m >= m_count || tap >= 27u || c_vec >= c4) return;

    uint m = m_start + local_m;
    uint hw = h_dim * w_dim;
    uint ot = m / hw;
    uint rem = m % hw;
    uint oh = rem / w_dim;
    uint ow = rem % w_dim;

    uint dt = tap / 9u;
    uint rem_tap = tap % 9u;
    uint dh = rem_tap / 3u;
    uint dw = rem_tap % 3u;

    int pad_t = (temporal_pad_mode == 2u) ? 2 : 1;
    int it = int(ot) + int(dt) - pad_t;
    int ih = int(oh) + int(dh) - 1;
    int iw = int(ow) + int(dw) - 1;

    bool valid = (ih >= 0 && ih < int(h_dim) && iw >= 0 && iw < int(w_dim));
    if (valid) {
        if (it < 0) {
            if (temporal_pad_mode != 0u) it = 0;
            else valid = false;
        } else if (it >= int(t_dim)) {
            if (temporal_pad_mode != 0u) it = int(t_dim) - 1;
            else valid = false;
        }
    }

    ulong dst_base = ((ulong)local_m * 27ul + (ulong)tap) * (ulong)c_in + (ulong)(c_vec << 2);
    if (valid) {
        ulong src_pixel = ((ulong)it * (ulong)h_dim + (ulong)ih) * (ulong)w_dim + (ulong)iw;
        ulong src_base = src_pixel * (ulong)c_in + (ulong)(c_vec << 2);
        *reinterpret_cast<device bfloat4*>(col + dst_base) =
            *reinterpret_cast<device const bfloat4*>(x + src_base);
    } else {
        *reinterpret_cast<device bfloat4*>(col + dst_base) = bfloat4(bfloat(0.0f));
    }
}

/// Fused PixelNorm + SiLU over Channels-Last `[num_pixels, channels]` BF16:
///   `norm = x * rsqrt(mean_c(x^2) + eps)`
///   `y = norm / (1 + exp(-norm))`
/// Grid: `(num_pixels, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void pixel_norm_silu_nhwc_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant uint& channels [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device const bfloat* x_row = x + (ulong)row * (ulong)channels;
    device bfloat* y_row = y + (ulong)row * (ulong)channels;

    float sum_sq = 0.0f;
    for (uint c = tid; c < channels; c += 256) {
        float v = float(x_row[c]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    if (lane == 0) sg_sums[sgitg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = (lane < 8) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0) sg_sums[0] = rsqrt(total / float(channels) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    for (uint c = tid; c < channels; c += 256) {
        float v = float(x_row[c]) * inv_rms;
        y_row[c] = bfloat(v / (1.0f + exp(-v)));
    }
}

/// Channels-Last 3D Depth-to-Space rearrangement in BF16:
/// `x[T_in, H_in, W_in, c_out * st * sh * sw]` -> `y[T_out, H_in * sh, W_in * sw, c_out]`.
/// Grid: `(c_out, W_in * sw, T_out * H_in * sh)` threads.
kernel void depth_to_space_3d_nhwc_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant uint& c_out [[buffer(2)]],
    constant uint& t_in [[buffer(3)]],
    constant uint& h_in [[buffer(4)]],
    constant uint& w_in [[buffer(5)]],
    constant uint& st [[buffer(6)]],
    constant uint& sh [[buffer(7)]],
    constant uint& sw [[buffer(8)]],
    constant uint& trim_first_t [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint w_out = w_in * sw;
    uint h_out = h_in * sh;
    uint t_offset = (trim_first_t != 0 && st > 1) ? (st - 1) : 0u;
    uint t_out = t_in * st - t_offset;

    uint oc = gid.x;
    uint ow = gid.y;
    uint th = gid.z;
    if (oc >= c_out || ow >= w_out || th >= t_out * h_out) return;

    uint ot = th / h_out;
    uint oh = th % h_out;
    uint full_t = ot + t_offset;

    uint it = full_t / st;
    uint rt = full_t % st;
    uint ih = oh / sh;
    uint rh = oh % sh;
    uint iw = ow / sw;
    uint rw = ow % sw;

    uint c_in = c_out * st * sh * sw;
    uint ic = ((oc * st + rt) * sh + rh) * sw + rw;
    ulong in_idx = (((ulong)it * (ulong)h_in + (ulong)ih) * (ulong)w_in + (ulong)iw) * (ulong)c_in + (ulong)ic;
    ulong out_idx = (((ulong)ot * (ulong)h_out + (ulong)oh) * (ulong)w_out + (ulong)ow) * (ulong)c_out + (ulong)oc;
    y[out_idx] = x[in_idx];
}

/// Channels-Last 3D Space-to-Depth downsampling in BF16 (exact inverse of `depth_to_space_3d_nhwc_bf16`):
/// `x[T_in, H_in, W_in, c_in]` -> `y[T_out, H_in / sh, W_in / sw, c_in * st * sh * sw]`.
/// When `pad_first_t != 0 && st > 1`, replicates frame 0 `(st - 1)` times at the start so
/// `T_out = (T_in + st - 1) / st`.
/// Grid: `(c_in * st * sh * sw, W_in / sw, T_out * (H_in / sh))` threads.
kernel void space_to_depth_3d_nhwc_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant uint& c_in [[buffer(2)]],
    constant uint& t_in [[buffer(3)]],
    constant uint& h_in [[buffer(4)]],
    constant uint& w_in [[buffer(5)]],
    constant uint& st [[buffer(6)]],
    constant uint& sh [[buffer(7)]],
    constant uint& sw [[buffer(8)]],
    constant uint& pad_first_t [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint w_out = w_in / sw;
    uint h_out = h_in / sh;
    uint t_pad = (pad_first_t != 0 && st > 1) ? (st - 1u) : 0u;
    uint t_out = (t_in + t_pad) / st;
    uint c_out = c_in * st * sh * sw;

    uint oc = gid.x;
    uint ow = gid.y;
    uint th = gid.z;
    if (oc >= c_out || ow >= w_out || th >= t_out * h_out) return;

    uint ot = th / h_out;
    uint oh = th % h_out;

    uint rw = oc % sw;
    uint tmp = oc / sw;
    uint rh = tmp % sh;
    tmp = tmp / sh;
    uint rt = tmp % st;
    uint ic = tmp / st;

    uint full_t = ot * st + rt;
    uint it = (full_t < t_pad) ? 0u : min(full_t - t_pad, t_in - 1u);
    uint ih = oh * sh + rh;
    uint iw = ow * sw + rw;

    ulong in_idx = (((ulong)it * (ulong)h_in + (ulong)ih) * (ulong)w_in + (ulong)iw) * (ulong)c_in + (ulong)ic;
    ulong out_idx = (((ulong)ot * (ulong)h_out + (ulong)oh) * (ulong)w_out + (ulong)ow) * (ulong)c_out + (ulong)oc;
    y[out_idx] = x[in_idx];
}

/// Duplicates frame 0 once at the start of a Channels-Last `[T, H, W, C]` BF16 tensor:
/// `x[T, H, W, C]` -> `y[T + 1, H, W, C]` where `y[0] = x[0]` and `y[t + 1] = x[t]`.
/// Grid: `(frame_elems, T + 1, 1)` threads.
kernel void dup_first_frame_nhwc_bf16(
    device const bfloat* x [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant uint& t_in [[buffer(2)]],
    constant uint& frame_elems [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint elem = gid.x;
    uint ot = gid.y;
    if (elem >= frame_elems || ot > t_in) return;
    uint it = (ot == 0u) ? 0u : (ot - 1u);
    y[(ulong)ot * (ulong)frame_elems + (ulong)elem] = x[(ulong)it * (ulong)frame_elems + (ulong)elem];
}

/// Fused channel-group mean residual add in Channels-Last `[spatial, c_out]` BF16:
///   `main[s, oc] += mean_{g=0..group_size}(res[s, oc * group_size + g])`
/// Used by LTX-2.5 `SpaceToDepthDownsample(residual=True)` (`compress_*_res`).
/// Grid: `(c_out, spatial, 1)` threads.
kernel void channel_group_mean_add_nhwc_bf16(
    device bfloat* main_buf [[buffer(0)]],
    device const bfloat* res_buf [[buffer(1)]],
    constant uint& spatial [[buffer(2)]],
    constant uint& c_out [[buffer(3)]],
    constant uint& group_size [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint oc = gid.x;
    uint s = gid.y;
    if (oc >= c_out || s >= spatial) return;
    ulong res_base = ((ulong)s * (ulong)c_out + (ulong)oc) * (ulong)group_size;
    float sum = 0.0f;
    for (uint g = 0u; g < group_size; ++g) {
        sum += float(res_buf[res_base + (ulong)g]);
    }
    ulong dst_idx = (ulong)s * (ulong)c_out + (ulong)oc;
    main_buf[dst_idx] = bfloat(float(main_buf[dst_idx]) + sum / float(group_size));
}

// ============================================================================
// High-Throughput GPU Audio VAE / BigVGAN v2 & Video VAE Utility Kernels
// ============================================================================

/// GPU 2x2 nearest-neighbor upsample `[C, H, W] -> [C, 2*H, 2*W]` FP32.
/// Grid: `(2*W, 2*H, C)` threads.
kernel void upsample_nearest_2x_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& channels [[buffer(2)]],
    constant uint& h_in [[buffer(3)]],
    constant uint& w_in [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint ow = gid.x;
    uint oh = gid.y;
    uint c = gid.z;
    uint h_out = h_in * 2u;
    uint w_out = w_in * 2u;
    if (ow >= w_out || oh >= h_out || c >= channels) return;
    ulong in_idx = ((ulong)c * (ulong)h_in + (ulong)(oh >> 1)) * (ulong)w_in + (ulong)(ow >> 1);
    ulong out_idx = ((ulong)c * (ulong)h_out + (ulong)oh) * (ulong)w_out + (ulong)ow;
    y[out_idx] = x[in_idx];
}

/// GPU reshape stereo mel `[S, T, M] -> [S * M, T]` FP32 (eliminates CPU readback between Audio VAE & BigVGAN).
/// Grid: `(T, S * M, 1)` threads.
kernel void reshape_stereo_mel_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& stereo_ch [[buffer(2)]],
    constant uint& t_len [[buffer(3)]],
    constant uint& mel_bins [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint t = gid.x;
    uint ch = gid.y;
    if (t >= t_len || ch >= stereo_ch * mel_bins) return;
    uint s = ch / mel_bins;
    uint m = ch % mel_bins;
    y[(ulong)ch * (ulong)t_len + (ulong)t] = x[((ulong)s * (ulong)t_len + (ulong)t) * (ulong)mel_bins + (ulong)m];
}

/// GPU elementwise copy `dst[i] = src[i]` FP32.
kernel void copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    dst[gid] = src[gid];
}

/// GPU fused accumulate/scale `dst[i] = dst[i] * dst_scale + src[i] * src_scale` FP32.
/// Used for zero-readback GPU BigVGAN MRF residual block averaging.
kernel void add_scaled_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant float& src_scale [[buffer(3)]],
    constant float& dst_scale [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float base = (dst_scale == 0.0f) ? 0.0f : (dst[gid] * dst_scale);
    dst[gid] = fma(src[gid], src_scale, base);
}

/// GPU layout transpose `[C, T*H*W]` FP32 -> Channels-Last `[T*H*W, C]` BF16.
/// Grid: `(C, spatial, 1)` threads.
kernel void cthw_f32_to_thwc_bf16(
    device const float* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant uint& channels [[buffer(2)]],
    constant uint& spatial [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint s = gid.y;
    if (c >= channels || s >= spatial) return;
    dst[(ulong)s * (ulong)channels + (ulong)c] = bfloat(src[(ulong)c * (ulong)spatial + (ulong)s]);
}

/// Shared-memory tiled 1D dilated convolution (`OC_TILE=16, L_TILE=32, CI_TILE=16`, exact FP32):
/// 16x input reuse across output channels and 32x weight reuse across time positions!
/// Grid: `(ceil(len / 32), ceil(c_out / 16), 1)`, Threadgroup: `(128, 1, 1)`.
kernel void conv1d_tiled_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& c_in [[buffer(4)]],
    constant uint& c_out [[buffer(5)]],
    constant uint& len [[buffer(6)]],
    constant uint& k_size [[buffer(7)]],
    constant uint& dilation [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint pos0 = tgid.x * 32u;
    uint oc0 = tgid.y * 16u;
    if (pos0 >= len || oc0 >= c_out) return;

    uint tid = sgitg * 32u + lane;
    uint pos = pos0 + lane;
    int pad = int(((k_size - 1u) * dilation) / 2u);

    threadgroup float sX[16u * 32u];
    threadgroup float sW[16u * 16u];

    float acc[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint oc = oc0 + sgitg * 4u + i;
        acc[i] = (has_bias != 0u && oc < c_out) ? bias[oc] : 0.0f;
    }

    for (uint ic0 = 0u; ic0 < c_in; ic0 += 16u) {
        for (uint kk = 0u; kk < k_size; ++kk) {
            int shift = int(kk * dilation) - pad;
            // Load sX[16][32]: 512 floats across 128 threads (4 floats/thread, coalesced along pos)
            for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
                uint r = idx >> 5;
                uint c = idx & 31u;
                uint ic = ic0 + r;
                int ip = int(pos0 + c) + shift;
                sX[idx] = (ic < c_in && ip >= 0 && ip < int(len))
                    ? x[(ulong)ic * (ulong)len + (ulong)ip]
                    : 0.0f;
            }
            // Load sW[16][16]: 256 floats across 128 threads (2 floats/thread)
            for (uint idx = tid; idx < 16u * 16u; idx += 128u) {
                uint o = idx >> 4;
                uint r = idx & 15u;
                uint oc = oc0 + o;
                uint ic = ic0 + r;
                sW[idx] = (oc < c_out && ic < c_in)
                    ? w[((ulong)oc * (ulong)c_in + (ulong)ic) * (ulong)k_size + (ulong)kk]
                    : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint o_base = sgitg * 4u;
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 16u; ++r) {
                float xv = sX[r * 32u + lane];
                acc[0] = fma(xv, sW[(o_base + 0u) * 16u + r], acc[0]);
                acc[1] = fma(xv, sW[(o_base + 1u) * 16u + r], acc[1]);
                acc[2] = fma(xv, sW[(o_base + 2u) * 16u + r], acc[2]);
                acc[3] = fma(xv, sW[(o_base + 3u) * 16u + r], acc[3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (pos < len) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            uint oc = oc0 + sgitg * 4u + i;
            if (oc < c_out) {
                y[(ulong)oc * (ulong)len + (ulong)pos] = acc[i];
            }
        }
    }
}

/// Shared-memory tiled 2D convolution (`OC_TILE=16, S_TILE=32, CI_TILE=16`, exact FP32).
/// Grid: `(ceil(H * W / 32), ceil(c_out / 16), batch)`, Threadgroup: `(128, 1, 1)`.
kernel void conv2d_tiled_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& c_in [[buffer(5)]],
    constant uint& c_out [[buffer(6)]],
    constant uint& h_dim [[buffer(7)]],
    constant uint& w_dim [[buffer(8)]],
    constant uint& kh [[buffer(9)]],
    constant uint& kw [[buffer(10)]],
    constant uint& causal_h [[buffer(11)]],
    constant uint& has_bias [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint hw = h_dim * w_dim;
    uint s0 = tgid.x * 32u;
    uint oc0 = tgid.y * 16u;
    uint b = tgid.z;
    if (s0 >= hw || oc0 >= c_out || b >= batch) return;

    uint tid = sgitg * 32u + lane;
    int pad_h = (causal_h != 0u) ? int(kh - 1u) : int(kh / 2u);
    int pad_w = int(kw / 2u);
    ulong x_b_base = (ulong)b * (ulong)c_in * (ulong)hw;
    ulong y_b_base = (ulong)b * (ulong)c_out * (ulong)hw;
    uint k_area = kh * kw;

    threadgroup float sX[16u * 32u];
    threadgroup float sW[16u * 16u];

    float acc[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint oc = oc0 + sgitg * 4u + i;
        acc[i] = (has_bias != 0u && oc < c_out) ? bias[oc] : 0.0f;
    }

    for (uint ic0 = 0u; ic0 < c_in; ic0 += 16u) {
        for (uint dh = 0u; dh < kh; ++dh) {
            for (uint dw = 0u; dw < kw; ++dw) {
                uint k_off = dh * kw + dw;
                for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
                    uint r = idx >> 5;
                    uint c = idx & 31u;
                    uint ic = ic0 + r;
                    uint sp = s0 + c;
                    float val = 0.0f;
                    if (ic < c_in && sp < hw) {
                        int ih = int(sp / w_dim) + int(dh) - pad_h;
                        int iw = int(sp % w_dim) + int(dw) - pad_w;
                        if (ih >= 0 && ih < int(h_dim) && iw >= 0 && iw < int(w_dim)) {
                            val = x[x_b_base + (ulong)ic * (ulong)hw + (ulong)ih * (ulong)w_dim + (ulong)iw];
                        }
                    }
                    sX[idx] = val;
                }
                for (uint idx = tid; idx < 16u * 16u; idx += 128u) {
                    uint o = idx >> 4;
                    uint r = idx & 15u;
                    uint oc = oc0 + o;
                    uint ic = ic0 + r;
                    sW[idx] = (oc < c_out && ic < c_in)
                        ? w[((ulong)oc * (ulong)c_in + (ulong)ic) * (ulong)k_area + (ulong)k_off]
                        : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint o_base = sgitg * 4u;
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 16u; ++r) {
                    float xv = sX[r * 32u + lane];
                    acc[0] = fma(xv, sW[(o_base + 0u) * 16u + r], acc[0]);
                    acc[1] = fma(xv, sW[(o_base + 1u) * 16u + r], acc[1]);
                    acc[2] = fma(xv, sW[(o_base + 2u) * 16u + r], acc[2]);
                    acc[3] = fma(xv, sW[(o_base + 3u) * 16u + r], acc[3]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    uint sp = s0 + lane;
    if (sp < hw) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            uint oc = oc0 + sgitg * 4u + i;
            if (oc < c_out) {
                y[y_b_base + (ulong)oc * (ulong)hw + (ulong)sp] = acc[i];
            }
        }
    }
}
