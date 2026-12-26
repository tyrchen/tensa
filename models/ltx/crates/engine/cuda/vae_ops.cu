#include "common.cuh"

// ============================================================================
// LTX-2.5 FP32 Video VAE (3D Conv), Spatial Upscaler, Audio VAE (2D Causal),
// BigVGAN v2 Stereo Vocoder, and Channels-Last BF16 Video VAE Kernels
// ============================================================================

TENSA_KERNEL conv3d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint c_in,
    uint c_out,
    uint t_dim,
    uint h_dim,
    uint w_dim,
    uint kt,
    uint kh,
    uint kw,
    uint temporal_pad_mode,
    uint has_bias
) {
    const uint3 gid = thread_position_in_grid();
    const uint ow = gid.x;
    const uint oh = gid.y;
    const uint ct = gid.z;
    if (ow >= w_dim || oh >= h_dim || ct >= c_out * t_dim) return;

    const uint oc = ct / t_dim;
    const uint ot = ct % t_dim;

    const int pad_t = (temporal_pad_mode == 2u) ? int(kt - 1u) : int(kt / 2u);
    const int pad_h = int(kh / 2u);
    const int pad_w = int(kw / 2u);

    float acc = (has_bias != 0u) ? bias[oc] : 0.0f;
    const ulong w_oc_base = static_cast<ulong>(oc) * static_cast<ulong>(c_in) * static_cast<ulong>(kt * kh * kw);
    const ulong hw = static_cast<ulong>(h_dim) * static_cast<ulong>(w_dim);
    const ulong thw = static_cast<ulong>(t_dim) * hw;

    if (kt == 3u && kh == 3u && kw == 3u) {
        int it_idx[3];
        bool it_valid[3];
        for (uint dt = 0u; dt < 3u; ++dt) {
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
        for (uint dh = 0u; dh < 3u; ++dh) {
            const int ih = int(oh) + int(dh) - 1;
            ih_valid[dh] = (ih >= 0 && ih < int(h_dim));
            ih_idx[dh] = ih;
        }
        int iw_idx[3];
        bool iw_valid[3];
        for (uint dw = 0u; dw < 3u; ++dw) {
            const int iw = int(ow) + int(dw) - 1;
            iw_valid[dw] = (iw >= 0 && iw < int(w_dim));
            iw_idx[dw] = iw;
        }

        for (uint ic = 0u; ic < c_in; ++ic) {
            const ulong x_ic_base = static_cast<ulong>(ic) * thw;
            const ulong w_ic_base = w_oc_base + static_cast<ulong>(ic) * 27ull;
#pragma unroll
            for (uint dt = 0u; dt < 3u; ++dt) {
                if (!it_valid[dt]) continue;
                const ulong x_t_base = x_ic_base + static_cast<ulong>(it_idx[dt]) * hw;
                const ulong w_t_base = w_ic_base + static_cast<ulong>(dt) * 9ull;
#pragma unroll
                for (uint dh = 0u; dh < 3u; ++dh) {
                    if (!ih_valid[dh]) continue;
                    const ulong x_h_base = x_t_base + static_cast<ulong>(ih_idx[dh]) * static_cast<ulong>(w_dim);
                    const ulong w_h_base = w_t_base + static_cast<ulong>(dh) * 3ull;
                    if (iw_valid[0]) acc = fmaf(__ldg(x + x_h_base + static_cast<ulong>(iw_idx[0])), __ldg(w + w_h_base + 0ull), acc);
                    if (iw_valid[1]) acc = fmaf(__ldg(x + x_h_base + static_cast<ulong>(iw_idx[1])), __ldg(w + w_h_base + 1ull), acc);
                    if (iw_valid[2]) acc = fmaf(__ldg(x + x_h_base + static_cast<ulong>(iw_idx[2])), __ldg(w + w_h_base + 2ull), acc);
                }
            }
        }
    } else {
        for (uint ic = 0u; ic < c_in; ++ic) {
            const ulong x_ic_base = static_cast<ulong>(ic) * thw;
            const ulong w_ic_base = w_oc_base + static_cast<ulong>(ic) * static_cast<ulong>(kt * kh * kw);
            for (uint dt = 0u; dt < kt; ++dt) {
                int it = int(ot) + int(dt) - pad_t;
                if (it < 0) {
                    if (temporal_pad_mode != 0u) it = 0;
                    else continue;
                }
                if (it >= int(t_dim)) {
                    if (temporal_pad_mode != 0u) it = int(t_dim) - 1;
                    else continue;
                }
                const ulong x_t_base = x_ic_base + static_cast<ulong>(it) * hw;
                const ulong w_t_base = w_ic_base + static_cast<ulong>(dt) * static_cast<ulong>(kh * kw);
                for (uint dh = 0u; dh < kh; ++dh) {
                    const int ih = int(oh) + int(dh) - pad_h;
                    if (ih < 0 || ih >= int(h_dim)) continue;
                    const ulong x_h_base = x_t_base + static_cast<ulong>(ih) * static_cast<ulong>(w_dim);
                    const ulong w_h_base = w_t_base + static_cast<ulong>(dh) * static_cast<ulong>(kw);
                    for (uint dw = 0u; dw < kw; ++dw) {
                        const int iw = int(ow) + int(dw) - pad_w;
                        if (iw < 0 || iw >= int(w_dim)) continue;
                        acc = fmaf(__ldg(x + x_h_base + static_cast<ulong>(iw)), __ldg(w + w_h_base + static_cast<ulong>(dw)), acc);
                    }
                }
            }
        }
    }

    y[static_cast<ulong>(oc) * thw + static_cast<ulong>(ot) * hw + static_cast<ulong>(oh) * static_cast<ulong>(w_dim) + static_cast<ulong>(ow)] = acc;
}

TENSA_KERNEL conv2d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint batch,
    uint c_in,
    uint c_out,
    uint h_dim,
    uint w_dim,
    uint kh,
    uint kw,
    uint causal_h,
    uint has_bias
) {
    const uint3 gid = thread_position_in_grid();
    const uint ow = gid.x;
    const uint oh = gid.y;
    const uint bc = gid.z;
    if (ow >= w_dim || oh >= h_dim || bc >= batch * c_out) return;

    const uint b = bc / c_out;
    const uint oc = bc % c_out;

    const int pad_h = (causal_h != 0u) ? int(kh - 1u) : int(kh / 2u);
    const int pad_w = int(kw / 2u);

    float acc = (has_bias != 0u) ? bias[oc] : 0.0f;
    const ulong hw = static_cast<ulong>(h_dim) * static_cast<ulong>(w_dim);
    const ulong x_b_base = static_cast<ulong>(b) * static_cast<ulong>(c_in) * hw;
    const ulong w_oc_base = static_cast<ulong>(oc) * static_cast<ulong>(c_in) * static_cast<ulong>(kh * kw);

    for (uint ic = 0u; ic < c_in; ++ic) {
        const ulong x_ic = x_b_base + static_cast<ulong>(ic) * hw;
        const ulong w_ic = w_oc_base + static_cast<ulong>(ic) * static_cast<ulong>(kh * kw);
        for (uint dh = 0u; dh < kh; ++dh) {
            const int ih = int(oh) + int(dh) - pad_h;
            if (ih < 0 || ih >= int(h_dim)) continue;
            for (uint dw = 0u; dw < kw; ++dw) {
                const int iw = int(ow) + int(dw) - pad_w;
                if (iw < 0 || iw >= int(w_dim)) continue;
                acc = fmaf(
                    __ldg(x + x_ic + static_cast<ulong>(ih) * static_cast<ulong>(w_dim) + static_cast<ulong>(iw)),
                    __ldg(w + w_ic + static_cast<ulong>(dh * kw + dw)),
                    acc
                );
            }
        }
    }

    y[static_cast<ulong>(b) * static_cast<ulong>(c_out) * hw
      + static_cast<ulong>(oc) * hw
      + static_cast<ulong>(oh) * static_cast<ulong>(w_dim)
      + static_cast<ulong>(ow)] = acc;
}

TENSA_KERNEL conv1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint c_in,
    uint c_out,
    uint len,
    uint k_size,
    uint dilation,
    uint has_bias
) {
    const uint3 gid = thread_position_in_grid();
    const uint pos = gid.x;
    const uint oc = gid.y;
    if (pos >= len || oc >= c_out) return;

    const int pad = int(((k_size - 1u) * dilation) / 2u);
    float acc = (has_bias != 0u) ? bias[oc] : 0.0f;
    const ulong w_oc = static_cast<ulong>(oc) * static_cast<ulong>(c_in) * static_cast<ulong>(k_size);

    for (uint ic = 0u; ic < c_in; ++ic) {
        const ulong x_ic = static_cast<ulong>(ic) * static_cast<ulong>(len);
        const ulong w_ic = w_oc + static_cast<ulong>(ic) * static_cast<ulong>(k_size);
        for (uint k = 0u; k < k_size; ++k) {
            const int ip = int(pos) + int(k * dilation) - pad;
            if (ip < 0 || ip >= int(len)) continue;
            acc = fmaf(__ldg(x + x_ic + static_cast<ulong>(ip)), __ldg(w + w_ic + static_cast<ulong>(k)), acc);
        }
    }
    y[static_cast<ulong>(oc) * static_cast<ulong>(len) + static_cast<ulong>(pos)] = acc;
}

TENSA_KERNEL transpose_conv1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint c_in,
    uint c_out,
    uint l_in,
    uint l_out,
    uint k_size,
    uint stride,
    uint pad,
    uint has_bias
) {
    const uint3 gid = thread_position_in_grid();
    const uint op = gid.x;
    const uint oc = gid.y;
    if (op >= l_out || oc >= c_out) return;

    float acc = (has_bias != 0u) ? bias[oc] : 0.0f;
    for (uint k = 0u; k < k_size; ++k) {
        const int num = int(op) + int(pad) - int(k);
        if (num < 0 || (num % int(stride)) != 0) continue;
        const int ip = num / int(stride);
        if (ip < 0 || ip >= int(l_in)) continue;
        for (uint ic = 0u; ic < c_in; ++ic) {
            const ulong w_idx = (static_cast<ulong>(ic) * static_cast<ulong>(c_out) + static_cast<ulong>(oc))
                * static_cast<ulong>(k_size) + static_cast<ulong>(k);
            acc = fmaf(__ldg(x + static_cast<ulong>(ic) * static_cast<ulong>(l_in) + static_cast<ulong>(ip)), __ldg(w + w_idx), acc);
        }
    }
    y[static_cast<ulong>(oc) * static_cast<ulong>(l_out) + static_cast<ulong>(op)] = acc;
}

TENSA_KERNEL pixel_norm_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    uint channels,
    uint spatial,
    float eps
) {
    const uint s = thread_position_in_grid().x;
    if (s >= spatial) return;
    float sum_sq = 0.0f;
    for (uint c = 0u; c < channels; ++c) {
        const float v = x[static_cast<ulong>(c) * static_cast<ulong>(spatial) + static_cast<ulong>(s)];
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float inv_rms = rsqrtf(sum_sq / float(channels) + eps);
    for (uint c = 0u; c < channels; ++c) {
        const ulong idx = static_cast<ulong>(c) * static_cast<ulong>(spatial) + static_cast<ulong>(s);
        y[idx] = x[idx] * inv_rms;
    }
}

TENSA_KERNEL group_norm_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    uint channels,
    uint spatial,
    uint num_groups,
    float eps
) {
    const uint grp = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (grp >= num_groups) return;

    const uint cpg = channels / num_groups;
    const uint c0 = grp * cpg;
    const ulong elems = static_cast<ulong>(cpg) * static_cast<ulong>(spatial);

    float sum = 0.0f;
    for (ulong idx = tid; idx < elems; idx += 256ull) {
        const uint c = c0 + static_cast<uint>(idx / spatial);
        const ulong s = idx % spatial;
        sum += __ldg(x + static_cast<ulong>(c) * static_cast<ulong>(spatial) + s);
    }
    sum = simd_sum(sum);
    __shared__ float sg[8];
    if (lane == 0u) sg[sgitg] = sum;
    __syncthreads();
    if (sgitg == 0u) {
        const float t = simd_sum((lane < 8u) ? sg[lane] : 0.0f);
        if (lane == 0u) sg[0] = t / float(elems);
    }
    __syncthreads();
    const float mean = sg[0];

    float var = 0.0f;
    for (ulong idx = tid; idx < elems; idx += 256ull) {
        const uint c = c0 + static_cast<uint>(idx / spatial);
        const ulong s = idx % spatial;
        const float d = __ldg(x + static_cast<ulong>(c) * static_cast<ulong>(spatial) + s) - mean;
        var = fmaf(d, d, var);
    }
    var = simd_sum(var);
    if (lane == 0u) sg[sgitg] = var;
    __syncthreads();
    if (sgitg == 0u) {
        const float t = simd_sum((lane < 8u) ? sg[lane] : 0.0f);
        if (lane == 0u) sg[0] = rsqrtf(t / float(elems) + eps);
    }
    __syncthreads();
    const float inv_std = sg[0];

    for (ulong idx = tid; idx < elems; idx += 256ull) {
        const uint c = c0 + static_cast<uint>(idx / spatial);
        const ulong s = idx % spatial;
        const ulong pos = static_cast<ulong>(c) * static_cast<ulong>(spatial) + s;
        const float norm = (x[pos] - mean) * inv_std;
        y[pos] = fmaf(norm, weight[c], bias[c]);
    }
}

TENSA_KERNEL silu_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    uint n
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    const float v = x[gid];
    y[gid] = v / (1.0f + expf(-v));
}

TENSA_KERNEL add_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* out,
    uint n
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    out[gid] = a[gid] + b[gid];
}

TENSA_KERNEL snake_beta_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* alpha,
    const float* beta,
    float* y,
    uint channels,
    uint len
) {
    const uint3 gid = thread_position_in_grid();
    const uint t = gid.x;
    const uint c = gid.y;
    if (t >= len || c >= channels) return;
    const ulong idx = static_cast<ulong>(c) * static_cast<ulong>(len) + static_cast<ulong>(t);
    const float v = x[idx];
    const float a = expf(alpha[c]);
    const float b = expf(beta[c]);
    const float s = sinf(a * v);
    y[idx] = v + (s * s) / (b + 1e-9f);
}

TENSA_KERNEL depth_to_space_3d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    uint c_out,
    uint t_in,
    uint h_in,
    uint w_in,
    uint st,
    uint sh,
    uint sw,
    uint trim_first_t
) {
    const uint w_out = w_in * sw;
    const uint h_out = h_in * sh;
    const uint t_offset = (trim_first_t != 0u && st > 1u) ? (st - 1u) : 0u;
    const uint t_out = t_in * st - t_offset;

    const uint3 gid = thread_position_in_grid();
    const uint ow = gid.x;
    const uint oh = gid.y;
    const uint ct = gid.z;
    if (ow >= w_out || oh >= h_out || ct >= c_out * t_out) return;

    const uint oc = ct / t_out;
    const uint ot = ct % t_out;
    const uint full_t = ot + t_offset;

    const uint it = full_t / st;
    const uint rt = full_t % st;
    const uint ih = oh / sh;
    const uint rh = oh % sh;
    const uint iw = ow / sw;
    const uint rw = ow % sw;

    const uint ic = ((oc * st + rt) * sh + rh) * sw + rw;
    const ulong in_idx = (((static_cast<ulong>(ic) * static_cast<ulong>(t_in) + static_cast<ulong>(it))
        * static_cast<ulong>(h_in) + static_cast<ulong>(ih))
        * static_cast<ulong>(w_in) + static_cast<ulong>(iw));
    const ulong out_idx = (((static_cast<ulong>(oc) * static_cast<ulong>(t_out) + static_cast<ulong>(ot))
        * static_cast<ulong>(h_out) + static_cast<ulong>(oh))
        * static_cast<ulong>(w_out) + static_cast<ulong>(ow));
    y[out_idx] = x[in_idx];
}

// ---------------------------------------------------------------------------
// Channels-Last [T, H, W, C] BF16 Video VAE Kernels
// ---------------------------------------------------------------------------

TENSA_KERNEL im2col_3d_nhwc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* col,
    uint t_dim,
    uint h_dim,
    uint w_dim,
    uint c_in,
    uint m_start,
    uint m_count,
    uint temporal_pad_mode
) {
    const uint3 gid = thread_position_in_grid();
    const uint local_m = gid.z;
    const uint tap = gid.y;
    const uint c_vec = gid.x;
    const uint c4 = c_in >> 2;
    if (local_m >= m_count || tap >= 27u || c_vec >= c4) return;

    const uint m = m_start + local_m;
    const uint hw = h_dim * w_dim;
    const uint ot = m / hw;
    const uint rem = m % hw;
    const uint oh = rem / w_dim;
    const uint ow = rem % w_dim;

    const uint dt = tap / 9u;
    const uint rem_tap = tap % 9u;
    const uint dh = rem_tap / 3u;
    const uint dw = rem_tap % 3u;

    const int pad_t = (temporal_pad_mode == 2u) ? 2 : 1;
    int it = int(ot) + int(dt) - pad_t;
    const int ih = int(oh) + int(dh) - 1;
    const int iw = int(ow) + int(dw) - 1;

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

    const ulong dst_base = (static_cast<ulong>(local_m) * 27ull + static_cast<ulong>(tap))
        * static_cast<ulong>(c_in) + static_cast<ulong>(c_vec << 2);
    if (valid) {
        const ulong src_pixel = (static_cast<ulong>(it) * static_cast<ulong>(h_dim) + static_cast<ulong>(ih))
            * static_cast<ulong>(w_dim) + static_cast<ulong>(iw);
        const ulong src_base = src_pixel * static_cast<ulong>(c_in) + static_cast<ulong>(c_vec << 2);
        *reinterpret_cast<uint2*>(col + dst_base) =
            __ldg(reinterpret_cast<const uint2*>(x + src_base));
    } else {
        *reinterpret_cast<uint2*>(col + dst_base) = make_uint2(0u, 0u);
    }
}

TENSA_KERNEL pixel_norm_silu_nhwc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* y,
    uint channels,
    float eps
) {
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const bf16_t* x_row = x + static_cast<ulong>(row) * static_cast<ulong>(channels);
    bf16_t* y_row = y + static_cast<ulong>(row) * static_cast<ulong>(channels);

    float sum_sq = 0.0f;
    for (uint c = tid; c < channels; c += 256u) {
        const float v = bf16_to_f32(__ldg(x_row + c));
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    __shared__ float sg_sums[8];
    if (lane == 0u) sg_sums[sgitg] = sum_sq;
    __syncthreads();

    if (sgitg == 0u) {
        const float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) sg_sums[0] = rsqrtf(total / float(channels) + eps);
    }
    __syncthreads();
    const float inv_rms = sg_sums[0];

    for (uint c = tid; c < channels; c += 256u) {
        const float v = bf16_to_f32(__ldg(x_row + c)) * inv_rms;
        y_row[c] = f32_to_bf16(v / (1.0f + expf(-v)));
    }
}

TENSA_KERNEL depth_to_space_3d_nhwc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* y,
    uint c_out,
    uint t_in,
    uint h_in,
    uint w_in,
    uint st,
    uint sh,
    uint sw,
    uint trim_first_t
) {
    const uint w_out = w_in * sw;
    const uint h_out = h_in * sh;
    const uint t_offset = (trim_first_t != 0u && st > 1u) ? (st - 1u) : 0u;
    const uint t_out = t_in * st - t_offset;

    const uint3 gid = thread_position_in_grid();
    const uint oc = gid.x;
    const uint ow = gid.y;
    const uint th = gid.z;
    if (oc >= c_out || ow >= w_out || th >= t_out * h_out) return;

    const uint ot = th / h_out;
    const uint oh = th % h_out;
    const uint full_t = ot + t_offset;

    const uint it = full_t / st;
    const uint rt = full_t % st;
    const uint ih = oh / sh;
    const uint rh = oh % sh;
    const uint iw = ow / sw;
    const uint rw = ow % sw;

    const uint c_in = c_out * st * sh * sw;
    const uint ic = ((oc * st + rt) * sh + rh) * sw + rw;
    const ulong in_idx = (((static_cast<ulong>(it) * static_cast<ulong>(h_in) + static_cast<ulong>(ih))
        * static_cast<ulong>(w_in) + static_cast<ulong>(iw))
        * static_cast<ulong>(c_in) + static_cast<ulong>(ic));
    const ulong out_idx = (((static_cast<ulong>(ot) * static_cast<ulong>(h_out) + static_cast<ulong>(oh))
        * static_cast<ulong>(w_out) + static_cast<ulong>(ow))
        * static_cast<ulong>(c_out) + static_cast<ulong>(oc));
    y[out_idx] = x[in_idx];
}

TENSA_KERNEL space_to_depth_3d_nhwc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* y,
    uint c_in,
    uint t_in,
    uint h_in,
    uint w_in,
    uint st,
    uint sh,
    uint sw,
    uint pad_first_t
) {
    const uint w_out = w_in / sw;
    const uint h_out = h_in / sh;
    const uint t_pad = (pad_first_t != 0u && st > 1u) ? (st - 1u) : 0u;
    const uint t_out = (t_in + t_pad) / st;
    const uint c_out = c_in * st * sh * sw;

    const uint3 gid = thread_position_in_grid();
    const uint oc = gid.x;
    const uint ow = gid.y;
    const uint th = gid.z;
    if (oc >= c_out || ow >= w_out || th >= t_out * h_out) return;

    const uint ot = th / h_out;
    const uint oh = th % h_out;

    const uint rw = oc % sw;
    uint tmp = oc / sw;
    const uint rh = tmp % sh;
    tmp = tmp / sh;
    const uint rt = tmp % st;
    const uint ic = tmp / st;

    const uint full_t = ot * st + rt;
    const uint it = (full_t < t_pad) ? 0u : ((full_t - t_pad < t_in) ? (full_t - t_pad) : (t_in - 1u));
    const uint ih = oh * sh + rh;
    const uint iw = ow * sw + rw;

    const ulong in_idx = (((static_cast<ulong>(it) * static_cast<ulong>(h_in) + static_cast<ulong>(ih))
        * static_cast<ulong>(w_in) + static_cast<ulong>(iw))
        * static_cast<ulong>(c_in) + static_cast<ulong>(ic));
    const ulong out_idx = (((static_cast<ulong>(ot) * static_cast<ulong>(h_out) + static_cast<ulong>(oh))
        * static_cast<ulong>(w_out) + static_cast<ulong>(ow))
        * static_cast<ulong>(c_out) + static_cast<ulong>(oc));
    y[out_idx] = x[in_idx];
}

TENSA_KERNEL dup_first_frame_nhwc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* y,
    uint t_in,
    uint frame_elems
) {
    const uint3 gid = thread_position_in_grid();
    const uint elem = gid.x;
    const uint ot = gid.y;
    if (elem >= frame_elems || ot > t_in) return;
    const uint it = (ot == 0u) ? 0u : (ot - 1u);
    y[static_cast<ulong>(ot) * static_cast<ulong>(frame_elems) + static_cast<ulong>(elem)] =
        x[static_cast<ulong>(it) * static_cast<ulong>(frame_elems) + static_cast<ulong>(elem)];
}

TENSA_KERNEL channel_group_mean_add_nhwc_bf16(
    TENSA_GRID_PARAM,
    bf16_t* main_buf,
    const bf16_t* res_buf,
    uint spatial,
    uint c_out,
    uint group_size
) {
    const uint3 gid = thread_position_in_grid();
    const uint oc = gid.x;
    const uint s = gid.y;
    if (oc >= c_out || s >= spatial) return;
    const ulong res_base = (static_cast<ulong>(s) * static_cast<ulong>(c_out) + static_cast<ulong>(oc))
        * static_cast<ulong>(group_size);
    float sum = 0.0f;
    for (uint g = 0u; g < group_size; ++g) {
        sum += bf16_to_f32(res_buf[res_base + static_cast<ulong>(g)]);
    }
    const ulong dst_idx = static_cast<ulong>(s) * static_cast<ulong>(c_out) + static_cast<ulong>(oc);
    main_buf[dst_idx] = f32_to_bf16(bf16_to_f32(main_buf[dst_idx]) + sum / float(group_size));
}

// ============================================================================
// High-Throughput GPU Audio VAE / BigVGAN v2 & Video VAE Utility Kernels
// ============================================================================

TENSA_KERNEL upsample_nearest_2x_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    uint channels,
    uint h_in,
    uint w_in
) {
    const uint3 gid = thread_position_in_grid();
    const uint ow = gid.x, oh = gid.y, c = gid.z;
    const uint h_out = h_in * 2u, w_out = w_in * 2u;
    if (ow >= w_out || oh >= h_out || c >= channels) return;
    const ulong in_idx = (static_cast<ulong>(c) * h_in + (oh >> 1)) * w_in + (ow >> 1);
    const ulong out_idx = (static_cast<ulong>(c) * h_out + oh) * w_out + ow;
    y[out_idx] = __ldg(x + in_idx);
}

TENSA_KERNEL reshape_stereo_mel_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    uint stereo_ch,
    uint t_len,
    uint mel_bins
) {
    const uint3 gid = thread_position_in_grid();
    const uint t = gid.x, ch = gid.y;
    if (t >= t_len || ch >= stereo_ch * mel_bins) return;
    const uint s = ch / mel_bins, m = ch % mel_bins;
    y[static_cast<ulong>(ch) * t_len + t] = __ldg(x + (static_cast<ulong>(s) * t_len + t) * mel_bins + m);
}

TENSA_KERNEL copy_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    uint n
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    dst[gid] = __ldg(src + gid);
}

TENSA_KERNEL add_scaled_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    uint n,
    float src_scale,
    float dst_scale
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    const float base = (dst_scale == 0.0f) ? 0.0f : (dst[gid] * dst_scale);
    dst[gid] = fmaf(__ldg(src + gid), src_scale, base);
}

TENSA_KERNEL cthw_f32_to_thwc_bf16(
    TENSA_GRID_PARAM,
    const float* src,
    bf16_t* dst,
    uint channels,
    uint spatial
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x, s = gid.y;
    if (c >= channels || s >= spatial) return;
    dst[static_cast<ulong>(s) * channels + c] = f32_to_bf16(__ldg(src + static_cast<ulong>(c) * spatial + s));
}

TENSA_KERNEL_BOUNDS(128, 4) conv1d_tiled_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint c_in,
    uint c_out,
    uint len,
    uint k_size,
    uint dilation,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint pos0 = tgid.x * 32u, oc0 = tgid.y * 16u;
    if (pos0 >= len || oc0 >= c_out) return;

    const uint tid = sgitg * 32u + lane;
    const uint pos = pos0 + lane;
    const int pad = int(((k_size - 1u) * dilation) / 2u);

    __shared__ float sX[16u * 32u];
    __shared__ float sW[16u * 16u];

    float acc[4];
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint oc = oc0 + sgitg * 4u + i;
        acc[i] = (has_bias != 0u && oc < c_out) ? __ldg(bias + oc) : 0.0f;
    }

    for (uint ic0 = 0u; ic0 < c_in; ic0 += 16u) {
        for (uint kk = 0u; kk < k_size; ++kk) {
            const int shift = int(kk * dilation) - pad;
            for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
                const uint r = idx >> 5, c = idx & 31u;
                const uint ic = ic0 + r;
                const int ip = int(pos0 + c) + shift;
                sX[idx] = (ic < c_in && ip >= 0 && ip < int(len))
                    ? __ldg(x + static_cast<ulong>(ic) * len + ip)
                    : 0.0f;
            }
            for (uint idx = tid; idx < 16u * 16u; idx += 128u) {
                const uint o = idx >> 4, r = idx & 15u;
                const uint oc = oc0 + o, ic = ic0 + r;
                sW[idx] = (oc < c_out && ic < c_in)
                    ? __ldg(w + (static_cast<ulong>(oc) * c_in + ic) * k_size + kk)
                    : 0.0f;
            }
            __syncthreads();

            const uint o_base = sgitg * 4u;
#pragma unroll
            for (uint r = 0u; r < 16u; ++r) {
                const float xv = sX[r * 32u + lane];
                acc[0] = fmaf(xv, sW[(o_base + 0u) * 16u + r], acc[0]);
                acc[1] = fmaf(xv, sW[(o_base + 1u) * 16u + r], acc[1]);
                acc[2] = fmaf(xv, sW[(o_base + 2u) * 16u + r], acc[2]);
                acc[3] = fmaf(xv, sW[(o_base + 3u) * 16u + r], acc[3]);
            }
            __syncthreads();
        }
    }

    if (pos < len) {
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint oc = oc0 + sgitg * 4u + i;
            if (oc < c_out) y[static_cast<ulong>(oc) * len + pos] = acc[i];
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) conv2d_tiled_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint batch,
    uint c_in,
    uint c_out,
    uint h_dim,
    uint w_dim,
    uint kh,
    uint kw,
    uint causal_h,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint hw = h_dim * w_dim;
    const uint s0 = tgid.x * 32u, oc0 = tgid.y * 16u, b = tgid.z;
    if (s0 >= hw || oc0 >= c_out || b >= batch) return;

    const uint tid = sgitg * 32u + lane;
    const int pad_h = (causal_h != 0u) ? int(kh - 1u) : int(kh / 2u);
    const int pad_w = int(kw / 2u);
    const ulong x_b_base = static_cast<ulong>(b) * c_in * hw;
    const ulong y_b_base = static_cast<ulong>(b) * c_out * hw;
    const uint k_area = kh * kw;

    __shared__ float sX[16u * 32u];
    __shared__ float sW[16u * 16u];

    float acc[4];
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint oc = oc0 + sgitg * 4u + i;
        acc[i] = (has_bias != 0u && oc < c_out) ? __ldg(bias + oc) : 0.0f;
    }

    for (uint ic0 = 0u; ic0 < c_in; ic0 += 16u) {
        for (uint dh = 0u; dh < kh; ++dh) {
            for (uint dw = 0u; dw < kw; ++dw) {
                const uint k_off = dh * kw + dw;
                for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
                    const uint r = idx >> 5, c = idx & 31u;
                    const uint ic = ic0 + r, sp = s0 + c;
                    float val = 0.0f;
                    if (ic < c_in && sp < hw) {
                        const int ih = int(sp / w_dim) + int(dh) - pad_h;
                        const int iw = int(sp % w_dim) + int(dw) - pad_w;
                        if (ih >= 0 && ih < int(h_dim) && iw >= 0 && iw < int(w_dim)) {
                            val = __ldg(x + x_b_base + static_cast<ulong>(ic) * hw + static_cast<ulong>(ih) * w_dim + iw);
                        }
                    }
                    sX[idx] = val;
                }
                for (uint idx = tid; idx < 16u * 16u; idx += 128u) {
                    const uint o = idx >> 4, r = idx & 15u;
                    const uint oc = oc0 + o, ic = ic0 + r;
                    sW[idx] = (oc < c_out && ic < c_in)
                        ? __ldg(w + (static_cast<ulong>(oc) * c_in + ic) * k_area + k_off)
                        : 0.0f;
                }
                __syncthreads();

                const uint o_base = sgitg * 4u;
#pragma unroll
                for (uint r = 0u; r < 16u; ++r) {
                    const float xv = sX[r * 32u + lane];
                    acc[0] = fmaf(xv, sW[(o_base + 0u) * 16u + r], acc[0]);
                    acc[1] = fmaf(xv, sW[(o_base + 1u) * 16u + r], acc[1]);
                    acc[2] = fmaf(xv, sW[(o_base + 2u) * 16u + r], acc[2]);
                    acc[3] = fmaf(xv, sW[(o_base + 3u) * 16u + r], acc[3]);
                }
                __syncthreads();
            }
        }
    }

    const uint sp = s0 + lane;
    if (sp < hw) {
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint oc = oc0 + sgitg * 4u + i;
            if (oc < c_out) y[y_b_base + static_cast<ulong>(oc) * hw + sp] = acc[i];
        }
    }
}
