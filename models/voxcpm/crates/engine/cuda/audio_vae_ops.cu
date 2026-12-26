#include "common.cuh"

// ============================================================================
// AudioVAE V2 Native FP32 CUDA Compute Kernels (Channel-Last [T, C] layout)
// ============================================================================

/// Pads or concatenates causal left context:
/// - If `has_prev == 0`: zero-pads `left_len` frames on the left of `x[t_in, C]`.
/// - If `has_prev != 0`: concatenates `prev[left_len, C]` + `x[t_in, C]` -> `dst[left_len + t_in, C]`.
TENSA_KERNEL pad_or_concat_left_f32(
    TENSA_GRID_PARAM,
    const float* prev,
    const float* x,
    float* dst,
    uint left_len,
    uint t_in,
    uint channels,
    uint has_prev
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    const uint total_t = left_len + t_in;
    if (c >= channels || t >= total_t) return;
    const ulong dst_idx = static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    if (t < left_len) {
        dst[dst_idx] = (has_prev != 0u) ? prev[dst_idx] : 0.0f;
    } else {
        dst[dst_idx] = x[static_cast<ulong>(t - left_len) * static_cast<ulong>(channels) + static_cast<ulong>(c)];
    }
}

/// Copies `out_len` frames starting at `start_t` of `src` into `dst[out_len, C]`.
TENSA_KERNEL slice_time_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    uint start_t,
    uint out_len,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= channels || t >= out_len) return;
    dst[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)] =
        src[static_cast<ulong>(start_t + t) * static_cast<ulong>(channels) + static_cast<ulong>(c)];
}

/// Depthwise 1D convolution (`groups == channels`, `stride == 1`, weight `[C, K, 1]`).
/// Input `x` is already left-padded to length `t_out + (K - 1) * dilation`.
TENSA_KERNEL dw_conv1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint t_out,
    uint channels,
    uint kernel_size,
    uint dilation,
    uint has_bias
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= channels || t >= t_out) return;

    const float* w_c = w + static_cast<ulong>(c) * static_cast<ulong>(kernel_size);
    float acc = (has_bias != 0u) ? bias[c] : 0.0f;
    for (uint k = 0; k < kernel_size; ++k) {
        const uint ti = t + k * dilation;
        acc = fmaf(x[static_cast<ulong>(ti) * static_cast<ulong>(channels) + static_cast<ulong>(c)], w_c[k], acc);
    }
    y[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)] = acc;
}

/// Pointwise 1D convolution (`K == 1, stride == 1, dilation == 1, groups == 1`):
/// `Y[T, C_out] = X[T, C_in] @ W[C_out, C_in]^T + bias[C_out]`.
/// Tiled 16x16x16 threadgroup GEMM in FP32.
TENSA_KERNEL conv1d_k1_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint t_len,
    uint c_in,
    uint c_out,
    uint has_bias
) {
    constexpr uint TILE = 16;
    __shared__ float sA[TILE][TILE];
    __shared__ float sB[TILE][TILE];

    const uint3 tgid = threadgroup_position_in_grid();
    const uint3 lid = thread_position_in_threadgroup();

    const uint row = tgid.y * TILE + lid.y;
    const uint col = tgid.x * TILE + lid.x;

    float acc = 0.0f;
    for (uint k0 = 0; k0 < c_in; k0 += TILE) {
        const uint ka = k0 + lid.x;
        const uint kb = k0 + lid.y;
        sA[lid.y][lid.x] = (row < t_len && ka < c_in) ? __ldg(x + static_cast<ulong>(row) * static_cast<ulong>(c_in) + static_cast<ulong>(ka)) : 0.0f;
        // Load W[col_tile, kb]: thread (lid.x, lid.y) loads col = tgid.x*TILE + lid.x, k = k0 + lid.y
        sB[lid.y][lid.x] = (col < c_out && kb < c_in) ? __ldg(w + static_cast<ulong>(col) * static_cast<ulong>(c_in) + static_cast<ulong>(kb)) : 0.0f;
        __syncthreads();
#pragma unroll
        for (uint k = 0; k < TILE; ++k) {
            acc = fmaf(sA[lid.y][k], sB[k][lid.x], acc);
        }
        __syncthreads();
    }

    if (row < t_len && col < c_out) {
        if (has_bias != 0u) acc += bias[col];
        y[static_cast<ulong>(row) * static_cast<ulong>(c_out) + static_cast<ulong>(col)] = acc;
    }
}

/// General dense or grouped 1D convolution in MLX channel-last layout:
/// - `x`: `[t_in, c_in]` (already padded)
/// - `w`: `[c_out, K, c_in_per_group]`
/// - `y`: `[t_out, c_out]`
/// Grid: `(ceil(c_out / 4), t_out, 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 warps = 4 c_out/tg).
TENSA_KERNEL conv1d_general_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint t_out,
    uint c_in,
    uint c_out,
    uint kernel_size,
    uint stride,
    uint dilation,
    uint groups,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint co = tgid.x * 4u + sgitg;
    const uint to = tgid.y;
    if (co >= c_out || to >= t_out) return;

    const uint c_in_g = c_in / groups;
    const uint c_out_g = c_out / groups;
    const uint g = co / c_out_g;
    const uint ci_base = g * c_in_g;

    const float* w_co = w + static_cast<ulong>(co) * static_cast<ulong>(kernel_size) * static_cast<ulong>(c_in_g);
    float acc = 0.0f;

    for (uint k = 0; k < kernel_size; ++k) {
        const uint ti = to * stride + k * dilation;
        const float* x_ti = x + static_cast<ulong>(ti) * static_cast<ulong>(c_in) + static_cast<ulong>(ci_base);
        const float* w_k = w_co + static_cast<ulong>(k) * static_cast<ulong>(c_in_g);
        for (uint ci = lane; ci < c_in_g; ci += 32u) {
            acc = fmaf(__ldg(x_ti + ci), __ldg(w_k + ci), acc);
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += bias[co];
        y[static_cast<ulong>(to) * static_cast<ulong>(c_out) + static_cast<ulong>(co)] = acc;
    }
}

/// 1D transposed convolution matching MLX `conv_transpose1d(x, w, stride, pad=0, dilation=1)`
/// with integrated `[left_skip .. left_skip + t_out_len)` slicing and optional bias:
/// - `x`: `[t_in, c_in]`
/// - `w`: `[c_out, K, c_in]` (MLX unflipped kernel index layout)
/// - `y`: `[t_out_len, c_out]`
/// Grid: `(ceil(c_out / 4), t_out_len, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
TENSA_KERNEL conv_transpose1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint t_in,
    uint t_out_len,
    uint left_skip,
    uint c_in,
    uint c_out,
    uint kernel_size,
    uint stride,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint co = tgid.x * 4u + sgitg;
    const uint out_idx = tgid.y;
    if (co >= c_out || out_idx >= t_out_len) return;

    const uint t_raw = left_skip + out_idx;
    const float* w_co = w + static_cast<ulong>(co) * static_cast<ulong>(kernel_size) * static_cast<ulong>(c_in);
    float acc = 0.0f;

    const uint k_start = t_raw % stride;
    for (uint k = k_start; k < kernel_size; k += stride) {
        if (t_raw < k) continue;
        const uint ti = (t_raw - k) / stride;
        if (ti >= t_in) continue;
        const float* x_ti = x + static_cast<ulong>(ti) * static_cast<ulong>(c_in);
        const float* w_k = w_co + static_cast<ulong>(k) * static_cast<ulong>(c_in);

        const bool vec_aligned = ((c_in & 3u) == 0u)
            && ((reinterpret_cast<size_t>(x_ti) & 15u) == 0u)
            && ((reinterpret_cast<size_t>(w_k) & 15u) == 0u);
        if (vec_aligned) {
            const uint c4 = c_in >> 2;
            const float4* xv4 = reinterpret_cast<const float4*>(x_ti);
            const float4* wv4 = reinterpret_cast<const float4*>(w_k);
            for (uint i = lane; i < c4; i += 32u) {
                acc += tensa_dot4(__ldg(xv4 + i), __ldg(wv4 + i));
            }
        } else {
            for (uint i = lane; i < c_in; i += 32u) {
                acc = fmaf(__ldg(x_ti + i), __ldg(w_k + i), acc);
            }
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += bias[co];
        y[static_cast<ulong>(out_idx) * static_cast<ulong>(c_out) + static_cast<ulong>(co)] = acc;
    }
}

/// Periodic Snake1d activation: `y[t, c] = x[t, c] + inv_alpha[c] * sin(alpha[c] * x[t, c])^2`.
TENSA_KERNEL snake1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* alpha,
    const float* inv_alpha,
    float* y,
    uint t_len,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= channels || t >= t_len) return;
    const ulong idx = static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    const float v = x[idx];
    const float s = sinf(alpha[c] * v);
    y[idx] = fmaf(inv_alpha[c], s * s, v);
}

/// Sample-rate FiLM conditioning (`scale_bias`): `y[t, c] = x[t, c] * scale[sr_idx, c] + bias[sr_idx, c]`.
TENSA_KERNEL sr_cond_scale_bias_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* scale_embed,
    const float* bias_embed,
    float* y,
    uint t_len,
    uint channels,
    uint sr_idx
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= channels || t >= t_len) return;
    const ulong idx = static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    const ulong emb_idx = static_cast<ulong>(sr_idx) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    y[idx] = fmaf(x[idx], scale_embed[emb_idx], bias_embed[emb_idx]);
}

/// Sample-rate additive conditioning: `y[t, c] = x[t, c] + cond[sr_idx, c]`.
TENSA_KERNEL sr_cond_add_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* cond_embed,
    float* y,
    uint t_len,
    uint channels,
    uint sr_idx
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= channels || t >= t_len) return;
    const ulong idx = static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    y[idx] = x[idx] + cond_embed[static_cast<ulong>(sr_idx) * static_cast<ulong>(channels) + static_cast<ulong>(c)];
}

/// Sample-rate concat conditioning: `y[t, 0..C] = x[t, c]`, `y[t, C..C+D] = cond[sr_idx, d]`.
TENSA_KERNEL sr_cond_concat_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* cond_embed,
    float* y,
    uint t_len,
    uint c_in,
    uint cond_dim,
    uint sr_idx
) {
    const uint3 gid = thread_position_in_grid();
    const uint total = c_in + cond_dim;
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= total || t >= t_len) return;
    const ulong dst = static_cast<ulong>(t) * static_cast<ulong>(total) + static_cast<ulong>(c);
    if (c < c_in) {
        y[dst] = x[static_cast<ulong>(t) * static_cast<ulong>(c_in) + static_cast<ulong>(c)];
    } else {
        y[dst] = cond_embed[static_cast<ulong>(sr_idx) * static_cast<ulong>(cond_dim) + static_cast<ulong>(c - c_in)];
    }
}

/// Elementwise F32 addition: `dst[i] = a[i] + b[i]`.
TENSA_KERNEL add_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = a[gid] + b[gid];
}

/// Elementwise F32 tanh: `dst[i] = tanh(x[i])`.
TENSA_KERNEL tanh_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = tanhf(fminf(fmaxf(x[gid], -20.0f), 20.0f));
}

/// NoiseBlock broadcast multiply-add: `dst[t, c] = x[t, c] + noise[t] * h[t, c]`.
TENSA_KERNEL noise_block_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* h,
    const float* noise,
    float* dst,
    uint t_len,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= channels || t >= t_len) return;
    const ulong idx = static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    dst[idx] = fmaf(noise[t], h[idx], x[idx]);
}
