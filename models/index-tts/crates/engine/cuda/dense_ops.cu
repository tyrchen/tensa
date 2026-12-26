#include "common.cuh"

// ============================================================================
// IndexTTS-2.5 FP32 Normalization, Activation, Elementwise, Broadcast, AdaLN,
// Indexing & Reduction CUDA Kernels (mirrors shaders/dense_ops.metal)
// ============================================================================

namespace itts_dense_detail {

__device__ __forceinline__ float clamp_f32(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float erf_approx_f32(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabsf(x);
    if (ax >= 6.0f) {
        return sign;
    }
    // Abramowitz & Stegun 7.1.26 (matches Metal shader bit-for-bit)
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
        - 0.284496736f) * t + 0.254829592f) * t * expf(-ax * ax);
    return sign * y;
}

__device__ __forceinline__ float gelu_exact_scalar(float x) {
    return 0.5f * x * (1.0f + erf_approx_f32(x * 0.7071067811865475f));
}

__device__ __forceinline__ float gelu_approx_scalar(float x) {
    float inner = 0.7978845608028654f * fmaf(0.044715f * x * x, x, x);
    return 0.5f * x * (1.0f + tanhf(clamp_f32(inner, -20.0f, 20.0f)));
}

__device__ __forceinline__ float silu_scalar(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_scalar(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float mish_scalar(float x) {
    float sp = (x > 20.0f) ? x : logf(1.0f + expf(x));
    return x * tanhf(clamp_f32(sp, -20.0f, 20.0f));
}

}  // namespace itts_dense_detail

// PyTorch GroupNorm(num_groups=1, C, eps) over [B, T, C] with optional fused Mish.
// Grid: (B, 1, 1) blocks, Block: (256, 1, 1).
TENSA_KERNEL groupnorm1_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    uint batch,
    uint time,
    uint channels,
    float eps,
    uint apply_mish
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (tgid >= batch) return;

    const ulong total = static_cast<ulong>(time) * static_cast<ulong>(channels);
    const float* xb = x + static_cast<ulong>(tgid) * total;
    float* yb = y + static_cast<ulong>(tgid) * total;

    float local_sum = 0.0f;
    for (ulong i = tid; i < total; i += 256u) {
        local_sum += xb[i];
    }
    local_sum = simd_sum(local_sum);
    __shared__ float shared_sum[8];
    __shared__ float shared_var[8];
    if (lane == 0u) shared_sum[sgitg] = local_sum;
    __syncthreads();

    float mean = 0.0f;
#pragma unroll
    for (uint s = 0u; s < 8u; ++s) mean += shared_sum[s];
    mean /= static_cast<float>(total);

    float local_var = 0.0f;
    for (ulong i = tid; i < total; i += 256u) {
        float d = xb[i] - mean;
        local_var = fmaf(d, d, local_var);
    }
    local_var = simd_sum(local_var);
    if (lane == 0u) shared_var[sgitg] = local_var;
    __syncthreads();

    float var = 0.0f;
#pragma unroll
    for (uint s = 0u; s < 8u; ++s) var += shared_var[s];
    var /= static_cast<float>(total);
    const float inv_std = rsqrtf(var + eps);

    for (ulong i = tid; i < total; i += 256u) {
        uint c = static_cast<uint>(i % static_cast<ulong>(channels));
        float v = fmaf((xb[i] - mean) * inv_std, weight[c], bias[c]);
        yb[i] = (apply_mish != 0u) ? itts_dense_detail::mish_scalar(v) : v;
    }
}

// Pre-folded Eval BatchNorm over [rows, channels]: y = x * scale[c] + shift[c] + optional ReLU.
TENSA_KERNEL eval_batchnorm_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* scale,
    const float* shift,
    float* y,
    uint rows,
    uint channels,
    uint apply_relu
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= channels || r >= rows) return;
    const ulong idx = static_cast<ulong>(r) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    float v = fmaf(x[idx], scale[c], shift[c]);
    y[idx] = (apply_relu != 0u) ? fmaxf(v, 0.0f) : v;
}

// Row-wise L2 normalization over [rows, cols]: y = x / max(||x||_2, eps).
// Grid: (rows, 1, 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL l2_norm_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    uint rows,
    uint cols,
    float eps
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (tgid >= rows) return;

    const float* xr = x + static_cast<ulong>(tgid) * static_cast<ulong>(cols);
    float* yr = y + static_cast<ulong>(tgid) * static_cast<ulong>(cols);

    float sq = 0.0f;
    for (uint c = tid; c < cols; c += 128u) {
        float v = xr[c];
        sq = fmaf(v, v, sq);
    }
    sq = simd_sum(sq);
    __shared__ float shared[4];
    if (lane == 0u) shared[sgitg] = sq;
    __syncthreads();

    const float norm = sqrtf(shared[0] + shared[1] + shared[2] + shared[3]);
    const float inv = 1.0f / fmaxf(norm, eps);
    for (uint c = tid; c < cols; c += 128u) {
        yr[c] = xr[c] * inv;
    }
}

// Unary activation selector:
// 0=gelu_exact, 1=gelu_approx, 2=silu, 3=mish, 4=relu, 5=sigmoid, 6=tanh, 7=safe_log(1e-5)
TENSA_KERNEL unary_act_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    uint count,
    uint mode
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float v = x[gid];
    float out = v;
    switch (mode) {
        case 0u: out = itts_dense_detail::gelu_exact_scalar(v); break;
        case 1u: out = itts_dense_detail::gelu_approx_scalar(v); break;
        case 2u: out = itts_dense_detail::silu_scalar(v); break;
        case 3u: out = itts_dense_detail::mish_scalar(v); break;
        case 4u: out = fmaxf(v, 0.0f); break;
        case 5u: out = itts_dense_detail::sigmoid_scalar(v); break;
        case 6u: out = tanhf(itts_dense_detail::clamp_f32(v, -20.0f, 20.0f)); break;
        case 7u: out = logf(fmaxf(v, 1e-5f)); break;
        default: break;
    }
    y[gid] = out;
}

// Gated split activation on [rows, 2 * dim] -> [rows, dim]:
// 0=GLU, 1=GEGLU, 2=WaveNet, 3=SwiGLU
TENSA_KERNEL gated_split_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    uint rows,
    uint dim,
    uint mode
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= dim || r >= rows) return;
    const ulong base = static_cast<ulong>(r) * static_cast<ulong>(dim * 2u);
    const float a = x[base + c];
    const float b = x[base + dim + c];
    float out = 0.0f;
    switch (mode) {
        case 0u: out = a * itts_dense_detail::sigmoid_scalar(b); break;
        case 1u: out = a * itts_dense_detail::gelu_exact_scalar(b); break;
        case 2u: out = tanhf(itts_dense_detail::clamp_f32(a, -20.0f, 20.0f)) * itts_dense_detail::sigmoid_scalar(b); break;
        case 3u: out = itts_dense_detail::silu_scalar(a) * b; break;
        default: break;
    }
    y[static_cast<ulong>(r) * static_cast<ulong>(dim) + static_cast<ulong>(c)] = out;
}

// Elementwise clip: y[i] = clamp(x[i], lo, hi).
TENSA_KERNEL clip_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* y,
    uint count,
    float lo,
    float hi
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    y[gid] = itts_dense_detail::clamp_f32(x[gid], lo, hi);
}

// Binary elementwise op: mode 0=add, 1=sub, 2=mul, 3=add_scaled(a + alpha * b).
TENSA_KERNEL binary_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* dst,
    uint count,
    uint mode,
    float alpha
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float av = a[gid];
    const float bv = b[gid];
    float out = av;
    switch (mode) {
        case 0u: out = av + bv; break;
        case 1u: out = av - bv; break;
        case 2u: out = av * bv; break;
        case 3u: out = fmaf(alpha, bv, av); break;
        default: break;
    }
    dst[gid] = out;
}

// Scale & shift scalar: dst[i] = x[i] * scale + bias.
TENSA_KERNEL affine_scalar_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* dst,
    uint count,
    float scale,
    float bias
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = fmaf(x[gid], scale, bias);
}

// Row-broadcast add/mul: dst[r, c] = (mode == 0) ? x[r, c] + v[c] : x[r, c] * v[c].
TENSA_KERNEL broadcast_col_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* v,
    float* dst,
    uint rows,
    uint cols,
    uint mode
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= cols || r >= rows) return;
    const ulong idx = static_cast<ulong>(r) * static_cast<ulong>(cols) + static_cast<ulong>(c);
    dst[idx] = (mode == 0u) ? (x[idx] + v[c]) : (x[idx] * v[c]);
}

// Row-broadcast scalar mask multiply: dst[r, c] = x[r, c] * mask[r].
TENSA_KERNEL broadcast_row_mul_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* mask,
    float* dst,
    uint rows,
    uint cols
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= cols || r >= rows) return;
    const ulong idx = static_cast<ulong>(r) * static_cast<ulong>(cols) + static_cast<ulong>(c);
    dst[idx] = x[idx] * mask[r];
}

// AdaLN modulation for [B, T, C]: y[b, t, c] = x[b, t, c] * (1.0 + scale[b, c]) + shift[b, c].
TENSA_KERNEL adaln_modulate_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* scale,
    const float* shift,
    float* y,
    uint batch,
    uint time,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= channels || t >= time || b >= batch) return;
    const ulong idx = (static_cast<ulong>(b) * static_cast<ulong>(time) + static_cast<ulong>(t))
        * static_cast<ulong>(channels) + static_cast<ulong>(c);
    const ulong bc = static_cast<ulong>(b) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    y[idx] = fmaf(x[idx], 1.0f + scale[bc], shift[bc]);
}

// Gated residual for [B, T, C]: y[b, t, c] = residual[b, t, c] + gate[b, c] * x[b, t, c].
TENSA_KERNEL gated_residual_f32(
    TENSA_GRID_PARAM,
    const float* residual,
    const float* x,
    const float* gate,
    float* y,
    uint batch,
    uint time,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= channels || t >= time || b >= batch) return;
    const ulong idx = (static_cast<ulong>(b) * static_cast<ulong>(time) + static_cast<ulong>(t))
        * static_cast<ulong>(channels) + static_cast<ulong>(c);
    const ulong bc = static_cast<ulong>(b) * static_cast<ulong>(channels) + static_cast<ulong>(c);
    y[idx] = fmaf(gate[bc], x[idx], residual[idx]);
}

// Embedding table gather: out[i, d] = table[ids[i], d].
TENSA_KERNEL embedding_gather_f32(
    TENSA_GRID_PARAM,
    const float* table,
    const int* ids,
    float* out,
    uint count,
    uint dim,
    uint vocab_size
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint i = gid.y;
    if (d >= dim || i >= count) return;
    const int raw_id = ids[i];
    const uint uid = (raw_id >= 0 && static_cast<uint>(raw_id) < vocab_size)
        ? static_cast<uint>(raw_id)
        : 0u;
    out[static_cast<ulong>(i) * static_cast<ulong>(dim) + static_cast<ulong>(d)] =
        table[static_cast<ulong>(uid) * static_cast<ulong>(dim) + static_cast<ulong>(d)];
}

// Concatenates two matrices along the last dimension: a[R, Ca] + b[R, Cb] -> dst[R, Ca + Cb].
TENSA_KERNEL concat_last_dim_f32(
    TENSA_GRID_PARAM,
    const float* a,
    const float* b,
    float* dst,
    uint rows,
    uint ca,
    uint cb
) {
    const uint3 gid = thread_position_in_grid();
    const uint total = ca + cb;
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= total || r >= rows) return;
    const ulong dst_idx = static_cast<ulong>(r) * static_cast<ulong>(total) + static_cast<ulong>(c);
    if (c < ca) {
        dst[dst_idx] = a[static_cast<ulong>(r) * static_cast<ulong>(ca) + static_cast<ulong>(c)];
    } else {
        dst[dst_idx] = b[static_cast<ulong>(r) * static_cast<ulong>(cb) + static_cast<ulong>(c - ca)];
    }
}

// Extracts column range [col_start .. col_start + c_out) from src[rows, c_in].
TENSA_KERNEL slice_last_dim_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    uint rows,
    uint c_in,
    uint col_start,
    uint c_out
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= c_out || r >= rows) return;
    dst[static_cast<ulong>(r) * static_cast<ulong>(c_out) + static_cast<ulong>(c)] =
        src[static_cast<ulong>(r) * static_cast<ulong>(c_in) + static_cast<ulong>(col_start + c)];
}

// Repeats [rows, cols] 2x (interleaved per row if interleave != 0, stacked if 0).
TENSA_KERNEL repeat_2x_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* dst,
    uint rows,
    uint cols,
    uint interleave
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= cols || r >= rows) return;
    const float v = x[static_cast<ulong>(r) * static_cast<ulong>(cols) + static_cast<ulong>(c)];
    if (interleave != 0u) {
        dst[static_cast<ulong>(2u * r) * static_cast<ulong>(cols) + static_cast<ulong>(c)] = v;
        dst[static_cast<ulong>(2u * r + 1u) * static_cast<ulong>(cols) + static_cast<ulong>(c)] = v;
    } else {
        dst[static_cast<ulong>(r) * static_cast<ulong>(cols) + static_cast<ulong>(c)] = v;
        dst[static_cast<ulong>(rows + r) * static_cast<ulong>(cols) + static_cast<ulong>(c)] = v;
    }
}

// 2D transpose [rows, cols] -> [cols, rows].
TENSA_KERNEL transpose_2d_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    uint rows,
    uint cols
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= cols || r >= rows) return;
    dst[static_cast<ulong>(c) * static_cast<ulong>(rows) + static_cast<ulong>(r)] =
        src[static_cast<ulong>(r) * static_cast<ulong>(cols) + static_cast<ulong>(c)];
}

// CFM CFG Euler step: x[i] += dt * ((1 + cfg_rate) * v_cond[i] - cfg_rate * v_uncond[i]).
TENSA_KERNEL cfm_cfg_euler_step_f32(
    TENSA_GRID_PARAM,
    float* x,
    const float* v_cond,
    const float* v_uncond,
    uint count,
    float dt,
    float cfg_rate
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float vc = v_cond[gid];
    const float vu = v_uncond[gid];
    const float v = fmaf(1.0f + cfg_rate, vc, -cfg_rate * vu);
    x[gid] = fmaf(dt, v, x[gid]);
}

// Row-wise argmax over [rows, cols] -> out_idx[rows] (u32).
// Grid: (rows, 1, 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL argmax_f32(
    TENSA_GRID_PARAM,
    const float* x,
    uint* out_idx,
    uint rows,
    uint cols
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    if (tgid >= rows) return;

    const float* xr = x + static_cast<ulong>(tgid) * static_cast<ulong>(cols);
    float best_val = -INFINITY;
    uint best_i = 0u;
    for (uint c = tid; c < cols; c += 128u) {
        float v = xr[c];
        if (v > best_val) {
            best_val = v;
            best_i = c;
        }
    }

    __shared__ float s_val[128];
    __shared__ uint s_idx[128];
    s_val[tid] = best_val;
    s_idx[tid] = best_i;
    __syncthreads();

    for (uint stride = 64u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            uint oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out_idx[tgid] = s_idx[0];
    }
}

// Copies count f32 elements from src to dst.
TENSA_KERNEL copy_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = src[gid];
}

// ============================================================================
// BF16 Fused CFM DiT & WaveNet Kernels (for SM80 BF16 Tensor Core path)
// ============================================================================

TENSA_KERNEL rmsnorm_adaln_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const float* norm_w,
    const float* wb_f32,
    bf16_t* dst,
    uint d_dim,
    float eps
) {
    __shared__ float partial[32];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = blockDim.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    const ulong base = static_cast<ulong>(row) * static_cast<ulong>(d_dim);
    const bf16_t* xr = x + base;
    bf16_t* dr = dst + base;

    float sum_sq = 0.0f;
    for (uint i = tid; i < d_dim; i += tg_size) {
        float v = bf16_to_f32(__ldg(xr + i));
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) partial[sg] = sum_sq;
    __syncthreads();

    const uint num_sg = (tg_size + 31u) >> 5;
    if (tid == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) total += partial[s];
        partial[0] = rsqrtf(total / static_cast<float>(d_dim) + eps);
    }
    __syncthreads();
    const float inv_rms = partial[0];

    const float* w = wb_f32;
    const float* b = wb_f32 + d_dim;
    for (uint i = tid; i < d_dim; i += tg_size) {
        float v = bf16_to_f32(__ldg(xr + i)) * inv_rms * __ldg(norm_w + i);
        dr[i] = f32_to_bf16(fmaf(v, __ldg(w + i), __ldg(b + i)));
    }
}

TENSA_KERNEL concat_last_dim_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* dst,
    uint rows,
    uint dim_a,
    uint dim_b
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint r = gid.y;
    const uint total = dim_a + dim_b;
    if (c >= total || r >= rows) return;
    const bf16_t val = (c < dim_a)
        ? a[static_cast<ulong>(r) * static_cast<ulong>(dim_a) + static_cast<ulong>(c)]
        : b[static_cast<ulong>(r) * static_cast<ulong>(dim_b) + static_cast<ulong>(c - dim_a)];
    dst[static_cast<ulong>(r) * static_cast<ulong>(total) + static_cast<ulong>(c)] = val;
}

TENSA_KERNEL wavenet_act_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* acts,
    const float* g_i_f32,
    bf16_t* dst,
    uint rows,
    uint half_dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= half_dim || r >= rows) return;
    const ulong base = static_cast<ulong>(r) * static_cast<ulong>(half_dim * 2u);
    const float a = bf16_to_f32(__ldg(acts + base + c)) + __ldg(g_i_f32 + c);
    const float b = bf16_to_f32(__ldg(acts + base + half_dim + c)) + __ldg(g_i_f32 + half_dim + c);
    const float ta = tanhf(a);
    const float sb = (b >= -80.0f) ? (1.0f / (1.0f + expf(-b))) : 0.0f;
    dst[static_cast<ulong>(r) * static_cast<ulong>(half_dim) + static_cast<ulong>(c)] = f32_to_bf16(ta * sb);
}

TENSA_KERNEL wavenet_rs_add_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* rs,
    bf16_t* h,
    bf16_t* out_dst,
    uint rows,
    uint dim,
    uint is_first
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= dim || r >= rows) return;
    const ulong idx = static_cast<ulong>(r) * static_cast<ulong>(dim) + static_cast<ulong>(c);
    const ulong rs_base = static_cast<ulong>(r) * static_cast<ulong>(dim * 2u);
    const float ra = bf16_to_f32(__ldg(rs + rs_base + c));
    const bf16_t rb_raw = __ldg(rs + rs_base + dim + c);
    h[idx] = f32_to_bf16(bf16_to_f32(h[idx]) + ra);
    if (is_first != 0u) {
        out_dst[idx] = rb_raw;
    } else {
        out_dst[idx] = f32_to_bf16(bf16_to_f32(out_dst[idx]) + bf16_to_f32(rb_raw));
    }
}

TENSA_KERNEL im2col_1d_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* col,
    uint batch,
    uint t_in,
    uint t_out,
    uint c_in,
    uint kernel_size,
    uint stride,
    uint dilation,
    int pad_left
) {
    const uint3 gid = thread_position_in_grid();
    const uint kc = gid.x;
    const uint to = gid.y;
    const uint b = gid.z;
    const uint total_kc = kernel_size * c_in;
    if (kc >= total_kc || to >= t_out || b >= batch) return;
    const uint k = kc / c_in;
    const uint ci = kc % c_in;
    const int ti = static_cast<int>(to * stride + k * dilation) - pad_left;
    bf16_t v = f32_to_bf16(0.0f);
    if (ti >= 0 && static_cast<uint>(ti) < t_in) {
        v = x[(static_cast<ulong>(b) * static_cast<ulong>(t_in) + static_cast<ulong>(ti)) * static_cast<ulong>(c_in) + static_cast<ulong>(ci)];
    }
    col[(static_cast<ulong>(b) * static_cast<ulong>(t_out) + static_cast<ulong>(to)) * static_cast<ulong>(total_kc) + static_cast<ulong>(kc)] = v;
}

TENSA_KERNEL copy_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    bf16_t* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = src[gid];
}
