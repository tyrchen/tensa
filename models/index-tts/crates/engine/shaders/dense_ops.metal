#include <metal_stdlib>
using namespace metal;

// ============================================================================
// High-accuracy FP32 erf approximation (max abs error < 1.5e-7)
// ============================================================================

inline float erf_approx_f32(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    if (ax >= 6.0f) {
        return sign;
    }
    // Abramowitz & Stegun 7.1.26
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
        - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return sign * y;
}

inline float gelu_exact_scalar(float x) {
    return 0.5f * x * (1.0f + erf_approx_f32(x * 0.7071067811865475f));
}

inline float gelu_approx_scalar(float x) {
    float inner = 0.7978845608028654f * fma(0.044715f * x * x, x, x);
    return 0.5f * x * (1.0f + precise::tanh(clamp(inner, -20.0f, 20.0f)));
}

inline float silu_scalar(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoid_scalar(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float mish_scalar(float x) {
    // softplus(x) = x > 20 ? x : log1p(exp(x))
    float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
    return x * precise::tanh(clamp(sp, -20.0f, 20.0f));
}


/// PyTorch `GroupNorm(num_groups=1, C, eps)` over `[B, T, C]`, with optional fused Mish activation.
/// Computes mean & variance over all `T * C` elements per batch item.
/// Grid: `(B, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void groupnorm1_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& time [[buffer(5)]],
    constant uint& channels [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    constant uint& apply_mish [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= batch) return;
    ulong total = ulong(time) * ulong(channels);
    device const float* xb = x + ulong(tgid) * total;
    device float* yb = y + ulong(tgid) * total;

    float local_sum = 0.0f;
    for (ulong i = tid; i < total; i += 256) {
        local_sum += xb[i];
    }
    local_sum = simd_sum(local_sum);
    threadgroup float shared_sum[8];
    threadgroup float shared_var[8];
    if (lane == 0) shared_sum[sgitg] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = 0.0f;
    for (uint s = 0; s < 8; ++s) mean += shared_sum[s];
    mean /= float(total);

    float local_var = 0.0f;
    for (ulong i = tid; i < total; i += 256) {
        float d = xb[i] - mean;
        local_var = fma(d, d, local_var);
    }
    local_var = simd_sum(local_var);
    if (lane == 0) shared_var[sgitg] = local_var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = 0.0f;
    for (uint s = 0; s < 8; ++s) var += shared_var[s];
    var /= float(total);
    float inv_std = precise::rsqrt(var + eps);

    for (ulong i = tid; i < total; i += 256) {
        uint c = uint(i % ulong(channels));
        float v = fma((xb[i] - mean) * inv_std, weight[c], bias[c]);
        yb[i] = (apply_mish != 0) ? mish_scalar(v) : v;
    }
}

/// Pre-folded Eval BatchNorm over `[rows, channels]`: `y = x * scale[c] + shift[c]` + optional ReLU.
kernel void eval_batchnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device const float* shift [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    constant uint& apply_relu [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= channels || r >= rows) return;
    ulong idx = ulong(r) * ulong(channels) + ulong(c);
    float v = fma(x[idx], scale[c], shift[c]);
    y[idx] = (apply_relu != 0) ? max(v, 0.0f) : v;
}

/// Row-wise L2 normalization over `[rows, cols]`: `y = x / max(||x||_2, eps)`.
/// Grid: `(rows, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void l2_norm_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= rows) return;
    device const float* xr = x + ulong(tgid) * ulong(cols);
    device float* yr = y + ulong(tgid) * ulong(cols);

    float sq = 0.0f;
    for (uint c = tid; c < cols; c += 128) {
        float v = xr[c];
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float shared[4];
    if (lane == 0) shared[sgitg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float norm = precise::sqrt(shared[0] + shared[1] + shared[2] + shared[3]);
    float inv = 1.0f / max(norm, eps);
    for (uint c = tid; c < cols; c += 128) {
        yr[c] = xr[c] * inv;
    }
}

// ============================================================================
// Activations & Gating Kernels (FP32)
// ============================================================================

/// Unary activation selector:
/// 0=gelu_exact, 1=gelu_approx, 2=silu, 3=mish, 4=relu, 5=sigmoid, 6=tanh, 7=safe_log(1e-5)
kernel void unary_act_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    constant uint& mode [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float v = x[gid];
    float out = v;
    switch (mode) {
        case 0: out = gelu_exact_scalar(v); break;
        case 1: out = gelu_approx_scalar(v); break;
        case 2: out = silu_scalar(v); break;
        case 3: out = mish_scalar(v); break;
        case 4: out = max(v, 0.0f); break;
        case 5: out = sigmoid_scalar(v); break;
        case 6: out = precise::tanh(clamp(v, -20.0f, 20.0f)); break;
        case 7: out = log(max(v, 1e-5f)); break;
        default: break;
    }
    y[gid] = out;
}

/// Gated split activation on `[rows, 2 * dim] -> [rows, dim]`:
/// mode 0 = GLU (`a * sigmoid(b)`)
/// mode 1 = GEGLU (`a * gelu_exact(b)`)
/// mode 2 = WaveNet (`tanh(a) * sigmoid(b)`)
/// mode 3 = SwiGLU (`silu(a) * b`)
kernel void gated_split_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& mode [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= dim || r >= rows) return;
    ulong base = ulong(r) * ulong(dim * 2);
    float a = x[base + c];
    float b = x[base + dim + c];
    float out = 0.0f;
    switch (mode) {
        case 0: out = a * sigmoid_scalar(b); break;
        case 1: out = a * gelu_exact_scalar(b); break;
        case 2: out = precise::tanh(clamp(a, -20.0f, 20.0f)) * sigmoid_scalar(b); break;
        case 3: out = silu_scalar(a) * b; break;
        default: break;
    }
    y[ulong(r) * ulong(dim) + ulong(c)] = out;
}


/// Elementwise clip: `y[i] = clamp(x[i], lo, hi)`.
kernel void clip_f32(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    constant float& lo [[buffer(3)]],
    constant float& hi [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    y[gid] = clamp(x[gid], lo, hi);
}

// ============================================================================
// Elementwise, Broadcast, AdaLN, Indexing & Reduction Kernels (FP32)
// ============================================================================

/// Binary elementwise op: mode 0=add, 1=sub, 2=mul, 3=add_scaled(a + alpha*b).
kernel void binary_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant uint& mode [[buffer(4)]],
    constant float& alpha [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float av = a[gid];
    float bv = b[gid];
    float out = av;
    switch (mode) {
        case 0: out = av + bv; break;
        case 1: out = av - bv; break;
        case 2: out = av * bv; break;
        case 3: out = fma(alpha, bv, av); break;
        default: break;
    }
    dst[gid] = out;
}

/// Scale & shift scalar: `dst[i] = x[i] * scale + bias`.
kernel void affine_scalar_f32(
    device const float* x [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant float& bias [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = fma(x[gid], scale, bias);
}

/// Row-broadcast add/mul: `dst[r, c] = (mode==0) ? x[r, c] + v[c] : x[r, c] * v[c]`.
kernel void broadcast_col_f32(
    device const float* x [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& mode [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= cols || r >= rows) return;
    ulong idx = ulong(r) * ulong(cols) + ulong(c);
    dst[idx] = (mode == 0) ? (x[idx] + v[c]) : (x[idx] * v[c]);
}

/// Row-broadcast scalar mask multiply: `dst[r, c] = x[r, c] * mask[r]`.
kernel void broadcast_row_mul_f32(
    device const float* x [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= cols || r >= rows) return;
    ulong idx = ulong(r) * ulong(cols) + ulong(c);
    dst[idx] = x[idx] * mask[r];
}

/// AdaLN modulation for `[B, T, C]`: `y[b, t, c] = x[b, t, c] * (1.0 + scale[b, c]) + shift[b, c]`.
kernel void adaln_modulate_f32(
    device const float* x [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device const float* shift [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& time [[buffer(5)]],
    constant uint& channels [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (c >= channels || t >= time || b >= batch) return;
    ulong idx = (ulong(b) * ulong(time) + ulong(t)) * ulong(channels) + ulong(c);
    ulong bc = ulong(b) * ulong(channels) + ulong(c);
    y[idx] = fma(x[idx], 1.0f + scale[bc], shift[bc]);
}

/// Gated residual for `[B, T, C]`: `y[b, t, c] = residual[b, t, c] + gate[b, c] * x[b, t, c]`.
kernel void gated_residual_f32(
    device const float* residual [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& time [[buffer(5)]],
    constant uint& channels [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    if (c >= channels || t >= time || b >= batch) return;
    ulong idx = (ulong(b) * ulong(time) + ulong(t)) * ulong(channels) + ulong(c);
    ulong bc = ulong(b) * ulong(channels) + ulong(c);
    y[idx] = fma(gate[bc], x[idx], residual[idx]);
}

/// Embedding table gather: `out[i, d] = table[ids[i], d]`.
kernel void embedding_gather_f32(
    device const float* table [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant uint& vocab_size [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint i = gid.y;
    if (d >= dim || i >= count) return;
    int raw_id = ids[i];
    uint uid = (raw_id >= 0 && uint(raw_id) < vocab_size) ? uint(raw_id) : 0u;
    out[ulong(i) * ulong(dim) + ulong(d)] = table[ulong(uid) * ulong(dim) + ulong(d)];
}

/// Concatenates two matrices along the last dimension: `a[R, Ca]` + `b[R, Cb]` -> `dst[R, Ca + Cb]`.
kernel void concat_last_dim_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& ca [[buffer(4)]],
    constant uint& cb [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint total = ca + cb;
    uint c = gid.x;
    uint r = gid.y;
    if (c >= total || r >= rows) return;
    ulong dst_idx = ulong(r) * ulong(total) + ulong(c);
    if (c < ca) {
        dst[dst_idx] = a[ulong(r) * ulong(ca) + ulong(c)];
    } else {
        dst[dst_idx] = b[ulong(r) * ulong(cb) + ulong(c - ca)];
    }
}

/// Extracts a column range `[col_start .. col_start + c_out)` from `src[rows, c_in]`.
kernel void slice_last_dim_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& c_in [[buffer(3)]],
    constant uint& col_start [[buffer(4)]],
    constant uint& c_out [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= c_out || r >= rows) return;
    dst[ulong(r) * ulong(c_out) + ulong(c)] =
        src[ulong(r) * ulong(c_in) + ulong(col_start + c)];
}

/// Repeats `[T, C]` twice along time (`out[2*t, c] = out[2*t+1, c] = x[t, c]`) or
/// copies `[N]` twice sequentially when `interleave == 0`.
kernel void repeat_2x_f32(
    device const float* x [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    constant uint& interleave [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= cols || r >= rows) return;
    float v = x[ulong(r) * ulong(cols) + ulong(c)];
    if (interleave != 0) {
        dst[ulong(2 * r) * ulong(cols) + ulong(c)] = v;
        dst[ulong(2 * r + 1) * ulong(cols) + ulong(c)] = v;
    } else {
        dst[ulong(r) * ulong(cols) + ulong(c)] = v;
        dst[ulong(rows + r) * ulong(cols) + ulong(c)] = v;
    }
}

/// 2D transpose `[rows, cols] -> [cols, rows]`.
kernel void transpose_2d_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= cols || r >= rows) return;
    dst[ulong(c) * ulong(rows) + ulong(r)] = src[ulong(r) * ulong(cols) + ulong(c)];
}

/// CFM CFG Euler step: `x[i] = x[i] + dt * ((1.0 + cfg_rate) * v_cond[i] - cfg_rate * v_uncond[i])`.
kernel void cfm_cfg_euler_step_f32(
    device float* x [[buffer(0)]],
    device const float* v_cond [[buffer(1)]],
    device const float* v_uncond [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant float& dt [[buffer(4)]],
    constant float& cfg_rate [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float vc = v_cond[gid];
    float vu = v_uncond[gid];
    float v = fma(1.0f + cfg_rate, vc, -cfg_rate * vu);
    x[gid] = fma(dt, v, x[gid]);
}

/// Row-wise argmax over `[rows, cols]` -> `out_idx[rows]` (u32).
/// Grid: `(rows, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)`.
kernel void argmax_f32(
    device const float* x [[buffer(0)]],
    device uint* out_idx [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= rows) return;
    device const float* xr = x + ulong(tgid) * ulong(cols);

    float best_val = -INFINITY;
    uint best_i = 0;
    for (uint c = tid; c < cols; c += 128) {
        float v = xr[c];
        if (v > best_val) {
            best_val = v;
            best_i = c;
        }
    }

    threadgroup float s_val[128];
    threadgroup uint s_idx[128];
    s_val[tid] = best_val;
    s_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = s_val[tid + stride];
            uint oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        out_idx[tgid] = s_idx[0];
    }
}

/// Copies `count` f32 elements from `src` to `dst`.
kernel void copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = src[gid];
}

// ============================================================================
// BF16 Fused CFM DiT & WaveNet Kernels (for Metal 4 NAX BF16 GEMM path)
// ============================================================================

typedef ushort itts_bf16_t;

inline float itts_bf16_to_f32(itts_bf16_t v) {
    return as_type<float>(uint(v) << 16);
}

inline itts_bf16_t itts_f32_to_bf16(float f) {
    uint bits = as_type<uint>(f);
    uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return itts_bf16_t((bits + rounding) >> 16);
}

/// Fused CFM AdaLN: `dst[r, c] = bf16(w[c] * norm_w[c] * rmsnorm(x[r], eps) + b[c])`,
/// where `wb_f32[0..D]` is `w` and `wb_f32[D..2*D]` is `b`.
/// Grid: `(rows, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
kernel void rmsnorm_adaln_bf16(
    device const itts_bf16_t* x [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device const float* wb_f32 [[buffer(2)]],
    device itts_bf16_t* dst [[buffer(3)]],
    constant uint& d_dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float partial[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    ulong base = ulong(row) * ulong(d_dim);
    device const itts_bf16_t* xr = x + base;
    device itts_bf16_t* dr = dst + base;

    float sum_sq = 0.0f;
    for (uint i = tid; i < d_dim; i += tg_size) {
        float v = itts_bf16_to_f32(xr[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) partial[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint num_sg = (tg_size + 31u) >> 5;
    if (tid == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) total += partial[s];
        partial[0] = rsqrt(total / float(d_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = partial[0];

    device const float* w = wb_f32;
    device const float* b = wb_f32 + d_dim;
    for (uint i = tid; i < d_dim; i += tg_size) {
        float v = itts_bf16_to_f32(xr[i]) * inv_rms * norm_w[i];
        dr[i] = itts_f32_to_bf16(fma(v, w[i], b[i]));
    }
}

/// Concatenates `a[rows, dim_a]` and `b[rows, dim_b]` into `dst[rows, dim_a + dim_b]` in BF16.
kernel void concat_last_dim_bf16(
    device const itts_bf16_t* a [[buffer(0)]],
    device const itts_bf16_t* b [[buffer(1)]],
    device itts_bf16_t* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& dim_a [[buffer(4)]],
    constant uint& dim_b [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    uint total = dim_a + dim_b;
    if (c >= total || r >= rows) return;
    itts_bf16_t val = (c < dim_a)
        ? a[ulong(r) * ulong(dim_a) + ulong(c)]
        : b[ulong(r) * ulong(dim_b) + ulong(c - dim_a)];
    dst[ulong(r) * ulong(total) + ulong(c)] = val;
}

/// Fused WaveNet conditioning add + gated activation in BF16:
/// `a = acts[r, c] + g_i_f32[c]`, `b = acts[r, half_dim + c] + g_i_f32[half_dim + c]`,
/// `dst[r, c] = bf16(tanh(a) * sigmoid(b))`.
kernel void wavenet_act_bf16(
    device const itts_bf16_t* acts [[buffer(0)]],
    device const float* g_i_f32 [[buffer(1)]],
    device itts_bf16_t* dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& half_dim [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= half_dim || r >= rows) return;
    ulong base = ulong(r) * ulong(half_dim * 2u);
    float a = itts_bf16_to_f32(acts[base + ulong(c)]) + g_i_f32[c];
    float b = itts_bf16_to_f32(acts[base + ulong(half_dim + c)]) + g_i_f32[half_dim + c];
    float ta = (a >= 20.0f) ? 1.0f : ((a <= -20.0f) ? -1.0f : precise::tanh(a));
    float sb = (b >= -80.0f) ? (1.0f / (1.0f + precise::exp(-b))) : 0.0f;
    dst[ulong(r) * ulong(half_dim) + ulong(c)] = itts_f32_to_bf16(ta * sb);
}

/// Fused WaveNet residual + skip split-accumulate in BF16:
/// `h[r, c] += rs[r, c]`, `out_dst[r, c] = is_first ? rs[r, dim + c] : (out_dst[r, c] + rs[r, dim + c])`.
kernel void wavenet_rs_add_bf16(
    device const itts_bf16_t* rs [[buffer(0)]],
    device itts_bf16_t* h [[buffer(1)]],
    device itts_bf16_t* out_dst [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant uint& is_first [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint r = gid.y;
    if (c >= dim || r >= rows) return;
    ulong idx = ulong(r) * ulong(dim) + ulong(c);
    ulong rs_base = ulong(r) * ulong(dim * 2u);
    float ra = itts_bf16_to_f32(rs[rs_base + ulong(c)]);
    itts_bf16_t rb_raw = rs[rs_base + ulong(dim + c)];
    h[idx] = itts_f32_to_bf16(itts_bf16_to_f32(h[idx]) + ra);
    if (is_first != 0u) {
        out_dst[idx] = rb_raw;
    } else {
        out_dst[idx] = itts_f32_to_bf16(itts_bf16_to_f32(out_dst[idx]) + itts_bf16_to_f32(rb_raw));
    }
}

/// BF16 1D im2col `[B, T_in, C_in] -> [B * T_out, K * C_in]` with inline zero-padding.
kernel void im2col_1d_bf16(
    device const itts_bf16_t* x [[buffer(0)]],
    device itts_bf16_t* col [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& t_in [[buffer(3)]],
    constant uint& t_out [[buffer(4)]],
    constant uint& c_in [[buffer(5)]],
    constant uint& kernel_size [[buffer(6)]],
    constant uint& stride [[buffer(7)]],
    constant uint& dilation [[buffer(8)]],
    constant int& pad_left [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint kc = gid.x;
    uint to = gid.y;
    uint b = gid.z;
    uint total_kc = kernel_size * c_in;
    if (kc >= total_kc || to >= t_out || b >= batch) return;
    uint k = kc / c_in;
    uint ci = kc % c_in;
    int ti = int(to * stride + k * dilation) - pad_left;
    itts_bf16_t v = 0u;
    if (ti >= 0 && uint(ti) < t_in) {
        v = x[(ulong(b) * ulong(t_in) + ulong(ti)) * ulong(c_in) + ulong(ci)];
    }
    col[(ulong(b) * ulong(t_out) + ulong(to)) * ulong(total_kc) + ulong(kc)] = v;
}

/// Copies `count` bf16 elements from `src` to `dst`.
kernel void copy_bf16(
    device const itts_bf16_t* src [[buffer(0)]],
    device itts_bf16_t* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = src[gid];
}
