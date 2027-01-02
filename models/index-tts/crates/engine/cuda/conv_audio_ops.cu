#include "common.cuh"

// ============================================================================
// IndexTTS-2.5 Audio, Conv1d, Conv2d, ConvTranspose1d, BigVGAN Fused Kaiser-Snake,
// CampPlus Pooling, and BWE Spectrum Head CUDA Kernels (mirrors shaders/conv_audio_ops.metal)
// ============================================================================

namespace itts_audio_detail {

__device__ __forceinline__ int clamp_i32(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

__device__ __forceinline__ uint min_u32(uint a, uint b) {
    return (a < b) ? a : b;
}

__device__ __forceinline__ float dot_row_f32_warp(const float* x_ti, const float* w_k, uint len, uint lane) {
    float acc = 0.0f;
    const bool vec_aligned = ((len & 3u) == 0u)
        && ((reinterpret_cast<size_t>(x_ti) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w_k) & 15u) == 0u);
    if (vec_aligned) {
        const uint c4 = len >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x_ti);
        const float4* w4 = reinterpret_cast<const float4*>(w_k);
        for (uint i = lane; i < c4; i += 32u) acc += tensa_dot4(__ldg(x4 + i), __ldg(w4 + i));
    } else {
        for (uint i = lane; i < len; i += 32u) acc = fmaf(__ldg(x_ti + i), __ldg(w_k + i), acc);
    }
    return acc;
}

template <typename T>
__device__ __forceinline__ float load_elem(const T* p, ulong i) {
    if constexpr (sizeof(T) == 2) return f16_to_f32(p[i]);
    else return p[i];
}
template <typename T>
__device__ __forceinline__ void store_elem(T* p, ulong i, float v) {
    if constexpr (sizeof(T) == 2) p[i] = f32_to_f16(v);
    else p[i] = v;
}

template <typename T, bool HAS_RES>
__device__ __forceinline__ void dw_conv1d_impl(
    const T* x, const T* w, const float* bias, T* y,
    uint batch, uint t_in, uint t_out, uint channels, uint kernel_size,
    uint stride, uint dilation, int pad_left, uint has_bias_or_res, uint3 gid
) {
    const uint c = gid.x, to = gid.y, b = gid.z;
    if (c >= channels || to >= t_out || b >= batch) return;
    const T* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_in) * static_cast<ulong>(channels);
    const T* w_c = w + static_cast<ulong>(c) * static_cast<ulong>(kernel_size);
    float acc = (!HAS_RES && has_bias_or_res != 0u) ? bias[c] : 0.0f;
    for (uint k = 0u; k < kernel_size; ++k) {
        int ti = static_cast<int>(to * stride + k * dilation) - pad_left;
        if (ti >= 0 && static_cast<uint>(ti) < t_in) {
            acc = fmaf(load_elem(xb, static_cast<ulong>(ti) * static_cast<ulong>(channels) + static_cast<ulong>(c)),
                       load_elem(w_c, k), acc);
        }
    }
    const ulong idx = (static_cast<ulong>(b) * static_cast<ulong>(t_out) + static_cast<ulong>(to))
        * static_cast<ulong>(channels) + static_cast<ulong>(c);
    if (HAS_RES && has_bias_or_res != 0u) acc += load_elem(x, idx);
    store_elem(y, idx, acc);
}

template <typename T>
__device__ __forceinline__ void im2col_1d_impl(
    const T* x, T* col, uint batch, uint t_in, uint t_out, uint c_in,
    uint kernel_size, uint stride, uint dilation, int pad_left, uint3 gid
) {
    const uint kc = gid.x, to = gid.y, b = gid.z, total_kc = kernel_size * c_in;
    if (kc >= total_kc || to >= t_out || b >= batch) return;
    const uint k = kc / c_in, c = kc - k * c_in;
    const int ti = static_cast<int>(to * stride + k * dilation) - pad_left;
    T val = static_cast<T>(0);
    if (ti >= 0 && static_cast<uint>(ti) < t_in) {
        val = x[(static_cast<ulong>(b) * static_cast<ulong>(t_in) + static_cast<ulong>(ti))
            * static_cast<ulong>(c_in) + static_cast<ulong>(c)];
    }
    col[(static_cast<ulong>(b) * static_cast<ulong>(t_out) + static_cast<ulong>(to))
        * static_cast<ulong>(total_kc) + static_cast<ulong>(kc)] = val;
}

template <bool IS_TRANSPOSE>
__device__ __forceinline__ void conv1d_tiled_f32_impl(
    const float* x, const float* w, const float* bias, float* y,
    uint batch, uint t_in, uint t_out, uint left_skip, uint c_in, uint c_out,
    uint kernel_size, uint stride, uint dilation, int pad_left, uint has_bias,
    uint3 tgid, uint tid, float* sX, float* sW
) {
    constexpr uint BT = 64u, BC = 64u, BK = 16u, STRIDE = 68u;
    const uint co0 = tgid.x * BC;
    const uint b = IS_TRANSPOSE ? (tgid.z / stride) : tgid.z;
    const uint phase = IS_TRANSPOSE ? (tgid.z - b * stride) : 0u;
    const uint p0 = tgid.y * BT;
    if (co0 >= c_out || b >= batch) return;
    const uint rem = IS_TRANSPOSE ? (left_skip % stride) : 0u;
    const uint first_out = IS_TRANSPOSE ? ((phase >= rem) ? (phase - rem) : (phase + stride - rem)) : 0u;
    if ((!IS_TRANSPOSE && p0 >= t_out) || (IS_TRANSPOSE && first_out + p0 * stride >= t_out)) return;

    const uint ty = tid >> 4, tx = tid & 15u;
    float4 acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = make_float4(0.f, 0.f, 0.f, 0.f);

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_in) * static_cast<ulong>(c_in);
    const uint r_load = tid >> 2, c_load = (tid & 3u) << 2;
    const uint o0 = IS_TRANSPOSE ? (first_out + (p0 + r_load) * stride) : (p0 + r_load);
    const uint o1 = IS_TRANSPOSE ? (first_out + (p0 + r_load + 32u) * stride) : (p0 + r_load + 32u);
    const uint co_r0 = co0 + r_load, co_r1 = co0 + r_load + 32u;
    const bool x_vec = ((c_in & 3u) == 0u) && ((reinterpret_cast<size_t>(xb) & 15u) == 0u);
    const bool w_vec = ((c_in & 3u) == 0u) && ((reinterpret_cast<size_t>(w) & 15u) == 0u);

    const uint k_start = IS_TRANSPOSE ? phase : 0u;
    const uint k_step = IS_TRANSPOSE ? stride : 1u;
    for (uint k = k_start; k < kernel_size; k += k_step) {
        auto resolve_x = [&](uint o_idx) -> const float* {
            if (o_idx >= t_out) return nullptr;
            if constexpr (IS_TRANSPOSE) {
                const uint tr = left_skip + o_idx;
                if (tr < k || ((tr - k) / stride) >= t_in) return nullptr;
                return xb + static_cast<ulong>((tr - k) / stride) * static_cast<ulong>(c_in);
            } else {
                const int ti = static_cast<int>(o_idx * stride + k * dilation) - pad_left;
                if (ti < 0 || static_cast<uint>(ti) >= t_in) return nullptr;
                return xb + static_cast<ulong>(ti) * static_cast<ulong>(c_in);
            }
        };
        const float* xp0 = resolve_x(o0);
        const float* xp1 = resolve_x(o1);
        const float* wp0 = (co_r0 < c_out) ? (w + (static_cast<ulong>(co_r0) * static_cast<ulong>(kernel_size) + k) * static_cast<ulong>(c_in)) : nullptr;
        const float* wp1 = (co_r1 < c_out) ? (w + (static_cast<ulong>(co_r1) * static_cast<ulong>(kernel_size) + k) * static_cast<ulong>(c_in)) : nullptr;

        for (uint ci0 = 0u; ci0 < c_in; ci0 += BK) {
            const uint ci = ci0 + c_load;
            const bool full4 = (ci + 4u <= c_in);
            auto load4 = [&](const float* ptr, bool aligned) -> float4 {
                if (!ptr) return make_float4(0.f, 0.f, 0.f, 0.f);
                if (full4 && aligned) return __ldg(reinterpret_cast<const float4*>(ptr + ci));
                return make_float4(
                    (ci + 0u < c_in) ? __ldg(ptr + ci + 0u) : 0.f,
                    (ci + 1u < c_in) ? __ldg(ptr + ci + 1u) : 0.f,
                    (ci + 2u < c_in) ? __ldg(ptr + ci + 2u) : 0.f,
                    (ci + 3u < c_in) ? __ldg(ptr + ci + 3u) : 0.f);
            };
            const float4 x0 = load4(xp0, x_vec), x1 = load4(xp1, x_vec);
            const float4 w0 = load4(wp0, w_vec), w1 = load4(wp1, w_vec);
            sX[(c_load + 0u) * STRIDE + r_load]       = x0.x; sX[(c_load + 1u) * STRIDE + r_load]       = x0.y;
            sX[(c_load + 2u) * STRIDE + r_load]       = x0.z; sX[(c_load + 3u) * STRIDE + r_load]       = x0.w;
            sX[(c_load + 0u) * STRIDE + r_load + 32u] = x1.x; sX[(c_load + 1u) * STRIDE + r_load + 32u] = x1.y;
            sX[(c_load + 2u) * STRIDE + r_load + 32u] = x1.z; sX[(c_load + 3u) * STRIDE + r_load + 32u] = x1.w;
            sW[(c_load + 0u) * STRIDE + r_load]       = w0.x; sW[(c_load + 1u) * STRIDE + r_load]       = w0.y;
            sW[(c_load + 2u) * STRIDE + r_load]       = w0.z; sW[(c_load + 3u) * STRIDE + r_load]       = w0.w;
            sW[(c_load + 0u) * STRIDE + r_load + 32u] = w1.x; sW[(c_load + 1u) * STRIDE + r_load + 32u] = w1.y;
            sW[(c_load + 2u) * STRIDE + r_load + 32u] = w1.z; sW[(c_load + 3u) * STRIDE + r_load + 32u] = w1.w;
            __syncthreads();

#pragma unroll
            for (uint kk = 0u; kk < BK; ++kk) {
                const float4 a_lo = *reinterpret_cast<const float4*>(sX + kk * STRIDE + ty * 8u);
                const float4 a_hi = *reinterpret_cast<const float4*>(sX + kk * STRIDE + ty * 8u + 4u);
                const float4 bv   = *reinterpret_cast<const float4*>(sW + kk * STRIDE + tx * 4u);
                const float av[8] = {a_lo.x, a_lo.y, a_lo.z, a_lo.w, a_hi.x, a_hi.y, a_hi.z, a_hi.w};
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    acc[r].x = fmaf(av[r], bv.x, acc[r].x); acc[r].y = fmaf(av[r], bv.y, acc[r].y);
                    acc[r].z = fmaf(av[r], bv.z, acc[r].z); acc[r].w = fmaf(av[r], bv.w, acc[r].w);
                }
            }
            __syncthreads();
        }
    }

    const uint co_base = co0 + tx * 4u;
    const bool vec_out = (co_base + 3u < c_out) && ((c_out & 3u) == 0u) && ((reinterpret_cast<size_t>(y) & 15u) == 0u);
    float4 bv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (has_bias != 0u) {
        bv.x = (co_base + 0u < c_out) ? __ldg(bias + co_base + 0u) : 0.f;
        bv.y = (co_base + 1u < c_out) ? __ldg(bias + co_base + 1u) : 0.f;
        bv.z = (co_base + 2u < c_out) ? __ldg(bias + co_base + 2u) : 0.f;
        bv.w = (co_base + 3u < c_out) ? __ldg(bias + co_base + 3u) : 0.f;
    }
    float* yb = y + static_cast<ulong>(b) * static_cast<ulong>(t_out) * static_cast<ulong>(c_out);
#pragma unroll
    for (uint dr = 0u; dr < 8u; ++dr) {
        const uint out_idx = IS_TRANSPOSE ? (first_out + (p0 + ty * 8u + dr) * stride) : (p0 + ty * 8u + dr);
        if (out_idx >= t_out) continue;
        float4 v = acc[dr];
        if (has_bias != 0u) { v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w; }
        float* dst = yb + static_cast<ulong>(out_idx) * static_cast<ulong>(c_out) + co_base;
        if (vec_out) {
            *reinterpret_cast<float4*>(dst) = v;
        } else {
            if (co_base + 0u < c_out) dst[0] = v.x;
            if (co_base + 1u < c_out) dst[1] = v.y;
            if (co_base + 2u < c_out) dst[2] = v.z;
            if (co_base + 3u < c_out) dst[3] = v.w;
        }
    }
}

}  // namespace itts_audio_detail

TENSA_KERNEL dw_conv1d_f32(
    TENSA_GRID_PARAM, const float* x, const float* w, const float* bias, float* y,
    uint batch, uint t_in, uint t_out, uint channels, uint kernel_size,
    uint stride, uint dilation, int pad_left, uint has_bias
) {
    itts_audio_detail::dw_conv1d_impl<float, false>(x, w, bias, y, batch, t_in, t_out, channels, kernel_size, stride, dilation, pad_left, has_bias, thread_position_in_grid());
}

TENSA_KERNEL im2col_1d_f32(
    TENSA_GRID_PARAM, const float* x, float* col, uint batch, uint t_in, uint t_out,
    uint c_in, uint kernel_size, uint stride, uint dilation, int pad_left
) {
    itts_audio_detail::im2col_1d_impl(x, col, batch, t_in, t_out, c_in, kernel_size, stride, dilation, pad_left, thread_position_in_grid());
}

TENSA_KERNEL conv1d_general_f32(
    TENSA_GRID_PARAM, const float* x, const float* w, const float* bias, float* y,
    uint batch, uint t_in, uint t_out, uint c_in, uint c_out,
    uint kernel_size, uint stride, uint dilation, int pad_left, uint groups, uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint co = tgid.x * 4u + simdgroup_index_in_threadgroup(), to = tgid.y, b = tgid.z;
    if (co >= c_out || to >= t_out || b >= batch) return;
    const uint c_in_g = c_in / groups, ci_base = (co / (c_out / groups)) * c_in_g;
    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_in) * static_cast<ulong>(c_in);
    const float* w_co = w + static_cast<ulong>(co) * static_cast<ulong>(kernel_size) * static_cast<ulong>(c_in_g);
    float acc = 0.0f;
    for (uint k = 0u; k < kernel_size; ++k) {
        int ti = static_cast<int>(to * stride + k * dilation) - pad_left;
        if (ti < 0 || static_cast<uint>(ti) >= t_in) continue;
        acc += itts_audio_detail::dot_row_f32_warp(xb + static_cast<ulong>(ti) * static_cast<ulong>(c_in) + static_cast<ulong>(ci_base), w_co + static_cast<ulong>(k) * static_cast<ulong>(c_in_g), c_in_g, lane);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += bias[co];
        y[(static_cast<ulong>(b) * static_cast<ulong>(t_out) + static_cast<ulong>(to)) * static_cast<ulong>(c_out) + static_cast<ulong>(co)] = acc;
    }
}

TENSA_KERNEL conv_transpose1d_f32(
    TENSA_GRID_PARAM, const float* x, const float* w, const float* bias, float* y,
    uint batch, uint t_in, uint t_out_len, uint left_skip, uint c_in, uint c_out,
    uint kernel_size, uint stride, uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint co = tgid.x * 4u + simdgroup_index_in_threadgroup(), out_idx = tgid.y, b = tgid.z;
    if (co >= c_out || out_idx >= t_out_len || b >= batch) return;
    const uint t_raw = left_skip + out_idx;
    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_in) * static_cast<ulong>(c_in);
    const float* w_co = w + static_cast<ulong>(co) * static_cast<ulong>(kernel_size) * static_cast<ulong>(c_in);
    float acc = 0.0f;
    for (uint k = t_raw % stride; k < kernel_size; k += stride) {
        if (t_raw < k) continue;
        const uint ti = (t_raw - k) / stride;
        if (ti >= t_in) continue;
        acc += itts_audio_detail::dot_row_f32_warp(xb + static_cast<ulong>(ti) * static_cast<ulong>(c_in), w_co + static_cast<ulong>(k) * static_cast<ulong>(c_in), c_in, lane);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += bias[co];
        y[(static_cast<ulong>(b) * static_cast<ulong>(t_out_len) + static_cast<ulong>(out_idx)) * static_cast<ulong>(c_out) + static_cast<ulong>(co)] = acc;
    }
}

// Fused BigVGAN EdgePad(3, 3) + 6-tap polyphase 2x Kaiser-Sinc upsample + SnakeBeta activation.
// Grid: (C, 2 * T, B).
TENSA_KERNEL kaiser_upsample_2x_snake_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w_up_even,
    const float* w_up_odd,
    const float* exp_alpha,
    const float* inv_beta,
    float* y,
    uint batch,
    uint t_in,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t_out = gid.y;
    const uint b = gid.z;
    if (c >= channels || t_out >= 2u * t_in || b >= batch) return;

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_in) * static_cast<ulong>(channels);
    const uint t_base = t_out >> 1;
    const bool is_odd = (t_out & 1u) != 0u;
    const float* filt = is_odd ? w_up_odd : w_up_even;
    const int start = static_cast<int>(t_base) + (is_odd ? -2 : -3);
    const int max_t = static_cast<int>(t_in) - 1;

    float v = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        int ti = itts_audio_detail::clamp_i32(start + k, 0, max_t);
        v = fmaf(xb[static_cast<ulong>(ti) * static_cast<ulong>(channels) + static_cast<ulong>(c)], filt[k], v);
    }

    const float s = __sinf(v * exp_alpha[c]);
    const float act = fmaf(inv_beta[c], s * s, v);
    y[(static_cast<ulong>(b) * static_cast<ulong>(2u * t_in) + static_cast<ulong>(t_out))
        * static_cast<ulong>(channels) + static_cast<ulong>(c)] = act;
}

// Fused BigVGAN EdgePad(5, 6) + 12-tap stride-2 Kaiser-Sinc downsample.
// Grid: (C, T, B).
TENSA_KERNEL kaiser_downsample_2x_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w_dn,
    float* y,
    uint batch,
    uint t_out,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint to = gid.y;
    const uint b = gid.z;
    if (c >= channels || to >= t_out || b >= batch) return;

    const uint t_in = t_out * 2u;
    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_in) * static_cast<ulong>(channels);
    const int start = static_cast<int>(to * 2u) - 5;
    const int max_t = static_cast<int>(t_in) - 1;

    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        int ti = itts_audio_detail::clamp_i32(start + k, 0, max_t);
        acc = fmaf(xb[static_cast<ulong>(ti) * static_cast<ulong>(channels) + static_cast<ulong>(c)], w_dn[k], acc);
    }
    y[(static_cast<ulong>(b) * static_cast<ulong>(t_out) + static_cast<ulong>(to))
        * static_cast<ulong>(channels) + static_cast<ulong>(c)] = acc;
}

// Fully fused BigVGAN Activation1d(SnakeBeta) in shared memory (zero 2*T*C DRAM traffic).
// Grid: (ceil(C / 32), ceil(T / 32), B), Block: (32, 8, 1).
TENSA_KERNEL kaiser_act1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w_up_even,
    const float* w_up_odd,
    const float* w_dn,
    const float* exp_alpha,
    const float* inv_beta,
    float* y,
    uint batch,
    uint t_len,
    uint channels
) {
    constexpr uint BT = 32u;
    constexpr uint BC = 32u;
    constexpr uint NX = BT + 12u;
    constexpr uint NU = 2u * BT + 10u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint3 tid = make_uint3(threadIdx.x, threadIdx.y, threadIdx.z);
    const uint b = tgid.z;
    const uint c = tgid.x * BC + tid.x;
    const uint t0 = tgid.y * BT;
    if (b >= batch || t0 >= t_len) return;

    const bool valid_c = (c < channels);
    const int max_x = static_cast<int>(t_len) - 1;
    const int max_u = static_cast<int>(2u * t_len) - 1;
    const int x_base = static_cast<int>(t0) - 6;
    const int u_base = static_cast<int>(2u * t0) - 5;

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_len) * static_cast<ulong>(channels);
    float* yb = y + static_cast<ulong>(b) * static_cast<ulong>(t_len) * static_cast<ulong>(channels);

    __shared__ float sX[NX][BC];
    __shared__ float sU[NU][BC];

    for (uint xi = tid.y; xi < NX; xi += 8u) {
        if (valid_c) {
            int ti = itts_audio_detail::clamp_i32(x_base + static_cast<int>(xi), 0, max_x);
            sX[xi][tid.x] = __ldg(xb + static_cast<ulong>(ti) * static_cast<ulong>(channels) + static_cast<ulong>(c));
        }
    }
    __syncthreads();

    const float ea = valid_c ? __ldg(exp_alpha + c) : 0.f;
    const float ib = valid_c ? __ldg(inv_beta + c) : 0.f;
    float we[6], wo[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        we[k] = __ldg(w_up_even + k);
        wo[k] = __ldg(w_up_odd + k);
    }

    for (uint ui = tid.y; ui < NU; ui += 8u) {
        if (valid_c) {
            int u_clamped = itts_audio_detail::clamp_i32(u_base + static_cast<int>(ui), 0, max_u);
            int t_base = u_clamped >> 1;
            bool is_odd = (u_clamped & 1) != 0;
            int start = t_base + (is_odd ? -2 : -3);
            float v = 0.f;
#pragma unroll
            for (int k = 0; k < 6; ++k) {
                int ti = itts_audio_detail::clamp_i32(start + k, 0, max_x);
                int xi = ti - x_base;
                v = fmaf(sX[xi][tid.x], is_odd ? wo[k] : we[k], v);
            }
            float s = sinf(v * ea);
            sU[ui][tid.x] = fmaf(ib, s * s, v);
        }
    }
    __syncthreads();

    float wd[12];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        wd[k] = __ldg(w_dn + k);
    }
    for (uint ti_local = tid.y; ti_local < BT; ti_local += 8u) {
        uint to = t0 + ti_local;
        if (valid_c && to < t_len) {
            uint u0 = 2u * ti_local;
            float acc = 0.f;
#pragma unroll
            for (uint k = 0; k < 12u; ++k) {
                acc = fmaf(sU[u0 + k][tid.x], wd[k], acc);
            }
            yb[static_cast<ulong>(to) * static_cast<ulong>(channels) + static_cast<ulong>(c)] = acc;
        }
    }
}

// Implicit-GEMM tiled dense 1D convolution (groups == 1): 64x64x16 exact IEEE FP32.
TENSA_KERNEL_BOUNDS(128, 4) conv1d_tiled_f32(
    TENSA_GRID_PARAM, const float* x, const float* w, const float* bias, float* y,
    uint batch, uint t_in, uint t_out, uint c_in, uint c_out,
    uint kernel_size, uint stride, uint dilation, int pad_left, uint has_bias
) {
    __shared__ float sX[16u * 68u], sW[16u * 68u];
    itts_audio_detail::conv1d_tiled_f32_impl<false>(x, w, bias, y, batch, t_in, t_out, 0u, c_in, c_out, kernel_size, stride, dilation, pad_left, has_bias, threadgroup_position_in_grid(), thread_index_in_threadgroup(), sX, sW);
}

// Phase-grouped implicit-GEMM tiled 1D transposed convolution: 64x64x16 exact IEEE FP32.
TENSA_KERNEL_BOUNDS(128, 4) conv_transpose1d_tiled_f32(
    TENSA_GRID_PARAM, const float* x, const float* w, const float* bias, float* y,
    uint batch, uint t_in, uint t_out_len, uint left_skip, uint c_in, uint c_out,
    uint kernel_size, uint stride, uint has_bias
) {
    __shared__ float sX[16u * 68u], sW[16u * 68u];
    itts_audio_detail::conv1d_tiled_f32_impl<true>(x, w, bias, y, batch, t_in, t_out_len, left_skip, c_in, c_out, kernel_size, stride, 1u, 0, has_bias, threadgroup_position_in_grid(), thread_index_in_threadgroup(), sX, sW);
}

// General NHWC 2D convolution in native FP32.
// Grid: (C_out, H_out * W_out, B).
TENSA_KERNEL conv2d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint batch,
    uint h_in,
    uint w_in,
    uint h_out,
    uint w_out,
    uint c_in,
    uint c_out,
    uint kh,
    uint kw,
    uint stride_h,
    uint stride_w,
    int pad_h,
    int pad_w,
    uint has_bias
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint hw = gid.y;
    const uint b = gid.z;
    if (co >= c_out || hw >= h_out * w_out || b >= batch) return;

    const uint ho = hw / w_out;
    const uint wo = hw % w_out;

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(h_in) * static_cast<ulong>(w_in)
        * static_cast<ulong>(c_in);
    const float* w_co = w + static_cast<ulong>(co) * static_cast<ulong>(kh * kw * c_in);
    float acc = (has_bias != 0u) ? bias[co] : 0.0f;

    for (uint ky = 0u; ky < kh; ++ky) {
        int hi = static_cast<int>(ho * stride_h + ky) - pad_h;
        if (hi < 0 || static_cast<uint>(hi) >= h_in) continue;
        for (uint kx = 0u; kx < kw; ++kx) {
            int wi = static_cast<int>(wo * stride_w + kx) - pad_w;
            if (wi < 0 || static_cast<uint>(wi) >= w_in) continue;
            const float* x_px = xb + (static_cast<ulong>(hi) * static_cast<ulong>(w_in)
                + static_cast<ulong>(wi)) * static_cast<ulong>(c_in);
            const float* w_px = w_co + (static_cast<ulong>(ky) * static_cast<ulong>(kw)
                + static_cast<ulong>(kx)) * static_cast<ulong>(c_in);
            for (uint ci = 0u; ci < c_in; ++ci) {
                acc = fmaf(x_px[ci], w_px[ci], acc);
            }
        }
    }
    y[(static_cast<ulong>(b) * static_cast<ulong>(h_out * w_out) + static_cast<ulong>(hw))
        * static_cast<ulong>(c_out) + static_cast<ulong>(co)] = acc;
}

// Fused CampPlus CamLayer context pooling.
// Grid: (C, B, 1).
TENSA_KERNEL campplus_context_pool_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* out,
    uint batch,
    uint time,
    uint channels,
    uint seg_len
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= channels || b >= batch || time == 0u) return;

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(time) * static_cast<ulong>(channels);
    float* ob = out + static_cast<ulong>(b) * static_cast<ulong>(time) * static_cast<ulong>(channels);

    float global_sum = 0.0f;
    for (uint t = 0u; t < time; ++t) {
        global_sum += xb[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)];
    }
    const float global_mean = global_sum / static_cast<float>(time);

    for (uint seg_start = 0u; seg_start < time; seg_start += seg_len) {
        const uint seg_end = itts_audio_detail::min_u32(seg_start + seg_len, time);
        float seg_sum = 0.0f;
        for (uint t = seg_start; t < seg_end; ++t) {
            seg_sum += xb[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)];
        }
        const float val = global_mean + seg_sum / static_cast<float>(seg_end - seg_start);
        for (uint t = seg_start; t < seg_end; ++t) {
            ob[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)] = val;
        }
    }
}

// CampPlus unbiased StatsPool(ddof=1) over [B, T, C] -> [B, 2 * C] (mean || std).
// Grid: (C, B, 1).
TENSA_KERNEL stats_pool_ddof1_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* out,
    uint batch,
    uint time,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= channels || b >= batch || time == 0u) return;

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(time) * static_cast<ulong>(channels);
    float sum = 0.0f;
    for (uint t = 0u; t < time; ++t) {
        sum += xb[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)];
    }
    const float mean = sum / static_cast<float>(time);

    float sq_sum = 0.0f;
    for (uint t = 0u; t < time; ++t) {
        float d = xb[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)] - mean;
        sq_sum = fmaf(d, d, sq_sum);
    }
    const float denom = (time > 1u) ? static_cast<float>(time - 1u) : 1.0f;
    const float std_val = sqrtf(fmaxf(sq_sum / denom, 0.0f));

    const ulong base = static_cast<ulong>(b) * static_cast<ulong>(2u * channels);
    out[base + static_cast<ulong>(c)] = mean;
    out[base + static_cast<ulong>(channels + c)] = std_val;
}

// Fused BWE spectrum head: [T, 2 * bins] -> out_real[T, bins], out_imag[T, bins].
// Grid: (bins, T, 1).
TENSA_KERNEL bwe_spec_head_f32(
    TENSA_GRID_PARAM,
    const float* inp,
    float* out_real,
    float* out_imag,
    uint frames,
    uint bins,
    float mag_ceil
) {
    const uint3 gid = thread_position_in_grid();
    const uint bin = gid.x;
    const uint t = gid.y;
    if (bin >= bins || t >= frames) return;

    const ulong in_base = static_cast<ulong>(t) * static_cast<ulong>(2u * bins);
    const float log_mag = inp[in_base + static_cast<ulong>(bin)];
    const float phase = inp[in_base + static_cast<ulong>(bins + bin)];
    const float mag = fminf(expf(fminf(log_mag, 20.0f)), mag_ceil);
    const ulong out_idx = static_cast<ulong>(t) * static_cast<ulong>(bins) + static_cast<ulong>(bin);
    out_real[out_idx] = mag * cosf(phase);
    out_imag[out_idx] = mag * sinf(phase);
}

// CampPlus FCM layout permute: [B, H, T, C] -> [B, T, C * H].
// Grid: (C * H, T, B).
TENSA_KERNEL fcm_flatten_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    uint batch,
    uint h_dim,
    uint t_dim,
    uint c_dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint ch = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    const uint total_ch = c_dim * h_dim;
    if (ch >= total_ch || t >= t_dim || b >= batch) return;

    const uint c = ch / h_dim;
    const uint h = ch % h_dim;
    const ulong src_idx = ((static_cast<ulong>(b) * static_cast<ulong>(h_dim) + static_cast<ulong>(h))
        * static_cast<ulong>(t_dim) + static_cast<ulong>(t))
        * static_cast<ulong>(c_dim) + static_cast<ulong>(c);
    const ulong dst_idx = (static_cast<ulong>(b) * static_cast<ulong>(t_dim) + static_cast<ulong>(t))
        * static_cast<ulong>(total_ch) + static_cast<ulong>(ch);
    dst[dst_idx] = src[src_idx];
}

// ============================================================================
// Consolidated IndexTTS-Unique Dense, Norm, Attention & ASR CUDA Kernels
// (Shared GEMM/GEMV/QMM, LayerNorm, RMSNorm, SwiGLU, GeGLU, GELU/SiLU/Mish/
//  ReLU/Sigmoid/Tanh, AddScaled, Copy, Concat, Split2/3, FP16<->FP32 Cast,
//  FP16 GEMM, FP16 Argmax, and FP32/BF16 FlashAttention-2 live in `tensa-ops`.)
// ============================================================================

namespace itts_dense_detail {

__device__ __forceinline__ float clamp_f32(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float mish_scalar(float x) {
    float sp = (x > 20.0f) ? x : logf(1.0f + expf(x));
    return x * tanhf(clamp_f32(sp, -20.0f, 20.0f));
}

// MASK_MODE: 0 = causal (B=1, q_offset), 1 = float key_bias, 2 = uchar key_mask.
template <typename T, int MASK_MODE>
__device__ __forceinline__ void sdpa_1warp_impl(
    const T* q, const T* k, const T* v, const float* key_bias, const uchar* key_mask, T* out,
    uint batch, uint l_q, uint l_k, uint q_offset, uint num_heads, uint num_kv_heads,
    uint head_dim, float scale, uint has_mask_or_bias, uint3 tgid, uint lane
) {
    const uint head = tgid.x, q_pos = tgid.y, b = (MASK_MODE == 0) ? 0u : tgid.z;
    if (head >= num_heads || q_pos >= l_q || b >= batch) return;
    const uint kv_head = head / (num_heads / num_kv_heads);
    const uint q_row_stride = num_heads * head_dim, kv_row_stride = num_kv_heads * head_dim;
    const ulong b_q_base = static_cast<ulong>(b) * static_cast<ulong>(l_q) * static_cast<ulong>(q_row_stride);
    const ulong b_kv_base = static_cast<ulong>(b) * static_cast<ulong>(l_k) * static_cast<ulong>(kv_row_stride);
    const uint max_k = (MASK_MODE == 0) ? itts_audio_detail::min_u32(l_k, q_offset + q_pos + 1u) : l_k;
    const T* q_ptr = q + b_q_base + static_cast<ulong>(q_pos) * static_cast<ulong>(q_row_stride) + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    float q_reg[8], acc[8];
    const uint n_iters = (head_dim + 31u) / 32u;
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        q_reg[j] = (d < head_dim) ? itts_audio_detail::load_elem(q_ptr, d) : 0.0f;
        acc[j] = 0.0f;
    }
    float running_max = 0.0f, running_sum = 0.0f;
    bool first = true;
    for (uint k_pos = 0u; k_pos < max_k; ++k_pos) {
        if constexpr (MASK_MODE == 2) {
            if (has_mask_or_bias != 0u && key_mask[static_cast<ulong>(b) * static_cast<ulong>(l_k) + k_pos] == 0u) continue;
        }
        const ulong kv_off = b_kv_base + static_cast<ulong>(k_pos) * static_cast<ulong>(kv_row_stride) + static_cast<ulong>(kv_head) * static_cast<ulong>(head_dim);
        const T* k_ptr = k + kv_off;
        float dot_val = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) dot_val = fmaf(q_reg[j], itts_audio_detail::load_elem(k_ptr, d), dot_val);
        }
        float score = simd_sum(dot_val) * scale;
        if constexpr (MASK_MODE == 1) {
            if (has_mask_or_bias != 0u) score += key_bias[static_cast<ulong>(b) * static_cast<ulong>(l_k) + k_pos];
        }
        const float new_max = first ? score : fmaxf(running_max, score);
        const float alpha = first ? 0.0f : expf(running_max - new_max);
        const float w = expf(score - new_max);
        running_sum = fmaf(running_sum, alpha, w);
        running_max = new_max;
        first = false;
        const T* v_ptr = v + kv_off;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) acc[j] = fmaf(acc[j], alpha, w * itts_audio_detail::load_elem(v_ptr, d));
        }
    }
    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    T* out_ptr = out + b_q_base + static_cast<ulong>(q_pos) * static_cast<ulong>(q_row_stride) + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        if (d < head_dim) itts_audio_detail::store_elem(out_ptr, d, acc[j] * inv_sum);
    }
}

template <typename T>
__device__ __forceinline__ void mask_frames_impl(
    const T* x, const uchar* mask, T* dst, uint rows, uint cols, uint3 gid
) {
    if (gid.x >= cols || gid.y >= rows) return;
    const ulong idx = static_cast<ulong>(gid.y) * static_cast<ulong>(cols) + static_cast<ulong>(gid.x);
    dst[idx] = (mask[gid.y] != 0u) ? x[idx] : static_cast<T>(0);
}

template <typename T>
__device__ __forceinline__ void batched_bmm_nn_impl(
    const T* a, const T* b_mat, T* c, uint batch, uint m_dim, uint k_dim, uint n_dim, uint3 gid
) {
    if (gid.x >= n_dim || gid.y >= m_dim || gid.z >= batch) return;
    const T* a_row = a + (static_cast<ulong>(gid.z) * static_cast<ulong>(m_dim) + static_cast<ulong>(gid.y)) * static_cast<ulong>(k_dim);
    const T* b_base = b_mat + static_cast<ulong>(gid.z) * static_cast<ulong>(k_dim) * static_cast<ulong>(n_dim) + static_cast<ulong>(gid.x);
    float acc = 0.0f;
    for (uint k = 0u; k < k_dim; ++k) acc = fmaf(itts_audio_detail::load_elem(a_row, k), itts_audio_detail::load_elem(b_base, static_cast<ulong>(k) * static_cast<ulong>(n_dim)), acc);
    itts_audio_detail::store_elem(c, (static_cast<ulong>(gid.z) * static_cast<ulong>(m_dim) + static_cast<ulong>(gid.y)) * static_cast<ulong>(n_dim) + static_cast<ulong>(gid.x), acc);
}

template <typename T>
__device__ __forceinline__ void sensevoice_ctc_emissions_impl(
    const T* logits, const uint* cols, float* out_f32,
    uint batch, uint total_t, uint tag_frames, uint vocab, uint num_cols,
    uint3 tgid, uint tid, uint sgitg, uint lane
) {
    const uint t_text = tgid.x, b = tgid.y, text_t = total_t - tag_frames;
    if (t_text >= text_t || b >= batch) return;
    const ulong row = static_cast<ulong>(b) * static_cast<ulong>(total_t) + static_cast<ulong>(tag_frames + t_text);
    const T* xr = logits + row * static_cast<ulong>(vocab);
    float local_max = -INFINITY;
    for (uint v = tid; v < vocab; v += 128u) local_max = fmaxf(local_max, itts_audio_detail::load_elem(xr, v));
    local_max = simd_max(local_max);
    __shared__ float sm[4], ss[4];
    if (lane == 0u) sm[sgitg] = local_max;
    __syncthreads();
    const float row_max = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float local_sum = 0.0f;
    for (uint v = tid; v < vocab; v += 128u) local_sum += expf(itts_audio_detail::load_elem(xr, v) - row_max);
    local_sum = simd_sum(local_sum);
    if (lane == 0u) ss[sgitg] = local_sum;
    __syncthreads();
    const float lse = row_max + logf(ss[0] + ss[1] + ss[2] + ss[3]);
    float* dst = out_f32 + (static_cast<ulong>(b) * static_cast<ulong>(text_t) + static_cast<ulong>(t_text)) * static_cast<ulong>(num_cols);
    for (uint j = tid; j < num_cols; j += 128u) {
        uint col_id = cols[j];
        dst[j] = (col_id < vocab) ? (itts_audio_detail::load_elem(xr, col_id) - lse) : -INFINITY;
    }
}

}  // namespace itts_dense_detail

TENSA_KERNEL unary_act_special_f32(
    TENSA_GRID_PARAM, const float* x, float* y, uint count, uint mode
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float v = x[gid];
    if (mode == 0u) {
        const float inner = 0.7978845608028654f * fmaf(0.044715f * v * v, v, v);
        y[gid] = 0.5f * v * (1.0f + tanhf(itts_dense_detail::clamp_f32(inner, -20.0f, 20.0f)));
    } else {
        y[gid] = logf(fmaxf(v, 1e-5f));
    }
}

TENSA_KERNEL mul_f32(
    TENSA_GRID_PARAM, const float* a, const float* b, float* dst, uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = a[gid] * b[gid];
}

TENSA_KERNEL gated_split_f32(
    TENSA_GRID_PARAM, const float* x, float* y, uint rows, uint dim, uint mode
) {
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= dim || gid.y >= rows) return;
    const ulong base = static_cast<ulong>(gid.y) * static_cast<ulong>(dim * 2u);
    const float a = x[base + gid.x];
    const float b = x[base + dim + gid.x];
    float out = 0.0f;
    if (mode == 0u) {
        out = a / (1.0f + expf(-b));
    } else if (mode == 2u) {
        out = tanhf(itts_dense_detail::clamp_f32(a, -20.0f, 20.0f)) / (1.0f + expf(-b));
    } else if (mode == 3u) {
        out = (a / (1.0f + expf(-a))) * b;
    }
    y[static_cast<ulong>(gid.y) * static_cast<ulong>(dim) + static_cast<ulong>(gid.x)] = out;
}

TENSA_KERNEL add_bias_f32_to_f16(
    TENSA_GRID_PARAM, ushort* y, const float* bias, uint m_dim, uint n_dim
) {
    const uint3 gid = thread_position_in_grid();
    if (gid.x >= n_dim || gid.y >= m_dim) return;
    const ulong idx = static_cast<ulong>(gid.y) * static_cast<ulong>(n_dim) + static_cast<ulong>(gid.x);
    y[idx] = f32_to_f16(f16_to_f32(y[idx]) + bias[gid.x]);
}

TENSA_KERNEL sdpa_full_f16(
    TENSA_GRID_PARAM, const ushort* q, const ushort* k, const ushort* v, const uchar* key_mask,
    ushort* out, uint batch, uint l_q, uint l_k, uint num_heads, uint head_dim, float scale, uint has_mask
) {
    itts_dense_detail::sdpa_1warp_impl<ushort, 2>(q, k, v, nullptr, key_mask, out, batch, l_q, l_k, 0u, num_heads, num_heads, head_dim, scale, has_mask, threadgroup_position_in_grid(), thread_index_in_simdgroup());
}

TENSA_KERNEL asr_sdpa_full_f32(
    TENSA_GRID_PARAM, const float* q, const float* k, const float* v, const uchar* key_mask,
    float* out, uint batch, uint l_q, uint l_k, uint num_heads, uint head_dim, float scale, uint has_mask
) {
    itts_dense_detail::sdpa_1warp_impl<float, 2>(q, k, v, nullptr, key_mask, out, batch, l_q, l_k, 0u, num_heads, num_heads, head_dim, scale, has_mask, threadgroup_position_in_grid(), thread_index_in_simdgroup());
}

TENSA_KERNEL mask_frames_f16(
    TENSA_GRID_PARAM, const ushort* x, const uchar* mask, ushort* dst, uint rows, uint cols
) { itts_dense_detail::mask_frames_impl(x, mask, dst, rows, cols, thread_position_in_grid()); }

TENSA_KERNEL mask_frames_f32(
    TENSA_GRID_PARAM, const float* x, const uchar* mask, float* dst, uint rows, uint cols
) { itts_dense_detail::mask_frames_impl(x, mask, dst, rows, cols, thread_position_in_grid()); }

TENSA_KERNEL batched_bmm_nn_f16(
    TENSA_GRID_PARAM, const ushort* a, const ushort* b_mat, ushort* c, uint batch, uint m_dim, uint k_dim, uint n_dim
) { itts_dense_detail::batched_bmm_nn_impl(a, b_mat, c, batch, m_dim, k_dim, n_dim, thread_position_in_grid()); }

TENSA_KERNEL batched_bmm_nn_f32(
    TENSA_GRID_PARAM, const float* a, const float* b_mat, float* c, uint batch, uint m_dim, uint k_dim, uint n_dim
) { itts_dense_detail::batched_bmm_nn_impl(a, b_mat, c, batch, m_dim, k_dim, n_dim, thread_position_in_grid()); }

TENSA_KERNEL sensevoice_ctc_emissions_f16(
    TENSA_GRID_PARAM, const ushort* logits, const uint* cols, float* out_f32,
    uint batch, uint total_t, uint tag_frames, uint vocab, uint num_cols
) {
    itts_dense_detail::sensevoice_ctc_emissions_impl(logits, cols, out_f32, batch, total_t, tag_frames, vocab, num_cols, threadgroup_position_in_grid(), thread_index_in_threadgroup(), simdgroup_index_in_threadgroup(), thread_index_in_simdgroup());
}

TENSA_KERNEL sensevoice_ctc_emissions_f32(
    TENSA_GRID_PARAM, const float* logits, const uint* cols, float* out_f32,
    uint batch, uint total_t, uint tag_frames, uint vocab, uint num_cols
) {
    itts_dense_detail::sensevoice_ctc_emissions_impl(logits, cols, out_f32, batch, total_t, tag_frames, vocab, num_cols, threadgroup_position_in_grid(), thread_index_in_threadgroup(), simdgroup_index_in_threadgroup(), thread_index_in_simdgroup());
}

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
    TENSA_GRID_PARAM, const bf16_t* x, bf16_t* col, uint batch, uint t_in, uint t_out,
    uint c_in, uint kernel_size, uint stride, uint dilation, int pad_left
) {
    itts_audio_detail::im2col_1d_impl(x, col, batch, t_in, t_out, c_in, kernel_size, stride, dilation, pad_left, thread_position_in_grid());
}

// Applies traditional interleaved-pair RoPE in-place to x[B, L, H, D] in FP32.
// Grid: (D/2, H, B * L).
TENSA_KERNEL rope_traditional_f32(
    TENSA_GRID_PARAM,
    float* x,
    const float* cos_table,
    const float* sin_table,
    uint seq_len,
    uint num_heads,
    uint head_dim,
    uint pos_offset
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_d = head_dim >> 1;
    const uint pair = gid.x;
    const uint h = gid.y;
    const uint bl = gid.z;
    if (pair >= half_d || h >= num_heads || bl >= threads_per_grid().z) return;

    const uint l = bl % seq_len;
    const uint pos = pos_offset + l;

    const ulong base = (static_cast<ulong>(bl) * static_cast<ulong>(num_heads)
        + static_cast<ulong>(h)) * static_cast<ulong>(head_dim)
        + static_cast<ulong>(pair * 2u);
    const ulong t_idx = static_cast<ulong>(pos) * static_cast<ulong>(half_d)
        + static_cast<ulong>(pair);

    const float x0 = x[base];
    const float x1 = x[base + 1u];
    const float c = cos_table[t_idx];
    const float s = sin_table[t_idx];

    x[base]      = fmaf(x0, c, -x1 * s);
    x[base + 1u] = fmaf(x0, s,  x1 * c);
}

TENSA_KERNEL sdpa_causal_kv_f32(
    TENSA_GRID_PARAM, const float* q, const float* k_cache, const float* v_cache, float* out,
    uint l_q, uint total_kv_len, uint q_offset, uint num_heads, uint num_kv_heads, uint head_dim, float scale
) {
    itts_dense_detail::sdpa_1warp_impl<float, 0>(q, k_cache, v_cache, nullptr, nullptr, out, 1u, l_q, total_kv_len, q_offset, num_heads, num_kv_heads, head_dim, scale, 0u, threadgroup_position_in_grid(), thread_index_in_simdgroup());
}

// Extracts exact causal softmax attention weights [L_q, total_kv_len] for target_head.
// Grid: (1, L_q, 1) blocks, Block: (32, 1, 1).
TENSA_KERNEL gpt_head_attn_weights_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k_cache,
    float* attn_out,
    uint l_q,
    uint total_kv_len,
    uint q_offset,
    uint num_heads,
    uint head_dim,
    uint target_head,
    float scale
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint q_pos = tgid.y;
    if (q_pos >= l_q) return;

    const uint max_k = itts_audio_detail::min_u32(total_kv_len, q_offset + q_pos + 1u);
    const uint row_stride = num_heads * head_dim;
    const float* q_ptr = q + static_cast<ulong>(q_pos) * static_cast<ulong>(row_stride)
        + static_cast<ulong>(target_head) * static_cast<ulong>(head_dim);
    float* out_row = attn_out + static_cast<ulong>(q_pos) * static_cast<ulong>(total_kv_len);

    float q_reg[8];
    const uint n_iters = (head_dim + 31u) / 32u;
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
    }

    float max_score = -INFINITY;
    for (uint k_pos = 0u; k_pos < max_k; ++k_pos) {
        const float* k_ptr = k_cache + static_cast<ulong>(k_pos) * static_cast<ulong>(row_stride)
            + static_cast<ulong>(target_head) * static_cast<ulong>(head_dim);
        float dot_val = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) dot_val = fmaf(q_reg[j], k_ptr[d], dot_val);
        }
        const float score = simd_sum(dot_val) * scale;
        if (lane == 0u) {
            out_row[k_pos] = score;
            if (score > max_score) max_score = score;
        }
    }
    max_score = simd_broadcast_first(max_score);
    __syncwarp();

    float sum_exp = 0.0f;
    for (uint k_pos = lane; k_pos < total_kv_len; k_pos += 32u) {
        if (k_pos < max_k) {
            float e = expf(out_row[k_pos] - max_score);
            out_row[k_pos] = e;
            sum_exp += e;
        } else {
            out_row[k_pos] = 0.0f;
        }
    }
    sum_exp = simd_sum(sum_exp);
    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

    for (uint k_pos = lane; k_pos < max_k; k_pos += 32u) {
        out_row[k_pos] *= inv_sum;
    }
}

TENSA_KERNEL sdpa_full_f32(
    TENSA_GRID_PARAM, const float* q, const float* k, const float* v, const float* key_bias, float* out,
    uint batch, uint l_q, uint l_k, uint num_heads, uint num_kv_heads, uint head_dim, float scale, uint has_bias
) {
    itts_dense_detail::sdpa_1warp_impl<float, 1>(q, k, v, key_bias, nullptr, out, batch, l_q, l_k, 0u, num_heads, num_kv_heads, head_dim, scale, has_bias, threadgroup_position_in_grid(), thread_index_in_simdgroup());
}

// Fused online-softmax Relative-Key Self-Attention for SemanticModel (w2v-bert-2.0).
// Grid: (H, T, B) blocks, Block: (32, 1, 1).
TENSA_KERNEL rel_key_attn_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const float* dist_emb,
    const float* key_bias,
    float* out,
    uint batch,
    uint seq_len,
    uint num_heads,
    uint head_dim,
    int left_max,
    int right_max,
    float scale,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint head = tgid.x;
    const uint q_pos = tgid.y;
    const uint b = tgid.z;
    if (head >= num_heads || q_pos >= seq_len || b >= batch) return;

    const uint row_stride = num_heads * head_dim;
    const ulong b_base = static_cast<ulong>(b) * static_cast<ulong>(seq_len) * static_cast<ulong>(row_stride);
    const float* bias_row = key_bias + static_cast<ulong>(b) * static_cast<ulong>(seq_len);
    const float* q_ptr = q + b_base + static_cast<ulong>(q_pos) * static_cast<ulong>(row_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);

    float q_reg[8];
    float acc[8];
    const uint n_iters = (head_dim + 31u) / 32u;
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        acc[j] = 0.0f;
    }

    const uint table_size = static_cast<uint>(left_max + right_max + 1);
    __shared__ float rel_lut[96];
    for (uint idx = 0u; idx < table_size; ++idx) {
        const float* r_ptr = dist_emb + static_cast<ulong>(idx) * static_cast<ulong>(head_dim);
        float rd = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) rd = fmaf(q_reg[j], r_ptr[d], rd);
        }
        const float rsum = simd_sum(rd);
        if (lane == 0u) rel_lut[idx] = rsum;
    }
    __syncwarp();

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0u; k_pos < seq_len; ++k_pos) {
        const ulong kv_off = b_base + static_cast<ulong>(k_pos) * static_cast<ulong>(row_stride)
            + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
        const float* k_ptr = k + kv_off;
        float dot_qk = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) dot_qk = fmaf(q_reg[j], k_ptr[d], dot_qk);
        }
        const int dist = itts_audio_detail::clamp_i32(
            static_cast<int>(k_pos) - static_cast<int>(q_pos),
            -left_max,
            right_max
        ) + left_max;
        float score = (simd_sum(dot_qk) + rel_lut[dist]) * scale;
        if (has_bias != 0u) score += bias_row[k_pos];

        const float new_max = (k_pos == 0u) ? score : fmaxf(running_max, score);
        const float alpha = (k_pos == 0u) ? 0.0f : __expf(running_max - new_max);
        const float w = __expf(score - new_max);
        running_sum = fmaf(running_sum, alpha, w);
        running_max = new_max;

        const float* v_ptr = v + kv_off;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) acc[j] = fmaf(acc[j], alpha, w * v_ptr[d]);
        }
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    float* out_ptr = out + b_base + static_cast<ulong>(q_pos) * static_cast<ulong>(row_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        if (d < head_dim) out_ptr[d] = acc[j] * inv_sum;
    }
}

// Fused online-softmax Transformer-XL Relative-Position Attention for EmoVec Conformer.
// Grid: (H, T, B) blocks, Block: (32, 1, 1).
TENSA_KERNEL rel_pos_attn_f32(
    TENSA_GRID_PARAM,
    const float* q,
    const float* k,
    const float* v,
    const float* p,
    const float* pos_bias_u,
    const float* pos_bias_v,
    const float* key_bias,
    float* out,
    uint batch,
    uint seq_len,
    uint num_heads,
    uint head_dim,
    float scale,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint head = tgid.x;
    const uint q_pos = tgid.y;
    const uint b = tgid.z;
    if (head >= num_heads || q_pos >= seq_len || b >= batch) return;

    const uint row_stride = num_heads * head_dim;
    const ulong b_base = static_cast<ulong>(b) * static_cast<ulong>(seq_len) * static_cast<ulong>(row_stride);
    const float* bias_row = key_bias + static_cast<ulong>(b) * static_cast<ulong>(seq_len);
    const float* q_ptr = q + b_base + static_cast<ulong>(q_pos) * static_cast<ulong>(row_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    const float* u_ptr = pos_bias_u + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    const float* v_bias_ptr = pos_bias_v + static_cast<ulong>(head) * static_cast<ulong>(head_dim);

    float qu_reg[8];
    float qv_reg[8];
    float acc[8];
    const uint n_iters = (head_dim + 31u) / 32u;
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        float qval = (d < head_dim) ? q_ptr[d] : 0.0f;
        qu_reg[j] = (d < head_dim) ? (qval + u_ptr[d]) : 0.0f;
        qv_reg[j] = (d < head_dim) ? (qval + v_bias_ptr[d]) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = 0.0f;
    float running_sum = 0.0f;

    for (uint k_pos = 0u; k_pos < seq_len; ++k_pos) {
        const ulong kv_off = b_base + static_cast<ulong>(k_pos) * static_cast<ulong>(row_stride)
            + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
        const ulong p_off = static_cast<ulong>(k_pos) * static_cast<ulong>(row_stride)
            + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
        const float* k_ptr = k + kv_off;
        const float* p_ptr = p + p_off;
        float dot_ac = 0.0f;
        float dot_bd = 0.0f;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) {
                dot_ac = fmaf(qu_reg[j], k_ptr[d], dot_ac);
                dot_bd = fmaf(qv_reg[j], p_ptr[d], dot_bd);
            }
        }
        float score = (simd_sum(dot_ac) + simd_sum(dot_bd)) * scale;
        if (has_bias != 0u) score += bias_row[k_pos];

        const float new_max = (k_pos == 0u) ? score : fmaxf(running_max, score);
        const float alpha = (k_pos == 0u) ? 0.0f : __expf(running_max - new_max);
        const float w = __expf(score - new_max);
        running_sum = fmaf(running_sum, alpha, w);
        running_max = new_max;

        const float* v_ptr = v + kv_off;
        for (uint j = 0u; j < n_iters; ++j) {
            uint d = j * 32u + lane;
            if (d < head_dim) acc[j] = fmaf(acc[j], alpha, w * v_ptr[d]);
        }
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    float* out_ptr = out + b_base + static_cast<ulong>(q_pos) * static_cast<ulong>(row_stride)
        + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    for (uint j = 0u; j < n_iters; ++j) {
        uint d = j * 32u + lane;
        if (d < head_dim) out_ptr[d] = acc[j] * inv_sum;
    }
}

TENSA_KERNEL split_qkv_rope_traditional_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* qkv,
    bf16_t* q_out,
    bf16_t* k_out,
    bf16_t* v_out,
    const float* cos_table,
    const float* sin_table,
    uint seq_len,
    uint num_heads,
    uint head_dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint half_d = head_dim >> 1;
    const uint pair = gid.x;
    const uint h_all = gid.y;
    const uint bl = gid.z;
    if (pair >= half_d || h_all >= 3u * num_heads || bl >= threads_per_grid().z) return;

    const ulong src_base = (static_cast<ulong>(bl) * static_cast<ulong>(3u * num_heads) + static_cast<ulong>(h_all)) * static_cast<ulong>(head_dim) + static_cast<ulong>(pair * 2u);
    const bf16_t b0 = __ldg(qkv + src_base);
    const bf16_t b1 = __ldg(qkv + src_base + 1u);

    if (h_all < 2u * num_heads) {
        const uint h = (h_all < num_heads) ? h_all : (h_all - num_heads);
        const uint l = bl % seq_len;
        const ulong t_idx = static_cast<ulong>(l) * static_cast<ulong>(half_d) + static_cast<ulong>(pair);
        const float c = __ldg(cos_table + t_idx);
        const float s = __ldg(sin_table + t_idx);
        const float x0 = bf16_to_f32(b0);
        const float x1 = bf16_to_f32(b1);
        const bf16_t o0 = f32_to_bf16(fmaf(x0, c, -x1 * s));
        const bf16_t o1 = f32_to_bf16(fmaf(x0, s,  x1 * c));
        const ulong dst_base = (static_cast<ulong>(bl) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim) + static_cast<ulong>(pair * 2u);
        bf16_t* dst = (h_all < num_heads) ? q_out : k_out;
        dst[dst_base]      = o0;
        dst[dst_base + 1u] = o1;
    } else {
        const uint h = h_all - 2u * num_heads;
        const ulong dst_base = (static_cast<ulong>(bl) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)) * static_cast<ulong>(head_dim) + static_cast<ulong>(pair * 2u);
        v_out[dst_base]      = b0;
        v_out[dst_base + 1u] = b1;
    }
}

// FP16 LayerNorm with FP32 accumulation and FP32 (weight, bias).
// Grid: (rows, 1, 1) blocks, Block: (128, 1, 1).
TENSA_KERNEL layernorm_f16(
    TENSA_GRID_PARAM,
    const ushort* x,
    const float* weight,
    const float* bias,
    ushort* y,
    uint rows,
    uint cols,
    float eps
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (tgid >= rows) return;

    const ushort* xr = x + static_cast<ulong>(tgid) * static_cast<ulong>(cols);
    ushort* yr = y + static_cast<ulong>(tgid) * static_cast<ulong>(cols);

    float local_sum = 0.0f;
    for (uint c = tid; c < cols; c += 128u) local_sum += f16_to_f32(xr[c]);
    local_sum = simd_sum(local_sum);
    __shared__ float shared_sum[4];
    __shared__ float shared_var[4];
    if (lane == 0u) shared_sum[sgitg] = local_sum;
    __syncthreads();
    const float mean = (shared_sum[0] + shared_sum[1] + shared_sum[2] + shared_sum[3])
        / static_cast<float>(cols);

    float local_var = 0.0f;
    for (uint c = tid; c < cols; c += 128u) {
        float d = f16_to_f32(xr[c]) - mean;
        local_var = fmaf(d, d, local_var);
    }
    local_var = simd_sum(local_var);
    if (lane == 0u) shared_var[sgitg] = local_var;
    __syncthreads();
    const float inv_std = rsqrtf(
        (shared_var[0] + shared_var[1] + shared_var[2] + shared_var[3]) / static_cast<float>(cols) + eps
    );

    for (uint c = tid; c < cols; c += 128u) {
        yr[c] = f32_to_f16(fmaf((f16_to_f32(xr[c]) - mean) * inv_std, weight[c], bias[c]));
    }
}

TENSA_KERNEL dw_conv1d_fsmn_f16(
    TENSA_GRID_PARAM, const ushort* x, const ushort* w, ushort* y,
    uint batch, uint time, uint channels, uint kernel_size, int pad_left, uint add_residual
) {
    itts_audio_detail::dw_conv1d_impl<ushort, true>(x, w, nullptr, y, batch, time, time, channels, kernel_size, 1u, 1u, pad_left, add_residual, thread_position_in_grid());
}

// Elementwise FP16 ops: mode 0=relu, 1=add(a+b), 2=mul(a*b), 3=scale(a*alpha), 4=sigmoid.
TENSA_KERNEL elem_f16(
    TENSA_GRID_PARAM,
    const ushort* a,
    const ushort* b,
    ushort* dst,
    uint count,
    uint mode,
    float alpha
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float av = f16_to_f32(a[gid]);
    float out = av;
    switch (mode) {
        case 0u: out = fmaxf(av, 0.0f); break;
        case 1u: out = av + f16_to_f32(b[gid]); break;
        case 2u: out = av * f16_to_f32(b[gid]); break;
        case 3u: out = av * alpha; break;
        case 4u: out = 1.0f / (1.0f + expf(-av)); break;
        default: break;
    }
    dst[gid] = f32_to_f16(out);
}

// Splits [rows, 2 * dim] FP16 tensor into a[rows, dim] and b[rows, dim].
TENSA_KERNEL split_2_f16(
    TENSA_GRID_PARAM,
    const ushort* src,
    ushort* a,
    ushort* b,
    uint rows,
    uint dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint r = gid.y;
    if (d >= dim || r >= rows) return;
    const ulong dst_idx = static_cast<ulong>(r) * static_cast<ulong>(dim) + static_cast<ulong>(d);
    const ulong src_base = static_cast<ulong>(r) * static_cast<ulong>(dim * 2u) + static_cast<ulong>(d);
    a[dst_idx] = src[src_base];
    b[dst_idx] = src[src_base + dim];
}

// Splits [rows, 3 * dim] FP16 tensor into a, b, c ([rows, dim]).
TENSA_KERNEL split_3_f16(
    TENSA_GRID_PARAM,
    const ushort* src,
    ushort* a,
    ushort* b,
    ushort* c,
    uint rows,
    uint dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint r = gid.y;
    if (d >= dim || r >= rows) return;
    const ulong dst_idx = static_cast<ulong>(r) * static_cast<ulong>(dim) + static_cast<ulong>(d);
    const ulong src_base = static_cast<ulong>(r) * static_cast<ulong>(dim * 3u) + static_cast<ulong>(d);
    a[dst_idx] = src[src_base];
    b[dst_idx] = src[src_base + dim];
    c[dst_idx] = src[src_base + dim * 2u];
}

// 1D im2col (k=3, stride=1, pad=1) on [B, T, C] FP16 -> [B, T, 3 * C] FP16.
TENSA_KERNEL im2col_k3_f16(
    TENSA_GRID_PARAM,
    const ushort* x,
    ushort* dst,
    uint batch,
    uint time,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= channels || t >= time || b >= batch) return;
    const ushort* xb = x + static_cast<ulong>(b) * static_cast<ulong>(time) * static_cast<ulong>(channels);
    const ulong row_base = (static_cast<ulong>(b) * static_cast<ulong>(time) + static_cast<ulong>(t))
        * static_cast<ulong>(channels * 3u);
    dst[row_base + c] = (t > 0u)
        ? xb[static_cast<ulong>(t - 1u) * static_cast<ulong>(channels) + static_cast<ulong>(c)]
        : 0u;
    dst[row_base + channels + c] =
        xb[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)];
    dst[row_base + channels * 2u + c] = (t + 1u < time)
        ? xb[static_cast<ulong>(t + 1u) * static_cast<ulong>(channels) + static_cast<ulong>(c)]
        : 0u;
}
