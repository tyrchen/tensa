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

}  // namespace itts_audio_detail

// Depthwise 1D convolution (groups == channels) with inline zero-padding.
// Grid: (C, T_out, B).
TENSA_KERNEL dw_conv1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint batch,
    uint t_in,
    uint t_out,
    uint channels,
    uint kernel_size,
    uint stride,
    uint dilation,
    int pad_left,
    uint has_bias
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint to = gid.y;
    const uint b = gid.z;
    if (c >= channels || to >= t_out || b >= batch) return;

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_in) * static_cast<ulong>(channels);
    const float* w_c = w + static_cast<ulong>(c) * static_cast<ulong>(kernel_size);
    float acc = (has_bias != 0u) ? bias[c] : 0.0f;

    for (uint k = 0u; k < kernel_size; ++k) {
        int ti = static_cast<int>(to * stride + k * dilation) - pad_left;
        if (ti >= 0 && static_cast<uint>(ti) < t_in) {
            acc = fmaf(xb[static_cast<ulong>(ti) * static_cast<ulong>(channels) + static_cast<ulong>(c)], w_c[k], acc);
        }
    }
    y[(static_cast<ulong>(b) * static_cast<ulong>(t_out) + static_cast<ulong>(to)) * static_cast<ulong>(channels)
        + static_cast<ulong>(c)] = acc;
}

// General 1D im2col for channel-last [B, T_in, C_in] -> [B * T_out, K * C_in].
// Grid: (K * C_in, T_out, B).
TENSA_KERNEL im2col_1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* col,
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
    const uint c = kc - k * c_in;
    const int ti = static_cast<int>(to * stride + k * dilation) - pad_left;
    float val = 0.0f;
    if (ti >= 0 && static_cast<uint>(ti) < t_in) {
        val = x[(static_cast<ulong>(b) * static_cast<ulong>(t_in) + static_cast<ulong>(ti))
            * static_cast<ulong>(c_in) + static_cast<ulong>(c)];
    }
    col[(static_cast<ulong>(b) * static_cast<ulong>(t_out) + static_cast<ulong>(to))
        * static_cast<ulong>(total_kc) + static_cast<ulong>(kc)] = val;
}

// General dense or grouped 1D convolution in channel-last layout with inline zero-padding.
// Grid: (ceil(C_out / 4), T_out, B) blocks, Block: (128, 1, 1).
TENSA_KERNEL conv1d_general_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint batch,
    uint t_in,
    uint t_out,
    uint c_in,
    uint c_out,
    uint kernel_size,
    uint stride,
    uint dilation,
    int pad_left,
    uint groups,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint co = tgid.x * 4u + sgitg;
    const uint to = tgid.y;
    const uint b = tgid.z;
    if (co >= c_out || to >= t_out || b >= batch) return;

    const uint c_in_g = c_in / groups;
    const uint c_out_g = c_out / groups;
    const uint g = co / c_out_g;
    const uint ci_base = g * c_in_g;

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_in) * static_cast<ulong>(c_in);
    const float* w_co = w + static_cast<ulong>(co) * static_cast<ulong>(kernel_size) * static_cast<ulong>(c_in_g);
    float acc = 0.0f;

    for (uint k = 0u; k < kernel_size; ++k) {
        int ti = static_cast<int>(to * stride + k * dilation) - pad_left;
        if (ti < 0 || static_cast<uint>(ti) >= t_in) continue;
        const float* x_ti = xb + static_cast<ulong>(ti) * static_cast<ulong>(c_in) + static_cast<ulong>(ci_base);
        const float* w_k = w_co + static_cast<ulong>(k) * static_cast<ulong>(c_in_g);

        const bool vec_aligned = ((c_in_g & 3u) == 0u)
            && ((reinterpret_cast<size_t>(x_ti) & 15u) == 0u)
            && ((reinterpret_cast<size_t>(w_k) & 15u) == 0u);
        if (vec_aligned) {
            const uint c4 = c_in_g >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(x_ti);
            const float4* w4 = reinterpret_cast<const float4*>(w_k);
            for (uint i = lane; i < c4; i += 32u) {
                acc += tensa_dot4(__ldg(x4 + i), __ldg(w4 + i));
            }
        } else {
            for (uint ci = lane; ci < c_in_g; ci += 32u) {
                acc = fmaf(__ldg(x_ti + ci), __ldg(w_k + ci), acc);
            }
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += bias[co];
        y[(static_cast<ulong>(b) * static_cast<ulong>(t_out) + static_cast<ulong>(to))
            * static_cast<ulong>(c_out) + static_cast<ulong>(co)] = acc;
    }
}

// 1D transposed convolution with integrated [left_skip .. left_skip + t_out_len) slicing.
// Grid: (ceil(C_out / 4), T_out, B) blocks, Block: (128, 1, 1).
TENSA_KERNEL conv_transpose1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint batch,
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
    const uint b = tgid.z;
    if (co >= c_out || out_idx >= t_out_len || b >= batch) return;

    const uint t_raw = left_skip + out_idx;
    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_in) * static_cast<ulong>(c_in);
    const float* w_co = w + static_cast<ulong>(co) * static_cast<ulong>(kernel_size) * static_cast<ulong>(c_in);
    float acc = 0.0f;

    const uint k_start = t_raw % stride;
    for (uint k = k_start; k < kernel_size; k += stride) {
        if (t_raw < k) continue;
        const uint ti = (t_raw - k) / stride;
        if (ti >= t_in) continue;
        const float* x_ti = xb + static_cast<ulong>(ti) * static_cast<ulong>(c_in);
        const float* w_k = w_co + static_cast<ulong>(k) * static_cast<ulong>(c_in);

        const bool vec_aligned = ((c_in & 3u) == 0u)
            && ((reinterpret_cast<size_t>(x_ti) & 15u) == 0u)
            && ((reinterpret_cast<size_t>(w_k) & 15u) == 0u);
        if (vec_aligned) {
            const uint c4 = c_in >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(x_ti);
            const float4* w4 = reinterpret_cast<const float4*>(w_k);
            for (uint i = lane; i < c4; i += 32u) {
                acc += tensa_dot4(__ldg(x4 + i), __ldg(w4 + i));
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
        y[(static_cast<ulong>(b) * static_cast<ulong>(t_out_len) + static_cast<ulong>(out_idx))
            * static_cast<ulong>(c_out) + static_cast<ulong>(co)] = acc;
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

// Implicit-GEMM tiled dense 1D convolution (groups == 1): 64x64x16 exact IEEE FP32
// (8x4 outputs/thread, 64x weight reuse across time steps, 100% active warp lanes).
// Grid: (ceil(C_out / 64), ceil(T_out / 64), B) blocks, Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) conv1d_tiled_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint batch,
    uint t_in,
    uint t_out,
    uint c_in,
    uint c_out,
    uint kernel_size,
    uint stride,
    uint dilation,
    int pad_left,
    uint has_bias
) {
    constexpr uint BT = 64u;
    constexpr uint BC = 64u;
    constexpr uint BK = 16u;
    constexpr uint STRIDE = 68u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint co0 = tgid.x * BC;
    const uint t0 = tgid.y * BT;
    const uint b = tgid.z;
    if (co0 >= c_out || t0 >= t_out || b >= batch) return;

    const uint tid = thread_index_in_threadgroup();
    const uint ty = tid >> 4;       // 0..7 -> time steps ty*8 .. ty*8+7
    const uint tx = tid & 15u;      // 0..15 -> output channels tx*4 .. tx*4+3

    __shared__ float sX[BK * STRIDE];
    __shared__ float sW[BK * STRIDE];

    float4 acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = make_float4(0.f, 0.f, 0.f, 0.f);

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_in) * static_cast<ulong>(c_in);
    const uint r_load = tid >> 2;        // 0..31
    const uint c_load = (tid & 3u) << 2; // 0, 4, 8, 12
    const uint to0 = t0 + r_load;
    const uint to1 = t0 + r_load + 32u;
    const uint co_r0 = co0 + r_load;
    const uint co_r1 = co0 + r_load + 32u;
    const bool x_vec = ((c_in & 3u) == 0u) && ((reinterpret_cast<size_t>(xb) & 15u) == 0u);
    const bool w_vec = ((c_in & 3u) == 0u) && ((reinterpret_cast<size_t>(w) & 15u) == 0u);

    for (uint k = 0u; k < kernel_size; ++k) {
        const int ti0 = static_cast<int>(to0 * stride + k * dilation) - pad_left;
        const int ti1 = static_cast<int>(to1 * stride + k * dilation) - pad_left;
        const bool v_x0 = (to0 < t_out) && (ti0 >= 0) && (static_cast<uint>(ti0) < t_in);
        const bool v_x1 = (to1 < t_out) && (ti1 >= 0) && (static_cast<uint>(ti1) < t_in);
        const float* xp0 = v_x0 ? (xb + static_cast<ulong>(ti0) * static_cast<ulong>(c_in)) : nullptr;
        const float* xp1 = v_x1 ? (xb + static_cast<ulong>(ti1) * static_cast<ulong>(c_in)) : nullptr;
        const float* wp0 = (co_r0 < c_out)
            ? (w + (static_cast<ulong>(co_r0) * static_cast<ulong>(kernel_size) + k) * static_cast<ulong>(c_in))
            : nullptr;
        const float* wp1 = (co_r1 < c_out)
            ? (w + (static_cast<ulong>(co_r1) * static_cast<ulong>(kernel_size) + k) * static_cast<ulong>(c_in))
            : nullptr;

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
                    (ci + 3u < c_in) ? __ldg(ptr + ci + 3u) : 0.f
                );
            };

            const float4 x0 = load4(xp0, x_vec);
            const float4 x1 = load4(xp1, x_vec);
            const float4 w0 = load4(wp0, w_vec);
            const float4 w1 = load4(wp1, w_vec);

            sX[(c_load + 0u) * STRIDE + r_load]       = x0.x;
            sX[(c_load + 1u) * STRIDE + r_load]       = x0.y;
            sX[(c_load + 2u) * STRIDE + r_load]       = x0.z;
            sX[(c_load + 3u) * STRIDE + r_load]       = x0.w;
            sX[(c_load + 0u) * STRIDE + r_load + 32u] = x1.x;
            sX[(c_load + 1u) * STRIDE + r_load + 32u] = x1.y;
            sX[(c_load + 2u) * STRIDE + r_load + 32u] = x1.z;
            sX[(c_load + 3u) * STRIDE + r_load + 32u] = x1.w;

            sW[(c_load + 0u) * STRIDE + r_load]       = w0.x;
            sW[(c_load + 1u) * STRIDE + r_load]       = w0.y;
            sW[(c_load + 2u) * STRIDE + r_load]       = w0.z;
            sW[(c_load + 3u) * STRIDE + r_load]       = w0.w;
            sW[(c_load + 0u) * STRIDE + r_load + 32u] = w1.x;
            sW[(c_load + 1u) * STRIDE + r_load + 32u] = w1.y;
            sW[(c_load + 2u) * STRIDE + r_load + 32u] = w1.z;
            sW[(c_load + 3u) * STRIDE + r_load + 32u] = w1.w;
            __syncthreads();

#pragma unroll
            for (uint kk = 0u; kk < BK; ++kk) {
                const float4 a_lo = *reinterpret_cast<const float4*>(sX + kk * STRIDE + ty * 8u);
                const float4 a_hi = *reinterpret_cast<const float4*>(sX + kk * STRIDE + ty * 8u + 4u);
                const float4 bv   = *reinterpret_cast<const float4*>(sW + kk * STRIDE + tx * 4u);
                acc[0].x = fmaf(a_lo.x, bv.x, acc[0].x); acc[0].y = fmaf(a_lo.x, bv.y, acc[0].y);
                acc[0].z = fmaf(a_lo.x, bv.z, acc[0].z); acc[0].w = fmaf(a_lo.x, bv.w, acc[0].w);
                acc[1].x = fmaf(a_lo.y, bv.x, acc[1].x); acc[1].y = fmaf(a_lo.y, bv.y, acc[1].y);
                acc[1].z = fmaf(a_lo.y, bv.z, acc[1].z); acc[1].w = fmaf(a_lo.y, bv.w, acc[1].w);
                acc[2].x = fmaf(a_lo.z, bv.x, acc[2].x); acc[2].y = fmaf(a_lo.z, bv.y, acc[2].y);
                acc[2].z = fmaf(a_lo.z, bv.z, acc[2].z); acc[2].w = fmaf(a_lo.z, bv.w, acc[2].w);
                acc[3].x = fmaf(a_lo.w, bv.x, acc[3].x); acc[3].y = fmaf(a_lo.w, bv.y, acc[3].y);
                acc[3].z = fmaf(a_lo.w, bv.z, acc[3].z); acc[3].w = fmaf(a_lo.w, bv.w, acc[3].w);
                acc[4].x = fmaf(a_hi.x, bv.x, acc[4].x); acc[4].y = fmaf(a_hi.x, bv.y, acc[4].y);
                acc[4].z = fmaf(a_hi.x, bv.z, acc[4].z); acc[4].w = fmaf(a_hi.x, bv.w, acc[4].w);
                acc[5].x = fmaf(a_hi.y, bv.x, acc[5].x); acc[5].y = fmaf(a_hi.y, bv.y, acc[5].y);
                acc[5].z = fmaf(a_hi.y, bv.z, acc[5].z); acc[5].w = fmaf(a_hi.y, bv.w, acc[5].w);
                acc[6].x = fmaf(a_hi.z, bv.x, acc[6].x); acc[6].y = fmaf(a_hi.z, bv.y, acc[6].y);
                acc[6].z = fmaf(a_hi.z, bv.z, acc[6].z); acc[6].w = fmaf(a_hi.z, bv.w, acc[6].w);
                acc[7].x = fmaf(a_hi.w, bv.x, acc[7].x); acc[7].y = fmaf(a_hi.w, bv.y, acc[7].y);
                acc[7].z = fmaf(a_hi.w, bv.z, acc[7].z); acc[7].w = fmaf(a_hi.w, bv.w, acc[7].w);
            }
            __syncthreads();
        }
    }

    const uint co_base = co0 + tx * 4u;
    const bool full_c = (co_base + 3u < c_out);
    const bool vec_out = full_c && ((c_out & 3u) == 0u) && ((reinterpret_cast<size_t>(y) & 15u) == 0u);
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
        const uint to = t0 + ty * 8u + dr;
        if (to >= t_out) continue;
        float4 v = acc[dr];
        if (has_bias != 0u) { v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w; }
        float* dst = yb + static_cast<ulong>(to) * static_cast<ulong>(c_out) + co_base;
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

// Phase-grouped implicit-GEMM tiled 1D transposed convolution: 64x64x16 exact IEEE FP32.
// Grid: (ceil(C_out / 64), ceil(ceil(T_out / stride) / 64), B * stride), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) conv_transpose1d_tiled_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint batch,
    uint t_in,
    uint t_out_len,
    uint left_skip,
    uint c_in,
    uint c_out,
    uint kernel_size,
    uint stride,
    uint has_bias
) {
    constexpr uint BT = 64u;
    constexpr uint BC = 64u;
    constexpr uint BK = 16u;
    constexpr uint STRIDE = 68u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint co0 = tgid.x * BC;
    const uint p0 = tgid.y * BT;
    const uint b = tgid.z / stride;
    const uint phase = tgid.z - b * stride;
    if (co0 >= c_out || b >= batch) return;

    const uint rem = left_skip % stride;
    const uint first_out = (phase >= rem) ? (phase - rem) : (phase + stride - rem);
    if (first_out + p0 * stride >= t_out_len) return;

    const uint tid = thread_index_in_threadgroup();
    const uint ty = tid >> 4;
    const uint tx = tid & 15u;

    __shared__ float sX[BK * STRIDE];
    __shared__ float sW[BK * STRIDE];

    float4 acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = make_float4(0.f, 0.f, 0.f, 0.f);

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_in) * static_cast<ulong>(c_in);
    const uint r_load = tid >> 2;
    const uint c_load = (tid & 3u) << 2;
    const uint out0 = first_out + (p0 + r_load) * stride;
    const uint out1 = first_out + (p0 + r_load + 32u) * stride;
    const uint co_r0 = co0 + r_load;
    const uint co_r1 = co0 + r_load + 32u;
    const bool x_vec = ((c_in & 3u) == 0u) && ((reinterpret_cast<size_t>(xb) & 15u) == 0u);
    const bool w_vec = ((c_in & 3u) == 0u) && ((reinterpret_cast<size_t>(w) & 15u) == 0u);

    for (uint k = phase; k < kernel_size; k += stride) {
        const uint tr0 = left_skip + out0;
        const uint tr1 = left_skip + out1;
        const bool v_x0 = (out0 < t_out_len) && (tr0 >= k) && (((tr0 - k) / stride) < t_in);
        const bool v_x1 = (out1 < t_out_len) && (tr1 >= k) && (((tr1 - k) / stride) < t_in);
        const float* xp0 = v_x0 ? (xb + static_cast<ulong>((tr0 - k) / stride) * static_cast<ulong>(c_in)) : nullptr;
        const float* xp1 = v_x1 ? (xb + static_cast<ulong>((tr1 - k) / stride) * static_cast<ulong>(c_in)) : nullptr;
        const float* wp0 = (co_r0 < c_out)
            ? (w + (static_cast<ulong>(co_r0) * static_cast<ulong>(kernel_size) + k) * static_cast<ulong>(c_in))
            : nullptr;
        const float* wp1 = (co_r1 < c_out)
            ? (w + (static_cast<ulong>(co_r1) * static_cast<ulong>(kernel_size) + k) * static_cast<ulong>(c_in))
            : nullptr;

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
                    (ci + 3u < c_in) ? __ldg(ptr + ci + 3u) : 0.f
                );
            };

            const float4 x0 = load4(xp0, x_vec);
            const float4 x1 = load4(xp1, x_vec);
            const float4 w0 = load4(wp0, w_vec);
            const float4 w1 = load4(wp1, w_vec);

            sX[(c_load + 0u) * STRIDE + r_load]       = x0.x;
            sX[(c_load + 1u) * STRIDE + r_load]       = x0.y;
            sX[(c_load + 2u) * STRIDE + r_load]       = x0.z;
            sX[(c_load + 3u) * STRIDE + r_load]       = x0.w;
            sX[(c_load + 0u) * STRIDE + r_load + 32u] = x1.x;
            sX[(c_load + 1u) * STRIDE + r_load + 32u] = x1.y;
            sX[(c_load + 2u) * STRIDE + r_load + 32u] = x1.z;
            sX[(c_load + 3u) * STRIDE + r_load + 32u] = x1.w;

            sW[(c_load + 0u) * STRIDE + r_load]       = w0.x;
            sW[(c_load + 1u) * STRIDE + r_load]       = w0.y;
            sW[(c_load + 2u) * STRIDE + r_load]       = w0.z;
            sW[(c_load + 3u) * STRIDE + r_load]       = w0.w;
            sW[(c_load + 0u) * STRIDE + r_load + 32u] = w1.x;
            sW[(c_load + 1u) * STRIDE + r_load + 32u] = w1.y;
            sW[(c_load + 2u) * STRIDE + r_load + 32u] = w1.z;
            sW[(c_load + 3u) * STRIDE + r_load + 32u] = w1.w;
            __syncthreads();

#pragma unroll
            for (uint kk = 0u; kk < BK; ++kk) {
                const float4 a_lo = *reinterpret_cast<const float4*>(sX + kk * STRIDE + ty * 8u);
                const float4 a_hi = *reinterpret_cast<const float4*>(sX + kk * STRIDE + ty * 8u + 4u);
                const float4 bv   = *reinterpret_cast<const float4*>(sW + kk * STRIDE + tx * 4u);
                acc[0].x = fmaf(a_lo.x, bv.x, acc[0].x); acc[0].y = fmaf(a_lo.x, bv.y, acc[0].y);
                acc[0].z = fmaf(a_lo.x, bv.z, acc[0].z); acc[0].w = fmaf(a_lo.x, bv.w, acc[0].w);
                acc[1].x = fmaf(a_lo.y, bv.x, acc[1].x); acc[1].y = fmaf(a_lo.y, bv.y, acc[1].y);
                acc[1].z = fmaf(a_lo.y, bv.z, acc[1].z); acc[1].w = fmaf(a_lo.y, bv.w, acc[1].w);
                acc[2].x = fmaf(a_lo.z, bv.x, acc[2].x); acc[2].y = fmaf(a_lo.z, bv.y, acc[2].y);
                acc[2].z = fmaf(a_lo.z, bv.z, acc[2].z); acc[2].w = fmaf(a_lo.z, bv.w, acc[2].w);
                acc[3].x = fmaf(a_lo.w, bv.x, acc[3].x); acc[3].y = fmaf(a_lo.w, bv.y, acc[3].y);
                acc[3].z = fmaf(a_lo.w, bv.z, acc[3].z); acc[3].w = fmaf(a_lo.w, bv.w, acc[3].w);
                acc[4].x = fmaf(a_hi.x, bv.x, acc[4].x); acc[4].y = fmaf(a_hi.x, bv.y, acc[4].y);
                acc[4].z = fmaf(a_hi.x, bv.z, acc[4].z); acc[4].w = fmaf(a_hi.x, bv.w, acc[4].w);
                acc[5].x = fmaf(a_hi.y, bv.x, acc[5].x); acc[5].y = fmaf(a_hi.y, bv.y, acc[5].y);
                acc[5].z = fmaf(a_hi.y, bv.z, acc[5].z); acc[5].w = fmaf(a_hi.y, bv.w, acc[5].w);
                acc[6].x = fmaf(a_hi.z, bv.x, acc[6].x); acc[6].y = fmaf(a_hi.z, bv.y, acc[6].y);
                acc[6].z = fmaf(a_hi.z, bv.z, acc[6].z); acc[6].w = fmaf(a_hi.z, bv.w, acc[6].w);
                acc[7].x = fmaf(a_hi.w, bv.x, acc[7].x); acc[7].y = fmaf(a_hi.w, bv.y, acc[7].y);
                acc[7].z = fmaf(a_hi.w, bv.z, acc[7].z); acc[7].w = fmaf(a_hi.w, bv.w, acc[7].w);
            }
            __syncthreads();
        }
    }

    const uint co_base = co0 + tx * 4u;
    const bool full_c = (co_base + 3u < c_out);
    const bool vec_out = full_c && ((c_out & 3u) == 0u) && ((reinterpret_cast<size_t>(y) & 15u) == 0u);
    float4 bv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (has_bias != 0u) {
        bv.x = (co_base + 0u < c_out) ? __ldg(bias + co_base + 0u) : 0.f;
        bv.y = (co_base + 1u < c_out) ? __ldg(bias + co_base + 1u) : 0.f;
        bv.z = (co_base + 2u < c_out) ? __ldg(bias + co_base + 2u) : 0.f;
        bv.w = (co_base + 3u < c_out) ? __ldg(bias + co_base + 3u) : 0.f;
    }

    float* yb = y + static_cast<ulong>(b) * static_cast<ulong>(t_out_len) * static_cast<ulong>(c_out);
#pragma unroll
    for (uint dr = 0u; dr < 8u; ++dr) {
        const uint out_idx = first_out + (p0 + ty * 8u + dr) * stride;
        if (out_idx >= t_out_len) continue;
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
