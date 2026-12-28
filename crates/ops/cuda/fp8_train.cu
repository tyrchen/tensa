// GPU-first Mixed FP8 Training Kernels (`F8E4M3` / `F8E5M2`, `clade:DES-545` §2.3 #5,
// `clade:PLAN-125` PR-6.2):
// - Fused per-tensor quantization + warp-reduced atomicMax amax (F32 & BF16 -> E4M3 / E5M2)
// - Fused 32x33 bank-conflict-free tiled transpose + FP8 quantization + amax
// - Dequantization (E4M3 / E5M2 -> F32 / BF16)
// - Zero-D2H device-side TransformerEngine delayed scaling update + NaN/Inf strike tracker

#include "common.cuh"

struct Fp8QuantParams {
    uint count;
    uint format; // 0 = E4M3, 1 = E5M2
    uint _pad0;
    uint _pad1;
};

struct Fp8TransposeQuantParams {
    uint rows;
    uint cols;
    uint format; // 0 = E4M3, 1 = E5M2
    uint _pad0;
};

struct Fp8DelayedUpdateParams {
    float fp8_max;
    int margin;
    uint history_len;
    uint max_nan_strikes;
};

static __device__ __forceinline__ uint fp8t_abs_order_bits(float v) {
    uint u = __float_as_uint(v) & 0x7FFFFFFFu;
    // Canonicalize any NaN to quiet NaN (0x7FC00000 > +Inf > all finite values).
    return (u > 0x7F800000u) ? 0x7FC00000u : u;
}

static __device__ __forceinline__ uchar fp8t_f32_to_e4m3(float val) {
    uint u = __float_as_uint(val);
    uint sign = (u >> 24) & 0x80u;
    uint abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return static_cast<uchar>(sign | 0x7Fu);
    }
    float a = fabsf(val);
    if (a >= 448.0f) {
        return static_cast<uchar>(sign | 0x7Eu);
    }
    if (a < 0.001953125f) {
        // Subnormal: step = 2^-9, round to nearest even.
        float q = rintf(a * 512.0f);
        uint m = static_cast<uint>(q);
        if (m >= 8u) {
            return static_cast<uchar>(sign | 0x08u);
        }
        return static_cast<uchar>(sign | (m & 0x07u));
    }
    int exp = static_cast<int>((abs_u >> 23) & 0xFFu) - 127;
    int e_biased = exp + 7;
    if (e_biased <= 0) {
        float q = rintf(a * 512.0f);
        uint m = static_cast<uint>(q);
        if (m >= 8u) {
            return static_cast<uchar>(sign | 0x08u);
        }
        return static_cast<uchar>(sign | (m & 0x07u));
    }
    uint mant = abs_u & 0x007FFFFFu;
    uint rem = mant & 0x000FFFFFu;
    uint m3 = mant >> 20;
    if (rem > 0x00080000u || (rem == 0x00080000u && (m3 & 1u) != 0u)) {
        m3 += 1u;
        if (m3 == 8u) {
            m3 = 0u;
            e_biased += 1;
        }
    }
    if (e_biased >= 15 && m3 >= 7u) {
        return static_cast<uchar>(sign | 0x7Eu);
    }
    if (e_biased > 15) {
        return static_cast<uchar>(sign | 0x7Eu);
    }
    return static_cast<uchar>(sign | (static_cast<uint>(e_biased) << 3) | (m3 & 0x07u));
}

static __device__ __forceinline__ uchar fp8t_f32_to_e5m2_sat(float val) {
    uint u = __float_as_uint(val);
    uint sign = (u >> 24) & 0x80u;
    uint abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return static_cast<uchar>(sign | 0x7Fu);
    }
    float a = fabsf(val);
    if (a >= 57344.0f) {
        // Saturate finite/Inf overflow to max finite E5M2 (0x7B = 57344.0).
        return static_cast<uchar>(sign | 0x7Bu);
    }
    if (a < 6.103515625e-5f) {
        // Subnormal: step = 2^-16.
        float q = rintf(a * 65536.0f);
        uint m = static_cast<uint>(q);
        if (m >= 4u) {
            return static_cast<uchar>(sign | 0x04u);
        }
        return static_cast<uchar>(sign | (m & 0x03u));
    }
    int exp = static_cast<int>((abs_u >> 23) & 0xFFu) - 127;
    int e_biased = exp + 15;
    if (e_biased <= 0) {
        float q = rintf(a * 65536.0f);
        uint m = static_cast<uint>(q);
        if (m >= 4u) {
            return static_cast<uchar>(sign | 0x04u);
        }
        return static_cast<uchar>(sign | (m & 0x03u));
    }
    uint mant = abs_u & 0x007FFFFFu;
    uint rem = mant & 0x001FFFFFu;
    uint m2 = mant >> 21;
    if (rem > 0x00100000u || (rem == 0x00100000u && (m2 & 1u) != 0u)) {
        m2 += 1u;
        if (m2 == 4u) {
            m2 = 0u;
            e_biased += 1;
        }
    }
    if (e_biased >= 31) {
        return static_cast<uchar>(sign | 0x7Bu);
    }
    return static_cast<uchar>(sign | (static_cast<uint>(e_biased) << 2) | (m2 & 0x03u));
}

static __device__ __forceinline__ float fp8t_e4m3_to_f32(uchar bits) {
    uint sign = static_cast<uint>(bits & 0x80u) << 24;
    uint exp = (bits >> 3) & 0x0Fu;
    uint mant = bits & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return __uint_as_float(sign | 0x7FC00000u);
    }
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = static_cast<float>(mant) * 0.001953125f; // 2^-9
        return (sign != 0u) ? -v : v;
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

static __device__ __forceinline__ float fp8t_e5m2_to_f32(uchar bits) {
    uint sign = static_cast<uint>(bits & 0x80u) << 24;
    uint exp = (bits >> 2) & 0x1Fu;
    uint mant = bits & 0x03u;
    if (exp == 0x1Fu) {
        if (mant == 0u) return __uint_as_float(sign | 0x7F800000u);
        return __uint_as_float(sign | 0x7FC00000u | (mant << 21));
    }
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = static_cast<float>(mant) * 1.52587890625e-5f; // 2^-16
        return (sign != 0u) ? -v : v;
    }
    return __uint_as_float(sign | ((exp + 112u) << 23) | (mant << 21));
}

static __device__ __forceinline__ uchar fp8t_quant(float scaled, uint format) {
    return (format == 0u) ? fp8t_f32_to_e4m3(scaled) : fp8t_f32_to_e5m2_sat(scaled);
}

static __device__ __forceinline__ float fp8t_dequant(uchar bits, uint format) {
    return (format == 0u) ? fp8t_e4m3_to_f32(bits) : fp8t_e5m2_to_f32(bits);
}

static __device__ __forceinline__ uint fp8t_warp_max_u32(uint v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint other = __shfl_down_sync(TENSA_FULL_MASK, v, off);
        if (other > v) v = other;
    }
    return v;
}

// Fused FP32 -> FP8 (E4M3 or E5M2) quantization + device atomicMax amax reduction.
TENSA_KERNEL_BOUNDS(256, 4) fp8_quant_amax_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ src,
    uchar* __restrict__ dst,
    const float* __restrict__ scale_ptr,
    uint* __restrict__ amax_bits_out,
    const Fp8QuantParams p
) {
    const float scale = scale_ptr[0];
    const uint tid = thread_index_in_threadgroup();
    const uint bid = threadgroup_position_in_grid().x;
    const uint stride = gridDim.x * blockDim.x;
    uint local_max = 0u;

    for (uint i = bid * blockDim.x + tid; i < p.count; i += stride) {
        float x = src[i];
        uint ab = fp8t_abs_order_bits(x);
        if (ab > local_max) local_max = ab;
        dst[i] = fp8t_quant(x * scale, p.format);
    }

    uint wmax = fp8t_warp_max_u32(local_max);
    __shared__ uint smem[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) smem[sg] = wmax;
    __syncthreads();
    if (sg == 0u) {
        uint v = (lane < 8u) ? smem[lane] : 0u;
        uint bmax = fp8t_warp_max_u32(v);
        if (lane == 0u && bmax > 0u) {
            atomicMax(amax_bits_out, bmax);
        }
    }
}

// Fused BF16 -> FP8 (E4M3 or E5M2) quantization + device atomicMax amax reduction.
TENSA_KERNEL_BOUNDS(256, 4) fp8_quant_amax_bf16(
    TENSA_GRID_PARAM,
    const ushort* __restrict__ src,
    uchar* __restrict__ dst,
    const float* __restrict__ scale_ptr,
    uint* __restrict__ amax_bits_out,
    const Fp8QuantParams p
) {
    const float scale = scale_ptr[0];
    const uint tid = thread_index_in_threadgroup();
    const uint bid = threadgroup_position_in_grid().x;
    const uint stride = gridDim.x * blockDim.x;
    uint local_max = 0u;

    for (uint i = bid * blockDim.x + tid; i < p.count; i += stride) {
        float x = bf16_to_f32(src[i]);
        uint ab = fp8t_abs_order_bits(x);
        if (ab > local_max) local_max = ab;
        dst[i] = fp8t_quant(x * scale, p.format);
    }

    uint wmax = fp8t_warp_max_u32(local_max);
    __shared__ uint smem[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) smem[sg] = wmax;
    __syncthreads();
    if (sg == 0u) {
        uint v = (lane < 8u) ? smem[lane] : 0u;
        uint bmax = fp8t_warp_max_u32(v);
        if (lane == 0u && bmax > 0u) {
            atomicMax(amax_bits_out, bmax);
        }
    }
}

// Fused 32x33 bank-conflict-free tiled transpose + FP8 quantization + amax (FP32 input).
// Input: `src[rows, cols]` -> Output: `dst_t[cols, rows]`.
TENSA_KERNEL_BOUNDS(256, 2) fp8_quant_transpose_amax_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ src,
    uchar* __restrict__ dst_t,
    const float* __restrict__ scale_ptr,
    uint* __restrict__ amax_bits_out,
    const Fp8TransposeQuantParams p
) {
    __shared__ uchar tile[32][33];
    __shared__ uint smem_max[8];

    const float scale = scale_ptr[0];
    const uint tid = thread_index_in_threadgroup();
    const uint lx = tid & 31u;
    const uint ly = tid >> 5; // 0..7
    const uint tile_col = threadgroup_position_in_grid().x * 32u;
    const uint tile_row = threadgroup_position_in_grid().y * 32u;
    uint local_max = 0u;

    const uint c_in = tile_col + lx;
    for (uint dy = 0u; dy < 32u; dy += 8u) {
        uint r_in = tile_row + ly + dy;
        uchar q = 0u;
        if (r_in < p.rows && c_in < p.cols) {
            float x = src[static_cast<unsigned long long>(r_in) * p.cols + c_in];
            uint ab = fp8t_abs_order_bits(x);
            if (ab > local_max) local_max = ab;
            q = fp8t_quant(x * scale, p.format);
        }
        tile[ly + dy][lx] = q;
    }
    __syncthreads();

    const uint r_out_base = tile_col;
    const uint c_out = tile_row + lx;
    for (uint dy = 0u; dy < 32u; dy += 8u) {
        uint r_out = r_out_base + ly + dy;
        if (r_out < p.cols && c_out < p.rows) {
            dst_t[static_cast<unsigned long long>(r_out) * p.rows + c_out] = tile[lx][ly + dy];
        }
    }

    uint wmax = fp8t_warp_max_u32(local_max);
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) smem_max[sg] = wmax;
    __syncthreads();
    if (sg == 0u) {
        uint v = (lane < 8u) ? smem_max[lane] : 0u;
        uint bmax = fp8t_warp_max_u32(v);
        if (lane == 0u && bmax > 0u) {
            atomicMax(amax_bits_out, bmax);
        }
    }
}

// Fused 32x33 bank-conflict-free tiled transpose + FP8 quantization + amax (BF16 input).
TENSA_KERNEL_BOUNDS(256, 2) fp8_quant_transpose_amax_bf16(
    TENSA_GRID_PARAM,
    const ushort* __restrict__ src,
    uchar* __restrict__ dst_t,
    const float* __restrict__ scale_ptr,
    uint* __restrict__ amax_bits_out,
    const Fp8TransposeQuantParams p
) {
    __shared__ uchar tile[32][33];
    __shared__ uint smem_max[8];

    const float scale = scale_ptr[0];
    const uint tid = thread_index_in_threadgroup();
    const uint lx = tid & 31u;
    const uint ly = tid >> 5;
    const uint tile_col = threadgroup_position_in_grid().x * 32u;
    const uint tile_row = threadgroup_position_in_grid().y * 32u;
    uint local_max = 0u;

    const uint c_in = tile_col + lx;
    for (uint dy = 0u; dy < 32u; dy += 8u) {
        uint r_in = tile_row + ly + dy;
        uchar q = 0u;
        if (r_in < p.rows && c_in < p.cols) {
            float x = bf16_to_f32(src[static_cast<unsigned long long>(r_in) * p.cols + c_in]);
            uint ab = fp8t_abs_order_bits(x);
            if (ab > local_max) local_max = ab;
            q = fp8t_quant(x * scale, p.format);
        }
        tile[ly + dy][lx] = q;
    }
    __syncthreads();

    const uint r_out_base = tile_col;
    const uint c_out = tile_row + lx;
    for (uint dy = 0u; dy < 32u; dy += 8u) {
        uint r_out = r_out_base + ly + dy;
        if (r_out < p.cols && c_out < p.rows) {
            dst_t[static_cast<unsigned long long>(r_out) * p.rows + c_out] = tile[lx][ly + dy];
        }
    }

    uint wmax = fp8t_warp_max_u32(local_max);
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) smem_max[sg] = wmax;
    __syncthreads();
    if (sg == 0u) {
        uint v = (lane < 8u) ? smem_max[lane] : 0u;
        uint bmax = fp8t_warp_max_u32(v);
        if (lane == 0u && bmax > 0u) {
            atomicMax(amax_bits_out, bmax);
        }
    }
}

// Dequantizes FP8 (E4M3/E5M2) -> FP32 applying device `inv_scale[0]`.
TENSA_KERNEL_BOUNDS(256, 4) fp8_dequant_to_f32(
    TENSA_GRID_PARAM,
    const uchar* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ inv_scale_ptr,
    const Fp8QuantParams p
) {
    const uint idx = thread_position_in_grid().x;
    if (idx >= p.count) return;
    dst[idx] = fp8t_dequant(src[idx], p.format) * inv_scale_ptr[0];
}

// Dequantizes FP8 (E4M3/E5M2) -> BF16 applying device `inv_scale[0]`.
TENSA_KERNEL_BOUNDS(256, 4) fp8_dequant_to_bf16(
    TENSA_GRID_PARAM,
    const uchar* __restrict__ src,
    ushort* __restrict__ dst,
    const float* __restrict__ inv_scale_ptr,
    const Fp8QuantParams p
) {
    const uint idx = thread_position_in_grid().x;
    if (idx >= p.count) return;
    dst[idx] = f32_to_bf16(fp8t_dequant(src[idx], p.format) * inv_scale_ptr[0]);
}

// Zero-D2H device-side TransformerEngine delayed scaling update + NaN/Inf circuit breaker.
// `state_u32`: `[cursor, nan_strikes, skip_step, fallen_back_bf16]`.
// `scale_buf`: `[scale, inv_scale]`.
TENSA_KERNEL_BOUNDS(1, 1) fp8_update_delayed_scale_f32(
    TENSA_GRID_PARAM,
    uint* __restrict__ amax_cur_bits,
    float* __restrict__ amax_history,
    float* __restrict__ scale_buf,
    uint* __restrict__ state_u32,
    const Fp8DelayedUpdateParams p
) {
    if (thread_position_in_grid().x != 0u) return;
    uint cur_bits = amax_cur_bits[0];
    amax_cur_bits[0] = 0u; // Reset accumulator for next step.

    // Non-finite amax (`>= +Inf` in unsigned magnitude order): record strike and skip step.
    if (cur_bits >= 0x7F800000u) {
        uint strikes = state_u32[1] + 1u;
        state_u32[1] = strikes;
        state_u32[2] = 1u; // skip_step = true
        if (p.max_nan_strikes > 0u && strikes >= p.max_nan_strikes) {
            state_u32[3] = 1u; // fallen_back_bf16 = true
        }
        return;
    }

    // Clean finite step resets consecutive NaN/Inf strike streak.
    state_u32[1] = 0u;
    state_u32[2] = 0u; // skip_step = false
    float cur_amax = __uint_as_float(cur_bits);
    uint hlen = (p.history_len > 0u) ? p.history_len : 1u;
    uint cursor = state_u32[0] % hlen;
    if (cur_amax > 0.0f) {
        amax_history[cursor] = cur_amax;
        state_u32[0] = (cursor + 1u) % hlen;
    }

    float max_hist = 0.0f;
    for (uint i = 0u; i < hlen; ++i) {
        float h = amax_history[i];
        if (h > max_hist) max_hist = h;
    }
    if (max_hist <= 0.0f) {
        return;
    }
    float margin_mult = ldexpf(1.0f, p.margin);
    float raw_scale = p.fp8_max / fmaxf(max_hist * margin_mult, 1e-12f);
    float clamped = fminf(fmaxf(raw_scale, 1e-6f), 1e6f);
    scale_buf[0] = clamped;
    scale_buf[1] = 1.0f / clamped;
}
