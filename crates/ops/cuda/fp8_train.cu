// GPU-first Mixed FP8 Training Kernels (`F8E4M3` / `F8E5M2`, `clade:DES-545` §2.3 #5,
// `clade:PLAN-125` PR-6.2):
// Roofline-optimized for NVIDIA Ampere / Hopper / Blackwell (SM80+):
// - 128-bit vectorized `float4 -> uchar4` and `uint4 (8xBF16) -> uint2 (8xFP8)` fused quant+amax
// - Fast-path interior 32x33 bank-conflict-free tiled transpose + FP8 quant + amax
// - Vectorized 128-bit FP8 -> F32 / BF16 dequantization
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
        return static_cast<uchar>(sign | 0x7Bu);
    }
    if (a < 6.103515625e-5f) {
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
        float v = static_cast<float>(mant) * 0.001953125f;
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
        float v = static_cast<float>(mant) * 1.52587890625e-5f;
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

static __device__ __forceinline__ uint fp8t_pack4(uchar b0, uchar b1, uchar b2, uchar b3) {
    return static_cast<uint>(b0)
        | (static_cast<uint>(b1) << 8)
        | (static_cast<uint>(b2) << 16)
        | (static_cast<uint>(b3) << 24);
}

// L2-coherent check-before-atomicMax: eliminates 16,384-way L2 atomic serialization when
// a tile's local max does not beat the global max already resident in L2.
static __device__ __forceinline__ void fp8t_atomic_max_checked(uint* addr, uint val) {
    if (val == 0u) return;
    uint cur;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(cur) : "l"(addr));
    if (val > cur) {
        atomicMax(addr, val);
    }
}

// Vectorized FP32 -> FP8 (E4M3 or E5M2) quantization + device atomicMax amax reduction.
TENSA_KERNEL_BOUNDS(256, 4) fp8_quant_amax_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ src,
    uchar* __restrict__ dst,
    const float* __restrict__ scale_ptr,
    uint* __restrict__ amax_bits_out,
    const Fp8QuantParams p
) {
    const float scale = __ldg(scale_ptr);
    const uint tid = thread_index_in_threadgroup();
    const uint bid = threadgroup_position_in_grid().x;
    const uint stride = gridDim.x * blockDim.x;
    uint local_max = 0u;

    const bool vec_ok = ((reinterpret_cast<unsigned long long>(src) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(dst) & 3ull) == 0ull);
    const uint vec_n = vec_ok ? (p.count >> 2) : 0u;
    if (vec_n > 0u) {
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);
        uint* __restrict__ dst4 = reinterpret_cast<uint*>(dst);
        for (uint i = bid * blockDim.x + tid; i < vec_n; i += stride) {
            float4 v = __ldg(src4 + i);
            local_max = max(local_max, fp8t_abs_order_bits(v.x));
            local_max = max(local_max, fp8t_abs_order_bits(v.y));
            local_max = max(local_max, fp8t_abs_order_bits(v.z));
            local_max = max(local_max, fp8t_abs_order_bits(v.w));
            dst4[i] = fp8t_pack4(
                fp8t_quant(v.x * scale, p.format),
                fp8t_quant(v.y * scale, p.format),
                fp8t_quant(v.z * scale, p.format),
                fp8t_quant(v.w * scale, p.format)
            );
        }
    }
    const uint tail = vec_n << 2;
    for (uint i = tail + bid * blockDim.x + tid; i < p.count; i += stride) {
        float x = __ldg(src + i);
        local_max = max(local_max, fp8t_abs_order_bits(x));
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
            fp8t_atomic_max_checked(amax_bits_out, bmax);
        }
    }
}

// Vectorized BF16 -> FP8 (`uint4` 8 BF16 -> `uint2` 8 FP8) + device atomicMax amax reduction.
TENSA_KERNEL_BOUNDS(256, 4) fp8_quant_amax_bf16(
    TENSA_GRID_PARAM,
    const ushort* __restrict__ src,
    uchar* __restrict__ dst,
    const float* __restrict__ scale_ptr,
    uint* __restrict__ amax_bits_out,
    const Fp8QuantParams p
) {
    const float scale = __ldg(scale_ptr);
    const uint tid = thread_index_in_threadgroup();
    const uint bid = threadgroup_position_in_grid().x;
    const uint stride = gridDim.x * blockDim.x;
    uint local_max = 0u;

    const bool vec_ok = ((reinterpret_cast<unsigned long long>(src) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(dst) & 7ull) == 0ull);
    const uint vec_n = vec_ok ? (p.count >> 3) : 0u;
    if (vec_n > 0u) {
        const uint4* __restrict__ src8 = reinterpret_cast<const uint4*>(src);
        uint2* __restrict__ dst8 = reinterpret_cast<uint2*>(dst);
        for (uint i = bid * blockDim.x + tid; i < vec_n; i += stride) {
            uint4 pk = __ldg(src8 + i);
            float f0 = bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu));
            float f1 = bf16_to_f32(static_cast<ushort>(pk.x >> 16));
            float f2 = bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu));
            float f3 = bf16_to_f32(static_cast<ushort>(pk.y >> 16));
            float f4 = bf16_to_f32(static_cast<ushort>(pk.z & 0xFFFFu));
            float f5 = bf16_to_f32(static_cast<ushort>(pk.z >> 16));
            float f6 = bf16_to_f32(static_cast<ushort>(pk.w & 0xFFFFu));
            float f7 = bf16_to_f32(static_cast<ushort>(pk.w >> 16));
            local_max = max(local_max, fp8t_abs_order_bits(f0));
            local_max = max(local_max, fp8t_abs_order_bits(f1));
            local_max = max(local_max, fp8t_abs_order_bits(f2));
            local_max = max(local_max, fp8t_abs_order_bits(f3));
            local_max = max(local_max, fp8t_abs_order_bits(f4));
            local_max = max(local_max, fp8t_abs_order_bits(f5));
            local_max = max(local_max, fp8t_abs_order_bits(f6));
            local_max = max(local_max, fp8t_abs_order_bits(f7));
            uint2 out;
            out.x = fp8t_pack4(
                fp8t_quant(f0 * scale, p.format),
                fp8t_quant(f1 * scale, p.format),
                fp8t_quant(f2 * scale, p.format),
                fp8t_quant(f3 * scale, p.format)
            );
            out.y = fp8t_pack4(
                fp8t_quant(f4 * scale, p.format),
                fp8t_quant(f5 * scale, p.format),
                fp8t_quant(f6 * scale, p.format),
                fp8t_quant(f7 * scale, p.format)
            );
            dst8[i] = out;
        }
    }
    const uint tail = vec_n << 3;
    for (uint i = tail + bid * blockDim.x + tid; i < p.count; i += stride) {
        float x = bf16_to_f32(__ldg(src + i));
        local_max = max(local_max, fp8t_abs_order_bits(x));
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
            fp8t_atomic_max_checked(amax_bits_out, bmax);
        }
    }
}

// Fused 32x33 bank-conflict-free tiled transpose + FP8 quantization + amax (FP32 input).
TENSA_KERNEL_BOUNDS(256, 4) fp8_quant_transpose_amax_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ src,
    uchar* __restrict__ dst_t,
    const float* __restrict__ scale_ptr,
    uint* __restrict__ amax_bits_out,
    const Fp8TransposeQuantParams p
) {
    __shared__ uchar tile[32][33];
    __shared__ uint smem_max[8];

    const float scale = __ldg(scale_ptr);
    const uint tid = thread_index_in_threadgroup();
    const uint lx = tid & 31u;
    const uint ly = tid >> 5;
    const uint tile_col = threadgroup_position_in_grid().x * 32u;
    const uint tile_row = threadgroup_position_in_grid().y * 32u;
    uint local_max = 0u;

    const bool full_tile = (tile_row + 32u <= p.rows) && (tile_col + 32u <= p.cols);
    const uint c_in = tile_col + lx;
    if (full_tile) {
#pragma unroll
        for (uint dy = 0u; dy < 32u; dy += 8u) {
            float x = __ldg(src + static_cast<unsigned long long>(tile_row + ly + dy) * p.cols + c_in);
            local_max = max(local_max, fp8t_abs_order_bits(x));
            tile[ly + dy][lx] = fp8t_quant(x * scale, p.format);
        }
        __syncthreads();
        const uint c_out = tile_row + lx;
#pragma unroll
        for (uint dy = 0u; dy < 32u; dy += 8u) {
            dst_t[static_cast<unsigned long long>(tile_col + ly + dy) * p.rows + c_out] = tile[lx][ly + dy];
        }
    } else {
        for (uint dy = 0u; dy < 32u; dy += 8u) {
            uint r_in = tile_row + ly + dy;
            uchar q = 0u;
            if (r_in < p.rows && c_in < p.cols) {
                float x = __ldg(src + static_cast<unsigned long long>(r_in) * p.cols + c_in);
                local_max = max(local_max, fp8t_abs_order_bits(x));
                q = fp8t_quant(x * scale, p.format);
            }
            tile[ly + dy][lx] = q;
        }
        __syncthreads();
        const uint c_out = tile_row + lx;
        for (uint dy = 0u; dy < 32u; dy += 8u) {
            uint r_out = tile_col + ly + dy;
            if (r_out < p.cols && c_out < p.rows) {
                dst_t[static_cast<unsigned long long>(r_out) * p.rows + c_out] = tile[lx][ly + dy];
            }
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
            fp8t_atomic_max_checked(amax_bits_out, bmax);
        }
    }
}

// Fused 32x33 bank-conflict-free tiled transpose + FP8 quantization + amax (BF16 input).
// Uses 32-bit `uint` (2x BF16) loads and 32-bit `uint` (4x FP8) coalesced transposed stores (4x fewer
// store transactions on interior tiles).
TENSA_KERNEL_BOUNDS(256, 4) fp8_quant_transpose_amax_bf16(
    TENSA_GRID_PARAM,
    const ushort* __restrict__ src,
    uchar* __restrict__ dst_t,
    const float* __restrict__ scale_ptr,
    uint* __restrict__ amax_bits_out,
    const Fp8TransposeQuantParams p
) {
    __shared__ uchar tile[32][33];
    __shared__ uint smem_max[8];

    const float scale = __ldg(scale_ptr);
    const uint tid = thread_index_in_threadgroup();
    const uint lx = tid & 31u;
    const uint ly = tid >> 5;
    const uint tile_col = threadgroup_position_in_grid().x * 32u;
    const uint tile_row = threadgroup_position_in_grid().y * 32u;
    uint local_max = 0u;

    const bool full_tile = (tile_row + 32u <= p.rows) && (tile_col + 32u <= p.cols);
    const bool vec4_in_ok = full_tile
        && ((p.cols & 3u) == 0u)
        && ((reinterpret_cast<unsigned long long>(src) & 7ull) == 0ull);
    const bool vec_in_ok = full_tile
        && ((p.cols & 1u) == 0u)
        && ((reinterpret_cast<unsigned long long>(src) & 3ull) == 0ull);
    const bool vec_out_ok = full_tile
        && ((p.rows & 3u) == 0u)
        && ((reinterpret_cast<unsigned long long>(dst_t) & 3ull) == 0ull);

    if (full_tile) {
        if (vec4_in_ok) {
            // 1 single 64-bit `uint2` load (4 BF16s) per thread across 256 threads = 32x32 tile!
            const uint lx4 = tid & 7u;
            const uint ly32 = tid >> 3;
            const uint c0 = lx4 << 2;
            const uint2 pk = __ldg(reinterpret_cast<const uint2*>(
                src + static_cast<unsigned long long>(tile_row + ly32) * p.cols + tile_col + c0));
            const float x0 = bf16_to_f32(static_cast<ushort>(pk.x & 0xFFFFu));
            const float x1 = bf16_to_f32(static_cast<ushort>(pk.x >> 16));
            const float x2 = bf16_to_f32(static_cast<ushort>(pk.y & 0xFFFFu));
            const float x3 = bf16_to_f32(static_cast<ushort>(pk.y >> 16));
            local_max = max(local_max, fp8t_abs_order_bits(x0));
            local_max = max(local_max, fp8t_abs_order_bits(x1));
            local_max = max(local_max, fp8t_abs_order_bits(x2));
            local_max = max(local_max, fp8t_abs_order_bits(x3));
            tile[ly32][c0]      = fp8t_quant(x0 * scale, p.format);
            tile[ly32][c0 + 1u] = fp8t_quant(x1 * scale, p.format);
            tile[ly32][c0 + 2u] = fp8t_quant(x2 * scale, p.format);
            tile[ly32][c0 + 3u] = fp8t_quant(x3 * scale, p.format);
        } else if (vec_in_ok) {
            const uint lx2 = tid & 15u;
            const uint ly16 = tid >> 4;
            const uint c2 = tile_col + (lx2 << 1);
#pragma unroll
            for (uint dy = 0u; dy < 32u; dy += 16u) {
                const uint r_in = tile_row + ly16 + dy;
                const uint pk = __ldg(reinterpret_cast<const uint*>(
                    src + static_cast<unsigned long long>(r_in) * p.cols + c2));
                const float x0 = bf16_to_f32(static_cast<ushort>(pk & 0xFFFFu));
                const float x1 = bf16_to_f32(static_cast<ushort>(pk >> 16));
                local_max = max(local_max, fp8t_abs_order_bits(x0));
                local_max = max(local_max, fp8t_abs_order_bits(x1));
                tile[ly16 + dy][lx2 << 1] = fp8t_quant(x0 * scale, p.format);
                tile[ly16 + dy][(lx2 << 1) + 1u] = fp8t_quant(x1 * scale, p.format);
            }
        } else {
            const uint c_in = tile_col + lx;
#pragma unroll
            for (uint dy = 0u; dy < 32u; dy += 8u) {
                float x = bf16_to_f32(__ldg(src + static_cast<unsigned long long>(tile_row + ly + dy) * p.cols + c_in));
                local_max = max(local_max, fp8t_abs_order_bits(x));
                tile[ly + dy][lx] = fp8t_quant(x * scale, p.format);
            }
        }
        __syncthreads();
        if (vec_out_ok) {
            const uint out_c4 = tid & 7u;
            const uint out_r = tid >> 3;
            const uint c0 = out_c4 << 2;
            const uint packed = fp8t_pack4(
                tile[c0][out_r],
                tile[c0 + 1u][out_r],
                tile[c0 + 2u][out_r],
                tile[c0 + 3u][out_r]
            );
            *reinterpret_cast<uint*>(
                dst_t + static_cast<unsigned long long>(tile_col + out_r) * p.rows + tile_row + c0) = packed;
        } else {
            const uint c_out = tile_row + lx;
#pragma unroll
            for (uint dy = 0u; dy < 32u; dy += 8u) {
                dst_t[static_cast<unsigned long long>(tile_col + ly + dy) * p.rows + c_out] = tile[lx][ly + dy];
            }
        }
    } else {
        const uint c_in = tile_col + lx;
        for (uint dy = 0u; dy < 32u; dy += 8u) {
            uint r_in = tile_row + ly + dy;
            uchar q = 0u;
            if (r_in < p.rows && c_in < p.cols) {
                float x = bf16_to_f32(__ldg(src + static_cast<unsigned long long>(r_in) * p.cols + c_in));
                local_max = max(local_max, fp8t_abs_order_bits(x));
                q = fp8t_quant(x * scale, p.format);
            }
            tile[ly + dy][lx] = q;
        }
        __syncthreads();
        const uint c_out = tile_row + lx;
        for (uint dy = 0u; dy < 32u; dy += 8u) {
            uint r_out = tile_col + ly + dy;
            if (r_out < p.cols && c_out < p.rows) {
                dst_t[static_cast<unsigned long long>(r_out) * p.rows + c_out] = tile[lx][ly + dy];
            }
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
            fp8t_atomic_max_checked(amax_bits_out, bmax);
        }
    }
}

// Vectorized FP8 -> FP32 dequantization (4 elements per thread).
TENSA_KERNEL_BOUNDS(256, 4) fp8_dequant_to_f32(
    TENSA_GRID_PARAM,
    const uchar* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ inv_scale_ptr,
    const Fp8QuantParams p
) {
    const uint base = thread_position_in_grid().x << 2;
    if (base >= p.count) return;
    const float inv_s = __ldg(inv_scale_ptr);
    if (base + 4u <= p.count
        && ((reinterpret_cast<unsigned long long>(src) & 3ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(dst) & 15ull) == 0ull)) {
        uint pk = __ldg(reinterpret_cast<const uint*>(src + base));
        float4 out = make_float4(
            fp8t_dequant(static_cast<uchar>(pk & 0xFFu), p.format) * inv_s,
            fp8t_dequant(static_cast<uchar>((pk >> 8) & 0xFFu), p.format) * inv_s,
            fp8t_dequant(static_cast<uchar>((pk >> 16) & 0xFFu), p.format) * inv_s,
            fp8t_dequant(static_cast<uchar>((pk >> 24) & 0xFFu), p.format) * inv_s
        );
        *reinterpret_cast<float4*>(dst + base) = out;
    } else {
        for (uint i = base; i < min(base + 4u, p.count); ++i) {
            dst[i] = fp8t_dequant(__ldg(src + i), p.format) * inv_s;
        }
    }
}

// Vectorized FP8 -> BF16 dequantization (4 elements per thread).
TENSA_KERNEL_BOUNDS(256, 4) fp8_dequant_to_bf16(
    TENSA_GRID_PARAM,
    const uchar* __restrict__ src,
    ushort* __restrict__ dst,
    const float* __restrict__ inv_scale_ptr,
    const Fp8QuantParams p
) {
    const uint base = thread_position_in_grid().x << 2;
    if (base >= p.count) return;
    const float inv_s = __ldg(inv_scale_ptr);
    if (base + 4u <= p.count
        && ((reinterpret_cast<unsigned long long>(src) & 3ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(dst) & 7ull) == 0ull)) {
        uint pk = __ldg(reinterpret_cast<const uint*>(src + base));
        float f0 = fp8t_dequant(static_cast<uchar>(pk & 0xFFu), p.format) * inv_s;
        float f1 = fp8t_dequant(static_cast<uchar>((pk >> 8) & 0xFFu), p.format) * inv_s;
        float f2 = fp8t_dequant(static_cast<uchar>((pk >> 16) & 0xFFu), p.format) * inv_s;
        float f3 = fp8t_dequant(static_cast<uchar>((pk >> 24) & 0xFFu), p.format) * inv_s;
        uint2 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        out.x = tensa_f32x2_to_bf16x2(f0, f1);
        out.y = tensa_f32x2_to_bf16x2(f2, f3);
#else
        out.x = tensa_pack_bf16x2(f32_to_bf16(f0), f32_to_bf16(f1));
        out.y = tensa_pack_bf16x2(f32_to_bf16(f2), f32_to_bf16(f3));
#endif
        *reinterpret_cast<uint2*>(dst + base) = out;
    } else {
        for (uint i = base; i < min(base + 4u, p.count); ++i) {
            dst[i] = f32_to_bf16(fp8t_dequant(__ldg(src + i), p.format) * inv_s);
        }
    }
}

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
    amax_cur_bits[0] = 0u;

    if (cur_bits >= 0x7F800000u) {
        uint strikes = state_u32[1] + 1u;
        state_u32[1] = strikes;
        state_u32[2] = 1u;
        if (p.max_nan_strikes > 0u && strikes >= p.max_nan_strikes) {
            state_u32[3] = 1u;
        }
        return;
    }

    state_u32[1] = 0u;
    state_u32[2] = 0u;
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
