// GPU-first Mixed FP8 Training Kernels (`F8E4M3` / `F8E5M2`, `clade:DES-545` §2.3 #5,
// `clade:PLAN-125` PR-6.2) for Apple Metal (1:1 parity with `cuda/fp8_train.cu`).

#include "tensa_bf16_compat.h"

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

static inline uint fp8t_abs_order_bits(float v) {
    uint u = as_type<uint>(v) & 0x7FFFFFFFu;
    return (u > 0x7F800000u) ? 0x7FC00000u : u;
}

static inline float fp8t_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

static inline ushort fp8t_f32_to_bf16(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((u >> 16) | 0x0040u);
    }
    uint lsb = (u >> 16) & 1u;
    return ushort((u + 0x7FFFu + lsb) >> 16);
}

static inline uchar fp8t_f32_to_e4m3(float val) {
    uint u = as_type<uint>(val);
    uint sign = (u >> 24) & 0x80u;
    uint abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return uchar(sign | 0x7Fu);
    }
    float a = fabs(val);
    if (a >= 448.0f) {
        return uchar(sign | 0x7Eu);
    }
    if (a < 0.001953125f) {
        float q = rint(a * 512.0f);
        uint m = uint(q);
        if (m >= 8u) return uchar(sign | 0x08u);
        return uchar(sign | (m & 0x07u));
    }
    int exp = int((abs_u >> 23) & 0xFFu) - 127;
    int e_biased = exp + 7;
    if (e_biased <= 0) {
        float q = rint(a * 512.0f);
        uint m = uint(q);
        if (m >= 8u) return uchar(sign | 0x08u);
        return uchar(sign | (m & 0x07u));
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
    if ((e_biased >= 15 && m3 >= 7u) || e_biased > 15) {
        return uchar(sign | 0x7Eu);
    }
    return uchar(sign | (uint(e_biased) << 3) | (m3 & 0x07u));
}

static inline uchar fp8t_f32_to_e5m2_sat(float val) {
    uint u = as_type<uint>(val);
    uint sign = (u >> 24) & 0x80u;
    uint abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return uchar(sign | 0x7Fu);
    }
    float a = fabs(val);
    if (a >= 57344.0f) {
        return uchar(sign | 0x7Bu);
    }
    if (a < 6.103515625e-5f) {
        float q = rint(a * 65536.0f);
        uint m = uint(q);
        if (m >= 4u) return uchar(sign | 0x04u);
        return uchar(sign | (m & 0x03u));
    }
    int exp = int((abs_u >> 23) & 0xFFu) - 127;
    int e_biased = exp + 15;
    if (e_biased <= 0) {
        float q = rint(a * 65536.0f);
        uint m = uint(q);
        if (m >= 4u) return uchar(sign | 0x04u);
        return uchar(sign | (m & 0x03u));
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
        return uchar(sign | 0x7Bu);
    }
    return uchar(sign | (uint(e_biased) << 2) | (m2 & 0x03u));
}

static inline float fp8t_e4m3_to_f32(uchar bits) {
    uint sign = uint(bits & 0x80u) << 24;
    uint exp = (bits >> 3) & 0x0Fu;
    uint mant = bits & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return as_type<float>(sign | 0x7FC00000u);
    }
    if (exp == 0u) {
        if (mant == 0u) return as_type<float>(sign);
        float v = float(mant) * 0.001953125f;
        return (sign != 0u) ? -v : v;
    }
    return as_type<float>(sign | ((exp + 120u) << 23) | (mant << 20));
}

static inline float fp8t_e5m2_to_f32(uchar bits) {
    uint sign = uint(bits & 0x80u) << 24;
    uint exp = (bits >> 2) & 0x1Fu;
    uint mant = bits & 0x03u;
    if (exp == 0x1Fu) {
        if (mant == 0u) return as_type<float>(sign | 0x7F800000u);
        return as_type<float>(sign | 0x7FC00000u | (mant << 21));
    }
    if (exp == 0u) {
        if (mant == 0u) return as_type<float>(sign);
        float v = float(mant) * 1.52587890625e-5f;
        return (sign != 0u) ? -v : v;
    }
    return as_type<float>(sign | ((exp + 112u) << 23) | (mant << 21));
}

static inline uchar fp8t_quant(float scaled, uint format) {
    return (format == 0u) ? fp8t_f32_to_e4m3(scaled) : fp8t_f32_to_e5m2_sat(scaled);
}

static inline float fp8t_dequant(uchar bits, uint format) {
    return (format == 0u) ? fp8t_e4m3_to_f32(bits) : fp8t_e5m2_to_f32(bits);
}

kernel void fp8_quant_amax_f32(
    device const float* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    device const float* scale_ptr [[buffer(2)]],
    device atomic_uint* amax_bits_out [[buffer(3)]],
    constant Fp8QuantParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]]
) {
    const float scale = scale_ptr[0];
    const uint stride = num_tgs * 256u;
    uint local_max = 0u;
    for (uint i = bid * 256u + tid; i < p.count; i += stride) {
        float x = src[i];
        uint ab = fp8t_abs_order_bits(x);
        if (ab > local_max) local_max = ab;
        dst[i] = fp8t_quant(x * scale, p.format);
    }
    uint wmax = simd_max(local_max);
    threadgroup uint smem[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) smem[sg] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint v = (lane < 8u) ? smem[lane] : 0u;
        uint bmax = simd_max(v);
        if (lane == 0u && bmax > 0u) {
            atomic_fetch_max_explicit(amax_bits_out, bmax, memory_order_relaxed);
        }
    }
}

kernel void fp8_quant_amax_bf16(
    device const ushort* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    device const float* scale_ptr [[buffer(2)]],
    device atomic_uint* amax_bits_out [[buffer(3)]],
    constant Fp8QuantParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]]
) {
    const float scale = scale_ptr[0];
    const uint stride = num_tgs * 256u;
    uint local_max = 0u;
    for (uint i = bid * 256u + tid; i < p.count; i += stride) {
        float x = fp8t_bf16_to_f32(src[i]);
        uint ab = fp8t_abs_order_bits(x);
        if (ab > local_max) local_max = ab;
        dst[i] = fp8t_quant(x * scale, p.format);
    }
    uint wmax = simd_max(local_max);
    threadgroup uint smem[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) smem[sg] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint v = (lane < 8u) ? smem[lane] : 0u;
        uint bmax = simd_max(v);
        if (lane == 0u && bmax > 0u) {
            atomic_fetch_max_explicit(amax_bits_out, bmax, memory_order_relaxed);
        }
    }
}

kernel void fp8_quant_transpose_amax_f32(
    device const float* src [[buffer(0)]],
    device uchar* dst_t [[buffer(1)]],
    device const float* scale_ptr [[buffer(2)]],
    device atomic_uint* amax_bits_out [[buffer(3)]],
    constant Fp8TransposeQuantParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup uchar tile[32][33];
    threadgroup uint smem_max[8];

    const float scale = scale_ptr[0];
    const uint lx = tid & 31u;
    const uint ly = tid >> 5;
    const uint tile_col = tgid.x * 32u;
    const uint tile_row = tgid.y * 32u;
    uint local_max = 0u;

    const uint c_in = tile_col + lx;
    for (uint dy = 0u; dy < 32u; dy += 8u) {
        uint r_in = tile_row + ly + dy;
        uchar q = 0u;
        if (r_in < p.rows && c_in < p.cols) {
            float x = src[ulong(r_in) * ulong(p.cols) + ulong(c_in)];
            uint ab = fp8t_abs_order_bits(x);
            if (ab > local_max) local_max = ab;
            q = fp8t_quant(x * scale, p.format);
        }
        tile[ly + dy][lx] = q;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r_out_base = tile_col;
    const uint c_out = tile_row + lx;
    for (uint dy = 0u; dy < 32u; dy += 8u) {
        uint r_out = r_out_base + ly + dy;
        if (r_out < p.cols && c_out < p.rows) {
            dst_t[ulong(r_out) * ulong(p.rows) + ulong(c_out)] = tile[lx][ly + dy];
        }
    }

    uint wmax = simd_max(local_max);
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) smem_max[sg] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint v = (lane < 8u) ? smem_max[lane] : 0u;
        uint bmax = simd_max(v);
        if (lane == 0u && bmax > 0u) {
            atomic_fetch_max_explicit(amax_bits_out, bmax, memory_order_relaxed);
        }
    }
}

kernel void fp8_quant_transpose_amax_bf16(
    device const ushort* src [[buffer(0)]],
    device uchar* dst_t [[buffer(1)]],
    device const float* scale_ptr [[buffer(2)]],
    device atomic_uint* amax_bits_out [[buffer(3)]],
    constant Fp8TransposeQuantParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup uchar tile[32][33];
    threadgroup uint smem_max[8];

    const float scale = scale_ptr[0];
    const uint lx = tid & 31u;
    const uint ly = tid >> 5;
    const uint tile_col = tgid.x * 32u;
    const uint tile_row = tgid.y * 32u;
    uint local_max = 0u;

    const uint c_in = tile_col + lx;
    for (uint dy = 0u; dy < 32u; dy += 8u) {
        uint r_in = tile_row + ly + dy;
        uchar q = 0u;
        if (r_in < p.rows && c_in < p.cols) {
            float x = fp8t_bf16_to_f32(src[ulong(r_in) * ulong(p.cols) + ulong(c_in)]);
            uint ab = fp8t_abs_order_bits(x);
            if (ab > local_max) local_max = ab;
            q = fp8t_quant(x * scale, p.format);
        }
        tile[ly + dy][lx] = q;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r_out_base = tile_col;
    const uint c_out = tile_row + lx;
    for (uint dy = 0u; dy < 32u; dy += 8u) {
        uint r_out = r_out_base + ly + dy;
        if (r_out < p.cols && c_out < p.rows) {
            dst_t[ulong(r_out) * ulong(p.rows) + ulong(c_out)] = tile[lx][ly + dy];
        }
    }

    uint wmax = simd_max(local_max);
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) smem_max[sg] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint v = (lane < 8u) ? smem_max[lane] : 0u;
        uint bmax = simd_max(v);
        if (lane == 0u && bmax > 0u) {
            atomic_fetch_max_explicit(amax_bits_out, bmax, memory_order_relaxed);
        }
    }
}

kernel void fp8_dequant_to_f32(
    device const uchar* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* inv_scale_ptr [[buffer(2)]],
    constant Fp8QuantParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.count) return;
    dst[idx] = fp8t_dequant(src[idx], p.format) * inv_scale_ptr[0];
}

kernel void fp8_dequant_to_bf16(
    device const uchar* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    device const float* inv_scale_ptr [[buffer(2)]],
    constant Fp8QuantParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.count) return;
    dst[idx] = fp8t_f32_to_bf16(fp8t_dequant(src[idx], p.format) * inv_scale_ptr[0]);
}

kernel void fp8_update_delayed_scale_f32(
    device uint* amax_cur_bits [[buffer(0)]],
    device float* amax_history [[buffer(1)]],
    device float* scale_buf [[buffer(2)]],
    device uint* state_u32 [[buffer(3)]],
    constant Fp8DelayedUpdateParams& p [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx != 0u) return;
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
    float cur_amax = as_type<float>(cur_bits);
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
    float margin_mult = ldexp(1.0f, p.margin);
    float raw_scale = p.fp8_max / max(max_hist * margin_mult, 1e-12f);
    float clamped = min(max(raw_scale, 1e-6f), 1e6f);
    scale_buf[0] = clamped;
    scale_buf[1] = 1.0f / clamped;
}
