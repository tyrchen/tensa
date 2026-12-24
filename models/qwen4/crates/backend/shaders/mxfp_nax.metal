// Metal 4.1 Hardware Multi-Plane MXFP4 / MXFP8 / W4A8 (Int4Row) NAX + Portable 4-Row SIMT
// Quantized Linear & Fused SwiGLU Kernels (`clade:RES-236` P0-3).
//
// - Portable SIMT `q512` kernels (4 rows/SIMD, 16 elems/lane = 512 cols/iter) + GPU on-load
//   requantizers compile cleanly on ALL tiers (Metal 2.4 / 3.1 / 3.2 / 4.0 / 4.1 -> M1-M5+).
// - Hardware multi-plane `tensor_blockwise` MXFP4/MXFP8 & 90-TOPS W4A8 (`int8_t x int4b_format`)
//   NAX `matmul2d` kernels compile automatically into the `metal41` AOT slice (`macOS 27+` / M5+),
//   reading BF16 activations directly with on-chip tile cast/quantization (zero extra HBM pass or
//   external scratch buffer!).

#include <metal_stdlib>
#include <metal_simdgroup>
#include "tensa_bf16_compat.h"
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
#if __METAL_VERSION__ >= 410 && defined(__HAVE_PACKED_NUMERIC__)
#include <metal_packed_numeric>
#endif

using namespace metal;

struct MxfpMatParams {
    uint M;
    uint N;
    uint K;
    uint pad;
};

struct RequantMxParams {
    uint N;
    uint K;
    uint bits;
    uint G;
};

inline float mxfp_ue8m0_to_float(uchar e) {
    return e == 0u ? 5.87747175e-39f : as_type<float>(uint(e) << 23);
}

inline uchar mxfp_f32_to_ue8m0_ceil(float s) {
    if (s <= 0.0f || !isfinite(s)) return 1u;
    uint bits = as_type<uint>(s);
    int e = int((bits >> 23) & 0xffu);
    if ((bits & 0x7fffffu) != 0u) e += 1;
    return uchar(clamp(e, 1, 254));
}

inline uchar mxfp_encode_fp4_e2m1(float x) {
    uchar sign = (x < 0.0f) ? 8u : 0u;
    float a = fabs(x);
    uchar mag = (a < 0.25f) ? 0u :
                (a < 0.75f) ? 1u :
                (a < 1.25f) ? 2u :
                (a < 1.75f) ? 3u :
                (a < 2.50f) ? 4u :
                (a < 3.50f) ? 5u :
                (a < 5.00f) ? 6u : 7u;
    return sign | mag;
}

inline uchar mxfp_encode_fp8_e4m3(float x) {
    uchar sign = (x < 0.0f) ? 0x80u : 0u;
    float a = min(fabs(x), 448.0f);
    if (a < 0.0009765625f) return sign;
    if (a < 0.015625f) {
        uint mant = uint(clamp(rint(a * 512.0f), 0.0f, 7.0f));
        return sign | uchar(mant);
    }
    uint bits = as_type<uint>(a);
    int exp = int((bits >> 23) & 0xffu) - 127;
    uint frac = bits & 0x7fffffu;
    int e4 = exp + 7;
    uint m3 = (frac + (1u << 19)) >> 20;
    if (m3 >= 8u) {
        m3 = 0u;
        e4 += 1;
    }
    if (e4 > 15 || (e4 == 15 && m3 >= 7u)) {
        return sign | 0x7eu; // max finite E4M3 = 448.0 (0x7f is NaN)
    }
    if (e4 <= 0) {
        return sign | 1u;
    }
    return sign | uchar((uint(e4) << 3) | (m3 & 7u));
}

inline uchar mxfp_encode_i4(float x) {
    int q = int(clamp(rint(x), -8.0f, 7.0f));
    return uchar(q & 15);
}

constant half kMxfp8E4M3[256] = {
    half(0.0f), half(0.001953125f), half(0.00390625f), half(0.005859375f), half(0.0078125f), half(0.009765625f), half(0.01171875f), half(0.013671875f),
    half(0.015625f), half(0.017578125f), half(0.01953125f), half(0.021484375f), half(0.0234375f), half(0.025390625f), half(0.02734375f), half(0.029296875f),
    half(0.03125f), half(0.03515625f), half(0.0390625f), half(0.04296875f), half(0.046875f), half(0.05078125f), half(0.0546875f), half(0.05859375f),
    half(0.0625f), half(0.0703125f), half(0.078125f), half(0.0859375f), half(0.09375f), half(0.1015625f), half(0.109375f), half(0.1171875f),
    half(0.125f), half(0.140625f), half(0.15625f), half(0.171875f), half(0.1875f), half(0.203125f), half(0.21875f), half(0.234375f),
    half(0.25f), half(0.28125f), half(0.3125f), half(0.34375f), half(0.375f), half(0.40625f), half(0.4375f), half(0.46875f),
    half(0.5f), half(0.5625f), half(0.625f), half(0.6875f), half(0.75f), half(0.8125f), half(0.875f), half(0.9375f),
    half(1.0f), half(1.125f), half(1.25f), half(1.375f), half(1.5f), half(1.625f), half(1.75f), half(1.875f),
    half(2.0f), half(2.25f), half(2.5f), half(2.75f), half(3.0f), half(3.25f), half(3.5f), half(3.75f),
    half(4.0f), half(4.5f), half(5.0f), half(5.5f), half(6.0f), half(6.5f), half(7.0f), half(7.5f),
    half(8.0f), half(9.0f), half(10.0f), half(11.0f), half(12.0f), half(13.0f), half(14.0f), half(15.0f),
    half(16.0f), half(18.0f), half(20.0f), half(22.0f), half(24.0f), half(26.0f), half(28.0f), half(30.0f),
    half(32.0f), half(36.0f), half(40.0f), half(44.0f), half(48.0f), half(52.0f), half(56.0f), half(60.0f),
    half(64.0f), half(72.0f), half(80.0f), half(88.0f), half(96.0f), half(104.0f), half(112.0f), half(120.0f),
    half(128.0f), half(144.0f), half(160.0f), half(176.0f), half(192.0f), half(208.0f), half(224.0f), half(240.0f),
    half(256.0f), half(288.0f), half(320.0f), half(352.0f), half(384.0f), half(416.0f), half(448.0f), half(448.0f),
    half(-0.0f), half(-0.001953125f), half(-0.00390625f), half(-0.005859375f), half(-0.0078125f), half(-0.009765625f), half(-0.01171875f), half(-0.013671875f),
    half(-0.015625f), half(-0.017578125f), half(-0.01953125f), half(-0.021484375f), half(-0.0234375f), half(-0.025390625f), half(-0.02734375f), half(-0.029296875f),
    half(-0.03125f), half(-0.03515625f), half(-0.0390625f), half(-0.04296875f), half(-0.046875f), half(-0.05078125f), half(-0.0546875f), half(-0.05859375f),
    half(-0.0625f), half(-0.0703125f), half(-0.078125f), half(-0.0859375f), half(-0.09375f), half(-0.1015625f), half(-0.109375f), half(-0.1171875f),
    half(-0.125f), half(-0.140625f), half(-0.15625f), half(-0.171875f), half(-0.1875f), half(-0.203125f), half(-0.21875f), half(-0.234375f),
    half(-0.25f), half(-0.28125f), half(-0.3125f), half(-0.34375f), half(-0.375f), half(-0.40625f), half(-0.4375f), half(-0.46875f),
    half(-0.5f), half(-0.5625f), half(-0.625f), half(-0.6875f), half(-0.75f), half(-0.8125f), half(-0.875f), half(-0.9375f),
    half(-1.0f), half(-1.125f), half(-1.25f), half(-1.375f), half(-1.5f), half(-1.625f), half(-1.75f), half(-1.875f),
    half(-2.0f), half(-2.25f), half(-2.5f), half(-2.75f), half(-3.0f), half(-3.25f), half(-3.5f), half(-3.75f),
    half(-4.0f), half(-4.5f), half(-5.0f), half(-5.5f), half(-6.0f), half(-6.5f), half(-7.0f), half(-7.5f),
    half(-8.0f), half(-9.0f), half(-10.0f), half(-11.0f), half(-12.0f), half(-13.0f), half(-14.0f), half(-15.0f),
    half(-16.0f), half(-18.0f), half(-20.0f), half(-22.0f), half(-24.0f), half(-26.0f), half(-28.0f), half(-30.0f),
    half(-32.0f), half(-36.0f), half(-40.0f), half(-44.0f), half(-48.0f), half(-52.0f), half(-56.0f), half(-60.0f),
    half(-64.0f), half(-72.0f), half(-80.0f), half(-88.0f), half(-96.0f), half(-104.0f), half(-112.0f), half(-120.0f),
    half(-128.0f), half(-144.0f), half(-160.0f), half(-176.0f), half(-192.0f), half(-208.0f), half(-224.0f), half(-240.0f),
    half(-256.0f), half(-288.0f), half(-320.0f), half(-352.0f), half(-384.0f), half(-416.0f), half(-448.0f), half(-448.0f)
};

inline half4 mxfp_decode_fp4_u16(ushort pk) {
    // Pure register-ALU branchless E2M1 -> IEEE FP16 bit-decode (zero constant-cache LUT reads!):
    // mag=0 -> 0x0000 (+0.0); mag=1 -> 0x3800 (+0.5); mag=2..7 -> 0x3800 + (mag << 9) (1.0..6.0).
    ushort4 nibs = ushort4(pk, pk >> 4, pk >> 8, pk >> 12) & 15u;
    ushort4 mag = nibs & 7u;
    ushort4 sign = (nibs & 8u) << 12;
    ushort4 bits = select(ushort4(0x3800u) + (mag << 9), ushort4(0x3800u), mag == 1u);
    bits = select(bits, ushort4(0u), mag == 0u);
    return as_type<half4>(bits | sign);
}

inline half4 mxfp_decode_i4_u16(ushort pk) {
    // Branchless sign-extension of 4 signed 4-bit lanes in registers (zero LUT reads).
    short4 s = short4(ushort4(pk << 12, (pk & 0x00F0u) << 8, (pk & 0x0F00u) << 4, pk & 0xF000u)) >> 12;
    return half4(s);
}

inline half4 mxfp_decode_fp8_u32(uint pk) {
    return half4(kMxfp8E4M3[pk & 255u], kMxfp8E4M3[(pk >> 8) & 255u],
                 kMxfp8E4M3[(pk >> 16) & 255u], kMxfp8E4M3[pk >> 24]);
}

inline float mxfp_silu(float x) {
    return x / (1.0f + exp(-x));
}

// ============================================================================
// 1. PORTABLE ON-GPU REQUANTIZATION HELPERS (Metal 2.4 / 3.1 / 3.2 / 4.0 / 4.1)
// ============================================================================

inline uint mxfp_unpack_affine_elem(const device uint* w_row, uint k, uint bits) {
    if (bits == 8u) {
        uint word = w_row[k >> 2];
        return (word >> ((k & 3u) * 8u)) & 0xFFu;
    } else if (bits == 4u) {
        uint word = w_row[k >> 3];
        return (word >> ((k & 7u) * 4u)) & 0xFu;
    } else {
        uint bit_off = k * bits;
        uint w_idx = bit_off >> 5;
        uint shift = bit_off & 31u;
        uint mask = (1u << bits) - 1u;
        uint lo = w_row[w_idx] >> shift;
        if (shift + bits <= 32u) {
            return lo & mask;
        }
        uint hi = w_row[w_idx + 1u] << (32u - shift);
        return (lo | hi) & mask;
    }
}

// Requantizes affine group-G (64/128) weight directly to OCP MXFP4 (group-32 UE8M0 + E2M1).
// Grid: (K / 32, N, 1) threadgroups, Threadgroup: (32, 1, 1).
kernel void requantize_affine_to_mxfp4(
    const device uint* src_w [[buffer(0)]],
    const device bf16_t* src_s [[buffer(1)]],
    const device bf16_t* src_b [[buffer(2)]],
    device uchar* dst_w [[buffer(3)]],
    device uchar* dst_s [[buffer(4)]],
    constant RequantMxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint g32 = tgid.x;
    uint row = tgid.y;
    uint groups32 = p.K >> 5;
    if (row >= p.N || g32 >= groups32) return;

    uint words_per_row = (p.K * p.bits) >> 5;
    uint src_groups = p.K / p.G;
    uint k = g32 * 32u + lane;
    uint sg = k / p.G;
    float sc = bf16_to_f32(src_s[size_t(row) * src_groups + sg]);
    float bi = bf16_to_f32(src_b[size_t(row) * src_groups + sg]);
    uint qv = mxfp_unpack_affine_elem(src_w + size_t(row) * words_per_row, k, p.bits);
    float val = fma(float(qv), sc, bi);

    float amax = simd_max(fabs(val));
    uchar e = mxfp_f32_to_ue8m0_ceil(amax / 6.0f);
    if (lane == 0u) {
        dst_s[size_t(row) * groups32 + g32] = e;
    }
    float inv = 1.0f / mxfp_ue8m0_to_float(e);
    uchar code = mxfp_encode_fp4_e2m1(val * inv);
    uchar hi = simd_shuffle_down(code, 1u);
    if ((lane & 1u) == 0u) {
        dst_w[size_t(row) * (p.K >> 1) + size_t(g32) * 16u + (lane >> 1)] = code | (hi << 4);
    }
}

// Requantizes affine group-G weight directly to OCP MXFP8 (group-32 UE8M0 + E4M3).
// Grid: (K / 32, N, 1) threadgroups, Threadgroup: (32, 1, 1).
kernel void requantize_affine_to_mxfp8(
    const device uint* src_w [[buffer(0)]],
    const device bf16_t* src_s [[buffer(1)]],
    const device bf16_t* src_b [[buffer(2)]],
    device uchar* dst_w [[buffer(3)]],
    device uchar* dst_s [[buffer(4)]],
    constant RequantMxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint g32 = tgid.x;
    uint row = tgid.y;
    uint groups32 = p.K >> 5;
    if (row >= p.N || g32 >= groups32) return;

    uint words_per_row = (p.K * p.bits) >> 5;
    uint src_groups = p.K / p.G;
    uint k = g32 * 32u + lane;
    uint sg = k / p.G;
    float sc = bf16_to_f32(src_s[size_t(row) * src_groups + sg]);
    float bi = bf16_to_f32(src_b[size_t(row) * src_groups + sg]);
    uint qv = mxfp_unpack_affine_elem(src_w + size_t(row) * words_per_row, k, p.bits);
    float val = fma(float(qv), sc, bi);

    float amax = simd_max(fabs(val));
    uchar e = mxfp_f32_to_ue8m0_ceil(amax / 448.0f);
    if (lane == 0u) {
        dst_s[size_t(row) * groups32 + g32] = e;
    }
    float inv = 1.0f / mxfp_ue8m0_to_float(e);
    dst_w[size_t(row) * p.K + k] = mxfp_encode_fp8_e4m3(val * inv);
}

// Requantizes affine group-G weight directly to Int4Row (signed int4 + per-row FP32 scale)
// for 90-TOPS W4A8 INT8xINT4->INT32 NAX on Metal 4.1.
// Grid: (N, 1, 1) threadgroups, Threadgroup: (32, 1, 1).
kernel void requantize_affine_to_int4_row(
    const device uint* src_w [[buffer(0)]],
    const device bf16_t* src_s [[buffer(1)]],
    const device bf16_t* src_b [[buffer(2)]],
    device uchar* dst_w [[buffer(3)]],
    device float* dst_s [[buffer(4)]],
    constant RequantMxParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.N) return;
    uint words_per_row = (p.K * p.bits) >> 5;
    uint src_groups = p.K / p.G;
    const device uint* w_row = src_w + size_t(row) * words_per_row;
    const device bf16_t* s_row = src_s + size_t(row) * src_groups;
    const device bf16_t* b_row = src_b + size_t(row) * src_groups;

    float amax = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        uint sg = k / p.G;
        float v = fma(float(mxfp_unpack_affine_elem(w_row, k, p.bits)),
                      bf16_to_f32(s_row[sg]),
                      bf16_to_f32(b_row[sg]));
        amax = max(amax, fabs(v));
    }
    amax = simd_max(amax);
    float row_scale = amax > 0.0f ? (amax / 7.0f) : 1.0f;
    if (lane == 0u) dst_s[row] = row_scale;
    float inv = 1.0f / row_scale;

    device uchar* out_row = dst_w + size_t(row) * (p.K >> 1);
    for (uint k_base = 0; k_base < p.K; k_base += 32u) {
        uint k = k_base + lane;
        uint sg = k / p.G;
        float v = fma(float(mxfp_unpack_affine_elem(w_row, k, p.bits)),
                      bf16_to_f32(s_row[sg]),
                      bf16_to_f32(b_row[sg]));
        uchar q = mxfp_encode_i4(v * inv);
        uchar hi = simd_shuffle_down(q, 1u);
        if ((lane & 1u) == 0u) {
            out_row[(k_base >> 1) + (lane >> 1)] = q | (hi << 4);
        }
    }
}

// ============================================================================
// 2. HIGH-BANDWIDTH 4-ROW/SIMD 16-ELEM/LANE (512 COLS/ITER) SIMT DECODE KERNELS
//    Works on M1-M5+ (Metal 2.4 / 3.1 / 3.2 / 4.0 / 4.1) for decode & fallback!
//    Grid: (ceil(N / 16), M, 1) threadgroups, Threadgroup: (128, 1, 1) (4 simdgroups).
// ============================================================================

kernel void mxfp4_simt_q512_bf16(
    const device bf16_t* A [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    device bf16_t* C [[buffer(3)]],
    constant MxfpMatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid.x * 4u + sgid) * 4u;
    uint m = tgid.y;
    if (row0 >= p.N || m >= p.M) return;

    uint K = p.K;
    ulong w_stride = ulong(K) >> 1;
    ulong s_stride = ulong(K) >> 5;
    const device bf16_t* a_row = A + ulong(m) * K;
    const device uchar* w0 = W + ulong(min(row0 + 0u, p.N - 1u)) * w_stride;
    const device uchar* w1 = W + ulong(min(row0 + 1u, p.N - 1u)) * w_stride;
    const device uchar* w2 = W + ulong(min(row0 + 2u, p.N - 1u)) * w_stride;
    const device uchar* w3 = W + ulong(min(row0 + 3u, p.N - 1u)) * w_stride;
    const device uchar* s0 = S + ulong(min(row0 + 0u, p.N - 1u)) * s_stride;
    const device uchar* s1 = S + ulong(min(row0 + 1u, p.N - 1u)) * s_stride;
    const device uchar* s2 = S + ulong(min(row0 + 2u, p.N - 1u)) * s_stride;
    const device uchar* s3 = S + ulong(min(row0 + 3u, p.N - 1u)) * s_stride;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint chunks16 = K >> 4;
    for (uint c = lane; c < chunks16; c += 32u) {
        uint k_off = c << 4;
        half4 x0 = half4(bf16x4_to_f32x4(a_row + k_off + 0));
        half4 x1 = half4(bf16x4_to_f32x4(a_row + k_off + 4));
        half4 x2 = half4(bf16x4_to_f32x4(a_row + k_off + 8));
        half4 x3 = half4(bf16x4_to_f32x4(a_row + k_off + 12));
        uint sg = c >> 1;

        uint2 pk0 = reinterpret_cast<const device uint2*>(w0)[c];
        float sc0 = mxfp_ue8m0_to_float(s0[sg]);
        half d0 = dot(mxfp_decode_fp4_u16(ushort(pk0.x)), x0) + dot(mxfp_decode_fp4_u16(ushort(pk0.x >> 16)), x1)
                + dot(mxfp_decode_fp4_u16(ushort(pk0.y)), x2) + dot(mxfp_decode_fp4_u16(ushort(pk0.y >> 16)), x3);
        acc0 = fma(float(d0), sc0, acc0);

        uint2 pk1 = reinterpret_cast<const device uint2*>(w1)[c];
        float sc1 = mxfp_ue8m0_to_float(s1[sg]);
        half d1 = dot(mxfp_decode_fp4_u16(ushort(pk1.x)), x0) + dot(mxfp_decode_fp4_u16(ushort(pk1.x >> 16)), x1)
                + dot(mxfp_decode_fp4_u16(ushort(pk1.y)), x2) + dot(mxfp_decode_fp4_u16(ushort(pk1.y >> 16)), x3);
        acc1 = fma(float(d1), sc1, acc1);

        uint2 pk2 = reinterpret_cast<const device uint2*>(w2)[c];
        float sc2 = mxfp_ue8m0_to_float(s2[sg]);
        half d2 = dot(mxfp_decode_fp4_u16(ushort(pk2.x)), x0) + dot(mxfp_decode_fp4_u16(ushort(pk2.x >> 16)), x1)
                + dot(mxfp_decode_fp4_u16(ushort(pk2.y)), x2) + dot(mxfp_decode_fp4_u16(ushort(pk2.y >> 16)), x3);
        acc2 = fma(float(d2), sc2, acc2);

        uint2 pk3 = reinterpret_cast<const device uint2*>(w3)[c];
        float sc3 = mxfp_ue8m0_to_float(s3[sg]);
        half d3 = dot(mxfp_decode_fp4_u16(ushort(pk3.x)), x0) + dot(mxfp_decode_fp4_u16(ushort(pk3.x >> 16)), x1)
                + dot(mxfp_decode_fp4_u16(ushort(pk3.y)), x2) + dot(mxfp_decode_fp4_u16(ushort(pk3.y >> 16)), x3);
        acc3 = fma(float(d3), sc3, acc3);
    }

    float y0 = simd_sum(acc0);
    float y1 = simd_sum(acc1);
    float y2 = simd_sum(acc2);
    float y3 = simd_sum(acc3);
    if (lane == 0u) {
        ulong out_base = ulong(m) * p.N + row0;
        C[out_base + 0u] = f32_to_bf16(y0);
        if (row0 + 1u < p.N) C[out_base + 1u] = f32_to_bf16(y1);
        if (row0 + 2u < p.N) C[out_base + 2u] = f32_to_bf16(y2);
        if (row0 + 3u < p.N) C[out_base + 3u] = f32_to_bf16(y3);
    }
}

// Multi-M (2 <= M <= 8) 2-row/SIMD MXFP4 kernel: reads & decodes W/S ONCE across all M tokens!
// Zero threadgroup memory, zero barriers, full core occupancy even for small N (256..2048).
// Portable across Metal 2.4 / 3.1 / 3.2 / 4.0 / 4.1 (M1–M5+).
// Grid: (ceil(N / 8), 1, 1) threadgroups, Threadgroup: (128, 1, 1).
kernel void mxfp4_simt_m8_bf16(
    const device bf16_t* A [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    device bf16_t* C [[buffer(3)]],
    constant MxfpMatParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid * 4u + sgid) * 2u;
    if (row0 >= p.N) return;
    uint m_lim = min(p.M, 8u);
    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.N - 1u);
    bool has_r1 = (row0 + 1u) < p.N;

    uint K = p.K;
    ulong w_stride = ulong(K) >> 1;
    ulong s_stride = ulong(K) >> 5;
    const device uchar* w0 = W + ulong(r0) * w_stride;
    const device uchar* w1 = W + ulong(r1) * w_stride;
    const device uchar* s0 = S + ulong(r0) * s_stride;
    const device uchar* s1 = S + ulong(r1) * s_stride;

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint chunks16 = K >> 4;
    for (uint c = lane; c < chunks16; c += 32u) {
        uint k_off = c << 4;
        uint sg = c >> 1;
        uint2 pk0 = reinterpret_cast<const device uint2*>(w0)[c];
        float sc0 = mxfp_ue8m0_to_float(s0[sg]);
        half4 f00 = mxfp_decode_fp4_u16(ushort(pk0.x));
        half4 f01 = mxfp_decode_fp4_u16(ushort(pk0.x >> 16));
        half4 f02 = mxfp_decode_fp4_u16(ushort(pk0.y));
        half4 f03 = mxfp_decode_fp4_u16(ushort(pk0.y >> 16));

        uint2 pk1 = has_r1 ? reinterpret_cast<const device uint2*>(w1)[c] : uint2(0u);
        float sc1 = has_r1 ? mxfp_ue8m0_to_float(s1[sg]) : 0.0f;
        half4 f10 = mxfp_decode_fp4_u16(ushort(pk1.x));
        half4 f11 = mxfp_decode_fp4_u16(ushort(pk1.x >> 16));
        half4 f12 = mxfp_decode_fp4_u16(ushort(pk1.y));
        half4 f13 = mxfp_decode_fp4_u16(ushort(pk1.y >> 16));

        for (uint m = 0u; m < m_lim; ++m) {
            const device bf16_t* a_row = A + ulong(m) * K + k_off;
            half4 x0 = half4(bf16x4_to_f32x4(a_row + 0));
            half4 x1 = half4(bf16x4_to_f32x4(a_row + 4));
            half4 x2 = half4(bf16x4_to_f32x4(a_row + 8));
            half4 x3 = half4(bf16x4_to_f32x4(a_row + 12));
            half d0 = dot(f00, x0) + dot(f01, x1) + dot(f02, x2) + dot(f03, x3);
            acc0[m] = fma(float(d0), sc0, acc0[m]);
            if (has_r1) {
                half d1 = dot(f10, x0) + dot(f11, x1) + dot(f12, x2) + dot(f13, x3);
                acc1[m] = fma(float(d1), sc1, acc1[m]);
            }
        }
    }

    for (uint m = 0u; m < m_lim; ++m) {
        float y0 = simd_sum(acc0[m]);
        float y1 = has_r1 ? simd_sum(acc1[m]) : 0.0f;
        if (lane == 0u) {
            C[ulong(m) * p.N + r0] = f32_to_bf16(y0);
            if (has_r1) C[ulong(m) * p.N + r1] = f32_to_bf16(y1);
        }
    }
}

kernel void mxfp8_simt_q512_bf16(
    const device bf16_t* A [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    device bf16_t* C [[buffer(3)]],
    constant MxfpMatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid.x * 4u + sgid) * 4u;
    uint m = tgid.y;
    if (row0 >= p.N || m >= p.M) return;

    uint K = p.K;
    ulong s_stride = ulong(K) >> 5;
    const device bf16_t* a_row = A + ulong(m) * K;
    const device uchar* w0 = W + ulong(min(row0 + 0u, p.N - 1u)) * K;
    const device uchar* w1 = W + ulong(min(row0 + 1u, p.N - 1u)) * K;
    const device uchar* w2 = W + ulong(min(row0 + 2u, p.N - 1u)) * K;
    const device uchar* w3 = W + ulong(min(row0 + 3u, p.N - 1u)) * K;
    const device uchar* s0 = S + ulong(min(row0 + 0u, p.N - 1u)) * s_stride;
    const device uchar* s1 = S + ulong(min(row0 + 1u, p.N - 1u)) * s_stride;
    const device uchar* s2 = S + ulong(min(row0 + 2u, p.N - 1u)) * s_stride;
    const device uchar* s3 = S + ulong(min(row0 + 3u, p.N - 1u)) * s_stride;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint chunks16 = K >> 4;
    for (uint c = lane; c < chunks16; c += 32u) {
        uint k_off = c << 4;
        half4 x0 = half4(bf16x4_to_f32x4(a_row + k_off + 0));
        half4 x1 = half4(bf16x4_to_f32x4(a_row + k_off + 4));
        half4 x2 = half4(bf16x4_to_f32x4(a_row + k_off + 8));
        half4 x3 = half4(bf16x4_to_f32x4(a_row + k_off + 12));
        uint sg = c >> 1;

        uint4 pk0 = reinterpret_cast<const device uint4*>(w0)[c];
        float sc0 = mxfp_ue8m0_to_float(s0[sg]);
        half d0 = dot(mxfp_decode_fp8_u32(pk0.x), x0) + dot(mxfp_decode_fp8_u32(pk0.y), x1)
                + dot(mxfp_decode_fp8_u32(pk0.z), x2) + dot(mxfp_decode_fp8_u32(pk0.w), x3);
        acc0 = fma(float(d0), sc0, acc0);

        uint4 pk1 = reinterpret_cast<const device uint4*>(w1)[c];
        float sc1 = mxfp_ue8m0_to_float(s1[sg]);
        half d1 = dot(mxfp_decode_fp8_u32(pk1.x), x0) + dot(mxfp_decode_fp8_u32(pk1.y), x1)
                + dot(mxfp_decode_fp8_u32(pk1.z), x2) + dot(mxfp_decode_fp8_u32(pk1.w), x3);
        acc1 = fma(float(d1), sc1, acc1);

        uint4 pk2 = reinterpret_cast<const device uint4*>(w2)[c];
        float sc2 = mxfp_ue8m0_to_float(s2[sg]);
        half d2 = dot(mxfp_decode_fp8_u32(pk2.x), x0) + dot(mxfp_decode_fp8_u32(pk2.y), x1)
                + dot(mxfp_decode_fp8_u32(pk2.z), x2) + dot(mxfp_decode_fp8_u32(pk2.w), x3);
        acc2 = fma(float(d2), sc2, acc2);

        uint4 pk3 = reinterpret_cast<const device uint4*>(w3)[c];
        float sc3 = mxfp_ue8m0_to_float(s3[sg]);
        half d3 = dot(mxfp_decode_fp8_u32(pk3.x), x0) + dot(mxfp_decode_fp8_u32(pk3.y), x1)
                + dot(mxfp_decode_fp8_u32(pk3.z), x2) + dot(mxfp_decode_fp8_u32(pk3.w), x3);
        acc3 = fma(float(d3), sc3, acc3);
    }

    float y0 = simd_sum(acc0);
    float y1 = simd_sum(acc1);
    float y2 = simd_sum(acc2);
    float y3 = simd_sum(acc3);
    if (lane == 0u) {
        ulong out_base = ulong(m) * p.N + row0;
        C[out_base + 0u] = f32_to_bf16(y0);
        if (row0 + 1u < p.N) C[out_base + 1u] = f32_to_bf16(y1);
        if (row0 + 2u < p.N) C[out_base + 2u] = f32_to_bf16(y2);
        if (row0 + 3u < p.N) C[out_base + 3u] = f32_to_bf16(y3);
    }
}

kernel void int4_row_simt_q512_bf16(
    const device bf16_t* A [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device float* S [[buffer(2)]],
    device bf16_t* C [[buffer(3)]],
    constant MxfpMatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid.x * 4u + sgid) * 4u;
    uint m = tgid.y;
    if (row0 >= p.N || m >= p.M) return;

    uint K = p.K;
    ulong w_stride = ulong(K) >> 1;
    const device bf16_t* a_row = A + ulong(m) * K;
    const device uchar* w0 = W + ulong(min(row0 + 0u, p.N - 1u)) * w_stride;
    const device uchar* w1 = W + ulong(min(row0 + 1u, p.N - 1u)) * w_stride;
    const device uchar* w2 = W + ulong(min(row0 + 2u, p.N - 1u)) * w_stride;
    const device uchar* w3 = W + ulong(min(row0 + 3u, p.N - 1u)) * w_stride;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint chunks16 = K >> 4;
    for (uint c = lane; c < chunks16; c += 32u) {
        uint k_off = c << 4;
        half4 x0 = half4(bf16x4_to_f32x4(a_row + k_off + 0));
        half4 x1 = half4(bf16x4_to_f32x4(a_row + k_off + 4));
        half4 x2 = half4(bf16x4_to_f32x4(a_row + k_off + 8));
        half4 x3 = half4(bf16x4_to_f32x4(a_row + k_off + 12));

        uint2 pk0 = reinterpret_cast<const device uint2*>(w0)[c];
        acc0 += float(dot(mxfp_decode_i4_u16(ushort(pk0.x)), x0) + dot(mxfp_decode_i4_u16(ushort(pk0.x >> 16)), x1)
                    + dot(mxfp_decode_i4_u16(ushort(pk0.y)), x2) + dot(mxfp_decode_i4_u16(ushort(pk0.y >> 16)), x3));
        uint2 pk1 = reinterpret_cast<const device uint2*>(w1)[c];
        acc1 += float(dot(mxfp_decode_i4_u16(ushort(pk1.x)), x0) + dot(mxfp_decode_i4_u16(ushort(pk1.x >> 16)), x1)
                    + dot(mxfp_decode_i4_u16(ushort(pk1.y)), x2) + dot(mxfp_decode_i4_u16(ushort(pk1.y >> 16)), x3));
        uint2 pk2 = reinterpret_cast<const device uint2*>(w2)[c];
        acc2 += float(dot(mxfp_decode_i4_u16(ushort(pk2.x)), x0) + dot(mxfp_decode_i4_u16(ushort(pk2.x >> 16)), x1)
                    + dot(mxfp_decode_i4_u16(ushort(pk2.y)), x2) + dot(mxfp_decode_i4_u16(ushort(pk2.y >> 16)), x3));
        uint2 pk3 = reinterpret_cast<const device uint2*>(w3)[c];
        acc3 += float(dot(mxfp_decode_i4_u16(ushort(pk3.x)), x0) + dot(mxfp_decode_i4_u16(ushort(pk3.x >> 16)), x1)
                    + dot(mxfp_decode_i4_u16(ushort(pk3.y)), x2) + dot(mxfp_decode_i4_u16(ushort(pk3.y >> 16)), x3));
    }

    float y0 = simd_sum(acc0) * S[min(row0 + 0u, p.N - 1u)];
    float y1 = simd_sum(acc1) * S[min(row0 + 1u, p.N - 1u)];
    float y2 = simd_sum(acc2) * S[min(row0 + 2u, p.N - 1u)];
    float y3 = simd_sum(acc3) * S[min(row0 + 3u, p.N - 1u)];
    if (lane == 0u) {
        ulong out_base = ulong(m) * p.N + row0;
        C[out_base + 0u] = f32_to_bf16(y0);
        if (row0 + 1u < p.N) C[out_base + 1u] = f32_to_bf16(y1);
        if (row0 + 2u < p.N) C[out_base + 2u] = f32_to_bf16(y2);
        if (row0 + 3u < p.N) C[out_base + 3u] = f32_to_bf16(y3);
    }
}

// Portable fused MXFP4 SwiGLU (2 rows/SIMD, 16 elems/lane = 512 cols/iter) for M1-M4 / decode.
// Grid: (ceil(N / 8), M, 1) threadgroups, Threadgroup: (128, 1, 1).
kernel void mxfp4_simt_swiglu_bf16(
    const device bf16_t* A [[buffer(0)]],
    const device uchar* WG [[buffer(1)]],
    const device uchar* SG [[buffer(2)]],
    const device uchar* WU [[buffer(3)]],
    const device uchar* SU [[buffer(4)]],
    device bf16_t* Y [[buffer(5)]],
    constant MxfpMatParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row0 = (tgid.x * 4u + sgid) * 2u;
    uint m = tgid.y;
    if (row0 >= p.N || m >= p.M) return;

    uint K = p.K;
    ulong w_stride = ulong(K) >> 1;
    ulong s_stride = ulong(K) >> 5;
    const device bf16_t* a_row = A + ulong(m) * K;
    uint r0 = min(row0, p.N - 1u);
    uint r1 = min(row0 + 1u, p.N - 1u);

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    uint chunks16 = K >> 4;
    for (uint c = lane; c < chunks16; c += 32u) {
        uint k_off = c << 4;
        half4 x0 = half4(bf16x4_to_f32x4(a_row + k_off + 0));
        half4 x1 = half4(bf16x4_to_f32x4(a_row + k_off + 4));
        half4 x2 = half4(bf16x4_to_f32x4(a_row + k_off + 8));
        half4 x3 = half4(bf16x4_to_f32x4(a_row + k_off + 12));
        uint sg = c >> 1;

        uint2 pg0 = reinterpret_cast<const device uint2*>(WG + ulong(r0) * w_stride)[c];
        float scg0 = mxfp_ue8m0_to_float(SG[ulong(r0) * s_stride + sg]);
        g0 = fma(float(dot(mxfp_decode_fp4_u16(ushort(pg0.x)), x0) + dot(mxfp_decode_fp4_u16(ushort(pg0.x >> 16)), x1)
                     + dot(mxfp_decode_fp4_u16(ushort(pg0.y)), x2) + dot(mxfp_decode_fp4_u16(ushort(pg0.y >> 16)), x3)), scg0, g0);

        uint2 pu0 = reinterpret_cast<const device uint2*>(WU + ulong(r0) * w_stride)[c];
        float scu0 = mxfp_ue8m0_to_float(SU[ulong(r0) * s_stride + sg]);
        u0 = fma(float(dot(mxfp_decode_fp4_u16(ushort(pu0.x)), x0) + dot(mxfp_decode_fp4_u16(ushort(pu0.x >> 16)), x1)
                     + dot(mxfp_decode_fp4_u16(ushort(pu0.y)), x2) + dot(mxfp_decode_fp4_u16(ushort(pu0.y >> 16)), x3)), scu0, u0);

        uint2 pg1 = reinterpret_cast<const device uint2*>(WG + ulong(r1) * w_stride)[c];
        float scg1 = mxfp_ue8m0_to_float(SG[ulong(r1) * s_stride + sg]);
        g1 = fma(float(dot(mxfp_decode_fp4_u16(ushort(pg1.x)), x0) + dot(mxfp_decode_fp4_u16(ushort(pg1.x >> 16)), x1)
                     + dot(mxfp_decode_fp4_u16(ushort(pg1.y)), x2) + dot(mxfp_decode_fp4_u16(ushort(pg1.y >> 16)), x3)), scg1, g1);

        uint2 pu1 = reinterpret_cast<const device uint2*>(WU + ulong(r1) * w_stride)[c];
        float scu1 = mxfp_ue8m0_to_float(SU[ulong(r1) * s_stride + sg]);
        u1 = fma(float(dot(mxfp_decode_fp4_u16(ushort(pu1.x)), x0) + dot(mxfp_decode_fp4_u16(ushort(pu1.x >> 16)), x1)
                     + dot(mxfp_decode_fp4_u16(ushort(pu1.y)), x2) + dot(mxfp_decode_fp4_u16(ushort(pu1.y >> 16)), x3)), scu1, u1);
    }

    float y0 = mxfp_silu(simd_sum(g0)) * simd_sum(u0);
    float y1 = mxfp_silu(simd_sum(g1)) * simd_sum(u1);
    if (lane == 0u) {
        ulong out_base = ulong(m) * p.N + row0;
        Y[out_base] = f32_to_bf16(y0);
        if (row0 + 1u < p.N) Y[out_base + 1u] = f32_to_bf16(y1);
    }
}

// ============================================================================
// 3. METAL 4.1 HARDWARE MULTI-PLANE MXFP4 / MXFP8 / W4A8 NAX KERNELS
//    Zero software weight dequantization, zero external scratch buffers!
//    BF16 activations cast/quantize on-chip into TG SRAM (2-8 KiB) while weights
//    stream directly from device L2/HBM into hardware NAX multi-plane units.
// ============================================================================
#if __METAL_VERSION__ >= 410 && defined(__HAVE_TENSOR__) && defined(__HAVE_TENSOR_MULTIPLANE__) && defined(__HAVE_PACKED_NUMERIC__)

template <class WType, int WBits, int BM, int BN>
inline void mxfp_nax_wa16_bf16_impl(
    const device bfloat* A,
    device uchar* W,
    device uchar* WS,
    device bfloat* C,
    constant MxfpMatParams& p,
    threadgroup half* A_tg,
    uint2 tgid,
    uint tid
) {
    constexpr int BK = 64;
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;

    int K = int(p.K), N = int(p.N);
    auto b_scales = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(
        WS + ulong(n0) * (K >> 5));
    using WPtr = typename tensor<device WType, dextents<int, 2>, tensor_inline,
                                 tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>::data_handle_type;
    ulong w_row_bytes = (WBits == 4) ? (ulong(K) >> 1) : ulong(K);
    auto tB_full = tensor<device WType, dextents<int, 2>, tensor_inline,
                          tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(W + ulong(n0) * w_row_bytes),
        dextents<int, 2>(K, n_rem), b_scales);
    auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        A_tg, dextents<int, 2>(BK, m_rem), array<int, 2>{1, BK});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tB0 = tB_full.template slice<BK, dynamic_extent>(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    int total_v4 = m_rem * (BK / 4);
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int idx = int(tid); idx < total_v4; idx += 128) {
            int r = idx / (BK / 4);
            int c4 = (idx % (BK / 4)) * 4;
            bfloat4 v = *reinterpret_cast<const device bfloat4*>(A + ulong(m0 + r) * K + k0 + c4);
            *reinterpret_cast<threadgroup half4*>(A_tg + r * BK + c4) = half4(float4(v));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tB_tile = tB_full.template slice<BK, dynamic_extent>(k0, 0);
        op.run(tA, tB_tile, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int r = m0 + idx[1], col = n0 + idx[0];
            if (r < int(p.M) && col < N) {
                C[ulong(r) * N + col] = bfloat(cT[i]);
            }
        }
    }
}

kernel void mxfp4_nax_16x64_bf16(
    const device bfloat* A [[buffer(0)]],
    device uchar* W [[buffer(1)]],
    device uchar* WS [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant MxfpMatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half A_tg[16 * 64];
    mxfp_nax_wa16_bf16_impl<metal_fp4_e2m1_format, 4, 16, 64>(A, W, WS, C, p, A_tg, tgid, tid);
}

kernel void mxfp4_nax_64x64_bf16(
    const device bfloat* A [[buffer(0)]],
    device uchar* W [[buffer(1)]],
    device uchar* WS [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant MxfpMatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half A_tg[64 * 64];
    mxfp_nax_wa16_bf16_impl<metal_fp4_e2m1_format, 4, 64, 64>(A, W, WS, C, p, A_tg, tgid, tid);
}

kernel void mxfp8_nax_16x64_bf16(
    const device bfloat* A [[buffer(0)]],
    device uchar* W [[buffer(1)]],
    device uchar* WS [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant MxfpMatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half A_tg[16 * 64];
    mxfp_nax_wa16_bf16_impl<metal_fp8_e4m3_format, 8, 16, 64>(A, W, WS, C, p, A_tg, tgid, tid);
}

kernel void mxfp8_nax_64x64_bf16(
    const device bfloat* A [[buffer(0)]],
    device uchar* W [[buffer(1)]],
    device uchar* WS [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant MxfpMatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half A_tg[64 * 64];
    mxfp_nax_wa16_bf16_impl<metal_fp8_e4m3_format, 8, 64, 64>(A, W, WS, C, p, A_tg, tgid, tid);
}

// Hardware W4A8: INT8 x INT4 -> INT32 NAX (~90 TOPS on M5 Max!) with on-chip dynamic per-row
// INT8 activation quantization and register cooperative_tensor<int32_t> accumulator (only 4.5 KiB
// TG SRAM, zero C_tg read-modify-write, zero scratch buffer!).
kernel void int4_row_nax_w4a8_64x64_bf16(
    const device bfloat* A [[buffer(0)]],
    device uchar* W [[buffer(1)]],
    const device float* SW [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant MxfpMatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 64, BN = 64, BK = 64;
    threadgroup int8_t A_tg[BM * BK];
    threadgroup float SA_tg[BM];
    threadgroup float INV_SA_tg[BM];

    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;

    int K = int(p.K), N = int(p.N);

    // 1. Compute dynamic per-row INT8 activation scale across K (64 rows / 128 threads -> 2 threads/row).
    int row_pair = int(tid >> 1);
    int half_lane = int(tid & 1u);
    float local_max = 0.0f;
    if (row_pair < m_rem) {
        const device bfloat* a_row = A + ulong(m0 + row_pair) * K;
        for (int k = half_lane * 4; k < K; k += 8) {
            float4 v = fabs(float4(*reinterpret_cast<const device bfloat4*>(a_row + k)));
            local_max = max(local_max, max(max(v.x, v.y), max(v.z, v.w)));
        }
    }
    float pair_max = max(local_max, simd_shuffle_xor(local_max, 1u));
    if (half_lane == 0 && row_pair < m_rem) {
        float sc = pair_max > 0.0f ? (pair_max / 127.0f) : 1.0f;
        SA_tg[row_pair] = sc;
        INV_SA_tg[row_pair] = 1.0f / sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using BPtr = typename tensor<device int4b_format, dextents<int, 2>, tensor_inline>::data_handle_type;
    auto tB_full = tensor<device int4b_format, dextents<int, 2>, tensor_inline>(
        reinterpret_cast<BPtr>(W + ulong(n0) * (K >> 1)), dextents<int, 2>(K, n_rem));
    auto tA = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
        A_tg, dextents<int, 2>(BK, m_rem), array<int, 2>{1, BK});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tB0 = tB_full.slice<BK, dynamic_extent>(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), int32_t>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0;
    }

    int total_v4 = m_rem * (BK / 4);
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int idx = int(tid); idx < total_v4; idx += 128) {
            int r = idx / (BK / 4);
            int c4 = (idx % (BK / 4)) * 4;
            float inv_s = INV_SA_tg[r];
            float4 v = float4(*reinterpret_cast<const device bfloat4*>(A + ulong(m0 + r) * K + k0 + c4)) * inv_s;
            *reinterpret_cast<threadgroup char4*>(A_tg + r * BK + c4) = char4(clamp(rint(v), -127.0f, 127.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tB_tile = tB_full.slice<BK, dynamic_extent>(k0, 0);
        op.run(tA, tB_tile, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int r = idx[1], col = n0 + idx[0];
            if (r < m_rem && col < N) {
                C[ulong(m0 + r) * N + col] = bfloat(float(cT[i]) * (SA_tg[r] * SW[col]));
            }
        }
    }
}

// Fast vectorized pre-pass: BF16 [M, K] -> FP16 [M, K] once per matmul so Metal 4.1 hardware
// multi-plane MXFP4/MXFP8 NAX reads `device half` directly with 0 B TG SRAM and 0 barriers!
kernel void mxfp_cast_bf16_to_f16(
    const device bfloat* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& total_v4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total_v4) return;
    bfloat4 v = reinterpret_cast<const device bfloat4*>(src)[gid];
    reinterpret_cast<device half4*>(dst)[gid] = half4(float4(v));
}

// Fast coalesced pre-pass: BF16 [M, K] -> INT8 [M, K] + per-row scale SA [M] once per matmul
// (1 simdgroup = 32 threads per row) so Metal 4.1 W4A8 NAX runs with 0 B TG SRAM and 0 barriers!
kernel void mxfp_quant_bf16_to_i8_row(
    const device bfloat* src [[buffer(0)]],
    device int8_t* dst [[buffer(1)]],
    device float* scales [[buffer(2)]],
    constant MxfpMatParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid;
    if (row >= p.M) return;
    uint K = p.K;
    uint chunks4 = K >> 2;
    const device bfloat4* s4 = reinterpret_cast<const device bfloat4*>(src + ulong(row) * K);
    float lmax = 0.0f;
    for (uint c = lane; c < chunks4; c += 32u) {
        float4 v = fabs(float4(s4[c]));
        lmax = max(lmax, max(max(v.x, v.y), max(v.z, v.w)));
    }
    float rmax = simd_max(lmax);
    float sc = rmax > 0.0f ? (rmax / 127.0f) : 1.0f;
    float inv_sc = 1.0f / sc;
    if (lane == 0u) scales[row] = sc;
    device char4* d4 = reinterpret_cast<device char4*>(dst + ulong(row) * K);
    for (uint c = lane; c < chunks4; c += 32u) {
        float4 v = float4(s4[c]) * inv_sc;
        d4[c] = char4(clamp(rint(v), -127.0f, 127.0f));
    }
}

// Zero-TG-SRAM, zero-barrier direct-device Metal 4.1 hardware multi-plane MXFP4/MXFP8 NAX!
template <class WType, int WBits, int BM, int BN>
inline void mxfp_nax_wa16_f16_direct_impl(
    device half* A,
    device uchar* W,
    device uchar* WS,
    device bfloat* C,
    constant MxfpMatParams& p,
    uint2 tgid
) {
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;

    int K = int(p.K), N = int(p.N);
    auto b_scales = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(
        WS + ulong(n0) * (K >> 5));
    using WPtr = typename tensor<device WType, dextents<int, 2>, tensor_inline,
                                 tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>::data_handle_type;
    ulong w_row_bytes = (WBits == 4) ? (ulong(K) >> 1) : ulong(K);
    auto tA_full = tensor<device half, dextents<int, 2>, tensor_inline>(
        A + ulong(m0) * K, dextents<int, 2>(K, m_rem));
    auto tB_full = tensor<device WType, dextents<int, 2>, tensor_inline,
                          tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(W + ulong(n0) * w_row_bytes),
        dextents<int, 2>(K, n_rem), b_scales);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, dynamic_extent, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA_full), decltype(tB_full), float>();
    op.run(tA_full, tB_full, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int r = m0 + idx[1], col = n0 + idx[0];
            if (r < int(p.M) && col < N) {
                C[ulong(r) * N + col] = bfloat(cT[i]);
            }
        }
    }
}

kernel void mxfp4_nax_64x64_f16_direct(
    device half* A [[buffer(0)]],
    device uchar* W [[buffer(1)]],
    device uchar* WS [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant MxfpMatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    mxfp_nax_wa16_f16_direct_impl<metal_fp4_e2m1_format, 4, 64, 64>(A, W, WS, C, p, tgid);
}

kernel void mxfp8_nax_64x64_f16_direct(
    device half* A [[buffer(0)]],
    device uchar* W [[buffer(1)]],
    device uchar* WS [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant MxfpMatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    mxfp_nax_wa16_f16_direct_impl<metal_fp8_e4m3_format, 8, 64, 64>(A, W, WS, C, p, tgid);
}

// Zero-TG-SRAM, zero-barrier direct-device Metal 4.1 90-TOPS W4A8 NAX (`device int8_t x int4b`)!
template <int BM, int BN>
inline void int4_row_nax_w4a8_i8_direct_impl(
    device int8_t* A,
    const device float* SA,
    device uchar* W,
    const device float* SW,
    device bfloat* C,
    constant MxfpMatParams& p,
    uint2 tgid
) {
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;

    int K = int(p.K), N = int(p.N);
    auto tA_full = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
        A + ulong(m0) * K, dextents<int, 2>(K, m_rem));
    using BPtr = typename tensor<device int4b_format, dextents<int, 2>, tensor_inline>::data_handle_type;
    auto tB_full = tensor<device int4b_format, dextents<int, 2>, tensor_inline>(
        reinterpret_cast<BPtr>(W + ulong(n0) * (K >> 1)), dextents<int, 2>(K, n_rem));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, dynamic_extent, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA_full), decltype(tB_full), int32_t>();
    op.run(tA_full, tB_full, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int r = m0 + idx[1], col = n0 + idx[0];
            if (r < int(p.M) && col < N) {
                C[ulong(r) * N + col] = bfloat(float(cT[i]) * (SA[r] * SW[col]));
            }
        }
    }
}

kernel void int4_row_nax_w4a8_16x64_i8_direct(
    device int8_t* A [[buffer(0)]],
    const device float* SA [[buffer(1)]],
    device uchar* W [[buffer(2)]],
    const device float* SW [[buffer(3)]],
    device bfloat* C [[buffer(4)]],
    constant MxfpMatParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    int4_row_nax_w4a8_i8_direct_impl<16, 64>(A, SA, W, SW, C, p, tgid);
}

kernel void int4_row_nax_w4a8_64x64_i8_direct(
    device int8_t* A [[buffer(0)]],
    const device float* SA [[buffer(1)]],
    device uchar* W [[buffer(2)]],
    const device float* SW [[buffer(3)]],
    device bfloat* C [[buffer(4)]],
    constant MxfpMatParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    int4_row_nax_w4a8_i8_direct_impl<64, 64>(A, SA, W, SW, C, p, tgid);
}

// Hardware Fused SwiGLU directly over dual MXFP4 gate & up planes (zero intermediate scratch!).
template <int BM, int BN>
inline void mxfp4_nax_swiglu_bf16_impl(
    const device bfloat* A,
    device uchar* WG,
    device uchar* SG,
    device uchar* WU,
    device uchar* SU,
    device bfloat* Y,
    constant MxfpMatParams& p,
    threadgroup half* A_tg,
    uint2 tgid,
    uint tid
) {
    constexpr int BK = 64;
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;

    int K = int(p.K), N = int(p.N);
    auto sg_sc = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(
        SG + ulong(n0) * (K >> 5));
    auto su_sc = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(
        SU + ulong(n0) * (K >> 5));
    using WPtr = typename tensor<device metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline,
                                 tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>::data_handle_type;
    ulong rb = ulong(K) >> 1;
    auto tG_full = tensor<device metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline,
                          tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(WG + ulong(n0) * rb), dextents<int, 2>(K, n_rem), sg_sc);
    auto tU_full = tensor<device metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline,
                          tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(WU + ulong(n0) * rb), dextents<int, 2>(K, n_rem), su_sc);
    auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        A_tg, dextents<int, 2>(BK, m_rem), array<int, 2>{1, BK});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tG0 = tG_full.slice<BK, dynamic_extent>(0, 0);
    auto cG = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG0), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            cG[i] = 0.0f;
            cU[i] = 0.0f;
        }
    }

    int total_v4 = m_rem * (BK / 4);
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int idx = int(tid); idx < total_v4; idx += 128) {
            int r = idx / (BK / 4);
            int c4 = (idx % (BK / 4)) * 4;
            bfloat4 v = *reinterpret_cast<const device bfloat4*>(A + ulong(m0 + r) * K + k0 + c4);
            *reinterpret_cast<threadgroup half4*>(A_tg + r * BK + c4) = half4(float4(v));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tG_tile = tG_full.slice<BK, dynamic_extent>(k0, 0);
        auto tU_tile = tU_full.slice<BK, dynamic_extent>(k0, 0);
        op.run(tA, tG_tile, cG);
        op.run(tA, tU_tile, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            int r = m0 + idx[1], col = n0 + idx[0];
            if (r < int(p.M) && col < N) {
                Y[ulong(r) * N + col] = bfloat(mxfp_silu(cG[i]) * cU[i]);
            }
        }
    }
}

kernel void mxfp4_nax_swiglu_16x64_bf16(
    const device bfloat* A [[buffer(0)]],
    device uchar* WG [[buffer(1)]],
    device uchar* SG [[buffer(2)]],
    device uchar* WU [[buffer(3)]],
    device uchar* SU [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],
    constant MxfpMatParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half A_tg[16 * 64];
    mxfp4_nax_swiglu_bf16_impl<16, 64>(A, WG, SG, WU, SU, Y, p, A_tg, tgid, tid);
}

kernel void mxfp4_nax_swiglu_64x64_bf16(
    const device bfloat* A [[buffer(0)]],
    device uchar* WG [[buffer(1)]],
    device uchar* SG [[buffer(2)]],
    device uchar* WU [[buffer(3)]],
    device uchar* SU [[buffer(4)]],
    device bfloat* Y [[buffer(5)]],
    constant MxfpMatParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half A_tg[64 * 64];
    mxfp4_nax_swiglu_bf16_impl<64, 64>(A, WG, SG, WU, SU, Y, p, A_tg, tgid, tid);
}
#endif

// ============================================================================
// 4. MXFP4 ROUTED MoE KERNELS (`clade:DES-474` Phase 2)
//    Zero bias buffers (-12.5% bandwidth vs 4-bit affine), portable across M1-M5+
//    for S=1 decode and S=2..16 deduplicated compact verify, plus direct Metal 4.1
//    hardware multi-plane FP4 NAX for S>=17 grouped prefill!
// ============================================================================

struct MoeMxParams {
    uint S;
    uint D;
    uint I;
    uint E;
    uint top_k;
    uint G;
};

// 4a. S=1 decode fused MXFP4 `gate_proj + up_proj + SwiGLU` (2 rows/SIMD, 16-elem/lane).
// Grid: (32, ceil(I/2) rounded to 4, S * top_k), Threadgroup: (32, 4, 1).
kernel void moe_gate_up_swiglu_mxfp4(
    const device bf16_t* x [[buffer(0)]],
    const device int* top_idx [[buffer(1)]],
    const device uchar* gate_w [[buffer(2)]],
    const device uchar* gate_s [[buffer(3)]],
    const device uchar* up_w [[buffer(4)]],
    const device uchar* up_s [[buffer(5)]],
    device bf16_t* inter_out [[buffer(6)]],
    constant MoeMxParams& p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint row0 = gid.y * 2u;
    uint slot = gid.z;
    if (row0 >= p.I || slot >= p.S * p.top_k) return;
    uint tok = slot / p.top_k;
    uint expert = uint(top_idx[slot]);
    if (expert >= p.E) return;

    uint K = p.D;
    ulong w_row_bytes = ulong(K) >> 1;
    ulong s_row_bytes = ulong(K) >> 5;
    ulong ew_off = ulong(expert) * ulong(p.I) * w_row_bytes;
    ulong es_off = ulong(expert) * ulong(p.I) * s_row_bytes;

    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.I - 1u);
    const device bf16_t* x_row = x + ulong(tok) * K;
    const device uchar* gw0 = gate_w + ew_off + ulong(r0) * w_row_bytes;
    const device uchar* gw1 = gate_w + ew_off + ulong(r1) * w_row_bytes;
    const device uchar* gs0 = gate_s + es_off + ulong(r0) * s_row_bytes;
    const device uchar* gs1 = gate_s + es_off + ulong(r1) * s_row_bytes;
    const device uchar* uw0 = up_w + ew_off + ulong(r0) * w_row_bytes;
    const device uchar* uw1 = up_w + ew_off + ulong(r1) * w_row_bytes;
    const device uchar* us0 = up_s + es_off + ulong(r0) * s_row_bytes;
    const device uchar* us1 = up_s + es_off + ulong(r1) * s_row_bytes;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    uint chunks16 = K >> 4;
    for (uint c = lane; c < chunks16; c += 32u) {
        uint k_off = c << 4;
        uint sg = c >> 1;
        half4 x0 = half4(bf16x4_to_f32x4(x_row + k_off + 0));
        half4 x1 = half4(bf16x4_to_f32x4(x_row + k_off + 4));
        half4 x2 = half4(bf16x4_to_f32x4(x_row + k_off + 8));
        half4 x3 = half4(bf16x4_to_f32x4(x_row + k_off + 12));

        uint2 pg0 = reinterpret_cast<const device uint2*>(gw0)[c];
        float scg0 = mxfp_ue8m0_to_float(gs0[sg]);
        g0 = fma(float(dot(mxfp_decode_fp4_u16(ushort(pg0.x)), x0)
                     + dot(mxfp_decode_fp4_u16(ushort(pg0.x >> 16)), x1)
                     + dot(mxfp_decode_fp4_u16(ushort(pg0.y)), x2)
                     + dot(mxfp_decode_fp4_u16(ushort(pg0.y >> 16)), x3)), scg0, g0);

        uint2 pu0 = reinterpret_cast<const device uint2*>(uw0)[c];
        float scu0 = mxfp_ue8m0_to_float(us0[sg]);
        u0 = fma(float(dot(mxfp_decode_fp4_u16(ushort(pu0.x)), x0)
                     + dot(mxfp_decode_fp4_u16(ushort(pu0.x >> 16)), x1)
                     + dot(mxfp_decode_fp4_u16(ushort(pu0.y)), x2)
                     + dot(mxfp_decode_fp4_u16(ushort(pu0.y >> 16)), x3)), scu0, u0);

        uint2 pg1 = reinterpret_cast<const device uint2*>(gw1)[c];
        float scg1 = mxfp_ue8m0_to_float(gs1[sg]);
        g1 = fma(float(dot(mxfp_decode_fp4_u16(ushort(pg1.x)), x0)
                     + dot(mxfp_decode_fp4_u16(ushort(pg1.x >> 16)), x1)
                     + dot(mxfp_decode_fp4_u16(ushort(pg1.y)), x2)
                     + dot(mxfp_decode_fp4_u16(ushort(pg1.y >> 16)), x3)), scg1, g1);

        uint2 pu1 = reinterpret_cast<const device uint2*>(uw1)[c];
        float scu1 = mxfp_ue8m0_to_float(us1[sg]);
        u1 = fma(float(dot(mxfp_decode_fp4_u16(ushort(pu1.x)), x0)
                     + dot(mxfp_decode_fp4_u16(ushort(pu1.x >> 16)), x1)
                     + dot(mxfp_decode_fp4_u16(ushort(pu1.y)), x2)
                     + dot(mxfp_decode_fp4_u16(ushort(pu1.y >> 16)), x3)), scu1, u1);
    }

    float y0 = mxfp_silu(simd_sum(g0)) * simd_sum(u0);
    float y1 = mxfp_silu(simd_sum(g1)) * simd_sum(u1);
    if (lane == 0u) {
        ulong out_off = ulong(slot) * p.I + row0;
        inter_out[out_off] = f32_to_bf16(y0);
        if (row0 + 1u < p.I) inter_out[out_off + 1u] = f32_to_bf16(y1);
    }
}

// 4b. S=1 decode fused MXFP4 `down_proj` across all `top_k` experts + `sigmoid(shared_gate) * shared_out`.
// Grid: (32, ceil(D/4) rounded to 4, S), Threadgroup: (32, 4, 1).
kernel void moe_down_combine_mxfp4(
    const device bf16_t* inter [[buffer(0)]],
    const device int* top_idx [[buffer(1)]],
    const device float* top_weights [[buffer(2)]],
    const device uchar* down_w [[buffer(3)]],
    const device uchar* down_s [[buffer(4)]],
    const device bf16_t* shared_out [[buffer(5)]],
    const device bf16_t* shared_gate_logit [[buffer(6)]],
    device bf16_t* out [[buffer(7)]],
    constant MoeMxParams& p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint row0 = gid.y * 4u;
    uint tok = gid.z;
    if (row0 >= p.D || tok >= p.S) return;

    uint K = p.I;
    ulong w_row_bytes = ulong(K) >> 1;
    ulong s_row_bytes = ulong(K) >> 5;
    ulong e_w_stride = ulong(p.D) * w_row_bytes;
    ulong e_s_stride = ulong(p.D) * s_row_bytes;

    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.D - 1u);
    uint r2 = min(row0 + 2u, p.D - 1u);
    uint r3 = min(row0 + 3u, p.D - 1u);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    // Zero-loop fast path for Qwen4 `K == 512`: 16 weights/lane covers all 512 cols in 1 step!
    if (K == 512u) {
        uint k_off = lane << 4;
        uint sg = lane >> 1;
        for (uint ek = 0u; ek < p.top_k; ++ek) {
            uint slot = tok * p.top_k + ek;
            uint expert = uint(top_idx[slot]);
            if (expert >= p.E) continue;
            float w_e = top_weights[slot];
            const device bf16_t* in_row = inter + ulong(slot) * 512u + k_off;
            half4 x0 = half4(bf16x4_to_f32x4(in_row + 0));
            half4 x1 = half4(bf16x4_to_f32x4(in_row + 4));
            half4 x2 = half4(bf16x4_to_f32x4(in_row + 8));
            half4 x3 = half4(bf16x4_to_f32x4(in_row + 12));

            const device uchar* dw_base = down_w + ulong(expert) * e_w_stride;
            const device uchar* ds_base = down_s + ulong(expert) * e_s_stride;

            uint2 p0 = reinterpret_cast<const device uint2*>(dw_base + ulong(r0) * w_row_bytes)[lane];
            float e0 = float(dot(mxfp_decode_fp4_u16(ushort(p0.x)), x0)
                           + dot(mxfp_decode_fp4_u16(ushort(p0.x >> 16)), x1)
                           + dot(mxfp_decode_fp4_u16(ushort(p0.y)), x2)
                           + dot(mxfp_decode_fp4_u16(ushort(p0.y >> 16)), x3))
                       * mxfp_ue8m0_to_float(ds_base[ulong(r0) * s_row_bytes + sg]);

            uint2 p1 = reinterpret_cast<const device uint2*>(dw_base + ulong(r1) * w_row_bytes)[lane];
            float e1 = float(dot(mxfp_decode_fp4_u16(ushort(p1.x)), x0)
                           + dot(mxfp_decode_fp4_u16(ushort(p1.x >> 16)), x1)
                           + dot(mxfp_decode_fp4_u16(ushort(p1.y)), x2)
                           + dot(mxfp_decode_fp4_u16(ushort(p1.y >> 16)), x3))
                       * mxfp_ue8m0_to_float(ds_base[ulong(r1) * s_row_bytes + sg]);

            uint2 p2 = reinterpret_cast<const device uint2*>(dw_base + ulong(r2) * w_row_bytes)[lane];
            float e2 = float(dot(mxfp_decode_fp4_u16(ushort(p2.x)), x0)
                           + dot(mxfp_decode_fp4_u16(ushort(p2.x >> 16)), x1)
                           + dot(mxfp_decode_fp4_u16(ushort(p2.y)), x2)
                           + dot(mxfp_decode_fp4_u16(ushort(p2.y >> 16)), x3))
                       * mxfp_ue8m0_to_float(ds_base[ulong(r2) * s_row_bytes + sg]);

            uint2 p3 = reinterpret_cast<const device uint2*>(dw_base + ulong(r3) * w_row_bytes)[lane];
            float e3 = float(dot(mxfp_decode_fp4_u16(ushort(p3.x)), x0)
                           + dot(mxfp_decode_fp4_u16(ushort(p3.x >> 16)), x1)
                           + dot(mxfp_decode_fp4_u16(ushort(p3.y)), x2)
                           + dot(mxfp_decode_fp4_u16(ushort(p3.y >> 16)), x3))
                       * mxfp_ue8m0_to_float(ds_base[ulong(r3) * s_row_bytes + sg]);

            acc0 = fma(e0, w_e, acc0);
            acc1 = fma(e1, w_e, acc1);
            acc2 = fma(e2, w_e, acc2);
            acc3 = fma(e3, w_e, acc3);
        }
    } else {
        uint chunks16 = K >> 4;
        for (uint ek = 0u; ek < p.top_k; ++ek) {
            uint slot = tok * p.top_k + ek;
            uint expert = uint(top_idx[slot]);
            if (expert >= p.E) continue;
            float w_e = top_weights[slot];
            const device bf16_t* in_row = inter + ulong(slot) * K;
            const device uchar* dw_base = down_w + ulong(expert) * e_w_stride;
            const device uchar* ds_base = down_s + ulong(expert) * e_s_stride;

            float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
            for (uint c = lane; c < chunks16; c += 32u) {
                uint k_off = c << 4;
                uint sg = c >> 1;
                half4 x0 = half4(bf16x4_to_f32x4(in_row + k_off + 0));
                half4 x1 = half4(bf16x4_to_f32x4(in_row + k_off + 4));
                half4 x2 = half4(bf16x4_to_f32x4(in_row + k_off + 8));
                half4 x3 = half4(bf16x4_to_f32x4(in_row + k_off + 12));

                uint2 p0 = reinterpret_cast<const device uint2*>(dw_base + ulong(r0) * w_row_bytes)[c];
                e0 = fma(float(dot(mxfp_decode_fp4_u16(ushort(p0.x)), x0)
                             + dot(mxfp_decode_fp4_u16(ushort(p0.x >> 16)), x1)
                             + dot(mxfp_decode_fp4_u16(ushort(p0.y)), x2)
                             + dot(mxfp_decode_fp4_u16(ushort(p0.y >> 16)), x3)),
                         mxfp_ue8m0_to_float(ds_base[ulong(r0) * s_row_bytes + sg]), e0);

                uint2 p1 = reinterpret_cast<const device uint2*>(dw_base + ulong(r1) * w_row_bytes)[c];
                e1 = fma(float(dot(mxfp_decode_fp4_u16(ushort(p1.x)), x0)
                             + dot(mxfp_decode_fp4_u16(ushort(p1.x >> 16)), x1)
                             + dot(mxfp_decode_fp4_u16(ushort(p1.y)), x2)
                             + dot(mxfp_decode_fp4_u16(ushort(p1.y >> 16)), x3)),
                         mxfp_ue8m0_to_float(ds_base[ulong(r1) * s_row_bytes + sg]), e1);

                uint2 p2 = reinterpret_cast<const device uint2*>(dw_base + ulong(r2) * w_row_bytes)[c];
                e2 = fma(float(dot(mxfp_decode_fp4_u16(ushort(p2.x)), x0)
                             + dot(mxfp_decode_fp4_u16(ushort(p2.x >> 16)), x1)
                             + dot(mxfp_decode_fp4_u16(ushort(p2.y)), x2)
                             + dot(mxfp_decode_fp4_u16(ushort(p2.y >> 16)), x3)),
                         mxfp_ue8m0_to_float(ds_base[ulong(r2) * s_row_bytes + sg]), e2);

                uint2 p3 = reinterpret_cast<const device uint2*>(dw_base + ulong(r3) * w_row_bytes)[c];
                e3 = fma(float(dot(mxfp_decode_fp4_u16(ushort(p3.x)), x0)
                             + dot(mxfp_decode_fp4_u16(ushort(p3.x >> 16)), x1)
                             + dot(mxfp_decode_fp4_u16(ushort(p3.y)), x2)
                             + dot(mxfp_decode_fp4_u16(ushort(p3.y >> 16)), x3)),
                         mxfp_ue8m0_to_float(ds_base[ulong(r3) * s_row_bytes + sg]), e3);
            }
            acc0 = fma(e0, w_e, acc0);
            acc1 = fma(e1, w_e, acc1);
            acc2 = fma(e2, w_e, acc2);
            acc3 = fma(e3, w_e, acc3);
        }
    }

    float y0 = simd_sum(acc0);
    float y1 = simd_sum(acc1);
    float y2 = simd_sum(acc2);
    float y3 = simd_sum(acc3);
    if (lane == 0u) {
        float sg_val = bf16_to_f32(shared_gate_logit[tok]);
        float sh_g = 1.0f / (1.0f + exp(-sg_val));
        ulong base = ulong(tok) * p.D + row0;
        out[base + 0u] = f32_to_bf16(fma(sh_g, bf16_to_f32(shared_out[base + 0u]), y0));
        if (row0 + 1u < p.D) out[base + 1u] = f32_to_bf16(fma(sh_g, bf16_to_f32(shared_out[base + 1u]), y1));
        if (row0 + 2u < p.D) out[base + 2u] = f32_to_bf16(fma(sh_g, bf16_to_f32(shared_out[base + 2u]), y2));
        if (row0 + 3u < p.D) out[base + 3u] = f32_to_bf16(fma(sh_g, bf16_to_f32(shared_out[base + 3u]), y3));
    }
}

// 4c. Compact deduplicated active-expert MXFP4 `gate + up + SwiGLU` (reads expert weight ONCE
//     per batch of up to 4 sharing tokens -> ideal for S=2..16 speculative verify & M1-M4 fallback!).
// Grid: (32, ceil(I/2) rounded to 4, active_experts_cap), Threadgroup: (32, 4, 1).
kernel void moe_compact_qmv_gate_up_mxfp4(
    const device bf16_t* x [[buffer(0)]],
    const device uint* expert_offsets [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device uchar* gate_w [[buffer(3)]],
    const device uchar* gate_s [[buffer(4)]],
    const device uchar* up_w [[buffer(5)]],
    const device uchar* up_s [[buffer(6)]],
    device bf16_t* inter_out [[buffer(7)]],
    constant MoeMxParams& p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint row0 = gid.y * 2u;
    uint num_active = expert_offsets[p.E + 1u];
    if (row0 >= p.I || gid.z >= num_active) return;
    uint expert = expert_offsets[p.E + 2u + gid.z];
    if (expert >= p.E) return;
    uint start = expert_offsets[expert];
    uint end = expert_offsets[expert + 1u];
    if (start >= end) return;

    uint K = p.D;
    ulong w_row_bytes = ulong(K) >> 1;
    ulong s_row_bytes = ulong(K) >> 5;
    ulong ew_off = ulong(expert) * ulong(p.I) * w_row_bytes;
    ulong es_off = ulong(expert) * ulong(p.I) * s_row_bytes;

    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.I - 1u);
    bool has_r1 = (row0 + 1u) < p.I;
    const device uchar* gw0 = gate_w + ew_off + ulong(r0) * w_row_bytes;
    const device uchar* gw1 = gate_w + ew_off + ulong(r1) * w_row_bytes;
    const device uchar* gs0 = gate_s + es_off + ulong(r0) * s_row_bytes;
    const device uchar* gs1 = gate_s + es_off + ulong(r1) * s_row_bytes;
    const device uchar* uw0 = up_w + ew_off + ulong(r0) * w_row_bytes;
    const device uchar* uw1 = up_w + ew_off + ulong(r1) * w_row_bytes;
    const device uchar* us0 = up_s + es_off + ulong(r0) * s_row_bytes;
    const device uchar* us1 = up_s + es_off + ulong(r1) * s_row_bytes;

    uint chunks16 = K >> 4;
    for (uint b0 = start; b0 < end; b0 += 4u) {
        uint b_cnt = min(4u, end - b0);
        uint slots[4];
        uint toks[4];
        for (uint b = 0u; b < b_cnt; ++b) {
            uint sl = sorted_slots[b0 + b];
            slots[b] = sl;
            toks[b] = sl / p.top_k;
        }
        float g0[4] = {0, 0, 0, 0};
        float u0[4] = {0, 0, 0, 0};
        float g1[4] = {0, 0, 0, 0};
        float u1[4] = {0, 0, 0, 0};

        for (uint c = lane; c < chunks16; c += 32u) {
            uint k_off = c << 4;
            uint sg = c >> 1;

            uint2 pg0 = reinterpret_cast<const device uint2*>(gw0)[c];
            float scg0 = mxfp_ue8m0_to_float(gs0[sg]);
            half4 fg00 = mxfp_decode_fp4_u16(ushort(pg0.x));
            half4 fg01 = mxfp_decode_fp4_u16(ushort(pg0.x >> 16));
            half4 fg02 = mxfp_decode_fp4_u16(ushort(pg0.y));
            half4 fg03 = mxfp_decode_fp4_u16(ushort(pg0.y >> 16));

            uint2 pu0 = reinterpret_cast<const device uint2*>(uw0)[c];
            float scu0 = mxfp_ue8m0_to_float(us0[sg]);
            half4 fu00 = mxfp_decode_fp4_u16(ushort(pu0.x));
            half4 fu01 = mxfp_decode_fp4_u16(ushort(pu0.x >> 16));
            half4 fu02 = mxfp_decode_fp4_u16(ushort(pu0.y));
            half4 fu03 = mxfp_decode_fp4_u16(ushort(pu0.y >> 16));

            uint2 pg1 = has_r1 ? reinterpret_cast<const device uint2*>(gw1)[c] : uint2(0u);
            float scg1 = has_r1 ? mxfp_ue8m0_to_float(gs1[sg]) : 0.0f;
            half4 fg10 = mxfp_decode_fp4_u16(ushort(pg1.x));
            half4 fg11 = mxfp_decode_fp4_u16(ushort(pg1.x >> 16));
            half4 fg12 = mxfp_decode_fp4_u16(ushort(pg1.y));
            half4 fg13 = mxfp_decode_fp4_u16(ushort(pg1.y >> 16));

            uint2 pu1 = has_r1 ? reinterpret_cast<const device uint2*>(uw1)[c] : uint2(0u);
            float scu1 = has_r1 ? mxfp_ue8m0_to_float(us1[sg]) : 0.0f;
            half4 fu10 = mxfp_decode_fp4_u16(ushort(pu1.x));
            half4 fu11 = mxfp_decode_fp4_u16(ushort(pu1.x >> 16));
            half4 fu12 = mxfp_decode_fp4_u16(ushort(pu1.y));
            half4 fu13 = mxfp_decode_fp4_u16(ushort(pu1.y >> 16));

            for (uint b = 0u; b < b_cnt; ++b) {
                const device bf16_t* xr = x + ulong(toks[b]) * K + k_off;
                half4 x0 = half4(bf16x4_to_f32x4(xr + 0));
                half4 x1 = half4(bf16x4_to_f32x4(xr + 4));
                half4 x2 = half4(bf16x4_to_f32x4(xr + 8));
                half4 x3 = half4(bf16x4_to_f32x4(xr + 12));

                g0[b] = fma(float(dot(fg00, x0) + dot(fg01, x1) + dot(fg02, x2) + dot(fg03, x3)), scg0, g0[b]);
                u0[b] = fma(float(dot(fu00, x0) + dot(fu01, x1) + dot(fu02, x2) + dot(fu03, x3)), scu0, u0[b]);
                if (has_r1) {
                    g1[b] = fma(float(dot(fg10, x0) + dot(fg11, x1) + dot(fg12, x2) + dot(fg13, x3)), scg1, g1[b]);
                    u1[b] = fma(float(dot(fu10, x0) + dot(fu11, x1) + dot(fu12, x2) + dot(fu13, x3)), scu1, u1[b]);
                }
            }
        }

        for (uint b = 0u; b < b_cnt; ++b) {
            float y0 = mxfp_silu(simd_sum(g0[b])) * simd_sum(u0[b]);
            float y1 = has_r1 ? (mxfp_silu(simd_sum(g1[b])) * simd_sum(u1[b])) : 0.0f;
            if (lane == 0u) {
                ulong out_off = ulong(slots[b]) * p.I + row0;
                inter_out[out_off] = f32_to_bf16(y0);
                if (has_r1) inter_out[out_off + 1u] = f32_to_bf16(y1);
            }
        }
    }
}

// 4d. Compact deduplicated active-expert MXFP4 `down_proj` (4 rows/SIMD, zero-K-loop for K=512:
//     loads expert weights ONCE into registers and reuses across EVERY sharing token!).
// Grid: (32, ceil(D/4) rounded to 4, active_experts_cap), Threadgroup: (32, 4, 1).
kernel void moe_compact_qmv_down_mxfp4(
    const device bf16_t* inter [[buffer(0)]],
    const device uint* expert_offsets [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device float* top_weights [[buffer(3)]],
    const device uchar* down_w [[buffer(4)]],
    const device uchar* down_s [[buffer(5)]],
    device bf16_t* expert_out [[buffer(6)]],
    constant MoeMxParams& p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint row0 = gid.y * 4u;
    uint num_active = expert_offsets[p.E + 1u];
    if (row0 >= p.D || gid.z >= num_active) return;
    uint expert = expert_offsets[p.E + 2u + gid.z];
    if (expert >= p.E) return;
    uint start = expert_offsets[expert];
    uint end = expert_offsets[expert + 1u];
    if (start >= end) return;

    uint K = p.I;
    ulong w_row_bytes = ulong(K) >> 1;
    ulong s_row_bytes = ulong(K) >> 5;
    const device uchar* dw_base = down_w + ulong(expert) * ulong(p.D) * w_row_bytes;
    const device uchar* ds_base = down_s + ulong(expert) * ulong(p.D) * s_row_bytes;

    uint r0 = row0;
    uint r1 = min(row0 + 1u, p.D - 1u);
    uint r2 = min(row0 + 2u, p.D - 1u);
    uint r3 = min(row0 + 3u, p.D - 1u);

    if (K == 512u) {
        // Zero-K-loop: 32 lanes * 16 elems = 512! Load all 4 rows of MXFP4 weights ONCE!
        uint k_off = lane << 4;
        uint sg = lane >> 1;
        uint2 p0 = reinterpret_cast<const device uint2*>(dw_base + ulong(r0) * w_row_bytes)[lane];
        float s0 = mxfp_ue8m0_to_float(ds_base[ulong(r0) * s_row_bytes + sg]);
        half4 f00 = mxfp_decode_fp4_u16(ushort(p0.x));
        half4 f01 = mxfp_decode_fp4_u16(ushort(p0.x >> 16));
        half4 f02 = mxfp_decode_fp4_u16(ushort(p0.y));
        half4 f03 = mxfp_decode_fp4_u16(ushort(p0.y >> 16));

        uint2 p1 = reinterpret_cast<const device uint2*>(dw_base + ulong(r1) * w_row_bytes)[lane];
        float s1 = mxfp_ue8m0_to_float(ds_base[ulong(r1) * s_row_bytes + sg]);
        half4 f10 = mxfp_decode_fp4_u16(ushort(p1.x));
        half4 f11 = mxfp_decode_fp4_u16(ushort(p1.x >> 16));
        half4 f12 = mxfp_decode_fp4_u16(ushort(p1.y));
        half4 f13 = mxfp_decode_fp4_u16(ushort(p1.y >> 16));

        uint2 p2 = reinterpret_cast<const device uint2*>(dw_base + ulong(r2) * w_row_bytes)[lane];
        float s2 = mxfp_ue8m0_to_float(ds_base[ulong(r2) * s_row_bytes + sg]);
        half4 f20 = mxfp_decode_fp4_u16(ushort(p2.x));
        half4 f21 = mxfp_decode_fp4_u16(ushort(p2.x >> 16));
        half4 f22 = mxfp_decode_fp4_u16(ushort(p2.y));
        half4 f23 = mxfp_decode_fp4_u16(ushort(p2.y >> 16));

        uint2 p3 = reinterpret_cast<const device uint2*>(dw_base + ulong(r3) * w_row_bytes)[lane];
        float s3 = mxfp_ue8m0_to_float(ds_base[ulong(r3) * s_row_bytes + sg]);
        half4 f30 = mxfp_decode_fp4_u16(ushort(p3.x));
        half4 f31 = mxfp_decode_fp4_u16(ushort(p3.x >> 16));
        half4 f32 = mxfp_decode_fp4_u16(ushort(p3.y));
        half4 f33 = mxfp_decode_fp4_u16(ushort(p3.y >> 16));

        for (uint idx = start; idx < end; ++idx) {
            uint slot = sorted_slots[idx];
            float w_e = top_weights[slot];
            const device bf16_t* xr = inter + ulong(slot) * K + k_off;
            half4 x0 = half4(bf16x4_to_f32x4(xr + 0));
            half4 x1 = half4(bf16x4_to_f32x4(xr + 4));
            half4 x2 = half4(bf16x4_to_f32x4(xr + 8));
            half4 x3 = half4(bf16x4_to_f32x4(xr + 12));

            float y0 = simd_sum(float(dot(f00, x0) + dot(f01, x1) + dot(f02, x2) + dot(f03, x3)) * s0) * w_e;
            float y1 = simd_sum(float(dot(f10, x0) + dot(f11, x1) + dot(f12, x2) + dot(f13, x3)) * s1) * w_e;
            float y2 = simd_sum(float(dot(f20, x0) + dot(f21, x1) + dot(f22, x2) + dot(f23, x3)) * s2) * w_e;
            float y3 = simd_sum(float(dot(f30, x0) + dot(f31, x1) + dot(f32, x2) + dot(f33, x3)) * s3) * w_e;
            if (lane == 0u) {
                ulong out_off = ulong(slot) * p.D + row0;
                expert_out[out_off + 0u] = f32_to_bf16(y0);
                if (row0 + 1u < p.D) expert_out[out_off + 1u] = f32_to_bf16(y1);
                if (row0 + 2u < p.D) expert_out[out_off + 2u] = f32_to_bf16(y2);
                if (row0 + 3u < p.D) expert_out[out_off + 3u] = f32_to_bf16(y3);
            }
        }
        return;
    }

    uint chunks16 = K >> 4;
    for (uint idx = start; idx < end; ++idx) {
        uint slot = sorted_slots[idx];
        float w_e = top_weights[slot];
        const device bf16_t* in_row = inter + ulong(slot) * K;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
        for (uint c = lane; c < chunks16; c += 32u) {
            uint k_off = c << 4;
            uint sg = c >> 1;
            half4 x0 = half4(bf16x4_to_f32x4(in_row + k_off + 0));
            half4 x1 = half4(bf16x4_to_f32x4(in_row + k_off + 4));
            half4 x2 = half4(bf16x4_to_f32x4(in_row + k_off + 8));
            half4 x3 = half4(bf16x4_to_f32x4(in_row + k_off + 12));
            uint2 p0 = reinterpret_cast<const device uint2*>(dw_base + ulong(r0) * w_row_bytes)[c];
            e0 = fma(float(dot(mxfp_decode_fp4_u16(ushort(p0.x)), x0)
                         + dot(mxfp_decode_fp4_u16(ushort(p0.x >> 16)), x1)
                         + dot(mxfp_decode_fp4_u16(ushort(p0.y)), x2)
                         + dot(mxfp_decode_fp4_u16(ushort(p0.y >> 16)), x3)),
                     mxfp_ue8m0_to_float(ds_base[ulong(r0) * s_row_bytes + sg]), e0);
            uint2 p1 = reinterpret_cast<const device uint2*>(dw_base + ulong(r1) * w_row_bytes)[c];
            e1 = fma(float(dot(mxfp_decode_fp4_u16(ushort(p1.x)), x0)
                         + dot(mxfp_decode_fp4_u16(ushort(p1.x >> 16)), x1)
                         + dot(mxfp_decode_fp4_u16(ushort(p1.y)), x2)
                         + dot(mxfp_decode_fp4_u16(ushort(p1.y >> 16)), x3)),
                     mxfp_ue8m0_to_float(ds_base[ulong(r1) * s_row_bytes + sg]), e1);
            uint2 p2 = reinterpret_cast<const device uint2*>(dw_base + ulong(r2) * w_row_bytes)[c];
            e2 = fma(float(dot(mxfp_decode_fp4_u16(ushort(p2.x)), x0)
                         + dot(mxfp_decode_fp4_u16(ushort(p2.x >> 16)), x1)
                         + dot(mxfp_decode_fp4_u16(ushort(p2.y)), x2)
                         + dot(mxfp_decode_fp4_u16(ushort(p2.y >> 16)), x3)),
                     mxfp_ue8m0_to_float(ds_base[ulong(r2) * s_row_bytes + sg]), e2);
            uint2 p3 = reinterpret_cast<const device uint2*>(dw_base + ulong(r3) * w_row_bytes)[c];
            e3 = fma(float(dot(mxfp_decode_fp4_u16(ushort(p3.x)), x0)
                         + dot(mxfp_decode_fp4_u16(ushort(p3.x >> 16)), x1)
                         + dot(mxfp_decode_fp4_u16(ushort(p3.y)), x2)
                         + dot(mxfp_decode_fp4_u16(ushort(p3.y >> 16)), x3)),
                     mxfp_ue8m0_to_float(ds_base[ulong(r3) * s_row_bytes + sg]), e3);
        }
        float y0 = simd_sum(e0) * w_e;
        float y1 = simd_sum(e1) * w_e;
        float y2 = simd_sum(e2) * w_e;
        float y3 = simd_sum(e3) * w_e;
        if (lane == 0u) {
            ulong out_off = ulong(slot) * p.D + row0;
            expert_out[out_off + 0u] = f32_to_bf16(y0);
            if (row0 + 1u < p.D) expert_out[out_off + 1u] = f32_to_bf16(y1);
            if (row0 + 2u < p.D) expert_out[out_off + 2u] = f32_to_bf16(y2);
            if (row0 + 3u < p.D) expert_out[out_off + 3u] = f32_to_bf16(y3);
        }
    }
}

#if __METAL_VERSION__ >= 410 && defined(__HAVE_TENSOR__) && defined(__HAVE_TENSOR_MULTIPLANE__) && defined(__HAVE_PACKED_NUMERIC__)

// 4e. Metal 4.1 Hardware Multi-Plane MXFP4 NAX Grouped Prefill `gate + up + SwiGLU`
//     (BM=32, BN=64, BK=64; zero software TG weight dequantization!).
// Grid: (ceil(I / 64), 1, active_experts_cap), Threadgroup: (128, 1, 1).
kernel void moe_grouped_gate_up_swiglu_mxfp4_nax(
    const device bfloat* x [[buffer(0)]],
    const device uint* expert_offsets [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    device uchar* gate_w [[buffer(3)]],
    device uchar* gate_s [[buffer(4)]],
    device uchar* up_w [[buffer(5)]],
    device uchar* up_s [[buffer(6)]],
    device bfloat* inter_out [[buffer(7)]],
    constant MoeMxParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 16, BN = 64, BK = 64;
    uint num_active = expert_offsets[p.E + 1u];
    if (tgid.z >= num_active) return;
    uint expert = expert_offsets[p.E + 2u + tgid.z];
    if (expert >= p.E) return;
    uint start = expert_offsets[expert];
    uint end = expert_offsets[expert + 1u];
    if (start >= end) return;

    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.I) - n0);
    if (n_rem <= 0) return;

    int K = int(p.D);
    ulong rb = ulong(K) >> 1;
    ulong sb = ulong(K) >> 5;
    ulong ew_off = (ulong(expert) * ulong(p.I) + ulong(n0)) * rb;
    ulong es_off = (ulong(expert) * ulong(p.I) + ulong(n0)) * sb;

    auto sg_sc = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(gate_s + es_off);
    auto su_sc = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(up_s + es_off);
    using WPtr = typename tensor<device metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline,
                                 tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>::data_handle_type;
    auto tG_full = tensor<device metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline,
                          tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(gate_w + ew_off), dextents<int, 2>(K, n_rem), sg_sc);
    auto tU_full = tensor<device metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline,
                          tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(up_w + ew_off), dextents<int, 2>(K, n_rem), su_sc);

    threadgroup half A_tg[BM * BK];
    threadgroup uint slot_ids[BM];
    threadgroup uint tok_ids[BM];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    for (uint m0 = start; m0 < end; m0 += uint(BM)) {
        int m_rem = int(min(uint(BM), end - m0));
        if (tid < uint(m_rem)) {
            uint sl = sorted_slots[m0 + tid];
            slot_ids[tid] = sl;
            tok_ids[tid] = sl / p.top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
            A_tg, dextents<int, 2>(BK, m_rem), array<int, 2>{1, BK});
        auto tG0 = tG_full.slice<BK, dynamic_extent>(0, 0);
        auto cG = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG0), float>();
        auto cU = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                cG[i] = 0.0f;
                cU[i] = 0.0f;
            }
        }

        int total_v4 = m_rem * (BK / 4);
        for (int k0 = 0; k0 < K; k0 += BK) {
            for (int idx = int(tid); idx < total_v4; idx += 128) {
                int r = idx / (BK / 4);
                int c4 = (idx % (BK / 4)) * 4;
                bfloat4 v = *reinterpret_cast<const device bfloat4*>(x + ulong(tok_ids[r]) * K + k0 + c4);
                *reinterpret_cast<threadgroup half4*>(A_tg + r * BK + c4) = half4(float4(v));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tG_tile = tG_full.slice<BK, dynamic_extent>(k0, 0);
            auto tU_tile = tU_full.slice<BK, dynamic_extent>(k0, 0);
            op.run(tA, tG_tile, cG);
            op.run(tA, tU_tile, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                int r = idx[1], col = n0 + idx[0];
                if (r < m_rem && col < int(p.I)) {
                    inter_out[ulong(slot_ids[r]) * p.I + col] = bfloat(mxfp_silu(cG[i]) * cU[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 4f. Metal 4.1 Hardware Multi-Plane MXFP4 NAX Grouped Prefill `down_proj` (weighted by `top_weights`).
// Grid: (ceil(D / 64), 1, active_experts_cap), Threadgroup: (128, 1, 1).
kernel void moe_grouped_down_mxfp4_nax(
    const device bfloat* inter [[buffer(0)]],
    const device uint* expert_offsets [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device float* top_weights [[buffer(3)]],
    device uchar* down_w [[buffer(4)]],
    device uchar* down_s [[buffer(5)]],
    device bfloat* expert_out [[buffer(6)]],
    constant MoeMxParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BM = 16, BN = 64, BK = 64;
    uint num_active = expert_offsets[p.E + 1u];
    if (tgid.z >= num_active) return;
    uint expert = expert_offsets[p.E + 2u + tgid.z];
    if (expert >= p.E) return;
    uint start = expert_offsets[expert];
    uint end = expert_offsets[expert + 1u];
    if (start >= end) return;

    int n0 = int(tgid.x) * BN;
    int n_rem = min(BN, int(p.D) - n0);
    if (n_rem <= 0) return;

    int K = int(p.I);
    ulong rb = ulong(K) >> 1;
    ulong sb = ulong(K) >> 5;
    ulong ew_off = (ulong(expert) * ulong(p.D) + ulong(n0)) * rb;
    ulong es_off = (ulong(expert) * ulong(p.D) + ulong(n0)) * sb;

    auto sd_sc = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(down_s + es_off);
    using WPtr = typename tensor<device metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline,
                                 tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>::data_handle_type;
    auto tD_full = tensor<device metal_fp4_e2m1_format, dextents<int, 2>, tensor_inline,
                          tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(down_w + ew_off), dextents<int, 2>(K, n_rem), sd_sc);

    threadgroup half A_tg[BM * BK];
    threadgroup uint slot_ids[BM];
    threadgroup float slot_ws[BM];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    for (uint m0 = start; m0 < end; m0 += uint(BM)) {
        int m_rem = int(min(uint(BM), end - m0));
        if (tid < uint(m_rem)) {
            uint sl = sorted_slots[m0 + tid];
            slot_ids[tid] = sl;
            slot_ws[tid] = top_weights[sl];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
            A_tg, dextents<int, 2>(BK, m_rem), array<int, 2>{1, BK});
        auto tD0 = tD_full.slice<BK, dynamic_extent>(0, 0);
        auto cD = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tD0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
            if (cD.is_valid_element(i)) cD[i] = 0.0f;
        }

        int total_v4 = m_rem * (BK / 4);
        for (int k0 = 0; k0 < K; k0 += BK) {
            for (int idx = int(tid); idx < total_v4; idx += 128) {
                int r = idx / (BK / 4);
                int c4 = (idx % (BK / 4)) * 4;
                bfloat4 v = *reinterpret_cast<const device bfloat4*>(inter + ulong(slot_ids[r]) * K + k0 + c4);
                *reinterpret_cast<threadgroup half4*>(A_tg + r * BK + c4) = half4(float4(v));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tD_tile = tD_full.slice<BK, dynamic_extent>(k0, 0);
            op.run(tA, tD_tile, cD);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
            if (cD.is_valid_element(i)) {
                auto idx = cD.get_multidimensional_index(i);
                int r = idx[1], col = n0 + idx[0];
                if (r < m_rem && col < int(p.D)) {
                    expert_out[ulong(slot_ids[r]) * p.D + col] = bfloat(cD[i] * slot_ws[r]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif
