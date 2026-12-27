// Shared NVIDIA NVFP4 [1,16] + OCP MXFP8 [1,32] GEMV/GEMM/MoE + SiTU-GLU / Softcap / QK L2-Clip
// & Log-Scale Metal compute kernels for `tensa-ops` (`clade:DES-525`, `clade:RES-290`).
//
// - Portable SIMT kernels compile on ALL Metal tiers (Metal 2.4 / 3.1 / 3.2 / 4.0 / 4.1).
// - NVFP4 NAX (`nvfp4_nax_64x64_{f32,bf16}`) compiles on Metal 4.0+ using 8 KiB TG SRAM
//   dequantization (`BM=64, BN=64, BK=32`) into hardware `matmul2d`.
// - MXFP8 HW-NAX (`mxfp8_nax_64x64_{f32,bf16}`) compiles on Metal 4.1+ using zero-software-dequant
//   hardware multi-plane `tensor_blockwise<tensor_plane_scales, metal_fp8_ue8m0_format, 32, 1>`.

#include "tensa_bf16_compat.h"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 410 && defined(__HAVE_PACKED_NUMERIC__)
#include <metal_packed_numeric>
#endif

// ============================================================================
// Common LUTs, Scalar Math & Parameter Structs
// ============================================================================

constant half kNvfpE4M3Lut[256] = {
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
    half(256.0f), half(288.0f), half(320.0f), half(352.0f), half(384.0f), half(416.0f), half(448.0f), half(NAN),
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
    half(-256.0f), half(-288.0f), half(-320.0f), half(-352.0f), half(-384.0f), half(-416.0f), half(-448.0f), half(-NAN)
};

// Branchless register-only IEEE/OCP FP8 E4M3FN -> FP32 bit conversion (zero LUT / zero barrier!).
inline float nvfp_e4m3_to_f32(uchar b) {
    uint mag = uint(b) & 0x7Fu;
    uint sign = uint(b & 0x80u) << 24;
    uint norm_bits = sign | ((mag + 960u) << 20);
    uint sub_bits = sign | as_type<uint>(float(mag) * 0.001953125f);
    uint bits = (mag < 8u) ? sub_bits : norm_bits;
    bits = (mag == 0x7Fu) ? (sign | 0x7FC00000u) : bits;
    return as_type<float>(bits);
}

inline float4 nvfp_decode_fp8_u32_f32(uint pk) {
    uint4 bytes = uint4(pk, pk >> 8, pk >> 16, pk >> 24) & 0xFFu;
    uint4 mag = bytes & 0x7Fu;
    uint4 sign = (bytes & 0x80u) << 24;
    uint4 norm_bits = sign | ((mag + 960u) << 20);
    uint4 sub_bits = sign | as_type<uint4>(float4(mag) * 0.001953125f);
    uint4 bits = select(norm_bits, sub_bits, mag < 8u);
    bits = select(bits, sign | 0x7FC00000u, mag == 0x7Fu);
    return as_type<float4>(bits);
}

inline float4 nvfp_decode_fp4_u16_f32(ushort pk) {
    uint4 nibs = uint4(pk, pk >> 4, pk >> 8, pk >> 12) & 15u;
    uint4 mag = nibs & 7u;
    uint4 sign = (nibs & 8u) << 28;
    uint4 bits = select(0x3F000000u + (mag << 22), 0x3F000000u, mag == 1u);
    bits = select(bits, 0u, mag == 0u);
    return as_type<float4>(bits | sign);
}

inline float nvfp_sub8_sum(float v) {
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float nvfp_sub16_sum(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline half4 nvfp_decode_fp4_u16(ushort pk) {
    ushort4 nibs = ushort4(pk, pk >> 4, pk >> 8, pk >> 12) & 15u;
    ushort4 mag = nibs & 7u;
    ushort4 sign = (nibs & 8u) << 12;
    ushort4 bits = select(ushort4(0x3800u) + (mag << 9), ushort4(0x3800u), mag == 1u);
    bits = select(bits, ushort4(0u), mag == 0u);
    return as_type<half4>(bits | sign);
}

inline half4 nvfp_decode_fp8_u32(uint pk) {
    return half4(kNvfpE4M3Lut[pk & 255u], kNvfpE4M3Lut[(pk >> 8) & 255u],
                 kNvfpE4M3Lut[(pk >> 16) & 255u], kNvfpE4M3Lut[pk >> 24]);
}

inline float nvfp_ue8m0_to_float(uchar e) {
    if (e == 0u) return as_type<float>(0x00400000u);
    if (e == 255u) return as_type<float>(0x7FC00000u);
    return as_type<float>(uint(e) << 23);
}

inline float nvfp_softcap_f32(float x, float beta) {
    float z = x / beta;
    if (z > 20.0f) return beta;
    if (z < -20.0f) return -beta;
    return beta * tanh(z);
}

inline float nvfp_situ_f32(float x, float beta) {
    float sig = (x >= -80.0f) ? (1.0f / (1.0f + precise::exp(-x))) : 0.0f;
    return nvfp_softcap_f32(x, beta) * sig;
}

struct Nvfp4MatParams {
    uint M;
    uint N;
    uint K;
    float outer_scale;
};

struct Mxfp8MatParams {
    uint M;
    uint N;
    uint K;
    uint pad;
};

struct NvfpMoeParams {
    uint num_tokens;
    uint top_k;
    uint hidden_dim;
    uint inter_dim;
    float gate_softcap;
    float up_softcap;
    float outer_denom;
    uint num_experts;
};

struct SituGluParams {
    uint num_rows;
    uint inter_dim;
    float gate_beta;
    float up_beta;
};

struct SoftcapParams {
    uint count;
    float beta;
    uint pad0;
    uint pad1;
};

struct QkL2ClipLogScaleParams {
    uint num_tokens;
    uint n_heads;
    uint head_dim;
    uint has_scale;
    uint has_log_scale;
    float threshold;
    float eps;
    float log_floor;
    float log_alpha;
    uint pad;
};

// ============================================================================
// 1. NVFP4 [1,16] SIMT QMV (F32 & BF16 outputs; Metal 2/3/4/4.1)
//    Grid: (ceil(N / 4), M, 1), Threadgroup: (128, 1, 1) (4 simdgroups = 4 rows/TG)
// ============================================================================

inline float nvfp4_simt_dot_row(
    const device bf16_t* a_row,
    const device ushort* w_row,
    const device uchar* s_row,
    uint K,
    uint lane
) {
    float acc = 0.0f;
    uint num_blocks = K >> 4;
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        float sc = nvfp_e4m3_to_f32(s_row[blk]);
        uint k0 = blk << 4;
        ushort4 wp = *reinterpret_cast<const device ushort4*>(w_row + (blk << 2));
        float4 w0 = float4(nvfp_decode_fp4_u16(wp.x));
        float4 w1 = float4(nvfp_decode_fp4_u16(wp.y));
        float4 w2 = float4(nvfp_decode_fp4_u16(wp.z));
        float4 w3 = float4(nvfp_decode_fp4_u16(wp.w));

        float4 a0 = bf16x4_to_f32x4(a_row + k0);
        float4 a1 = bf16x4_to_f32x4(a_row + k0 + 4u);
        float4 a2 = bf16x4_to_f32x4(a_row + k0 + 8u);
        float4 a3 = bf16x4_to_f32x4(a_row + k0 + 12u);

        float bdot = dot(a0, w0) + dot(a1, w1) + dot(a2, w2) + dot(a3, w3);
        acc = fma(bdot, sc, acc);
    }
    return simd_sum(acc);
}

kernel void nvfp4_simt_qmv_f32(
    const device bf16_t* A [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* WS [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant Nvfp4MatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n = tgid.x * 4u + sgitg;
    uint m = tgid.y;
    if (m >= p.M || n >= p.N) return;

    float total = nvfp4_simt_dot_row(
        A + ulong(m) * p.K,
        reinterpret_cast<const device ushort*>(W + ulong(n) * (p.K >> 1)),
        WS + ulong(n) * (p.K >> 4),
        p.K,
        lane
    ) * p.outer_scale;
    if (lane == 0u) {
        C[ulong(m) * p.N + n] = total;
    }
}

kernel void nvfp4_simt_qmv_bf16(
    const device bf16_t* A [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* WS [[buffer(2)]],
    device bf16_t* C [[buffer(3)]],
    constant Nvfp4MatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n = tgid.x * 4u + sgitg;
    uint m = tgid.y;
    if (m >= p.M || n >= p.N) return;

    float total = nvfp4_simt_dot_row(
        A + ulong(m) * p.K,
        reinterpret_cast<const device ushort*>(W + ulong(n) * (p.K >> 1)),
        WS + ulong(n) * (p.K >> 4),
        p.K,
        lane
    ) * p.outer_scale;
    if (lane == 0u) {
        C[ulong(m) * p.N + n] = f32_to_bf16(total);
    }
}

// ============================================================================
// 2. MXFP8 [1,32] SIMT QMV (F32 & BF16 outputs; Metal 2/3/4/4.1)
// ============================================================================

inline float mxfp8_simt_dot_row(
    const device bf16_t* a_row,
    const device uint* w_row,
    const device uchar* s_row,
    uint K,
    uint lane
) {
    float acc = 0.0f;
    uint num_blocks = K >> 5;
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        float sc = nvfp_ue8m0_to_float(s_row[blk]);
        uint k0 = blk << 5;
        uint4 wp0 = *reinterpret_cast<const device uint4*>(w_row + (blk << 3));
        uint4 wp1 = *reinterpret_cast<const device uint4*>(w_row + (blk << 3) + 4u);
        float bdot = dot(bf16x4_to_f32x4(a_row + k0),       nvfp_decode_fp8_u32_f32(wp0.x))
                   + dot(bf16x4_to_f32x4(a_row + k0 + 4u),  nvfp_decode_fp8_u32_f32(wp0.y))
                   + dot(bf16x4_to_f32x4(a_row + k0 + 8u),  nvfp_decode_fp8_u32_f32(wp0.z))
                   + dot(bf16x4_to_f32x4(a_row + k0 + 12u), nvfp_decode_fp8_u32_f32(wp0.w))
                   + dot(bf16x4_to_f32x4(a_row + k0 + 16u), nvfp_decode_fp8_u32_f32(wp1.x))
                   + dot(bf16x4_to_f32x4(a_row + k0 + 20u), nvfp_decode_fp8_u32_f32(wp1.y))
                   + dot(bf16x4_to_f32x4(a_row + k0 + 24u), nvfp_decode_fp8_u32_f32(wp1.z))
                   + dot(bf16x4_to_f32x4(a_row + k0 + 28u), nvfp_decode_fp8_u32_f32(wp1.w));
        acc = fma(bdot, sc, acc);
    }
    return simd_sum(acc);
}

kernel void mxfp8_simt_qmv_f32(
    const device bf16_t* A [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* WS [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant Mxfp8MatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n = tgid.x * 4u + sgitg;
    uint m = tgid.y;
    if (m >= p.M || n >= p.N) return;

    float total = mxfp8_simt_dot_row(
        A + ulong(m) * p.K,
        reinterpret_cast<const device uint*>(W + ulong(n) * p.K),
        WS + ulong(n) * (p.K >> 5),
        p.K,
        lane
    );
    if (lane == 0u) {
        C[ulong(m) * p.N + n] = total;
    }
}

kernel void mxfp8_simt_qmv_bf16(
    const device bf16_t* A [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* WS [[buffer(2)]],
    device bf16_t* C [[buffer(3)]],
    constant Mxfp8MatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n = tgid.x * 4u + sgitg;
    uint m = tgid.y;
    if (m >= p.M || n >= p.N) return;

    float total = mxfp8_simt_dot_row(
        A + ulong(m) * p.K,
        reinterpret_cast<const device uint*>(W + ulong(n) * p.K),
        WS + ulong(n) * (p.K >> 5),
        p.K,
        lane
    );
    if (lane == 0u) {
        C[ulong(m) * p.N + n] = f32_to_bf16(total);
    }
}

// ============================================================================
// 3. Fused Sparse MoE Kernels (NVFP4 [1,16] & MXFP8 [1,32] + SiTU-GLU)
//    Zero TG memory, zero TG barriers, zero LUT bank conflicts, 100% branchless vector decode:
//    - NVFP4 Gate+Up+SiTU: 16 lanes/row (8 rows/TG -> 1,152 TGs), exact 128B cache-line loads.
//    - NVFP4 Down+Combine: 4 rows/TG (576 TGs), 4 experts/SG in parallel, 1 simd_sum.
//    - MXFP8 Gate+Up+SiTU: 8 lanes/row (16 rows/TG), exact 256B cache-line loads.
//    - MXFP8 Down+Combine: 4 rows/TG (576 TGs), 4 experts/SG in parallel, 1 simd_sum.
// ============================================================================

kernel void nvfp4_moe_gate_up_situ_bf16(
    const device bf16_t* X [[buffer(0)]],        // [num_tokens, hidden_dim]
    const device uchar* W13 [[buffer(1)]],       // [E, 2*inter_dim, hidden_dim/2]
    const device uchar* WS13 [[buffer(2)]],      // [E, 2*inter_dim, hidden_dim/16]
    const device float* Amax [[buffer(3)]],      // [E]
    const device uint* TopKIdx [[buffer(4)]],    // [num_tokens, top_k]
    device bf16_t* Inter [[buffer(5)]],          // [num_tokens, top_k, inter_dim]
    constant NvfpMoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint half_id = lane >> 4;
    uint h_lane = lane & 15u;
    uint inter_row = tgid.x * 8u + sgitg * 2u + half_id;
    uint pair_idx = tgid.y;
    uint total_pairs = p.num_tokens * p.top_k;
    if (pair_idx >= total_pairs) return;
    bool valid_row = inter_row < p.inter_dim;

    uint tok = pair_idx / p.top_k;
    uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (valid_row && h_lane == 0u) {
            Inter[ulong(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(0.0f);
        }
        return;
    }
    float outer_scale = Amax[exp_id] / p.outer_denom;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (valid_row) {
        ulong row_w_bytes = ulong(p.hidden_dim >> 1);
        ulong row_s_bytes = ulong(p.hidden_dim >> 4);
        ulong exp_rows = ulong(p.inter_dim) * 2ul;
        ulong gate_row_idx = ulong(exp_id) * exp_rows + ulong(inter_row) * 2ul;
        ulong up_row_idx = gate_row_idx + 1ul;

        const device bf16_t* x_row = X + ulong(tok) * p.hidden_dim;
        const device ushort* wg_row = reinterpret_cast<const device ushort*>(W13 + gate_row_idx * row_w_bytes);
        const device uchar* sg_row = WS13 + gate_row_idx * row_s_bytes;
        const device ushort* wu_row = reinterpret_cast<const device ushort*>(W13 + up_row_idx * row_w_bytes);
        const device uchar* su_row = WS13 + up_row_idx * row_s_bytes;

        uint num_blocks = p.hidden_dim >> 4;
        for (uint blk = h_lane; blk < num_blocks; blk += 16u) {
            uint k0 = blk << 4;
            float4 a0 = bf16x4_to_f32x4(x_row + k0);
            float4 a1 = bf16x4_to_f32x4(x_row + k0 + 4u);
            float4 a2 = bf16x4_to_f32x4(x_row + k0 + 8u);
            float4 a3 = bf16x4_to_f32x4(x_row + k0 + 12u);

            ushort4 wgp = *reinterpret_cast<const device ushort4*>(wg_row + (blk << 2));
            float gdot = dot(a0, nvfp_decode_fp4_u16_f32(wgp.x))
                       + dot(a1, nvfp_decode_fp4_u16_f32(wgp.y))
                       + dot(a2, nvfp_decode_fp4_u16_f32(wgp.z))
                       + dot(a3, nvfp_decode_fp4_u16_f32(wgp.w));
            acc_g = fma(gdot, nvfp_e4m3_to_f32(sg_row[blk]), acc_g);

            ushort4 wup = *reinterpret_cast<const device ushort4*>(wu_row + (blk << 2));
            float udot = dot(a0, nvfp_decode_fp4_u16_f32(wup.x))
                       + dot(a1, nvfp_decode_fp4_u16_f32(wup.y))
                       + dot(a2, nvfp_decode_fp4_u16_f32(wup.z))
                       + dot(a3, nvfp_decode_fp4_u16_f32(wup.w));
            acc_u = fma(udot, nvfp_e4m3_to_f32(su_row[blk]), acc_u);
        }
    }
    float gate_val = nvfp_sub16_sum(acc_g) * outer_scale;
    float up_val = nvfp_sub16_sum(acc_u) * outer_scale;

    if (valid_row && h_lane == 0u) {
        float act = nvfp_situ_f32(gate_val, p.gate_softcap) * nvfp_softcap_f32(up_val, p.up_softcap);
        Inter[ulong(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(act);
    }
}

kernel void nvfp4_moe_down_combine_f32(
    const device bf16_t* Inter [[buffer(0)]],    // [num_tokens, top_k, inter_dim]
    const device uchar* W2 [[buffer(1)]],        // [E, hidden_dim, inter_dim/2]
    const device uchar* WS2 [[buffer(2)]],       // [E, hidden_dim, inter_dim/16]
    const device float* Amax [[buffer(3)]],      // [E]
    const device uint* TopKIdx [[buffer(4)]],    // [num_tokens, top_k]
    const device float* TopKW [[buffer(5)]],     // [num_tokens, top_k]
    device float* Out [[buffer(6)]],             // [num_tokens, hidden_dim] FP32 acc
    constant NvfpMoeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint out_row = tgid.x * 4u + sgitg;
    uint tok = tgid.y;
    if (tok >= p.num_tokens || out_row >= p.hidden_dim) return;

    uint sub = lane >> 3;
    uint sub_lane = lane & 7u;
    ulong row_w_bytes = ulong(p.inter_dim >> 1);
    ulong row_s_bytes = ulong(p.inter_dim >> 4);
    uint num_blocks = p.inter_dim >> 4;

    float acc = 0.0f;
    for (uint k = sub; k < p.top_k; k += 4u) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw_scale = (Amax[exp_id] / p.outer_denom) * TopKW[pair_idx];
        ulong w_row_idx = ulong(exp_id) * ulong(p.hidden_dim) + ulong(out_row);
        const device bf16_t* a_row = Inter + ulong(pair_idx) * p.inter_dim;
        const device ushort* w_row = reinterpret_cast<const device ushort*>(W2 + w_row_idx * row_w_bytes);
        const device uchar* s_row = WS2 + w_row_idx * row_s_bytes;
        float k_acc = 0.0f;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            float sc = nvfp_e4m3_to_f32(s_row[blk]);
            uint k0 = blk << 4;
            ushort4 wp = *reinterpret_cast<const device ushort4*>(w_row + (blk << 2));
            float bdot = dot(bf16x4_to_f32x4(a_row + k0),       nvfp_decode_fp4_u16_f32(wp.x))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 4u),  nvfp_decode_fp4_u16_f32(wp.y))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 8u),  nvfp_decode_fp4_u16_f32(wp.z))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 12u), nvfp_decode_fp4_u16_f32(wp.w));
            k_acc = fma(bdot, sc, k_acc);
        }
        acc = fma(k_acc, rw_scale, acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        Out[ulong(tok) * p.hidden_dim + out_row] = total;
    }
}

kernel void mxfp8_moe_gate_up_situ_bf16(
    const device bf16_t* X [[buffer(0)]],        // [num_tokens, hidden_dim]
    const device uchar* W13 [[buffer(1)]],       // [E, 2*inter_dim, hidden_dim] F8_E4M3
    const device uchar* WS13 [[buffer(2)]],      // [E, 2*inter_dim, hidden_dim/32] UE8M0
    const device uint* TopKIdx [[buffer(3)]],    // [num_tokens, top_k]
    device bf16_t* Inter [[buffer(4)]],          // [num_tokens, top_k, inter_dim]
    constant NvfpMoeParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint sub = lane >> 3;
    uint sub_lane = lane & 7u;
    uint inter_row = tgid.x * 16u + sgitg * 4u + sub;
    uint pair_idx = tgid.y;
    uint total_pairs = p.num_tokens * p.top_k;
    if (pair_idx >= total_pairs) return;
    bool valid_row = inter_row < p.inter_dim;

    uint tok = pair_idx / p.top_k;
    uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (valid_row && sub_lane == 0u) {
            Inter[ulong(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(0.0f);
        }
        return;
    }

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (valid_row) {
        ulong row_w_bytes = ulong(p.hidden_dim);
        ulong row_s_bytes = ulong(p.hidden_dim >> 5);
        ulong exp_rows = ulong(p.inter_dim) * 2ul;
        ulong gate_row_idx = ulong(exp_id) * exp_rows + ulong(inter_row) * 2ul;
        ulong up_row_idx = gate_row_idx + 1ul;

        const device bf16_t* x_row = X + ulong(tok) * p.hidden_dim;
        const device uint* wg_row = reinterpret_cast<const device uint*>(W13 + gate_row_idx * row_w_bytes);
        const device uchar* sg_row = WS13 + gate_row_idx * row_s_bytes;
        const device uint* wu_row = reinterpret_cast<const device uint*>(W13 + up_row_idx * row_w_bytes);
        const device uchar* su_row = WS13 + up_row_idx * row_s_bytes;

        uint num_blocks = p.hidden_dim >> 5;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            uint k0 = blk << 5;
            float4 a0 = bf16x4_to_f32x4(x_row + k0);
            float4 a1 = bf16x4_to_f32x4(x_row + k0 + 4u);
            float4 a2 = bf16x4_to_f32x4(x_row + k0 + 8u);
            float4 a3 = bf16x4_to_f32x4(x_row + k0 + 12u);
            float4 a4 = bf16x4_to_f32x4(x_row + k0 + 16u);
            float4 a5 = bf16x4_to_f32x4(x_row + k0 + 20u);
            float4 a6 = bf16x4_to_f32x4(x_row + k0 + 24u);
            float4 a7 = bf16x4_to_f32x4(x_row + k0 + 28u);

            float sg = nvfp_ue8m0_to_float(sg_row[blk]);
            uint4 wg0 = *reinterpret_cast<const device uint4*>(wg_row + (blk << 3));
            uint4 wg1 = *reinterpret_cast<const device uint4*>(wg_row + (blk << 3) + 4u);
            float gdot = dot(a0, nvfp_decode_fp8_u32_f32(wg0.x))
                       + dot(a1, nvfp_decode_fp8_u32_f32(wg0.y))
                       + dot(a2, nvfp_decode_fp8_u32_f32(wg0.z))
                       + dot(a3, nvfp_decode_fp8_u32_f32(wg0.w))
                       + dot(a4, nvfp_decode_fp8_u32_f32(wg1.x))
                       + dot(a5, nvfp_decode_fp8_u32_f32(wg1.y))
                       + dot(a6, nvfp_decode_fp8_u32_f32(wg1.z))
                       + dot(a7, nvfp_decode_fp8_u32_f32(wg1.w));
            acc_g = fma(gdot, sg, acc_g);

            float su = nvfp_ue8m0_to_float(su_row[blk]);
            uint4 wu0 = *reinterpret_cast<const device uint4*>(wu_row + (blk << 3));
            uint4 wu1 = *reinterpret_cast<const device uint4*>(wu_row + (blk << 3) + 4u);
            float udot = dot(a0, nvfp_decode_fp8_u32_f32(wu0.x))
                       + dot(a1, nvfp_decode_fp8_u32_f32(wu0.y))
                       + dot(a2, nvfp_decode_fp8_u32_f32(wu0.z))
                       + dot(a3, nvfp_decode_fp8_u32_f32(wu0.w))
                       + dot(a4, nvfp_decode_fp8_u32_f32(wu1.x))
                       + dot(a5, nvfp_decode_fp8_u32_f32(wu1.y))
                       + dot(a6, nvfp_decode_fp8_u32_f32(wu1.z))
                       + dot(a7, nvfp_decode_fp8_u32_f32(wu1.w));
            acc_u = fma(udot, su, acc_u);
        }
    }
    float gate_val = nvfp_sub8_sum(acc_g);
    float up_val = nvfp_sub8_sum(acc_u);

    if (valid_row && sub_lane == 0u) {
        float act = nvfp_situ_f32(gate_val, p.gate_softcap) * nvfp_softcap_f32(up_val, p.up_softcap);
        Inter[ulong(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(act);
    }
}

kernel void mxfp8_moe_down_combine_f32(
    const device bf16_t* Inter [[buffer(0)]],    // [num_tokens, top_k, inter_dim]
    const device uchar* W2 [[buffer(1)]],        // [E, hidden_dim, inter_dim] F8_E4M3
    const device uchar* WS2 [[buffer(2)]],       // [E, hidden_dim, inter_dim/32] UE8M0
    const device uint* TopKIdx [[buffer(3)]],    // [num_tokens, top_k]
    const device float* TopKW [[buffer(4)]],     // [num_tokens, top_k]
    device float* Out [[buffer(5)]],             // [num_tokens, hidden_dim] FP32 acc
    constant NvfpMoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint out_row = tgid.x * 4u + sgitg;
    uint tok = tgid.y;
    if (tok >= p.num_tokens || out_row >= p.hidden_dim) return;

    uint sub = lane >> 3;
    uint sub_lane = lane & 7u;
    ulong row_w_bytes = ulong(p.inter_dim);
    ulong row_s_bytes = ulong(p.inter_dim >> 5);
    uint num_blocks = p.inter_dim >> 5;

    float acc = 0.0f;
    for (uint k = sub; k < p.top_k; k += 4u) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw = TopKW[pair_idx];
        ulong w_row_idx = ulong(exp_id) * ulong(p.hidden_dim) + ulong(out_row);
        const device bf16_t* a_row = Inter + ulong(pair_idx) * p.inter_dim;
        const device uint* w_row = reinterpret_cast<const device uint*>(W2 + w_row_idx * row_w_bytes);
        const device uchar* s_row = WS2 + w_row_idx * row_s_bytes;
        float k_acc = 0.0f;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            float sc = nvfp_ue8m0_to_float(s_row[blk]);
            uint k0 = blk << 5;
            uint4 wp0 = *reinterpret_cast<const device uint4*>(w_row + (blk << 3));
            uint4 wp1 = *reinterpret_cast<const device uint4*>(w_row + (blk << 3) + 4u);
            float bdot = dot(bf16x4_to_f32x4(a_row + k0),       nvfp_decode_fp8_u32_f32(wp0.x))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 4u),  nvfp_decode_fp8_u32_f32(wp0.y))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 8u),  nvfp_decode_fp8_u32_f32(wp0.z))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 12u), nvfp_decode_fp8_u32_f32(wp0.w))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 16u), nvfp_decode_fp8_u32_f32(wp1.x))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 20u), nvfp_decode_fp8_u32_f32(wp1.y))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 24u), nvfp_decode_fp8_u32_f32(wp1.z))
                       + dot(bf16x4_to_f32x4(a_row + k0 + 28u), nvfp_decode_fp8_u32_f32(wp1.w));
            k_acc = fma(bdot, sc, k_acc);
        }
        acc = fma(k_acc, rw, acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        Out[ulong(tok) * p.hidden_dim + out_row] = total;
    }
}

// ============================================================================
// 4. Metal 4.0 / 4.1 NAX GEMM Kernels (NVFP4 TG-deq & MXFP8 HW Multi-Plane)
// ============================================================================

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

template <bool OUT_BF16>
inline void nvfp4_nax_64x64_impl(
    const device bf16_t* A,
    const device uchar* W,
    const device uchar* WS,
    device void* C_raw,
    constant Nvfp4MatParams& p,
    threadgroup half* A_tg,
    threadgroup half* B_tg,
    uint2 tgid,
    uint tid
) {
    constexpr int BM = 64, BN = 64, BK = 32;

    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;

    int K = int(p.K), N = int(p.N);
    auto tA = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        A_tg, dextents<int, 2>(BK, m_rem), array<int, 2>{1, BK});
    auto tB = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        B_tg, dextents<int, 2>(BK, n_rem), array<int, 2>{1, BK});

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    int a_vec4 = m_rem * (BK / 4);
    int b_blocks = n_rem * (BK / 16);
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int idx = int(tid); idx < a_vec4; idx += 128) {
            int r = idx / (BK / 4);
            int c4 = (idx % (BK / 4)) * 4;
            float4 fv = bf16x4_to_f32x4(A + ulong(m0 + r) * K + k0 + c4);
            *reinterpret_cast<threadgroup half4*>(A_tg + r * BK + c4) = half4(fv);
        }
        if (int(tid) < b_blocks) {
            int r = int(tid) >> 1;
            int half_blk = int(tid) & 1;
            int blk_k = (k0 >> 4) + half_blk;
            int nr = n0 + r;
            half sc = kNvfpE4M3Lut[WS[ulong(nr) * (K >> 4) + blk_k]];
            const device ushort* w_ptr = reinterpret_cast<const device ushort*>(
                W + ulong(nr) * (K >> 1) + ulong(k0 >> 1) + ulong(half_blk << 3));
            ushort4 wp = *reinterpret_cast<const device ushort4*>(w_ptr);
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(B_tg + r * BK + (half_blk << 4));
            dst[0] = nvfp_decode_fp4_u16(wp.x) * sc;
            dst[1] = nvfp_decode_fp4_u16(wp.y) * sc;
            dst[2] = nvfp_decode_fp4_u16(wp.z) * sc;
            dst[3] = nvfp_decode_fp4_u16(wp.w) * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float os = p.outer_scale;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int r = m0 + idx[1], col = n0 + idx[0];
            if (r < int(p.M) && col < N) {
                float val = cT[i] * os;
                if (OUT_BF16) {
                    reinterpret_cast<device bf16_t*>(C_raw)[ulong(r) * N + col] = f32_to_bf16(val);
                } else {
                    reinterpret_cast<device float*>(C_raw)[ulong(r) * N + col] = val;
                }
            }
        }
    }
}

kernel void nvfp4_nax_64x64_f32(
    const device bf16_t* A [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* WS [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant Nvfp4MatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half A_tg[64 * 32];
    threadgroup half B_tg[64 * 32];
    nvfp4_nax_64x64_impl<false>(A, W, WS, C, p, A_tg, B_tg, tgid, tid);
}

kernel void nvfp4_nax_64x64_bf16(
    const device bf16_t* A [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* WS [[buffer(2)]],
    device bf16_t* C [[buffer(3)]],
    constant Nvfp4MatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half A_tg[64 * 32];
    threadgroup half B_tg[64 * 32];
    nvfp4_nax_64x64_impl<true>(A, W, WS, C, p, A_tg, B_tg, tgid, tid);
}

#endif // __METAL_VERSION__ >= 400 && __HAVE_TENSOR__

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 410 && defined(__HAVE_TENSOR__) && defined(__HAVE_TENSOR_MULTIPLANE__) && defined(__HAVE_PACKED_NUMERIC__)

template <bool OUT_BF16>
inline void mxfp8_nax_64x64_impl(
    const device bf16_t* A,
    device uchar* W,
    device uchar* WS,
    device void* C_raw,
    constant Mxfp8MatParams& p,
    threadgroup half* A_tg,
    uint2 tgid,
    uint tid
) {
    constexpr int BM = 64, BN = 64, BK = 64;
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;

    int K = int(p.K), N = int(p.N);
    auto b_scales = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(
        WS + ulong(n0) * (K >> 5));
    using WPtr = typename tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline,
                                 tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>::data_handle_type;
    auto tB_full = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline,
                          tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(W + ulong(n0) * K), dextents<int, 2>(K, n_rem), b_scales);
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
            float4 fv = bf16x4_to_f32x4(A + ulong(m0 + r) * K + k0 + c4);
            *reinterpret_cast<threadgroup half4*>(A_tg + r * BK + c4) = half4(fv);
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
                if (OUT_BF16) {
                    reinterpret_cast<device bf16_t*>(C_raw)[ulong(r) * N + col] = f32_to_bf16(cT[i]);
                } else {
                    reinterpret_cast<device float*>(C_raw)[ulong(r) * N + col] = cT[i];
                }
            }
        }
    }
}

kernel void mxfp8_nax_64x64_f32(
    const device bf16_t* A [[buffer(0)]],
    device uchar* W [[buffer(1)]],
    device uchar* WS [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant Mxfp8MatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half A_tg[64 * 64];
    mxfp8_nax_64x64_impl<false>(A, W, WS, C, p, A_tg, tgid, tid);
}

kernel void mxfp8_nax_64x64_bf16(
    const device bf16_t* A [[buffer(0)]],
    device uchar* W [[buffer(1)]],
    device uchar* WS [[buffer(2)]],
    device bf16_t* C [[buffer(3)]],
    constant Mxfp8MatParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half A_tg[64 * 64];
    mxfp8_nax_64x64_impl<true>(A, W, WS, C, p, A_tg, tgid, tid);
}

#endif // __METAL_VERSION__ >= 410 && multiplane

// ============================================================================
// 5. Generic Activations & Clipping: SiTU-GLU, Softcap, QK L2-Clip + Log-Scale
// ============================================================================

kernel void situ_glu_f32(
    const device float* GateUp [[buffer(0)]], // [num_rows, 2 * inter_dim]
    device float* Out [[buffer(1)]],          // [num_rows, inter_dim]
    constant SituGluParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.inter_dim || row >= p.num_rows) return;
    ulong base = ulong(row) * ulong(p.inter_dim) * 2ul;
    float g = GateUp[base + col];
    float u = GateUp[base + p.inter_dim + col];
    Out[ulong(row) * p.inter_dim + col] = nvfp_situ_f32(g, p.gate_beta) * nvfp_softcap_f32(u, p.up_beta);
}

kernel void situ_glu_bf16(
    const device bf16_t* GateUp [[buffer(0)]],
    device bf16_t* Out [[buffer(1)]],
    constant SituGluParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.inter_dim || row >= p.num_rows) return;
    ulong base = ulong(row) * ulong(p.inter_dim) * 2ul;
    float g = bf16_to_f32(GateUp[base + col]);
    float u = bf16_to_f32(GateUp[base + p.inter_dim + col]);
    float act = nvfp_situ_f32(g, p.gate_beta) * nvfp_softcap_f32(u, p.up_beta);
    Out[ulong(row) * p.inter_dim + col] = f32_to_bf16(act);
}

kernel void softcap_f32(
    const device float* X [[buffer(0)]],
    device float* Y [[buffer(1)]],
    constant SoftcapParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    Y[gid] = nvfp_softcap_f32(X[gid], p.beta);
}

kernel void softcap_bf16(
    const device bf16_t* X [[buffer(0)]],
    device bf16_t* Y [[buffer(1)]],
    constant SoftcapParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    Y[gid] = f32_to_bf16(nvfp_softcap_f32(bf16_to_f32(X[gid]), p.beta));
}

// Per-head Scaled L2-Clip + optional Log-Scale:
//   Grid: (n_heads, num_tokens, 1), Threadgroup: (32, 1, 1) (1 simdgroup per head)
//   y = (x * scale) * min(1, threshold / (||x * scale||_2 + eps)) * tau(pos)
//   where tau(pos) = 1 + log_alpha * ln(max(1, (pos + 1) / log_floor))
kernel void qk_l2_clip_log_scale_bf16(
    const device bf16_t* X [[buffer(0)]],        // [num_tokens, n_heads, head_dim]
    const device bf16_t* Scale [[buffer(1)]],    // [n_heads, head_dim] (ignored when has_scale == 0)
    const device uint* PosIds [[buffer(2)]],     // [num_tokens] (ignored when has_log_scale == 0)
    device bf16_t* Y [[buffer(3)]],              // [num_tokens, n_heads, head_dim]
    constant QkL2ClipLogScaleParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.num_tokens) return;

    ulong base = (ulong(t) * p.n_heads + h) * p.head_dim;
    ulong s_base = ulong(h) * p.head_dim;
    float sum_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = bf16_to_f32(X[base + d]);
        if (p.has_scale != 0u) {
            v *= bf16_to_f32(Scale[s_base + d]);
        }
        sum_sq = fma(v, v, sum_sq);
    }
    float norm = sqrt(simd_sum(sum_sq));
    float clip_mult = min(1.0f, p.threshold / (norm + p.eps));
    float tau = 1.0f;
    if (p.has_log_scale != 0u) {
        float ratio = max(1.0f, (float(PosIds[t]) + 1.0f) / p.log_floor);
        tau = 1.0f + p.log_alpha * log(ratio);
    }
    float total_mult = clip_mult * tau;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = bf16_to_f32(X[base + d]);
        if (p.has_scale != 0u) {
            v *= bf16_to_f32(Scale[s_base + d]);
        }
        Y[base + d] = f32_to_bf16(v * total_mult);
    }
}

kernel void qk_l2_clip_log_scale_f32(
    const device float* X [[buffer(0)]],
    const device float* Scale [[buffer(1)]],
    const device uint* PosIds [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant QkL2ClipLogScaleParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.num_tokens) return;

    ulong base = (ulong(t) * p.n_heads + h) * p.head_dim;
    ulong s_base = ulong(h) * p.head_dim;
    float sum_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = X[base + d];
        if (p.has_scale != 0u) {
            v *= Scale[s_base + d];
        }
        sum_sq = fma(v, v, sum_sq);
    }
    float norm = sqrt(simd_sum(sum_sq));
    float clip_mult = min(1.0f, p.threshold / (norm + p.eps));
    float tau = 1.0f;
    if (p.has_log_scale != 0u) {
        float ratio = max(1.0f, (float(PosIds[t]) + 1.0f) / p.log_floor);
        tau = 1.0f + p.log_alpha * log(ratio);
    }
    float total_mult = clip_mult * tau;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = X[base + d];
        if (p.has_scale != 0u) {
            v *= Scale[s_base + d];
        }
        Y[base + d] = v * total_mult;
    }
}

// ============================================================================
// 7. Multi-Token Expert-Grouped NVFP4 / MXFP8 Sparse MoE Kernels (T >= 2)
//    Groups up to 4 tokens routed to the same expert into one tile so each
//    expert weight row (W13 / W2) is read & decoded ONCE per 4 tokens (2x-4x
//    less DRAM traffic on prefill & MTP speculative verify).
// ============================================================================

struct NvfpMoeTile {
    uint exp_id;
    uint cnt;
    uint p0;
    uint p1;
    uint p2;
    uint p3;
};

kernel void nvfp_moe_build_tiles_u32(
    const device uint* TopKIdx [[buffer(0)]],
    device NvfpMoeTile* Tiles [[buffer(1)]],
    device uint* TileCount [[buffer(2)]],
    constant NvfpMoeParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint tg_cnt[256];
    threadgroup uint tg_tile_off[256];
    threadgroup atomic_uint tg_cursor[256];

    atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_cnt[tid + 128u], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_cursor[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_cursor[tid + 128u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pairs = p.num_tokens * p.top_k;
    for (uint pair = tid; pair < pairs; pair += 128u) {
        uint e = TopKIdx[pair];
        if (e < p.num_experts) {
            atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint running = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            tg_tile_off[e] = running;
            uint c = atomic_load_explicit(&tg_cnt[e], memory_order_relaxed);
            running += (c + 3u) >> 2;
        }
        TileCount[0] = running;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pair = tid; pair < pairs; pair += 128u) {
        uint e = TopKIdx[pair];
        if (e >= p.num_experts) continue;
        uint slot = atomic_fetch_add_explicit(&tg_cursor[e], 1u, memory_order_relaxed);
        uint tile_idx = tg_tile_off[e] + (slot >> 2);
        uint lane4 = slot & 3u;
        if (lane4 == 0u) {
            uint c_tot = atomic_load_explicit(&tg_cnt[e], memory_order_relaxed);
            uint rem = c_tot - (slot & ~3u);
            Tiles[tile_idx].exp_id = e;
            Tiles[tile_idx].cnt = min(4u, rem);
            Tiles[tile_idx].p0 = pair;
        } else if (lane4 == 1u) {
            Tiles[tile_idx].p1 = pair;
        } else if (lane4 == 2u) {
            Tiles[tile_idx].p2 = pair;
        } else {
            Tiles[tile_idx].p3 = pair;
        }
    }
}

kernel void nvfp4_moe_gate_up_grouped_bf16(
    const device bf16_t* X [[buffer(0)]],
    const device uchar* W13 [[buffer(1)]],
    const device uchar* WS13 [[buffer(2)]],
    const device float* Amax [[buffer(3)]],
    const device NvfpMoeTile* Tiles [[buffer(4)]],
    const device uint* TileCount [[buffer(5)]],
    device bf16_t* Inter [[buffer(6)]],
    constant NvfpMoeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= TileCount[0]) return;
    uint half_id = lane >> 4;
    uint h_lane = lane & 15u;
    uint inter_row = tgid.x * 8u + sgitg * 2u + half_id;
    bool valid_row = inter_row < p.inter_dim;

    NvfpMoeTile tile = Tiles[tile_idx];
    uint exp_id = tile.exp_id;
    uint cnt = tile.cnt;
    uint p0 = tile.p0;
    uint p1 = (cnt > 1u) ? tile.p1 : p0;
    uint p2 = (cnt > 2u) ? tile.p2 : p0;
    uint p3 = (cnt > 3u) ? tile.p3 : p0;
    float outer_scale = Amax[exp_id] / p.outer_denom;

    float g0 = 0.0f, u0 = 0.0f;
    float g1 = 0.0f, u1 = 0.0f;
    float g2 = 0.0f, u2 = 0.0f;
    float g3 = 0.0f, u3 = 0.0f;
    if (valid_row) {
        ulong row_w_bytes = ulong(p.hidden_dim >> 1);
        ulong row_s_bytes = ulong(p.hidden_dim >> 4);
        ulong exp_rows = ulong(p.inter_dim) * 2ul;
        ulong gate_row_idx = ulong(exp_id) * exp_rows + ulong(inter_row) * 2ul;
        ulong up_row_idx = gate_row_idx + 1ul;

        const device ushort* wg_row = reinterpret_cast<const device ushort*>(W13 + gate_row_idx * row_w_bytes);
        const device uchar* sg_row = WS13 + gate_row_idx * row_s_bytes;
        const device ushort* wu_row = reinterpret_cast<const device ushort*>(W13 + up_row_idx * row_w_bytes);
        const device uchar* su_row = WS13 + up_row_idx * row_s_bytes;

        const device bf16_t* x0 = X + ulong(p0 / p.top_k) * p.hidden_dim;
        const device bf16_t* x1 = X + ulong(p1 / p.top_k) * p.hidden_dim;
        const device bf16_t* x2 = X + ulong(p2 / p.top_k) * p.hidden_dim;
        const device bf16_t* x3 = X + ulong(p3 / p.top_k) * p.hidden_dim;

        uint num_blocks = p.hidden_dim >> 4;
        for (uint blk = h_lane; blk < num_blocks; blk += 16u) {
            uint k0 = blk << 4;
            ushort4 wgp = *reinterpret_cast<const device ushort4*>(wg_row + (blk << 2));
            ushort4 wup = *reinterpret_cast<const device ushort4*>(wu_row + (blk << 2));
            float sg = nvfp_e4m3_to_f32(sg_row[blk]);
            float su = nvfp_e4m3_to_f32(su_row[blk]);

            float bg0 = 0.0f, bu0 = 0.0f;
            float bg1 = 0.0f, bu1 = 0.0f;
            float bg2 = 0.0f, bu2 = 0.0f;
            float bg3 = 0.0f, bu3 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 4u; ++q) {
                ushort wg_q = (q == 0u) ? wgp.x : (q == 1u) ? wgp.y : (q == 2u) ? wgp.z : wgp.w;
                ushort wu_q = (q == 0u) ? wup.x : (q == 1u) ? wup.y : (q == 2u) ? wup.z : wup.w;
                float4 wg = nvfp_decode_fp4_u16_f32(wg_q);
                float4 wu = nvfp_decode_fp4_u16_f32(wu_q);
                uint kq = k0 + (q << 2);
                float4 a = bf16x4_to_f32x4(x0 + kq);
                bg0 += dot(a, wg);
                bu0 += dot(a, wu);
                if (cnt > 1u) {
                    float4 b = bf16x4_to_f32x4(x1 + kq);
                    bg1 += dot(b, wg);
                    bu1 += dot(b, wu);
                }
                if (cnt > 2u) {
                    float4 c = bf16x4_to_f32x4(x2 + kq);
                    bg2 += dot(c, wg);
                    bu2 += dot(c, wu);
                }
                if (cnt > 3u) {
                    float4 d = bf16x4_to_f32x4(x3 + kq);
                    bg3 += dot(d, wg);
                    bu3 += dot(d, wu);
                }
            }
            g0 = fma(bg0, sg, g0);
            u0 = fma(bu0, su, u0);
            if (cnt > 1u) { g1 = fma(bg1, sg, g1); u1 = fma(bu1, su, u1); }
            if (cnt > 2u) { g2 = fma(bg2, sg, g2); u2 = fma(bu2, su, u2); }
            if (cnt > 3u) { g3 = fma(bg3, sg, g3); u3 = fma(bu3, su, u3); }
        }
    }

    float sg0 = nvfp_sub16_sum(g0) * outer_scale;
    float su0 = nvfp_sub16_sum(u0) * outer_scale;
    if (valid_row && h_lane == 0u) {
        Inter[ulong(p0) * p.inter_dim + inter_row] =
            f32_to_bf16(nvfp_situ_f32(sg0, p.gate_softcap) * nvfp_softcap_f32(su0, p.up_softcap));
    }
    if (cnt > 1u) {
        float sg1 = nvfp_sub16_sum(g1) * outer_scale;
        float su1 = nvfp_sub16_sum(u1) * outer_scale;
        if (valid_row && h_lane == 0u) {
            Inter[ulong(p1) * p.inter_dim + inter_row] =
                f32_to_bf16(nvfp_situ_f32(sg1, p.gate_softcap) * nvfp_softcap_f32(su1, p.up_softcap));
        }
    }
    if (cnt > 2u) {
        float sg2 = nvfp_sub16_sum(g2) * outer_scale;
        float su2 = nvfp_sub16_sum(u2) * outer_scale;
        if (valid_row && h_lane == 0u) {
            Inter[ulong(p2) * p.inter_dim + inter_row] =
                f32_to_bf16(nvfp_situ_f32(sg2, p.gate_softcap) * nvfp_softcap_f32(su2, p.up_softcap));
        }
    }
    if (cnt > 3u) {
        float sg3 = nvfp_sub16_sum(g3) * outer_scale;
        float su3 = nvfp_sub16_sum(u3) * outer_scale;
        if (valid_row && h_lane == 0u) {
            Inter[ulong(p3) * p.inter_dim + inter_row] =
                f32_to_bf16(nvfp_situ_f32(sg3, p.gate_softcap) * nvfp_softcap_f32(su3, p.up_softcap));
        }
    }
}

kernel void nvfp4_moe_down_grouped_f32(
    const device bf16_t* Inter [[buffer(0)]],
    const device uchar* W2 [[buffer(1)]],
    const device uchar* WS2 [[buffer(2)]],
    const device float* Amax [[buffer(3)]],
    const device float* TopKW [[buffer(4)]],
    const device NvfpMoeTile* Tiles [[buffer(5)]],
    const device uint* TileCount [[buffer(6)]],
    device float* PartialOut [[buffer(7)]],
    constant NvfpMoeParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= TileCount[0]) return;
    uint sub = lane >> 3;
    uint sub_lane = lane & 7u;
    uint out_row = tgid.x * 16u + sgitg * 4u + sub;
    bool valid_row = out_row < p.hidden_dim;

    NvfpMoeTile tile = Tiles[tile_idx];
    uint exp_id = tile.exp_id;
    uint cnt = tile.cnt;
    uint p0 = tile.p0;
    uint p1 = (cnt > 1u) ? tile.p1 : p0;
    uint p2 = (cnt > 2u) ? tile.p2 : p0;
    uint p3 = (cnt > 3u) ? tile.p3 : p0;
    float outer_scale = Amax[exp_id] / p.outer_denom;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    if (valid_row) {
        ulong row_w_bytes = ulong(p.inter_dim >> 1);
        ulong row_s_bytes = ulong(p.inter_dim >> 4);
        ulong w_row_idx = ulong(exp_id) * ulong(p.hidden_dim) + ulong(out_row);
        const device ushort* w_row = reinterpret_cast<const device ushort*>(W2 + w_row_idx * row_w_bytes);
        const device uchar* s_row = WS2 + w_row_idx * row_s_bytes;

        const device bf16_t* i0 = Inter + ulong(p0) * p.inter_dim;
        const device bf16_t* i1 = Inter + ulong(p1) * p.inter_dim;
        const device bf16_t* i2 = Inter + ulong(p2) * p.inter_dim;
        const device bf16_t* i3 = Inter + ulong(p3) * p.inter_dim;

        uint num_blocks = p.inter_dim >> 4;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            float sc = nvfp_e4m3_to_f32(s_row[blk]);
            uint k0 = blk << 4;
            ushort4 wp = *reinterpret_cast<const device ushort4*>(w_row + (blk << 2));
            float4 w0 = nvfp_decode_fp4_u16_f32(wp.x);
            float4 w1 = nvfp_decode_fp4_u16_f32(wp.y);
            float4 w2 = nvfp_decode_fp4_u16_f32(wp.z);
            float4 w3 = nvfp_decode_fp4_u16_f32(wp.w);

            float d0 = dot(bf16x4_to_f32x4(i0 + k0), w0)
                     + dot(bf16x4_to_f32x4(i0 + k0 + 4u), w1)
                     + dot(bf16x4_to_f32x4(i0 + k0 + 8u), w2)
                     + dot(bf16x4_to_f32x4(i0 + k0 + 12u), w3);
            c0 = fma(d0, sc, c0);
            if (cnt > 1u) {
                float d1 = dot(bf16x4_to_f32x4(i1 + k0), w0)
                         + dot(bf16x4_to_f32x4(i1 + k0 + 4u), w1)
                         + dot(bf16x4_to_f32x4(i1 + k0 + 8u), w2)
                         + dot(bf16x4_to_f32x4(i1 + k0 + 12u), w3);
                c1 = fma(d1, sc, c1);
            }
            if (cnt > 2u) {
                float d2 = dot(bf16x4_to_f32x4(i2 + k0), w0)
                         + dot(bf16x4_to_f32x4(i2 + k0 + 4u), w1)
                         + dot(bf16x4_to_f32x4(i2 + k0 + 8u), w2)
                         + dot(bf16x4_to_f32x4(i2 + k0 + 12u), w3);
                c2 = fma(d2, sc, c2);
            }
            if (cnt > 3u) {
                float d3 = dot(bf16x4_to_f32x4(i3 + k0), w0)
                         + dot(bf16x4_to_f32x4(i3 + k0 + 4u), w1)
                         + dot(bf16x4_to_f32x4(i3 + k0 + 8u), w2)
                         + dot(bf16x4_to_f32x4(i3 + k0 + 12u), w3);
                c3 = fma(d3, sc, c3);
            }
        }
    }

    float r0 = nvfp_sub8_sum(c0);
    if (valid_row && sub_lane == 0u) {
        PartialOut[ulong(p0) * p.hidden_dim + out_row] = r0 * (outer_scale * TopKW[p0]);
    }
    if (cnt > 1u) {
        float r1 = nvfp_sub8_sum(c1);
        if (valid_row && sub_lane == 0u) {
            PartialOut[ulong(p1) * p.hidden_dim + out_row] = r1 * (outer_scale * TopKW[p1]);
        }
    }
    if (cnt > 2u) {
        float r2 = nvfp_sub8_sum(c2);
        if (valid_row && sub_lane == 0u) {
            PartialOut[ulong(p2) * p.hidden_dim + out_row] = r2 * (outer_scale * TopKW[p2]);
        }
    }
    if (cnt > 3u) {
        float r3 = nvfp_sub8_sum(c3);
        if (valid_row && sub_lane == 0u) {
            PartialOut[ulong(p3) * p.hidden_dim + out_row] = r3 * (outer_scale * TopKW[p3]);
        }
    }
}

kernel void mxfp8_moe_gate_up_grouped_bf16(
    const device bf16_t* X [[buffer(0)]],
    const device uchar* W13 [[buffer(1)]],
    const device uchar* WS13 [[buffer(2)]],
    const device NvfpMoeTile* Tiles [[buffer(3)]],
    const device uint* TileCount [[buffer(4)]],
    device bf16_t* Inter [[buffer(5)]],
    constant NvfpMoeParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= TileCount[0]) return;
    uint sub = lane >> 3;
    uint sub_lane = lane & 7u;
    uint inter_row = tgid.x * 16u + sgitg * 4u + sub;
    bool valid_row = inter_row < p.inter_dim;

    NvfpMoeTile tile = Tiles[tile_idx];
    uint exp_id = tile.exp_id;
    uint cnt = tile.cnt;
    uint p0 = tile.p0;
    uint p1 = (cnt > 1u) ? tile.p1 : p0;
    uint p2 = (cnt > 2u) ? tile.p2 : p0;
    uint p3 = (cnt > 3u) ? tile.p3 : p0;

    float g0 = 0.0f, u0 = 0.0f;
    float g1 = 0.0f, u1 = 0.0f;
    float g2 = 0.0f, u2 = 0.0f;
    float g3 = 0.0f, u3 = 0.0f;
    if (valid_row) {
        ulong row_w_bytes = ulong(p.hidden_dim);
        ulong row_s_bytes = ulong(p.hidden_dim >> 5);
        ulong exp_rows = ulong(p.inter_dim) * 2ul;
        ulong gate_row_idx = ulong(exp_id) * exp_rows + ulong(inter_row) * 2ul;
        ulong up_row_idx = gate_row_idx + 1ul;

        const device uint* wg_row = reinterpret_cast<const device uint*>(W13 + gate_row_idx * row_w_bytes);
        const device uchar* sg_row = WS13 + gate_row_idx * row_s_bytes;
        const device uint* wu_row = reinterpret_cast<const device uint*>(W13 + up_row_idx * row_w_bytes);
        const device uchar* su_row = WS13 + up_row_idx * row_s_bytes;

        const device bf16_t* x0 = X + ulong(p0 / p.top_k) * p.hidden_dim;
        const device bf16_t* x1 = X + ulong(p1 / p.top_k) * p.hidden_dim;
        const device bf16_t* x2 = X + ulong(p2 / p.top_k) * p.hidden_dim;
        const device bf16_t* x3 = X + ulong(p3 / p.top_k) * p.hidden_dim;

        uint num_blocks = p.hidden_dim >> 5;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            uint k0 = blk << 5;
            float sg = nvfp_ue8m0_to_float(sg_row[blk]);
            float su = nvfp_ue8m0_to_float(su_row[blk]);
            uint4 wg_a = *reinterpret_cast<const device uint4*>(wg_row + (blk << 3));
            uint4 wg_b = *reinterpret_cast<const device uint4*>(wg_row + (blk << 3) + 4u);
            uint4 wu_a = *reinterpret_cast<const device uint4*>(wu_row + (blk << 3));
            uint4 wu_b = *reinterpret_cast<const device uint4*>(wu_row + (blk << 3) + 4u);

            float bg0 = 0.0f, bu0 = 0.0f;
            float bg1 = 0.0f, bu1 = 0.0f;
            float bg2 = 0.0f, bu2 = 0.0f;
            float bg3 = 0.0f, bu3 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < 8u; ++q) {
                uint wg_u = (q == 0u) ? wg_a.x : (q == 1u) ? wg_a.y : (q == 2u) ? wg_a.z : (q == 3u) ? wg_a.w
                          : (q == 4u) ? wg_b.x : (q == 5u) ? wg_b.y : (q == 6u) ? wg_b.z : wg_b.w;
                uint wu_u = (q == 0u) ? wu_a.x : (q == 1u) ? wu_a.y : (q == 2u) ? wu_a.z : (q == 3u) ? wu_a.w
                          : (q == 4u) ? wu_b.x : (q == 5u) ? wu_b.y : (q == 6u) ? wu_b.z : wu_b.w;
                float4 fg = nvfp_decode_fp8_u32_f32(wg_u);
                float4 fu = nvfp_decode_fp8_u32_f32(wu_u);
                uint kq = k0 + (q << 2);
                float4 a = bf16x4_to_f32x4(x0 + kq);
                bg0 += dot(a, fg);
                bu0 += dot(a, fu);
                if (cnt > 1u) {
                    float4 b = bf16x4_to_f32x4(x1 + kq);
                    bg1 += dot(b, fg);
                    bu1 += dot(b, fu);
                }
                if (cnt > 2u) {
                    float4 c = bf16x4_to_f32x4(x2 + kq);
                    bg2 += dot(c, fg);
                    bu2 += dot(c, fu);
                }
                if (cnt > 3u) {
                    float4 d = bf16x4_to_f32x4(x3 + kq);
                    bg3 += dot(d, fg);
                    bu3 += dot(d, fu);
                }
            }
            g0 = fma(bg0, sg, g0);
            u0 = fma(bu0, su, u0);
            if (cnt > 1u) { g1 = fma(bg1, sg, g1); u1 = fma(bu1, su, u1); }
            if (cnt > 2u) { g2 = fma(bg2, sg, g2); u2 = fma(bu2, su, u2); }
            if (cnt > 3u) { g3 = fma(bg3, sg, g3); u3 = fma(bu3, su, u3); }
        }
    }

    float sg0 = nvfp_sub8_sum(g0);
    float su0 = nvfp_sub8_sum(u0);
    if (valid_row && sub_lane == 0u) {
        Inter[ulong(p0) * p.inter_dim + inter_row] =
            f32_to_bf16(nvfp_situ_f32(sg0, p.gate_softcap) * nvfp_softcap_f32(su0, p.up_softcap));
    }
    if (cnt > 1u) {
        float sg1 = nvfp_sub8_sum(g1);
        float su1 = nvfp_sub8_sum(u1);
        if (valid_row && sub_lane == 0u) {
            Inter[ulong(p1) * p.inter_dim + inter_row] =
                f32_to_bf16(nvfp_situ_f32(sg1, p.gate_softcap) * nvfp_softcap_f32(su1, p.up_softcap));
        }
    }
    if (cnt > 2u) {
        float sg2 = nvfp_sub8_sum(g2);
        float su2 = nvfp_sub8_sum(u2);
        if (valid_row && sub_lane == 0u) {
            Inter[ulong(p2) * p.inter_dim + inter_row] =
                f32_to_bf16(nvfp_situ_f32(sg2, p.gate_softcap) * nvfp_softcap_f32(su2, p.up_softcap));
        }
    }
    if (cnt > 3u) {
        float sg3 = nvfp_sub8_sum(g3);
        float su3 = nvfp_sub8_sum(u3);
        if (valid_row && sub_lane == 0u) {
            Inter[ulong(p3) * p.inter_dim + inter_row] =
                f32_to_bf16(nvfp_situ_f32(sg3, p.gate_softcap) * nvfp_softcap_f32(su3, p.up_softcap));
        }
    }
}

kernel void mxfp8_moe_down_grouped_f32(
    const device bf16_t* Inter [[buffer(0)]],
    const device uchar* W2 [[buffer(1)]],
    const device uchar* WS2 [[buffer(2)]],
    const device float* TopKW [[buffer(3)]],
    const device NvfpMoeTile* Tiles [[buffer(4)]],
    const device uint* TileCount [[buffer(5)]],
    device float* PartialOut [[buffer(6)]],
    constant NvfpMoeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tile_idx = tgid.y;
    if (tile_idx >= TileCount[0]) return;
    uint sub = lane >> 3;
    uint sub_lane = lane & 7u;
    uint out_row = tgid.x * 16u + sgitg * 4u + sub;
    bool valid_row = out_row < p.hidden_dim;

    NvfpMoeTile tile = Tiles[tile_idx];
    uint exp_id = tile.exp_id;
    uint cnt = tile.cnt;
    uint p0 = tile.p0;
    uint p1 = (cnt > 1u) ? tile.p1 : p0;
    uint p2 = (cnt > 2u) ? tile.p2 : p0;
    uint p3 = (cnt > 3u) ? tile.p3 : p0;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    if (valid_row) {
        ulong row_w_bytes = ulong(p.inter_dim);
        ulong row_s_bytes = ulong(p.inter_dim >> 5);
        ulong w_row_idx = ulong(exp_id) * ulong(p.hidden_dim) + ulong(out_row);
        const device uint* w_row = reinterpret_cast<const device uint*>(W2 + w_row_idx * row_w_bytes);
        const device uchar* s_row = WS2 + w_row_idx * row_s_bytes;

        const device bf16_t* i0 = Inter + ulong(p0) * p.inter_dim;
        const device bf16_t* i1 = Inter + ulong(p1) * p.inter_dim;
        const device bf16_t* i2 = Inter + ulong(p2) * p.inter_dim;
        const device bf16_t* i3 = Inter + ulong(p3) * p.inter_dim;

        uint num_blocks = p.inter_dim >> 5;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            float sc = nvfp_ue8m0_to_float(s_row[blk]);
            uint k0 = blk << 5;
            uint4 wp0 = *reinterpret_cast<const device uint4*>(w_row + (blk << 3));
            uint4 wp1 = *reinterpret_cast<const device uint4*>(w_row + (blk << 3) + 4u);
            float4 w0 = nvfp_decode_fp8_u32_f32(wp0.x);
            float4 w1 = nvfp_decode_fp8_u32_f32(wp0.y);
            float4 w2 = nvfp_decode_fp8_u32_f32(wp0.z);
            float4 w3 = nvfp_decode_fp8_u32_f32(wp0.w);
            float4 w4 = nvfp_decode_fp8_u32_f32(wp1.x);
            float4 w5 = nvfp_decode_fp8_u32_f32(wp1.y);
            float4 w6 = nvfp_decode_fp8_u32_f32(wp1.z);
            float4 w7 = nvfp_decode_fp8_u32_f32(wp1.w);

            float d0 = dot(bf16x4_to_f32x4(i0 + k0), w0) + dot(bf16x4_to_f32x4(i0 + k0 + 4u), w1)
                     + dot(bf16x4_to_f32x4(i0 + k0 + 8u), w2) + dot(bf16x4_to_f32x4(i0 + k0 + 12u), w3)
                     + dot(bf16x4_to_f32x4(i0 + k0 + 16u), w4) + dot(bf16x4_to_f32x4(i0 + k0 + 20u), w5)
                     + dot(bf16x4_to_f32x4(i0 + k0 + 24u), w6) + dot(bf16x4_to_f32x4(i0 + k0 + 28u), w7);
            c0 = fma(d0, sc, c0);
            if (cnt > 1u) {
                float d1 = dot(bf16x4_to_f32x4(i1 + k0), w0) + dot(bf16x4_to_f32x4(i1 + k0 + 4u), w1)
                         + dot(bf16x4_to_f32x4(i1 + k0 + 8u), w2) + dot(bf16x4_to_f32x4(i1 + k0 + 12u), w3)
                         + dot(bf16x4_to_f32x4(i1 + k0 + 16u), w4) + dot(bf16x4_to_f32x4(i1 + k0 + 20u), w5)
                         + dot(bf16x4_to_f32x4(i1 + k0 + 24u), w6) + dot(bf16x4_to_f32x4(i1 + k0 + 28u), w7);
                c1 = fma(d1, sc, c1);
            }
            if (cnt > 2u) {
                float d2 = dot(bf16x4_to_f32x4(i2 + k0), w0) + dot(bf16x4_to_f32x4(i2 + k0 + 4u), w1)
                         + dot(bf16x4_to_f32x4(i2 + k0 + 8u), w2) + dot(bf16x4_to_f32x4(i2 + k0 + 12u), w3)
                         + dot(bf16x4_to_f32x4(i2 + k0 + 16u), w4) + dot(bf16x4_to_f32x4(i2 + k0 + 20u), w5)
                         + dot(bf16x4_to_f32x4(i2 + k0 + 24u), w6) + dot(bf16x4_to_f32x4(i2 + k0 + 28u), w7);
                c2 = fma(d2, sc, c2);
            }
            if (cnt > 3u) {
                float d3 = dot(bf16x4_to_f32x4(i3 + k0), w0) + dot(bf16x4_to_f32x4(i3 + k0 + 4u), w1)
                         + dot(bf16x4_to_f32x4(i3 + k0 + 8u), w2) + dot(bf16x4_to_f32x4(i3 + k0 + 12u), w3)
                         + dot(bf16x4_to_f32x4(i3 + k0 + 16u), w4) + dot(bf16x4_to_f32x4(i3 + k0 + 20u), w5)
                         + dot(bf16x4_to_f32x4(i3 + k0 + 24u), w6) + dot(bf16x4_to_f32x4(i3 + k0 + 28u), w7);
                c3 = fma(d3, sc, c3);
            }
        }
    }

    float r0 = nvfp_sub8_sum(c0);
    if (valid_row && sub_lane == 0u) {
        PartialOut[ulong(p0) * p.hidden_dim + out_row] = r0 * TopKW[p0];
    }
    if (cnt > 1u) {
        float r1 = nvfp_sub8_sum(c1);
        if (valid_row && sub_lane == 0u) {
            PartialOut[ulong(p1) * p.hidden_dim + out_row] = r1 * TopKW[p1];
        }
    }
    if (cnt > 2u) {
        float r2 = nvfp_sub8_sum(c2);
        if (valid_row && sub_lane == 0u) {
            PartialOut[ulong(p2) * p.hidden_dim + out_row] = r2 * TopKW[p2];
        }
    }
    if (cnt > 3u) {
        float r3 = nvfp_sub8_sum(c3);
        if (valid_row && sub_lane == 0u) {
            PartialOut[ulong(p3) * p.hidden_dim + out_row] = r3 * TopKW[p3];
        }
    }
}

kernel void nvfp_moe_reduce_pairs_f32(
    const device float* PartialOut [[buffer(0)]],
    const device uint* TopKIdx [[buffer(1)]],
    device float* Out [[buffer(2)]],
    constant NvfpMoeParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint tok = gid.y;
    if (col >= p.hidden_dim || tok >= p.num_tokens) return;
    float acc = 0.0f;
    uint base_pair = tok * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint pair_idx = base_pair + k;
        if (TopKIdx[pair_idx] < p.num_experts) {
            acc += PartialOut[ulong(pair_idx) * p.hidden_dim + col];
        }
    }
    Out[ulong(tok) * p.hidden_dim + col] = acc;
}
