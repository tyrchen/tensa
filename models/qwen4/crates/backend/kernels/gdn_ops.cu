// CUDA port of crates/metal-runtime/shaders/gdn_ops.metal: Gated DeltaNet fused conv + SiLU +
// Q/K L2-norm + (g, beta), the packed recurrent delta step and the gated RMSNorm. Algorithms, work
// decomposition and reduction order mirror the Metal kernels; launch geometry is identical (see
// crates/metal-runtime/src/ops.rs).
//
// prev_conv_state / new_conv_state are not __restrict__: callers may alias them (Metal comment on
// MTP verify snapshots).
//
// Every kernel here runs one warp per grid row with threadgroup (32, 4, 1): x spans exactly one
// warp, so every grid-bounds exit below is warp-uniform and the simd_sum collectives stay
// convergent.
#include "common.cuh"

namespace gdn_detail {

struct GdnParams {
    uint S;
    uint HK;
    uint HV;
    uint D;
    uint conv_k;
    uint in_stride;
    uint z_off;
    uint b_off;
    uint a_off;
    uint use_sigmoid;  // 0 = SiLU, 1 = sigmoid
    float eps;
};

struct F4 {
    float x, y, z, w;
};

// Metal bfloat4 load/store: one 8-byte access, same alignment Metal relies on.
__device__ __forceinline__ F4 load_bf4(const bfloat* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return F4{q4_bf16_to_f32(static_cast<ushort>(u.x & 0xffffu)), q4_bf16_to_f32(static_cast<ushort>(u.x >> 16)),
              q4_bf16_to_f32(static_cast<ushort>(u.y & 0xffffu)), q4_bf16_to_f32(static_cast<ushort>(u.y >> 16))};
}

__device__ __forceinline__ void store_bf4(bfloat* p, float a, float b, float c, float d) {
    uint2 u;
    u.x = static_cast<uint>(q4_f32_to_bf16(a)) | (static_cast<uint>(q4_f32_to_bf16(b)) << 16);
    u.y = static_cast<uint>(q4_f32_to_bf16(c)) | (static_cast<uint>(q4_f32_to_bf16(d)) << 16);
    *reinterpret_cast<uint2*>(p) = u;
}

__device__ __forceinline__ float q4_f16_to_f32(ushort h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ ushort q4_f32_to_f16(float f) {
    ushort h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float4 load_state4_fp32_cs(const void* base, size_t off) {
    return __ldcs(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(base) + off));
}

__device__ __forceinline__ void store_state4_fp32_cs(void* base, size_t off, float a, float b, float c, float d) {
    __stcs(reinterpret_cast<float4*>(reinterpret_cast<float*>(base) + off), make_float4(a, b, c, d));
}

__device__ __forceinline__ float4 load_state4_fp16_cs(const void* base, size_t off) {
    const uint2 u = __ldcs(reinterpret_cast<const uint2*>(reinterpret_cast<const ushort*>(base) + off));
    return make_float4(
        q4_f16_to_f32(static_cast<ushort>(u.x & 0xffffu)),
        q4_f16_to_f32(static_cast<ushort>(u.x >> 16)),
        q4_f16_to_f32(static_cast<ushort>(u.y & 0xffffu)),
        q4_f16_to_f32(static_cast<ushort>(u.y >> 16))
    );
}

__device__ __forceinline__ void store_state4_fp16_cs(void* base, size_t off, float a, float b, float c, float d) {
    uint2 u;
    u.x = static_cast<uint>(q4_f32_to_f16(a)) | (static_cast<uint>(q4_f32_to_f16(b)) << 16);
    u.y = static_cast<uint>(q4_f32_to_f16(c)) | (static_cast<uint>(q4_f32_to_f16(d)) << 16);
    __stcs(reinterpret_cast<uint2*>(reinterpret_cast<ushort*>(base) + off), u);
}

__device__ __forceinline__ float4 load_state4_int8_cs(
    const void* base, size_t off, uint hv, uint dv, uint hv_total, uint dk
) {
    const size_t scale_byte_off = size_t(hv_total) * size_t(dk) * size_t(dk);
    const ushort sc_h = reinterpret_cast<const ushort*>(
        reinterpret_cast<const uchar*>(base) + scale_byte_off
    )[size_t(hv) * size_t(dk) + dv];
    const float sc = q4_f16_to_f32(sc_h);
    const uint packed = __ldcs(reinterpret_cast<const uint*>(
        reinterpret_cast<const int8_t*>(base) + off
    ));
    const int8_t q0 = static_cast<int8_t>(packed & 0xffu);
    const int8_t q1 = static_cast<int8_t>((packed >> 8) & 0xffu);
    const int8_t q2 = static_cast<int8_t>((packed >> 16) & 0xffu);
    const int8_t q3 = static_cast<int8_t>((packed >> 24) & 0xffu);
    return make_float4(float(q0) * sc, float(q1) * sc, float(q2) * sc, float(q3) * sc);
}

__device__ __forceinline__ void store_state4_int8_cs(
    void* base, size_t off, uint hv, uint dv, uint hv_total, uint dk, uint lane,
    float a, float b, float c, float d
) {
    float amax = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (amax > 0.0f) ? (__frcp_rn(amax) * 127.0f) : 0.0f;
    auto q_clip = [](float v) -> uint {
        int qi = __float2int_rn(v);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        return static_cast<uint>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };
    const uint packed = q_clip(a * inv_sc)
        | (q_clip(b * inv_sc) << 8)
        | (q_clip(c * inv_sc) << 16)
        | (q_clip(d * inv_sc) << 24);
    __stcs(reinterpret_cast<uint*>(reinterpret_cast<int8_t*>(base) + off), packed);
    if (lane == 0u) {
        const size_t scale_byte_off = size_t(hv_total) * size_t(dk) * size_t(dk);
        reinterpret_cast<ushort*>(
            reinterpret_cast<uchar*>(base) + scale_byte_off
        )[size_t(hv) * size_t(dk) + dv] = q4_f32_to_f16(sc);
    }
}

__device__ __forceinline__ float subwarp8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float subwarp8_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float4 unpack_i8x4_sc_f4(uint packed, float sc) {
    return make_float4(
        float(static_cast<int8_t>(packed & 0xffu)) * sc,
        float(static_cast<int8_t>((packed >> 8) & 0xffu)) * sc,
        float(static_cast<int8_t>((packed >> 16) & 0xffu)) * sc,
        float(static_cast<int8_t>((packed >> 24) & 0xffu)) * sc
    );
}

__device__ __forceinline__ uint pack_i8x4_sc_f4(float4 v, float inv_sc) {
    auto q_clip = [](float x) -> uint {
        int qi = __float2int_rn(x);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        return static_cast<uint>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };
    return q_clip(v.x * inv_sc)
        | (q_clip(v.y * inv_sc) << 8)
        | (q_clip(v.z * inv_sc) << 16)
        | (q_clip(v.w * inv_sc) << 24);
}

__device__ __forceinline__ void unpack_i8x4_sc(uint packed, float sc, float* dst) {
    const float4 v = unpack_i8x4_sc_f4(packed, sc);
    dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
}

__device__ __forceinline__ uint pack_i8x4_sc(const float* src, float inv_sc) {
    return pack_i8x4_sc_f4(make_float4(src[0], src[1], src[2], src[3]), inv_sc);
}

// Per-`(step, b, hv)` compact replay record for 1-Write Optimistic GDN Verify + Sparse Reject Replay
// (`clade:RFC-132` P1): 16-byte aligned (`784 B` = 3 x 128 BF16 + 2 F32 + 8 B pad).
struct __align__(16) GdnReplayHead {
    bfloat q[128u];
    bfloat k[128u];
    bfloat v[128u];
    float g;
    float beta;
    uint _pad[2u];
};

// 64-byte slot descriptor for Mega-Fused 1-Write Optimistic GDN Verify (`STEPS in {2, 3, 4}`).
struct GdnVerify1WriteSlotDesc {
    unsigned long long prev_conv;
    unsigned long long new_conv[4u];
    unsigned long long rec_state;   // read-only S_t (untouched during verify!)
    unsigned long long spec_state;  // write-only S_{t+STEPS} (single full state write!)
    unsigned long long _pad;
};

// 40-byte slot descriptor for Mega-Fused Varlen Batched GDN Prefill (`clade:RFC-132`).
// Byte-identical to Rust `#[repr(C)] GdnVarlenPrefillSlotDesc`.
struct GdnVarlenPrefillSlotDesc {
    unsigned long long rec_state;
    unsigned long long conv_in;
    unsigned long long conv_out;
    uint tok_off;
    uint tok_len;
    uint zero_init;
    uint _pad;
};
static_assert(sizeof(GdnVarlenPrefillSlotDesc) == 40, "GdnVarlenPrefillSlotDesc size mismatch");

// Vectorized coalesced INT8 per-row scale preload/flush (`clade:RFC-131` M1):
// One warp loads or stores all 128 FP16 scales for `(hv, 0..128)` as 32x `uint2` (256 bytes,
// 2 cache sectors) instead of 128 uncoalesced 2-byte scalar transactions in the hot loop.
__device__ __forceinline__ void preload_int8_scales_warp(
    const void* base, uint hv, uint hv_total, uint dk, uint lane, float* s_in_sc
) {
    const size_t scale_byte_off = size_t(hv_total) * size_t(dk) * size_t(dk);
    const ushort* sc_ptr = reinterpret_cast<const ushort*>(
        reinterpret_cast<const uchar*>(base) + scale_byte_off
    ) + size_t(hv) * size_t(dk) + size_t(lane * 4u);
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(sc_ptr));
    s_in_sc[lane * 4u + 0u] = q4_f16_to_f32(static_cast<ushort>(u.x & 0xffffu));
    s_in_sc[lane * 4u + 1u] = q4_f16_to_f32(static_cast<ushort>(u.x >> 16));
    s_in_sc[lane * 4u + 2u] = q4_f16_to_f32(static_cast<ushort>(u.y & 0xffffu));
    s_in_sc[lane * 4u + 3u] = q4_f16_to_f32(static_cast<ushort>(u.y >> 16));
}

__device__ __forceinline__ void flush_int8_scales_warp(
    void* base, uint hv, uint hv_total, uint dk, uint lane, const ushort* s_out_sc
) {
    const size_t scale_byte_off = size_t(hv_total) * size_t(dk) * size_t(dk);
    ushort* sc_ptr = reinterpret_cast<ushort*>(
        reinterpret_cast<uchar*>(base) + scale_byte_off
    ) + size_t(hv) * size_t(dk) + size_t(lane * 4u);
    uint2 u;
    u.x = static_cast<uint>(s_out_sc[lane * 4u + 0u])
        | (static_cast<uint>(s_out_sc[lane * 4u + 1u]) << 16);
    u.y = static_cast<uint>(s_out_sc[lane * 4u + 2u])
        | (static_cast<uint>(s_out_sc[lane * 4u + 3u]) << 16);
    *reinterpret_cast<uint2*>(sc_ptr) = u;
}

__device__ __forceinline__ float4 load_state4_int8_cs_sc(
    const void* base, size_t off, float sc
) {
    const uint packed = __ldcs(reinterpret_cast<const uint*>(
        reinterpret_cast<const int8_t*>(base) + off
    ));
    const int8_t q0 = static_cast<int8_t>(packed & 0xffu);
    const int8_t q1 = static_cast<int8_t>((packed >> 8) & 0xffu);
    const int8_t q2 = static_cast<int8_t>((packed >> 16) & 0xffu);
    const int8_t q3 = static_cast<int8_t>((packed >> 24) & 0xffu);
    return make_float4(float(q0) * sc, float(q1) * sc, float(q2) * sc, float(q3) * sc);
}

__device__ __forceinline__ void store_state4_int8_cs_sc(
    void* base, size_t off, uint lane,
    float a, float b, float c, float d, ushort* out_sc_slot
) {
    float amax = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (amax > 0.0f) ? (__frcp_rn(amax) * 127.0f) : 0.0f;
    auto q_clip = [](float v) -> uint {
        int qi = __float2int_rn(v);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        return static_cast<uint>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };
    const uint packed = q_clip(a * inv_sc)
        | (q_clip(b * inv_sc) << 8)
        | (q_clip(c * inv_sc) << 16)
        | (q_clip(d * inv_sc) << 24);
    __stcs(reinterpret_cast<uint*>(reinterpret_cast<int8_t*>(base) + off), packed);
    if (lane == 0u) {
        *out_sc_slot = q4_f32_to_f16(sc);
    }
}

template <int STATE_FMT>
__device__ __forceinline__ float4 load_state4_cs_sc(const void* base, size_t off, float sc) {
    if constexpr (STATE_FMT == 2) {
        return load_state4_int8_cs_sc(base, off, sc);
    } else if constexpr (STATE_FMT == 1) {
        return load_state4_fp16_cs(base, off);
    } else {
        return load_state4_fp32_cs(base, off);
    }
}

template <int STATE_FMT>
__device__ __forceinline__ void store_state4_cs_sc(
    void* base, size_t off, uint lane,
    float a, float b, float c, float d, ushort* out_sc_slot
) {
    if constexpr (STATE_FMT == 2) {
        store_state4_int8_cs_sc(base, off, lane, a, b, c, d, out_sc_slot);
    } else if constexpr (STATE_FMT == 1) {
        store_state4_fp16_cs(base, off, a, b, c, d);
    } else {
        store_state4_fp32_cs(base, off, a, b, c, d);
    }
}

// STATE_FMT: 0 = FP32, 1 = FP16, 2 = INT8 per-[hv, dv] row with inline trailing FP16 scales.
template <int STATE_FMT>
__device__ __forceinline__ float4 load_state4_cs(
    const void* base, size_t off, uint hv, uint dv, uint hv_total, uint dk
) {
    if constexpr (STATE_FMT == 2) {
        return load_state4_int8_cs(base, off, hv, dv, hv_total, dk);
    } else if constexpr (STATE_FMT == 1) {
        return load_state4_fp16_cs(base, off);
    } else {
        return load_state4_fp32_cs(base, off);
    }
}

template <int STATE_FMT>
__device__ __forceinline__ void store_state4_cs(
    void* base, size_t off, uint hv, uint dv, uint hv_total, uint dk, uint lane,
    float a, float b, float c, float d
) {
    if constexpr (STATE_FMT == 2) {
        store_state4_int8_cs(base, off, hv, dv, hv_total, dk, lane, a, b, c, d);
    } else if constexpr (STATE_FMT == 1) {
        store_state4_fp16_cs(base, off, a, b, c, d);
    } else {
        store_state4_fp32_cs(base, off, a, b, c, d);
    }
}

struct GdnVerify3SlotDesc {
    unsigned long long rec_state;
    unsigned long long spec1_state;
    unsigned long long spec2_state;
};

// g = exp(-exp(a_log) * softplus(a + dt_bias)), beta = sigmoid(b) for value head h of token s.
__device__ __forceinline__ void compute_g_beta(const bfloat* __restrict__ proj_all, const float* __restrict__ a_log,
                                               const bfloat* __restrict__ dt_bias, float* __restrict__ g_out,
                                               float* __restrict__ beta_out, const GdnParams& p, uint s, uint h) {
    const size_t row = size_t(s) * size_t(p.in_stride);
    const size_t out_idx = size_t(s) * size_t(p.HV) + h;
    const float av = float(proj_all[row + p.a_off + h]) + float(dt_bias[h]);
    const float sp = (av > 20.0f) ? av : logf(1.0f + expf(av));
    const float a_exp = expf(a_log[h]);
    g_out[out_idx] = expf(-a_exp * sp);
    const float bv = float(proj_all[row + p.b_off + h]);
    beta_out[out_idx] = 1.0f / (1.0f + expf(-bv));
}

// Causal Conv1d(conv_k) + SiLU for channel ch of token s; also writes the trailing conv_state rows
// on the last token. Returns the SiLU output.
__device__ __forceinline__ float conv_silu_channel(const bfloat* __restrict__ proj_all,
                                                   const bfloat* prev_conv_state,
                                                   const bfloat* __restrict__ conv_w,
                                                   bfloat* new_conv_state, const GdnParams& p,
                                                   uint conv_dim, uint keep, uint s, uint ch) {
    const bfloat* cw = conv_w + size_t(ch) * size_t(p.conv_k);
    float acc = 0.0f;
    for (uint k = 0; k < p.conv_k; ++k) {
        const int t_in = int(s) + int(k) - int(keep);
        float x_tap;
        if (t_in < 0) {
            x_tap = float(prev_conv_state[size_t(t_in + int(keep)) * size_t(conv_dim) + ch]);
        } else {
            x_tap = float(proj_all[size_t(t_in) * size_t(p.in_stride) + ch]);
        }
        acc = fmaf(x_tap, float(cw[k]), acc);
    }
    if (s == p.S - 1) {
        for (uint k = 0; k < keep; ++k) {
            const int t_src = int(p.S) - int(keep) + int(k);
            const bfloat v_st = (t_src < 0) ? prev_conv_state[size_t(t_src + int(keep)) * size_t(conv_dim) + ch]
                                            : proj_all[size_t(t_src) * size_t(p.in_stride) + ch];
            new_conv_state[size_t(k) * size_t(conv_dim) + ch] = v_st;
        }
    }
    return acc / (1.0f + expf(-acc));
}

}  // namespace gdn_detail

// 1. Fused Conv1d + SiLU + Q/K L2-norm + conv_state + (g, beta), lane-contiguous channels.
//     Row head == 2*HK + HV computes (g, beta) for hv = lane < HV.
//     dispatch_threads grid (32, ceil((2*HK + HV + 1) / 4) * 4, S), threadgroup (32, 4, 1).
Q4_KERNEL gdn_conv_silu_qknorm_gbeta_native(Q4_GRID_PARAM, const bfloat* __restrict__ proj_all,
                                            const bfloat* prev_conv_state,
                                            const bfloat* __restrict__ conv_w, const float* __restrict__ a_log,
                                            const bfloat* __restrict__ dt_bias, bfloat* __restrict__ q_out,
                                            bfloat* __restrict__ k_out, bfloat* __restrict__ v_out,
                                            bfloat* new_conv_state, float* __restrict__ g_out,
                                            float* __restrict__ beta_out, const gdn_detail::GdnParams p) {
    using namespace gdn_detail;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint head = gid.y;
    const uint s = gid.z;
    const uint total_heads = 2 * p.HK + p.HV;
    // Warp-uniform exit.
    if (!q4_in_grid(q4_threads_per_grid) || head > total_heads || s >= p.S) return;

    if (head == total_heads) {
        if (lane < p.HV) compute_g_beta(proj_all, a_log, dt_bias, g_out, beta_out, p, s, lane);
        return;
    }

    const uint conv_dim = total_heads * p.D;
    const uint keep = p.conv_k - 1;
    const uint elems = p.D >> 5;
    const uint d_base = lane * elems;  // contiguous elements per lane

    float vals[8];
    float sum_sq = 0.0f;
    if (elems == 4 && p.conv_k == 4) {
        // Fast vectorized path: 4 contiguous channels loaded via 8-byte uint2 accesses (4x fewer
        // transactions than per-channel scalar loads).
        const uint ch0 = head * p.D + d_base;
        const F4 w0 = load_bf4(conv_w + size_t(ch0 + 0) * 4u);
        const F4 w1 = load_bf4(conv_w + size_t(ch0 + 1) * 4u);
        const F4 w2 = load_bf4(conv_w + size_t(ch0 + 2) * 4u);
        const F4 w3 = load_bf4(conv_w + size_t(ch0 + 3) * 4u);
        const float cw[4][4] = {
            {w0.x, w1.x, w2.x, w3.x},
            {w0.y, w1.y, w2.y, w3.y},
            {w0.z, w1.z, w2.z, w3.z},
            {w0.w, w1.w, w2.w, w3.w},
        };
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint k = 0; k < 4u; ++k) {
            const int t_in = int(s) + int(k) - 3;
            const bfloat* src = (t_in < 0)
                                    ? (prev_conv_state + size_t(t_in + 3) * size_t(conv_dim) + ch0)
                                    : (proj_all + size_t(t_in) * size_t(p.in_stride) + ch0);
            const F4 tap = load_bf4(src);
            acc[0] = fmaf(tap.x, cw[k][0], acc[0]);
            acc[1] = fmaf(tap.y, cw[k][1], acc[1]);
            acc[2] = fmaf(tap.z, cw[k][2], acc[2]);
            acc[3] = fmaf(tap.w, cw[k][3], acc[3]);
        }
        if (s == p.S - 1) {
#pragma unroll
            for (uint k = 0; k < 3u; ++k) {
                const int t_src = int(p.S) - 3 + int(k);
                const bfloat* src = (t_src < 0)
                                        ? (prev_conv_state + size_t(t_src + 3) * size_t(conv_dim) + ch0)
                                        : (proj_all + size_t(t_src) * size_t(p.in_stride) + ch0);
                *reinterpret_cast<uint2*>(new_conv_state + size_t(k) * size_t(conv_dim) + ch0) =
                    *reinterpret_cast<const uint2*>(src);
            }
        }
#pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            const float silu_v = acc[i] / (1.0f + expf(-acc[i]));
            vals[i] = silu_v;
            if (head < 2 * p.HK) sum_sq = fmaf(silu_v, silu_v, sum_sq);
        }
    } else {
        for (uint i = 0; i < elems; ++i) {
            const uint ch = head * p.D + d_base + i;
            const float silu_v =
                conv_silu_channel(proj_all, prev_conv_state, conv_w, new_conv_state, p, conv_dim, keep, s, ch);
            vals[i] = silu_v;
            if (head < 2 * p.HK) sum_sq = fmaf(silu_v, silu_v, sum_sq);
        }
    }

    bfloat* dst;
    float scale = 1.0f;
    if (head < p.HK) {
        const float total_sq = simd_sum(sum_sq);
        scale = rsqrtf(total_sq + 1e-6f) * rsqrtf(float(p.D));
        dst = q_out + (size_t(s) * size_t(p.HK) + size_t(head)) * size_t(p.D) + d_base;
    } else if (head < 2 * p.HK) {
        const float total_sq = simd_sum(sum_sq);
        scale = rsqrtf(total_sq + 1e-6f);
        dst = k_out + (size_t(s) * size_t(p.HK) + size_t(head - p.HK)) * size_t(p.D) + d_base;
    } else {
        dst = v_out + (size_t(s) * size_t(p.HV) + size_t(head - 2 * p.HK)) * size_t(p.D) + d_base;
    }
    const bool is_v = head >= 2 * p.HK;
    if (elems == 4) {
        // Q/K rows are scaled by their L2-norm factor; V rows are stored unscaled, as in Metal.
        store_bf4(dst, is_v ? vals[0] : vals[0] * scale, is_v ? vals[1] : vals[1] * scale,
                  is_v ? vals[2] : vals[2] * scale, is_v ? vals[3] : vals[3] * scale);
    } else {
        for (uint i = 0; i < elems; ++i) dst[i] = bfloat(is_v ? vals[i] : vals[i] * scale);
    }
}

// 2. Packed gated DeltaNet recurrence; each warp owns NR = 4 consecutive Dv rows of one value
//    head, 4 state columns per lane. state_in and state_out may alias (in-place update).
//    dispatch_threads grid (32, ceil(D / 4), HV), threadgroup (32, 4, 1).
Q4_KERNEL gdn_gated_delta_step_native(Q4_GRID_PARAM, const bfloat* __restrict__ q, const bfloat* __restrict__ k,
                                      const bfloat* __restrict__ v, const float* __restrict__ g,
                                      const float* __restrict__ beta, const float* state_in,
                                      bfloat* __restrict__ y_out, float* state_out, const gdn_detail::GdnParams p) {
    using namespace gdn_detail;
    constexpr uint NR = 4;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint dv0 = gid.y * NR;
    const uint hv = gid.z;
    // Warp-uniform exit.
    if (!q4_in_grid(q4_threads_per_grid) || dv0 >= p.D || hv >= p.HV) return;

    const uint ratio = p.HV / p.HK;
    const uint hk = hv / ratio;
    const uint dk = p.D;
    const uint k_stride = p.HK * dk;
    const uint v_stride = p.HV * dk;

    const size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    float st[NR][4];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4;
        const float4 sv = *reinterpret_cast<const float4*>(state_in + row_off);
        st[r][0] = sv.x; st[r][1] = sv.y; st[r][2] = sv.z; st[r][3] = sv.w;
    }

    for (uint t = 0; t < p.S; ++t) {
        const float gt = g[size_t(t) * size_t(p.HV) + hv];
        const float bt = beta[size_t(t) * size_t(p.HV) + hv];

        const size_t qk_off = size_t(t) * size_t(k_stride) + size_t(hk) * size_t(dk) + lane * 4;
        const F4 q4 = load_bf4(q + qk_off);
        const F4 k4 = load_bf4(k + qk_off);
        const float qv[4] = {q4.x, q4.y, q4.z, q4.w};
        const float kv[4] = {k4.x, k4.y, k4.z, k4.w};

        const size_t v_base = size_t(t) * size_t(v_stride) + size_t(hv) * size_t(dk) + dv0;

#pragma unroll
        for (uint r = 0; r < NR; ++r) {
            // Decay + read projection kv_mem = dot(state_row, k).
            st[r][0] *= gt; st[r][1] *= gt; st[r][2] *= gt; st[r][3] *= gt;
            const float kv_part = fmaf(st[r][0], kv[0], fmaf(st[r][1], kv[1], fmaf(st[r][2], kv[2], st[r][3] * kv[3])));
            const float kv_mem = simd_sum(kv_part);
            const float delta = (float(v[v_base + r]) - kv_mem) * bt;

            // Rank-1 state update + output readout y = dot(state_row, q).
            st[r][0] = fmaf(kv[0], delta, st[r][0]);
            st[r][1] = fmaf(kv[1], delta, st[r][1]);
            st[r][2] = fmaf(kv[2], delta, st[r][2]);
            st[r][3] = fmaf(kv[3], delta, st[r][3]);

            const float y_part = fmaf(st[r][0], qv[0], fmaf(st[r][1], qv[1], fmaf(st[r][2], qv[2], st[r][3] * qv[3])));
            const float y_val = simd_sum(y_part);
            if (lane == 0) y_out[v_base + r] = bfloat(y_val);
        }
    }

#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4;
        *reinterpret_cast<float4*>(state_out + row_off) = make_float4(st[r][0], st[r][1], st[r][2], st[r][3]);
    }
}

// 3. Gated RMSNorm reading the gate z directly from the fused in_proj.
//    dispatch_threads grid (32, HV, S), threadgroup (32, 4, 1).
Q4_KERNEL gdn_rms_norm_gated_native(Q4_GRID_PARAM, const bfloat* __restrict__ y_in, const bfloat* __restrict__ proj_all,
                                    const bfloat* __restrict__ norm_w, bfloat* __restrict__ out,
                                    const gdn_detail::GdnParams p) {
    using namespace gdn_detail;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint hv = gid.y;
    const uint s = gid.z;
    // Warp-uniform exit.
    if (!q4_in_grid(q4_threads_per_grid) || hv >= p.HV || s >= p.S) return;
    const uint elems = p.D >> 5;
    const size_t y_base = (size_t(s) * size_t(p.HV) + size_t(hv)) * size_t(p.D);
    const size_t z_base = size_t(s) * size_t(p.in_stride) + size_t(p.z_off) + size_t(hv) * size_t(p.D);

    if (elems == 4) {
        const uint d_off = lane * 4;
        const F4 xv = load_bf4(y_in + y_base + d_off);
        const float sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
        const float inv_rms = rsqrtf(simd_sum(sq) / float(p.D) + p.eps);

        const F4 gv = load_bf4(proj_all + z_base + d_off);
        const F4 nw = load_bf4(norm_w + d_off);
        const float x4[4] = {xv.x, xv.y, xv.z, xv.w};
        const float g4[4] = {gv.x, gv.y, gv.z, gv.w};
        const float n4[4] = {nw.x, nw.y, nw.z, nw.w};
        float res[4];
#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const float sig = 1.0f / (1.0f + expf(-g4[i]));
            const float act = (p.use_sigmoid != 0) ? sig : (g4[i] * sig);
            res[i] = (x4[i] * inv_rms * n4[i]) * act;
        }
        store_bf4(out + y_base + d_off, res[0], res[1], res[2], res[3]);
        return;
    }

    float xs[8];
    float sq = 0.0f;
    for (uint i = 0; i < elems; ++i) {
        const float v = float(y_in[y_base + lane + i * 32]);
        xs[i] = v;
        sq = fmaf(v, v, sq);
    }
    const float inv_rms = rsqrtf(simd_sum(sq) / float(p.D) + p.eps);

    for (uint i = 0; i < elems; ++i) {
        const uint d = lane + i * 32;
        const float gv = float(proj_all[z_base + d]);
        const float sig = 1.0f / (1.0f + expf(-gv));
        const float act = (p.use_sigmoid != 0) ? sig : (gv * sig);
        const float normed = xs[i] * inv_rms * float(norm_w[d]);
        out[y_base + d] = bfloat(normed * act);
    }
}

namespace gdn_detail {

// Byte-identical to Rust `#[repr(C)] GdnSlotDesc` (24 bytes, 8-byte aligned).
struct GdnSlotDesc {
    unsigned long long prev_conv;
    unsigned long long new_conv;
    unsigned long long rec_state;
};

// Byte-identical to Rust `#[repr(C)] GdnVerify2SlotDesc` (16 bytes, 8-byte aligned).
struct GdnVerify2SlotDesc {
    unsigned long long rec_state;
    unsigned long long spec_state;
};

}  // namespace gdn_detail

// 4. Batched pointer-table Stage 1 (`gdn_pre_gbeta_batched_native`): runs B independent single-token
//    slots in ONE launch reading per-slot `conv_state` pointers from `slots[b]`. Eliminates B-way
//    graph node duplication and per-step `conv_active` ping-pong node mutations.
//    dispatch_threads grid (32, ceil((2*HK + HV + 1) / 4) * 4, B), threadgroup (32, 4, 1).
Q4_KERNEL gdn_pre_gbeta_batched_native(Q4_GRID_PARAM, const bfloat* __restrict__ proj_all,
                                       const gdn_detail::GdnSlotDesc* __restrict__ slots,
                                       const bfloat* __restrict__ conv_w, const float* __restrict__ a_log,
                                       const bfloat* __restrict__ dt_bias, bfloat* __restrict__ q_out,
                                       bfloat* __restrict__ k_out, bfloat* __restrict__ v_out,
                                       float* __restrict__ g_out, float* __restrict__ beta_out,
                                       const gdn_detail::GdnParams p) {
    using namespace gdn_detail;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint head = gid.y;
    const uint b = gid.z;
    const uint total_heads = 2 * p.HK + p.HV;
    if (!q4_in_grid(q4_threads_per_grid) || head > total_heads || b >= p.S) return;

    const GdnSlotDesc desc = slots[b];
    const bfloat* proj_b = proj_all + size_t(b) * size_t(p.in_stride);
    const bfloat* prev_conv_state = reinterpret_cast<const bfloat*>(desc.prev_conv);
    bfloat* new_conv_state = reinterpret_cast<bfloat*>(desc.new_conv);
    bfloat* q_b = q_out + size_t(b) * size_t(p.HK) * size_t(p.D);
    bfloat* k_b = k_out + size_t(b) * size_t(p.HK) * size_t(p.D);
    bfloat* v_b = v_out + size_t(b) * size_t(p.HV) * size_t(p.D);
    float* g_b = g_out + size_t(b) * size_t(p.HV);
    float* beta_b = beta_out + size_t(b) * size_t(p.HV);

    GdnParams lp = p;
    lp.S = 1u;

    if (head == total_heads) {
        if (lane < lp.HV) compute_g_beta(proj_b, a_log, dt_bias, g_b, beta_b, lp, 0u, lane);
        return;
    }

    const uint conv_dim = total_heads * lp.D;
    const uint keep = lp.conv_k - 1u;
    const uint elems = lp.D >> 5;
    const uint d_base = lane * elems;

    float vals[8];
    float sum_sq = 0.0f;
    if (elems == 4u && lp.conv_k == 4u) {
        const uint ch0 = head * lp.D + d_base;
        const F4 w0 = load_bf4(conv_w + size_t(ch0 + 0u) * 4u);
        const F4 w1 = load_bf4(conv_w + size_t(ch0 + 1u) * 4u);
        const F4 w2 = load_bf4(conv_w + size_t(ch0 + 2u) * 4u);
        const F4 w3 = load_bf4(conv_w + size_t(ch0 + 3u) * 4u);
        const float cw[4][4] = {
            {w0.x, w1.x, w2.x, w3.x},
            {w0.y, w1.y, w2.y, w3.y},
            {w0.z, w1.z, w2.z, w3.z},
            {w0.w, w1.w, w2.w, w3.w},
        };
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const bfloat* src = (k < 3u) ? (prev_conv_state + size_t(k) * size_t(conv_dim) + ch0) : (proj_b + ch0);
            const F4 tap = load_bf4(src);
            acc[0] = fmaf(tap.x, cw[k][0], acc[0]);
            acc[1] = fmaf(tap.y, cw[k][1], acc[1]);
            acc[2] = fmaf(tap.z, cw[k][2], acc[2]);
            acc[3] = fmaf(tap.w, cw[k][3], acc[3]);
        }
#pragma unroll
        for (uint k = 0u; k < 3u; ++k) {
            const bfloat* src = (k < 2u) ? (prev_conv_state + size_t(k + 1u) * size_t(conv_dim) + ch0) : (proj_b + ch0);
            *reinterpret_cast<uint2*>(new_conv_state + size_t(k) * size_t(conv_dim) + ch0) =
                *reinterpret_cast<const uint2*>(src);
        }
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float silu_v = acc[i] / (1.0f + expf(-acc[i]));
            vals[i] = silu_v;
            if (head < 2u * lp.HK) sum_sq = fmaf(silu_v, silu_v, sum_sq);
        }
    } else {
        for (uint i = 0u; i < elems; ++i) {
            const uint ch = head * lp.D + d_base + i;
            const float silu_v = conv_silu_channel(proj_b, prev_conv_state, conv_w, new_conv_state, lp, conv_dim, keep, 0u, ch);
            vals[i] = silu_v;
            if (head < 2u * lp.HK) sum_sq = fmaf(silu_v, silu_v, sum_sq);
        }
    }

    bfloat* dst;
    float scale = 1.0f;
    if (head < lp.HK) {
        const float total_sq = simd_sum(sum_sq);
        scale = rsqrtf(total_sq + 1e-6f) * rsqrtf(float(lp.D));
        dst = q_b + size_t(head) * size_t(lp.D) + d_base;
    } else if (head < 2u * lp.HK) {
        const float total_sq = simd_sum(sum_sq);
        scale = rsqrtf(total_sq + 1e-6f);
        dst = k_b + size_t(head - lp.HK) * size_t(lp.D) + d_base;
    } else {
        dst = v_b + size_t(head - 2u * lp.HK) * size_t(lp.D) + d_base;
    }
    const bool is_v = head >= 2u * lp.HK;
    if (elems == 4u) {
        store_bf4(dst, is_v ? vals[0] : vals[0] * scale, is_v ? vals[1] : vals[1] * scale,
                  is_v ? vals[2] : vals[2] * scale, is_v ? vals[3] : vals[3] * scale);
    } else {
        for (uint i = 0u; i < elems; ++i) dst[i] = bfloat(is_v ? vals[i] : vals[i] * scale);
    }
}

// 5. Batched pointer-table Stage 2 (`gdn_step_batched_native`): runs B independent single-token
//    DeltaNet in-place state updates in ONE launch reading `rec_state` pointers from `slots[b]`.
//    dispatch_threads grid (32, ceil(D / 4), B * HV), threadgroup (32, 4, 1).
Q4_KERNEL gdn_step_batched_native(Q4_GRID_PARAM, const bfloat* __restrict__ q, const bfloat* __restrict__ k,
                                  const bfloat* __restrict__ v, const float* __restrict__ g,
                                  const float* __restrict__ beta, const gdn_detail::GdnSlotDesc* __restrict__ slots,
                                  bfloat* __restrict__ y_out, const gdn_detail::GdnParams p) {
    using namespace gdn_detail;
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint dv0 = gid.y * NR;
    const uint z = gid.z;
    const uint total_z = p.S * p.HV;
    if (!q4_in_grid(q4_threads_per_grid) || dv0 >= p.D || z >= total_z) return;

    const uint b = z / p.HV;
    const uint hv = z - b * p.HV;
    const uint ratio = p.HV / p.HK;
    const uint hk = hv / ratio;
    const uint dk = p.D;
    float* state = reinterpret_cast<float*>(slots[b].rec_state);

    const size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    float st[NR][4];
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
        const float4 sv = *reinterpret_cast<const float4*>(state + row_off);
        st[r][0] = sv.x; st[r][1] = sv.y; st[r][2] = sv.z; st[r][3] = sv.w;
    }

    const float gt = g[size_t(b) * size_t(p.HV) + hv];
    const float bt = beta[size_t(b) * size_t(p.HV) + hv];
    const size_t qk_off = (size_t(b) * size_t(p.HK) + size_t(hk)) * size_t(dk) + lane * 4u;
    const F4 q4 = load_bf4(q + qk_off);
    const F4 k4 = load_bf4(k + qk_off);
    const float qv[4] = {q4.x, q4.y, q4.z, q4.w};
    const float kv[4] = {k4.x, k4.y, k4.z, k4.w};
    const size_t v_base = (size_t(b) * size_t(p.HV) + size_t(hv)) * size_t(dk) + dv0;

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        st[r][0] *= gt; st[r][1] *= gt; st[r][2] *= gt; st[r][3] *= gt;
        const float kv_part = fmaf(st[r][0], kv[0], fmaf(st[r][1], kv[1], fmaf(st[r][2], kv[2], st[r][3] * kv[3])));
        const float kv_mem = simd_sum(kv_part);
        const float delta = (float(v[v_base + r]) - kv_mem) * bt;
        st[r][0] = fmaf(kv[0], delta, st[r][0]);
        st[r][1] = fmaf(kv[1], delta, st[r][1]);
        st[r][2] = fmaf(kv[2], delta, st[r][2]);
        st[r][3] = fmaf(kv[3], delta, st[r][3]);
        const float y_part = fmaf(st[r][0], qv[0], fmaf(st[r][1], qv[1], fmaf(st[r][2], qv[2], st[r][3] * qv[3])));
        const float y_val = simd_sum(y_part);
        if (lane == 0u) y_out[v_base + r] = bfloat(y_val);
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
        *reinterpret_cast<float4*>(state + row_off) = make_float4(st[r][0], st[r][1], st[r][2], st[r][3]);
    }
}

// 6. Fused Batched DeltaNet Step + Gated RMSNorm (`gdn_step_norm_gated_batched_native`):
//    One block of 8 warps (256 threads) owns ONE entire (b, hv) head (`D = 128`): each warp updates
//    16 Dv rows of `rec_state` in 4 chunks of NR=4, writes its 16 bf16-rounded `y` values to 512 B
//    SMEM, computes `inv_rms`, reads `proj_all[z]` and `norm_w`, and writes `attn_gated` directly!
//    Eliminates 30 kernel launches, 30 barriers, `gdn_y` DRAM round-trips, and 32x redundant
//    q/k/g/beta loads while maintaining 100% bit-exact parity with separate step + norm_gated.
//    dispatch_threadgroups grid (1, HV, B), block (32, 8, 1).
Q4_KERNEL_BOUNDS(256, 4) gdn_step_norm_gated_batched_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q,
    const bfloat* __restrict__ k,
    const bfloat* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const gdn_detail::GdnSlotDesc* __restrict__ slots,
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ norm_w,
    bfloat* __restrict__ out,
    const gdn_detail::GdnParams p
) {
    using namespace gdn_detail;
    (void)q4_threads_per_grid;
    __shared__ float s_y[128u];

    const uint3 tgid = threadgroup_position_in_grid();
    const uint hv = tgid.y;
    const uint b = tgid.z;
    if (hv >= p.HV || b >= p.S) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint warp = simdgroup_index_in_threadgroup();  // 0..7
    const uint ratio = p.HV / p.HK;
    const uint hk = hv / ratio;
    const uint dk = p.D;  // 128

    float* state = reinterpret_cast<float*>(slots[b].rec_state);
    const float gt = g[size_t(b) * size_t(p.HV) + hv];
    const float bt = beta[size_t(b) * size_t(p.HV) + hv];
    const size_t qk_off = (size_t(b) * size_t(p.HK) + size_t(hk)) * size_t(dk) + lane * 4u;
    const F4 q4 = load_bf4(q + qk_off);
    const F4 k4 = load_bf4(k + qk_off);
    const float qv[4] = {q4.x, q4.y, q4.z, q4.w};
    const float kv[4] = {k4.x, k4.y, k4.z, k4.w};

    const size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    const size_t v_head_base = (size_t(b) * size_t(p.HV) + size_t(hv)) * size_t(dk);

    // 8 warps x 16 rows = 128 Dv rows, processed in 4 chunks of 4 rows with streaming L2-bypass
    // (`__ldcs` / `__stcs`) so 4 GiB of single-use `rec_state` never evicts hot weights from L2,
    // plus software-pipelined chunk prefetching (`st_nxt`) to hide HBM2e read latency.
    const uint dv_warp_base = warp * 16u;
    float st_cur[4][4];
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const size_t row_off = st_head_base + size_t(dv_warp_base + r) * size_t(dk) + lane * 4u;
        const float4 sv = __ldcs(reinterpret_cast<const float4*>(state + row_off));
        st_cur[r][0] = sv.x;
        st_cur[r][1] = sv.y;
        st_cur[r][2] = sv.z;
        st_cur[r][3] = sv.w;
    }

#pragma unroll
    for (uint ch = 0u; ch < 4u; ++ch) {
        const uint dv0 = dv_warp_base + ch * 4u;
        float st_nxt[4][4];
        if (ch + 1u < 4u) {
            const uint dv_n = dv_warp_base + (ch + 1u) * 4u;
#pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const size_t row_off = st_head_base + size_t(dv_n + r) * size_t(dk) + lane * 4u;
                const float4 sv = __ldcs(reinterpret_cast<const float4*>(state + row_off));
                st_nxt[r][0] = sv.x;
                st_nxt[r][1] = sv.y;
                st_nxt[r][2] = sv.z;
                st_nxt[r][3] = sv.w;
            }
        }
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            st_cur[r][0] *= gt;
            st_cur[r][1] *= gt;
            st_cur[r][2] *= gt;
            st_cur[r][3] *= gt;
            const float kv_part = fmaf(st_cur[r][0], kv[0], fmaf(st_cur[r][1], kv[1], fmaf(st_cur[r][2], kv[2], st_cur[r][3] * kv[3])));
            const float kv_mem = simd_sum(kv_part);
            const float delta = (float(v[v_head_base + dv0 + r]) - kv_mem) * bt;
            st_cur[r][0] = fmaf(kv[0], delta, st_cur[r][0]);
            st_cur[r][1] = fmaf(kv[1], delta, st_cur[r][1]);
            st_cur[r][2] = fmaf(kv[2], delta, st_cur[r][2]);
            st_cur[r][3] = fmaf(kv[3], delta, st_cur[r][3]);
            const float y_part = fmaf(st_cur[r][0], qv[0], fmaf(st_cur[r][1], qv[1], fmaf(st_cur[r][2], qv[2], st_cur[r][3] * qv[3])));
            const float y_val = simd_sum(y_part);
            if (lane == 0u) {
                // Match bf16 round-trip of gdn_y before RMSNorm for bit-exact parity.
                s_y[dv0 + r] = float(bfloat(y_val));
            }
            const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
            __stcs(reinterpret_cast<float4*>(state + row_off),
                   make_float4(st_cur[r][0], st_cur[r][1], st_cur[r][2], st_cur[r][3]));
        }
        if (ch + 1u < 4u) {
#pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                st_cur[r][0] = st_nxt[r][0];
                st_cur[r][1] = st_nxt[r][1];
                st_cur[r][2] = st_nxt[r][2];
                st_cur[r][3] = st_nxt[r][3];
            }
        }
    }
    threadgroup_barrier_all();

    // Warp 0 finishes gated RMSNorm over all 128 elements (4 elements per lane) in ~20 cycles.
    if (warp == 0u) {
        const uint d_off = lane * 4u;
        const float x0 = s_y[d_off + 0u];
        const float x1 = s_y[d_off + 1u];
        const float x2 = s_y[d_off + 2u];
        const float x3 = s_y[d_off + 3u];
        const float sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
        const float inv_rms = rsqrtf(simd_sum(sq) / float(dk) + p.eps);

        const size_t z_base = size_t(b) * size_t(p.in_stride) + size_t(p.z_off) + size_t(hv) * size_t(dk);
        const F4 gv = load_bf4(proj_all + z_base + d_off);
        const F4 nw = load_bf4(norm_w + d_off);
        const float x4[4] = {x0, x1, x2, x3};
        const float g4[4] = {gv.x, gv.y, gv.z, gv.w};
        const float n4[4] = {nw.x, nw.y, nw.z, nw.w};
        float res[4];
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float sig = 1.0f / (1.0f + expf(-g4[i]));
            const float act = (p.use_sigmoid != 0u) ? sig : (g4[i] * sig);
            res[i] = (x4[i] * inv_rms * n4[i]) * act;
        }
        store_bf4(out + v_head_base + d_off, res[0], res[1], res[2], res[3]);
    }
}

// 7. Fused Batched K=1 MTP Verify DeltaNet Step + Gated RMSNorm (`gdn_step_norm_gated_verify2_batched_native`):
//    Processes `[B accepted tokens | B speculative draft tokens]` (`2 * B` total rows) with ONE
//    single streaming read of `rec_state` per `(hv, b)` head:
//      - Token 0 (index `b`): updates `st_cur` in registers -> writes accepted post-tok0 state
//        in-place to `slots[b].rec_state` -> writes `s_y0`
//      - Token 1 (index `B + b`): updates the SAME register state -> writes speculative post-tok1
//        state to `slots[b].spec_state` (O(1) pointer-swapped on accept, zero-cost no-op on reject!)
//        -> writes `s_y1`
//      - Warps 0 and 1 run gated RMSNorm concurrently for token 0 and token 1!
//    Saves 25% GDN HBM bandwidth per token vs non-MTP and eliminates all GDN rollback kernels.
//    dispatch_threadgroups grid (1, HV, B), block (32, 8, 1), `p.S = B`.
Q4_KERNEL_BOUNDS(256, 4) gdn_step_norm_gated_verify2_batched_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q,
    const bfloat* __restrict__ k,
    const bfloat* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const gdn_detail::GdnVerify2SlotDesc* __restrict__ slots,
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ norm_w,
    bfloat* __restrict__ out,
    const gdn_detail::GdnParams p
) {
    using namespace gdn_detail;
    (void)q4_threads_per_grid;
    __shared__ float s_y0[128u];
    __shared__ float s_y1[128u];

    const uint3 tgid = threadgroup_position_in_grid();
    const uint hv = tgid.y;
    const uint b = tgid.z;
    const uint B = p.S;
    if (hv >= p.HV || b >= B) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint warp = simdgroup_index_in_threadgroup();
    const uint ratio = p.HV / p.HK;
    const uint hk = hv / ratio;
    const uint dk = p.D;  // 128

    const GdnVerify2SlotDesc desc = slots[b];
    float* state = reinterpret_cast<float*>(desc.rec_state);
    float* spec_state = reinterpret_cast<float*>(desc.spec_state);

    const uint b1 = B + b;
    const float gt0 = g[size_t(b) * size_t(p.HV) + hv];
    const float bt0 = beta[size_t(b) * size_t(p.HV) + hv];
    const float gt1 = g[size_t(b1) * size_t(p.HV) + hv];
    const float bt1 = beta[size_t(b1) * size_t(p.HV) + hv];

    const size_t qk_off0 = (size_t(b) * size_t(p.HK) + size_t(hk)) * size_t(dk) + lane * 4u;
    const size_t qk_off1 = (size_t(b1) * size_t(p.HK) + size_t(hk)) * size_t(dk) + lane * 4u;
    const F4 q0_4 = load_bf4(q + qk_off0);
    const F4 k0_4 = load_bf4(k + qk_off0);
    const F4 q1_4 = load_bf4(q + qk_off1);
    const F4 k1_4 = load_bf4(k + qk_off1);
    const float qv0[4] = {q0_4.x, q0_4.y, q0_4.z, q0_4.w};
    const float kv0[4] = {k0_4.x, k0_4.y, k0_4.z, k0_4.w};
    const float qv1[4] = {q1_4.x, q1_4.y, q1_4.z, q1_4.w};
    const float kv1[4] = {k1_4.x, k1_4.y, k1_4.z, k1_4.w};

    const size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    const size_t v_head_base0 = (size_t(b) * size_t(p.HV) + size_t(hv)) * size_t(dk);
    const size_t v_head_base1 = (size_t(b1) * size_t(p.HV) + size_t(hv)) * size_t(dk);

    const uint dv_warp_base = warp * 16u;
    float st_cur[4][4];
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const size_t row_off = st_head_base + size_t(dv_warp_base + r) * size_t(dk) + lane * 4u;
        const float4 sv = __ldcs(reinterpret_cast<const float4*>(state + row_off));
        st_cur[r][0] = sv.x;
        st_cur[r][1] = sv.y;
        st_cur[r][2] = sv.z;
        st_cur[r][3] = sv.w;
    }

#pragma unroll
    for (uint ch = 0u; ch < 4u; ++ch) {
        const uint dv0 = dv_warp_base + ch * 4u;
        float st_nxt[4][4];
        if (ch + 1u < 4u) {
            const uint dv_n = dv_warp_base + (ch + 1u) * 4u;
#pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const size_t row_off = st_head_base + size_t(dv_n + r) * size_t(dk) + lane * 4u;
                const float4 sv = __ldcs(reinterpret_cast<const float4*>(state + row_off));
                st_nxt[r][0] = sv.x;
                st_nxt[r][1] = sv.y;
                st_nxt[r][2] = sv.z;
                st_nxt[r][3] = sv.w;
            }
        }
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
            // Step 0: accepted token `b`
            st_cur[r][0] *= gt0;
            st_cur[r][1] *= gt0;
            st_cur[r][2] *= gt0;
            st_cur[r][3] *= gt0;
            const float kv0_part = fmaf(st_cur[r][0], kv0[0], fmaf(st_cur[r][1], kv0[1], fmaf(st_cur[r][2], kv0[2], st_cur[r][3] * kv0[3])));
            const float delta0 = (float(v[v_head_base0 + dv0 + r]) - simd_sum(kv0_part)) * bt0;
            st_cur[r][0] = fmaf(kv0[0], delta0, st_cur[r][0]);
            st_cur[r][1] = fmaf(kv0[1], delta0, st_cur[r][1]);
            st_cur[r][2] = fmaf(kv0[2], delta0, st_cur[r][2]);
            st_cur[r][3] = fmaf(kv0[3], delta0, st_cur[r][3]);
            const float y0_part = fmaf(st_cur[r][0], qv0[0], fmaf(st_cur[r][1], qv0[1], fmaf(st_cur[r][2], qv0[2], st_cur[r][3] * qv0[3])));
            const float y0_val = simd_sum(y0_part);
            if (lane == 0u) {
                s_y0[dv0 + r] = float(bfloat(y0_val));
            }
            __stcs(reinterpret_cast<float4*>(state + row_off),
                   make_float4(st_cur[r][0], st_cur[r][1], st_cur[r][2], st_cur[r][3]));

            // Step 1: speculative draft token `B + b` (directly from registers — zero extra read!)
            st_cur[r][0] *= gt1;
            st_cur[r][1] *= gt1;
            st_cur[r][2] *= gt1;
            st_cur[r][3] *= gt1;
            const float kv1_part = fmaf(st_cur[r][0], kv1[0], fmaf(st_cur[r][1], kv1[1], fmaf(st_cur[r][2], kv1[2], st_cur[r][3] * kv1[3])));
            const float delta1 = (float(v[v_head_base1 + dv0 + r]) - simd_sum(kv1_part)) * bt1;
            st_cur[r][0] = fmaf(kv1[0], delta1, st_cur[r][0]);
            st_cur[r][1] = fmaf(kv1[1], delta1, st_cur[r][1]);
            st_cur[r][2] = fmaf(kv1[2], delta1, st_cur[r][2]);
            st_cur[r][3] = fmaf(kv1[3], delta1, st_cur[r][3]);
            const float y1_part = fmaf(st_cur[r][0], qv1[0], fmaf(st_cur[r][1], qv1[1], fmaf(st_cur[r][2], qv1[2], st_cur[r][3] * qv1[3])));
            const float y1_val = simd_sum(y1_part);
            if (lane == 0u) {
                s_y1[dv0 + r] = float(bfloat(y1_val));
            }
            __stcs(reinterpret_cast<float4*>(spec_state + row_off),
                   make_float4(st_cur[r][0], st_cur[r][1], st_cur[r][2], st_cur[r][3]));
        }
        if (ch + 1u < 4u) {
#pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                st_cur[r][0] = st_nxt[r][0];
                st_cur[r][1] = st_nxt[r][1];
                st_cur[r][2] = st_nxt[r][2];
                st_cur[r][3] = st_nxt[r][3];
            }
        }
    }
    threadgroup_barrier_all();

    // Warp 0 finishes gated RMSNorm for token 0 (`b`); Warp 1 finishes token 1 (`B + b`) in parallel!
    if (warp < 2u) {
        const uint tok_idx = (warp == 0u) ? b : b1;
        const float* sy = (warp == 0u) ? s_y0 : s_y1;
        const size_t v_base = (warp == 0u) ? v_head_base0 : v_head_base1;
        const uint d_off = lane * 4u;
        const float x0 = sy[d_off + 0u];
        const float x1 = sy[d_off + 1u];
        const float x2 = sy[d_off + 2u];
        const float x3 = sy[d_off + 3u];
        const float sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
        const float inv_rms = rsqrtf(simd_sum(sq) / float(dk) + p.eps);

        const size_t z_base = size_t(tok_idx) * size_t(p.in_stride) + size_t(p.z_off) + size_t(hv) * size_t(dk);
        const F4 gv = load_bf4(proj_all + z_base + d_off);
        const F4 nw = load_bf4(norm_w + d_off);
        const float x4[4] = {x0, x1, x2, x3};
        const float g4[4] = {gv.x, gv.y, gv.z, gv.w};
        const float n4[4] = {nw.x, nw.y, nw.z, nw.w};
        float res[4];
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float sig = 1.0f / (1.0f + expf(-g4[i]));
            const float act = (p.use_sigmoid != 0u) ? sig : (g4[i] * sig);
            res[i] = (x4[i] * inv_rms * n4[i]) * act;
        }
        store_bf4(out + v_base + d_off, res[0], res[1], res[2], res[3]);
    }
}

// 2b. FP16-storage / FP32-compute packed gated DeltaNet recurrence (prefill & solo decode).
Q4_KERNEL gdn_gated_delta_step_fp16_native(Q4_GRID_PARAM, const bfloat* __restrict__ q, const bfloat* __restrict__ k,
                                           const bfloat* __restrict__ v, const float* __restrict__ g,
                                           const float* __restrict__ beta, const ushort* state_in,
                                           bfloat* __restrict__ y_out, ushort* state_out,
                                           const gdn_detail::GdnParams p) {
    using namespace gdn_detail;
    constexpr uint NR = 4;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint dv0 = gid.y * NR;
    const uint hv = gid.z;
    if (!q4_in_grid(q4_threads_per_grid) || dv0 >= p.D || hv >= p.HV) return;

    const uint ratio = p.HV / p.HK;
    const uint hk = hv / ratio;
    const uint dk = p.D;
    const uint k_stride = p.HK * dk;
    const uint v_stride = p.HV * dk;
    const size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);

    float st[NR][4];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4;
        const float4 sv = load_state4_fp16_cs(state_in, row_off);
        st[r][0] = sv.x; st[r][1] = sv.y; st[r][2] = sv.z; st[r][3] = sv.w;
    }

    for (uint t = 0; t < p.S; ++t) {
        const float gt = g[size_t(t) * size_t(p.HV) + hv];
        const float bt = beta[size_t(t) * size_t(p.HV) + hv];
        const size_t qk_off = size_t(t) * size_t(k_stride) + size_t(hk) * size_t(dk) + lane * 4;
        const F4 q4 = load_bf4(q + qk_off);
        const F4 k4 = load_bf4(k + qk_off);
        const float qv[4] = {q4.x, q4.y, q4.z, q4.w};
        const float kv[4] = {k4.x, k4.y, k4.z, k4.w};
        const size_t v_base = size_t(t) * size_t(v_stride) + size_t(hv) * size_t(dk) + dv0;

#pragma unroll
        for (uint r = 0; r < NR; ++r) {
            st[r][0] *= gt; st[r][1] *= gt; st[r][2] *= gt; st[r][3] *= gt;
            const float kv_part = fmaf(st[r][0], kv[0], fmaf(st[r][1], kv[1], fmaf(st[r][2], kv[2], st[r][3] * kv[3])));
            const float delta = (float(v[v_base + r]) - simd_sum(kv_part)) * bt;
            st[r][0] = fmaf(kv[0], delta, st[r][0]);
            st[r][1] = fmaf(kv[1], delta, st[r][1]);
            st[r][2] = fmaf(kv[2], delta, st[r][2]);
            st[r][3] = fmaf(kv[3], delta, st[r][3]);
            const float y_part = fmaf(st[r][0], qv[0], fmaf(st[r][1], qv[1], fmaf(st[r][2], qv[2], st[r][3] * qv[3])));
            const float y_val = simd_sum(y_part);
            if (lane == 0) y_out[v_base + r] = bfloat(y_val);
        }
    }

#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4;
        store_state4_fp16_cs(state_out, row_off, st[r][0], st[r][1], st[r][2], st[r][3]);
    }
}

// 2c. Per-row INT8-storage / FP32-compute packed gated DeltaNet recurrence (prefill & solo decode).
Q4_KERNEL gdn_gated_delta_step_int8_native(Q4_GRID_PARAM, const bfloat* __restrict__ q, const bfloat* __restrict__ k,
                                           const bfloat* __restrict__ v, const float* __restrict__ g,
                                           const float* __restrict__ beta, const uchar* state_in,
                                           bfloat* __restrict__ y_out, uchar* state_out,
                                           const gdn_detail::GdnParams p) {
    using namespace gdn_detail;
    constexpr uint NR = 4;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint dv0 = gid.y * NR;
    const uint hv = gid.z;
    if (!q4_in_grid(q4_threads_per_grid) || dv0 >= p.D || hv >= p.HV) return;

    const uint ratio = p.HV / p.HK;
    const uint hk = hv / ratio;
    const uint dk = p.D;
    const uint k_stride = p.HK * dk;
    const uint v_stride = p.HV * dk;
    const size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);

    float st[NR][4];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4;
        const float4 sv = load_state4_int8_cs(state_in, row_off, hv, dv0 + r, p.HV, dk);
        st[r][0] = sv.x; st[r][1] = sv.y; st[r][2] = sv.z; st[r][3] = sv.w;
    }

    for (uint t = 0; t < p.S; ++t) {
        const float gt = g[size_t(t) * size_t(p.HV) + hv];
        const float bt = beta[size_t(t) * size_t(p.HV) + hv];
        const size_t qk_off = size_t(t) * size_t(k_stride) + size_t(hk) * size_t(dk) + lane * 4;
        const F4 q4 = load_bf4(q + qk_off);
        const F4 k4 = load_bf4(k + qk_off);
        const float qv[4] = {q4.x, q4.y, q4.z, q4.w};
        const float kv[4] = {k4.x, k4.y, k4.z, k4.w};
        const size_t v_base = size_t(t) * size_t(v_stride) + size_t(hv) * size_t(dk) + dv0;

#pragma unroll
        for (uint r = 0; r < NR; ++r) {
            st[r][0] *= gt; st[r][1] *= gt; st[r][2] *= gt; st[r][3] *= gt;
            const float kv_part = fmaf(st[r][0], kv[0], fmaf(st[r][1], kv[1], fmaf(st[r][2], kv[2], st[r][3] * kv[3])));
            const float delta = (float(v[v_base + r]) - simd_sum(kv_part)) * bt;
            st[r][0] = fmaf(kv[0], delta, st[r][0]);
            st[r][1] = fmaf(kv[1], delta, st[r][1]);
            st[r][2] = fmaf(kv[2], delta, st[r][2]);
            st[r][3] = fmaf(kv[3], delta, st[r][3]);
            const float y_part = fmaf(st[r][0], qv[0], fmaf(st[r][1], qv[1], fmaf(st[r][2], qv[2], st[r][3] * qv[3])));
            const float y_val = simd_sum(y_part);
            if (lane == 0) y_out[v_base + r] = bfloat(y_val);
        }
    }

#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4;
        store_state4_int8_cs(state_out, row_off, hv, dv0 + r, p.HV, dk, lane, st[r][0], st[r][1], st[r][2], st[r][3]);
    }
}

namespace gdn_detail {

// 8. MEGA-FUSED Single-Launch Batched GDN (`conv1d + SiLU + Q/K L2-norm + conv_state + (g, beta)
//    + streaming DeltaNet recurrence + gated RMSNorm`): eliminates `gdn_pre_gbeta_batched_native`,
//    30 barriers/step, and all intermediate `q, k, v, g, beta` HBM traffic!
//    Supports FP32 (`STATE_FMT = 0`), FP16 (`STATE_FMT = 1`), and Per-Row INT8 (`STATE_FMT = 2`).
template <int STATE_FMT>
__device__ __forceinline__ void gdn_fused_step_batched_impl(
    const bfloat* __restrict__ proj_all,
    const GdnSlotDesc* __restrict__ slots,
    const bfloat* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const bfloat* __restrict__ dt_bias,
    const bfloat* __restrict__ norm_w,
    bfloat* __restrict__ out,
    const GdnParams& p,
    uint3 tgid
) {
    __shared__ float s_q[128u];
    __shared__ float s_k[128u];
    __shared__ float s_v[128u];
    __shared__ float s_y[128u];
    __shared__ float s_gb[2u];
    __shared__ float s_in_sc[128u];
    __shared__ ushort s_out_sc[128u];

    const uint hv = tgid.y;
    const uint b = tgid.z;
    if (hv >= p.HV || b >= p.S) return;

    const uint lane = thread_index_in_simdgroup();
    const uint warp = simdgroup_index_in_threadgroup();
    const uint ratio = p.HV / p.HK;
    const uint hk = hv / ratio;
    const uint dk = p.D;  // 128
    const uint total_heads = 2u * p.HK + p.HV;
    const uint conv_dim = total_heads * dk;

    const GdnSlotDesc desc = slots[b];
    const bfloat* proj_b = proj_all + size_t(b) * size_t(p.in_stride);
    const bfloat* prev_conv = reinterpret_cast<const bfloat*>(desc.prev_conv);
    bfloat* new_conv = reinterpret_cast<bfloat*>(desc.new_conv);
    void* state = reinterpret_cast<void*>(desc.rec_state);

    // Parallel 4-warp prologue (~30 cycles):
    //   warp 0 -> Q[hk] conv1d+SiLU+L2norm (writes conv_state iff hv % ratio == 0)
    //   warp 1 -> K[hk] conv1d+SiLU+L2norm (writes conv_state iff hv % ratio == 0)
    //   warp 2 -> V[hv] conv1d+SiLU        (always writes conv_state)
    //   warp 3 lane 0 -> (g[hv], beta[hv])
    if (warp < 3u) {
        const uint head = (warp == 0u) ? hk : ((warp == 1u) ? (p.HK + hk) : (2u * p.HK + hv));
        const bool write_conv = (warp == 2u) || ((hv % ratio) == 0u);
        const uint d_base = lane * 4u;
        const uint ch0 = head * dk + d_base;
        const F4 w0 = load_bf4(conv_w + size_t(ch0 + 0u) * 4u);
        const F4 w1 = load_bf4(conv_w + size_t(ch0 + 1u) * 4u);
        const F4 w2 = load_bf4(conv_w + size_t(ch0 + 2u) * 4u);
        const F4 w3 = load_bf4(conv_w + size_t(ch0 + 3u) * 4u);
        const float cw[4][4] = {
            {w0.x, w1.x, w2.x, w3.x},
            {w0.y, w1.y, w2.y, w3.y},
            {w0.z, w1.z, w2.z, w3.z},
            {w0.w, w1.w, w2.w, w3.w},
        };
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const bfloat* src = (k < 3u) ? (prev_conv + size_t(k) * size_t(conv_dim) + ch0) : (proj_b + ch0);
            const F4 tap = load_bf4(src);
            acc[0] = fmaf(tap.x, cw[k][0], acc[0]);
            acc[1] = fmaf(tap.y, cw[k][1], acc[1]);
            acc[2] = fmaf(tap.z, cw[k][2], acc[2]);
            acc[3] = fmaf(tap.w, cw[k][3], acc[3]);
        }
        if (write_conv) {
#pragma unroll
            for (uint k = 0u; k < 3u; ++k) {
                const bfloat* src = (k < 2u) ? (prev_conv + size_t(k + 1u) * size_t(conv_dim) + ch0) : (proj_b + ch0);
                *reinterpret_cast<uint2*>(new_conv + size_t(k) * size_t(conv_dim) + ch0) =
                    *reinterpret_cast<const uint2*>(src);
            }
        }
        float vals[4];
        float sum_sq = 0.0f;
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float sv = acc[i] / (1.0f + expf(-acc[i]));
            vals[i] = sv;
            if (warp < 2u) sum_sq = fmaf(sv, sv, sum_sq);
        }
        float scale = 1.0f;
        if (warp == 0u) {
            scale = rsqrtf(simd_sum(sum_sq) + 1e-6f) * rsqrtf(float(dk));
        } else if (warp == 1u) {
            scale = rsqrtf(simd_sum(sum_sq) + 1e-6f);
        }
        float* dst_s = (warp == 0u) ? s_q : ((warp == 1u) ? s_k : s_v);
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            dst_s[d_base + i] = float(bfloat(vals[i] * scale));
        }
    } else if (warp == 3u && lane == 0u) {
        const float av = float(proj_b[p.a_off + hv]) + float(dt_bias[hv]);
        const float sp = (av > 20.0f) ? av : logf(1.0f + expf(av));
        s_gb[0] = expf(-expf(a_log[hv]) * sp);
        const float bv = float(proj_b[p.b_off + hv]);
        s_gb[1] = 1.0f / (1.0f + expf(-bv));
    } else if (warp == 4u) {
        if constexpr (STATE_FMT == 2) {
            preload_int8_scales_warp(state, hv, p.HV, dk, lane, s_in_sc);
        }
    }
    threadgroup_barrier_all();

    const float gt = s_gb[0];
    const float bt = s_gb[1];
    const uint d_lane = lane * 4u;
    const float qv[4] = {s_q[d_lane + 0u], s_q[d_lane + 1u], s_q[d_lane + 2u], s_q[d_lane + 3u]};
    const float kv[4] = {s_k[d_lane + 0u], s_k[d_lane + 1u], s_k[d_lane + 2u], s_k[d_lane + 3u]};

    const size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    const size_t v_head_base = (size_t(b) * size_t(p.HV) + size_t(hv)) * size_t(dk);
    const uint dv_warp_base = warp * 16u;

    if constexpr (STATE_FMT == 2) {
        // Zero-spill 8-lane 128-bit `uint4` sub-warp INT8 loop (`clade:RFC-132` P1):
        // 4 rows in parallel per warp, 16 int8/lane = 1 `uint4` load + 1 `uint4` store, 3-shuffle
        // sub-warp reductions, `s_q`/`s_k` broadcast from SMEM -> <= 48 regs, 0 bytes spill!
        const uint sub_row = lane >> 3;
        const uint sub_lane = lane & 7u;
        const uint k_base = sub_lane * 16u;
#pragma unroll 1
        for (uint it = 0u; it < 4u; ++it) {
            const uint dv = dv_warp_base + it * 4u + sub_row;
            const size_t row_off = st_head_base + size_t(dv) * 128u + k_base;
            const uint4 raw = __ldcs(reinterpret_cast<const uint4*>(
                reinterpret_cast<const int8_t*>(state) + row_off));
            const float sc_in = s_in_sc[dv];
            float s[16u];
            unpack_i8x4_sc(raw.x, sc_in, s + 0u);
            unpack_i8x4_sc(raw.y, sc_in, s + 4u);
            unpack_i8x4_sc(raw.z, sc_in, s + 8u);
            unpack_i8x4_sc(raw.w, sc_in, s + 12u);

            float kv_part = 0.0f;
#pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const float4 k4 = *reinterpret_cast<const float4*>(&s_k[k_base + j * 4u]);
                s[j * 4u + 0u] *= gt; s[j * 4u + 1u] *= gt;
                s[j * 4u + 2u] *= gt; s[j * 4u + 3u] *= gt;
                kv_part = fmaf(s[j * 4u + 0u], k4.x, fmaf(s[j * 4u + 1u], k4.y,
                          fmaf(s[j * 4u + 2u], k4.z, fmaf(s[j * 4u + 3u], k4.w, kv_part))));
            }
            const float delta = (s_v[dv] - subwarp8_sum(kv_part)) * bt;
            float y_part = 0.0f;
            float amax = 0.0f;
#pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const float4 k4 = *reinterpret_cast<const float4*>(&s_k[k_base + j * 4u]);
                const float4 q4 = *reinterpret_cast<const float4*>(&s_q[k_base + j * 4u]);
                s[j * 4u + 0u] = fmaf(k4.x, delta, s[j * 4u + 0u]);
                s[j * 4u + 1u] = fmaf(k4.y, delta, s[j * 4u + 1u]);
                s[j * 4u + 2u] = fmaf(k4.z, delta, s[j * 4u + 2u]);
                s[j * 4u + 3u] = fmaf(k4.w, delta, s[j * 4u + 3u]);
                y_part = fmaf(s[j * 4u + 0u], q4.x, fmaf(s[j * 4u + 1u], q4.y,
                         fmaf(s[j * 4u + 2u], q4.z, fmaf(s[j * 4u + 3u], q4.w, y_part))));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(s[j * 4u + 0u]), fabsf(s[j * 4u + 1u])),
                                         fmaxf(fabsf(s[j * 4u + 2u]), fabsf(s[j * 4u + 3u]))));
            }
            const float y_val = subwarp8_sum(y_part);
            if (sub_lane == 0u) s_y[dv] = float(bfloat(y_val));
            amax = subwarp8_max(amax);
            const float sc_out = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_sc = (amax > 0.0f) ? (__frcp_rn(amax) * 127.0f) : 0.0f;
            const uint4 out_q = make_uint4(
                pack_i8x4_sc(s + 0u, inv_sc),
                pack_i8x4_sc(s + 4u, inv_sc),
                pack_i8x4_sc(s + 8u, inv_sc),
                pack_i8x4_sc(s + 12u, inv_sc)
            );
            __stcs(reinterpret_cast<uint4*>(reinterpret_cast<int8_t*>(state) + row_off), out_q);
            if (sub_lane == 0u) s_out_sc[dv] = q4_f32_to_f16(sc_out);
        }
    } else {
        float st_cur[4][4];
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const size_t row_off = st_head_base + size_t(dv_warp_base + r) * size_t(dk) + d_lane;
            const float4 sv = load_state4_cs_sc<STATE_FMT>(state, row_off, 0.0f);
            st_cur[r][0] = sv.x; st_cur[r][1] = sv.y; st_cur[r][2] = sv.z; st_cur[r][3] = sv.w;
        }

#pragma unroll
        for (uint ch = 0u; ch < 4u; ++ch) {
            const uint dv0 = dv_warp_base + ch * 4u;
            float st_nxt[4][4];
            if (ch + 1u < 4u) {
                const uint dv_n = dv_warp_base + (ch + 1u) * 4u;
#pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    const size_t row_off = st_head_base + size_t(dv_n + r) * size_t(dk) + d_lane;
                    const float4 sv = load_state4_cs_sc<STATE_FMT>(state, row_off, 0.0f);
                    st_nxt[r][0] = sv.x; st_nxt[r][1] = sv.y; st_nxt[r][2] = sv.z; st_nxt[r][3] = sv.w;
                }
            }
#pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                st_cur[r][0] *= gt; st_cur[r][1] *= gt; st_cur[r][2] *= gt; st_cur[r][3] *= gt;
                const float kv_part = fmaf(st_cur[r][0], kv[0], fmaf(st_cur[r][1], kv[1], fmaf(st_cur[r][2], kv[2], st_cur[r][3] * kv[3])));
                const float delta = (s_v[dv0 + r] - simd_sum(kv_part)) * bt;
                st_cur[r][0] = fmaf(kv[0], delta, st_cur[r][0]);
                st_cur[r][1] = fmaf(kv[1], delta, st_cur[r][1]);
                st_cur[r][2] = fmaf(kv[2], delta, st_cur[r][2]);
                st_cur[r][3] = fmaf(kv[3], delta, st_cur[r][3]);
                const float y_part = fmaf(st_cur[r][0], qv[0], fmaf(st_cur[r][1], qv[1], fmaf(st_cur[r][2], qv[2], st_cur[r][3] * qv[3])));
                const float y_val = simd_sum(y_part);
                if (lane == 0u) s_y[dv0 + r] = float(bfloat(y_val));
                const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + d_lane;
                store_state4_cs_sc<STATE_FMT>(state, row_off, lane, st_cur[r][0], st_cur[r][1], st_cur[r][2], st_cur[r][3], &s_out_sc[dv0 + r]);
            }
            if (ch + 1u < 4u) {
#pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    st_cur[r][0] = st_nxt[r][0]; st_cur[r][1] = st_nxt[r][1];
                    st_cur[r][2] = st_nxt[r][2]; st_cur[r][3] = st_nxt[r][3];
                }
            }
        }
    }
    threadgroup_barrier_all();

    if (warp == 0u) {
        const float x0 = s_y[d_lane + 0u];
        const float x1 = s_y[d_lane + 1u];
        const float x2 = s_y[d_lane + 2u];
        const float x3 = s_y[d_lane + 3u];
        const float sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
        const float inv_rms = rsqrtf(simd_sum(sq) / float(dk) + p.eps);
        const size_t z_base = size_t(b) * size_t(p.in_stride) + size_t(p.z_off) + size_t(hv) * size_t(dk);
        const F4 gv = load_bf4(proj_all + z_base + d_lane);
        const F4 nw = load_bf4(norm_w + d_lane);
        const float x4[4] = {x0, x1, x2, x3};
        const float g4[4] = {gv.x, gv.y, gv.z, gv.w};
        const float n4[4] = {nw.x, nw.y, nw.z, nw.w};
        float res[4];
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float sig = 1.0f / (1.0f + expf(-g4[i]));
            const float act = (p.use_sigmoid != 0u) ? sig : (g4[i] * sig);
            res[i] = (x4[i] * inv_rms * n4[i]) * act;
        }
        store_bf4(out + v_head_base + d_lane, res[0], res[1], res[2], res[3]);
    } else if (warp == 1u) {
        if constexpr (STATE_FMT == 2) {
            flush_int8_scales_warp(state, hv, p.HV, dk, lane, s_out_sc);
        }
    }
}

// 9. Templated FP32 / FP16 / INT8-Per-Row Batched Verify2 (`K=1`) and Verify3 (`K=2`) GDN Step + Gated RMSNorm!
template <int STATE_FMT>
__device__ __forceinline__ void gdn_verify2_batched_impl(
    const bfloat* __restrict__ q,
    const bfloat* __restrict__ k,
    const bfloat* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const GdnVerify2SlotDesc* __restrict__ slots,
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ norm_w,
    bfloat* __restrict__ out,
    const GdnParams& p,
    uint3 tgid
) {
    __shared__ float s_y0[128u];
    __shared__ float s_y1[128u];
    __shared__ float s_v0[128u];
    __shared__ float s_v1[128u];
    __shared__ float s_in_sc[128u];
    __shared__ ushort s_out_sc0[128u];
    __shared__ ushort s_out_sc1[128u];

    const uint hv = tgid.y;
    const uint b = tgid.z;
    const uint B = p.S;
    if (hv >= p.HV || b >= B) return;

    const uint lane = thread_index_in_simdgroup();
    const uint warp = simdgroup_index_in_threadgroup();
    const uint ratio = p.HV / p.HK;
    const uint hk = hv / ratio;
    const uint dk = p.D;
    const GdnVerify2SlotDesc desc = slots[b];
    void* state = reinterpret_cast<void*>(desc.rec_state);
    void* spec_state = reinterpret_cast<void*>(desc.spec_state);

    const uint b1 = B + b;
    const float gt0 = g[size_t(b) * size_t(p.HV) + hv];
    const float bt0 = beta[size_t(b) * size_t(p.HV) + hv];
    const float gt1 = g[size_t(b1) * size_t(p.HV) + hv];
    const float bt1 = beta[size_t(b1) * size_t(p.HV) + hv];

    const uint d_lane = lane * 4u;
    const size_t qk_off0 = (size_t(b) * size_t(p.HK) + size_t(hk)) * size_t(dk) + d_lane;
    const size_t qk_off1 = (size_t(b1) * size_t(p.HK) + size_t(hk)) * size_t(dk) + d_lane;
    const F4 q0_4 = load_bf4(q + qk_off0);
    const F4 k0_4 = load_bf4(k + qk_off0);
    const F4 q1_4 = load_bf4(q + qk_off1);
    const F4 k1_4 = load_bf4(k + qk_off1);
    const float qv0[4] = {q0_4.x, q0_4.y, q0_4.z, q0_4.w};
    const float kv0[4] = {k0_4.x, k0_4.y, k0_4.z, k0_4.w};
    const float qv1[4] = {q1_4.x, q1_4.y, q1_4.z, q1_4.w};
    const float kv1[4] = {k1_4.x, k1_4.y, k1_4.z, k1_4.w};

    const size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    const size_t v_head_base0 = (size_t(b) * size_t(p.HV) + size_t(hv)) * size_t(dk);
    const size_t v_head_base1 = (size_t(b1) * size_t(p.HV) + size_t(hv)) * size_t(dk);

    // Parallel coalesced preload of `v0`, `v1`, and INT8 per-row scales (`clade:RFC-131` M1).
    if (warp == 0u) {
        const F4 v4 = load_bf4(v + v_head_base0 + d_lane);
        s_v0[d_lane + 0u] = v4.x; s_v0[d_lane + 1u] = v4.y;
        s_v0[d_lane + 2u] = v4.z; s_v0[d_lane + 3u] = v4.w;
    } else if (warp == 1u) {
        const F4 v4 = load_bf4(v + v_head_base1 + d_lane);
        s_v1[d_lane + 0u] = v4.x; s_v1[d_lane + 1u] = v4.y;
        s_v1[d_lane + 2u] = v4.z; s_v1[d_lane + 3u] = v4.w;
    } else if (warp == 2u) {
        if constexpr (STATE_FMT == 2) {
            preload_int8_scales_warp(state, hv, p.HV, dk, lane, s_in_sc);
        }
    }
    threadgroup_barrier_all();

    const uint dv_warp_base = warp * 16u;

    float st_cur[4][4];
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const size_t row_off = st_head_base + size_t(dv_warp_base + r) * size_t(dk) + d_lane;
        const float sc = (STATE_FMT == 2) ? s_in_sc[dv_warp_base + r] : 0.0f;
        const float4 sv = load_state4_cs_sc<STATE_FMT>(state, row_off, sc);
        st_cur[r][0] = sv.x; st_cur[r][1] = sv.y; st_cur[r][2] = sv.z; st_cur[r][3] = sv.w;
    }

#pragma unroll
    for (uint ch = 0u; ch < 4u; ++ch) {
        const uint dv0 = dv_warp_base + ch * 4u;
        float st_nxt[4][4];
        if (ch + 1u < 4u) {
            const uint dv_n = dv_warp_base + (ch + 1u) * 4u;
#pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const size_t row_off = st_head_base + size_t(dv_n + r) * size_t(dk) + d_lane;
                const float sc = (STATE_FMT == 2) ? s_in_sc[dv_n + r] : 0.0f;
                const float4 sv = load_state4_cs_sc<STATE_FMT>(state, row_off, sc);
                st_nxt[r][0] = sv.x; st_nxt[r][1] = sv.y; st_nxt[r][2] = sv.z; st_nxt[r][3] = sv.w;
            }
        }
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + d_lane;
            st_cur[r][0] *= gt0; st_cur[r][1] *= gt0; st_cur[r][2] *= gt0; st_cur[r][3] *= gt0;
            const float kv0_part = fmaf(st_cur[r][0], kv0[0], fmaf(st_cur[r][1], kv0[1], fmaf(st_cur[r][2], kv0[2], st_cur[r][3] * kv0[3])));
            const float delta0 = (s_v0[dv0 + r] - simd_sum(kv0_part)) * bt0;
            st_cur[r][0] = fmaf(kv0[0], delta0, st_cur[r][0]);
            st_cur[r][1] = fmaf(kv0[1], delta0, st_cur[r][1]);
            st_cur[r][2] = fmaf(kv0[2], delta0, st_cur[r][2]);
            st_cur[r][3] = fmaf(kv0[3], delta0, st_cur[r][3]);
            const float y0_val = simd_sum(fmaf(st_cur[r][0], qv0[0], fmaf(st_cur[r][1], qv0[1], fmaf(st_cur[r][2], qv0[2], st_cur[r][3] * qv0[3]))));
            if (lane == 0u) s_y0[dv0 + r] = float(bfloat(y0_val));
            store_state4_cs_sc<STATE_FMT>(state, row_off, lane, st_cur[r][0], st_cur[r][1], st_cur[r][2], st_cur[r][3], &s_out_sc0[dv0 + r]);

            st_cur[r][0] *= gt1; st_cur[r][1] *= gt1; st_cur[r][2] *= gt1; st_cur[r][3] *= gt1;
            const float kv1_part = fmaf(st_cur[r][0], kv1[0], fmaf(st_cur[r][1], kv1[1], fmaf(st_cur[r][2], kv1[2], st_cur[r][3] * kv1[3])));
            const float delta1 = (s_v1[dv0 + r] - simd_sum(kv1_part)) * bt1;
            st_cur[r][0] = fmaf(kv1[0], delta1, st_cur[r][0]);
            st_cur[r][1] = fmaf(kv1[1], delta1, st_cur[r][1]);
            st_cur[r][2] = fmaf(kv1[2], delta1, st_cur[r][2]);
            st_cur[r][3] = fmaf(kv1[3], delta1, st_cur[r][3]);
            const float y1_val = simd_sum(fmaf(st_cur[r][0], qv1[0], fmaf(st_cur[r][1], qv1[1], fmaf(st_cur[r][2], qv1[2], st_cur[r][3] * qv1[3]))));
            if (lane == 0u) s_y1[dv0 + r] = float(bfloat(y1_val));
            store_state4_cs_sc<STATE_FMT>(spec_state, row_off, lane, st_cur[r][0], st_cur[r][1], st_cur[r][2], st_cur[r][3], &s_out_sc1[dv0 + r]);
        }
        if (ch + 1u < 4u) {
#pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                st_cur[r][0] = st_nxt[r][0]; st_cur[r][1] = st_nxt[r][1];
                st_cur[r][2] = st_nxt[r][2]; st_cur[r][3] = st_nxt[r][3];
            }
        }
    }
    threadgroup_barrier_all();

    if (warp < 2u) {
        const uint tok_idx = (warp == 0u) ? b : b1;
        const float* sy = (warp == 0u) ? s_y0 : s_y1;
        const size_t v_base = (warp == 0u) ? v_head_base0 : v_head_base1;
        const float x0 = sy[d_lane + 0u];
        const float x1 = sy[d_lane + 1u];
        const float x2 = sy[d_lane + 2u];
        const float x3 = sy[d_lane + 3u];
        const float sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
        const float inv_rms = rsqrtf(simd_sum(sq) / float(dk) + p.eps);
        const size_t z_base = size_t(tok_idx) * size_t(p.in_stride) + size_t(p.z_off) + size_t(hv) * size_t(dk);
        const F4 gv = load_bf4(proj_all + z_base + d_lane);
        const F4 nw = load_bf4(norm_w + d_lane);
        const float x4[4] = {x0, x1, x2, x3};
        const float g4[4] = {gv.x, gv.y, gv.z, gv.w};
        const float n4[4] = {nw.x, nw.y, nw.z, nw.w};
        float res[4];
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float sig = 1.0f / (1.0f + expf(-g4[i]));
            const float act = (p.use_sigmoid != 0u) ? sig : (g4[i] * sig);
            res[i] = (x4[i] * inv_rms * n4[i]) * act;
        }
        store_bf4(out + v_base + d_lane, res[0], res[1], res[2], res[3]);
    } else if (warp == 2u) {
        if constexpr (STATE_FMT == 2) {
            flush_int8_scales_warp(state, hv, p.HV, dk, lane, s_out_sc0);
        }
    } else if (warp == 3u) {
        if constexpr (STATE_FMT == 2) {
            flush_int8_scales_warp(spec_state, hv, p.HV, dk, lane, s_out_sc1);
        }
    }
}

template <int STATE_FMT>
__device__ __forceinline__ void gdn_verify3_batched_impl(
    const bfloat* __restrict__ q,
    const bfloat* __restrict__ k,
    const bfloat* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const GdnVerify3SlotDesc* __restrict__ slots,
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ norm_w,
    bfloat* __restrict__ out,
    const GdnParams& p,
    uint3 tgid
) {
    __shared__ float s_y[3u][128u];
    __shared__ float s_v[3u][128u];
    __shared__ float s_in_sc[128u];
    __shared__ ushort s_out_sc[3u][128u];

    const uint hv = tgid.y;
    const uint b = tgid.z;
    const uint B = p.S;
    if (hv >= p.HV || b >= B) return;

    const uint lane = thread_index_in_simdgroup();
    const uint warp = simdgroup_index_in_threadgroup();
    const uint ratio = p.HV / p.HK;
    const uint hk = hv / ratio;
    const uint dk = p.D;
    const GdnVerify3SlotDesc desc = slots[b];
    void* st_ptrs[3] = {
        reinterpret_cast<void*>(desc.rec_state),
        reinterpret_cast<void*>(desc.spec1_state),
        reinterpret_cast<void*>(desc.spec2_state),
    };

    const uint toks[3] = {b, B + b, 2u * B + b};
    float gt[3], bt[3];
    float qv[3][4], kv[3][4];
    size_t v_base[3];
    const uint d_lane = lane * 4u;
#pragma unroll
    for (uint s_i = 0u; s_i < 3u; ++s_i) {
        const uint ti = toks[s_i];
        gt[s_i] = g[size_t(ti) * size_t(p.HV) + hv];
        bt[s_i] = beta[size_t(ti) * size_t(p.HV) + hv];
        const size_t qk_off = (size_t(ti) * size_t(p.HK) + size_t(hk)) * size_t(dk) + d_lane;
        const F4 q4 = load_bf4(q + qk_off);
        const F4 k4 = load_bf4(k + qk_off);
        qv[s_i][0] = q4.x; qv[s_i][1] = q4.y; qv[s_i][2] = q4.z; qv[s_i][3] = q4.w;
        kv[s_i][0] = k4.x; kv[s_i][1] = k4.y; kv[s_i][2] = k4.z; kv[s_i][3] = k4.w;
        v_base[s_i] = (size_t(ti) * size_t(p.HV) + size_t(hv)) * size_t(dk);
    }

    // Parallel coalesced preload of `v[0..3]` and INT8 per-row scales (`clade:RFC-131` M1).
    if (warp < 3u) {
        const F4 v4 = load_bf4(v + v_base[warp] + d_lane);
        s_v[warp][d_lane + 0u] = v4.x; s_v[warp][d_lane + 1u] = v4.y;
        s_v[warp][d_lane + 2u] = v4.z; s_v[warp][d_lane + 3u] = v4.w;
    } else if (warp == 3u) {
        if constexpr (STATE_FMT == 2) {
            preload_int8_scales_warp(st_ptrs[0], hv, p.HV, dk, lane, s_in_sc);
        }
    }
    threadgroup_barrier_all();

    const size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    const uint dv_warp_base = warp * 16u;

    float st_cur[4][4];
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const size_t row_off = st_head_base + size_t(dv_warp_base + r) * size_t(dk) + d_lane;
        const float sc = (STATE_FMT == 2) ? s_in_sc[dv_warp_base + r] : 0.0f;
        const float4 sv = load_state4_cs_sc<STATE_FMT>(st_ptrs[0], row_off, sc);
        st_cur[r][0] = sv.x; st_cur[r][1] = sv.y; st_cur[r][2] = sv.z; st_cur[r][3] = sv.w;
    }

#pragma unroll
    for (uint ch = 0u; ch < 4u; ++ch) {
        const uint dv0 = dv_warp_base + ch * 4u;
        float st_nxt[4][4];
        if (ch + 1u < 4u) {
            const uint dv_n = dv_warp_base + (ch + 1u) * 4u;
#pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const size_t row_off = st_head_base + size_t(dv_n + r) * size_t(dk) + d_lane;
                const float sc = (STATE_FMT == 2) ? s_in_sc[dv_n + r] : 0.0f;
                const float4 sv = load_state4_cs_sc<STATE_FMT>(st_ptrs[0], row_off, sc);
                st_nxt[r][0] = sv.x; st_nxt[r][1] = sv.y; st_nxt[r][2] = sv.z; st_nxt[r][3] = sv.w;
            }
        }
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + d_lane;
#pragma unroll
            for (uint s_i = 0u; s_i < 3u; ++s_i) {
                st_cur[r][0] *= gt[s_i];
                st_cur[r][1] *= gt[s_i];
                st_cur[r][2] *= gt[s_i];
                st_cur[r][3] *= gt[s_i];
                const float kv_part = fmaf(st_cur[r][0], kv[s_i][0],
                                           fmaf(st_cur[r][1], kv[s_i][1],
                                                fmaf(st_cur[r][2], kv[s_i][2], st_cur[r][3] * kv[s_i][3])));
                const float delta = (s_v[s_i][dv0 + r] - simd_sum(kv_part)) * bt[s_i];
                st_cur[r][0] = fmaf(kv[s_i][0], delta, st_cur[r][0]);
                st_cur[r][1] = fmaf(kv[s_i][1], delta, st_cur[r][1]);
                st_cur[r][2] = fmaf(kv[s_i][2], delta, st_cur[r][2]);
                st_cur[r][3] = fmaf(kv[s_i][3], delta, st_cur[r][3]);
                const float y_val = simd_sum(fmaf(st_cur[r][0], qv[s_i][0],
                                                  fmaf(st_cur[r][1], qv[s_i][1],
                                                       fmaf(st_cur[r][2], qv[s_i][2], st_cur[r][3] * qv[s_i][3]))));
                if (lane == 0u) s_y[s_i][dv0 + r] = float(bfloat(y_val));
                store_state4_cs_sc<STATE_FMT>(st_ptrs[s_i], row_off, lane, st_cur[r][0], st_cur[r][1], st_cur[r][2], st_cur[r][3], &s_out_sc[s_i][dv0 + r]);
            }
        }
        if (ch + 1u < 4u) {
#pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                st_cur[r][0] = st_nxt[r][0]; st_cur[r][1] = st_nxt[r][1];
                st_cur[r][2] = st_nxt[r][2]; st_cur[r][3] = st_nxt[r][3];
            }
        }
    }
    threadgroup_barrier_all();

    if (warp < 3u) {
        const uint ti = toks[warp];
        const float* sy = s_y[warp];
        const float x0 = sy[d_lane + 0u];
        const float x1 = sy[d_lane + 1u];
        const float x2 = sy[d_lane + 2u];
        const float x3 = sy[d_lane + 3u];
        const float sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
        const float inv_rms = rsqrtf(simd_sum(sq) / float(dk) + p.eps);
        const size_t z_base = size_t(ti) * size_t(p.in_stride) + size_t(p.z_off) + size_t(hv) * size_t(dk);
        const F4 gv = load_bf4(proj_all + z_base + d_lane);
        const F4 nw = load_bf4(norm_w + d_lane);
        const float x4[4] = {x0, x1, x2, x3};
        const float g4[4] = {gv.x, gv.y, gv.z, gv.w};
        const float n4[4] = {nw.x, nw.y, nw.z, nw.w};
        float res[4];
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float sig = 1.0f / (1.0f + expf(-g4[i]));
            const float act = (p.use_sigmoid != 0u) ? sig : (g4[i] * sig);
            res[i] = (x4[i] * inv_rms * n4[i]) * act;
        }
        store_bf4(out + v_base[warp] + d_lane, res[0], res[1], res[2], res[3]);
    } else if (warp < 6u) {
        if constexpr (STATE_FMT == 2) {
            flush_int8_scales_warp(st_ptrs[warp - 3u], hv, p.HV, dk, lane, s_out_sc[warp - 3u]);
        }
    }
}

// 9. MEGA-FUSED 1-Write Optimistic Batched GDN Verify (`STEPS in {2, 3, 4}`, `clade:RFC-132` P1):
//    - Eliminates 60/90/120 separate `gdn_pre_gbeta_batched_native` launches per cycle!
//    - Reads `rec_state` (S_t) ONCE read-only, advances `STEPS` times in registers (128-bit `uint4`
//      8-lane sub-warp for INT8 -> 0 bytes spill!), and writes ONLY 1 final state `spec_state`
//      (S_{t+STEPS})! Cuts verify GDN HBM writes by 2x (K=1), 3x (K=2), 4x (K=3).
//    - Saves steps `0..STEPS-2` compact `(q, k, v, g, beta)` into `replay_out` so rejected slots
//      can replay exact bit-identical `acc+1` steps from untouched `rec_state` inside Prime.
template <int STATE_FMT, uint STEPS>
__device__ __forceinline__ void gdn_fused_verify_1write_batched_impl(
    const bfloat* __restrict__ proj_all,
    const GdnVerify1WriteSlotDesc* __restrict__ slots,
    const bfloat* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const bfloat* __restrict__ dt_bias,
    const bfloat* __restrict__ norm_w,
    bfloat* __restrict__ out,
    GdnReplayHead* __restrict__ replay_out,
    const GdnParams& p,
    uint3 tgid
) {
    __shared__ float s_q[STEPS][128u];
    __shared__ float s_k[STEPS][128u];
    // Bank-conflict-free 20-float-strided layout for 8-lane sub-warp INT8 `LDS.128`:
    // `sub_lane * 20 % 32 = {0, 20, 8, 28, 16, 4, 24, 12}` hits all 32 banks uniquely!
    __shared__ float s_q8[STEPS][8u][20u];
    __shared__ float s_k8[STEPS][8u][20u];
    __shared__ float s_v[STEPS][128u];
    __shared__ float s_y[STEPS][128u];
    __shared__ float s_gb[STEPS][2u];
    __shared__ float s_in_sc[128u];
    __shared__ ushort s_out_sc[128u];

    const uint hv = tgid.y;
    const uint b = tgid.z;
    const uint B = p.S;
    if (hv >= p.HV || b >= B) return;

    const uint lane = thread_index_in_simdgroup();
    const uint warp = simdgroup_index_in_threadgroup();
    const uint ratio = p.HV / p.HK;
    const uint hk = hv / ratio;
    const uint dk = p.D;  // 128
    const uint total_heads = 2u * p.HK + p.HV;
    const uint conv_dim = total_heads * dk;

    const GdnVerify1WriteSlotDesc desc = slots[b];
    const bfloat* prev_conv = reinterpret_cast<const bfloat*>(desc.prev_conv);
    const void* rec_state = reinterpret_cast<const void*>(desc.rec_state);
    void* spec_state = reinterpret_cast<void*>(desc.spec_state);

    if (warp < STEPS) {
        const uint s_i = warp;
        const uint tok_i = s_i * B + b;
        const bfloat* proj_s = proj_all + size_t(tok_i) * size_t(p.in_stride);
        bfloat* new_conv_s = reinterpret_cast<bfloat*>(desc.new_conv[s_i]);
        const uint d_base = lane * 4u;

        auto tap_ptr = [&](uint idx, uint ch0) -> const bfloat* {
            if (idx < 3u) {
                return prev_conv + size_t(idx) * size_t(conv_dim) + ch0;
            }
            const uint t_off = (idx - 3u) * B + b;
            return proj_all + size_t(t_off) * size_t(p.in_stride) + ch0;
        };

        GdnReplayHead* rep_dst = (s_i + 1u < STEPS)
            ? (replay_out + (size_t(s_i) * size_t(B) + size_t(b)) * size_t(p.HV) + size_t(hv))
            : nullptr;

#pragma unroll
        for (uint part = 0u; part < 3u; ++part) {
            const uint head = (part == 0u) ? hk : ((part == 1u) ? (p.HK + hk) : (2u * p.HK + hv));
            const bool write_conv = (part == 2u) || ((hv % ratio) == 0u);
            const uint ch0 = head * dk + d_base;
            const F4 w0 = load_bf4(conv_w + size_t(ch0 + 0u) * 4u);
            const F4 w1 = load_bf4(conv_w + size_t(ch0 + 1u) * 4u);
            const F4 w2 = load_bf4(conv_w + size_t(ch0 + 2u) * 4u);
            const F4 w3 = load_bf4(conv_w + size_t(ch0 + 3u) * 4u);
            const F4 t0 = load_bf4(tap_ptr(s_i + 0u, ch0));
            const F4 t1 = load_bf4(tap_ptr(s_i + 1u, ch0));
            const F4 t2 = load_bf4(tap_ptr(s_i + 2u, ch0));
            const F4 t3 = load_bf4(tap_ptr(s_i + 3u, ch0));
            const float a0 = fmaf(t0.x, w0.x, fmaf(t1.x, w0.y, fmaf(t2.x, w0.z, t3.x * w0.w)));
            const float a1 = fmaf(t0.y, w1.x, fmaf(t1.y, w1.y, fmaf(t2.y, w1.z, t3.y * w1.w)));
            const float a2 = fmaf(t0.z, w2.x, fmaf(t1.z, w2.y, fmaf(t2.z, w2.z, t3.z * w2.w)));
            const float a3 = fmaf(t0.w, w3.x, fmaf(t1.w, w3.y, fmaf(t2.w, w3.z, t3.w * w3.w)));
            if (write_conv && new_conv_s != nullptr) {
                *reinterpret_cast<uint2*>(new_conv_s + size_t(0u) * size_t(conv_dim) + ch0) =
                    *reinterpret_cast<const uint2*>(tap_ptr(s_i + 1u, ch0));
                *reinterpret_cast<uint2*>(new_conv_s + size_t(1u) * size_t(conv_dim) + ch0) =
                    *reinterpret_cast<const uint2*>(tap_ptr(s_i + 2u, ch0));
                *reinterpret_cast<uint2*>(new_conv_s + size_t(2u) * size_t(conv_dim) + ch0) =
                    *reinterpret_cast<const uint2*>(tap_ptr(s_i + 3u, ch0));
            }
            const float v0 = a0 / (1.0f + expf(-a0));
            const float v1 = a1 / (1.0f + expf(-a1));
            const float v2 = a2 / (1.0f + expf(-a2));
            const float v3 = a3 / (1.0f + expf(-a3));
            float scale = 1.0f;
            if (part < 2u) {
                const float sum_sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
                scale = (part == 0u)
                    ? (rsqrtf(simd_sum(sum_sq) + 1e-6f) * rsqrtf(float(dk)))
                    : rsqrtf(simd_sum(sum_sq) + 1e-6f);
            }
            const float r0 = float(bfloat(v0 * scale));
            const float r1 = float(bfloat(v1 * scale));
            const float r2 = float(bfloat(v2 * scale));
            const float r3 = float(bfloat(v3 * scale));
            if constexpr (STATE_FMT == 2) {
                if (part < 2u) {
                    const uint sl = d_base >> 4;
                    const uint lo = d_base & 15u;
                    float* dst8 = (part == 0u) ? s_q8[s_i][sl] : s_k8[s_i][sl];
                    dst8[lo + 0u] = r0;
                    dst8[lo + 1u] = r1;
                    dst8[lo + 2u] = r2;
                    dst8[lo + 3u] = r3;
                } else {
                    s_v[s_i][d_base + 0u] = r0;
                    s_v[s_i][d_base + 1u] = r1;
                    s_v[s_i][d_base + 2u] = r2;
                    s_v[s_i][d_base + 3u] = r3;
                }
            } else {
                float* dst_s = (part == 0u) ? s_q[s_i] : ((part == 1u) ? s_k[s_i] : s_v[s_i]);
                dst_s[d_base + 0u] = r0;
                dst_s[d_base + 1u] = r1;
                dst_s[d_base + 2u] = r2;
                dst_s[d_base + 3u] = r3;
            }
            if (rep_dst != nullptr) {
                bfloat* rep_vec = (part == 0u) ? rep_dst->q : ((part == 1u) ? rep_dst->k : rep_dst->v);
                store_bf4(rep_vec + d_base, r0, r1, r2, r3);
            }
        }
        if (lane == 0u) {
            const float av = float(proj_s[p.a_off + hv]) + float(dt_bias[hv]);
            const float sp = (av > 20.0f) ? av : logf(1.0f + expf(av));
            const float gv = expf(-expf(a_log[hv]) * sp);
            const float bv = 1.0f / (1.0f + expf(-float(proj_s[p.b_off + hv])));
            s_gb[s_i][0u] = gv;
            s_gb[s_i][1u] = bv;
            if (rep_dst != nullptr) {
                rep_dst->g = gv;
                rep_dst->beta = bv;
            }
        }
    } else if (warp == STEPS) {
        if constexpr (STATE_FMT == 2) {
            preload_int8_scales_warp(rec_state, hv, p.HV, dk, lane, s_in_sc);
        }
    }
    threadgroup_barrier_all();

    const size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    const uint dv_warp_base = warp * 16u;

    if constexpr (STATE_FMT == 2) {
        const uint sub_row = lane >> 3;
        const uint sub_lane = lane & 7u;
        const uint k_base = sub_lane * 16u;
        const uint dv_init = dv_warp_base + sub_row;
        uint4 raw_cur = __ldcs(reinterpret_cast<const uint4*>(
            reinterpret_cast<const int8_t*>(rec_state) + st_head_base + size_t(dv_init) * 128u + k_base));
#pragma unroll 1
        for (uint it = 0u; it < 4u; ++it) {
            const uint dv = dv_warp_base + it * 4u + sub_row;
            const size_t row_off = st_head_base + size_t(dv) * 128u + k_base;
            uint4 raw_nxt;
            if (it + 1u < 4u) {
                const uint dv_n = dv_warp_base + (it + 1u) * 4u + sub_row;
                raw_nxt = __ldcs(reinterpret_cast<const uint4*>(
                    reinterpret_cast<const int8_t*>(rec_state) + st_head_base + size_t(dv_n) * 128u + k_base));
            }
            const float sc_in = s_in_sc[dv];
            float4 s0 = unpack_i8x4_sc_f4(raw_cur.x, sc_in);
            float4 s1 = unpack_i8x4_sc_f4(raw_cur.y, sc_in);
            float4 s2 = unpack_i8x4_sc_f4(raw_cur.z, sc_in);
            float4 s3 = unpack_i8x4_sc_f4(raw_cur.w, sc_in);

#pragma unroll
            for (uint s_i = 0u; s_i < STEPS; ++s_i) {
                const float gt = s_gb[s_i][0u];
                const float bt = s_gb[s_i][1u];
                const float4 k0 = *reinterpret_cast<const float4*>(&s_k8[s_i][sub_lane][0u]);
                const float4 k1 = *reinterpret_cast<const float4*>(&s_k8[s_i][sub_lane][4u]);
                const float4 k2 = *reinterpret_cast<const float4*>(&s_k8[s_i][sub_lane][8u]);
                const float4 k3 = *reinterpret_cast<const float4*>(&s_k8[s_i][sub_lane][12u]);
                s0.x *= gt; s0.y *= gt; s0.z *= gt; s0.w *= gt;
                s1.x *= gt; s1.y *= gt; s1.z *= gt; s1.w *= gt;
                s2.x *= gt; s2.y *= gt; s2.z *= gt; s2.w *= gt;
                s3.x *= gt; s3.y *= gt; s3.z *= gt; s3.w *= gt;
                float kv = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w)));
                kv = fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, fmaf(s1.w, k1.w, kv))));
                kv = fmaf(s2.x, k2.x, fmaf(s2.y, k2.y, fmaf(s2.z, k2.z, fmaf(s2.w, k2.w, kv))));
                kv = fmaf(s3.x, k3.x, fmaf(s3.y, k3.y, fmaf(s3.z, k3.z, fmaf(s3.w, k3.w, kv))));
                const float delta = (s_v[s_i][dv] - subwarp8_sum(kv)) * bt;
                s0.x = fmaf(k0.x, delta, s0.x); s0.y = fmaf(k0.y, delta, s0.y);
                s0.z = fmaf(k0.z, delta, s0.z); s0.w = fmaf(k0.w, delta, s0.w);
                s1.x = fmaf(k1.x, delta, s1.x); s1.y = fmaf(k1.y, delta, s1.y);
                s1.z = fmaf(k1.z, delta, s1.z); s1.w = fmaf(k1.w, delta, s1.w);
                s2.x = fmaf(k2.x, delta, s2.x); s2.y = fmaf(k2.y, delta, s2.y);
                s2.z = fmaf(k2.z, delta, s2.z); s2.w = fmaf(k2.w, delta, s2.w);
                s3.x = fmaf(k3.x, delta, s3.x); s3.y = fmaf(k3.y, delta, s3.y);
                s3.z = fmaf(k3.z, delta, s3.z); s3.w = fmaf(k3.w, delta, s3.w);
                const float4 q0 = *reinterpret_cast<const float4*>(&s_q8[s_i][sub_lane][0u]);
                const float4 q1 = *reinterpret_cast<const float4*>(&s_q8[s_i][sub_lane][4u]);
                const float4 q2 = *reinterpret_cast<const float4*>(&s_q8[s_i][sub_lane][8u]);
                const float4 q3 = *reinterpret_cast<const float4*>(&s_q8[s_i][sub_lane][12u]);
                float yv = fmaf(s0.x, q0.x, fmaf(s0.y, q0.y, fmaf(s0.z, q0.z, s0.w * q0.w)));
                yv = fmaf(s1.x, q1.x, fmaf(s1.y, q1.y, fmaf(s1.z, q1.z, fmaf(s1.w, q1.w, yv))));
                yv = fmaf(s2.x, q2.x, fmaf(s2.y, q2.y, fmaf(s2.z, q2.z, fmaf(s2.w, q2.w, yv))));
                yv = fmaf(s3.x, q3.x, fmaf(s3.y, q3.y, fmaf(s3.z, q3.z, fmaf(s3.w, q3.w, yv))));
                const float y_val = subwarp8_sum(yv);
                if (sub_lane == 0u) s_y[s_i][dv] = float(bfloat(y_val));
            }

            float amax = fmaxf(fmaxf(fabsf(s0.x), fabsf(s0.y)), fmaxf(fabsf(s0.z), fabsf(s0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(s1.x), fabsf(s1.y)), fmaxf(fabsf(s1.z), fabsf(s1.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(s2.x), fabsf(s2.y)), fmaxf(fabsf(s2.z), fabsf(s2.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(s3.x), fabsf(s3.y)), fmaxf(fabsf(s3.z), fabsf(s3.w))));
            amax = subwarp8_max(amax);
            const float sc_out = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_sc = (amax > 0.0f) ? (__frcp_rn(amax) * 127.0f) : 0.0f;
            const uint4 out_q = make_uint4(
                pack_i8x4_sc_f4(s0, inv_sc),
                pack_i8x4_sc_f4(s1, inv_sc),
                pack_i8x4_sc_f4(s2, inv_sc),
                pack_i8x4_sc_f4(s3, inv_sc)
            );
            __stcs(reinterpret_cast<uint4*>(reinterpret_cast<int8_t*>(spec_state) + row_off), out_q);
            if (sub_lane == 0u) s_out_sc[dv] = q4_f32_to_f16(sc_out);
            if (it + 1u < 4u) raw_cur = raw_nxt;
        }
    } else {
        const uint d_lane = lane * 4u;
        float4 r0 = load_state4_cs_sc<STATE_FMT>(rec_state, st_head_base + size_t(dv_warp_base + 0u) * size_t(dk) + d_lane, 0.0f);
        float4 r1 = load_state4_cs_sc<STATE_FMT>(rec_state, st_head_base + size_t(dv_warp_base + 1u) * size_t(dk) + d_lane, 0.0f);
        float4 r2 = load_state4_cs_sc<STATE_FMT>(rec_state, st_head_base + size_t(dv_warp_base + 2u) * size_t(dk) + d_lane, 0.0f);
        float4 r3 = load_state4_cs_sc<STATE_FMT>(rec_state, st_head_base + size_t(dv_warp_base + 3u) * size_t(dk) + d_lane, 0.0f);
#pragma unroll 1
        for (uint ch = 0u; ch < 4u; ++ch) {
            const uint dv0 = dv_warp_base + ch * 4u;
            float4 n0, n1, n2, n3;
            if (ch + 1u < 4u) {
                const uint dv_n = dv_warp_base + (ch + 1u) * 4u;
                n0 = load_state4_cs_sc<STATE_FMT>(rec_state, st_head_base + size_t(dv_n + 0u) * size_t(dk) + d_lane, 0.0f);
                n1 = load_state4_cs_sc<STATE_FMT>(rec_state, st_head_base + size_t(dv_n + 1u) * size_t(dk) + d_lane, 0.0f);
                n2 = load_state4_cs_sc<STATE_FMT>(rec_state, st_head_base + size_t(dv_n + 2u) * size_t(dk) + d_lane, 0.0f);
                n3 = load_state4_cs_sc<STATE_FMT>(rec_state, st_head_base + size_t(dv_n + 3u) * size_t(dk) + d_lane, 0.0f);
            }
#pragma unroll
            for (uint s_i = 0u; s_i < STEPS; ++s_i) {
                const float gt = s_gb[s_i][0u];
                const float bt = s_gb[s_i][1u];
                const float4 k4 = *reinterpret_cast<const float4*>(&s_k[s_i][d_lane]);
                const float4 q4 = *reinterpret_cast<const float4*>(&s_q[s_i][d_lane]);
                auto step_row = [&](float4& rv, uint r_idx) {
                    rv.x *= gt; rv.y *= gt; rv.z *= gt; rv.w *= gt;
                    const float kv_p = fmaf(rv.x, k4.x, fmaf(rv.y, k4.y, fmaf(rv.z, k4.z, rv.w * k4.w)));
                    const float delta = (s_v[s_i][dv0 + r_idx] - simd_sum(kv_p)) * bt;
                    rv.x = fmaf(k4.x, delta, rv.x); rv.y = fmaf(k4.y, delta, rv.y);
                    rv.z = fmaf(k4.z, delta, rv.z); rv.w = fmaf(k4.w, delta, rv.w);
                    const float y_val = simd_sum(fmaf(rv.x, q4.x, fmaf(rv.y, q4.y, fmaf(rv.z, q4.z, rv.w * q4.w))));
                    if (lane == 0u) s_y[s_i][dv0 + r_idx] = float(bfloat(y_val));
                };
                step_row(r0, 0u); step_row(r1, 1u); step_row(r2, 2u); step_row(r3, 3u);
            }
            store_state4_cs_sc<STATE_FMT>(spec_state, st_head_base + size_t(dv0 + 0u) * size_t(dk) + d_lane, lane, r0.x, r0.y, r0.z, r0.w, &s_out_sc[dv0 + 0u]);
            store_state4_cs_sc<STATE_FMT>(spec_state, st_head_base + size_t(dv0 + 1u) * size_t(dk) + d_lane, lane, r1.x, r1.y, r1.z, r1.w, &s_out_sc[dv0 + 1u]);
            store_state4_cs_sc<STATE_FMT>(spec_state, st_head_base + size_t(dv0 + 2u) * size_t(dk) + d_lane, lane, r2.x, r2.y, r2.z, r2.w, &s_out_sc[dv0 + 2u]);
            store_state4_cs_sc<STATE_FMT>(spec_state, st_head_base + size_t(dv0 + 3u) * size_t(dk) + d_lane, lane, r3.x, r3.y, r3.z, r3.w, &s_out_sc[dv0 + 3u]);
            if (ch + 1u < 4u) {
                r0 = n0; r1 = n1; r2 = n2; r3 = n3;
            }
        }
    }
    threadgroup_barrier_all();

    const uint d_lane = lane * 4u;
    if (warp < STEPS) {
        const uint ti = warp * B + b;
        const float* sy = s_y[warp];
        const float x0 = sy[d_lane + 0u];
        const float x1 = sy[d_lane + 1u];
        const float x2 = sy[d_lane + 2u];
        const float x3 = sy[d_lane + 3u];
        const float sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
        const float inv_rms = rsqrtf(simd_sum(sq) / float(dk) + p.eps);
        const size_t z_base = size_t(ti) * size_t(p.in_stride) + size_t(p.z_off) + size_t(hv) * size_t(dk);
        const F4 gv = load_bf4(proj_all + z_base + d_lane);
        const F4 nw = load_bf4(norm_w + d_lane);
        const float x4[4] = {x0, x1, x2, x3};
        const float g4[4] = {gv.x, gv.y, gv.z, gv.w};
        const float n4[4] = {nw.x, nw.y, nw.z, nw.w};
        float res[4];
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float sig = 1.0f / (1.0f + expf(-g4[i]));
            const float act = (p.use_sigmoid != 0u) ? sig : (g4[i] * sig);
            res[i] = (x4[i] * inv_rms * n4[i]) * act;
        }
        const size_t out_base = (size_t(ti) * size_t(p.HV) + size_t(hv)) * size_t(dk);
        store_bf4(out + out_base + d_lane, res[0], res[1], res[2], res[3]);
    } else if (warp == STEPS) {
        if constexpr (STATE_FMT == 2) {
            flush_int8_scales_warp(spec_state, hv, p.HV, dk, lane, s_out_sc);
        }
    }
}

// 10. Sparse Reject Replay for 1-Write Optimistic GDN (`clade:RFC-132` P1):
//     Exits immediately on accepted slots (`replay_steps[b] == 0`), and for rejected slots replays
//     exact `steps in {1, 2, 3}` from untouched `slots[b].rec_state` (S_t) into `slots[b].spec_state`
//     (destination `cache.rec` after CPU swap) using saved `GdnReplayHead` records.
template <int STATE_FMT>
__device__ __forceinline__ void gdn_reject_replay_batched_impl(
    const GdnReplayHead* __restrict__ replay_in,
    const GdnVerify2SlotDesc* __restrict__ slots,
    const uint* __restrict__ replay_steps,
    const GdnParams& p,
    uint3 tgid
) {
    const uint hv = tgid.y;
    const uint b = tgid.z;
    const uint B = p.S;
    if (hv >= p.HV || b >= B) return;
    const uint steps = replay_steps[b];
    if (steps == 0u) return;

    __shared__ float s_k[3u][128u];
    __shared__ float s_k8[3u][8u][20u];
    __shared__ float s_v[3u][128u];
    __shared__ float s_gb[3u][2u];
    __shared__ float s_in_sc[128u];
    __shared__ ushort s_out_sc[128u];

    const uint lane = thread_index_in_simdgroup();
    const uint warp = simdgroup_index_in_threadgroup();
    const uint dk = p.D;
    const GdnVerify2SlotDesc desc = slots[b];
    const void* src_state = reinterpret_cast<const void*>(desc.rec_state);
    void* dst_state = reinterpret_cast<void*>(desc.spec_state);

    if (warp < steps) {
        const GdnReplayHead* rep = replay_in + (size_t(warp) * size_t(B) + size_t(b)) * size_t(p.HV) + size_t(hv);
        const uint d_base = lane * 4u;
        const F4 k4 = load_bf4(rep->k + d_base);
        const F4 v4 = load_bf4(rep->v + d_base);
        if constexpr (STATE_FMT == 2) {
            const uint sl = d_base >> 4;
            const uint lo = d_base & 15u;
            s_k8[warp][sl][lo + 0u] = k4.x; s_k8[warp][sl][lo + 1u] = k4.y;
            s_k8[warp][sl][lo + 2u] = k4.z; s_k8[warp][sl][lo + 3u] = k4.w;
        } else {
            s_k[warp][d_base + 0u] = k4.x; s_k[warp][d_base + 1u] = k4.y;
            s_k[warp][d_base + 2u] = k4.z; s_k[warp][d_base + 3u] = k4.w;
        }
        s_v[warp][d_base + 0u] = v4.x; s_v[warp][d_base + 1u] = v4.y;
        s_v[warp][d_base + 2u] = v4.z; s_v[warp][d_base + 3u] = v4.w;
        if (lane == 0u) {
            s_gb[warp][0u] = rep->g;
            s_gb[warp][1u] = rep->beta;
        }
    } else if (warp == 3u) {
        if constexpr (STATE_FMT == 2) {
            preload_int8_scales_warp(src_state, hv, p.HV, dk, lane, s_in_sc);
        }
    }
    threadgroup_barrier_all();

    const size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    const uint dv_warp_base = warp * 16u;

    if constexpr (STATE_FMT == 2) {
        const uint sub_row = lane >> 3;
        const uint sub_lane = lane & 7u;
        const uint k_base = sub_lane * 16u;
        const uint dv_init = dv_warp_base + sub_row;
        uint4 raw_cur = __ldcs(reinterpret_cast<const uint4*>(
            reinterpret_cast<const int8_t*>(src_state) + st_head_base + size_t(dv_init) * 128u + k_base));
#pragma unroll 1
        for (uint it = 0u; it < 4u; ++it) {
            const uint dv = dv_warp_base + it * 4u + sub_row;
            const size_t row_off = st_head_base + size_t(dv) * 128u + k_base;
            uint4 raw_nxt;
            if (it + 1u < 4u) {
                const uint dv_n = dv_warp_base + (it + 1u) * 4u + sub_row;
                raw_nxt = __ldcs(reinterpret_cast<const uint4*>(
                    reinterpret_cast<const int8_t*>(src_state) + st_head_base + size_t(dv_n) * 128u + k_base));
            }
            const float sc_in = s_in_sc[dv];
            float4 s0 = unpack_i8x4_sc_f4(raw_cur.x, sc_in);
            float4 s1 = unpack_i8x4_sc_f4(raw_cur.y, sc_in);
            float4 s2 = unpack_i8x4_sc_f4(raw_cur.z, sc_in);
            float4 s3 = unpack_i8x4_sc_f4(raw_cur.w, sc_in);

            for (uint s_i = 0u; s_i < steps; ++s_i) {
                const float gt = s_gb[s_i][0u];
                const float bt = s_gb[s_i][1u];
                const float4 k0 = *reinterpret_cast<const float4*>(&s_k8[s_i][sub_lane][0u]);
                const float4 k1 = *reinterpret_cast<const float4*>(&s_k8[s_i][sub_lane][4u]);
                const float4 k2 = *reinterpret_cast<const float4*>(&s_k8[s_i][sub_lane][8u]);
                const float4 k3 = *reinterpret_cast<const float4*>(&s_k8[s_i][sub_lane][12u]);
                s0.x *= gt; s0.y *= gt; s0.z *= gt; s0.w *= gt;
                s1.x *= gt; s1.y *= gt; s1.z *= gt; s1.w *= gt;
                s2.x *= gt; s2.y *= gt; s2.z *= gt; s2.w *= gt;
                s3.x *= gt; s3.y *= gt; s3.z *= gt; s3.w *= gt;
                float kv = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w)));
                kv = fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, fmaf(s1.w, k1.w, kv))));
                kv = fmaf(s2.x, k2.x, fmaf(s2.y, k2.y, fmaf(s2.z, k2.z, fmaf(s2.w, k2.w, kv))));
                kv = fmaf(s3.x, k3.x, fmaf(s3.y, k3.y, fmaf(s3.z, k3.z, fmaf(s3.w, k3.w, kv))));
                const float delta = (s_v[s_i][dv] - subwarp8_sum(kv)) * bt;
                s0.x = fmaf(k0.x, delta, s0.x); s0.y = fmaf(k0.y, delta, s0.y);
                s0.z = fmaf(k0.z, delta, s0.z); s0.w = fmaf(k0.w, delta, s0.w);
                s1.x = fmaf(k1.x, delta, s1.x); s1.y = fmaf(k1.y, delta, s1.y);
                s1.z = fmaf(k1.z, delta, s1.z); s1.w = fmaf(k1.w, delta, s1.w);
                s2.x = fmaf(k2.x, delta, s2.x); s2.y = fmaf(k2.y, delta, s2.y);
                s2.z = fmaf(k2.z, delta, s2.z); s2.w = fmaf(k2.w, delta, s2.w);
                s3.x = fmaf(k3.x, delta, s3.x); s3.y = fmaf(k3.y, delta, s3.y);
                s3.z = fmaf(k3.z, delta, s3.z); s3.w = fmaf(k3.w, delta, s3.w);
            }
            float amax = fmaxf(fmaxf(fabsf(s0.x), fabsf(s0.y)), fmaxf(fabsf(s0.z), fabsf(s0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(s1.x), fabsf(s1.y)), fmaxf(fabsf(s1.z), fabsf(s1.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(s2.x), fabsf(s2.y)), fmaxf(fabsf(s2.z), fabsf(s2.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(s3.x), fabsf(s3.y)), fmaxf(fabsf(s3.z), fabsf(s3.w))));
            amax = subwarp8_max(amax);
            const float sc_out = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_sc = (amax > 0.0f) ? (__frcp_rn(amax) * 127.0f) : 0.0f;
            const uint4 out_q = make_uint4(
                pack_i8x4_sc_f4(s0, inv_sc),
                pack_i8x4_sc_f4(s1, inv_sc),
                pack_i8x4_sc_f4(s2, inv_sc),
                pack_i8x4_sc_f4(s3, inv_sc)
            );
            __stcs(reinterpret_cast<uint4*>(reinterpret_cast<int8_t*>(dst_state) + row_off), out_q);
            if (sub_lane == 0u) s_out_sc[dv] = q4_f32_to_f16(sc_out);
            if (it + 1u < 4u) raw_cur = raw_nxt;
        }
    } else {
        const uint d_lane = lane * 4u;
        float4 r0 = load_state4_cs_sc<STATE_FMT>(src_state, st_head_base + size_t(dv_warp_base + 0u) * size_t(dk) + d_lane, 0.0f);
        float4 r1 = load_state4_cs_sc<STATE_FMT>(src_state, st_head_base + size_t(dv_warp_base + 1u) * size_t(dk) + d_lane, 0.0f);
        float4 r2 = load_state4_cs_sc<STATE_FMT>(src_state, st_head_base + size_t(dv_warp_base + 2u) * size_t(dk) + d_lane, 0.0f);
        float4 r3 = load_state4_cs_sc<STATE_FMT>(src_state, st_head_base + size_t(dv_warp_base + 3u) * size_t(dk) + d_lane, 0.0f);
#pragma unroll 1
        for (uint ch = 0u; ch < 4u; ++ch) {
            const uint dv0 = dv_warp_base + ch * 4u;
            float4 n0, n1, n2, n3;
            if (ch + 1u < 4u) {
                const uint dv_n = dv_warp_base + (ch + 1u) * 4u;
                n0 = load_state4_cs_sc<STATE_FMT>(src_state, st_head_base + size_t(dv_n + 0u) * size_t(dk) + d_lane, 0.0f);
                n1 = load_state4_cs_sc<STATE_FMT>(src_state, st_head_base + size_t(dv_n + 1u) * size_t(dk) + d_lane, 0.0f);
                n2 = load_state4_cs_sc<STATE_FMT>(src_state, st_head_base + size_t(dv_n + 2u) * size_t(dk) + d_lane, 0.0f);
                n3 = load_state4_cs_sc<STATE_FMT>(src_state, st_head_base + size_t(dv_n + 3u) * size_t(dk) + d_lane, 0.0f);
            }
            for (uint s_i = 0u; s_i < steps; ++s_i) {
                const float gt = s_gb[s_i][0u];
                const float bt = s_gb[s_i][1u];
                const float4 k4 = *reinterpret_cast<const float4*>(&s_k[s_i][d_lane]);
                auto step_row = [&](float4& rv, uint r_idx) {
                    rv.x *= gt; rv.y *= gt; rv.z *= gt; rv.w *= gt;
                    const float kv_p = fmaf(rv.x, k4.x, fmaf(rv.y, k4.y, fmaf(rv.z, k4.z, rv.w * k4.w)));
                    const float delta = (s_v[s_i][dv0 + r_idx] - simd_sum(kv_p)) * bt;
                    rv.x = fmaf(k4.x, delta, rv.x); rv.y = fmaf(k4.y, delta, rv.y);
                    rv.z = fmaf(k4.z, delta, rv.z); rv.w = fmaf(k4.w, delta, rv.w);
                };
                step_row(r0, 0u); step_row(r1, 1u); step_row(r2, 2u); step_row(r3, 3u);
            }
            store_state4_cs_sc<STATE_FMT>(dst_state, st_head_base + size_t(dv0 + 0u) * size_t(dk) + d_lane, lane, r0.x, r0.y, r0.z, r0.w, &s_out_sc[dv0 + 0u]);
            store_state4_cs_sc<STATE_FMT>(dst_state, st_head_base + size_t(dv0 + 1u) * size_t(dk) + d_lane, lane, r1.x, r1.y, r1.z, r1.w, &s_out_sc[dv0 + 1u]);
            store_state4_cs_sc<STATE_FMT>(dst_state, st_head_base + size_t(dv0 + 2u) * size_t(dk) + d_lane, lane, r2.x, r2.y, r2.z, r2.w, &s_out_sc[dv0 + 2u]);
            store_state4_cs_sc<STATE_FMT>(dst_state, st_head_base + size_t(dv0 + 3u) * size_t(dk) + d_lane, lane, r3.x, r3.y, r3.z, r3.w, &s_out_sc[dv0 + 3u]);
            if (ch + 1u < 4u) {
                r0 = n0; r1 = n1; r2 = n2; r3 = n3;
            }
        }
    }
    threadgroup_barrier_all();
    if (warp == 0u) {
        if constexpr (STATE_FMT == 2) {
            flush_int8_scales_warp(dst_state, hv, p.HV, dk, lane, s_out_sc);
        }
    }
}

// Mega-Fused Variable-Length Batched GDN Prefill (`clade:RFC-132`):
// Replaces `2 * B` per-prompt launches (`gdn_pre_gbeta` + `gdn_step_only_typed`) + `gdn_norm_gated`
// with ONE launch (`grid = (1, HV, B)`, `block = (32, 16, 1)` = 512 threads = 16 warps/CTA).
// Keeps the entire 128x128 head state in registers (`8 rows x 4 cols = 32 floats/thread`, zero
// spills) across all `t in 0..tok_len`, fuses Conv1d + SiLU + QK-Norm + (g, beta) + recurrence +
// Gated RMSNorm directly into `out`, and skips initial state/conv reads when `zero_init != 0`
// (eliminating per-cache `cuMemsetD8Async` resets for recycled/fresh caches!).
template <int STATE_FMT>
__device__ __forceinline__ void gdn_varlen_prefill_batched_impl(
    const bfloat* __restrict__ proj_all,
    const GdnVarlenPrefillSlotDesc* __restrict__ slots,
    const bfloat* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const bfloat* __restrict__ dt_bias,
    const bfloat* __restrict__ norm_w,
    bfloat* __restrict__ out,
    const GdnParams& p,
    uint3 tgid
) {
    const uint hv = tgid.y;
    const uint b = tgid.z;
    if (hv >= p.HV || b >= p.S) return;

    const GdnVarlenPrefillSlotDesc desc = slots[b];
    const uint tok_len = desc.tok_len;
    if (tok_len == 0u) return;

    __shared__ float s_cw[3u][4u][128u];
    __shared__ float s_nw[128u];
    __shared__ float s_q[128u];
    __shared__ float s_k[128u];
    __shared__ float s_v[128u];
    __shared__ float s_y[128u];
    __shared__ float s_gb[2u];
    __shared__ float s_in_sc[128u];
    __shared__ ushort s_out_sc[128u];

    const uint lane = thread_index_in_simdgroup();
    const uint warp = simdgroup_index_in_threadgroup();
    const uint d_lane = lane * 4u;
    const uint ratio = p.HV / p.HK;
    const uint hk = hv / ratio;
    const uint total_heads = 2u * p.HK + p.HV;
    const uint conv_dim = total_heads * 128u;
    const uint tok_off = desc.tok_off;
    const bool zero_init = (desc.zero_init != 0u);

    const bfloat* proj_base = proj_all + size_t(tok_off) * size_t(p.in_stride);
    const bfloat* prev_conv = reinterpret_cast<const bfloat*>(desc.conv_in);
    bfloat* new_conv = reinterpret_cast<bfloat*>(desc.conv_out);
    void* rec_state = reinterpret_cast<void*>(desc.rec_state);

    // Prologue: preload conv_w (warps 0..2), norm_w (warp 3), and INT8 scales (warp 4).
    if (warp < 3u) {
        const uint head_w = (warp == 0u) ? hk : ((warp == 1u) ? (p.HK + hk) : (2u * p.HK + hv));
        const uint ch0 = head_w * 128u + d_lane;
        const F4 w0 = load_bf4(conv_w + size_t(ch0 + 0u) * 4u);
        const F4 w1 = load_bf4(conv_w + size_t(ch0 + 1u) * 4u);
        const F4 w2 = load_bf4(conv_w + size_t(ch0 + 2u) * 4u);
        const F4 w3 = load_bf4(conv_w + size_t(ch0 + 3u) * 4u);
        s_cw[warp][0u][d_lane + 0u] = w0.x; s_cw[warp][0u][d_lane + 1u] = w1.x;
        s_cw[warp][0u][d_lane + 2u] = w2.x; s_cw[warp][0u][d_lane + 3u] = w3.x;
        s_cw[warp][1u][d_lane + 0u] = w0.y; s_cw[warp][1u][d_lane + 1u] = w1.y;
        s_cw[warp][1u][d_lane + 2u] = w2.y; s_cw[warp][1u][d_lane + 3u] = w3.y;
        s_cw[warp][2u][d_lane + 0u] = w0.z; s_cw[warp][2u][d_lane + 1u] = w1.z;
        s_cw[warp][2u][d_lane + 2u] = w2.z; s_cw[warp][2u][d_lane + 3u] = w3.z;
        s_cw[warp][3u][d_lane + 0u] = w0.w; s_cw[warp][3u][d_lane + 1u] = w1.w;
        s_cw[warp][3u][d_lane + 2u] = w2.w; s_cw[warp][3u][d_lane + 3u] = w3.w;
    } else if (warp == 3u) {
        const F4 nw = load_bf4(norm_w + d_lane);
        s_nw[d_lane + 0u] = nw.x; s_nw[d_lane + 1u] = nw.y;
        s_nw[d_lane + 2u] = nw.z; s_nw[d_lane + 3u] = nw.w;
    } else if (warp == 4u) {
        if constexpr (STATE_FMT == 2) {
            if (!zero_init) {
                preload_int8_scales_warp(rec_state, hv, p.HV, 128u, lane, s_in_sc);
            }
        }
    }
    threadgroup_barrier_all();

    const float a_exp = expf(a_log[hv]);
    const float dt_b = float(dt_bias[hv]);
    const size_t st_head_base = size_t(hv) * 128u * 128u;
    const uint dv_warp_base = warp * 8u;

    float st[8u][4u];
    if (zero_init) {
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            st[r][0u] = 0.0f; st[r][1u] = 0.0f; st[r][2u] = 0.0f; st[r][3u] = 0.0f;
        }
    } else {
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const uint dv = dv_warp_base + r;
            const size_t row_off = st_head_base + size_t(dv) * 128u + d_lane;
            const float sc = (STATE_FMT == 2) ? s_in_sc[dv] : 0.0f;
            const float4 sv = load_state4_cs_sc<STATE_FMT>(rec_state, row_off, sc);
            st[r][0u] = sv.x; st[r][1u] = sv.y; st[r][2u] = sv.z; st[r][3u] = sv.w;
        }
    }

    for (uint t = 0u; t < tok_len; ++t) {
        // Stage A: Warps 0/1/2 compute Q/K/V via causal Conv1d + SiLU + L2-norm; Warp 3 computes (g, beta).
        if (warp < 3u) {
            const uint head_w = (warp == 0u) ? hk : ((warp == 1u) ? (p.HK + hk) : (2u * p.HK + hv));
            const uint ch0 = head_w * 128u + d_lane;
            float acc[4u] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const int t_in = int(t) + int(k) - 3;
                F4 tap;
                if (t_in < 0) {
                    tap = zero_init
                        ? F4{0.0f, 0.0f, 0.0f, 0.0f}
                        : load_bf4(prev_conv + size_t(t_in + 3) * size_t(conv_dim) + ch0);
                } else {
                    tap = load_bf4(proj_base + size_t(t_in) * size_t(p.in_stride) + ch0);
                }
                acc[0u] = fmaf(tap.x, s_cw[warp][k][d_lane + 0u], acc[0u]);
                acc[1u] = fmaf(tap.y, s_cw[warp][k][d_lane + 1u], acc[1u]);
                acc[2u] = fmaf(tap.z, s_cw[warp][k][d_lane + 2u], acc[2u]);
                acc[3u] = fmaf(tap.w, s_cw[warp][k][d_lane + 3u], acc[3u]);
            }
            float sum_sq = 0.0f;
#pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const float sv = acc[i] / (1.0f + expf(-acc[i]));
                acc[i] = sv;
                if (warp < 2u) sum_sq = fmaf(sv, sv, sum_sq);
            }
            if (warp == 0u) {
                const float sc = rsqrtf(simd_sum(sum_sq) + 1e-6f) * rsqrtf(128.0f);
                s_q[d_lane + 0u] = acc[0u] * sc; s_q[d_lane + 1u] = acc[1u] * sc;
                s_q[d_lane + 2u] = acc[2u] * sc; s_q[d_lane + 3u] = acc[3u] * sc;
            } else if (warp == 1u) {
                const float sc = rsqrtf(simd_sum(sum_sq) + 1e-6f);
                s_k[d_lane + 0u] = acc[0u] * sc; s_k[d_lane + 1u] = acc[1u] * sc;
                s_k[d_lane + 2u] = acc[2u] * sc; s_k[d_lane + 3u] = acc[3u] * sc;
            } else {
                s_v[d_lane + 0u] = acc[0u]; s_v[d_lane + 1u] = acc[1u];
                s_v[d_lane + 2u] = acc[2u]; s_v[d_lane + 3u] = acc[3u];
            }
        } else if (warp == 3u && lane == 0u) {
            const size_t row = size_t(t) * size_t(p.in_stride);
            const float av = float(proj_base[row + p.a_off + hv]) + dt_b;
            const float sp = (av > 20.0f) ? av : logf(1.0f + expf(av));
            s_gb[0u] = expf(-a_exp * sp);
            const float bv = float(proj_base[row + p.b_off + hv]);
            s_gb[1u] = 1.0f / (1.0f + expf(-bv));
        }
        threadgroup_barrier_all();

        // Stage B: All 16 warps update their 8 register-resident rows in parallel.
        const float gt = s_gb[0u];
        const float bt = s_gb[1u];
        const float4 q4 = *reinterpret_cast<const float4*>(&s_q[d_lane]);
        const float4 k4 = *reinterpret_cast<const float4*>(&s_k[d_lane]);
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            st[r][0u] *= gt; st[r][1u] *= gt; st[r][2u] *= gt; st[r][3u] *= gt;
            const float kv_p = fmaf(st[r][0u], k4.x,
                fmaf(st[r][1u], k4.y, fmaf(st[r][2u], k4.z, st[r][3u] * k4.w)));
            const float delta = (s_v[dv_warp_base + r] - simd_sum(kv_p)) * bt;
            st[r][0u] = fmaf(k4.x, delta, st[r][0u]);
            st[r][1u] = fmaf(k4.y, delta, st[r][1u]);
            st[r][2u] = fmaf(k4.z, delta, st[r][2u]);
            st[r][3u] = fmaf(k4.w, delta, st[r][3u]);
            const float y_p = fmaf(st[r][0u], q4.x,
                fmaf(st[r][1u], q4.y, fmaf(st[r][2u], q4.z, st[r][3u] * q4.w)));
            const float y_val = simd_sum(y_p);
            if (lane == 0u) s_y[dv_warp_base + r] = y_val;
        }
        threadgroup_barrier_all();

        // Stage C: Warp 0 computes gated RMSNorm from `s_y` directly into `out`.
        // Safe to overlap with Warps 1..3 starting Stage A of `t + 1` because `s_y` is not
        // written again until Stage B of `t + 1` (after Stage A's barrier).
        if (warp == 0u) {
            const float y0 = s_y[d_lane + 0u];
            const float y1 = s_y[d_lane + 1u];
            const float y2 = s_y[d_lane + 2u];
            const float y3 = s_y[d_lane + 3u];
            const float sq = fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3)));
            const float inv_rms = rsqrtf(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
            const size_t z_off_t = size_t(t) * size_t(p.in_stride) + size_t(p.z_off) + size_t(hv) * 128u + d_lane;
            const F4 gv = load_bf4(proj_base + z_off_t);
            const float g4[4u] = {gv.x, gv.y, gv.z, gv.w};
            const float y4[4u] = {y0, y1, y2, y3};
            float res[4u];
#pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const float sig = 1.0f / (1.0f + expf(-g4[i]));
                const float act = (p.use_sigmoid != 0u) ? sig : (g4[i] * sig);
                res[i] = (y4[i] * inv_rms * s_nw[d_lane + i]) * act;
            }
            const size_t out_off = (size_t(tok_off + t) * size_t(p.HV) + size_t(hv)) * 128u + d_lane;
            store_bf4(out + out_off, res[0u], res[1u], res[2u], res[3u]);
        }
    }

    // Epilogue 1: persist trailing 3 conv_state rows once per head (v always; q/k on first hv of group).
    const bool owns_qk = (hv == hk * ratio);
    if (warp == 2u || (owns_qk && warp < 2u)) {
        const uint head_w = (warp == 0u) ? hk : ((warp == 1u) ? (p.HK + hk) : (2u * p.HK + hv));
        const uint ch0 = head_w * 128u + d_lane;
#pragma unroll
        for (uint k = 0u; k < 3u; ++k) {
            const int t_src = int(tok_len) - 3 + int(k);
            uint2 val_u2;
            if (t_src < 0) {
                val_u2 = zero_init
                    ? make_uint2(0u, 0u)
                    : *reinterpret_cast<const uint2*>(prev_conv + size_t(t_src + 3) * size_t(conv_dim) + ch0);
            } else {
                val_u2 = *reinterpret_cast<const uint2*>(proj_base + size_t(t_src) * size_t(p.in_stride) + ch0);
            }
            *reinterpret_cast<uint2*>(new_conv + size_t(k) * size_t(conv_dim) + ch0) = val_u2;
        }
    }

    // Epilogue 2: flush final register-resident state once to HBM.
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint dv = dv_warp_base + r;
        const size_t row_off = st_head_base + size_t(dv) * 128u + d_lane;
        store_state4_cs_sc<STATE_FMT>(
            rec_state, row_off, lane,
            st[r][0u], st[r][1u], st[r][2u], st[r][3u],
            &s_out_sc[dv]);
    }
    if constexpr (STATE_FMT == 2) {
        threadgroup_barrier_all();
        if (warp == 0u) {
            flush_int8_scales_warp(rec_state, hv, p.HV, 128u, lane, s_out_sc);
        }
    }
}

}  // namespace gdn_detail

Q4_KERNEL_BOUNDS(256, 4) gdn_fused_step_batched_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ proj_all,
    const gdn_detail::GdnSlotDesc* __restrict__ slots,
    const bfloat* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const bfloat* __restrict__ dt_bias,
    const bfloat* __restrict__ norm_w,
    bfloat* __restrict__ out,
    const gdn_detail::GdnParams p
) {
    (void)q4_threads_per_grid;
    gdn_detail::gdn_fused_step_batched_impl<0>(
        proj_all, slots, conv_w, a_log, dt_bias, norm_w, out, p, threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(256, 4) gdn_fused_step_batched_fp16_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ proj_all,
    const gdn_detail::GdnSlotDesc* __restrict__ slots,
    const bfloat* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const bfloat* __restrict__ dt_bias,
    const bfloat* __restrict__ norm_w,
    bfloat* __restrict__ out,
    const gdn_detail::GdnParams p
) {
    (void)q4_threads_per_grid;
    gdn_detail::gdn_fused_step_batched_impl<1>(
        proj_all, slots, conv_w, a_log, dt_bias, norm_w, out, p, threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(256, 4) gdn_fused_step_batched_int8_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ proj_all,
    const gdn_detail::GdnSlotDesc* __restrict__ slots,
    const bfloat* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const bfloat* __restrict__ dt_bias,
    const bfloat* __restrict__ norm_w,
    bfloat* __restrict__ out,
    const gdn_detail::GdnParams p
) {
    (void)q4_threads_per_grid;
    gdn_detail::gdn_fused_step_batched_impl<2>(
        proj_all, slots, conv_w, a_log, dt_bias, norm_w, out, p, threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(256, 4) gdn_step_norm_gated_verify2_batched_fp16_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q,
    const bfloat* __restrict__ k,
    const bfloat* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const gdn_detail::GdnVerify2SlotDesc* __restrict__ slots,
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ norm_w,
    bfloat* __restrict__ out,
    const gdn_detail::GdnParams p
) {
    (void)q4_threads_per_grid;
    gdn_detail::gdn_verify2_batched_impl<1>(
        q, k, v, g, beta, slots, proj_all, norm_w, out, p, threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(256, 4) gdn_step_norm_gated_verify2_batched_int8_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q,
    const bfloat* __restrict__ k,
    const bfloat* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const gdn_detail::GdnVerify2SlotDesc* __restrict__ slots,
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ norm_w,
    bfloat* __restrict__ out,
    const gdn_detail::GdnParams p
) {
    (void)q4_threads_per_grid;
    gdn_detail::gdn_verify2_batched_impl<2>(
        q, k, v, g, beta, slots, proj_all, norm_w, out, p, threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(256, 4) gdn_step_norm_gated_verify3_batched_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q,
    const bfloat* __restrict__ k,
    const bfloat* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const gdn_detail::GdnVerify3SlotDesc* __restrict__ slots,
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ norm_w,
    bfloat* __restrict__ out,
    const gdn_detail::GdnParams p
) {
    (void)q4_threads_per_grid;
    gdn_detail::gdn_verify3_batched_impl<0>(
        q, k, v, g, beta, slots, proj_all, norm_w, out, p, threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(256, 4) gdn_step_norm_gated_verify3_batched_fp16_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q,
    const bfloat* __restrict__ k,
    const bfloat* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const gdn_detail::GdnVerify3SlotDesc* __restrict__ slots,
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ norm_w,
    bfloat* __restrict__ out,
    const gdn_detail::GdnParams p
) {
    (void)q4_threads_per_grid;
    gdn_detail::gdn_verify3_batched_impl<1>(
        q, k, v, g, beta, slots, proj_all, norm_w, out, p, threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(256, 4) gdn_step_norm_gated_verify3_batched_int8_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q,
    const bfloat* __restrict__ k,
    const bfloat* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const gdn_detail::GdnVerify3SlotDesc* __restrict__ slots,
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ norm_w,
    bfloat* __restrict__ out,
    const gdn_detail::GdnParams p
) {
    (void)q4_threads_per_grid;
    gdn_detail::gdn_verify3_batched_impl<2>(
        q, k, v, g, beta, slots, proj_all, norm_w, out, p, threadgroup_position_in_grid());
}

#define GDN_VERIFY_1WRITE_ARGS                                                           \
    Q4_GRID_PARAM, const bfloat *__restrict__ proj_all,                                  \
        const gdn_detail::GdnVerify1WriteSlotDesc *__restrict__ slots,                   \
        const bfloat *__restrict__ conv_w, const float *__restrict__ a_log,              \
        const bfloat *__restrict__ dt_bias, const bfloat *__restrict__ norm_w,           \
        bfloat *__restrict__ out, gdn_detail::GdnReplayHead *__restrict__ replay_out,    \
        const gdn_detail::GdnParams p

#define GDN_DEFINE_VERIFY_1WRITE(NAME, FMT, STEPS)                                       \
    Q4_KERNEL_BOUNDS(256, 4) NAME(GDN_VERIFY_1WRITE_ARGS) {                              \
        (void)q4_threads_per_grid;                                                       \
        gdn_detail::gdn_fused_verify_1write_batched_impl<FMT, STEPS>(                    \
            proj_all, slots, conv_w, a_log, dt_bias, norm_w, out, replay_out, p,         \
            threadgroup_position_in_grid());                                             \
    }

GDN_DEFINE_VERIFY_1WRITE(gdn_fused_verify2_1write_batched_native, 0, 2u)
GDN_DEFINE_VERIFY_1WRITE(gdn_fused_verify2_1write_batched_fp16_native, 1, 2u)
GDN_DEFINE_VERIFY_1WRITE(gdn_fused_verify2_1write_batched_int8_native, 2, 2u)
GDN_DEFINE_VERIFY_1WRITE(gdn_fused_verify3_1write_batched_native, 0, 3u)
GDN_DEFINE_VERIFY_1WRITE(gdn_fused_verify3_1write_batched_fp16_native, 1, 3u)
GDN_DEFINE_VERIFY_1WRITE(gdn_fused_verify3_1write_batched_int8_native, 2, 3u)
GDN_DEFINE_VERIFY_1WRITE(gdn_fused_verify4_1write_batched_native, 0, 4u)
GDN_DEFINE_VERIFY_1WRITE(gdn_fused_verify4_1write_batched_fp16_native, 1, 4u)
GDN_DEFINE_VERIFY_1WRITE(gdn_fused_verify4_1write_batched_int8_native, 2, 4u)

#undef GDN_DEFINE_VERIFY_1WRITE
#undef GDN_VERIFY_1WRITE_ARGS

#define GDN_REPLAY_ARGS                                                                  \
    Q4_GRID_PARAM, const gdn_detail::GdnReplayHead *__restrict__ replay_in,              \
        const gdn_detail::GdnVerify2SlotDesc *__restrict__ slots,                        \
        const uint *__restrict__ replay_steps, const gdn_detail::GdnParams p

#define GDN_DEFINE_REPLAY(NAME, FMT)                                                     \
    Q4_KERNEL_BOUNDS(256, 4) NAME(GDN_REPLAY_ARGS) {                                     \
        (void)q4_threads_per_grid;                                                       \
        gdn_detail::gdn_reject_replay_batched_impl<FMT>(                                 \
            replay_in, slots, replay_steps, p, threadgroup_position_in_grid());          \
    }

GDN_DEFINE_REPLAY(gdn_reject_replay_batched_native, 0)
GDN_DEFINE_REPLAY(gdn_reject_replay_batched_fp16_native, 1)
GDN_DEFINE_REPLAY(gdn_reject_replay_batched_int8_native, 2)

#undef GDN_DEFINE_REPLAY
#undef GDN_REPLAY_ARGS

#define GDN_VARLEN_PREFILL_ARGS                                                          \
    Q4_GRID_PARAM, const bfloat *__restrict__ proj_all,                                  \
        const gdn_detail::GdnVarlenPrefillSlotDesc *__restrict__ slots,                  \
        const bfloat *__restrict__ conv_w, const float *__restrict__ a_log,              \
        const bfloat *__restrict__ dt_bias, const bfloat *__restrict__ norm_w,           \
        bfloat *__restrict__ out, const gdn_detail::GdnParams p

#define GDN_DEFINE_VARLEN_PREFILL(NAME, FMT)                                             \
    Q4_KERNEL_BOUNDS(512, 2) NAME(GDN_VARLEN_PREFILL_ARGS) {                             \
        (void)q4_threads_per_grid;                                                       \
        gdn_detail::gdn_varlen_prefill_batched_impl<FMT>(                                \
            proj_all, slots, conv_w, a_log, dt_bias, norm_w, out, p,                     \
            threadgroup_position_in_grid());                                             \
    }

GDN_DEFINE_VARLEN_PREFILL(gdn_varlen_prefill_batched_native, 0)
GDN_DEFINE_VARLEN_PREFILL(gdn_varlen_prefill_batched_fp16_native, 1)
GDN_DEFINE_VARLEN_PREFILL(gdn_varlen_prefill_batched_int8_native, 2)

#undef GDN_DEFINE_VARLEN_PREFILL
#undef GDN_VARLEN_PREFILL_ARGS

// ---------------------------------------------------------------------------
// 9. Equal-Width `W <= 8` Speculative Tree-Verify & Indexed-Row Replay GDN Kernels
//    (`clade:DES-476` P3, `clade:DES-477` V4-P6 CUDA parity).
//    - Zero state write during tree verify (`state_in` & `prev_conv_state` stay untouched
//      until the accepted root-to-node path is replayed via `gdn_gated_delta_replay_rows*`).
//    - Zero block barriers in `gdn_gated_delta_step*_tree_w8_native` (each lane owns its own
//      4 columns `lane * 4..+4` in `__shared__ float st_tg[4 * 8 * 128]` = 16 KiB).
// ---------------------------------------------------------------------------
namespace gdn_detail {

struct SpecTreeMetaW8 {
    uint width;
    uint accepted_len;
    int parent[8];
    uint depth[8];
    uint anc_mask[8];
    uint accepted_rows[8];
};

}  // namespace gdn_detail

// 9a. Tree-aware Conv1d(K=4) + SiLU + Q/K L2-norm + (g, beta) along each node's ancestor path.
//     Grid: (32, ceil((2*HK + HV + 1) / 4) * 4, W), Block: (32, 4, 1).
Q4_KERNEL gdn_conv_silu_qknorm_gbeta_tree_w8_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ proj_all,
    const bfloat* __restrict__ prev_conv_state,
    const bfloat* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const bfloat* __restrict__ dt_bias,
    bfloat* __restrict__ q_out,
    bfloat* __restrict__ k_out,
    bfloat* __restrict__ v_out,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    const gdn_detail::GdnParams p,
    const gdn_detail::SpecTreeMetaW8 tree
) {
    using namespace gdn_detail;
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint head = gid.y;
    const uint s = gid.z;
    const uint total_heads = 2u * p.HK + p.HV;
    if (head > total_heads || s >= tree.width || s >= p.S) {
        return;
    }

    if (head == total_heads) {
        if (lane < p.HV) {
            const size_t row = size_t(s) * size_t(p.in_stride);
            const size_t out_idx = size_t(s) * size_t(p.HV) + lane;
            const float av = float(proj_all[row + p.a_off + lane]) + float(dt_bias[lane]);
            const float sp = (av > 20.0f) ? av : logf(1.0f + expf(av));
            const float a_exp = expf(a_log[lane]);
            g_out[out_idx] = expf(-a_exp * sp);
            const float bv = float(proj_all[row + p.b_off + lane]);
            beta_out[out_idx] = 1.0f / (1.0f + expf(-bv));
        }
        return;
    }

    const uint conv_dim = total_heads * p.D;
    const uint keep = p.conv_k - 1u;
    const uint elems = p.D >> 5;
    const uint d_base = lane * elems;

    int tap_node[8];
    uint tap_hist[8];
    for (uint k = 0u; k < p.conv_k; ++k) {
        int cur = int(s);
        const uint steps = keep - k;
        uint underflow = 0u;
        for (uint st = 0u; st < steps; ++st) {
            if (cur >= 0) {
                cur = tree.parent[cur];
                if (cur < 0) {
                    underflow = 1u;
                }
            } else {
                underflow += 1u;
            }
        }
        tap_node[k] = cur;
        tap_hist[k] = keep - underflow;
    }

    float vals[8];
    float sum_sq = 0.0f;
    for (uint i = 0u; i < elems; ++i) {
        const uint ch = head * p.D + d_base + i;
        const bfloat* cw = conv_w + size_t(ch) * size_t(p.conv_k);
        float acc = 0.0f;
        for (uint k = 0u; k < p.conv_k; ++k) {
            const float x_tap = (tap_node[k] >= 0)
                ? float(proj_all[size_t(tap_node[k]) * size_t(p.in_stride) + ch])
                : float(prev_conv_state[size_t(tap_hist[k]) * size_t(conv_dim) + ch]);
            acc = fmaf(x_tap, float(cw[k]), acc);
        }
        const float silu_v = acc / (1.0f + expf(-acc));
        vals[i] = silu_v;
        if (head < 2u * p.HK) {
            sum_sq = fmaf(silu_v, silu_v, sum_sq);
        }
    }

    if (head < p.HK) {
        const float scale = rsqrtf(simd_sum(sum_sq) + 1e-6f) * rsqrtf(float(p.D));
        const size_t out_base = (size_t(s) * size_t(p.HK) + size_t(head)) * size_t(p.D);
        if (elems == 4u) {
            store_bf4(q_out + out_base + d_base,
                      vals[0] * scale, vals[1] * scale, vals[2] * scale, vals[3] * scale);
        } else {
            for (uint i = 0u; i < elems; ++i) {
                q_out[out_base + d_base + i] = bfloat(vals[i] * scale);
            }
        }
    } else if (head < 2u * p.HK) {
        const uint kh = head - p.HK;
        const float scale = rsqrtf(simd_sum(sum_sq) + 1e-6f);
        const size_t out_base = (size_t(s) * size_t(p.HK) + size_t(kh)) * size_t(p.D);
        if (elems == 4u) {
            store_bf4(k_out + out_base + d_base,
                      vals[0] * scale, vals[1] * scale, vals[2] * scale, vals[3] * scale);
        } else {
            for (uint i = 0u; i < elems; ++i) {
                k_out[out_base + d_base + i] = bfloat(vals[i] * scale);
            }
        }
    } else {
        const uint vh = head - 2u * p.HK;
        const size_t out_base = (size_t(s) * size_t(p.HV) + size_t(vh)) * size_t(p.D);
        if (elems == 4u) {
            store_bf4(v_out + out_base + d_base, vals[0], vals[1], vals[2], vals[3]);
        } else {
            for (uint i = 0u; i < elems; ++i) {
                v_out[out_base + d_base + i] = bfloat(vals[i]);
            }
        }
    }
}

// 9b. FP32 Topological Tree Gated-Delta Recurrence (`W <= 8`, `D = 128`, read-only state!).
//     Grid: (32, D, HV), Block: (32, 4, 1) -> 4 value rows/CTA, 16 KiB SMEM, 0 barriers!
Q4_KERNEL gdn_gated_delta_step_tree_w8_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q,
    const bfloat* __restrict__ k,
    const bfloat* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ state_in,
    bfloat* __restrict__ y_out,
    const gdn_detail::GdnParams p,
    const gdn_detail::SpecTreeMetaW8 tree
) {
    using namespace gdn_detail;
    __shared__ float st_tg[4u * 8u * 128u];
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint lane = thread_index_in_simdgroup();
    const uint3 tid = thread_position_in_threadgroup();
    const uint3 gid = thread_position_in_grid();
    const uint dv = gid.y;
    const uint hv = gid.z;
    if (dv >= p.D || hv >= p.HV) {
        return;
    }

    const uint hk = hv / (p.HV / p.HK);
    const uint dk = p.D;
    const uint k_stride = p.HK * dk;
    const uint v_stride = p.HV * dk;
    const uint w_lim = min(tree.width, 8u);

    float* my = st_tg + (size_t(tid.y) * 8u * 128u) + size_t(lane) * 4u;
    const size_t row_off = (size_t(hv) * size_t(dk) + size_t(dv)) * size_t(dk) + size_t(lane) * 4u;
    const float4 base = __ldcs(reinterpret_cast<const float4*>(state_in + row_off));

    for (uint t = 0u; t < w_lim; ++t) {
        const int par = tree.parent[t];
        float sx, sy, sz, sw;
        if (par < 0) {
            sx = base.x; sy = base.y; sz = base.z; sw = base.w;
        } else {
            const size_t po = size_t(par) * 128u;
            sx = my[po + 0u]; sy = my[po + 1u]; sz = my[po + 2u]; sw = my[po + 3u];
        }

        const float gt = g[size_t(t) * size_t(p.HV) + hv];
        const float bt = beta[size_t(t) * size_t(p.HV) + hv];
        const size_t qk_off = size_t(t) * size_t(k_stride) + size_t(hk) * size_t(dk) + size_t(lane) * 4u;
        const F4 qv = load_bf4(q + qk_off);
        const F4 kv = load_bf4(k + qk_off);

        sx *= gt; sy *= gt; sz *= gt; sw *= gt;
        const float kv_part = fmaf(sx, kv.x, fmaf(sy, kv.y, fmaf(sz, kv.z, sw * kv.w)));
        const float kv_mem = simd_sum(kv_part);
        const size_t v_idx = size_t(t) * size_t(v_stride) + size_t(hv) * size_t(dk) + dv;
        const float delta = (float(v[v_idx]) - kv_mem) * bt;
        sx = fmaf(kv.x, delta, sx);
        sy = fmaf(kv.y, delta, sy);
        sz = fmaf(kv.z, delta, sz);
        sw = fmaf(kv.w, delta, sw);
        const float y_part = fmaf(sx, qv.x, fmaf(sy, qv.y, fmaf(sz, qv.z, sw * qv.w)));
        const float y_val = simd_sum(y_part);
        if (lane == 0u) {
            y_out[v_idx] = bfloat(y_val);
        }
        const size_t co = size_t(t) * 128u;
        my[co + 0u] = sx; my[co + 1u] = sy; my[co + 2u] = sz; my[co + 3u] = sw;
    }
}

// 9c. INT8 Topological Tree Gated-Delta Recurrence (`W <= 8`, `D = 128`, read-only state!).
Q4_KERNEL gdn_gated_delta_step_int8_tree_w8_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q,
    const bfloat* __restrict__ k,
    const bfloat* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const uchar* __restrict__ state_in,
    bfloat* __restrict__ y_out,
    const gdn_detail::GdnParams p,
    const gdn_detail::SpecTreeMetaW8 tree
) {
    using namespace gdn_detail;
    __shared__ float st_tg[4u * 8u * 128u];
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint lane = thread_index_in_simdgroup();
    const uint3 tid = thread_position_in_threadgroup();
    const uint3 gid = thread_position_in_grid();
    const uint dv = gid.y;
    const uint hv = gid.z;
    if (dv >= p.D || hv >= p.HV) {
        return;
    }

    const uint hk = hv / (p.HV / p.HK);
    const uint dk = p.D;
    const uint k_stride = p.HK * dk;
    const uint v_stride = p.HV * dk;
    const uint w_lim = min(tree.width, 8u);

    float* my = st_tg + (size_t(tid.y) * 8u * 128u) + size_t(lane) * 4u;
    const size_t row_off = (size_t(hv) * size_t(dk) + size_t(dv)) * size_t(dk) + size_t(lane) * 4u;
    const float4 base = load_state4_int8_cs(state_in, row_off, hv, dv, p.HV, dk);

    for (uint t = 0u; t < w_lim; ++t) {
        const int par = tree.parent[t];
        float sx, sy, sz, sw;
        if (par < 0) {
            sx = base.x; sy = base.y; sz = base.z; sw = base.w;
        } else {
            const size_t po = size_t(par) * 128u;
            sx = my[po + 0u]; sy = my[po + 1u]; sz = my[po + 2u]; sw = my[po + 3u];
        }

        const float gt = g[size_t(t) * size_t(p.HV) + hv];
        const float bt = beta[size_t(t) * size_t(p.HV) + hv];
        const size_t qk_off = size_t(t) * size_t(k_stride) + size_t(hk) * size_t(dk) + size_t(lane) * 4u;
        const F4 qv = load_bf4(q + qk_off);
        const F4 kv = load_bf4(k + qk_off);

        sx *= gt; sy *= gt; sz *= gt; sw *= gt;
        const float kv_part = fmaf(sx, kv.x, fmaf(sy, kv.y, fmaf(sz, kv.z, sw * kv.w)));
        const float kv_mem = simd_sum(kv_part);
        const size_t v_idx = size_t(t) * size_t(v_stride) + size_t(hv) * size_t(dk) + dv;
        const float delta = (float(v[v_idx]) - kv_mem) * bt;
        sx = fmaf(kv.x, delta, sx);
        sy = fmaf(kv.y, delta, sy);
        sz = fmaf(kv.z, delta, sz);
        sw = fmaf(kv.w, delta, sw);
        const float y_part = fmaf(sx, qv.x, fmaf(sy, qv.y, fmaf(sz, qv.z, sw * qv.w)));
        const float y_val = simd_sum(y_part);
        if (lane == 0u) {
            y_out[v_idx] = bfloat(y_val);
        }
        const size_t co = size_t(t) * 128u;
        my[co + 0u] = sx; my[co + 1u] = sy; my[co + 2u] = sz; my[co + 3u] = sw;
    }
}

// 9d. Indexed-Row GDN State Replay (FP32, state-only update skipping `y_out` write!).
//     Grid: (32, D / 4, HV), Block: (32, 4, 1).
Q4_KERNEL gdn_gated_delta_replay_rows_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q,
    const bfloat* __restrict__ k,
    const bfloat* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ state_inout,
    const gdn_detail::GdnParams p,
    const gdn_detail::SpecTreeMetaW8 tree
) {
    using namespace gdn_detail;
    (void)q;
    if (!q4_in_grid(q4_threads_per_grid)) return;
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint dv0 = gid.y * NR;
    const uint hv = gid.z;
    if (dv0 >= p.D || hv >= p.HV) {
        return;
    }

    const uint hk = hv / (p.HV / p.HK);
    const uint dk = p.D;
    const uint k_stride = p.HK * dk;
    const uint v_stride = p.HV * dk;
    const uint n_acc = min(tree.accepted_len, 8u);

    const size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    float st[NR][4];
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
        const float4 sv = __ldcs(reinterpret_cast<const float4*>(state_inout + row_off));
        st[r][0] = sv.x; st[r][1] = sv.y; st[r][2] = sv.z; st[r][3] = sv.w;
    }

    for (uint step = 0u; step < n_acc; ++step) {
        const uint t = tree.accepted_rows[step];
        const float gt = g[size_t(t) * size_t(p.HV) + hv];
        const float bt = beta[size_t(t) * size_t(p.HV) + hv];
        const size_t qk_off = size_t(t) * size_t(k_stride) + size_t(hk) * size_t(dk) + lane * 4u;
        const F4 kv = load_bf4(k + qk_off);
        const size_t v_base = size_t(t) * size_t(v_stride) + size_t(hv) * size_t(dk) + dv0;

#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            st[r][0] *= gt; st[r][1] *= gt; st[r][2] *= gt; st[r][3] *= gt;
            const float kv_part = fmaf(st[r][0], kv.x, fmaf(st[r][1], kv.y, fmaf(st[r][2], kv.z, st[r][3] * kv.w)));
            const float delta = (float(v[v_base + r]) - simd_sum(kv_part)) * bt;
            st[r][0] = fmaf(kv.x, delta, st[r][0]);
            st[r][1] = fmaf(kv.y, delta, st[r][1]);
            st[r][2] = fmaf(kv.z, delta, st[r][2]);
            st[r][3] = fmaf(kv.w, delta, st[r][3]);
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
        __stcs(reinterpret_cast<float4*>(state_inout + row_off),
               make_float4(st[r][0], st[r][1], st[r][2], st[r][3]));
    }
}

// 9e. Indexed-Row GDN State Replay (INT8, state-only update!).
Q4_KERNEL gdn_gated_delta_replay_rows_int8_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q,
    const bfloat* __restrict__ k,
    const bfloat* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    uchar* __restrict__ state_inout,
    const gdn_detail::GdnParams p,
    const gdn_detail::SpecTreeMetaW8 tree
) {
    using namespace gdn_detail;
    (void)q;
    if (!q4_in_grid(q4_threads_per_grid)) return;
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint dv0 = gid.y * NR;
    const uint hv = gid.z;
    if (dv0 >= p.D || hv >= p.HV) {
        return;
    }

    const uint hk = hv / (p.HV / p.HK);
    const uint dk = p.D;
    const uint k_stride = p.HK * dk;
    const uint v_stride = p.HV * dk;
    const uint n_acc = min(tree.accepted_len, 8u);

    const size_t st_head_base = size_t(hv) * size_t(dk) * size_t(dk);
    float st[NR][4];
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
        const float4 sv = load_state4_int8_cs(state_inout, row_off, hv, dv0 + r, p.HV, dk);
        st[r][0] = sv.x; st[r][1] = sv.y; st[r][2] = sv.z; st[r][3] = sv.w;
    }

    for (uint step = 0u; step < n_acc; ++step) {
        const uint t = tree.accepted_rows[step];
        const float gt = g[size_t(t) * size_t(p.HV) + hv];
        const float bt = beta[size_t(t) * size_t(p.HV) + hv];
        const size_t qk_off = size_t(t) * size_t(k_stride) + size_t(hk) * size_t(dk) + lane * 4u;
        const F4 kv = load_bf4(k + qk_off);
        const size_t v_base = size_t(t) * size_t(v_stride) + size_t(hv) * size_t(dk) + dv0;

#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            st[r][0] *= gt; st[r][1] *= gt; st[r][2] *= gt; st[r][3] *= gt;
            const float kv_part = fmaf(st[r][0], kv.x, fmaf(st[r][1], kv.y, fmaf(st[r][2], kv.z, st[r][3] * kv.w)));
            const float delta = (float(v[v_base + r]) - simd_sum(kv_part)) * bt;
            st[r][0] = fmaf(kv.x, delta, st[r][0]);
            st[r][1] = fmaf(kv.y, delta, st[r][1]);
            st[r][2] = fmaf(kv.z, delta, st[r][2]);
            st[r][3] = fmaf(kv.w, delta, st[r][3]);
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const size_t row_off = st_head_base + size_t(dv0 + r) * size_t(dk) + lane * 4u;
        store_state4_int8_cs(state_inout, row_off, hv, dv0 + r, p.HV, dk, lane,
                             st[r][0], st[r][1], st[r][2], st[r][3]);
    }
}
