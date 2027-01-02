// CUDA port of crates/metal-runtime/shaders/hc_ops.metal: quantized embedding tile,
// Hyper-Connections (HC) norm / mix / inject kernels, SwiGLU split-last, and the fused S=1..4
// HC up-projection + post-mix kernels. Algorithms, work decomposition and reduction order mirror
// the Metal kernels; launch geometry is identical (see crates/metal-runtime/src/ops.rs).
#include "common.cuh"

namespace hc_detail {

struct EmbedParams {
    uint S;
    uint D;
    uint HC;
    uint bits;  // 0 = dense bf16, 4/6/8 = affine quantized
    uint G;
};

struct HcNormParams {
    uint S;
    uint HC;
    uint D;
    float eps;
};

struct HcMixParams {
    uint S;
    uint HC;
    uint D;
    uint lowrank;
    uint down_dim;
    uint emit_inject;
};

struct HcUpFusedParams {
    uint HC;
    uint D;
    uint lowrank;
    uint down_dim;
    uint G;
    uint emit_inject;
};

struct HcInjectNormDownParams {
    uint S;
    uint HC;
    uint D;
    uint N;
    uint lowrank;
    uint G;
    uint has_inject;
    uint emit_inject;
    float eps;
};

struct HcUpTcParams {
    uint S;
    uint HC;
    uint D;
    uint lowrank;
    uint down_dim;
    uint G;
    uint emit_inject;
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

__device__ __forceinline__ void store_bf4(bfloat* p, const F4 v) {
    uint2 u;
    u.x = static_cast<uint>(q4_f32_to_bf16(v.x)) | (static_cast<uint>(q4_f32_to_bf16(v.y)) << 16);
    u.y = static_cast<uint>(q4_f32_to_bf16(v.z)) | (static_cast<uint>(q4_f32_to_bf16(v.w)) << 16);
    *reinterpret_cast<uint2*>(p) = u;
}

// Rounds through bf16 storage, like Metal's bfloat4 -> float4 round trip.
__device__ __forceinline__ float round_bf16(float x) { return q4_bf16_to_f32(q4_f32_to_bf16(x)); }

__device__ __forceinline__ float sum_sq4(const F4 v, float acc) {
    return fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, acc))));
}

// Metal ctz: count of trailing zero bits, 32 for zero.
__device__ __forceinline__ uint ctz(uint x) { return x == 0u ? 32u : static_cast<uint>(__ffs(static_cast<int>(x)) - 1); }

// Block-wide (256 threads, 8 warps) reduction of sum of squares into inv_rms, exactly the Metal
// two-level simd_sum structure. Every thread of the block must call it.
__device__ __forceinline__ float block256_inv_rms(float sq, float d, float eps) {
    __shared__ float sg_sums[8];
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const float sg_sq = simd_sum(sq);
    if (lane == 0) sg_sums[sg_id] = sg_sq;
    threadgroup_barrier_all();
    if (sg_id == 0) {
        const float tot = simd_sum((lane < 8) ? sg_sums[lane] : 0.0f);
        if (lane == 0) sg_sums[0] = rsqrtf(tot / d + eps);
    }
    threadgroup_barrier_all();
    return sg_sums[0];
}

// Fused scale_silu + up_proj + post_mix + inject for M = 1..4 tokens.
//
// Launch geometry (shared launcher): one warp per output column d = sg_id across all HC streams
// (HC_UP_COLS = 1), 4 warps per block, the grid padded to whole blocks. The block first stages
// x = silu(down * inv_hc) for its M tokens in shared memory (256 floats/token for lowrank <= 256,
// falling back to on-the-fly computation above HC_STAGE_MAX). Each warp splits into SG = 32 / LPR
// sub-groups covering K = lowrank = 256 in one q4q pass; the SG sub-groups split the HC streams
// (2 streams per half-warp for 8/6-bit, 1 stream per quarter-warp for 4-bit), halving register
// pressure and doubling active warps per SM vs NR = 2.
struct XScaledSilu {
    const bfloat* p;
    float inv_hc;
    __device__ __forceinline__ float load8(uint k, float (&x)[8]) const {
        q4q::XBf16{p}.load8(k, x);
        float sum = 0.0f;
#pragma unroll
        for (uint i = 0; i < 8; ++i) {
            const float v = x[i] * inv_hc;
            x[i] = v / (1.0f + expf(-v));
            sum += x[i];
        }
        return sum;
    }
};

constexpr uint HC_STAGE_MAX = 256;

template <int BITS> struct HcGeom1 {
    static constexpr uint CW = q4q::DefaultCw<BITS>::value;
    static constexpr uint LPR = (256u / CW) < 32u ? (256u / CW) : 32u;
    static constexpr uint SG = 32u / LPR;
    static constexpr uint HC_PER_SUB = (4u + SG - 1u) / SG;
    static constexpr uint HC_STEP = SG * HC_PER_SUB;
};

template <int BITS, uint M, class X>
__device__ __forceinline__ void hc_mix_col1(const X (&xs)[M], const bfloat* __restrict__ normed,
                                            const uchar* __restrict__ up_w, const bfloat* __restrict__ up_s,
                                            const bfloat* __restrict__ up_b, const HcUpFusedParams& p, uint col,
                                            uint sub, uint sl, float (&mix)[M]) {
    using G = HcGeom1<BITS>;
    const uint K = p.lowrank;
    const uint g_shift = ctz(p.G);
    const size_t hc_d = size_t(p.HC) * size_t(p.D);
    for (uint c0 = 0; c0 < p.HC; c0 += G::HC_STEP) {
        q4q::Row rows[G::HC_PER_SUB];
        float nv[G::HC_PER_SUB][M];
        bool ok[G::HC_PER_SUB];
#pragma unroll
        for (uint i = 0; i < G::HC_PER_SUB; ++i) {
            const uint cc_raw = c0 + sub * G::HC_PER_SUB + i;
            ok[i] = cc_raw < p.HC;
            const uint cc = ok[i] ? cc_raw : (p.HC - 1u);
            const size_t ridx = size_t(cc) * size_t(p.D) + col;
            rows[i] = q4q::row_of<BITS>(up_w, up_s, up_b, ridx, K, g_shift);
#pragma unroll
            for (uint m = 0; m < M; ++m) {
                nv[i][m] = q4q::ldg_bf16(normed + size_t(m) * hc_d + ridx);
            }
        }
        float acc[G::HC_PER_SUB][M];
#pragma unroll
        for (uint i = 0; i < G::HC_PER_SUB; ++i) {
#pragma unroll
            for (uint m = 0; m < M; ++m) acc[i][m] = 0.0f;
        }
        q4q::rows_dot_multi<BITS, G::CW, G::HC_PER_SUB, M, 1, G::LPR>(rows, xs, K, g_shift, sl, acc);
#pragma unroll
        for (uint i = 0; i < G::HC_PER_SUB; ++i) {
#pragma unroll
            for (uint m = 0; m < M; ++m) {
                const float up_val = q4q::subgroup_sum<G::LPR>(acc[i][m]);
                if (ok[i]) {
                    const float sig = 1.0f / (1.0f + expf(-up_val));
                    mix[m] = fmaf(sig, nv[i][m], mix[m]);
                }
            }
        }
    }
}

template <int BITS, uint M>
__device__ __forceinline__ void hc_up_post_mix_impl(const bfloat* __restrict__ down, const bfloat* __restrict__ normed,
                                                    const uchar* __restrict__ up_w, const bfloat* __restrict__ up_s,
                                                    const bfloat* __restrict__ up_b, bfloat* __restrict__ mixed_out,
                                                    bfloat* __restrict__ inject_out, const HcUpFusedParams& p,
                                                    uint lane, uint sg_id) {
    using G = HcGeom1<BITS>;
    __shared__ __align__(16) float x_stage[M * HC_STAGE_MAX];

    const float inv_hc = 1.0f / float(p.HC);
    const uint K = p.lowrank;
    const bool staged = K <= HC_STAGE_MAX;
    if (staged) {
        const uint threads = blockDim.x * blockDim.y * blockDim.z;
        for (uint i = thread_index_in_threadgroup(); i < M * K; i += threads) {
            const uint m = i / K;
            const float v = float(down[size_t(m) * size_t(p.down_dim) + (i - m * K)]) * inv_hc;
            x_stage[i] = v / (1.0f + expf(-v));
        }
        threadgroup_barrier_all();
    }

    const uint col = sg_id;
    // Warp-uniform: every lane shares sg_id, so the warp collectives below stay convergent.
    if (col >= p.D) return;

    if (sg_id == 0 && p.emit_inject != 0 && lane < p.HC) {
#pragma unroll
        for (uint m = 0; m < M; ++m) {
            const float dv = float(down[size_t(m) * size_t(p.down_dim) + p.lowrank + lane]) * inv_hc;
            inject_out[size_t(m) * size_t(p.HC) + lane] = bfloat(2.0f / (1.0f + expf(-dv)));
        }
    }

    const uint sub = lane / G::LPR;
    const uint sl = lane % G::LPR;
    float mix[M];
#pragma unroll
    for (uint m = 0; m < M; ++m) mix[m] = 0.0f;

    if (staged) {
        q4q::XF32 xs[M];
#pragma unroll
        for (uint m = 0; m < M; ++m) xs[m] = q4q::XF32{x_stage + m * K};
        hc_mix_col1<BITS, M>(xs, normed, up_w, up_s, up_b, p, col, sub, sl, mix);
    } else {
        XScaledSilu xs[M];
#pragma unroll
        for (uint m = 0; m < M; ++m) xs[m] = XScaledSilu{down + size_t(m) * size_t(p.down_dim), inv_hc};
        hc_mix_col1<BITS, M>(xs, normed, up_w, up_s, up_b, p, col, sub, sl, mix);
    }

    // Reduce mix[m] across the SG sub-groups (all lanes in a sub-group hold the same mix[m]).
#pragma unroll
    for (uint m = 0; m < M; ++m) {
        float tot = mix[m];
#pragma unroll
        for (uint o = 16u; o >= G::LPR; o >>= 1) {
            tot += __shfl_xor_sync(Q4_FULL_MASK, tot, static_cast<int>(o));
        }
        if (lane == 0) {
            mixed_out[size_t(m) * size_t(p.D) + col] = bfloat(tot * inv_hc);
        }
    }
}

// Fast HC up-projection + post-mix when hc_inject_norm_down already precomputed
// w_silu[M, lowrank] (f32) and inject_out[M, HC]: ZERO shared memory, ZERO barriers, ZERO
// redundant expf across the 512 blocks.
template <int BITS, uint M>
__device__ __forceinline__ void hc_up_post_mix_presilu_impl(
    const float* __restrict__ w_silu, const bfloat* __restrict__ normed, const uchar* __restrict__ up_w,
    const bfloat* __restrict__ up_s, const bfloat* __restrict__ up_b, bfloat* __restrict__ mixed_out,
    const HcUpFusedParams& p, uint lane, uint sg_id) {
    using G = HcGeom1<BITS>;
    const uint col = sg_id;
    if (col >= p.D) return;

    const float inv_hc = 1.0f / float(p.HC);
    const uint K = p.lowrank;
    const uint sub = lane / G::LPR;
    const uint sl = lane % G::LPR;
    float mix[M];
#pragma unroll
    for (uint m = 0; m < M; ++m) mix[m] = 0.0f;

    q4q::XF32Ldg xs[M];
#pragma unroll
    for (uint m = 0; m < M; ++m) xs[m] = q4q::XF32Ldg{w_silu + size_t(m) * size_t(K)};
    hc_mix_col1<BITS, M>(xs, normed, up_w, up_s, up_b, p, col, sub, sl, mix);

#pragma unroll
    for (uint m = 0; m < M; ++m) {
        float tot = mix[m];
#pragma unroll
        for (uint o = 16u; o >= G::LPR; o >>= 1) {
            tot += __shfl_xor_sync(Q4_FULL_MASK, tot, static_cast<int>(o));
        }
        if (lane == 0) {
            mixed_out[size_t(m) * size_t(p.D) + col] = bfloat(tot * inv_hc);
        }
    }
}

// Fused HC [optional inject into h_out] + grouped RMSNorm -> normed_out + down_proj [N, HC * D]
// + pre-SiLU w_silu_out[S, lowrank] (f32) + optional inject_out[S, HC].
//
// Zero-SMEM register-direct design:
// - Grid (threadgroups): (ceil(N / 3), S, 1) = 87 blocks for N = 260 (1 single wave on A100's
//   108 SMs, zero tail wave!), block (32, 8, 1) = 8 warps.
// - Warp w owns stream c = w >> 1, half (w & 1) of [0..D), which is IDENTICAL to its Pass-3 split-K
//   slice k0 = w * (D / 2) .. (w + 1) * (D / 2)! Each lane therefore keeps its 32 elements in 4 uint4
//   registers across the 32-byte s_sq barrier — ZERO s_normed[8192] shared memory (16 KB -> 96 B!)
//   and ZERO second barrier!
// - Pass 2+3 issues all down_proj weight loads UP FRONT before normalizing u_regs and writing
//   normed_out (on block 0), hiding DRAM weight latency behind RMSNorm ALU.
template <int BITS, bool PREV_IS_F32 = false>
__device__ __forceinline__ void hc_inject_norm_down_impl(
    const bfloat* __restrict__ h_in, bfloat* __restrict__ h_out, const void* __restrict__ prev_x_raw,
    const bfloat* __restrict__ inject, const bfloat* __restrict__ w_norm, bfloat* __restrict__ normed_out,
    const uchar* __restrict__ down_w, const bfloat* __restrict__ down_s, const bfloat* __restrict__ down_b,
    float* __restrict__ w_silu_out, bfloat* __restrict__ inject_out, const HcInjectNormDownParams& p,
    uint3 tgid) {
    constexpr uint NR = 3;
    constexpr uint CW = q4q::DefaultCw<BITS>::value;  // 16 (8/6b), 32 (4b)
    constexpr uint Q_PER_CHUNK = CW / 8u;             // 2 (8/6b), 4 (4b)
    constexpr uint STEP = 32u * CW;                   // 512 (8/6b), 1024 (4b)
    constexpr uint MAX_STEPS = 1024u / STEP;          // 2 (8/6b), 1 (4b)
    __shared__ float s_sq[8];
    __shared__ float s_partial[NR][8];

    const uint row0 = tgid.x * NR;
    const uint s = tgid.y;
    if (row0 >= p.N || s >= p.S) return;

    const uint lane = thread_index_in_simdgroup();
    const uint warp = simdgroup_index_in_threadgroup();
    // Two warps per HC stream (p.HC == 4, p.D <= 2048, p.D % 256 == 0, validated by launcher).
    const uint c = warp >> 1;
    const uint half_c = warp & 1u;
    const uint k_len = p.D >> 1;  // <= 1024
    const uint K = p.HC * p.D;
    const uint k0 = warp * k_len;  // == c * D + half_c * (D / 2)
    const uint g_shift = ctz(p.G);
    const bool write_global = (tgid.x == 0u);

    const size_t h_base = (size_t(s) * size_t(p.HC) + size_t(c)) * size_t(p.D) + size_t(half_c) * size_t(k_len);
    const size_t x_base = size_t(s) * size_t(p.D) + size_t(half_c) * size_t(k_len);
    const size_t w_base = size_t(c) * size_t(p.D) + size_t(half_c) * size_t(k_len);
    const float inj = (p.has_inject != 0u) ? float(inject[size_t(s) * size_t(p.HC) + size_t(c)]) : 0.0f;

    const bfloat* h_row = h_in + h_base;
    bfloat* ho_row = h_out + h_base;
    const bfloat* x_bf16_row = reinterpret_cast<const bfloat*>(prev_x_raw) + x_base;
    const float* x_f32_row = reinterpret_cast<const float*>(prev_x_raw) + x_base;
    const bfloat* w_row = w_norm + w_base;
    bfloat* n_row = normed_out + h_base;

    // Pass 1: load h_in (and prev_x if injecting) for this lane's exact Pass-3 chunks, keeping
    // rounded u in 4 uint4 registers.
    uint4 u_regs[MAX_STEPS][Q_PER_CHUNK];
    float sq = 0.0f;
#pragma unroll
    for (uint t = 0; t < MAX_STEPS; ++t) {
        const uint k_rel = t * STEP + lane * CW;
        if (k_rel < k_len) {
#pragma unroll
            for (uint q = 0; q < Q_PER_CHUNK; ++q) {
                const uint off = k_rel + q * 8u;
                const uint4 hq = __ldg(reinterpret_cast<const uint4*>(h_row + off));
                uint4 uq = hq;
                if (p.has_inject != 0u) {
                    const uint hw[4] = {hq.x, hq.y, hq.z, hq.w};
                    uint uw[4];
                    if constexpr (PREV_IS_F32) {
                        const float4 xf0 = __ldg(reinterpret_cast<const float4*>(x_f32_row + off));
                        const float4 xf1 = __ldg(reinterpret_cast<const float4*>(x_f32_row + off + 4u));
                        const float xv[8] = {xf0.x, xf0.y, xf0.z, xf0.w, xf1.x, xf1.y, xf1.z, xf1.w};
#pragma unroll
                        for (uint j = 0; j < 4; ++j) {
                            const float h0 = __uint_as_float(hw[j] << 16);
                            const float h1 = __uint_as_float(hw[j] & 0xffff0000u);
                            const float x0 = round_bf16(xv[2u * j]);
                            const float x1 = round_bf16(xv[2u * j + 1u]);
                            const ushort b0 = q4_f32_to_bf16(fmaf(inj, x0, h0));
                            const ushort b1 = q4_f32_to_bf16(fmaf(inj, x1, h1));
                            uw[j] = static_cast<uint>(b0) | (static_cast<uint>(b1) << 16);
                            const float u0 = q4_bf16_to_f32(b0);
                            const float u1 = q4_bf16_to_f32(b1);
                            sq = fmaf(u0, u0, fmaf(u1, u1, sq));
                        }
                    } else {
                        const uint4 xq = __ldg(reinterpret_cast<const uint4*>(x_bf16_row + off));
                        const uint xw[4] = {xq.x, xq.y, xq.z, xq.w};
#pragma unroll
                        for (uint j = 0; j < 4; ++j) {
                            const float h0 = __uint_as_float(hw[j] << 16);
                            const float h1 = __uint_as_float(hw[j] & 0xffff0000u);
                            const float x0 = __uint_as_float(xw[j] << 16);
                            const float x1 = __uint_as_float(xw[j] & 0xffff0000u);
                            const ushort b0 = q4_f32_to_bf16(fmaf(inj, x0, h0));
                            const ushort b1 = q4_f32_to_bf16(fmaf(inj, x1, h1));
                            uw[j] = static_cast<uint>(b0) | (static_cast<uint>(b1) << 16);
                            const float u0 = q4_bf16_to_f32(b0);
                            const float u1 = q4_bf16_to_f32(b1);
                            sq = fmaf(u0, u0, fmaf(u1, u1, sq));
                        }
                    }
                    uq = make_uint4(uw[0], uw[1], uw[2], uw[3]);
                    if (write_global) {
                        *reinterpret_cast<uint4*>(ho_row + off) = uq;
                    }
                } else {
                    const uint hw[4] = {hq.x, hq.y, hq.z, hq.w};
#pragma unroll
                    for (uint j = 0; j < 4; ++j) {
                        const float u0 = __uint_as_float(hw[j] << 16);
                        const float u1 = __uint_as_float(hw[j] & 0xffff0000u);
                        sq = fmaf(u0, u0, fmaf(u1, u1, sq));
                    }
                }
                u_regs[t][q] = uq;
            }
        }
    }

    const float w_sq = simd_sum(sq);
    if (lane == 0) s_sq[warp] = w_sq;
    threadgroup_barrier_all();

    const float inv_rms = rsqrtf((s_sq[2u * c] + s_sq[2u * c + 1u]) / float(p.D) + p.eps);

    // Pass 2 + 3 fused: issue all down_proj weight loads up front to hide DRAM latency behind
    // RMSNorm ALU, then normalize u_regs directly in registers and dot against raw weights!
    q4q::Row rows[NR];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const uint gr = min(row0 + r, p.N - 1u);
        rows[r] = q4q::row_of<BITS>(down_w, down_s, down_b, gr, K, g_shift);
        rows[r].w += (size_t(k0) * BITS) >> 3;
        rows[r].s += k0 >> g_shift;
        rows[r].b += k0 >> g_shift;
    }

    q4q::Raw raw[MAX_STEPS][NR];
    float sc[MAX_STEPS][NR];
    float bi[MAX_STEPS][NR];
#pragma unroll
    for (uint t = 0; t < MAX_STEPS; ++t) {
        const uint k_rel = t * STEP + lane * CW;
        const bool valid = k_rel < k_len;
        const uint kk = valid ? k_rel : 0u;
        const uint g = kk >> g_shift;
        const size_t byte = (size_t(kk) * BITS) >> 3;
#pragma unroll
        for (uint r = 0; r < NR; ++r) {
            raw[t][r] = q4q::load_raw<BITS, CW>(rows[r].w + byte);
            sc[t][r] = q4q::ldg_bf16(rows[r].s + g);
            bi[t][r] = q4q::ldg_bf16(rows[r].b + g);
        }
    }

    float acc[NR] = {0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint t = 0; t < MAX_STEPS; ++t) {
        const uint k_rel = t * STEP + lane * CW;
        if (k_rel < k_len) {
            float dot[NR] = {0.0f, 0.0f, 0.0f};
            float xsum = 0.0f;
#pragma unroll
            for (uint q = 0; q < Q_PER_CHUNK; ++q) {
                const uint off = k_rel + q * 8u;
                const uint4 uq = u_regs[t][q];
                const uint4 wq = __ldg(reinterpret_cast<const uint4*>(w_row + off));
                const uint uw[4] = {uq.x, uq.y, uq.z, uq.w};
                const uint ww[4] = {wq.x, wq.y, wq.z, wq.w};
                uint nw[4];
                float xv[8];
#pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const float u0 = __uint_as_float(uw[j] << 16);
                    const float u1 = __uint_as_float(uw[j] & 0xffff0000u);
                    const float w0 = __uint_as_float(ww[j] << 16);
                    const float w1 = __uint_as_float(ww[j] & 0xffff0000u);
                    const ushort b0 = q4_f32_to_bf16(u0 * inv_rms * w0);
                    const ushort b1 = q4_f32_to_bf16(u1 * inv_rms * w1);
                    nw[j] = static_cast<uint>(b0) | (static_cast<uint>(b1) << 16);
                    xv[2 * j] = q4_bf16_to_f32(b0);
                    xv[2 * j + 1] = q4_bf16_to_f32(b1);
                    xsum += xv[2 * j] + xv[2 * j + 1];
                }
                if (write_global) {
                    *reinterpret_cast<uint4*>(n_row + off) = make_uint4(nw[0], nw[1], nw[2], nw[3]);
                }
#pragma unroll
                for (uint r = 0; r < NR; ++r) {
                    dot[r] += q4q::dot8_raw<BITS>(raw[t][r], q, xv);
                }
            }
#pragma unroll
            for (uint r = 0; r < NR; ++r) {
                acc[r] += fmaf(dot[r], sc[t][r], xsum * bi[t][r]);
            }
        }
    }

#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        const float w_dot = q4q::subgroup_sum<32>(acc[r]);
        if (lane == 0) s_partial[r][warp] = w_dot;
    }
    threadgroup_barrier_all();

    if (warp == 0) {
        const float inv_hc = 1.0f / float(p.HC);
#pragma unroll
        for (uint r = 0; r < NR; ++r) {
            const float tot = simd_sum((lane < 8u) ? s_partial[r][lane] : 0.0f);
            const uint gr = row0 + r;
            if (lane == 0 && gr < p.N) {
                // Match bf16 round-trip of down_out before scaling/activation for exact parity.
                const float v = float(bfloat(tot)) * inv_hc;
                if (gr < p.lowrank) {
                    w_silu_out[size_t(s) * size_t(p.lowrank) + gr] = v / (1.0f + expf(-v));
                } else if (p.emit_inject != 0u && (gr - p.lowrank) < p.HC) {
                    inject_out[size_t(s) * size_t(p.HC) + (gr - p.lowrank)] = bfloat(2.0f / (1.0f + expf(-v)));
                }
            }
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint hc_swizzle_c4(uint r, uint c4) {
    return (r << 2) | (c4 ^ ((r >> 1) & 3u));
}

template <int BITS>
__device__ __forceinline__ void hc_dequant_16_bf16_u4x2(
    const uchar* w_row,
    uint k_idx,
    float sc,
    float bi,
    uint4& out0,
    uint4& out1
) {
    if constexpr (BITS == 8) {
        const uint4 pk = __ldg(reinterpret_cast<const uint4*>(w_row + k_idx));
        out0 = make_uint4(
            q4_f32x2_to_bf16x2(fmaf(float(pk.x & 0xffu), sc, bi), fmaf(float((pk.x >> 8) & 0xffu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((pk.x >> 16) & 0xffu), sc, bi), fmaf(float(pk.x >> 24), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float(pk.y & 0xffu), sc, bi), fmaf(float((pk.y >> 8) & 0xffu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((pk.y >> 16) & 0xffu), sc, bi), fmaf(float(pk.y >> 24), sc, bi))
        );
        out1 = make_uint4(
            q4_f32x2_to_bf16x2(fmaf(float(pk.z & 0xffu), sc, bi), fmaf(float((pk.z >> 8) & 0xffu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((pk.z >> 16) & 0xffu), sc, bi), fmaf(float(pk.z >> 24), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float(pk.w & 0xffu), sc, bi), fmaf(float((pk.w >> 8) & 0xffu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((pk.w >> 16) & 0xffu), sc, bi), fmaf(float(pk.w >> 24), sc, bi))
        );
    } else if constexpr (BITS == 4) {
        const uint2 pk = __ldg(reinterpret_cast<const uint2*>(w_row + (k_idx >> 1)));
        out0 = make_uint4(
            q4_f32x2_to_bf16x2(fmaf(float(pk.x & 0xfu), sc, bi), fmaf(float((pk.x >> 4) & 0xfu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((pk.x >> 8) & 0xfu), sc, bi), fmaf(float((pk.x >> 12) & 0xfu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((pk.x >> 16) & 0xfu), sc, bi), fmaf(float((pk.x >> 20) & 0xfu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((pk.x >> 24) & 0xfu), sc, bi), fmaf(float(pk.x >> 28), sc, bi))
        );
        out1 = make_uint4(
            q4_f32x2_to_bf16x2(fmaf(float(pk.y & 0xfu), sc, bi), fmaf(float((pk.y >> 4) & 0xfu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((pk.y >> 8) & 0xfu), sc, bi), fmaf(float((pk.y >> 12) & 0xfu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((pk.y >> 16) & 0xfu), sc, bi), fmaf(float((pk.y >> 20) & 0xfu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((pk.y >> 24) & 0xfu), sc, bi), fmaf(float(pk.y >> 28), sc, bi))
        );
    } else {
        const uint* pk = reinterpret_cast<const uint*>(w_row + (k_idx >> 2) * 3u);
        const uint w0 = __ldg(pk);
        const uint w1 = __ldg(pk + 1);
        const uint w2 = __ldg(pk + 2);
        out0 = make_uint4(
            q4_f32x2_to_bf16x2(fmaf(float(w0 & 0x3fu), sc, bi), fmaf(float((w0 >> 6) & 0x3fu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((w0 >> 12) & 0x3fu), sc, bi), fmaf(float((w0 >> 18) & 0x3fu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((w0 >> 24) & 0x3fu), sc, bi),
                               fmaf(float(((w0 >> 30) | (w1 << 2)) & 0x3fu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((w1 >> 4) & 0x3fu), sc, bi), fmaf(float((w1 >> 10) & 0x3fu), sc, bi))
        );
        out1 = make_uint4(
            q4_f32x2_to_bf16x2(fmaf(float((w1 >> 16) & 0x3fu), sc, bi), fmaf(float((w1 >> 22) & 0x3fu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float(((w1 >> 28) | (w2 << 4)) & 0x3fu), sc, bi),
                               fmaf(float((w2 >> 2) & 0x3fu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((w2 >> 8) & 0x3fu), sc, bi), fmaf(float((w2 >> 14) & 0x3fu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((w2 >> 20) & 0x3fu), sc, bi), fmaf(float((w2 >> 26) & 0x3fu), sc, bi))
        );
    }
}

// Fused SM80+ BF16 Tensor Core `hc_scale_silu + hc.up + hc_post_mix + inject` for `S >= 5`,
// `HC == 4`, `lowrank <= 256` (`lowrank % 32 == 0`), `D % 16 == 0`.
// Eliminates 162 kernel launches, 162 GPU barriers, and 42 MB of `hc_up` DRAM traffic per step!
// Grid: (D / 16, ceil(S / 16), 1), Block: (32, 4, 1).
template <int BITS>
__device__ __forceinline__ void hc_up_post_mix_tc_impl(
    const bfloat* __restrict__ down,
    const bfloat* __restrict__ normed,
    const uchar* __restrict__ up_w,
    const bfloat* __restrict__ up_s,
    const bfloat* __restrict__ up_b,
    bfloat* __restrict__ mixed_out,
    bfloat* __restrict__ inject_out,
    const HcUpTcParams& p,
    uint3 tgid
) {
    __shared__ uint4 sA[8][16 * 4];  // 8 KiB: up to 8 k32-slices x 16 rows x 32 bf16
    __shared__ uint4 sB[4][16 * 4];  // 4 KiB: 4 warps (HC streams) x 16 cols x 32 bf16

    const uint d_block = tgid.x * 16u;
    const uint m_block = tgid.y * 16u;
    if (d_block >= p.D || m_block >= p.S) {
        return;
    }
    const uint m_rem = min(16u, p.S - m_block);
    const uint lane = thread_index_in_simdgroup();
    const uint sg_idx = simdgroup_index_in_threadgroup();  // 0..3 == HC stream c
    const uint tid = sg_idx * 32u + lane;
    const uint K = p.lowrank;
    const uint k_slices = K >> 5;  // 8 for lowrank=256
    const float inv_hc = 0.25f;    // HC == 4
    const uint g_shift = ctz(p.G);
    const uint n_groups = K >> g_shift;
    const size_t row_stride_bytes = (static_cast<size_t>(K) * static_cast<size_t>(BITS)) >> 3;

    // Emit inject_out[m, c] = 2 * sigmoid(down[m, lowrank + c] / 4) on block x == 0.
    if (tgid.x == 0u && p.emit_inject != 0u && tid < 64u) {
        const uint r = tid >> 2;
        const uint c = tid & 3u;
        if (r < m_rem) {
            const float dv = float(down[static_cast<size_t>(m_block + r) * p.down_dim + K + c]) * inv_hc;
            inject_out[static_cast<size_t>(m_block + r) * 4u + c] = bfloat(2.0f / (1.0f + expf(-dv)));
        }
    }

    // Cooperatively load + scale_silu `down[m_block..+16, 0..K)` into `sA`.
    // Note: `p.down_dim` can be 260 (8B aligned per row, not 16B), so read 2 x `uint2` (8B each).
    const uint a_row = tid >> 3;  // 0..15
    const uint a_c8 = tid & 7u;   // 0..7
    const uint a_ks_off = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;
    for (uint ks0 = 0u; ks0 < k_slices; ks0 += 2u) {
        const uint ks = ks0 + a_ks_off;
        if (ks < k_slices) {
            const uint gk = ks * 32u + (a_c4 << 3);
            if (a_row < m_rem && gk < K) {
                const uint2* dp =
                    reinterpret_cast<const uint2*>(down + static_cast<size_t>(m_block + a_row) * p.down_dim + gk);
                const uint2 u0 = __ldg(dp);
                const uint2 u1 = __ldg(dp + 1);
                auto silu_pair = [&](uint w) -> uint {
                    const float x0 = q4_bf16_to_f32(static_cast<ushort>(w & 0xffffu)) * inv_hc;
                    const float x1 = q4_bf16_to_f32(static_cast<ushort>(w >> 16)) * inv_hc;
                    return q4_f32x2_to_bf16x2(x0 / (1.0f + expf(-x0)), x1 / (1.0f + expf(-x1)));
                };
                sA[ks][hc_swizzle_c4(a_row, a_c4)] =
                    make_uint4(silu_pair(u0.x), silu_pair(u0.y), silu_pair(u1.x), silu_pair(u1.y));
            } else {
                sA[ks][hc_swizzle_c4(a_row, a_c4)] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    threadgroup_barrier_all();

    // Warp `c = sg_idx` owns HC stream `c` and `16` output columns `d_block..d_block+15`.
    // Zero CTA barriers inside the K-loop (each warp uses its own `sB[c]`).
    const uint b_row = lane >> 1;      // 0..15
    const uint b_half = lane & 1u;     // 0 or 1
    const uint b_c4_0 = b_half << 1;   // 0 or 2
    const uint b_c4_1 = b_c4_0 + 1u;   // 1 or 3
    const size_t w_row_idx = static_cast<size_t>(sg_idx) * static_cast<size_t>(p.D) + static_cast<size_t>(d_block + b_row);
    const uchar* b_wr = up_w + w_row_idx * row_stride_bytes;
    const bfloat* b_sr = up_s + w_row_idx * static_cast<size_t>(n_groups);
    const bfloat* b_br = up_b + w_row_idx * static_cast<size_t>(n_groups);

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c4_off = mat & 1u;

    float u[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    for (uint ks = 0u; ks < k_slices; ++ks) {
        const uint gk = ks * 32u + (b_half << 4);
        const uint g_idx = gk >> g_shift;
        const float sc = q4q::ldg_bf16(b_sr + g_idx);
        const float bi = q4q::ldg_bf16(b_br + g_idx);
        uint4 q0, q1;
        hc_dequant_16_bf16_u4x2<BITS>(b_wr, gk, sc, bi, q0, q1);
        sB[sg_idx][hc_swizzle_c4(b_row, b_c4_0)] = q0;
        sB[sg_idx][hc_swizzle_c4(b_row, b_c4_1)] = q1;
        __syncwarp();

        uint a0[4], a1[4], b0[4], b1[4];
        q4_ldmatrix_x4(a0, sA[ks] + hc_swizzle_c4(a_row_off, a_c4_off));
        q4_ldmatrix_x4(a1, sA[ks] + hc_swizzle_c4(a_row_off, 2u + a_c4_off));
        q4_ldmatrix_x4(b0, sB[sg_idx] + hc_swizzle_c4(b_row_off, b_c4_off));
        q4_ldmatrix_x4(b1, sB[sg_idx] + hc_swizzle_c4(b_row_off, 2u + b_c4_off));
        const uint b0_lo[2] = {b0[0], b0[1]};
        const uint b0_hi[2] = {b0[2], b0[3]};
        const uint b1_lo[2] = {b1[0], b1[1]};
        const uint b1_hi[2] = {b1[2], b1[3]};

        q4_mma_m16n8k16_bf16(u[0], a0, b0_lo, u[0]);
        q4_mma_m16n8k16_bf16(u[1], a0, b0_hi, u[1]);
        q4_mma_m16n8k16_bf16(u[0], a1, b1_lo, u[0]);
        q4_mma_m16n8k16_bf16(u[1], a1, b1_hi, u[1]);
        __syncwarp();
    }

    // All 4 warps done reading `sA`: reuse `sA` (8 KiB) as `float smem_mix[4][16 * 16]` (4 KiB).
    threadgroup_barrier_all();
    float* smem_mix = reinterpret_cast<float*>(sA);
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint r0 = gid;
    const uint r1 = gid + 8u;
    const uint warp_base = sg_idx * 256u;
    const size_t hc_d = 4u * static_cast<size_t>(p.D);
#pragma unroll
    for (uint ni = 0u; ni < 2u; ++ni) {
        const uint col = ni * 8u + tid4 * 2u;
        if (r0 < m_rem) {
            const uint np = __ldg(reinterpret_cast<const uint*>(
                normed + static_cast<size_t>(m_block + r0) * hc_d + static_cast<size_t>(sg_idx) * p.D + d_block + col));
            const float n0 = q4_bf16_to_f32(static_cast<ushort>(np & 0xffffu));
            const float n1 = q4_bf16_to_f32(static_cast<ushort>(np >> 16));
            smem_mix[warp_base + r0 * 16u + col] = q4_sigmoid(u[ni][0]) * n0;
            smem_mix[warp_base + r0 * 16u + col + 1u] = q4_sigmoid(u[ni][1]) * n1;
        }
        if (r1 < m_rem) {
            const uint np = __ldg(reinterpret_cast<const uint*>(
                normed + static_cast<size_t>(m_block + r1) * hc_d + static_cast<size_t>(sg_idx) * p.D + d_block + col));
            const float n0 = q4_bf16_to_f32(static_cast<ushort>(np & 0xffffu));
            const float n1 = q4_bf16_to_f32(static_cast<ushort>(np >> 16));
            smem_mix[warp_base + r1 * 16u + col] = q4_sigmoid(u[ni][2]) * n0;
            smem_mix[warp_base + r1 * 16u + col + 1u] = q4_sigmoid(u[ni][3]) * n1;
        }
    }
    threadgroup_barrier_all();

    // 128 threads reduce 16 rows x 16 cols (2 elements per thread -> 1 coalesced bf16x2 store).
    const uint idx = tid * 2u;
    const uint r = idx >> 4;
    const uint col = idx & 15u;
    if (r < m_rem) {
        const float v0 = ((smem_mix[idx] + smem_mix[256u + idx]) + (smem_mix[512u + idx] + smem_mix[768u + idx])) * inv_hc;
        const float v1 = ((smem_mix[idx + 1u] + smem_mix[256u + idx + 1u]) +
                          (smem_mix[512u + idx + 1u] + smem_mix[768u + idx + 1u])) *
                         inv_hc;
        *reinterpret_cast<uint*>(mixed_out + static_cast<size_t>(m_block + r) * p.D + d_block + col) =
            q4_f32x2_to_bf16x2(v0, v1);
    }
}
#endif

}  // namespace hc_detail

// 1. Quantized embedding lookup + HC tile ([S] -> [S, HC * D]).
//    dispatch_threads grid (D, S, 1), threadgroup (min(D, 256), 1, 1).
Q4_KERNEL embedding_affine_tile(Q4_GRID_PARAM, const int* __restrict__ token_ids, const uchar* __restrict__ w_q,
                                const bfloat* __restrict__ scales, const bfloat* __restrict__ biases,
                                bfloat* __restrict__ h_out, const hc_detail::EmbedParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint s = gid.y;
    if (d >= p.D || s >= p.S) return;

    const uint tok = uint(token_ids[s]);
    bfloat val;
    if (p.bits == 0) {
        const bfloat* wb = reinterpret_cast<const bfloat*>(w_q);
        val = wb[size_t(tok) * size_t(p.D) + d];
    } else {
        const size_t row_bytes = (size_t(p.D) * size_t(p.bits)) >> 3;
        const uchar* row = w_q + size_t(tok) * row_bytes;
        uint q = 0;
        if (p.bits == 8) {
            q = uint(row[d]);
        } else if (p.bits == 4) {
            const uchar bv = row[d >> 1];
            q = (d & 1) ? ((bv >> 4) & 0xFu) : (bv & 0xFu);
        } else {
            const uint grp = d >> 2;
            const uint rem = d & 3;
            const uchar* gp = row + grp * 3;
            const uint b0 = uint(gp[0]), b1 = uint(gp[1]), b2 = uint(gp[2]);
            if (rem == 0) q = b0 & 0x3Fu;
            else if (rem == 1) q = ((b0 >> 6) | (b1 << 2)) & 0x3Fu;
            else if (rem == 2) q = ((b1 >> 4) | (b2 << 4)) & 0x3Fu;
            else q = (b2 >> 2) & 0x3Fu;
        }
        const uint n_groups = p.D / p.G;
        const uint g_idx = d / p.G;
        const float sc = float(scales[size_t(tok) * size_t(n_groups) + g_idx]);
        const float bi = float(biases[size_t(tok) * size_t(n_groups) + g_idx]);
        val = bfloat(fmaf(float(q), sc, bi));
    }

    bfloat* dst = h_out + size_t(s) * size_t(p.HC * p.D);
    for (uint c = 0; c < p.HC; ++c) dst[c * p.D + d] = val;
}

// 2. HC grouped RMSNorm ([S, HC * D] -> [S, HC * D]), 256 threads per (s, c) stream.
//    Vectorized 128-bit uint4 fast path when D == 2048 (1 single 16B load + store per thread!).
//    dispatch_threadgroups (1, HC, S), threadgroup (256, 1, 1).
Q4_KERNEL hc_grouped_rms_norm_native(Q4_GRID_PARAM, const bfloat* __restrict__ h, const bfloat* __restrict__ w,
                                     bfloat* __restrict__ out, const hc_detail::HcNormParams p) {
    using namespace hc_detail;
    const uint tid = thread_index_in_threadgroup();
    const uint3 tgid = threadgroup_position_in_grid();
    const uint c = tgid.y;
    const uint s = tgid.z;
    // Block-uniform exit: the whole block leaves before any barrier.
    if (c >= p.HC || s >= p.S) return;

    const size_t base = (size_t(s) * size_t(p.HC) + size_t(c)) * size_t(p.D);
    const size_t w_base = size_t(c) * size_t(p.D);
    const bfloat* h_row = h + base;
    const bfloat* w_row = w + w_base;
    bfloat* out_row = out + base;

    if (p.D == 2048u) {
        const uint off = tid * 8u;
        const uint4 hq = __ldg(reinterpret_cast<const uint4*>(h_row + off));
        const uint4 wq = __ldg(reinterpret_cast<const uint4*>(w_row + off));
        const uint hw[4] = {hq.x, hq.y, hq.z, hq.w};
        const uint ww[4] = {wq.x, wq.y, wq.z, wq.w};
        float hf[8];
        float sq = 0.0f;
#pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float v0 = __uint_as_float(hw[j] << 16);
            const float v1 = __uint_as_float(hw[j] & 0xffff0000u);
            hf[2u * j] = v0;
            hf[2u * j + 1u] = v1;
            sq = fmaf(v0, v0, fmaf(v1, v1, sq));
        }
        const float inv_rms = block256_inv_rms(sq, 2048.0f, p.eps);
        uint ow[4];
#pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float w0 = __uint_as_float(ww[j] << 16);
            const float w1 = __uint_as_float(ww[j] & 0xffff0000u);
            const ushort b0 = q4_f32_to_bf16(hf[2u * j] * inv_rms * w0);
            const ushort b1 = q4_f32_to_bf16(hf[2u * j + 1u] * inv_rms * w1);
            ow[j] = static_cast<uint>(b0) | (static_cast<uint>(b1) << 16);
        }
        *reinterpret_cast<uint4*>(out_row + off) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        return;
    }

    const uint d4 = p.D >> 2;
    F4 regs[4];
    float sq = 0.0f;
    uint r = 0;
    for (uint i = tid; i < d4; i += 256) {
        const F4 v = load_bf4(h_row + 4 * i);
        if (r < 4) regs[r] = v;
        ++r;
        sq = sum_sq4(v, sq);
    }
    const float inv_rms = block256_inv_rms(sq, float(p.D), p.eps);

    r = 0;
    for (uint i = tid; i < d4; i += 256) {
        const F4 v = (r < 4) ? regs[r] : load_bf4(h_row + 4 * i);
        ++r;
        const F4 wv = load_bf4(w_row + 4 * i);
        store_bf4(out_row + 4 * i, F4{v.x * inv_rms * wv.x, v.y * inv_rms * wv.y, v.z * inv_rms * wv.z,
                                      v.w * inv_rms * wv.w});
    }
}

// 3. Fused HC deferred inject (h += inject * prev_x) + next grouped RMSNorm.
//    Vectorized 128-bit uint4 fast path when D == 2048 (1 load + 1 store per thread!).
//    dispatch_threadgroups (1, HC, S), threadgroup (256, 1, 1).
namespace hc_detail {
template <bool PREV_IS_F32>
__device__ __forceinline__ void hc_inject_and_norm_impl(
    bfloat* __restrict__ h,
    const void* __restrict__ prev_x,
    const bfloat* __restrict__ inject,
    const bfloat* __restrict__ w,
    bfloat* __restrict__ normed,
    const HcNormParams& p,
    uint3 tgid
) {
    const uint tid = thread_index_in_threadgroup();
    const uint c = tgid.y;
    const uint s = tgid.z;
    if (c >= p.HC || s >= p.S) return;

    const size_t h_base = (size_t(s) * size_t(p.HC) + size_t(c)) * size_t(p.D);
    const size_t x_base = size_t(s) * size_t(p.D);
    const size_t w_base = size_t(c) * size_t(p.D);
    const float inj = float(inject[size_t(s) * size_t(p.HC) + size_t(c)]);

    bfloat* h_row = h + h_base;
    const bfloat* w_row = w + w_base;
    bfloat* n_row = normed + h_base;

    if (p.D == 2048u) {
        const uint off = tid * 8u;
        float xv[8];
        if constexpr (PREV_IS_F32) {
            const float* xr = reinterpret_cast<const float*>(prev_x) + x_base + off;
            const float4 xf0 = __ldg(reinterpret_cast<const float4*>(xr));
            const float4 xf1 = __ldg(reinterpret_cast<const float4*>(xr + 4u));
            xv[0] = round_bf16(xf0.x); xv[1] = round_bf16(xf0.y);
            xv[2] = round_bf16(xf0.z); xv[3] = round_bf16(xf0.w);
            xv[4] = round_bf16(xf1.x); xv[5] = round_bf16(xf1.y);
            xv[6] = round_bf16(xf1.z); xv[7] = round_bf16(xf1.w);
        } else {
            const bfloat* xr = reinterpret_cast<const bfloat*>(prev_x) + x_base + off;
            const uint4 xq = __ldg(reinterpret_cast<const uint4*>(xr));
            const uint xw[4] = {xq.x, xq.y, xq.z, xq.w};
#pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                xv[2u * j] = __uint_as_float(xw[j] << 16);
                xv[2u * j + 1u] = __uint_as_float(xw[j] & 0xffff0000u);
            }
        }
        const uint4 hq = *reinterpret_cast<const uint4*>(h_row + off);
        const uint4 wq = __ldg(reinterpret_cast<const uint4*>(w_row + off));
        const uint hw[4] = {hq.x, hq.y, hq.z, hq.w};
        const uint ww[4] = {wq.x, wq.y, wq.z, wq.w};
        uint uw[4];
        float uf[8];
        float sq = 0.0f;
#pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float h0 = __uint_as_float(hw[j] << 16);
            const float h1 = __uint_as_float(hw[j] & 0xffff0000u);
            const ushort b0 = q4_f32_to_bf16(fmaf(inj, xv[2u * j], h0));
            const ushort b1 = q4_f32_to_bf16(fmaf(inj, xv[2u * j + 1u], h1));
            uw[j] = static_cast<uint>(b0) | (static_cast<uint>(b1) << 16);
            const float u0 = q4_bf16_to_f32(b0);
            const float u1 = q4_bf16_to_f32(b1);
            uf[2u * j] = u0;
            uf[2u * j + 1u] = u1;
            sq = fmaf(u0, u0, fmaf(u1, u1, sq));
        }
        *reinterpret_cast<uint4*>(h_row + off) = make_uint4(uw[0], uw[1], uw[2], uw[3]);
        const float inv_rms = block256_inv_rms(sq, 2048.0f, p.eps);
        uint nw[4];
#pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float w0 = __uint_as_float(ww[j] << 16);
            const float w1 = __uint_as_float(ww[j] & 0xffff0000u);
            const ushort b0 = q4_f32_to_bf16(uf[2u * j] * inv_rms * w0);
            const ushort b1 = q4_f32_to_bf16(uf[2u * j + 1u] * inv_rms * w1);
            nw[j] = static_cast<uint>(b0) | (static_cast<uint>(b1) << 16);
        }
        *reinterpret_cast<uint4*>(n_row + off) = make_uint4(nw[0], nw[1], nw[2], nw[3]);
        return;
    }

    const uint d4 = p.D >> 2;
    F4 regs[4];
    float sq = 0.0f;
    uint r = 0;
    for (uint i = tid; i < d4; i += 256) {
        F4 xv;
        if constexpr (PREV_IS_F32) {
            const float4 xf = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(prev_x) + x_base + 4 * i));
            xv = F4{round_bf16(xf.x), round_bf16(xf.y), round_bf16(xf.z), round_bf16(xf.w)};
        } else {
            xv = load_bf4(reinterpret_cast<const bfloat*>(prev_x) + x_base + 4 * i);
        }
        const F4 hv = load_bf4(h_row + 4 * i);
        const F4 u{fmaf(inj, xv.x, hv.x), fmaf(inj, xv.y, hv.y), fmaf(inj, xv.z, hv.z), fmaf(inj, xv.w, hv.w)};
        store_bf4(h_row + 4 * i, u);
        const F4 uf{round_bf16(u.x), round_bf16(u.y), round_bf16(u.z), round_bf16(u.w)};
        if (r < 4) regs[r] = uf;
        ++r;
        sq = sum_sq4(uf, sq);
    }
    const float inv_rms = block256_inv_rms(sq, float(p.D), p.eps);

    r = 0;
    for (uint i = tid; i < d4; i += 256) {
        const F4 uf = (r < 4) ? regs[r] : load_bf4(h_row + 4 * i);
        ++r;
        const F4 wv = load_bf4(w_row + 4 * i);
        store_bf4(n_row + 4 * i, F4{uf.x * inv_rms * wv.x, uf.y * inv_rms * wv.y, uf.z * inv_rms * wv.z,
                                    uf.w * inv_rms * wv.w});
    }
}
}  // namespace hc_detail

Q4_KERNEL hc_inject_and_norm_native(Q4_GRID_PARAM, bfloat* __restrict__ h, const bfloat* __restrict__ prev_x,
                                    const bfloat* __restrict__ inject, const bfloat* __restrict__ w,
                                    bfloat* __restrict__ normed, const hc_detail::HcNormParams p) {
    (void)q4_threads_per_grid;
    hc_detail::hc_inject_and_norm_impl<false>(h, prev_x, inject, w, normed, p, threadgroup_position_in_grid());
}

// 3b. Fused HC deferred inject from FP32 L2-hot MoE accumulator + next grouped RMSNorm.
Q4_KERNEL hc_inject_and_norm_f32_native(Q4_GRID_PARAM, bfloat* __restrict__ h, const float* __restrict__ prev_x,
                                        const bfloat* __restrict__ inject, const bfloat* __restrict__ w,
                                        bfloat* __restrict__ normed, const hc_detail::HcNormParams p) {
    (void)q4_threads_per_grid;
    hc_detail::hc_inject_and_norm_impl<true>(h, prev_x, inject, w, normed, p, threadgroup_position_in_grid());
}

// 6b. HC standalone in-place inject add from FP32 L2-hot MoE accumulator.
//     dispatch_threads grid (D, HC, S), threadgroup (min(D, 256), 1, 1).
Q4_KERNEL hc_inject_add_f32_native(Q4_GRID_PARAM, bfloat* __restrict__ h, const float* __restrict__ x,
                                   const bfloat* __restrict__ inject, const hc_detail::HcMixParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint c = gid.y;
    const uint s = gid.z;
    if (d >= p.D || c >= p.HC || s >= p.S) return;
    const size_t h_idx = (size_t(s) * size_t(p.HC) + size_t(c)) * size_t(p.D) + d;
    const float inj = float(inject[size_t(s) * size_t(p.HC) + c]);
    const float xv = hc_detail::round_bf16(x[size_t(s) * size_t(p.D) + d]);
    h[h_idx] = bfloat(fmaf(inj, xv, float(h[h_idx])));
}

// 4. HC scale + SiLU (down[S, down_dim] -> w[S, lowrank]).
//    dispatch_threads grid (lowrank, S, 1), threadgroup (min(lowrank, 256), 1, 1).
Q4_KERNEL hc_scale_silu_native(Q4_GRID_PARAM, const bfloat* __restrict__ down, bfloat* __restrict__ w_out,
                               const hc_detail::HcMixParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint col = gid.x;
    const uint s = gid.y;
    if (col >= p.lowrank || s >= p.S) return;
    const float inv_hc = 1.0f / float(p.HC);
    const float v = float(down[size_t(s) * size_t(p.down_dim) + col]) * inv_hc;
    w_out[size_t(s) * size_t(p.lowrank) + col] = bfloat(v / (1.0f + expf(-v)));
}

// 5. HC post-mix: mixed[s, d] = (1/HC) * sum_c sigmoid(up[s, c, d]) * normed[s, c, d], plus the
//    optional inject[s, c] = 2 * sigmoid(down[s, lowrank + c] / HC).
//    dispatch_threads grid (D, S, 1), threadgroup (min(D, 256), 1, 1).
Q4_KERNEL hc_post_mix_native(Q4_GRID_PARAM, const bfloat* __restrict__ up, const bfloat* __restrict__ normed,
                             const bfloat* __restrict__ down, bfloat* __restrict__ mixed,
                             bfloat* __restrict__ inject, const hc_detail::HcMixParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint s = gid.y;
    if (d >= p.D || s >= p.S) return;
    const float inv_hc = 1.0f / float(p.HC);
    const size_t base = size_t(s) * size_t(p.HC * p.D);
    float acc = 0.0f;
    for (uint c = 0; c < p.HC; ++c) {
        const size_t idx = base + size_t(c) * size_t(p.D) + d;
        const float u = float(up[idx]);
        const float sig = 1.0f / (1.0f + expf(-u));
        acc = fmaf(sig, float(normed[idx]), acc);
    }
    mixed[size_t(s) * size_t(p.D) + d] = bfloat(acc * inv_hc);

    if (p.emit_inject != 0 && d < p.HC) {
        const float dv = float(down[size_t(s) * size_t(p.down_dim) + p.lowrank + d]) * inv_hc;
        inject[size_t(s) * size_t(p.HC) + d] = bfloat(2.0f / (1.0f + expf(-dv)));
    }
}

// 6. HC standalone in-place inject add (h[s, c, d] += inject[s, c] * x[s, d]).
//    dispatch_threads grid (D, HC, S), threadgroup (min(D, 256), 1, 1).
Q4_KERNEL hc_inject_add_native(Q4_GRID_PARAM, bfloat* __restrict__ h, const bfloat* __restrict__ x,
                               const bfloat* __restrict__ inject, const hc_detail::HcMixParams p) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint c = gid.y;
    const uint s = gid.z;
    if (d >= p.D || c >= p.HC || s >= p.S) return;
    const size_t h_idx = (size_t(s) * size_t(p.HC) + size_t(c)) * size_t(p.D) + d;
    const float inj = float(inject[size_t(s) * size_t(p.HC) + c]);
    const float xv = float(x[size_t(s) * size_t(p.D) + d]);
    h[h_idx] = bfloat(fmaf(inj, xv, float(h[h_idx])));
}

// 8./9. Fused HC scale_silu + up_proj + post_mix + inject for S = 1 (qmv) and S = 2..4 (mM).
//    One output column per warp (must equal CUDA LaunchTuning rows.hc_up = [1; 4]).
#define HC_OPS_UP_FUSED_ARGS                                                                          \
    Q4_GRID_PARAM, const bfloat* __restrict__ down, const bfloat* __restrict__ normed,               \
        const uchar* __restrict__ up_w, const bfloat* __restrict__ up_s, const bfloat* __restrict__ up_b, \
        bfloat* __restrict__ mixed_out, bfloat* __restrict__ inject_out, const hc_detail::HcUpFusedParams p

#define HC_OPS_DEFINE_UP_FUSED(BITS)                                                                          \
    Q4_KERNEL hc_up_post_mix_qmv_##BITS##b(HC_OPS_UP_FUSED_ARGS) {                                           \
        hc_detail::hc_up_post_mix_impl<BITS, 1>(down, normed, up_w, up_s, up_b, mixed_out, inject_out, p,    \
                                                thread_index_in_simdgroup(), thread_position_in_grid().y);   \
    }                                                                                                         \
    Q4_KERNEL hc_up_post_mix_m2_##BITS##b(HC_OPS_UP_FUSED_ARGS) {                                            \
        hc_detail::hc_up_post_mix_impl<BITS, 2>(down, normed, up_w, up_s, up_b, mixed_out, inject_out, p,    \
                                                thread_index_in_simdgroup(), thread_position_in_grid().y);   \
    }                                                                                                         \
    Q4_KERNEL hc_up_post_mix_m3_##BITS##b(HC_OPS_UP_FUSED_ARGS) {                                            \
        hc_detail::hc_up_post_mix_impl<BITS, 3>(down, normed, up_w, up_s, up_b, mixed_out, inject_out, p,    \
                                                thread_index_in_simdgroup(), thread_position_in_grid().y);   \
    }                                                                                                         \
    Q4_KERNEL hc_up_post_mix_m4_##BITS##b(HC_OPS_UP_FUSED_ARGS) {                                            \
        hc_detail::hc_up_post_mix_impl<BITS, 4>(down, normed, up_w, up_s, up_b, mixed_out, inject_out, p,    \
                                                thread_index_in_simdgroup(), thread_position_in_grid().y);   \
    }

HC_OPS_DEFINE_UP_FUSED(8)
HC_OPS_DEFINE_UP_FUSED(6)
HC_OPS_DEFINE_UP_FUSED(4)

// 10. Fused HC [optional inject into h_out] + grouped RMSNorm + down_proj + pre-SiLU + inject_out.
//     dispatch_threadgroups (ceil(N / 3), S, 1), block (32, 8, 1).
#define HC_INJECT_NORM_DOWN_ARGS                                                                           \
    Q4_GRID_PARAM, const bfloat* __restrict__ h_in, bfloat* __restrict__ h_out,                            \
        const bfloat* __restrict__ prev_x, const bfloat* __restrict__ inject,                              \
        const bfloat* __restrict__ w_norm, bfloat* __restrict__ normed_out,                                \
        const uchar* __restrict__ down_w, const bfloat* __restrict__ down_s,                               \
        const bfloat* __restrict__ down_b, float* __restrict__ w_silu_out,                                 \
        bfloat* __restrict__ inject_out, const hc_detail::HcInjectNormDownParams p

#define HC_INJECT_NORM_F32_DOWN_ARGS                                                                       \
    Q4_GRID_PARAM, const bfloat* __restrict__ h_in, bfloat* __restrict__ h_out,                            \
        const float* __restrict__ prev_x, const bfloat* __restrict__ inject,                               \
        const bfloat* __restrict__ w_norm, bfloat* __restrict__ normed_out,                                \
        const uchar* __restrict__ down_w, const bfloat* __restrict__ down_s,                               \
        const bfloat* __restrict__ down_b, float* __restrict__ w_silu_out,                                 \
        bfloat* __restrict__ inject_out, const hc_detail::HcInjectNormDownParams p

#define HC_DEFINE_INJECT_NORM_DOWN(BITS)                                                                   \
    Q4_KERNEL hc_inject_norm_down_##BITS##b(HC_INJECT_NORM_DOWN_ARGS) {                                    \
        (void)q4_threads_per_grid;                                                                         \
        hc_detail::hc_inject_norm_down_impl<BITS, false>(h_in, h_out, prev_x, inject, w_norm, normed_out,  \
                                                         down_w, down_s, down_b, w_silu_out, inject_out,   \
                                                         p, threadgroup_position_in_grid());               \
    }                                                                                                      \
    Q4_KERNEL hc_inject_norm_f32_down_##BITS##b(HC_INJECT_NORM_F32_DOWN_ARGS) {                            \
        (void)q4_threads_per_grid;                                                                         \
        hc_detail::hc_inject_norm_down_impl<BITS, true>(h_in, h_out, prev_x, inject, w_norm, normed_out,   \
                                                        down_w, down_s, down_b, w_silu_out, inject_out, p, \
                                                        threadgroup_position_in_grid());                   \
    }

HC_DEFINE_INJECT_NORM_DOWN(8)
HC_DEFINE_INJECT_NORM_DOWN(6)
HC_DEFINE_INJECT_NORM_DOWN(4)

// 11. Pre-SiLU HC up_proj + post_mix for S = 1..4 (zero SMEM, zero barriers, zero prologue expf).
#define HC_UP_PRESILU_ARGS                                                                                 \
    Q4_GRID_PARAM, const float* __restrict__ w_silu, const bfloat* __restrict__ normed,                    \
        const uchar* __restrict__ up_w, const bfloat* __restrict__ up_s, const bfloat* __restrict__ up_b,  \
        bfloat* __restrict__ mixed_out, const hc_detail::HcUpFusedParams p

#define HC_DEFINE_UP_PRESILU(BITS)                                                                         \
    Q4_KERNEL hc_up_post_mix_presilu_m1_##BITS##b(HC_UP_PRESILU_ARGS) {                                    \
        hc_detail::hc_up_post_mix_presilu_impl<BITS, 1>(w_silu, normed, up_w, up_s, up_b, mixed_out, p,    \
                                                        thread_index_in_simdgroup(),                       \
                                                        thread_position_in_grid().y);                      \
    }                                                                                                      \
    Q4_KERNEL hc_up_post_mix_presilu_m2_##BITS##b(HC_UP_PRESILU_ARGS) {                                    \
        hc_detail::hc_up_post_mix_presilu_impl<BITS, 2>(w_silu, normed, up_w, up_s, up_b, mixed_out, p,    \
                                                        thread_index_in_simdgroup(),                       \
                                                        thread_position_in_grid().y);                      \
    }                                                                                                      \
    Q4_KERNEL hc_up_post_mix_presilu_m3_##BITS##b(HC_UP_PRESILU_ARGS) {                                    \
        hc_detail::hc_up_post_mix_presilu_impl<BITS, 3>(w_silu, normed, up_w, up_s, up_b, mixed_out, p,    \
                                                        thread_index_in_simdgroup(),                       \
                                                        thread_position_in_grid().y);                      \
    }                                                                                                      \
    Q4_KERNEL hc_up_post_mix_presilu_m4_##BITS##b(HC_UP_PRESILU_ARGS) {                                    \
        hc_detail::hc_up_post_mix_presilu_impl<BITS, 4>(w_silu, normed, up_w, up_s, up_b, mixed_out, p,    \
                                                        thread_index_in_simdgroup(),                       \
                                                        thread_position_in_grid().y);                      \
    }

HC_DEFINE_UP_PRESILU(8)
HC_DEFINE_UP_PRESILU(6)
HC_DEFINE_UP_PRESILU(4)

// 12. SM80+ fused BF16 Tensor Core HC scale_silu + up_proj + post_mix + inject for S >= 5.
#define HC_UP_TC_ARGS                                                                                      \
    Q4_GRID_PARAM, const bfloat* __restrict__ down, const bfloat* __restrict__ normed,                     \
        const uchar* __restrict__ up_w, const bfloat* __restrict__ up_s, const bfloat* __restrict__ up_b,  \
        bfloat* __restrict__ mixed_out, bfloat* __restrict__ inject_out, const hc_detail::HcUpTcParams p

#define HC_DEFINE_UP_TC(BITS)                                                                              \
    Q4_KERNEL_BOUNDS(128, 6) hc_up_post_mix_tc_##BITS##b(HC_UP_TC_ARGS) {                                  \
        (void)q4_threads_per_grid;                                                                         \
        /* Guarded inside for SM80+ Tensor Cores; launcher checks tuning.tc_cb_qmm. */                     \
        hc_detail::hc_up_post_mix_tc_impl<BITS>(down, normed, up_w, up_s, up_b, mixed_out, inject_out, p,  \
                                                threadgroup_position_in_grid());                           \
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
HC_DEFINE_UP_TC(8)
HC_DEFINE_UP_TC(6)
HC_DEFINE_UP_TC(4)
#else
Q4_KERNEL hc_up_post_mix_tc_8b(HC_UP_TC_ARGS) {
    (void)q4_threads_per_grid; (void)q4_block_offset; (void)down; (void)normed; (void)up_w; (void)up_s;
    (void)up_b; (void)mixed_out; (void)inject_out; (void)p;
}
Q4_KERNEL hc_up_post_mix_tc_6b(HC_UP_TC_ARGS) {
    (void)q4_threads_per_grid; (void)q4_block_offset; (void)down; (void)normed; (void)up_w; (void)up_s;
    (void)up_b; (void)mixed_out; (void)inject_out; (void)p;
}
Q4_KERNEL hc_up_post_mix_tc_4b(HC_UP_TC_ARGS) {
    (void)q4_threads_per_grid; (void)q4_block_offset; (void)down; (void)normed; (void)up_w; (void)up_s;
    (void)up_b; (void)mixed_out; (void)inject_out; (void)p;
}
#endif

#undef HC_DEFINE_UP_TC
#undef HC_UP_TC_ARGS
#undef HC_DEFINE_UP_PRESILU
#undef HC_UP_PRESILU_ARGS
#undef HC_DEFINE_INJECT_NORM_DOWN
#undef HC_INJECT_NORM_DOWN_ARGS
#undef HC_OPS_DEFINE_UP_FUSED
#undef HC_OPS_UP_FUSED_ARGS
