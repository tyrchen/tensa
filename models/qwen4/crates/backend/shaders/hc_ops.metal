// Native Metal 4 Hyper-Connections, Quantized Embedding, and SwiGLU kernels (`clade:DES-398` Phase M1).

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// ---------------------------------------------------------------------------
// 1. Quantized Embedding Lookup + 4-Stream HC Tile (`[S]` -> `[S, HC * D]`)
//    Supports 8-bit, 6-bit, 4-bit affine embeddings (g64/g128) or raw BF16.
//    Grid: (D, S, 1), Threadgroup: (min(D, 256), 1, 1).
// ---------------------------------------------------------------------------

struct EmbedParams {
    uint S;
    uint D;
    uint HC;
    uint bits; // 0 = dense bf16, 4/6/8 = affine quantized
    uint G;
};

kernel void embedding_affine_tile(
    const device int* token_ids [[buffer(0)]],
    const device uchar* w_q [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* h_out [[buffer(4)]],
    constant EmbedParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.D || s >= p.S) {
        return;
    }

    uint tok = uint(token_ids[s]);
    bfloat val;
    if (p.bits == 0) {
        const device bfloat* wb = reinterpret_cast<const device bfloat*>(w_q);
        val = wb[size_t(tok) * size_t(p.D) + d];
    } else {
        size_t row_bytes = (size_t(p.D) * size_t(p.bits)) >> 3;
        const device uchar* row = w_q + size_t(tok) * row_bytes;
        uint q = 0;
        if (p.bits == 8) {
            q = uint(row[d]);
        } else if (p.bits == 4) {
            uchar bv = row[d >> 1];
            q = (d & 1) ? ((bv >> 4) & 0xFu) : (bv & 0xFu);
        } else {
            uint grp = d >> 2;
            uint rem = d & 3;
            const device uchar* gp = row + grp * 3;
            uint b0 = uint(gp[0]), b1 = uint(gp[1]), b2 = uint(gp[2]);
            if (rem == 0) q = b0 & 0x3Fu;
            else if (rem == 1) q = ((b0 >> 6) | (b1 << 2)) & 0x3Fu;
            else if (rem == 2) q = ((b1 >> 4) | (b2 << 4)) & 0x3Fu;
            else q = (b2 >> 2) & 0x3Fu;
        }
        uint n_groups = p.D / p.G;
        uint g_idx = d / p.G;
        float sc = float(scales[size_t(tok) * size_t(n_groups) + g_idx]);
        float bi = float(biases[size_t(tok) * size_t(n_groups) + g_idx]);
        val = bfloat(fma(float(q), sc, bi));
    }

    device bfloat* dst = h_out + size_t(s) * size_t(p.HC * p.D);
    for (uint c = 0; c < p.HC; ++c) {
        dst[c * p.D + d] = val;
    }
}

// ---------------------------------------------------------------------------
// 2. Hyper-Connections Grouped RMSNorm (`[S, HC * D]` -> `[S, HC * D]`)
//    256 threads (8 simdgroups) per `(s, c)` stream using vectorized `bfloat4`.
//    Grid (threadgroups): (1, HC, S), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

struct HcNormParams {
    uint S;
    uint HC;
    uint D;
    float eps;
};

kernel void hc_grouped_rms_norm_native(
    const device bfloat* h [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant HcNormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint c = tgid.y;
    uint s = tgid.z;
    if (c >= p.HC || s >= p.S) {
        return;
    }

    size_t base = (size_t(s) * size_t(p.HC) + size_t(c)) * size_t(p.D);
    size_t w_base = size_t(c) * size_t(p.D);
    const device bfloat4* h4 = reinterpret_cast<const device bfloat4*>(h + base);
    const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(w + w_base);
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out + base);
    uint d4 = p.D >> 2;

    bfloat4 regs[4];
    float sq = 0.0f;
    uint r = 0;
    for (uint i = tid; i < d4; i += 256) {
        bfloat4 v = h4[i];
        if (r < 4) regs[r] = v;
        ++r;
        float4 vf = float4(v);
        sq = fma(vf.x, vf.x, fma(vf.y, vf.y, fma(vf.z, vf.z, fma(vf.w, vf.w, sq))));
    }
    threadgroup float sg_sums[8];
    float sg_sq = simd_sum(sq);
    if (lane == 0) sg_sums[sg_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lane < 8) ? sg_sums[lane] : 0.0f);
        if (lane == 0) sg_sums[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    r = 0;
    for (uint i = tid; i < d4; i += 256) {
        bfloat4 v = (r < 4) ? regs[r] : h4[i];
        ++r;
        float4 vf = float4(v) * inv_rms * float4(w4[i]);
        out4[i] = bfloat4(bfloat(vf.x), bfloat(vf.y), bfloat(vf.z), bfloat(vf.w));
    }
}

// ---------------------------------------------------------------------------
// 3. Fused Hyper-Connections Deferred Inject + Next Grouped RMSNorm
//    256 threads (8 simdgroups) per `(s, c)` stream using vectorized `bfloat4`.
//    Grid (threadgroups): (1, HC, S), Threadgroup: (256, 1, 1).
// ---------------------------------------------------------------------------

kernel void hc_inject_and_norm_native(
    device bfloat* h [[buffer(0)]],
    const device bfloat* prev_x [[buffer(1)]],
    const device bfloat* inject [[buffer(2)]],
    const device bfloat* w [[buffer(3)]],
    device bfloat* normed [[buffer(4)]],
    constant HcNormParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint c = tgid.y;
    uint s = tgid.z;
    if (c >= p.HC || s >= p.S) {
        return;
    }

    size_t h_base = (size_t(s) * size_t(p.HC) + size_t(c)) * size_t(p.D);
    size_t x_base = size_t(s) * size_t(p.D);
    size_t w_base = size_t(c) * size_t(p.D);
    float inj = float(inject[size_t(s) * size_t(p.HC) + size_t(c)]);

    device bfloat4* h4 = reinterpret_cast<device bfloat4*>(h + h_base);
    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(prev_x + x_base);
    const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(w + w_base);
    device bfloat4* n4 = reinterpret_cast<device bfloat4*>(normed + h_base);
    uint d4 = p.D >> 2;

    float4 regs[4];
    float sq = 0.0f;
    uint r = 0;
    for (uint i = tid; i < d4; i += 256) {
        float4 u = fma(float4(inj), float4(x4[i]), float4(h4[i]));
        bfloat4 ub = bfloat4(bfloat(u.x), bfloat(u.y), bfloat(u.z), bfloat(u.w));
        h4[i] = ub;
        float4 uf = float4(ub);
        if (r < 4) regs[r] = uf;
        ++r;
        sq = fma(uf.x, uf.x, fma(uf.y, uf.y, fma(uf.z, uf.z, fma(uf.w, uf.w, sq))));
    }
    threadgroup float sg_sums[8];
    float sg_sq = simd_sum(sq);
    if (lane == 0) sg_sums[sg_id] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0) {
        float tot = simd_sum((lane < 8) ? sg_sums[lane] : 0.0f);
        if (lane == 0) sg_sums[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];

    r = 0;
    for (uint i = tid; i < d4; i += 256) {
        float4 uf = (r < 4) ? regs[r] : float4(h4[i]);
        ++r;
        float4 nf = uf * inv_rms * float4(w4[i]);
        n4[i] = bfloat4(bfloat(nf.x), bfloat(nf.y), bfloat(nf.z), bfloat(nf.w));
    }
}

// ---------------------------------------------------------------------------
// 4. HC Scale + SiLU (`down[S, down_dim]` -> `w[S, lowrank]`)
//    Grid: (lowrank, S, 1), Threadgroup: (min(lowrank, 256), 1, 1).
// ---------------------------------------------------------------------------

struct HcMixParams {
    uint S;
    uint HC;
    uint D;
    uint lowrank;
    uint down_dim;
    uint emit_inject;
};

kernel void hc_scale_silu_native(
    const device bfloat* down [[buffer(0)]],
    device bfloat* w_out [[buffer(1)]],
    constant HcMixParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint s = gid.y;
    if (col >= p.lowrank || s >= p.S) {
        return;
    }
    float inv_hc = 1.0f / float(p.HC);
    float v = float(down[size_t(s) * size_t(p.down_dim) + col]) * inv_hc;
    w_out[size_t(s) * size_t(p.lowrank) + col] = bfloat(v / (1.0f + exp(-v)));
}

// ---------------------------------------------------------------------------
// 5. HC Post-Mix (`up[S, HC*D]`, `normed[S, HC*D]`, `down[S, down_dim]` ->
//    `mixed[S, D]` + optional `inject[S, HC]`)
//    Matches `crates/kernels/metal/hc_post_mix.metal` identically:
//      mixed[s, d] = sum_{c=0..HC-1} (2 * sigmoid(up[s, c*D + d] / HC)) * normed[s, c*D + d]
//      inject[s, c] = 2 * sigmoid(down[s, lowrank + c] / HC)
//    Grid: (D, S, 1), Threadgroup: (min(D, 256), 1, 1).
// ---------------------------------------------------------------------------

kernel void hc_post_mix_native(
    const device bfloat* up [[buffer(0)]],
    const device bfloat* normed [[buffer(1)]],
    const device bfloat* down [[buffer(2)]],
    device bfloat* mixed [[buffer(3)]],
    device bfloat* inject [[buffer(4)]],
    constant HcMixParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.D || s >= p.S) {
        return;
    }
    float inv_hc = 1.0f / float(p.HC);
    size_t base = size_t(s) * size_t(p.HC * p.D);
    float acc = 0.0f;
    for (uint c = 0; c < p.HC; ++c) {
        size_t idx = base + size_t(c) * size_t(p.D) + d;
        float u = float(up[idx]);
        float sig = 1.0f / (1.0f + exp(-u));
        acc = fma(sig, float(normed[idx]), acc);
    }
    mixed[size_t(s) * size_t(p.D) + d] = bfloat(acc * inv_hc);

    if (p.emit_inject != 0 && d < p.HC) {
        float dv = float(down[size_t(s) * size_t(p.down_dim) + p.lowrank + d]) * inv_hc;
        inject[size_t(s) * size_t(p.HC) + d] = bfloat(2.0f / (1.0f + exp(-dv)));
    }
}

// ---------------------------------------------------------------------------
// 6. HC Standalone In-Place Inject Add (`h[s, c, d] += inject[s, c] * x[s, d]`)
//    Grid: (D, HC, S), Threadgroup: (min(D, 256), 1, 1).
// ---------------------------------------------------------------------------

kernel void hc_inject_add_native(
    device bfloat* h [[buffer(0)]],
    const device bfloat* x [[buffer(1)]],
    const device bfloat* inject [[buffer(2)]],
    constant HcMixParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint c = gid.y;
    uint s = gid.z;
    if (d >= p.D || c >= p.HC || s >= p.S) {
        return;
    }
    size_t h_idx = (size_t(s) * size_t(p.HC) + size_t(c)) * size_t(p.D) + d;
    float inj = float(inject[size_t(s) * size_t(p.HC) + c]);
    float xv = float(x[size_t(s) * size_t(p.D) + d]);
    h[h_idx] = bfloat(fma(inj, xv, float(h[h_idx])));
}

// ---------------------------------------------------------------------------
// 7. Fused SwiGLU Split-Last (`gate_up[S, 2*I]` -> `out[S, I]`)
//    Grid: (I, S, 1), Threadgroup: (min(I, 256), 1, 1).
// ---------------------------------------------------------------------------

struct SwigluParams {
    uint S;
    uint I;
};

kernel void swiglu_split_last_native(
    const device bfloat* gate_up [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant SwigluParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint s = gid.y;
    if (col >= p.I || s >= p.S) {
        return;
    }
    size_t row = size_t(s) * size_t(2 * p.I);
    float g = float(gate_up[row + col]);
    float u = float(gate_up[row + p.I + col]);
    out[size_t(s) * size_t(p.I) + col] = bfloat((g / (1.0f + exp(-g))) * u);
}

// ---------------------------------------------------------------------------
// 8. MEGA-FUSED S=1 Hyper-Connections `scale_silu + up_proj + post_mix + inject`!
//    Eliminates 162 dispatches/token (81x hc_scale_silu + 81x hc_post_mix) AND eliminates
//    writing [S, 8192] `hc_up` to DRAM!
//    Each simdgroup computes `NR=4` output columns `d0..d0+3` across all `HC=4` streams,
//    loading `down[0..256]` ONCE into registers (`8` floats/lane for `lowrank == 256`).
//    Grid: (32, ceil(D / 4), 1), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

struct HcUpFusedParams {
    uint HC;
    uint D;
    uint lowrank;
    uint down_dim;
    uint G;
    uint emit_inject;
};

template <int BITS>
inline void hc_load_8(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]);

template <>
inline void hc_load_8<8>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    const device uchar4* p = reinterpret_cast<const device uchar4*>(row_bytes + k_idx);
    uchar4 a = p[0]; uchar4 b = p[1];
    w[0] = float(a.x); w[1] = float(a.y); w[2] = float(a.z); w[3] = float(a.w);
    w[4] = float(b.x); w[5] = float(b.y); w[6] = float(b.z); w[7] = float(b.w);
}

template <>
inline void hc_load_8<4>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    uint packed = *reinterpret_cast<const device uint*>(row_bytes + (k_idx >> 1));
    w[0] = float((packed      ) & 0xFu); w[1] = float((packed >>  4) & 0xFu);
    w[2] = float((packed >>  8) & 0xFu); w[3] = float((packed >> 12) & 0xFu);
    w[4] = float((packed >> 16) & 0xFu); w[5] = float((packed >> 20) & 0xFu);
    w[6] = float((packed >> 24) & 0xFu); w[7] = float((packed >> 28) & 0xFu);
}

template <>
inline void hc_load_8<6>(const device uchar* row_bytes, uint k_idx, thread float (&w)[8]) {
    const device ushort* p16 = reinterpret_cast<const device ushort*>(row_bytes + (k_idx >> 2) * 3);
    uint w0 = uint(p16[0]); uint w1 = uint(p16[1]); uint w2 = uint(p16[2]);
    w[0] = float( w0 & 0x3Fu);
    w[1] = float((w0 >> 6) & 0x3Fu);
    w[2] = float(((w0 >> 12) | (w1 << 4)) & 0x3Fu);
    w[3] = float((w1 >> 2) & 0x3Fu);
    w[4] = float((w1 >> 8) & 0x3Fu);
    w[5] = float(((w1 >> 14) | (w2 << 2)) & 0x3Fu);
    w[6] = float((w2 >> 4) & 0x3Fu);
    w[7] = float((w2 >> 10) & 0x3Fu);
}

template <int BITS>
inline void hc_up_post_mix_qmv_impl(
    const device bfloat* down,
    const device bfloat* normed,
    const device uchar* up_w,
    const device bfloat* up_s,
    const device bfloat* up_b,
    device bfloat* mixed_out,
    device bfloat* inject_out,
    constant HcUpFusedParams& p,
    uint lane,
    uint sg_id
) {
    constexpr uint NR = 4;
    uint d0 = sg_id * NR;
    if (d0 >= p.D) {
        return;
    }

    float inv_hc = 1.0f / float(p.HC);
    if (sg_id == 0 && p.emit_inject != 0 && lane < p.HC) {
        float dv = float(down[p.lowrank + lane]) * inv_hc;
        inject_out[lane] = bfloat(2.0f / (1.0f + exp(-dv)));
    }

    uint K = p.lowrank; // 256
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_bytes = (size_t(K) * size_t(BITS)) >> 3;

    // Fast path for K == 256 (standard Qwen4): load + scale + SiLU ONCE into registers!
    float xv[8];
    float x_sum = 0.0f;
    uint k0 = lane * 8;
    if (K == 256) {
        const device bfloat4* dp = reinterpret_cast<const device bfloat4*>(down + k0);
        bfloat4 d_a = dp[0]; bfloat4 d_b = dp[1];
        float raw[8] = {
            float(d_a.x) * inv_hc, float(d_a.y) * inv_hc, float(d_a.z) * inv_hc, float(d_a.w) * inv_hc,
            float(d_b.x) * inv_hc, float(d_b.y) * inv_hc, float(d_b.z) * inv_hc, float(d_b.w) * inv_hc
        };
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            float s = raw[i] / (1.0f + exp(-raw[i]));
            xv[i] = s;
            x_sum += s;
        }
    }

    float mix_acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint g_idx0 = k0 >> g_shift;

    for (uint c = 0; c < p.HC; ++c) {
        size_t c_row_base = size_t(c) * size_t(p.D);
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            uint col = min(d0 + r, p.D - 1);
            size_t row = c_row_base + size_t(col);
            const device uchar* wr = up_w + row * row_bytes;
            float acc = 0.0f;
            if (K == 256) {
                float wv[8];
                hc_load_8<BITS>(wr, k0, wv);
                float dot = fma(wv[0], xv[0], fma(wv[1], xv[1], fma(wv[2], xv[2],
                            fma(wv[3], xv[3], fma(wv[4], xv[4], fma(wv[5], xv[5],
                            fma(wv[6], xv[6], wv[7] * xv[7])))))));
                float sc = float(up_s[row * size_t(n_groups) + g_idx0]);
                float bi = float(up_b[row * size_t(n_groups) + g_idx0]);
                acc = fma(dot, sc, x_sum * bi);
            } else {
                for (uint kb = 0; kb < K; kb += 256) {
                    uint ki = kb + lane * 8;
                    if (ki < K) {
                        const device bfloat4* dp = reinterpret_cast<const device bfloat4*>(down + ki);
                        bfloat4 d_a = dp[0]; bfloat4 d_b = dp[1];
                        float rv[8] = {
                            float(d_a.x) * inv_hc, float(d_a.y) * inv_hc, float(d_a.z) * inv_hc, float(d_a.w) * inv_hc,
                            float(d_b.x) * inv_hc, float(d_b.y) * inv_hc, float(d_b.z) * inv_hc, float(d_b.w) * inv_hc
                        };
                        float xs = 0.0f;
                        for (uint i = 0; i < 8; ++i) {
                            rv[i] = rv[i] / (1.0f + exp(-rv[i]));
                            xs += rv[i];
                        }
                        float wv[8];
                        hc_load_8<BITS>(wr, ki, wv);
                        float dot = fma(wv[0], rv[0], fma(wv[1], rv[1], fma(wv[2], rv[2],
                                    fma(wv[3], rv[3], fma(wv[4], rv[4], fma(wv[5], rv[5],
                                    fma(wv[6], rv[6], wv[7] * rv[7])))))));
                        uint gi = ki >> g_shift;
                        float sc = float(up_s[row * size_t(n_groups) + gi]);
                        float bi = float(up_b[row * size_t(n_groups) + gi]);
                        acc = fma(dot, sc, fma(xs, bi, acc));
                    }
                }
            }
            float up_val = simd_sum(acc);
            if (lane == 0 && (d0 + r) < p.D) {
                float sig = 1.0f / (1.0f + exp(-up_val));
                mix_acc[r] = fma(sig, float(normed[row]), mix_acc[r]);
            }
        }
    }

    if (lane == 0) {
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            if ((d0 + r) < p.D) {
                mixed_out[d0 + r] = bfloat(mix_acc[r] * inv_hc);
            }
        }
    }
}

#define DEFINE_HC_UP_FUSED(BITS)                                                    \
    kernel void hc_up_post_mix_qmv_##BITS##b(                                       \
        const device bfloat* down [[buffer(0)]],                                    \
        const device bfloat* normed [[buffer(1)]],                                  \
        const device uchar* up_w [[buffer(2)]],                                     \
        const device bfloat* up_s [[buffer(3)]],                                    \
        const device bfloat* up_b [[buffer(4)]],                                    \
        device bfloat* mixed_out [[buffer(5)]],                                     \
        device bfloat* inject_out [[buffer(6)]],                                    \
        constant HcUpFusedParams& p [[buffer(7)]],                                  \
        uint lane [[thread_index_in_simdgroup]],                                    \
        uint2 gid [[thread_position_in_grid]]                                       \
    ) {                                                                             \
        hc_up_post_mix_qmv_impl<BITS>(                                              \
            down, normed, up_w, up_s, up_b, mixed_out, inject_out, p, lane, gid.y); \
    }

DEFINE_HC_UP_FUSED(8)
DEFINE_HC_UP_FUSED(6)
DEFINE_HC_UP_FUSED(4)

// ---------------------------------------------------------------------------
// 9. MEGA-FUSED Small-M (`M = 2, 3, 4` MTP Verify!) HC `scale_silu + up_proj + post_mix + inject`!
//    Eliminates 162 dispatches + ~12 MiB `hc_up` DRAM round-trips per MTP verify cycle (`clade:RFC-69`)!
//    Reads each `up_w` row ONCE across all `M_FIXED` tokens.
//    Grid: (32, ceil(D / NR), 1), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

template <int BITS, uint M_FIXED, uint NR>
inline void hc_up_post_mix_qmm_impl(
    const device bfloat* down,
    const device bfloat* normed,
    const device uchar* up_w,
    const device bfloat* up_s,
    const device bfloat* up_b,
    device bfloat* mixed_out,
    device bfloat* inject_out,
    constant HcUpFusedParams& p,
    uint lane,
    uint sg_id
) {
    uint d0 = sg_id * NR;
    if (d0 >= p.D) {
        return;
    }

    float inv_hc = 1.0f / float(p.HC);
    if (sg_id == 0 && p.emit_inject != 0 && lane < p.HC) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M_FIXED; ++m) {
            float dv = float(down[size_t(m) * size_t(p.down_dim) + p.lowrank + lane]) * inv_hc;
            inject_out[size_t(m) * size_t(p.HC) + lane] = bfloat(2.0f / (1.0f + exp(-dv)));
        }
    }

    uint K = p.lowrank; // 256
    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_bytes = (size_t(K) * size_t(BITS)) >> 3;
    uint k0 = lane * 8;
    uint g_idx0 = k0 >> g_shift;

    float xv[M_FIXED][8];
    float x_sum[M_FIXED];
    if (K == 256) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M_FIXED; ++m) {
            const device bfloat4* dp = reinterpret_cast<const device bfloat4*>(
                down + size_t(m) * size_t(p.down_dim) + k0
            );
            bfloat4 d_a = dp[0]; bfloat4 d_b = dp[1];
            float raw[8] = {
                float(d_a.x) * inv_hc, float(d_a.y) * inv_hc, float(d_a.z) * inv_hc, float(d_a.w) * inv_hc,
                float(d_b.x) * inv_hc, float(d_b.y) * inv_hc, float(d_b.z) * inv_hc, float(d_b.w) * inv_hc
            };
            float xs = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) {
                float s = raw[i] / (1.0f + exp(-raw[i]));
                xv[m][i] = s;
                xs += s;
            }
            x_sum[m] = xs;
        }
    }

    float mix_acc[NR][M_FIXED];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M_FIXED; ++m) {
            mix_acc[r][m] = 0.0f;
        }
    }

    size_t hc_d = size_t(p.HC) * size_t(p.D);
    for (uint c = 0; c < p.HC; ++c) {
        size_t c_row_base = size_t(c) * size_t(p.D);
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            uint col = min(d0 + r, p.D - 1);
            size_t row = c_row_base + size_t(col);
            const device uchar* wr = up_w + row * row_bytes;
            float acc[M_FIXED];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M_FIXED; ++m) {
                acc[m] = 0.0f;
            }
            if (K == 256) {
                float wv[8];
                hc_load_8<BITS>(wr, k0, wv);
                float sc = float(up_s[row * size_t(n_groups) + g_idx0]);
                float bi = float(up_b[row * size_t(n_groups) + g_idx0]);
                #pragma clang loop unroll(full)
                for (uint m = 0; m < M_FIXED; ++m) {
                    float d0_p = fma(wv[0], xv[m][0], fma(wv[2], xv[m][2], fma(wv[4], xv[m][4], wv[6] * xv[m][6])));
                    float d1_p = fma(wv[1], xv[m][1], fma(wv[3], xv[m][3], fma(wv[5], xv[m][5], wv[7] * xv[m][7])));
                    acc[m] = fma(d0_p + d1_p, sc, x_sum[m] * bi);
                }
            } else {
                for (uint kb = 0; kb < K; kb += 256) {
                    uint ki = kb + lane * 8;
                    if (ki < K) {
                        float wv[8];
                        hc_load_8<BITS>(wr, ki, wv);
                        uint gi = ki >> g_shift;
                        float sc = float(up_s[row * size_t(n_groups) + gi]);
                        float bi = float(up_b[row * size_t(n_groups) + gi]);
                        #pragma clang loop unroll(full)
                        for (uint m = 0; m < M_FIXED; ++m) {
                            const device bfloat4* dp = reinterpret_cast<const device bfloat4*>(
                                down + size_t(m) * size_t(p.down_dim) + ki
                            );
                            bfloat4 d_a = dp[0]; bfloat4 d_b = dp[1];
                            float rv[8] = {
                                float(d_a.x) * inv_hc, float(d_a.y) * inv_hc, float(d_a.z) * inv_hc, float(d_a.w) * inv_hc,
                                float(d_b.x) * inv_hc, float(d_b.y) * inv_hc, float(d_b.z) * inv_hc, float(d_b.w) * inv_hc
                            };
                            float xs = 0.0f;
                            #pragma clang loop unroll(full)
                            for (uint i = 0; i < 8; ++i) {
                                rv[i] = rv[i] / (1.0f + exp(-rv[i]));
                                xs += rv[i];
                            }
                            float d0_p = fma(wv[0], rv[0], fma(wv[2], rv[2], fma(wv[4], rv[4], wv[6] * rv[6])));
                            float d1_p = fma(wv[1], rv[1], fma(wv[3], rv[3], fma(wv[5], rv[5], wv[7] * rv[7])));
                            acc[m] = fma(d0_p + d1_p, sc, fma(xs, bi, acc[m]));
                        }
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M_FIXED; ++m) {
                float up_val = simd_sum(acc[m]);
                if (lane == 0 && (d0 + r) < p.D) {
                    float sig = 1.0f / (1.0f + exp(-up_val));
                    mix_acc[r][m] = fma(sig, float(normed[size_t(m) * hc_d + row]), mix_acc[r][m]);
                }
            }
        }
    }

    if (lane == 0) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M_FIXED; ++m) {
            device bfloat* mo = mixed_out + size_t(m) * size_t(p.D);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                if ((d0 + r) < p.D) {
                    mo[d0 + r] = bfloat(mix_acc[r][m] * inv_hc);
                }
            }
        }
    }
}

#define DEFINE_HC_UP_FUSED_SMALL_M(BITS)                                                    \
    kernel void hc_up_post_mix_m2_##BITS##b(                                                \
        const device bfloat* down [[buffer(0)]],                                            \
        const device bfloat* normed [[buffer(1)]],                                          \
        const device uchar* up_w [[buffer(2)]],                                             \
        const device bfloat* up_s [[buffer(3)]],                                            \
        const device bfloat* up_b [[buffer(4)]],                                            \
        device bfloat* mixed_out [[buffer(5)]],                                             \
        device bfloat* inject_out [[buffer(6)]],                                            \
        constant HcUpFusedParams& p [[buffer(7)]],                                          \
        uint lane [[thread_index_in_simdgroup]],                                            \
        uint2 gid [[thread_position_in_grid]]                                               \
    ) {                                                                                     \
        hc_up_post_mix_qmm_impl<BITS, 2, 4>(                                                \
            down, normed, up_w, up_s, up_b, mixed_out, inject_out, p, lane, gid.y);         \
    }                                                                                       \
    kernel void hc_up_post_mix_m3_##BITS##b(                                                \
        const device bfloat* down [[buffer(0)]],                                            \
        const device bfloat* normed [[buffer(1)]],                                          \
        const device uchar* up_w [[buffer(2)]],                                             \
        const device bfloat* up_s [[buffer(3)]],                                            \
        const device bfloat* up_b [[buffer(4)]],                                            \
        device bfloat* mixed_out [[buffer(5)]],                                             \
        device bfloat* inject_out [[buffer(6)]],                                            \
        constant HcUpFusedParams& p [[buffer(7)]],                                          \
        uint lane [[thread_index_in_simdgroup]],                                            \
        uint2 gid [[thread_position_in_grid]]                                               \
    ) {                                                                                     \
        hc_up_post_mix_qmm_impl<BITS, 3, 4>(                                                \
            down, normed, up_w, up_s, up_b, mixed_out, inject_out, p, lane, gid.y);         \
    }                                                                                       \
    kernel void hc_up_post_mix_m4_##BITS##b(                                                \
        const device bfloat* down [[buffer(0)]],                                            \
        const device bfloat* normed [[buffer(1)]],                                          \
        const device uchar* up_w [[buffer(2)]],                                             \
        const device bfloat* up_s [[buffer(3)]],                                            \
        const device bfloat* up_b [[buffer(4)]],                                            \
        device bfloat* mixed_out [[buffer(5)]],                                             \
        device bfloat* inject_out [[buffer(6)]],                                            \
        constant HcUpFusedParams& p [[buffer(7)]],                                          \
        uint lane [[thread_index_in_simdgroup]],                                            \
        uint2 gid [[thread_position_in_grid]]                                               \
    ) {                                                                                     \
        hc_up_post_mix_qmm_impl<BITS, 4, 2>(                                                \
            down, normed, up_w, up_s, up_b, mixed_out, inject_out, p, lane, gid.y);         \
    }

DEFINE_HC_UP_FUSED_SMALL_M(8)
DEFINE_HC_UP_FUSED_SMALL_M(6)
DEFINE_HC_UP_FUSED_SMALL_M(4)

// ---------------------------------------------------------------------------
// 10. Apple Silicon Split-K=4 2-Launch Fused Hyper-Connections (`S = 1..=4`, M1–M5+ portable,
//     `clade:DES-476` P2, inspired by `oxil/qwen4_hc_fused.hpp`).
//     - Launch 1 (`hc_norm_down_splitk4[_f32]_{8,6,4}b`):
//       Grid `(1, 4 * (ceil(lowrank/32) + emit_inject), S)` = 36 TGs/token, TG `(256, 1, 1)`.
//       Each TG handles ONE HC stream `s` + 32 rows of `down_w` (quarter-SIMD: 4 rows/SG x 8 SGs),
//       keeping normalized `xs[D]` in 4 KB TG SRAM and partitioning `h_out`/`normed_out` writes
//       cleanly across the `D/256` TGs (zero single-TG bottleneck, 9x less redundant RMSNorm!).
//     - Launch 2 (`hc_up_mix_splitk4_m{1,2,3,4}_{8,6,4}b`):
//       Grid `(ceil(D / 8), 1, 1)` = 256 TGs, TG `(64, 1, 1)`.
//       Reduces the 4 stream partials in TG SRAM (`scale + SiLU` + optional `inject_out`), then
//       computes all 4 HC streams in parallel per simdgroup (quarter-SIMD `q_id = 0..3`, zero K
//       loop for `lowrank == 256`) and reduces across streams in 2 shuffles!
// ---------------------------------------------------------------------------

struct HcSplitK4Params {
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

template <int BITS, bool PREV_IS_F32>
inline void hc_norm_down_splitk4_impl(
    const device bfloat* h_in,
    device bfloat* h_out,
    const device void* prev_x_raw,
    const device bfloat* inject,
    const device bfloat* w_norm,
    device bfloat* normed_out,
    const device uchar* down_w,
    const device bfloat* down_s,
    const device bfloat* down_b,
    device float* hc_parts,
    constant HcSplitK4Params& p,
    uint tid,
    uint sg,
    uint lane,
    uint3 tgid,
    threadgroup bfloat* xs,
    threadgroup float* npart
) {
    uint s_stream = tgid.y & 3u;
    uint g = tgid.y >> 2u;
    uint tk = tgid.z;
    if (tk >= p.S) {
        return;
    }

    uint D = p.D;
    uint K = p.HC * D;
    uint per = D >> 8; // D / 256 (<= 8 for D <= 2048)
    size_t s_base = size_t(s_stream) * size_t(D);
    size_t h_base = size_t(tk) * size_t(K) + s_base;
    size_t x_base = size_t(tk) * size_t(D);

    const device bfloat* h_row = h_in + h_base;
    device bfloat* ho_row = h_out + h_base;
    const device bfloat* x_bf16 = reinterpret_cast<const device bfloat*>(prev_x_raw) + x_base;
    const device float* x_f32 = reinterpret_cast<const device float*>(prev_x_raw) + x_base;
    const device bfloat* w_row = w_norm + s_base;
    device bfloat* n_row = normed_out + h_base;
    float inj = (p.has_inject != 0u) ? float(inject[size_t(tk) * size_t(p.HC) + size_t(s_stream)]) : 0.0f;

    float v_reg[8];
    bfloat y_mine = bfloat(0.0f);
    float ss = 0.0f;
    for (uint i = 0u; i < per; ++i) {
        uint c = i * 256u + tid;
        bfloat u = h_row[c];
        if (p.has_inject != 0u) {
            float xv = PREV_IS_F32 ? float(bfloat(x_f32[c])) : float(x_bf16[c]);
            u = bfloat(fma(inj, xv, float(u)));
        }
        if (i == g) y_mine = u;
        float uf = float(u);
        v_reg[i] = uf;
        ss = fma(uf, uf, ss);
    }

    float sg_ss = simd_sum(ss);
    if (lane == 0u) npart[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_ss = ((npart[0] + npart[1]) + (npart[2] + npart[3]))
                 + ((npart[4] + npart[5]) + (npart[6] + npart[7]));
    float inv_rms = rsqrt(tot_ss / float(D) + p.eps);

    bfloat n_mine = bfloat(0.0f);
    for (uint i = 0u; i < per; ++i) {
        uint c = i * 256u + tid;
        bfloat yn = bfloat(v_reg[i] * inv_rms * float(w_row[c]));
        xs[c] = yn;
        if (i == g) n_mine = yn;
    }
    if (g < per) {
        uint c_mine = g * 256u + tid;
        n_row[c_mine] = n_mine;
        if (p.has_inject != 0u) {
            ho_row[c_mine] = y_mine;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint g_shift = ctz(p.G);
    uint n_groups = K >> g_shift;
    size_t row_bytes = (size_t(K) * size_t(BITS)) >> 3;
    uint ndg = (p.lowrank + 31u) >> 5;
    device float* pp = hc_parts + size_t(tk * p.HC + s_stream) * size_t(p.N);

    if (g < ndg) {
        // Quarter-SIMD: 8 lanes/row x 32 elems = 256 elems/iter, 4 rows/SG = 32 rows/TG!
        uint q_id = lane >> 3u;
        uint q_lane = lane & 7u;
        uint r = g * 32u + sg * 4u + q_id;
        if (r < p.lowrank) {
            const device uchar* wr = down_w + size_t(r) * row_bytes;
            const device bfloat* sr = down_s + size_t(r) * size_t(n_groups);
            const device bfloat* br = down_b + size_t(r) * size_t(n_groups);
            float acc = 0.0f;
            for (uint k_base = 0u; k_base < D; k_base += 256u) {
                uint kl = k_base + q_lane * 32u;
                uint k_glob = s_stream * D + kl;
                uint gi = k_glob >> g_shift;
                float sc = float(sr[gi]);
                float bi = float(br[gi]);
                float dot_sum = 0.0f;
                float x_sum = 0.0f;
                #pragma clang loop unroll(full)
                for (uint ch = 0u; ch < 4u; ++ch) {
                    uint kc = kl + ch * 8u;
                    const threadgroup bfloat4* xp = reinterpret_cast<const threadgroup bfloat4*>(xs + kc);
                    bfloat4 x0 = xp[0];
                    bfloat4 x1 = xp[1];
                    float xv[8] = {
                        float(x0.x), float(x0.y), float(x0.z), float(x0.w),
                        float(x1.x), float(x1.y), float(x1.z), float(x1.w)
                    };
                    x_sum += ((xv[0] + xv[1]) + (xv[2] + xv[3]))
                           + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
                    float wv[8];
                    hc_load_8<BITS>(wr, k_glob + ch * 8u, wv);
                    float d0 = fma(wv[0], xv[0], fma(wv[2], xv[2], fma(wv[4], xv[4], wv[6] * xv[6])));
                    float d1 = fma(wv[1], xv[1], fma(wv[3], xv[3], fma(wv[5], xv[5], wv[7] * xv[7])));
                    dot_sum += d0 + d1;
                }
                acc = fma(dot_sum, sc, fma(x_sum, bi, acc));
            }
            acc += simd_shuffle_down(acc, 4);
            acc += simd_shuffle_down(acc, 2);
            acc += simd_shuffle_down(acc, 1);
            if (q_lane == 0u) {
                pp[r] = acc;
            }
        }
    } else if (p.emit_inject != 0u && sg < p.HC) {
        uint r = p.lowrank + sg;
        if (r < p.N) {
            const device uchar* wr = down_w + size_t(r) * row_bytes;
            const device bfloat* sr = down_s + size_t(r) * size_t(n_groups);
            const device bfloat* br = down_b + size_t(r) * size_t(n_groups);
            float acc = 0.0f;
            for (uint k_base = 0u; k_base < D; k_base += 256u) {
                uint kl = k_base + lane * 8u;
                if (kl < D) {
                    const threadgroup bfloat4* xp = reinterpret_cast<const threadgroup bfloat4*>(xs + kl);
                    bfloat4 x0 = xp[0];
                    bfloat4 x1 = xp[1];
                    float xv[8] = {
                        float(x0.x), float(x0.y), float(x0.z), float(x0.w),
                        float(x1.x), float(x1.y), float(x1.z), float(x1.w)
                    };
                    float xsum = ((xv[0] + xv[1]) + (xv[2] + xv[3]))
                               + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
                    uint k_glob = s_stream * D + kl;
                    float wv[8];
                    hc_load_8<BITS>(wr, k_glob, wv);
                    float d0 = fma(wv[0], xv[0], fma(wv[2], xv[2], fma(wv[4], xv[4], wv[6] * xv[6])));
                    float d1 = fma(wv[1], xv[1], fma(wv[3], xv[3], fma(wv[5], xv[5], wv[7] * xv[7])));
                    uint gi = k_glob >> g_shift;
                    acc = fma(d0 + d1, float(sr[gi]), fma(xsum, float(br[gi]), acc));
                }
            }
            float total = simd_sum(acc);
            if (lane == 0u) {
                pp[r] = total;
            }
        }
    }
}

template <int BITS, uint M_FIXED>
inline void hc_up_mix_splitk4_impl(
    const device float* hc_parts,
    const device bfloat* normed,
    const device uchar* up_w,
    const device bfloat* up_s,
    const device bfloat* up_b,
    device bfloat* mixed_out,
    device bfloat* inject_out,
    constant HcSplitK4Params& p,
    uint tid,
    uint sg,
    uint lane,
    uint tgid_x,
    threadgroup float* acts
) {
    float inv_hc = 1.0f / float(p.HC);
    uint R = p.lowrank; // 256
    uint pr = p.N;

    // Prologue: sum 4 Split-K stream partials -> scale + SiLU in TG SRAM (+ inject_out on TG 0).
    #pragma clang loop unroll(full)
    for (uint tk = 0u; tk < M_FIXED; ++tk) {
        const device float* pt = hc_parts + size_t(tk * p.HC) * size_t(pr);
        for (uint i = tid; i < R; i += 64u) {
            float raw = (pt[i] + pt[pr + i]) + (pt[2u * pr + i] + pt[3u * pr + i]);
            float v = float(bfloat(raw)) * inv_hc;
            acts[tk * R + i] = v / (1.0f + exp(-v));
        }
        if (p.emit_inject != 0u && tgid_x == 0u && tid < p.HC) {
            uint i = R + tid;
            float raw = (pt[i] + pt[pr + i]) + (pt[2u * pr + i] + pt[3u * pr + i]);
            float v = float(bfloat(raw)) * inv_hc;
            inject_out[size_t(tk) * size_t(p.HC) + size_t(tid)] = bfloat(2.0f / (1.0f + exp(-v)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4-stream parallel quarter-SIMD (`q_id = 0..3` = HC streams, `q_lane = 0..7` = 32 elems of R=256).
    uint q_id = lane >> 3u;
    uint q_lane = lane & 7u;
    uint h_sg = tgid_x * 8u + sg * 4u;
    if (h_sg >= p.D) {
        return;
    }

    uint g_shift = ctz(p.G);
    uint n_groups = R >> g_shift;
    size_t row_bytes = (size_t(R) * size_t(BITS)) >> 3;
    size_t hc_d = size_t(p.HC) * size_t(p.D);
    uint k_base = q_lane * 32u;
    uint gi = k_base >> g_shift;

    // Preload `acts[0..M_FIXED][32]` into registers ONCE (reused across all 4 columns `ci = 0..4`!).
    float x_sum[M_FIXED];
    #pragma clang loop unroll(full)
    for (uint tk = 0u; tk < M_FIXED; ++tk) {
        float xs = 0.0f;
        const threadgroup float4* ap = reinterpret_cast<const threadgroup float4*>(acts + tk * R + k_base);
        #pragma clang loop unroll(full)
        for (uint c4 = 0u; c4 < 8u; ++c4) {
            float4 a = ap[c4];
            xs += (a.x + a.y) + (a.z + a.w);
        }
        x_sum[tk] = xs;
    }

    #pragma clang loop unroll(full)
    for (uint ci = 0u; ci < 4u; ++ci) {
        uint col = h_sg + ci;
        if (col >= p.D) break;
        size_t row = size_t(q_id) * size_t(p.D) + size_t(col);
        const device uchar* wr = up_w + row * row_bytes;
        float sc = float(up_s[row * size_t(n_groups) + gi]);
        float bi = float(up_b[row * size_t(n_groups) + gi]);

        float dot_acc[M_FIXED];
        #pragma clang loop unroll(full)
        for (uint tk = 0u; tk < M_FIXED; ++tk) {
            dot_acc[tk] = 0.0f;
        }
        #pragma clang loop unroll(full)
        for (uint ch = 0u; ch < 4u; ++ch) {
            float wv[8];
            hc_load_8<BITS>(wr, k_base + ch * 8u, wv);
            #pragma clang loop unroll(full)
            for (uint tk = 0u; tk < M_FIXED; ++tk) {
                const threadgroup float4* ap =
                    reinterpret_cast<const threadgroup float4*>(acts + tk * R + k_base + ch * 8u);
                float4 a0 = ap[0];
                float4 a1 = ap[1];
                float d0 = fma(wv[0], a0.x, fma(wv[2], a0.z, fma(wv[4], a1.x, wv[6] * a1.z)));
                float d1 = fma(wv[1], a0.y, fma(wv[3], a0.w, fma(wv[5], a1.y, wv[7] * a1.w)));
                dot_acc[tk] += d0 + d1;
            }
        }
        #pragma clang loop unroll(full)
        for (uint tk = 0u; tk < M_FIXED; ++tk) {
            float acc = fma(dot_acc[tk], sc, x_sum[tk] * bi);
            acc += simd_shuffle_down(acc, 4);
            acc += simd_shuffle_down(acc, 2);
            acc += simd_shuffle_down(acc, 1);
            float m = 0.0f;
            if (q_lane == 0u) {
                float sig = 1.0f / (1.0f + exp(-acc));
                m = sig * float(normed[size_t(tk) * hc_d + row]);
            }
            m += simd_shuffle_down(m, 16);
            m += simd_shuffle_down(m, 8);
            if (lane == 0u) {
                mixed_out[size_t(tk) * size_t(p.D) + size_t(col)] = bfloat(m * inv_hc);
            }
        }
    }
}

#define DEFINE_HC_SPLITK4_KERNELS(BITS)                                                         \
    kernel void hc_norm_down_splitk4_##BITS##b(                                                 \
        const device bfloat* h_in [[buffer(0)]],                                                \
        device bfloat* h_out [[buffer(1)]],                                                     \
        const device void* prev_x [[buffer(2)]],                                                \
        const device bfloat* inject [[buffer(3)]],                                              \
        const device bfloat* w_norm [[buffer(4)]],                                              \
        device bfloat* normed_out [[buffer(5)]],                                                \
        const device uchar* down_w [[buffer(6)]],                                               \
        const device bfloat* down_s [[buffer(7)]],                                              \
        const device bfloat* down_b [[buffer(8)]],                                              \
        device float* hc_parts [[buffer(9)]],                                                   \
        constant HcSplitK4Params& p [[buffer(10)]],                                             \
        uint tid [[thread_index_in_threadgroup]],                                               \
        uint sg [[simdgroup_index_in_threadgroup]],                                             \
        uint lane [[thread_index_in_simdgroup]],                                                \
        uint3 tgid [[threadgroup_position_in_grid]]                                             \
    ) {                                                                                         \
        threadgroup bfloat xs[2048];                                                            \
        threadgroup float npart[8];                                                             \
        hc_norm_down_splitk4_impl<BITS, false>(                                                 \
            h_in, h_out, prev_x, inject, w_norm, normed_out, down_w, down_s, down_b,            \
            hc_parts, p, tid, sg, lane, tgid, xs, npart);                                       \
    }                                                                                           \
    kernel void hc_norm_down_f32_splitk4_##BITS##b(                                             \
        const device bfloat* h_in [[buffer(0)]],                                                \
        device bfloat* h_out [[buffer(1)]],                                                     \
        const device void* prev_x [[buffer(2)]],                                                \
        const device bfloat* inject [[buffer(3)]],                                              \
        const device bfloat* w_norm [[buffer(4)]],                                              \
        device bfloat* normed_out [[buffer(5)]],                                                \
        const device uchar* down_w [[buffer(6)]],                                               \
        const device bfloat* down_s [[buffer(7)]],                                              \
        const device bfloat* down_b [[buffer(8)]],                                              \
        device float* hc_parts [[buffer(9)]],                                                   \
        constant HcSplitK4Params& p [[buffer(10)]],                                             \
        uint tid [[thread_index_in_threadgroup]],                                               \
        uint sg [[simdgroup_index_in_threadgroup]],                                             \
        uint lane [[thread_index_in_simdgroup]],                                                \
        uint3 tgid [[threadgroup_position_in_grid]]                                             \
    ) {                                                                                         \
        threadgroup bfloat xs[2048];                                                            \
        threadgroup float npart[8];                                                             \
        hc_norm_down_splitk4_impl<BITS, true>(                                                  \
            h_in, h_out, prev_x, inject, w_norm, normed_out, down_w, down_s, down_b,            \
            hc_parts, p, tid, sg, lane, tgid, xs, npart);                                       \
    }                                                                                           \
    kernel void hc_up_mix_splitk4_m1_##BITS##b(                                                 \
        const device float* hc_parts [[buffer(0)]],                                             \
        const device bfloat* normed [[buffer(1)]],                                              \
        const device uchar* up_w [[buffer(2)]],                                                 \
        const device bfloat* up_s [[buffer(3)]],                                                \
        const device bfloat* up_b [[buffer(4)]],                                                \
        device bfloat* mixed_out [[buffer(5)]],                                                 \
        device bfloat* inject_out [[buffer(6)]],                                                \
        constant HcSplitK4Params& p [[buffer(7)]],                                              \
        uint tid [[thread_index_in_threadgroup]],                                               \
        uint sg [[simdgroup_index_in_threadgroup]],                                             \
        uint lane [[thread_index_in_simdgroup]],                                                \
        uint tgid_x [[threadgroup_position_in_grid]]                                            \
    ) {                                                                                         \
        threadgroup float acts[256];                                                            \
        hc_up_mix_splitk4_impl<BITS, 1>(                                                        \
            hc_parts, normed, up_w, up_s, up_b, mixed_out, inject_out,                          \
            p, tid, sg, lane, tgid_x, acts);                                                    \
    }                                                                                           \
    kernel void hc_up_mix_splitk4_m2_##BITS##b(                                                 \
        const device float* hc_parts [[buffer(0)]],                                             \
        const device bfloat* normed [[buffer(1)]],                                              \
        const device uchar* up_w [[buffer(2)]],                                                 \
        const device bfloat* up_s [[buffer(3)]],                                                \
        const device bfloat* up_b [[buffer(4)]],                                                \
        device bfloat* mixed_out [[buffer(5)]],                                                 \
        device bfloat* inject_out [[buffer(6)]],                                                \
        constant HcSplitK4Params& p [[buffer(7)]],                                              \
        uint tid [[thread_index_in_threadgroup]],                                               \
        uint sg [[simdgroup_index_in_threadgroup]],                                             \
        uint lane [[thread_index_in_simdgroup]],                                                \
        uint tgid_x [[threadgroup_position_in_grid]]                                            \
    ) {                                                                                         \
        threadgroup float acts[512];                                                            \
        hc_up_mix_splitk4_impl<BITS, 2>(                                                        \
            hc_parts, normed, up_w, up_s, up_b, mixed_out, inject_out,                          \
            p, tid, sg, lane, tgid_x, acts);                                                    \
    }                                                                                           \
    kernel void hc_up_mix_splitk4_m3_##BITS##b(                                                 \
        const device float* hc_parts [[buffer(0)]],                                             \
        const device bfloat* normed [[buffer(1)]],                                              \
        const device uchar* up_w [[buffer(2)]],                                                 \
        const device bfloat* up_s [[buffer(3)]],                                                \
        const device bfloat* up_b [[buffer(4)]],                                                \
        device bfloat* mixed_out [[buffer(5)]],                                                 \
        device bfloat* inject_out [[buffer(6)]],                                                \
        constant HcSplitK4Params& p [[buffer(7)]],                                              \
        uint tid [[thread_index_in_threadgroup]],                                               \
        uint sg [[simdgroup_index_in_threadgroup]],                                             \
        uint lane [[thread_index_in_simdgroup]],                                                \
        uint tgid_x [[threadgroup_position_in_grid]]                                            \
    ) {                                                                                         \
        threadgroup float acts[768];                                                            \
        hc_up_mix_splitk4_impl<BITS, 3>(                                                        \
            hc_parts, normed, up_w, up_s, up_b, mixed_out, inject_out,                          \
            p, tid, sg, lane, tgid_x, acts);                                                    \
    }                                                                                           \
    kernel void hc_up_mix_splitk4_m4_##BITS##b(                                                 \
        const device float* hc_parts [[buffer(0)]],                                             \
        const device bfloat* normed [[buffer(1)]],                                              \
        const device uchar* up_w [[buffer(2)]],                                                 \
        const device bfloat* up_s [[buffer(3)]],                                                \
        const device bfloat* up_b [[buffer(4)]],                                                \
        device bfloat* mixed_out [[buffer(5)]],                                                 \
        device bfloat* inject_out [[buffer(6)]],                                                \
        constant HcSplitK4Params& p [[buffer(7)]],                                              \
        uint tid [[thread_index_in_threadgroup]],                                               \
        uint sg [[simdgroup_index_in_threadgroup]],                                             \
        uint lane [[thread_index_in_simdgroup]],                                                \
        uint tgid_x [[threadgroup_position_in_grid]]                                            \
    ) {                                                                                         \
        threadgroup float acts[1024];                                                           \
        hc_up_mix_splitk4_impl<BITS, 4>(                                                        \
            hc_parts, normed, up_w, up_s, up_b, mixed_out, inject_out,                          \
            p, tid, sg, lane, tgid_x, acts);                                                    \
    }

DEFINE_HC_SPLITK4_KERNELS(8)
DEFINE_HC_SPLITK4_KERNELS(6)
DEFINE_HC_SPLITK4_KERNELS(4)
