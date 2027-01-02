// Native Metal 4 DeepEncoder vision kernels for Unlimited-SVG (`clade:DES-401`):
//   - SAM-ViT-B: PatchEmbed (16x16), Window partition/unpartition,
//                Zero-materialization Online-Softmax FlashAttention with decomposed rel_pos_h/w
//   - CLIP-L-14: Embeddings prep (prepend CLS + add pre-interpolated pos_embed), QuickGELU
//   - Projector: Pack 32x32 + image_newline + view_seperator -> [1057, 1280]
// (LayerNorm, im2col_2d, CLIP FlashAttention-2, exact GELU, and channel concat are shared via
//  `tensa-ops` `SharedAudioInferOps` and `SharedVisionBf16TrainOps`.)

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

using namespace metal;

// ---------------------------------------------------------------------------
// 1. SAM PatchEmbed: CHW f32 [3, 2048, 2048] -> NHWC bf16 [128, 128, 768] + pos_embed
//    Weight layout: [768, 3, 16, 16] bf16 (exact safetensors PyTorch layout!).
//    Grid: (768, 128, 128), Threadgroup: (64, 1, 1) -> each thread computes 1 (oh, ow, oc).
// ---------------------------------------------------------------------------

struct PatchEmbedParams {
    uint img_size;   // 2048
    uint patch_size; // 16
    uint grid_size;  // 128
    uint out_chans;  // 768
};

kernel void sam_patch_embed_bf16(
    const device float* img_chw [[buffer(0)]],
    const device bfloat* weight [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    const device bfloat* pos_embed [[buffer(3)]],
    device bfloat* out_hwc [[buffer(4)]],
    constant PatchEmbedParams& p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint oc = gid.x;
    uint ow = gid.y;
    uint oh = gid.z;
    if (oc >= p.out_chans || ow >= p.grid_size || oh >= p.grid_size) {
        return;
    }

    uint ps = p.patch_size;
    uint plane = p.img_size * p.img_size;
    uint y0 = oh * ps;
    uint x0 = ow * ps;
    const device bfloat* w_oc = weight + size_t(oc) * size_t(3 * ps * ps);

    float acc = float(bias[oc]);
    for (uint c = 0; c < 3; ++c) {
        const device float* img_c = img_chw + size_t(c) * size_t(plane);
        const device bfloat* w_c = w_oc + size_t(c) * size_t(ps * ps);
        for (uint ky = 0; ky < ps; ++ky) {
            const device float* row_in = img_c + size_t(y0 + ky) * size_t(p.img_size) + size_t(x0);
            const device bfloat* row_w = w_c + size_t(ky) * size_t(ps);
            for (uint kx = 0; kx < ps; ++kx) {
                acc = fma(row_in[kx], float(row_w[kx]), acc);
            }
        }
    }

    size_t out_idx = (size_t(oh) * size_t(p.grid_size) + size_t(ow)) * size_t(p.out_chans) + size_t(oc);
    out_hwc[out_idx] = bfloat(acc + float(pos_embed[out_idx]));
}

// ---------------------------------------------------------------------------
// 2. SAM Window Partition & Unpartition (H=128, W=128, ws=14 -> Hp=140, Wp=140, 100 windows)
//    Grid: (C, Wp, Hp) for partition, (C, W, H) for unpartition.
// ---------------------------------------------------------------------------

struct WindowParams {
    uint H;
    uint W;
    uint Hp;
    uint Wp;
    uint ws;
    uint C;
};

kernel void window_partition_bf16(
    const device bfloat* x [[buffer(0)]],
    device bfloat* windows [[buffer(1)]],
    constant WindowParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint wp = gid.y;
    uint hp = gid.z;
    if (c >= p.C || wp >= p.Wp || hp >= p.Hp) {
        return;
    }

    bfloat val = (hp < p.H && wp < p.W)
        ? x[(size_t(hp) * size_t(p.W) + size_t(wp)) * size_t(p.C) + size_t(c)]
        : bfloat(0.0f);

    uint nw_w = p.Wp / p.ws;
    uint win_h = hp / p.ws;
    uint win_w = wp / p.ws;
    uint lh = hp % p.ws;
    uint lw = wp % p.ws;
    uint win_idx = win_h * nw_w + win_w;
    size_t dst_tok = size_t(win_idx) * size_t(p.ws * p.ws) + size_t(lh * p.ws + lw);
    windows[dst_tok * size_t(p.C) + size_t(c)] = val;
}

kernel void window_unpartition_bf16(
    const device bfloat* windows [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant WindowParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint w = gid.y;
    uint h = gid.z;
    if (c >= p.C || w >= p.W || h >= p.H) {
        return;
    }

    uint nw_w = p.Wp / p.ws;
    uint win_h = h / p.ws;
    uint win_w = w / p.ws;
    uint lh = h % p.ws;
    uint lw = w % p.ws;
    uint win_idx = win_h * nw_w + win_w;
    size_t src_tok = size_t(win_idx) * size_t(p.ws * p.ws) + size_t(lh * p.ws + lw);
    out[(size_t(h) * size_t(p.W) + size_t(w)) * size_t(p.C) + size_t(c)] =
        windows[src_tok * size_t(p.C) + size_t(c)];
}

// ---------------------------------------------------------------------------
// 4. SAM Zero-Materialization Online-Softmax FlashAttention with Decomposed rel_pos_h/w!
//    Input `qkv`: [B, H*W, 3 * num_heads * head_dim] (exact Linear(768 -> 2304) output layout:
//                 for each token: [Q(768), K(768), V(768)], each split into 12 heads x 64 dim).
//    `rel_pos_h`: [2*H - 1, 64] bf16, `rel_pos_w`: [2*W - 1, 64] bf16.
//    Output `out`: [B, H*W, 768] bf16.
//
//    Each simdgroup (32 lanes, 2 dims/lane for head_dim=64) computes ONE (b, head, q_tok) row:
//      1. Precomputes `rel_h[kh] = dot(q, rel_pos_h[qh - kh + H - 1])` (only H <= 128 values!)
//         and `rel_w[kw] = dot(q, rel_pos_w[qw - kw + W - 1])` (only W <= 128 values!) into registers/TG!
//      2. Streams all K/V tokens with online softmax (m, l, acc[2]) — ZERO H*W x H*W matrix allocation!
//    Grid (threadgroups): (H*W, num_heads, B), Threadgroup: (32, 1, 1).
// ---------------------------------------------------------------------------

struct SamAttnParams {
    uint B;
    uint H;
    uint W;
    uint num_heads; // 12
    uint head_dim;  // 64
    float scale;    // 1 / sqrt(64) = 0.125
};

/// Tiled FlashAttention-2 with Decomposed Relative Positional Bias (`BQ=32, BK=32, D=64`)
/// using direct-device Metal 4 NAX (32x less DRAM traffic vs scalar 1-warp/query) or Metal 3
/// `simdgroup_float8x8`. Handles both SAM global (`128x128`) and windowed (`14x14`) blocks.
/// Grid (threadgroups): `(ceil(H*W / 32), num_heads, B)`, Threadgroup: `(128, 1, 1)`.
kernel void sam_flash_attn_relpos_bf16(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* rel_pos_h [[buffer(1)]],
    const device bfloat* rel_pos_w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant SamAttnParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint D = 64u;

    uint q_base = tgid.x * BQ;
    uint head = tgid.y;
    uint b = tgid.z;
    uint seq = p.H * p.W;
    if (q_base >= seq || head >= p.num_heads || b >= p.B) {
        return;
    }

    uint dim = p.num_heads * D;
    uint qkv_stride = 3u * dim;
    size_t batch_base = size_t(b) * size_t(seq) * size_t(qkv_stride);
    uint sg_q0 = sgitg * 8u;
    uint q_lim = min(BQ, seq - q_base);

    // Load each simdgroup's 8 query rows into registers for fast rel_pos_h / rel_pos_w dot products.
    float q0_reg[8];
    float q1_reg[8];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        uint qt = q_base + sg_q0 + r;
        if (qt < seq) {
            size_t q_off = batch_base + size_t(qt) * size_t(qkv_stride) + size_t(head * D);
            q0_reg[r] = float(qkv[q_off + lane]);
            q1_reg[r] = float(qkv[q_off + lane + 32u]);
        } else {
            q0_reg[r] = 0.0f;
            q1_reg[r] = 0.0f;
        }
    }

    // Decomposed relative positional bias cache:
    // - Global (H==128, W==128): all 32 queries share one qh = q_base >> 7; cache s_rel_w[32][128]
    //   in FP16 (8 KB) once, and compute s_rel_h_cur[32] (128 B) whenever kh changes (every 4 tiles).
    // - Windowed (H <= 16, W <= 16): cache both s_rel_h[32][16] and s_rel_w[32][16] (2 KB total).
    bool is_global_128 = (p.H == 128u && p.W == 128u);
    threadgroup half s_rel_buf[BQ * 128u]; // 8 KB (global: [32][128]; windowed: h[32][16] + w[32][16])
    threadgroup float s_rel_h_cur[BQ];

    if (is_global_128) {
        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_q0 + r;
            uint qw = (q_base + row) & 127u;
            for (uint kw = 0u; kw < 128u; ++kw) {
                uint rw_idx = qw + 127u - kw;
                const device bfloat* rp = rel_pos_w + size_t(rw_idx) * 64u;
                float d = simd_sum(fma(q0_reg[r], float(rp[lane]), q1_reg[r] * float(rp[lane + 32u])));
                if (lane == 0u) {
                    s_rel_buf[row * 128u + kw] = half(d);
                }
            }
        }
    } else {
        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_q0 + r;
            uint qt = q_base + row;
            if (qt < seq) {
                uint qh = qt / p.W;
                uint qw = qt % p.W;
                for (uint kh = 0u; kh < p.H; ++kh) {
                    uint rh_idx = qh + (p.H - 1u) - kh;
                    const device bfloat* rp = rel_pos_h + size_t(rh_idx) * 64u;
                    float d = simd_sum(fma(q0_reg[r], float(rp[lane]), q1_reg[r] * float(rp[lane + 32u])));
                    if (lane == 0u) {
                        s_rel_buf[row * 16u + kh] = half(d);
                    }
                }
                for (uint kw = 0u; kw < p.W; ++kw) {
                    uint rw_idx = qw + (p.W - 1u) - kw;
                    const device bfloat* rp = rel_pos_w + size_t(rw_idx) * 64u;
                    float d = simd_sum(fma(q0_reg[r], float(rp[lane]), q1_reg[r] * float(rp[lane + 32u])));
                    if (lane == 0u) {
                        s_rel_buf[BQ * 16u + row * 16u + kw] = half(d);
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if __METAL_VERSION__ >= 400
    using DevBf16T = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16T = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    device bfloat* q_ptr = const_cast<device bfloat*>(qkv)
        + batch_base + size_t(q_base) * size_t(qkv_stride) + size_t(head * D);
    auto tQ = DevBf16T(q_ptr, dextents<int, 2>(int(D), int(q_lim)), array<int, 2>{1, int(qkv_stride)});

    constexpr auto desc_qk = matmul2d_descriptor(
        int(BQ), int(BK), int(D),
        false, true, true,
        matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        int(BQ), int(D), int(BK),
        false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, metal::execution_simdgroups<4>> mm_qk;
    matmul2d<desc_pv, metal::execution_simdgroups<4>> mm_pv;

    auto sT = mm_qk.template get_destination_cooperative_tensor<DevBf16T, DevBf16T, float>();
    auto oT = mm_pv.template get_destination_cooperative_tensor<TgBf16T, DevBf16T, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            oT[i] = 0.0f;
        }
    }

    threadgroup float sS[BQ * BK];
    threadgroup bfloat sP[BQ * BK];
    threadgroup float sAlpha[BQ];
    threadgroup float sInvSum[BQ];

    float rmax[8];
    float rsum[8];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        rmax[r] = -INFINITY;
        rsum[r] = 0.0f;
    }

    auto tP = TgBf16T(sP, dextents<int, 2>(int(BK), int(BQ)), array<int, 2>{1, int(BK)});
    uint qh_global = q_base >> 7;

    for (uint k_base = 0u; k_base < seq; k_base += BK) {
        uint k_lim = min(BK, seq - k_base);
        if (is_global_128 && ((k_base & 127u) == 0u)) {
            uint kh = k_base >> 7;
            uint rh_idx = qh_global + 127u - kh;
            const device bfloat* rp = rel_pos_h + size_t(rh_idx) * 64u;
            float r0 = float(rp[lane]);
            float r1 = float(rp[lane + 32u]);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 8u; ++r) {
                float d = simd_sum(fma(q0_reg[r], r0, q1_reg[r] * r1));
                if (lane == 0u) {
                    s_rel_h_cur[sg_q0 + r] = d;
                }
            }
        }

        device bfloat* k_ptr = const_cast<device bfloat*>(qkv)
            + batch_base + size_t(k_base) * size_t(qkv_stride) + size_t(dim) + size_t(head * D);
        device bfloat* v_ptr = k_ptr + size_t(dim);
        auto tK = DevBf16T(k_ptr, dextents<int, 2>(int(D), int(k_lim)), array<int, 2>{1, int(qkv_stride)});
        auto tV = DevBf16T(v_ptr, dextents<int, 2>(int(D), int(k_lim)), array<int, 2>{1, int(qkv_stride)});

        mm_qk.run(tQ, tK, sT);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) {
                auto coord = sT.get_multidimensional_index(i);
                sS[uint(coord[1]) * BK + uint(coord[0])] = sT[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint kw_base = k_base & 127u;
        uint k_tok = k_base + lane;
        uint kh_w = (!is_global_128 && lane < k_lim) ? (k_tok / p.W) : 0u;
        uint kw_w = (!is_global_128 && lane < k_lim) ? (k_tok % p.W) : 0u;

        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_q0 + r;
            float sc = -INFINITY;
            if (lane < k_lim) {
                float rel = is_global_128
                    ? (s_rel_h_cur[row] + float(s_rel_buf[row * 128u + kw_base + lane]))
                    : (float(s_rel_buf[row * 16u + kh_w]) + float(s_rel_buf[BQ * 16u + row * 16u + kw_w]));
                sc = fma(sS[row * BK + lane], p.scale, rel);
            }
            float tile_max = simd_max(sc);
            float new_max = max(rmax[r], tile_max);
            float a = (k_base == 0u) ? 0.0f : exp(rmax[r] - new_max);
            float pv = (lane < k_lim) ? exp(sc - new_max) : 0.0f;
            float p_sum = simd_sum(pv);
            rsum[r] = fma(rsum[r], a, p_sum);
            rmax[r] = new_max;
            if (lane == 0u) sAlpha[row] = a;
            sP[row * BK + lane] = bfloat(pv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_base > 0u) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) {
                    auto coord = oT.get_multidimensional_index(i);
                    oT[i] *= sAlpha[uint(coord[1])];
                }
            }
        }
        mm_pv.run(tP, tV, oT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            sInvSum[sg_q0 + r] = (rsum[r] > 0.0f) ? (1.0f / rsum[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* out_base = out
        + (size_t(b) * size_t(seq) + size_t(q_base)) * size_t(dim) + size_t(head * D);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto coord = oT.get_multidimensional_index(i);
            uint qr = uint(coord[1]);
            uint d = uint(coord[0]);
            if (q_base + qr < seq && d < D) {
                out_base[size_t(qr) * size_t(dim) + size_t(d)] = bfloat(oT[i] * sInvSum[qr]);
            }
        }
    }
#else
    // Metal 3 tiled fallback using register Q/O and shared K/V [BK=32, D=64] (8 KB TG for K/V)
    threadgroup float sKV[BK * D];
    uint tid = sgitg * 32u + lane;
    float o0[8] = {0,0,0,0,0,0,0,0};
    float o1[8] = {0,0,0,0,0,0,0,0};
    float rmax[8];
    float rsum[8];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 8u; ++r) {
        rmax[r] = -INFINITY;
        rsum[r] = 0.0f;
    }
    uint qh_global = q_base >> 7;
    for (uint k_base = 0u; k_base < seq; k_base += BK) {
        uint k_lim = min(BK, seq - k_base);
        if (is_global_128 && ((k_base & 127u) == 0u)) {
            uint kh = k_base >> 7;
            uint rh_idx = qh_global + 127u - kh;
            const device bfloat* rp = rel_pos_h + size_t(rh_idx) * 64u;
            float r0 = float(rp[lane]), r1 = float(rp[lane + 32u]);
            for (uint r = 0u; r < 8u; ++r) {
                float d = simd_sum(fma(q0_reg[r], r0, q1_reg[r] * r1));
                if (lane == 0u) s_rel_h_cur[sg_q0 + r] = d;
            }
        }
        // Load K tile
        for (uint idx = tid; idx < BK * D; idx += 128u) {
            uint kk = idx >> 6, dd = idx & 63u;
            size_t k_off = batch_base + size_t(k_base + kk) * size_t(qkv_stride) + size_t(dim) + size_t(head * D) + size_t(dd);
            sKV[idx] = (kk < k_lim) ? float(qkv[k_off]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float scores[8];
        uint kw_base = k_base & 127u;
        float alpha_r[8];
        float p_cache[8][BK];
        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_q0 + r;
            float sc_max = rmax[r];
            for (uint kk = 0u; kk < k_lim; ++kk) {
                float k0 = sKV[kk * D + lane], k1 = sKV[kk * D + lane + 32u];
                float dot_qk = simd_sum(fma(q0_reg[r], k0, q1_reg[r] * k1)) * p.scale;
                uint k_tok = k_base + kk;
                float rel = is_global_128
                    ? (s_rel_h_cur[row] + float(s_rel_buf[row * 128u + kw_base + kk]))
                    : (float(s_rel_buf[row * 16u + (k_tok / p.W)]) + float(s_rel_buf[BQ * 16u + row * 16u + (k_tok % p.W)]));
                float sc = dot_qk + rel;
                p_cache[r][kk] = sc;
                sc_max = max(sc_max, sc);
            }
            float a = (k_base == 0u) ? 0.0f : exp(rmax[r] - sc_max);
            alpha_r[r] = a;
            o0[r] *= a; o1[r] *= a;
            float s = rsum[r] * a;
            for (uint kk = 0u; kk < k_lim; ++kk) {
                float pv = exp(p_cache[r][kk] - sc_max);
                p_cache[r][kk] = pv;
                s += pv;
            }
            rmax[r] = sc_max;
            rsum[r] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load V tile
        for (uint idx = tid; idx < BK * D; idx += 128u) {
            uint kk = idx >> 6, dd = idx & 63u;
            size_t v_off = batch_base + size_t(k_base + kk) * size_t(qkv_stride) + size_t(2u * dim) + size_t(head * D) + size_t(dd);
            sKV[idx] = (kk < k_lim) ? float(qkv[v_off]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < k_lim; ++kk) {
            float v0 = sKV[kk * D + lane], v1 = sKV[kk * D + lane + 32u];
            for (uint r = 0u; r < 8u; ++r) {
                float pv = p_cache[r][kk];
                o0[r] = fma(pv, v0, o0[r]);
                o1[r] = fma(pv, v1, o1[r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0u; r < 8u; ++r) {
        uint qt = q_base + sg_q0 + r;
        if (qt < seq) {
            float inv_l = (rsum[r] > 0.0f) ? (1.0f / rsum[r]) : 0.0f;
            size_t out_off = (size_t(b) * size_t(seq) + size_t(qt)) * size_t(dim) + size_t(head * D);
            out[out_off + lane] = bfloat(o0[r] * inv_l);
            out[out_off + lane + 32u] = bfloat(o1[r] * inv_l);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 4. CLIP-L-14 Embeddings Prep, QuickGELU & Vision Token Packing
// ---------------------------------------------------------------------------

struct ClipEmbedParams {
    uint num_patches; // 1024
    uint dim;         // 1024
};

kernel void clip_embeddings_prep_bf16(
    const device bfloat* sam_hwc [[buffer(0)]],     // [1024, 1024]
    const device bfloat* cls_embed [[buffer(1)]],   // [1024]
    const device bfloat* pos_embed [[buffer(2)]],   // [1025, 1024] pre-interpolated
    device bfloat* out [[buffer(3)]],               // [1025, 1024]
    constant ClipEmbedParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint tok = gid.y;
    if (d >= p.dim || tok > p.num_patches) {
        return;
    }
    bfloat base_val = (tok == 0)
        ? cls_embed[d]
        : sam_hwc[size_t(tok - 1) * size_t(p.dim) + size_t(d)];
    size_t out_idx = size_t(tok) * size_t(p.dim) + size_t(d);
    out[out_idx] = bfloat(float(base_val) + float(pos_embed[out_idx]));
}

kernel void quick_gelu_bf16(
    device bfloat* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) {
        return;
    }
    float v = float(x[gid]);
    x[gid] = bfloat(v / (1.0f + exp(-1.702f * v)));
}

// Packs projector output [32, 32, 1280] + image_newline [1280] per row + view_seperator [1280]
// -> vis_tokens [1057, 1280]. Grid: (1280, 1057, 1).
struct PackVisParams {
    uint grid; // 32
    uint dim;  // 1280
};

kernel void pack_vis_tokens_bf16(
    const device bfloat* proj [[buffer(0)]],           // [1024, 1280]
    const device bfloat* image_newline [[buffer(1)]],  // [1280]
    const device bfloat* view_sep [[buffer(2)]],       // [1280]
    device bfloat* vis_tokens [[buffer(3)]],           // [1057, 1280]
    constant PackVisParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint tok = gid.y;
    uint row_stride = p.grid + 1; // 33
    uint total = p.grid * row_stride + 1; // 1057
    if (d >= p.dim || tok >= total) {
        return;
    }

    bfloat v;
    if (tok == total - 1) {
        v = view_sep[d];
    } else {
        uint r = tok / row_stride;
        uint c = tok % row_stride;
        if (c == p.grid) {
            v = image_newline[d];
        } else {
            v = proj[size_t(r * p.grid + c) * size_t(p.dim) + size_t(d)];
        }
    }
    vis_tokens[size_t(tok) * size_t(p.dim) + size_t(d)] = v;
}

// ============================================================================
// DeepseekV2 64-Expert Top-6 Softmax MoE Kernels (consolidated from moe_ops.metal)
// ============================================================================

struct MoeParams {
    uint S;
    uint D;     // 1280
    uint I;     // 896
    uint E;     // 64
    uint top_k; // 6
    uint G;     // 64 (for Q4/Q8)
};

// ---------------------------------------------------------------------------
// Fused Router MatVec + FP32 Softmax + Greedy Top-6 Selection
// (SwiGLU / split SwiGLU are shared via `tensa-ops` `SharedDenseBf16Ops`.)
//    Single threadgroup per token (64 threads: 2 simdgroups, 1 thread per expert!).
//    Grid (threadgroups): (S, 1, 1), Threadgroup: (64, 1, 1).
// ---------------------------------------------------------------------------

kernel void moe_router_topk6_softmax_bf16(
    const device bfloat* x [[buffer(0)]],        // [S, 1280]
    const device bfloat* gate_w [[buffer(1)]],   // [64, 1280]
    device uint* topk_idx [[buffer(2)]],         // [S, 6]
    device float* topk_w [[buffer(3)]],          // [S, 6]
    constant MoeParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]
) {
    uint s = tgid;
    if (s >= p.S || tid >= p.E) {
        return;
    }

    const device bfloat4* xs = reinterpret_cast<const device bfloat4*>(x + size_t(s) * size_t(p.D));
    const device bfloat4* ws = reinterpret_cast<const device bfloat4*>(gate_w + size_t(tid) * size_t(p.D));
    uint d4 = p.D / 4;
    float acc = 0.0f;
    for (uint i = 0; i < d4; ++i) {
        bfloat4 xv = xs[i];
        bfloat4 wv = ws[i];
        acc = fma(float(xv.x), float(wv.x), fma(float(xv.y), float(wv.y),
              fma(float(xv.z), float(wv.z), fma(float(xv.w), float(wv.w), acc))));
    }

    threadgroup float s_logits[64];
    s_logits[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread 0 computes exact FP32 softmax over 64 values and picks top-6 greedily.
    if (tid == 0) {
        float mx = s_logits[0];
        for (uint e = 1; e < p.E; ++e) {
            mx = max(mx, s_logits[e]);
        }
        float denom = 0.0f;
        for (uint e = 0; e < p.E; ++e) {
            float v = exp(s_logits[e] - mx);
            s_logits[e] = v;
            denom += v;
        }
        float inv_d = 1.0f / denom;
        for (uint e = 0; e < p.E; ++e) {
            s_logits[e] *= inv_d;
        }

        for (uint k = 0; k < p.top_k; ++k) {
            uint best_e = 0;
            float best_v = -1.0f;
            for (uint e = 0; e < p.E; ++e) {
                float v = s_logits[e];
                if (v > best_v) {
                    best_v = v;
                    best_e = e;
                }
            }
            topk_idx[size_t(s) * size_t(p.top_k) + size_t(k)] = best_e;
            topk_w[size_t(s) * size_t(p.top_k) + size_t(k)] = best_v;
            s_logits[best_e] = -2.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Fused Routed MoE Gate + Up + SwiGLU (Q8 only; BF16 and Q4 are shared via
//    `tensa-ops` `moe_swiglu_gate_up_{bf16,q4}`!)
//    Grid: (32, ceil(I / 2), S * top_k), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void moe_gate_up_swiglu_q8(
    const device bfloat* x [[buffer(0)]],
    const device uchar* gate_q [[buffer(1)]],
    const device bfloat* gate_s [[buffer(2)]],
    const device bfloat* gate_b [[buffer(3)]],
    const device uchar* up_q [[buffer(4)]],
    const device bfloat* up_s [[buffer(5)]],
    const device bfloat* up_b [[buffer(6)]],
    const device uint* topk_idx [[buffer(7)]],
    device bfloat* inter [[buffer(8)]],
    constant MoeParams& p [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 2;
    uint i0 = gid.y * NR;
    uint sk = gid.z;
    if (i0 >= p.I || sk >= p.S * p.top_k) {
        return;
    }

    uint s = sk / p.top_k;
    uint e = topk_idx[sk];
    uint n_groups = p.D / 64;

    const device bfloat* xs = x + size_t(s) * size_t(p.D);
    size_t e_row_base = size_t(e) * size_t(p.I);

    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    for (uint g = lane >> 3; g < n_groups; g += 4) {
        uint d = g * 64 + (lane & 7u) * 8;
        const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(xs + d);
        bfloat4 x0 = xp[0], x1 = xp[1];
        float xv0 = float(x0.x), xv1 = float(x0.y), xv2 = float(x0.z), xv3 = float(x0.w);
        float xv4 = float(x1.x), xv5 = float(x1.y), xv6 = float(x1.z), xv7 = float(x1.w);
        float xsum = (xv0 + xv1 + xv2 + xv3) + (xv4 + xv5 + xv6 + xv7);

        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            size_t row = e_row_base + size_t(min(i0 + r, p.I - 1));
            size_t q_off = row * size_t(p.D) + size_t(d);
            size_t g_off = row * size_t(n_groups) + size_t(g);

            const device uchar4* gp = reinterpret_cast<const device uchar4*>(gate_q + q_off);
            uchar4 ga = gp[0], gb = gp[1];
            float gdot = fma(xv0, float(ga.x), fma(xv1, float(ga.y), fma(xv2, float(ga.z),
                         fma(xv3, float(ga.w), fma(xv4, float(gb.x), fma(xv5, float(gb.y),
                         fma(xv6, float(gb.z), xv7 * float(gb.w))))))));
            g_acc[r] = fma(float(gate_s[g_off]), gdot, fma(float(gate_b[g_off]), xsum, g_acc[r]));

            const device uchar4* up = reinterpret_cast<const device uchar4*>(up_q + q_off);
            uchar4 ua = up[0], ub = up[1];
            float udot = fma(xv0, float(ua.x), fma(xv1, float(ua.y), fma(xv2, float(ua.z),
                         fma(xv3, float(ua.w), fma(xv4, float(ub.x), fma(xv5, float(ub.y),
                         fma(xv6, float(ub.z), xv7 * float(ub.w))))))));
            u_acc[r] = fma(float(up_s[g_off]), udot, fma(float(up_b[g_off]), xsum, u_acc[r]));
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float gv = simd_sum(g_acc[r]);
        float uv = simd_sum(u_acc[r]);
        uint row = i0 + r;
        if (lane == 0 && row < p.I) {
            float silu = gv / (1.0f + exp(-gv));
            inter[size_t(sk) * size_t(p.I) + size_t(row)] = bfloat(silu * uv);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Routed MoE Down + Weighted Combine + Shared Output + Residual Add
//    (Q8 only; BF16 and Q4 are shared via `tensa-ops` `moe_swiglu_down_reduce_{bf16,q4}`!)
//    Grid: (32, ceil(D / 4), S), Threadgroup: (32, 4, 1).
// ---------------------------------------------------------------------------

kernel void moe_down_combine_q8(
    const device bfloat* inter [[buffer(0)]],
    const device uchar* down_q [[buffer(1)]],
    const device bfloat* down_s [[buffer(2)]],
    const device bfloat* down_b [[buffer(3)]],
    const device uint* topk_idx [[buffer(4)]],
    const device float* topk_w [[buffer(5)]],
    const device bfloat* shared_out [[buffer(6)]],
    device bfloat* hidden [[buffer(7)]],
    constant MoeParams& p [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 gid [[thread_position_in_grid]]
) {
    constexpr uint NR = 4;
    uint d0 = gid.y * NR;
    uint s = gid.z;
    if (d0 >= p.D || s >= p.S) {
        return;
    }

    uint n_groups = p.I / 64; // 14
    float tot[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0; k < p.top_k; ++k) {
        uint sk = s * p.top_k + k;
        uint e = topk_idx[sk];
        float wk = topk_w[sk];
        const device bfloat* inp = inter + size_t(sk) * size_t(p.I);
        size_t e_row_base = size_t(e) * size_t(p.D);

        float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint g = lane >> 3; g < n_groups; g += 4) {
            uint i = g * 64 + (lane & 7u) * 8;
            const device bfloat4* ip = reinterpret_cast<const device bfloat4*>(inp + i);
            bfloat4 v0 = ip[0], v1 = ip[1];
            float iv0 = float(v0.x), iv1 = float(v0.y), iv2 = float(v0.z), iv3 = float(v0.w);
            float iv4 = float(v1.x), iv5 = float(v1.y), iv6 = float(v1.z), iv7 = float(v1.w);
            float isum = (iv0 + iv1 + iv2 + iv3) + (iv4 + iv5 + iv6 + iv7);

            #pragma clang loop unroll(full)
            for (uint r = 0; r < NR; ++r) {
                size_t row = e_row_base + size_t(min(d0 + r, p.D - 1));
                const device uchar4* wp = reinterpret_cast<const device uchar4*>(down_q + row * size_t(p.I) + size_t(i));
                uchar4 a = wp[0], b = wp[1];
                float dot = fma(iv0, float(a.x), fma(iv1, float(a.y), fma(iv2, float(a.z),
                            fma(iv3, float(a.w), fma(iv4, float(b.x), fma(iv5, float(b.y),
                            fma(iv6, float(b.z), iv7 * float(b.w))))))));
                size_t g_off = row * size_t(n_groups) + size_t(g);
                acc[r] = fma(float(down_s[g_off]), dot, fma(float(down_b[g_off]), isum, acc[r]));
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < NR; ++r) {
            tot[r] = fma(wk, acc[r], tot[r]);
        }
    }

    #pragma clang loop unroll(full)
    for (uint r = 0; r < NR; ++r) {
        float val = simd_sum(tot[r]);
        uint col = d0 + r;
        if (lane == 0 && col < p.D) {
            size_t idx = size_t(s) * size_t(p.D) + size_t(col);
            hidden[idx] = bfloat(float(hidden[idx]) + float(shared_out[idx]) + val);
        }
    }
}
// ---------------------------------------------------------------------------
// 5. GPU Grouped-GEMM MoE Prefill (32x weight reuse via Metal 4 NAX / Metal 3 simdgroup_matrix!)
//    Eliminates 100x redundant expert weight DRAM reads on prefill (S ~ 1060).
// ---------------------------------------------------------------------------

/// Groups `S * top_k` routed assignments by expert `0..E-1` deterministically without atomics.
/// Grid: `(1, 1, 1)`, TG: `(64, 1, 1)` (1 thread per expert).
kernel void moe_group_tokens(
    const device uint* topk_idx [[buffer(0)]],
    device uint* expert_offsets [[buffer(1)]], // [E + 1]
    device uint* sorted_tokens [[buffer(2)]],  // [S * top_k] -> s_idx
    device uint* inv_map [[buffer(3)]],        // [S * top_k] -> grouped_pos
    constant MoeParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint total = p.S * p.top_k;
    uint cnt = 0u;
    if (tid < p.E) {
        for (uint sk = 0u; sk < total; ++sk) {
            if (topk_idx[sk] == tid) ++cnt;
        }
    }
    threadgroup uint s_cnt[64];
    s_cnt[tid] = cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            expert_offsets[e] = acc;
            uint c = s_cnt[e];
            s_cnt[e] = acc;
            acc += c;
        }
        expert_offsets[p.E] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.E) {
        uint pos = s_cnt[tid];
        for (uint sk = 0u; sk < total; ++sk) {
            if (topk_idx[sk] == tid) {
                sorted_tokens[pos] = sk / p.top_k;
                inv_map[sk] = pos;
                ++pos;
            }
        }
    }
}

/// Scatters & combines grouped expert outputs with `shared_out` into `hidden` (in-place residual).
/// Grid: `(D, S, 1)`.
kernel void moe_scatter_combine_bf16(
    const device bfloat* down_grouped [[buffer(0)]],
    const device uint* inv_map [[buffer(1)]],
    const device float* topk_w [[buffer(2)]],
    const device bfloat* shared_out [[buffer(3)]],
    device bfloat* hidden [[buffer(4)]],
    constant MoeParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.D || s >= p.S) return;
    size_t idx = size_t(s) * size_t(p.D) + size_t(d);
    float acc = float(hidden[idx]) + float(shared_out[idx]);
    for (uint k = 0u; k < p.top_k; ++k) {
        uint sk = s * p.top_k + k;
        uint pos = inv_map[sk];
        acc = fma(topk_w[sk], float(down_grouped[size_t(pos) * size_t(p.D) + size_t(d)]), acc);
    }
    hidden[idx] = bfloat(acc);
}

#if __METAL_VERSION__ >= 400
template <int BITS>
static inline void dequant_tile_32x64(
    const device uchar* W_q,
    const device bfloat* scales,
    const device bfloat* biases,
    threadgroup bfloat* sB,
    size_t row_base,
    uint col0,
    uint n_dim,
    uint k_dim,
    uint g,
    uint tid
) {
    constexpr uint BK = 64u;
    uint n_groups = k_dim / 64u;
    uint k_bytes = (BITS == 8) ? k_dim : (k_dim >> 1);
    uint r = tid >> 2;
    uint chunk = (tid & 3u) << 4;
    uint gn = col0 + r;
    uint k0 = g * BK;
    threadgroup bfloat* dst = sB + r * BK + chunk;
    if (gn < n_dim) {
        size_t full_row = row_base + size_t(gn);
        size_t gidx = full_row * size_t(n_groups) + size_t(g);
        float sc = float(scales[gidx]);
        float zr = float(biases[gidx]);
        if (BITS == 8) {
            const device uchar4* qp = reinterpret_cast<const device uchar4*>(
                W_q + full_row * size_t(k_bytes) + size_t(k0 + chunk)
            );
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                uchar4 qv = qp[j];
                dst[j * 4u + 0u] = bfloat(fma(float(qv.x), sc, zr));
                dst[j * 4u + 1u] = bfloat(fma(float(qv.y), sc, zr));
                dst[j * 4u + 2u] = bfloat(fma(float(qv.z), sc, zr));
                dst[j * 4u + 3u] = bfloat(fma(float(qv.w), sc, zr));
            }
        } else {
            const device uint* qp = reinterpret_cast<const device uint*>(
                W_q + full_row * size_t(k_bytes) + size_t((k0 + chunk) >> 1)
            );
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                uint pv = qp[j];
                dst[j * 8u + 0u] = bfloat(fma(float( pv        & 0xFu), sc, zr));
                dst[j * 8u + 1u] = bfloat(fma(float((pv >>  4) & 0xFu), sc, zr));
                dst[j * 8u + 2u] = bfloat(fma(float((pv >>  8) & 0xFu), sc, zr));
                dst[j * 8u + 3u] = bfloat(fma(float((pv >> 12) & 0xFu), sc, zr));
                dst[j * 8u + 4u] = bfloat(fma(float((pv >> 16) & 0xFu), sc, zr));
                dst[j * 8u + 5u] = bfloat(fma(float((pv >> 20) & 0xFu), sc, zr));
                dst[j * 8u + 6u] = bfloat(fma(float((pv >> 24) & 0xFu), sc, zr));
                dst[j * 8u + 7u] = bfloat(fma(float((pv >> 28) & 0xFu), sc, zr));
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) dst[j] = bfloat(0.0f);
    }
}
#endif

// BITS == 0: BF16 weights (gate_w / up_w); BITS in {4, 8}: affine quantized weights.
template <int BITS>
static inline void moe_grouped_gate_up_swiglu_impl(
    const device bfloat* x_grouped,
    const device bfloat* gate_bf16, const device uchar* gate_q, const device bfloat* gate_s, const device bfloat* gate_b,
    const device bfloat* up_bf16, const device uchar* up_q, const device bfloat* up_s, const device bfloat* up_b,
    const device uint* expert_offsets, device bfloat* inter_grouped,
    constant MoeParams& p, uint3 tgid, uint sgitg, uint lane, threadgroup bfloat* sB
) {
    constexpr uint BM = 32u, BN = 32u, BK = 64u;
    uint e = tgid.z;
    if (e >= p.E) return;
    uint off = expert_offsets[e], cnt = expert_offsets[e + 1u] - off;
    uint local_m0 = tgid.y * BM, col0 = tgid.x * BN;
    if (local_m0 >= cnt || col0 >= p.I) return;
    uint m_rem = min(BM, cnt - local_m0), n_rem = min(BN, p.I - col0);
    uint tid = sgitg * 32u + lane;
    size_t e_row_base = size_t(e) * size_t(p.I);
    uint n_groups = p.D / 64u;

#if __METAL_VERSION__ >= 400
    using DevBf16T = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16T = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(int(BM), int(BN), int(BK), false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroups<4>> mm;
    device bfloat* x_base = const_cast<device bfloat*>(x_grouped) + size_t(off + local_m0) * size_t(p.D);
    if (BITS == 0) {
        auto cG = mm.template get_destination_cooperative_tensor<DevBf16T, DevBf16T, float>();
        auto cU = mm.template get_destination_cooperative_tensor<DevBf16T, DevBf16T, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        device bfloat* g_base = const_cast<device bfloat*>(gate_bf16) + (e_row_base + size_t(col0)) * size_t(p.D);
        device bfloat* u_base = const_cast<device bfloat*>(up_bf16) + (e_row_base + size_t(col0)) * size_t(p.D);
        for (uint k0 = 0u; k0 < p.D; k0 += BK) {
            int k_rem = int(min(BK, p.D - k0));
            auto tA = DevBf16T(x_base + k0, dextents<int, 2>(k_rem, int(m_rem)), array<int, 2>{1, int(p.D)});
            auto tG = DevBf16T(g_base + k0, dextents<int, 2>(k_rem, int(n_rem)), array<int, 2>{1, int(p.D)});
            auto tU = DevBf16T(u_base + k0, dextents<int, 2>(k_rem, int(n_rem)), array<int, 2>{1, int(p.D)});
            mm.run(tA, tG, cG);
            mm.run(tA, tU, cU);
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) {
            auto coord = cG.get_multidimensional_index(i);
            uint lm = uint(coord[1]), gn = col0 + uint(coord[0]);
            if (lm < m_rem && gn < p.I) {
                float gv = cG[i];
                inter_grouped[size_t(off + local_m0 + lm) * size_t(p.I) + size_t(gn)] = bfloat((gv / (1.0f + exp(-gv))) * cU[i]);
            }
        }
    } else {
        auto cG = mm.template get_destination_cooperative_tensor<DevBf16T, TgBf16T, float>();
        auto cU = mm.template get_destination_cooperative_tensor<DevBf16T, TgBf16T, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        auto tB = TgBf16T(sB, dextents<int, 2>(int(BK), int(n_rem)), array<int, 2>{1, int(BK)});
        for (uint g = 0u; g < n_groups; ++g) {
            auto tA = DevBf16T(x_base + g * BK, dextents<int, 2>(int(BK), int(m_rem)), array<int, 2>{1, int(p.D)});
            dequant_tile_32x64<BITS>(gate_q, gate_s, gate_b, sB, e_row_base, col0, p.I, p.D, g, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(tA, tB, cG);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dequant_tile_32x64<BITS>(up_q, up_s, up_b, sB, e_row_base, col0, p.I, p.D, g, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            mm.run(tA, tB, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) {
            auto coord = cG.get_multidimensional_index(i);
            uint lm = uint(coord[1]), gn = col0 + uint(coord[0]);
            if (lm < m_rem && gn < p.I) {
                float gv = cG[i];
                inter_grouped[size_t(off + local_m0 + lm) * size_t(p.I) + size_t(gn)] = bfloat((gv / (1.0f + exp(-gv))) * cU[i]);
            }
        }
    }
#else
    uint k_bytes = (BITS == 8) ? p.D : (p.D >> 1);
    for (uint idx = tid; idx < m_rem * n_rem; idx += 128u) {
        uint lm = idx / n_rem, ln = idx % n_rem;
        const device bfloat* xr = x_grouped + size_t(off + local_m0 + lm) * size_t(p.D);
        size_t full_row = e_row_base + size_t(col0 + ln);
        float gv = 0.0f, uv = 0.0f;
        if (BITS == 0) {
            size_t wrow = full_row * size_t(p.D);
            for (uint k = 0u; k < p.D; ++k) { float xv = float(xr[k]); gv = fma(xv, float(gate_bf16[wrow + k]), gv); uv = fma(xv, float(up_bf16[wrow + k]), uv); }
        } else {
            for (uint g = 0u; g < n_groups; ++g) {
                size_t gidx = full_row * size_t(n_groups) + size_t(g);
                float gs = float(gate_s[gidx]), gb = float(gate_b[gidx]), us = float(up_s[gidx]), ub = float(up_b[gidx]);
                for (uint kk = 0u; kk < 64u; ++kk) {
                    uint k = g * 64u + kk;
                    float xv = float(xr[k]);
                    float gw = (BITS == 8) ? fma(float(gate_q[full_row * size_t(k_bytes) + k]), gs, gb)
                                           : fma(float(((k & 1u) == 0u) ? (gate_q[full_row * size_t(k_bytes) + (k >> 1)] & 0xFu) : (gate_q[full_row * size_t(k_bytes) + (k >> 1)] >> 4)), gs, gb);
                    float uw = (BITS == 8) ? fma(float(up_q[full_row * size_t(k_bytes) + k]), us, ub)
                                           : fma(float(((k & 1u) == 0u) ? (up_q[full_row * size_t(k_bytes) + (k >> 1)] & 0xFu) : (up_q[full_row * size_t(k_bytes) + (k >> 1)] >> 4)), us, ub);
                    gv = fma(xv, gw, gv); uv = fma(xv, uw, uv);
                }
            }
        }
        inter_grouped[size_t(off + local_m0 + lm) * size_t(p.I) + size_t(col0 + ln)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
    }
#endif
}

template <int BITS>
static inline void moe_grouped_down_impl(
    const device bfloat* inter_grouped,
    const device bfloat* down_bf16, const device uchar* down_q, const device bfloat* down_s, const device bfloat* down_b,
    const device uint* expert_offsets, device bfloat* down_grouped,
    constant MoeParams& p, uint3 tgid, uint sgitg, uint lane, threadgroup bfloat* sB
) {
    constexpr uint BM = 32u, BN = 32u, BK = 64u;
    uint e = tgid.z;
    if (e >= p.E) return;
    uint off = expert_offsets[e], cnt = expert_offsets[e + 1u] - off;
    uint local_m0 = tgid.y * BM, col0 = tgid.x * BN;
    if (local_m0 >= cnt || col0 >= p.D) return;
    uint m_rem = min(BM, cnt - local_m0), n_rem = min(BN, p.D - col0);
    uint tid = sgitg * 32u + lane;
    size_t e_row_base = size_t(e) * size_t(p.D);
    uint n_groups = p.I / 64u;

#if __METAL_VERSION__ >= 400
    using DevBf16T = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16T = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(int(BM), int(BN), int(BK), false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroups<4>> mm;
    device bfloat* x_base = const_cast<device bfloat*>(inter_grouped) + size_t(off + local_m0) * size_t(p.I);
    if (BITS == 0) {
        auto cD = mm.template get_destination_cooperative_tensor<DevBf16T, DevBf16T, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cD.get_capacity(); ++i) if (cD.is_valid_element(i)) cD[i] = 0.0f;
        device bfloat* w_base = const_cast<device bfloat*>(down_bf16) + (e_row_base + size_t(col0)) * size_t(p.I);
        for (uint k0 = 0u; k0 < p.I; k0 += BK) {
            int k_rem = int(min(BK, p.I - k0));
            auto tA = DevBf16T(x_base + k0, dextents<int, 2>(k_rem, int(m_rem)), array<int, 2>{1, int(p.I)});
            auto tW = DevBf16T(w_base + k0, dextents<int, 2>(k_rem, int(n_rem)), array<int, 2>{1, int(p.I)});
            mm.run(tA, tW, cD);
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cD.get_capacity(); ++i) if (cD.is_valid_element(i)) {
            auto coord = cD.get_multidimensional_index(i);
            uint lm = uint(coord[1]), gn = col0 + uint(coord[0]);
            if (lm < m_rem && gn < p.D) down_grouped[size_t(off + local_m0 + lm) * size_t(p.D) + size_t(gn)] = bfloat(cD[i]);
        }
    } else {
        auto cD = mm.template get_destination_cooperative_tensor<DevBf16T, TgBf16T, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cD.get_capacity(); ++i) if (cD.is_valid_element(i)) cD[i] = 0.0f;
        auto tB = TgBf16T(sB, dextents<int, 2>(int(BK), int(n_rem)), array<int, 2>{1, int(BK)});
        for (uint g = 0u; g < n_groups; ++g) {
            dequant_tile_32x64<BITS>(down_q, down_s, down_b, sB, e_row_base, col0, p.D, p.I, g, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = DevBf16T(x_base + g * BK, dextents<int, 2>(int(BK), int(m_rem)), array<int, 2>{1, int(p.I)});
            mm.run(tA, tB, cD);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < cD.get_capacity(); ++i) if (cD.is_valid_element(i)) {
            auto coord = cD.get_multidimensional_index(i);
            uint lm = uint(coord[1]), gn = col0 + uint(coord[0]);
            if (lm < m_rem && gn < p.D) down_grouped[size_t(off + local_m0 + lm) * size_t(p.D) + size_t(gn)] = bfloat(cD[i]);
        }
    }
#else
    uint k_bytes = (BITS == 8) ? p.I : (p.I >> 1);
    for (uint idx = tid; idx < m_rem * n_rem; idx += 128u) {
        uint lm = idx / n_rem, ln = idx % n_rem;
        const device bfloat* xr = inter_grouped + size_t(off + local_m0 + lm) * size_t(p.I);
        size_t full_row = e_row_base + size_t(col0 + ln);
        float acc = 0.0f;
        if (BITS == 0) {
            size_t wrow = full_row * size_t(p.I);
            for (uint k = 0u; k < p.I; ++k) acc = fma(float(xr[k]), float(down_bf16[wrow + k]), acc);
        } else {
            for (uint g = 0u; g < n_groups; ++g) {
                size_t gidx = full_row * size_t(n_groups) + size_t(g);
                float sc = float(down_s[gidx]), zr = float(down_b[gidx]);
                for (uint kk = 0u; kk < 64u; ++kk) {
                    uint k = g * 64u + kk;
                    float wv = (BITS == 8) ? fma(float(down_q[full_row * size_t(k_bytes) + k]), sc, zr)
                                           : fma(float(((k & 1u) == 0u) ? (down_q[full_row * size_t(k_bytes) + (k >> 1)] & 0xFu) : (down_q[full_row * size_t(k_bytes) + (k >> 1)] >> 4)), sc, zr);
                    acc = fma(float(xr[k]), wv, acc);
                }
            }
        }
        down_grouped[size_t(off + local_m0 + lm) * size_t(p.D) + size_t(col0 + ln)] = bfloat(acc);
    }
#endif
}

kernel void moe_grouped_gate_up_swiglu_bf16(
    const device bfloat* x_grouped [[buffer(0)]], const device bfloat* gate_w [[buffer(1)]],
    const device bfloat* up_w [[buffer(2)]], const device uint* expert_offsets [[buffer(3)]],
    device bfloat* inter_grouped [[buffer(4)]], constant MoeParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { moe_grouped_gate_up_swiglu_impl<0>(x_grouped, gate_w, nullptr, nullptr, nullptr, up_w, nullptr, nullptr, nullptr, expert_offsets, inter_grouped, p, tgid, sgitg, lane, nullptr); }

kernel void moe_grouped_gate_up_swiglu_q8(
    const device bfloat* x_grouped [[buffer(0)]], const device uchar* gate_q [[buffer(1)]],
    const device bfloat* gate_s [[buffer(2)]], const device bfloat* gate_b [[buffer(3)]],
    const device uchar* up_q [[buffer(4)]], const device bfloat* up_s [[buffer(5)]],
    const device bfloat* up_b [[buffer(6)]], const device uint* expert_offsets [[buffer(7)]],
    device bfloat* inter_grouped [[buffer(8)]], constant MoeParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { threadgroup bfloat sB[32 * 64]; moe_grouped_gate_up_swiglu_impl<8>(x_grouped, nullptr, gate_q, gate_s, gate_b, nullptr, up_q, up_s, up_b, expert_offsets, inter_grouped, p, tgid, sgitg, lane, sB); }

kernel void moe_grouped_gate_up_swiglu_q4(
    const device bfloat* x_grouped [[buffer(0)]], const device uchar* gate_q [[buffer(1)]],
    const device bfloat* gate_s [[buffer(2)]], const device bfloat* gate_b [[buffer(3)]],
    const device uchar* up_q [[buffer(4)]], const device bfloat* up_s [[buffer(5)]],
    const device bfloat* up_b [[buffer(6)]], const device uint* expert_offsets [[buffer(7)]],
    device bfloat* inter_grouped [[buffer(8)]], constant MoeParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { threadgroup bfloat sB[32 * 64]; moe_grouped_gate_up_swiglu_impl<4>(x_grouped, nullptr, gate_q, gate_s, gate_b, nullptr, up_q, up_s, up_b, expert_offsets, inter_grouped, p, tgid, sgitg, lane, sB); }

kernel void moe_grouped_down_bf16(
    const device bfloat* inter_grouped [[buffer(0)]], const device bfloat* down_w [[buffer(1)]],
    const device uint* expert_offsets [[buffer(2)]], device bfloat* down_grouped [[buffer(3)]],
    constant MoeParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { moe_grouped_down_impl<0>(inter_grouped, down_w, nullptr, nullptr, nullptr, expert_offsets, down_grouped, p, tgid, sgitg, lane, nullptr); }

kernel void moe_grouped_down_q8(
    const device bfloat* inter_grouped [[buffer(0)]], const device uchar* down_q [[buffer(1)]],
    const device bfloat* down_s [[buffer(2)]], const device bfloat* down_b [[buffer(3)]],
    const device uint* expert_offsets [[buffer(4)]], device bfloat* down_grouped [[buffer(5)]],
    constant MoeParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { threadgroup bfloat sB[32 * 64]; moe_grouped_down_impl<8>(inter_grouped, nullptr, down_q, down_s, down_b, expert_offsets, down_grouped, p, tgid, sgitg, lane, sB); }

kernel void moe_grouped_down_q4(
    const device bfloat* inter_grouped [[buffer(0)]], const device uchar* down_q [[buffer(1)]],
    const device bfloat* down_s [[buffer(2)]], const device bfloat* down_b [[buffer(3)]],
    const device uint* expert_offsets [[buffer(4)]], device bfloat* down_grouped [[buffer(5)]],
    constant MoeParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]], uint sgitg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { threadgroup bfloat sB[32 * 64]; moe_grouped_down_impl<4>(inter_grouped, nullptr, down_q, down_s, down_b, expert_offsets, down_grouped, p, tgid, sgitg, lane, sB); }
