// Native Metal 4 DeepEncoder vision kernels for Unlimited-SVG (`clade:DES-401`):
//   - SAM-ViT-B: PatchEmbed (16x16), LayerNorm/LayerNorm2d, Window partition/unpartition,
//                Zero-materialization Online-Softmax FlashAttention with decomposed rel_pos_h/w,
//                Exact erf GELU, Conv2d (k=1, k=3 s=1/2)
//   - CLIP-L-14: Embeddings prep (prepend CLS + add pre-interpolated pos_embed),
//                Online-Softmax FlashAttention (16 heads x 64 dim), QuickGELU
//   - Projector: Concat CLIP[1..] + SAM, pack 32x32 + image_newline + view_seperator -> [1057, 1280]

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
// 2. LayerNorm (per-row over D, FP32 mean/variance, works for both 1D tokens & NHWC LayerNorm2d)
//    Grid (threadgroups): (rows, 1, 1), TG: (256, 1, 1) -> 8 simdgroups cooperatively reduce D.
// ---------------------------------------------------------------------------

struct LayerNormParams {
    uint rows;
    uint dim;
    float eps;
};

kernel void layernorm_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* weight [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant LayerNormParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.rows) {
        return;
    }
    const device bfloat* xr = x + size_t(tgid) * size_t(p.dim);
    device bfloat* yr = out + size_t(tgid) * size_t(p.dim);

    float local_sum = 0.0f;
    for (uint d = tid; d < p.dim; d += 256) {
        local_sum += float(xr[d]);
    }
    float sg_sum = simd_sum(local_sum);
    threadgroup float s_buf[8];
    if (lane == 0) {
        s_buf[sgitg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = 0.0f;
    if (sgitg == 0) {
        float v = (lane < 8) ? s_buf[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0) {
            s_buf[0] = tot / float(p.dim);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mean = s_buf[0];

    float local_var = 0.0f;
    for (uint d = tid; d < p.dim; d += 256) {
        float diff = float(xr[d]) - mean;
        local_var = fma(diff, diff, local_var);
    }
    float sg_var = simd_sum(local_var);
    if (lane == 0) {
        s_buf[sgitg] = sg_var;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = (lane < 8) ? s_buf[lane] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0) {
            s_buf[0] = rsqrt(tot / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = s_buf[0];

    for (uint d = tid; d < p.dim; d += 256) {
        float norm = (float(xr[d]) - mean) * inv_std;
        yr[d] = bfloat(fma(norm, float(weight[d]), float(bias[d])));
    }
}

// ---------------------------------------------------------------------------
// 3. SAM Window Partition & Unpartition (H=128, W=128, ws=14 -> Hp=140, Wp=140, 100 windows)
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
// 5. Generic NHWC Conv2d (BF16, no bias — covers SAM neck.0 k=1, neck.2 k=3 s=1 p=1,
//    net_2 k=3 s=2 p=1, net_3 k=3 s=2 p=1).
//    Weight layout: PyTorch OIHW [out_c, in_c, k, k] bf16!
//    Grid: (out_c, out_w, out_h), TG: (64, 1, 1).
// ---------------------------------------------------------------------------

struct Conv2dParams {
    uint in_h;
    uint in_w;
    uint in_c;
    uint out_h;
    uint out_w;
    uint out_c;
    uint k;
    uint stride;
    uint pad;
};

kernel void conv2d_nhwc_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* weight_oihw [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Conv2dParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint oc = gid.x;
    uint ow = gid.y;
    uint oh = gid.z;
    if (oc >= p.out_c || ow >= p.out_w || oh >= p.out_h) {
        return;
    }

    uint kk = p.k * p.k;
    const device bfloat* w_oc = weight_oihw + size_t(oc) * size_t(p.in_c) * size_t(kk);
    float acc = 0.0f;

    for (uint ky = 0; ky < p.k; ++ky) {
        int ih = int(oh * p.stride + ky) - int(p.pad);
        if (ih < 0 || ih >= int(p.in_h)) {
            continue;
        }
        for (uint kx = 0; kx < p.k; ++kx) {
            int iw = int(ow * p.stride + kx) - int(p.pad);
            if (iw < 0 || iw >= int(p.in_w)) {
                continue;
            }
            const device bfloat* x_px = x + (size_t(ih) * size_t(p.in_w) + size_t(iw)) * size_t(p.in_c);
            uint k_off = ky * p.k + kx;
            for (uint ic = 0; ic < p.in_c; ++ic) {
                acc = fma(float(x_px[ic]), float(w_oc[size_t(ic) * size_t(kk) + size_t(k_off)]), acc);
            }
        }
    }

    out[(size_t(oh) * size_t(p.out_w) + size_t(ow)) * size_t(p.out_c) + size_t(oc)] = bfloat(acc);
}

/// NHWC 2D im2col (`[in_h, in_w, in_c] -> [out_h * out_w, k * k * in_c]` BF16) for NAX/TC GEMM conv.
/// Grid: `(k * k * in_c, out_h * out_w, 1)`.
kernel void im2col_2d_bf16(
    const device bfloat* x [[buffer(0)]],
    device bfloat* col [[buffer(1)]],
    constant Conv2dParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col_k = gid.x;
    uint out_pos = gid.y;
    uint kk_c = p.k * p.k * p.in_c;
    uint out_hw = p.out_h * p.out_w;
    if (col_k >= kk_c || out_pos >= out_hw) {
        return;
    }
    uint oh = out_pos / p.out_w;
    uint ow = out_pos % p.out_w;
    uint k_idx = col_k / p.in_c;
    uint ic = col_k % p.in_c;
    uint ky = k_idx / p.k;
    uint kx = k_idx % p.k;
    int ih = int(oh * p.stride + ky) - int(p.pad);
    int iw = int(ow * p.stride + kx) - int(p.pad);
    bfloat v = bfloat(0.0f);
    if (ih >= 0 && ih < int(p.in_h) && iw >= 0 && iw < int(p.in_w)) {
        v = x[(size_t(ih) * size_t(p.in_w) + size_t(iw)) * size_t(p.in_c) + size_t(ic)];
    }
    col[size_t(out_pos) * size_t(kk_c) + size_t(col_k)] = v;
}

// ---------------------------------------------------------------------------
// 6. CLIP-L-14 Embeddings Prep & Online-Softmax Bidirectional FlashAttention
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

struct ClipAttnParams {
    uint seq;       // 1025
    uint num_heads; // 16
    uint head_dim;  // 64
    float scale;    // 0.125
};

/// Tiled CLIP-L-14 FlashAttention-2 (`BQ=32, BK=32, D=64`) using direct-device Metal 4 NAX
/// (or Metal 3 tiled fallback). Grid (threadgroups): `(ceil(seq / 32), num_heads, 1)`, TG: `(128, 1, 1)`.
kernel void clip_flash_attn_bf16(
    const device bfloat* qkv [[buffer(0)]], // [seq, 3 * 1024]
    device bfloat* out [[buffer(1)]],       // [seq, 1024]
    constant ClipAttnParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint D = 64u;

    uint q_base = tgid.x * BQ;
    uint head = tgid.y;
    if (q_base >= p.seq || head >= p.num_heads) {
        return;
    }

    uint dim = p.num_heads * D;
    uint qkv_stride = 3u * dim;
    uint q_lim = min(BQ, p.seq - q_base);
    uint sg_q0 = sgitg * 8u;

#if __METAL_VERSION__ >= 400
    using DevBf16T = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using TgBf16T = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;

    device bfloat* q_ptr = const_cast<device bfloat*>(qkv) + size_t(q_base) * size_t(qkv_stride) + size_t(head * D);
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
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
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

    for (uint k_base = 0u; k_base < p.seq; k_base += BK) {
        uint k_lim = min(BK, p.seq - k_base);
        device bfloat* k_ptr = const_cast<device bfloat*>(qkv) + size_t(k_base) * size_t(qkv_stride) + size_t(dim) + size_t(head * D);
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

        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            uint row = sg_q0 + r;
            float sc = (lane < k_lim) ? (sS[row * BK + lane] * p.scale) : -INFINITY;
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

    device bfloat* out_base = out + size_t(q_base) * size_t(dim) + size_t(head * D);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto coord = oT.get_multidimensional_index(i);
            uint qr = uint(coord[1]);
            uint d = uint(coord[0]);
            if (q_base + qr < p.seq && d < D) {
                out_base[size_t(qr) * size_t(dim) + size_t(d)] = bfloat(oT[i] * sInvSum[qr]);
            }
        }
    }
#else
    // Metal 3 tiled fallback
    threadgroup float sKV[BK * D];
    uint tid = sgitg * 32u + lane;
    float q0_reg[8], q1_reg[8], o0[8], o1[8], rmax[8], rsum[8];
    for (uint r = 0u; r < 8u; ++r) {
        uint qt = q_base + sg_q0 + r;
        if (qt < p.seq) {
            size_t q_off = size_t(qt) * size_t(qkv_stride) + size_t(head * D);
            q0_reg[r] = float(qkv[q_off + lane]) * p.scale;
            q1_reg[r] = float(qkv[q_off + lane + 32u]) * p.scale;
        } else {
            q0_reg[r] = 0.0f; q1_reg[r] = 0.0f;
        }
        o0[r] = 0.0f; o1[r] = 0.0f; rmax[r] = -INFINITY; rsum[r] = 0.0f;
    }
    for (uint k_base = 0u; k_base < p.seq; k_base += BK) {
        uint k_lim = min(BK, p.seq - k_base);
        for (uint idx = tid; idx < BK * D; idx += 128u) {
            uint kk = idx >> 6, dd = idx & 63u;
            size_t k_off = size_t(k_base + kk) * size_t(qkv_stride) + size_t(dim) + size_t(head * D) + size_t(dd);
            sKV[idx] = (kk < k_lim) ? float(qkv[k_off]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float p_cache[8][BK];
        for (uint r = 0u; r < 8u; ++r) {
            float sc_max = rmax[r];
            for (uint kk = 0u; kk < k_lim; ++kk) {
                float sc = simd_sum(fma(q0_reg[r], sKV[kk * D + lane], q1_reg[r] * sKV[kk * D + lane + 32u]));
                p_cache[r][kk] = sc;
                sc_max = max(sc_max, sc);
            }
            float a = (k_base == 0u) ? 0.0f : exp(rmax[r] - sc_max);
            o0[r] *= a; o1[r] *= a;
            float s = rsum[r] * a;
            for (uint kk = 0u; kk < k_lim; ++kk) {
                float pv = exp(p_cache[r][kk] - sc_max);
                p_cache[r][kk] = pv;
                s += pv;
            }
            rmax[r] = sc_max; rsum[r] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < BK * D; idx += 128u) {
            uint kk = idx >> 6, dd = idx & 63u;
            size_t v_off = size_t(k_base + kk) * size_t(qkv_stride) + size_t(2u * dim) + size_t(head * D) + size_t(dd);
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
        if (qt < p.seq) {
            float inv_l = (rsum[r] > 0.0f) ? (1.0f / rsum[r]) : 0.0f;
            size_t out_off = size_t(qt) * size_t(dim) + size_t(head * D);
            out[out_off + lane] = bfloat(o0[r] * inv_l);
            out[out_off + lane + 32u] = bfloat(o1[r] * inv_l);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 7. Activations & Residual / Vision Token Packing
// ---------------------------------------------------------------------------

inline float erf_approx(float x) {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = abs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f
                 + t * (-1.453152027f + t * 1.061405429f))));
    return s * (1.0f - poly * exp(-ax * ax));
}

kernel void gelu_exact_bf16(
    device bfloat* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) {
        return;
    }
    float v = float(x[gid]);
    x[gid] = bfloat(0.5f * v * (1.0f + erf_approx(v * 0.7071067811865475f)));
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

kernel void residual_add_bf16(
    device bfloat* dst [[buffer(0)]],
    const device bfloat* src [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) {
        return;
    }
    dst[gid] = bfloat(float(dst[gid]) + float(src[gid]));
}

// Concatenates clip_out[1..1025, 1024] and sam_out[0..1024, 1024] -> [1024, 2048].
kernel void concat_clip_sam_bf16(
    const device bfloat* clip_out [[buffer(0)]], // [1025, 1024]
    const device bfloat* sam_hwc [[buffer(1)]],  // [1024, 1024]
    device bfloat* out [[buffer(2)]],            // [1024, 2048]
    constant uint& num_patches [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;   // 0..2048
    uint tok = gid.y; // 0..1024
    if (d >= 2048 || tok >= num_patches) {
        return;
    }
    bfloat v = (d < 1024)
        ? clip_out[size_t(tok + 1) * 1024 + size_t(d)]
        : sam_hwc[size_t(tok) * 1024 + size_t(d - 1024)];
    out[size_t(tok) * 2048 + size_t(d)] = v;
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
