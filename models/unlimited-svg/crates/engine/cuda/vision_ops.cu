#include "common.cuh"

// ============================================================================
// Unlimited-SVG DeepEncoder Vision Kernels (SAM-ViT-B, CLIP-L-14, Projector)
// (LayerNorm, im2col_2d, CLIP FlashAttention-2, exact GELU, and channel concat
//  are shared via `tensa-ops` `SharedAudioInferOps` & `SharedVisionBf16TrainOps`.)
// ============================================================================

struct PatchEmbedParams {
    uint img_size;
    uint patch_size;
    uint grid_size;
    uint out_chans;
};

struct WindowParams {
    uint H;
    uint W;
    uint Hp;
    uint Wp;
    uint ws;
    uint C;
};

struct SamAttnParams {
    uint B;
    uint H;
    uint W;
    uint num_heads;
    uint head_dim;
    float scale;
};

struct ClipEmbedParams {
    uint num_patches;
    uint dim;
};

struct PackVisParams {
    uint grid;
    uint dim;
};

TENSA_KERNEL sam_patch_embed_bf16(
    TENSA_GRID_PARAM,
    const float* img_chw,
    const bf16_t* weight,
    const bf16_t* bias,
    const bf16_t* pos_embed,
    bf16_t* out_hwc,
    PatchEmbedParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint oc = gid.x;
    const uint ow = gid.y;
    const uint oh = gid.z;
    if (oc >= p.out_chans || ow >= p.grid_size || oh >= p.grid_size) return;

    const uint ps = p.patch_size;
    const uint plane = p.img_size * p.img_size;
    const uint y0 = oh * ps;
    const uint x0 = ow * ps;
    const bf16_t* w_oc = weight + static_cast<ulong>(oc) * static_cast<ulong>(3u * ps * ps);

    float acc = bf16_to_f32(bias[oc]);
    for (uint c = 0u; c < 3u; ++c) {
        const float* img_c = img_chw + static_cast<ulong>(c) * static_cast<ulong>(plane);
        const bf16_t* w_c = w_oc + static_cast<ulong>(c) * static_cast<ulong>(ps * ps);
        for (uint ky = 0u; ky < ps; ++ky) {
            const float* row_in = img_c + static_cast<ulong>(y0 + ky) * static_cast<ulong>(p.img_size) + static_cast<ulong>(x0);
            const bf16_t* row_w = w_c + static_cast<ulong>(ky) * static_cast<ulong>(ps);
            for (uint kx = 0u; kx < ps; ++kx) {
                acc = fmaf(__ldg(row_in + kx), bf16_to_f32(__ldg(row_w + kx)), acc);
            }
        }
    }

    const ulong out_idx = (static_cast<ulong>(oh) * static_cast<ulong>(p.grid_size) + static_cast<ulong>(ow))
        * static_cast<ulong>(p.out_chans) + static_cast<ulong>(oc);
    out_hwc[out_idx] = f32_to_bf16(acc + bf16_to_f32(pos_embed[out_idx]));
}

TENSA_KERNEL window_partition_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* windows,
    WindowParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint wp = gid.y;
    const uint hp = gid.z;
    if (c >= p.C || wp >= p.Wp || hp >= p.Hp) return;

    const bf16_t val = (hp < p.H && wp < p.W)
        ? x[(static_cast<ulong>(hp) * static_cast<ulong>(p.W) + static_cast<ulong>(wp)) * static_cast<ulong>(p.C) + static_cast<ulong>(c)]
        : 0u;

    const uint nw_w = p.Wp / p.ws;
    const uint win_h = hp / p.ws;
    const uint win_w = wp / p.ws;
    const uint lh = hp % p.ws;
    const uint lw = wp % p.ws;
    const uint win_idx = win_h * nw_w + win_w;
    const ulong dst_tok = static_cast<ulong>(win_idx) * static_cast<ulong>(p.ws * p.ws) + static_cast<ulong>(lh * p.ws + lw);
    windows[dst_tok * static_cast<ulong>(p.C) + static_cast<ulong>(c)] = val;
}

TENSA_KERNEL window_unpartition_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* windows,
    bf16_t* out,
    WindowParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint w = gid.y;
    const uint h = gid.z;
    if (c >= p.C || w >= p.W || h >= p.H) return;

    const uint nw_w = p.Wp / p.ws;
    const uint win_h = h / p.ws;
    const uint win_w = w / p.ws;
    const uint lh = h % p.ws;
    const uint lw = w % p.ws;
    const uint win_idx = win_h * nw_w + win_w;
    const ulong src_tok = static_cast<ulong>(win_idx) * static_cast<ulong>(p.ws * p.ws) + static_cast<ulong>(lh * p.ws + lw);
    out[(static_cast<ulong>(h) * static_cast<ulong>(p.W) + static_cast<ulong>(w)) * static_cast<ulong>(p.C) + static_cast<ulong>(c)] =
        windows[src_tok * static_cast<ulong>(p.C) + static_cast<ulong>(c)];
}

// SM80 BF16 Tensor Core Tiled FlashAttention-2 with Decomposed RelPos (BQ=32, BK=32, D=64).
// Grid: (ceil(H*W / 32), num_heads, B), Block: (128, 1, 1).
TENSA_KERNEL sam_flash_attn_relpos_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* qkv,
    const bf16_t* rel_pos_h,
    const bf16_t* rel_pos_w,
    bf16_t* out,
    SamAttnParams p
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint D = 64u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint q_base = tgid.x * BQ;
    const uint head = tgid.y;
    const uint b = tgid.z;
    const uint seq = p.H * p.W;
    if (q_base >= seq || head >= p.num_heads || b >= p.B) return;

    const uint dim = p.num_heads * D;
    const uint qkv_stride = 3u * dim;
    const ulong batch_base = static_cast<ulong>(b) * static_cast<ulong>(seq) * static_cast<ulong>(qkv_stride);
    const uint sg_q0 = sgitg * 8u;
    const bool is_global_128 = (p.H == 128u && p.W == 128u);

    __shared__ bf16_t sQ[BQ * D];
    __shared__ bf16_t sKV[BK * D];
    __shared__ bf16_t sP[BQ * BK];
    __shared__ float sS[BQ * BK];
    __shared__ bf16_t sRelBuf[BQ * 128u];
    __shared__ float sRelHCur[BQ];
    __shared__ float sAlpha[BQ];
    __shared__ float sInvSum[BQ];

    // Load Q[32, 64] into shared memory
    for (uint idx = tid; idx < BQ * D; idx += 128u) {
        const uint r = idx >> 6;
        const uint d = idx & 63u;
        const uint qt = q_base + r;
        sQ[idx] = (qt < seq)
            ? __ldg(qkv + batch_base + static_cast<ulong>(qt) * static_cast<ulong>(qkv_stride) + static_cast<ulong>(head * D + d))
            : 0u;
    }
    __syncthreads();

    float q0_reg[8], q1_reg[8];
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        q0_reg[r] = bf16_to_f32(sQ[(sg_q0 + r) * D + lane]);
        q1_reg[r] = bf16_to_f32(sQ[(sg_q0 + r) * D + lane + 32u]);
    }

    if (is_global_128) {
        for (uint r = 0u; r < 8u; ++r) {
            const uint row = sg_q0 + r;
            const uint qw = (q_base + row) & 127u;
            for (uint kw = 0u; kw < 128u; ++kw) {
                const uint rw_idx = qw + 127u - kw;
                const bf16_t* rp = rel_pos_w + static_cast<ulong>(rw_idx) * 64ull;
                const float d = simd_sum(fmaf(q0_reg[r], bf16_to_f32(__ldg(rp + lane)), q1_reg[r] * bf16_to_f32(__ldg(rp + lane + 32u))));
                if (lane == 0u) sRelBuf[row * 128u + kw] = f32_to_bf16(d);
            }
        }
    } else {
        for (uint r = 0u; r < 8u; ++r) {
            const uint row = sg_q0 + r;
            const uint qt = q_base + row;
            if (qt < seq) {
                const uint qh = qt / p.W;
                const uint qw = qt % p.W;
                for (uint kh = 0u; kh < p.H; ++kh) {
                    const uint rh_idx = qh + (p.H - 1u) - kh;
                    const bf16_t* rp = rel_pos_h + static_cast<ulong>(rh_idx) * 64ull;
                    const float d = simd_sum(fmaf(q0_reg[r], bf16_to_f32(__ldg(rp + lane)), q1_reg[r] * bf16_to_f32(__ldg(rp + lane + 32u))));
                    if (lane == 0u) sRelBuf[row * 16u + kh] = f32_to_bf16(d);
                }
                for (uint kw = 0u; kw < p.W; ++kw) {
                    const uint rw_idx = qw + (p.W - 1u) - kw;
                    const bf16_t* rp = rel_pos_w + static_cast<ulong>(rw_idx) * 64ull;
                    const float d = simd_sum(fmaf(q0_reg[r], bf16_to_f32(__ldg(rp + lane)), q1_reg[r] * bf16_to_f32(__ldg(rp + lane + 32u))));
                    if (lane == 0u) sRelBuf[BQ * 16u + row * 16u + kw] = f32_to_bf16(d);
                }
            }
        }
    }
    __syncthreads();

    float rmax[8], rsum[8];
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        rmax[r] = -1e30f;
        rsum[r] = 0.0f;
    }

    const uint wm = sgitg >> 1; // 0..1 (16 rows each)
    const uint wn = sgitg & 1u; // 0..1 (16 cols for QK, 32 cols for PV)
    const uint gid4 = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint qh_global = q_base >> 7;

    auto pack2 = [](bf16_t lo, bf16_t hi) -> uint {
        return static_cast<uint>(lo) | (static_cast<uint>(hi) << 16);
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float o_acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i) o_acc[j][i] = 0.0f;
#else
    float o0[8] = {0,0,0,0,0,0,0,0};
    float o1[8] = {0,0,0,0,0,0,0,0};
#endif

    for (uint k_base = 0u; k_base < seq; k_base += BK) {
        const uint k_lim = min(BK, seq - k_base);
        if (is_global_128 && ((k_base & 127u) == 0u)) {
            const uint kh = k_base >> 7;
            const uint rh_idx = qh_global + 127u - kh;
            const bf16_t* rp = rel_pos_h + static_cast<ulong>(rh_idx) * 64ull;
            const float r0 = bf16_to_f32(__ldg(rp + lane));
            const float r1 = bf16_to_f32(__ldg(rp + lane + 32u));
#pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                const float d = simd_sum(fmaf(q0_reg[r], r0, q1_reg[r] * r1));
                if (lane == 0u) sRelHCur[sg_q0 + r] = d;
            }
        }

        // Load K[32, 64] into sKV
        for (uint idx = tid; idx < BK * D; idx += 128u) {
            const uint kk = idx >> 6;
            const uint d = idx & 63u;
            const ulong k_off = batch_base + static_cast<ulong>(k_base + kk) * static_cast<ulong>(qkv_stride)
                + static_cast<ulong>(dim + head * D + d);
            sKV[idx] = (kk < k_lim) ? __ldg(qkv + k_off) : 0u;
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        // S[32, 32] = Q[32, 64] @ K^T[64, 32] via SM80 mma.sync.m16n8k16
        float s_acc[2][4] = {{0,0,0,0}, {0,0,0,0}};
        const uint row_a0 = wm * 16u + gid4;
        const uint row_a1 = row_a0 + 8u;
#pragma unroll
        for (uint kd = 0u; kd < D; kd += 16u) {
            uint a[4];
            a[0] = pack2(sQ[row_a0 * D + kd + tid4 * 2u],      sQ[row_a0 * D + kd + tid4 * 2u + 1u]);
            a[1] = pack2(sQ[row_a1 * D + kd + tid4 * 2u],      sQ[row_a1 * D + kd + tid4 * 2u + 1u]);
            a[2] = pack2(sQ[row_a0 * D + kd + tid4 * 2u + 8u], sQ[row_a0 * D + kd + tid4 * 2u + 9u]);
            a[3] = pack2(sQ[row_a1 * D + kd + tid4 * 2u + 8u], sQ[row_a1 * D + kd + tid4 * 2u + 9u]);
#pragma unroll
            for (uint nj = 0u; nj < 2u; ++nj) {
                const uint kn = wn * 16u + nj * 8u + gid4;
                uint b_frag[2];
                b_frag[0] = pack2(sKV[kn * D + kd + tid4 * 2u],      sKV[kn * D + kd + tid4 * 2u + 1u]);
                b_frag[1] = pack2(sKV[kn * D + kd + tid4 * 2u + 8u], sKV[kn * D + kd + tid4 * 2u + 9u]);
                tensa_mma_m16n8k16_bf16(s_acc[nj], a, b_frag, s_acc[nj]);
            }
        }
#pragma unroll
        for (uint nj = 0u; nj < 2u; ++nj) {
            const uint col0 = wn * 16u + nj * 8u + tid4 * 2u;
            sS[row_a0 * BK + col0]      = s_acc[nj][0];
            sS[row_a0 * BK + col0 + 1u] = s_acc[nj][1];
            sS[row_a1 * BK + col0]      = s_acc[nj][2];
            sS[row_a1 * BK + col0 + 1u] = s_acc[nj][3];
        }
#else
        for (uint r = 0u; r < 8u; ++r) {
            const uint row = sg_q0 + r;
            for (uint kk = 0u; kk < k_lim; ++kk) {
                const float dot_qk = simd_sum(fmaf(
                    q0_reg[r], bf16_to_f32(sKV[kk * D + lane]),
                    q1_reg[r] * bf16_to_f32(sKV[kk * D + lane + 32u])
                ));
                if (lane == 0u) sS[row * BK + kk] = dot_qk;
            }
        }
#endif
        __syncthreads();

        // Online softmax with decomposed rel_pos
        const uint kw_base = k_base & 127u;
        const uint k_tok = k_base + lane;
        const uint kh_w = (!is_global_128 && lane < k_lim) ? (k_tok / p.W) : 0u;
        const uint kw_w = (!is_global_128 && lane < k_lim) ? (k_tok % p.W) : 0u;

#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const uint row = sg_q0 + r;
            float sc = -1e30f;
            if (lane < k_lim) {
                const float rel = is_global_128
                    ? (sRelHCur[row] + bf16_to_f32(sRelBuf[row * 128u + kw_base + lane]))
                    : (bf16_to_f32(sRelBuf[row * 16u + kh_w]) + bf16_to_f32(sRelBuf[BQ * 16u + row * 16u + kw_w]));
                sc = fmaf(sS[row * BK + lane], p.scale, rel);
            }
            const float tile_max = simd_max(sc);
            const float new_max = fmaxf(rmax[r], tile_max);
            const float a = (k_base == 0u) ? 0.0f : __expf(rmax[r] - new_max);
            const float pv = (lane < k_lim) ? __expf(sc - new_max) : 0.0f;
            const float p_sum = simd_sum(pv);
            rsum[r] = fmaf(rsum[r], a, p_sum);
            rmax[r] = new_max;
            if (lane == 0u) sAlpha[row] = a;
            sP[row * BK + lane] = f32_to_bf16(pv);
        }
        __syncthreads();

        // Load V[32, 64] transposed into sKV[64, 32] (for SM80 MMA) or row-major [32, 64]
        for (uint idx = tid; idx < BK * D; idx += 128u) {
            const uint kk = idx >> 6;
            const uint d = idx & 63u;
            const ulong v_off = batch_base + static_cast<ulong>(k_base + kk) * static_cast<ulong>(qkv_stride)
                + static_cast<ulong>(2u * dim + head * D + d);
            const bf16_t vv = (kk < k_lim) ? __ldg(qkv + v_off) : 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            sKV[d * BK + kk] = vv;
#else
            sKV[kk * D + d] = vv;
#endif
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (k_base > 0u) {
            const float a0 = sAlpha[row_a0];
            const float a1 = sAlpha[row_a1];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o_acc[j][0] *= a0; o_acc[j][1] *= a0;
                o_acc[j][2] *= a1; o_acc[j][3] *= a1;
            }
        }
#pragma unroll
        for (uint kp = 0u; kp < BK; kp += 16u) {
            uint a[4];
            a[0] = pack2(sP[row_a0 * BK + kp + tid4 * 2u],      sP[row_a0 * BK + kp + tid4 * 2u + 1u]);
            a[1] = pack2(sP[row_a1 * BK + kp + tid4 * 2u],      sP[row_a1 * BK + kp + tid4 * 2u + 1u]);
            a[2] = pack2(sP[row_a0 * BK + kp + tid4 * 2u + 8u], sP[row_a0 * BK + kp + tid4 * 2u + 9u]);
            a[3] = pack2(sP[row_a1 * BK + kp + tid4 * 2u + 8u], sP[row_a1 * BK + kp + tid4 * 2u + 9u]);
#pragma unroll
            for (uint dj = 0u; dj < 4u; ++dj) {
                const uint dn = wn * 32u + dj * 8u + gid4;
                uint b_frag[2];
                b_frag[0] = pack2(sKV[dn * BK + kp + tid4 * 2u],      sKV[dn * BK + kp + tid4 * 2u + 1u]);
                b_frag[1] = pack2(sKV[dn * BK + kp + tid4 * 2u + 8u], sKV[dn * BK + kp + tid4 * 2u + 9u]);
                tensa_mma_m16n8k16_bf16(o_acc[dj], a, b_frag, o_acc[dj]);
            }
        }
#else
        for (uint r = 0u; r < 8u; ++r) {
            const uint row = sg_q0 + r;
            const float a = sAlpha[row];
            o0[r] *= a; o1[r] *= a;
            for (uint kk = 0u; kk < k_lim; ++kk) {
                const float pv = bf16_to_f32(sP[row * BK + kk]);
                o0[r] = fmaf(pv, bf16_to_f32(sKV[kk * D + lane]), o0[r]);
                o1[r] = fmaf(pv, bf16_to_f32(sKV[kk * D + lane + 32u]), o1[r]);
            }
        }
#endif
        __syncthreads();
    }

    if (lane == 0u) {
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            sInvSum[sg_q0 + r] = (rsum[r] > 0.0f) ? (1.0f / rsum[r]) : 0.0f;
        }
    }
    __syncthreads();

    bf16_t* out_base = out + (static_cast<ulong>(b) * static_cast<ulong>(seq) + static_cast<ulong>(q_base))
        * static_cast<ulong>(dim) + static_cast<ulong>(head * D);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint row_a0 = wm * 16u + gid4;
    const uint row_a1 = row_a0 + 8u;
    const float inv0 = sInvSum[row_a0];
    const float inv1 = sInvSum[row_a1];
#pragma unroll
    for (uint dj = 0u; dj < 4u; ++dj) {
        const uint col0 = wn * 32u + dj * 8u + tid4 * 2u;
        if (q_base + row_a0 < seq) {
            out_base[static_cast<ulong>(row_a0) * static_cast<ulong>(dim) + col0]      = f32_to_bf16(o_acc[dj][0] * inv0);
            out_base[static_cast<ulong>(row_a0) * static_cast<ulong>(dim) + col0 + 1u] = f32_to_bf16(o_acc[dj][1] * inv0);
        }
        if (q_base + row_a1 < seq) {
            out_base[static_cast<ulong>(row_a1) * static_cast<ulong>(dim) + col0]      = f32_to_bf16(o_acc[dj][2] * inv1);
            out_base[static_cast<ulong>(row_a1) * static_cast<ulong>(dim) + col0 + 1u] = f32_to_bf16(o_acc[dj][3] * inv1);
        }
    }
#else
    for (uint r = 0u; r < 8u; ++r) {
        const uint qr = sg_q0 + r;
        if (q_base + qr < seq) {
            const float inv = sInvSum[qr];
            out_base[static_cast<ulong>(qr) * static_cast<ulong>(dim) + lane]       = f32_to_bf16(o0[r] * inv);
            out_base[static_cast<ulong>(qr) * static_cast<ulong>(dim) + lane + 32u] = f32_to_bf16(o1[r] * inv);
        }
    }
#endif
}

TENSA_KERNEL clip_embeddings_prep_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* sam_hwc,
    const bf16_t* cls_embed,
    const bf16_t* pos_embed,
    bf16_t* out,
    ClipEmbedParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint tok = gid.y;
    if (d >= p.dim || tok > p.num_patches) return;

    const bf16_t base_val = (tok == 0u)
        ? cls_embed[d]
        : sam_hwc[static_cast<ulong>(tok - 1u) * static_cast<ulong>(p.dim) + static_cast<ulong>(d)];
    const ulong out_idx = static_cast<ulong>(tok) * static_cast<ulong>(p.dim) + static_cast<ulong>(d);
    out[out_idx] = f32_to_bf16(bf16_to_f32(base_val) + bf16_to_f32(pos_embed[out_idx]));
}

TENSA_KERNEL quick_gelu_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    uint n
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    x[gid] = f32_to_bf16(tensa_quick_gelu_f32(bf16_to_f32(x[gid])));
}

TENSA_KERNEL pack_vis_tokens_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* proj,
    const bf16_t* image_newline,
    const bf16_t* view_sep,
    bf16_t* vis_tokens,
    PackVisParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint tok = gid.y;
    const uint row_stride = p.grid + 1u;
    const uint total = p.grid * row_stride + 1u;
    if (d >= p.dim || tok >= total) return;

    bf16_t v;
    if (tok == total - 1u) {
        v = view_sep[d];
    } else {
        const uint r = tok / row_stride;
        const uint c = tok % row_stride;
        if (c == p.grid) {
            v = image_newline[d];
        } else {
            v = proj[static_cast<ulong>(r * p.grid + c) * static_cast<ulong>(p.dim) + static_cast<ulong>(d)];
        }
    }
    vis_tokens[static_cast<ulong>(tok) * static_cast<ulong>(p.dim) + static_cast<ulong>(d)] = v;
}

// ============================================================================
// DeepseekV2 64-Expert Top-6 Softmax MoE CUDA Kernels (consolidated from moe_ops.cu)
// ============================================================================

struct MoeParams {
    uint S;
    uint D;
    uint I;
    uint E;
    uint top_k;
    uint G;
};

TENSA_KERNEL moe_router_topk6_softmax_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* gate_w,
    uint* topk_idx,
    float* topk_w,
    MoeParams p
) {
    const uint s = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    if (s >= p.S) return;

    __shared__ float s_logits[256];

    if (tid < p.E) {
        const bf16_t* xs = x + static_cast<ulong>(s) * static_cast<ulong>(p.D);
        const bf16_t* ws = gate_w + static_cast<ulong>(tid) * static_cast<ulong>(p.D);
        const uint d4 = p.D >> 2;
        float acc = 0.0f;
        for (uint i = 0u; i < d4; ++i) {
            const float4 xv = bf16x4_to_f32x4(xs + (i << 2));
            const float4 wv = bf16x4_to_f32x4(ws + (i << 2));
            acc += tensa_dot4(xv, wv);
        }
        s_logits[tid] = acc;
    }
    __syncthreads();

    if (tid == 0u) {
        float mx = s_logits[0];
        for (uint e = 1u; e < p.E; ++e) {
            mx = fmaxf(mx, s_logits[e]);
        }
        float denom = 0.0f;
        for (uint e = 0u; e < p.E; ++e) {
            const float v = expf(s_logits[e] - mx);
            s_logits[e] = v;
            denom += v;
        }
        const float inv_d = 1.0f / denom;
        for (uint e = 0u; e < p.E; ++e) {
            s_logits[e] *= inv_d;
        }

        for (uint k = 0u; k < p.top_k; ++k) {
            uint best_e = 0u;
            float best_v = -1.0f;
            for (uint e = 0u; e < p.E; ++e) {
                const float v = s_logits[e];
                if (v > best_v) {
                    best_v = v;
                    best_e = e;
                }
            }
            topk_idx[static_cast<ulong>(s) * static_cast<ulong>(p.top_k) + static_cast<ulong>(k)] = best_e;
            topk_w[static_cast<ulong>(s) * static_cast<ulong>(p.top_k) + static_cast<ulong>(k)] = best_v;
            s_logits[best_e] = -2.0f;
        }
    }
}

// Q8 decode SwiGLU MoE (BF16 and Q4 decode are shared via `tensa-ops` `moe_swiglu_*`!).
TENSA_KERNEL moe_gate_up_swiglu_q8(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* gate_q,
    const bf16_t* gate_s,
    const bf16_t* gate_b,
    const uchar* up_q,
    const bf16_t* up_s,
    const bf16_t* up_b,
    const uint* topk_idx,
    bf16_t* inter,
    MoeParams p
) {
    constexpr uint NR = 2u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint i0 = gid.y * NR;
    const uint sk = gid.z;
    if (i0 >= p.I || sk >= p.S * p.top_k) return;

    const uint s = sk / p.top_k;
    const uint e = topk_idx[sk];
    const uint n_groups = p.D / 64u;

    const bf16_t* xs = x + static_cast<ulong>(s) * static_cast<ulong>(p.D);
    const ulong e_row_base = static_cast<ulong>(e) * static_cast<ulong>(p.I);

    float g_acc[NR] = {0.0f, 0.0f};
    float u_acc[NR] = {0.0f, 0.0f};

    for (uint g = lane >> 3; g < n_groups; g += 4u) {
        const uint d = g * 64u + (lane & 7u) * 8u;
        const float4 x0 = bf16x4_to_f32x4(xs + d);
        const float4 x1 = bf16x4_to_f32x4(xs + d + 4u);
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            const ulong row = e_row_base + static_cast<ulong>(min(i0 + r, p.I - 1u));
            const ulong q_off = row * static_cast<ulong>(p.D) + static_cast<ulong>(d);
            const ulong g_off = row * static_cast<ulong>(n_groups) + static_cast<ulong>(g);

            const uint2 gp = __ldg(reinterpret_cast<const uint2*>(gate_q + q_off));
            const float gdot = fmaf(x0.x, float(gp.x & 0xffu),
                               fmaf(x0.y, float((gp.x >> 8) & 0xffu),
                               fmaf(x0.z, float((gp.x >> 16) & 0xffu),
                               fmaf(x0.w, float(gp.x >> 24),
                               fmaf(x1.x, float(gp.y & 0xffu),
                               fmaf(x1.y, float((gp.y >> 8) & 0xffu),
                               fmaf(x1.z, float((gp.y >> 16) & 0xffu),
                                    x1.w * float(gp.y >> 24))))))));
            g_acc[r] = fmaf(bf16_to_f32(__ldg(gate_s + g_off)), gdot,
                            fmaf(bf16_to_f32(__ldg(gate_b + g_off)), xsum, g_acc[r]));

            const uint2 up = __ldg(reinterpret_cast<const uint2*>(up_q + q_off));
            const float udot = fmaf(x0.x, float(up.x & 0xffu),
                               fmaf(x0.y, float((up.x >> 8) & 0xffu),
                               fmaf(x0.z, float((up.x >> 16) & 0xffu),
                               fmaf(x0.w, float(up.x >> 24),
                               fmaf(x1.x, float(up.y & 0xffu),
                               fmaf(x1.y, float((up.y >> 8) & 0xffu),
                               fmaf(x1.z, float((up.y >> 16) & 0xffu),
                                    x1.w * float(up.y >> 24))))))));
            u_acc[r] = fmaf(bf16_to_f32(__ldg(up_s + g_off)), udot,
                            fmaf(bf16_to_f32(__ldg(up_b + g_off)), xsum, u_acc[r]));
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float gv = simd_sum(g_acc[r]);
        const float uv = simd_sum(u_acc[r]);
        const uint row = i0 + r;
        if (lane == 0u && row < p.I) {
            const float silu = gv / (1.0f + expf(-gv));
            inter[static_cast<ulong>(sk) * static_cast<ulong>(p.I) + static_cast<ulong>(row)] =
                f32_to_bf16(silu * uv);
        }
    }
}

TENSA_KERNEL moe_down_combine_q8(
    TENSA_GRID_PARAM,
    const bf16_t* inter,
    const uchar* down_q,
    const bf16_t* down_s,
    const bf16_t* down_b,
    const uint* topk_idx,
    const float* topk_w,
    const bf16_t* shared_out,
    bf16_t* hidden,
    MoeParams p
) {
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint d0 = gid.y * NR;
    const uint s = gid.z;
    if (d0 >= p.D || s >= p.S) return;

    const uint n_groups = p.I / 64u;
    float tot[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0u; k < p.top_k; ++k) {
        const uint sk = s * p.top_k + k;
        const uint e = topk_idx[sk];
        const float wk = topk_w[sk];
        const bf16_t* inp = inter + static_cast<ulong>(sk) * static_cast<ulong>(p.I);
        const ulong e_row_base = static_cast<ulong>(e) * static_cast<ulong>(p.D);

        float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint g = lane >> 3; g < n_groups; g += 4u) {
            const uint i = g * 64u + (lane & 7u) * 8u;
            const float4 v0 = bf16x4_to_f32x4(inp + i);
            const float4 v1 = bf16x4_to_f32x4(inp + i + 4u);
            const float isum = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w);

#pragma unroll
            for (uint r = 0u; r < NR; ++r) {
                const ulong row = e_row_base + static_cast<ulong>(min(d0 + r, p.D - 1u));
                const uint2 wp = __ldg(reinterpret_cast<const uint2*>(
                    down_q + row * static_cast<ulong>(p.I) + static_cast<ulong>(i)
                ));
                const float dot = fmaf(v0.x, float(wp.x & 0xffu),
                                  fmaf(v0.y, float((wp.x >> 8) & 0xffu),
                                  fmaf(v0.z, float((wp.x >> 16) & 0xffu),
                                  fmaf(v0.w, float(wp.x >> 24),
                                  fmaf(v1.x, float(wp.y & 0xffu),
                                  fmaf(v1.y, float((wp.y >> 8) & 0xffu),
                                  fmaf(v1.z, float((wp.y >> 16) & 0xffu),
                                       v1.w * float(wp.y >> 24))))))));
                const ulong g_off = row * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
                acc[r] = fmaf(bf16_to_f32(__ldg(down_s + g_off)), dot,
                              fmaf(bf16_to_f32(__ldg(down_b + g_off)), isum, acc[r]));
            }
        }
#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            tot[r] = fmaf(wk, acc[r], tot[r]);
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float val = simd_sum(tot[r]);
        const uint col = d0 + r;
        if (lane == 0u && col < p.D) {
            const ulong idx = static_cast<ulong>(s) * static_cast<ulong>(p.D) + static_cast<ulong>(col);
            hidden[idx] = f32_to_bf16(bf16_to_f32(hidden[idx]) + bf16_to_f32(shared_out[idx]) + val);
        }
    }
}
// ============================================================================
// GPU Grouped-GEMM MoE Prefill (32x weight reuse via SM80 BF16 Tensor Cores!)
// ============================================================================

TENSA_KERNEL moe_group_tokens(
    TENSA_GRID_PARAM,
    const uint* topk_idx,
    uint* expert_offsets,
    uint* sorted_tokens,
    uint* inv_map,
    MoeParams p
) {
    const uint tid = thread_index_in_threadgroup();
    const uint total = p.S * p.top_k;
    uint cnt = 0u;
    if (tid < p.E) {
        for (uint sk = 0u; sk < total; ++sk) {
            if (__ldg(topk_idx + sk) == tid) ++cnt;
        }
    }
    __shared__ uint s_cnt[64];
    if (tid < 64u) s_cnt[tid] = cnt;
    __syncthreads();
    if (tid == 0u) {
        uint acc = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            expert_offsets[e] = acc;
            const uint c = s_cnt[e];
            s_cnt[e] = acc;
            acc += c;
        }
        expert_offsets[p.E] = acc;
    }
    __syncthreads();
    if (tid < p.E) {
        uint pos = s_cnt[tid];
        for (uint sk = 0u; sk < total; ++sk) {
            if (__ldg(topk_idx + sk) == tid) {
                sorted_tokens[pos] = sk / p.top_k;
                inv_map[sk] = pos;
                ++pos;
            }
        }
    }
}

TENSA_KERNEL moe_scatter_combine_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* down_grouped,
    const uint* inv_map,
    const float* topk_w,
    const bf16_t* shared_out,
    bf16_t* hidden,
    MoeParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint s = gid.y;
    if (d >= p.D || s >= p.S) return;
    const ulong idx = static_cast<ulong>(s) * static_cast<ulong>(p.D) + static_cast<ulong>(d);
    float acc = bf16_to_f32(hidden[idx]) + bf16_to_f32(__ldg(shared_out + idx));
    for (uint k = 0u; k < p.top_k; ++k) {
        const uint sk = s * p.top_k + k;
        const uint pos = __ldg(inv_map + sk);
        acc = fmaf(
            __ldg(topk_w + sk),
            bf16_to_f32(__ldg(down_grouped + static_cast<ulong>(pos) * static_cast<ulong>(p.D) + static_cast<ulong>(d))),
            acc
        );
    }
    hidden[idx] = f32_to_bf16(acc);
}

namespace usvg_moe_detail {

__device__ __forceinline__ uint pack2_bf16(bf16_t lo, bf16_t hi) {
    return static_cast<uint>(lo) | (static_cast<uint>(hi) << 16);
}

template <int BITS>
__device__ __forceinline__ void dequant_tile_32x64_cu(
    const uchar* W_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* sB,
    ulong row_base,
    uint col0,
    uint n_dim,
    uint k_dim,
    uint g,
    uint tid
) {
    constexpr uint BK = 64u;
    const uint n_groups = k_dim / 64u;
    const uint k_bytes = (BITS == 8) ? k_dim : (k_dim >> 1);
    const uint r = tid >> 2;
    const uint chunk = (tid & 3u) << 4;
    const uint gn = col0 + r;
    const uint k0 = g * BK;
    bf16_t* dst = sB + r * BK + chunk;
    if (gn < n_dim) {
        const ulong full_row = row_base + static_cast<ulong>(gn);
        const ulong gidx = full_row * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
        const float sc = bf16_to_f32(__ldg(scales + gidx));
        const float zr = bf16_to_f32(__ldg(biases + gidx));
        if constexpr (BITS == 8) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(W_q + full_row * static_cast<ulong>(k_bytes) + static_cast<ulong>(k0 + chunk)));
            const uint ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                dst[j * 4u + 0u] = f32_to_bf16(fmaf(float( ws[j]        & 0xFFu), sc, zr));
                dst[j * 4u + 1u] = f32_to_bf16(fmaf(float((ws[j] >>  8) & 0xFFu), sc, zr));
                dst[j * 4u + 2u] = f32_to_bf16(fmaf(float((ws[j] >> 16) & 0xFFu), sc, zr));
                dst[j * 4u + 3u] = f32_to_bf16(fmaf(float((ws[j] >> 24) & 0xFFu), sc, zr));
            }
        } else {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(W_q + full_row * static_cast<ulong>(k_bytes) + static_cast<ulong>((k0 + chunk) >> 1)));
            const uint ws[2] = {raw.x, raw.y};
#pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                dst[j * 8u + 0u] = f32_to_bf16(fmaf(float( ws[j]        & 0xFu), sc, zr));
                dst[j * 8u + 1u] = f32_to_bf16(fmaf(float((ws[j] >>  4) & 0xFu), sc, zr));
                dst[j * 8u + 2u] = f32_to_bf16(fmaf(float((ws[j] >>  8) & 0xFu), sc, zr));
                dst[j * 8u + 3u] = f32_to_bf16(fmaf(float((ws[j] >> 12) & 0xFu), sc, zr));
                dst[j * 8u + 4u] = f32_to_bf16(fmaf(float((ws[j] >> 16) & 0xFu), sc, zr));
                dst[j * 8u + 5u] = f32_to_bf16(fmaf(float((ws[j] >> 20) & 0xFu), sc, zr));
                dst[j * 8u + 6u] = f32_to_bf16(fmaf(float((ws[j] >> 24) & 0xFu), sc, zr));
                dst[j * 8u + 7u] = f32_to_bf16(fmaf(float((ws[j] >> 28) & 0xFu), sc, zr));
            }
        }
    } else {
#pragma unroll
        for (uint j = 0u; j < 16u; ++j) dst[j] = 0u;
    }
}

__device__ __forceinline__ void mma_tile_32x32x64_cu(
    const bf16_t* sA,
    const bf16_t* sB,
    uint wm,
    uint wn,
    uint lane,
    float (&acc)[2][4]
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint gid4 = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint row_a0 = wm * 16u + gid4;
    const uint row_a1 = row_a0 + 8u;
#pragma unroll
    for (uint kd = 0u; kd < 64u; kd += 16u) {
        uint a[4];
        a[0] = pack2_bf16(sA[row_a0 * 64u + kd + tid4 * 2u],      sA[row_a0 * 64u + kd + tid4 * 2u + 1u]);
        a[1] = pack2_bf16(sA[row_a1 * 64u + kd + tid4 * 2u],      sA[row_a1 * 64u + kd + tid4 * 2u + 1u]);
        a[2] = pack2_bf16(sA[row_a0 * 64u + kd + tid4 * 2u + 8u], sA[row_a0 * 64u + kd + tid4 * 2u + 9u]);
        a[3] = pack2_bf16(sA[row_a1 * 64u + kd + tid4 * 2u + 8u], sA[row_a1 * 64u + kd + tid4 * 2u + 9u]);
#pragma unroll
        for (uint nj = 0u; nj < 2u; ++nj) {
            const uint bn = wn * 16u + nj * 8u + gid4;
            uint b_frag[2];
            b_frag[0] = pack2_bf16(sB[bn * 64u + kd + tid4 * 2u],      sB[bn * 64u + kd + tid4 * 2u + 1u]);
            b_frag[1] = pack2_bf16(sB[bn * 64u + kd + tid4 * 2u + 8u], sB[bn * 64u + kd + tid4 * 2u + 9u]);
            tensa_mma_m16n8k16_bf16(acc[nj], a, b_frag, acc[nj]);
        }
    }
#endif
}

__device__ __forceinline__ void load_bf16_tile_32x64_cu(
    const bf16_t* src,
    bf16_t* dst_tile,
    ulong row_base,
    uint valid_rows,
    uint k_dim,
    uint k0,
    uint tid
) {
    constexpr uint BK = 64u;
    const uint r = tid >> 2;
    const uint chunk = (tid & 3u) << 4;
    uint4* dst4 = reinterpret_cast<uint4*>(dst_tile + r * BK + chunk);
    if (r < valid_rows) {
        const uint4* src4 = reinterpret_cast<const uint4*>(
            src + (row_base + static_cast<ulong>(r)) * static_cast<ulong>(k_dim) + static_cast<ulong>(k0 + chunk)
        );
        dst4[0] = __ldg(src4 + 0);
        dst4[1] = __ldg(src4 + 1);
    } else {
        dst4[0] = make_uint4(0, 0, 0, 0);
        dst4[1] = make_uint4(0, 0, 0, 0);
    }
}

template <bool SWIGLU>
__device__ __forceinline__ void store_tile_32x32_cu(
    const float (&c0)[2][4],
    const float (&c1)[2][4],
    bf16_t* out,
    uint row_off,
    uint m_rem,
    uint col0,
    uint n_dim,
    uint wm,
    uint wn,
    uint lane
) {
    const uint gid4 = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint r0 = wm * 16u + gid4;
    const uint r1 = r0 + 8u;
    auto cvt = [](float a, float b) -> bf16_t {
        if constexpr (SWIGLU) return f32_to_bf16((a / (1.0f + expf(-a))) * b);
        else return f32_to_bf16(a);
    };
#pragma unroll
    for (uint nj = 0u; nj < 2u; ++nj) {
        const uint c0_idx = col0 + wn * 16u + nj * 8u + tid4 * 2u;
        if (r0 < m_rem && c0_idx + 1u < n_dim) {
            const ulong dst0 = static_cast<ulong>(row_off + r0) * static_cast<ulong>(n_dim) + c0_idx;
            out[dst0]      = cvt(c0[nj][0], c1[nj][0]);
            out[dst0 + 1u] = cvt(c0[nj][1], c1[nj][1]);
        }
        if (r1 < m_rem && c0_idx + 1u < n_dim) {
            const ulong dst1 = static_cast<ulong>(row_off + r1) * static_cast<ulong>(n_dim) + c0_idx;
            out[dst1]      = cvt(c0[nj][2], c1[nj][2]);
            out[dst1 + 1u] = cvt(c0[nj][3], c1[nj][3]);
        }
    }
}

// BITS == 0: BF16 weights (`gate_q`/`up_q` cast as `const bf16_t*`); BITS in {4, 8}: quantized weights.
template <int BITS>
__device__ __forceinline__ void grouped_gate_up_cu(
    const uint3 tgid, uint tid, uint sgitg, uint lane,
    const bf16_t* x_grouped,
    const void* gate_w, const bf16_t* gate_s, const bf16_t* gate_b,
    const void* up_w, const bf16_t* up_s, const bf16_t* up_b,
    const uint* expert_offsets, bf16_t* inter_grouped, MoeParams p
) {
    constexpr uint BM = 32u, BN = 32u, BK = 64u;
    const uint e = tgid.z;
    if (e >= p.E) return;
    const uint off = __ldg(expert_offsets + e);
    const uint cnt = __ldg(expert_offsets + e + 1u) - off;
    const uint local_m0 = tgid.y * BM, col0 = tgid.x * BN;
    if (local_m0 >= cnt || col0 >= p.I) return;

    const uint m_rem = min(BM, cnt - local_m0);
    const uint n_rem = min(BN, p.I - col0);
    const ulong e_row_base = static_cast<ulong>(e) * static_cast<ulong>(p.I);
    const uint n_groups = p.D / BK;

    __shared__ bf16_t sA[BM * BK];
    __shared__ bf16_t sB[BN * BK];
    const uint wm = sgitg >> 1, wn = sgitg & 1u;
    float cG[2][4] = {{0,0,0,0}, {0,0,0,0}};
    float cU[2][4] = {{0,0,0,0}, {0,0,0,0}};

    for (uint g = 0u; g < n_groups; ++g) {
        const uint k0 = g * BK;
        load_bf16_tile_32x64_cu(x_grouped, sA, static_cast<ulong>(off + local_m0), m_rem, p.D, k0, tid);
        if constexpr (BITS == 0) {
            load_bf16_tile_32x64_cu(static_cast<const bf16_t*>(gate_w), sB, e_row_base + col0, n_rem, p.D, k0, tid);
        } else {
            dequant_tile_32x64_cu<BITS>(static_cast<const uchar*>(gate_w), gate_s, gate_b, sB, e_row_base, col0, p.I, p.D, g, tid);
        }
        __syncthreads();
        mma_tile_32x32x64_cu(sA, sB, wm, wn, lane, cG);
        __syncthreads();

        if constexpr (BITS == 0) {
            load_bf16_tile_32x64_cu(static_cast<const bf16_t*>(up_w), sB, e_row_base + col0, n_rem, p.D, k0, tid);
        } else {
            dequant_tile_32x64_cu<BITS>(static_cast<const uchar*>(up_w), up_s, up_b, sB, e_row_base, col0, p.I, p.D, g, tid);
        }
        __syncthreads();
        mma_tile_32x32x64_cu(sA, sB, wm, wn, lane, cU);
        __syncthreads();
    }
    store_tile_32x32_cu<true>(cG, cU, inter_grouped, off + local_m0, m_rem, col0, p.I, wm, wn, lane);
}

template <int BITS>
__device__ __forceinline__ void grouped_down_cu(
    const uint3 tgid, uint tid, uint sgitg, uint lane,
    const bf16_t* inter_grouped,
    const void* down_w, const bf16_t* down_s, const bf16_t* down_b,
    const uint* expert_offsets, bf16_t* down_grouped, MoeParams p
) {
    constexpr uint BM = 32u, BN = 32u, BK = 64u;
    const uint e = tgid.z;
    if (e >= p.E) return;
    const uint off = __ldg(expert_offsets + e);
    const uint cnt = __ldg(expert_offsets + e + 1u) - off;
    const uint local_m0 = tgid.y * BM, col0 = tgid.x * BN;
    if (local_m0 >= cnt || col0 >= p.D) return;

    const uint m_rem = min(BM, cnt - local_m0);
    const uint n_rem = min(BN, p.D - col0);
    const ulong e_row_base = static_cast<ulong>(e) * static_cast<ulong>(p.D);
    const uint n_groups = p.I / BK;

    __shared__ bf16_t sA[BM * BK];
    __shared__ bf16_t sB[BN * BK];
    const uint wm = sgitg >> 1, wn = sgitg & 1u;
    float cD[2][4] = {{0,0,0,0}, {0,0,0,0}};

    for (uint g = 0u; g < n_groups; ++g) {
        const uint k0 = g * BK;
        load_bf16_tile_32x64_cu(inter_grouped, sA, static_cast<ulong>(off + local_m0), m_rem, p.I, k0, tid);
        if constexpr (BITS == 0) {
            load_bf16_tile_32x64_cu(static_cast<const bf16_t*>(down_w), sB, e_row_base + col0, n_rem, p.I, k0, tid);
        } else {
            dequant_tile_32x64_cu<BITS>(static_cast<const uchar*>(down_w), down_s, down_b, sB, e_row_base, col0, p.D, p.I, g, tid);
        }
        __syncthreads();
        mma_tile_32x32x64_cu(sA, sB, wm, wn, lane, cD);
        __syncthreads();
    }
    store_tile_32x32_cu<false>(cD, cD, down_grouped, off + local_m0, m_rem, col0, p.D, wm, wn, lane);
}

} // namespace usvg_moe_detail

TENSA_KERNEL moe_grouped_gate_up_swiglu_bf16(
    TENSA_GRID_PARAM, const bf16_t* x_grouped, const bf16_t* gate_w, const bf16_t* up_w,
    const uint* expert_offsets, bf16_t* inter_grouped, MoeParams p
) {
    usvg_moe_detail::grouped_gate_up_cu<0>(threadgroup_position_in_grid(), thread_index_in_threadgroup(), simdgroup_index_in_threadgroup(), thread_index_in_simdgroup(), x_grouped, gate_w, nullptr, nullptr, up_w, nullptr, nullptr, expert_offsets, inter_grouped, p);
}

TENSA_KERNEL moe_grouped_gate_up_swiglu_q8(
    TENSA_GRID_PARAM, const bf16_t* x_grouped,
    const uchar* gate_q, const bf16_t* gate_s, const bf16_t* gate_b,
    const uchar* up_q, const bf16_t* up_s, const bf16_t* up_b,
    const uint* expert_offsets, bf16_t* inter_grouped, MoeParams p
) {
    usvg_moe_detail::grouped_gate_up_cu<8>(threadgroup_position_in_grid(), thread_index_in_threadgroup(), simdgroup_index_in_threadgroup(), thread_index_in_simdgroup(), x_grouped, gate_q, gate_s, gate_b, up_q, up_s, up_b, expert_offsets, inter_grouped, p);
}

TENSA_KERNEL moe_grouped_gate_up_swiglu_q4(
    TENSA_GRID_PARAM, const bf16_t* x_grouped,
    const uchar* gate_q, const bf16_t* gate_s, const bf16_t* gate_b,
    const uchar* up_q, const bf16_t* up_s, const bf16_t* up_b,
    const uint* expert_offsets, bf16_t* inter_grouped, MoeParams p
) {
    usvg_moe_detail::grouped_gate_up_cu<4>(threadgroup_position_in_grid(), thread_index_in_threadgroup(), simdgroup_index_in_threadgroup(), thread_index_in_simdgroup(), x_grouped, gate_q, gate_s, gate_b, up_q, up_s, up_b, expert_offsets, inter_grouped, p);
}

TENSA_KERNEL moe_grouped_down_bf16(
    TENSA_GRID_PARAM, const bf16_t* inter_grouped, const bf16_t* down_w,
    const uint* expert_offsets, bf16_t* down_grouped, MoeParams p
) {
    usvg_moe_detail::grouped_down_cu<0>(threadgroup_position_in_grid(), thread_index_in_threadgroup(), simdgroup_index_in_threadgroup(), thread_index_in_simdgroup(), inter_grouped, down_w, nullptr, nullptr, expert_offsets, down_grouped, p);
}

TENSA_KERNEL moe_grouped_down_q8(
    TENSA_GRID_PARAM, const bf16_t* inter_grouped,
    const uchar* down_q, const bf16_t* down_s, const bf16_t* down_b,
    const uint* expert_offsets, bf16_t* down_grouped, MoeParams p
) {
    usvg_moe_detail::grouped_down_cu<8>(threadgroup_position_in_grid(), thread_index_in_threadgroup(), simdgroup_index_in_threadgroup(), thread_index_in_simdgroup(), inter_grouped, down_q, down_s, down_b, expert_offsets, down_grouped, p);
}

TENSA_KERNEL moe_grouped_down_q4(
    TENSA_GRID_PARAM, const bf16_t* inter_grouped,
    const uchar* down_q, const bf16_t* down_s, const bf16_t* down_b,
    const uint* expert_offsets, bf16_t* down_grouped, MoeParams p
) {
    usvg_moe_detail::grouped_down_cu<4>(threadgroup_position_in_grid(), thread_index_in_threadgroup(), simdgroup_index_in_threadgroup(), thread_index_in_simdgroup(), inter_grouped, down_q, down_s, down_b, expert_offsets, down_grouped, p);
}
