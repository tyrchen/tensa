#include "common.cuh"

// ============================================================================
// Unlimited-SVG DeepEncoder Vision Kernels (SAM-ViT-B, CLIP-L-14, Projector)
// ============================================================================

struct PatchEmbedParams {
    uint img_size;
    uint patch_size;
    uint grid_size;
    uint out_chans;
};

struct LayerNormParams {
    uint rows;
    uint dim;
    float eps;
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

struct ClipEmbedParams {
    uint num_patches;
    uint dim;
};

struct ClipAttnParams {
    uint seq;
    uint num_heads;
    uint head_dim;
    float scale;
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

TENSA_KERNEL layernorm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight,
    const bf16_t* bias,
    bf16_t* out,
    LayerNormParams p
) {
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (row >= p.rows) return;

    const bf16_t* xr = x + static_cast<ulong>(row) * static_cast<ulong>(p.dim);
    bf16_t* yr = out + static_cast<ulong>(row) * static_cast<ulong>(p.dim);

    const bool vec8 = ((p.dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(weight) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(bias) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(yr) & 15u) == 0u);

    float local_sum = 0.0f;
    if (vec8) {
        const uint d8 = p.dim >> 3;
        const uint4* xv4 = reinterpret_cast<const uint4*>(xr);
        for (uint i = tid; i < d8; i += 256u) {
            uint4 v = __ldg(xv4 + i);
            local_sum += (bf16_to_f32(v.x & 0xffffu) + bf16_to_f32(v.x >> 16))
                       + (bf16_to_f32(v.y & 0xffffu) + bf16_to_f32(v.y >> 16))
                       + (bf16_to_f32(v.z & 0xffffu) + bf16_to_f32(v.z >> 16))
                       + (bf16_to_f32(v.w & 0xffffu) + bf16_to_f32(v.w >> 16));
        }
    } else {
        for (uint d = tid; d < p.dim; d += 256u) {
            local_sum += bf16_to_f32(__ldg(xr + d));
        }
    }
    const float sg_sum = simd_sum(local_sum);
    __shared__ float s_buf[8];
    if (lane == 0u) s_buf[sgitg] = sg_sum;
    __syncthreads();

    if (sgitg == 0u) {
        const float v = (lane < 8u) ? s_buf[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) s_buf[0] = tot / float(p.dim);
    }
    __syncthreads();
    const float mean = s_buf[0];

    float local_var = 0.0f;
    if (vec8) {
        const uint d8 = p.dim >> 3;
        const uint4* xv4 = reinterpret_cast<const uint4*>(xr);
        for (uint i = tid; i < d8; i += 256u) {
            uint4 v = __ldg(xv4 + i);
            float d0 = bf16_to_f32(v.x & 0xffffu) - mean, d1 = bf16_to_f32(v.x >> 16) - mean;
            float d2 = bf16_to_f32(v.y & 0xffffu) - mean, d3 = bf16_to_f32(v.y >> 16) - mean;
            float d4 = bf16_to_f32(v.z & 0xffffu) - mean, d5 = bf16_to_f32(v.z >> 16) - mean;
            float d6 = bf16_to_f32(v.w & 0xffffu) - mean, d7 = bf16_to_f32(v.w >> 16) - mean;
            local_var = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                        fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, fmaf(d7, d7, local_var))))))));
        }
    } else {
        for (uint d = tid; d < p.dim; d += 256u) {
            const float diff = bf16_to_f32(__ldg(xr + d)) - mean;
            local_var = fmaf(diff, diff, local_var);
        }
    }
    const float sg_var = simd_sum(local_var);
    if (lane == 0u) s_buf[sgitg] = sg_var;
    __syncthreads();

    if (sgitg == 0u) {
        const float v = (lane < 8u) ? s_buf[lane] : 0.0f;
        const float tot = simd_sum(v);
        if (lane == 0u) s_buf[0] = rsqrtf(tot / float(p.dim) + p.eps);
    }
    __syncthreads();
    const float inv_std = s_buf[0];

    if (vec8) {
        const uint d8 = p.dim >> 3;
        const uint4* xv4 = reinterpret_cast<const uint4*>(xr);
        const uint4* wv4 = reinterpret_cast<const uint4*>(weight);
        const uint4* bv4 = reinterpret_cast<const uint4*>(bias);
        uint4* yv4 = reinterpret_cast<uint4*>(yr);
        auto pack2 = [](float a, float b) -> uint {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            return tensa_f32x2_to_bf16x2(a, b);
#else
            return static_cast<uint>(f32_to_bf16(a)) | (static_cast<uint>(f32_to_bf16(b)) << 16);
#endif
        };
        for (uint i = tid; i < d8; i += 256u) {
            uint4 xv = __ldg(xv4 + i), wv = __ldg(wv4 + i), bv = __ldg(bv4 + i);
            yv4[i] = make_uint4(
                pack2(fmaf((bf16_to_f32(xv.x & 0xffffu) - mean) * inv_std, bf16_to_f32(wv.x & 0xffffu), bf16_to_f32(bv.x & 0xffffu)),
                      fmaf((bf16_to_f32(xv.x >> 16)     - mean) * inv_std, bf16_to_f32(wv.x >> 16),     bf16_to_f32(bv.x >> 16))),
                pack2(fmaf((bf16_to_f32(xv.y & 0xffffu) - mean) * inv_std, bf16_to_f32(wv.y & 0xffffu), bf16_to_f32(bv.y & 0xffffu)),
                      fmaf((bf16_to_f32(xv.y >> 16)     - mean) * inv_std, bf16_to_f32(wv.y >> 16),     bf16_to_f32(bv.y >> 16))),
                pack2(fmaf((bf16_to_f32(xv.z & 0xffffu) - mean) * inv_std, bf16_to_f32(wv.z & 0xffffu), bf16_to_f32(bv.z & 0xffffu)),
                      fmaf((bf16_to_f32(xv.z >> 16)     - mean) * inv_std, bf16_to_f32(wv.z >> 16),     bf16_to_f32(bv.z >> 16))),
                pack2(fmaf((bf16_to_f32(xv.w & 0xffffu) - mean) * inv_std, bf16_to_f32(wv.w & 0xffffu), bf16_to_f32(bv.w & 0xffffu)),
                      fmaf((bf16_to_f32(xv.w >> 16)     - mean) * inv_std, bf16_to_f32(wv.w >> 16),     bf16_to_f32(bv.w >> 16)))
            );
        }
    } else {
        for (uint d = tid; d < p.dim; d += 256u) {
            const float norm = (bf16_to_f32(__ldg(xr + d)) - mean) * inv_std;
            yr[d] = f32_to_bf16(fmaf(norm, bf16_to_f32(__ldg(weight + d)), bf16_to_f32(__ldg(bias + d))));
        }
    }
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

TENSA_KERNEL conv2d_nhwc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight_oihw,
    bf16_t* out,
    Conv2dParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint oc = gid.x;
    const uint ow = gid.y;
    const uint oh = gid.z;
    if (oc >= p.out_c || ow >= p.out_w || oh >= p.out_h) return;

    const uint kk = p.k * p.k;
    const bf16_t* w_oc = weight_oihw + static_cast<ulong>(oc) * static_cast<ulong>(p.in_c) * static_cast<ulong>(kk);
    float acc = 0.0f;

    for (uint ky = 0u; ky < p.k; ++ky) {
        const int ih = int(oh * p.stride + ky) - int(p.pad);
        if (ih < 0 || ih >= int(p.in_h)) continue;
        for (uint kx = 0u; kx < p.k; ++kx) {
            const int iw = int(ow * p.stride + kx) - int(p.pad);
            if (iw < 0 || iw >= int(p.in_w)) continue;
            const bf16_t* x_px = x + (static_cast<ulong>(ih) * static_cast<ulong>(p.in_w) + static_cast<ulong>(iw))
                * static_cast<ulong>(p.in_c);
            const uint k_off = ky * p.k + kx;
            for (uint ic = 0u; ic < p.in_c; ++ic) {
                acc = fmaf(
                    bf16_to_f32(__ldg(x_px + ic)),
                    bf16_to_f32(__ldg(w_oc + static_cast<ulong>(ic) * static_cast<ulong>(kk) + static_cast<ulong>(k_off))),
                    acc
                );
            }
        }
    }

    out[(static_cast<ulong>(oh) * static_cast<ulong>(p.out_w) + static_cast<ulong>(ow)) * static_cast<ulong>(p.out_c)
        + static_cast<ulong>(oc)] = f32_to_bf16(acc);
}

TENSA_KERNEL im2col_2d_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* col,
    Conv2dParams p
) {
    const uint3 gid = thread_position_in_grid();
    const uint col_k = gid.x;
    const uint out_pos = gid.y;
    const uint kk_c = p.k * p.k * p.in_c;
    const uint out_hw = p.out_h * p.out_w;
    if (col_k >= kk_c || out_pos >= out_hw) return;
    const uint oh = out_pos / p.out_w;
    const uint ow = out_pos % p.out_w;
    const uint k_idx = col_k / p.in_c;
    const uint ic = col_k % p.in_c;
    const uint ky = k_idx / p.k;
    const uint kx = k_idx % p.k;
    const int ih = int(oh * p.stride + ky) - int(p.pad);
    const int iw = int(ow * p.stride + kx) - int(p.pad);
    bf16_t v = 0u;
    if (ih >= 0 && ih < int(p.in_h) && iw >= 0 && iw < int(p.in_w)) {
        v = __ldg(x + (static_cast<ulong>(ih) * static_cast<ulong>(p.in_w) + static_cast<ulong>(iw))
            * static_cast<ulong>(p.in_c) + static_cast<ulong>(ic));
    }
    col[static_cast<ulong>(out_pos) * static_cast<ulong>(kk_c) + static_cast<ulong>(col_k)] = v;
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

// SM80 BF16 Tensor Core Tiled CLIP FlashAttention-2 (BQ=32, BK=32, D=64).
// Grid: (ceil(seq / 32), num_heads, 1), Block: (128, 1, 1).
TENSA_KERNEL clip_flash_attn_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* qkv,
    bf16_t* out,
    ClipAttnParams p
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
    if (q_base >= p.seq || head >= p.num_heads) return;

    const uint dim = p.num_heads * D;
    const uint qkv_stride = 3u * dim;
    const uint sg_q0 = sgitg * 8u;

    __shared__ bf16_t sQ[BQ * D];
    __shared__ bf16_t sKV[BK * D];
    __shared__ bf16_t sP[BQ * BK];
    __shared__ float sS[BQ * BK];
    __shared__ float sAlpha[BQ];
    __shared__ float sInvSum[BQ];

    for (uint idx = tid; idx < BQ * D; idx += 128u) {
        const uint r = idx >> 6;
        const uint d = idx & 63u;
        const uint qt = q_base + r;
        sQ[idx] = (qt < p.seq)
            ? __ldg(qkv + static_cast<ulong>(qt) * static_cast<ulong>(qkv_stride) + static_cast<ulong>(head * D + d))
            : 0u;
    }
    __syncthreads();

    float rmax[8], rsum[8];
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        rmax[r] = -1e30f;
        rsum[r] = 0.0f;
    }

    const uint wm = sgitg >> 1;
    const uint wn = sgitg & 1u;
    const uint gid4 = lane >> 2;
    const uint tid4 = lane & 3u;
    auto pack2 = [](bf16_t lo, bf16_t hi) -> uint {
        return static_cast<uint>(lo) | (static_cast<uint>(hi) << 16);
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float o_acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i) o_acc[j][i] = 0.0f;
#else
    float q0_reg[8], q1_reg[8], o0[8], o1[8];
    for (uint r = 0u; r < 8u; ++r) {
        q0_reg[r] = bf16_to_f32(sQ[(sg_q0 + r) * D + lane]);
        q1_reg[r] = bf16_to_f32(sQ[(sg_q0 + r) * D + lane + 32u]);
        o0[r] = 0.0f; o1[r] = 0.0f;
    }
#endif

    for (uint k_base = 0u; k_base < p.seq; k_base += BK) {
        const uint k_lim = min(BK, p.seq - k_base);
        for (uint idx = tid; idx < BK * D; idx += 128u) {
            const uint kk = idx >> 6;
            const uint d = idx & 63u;
            const ulong k_off = static_cast<ulong>(k_base + kk) * static_cast<ulong>(qkv_stride)
                + static_cast<ulong>(dim + head * D + d);
            sKV[idx] = (kk < k_lim) ? __ldg(qkv + k_off) : 0u;
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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

#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const uint row = sg_q0 + r;
            const float sc = (lane < k_lim) ? (sS[row * BK + lane] * p.scale) : -1e30f;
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

        for (uint idx = tid; idx < BK * D; idx += 128u) {
            const uint kk = idx >> 6;
            const uint d = idx & 63u;
            const ulong v_off = static_cast<ulong>(k_base + kk) * static_cast<ulong>(qkv_stride)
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

    bf16_t* out_base = out + static_cast<ulong>(q_base) * static_cast<ulong>(dim) + static_cast<ulong>(head * D);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint row_a0 = wm * 16u + gid4;
    const uint row_a1 = row_a0 + 8u;
    const float inv0 = sInvSum[row_a0];
    const float inv1 = sInvSum[row_a1];
#pragma unroll
    for (uint dj = 0u; dj < 4u; ++dj) {
        const uint col0 = wn * 32u + dj * 8u + tid4 * 2u;
        if (q_base + row_a0 < p.seq) {
            out_base[static_cast<ulong>(row_a0) * static_cast<ulong>(dim) + col0]      = f32_to_bf16(o_acc[dj][0] * inv0);
            out_base[static_cast<ulong>(row_a0) * static_cast<ulong>(dim) + col0 + 1u] = f32_to_bf16(o_acc[dj][1] * inv0);
        }
        if (q_base + row_a1 < p.seq) {
            out_base[static_cast<ulong>(row_a1) * static_cast<ulong>(dim) + col0]      = f32_to_bf16(o_acc[dj][2] * inv1);
            out_base[static_cast<ulong>(row_a1) * static_cast<ulong>(dim) + col0 + 1u] = f32_to_bf16(o_acc[dj][3] * inv1);
        }
    }
#else
    for (uint r = 0u; r < 8u; ++r) {
        const uint qr = sg_q0 + r;
        if (q_base + qr < p.seq) {
            const float inv = sInvSum[qr];
            out_base[static_cast<ulong>(qr) * static_cast<ulong>(dim) + lane]       = f32_to_bf16(o0[r] * inv);
            out_base[static_cast<ulong>(qr) * static_cast<ulong>(dim) + lane + 32u] = f32_to_bf16(o1[r] * inv);
        }
    }
#endif
}

TENSA_KERNEL gelu_exact_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    uint n
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    x[gid] = f32_to_bf16(tensa_gelu_exact_f32(bf16_to_f32(x[gid])));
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

TENSA_KERNEL residual_add_bf16(
    TENSA_GRID_PARAM,
    bf16_t* dst,
    const bf16_t* src,
    uint n
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    dst[gid] = f32_to_bf16(bf16_to_f32(dst[gid]) + bf16_to_f32(src[gid]));
}

TENSA_KERNEL concat_clip_sam_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* clip_out,
    const bf16_t* sam_hwc,
    bf16_t* out,
    uint num_patches
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint tok = gid.y;
    if (d >= 2048u || tok >= num_patches) return;

    const bf16_t v = (d < 1024u)
        ? clip_out[static_cast<ulong>(tok + 1u) * 1024ull + static_cast<ulong>(d)]
        : sam_hwc[static_cast<ulong>(tok) * 1024ull + static_cast<ulong>(d - 1024u)];
    out[static_cast<ulong>(tok) * 2048ull + static_cast<ulong>(d)] = v;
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
