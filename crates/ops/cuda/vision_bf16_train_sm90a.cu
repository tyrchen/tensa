#include "common.cuh"

// ============================================================================
// Hopper SM90a (`compute_90a`) Warpgroup Tensor Core (`wgmma.mma_async`) Kernels
//
// 100% generic vision/diffusion training kernels:
// 1. 2-Stage Async WGMMA 3x3 Implicit GEMM Conv2d (`fwd`, `fwd_dual`, `bwd_dx`,
//    `bwd_dx_dual`, and spatial Split-P `bwd_dw`) with fused Bias + Act epilogue.
// 2. Hopper WGMMA FlashAttention-3 Forward + LSE (`d128`, `d256`) with `SWIZZLE_128B`
//    panelized SMEM and 2-group `cp.async` overlap.
//
// Compiled cleanly under `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(TENSA_CUDA_SM90A)`.
// Non-Hopper GPUs (SM80/SM89) automatically fall back to `vision_bf16_train.cu`.
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(TENSA_CUDA_SM90A)

// Helper: load a `[ROWS, 64]` BF16 panel into `SWIZZLE_128B` SMEM using `cp.async.cg` (128B/row).
// `smem` MUST be 128-byte aligned (`__shared__ __align__(128)`).
template <uint ROWS, uint THREADS>
__device__ __forceinline__ void sm90a_load_panel64_sw128_async(
    ushort* smem_panel,
    const bf16_t* gmem_base,
    uint row_start,
    uint row_limit,
    uint col_offset,
    uint hd,
    ulong inner_dim,
    uint tid
) {
    // 8 chunks of 16B (8 BF16) per row -> ROWS * 8 total chunks.
    for (uint idx = tid; idx < ROWS * 8u; idx += THREADS) {
        const uint lr = idx >> 3;
        const uint c16 = idx & 7u;
        const uint gr = row_start + lr;
        const uint gd = col_offset + (c16 << 3);
        const uint sw_c16 = c16 ^ (lr & 7u);
        ushort* dst = smem_panel + lr * 64u + (sw_c16 << 3);
        if (gr < row_limit && gd + 8u <= hd) {
            tensa_cp_async_16(dst, gmem_base + static_cast<ulong>(gr) * inner_dim + gd);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// ---------------------------------------------------------------------------
// 1A. Hopper SM90a WGMMA Implicit 3x3 s1 p1 Conv2d Forward (`64x64` output tile)
//     2-stage `cp.async` weight prefetch (`SWIZZLE_32B`) + `wgmma.m64n64k16<0>` RS.
//     Grid: `(ceil(c_out / 64), ceil(w / 8), batch * ceil(h / 8))`, Block: `(128, 1, 1)`.
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(128, 4) vbf16_conv2d_3x3_s1_nhwc_implicit_fwd_sm90a(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w_nhwc,
    const bf16_t* bias,
    bf16_t* y,
    Vbf16ImplicitConvParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint n0 = tgid.x * 64u;
    const uint w0 = tgid.y * 8u;
    const uint th_blocks = (p.h + 7u) >> 3;
    const uint b = tgid.z / th_blocks;
    const uint h0 = (tgid.z - b * th_blocks) * 8u;
    if (n0 >= p.c_out || w0 >= p.w || b >= p.batch || h0 >= p.h) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm_c_sub = (lane >> 4) * 8u;

    // 2-stage SWIZZLE_32B `sW[2][64 * 16]` (4.0 KiB, 1024B-aligned) + Halo `sX[100 * 24]` (4.8 KiB).
    __shared__ __align__(1024) ushort sW[2][64 * 16];
    __shared__ __align__(128) ushort sX[100 * 24];

    const bf16_t* x_b = x + static_cast<ulong>(b) * p.h * p.w * p.c_in;
    const ulong w_row_stride = 9ull * p.c_in;
    const uint m_ldm = warp_id * 16u + ldm_r16;
    const uint ldm_lh = m_ldm >> 3;
    const uint ldm_lw = m_ldm & 7u;

    float acc[8][4];
#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint wn = tid >> 1;      // 0..63 (oc row in tile)
    const uint w_half8 = tid & 1u; // 0..1  (8-BF16 chunk of 16-BF16 K-slice)
    const uint w_sw_half8 = w_half8 ^ ((wn >> 2) & 1u); // SWIZZLE_32B: Swizzle<1,4,3>
    const uint w_oc = n0 + wn;

    auto prefetch_w = [&](uint stage, uint tap, uint ic0) {
        ushort* dst = sW[stage] + wn * 16u + (w_sw_half8 << 3);
        if (w_oc < p.c_out) {
            const ulong w_off = static_cast<ulong>(w_oc) * w_row_stride
                + static_cast<ulong>(tap) * p.c_in + ic0 + (w_half8 << 3);
            tensa_cp_async_16(dst, w_nhwc + w_off);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    const ulong desc_w0 = tensa_wgmma_desc(sW[0], 16u, 256u, 3u);
    const ulong desc_w1 = tensa_wgmma_desc(sW[1], 16u, 256u, 3u);

    for (uint ic0 = 0u; ic0 < p.c_in; ic0 += 16u) {
        for (uint idx = tid; idx < 200u; idx += 128u) {
            const uint pix = idx >> 1;
            const uint half8 = idx & 1u;
            const uint hh = pix / 10u;
            const uint hw = pix - hh * 10u;
            const int gh = static_cast<int>(h0 + hh) - 1;
            const int gw = static_cast<int>(w0 + hw) - 1;
            ushort* dst = sX + pix * 24u + (half8 << 3);
            if (gh >= 0 && gh < static_cast<int>(p.h) && gw >= 0 && gw < static_cast<int>(p.w)) {
                const ulong x_off = (static_cast<ulong>(gh) * p.w + static_cast<ulong>(gw)) * p.c_in
                    + ic0 + (half8 << 3);
                tensa_cp_async_16(dst, x_b + x_off);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        prefetch_w(0u, 0u, ic0);
        tensa_cp_async_commit();
        tensa_cp_async_wait<0>();
        __syncthreads();

#pragma unroll
        for (uint tap = 0u; tap < 9u; ++tap) {
            const uint cur = tap & 1u;
            if (tap + 1u < 9u) {
                prefetch_w(cur ^ 1u, tap + 1u, ic0);
                tensa_cp_async_commit();
            }
            const uint kh = tap / 3u;
            const uint kw = tap - kh * 3u;
            uint af[4];
            const uint halo_row = (ldm_lh + kh) * 10u + (ldm_lw + kw);
            tensa_ldmatrix_x4(af, sX + halo_row * 24u + ldm_c_sub);
            tensa_wgmma_fence();
            tensa_wgmma_m64n64k16_rs_bf16<0>(acc, af, (cur == 0u) ? desc_w0 : desc_w1);
            tensa_wgmma_commit();
            tensa_wgmma_wait<0>();
            if (tap + 1u < 9u) {
                tensa_cp_async_wait<0>();
            }
            __syncthreads();
        }
    }

    const uint m0 = warp_id * 16u + gid;
    const uint m1 = m0 + 8u;
    const uint oh0 = h0 + (m0 >> 3);
    const uint ow0 = w0 + (m0 & 7u);
    const uint oh1 = h0 + (m1 >> 3);
    const uint ow1 = w0 + (m1 & 7u);
    const bool ok0 = (oh0 < p.h && ow0 < p.w);
    const bool ok1 = (oh1 < p.h && ow1 < p.w);
    bf16_t* y_b = y + static_cast<ulong>(b) * p.h * p.w * p.c_out;

#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        const uint goc0 = n0 + nt * 8u + tid4 * 2u;
        if (goc0 >= p.c_out) continue;
        float b0 = 0.0f;
        float b1 = 0.0f;
        if (p.has_bias != 0u) {
            const uint br = __ldg(reinterpret_cast<const uint*>(bias + goc0));
            b0 = bf16_to_f32(static_cast<ushort>(br & 0xffffu));
            b1 = bf16_to_f32(static_cast<ushort>(br >> 16));
        }
        if (ok0) {
            bf16_t* dst = y_b + (static_cast<ulong>(oh0) * p.w + ow0) * p.c_out + goc0;
            float v0 = fmaf(p.alpha, acc[nt][0], b0);
            float v1 = fmaf(p.alpha, acc[nt][1], b1);
            if (p.beta != 0.0f) {
                const uint old = *reinterpret_cast<const uint*>(dst);
                v0 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old & 0xffffu)), v0);
                v1 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old >> 16)), v1);
            }
            if (p.act_mode != 0u) {
                v0 = vbf16_apply_act(v0, p.act_mode);
                v1 = vbf16_apply_act(v1, p.act_mode);
            }
            *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(v0, v1);
        }
        if (ok1) {
            bf16_t* dst = y_b + (static_cast<ulong>(oh1) * p.w + ow1) * p.c_out + goc0;
            float v0 = fmaf(p.alpha, acc[nt][2], b0);
            float v1 = fmaf(p.alpha, acc[nt][3], b1);
            if (p.beta != 0.0f) {
                const uint old = *reinterpret_cast<const uint*>(dst);
                v0 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old & 0xffffu)), v0);
                v1 = fmaf(p.beta, bf16_to_f32(static_cast<ushort>(old >> 16)), v1);
            }
            if (p.act_mode != 0u) {
                v0 = vbf16_apply_act(v0, p.act_mode);
                v1 = vbf16_apply_act(v1, p.act_mode);
            }
            *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(v0, v1);
        }
    }
}

// ---------------------------------------------------------------------------
// 1B. Hopper SM90a 2-Stage Pipelined Dual-Branch LoRA Implicit 3x3 Forward
//     Reads `X` halo ONCE into SMEM, pipelines BOTH `W_base` and `lora_A` in 2-stage
//     SWIZZLE_32B SMEM, and issues `wgmma.m64n64k16<0>` RS for both branches!
//     Grid: `(ceil(c_out / 64), ceil(w / 8), batch * ceil(h / 8))`, Block: `(128, 1, 1)`.
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(128, 3) vbf16_conv2d_3x3_s1_nhwc_implicit_fwd_dual_sm90a(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w_nhwc,
    const bf16_t* bias,
    const bf16_t* lora_a_nhwc,
    bf16_t* y_out,
    bf16_t* h_out,
    Vbf16DualConvParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint bx = tgid.x;
    const uint n0 = bx * 64u;
    const uint w0 = tgid.y * 8u;
    const uint th_blocks = (p.h + 7u) >> 3;
    const uint b = tgid.z / th_blocks;
    const uint h0 = (tgid.z - b * th_blocks) * 8u;
    if (n0 >= p.c_out || w0 >= p.w || b >= p.batch || h0 >= p.h) return;

    const bool do_lora = (bx == 0u && p.rank > 0u && p.rank <= 64u);
    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm_c_sub = (lane >> 4) * 8u;

    // 2-stage `sW[2]` (4 KiB) + 2-stage `sA[2]` (4 KiB, 1024B-aligned) + Halo `sX` (4.8 KiB) = 12.8 KiB.
    __shared__ __align__(1024) ushort sW[2][64 * 16];
    __shared__ __align__(1024) ushort sA[2][64 * 16];
    __shared__ __align__(128) ushort sX[100 * 24];

    const bf16_t* x_b = x + static_cast<ulong>(b) * p.h * p.w * p.c_in;
    const ulong w_row_stride = 9ull * p.c_in;
    const uint m_ldm = warp_id * 16u + ldm_r16;
    const uint ldm_lh = m_ldm >> 3;
    const uint ldm_lw = m_ldm & 7u;

    float acc_y[8][4];
    float acc_h[8][4];
#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        acc_y[nt][0] = 0.0f; acc_y[nt][1] = 0.0f; acc_y[nt][2] = 0.0f; acc_y[nt][3] = 0.0f;
        acc_h[nt][0] = 0.0f; acc_h[nt][1] = 0.0f; acc_h[nt][2] = 0.0f; acc_h[nt][3] = 0.0f;
    }

    const uint wn = tid >> 1;
    const uint w_half8 = tid & 1u;
    const uint w_sw_half8 = w_half8 ^ ((wn >> 2) & 1u);
    const uint w_oc = n0 + wn;

    auto prefetch_wa = [&](uint stage, uint tap, uint ic0) {
        ushort* dst_w = sW[stage] + wn * 16u + (w_sw_half8 << 3);
        if (w_oc < p.c_out) {
            const ulong w_off = static_cast<ulong>(w_oc) * w_row_stride
                + static_cast<ulong>(tap) * p.c_in + ic0 + (w_half8 << 3);
            tensa_cp_async_16(dst_w, w_nhwc + w_off);
        } else {
            *reinterpret_cast<uint4*>(dst_w) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (do_lora) {
            ushort* dst_a = sA[stage] + wn * 16u + (w_sw_half8 << 3);
            if (wn < p.rank) {
                const ulong a_off = static_cast<ulong>(wn) * w_row_stride
                    + static_cast<ulong>(tap) * p.c_in + ic0 + (w_half8 << 3);
                tensa_cp_async_16(dst_a, lora_a_nhwc + a_off);
            } else {
                *reinterpret_cast<uint4*>(dst_a) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    const ulong desc_w[2] = {
        tensa_wgmma_desc(sW[0], 16u, 256u, 3u),
        tensa_wgmma_desc(sW[1], 16u, 256u, 3u)
    };
    const ulong desc_a[2] = {
        tensa_wgmma_desc(sA[0], 16u, 256u, 3u),
        tensa_wgmma_desc(sA[1], 16u, 256u, 3u)
    };

    for (uint ic0 = 0u; ic0 < p.c_in; ic0 += 16u) {
        for (uint idx = tid; idx < 200u; idx += 128u) {
            const uint pix = idx >> 1;
            const uint half8 = idx & 1u;
            const uint hh = pix / 10u;
            const uint hw = pix - hh * 10u;
            const int gh = static_cast<int>(h0 + hh) - 1;
            const int gw = static_cast<int>(w0 + hw) - 1;
            ushort* dst = sX + pix * 24u + (half8 << 3);
            if (gh >= 0 && gh < static_cast<int>(p.h) && gw >= 0 && gw < static_cast<int>(p.w)) {
                const ulong x_off = (static_cast<ulong>(gh) * p.w + static_cast<ulong>(gw)) * p.c_in
                    + ic0 + (half8 << 3);
                tensa_cp_async_16(dst, x_b + x_off);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        prefetch_wa(0u, 0u, ic0);
        tensa_cp_async_commit();
        tensa_cp_async_wait<0>();
        __syncthreads();

#pragma unroll
        for (uint tap = 0u; tap < 9u; ++tap) {
            const uint cur = tap & 1u;
            if (tap + 1u < 9u) {
                prefetch_wa(cur ^ 1u, tap + 1u, ic0);
                tensa_cp_async_commit();
            }
            const uint kh = tap / 3u;
            const uint kw = tap - kh * 3u;
            uint af[4];
            const uint halo_row = (ldm_lh + kh) * 10u + (ldm_lw + kw);
            tensa_ldmatrix_x4(af, sX + halo_row * 24u + ldm_c_sub);
            tensa_wgmma_fence();
            tensa_wgmma_m64n64k16_rs_bf16<0>(acc_y, af, desc_w[cur]);
            if (do_lora) {
                tensa_wgmma_m64n64k16_rs_bf16<0>(acc_h, af, desc_a[cur]);
            }
            tensa_wgmma_commit();
            tensa_wgmma_wait<0>();
            if (tap + 1u < 9u) {
                tensa_cp_async_wait<0>();
            }
            __syncthreads();
        }
    }

    const uint m0 = warp_id * 16u + gid;
    const uint m1 = m0 + 8u;
    const uint oh0 = h0 + (m0 >> 3);
    const uint ow0 = w0 + (m0 & 7u);
    const uint oh1 = h0 + (m1 >> 3);
    const uint ow1 = w0 + (m1 & 7u);
    const bool ok0 = (oh0 < p.h && ow0 < p.w);
    const bool ok1 = (oh1 < p.h && ow1 < p.w);
    bf16_t* y_b = y_out + static_cast<ulong>(b) * p.h * p.w * p.c_out;

#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        const uint goc0 = n0 + nt * 8u + tid4 * 2u;
        if (goc0 >= p.c_out) continue;
        float b0 = 0.0f;
        float b1 = 0.0f;
        if (p.has_bias != 0u) {
            const uint br = __ldg(reinterpret_cast<const uint*>(bias + goc0));
            b0 = bf16_to_f32(static_cast<ushort>(br & 0xffffu));
            b1 = bf16_to_f32(static_cast<ushort>(br >> 16));
        }
        if (ok0) {
            *reinterpret_cast<uint*>(y_b + (static_cast<ulong>(oh0) * p.w + ow0) * p.c_out + goc0) =
                tensa_f32x2_to_bf16x2(acc_y[nt][0] + b0, acc_y[nt][1] + b1);
        }
        if (ok1) {
            *reinterpret_cast<uint*>(y_b + (static_cast<ulong>(oh1) * p.w + ow1) * p.c_out + goc0) =
                tensa_f32x2_to_bf16x2(acc_y[nt][2] + b0, acc_y[nt][3] + b1);
        }
    }
    if (do_lora) {
        bf16_t* h_b = h_out + static_cast<ulong>(b) * p.h * p.w * p.rank;
#pragma unroll
        for (uint nt = 0u; nt < 8u; ++nt) {
            const uint gr0 = nt * 8u + tid4 * 2u;
            if (gr0 >= p.rank) continue;
            if (ok0) {
                *reinterpret_cast<uint*>(h_b + (static_cast<ulong>(oh0) * p.w + ow0) * p.rank + gr0) =
                    tensa_f32x2_to_bf16x2(acc_h[nt][0], acc_h[nt][1]);
            }
            if (ok1) {
                *reinterpret_cast<uint*>(h_b + (static_cast<ulong>(oh1) * p.w + ow1) * p.rank + gr0) =
                    tensa_f32x2_to_bf16x2(acc_h[nt][2], acc_h[nt][3]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1C. Hopper SM90a 2-Stage WGMMA Implicit 3x3 Backward dX (Single & Dual LoRA)
//     `SWIZZLE_128B` MN-major `sW[2][16 * 64]` + `wgmma.m64n64k16<1>` RS!
//     Grid: `(ceil(c_in / 64), ceil(w / 8), batch * ceil(h / 8))`, Block: `(128, 1, 1)`.
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(128, 4) vbf16_conv2d_3x3_s1_nhwc_implicit_bwd_dx_dual_sm90a(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    const bf16_t* w_nhwc,
    const bf16_t* dh,
    const bf16_t* lora_a_nhwc,
    bf16_t* dx,
    Vbf16DualConvParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint ic_base = tgid.x * 64u;
    const uint w0 = tgid.y * 8u;
    const uint th_blocks = (p.h + 7u) >> 3;
    const uint b = tgid.z / th_blocks;
    const uint h0 = (tgid.z - b * th_blocks) * 8u;
    if (ic_base >= p.c_in || w0 >= p.w || b >= p.batch || h0 >= p.h) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint ldm_r16 = lane & 15u;
    const uint ldm_c_sub = (lane >> 4) * 8u;

    // 2-stage SWIZZLE_128B `sW[2][16 * 64]` (4.0 KiB, 1024B-aligned) + Halo `sdY[100 * 24]` (4.8 KiB).
    __shared__ __align__(1024) ushort sW[2][16 * 64];
    __shared__ __align__(128) ushort sdY[100 * 24];

    const ulong w_row_stride = 9ull * p.c_in;
    const uint m_ldm = warp_id * 16u + ldm_r16;
    const uint ldm_lh = m_ldm >> 3;
    const uint ldm_lw = m_ldm & 7u;
    const uint loc = tid >> 3;           // 0..15 (K row)
    const uint ic_v = tid & 7u;          // 0..7  (16B chunk along 64-col N)
    const uint sw_ic_v = ic_v ^ (loc & 7u); // SWIZZLE_128B: Swizzle<3,4,3>
    const uint gic = ic_base + (ic_v << 3);

    const ulong desc_w[2] = {
        tensa_wgmma_desc(sW[0], 16u, 1024u, 1u),
        tensa_wgmma_desc(sW[1], 16u, 1024u, 1u)
    };

    float acc[8][4];
#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    auto accum_branch = [&](const bf16_t* grad_in, const bf16_t* filt, uint c_grad) {
        const bf16_t* gb = grad_in + static_cast<ulong>(b) * p.h * p.w * c_grad;
        auto prefetch_w = [&](uint stage, uint ftap, uint oc0) {
            ushort* dst = sW[stage] + loc * 64u + (sw_ic_v << 3);
            const uint w_tap = 8u - ftap;
            if (gic < p.c_in) {
                const ulong w_off = static_cast<ulong>(oc0 + loc) * w_row_stride
                    + static_cast<ulong>(w_tap) * p.c_in + gic;
                tensa_cp_async_16(dst, filt + w_off);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        };
        for (uint oc0 = 0u; oc0 < c_grad; oc0 += 16u) {
            for (uint idx = tid; idx < 200u; idx += 128u) {
                const uint pix = idx >> 1;
                const uint half8 = idx & 1u;
                const uint hh = pix / 10u;
                const uint hw = pix - hh * 10u;
                const int gh = static_cast<int>(h0 + hh) - 1;
                const int gw = static_cast<int>(w0 + hw) - 1;
                ushort* dst = sdY + pix * 24u + (half8 << 3);
                if (gh >= 0 && gh < static_cast<int>(p.h) && gw >= 0 && gw < static_cast<int>(p.w)) {
                    const ulong goff = (static_cast<ulong>(gh) * p.w + static_cast<ulong>(gw)) * c_grad
                        + oc0 + (half8 << 3);
                    tensa_cp_async_16(dst, gb + goff);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            prefetch_w(0u, 0u, oc0);
            tensa_cp_async_commit();
            tensa_cp_async_wait<0>();
            __syncthreads();
#pragma unroll
            for (uint ftap = 0u; ftap < 9u; ++ftap) {
                const uint cur = ftap & 1u;
                if (ftap + 1u < 9u) {
                    prefetch_w(cur ^ 1u, ftap + 1u, oc0);
                    tensa_cp_async_commit();
                }
                const uint fkh = ftap / 3u;
                const uint fkw = ftap - fkh * 3u;
                uint af[4];
                const uint halo_row = (ldm_lh + fkh) * 10u + (ldm_lw + fkw);
                tensa_ldmatrix_x4(af, sdY + halo_row * 24u + ldm_c_sub);
                tensa_wgmma_fence();
                tensa_wgmma_m64n64k16_rs_bf16<1>(acc, af, desc_w[cur]);
                tensa_wgmma_commit();
                tensa_wgmma_wait<0>();
                if (ftap + 1u < 9u) {
                    tensa_cp_async_wait<0>();
                }
                __syncthreads();
            }
        }
    };

    accum_branch(dy, w_nhwc, p.c_out);
    if (p.rank > 0u) {
        accum_branch(dh, lora_a_nhwc, p.rank);
    }

    const uint m0 = warp_id * 16u + gid;
    const uint m1 = m0 + 8u;
    const uint ih0 = h0 + (m0 >> 3);
    const uint iw0 = w0 + (m0 & 7u);
    const uint ih1 = h0 + (m1 >> 3);
    const uint iw1 = w0 + (m1 & 7u);
    const bool ok0 = (ih0 < p.h && iw0 < p.w);
    const bool ok1 = (ih1 < p.h && iw1 < p.w);
    bf16_t* dx_b = dx + static_cast<ulong>(b) * p.h * p.w * p.c_in;

#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        const uint gic0 = ic_base + nt * 8u + tid4 * 2u;
        if (gic0 >= p.c_in) continue;
        if (ok0) {
            bf16_t* dst = dx_b + (static_cast<ulong>(ih0) * p.w + iw0) * p.c_in + gic0;
            float v0 = acc[nt][0];
            float v1 = acc[nt][1];
            if (p.beta_dx != 0.0f) {
                const uint old = *reinterpret_cast<const uint*>(dst);
                v0 = fmaf(p.beta_dx, bf16_to_f32(static_cast<ushort>(old & 0xffffu)), v0);
                v1 = fmaf(p.beta_dx, bf16_to_f32(static_cast<ushort>(old >> 16)), v1);
            }
            *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(v0, v1);
        }
        if (ok1) {
            bf16_t* dst = dx_b + (static_cast<ulong>(ih1) * p.w + iw1) * p.c_in + gic0;
            float v0 = acc[nt][2];
            float v1 = acc[nt][3];
            if (p.beta_dx != 0.0f) {
                const uint old = *reinterpret_cast<const uint*>(dst);
                v0 = fmaf(p.beta_dx, bf16_to_f32(static_cast<ushort>(old & 0xffffu)), v0);
                v1 = fmaf(p.beta_dx, bf16_to_f32(static_cast<ushort>(old >> 16)), v1);
            }
            *reinterpret_cast<uint*>(dst) = tensa_f32x2_to_bf16x2(v0, v1);
        }
    }
}

// ---------------------------------------------------------------------------
// 1D. Hopper SM90a Spatial Split-P + 2-Stage WGMMA Implicit 3x3 Backward dW
//     Splits `hw` pixels across `split_p` CTAs (`tgid.z = b * split_p + sp`) for
//     full 132-SM saturation, double-buffers `sdY[2]` & `SWIZZLE_128B` `sX[2]`,
//     and runs `wgmma.m64n64k16<1>` RS!
//     Grid: `(ceil(c_in / 64), 9 * ceil(c_out / 64), batch * split_p)`, Block: `(128, 1, 1)`.
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(128, 4) vbf16_conv2d_3x3_s1_nhwc_implicit_bwd_dw_sm90a(
    TENSA_GRID_PARAM,
    const bf16_t* dy,
    const bf16_t* x,
    float* dw_f32,
    Vbf16ImplicitConvParams p,
    uint split_p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint ic0 = tgid.x * 64u;
    const uint oc_blocks = (p.c_out + 63u) >> 6;
    const uint tap = tgid.y / oc_blocks;
    const uint oc0 = (tgid.y - tap * oc_blocks) * 64u;
    const uint sp_count = (split_p > 0u) ? split_p : 1u;
    const uint b = tgid.z / sp_count;
    const uint sp = tgid.z - b * sp_count;
    if (ic0 >= p.c_in || tap >= 9u || oc0 >= p.c_out || b >= p.batch) return;

    const uint hw = p.h * p.w;
    const uint chunk = ((hw + sp_count - 1u) / sp_count + 15u) & ~15u;
    const uint pix_begin = sp * chunk;
    const uint pix_end = min(pix_begin + chunk, hw);
    if (pix_begin >= pix_end) return;

    const int kh_off = static_cast<int>(tap / 3u) - 1;
    const int kw_off = static_cast<int>(tap % 3u) - 1;
    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    // 2-stage SWIZZLE_128B `sX[2][16 * 64]` (4.0 KiB, 1024B-aligned) + 2-stage `sdY[2][16 * 72]` (4.6 KiB).
    __shared__ __align__(1024) ushort sX[2][16 * 64];
    __shared__ __align__(128) ushort sdY[2][16 * 72];

    const bf16_t* dy_b = dy + static_cast<ulong>(b) * hw * p.c_out;
    const bf16_t* x_b = x + static_cast<ulong>(b) * hw * p.c_in;

    const uint lp = tid >> 3;          // 0..15 (pixel in 16-pixel K-slice)
    const uint cv = tid & 7u;          // 0..7  (16B chunk along 64 cols)
    const uint sw_cv = cv ^ (lp & 7u); // SWIZZLE_128B for sX
    const uint goc = oc0 + (cv << 3);
    const uint gic = ic0 + (cv << 3);
    const uint dy_pix = ((lane >> 4) * 8u) + (lane & 7u);
    const uint dy_oc = warp_id * 16u + (((lane >> 3) & 1u) * 8u);

    const ulong desc_x[2] = {
        tensa_wgmma_desc(sX[0], 16u, 1024u, 1u),
        tensa_wgmma_desc(sX[1], 16u, 1024u, 1u)
    };

    auto prefetch_stage = [&](uint stage, uint pix0) {
        const uint pix = pix0 + lp;
        ushort* dy_dst = sdY[stage] + lp * 72u + (cv << 3);
        ushort* x_dst = sX[stage] + lp * 64u + (sw_cv << 3);
        if (pix < pix_end && goc < p.c_out) {
            tensa_cp_async_16(dy_dst, dy_b + static_cast<ulong>(pix) * p.c_out + goc);
        } else {
            *reinterpret_cast<uint4*>(dy_dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        bool x_ok = false;
        if (pix < pix_end && gic < p.c_in) {
            const uint oh = pix / p.w;
            const uint ow = pix - oh * p.w;
            const int ih = static_cast<int>(oh) + kh_off;
            const int iw = static_cast<int>(ow) + kw_off;
            if (ih >= 0 && ih < static_cast<int>(p.h) && iw >= 0 && iw < static_cast<int>(p.w)) {
                const ulong x_pix = static_cast<ulong>(ih) * p.w + static_cast<ulong>(iw);
                tensa_cp_async_16(x_dst, x_b + x_pix * p.c_in + gic);
                x_ok = true;
            }
        }
        if (!x_ok) {
            *reinterpret_cast<uint4*>(x_dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    float acc[8][4];
#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    uint stage = 0u;
    prefetch_stage(0u, pix_begin);
    tensa_cp_async_commit();
    tensa_cp_async_wait<0>();
    __syncthreads();

    for (uint pix0 = pix_begin; pix0 < pix_end; pix0 += 16u) {
        const uint next_pix0 = pix0 + 16u;
        if (next_pix0 < pix_end) {
            prefetch_stage(stage ^ 1u, next_pix0);
            tensa_cp_async_commit();
        }
        uint af[4];
        tensa_ldmatrix_x4_trans(af, sdY[stage] + dy_pix * 72u + dy_oc);
        tensa_wgmma_fence();
        tensa_wgmma_m64n64k16_rs_bf16<1>(acc, af, desc_x[stage]);
        tensa_wgmma_commit();
        tensa_wgmma_wait<0>();
        if (next_pix0 < pix_end) {
            tensa_cp_async_wait<0>();
        }
        __syncthreads();
        stage ^= 1u;
    }

    const uint oc_r0 = oc0 + warp_id * 16u + gid;
    const uint oc_r1 = oc_r0 + 8u;
    const ulong w_row_stride = 9ull * p.c_in;
#pragma unroll
    for (uint nt = 0u; nt < 8u; ++nt) {
        const uint ic_c0 = ic0 + nt * 8u + tid4 * 2u;
        const uint ic_c1 = ic_c0 + 1u;
        if (oc_r0 < p.c_out) {
            float* dst = dw_f32 + static_cast<ulong>(oc_r0) * w_row_stride + static_cast<ulong>(tap) * p.c_in;
            if (ic_c0 < p.c_in) atomicAdd(dst + ic_c0, p.alpha * acc[nt][0]);
            if (ic_c1 < p.c_in) atomicAdd(dst + ic_c1, p.alpha * acc[nt][1]);
        }
        if (oc_r1 < p.c_out) {
            float* dst = dw_f32 + static_cast<ulong>(oc_r1) * w_row_stride + static_cast<ulong>(tap) * p.c_in;
            if (ic_c0 < p.c_in) atomicAdd(dst + ic_c0, p.alpha * acc[nt][2]);
            if (ic_c1 < p.c_in) atomicAdd(dst + ic_c1, p.alpha * acc[nt][3]);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Hopper SM90a WGMMA FlashAttention-3 Forward + LSE (`d128`, `d256`)
//    `SWIZZLE_128B` panelized `sK`/`sV` with 2-group `cp.async` overlap +
//    `wgmma.m64n64k16` (`TRANS_B=0` for Q@K^T, `TRANS_B=1` for P@V).
//    Grid: `(1, ceil(q_len / 64), batch * num_heads)`, Block: `(128, 1, 1)`.
// ---------------------------------------------------------------------------

template <uint MAX_D, uint BK>
__device__ __forceinline__ void vbf16_fa3_fwd_sm90a_impl(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    float* lse_out,
    Vbf16SdpaParams p,
    uint3 tgid
) {
    constexpr uint BQ = 64u;
    constexpr uint PANELS = MAX_D / 64u;
    constexpr uint K_D_STEPS = MAX_D / 16u;
    constexpr uint N_TILES = BK / 8u;
    constexpr uint K_STEPS = BK / 16u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;

    const uint q_start = tgid.y * BQ;
    const uint bh = tgid.z;
    if (q_start >= p.q_len || bh >= p.batch * p.num_heads) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    const uint b = bh / p.num_heads;
    const uint h = bh - b * p.num_heads;
    const uint hd = p.head_dim;
    const ulong inner_dim = static_cast<ulong>(p.num_heads) * hd;
    const ulong q_batch = static_cast<ulong>(b) * p.q_len * inner_dim + static_cast<ulong>(h) * hd;
    const ulong kv_batch = static_cast<ulong>(b) * p.k_len * inner_dim + static_cast<ulong>(h) * hd;
    const float scale_log2e = p.scale * LOG2E;

    const uint wq_base = q_start + warp_id * 16u;
    const uint gr0 = wq_base + gid;
    const uint gr1 = gr0 + 8u;

    uint q_frag[K_D_STEPS][4];
    auto load_q2 = [&](uint gr, uint d) -> uint {
        if (gr >= p.q_len) return 0u;
        const bf16_t* row = q + q_batch + static_cast<ulong>(gr) * inner_dim;
        if (d + 1u < hd && ((reinterpret_cast<size_t>(row + d) & 3u) == 0u)) {
            return __ldg(reinterpret_cast<const uint*>(row + d));
        }
        const ushort lo = (d < hd) ? __ldg(row + d) : 0u;
        const ushort hi = (d + 1u < hd) ? __ldg(row + d + 1u) : 0u;
        return tensa_pack_bf16x2(lo, hi);
    };
#pragma unroll
    for (uint dk = 0u; dk < K_D_STEPS; ++dk) {
        const uint d0 = dk * 16u + tid4 * 2u;
        const uint d1 = d0 + 8u;
        q_frag[dk][0] = load_q2(gr0, d0);
        q_frag[dk][1] = load_q2(gr1, d0);
        q_frag[dk][2] = load_q2(gr0, d1);
        q_frag[dk][3] = load_q2(gr1, d1);
    }

    // Panelized SWIZZLE_128B tiles (1024B-aligned): `d128/BK64` = 32 KiB, `d256/BK32` = 32 KiB.
    __shared__ __align__(1024) ushort sK[PANELS][BK * 64u];
    __shared__ __align__(1024) ushort sV[PANELS][BK * 64u];

    float o_acc[PANELS][8][4];
#pragma unroll
    for (uint pn = 0u; pn < PANELS; ++pn) {
#pragma unroll
        for (uint nt = 0u; nt < 8u; ++nt) {
            o_acc[pn][nt][0] = 0.0f; o_acc[pn][nt][1] = 0.0f;
            o_acc[pn][nt][2] = 0.0f; o_acc[pn][nt][3] = 0.0f;
        }
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    for (uint k0 = 0u; k0 < p.k_len; k0 += BK) {
#pragma unroll
        for (uint pn = 0u; pn < PANELS; ++pn) {
            sm90a_load_panel64_sw128_async<BK, 128u>(
                sK[pn], k + kv_batch, k0, p.k_len, pn * 64u, hd, inner_dim, tid
            );
        }
        tensa_cp_async_commit();
#pragma unroll
        for (uint pn = 0u; pn < PANELS; ++pn) {
            sm90a_load_panel64_sw128_async<BK, 128u>(
                sV[pn], v + kv_batch, k0, p.k_len, pn * 64u, hd, inner_dim, tid
            );
        }
        tensa_cp_async_commit();
        tensa_cp_async_wait<1>();
        __syncthreads();

        float s_acc[N_TILES][4];
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
        }
        tensa_wgmma_fence();
#pragma unroll
        for (uint pn = 0u; pn < PANELS; ++pn) {
#pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                const uint dk = pn * 4u + sub;
                const ulong desc_k = tensa_wgmma_desc(sK[pn] + sub * 16u, 16u, 1024u, 1u);
                if constexpr (BK == 64u) {
                    tensa_wgmma_m64n64k16_rs_bf16<0>(s_acc, q_frag[dk], desc_k);
                } else {
                    tensa_wgmma_m64n32k16_rs_bf16<0>(s_acc, q_frag[dk], desc_k);
                }
            }
        }
        tensa_wgmma_commit();
        tensa_wgmma_wait<0>();

        float m0_blk = -INFINITY;
        float m1_blk = -INFINITY;
#pragma unroll
        for (uint ni = 0u; ni < N_TILES; ++ni) {
            const uint c0 = ni * 8u + tid4 * 2u;
            const uint c1 = c0 + 1u;
            const bool ok0 = (k0 + c0 < p.k_len);
            const bool ok1 = (k0 + c1 < p.k_len);
            s_acc[ni][0] = ok0 ? (s_acc[ni][0] * scale_log2e) : -INFINITY;
            s_acc[ni][1] = ok1 ? (s_acc[ni][1] * scale_log2e) : -INFINITY;
            s_acc[ni][2] = ok0 ? (s_acc[ni][2] * scale_log2e) : -INFINITY;
            s_acc[ni][3] = ok1 ? (s_acc[ni][3] * scale_log2e) : -INFINITY;
            m0_blk = fmaxf(m0_blk, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            m1_blk = fmaxf(m1_blk, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 1));
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(TENSA_FULL_MASK, m0_blk, 2));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 1));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(TENSA_FULL_MASK, m1_blk, 2));

        const float m0_new = fmaxf(m0, m0_blk);
        const float m1_new = fmaxf(m1, m1_blk);
        const float alpha0 = (m0 > -INFINITY && m0_new > -INFINITY) ? tensa_exp2f(m0 - m0_new) : 0.0f;
        const float alpha1 = (m1 > -INFINITY && m1_new > -INFINITY) ? tensa_exp2f(m1 - m1_new) : 0.0f;
        if (k0 > 0u && (alpha0 < 1.0f || alpha1 < 1.0f)) {
#pragma unroll
            for (uint pn = 0u; pn < PANELS; ++pn) {
#pragma unroll
                for (uint nt = 0u; nt < 8u; ++nt) {
                    o_acc[pn][nt][0] *= alpha0;
                    o_acc[pn][nt][1] *= alpha0;
                    o_acc[pn][nt][2] *= alpha1;
                    o_acc[pn][nt][3] *= alpha1;
                }
            }
        }
        l0 *= alpha0;
        l1 *= alpha1;

        uint p_frag[K_STEPS][4];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
            const uint n0 = kt * 2u;
            const uint n1 = n0 + 1u;
            const float p00 = (m0_new > -INFINITY && s_acc[n0][0] > -INFINITY) ? tensa_exp2f(s_acc[n0][0] - m0_new) : 0.0f;
            const float p01 = (m0_new > -INFINITY && s_acc[n0][1] > -INFINITY) ? tensa_exp2f(s_acc[n0][1] - m0_new) : 0.0f;
            const float p10 = (m1_new > -INFINITY && s_acc[n0][2] > -INFINITY) ? tensa_exp2f(s_acc[n0][2] - m1_new) : 0.0f;
            const float p11 = (m1_new > -INFINITY && s_acc[n0][3] > -INFINITY) ? tensa_exp2f(s_acc[n0][3] - m1_new) : 0.0f;
            const float q00 = (m0_new > -INFINITY && s_acc[n1][0] > -INFINITY) ? tensa_exp2f(s_acc[n1][0] - m0_new) : 0.0f;
            const float q01 = (m0_new > -INFINITY && s_acc[n1][1] > -INFINITY) ? tensa_exp2f(s_acc[n1][1] - m0_new) : 0.0f;
            const float q10 = (m1_new > -INFINITY && s_acc[n1][2] > -INFINITY) ? tensa_exp2f(s_acc[n1][2] - m1_new) : 0.0f;
            const float q11 = (m1_new > -INFINITY && s_acc[n1][3] > -INFINITY) ? tensa_exp2f(s_acc[n1][3] - m1_new) : 0.0f;
            sum0 += (p00 + p01) + (q00 + q01);
            sum1 += (p10 + p11) + (q10 + q11);
            p_frag[kt][0] = tensa_f32x2_to_bf16x2(p00, p01);
            p_frag[kt][1] = tensa_f32x2_to_bf16x2(p10, p11);
            p_frag[kt][2] = tensa_f32x2_to_bf16x2(q00, q01);
            p_frag[kt][3] = tensa_f32x2_to_bf16x2(q10, q11);
        }
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 1);
        sum0 += __shfl_xor_sync(TENSA_FULL_MASK, sum0, 2);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 1);
        sum1 += __shfl_xor_sync(TENSA_FULL_MASK, sum1, 2);
        m0 = m0_new;
        m1 = m1_new;
        l0 += sum0;
        l1 += sum1;

        tensa_cp_async_wait<0>();
        __syncthreads();

        tensa_wgmma_fence();
#pragma unroll
        for (uint kt = 0u; kt < K_STEPS; ++kt) {
#pragma unroll
            for (uint pn = 0u; pn < PANELS; ++pn) {
                const ulong desc_v = tensa_wgmma_desc(sV[pn] + kt * 1024u, 16u, 1024u, 1u);
                tensa_wgmma_m64n64k16_rs_bf16<1>(o_acc[pn], p_frag[kt], desc_v);
            }
        }
        tensa_wgmma_commit();
        tensa_wgmma_wait<0>();
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (tid4 == 0u) {
        const ulong stat_b = static_cast<ulong>(bh) * p.q_len;
        if (gr0 < p.q_len) lse_out[stat_b + gr0] = (l0 > 0.0f) ? (m0 * LN2 + logf(l0)) : -INFINITY;
        if (gr1 < p.q_len) lse_out[stat_b + gr1] = (l1 > 0.0f) ? (m1 * LN2 + logf(l1)) : -INFINITY;
    }
#pragma unroll
    for (uint pn = 0u; pn < PANELS; ++pn) {
#pragma unroll
        for (uint nt = 0u; nt < 8u; ++nt) {
            const uint gd0 = pn * 64u + nt * 8u + tid4 * 2u;
            const uint gd1 = gd0 + 1u;
            if (gr0 < p.q_len) {
                bf16_t* dst = out + q_batch + static_cast<ulong>(gr0) * inner_dim;
                if (gd1 < hd) {
                    *reinterpret_cast<uint*>(dst + gd0) =
                        tensa_f32x2_to_bf16x2(o_acc[pn][nt][0] * inv0, o_acc[pn][nt][1] * inv0);
                }
            }
            if (gr1 < p.q_len) {
                bf16_t* dst = out + q_batch + static_cast<ulong>(gr1) * inner_dim;
                if (gd1 < hd) {
                    *reinterpret_cast<uint*>(dst + gd0) =
                        tensa_f32x2_to_bf16x2(o_acc[pn][nt][2] * inv1, o_acc[pn][nt][3] * inv1);
                }
            }
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 3) vbf16_fa3_fwd_d128_sm90a(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    float* lse_out,
    Vbf16SdpaParams p
) {
    vbf16_fa3_fwd_sm90a_impl<128u, 64u>(q, k, v, out, lse_out, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 2) vbf16_fa3_fwd_d256_sm90a(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    float* lse_out,
    Vbf16SdpaParams p
) {
    vbf16_fa3_fwd_sm90a_impl<256u, 32u>(q, k, v, out, lse_out, p, threadgroup_position_in_grid());
}


#endif
