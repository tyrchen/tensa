// Zero-Sync GPU Grouped-MoE Forward & Backward CUDA Kernels (`clade:DES-545` §2.3 #3,
// `clade:PLAN-125` PR-5.1).
//
// Roofline-optimized for NVIDIA Ampere / Hopper / Blackwell (SM80+):
// - 64x64x32 4-warp TF32 Tensor Core (`mma.sync.aligned.m16n8k8`) Grouped-GEMMs (fwd, dX, dW)
//   with `float4` coalesced loads, bank-conflict-free SMEM, double-buffering, and exact FP32
//   fallback for tiny shapes (<32) or SM<80.
// - CTA-reduced router Top-K histograms & Z-loss (256x fewer global atomics).
// - 1-CTA-per-slot `float4` coalesced token permute and unpermute-combine backward.
// - `float4` vectorized unpermute-combine forward, unpermute dX, and ReLU^2/SiLU/SwiGLU.

#include "common.cuh"

static constexpr uint MOE_TR_MAX_EXPERTS = 256u;
static constexpr uint MOE_TR_MAX_TOP_K = 16u;
static constexpr uint MOE_CUDA_TILE_M = 64u;
static constexpr uint MOE_CUDA_TILE_N = 64u;
static constexpr uint MOE_CUDA_TILE_K = 32u;

struct MoeRouterTrainParams {
    uint num_tokens;
    uint num_experts;
    uint top_k;
    uint norm_topk_prob;
    float aux_loss_coef;
    float z_loss_coef;
    uint _pad0;
    uint _pad1;
};

struct MoePermuteParams {
    uint num_tokens;
    uint hidden_dim;
    uint top_k;
    uint num_experts;
    uint total_slots;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct MoeGroupedGemmParams {
    uint total_slots;
    uint in_dim;
    uint out_dim;
    uint num_experts;
    uint tile_m;
    uint max_tiles;
    uint act_mode;
    uint _pad0;
};

static __device__ __forceinline__ uint moe_f32_order_key(float v) {
    uint bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

TENSA_KERNEL_BOUNDS(256, 2) moe_router_topk_softmax_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ router_logits,
    float* __restrict__ softmax_probs,
    float* __restrict__ lse_out,
    uint* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint* __restrict__ expert_counts,
    float* __restrict__ expert_prob_sum,
    float* __restrict__ z_loss_accum,
    const MoeRouterTrainParams p
) {
    __shared__ uint s_counts[MOE_TR_MAX_EXPERTS];
    __shared__ float s_prob_sum[MOE_TR_MAX_EXPERTS];
    __shared__ float s_z_warp[8];

    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const uint e_cnt = p.num_experts;
    const uint k_cnt = p.top_k;

    if (tid < e_cnt) {
        s_counts[tid] = 0u;
        s_prob_sum[tid] = 0.0f;
    }
    __syncthreads();

    const uint t = thread_position_in_grid().x;
    float local_z = 0.0f;
    if (t < p.num_tokens) {
        const ulong row_base = static_cast<ulong>(t) * e_cnt;
        float max_v = -1e38f;
        for (uint e = 0u; e < e_cnt; ++e) {
            max_v = fmaxf(max_v, __ldg(router_logits + row_base + e));
        }
        float sum_e = 0.0f;
        for (uint e = 0u; e < e_cnt; ++e) {
            float ex = expf(__ldg(router_logits + row_base + e) - max_v);
            softmax_probs[row_base + e] = ex;
            sum_e += ex;
        }
        const float inv_sum = 1.0f / fmaxf(sum_e, 1e-30f);
        const float lse = max_v + logf(fmaxf(sum_e, 1e-30f));
        lse_out[t] = lse;
        local_z = lse * lse;

        for (uint e = 0u; e < e_cnt; ++e) {
            float pr = softmax_probs[row_base + e] * inv_sum;
            softmax_probs[row_base + e] = pr;
            atomicAdd(s_prob_sum + e, pr);
        }

        uint prev_key = 0u;
        uint prev_idx = 0u;
        bool has_prev = false;
        float w_sum = 0.0f;
        const ulong tk_base = static_cast<ulong>(t) * k_cnt;
        for (uint slot = 0u; slot < k_cnt; ++slot) {
            uint best_k = 0u;
            uint best_e = 0u;
            float best_p = 0.0f;
            bool found = false;
            for (uint e = 0u; e < e_cnt; ++e) {
                float pr = softmax_probs[row_base + e];
                uint key = moe_f32_order_key(pr);
                if (has_prev && (key > prev_key || (key == prev_key && e <= prev_idx))) continue;
                if (!found || key > best_k || (key == best_k && e < best_e)) {
                    best_k = key;
                    best_e = e;
                    best_p = pr;
                    found = true;
                }
            }
            topk_ids[tk_base + slot] = best_e;
            topk_weights[tk_base + slot] = best_p;
            w_sum += best_p;
            atomicAdd(s_counts + best_e, 1u);
            prev_key = best_k;
            prev_idx = best_e;
            has_prev = true;
        }
        if (p.norm_topk_prob != 0u && w_sum > 0.0f) {
            const float inv_w = 1.0f / w_sum;
            for (uint slot = 0u; slot < k_cnt; ++slot) {
                topk_weights[tk_base + slot] *= inv_w;
            }
        }
    }

    float wz = simd_sum(local_z);
    if (lane == 0u) s_z_warp[sg] = wz;
    __syncthreads();

    if (tid < e_cnt) {
        uint c = s_counts[tid];
        if (c > 0u) atomicAdd(expert_counts + tid, c);
        float ps = s_prob_sum[tid];
        if (ps > 0.0f) atomicAdd(expert_prob_sum + tid, ps);
    }
    if (sg == 0u) {
        float bz = simd_sum((lane < 8u) ? s_z_warp[lane] : 0.0f);
        if (lane == 0u && bz != 0.0f) {
            atomicAdd(z_loss_accum, bz);
        }
    }
}

TENSA_KERNEL_BOUNDS(1, 1) moe_expert_prefix_tiles_u32(
    TENSA_GRID_PARAM,
    const uint* __restrict__ expert_counts,
    const float* __restrict__ expert_prob_sum,
    const float* __restrict__ z_loss_accum,
    uint* __restrict__ expert_offsets,
    uint* __restrict__ expert_cursor,
    uint* __restrict__ tile_expert,
    uint* __restrict__ tile_start,
    uint* __restrict__ tile_rows,
    uint* __restrict__ tile_count_out,
    float* __restrict__ losses_out,
    const MoeRouterTrainParams p
) {
    if (thread_position_in_grid().x != 0u) return;
    const uint e_cnt = p.num_experts;
    const float n_f = static_cast<float>(p.num_tokens > 0u ? p.num_tokens : 1u);
    const float nk_f = static_cast<float>((p.num_tokens * p.top_k) > 0u ? (p.num_tokens * p.top_k) : 1u);

    uint off = 0u;
    uint t_cnt = 0u;
    float aux_dot = 0.0f;
    for (uint e = 0u; e < e_cnt; ++e) {
        const uint cnt = expert_counts[e];
        expert_offsets[e] = off;
        expert_cursor[e] = 0u;
        const float f_e = static_cast<float>(cnt) / nk_f;
        const float p_e = expert_prob_sum[e] / n_f;
        aux_dot += f_e * p_e;

        uint rem = cnt;
        uint cur = off;
        while (rem > 0u) {
            const uint chunk = (rem > MOE_CUDA_TILE_M) ? MOE_CUDA_TILE_M : rem;
            tile_expert[t_cnt] = e;
            tile_start[t_cnt] = cur;
            tile_rows[t_cnt] = chunk;
            t_cnt += 1u;
            cur += chunk;
            rem -= chunk;
        }
        off += cnt;
    }
    expert_offsets[e_cnt] = off;
    tile_count_out[0] = t_cnt;
    losses_out[0] = p.aux_loss_coef * static_cast<float>(e_cnt) * aux_dot;
    losses_out[1] = p.z_loss_coef * (z_loss_accum[0] / n_f);
}

// 1 CTA (128 threads) per token slot: coalesced 128-bit `float4` HBM streaming.
TENSA_KERNEL_BOUNDS(128, 4) moe_permute_tokens_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const uint* __restrict__ topk_ids,
    const uint* __restrict__ expert_offsets,
    uint* __restrict__ expert_cursor,
    float* __restrict__ perm_x,
    uint* __restrict__ tok_k_to_slot,
    uint* __restrict__ perm_to_tok,
    const MoePermuteParams p
) {
    const uint gid = threadgroup_position_in_grid().x;
    if (gid >= p.total_slots) return;
    const uint tid = thread_index_in_threadgroup();
    const uint t = gid / p.top_k;

    __shared__ uint s_slot;
    if (tid == 0u) {
        const uint e = topk_ids[gid];
        const uint local = atomicAdd(expert_cursor + e, 1u);
        const uint slot = expert_offsets[e] + local;
        tok_k_to_slot[gid] = slot;
        perm_to_tok[slot] = t;
        s_slot = slot;
    }
    __syncthreads();

    const uint slot = s_slot;
    const uint d = p.hidden_dim;
    const float* src = x + static_cast<ulong>(t) * d;
    float* dst = perm_x + static_cast<ulong>(slot) * d;
    const bool vec_ok = ((d & 3u) == 0u)
        && ((reinterpret_cast<unsigned long long>(src) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(dst) & 15ull) == 0ull);
    if (vec_ok) {
        const uint d4 = d >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src);
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (uint i = tid; i < d4; i += 128u) {
            dst4[i] = __ldg(src4 + i);
        }
    } else {
        for (uint i = tid; i < d; i += 128u) {
            dst[i] = __ldg(src + i);
        }
    }
}

// Helper: execute 4-warp 64x64x32 MMA step (TF32 Tensor Core on SM80+ when `use_tc`, exact FP32
// FMA otherwise) over `curA[64][strideA]` and `curB[64][strideB]`.
static __device__ __forceinline__ void moe_mma_step_64x64x32(
    float (&acc)[2][4][4],
    const float* __restrict__ curA,
    const float* __restrict__ curB,
    uint strideA,
    uint strideB,
    uint wm,
    uint wn,
    uint gid_m,
    uint tid_k,
    bool use_tc
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (use_tc) {
#pragma unroll
        for (uint kk = 0u; kk < MOE_CUDA_TILE_K; kk += 8u) {
            unsigned int a_frag[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint r_lo = wm * 32u + mi * 16u + gid_m;
                const uint r_hi = r_lo + 8u;
                a_frag[mi][0] = tensa_f32_to_tf32(curA[r_lo * strideA + kk + tid_k]);
                a_frag[mi][1] = tensa_f32_to_tf32(curA[r_hi * strideA + kk + tid_k]);
                a_frag[mi][2] = tensa_f32_to_tf32(curA[r_lo * strideA + kk + tid_k + 4u]);
                a_frag[mi][3] = tensa_f32_to_tf32(curA[r_hi * strideA + kk + tid_k + 4u]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint c_n = wn * 32u + ni * 8u + gid_m;
                const unsigned int b0 = tensa_f32_to_tf32(curB[c_n * strideB + kk + tid_k]);
                const unsigned int b1 = tensa_f32_to_tf32(curB[c_n * strideB + kk + tid_k + 4u]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    tensa_mma_m16n8k8_tf32(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b0, b1
                    );
                }
            }
        }
        return;
    }
#endif
    (void)use_tc;
    for (uint kk = 0u; kk < MOE_CUDA_TILE_K; ++kk) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const uint r_lo = wm * 32u + mi * 16u + gid_m;
            const uint r_hi = r_lo + 8u;
            const float a_lo = curA[r_lo * strideA + kk];
            const float a_hi = curA[r_hi * strideA + kk];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint c0 = wn * 32u + ni * 8u + tid_k * 2u;
                const float b0 = curB[c0 * strideB + kk];
                const float b1 = curB[(c0 + 1u) * strideB + kk];
                acc[mi][ni][0] = fmaf(a_lo, b0, acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(a_lo, b1, acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(a_hi, b0, acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(a_hi, b1, acc[mi][ni][3]);
            }
        }
    }
}

// 64x64x32 double-buffered TF32 Tensor Core Grouped-GEMM forward: Y[s, out] = X[s, in] @ W[e, out, in]^T
TENSA_KERNEL_BOUNDS(128, 2) moe_grouped_gemm_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ perm_x,
    const float* __restrict__ expert_w,
    const uint* __restrict__ tile_expert,
    const uint* __restrict__ tile_start,
    const uint* __restrict__ tile_rows,
    const uint* __restrict__ tile_count,
    float* __restrict__ out_y,
    const MoeGroupedGemmParams p
) {
    const uint tile_id = threadgroup_position_in_grid().y;
    if (tile_id >= tile_count[0]) return;

    constexpr uint K_PAD = 36u;
    __shared__ float sA[2][MOE_CUDA_TILE_M * K_PAD];
    __shared__ float sB[2][MOE_CUDA_TILE_N * K_PAD];

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wm = warp_id >> 1;
    const uint wn = warp_id & 1u;
    const uint gid_m = lane >> 2;
    const uint tid_k = lane & 3u;

    const uint e = tile_expert[tile_id];
    const uint s0 = tile_start[tile_id];
    const uint rows = tile_rows[tile_id];
    const uint col0 = threadgroup_position_in_grid().x * MOE_CUDA_TILE_N;

    const float* x_tile = perm_x + static_cast<ulong>(s0) * p.in_dim;
    const float* w_tile = expert_w + static_cast<ulong>(e) * p.out_dim * p.in_dim;
    const uint r_load = tid >> 3;        // 0..15
    const uint c_load = (tid & 7u) << 2; // 0..28 step 4
    const bool x_vec = ((p.in_dim & 3u) == 0u)
        && ((reinterpret_cast<unsigned long long>(x_tile) & 15ull) == 0ull);
    const bool w_vec = ((p.in_dim & 3u) == 0u)
        && ((reinterpret_cast<unsigned long long>(w_tile) & 15ull) == 0ull);

    auto load_tile = [&](uint k0, uint st) {
        const bool full_k = (k0 + MOE_CUDA_TILE_K <= p.in_dim);
#pragma unroll
        for (uint step = 0u; step < 4u; ++step) {
            const uint r = r_load + step * 16u;
            float4 av = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r < rows) {
                const float* xp = x_tile + static_cast<ulong>(r) * p.in_dim + (k0 + c_load);
                if (full_k && x_vec) {
                    av = __ldg(reinterpret_cast<const float4*>(xp));
                } else {
                    av.x = (k0 + c_load + 0u < p.in_dim) ? __ldg(xp + 0u) : 0.f;
                    av.y = (k0 + c_load + 1u < p.in_dim) ? __ldg(xp + 1u) : 0.f;
                    av.z = (k0 + c_load + 2u < p.in_dim) ? __ldg(xp + 2u) : 0.f;
                    av.w = (k0 + c_load + 3u < p.in_dim) ? __ldg(xp + 3u) : 0.f;
                }
            }
            *reinterpret_cast<float4*>(sA[st] + r * K_PAD + c_load) = av;

            const uint gc = col0 + r;
            float4 bv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gc < p.out_dim) {
                const float* wp = w_tile + static_cast<ulong>(gc) * p.in_dim + (k0 + c_load);
                if (full_k && w_vec) {
                    bv = __ldg(reinterpret_cast<const float4*>(wp));
                } else {
                    bv.x = (k0 + c_load + 0u < p.in_dim) ? __ldg(wp + 0u) : 0.f;
                    bv.y = (k0 + c_load + 1u < p.in_dim) ? __ldg(wp + 1u) : 0.f;
                    bv.z = (k0 + c_load + 2u < p.in_dim) ? __ldg(wp + 2u) : 0.f;
                    bv.w = (k0 + c_load + 3u < p.in_dim) ? __ldg(wp + 3u) : 0.f;
                }
            }
            *reinterpret_cast<float4*>(sB[st] + r * K_PAD + c_load) = bv;
        }
    };

    const uint num_k = (p.in_dim + MOE_CUDA_TILE_K - 1u) / MOE_CUDA_TILE_K;
    if (num_k == 0u) return;

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.f;
            acc[mi][ni][1] = 0.f;
            acc[mi][ni][2] = 0.f;
            acc[mi][ni][3] = 0.f;
        }
    }

    const bool use_tc = (p.in_dim >= 32u && p.out_dim >= 32u);
    load_tile(0u, 0u);
    __syncthreads();

    for (uint kt = 0u; kt < num_k; ++kt) {
        const uint cur = kt & 1u;
        moe_mma_step_64x64x32(acc, sA[cur], sB[cur], K_PAD, K_PAD, wm, wn, gid_m, tid_k, use_tc);
        if (kt + 1u < num_k) {
            load_tile((kt + 1u) * MOE_CUDA_TILE_K, cur ^ 1u);
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint r_lo = wm * 32u + mi * 16u + gid_m;
        const uint r_hi = r_lo + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint gc0 = col0 + wn * 32u + ni * 8u + tid_k * 2u;
            const uint gc1 = gc0 + 1u;
            if (r_lo < rows) {
                float* dst = out_y + static_cast<ulong>(s0 + r_lo) * p.out_dim;
                if (gc0 < p.out_dim) dst[gc0] = acc[mi][ni][0];
                if (gc1 < p.out_dim) dst[gc1] = acc[mi][ni][1];
            }
            if (r_hi < rows) {
                float* dst = out_y + static_cast<ulong>(s0 + r_hi) * p.out_dim;
                if (gc0 < p.out_dim) dst[gc0] = acc[mi][ni][2];
                if (gc1 < p.out_dim) dst[gc1] = acc[mi][ni][3];
            }
        }
    }
}

// 64x64x32 double-buffered TF32 Tensor Core Grouped-GEMM backward dX:
// dX[s, in] = dY[s, out] @ W[e, out, in]
TENSA_KERNEL_BOUNDS(128, 2) moe_grouped_gemm_bwd_dx_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ d_y,
    const float* __restrict__ expert_w,
    const uint* __restrict__ tile_expert,
    const uint* __restrict__ tile_start,
    const uint* __restrict__ tile_rows,
    const uint* __restrict__ tile_count,
    float* __restrict__ d_x,
    const MoeGroupedGemmParams p
) {
    const uint tile_id = threadgroup_position_in_grid().y;
    if (tile_id >= tile_count[0]) return;

    constexpr uint KA_PAD = 36u;
    constexpr uint KB_PAD = 33u;
    __shared__ float sA[2][MOE_CUDA_TILE_M * KA_PAD];
    __shared__ float sB[2][MOE_CUDA_TILE_N * KB_PAD];

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wm = warp_id >> 1;
    const uint wn = warp_id & 1u;
    const uint gid_m = lane >> 2;
    const uint tid_k = lane & 3u;

    const uint e = tile_expert[tile_id];
    const uint s0 = tile_start[tile_id];
    const uint rows = tile_rows[tile_id];
    const uint col_in0 = threadgroup_position_in_grid().x * MOE_CUDA_TILE_N;

    const float* dy_tile = d_y + static_cast<ulong>(s0) * p.out_dim;
    const float* w_tile = expert_w + static_cast<ulong>(e) * p.out_dim * p.in_dim;

    const uint r_load = tid >> 3;        // 0..15
    const uint c_load = (tid & 7u) << 2; // 0..28 step 4
    const uint k_w = tid >> 4;           // 0..7
    const uint c_w = (tid & 15u) << 2;   // 0..60 step 4

    const bool dy_vec = ((p.out_dim & 3u) == 0u)
        && ((reinterpret_cast<unsigned long long>(dy_tile) & 15ull) == 0ull);
    const bool w_vec = ((p.in_dim & 3u) == 0u)
        && ((reinterpret_cast<unsigned long long>(w_tile) & 15ull) == 0ull);

    auto load_tile = [&](uint o0, uint st) {
        const bool full_o = (o0 + MOE_CUDA_TILE_K <= p.out_dim);
        const bool full_c = (col_in0 + c_w + 4u <= p.in_dim);
#pragma unroll
        for (uint step = 0u; step < 4u; ++step) {
            const uint r = r_load + step * 16u;
            float4 av = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r < rows) {
                const float* dyp = dy_tile + static_cast<ulong>(r) * p.out_dim + (o0 + c_load);
                if (full_o && dy_vec) {
                    av = __ldg(reinterpret_cast<const float4*>(dyp));
                } else {
                    av.x = (o0 + c_load + 0u < p.out_dim) ? __ldg(dyp + 0u) : 0.f;
                    av.y = (o0 + c_load + 1u < p.out_dim) ? __ldg(dyp + 1u) : 0.f;
                    av.z = (o0 + c_load + 2u < p.out_dim) ? __ldg(dyp + 2u) : 0.f;
                    av.w = (o0 + c_load + 3u < p.out_dim) ? __ldg(dyp + 3u) : 0.f;
                }
            }
            *reinterpret_cast<float4*>(sA[st] + r * KA_PAD + c_load) = av;

            const uint kk = k_w + step * 8u;
            float4 wv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (o0 + kk < p.out_dim) {
                const float* wp = w_tile + static_cast<ulong>(o0 + kk) * p.in_dim + (col_in0 + c_w);
                if (full_c && w_vec) {
                    wv = __ldg(reinterpret_cast<const float4*>(wp));
                } else {
                    wv.x = (col_in0 + c_w + 0u < p.in_dim) ? __ldg(wp + 0u) : 0.f;
                    wv.y = (col_in0 + c_w + 1u < p.in_dim) ? __ldg(wp + 1u) : 0.f;
                    wv.z = (col_in0 + c_w + 2u < p.in_dim) ? __ldg(wp + 2u) : 0.f;
                    wv.w = (col_in0 + c_w + 3u < p.in_dim) ? __ldg(wp + 3u) : 0.f;
                }
            }
            sB[st][(c_w + 0u) * KB_PAD + kk] = wv.x;
            sB[st][(c_w + 1u) * KB_PAD + kk] = wv.y;
            sB[st][(c_w + 2u) * KB_PAD + kk] = wv.z;
            sB[st][(c_w + 3u) * KB_PAD + kk] = wv.w;
        }
    };

    const uint num_o = (p.out_dim + MOE_CUDA_TILE_K - 1u) / MOE_CUDA_TILE_K;
    if (num_o == 0u) return;

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.f;
            acc[mi][ni][1] = 0.f;
            acc[mi][ni][2] = 0.f;
            acc[mi][ni][3] = 0.f;
        }
    }

    const bool use_tc = (p.in_dim >= 32u && p.out_dim >= 32u);
    load_tile(0u, 0u);
    __syncthreads();

    for (uint ot = 0u; ot < num_o; ++ot) {
        const uint cur = ot & 1u;
        moe_mma_step_64x64x32(acc, sA[cur], sB[cur], KA_PAD, KB_PAD, wm, wn, gid_m, tid_k, use_tc);
        if (ot + 1u < num_o) {
            load_tile((ot + 1u) * MOE_CUDA_TILE_K, cur ^ 1u);
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint r_lo = wm * 32u + mi * 16u + gid_m;
        const uint r_hi = r_lo + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint gc0 = col_in0 + wn * 32u + ni * 8u + tid_k * 2u;
            const uint gc1 = gc0 + 1u;
            if (r_lo < rows) {
                float* dst = d_x + static_cast<ulong>(s0 + r_lo) * p.in_dim;
                if (p.act_mode != 0u) {
                    if (gc0 < p.in_dim) dst[gc0] += acc[mi][ni][0];
                    if (gc1 < p.in_dim) dst[gc1] += acc[mi][ni][1];
                } else {
                    if (gc0 < p.in_dim) dst[gc0] = acc[mi][ni][0];
                    if (gc1 < p.in_dim) dst[gc1] = acc[mi][ni][1];
                }
            }
            if (r_hi < rows) {
                float* dst = d_x + static_cast<ulong>(s0 + r_hi) * p.in_dim;
                if (p.act_mode != 0u) {
                    if (gc0 < p.in_dim) dst[gc0] += acc[mi][ni][2];
                    if (gc1 < p.in_dim) dst[gc1] += acc[mi][ni][3];
                } else {
                    if (gc0 < p.in_dim) dst[gc0] = acc[mi][ni][2];
                    if (gc1 < p.in_dim) dst[gc1] = acc[mi][ni][3];
                }
            }
        }
    }
}

// 64x64x32 TF32 Tensor Core Grouped-GEMM backward dW:
// dW[e, out, in] += dY[s0..s0+rows, out]^T @ perm_x[s0..s0+rows, in]
TENSA_KERNEL_BOUNDS(128, 4) moe_grouped_gemm_bwd_dw_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ d_y,
    const float* __restrict__ perm_x,
    const uint* __restrict__ tile_expert,
    const uint* __restrict__ tile_start,
    const uint* __restrict__ tile_rows,
    const uint* __restrict__ tile_count,
    float* __restrict__ d_w,
    const MoeGroupedGemmParams p
) {
    const uint tile_id = threadgroup_position_in_grid().z;
    if (tile_id >= tile_count[0]) return;

    constexpr uint KB_PAD = 33u;
    __shared__ float sA[MOE_CUDA_TILE_M * KB_PAD];
    __shared__ float sB[MOE_CUDA_TILE_N * KB_PAD];

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wm = warp_id >> 1;
    const uint wn = warp_id & 1u;
    const uint gid_m = lane >> 2;
    const uint tid_k = lane & 3u;

    const uint e = tile_expert[tile_id];
    const uint s0 = tile_start[tile_id];
    const uint rows = tile_rows[tile_id];
    const uint col_in0 = threadgroup_position_in_grid().x * MOE_CUDA_TILE_N;
    const uint row_out0 = threadgroup_position_in_grid().y * MOE_CUDA_TILE_M;

    const uint k_l = tid >> 4;         // 0..7
    const uint m_l = (tid & 15u) << 2; // 0..60 step 4
    const bool dy_vec = ((p.out_dim & 3u) == 0u)
        && ((reinterpret_cast<unsigned long long>(d_y) & 15ull) == 0ull)
        && (row_out0 + m_l + 4u <= p.out_dim);
    const bool x_vec = ((p.in_dim & 3u) == 0u)
        && ((reinterpret_cast<unsigned long long>(perm_x) & 15ull) == 0ull)
        && (col_in0 + m_l + 4u <= p.in_dim);

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.f;
            acc[mi][ni][1] = 0.f;
            acc[mi][ni][2] = 0.f;
            acc[mi][ni][3] = 0.f;
        }
    }

    const bool use_tc = (p.in_dim >= 32u && p.out_dim >= 32u);
    for (uint r0 = 0u; r0 < rows; r0 += MOE_CUDA_TILE_K) {
#pragma unroll
        for (uint step = 0u; step < 4u; ++step) {
            const uint kk = k_l + step * 8u;
            const uint r_idx = r0 + kk;
            float4 dyv = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r_idx < rows) {
                const float* dyp = d_y + static_cast<ulong>(s0 + r_idx) * p.out_dim + (row_out0 + m_l);
                if (dy_vec) {
                    dyv = __ldg(reinterpret_cast<const float4*>(dyp));
                } else {
                    dyv.x = (row_out0 + m_l + 0u < p.out_dim) ? __ldg(dyp + 0u) : 0.f;
                    dyv.y = (row_out0 + m_l + 1u < p.out_dim) ? __ldg(dyp + 1u) : 0.f;
                    dyv.z = (row_out0 + m_l + 2u < p.out_dim) ? __ldg(dyp + 2u) : 0.f;
                    dyv.w = (row_out0 + m_l + 3u < p.out_dim) ? __ldg(dyp + 3u) : 0.f;
                }
                const float* xp = perm_x + static_cast<ulong>(s0 + r_idx) * p.in_dim + (col_in0 + m_l);
                if (x_vec) {
                    xv = __ldg(reinterpret_cast<const float4*>(xp));
                } else {
                    xv.x = (col_in0 + m_l + 0u < p.in_dim) ? __ldg(xp + 0u) : 0.f;
                    xv.y = (col_in0 + m_l + 1u < p.in_dim) ? __ldg(xp + 1u) : 0.f;
                    xv.z = (col_in0 + m_l + 2u < p.in_dim) ? __ldg(xp + 2u) : 0.f;
                    xv.w = (col_in0 + m_l + 3u < p.in_dim) ? __ldg(xp + 3u) : 0.f;
                }
            }
            sA[(m_l + 0u) * KB_PAD + kk] = dyv.x;
            sA[(m_l + 1u) * KB_PAD + kk] = dyv.y;
            sA[(m_l + 2u) * KB_PAD + kk] = dyv.z;
            sA[(m_l + 3u) * KB_PAD + kk] = dyv.w;
            sB[(m_l + 0u) * KB_PAD + kk] = xv.x;
            sB[(m_l + 1u) * KB_PAD + kk] = xv.y;
            sB[(m_l + 2u) * KB_PAD + kk] = xv.z;
            sB[(m_l + 3u) * KB_PAD + kk] = xv.w;
        }
        __syncthreads();
        moe_mma_step_64x64x32(acc, sA, sB, KB_PAD, KB_PAD, wm, wn, gid_m, tid_k, use_tc);
        __syncthreads();
    }

    const ulong e_base = static_cast<ulong>(e) * p.out_dim * p.in_dim;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint ro_lo = row_out0 + wm * 32u + mi * 16u + gid_m;
        const uint ro_hi = ro_lo + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint ci0 = col_in0 + wn * 32u + ni * 8u + tid_k * 2u;
            const uint ci1 = ci0 + 1u;
            if (ro_lo < p.out_dim) {
                float* dst = d_w + e_base + static_cast<ulong>(ro_lo) * p.in_dim;
                if (ci0 < p.in_dim) atomicAdd(dst + ci0, acc[mi][ni][0]);
                if (ci1 < p.in_dim) atomicAdd(dst + ci1, acc[mi][ni][1]);
            }
            if (ro_hi < p.out_dim) {
                float* dst = d_w + e_base + static_cast<ulong>(ro_hi) * p.in_dim;
                if (ci0 < p.in_dim) atomicAdd(dst + ci0, acc[mi][ni][2]);
                if (ci1 < p.in_dim) atomicAdd(dst + ci1, acc[mi][ni][3]);
            }
        }
    }
}

// Coalesced along `hidden_dim`, `float4` vectorized when `hidden_dim % 4 == 0`.
TENSA_KERNEL_BOUNDS(256, 4) moe_unpermute_combine_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ expert_out,
    const uint* __restrict__ tok_k_to_slot,
    const float* __restrict__ topk_weights,
    float* __restrict__ y_out,
    const MoePermuteParams p
) {
    const uint t = threadgroup_position_in_grid().y;
    if (t >= p.num_tokens) return;
    const uint d = p.hidden_dim;
    const ulong tk_base = static_cast<ulong>(t) * p.top_k;
    const uint idx = threadgroup_position_in_grid().x * blockDim.x + thread_index_in_threadgroup();
    const uint base_d = idx << 2;
    if (base_d >= d) return;

    if (base_d + 4u <= d
        && ((d & 3u) == 0u)
        && ((reinterpret_cast<unsigned long long>(expert_out) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(y_out) & 15ull) == 0ull)) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (uint k = 0u; k < p.top_k; ++k) {
            const uint slot = __ldg(tok_k_to_slot + tk_base + k);
            const float w = __ldg(topk_weights + tk_base + k);
            const float4 v = __ldg(
                reinterpret_cast<const float4*>(expert_out + static_cast<ulong>(slot) * d) + idx
            );
            acc.x = fmaf(w, v.x, acc.x);
            acc.y = fmaf(w, v.y, acc.y);
            acc.z = fmaf(w, v.z, acc.z);
            acc.w = fmaf(w, v.w, acc.w);
        }
        reinterpret_cast<float4*>(y_out + static_cast<ulong>(t) * d)[idx] = acc;
    } else {
        const uint lim = min(base_d + 4u, d);
        for (uint dd = base_d; dd < lim; ++dd) {
            float acc = 0.0f;
            for (uint k = 0u; k < p.top_k; ++k) {
                const uint slot = __ldg(tok_k_to_slot + tk_base + k);
                const float w = __ldg(topk_weights + tk_base + k);
                acc = fmaf(w, __ldg(expert_out + static_cast<ulong>(slot) * d + dd), acc);
            }
            y_out[static_cast<ulong>(t) * d + dd] = acc;
        }
    }
}

// 1 CTA (128 threads) per slot: `float4` coalesced HBM streaming + warp/CTA dot reduction.
TENSA_KERNEL_BOUNDS(128, 4) moe_unpermute_combine_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ d_y,
    const float* __restrict__ expert_out,
    const uint* __restrict__ tok_k_to_slot,
    const float* __restrict__ topk_weights,
    float* __restrict__ d_expert_out,
    float* __restrict__ d_topk_weights,
    const MoePermuteParams p
) {
    const uint gid = threadgroup_position_in_grid().x;
    if (gid >= p.total_slots) return;
    const uint tid = thread_index_in_threadgroup();
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const uint t = gid / p.top_k;
    const uint slot = __ldg(tok_k_to_slot + gid);
    const float w = __ldg(topk_weights + gid);
    const uint d = p.hidden_dim;

    const float* dy_p = d_y + static_cast<ulong>(t) * d;
    const float* eo_p = expert_out + static_cast<ulong>(slot) * d;
    float* deo_p = d_expert_out + static_cast<ulong>(slot) * d;

    float dw = 0.0f;
    if ((d & 3u) == 0u
        && ((reinterpret_cast<unsigned long long>(dy_p) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(eo_p) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(deo_p) & 15ull) == 0ull)) {
        const uint d4 = d >> 2;
        const float4* dy4 = reinterpret_cast<const float4*>(dy_p);
        const float4* eo4 = reinterpret_cast<const float4*>(eo_p);
        float4* deo4 = reinterpret_cast<float4*>(deo_p);
        for (uint i = tid; i < d4; i += 128u) {
            const float4 g = __ldg(dy4 + i);
            const float4 e = __ldg(eo4 + i);
            deo4[i] = make_float4(g.x * w, g.y * w, g.z * w, g.w * w);
            dw = fmaf(g.x, e.x, dw);
            dw = fmaf(g.y, e.y, dw);
            dw = fmaf(g.z, e.z, dw);
            dw = fmaf(g.w, e.w, dw);
        }
    } else {
        for (uint i = tid; i < d; i += 128u) {
            const float g = __ldg(dy_p + i);
            deo_p[i] = g * w;
            dw = fmaf(g, __ldg(eo_p + i), dw);
        }
    }

    dw = simd_sum(dw);
    __shared__ float s_dw[4];
    if (lane == 0u) s_dw[sg] = dw;
    __syncthreads();
    if (sg == 0u) {
        float tot = simd_sum((lane < 4u) ? s_dw[lane] : 0.0f);
        if (lane == 0u) {
            d_topk_weights[gid] = tot;
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 4) moe_unpermute_dx_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ d_perm_x,
    const uint* __restrict__ tok_k_to_slot,
    float* __restrict__ d_x,
    const MoePermuteParams p
) {
    const uint t = threadgroup_position_in_grid().y;
    if (t >= p.num_tokens) return;
    const uint d = p.hidden_dim;
    const ulong tk_base = static_cast<ulong>(t) * p.top_k;
    const uint idx = threadgroup_position_in_grid().x * blockDim.x + thread_index_in_threadgroup();
    const uint base_d = idx << 2;
    if (base_d >= d) return;

    if (base_d + 4u <= d
        && ((d & 3u) == 0u)
        && ((reinterpret_cast<unsigned long long>(d_perm_x) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(d_x) & 15ull) == 0ull)) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (uint k = 0u; k < p.top_k; ++k) {
            const uint slot = __ldg(tok_k_to_slot + tk_base + k);
            const float4 v = __ldg(
                reinterpret_cast<const float4*>(d_perm_x + static_cast<ulong>(slot) * d) + idx
            );
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        reinterpret_cast<float4*>(d_x + static_cast<ulong>(t) * d)[idx] = acc;
    } else {
        const uint lim = min(base_d + 4u, d);
        for (uint dd = base_d; dd < lim; ++dd) {
            float acc = 0.0f;
            for (uint k = 0u; k < p.top_k; ++k) {
                const uint slot = __ldg(tok_k_to_slot + tk_base + k);
                acc += __ldg(d_perm_x + static_cast<ulong>(slot) * d + dd);
            }
            d_x[static_cast<ulong>(t) * d + dd] = acc;
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 4) moe_router_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ softmax_probs,
    const float* __restrict__ lse_in,
    const uint* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const float* __restrict__ d_topk_weights,
    const uint* __restrict__ expert_counts,
    float* __restrict__ d_router_logits,
    const MoeRouterTrainParams p
) {
    const uint t = thread_position_in_grid().x;
    if (t >= p.num_tokens) return;
    const uint e_cnt = p.num_experts;
    const uint k_cnt = p.top_k;
    const ulong row_base = static_cast<ulong>(t) * e_cnt;
    const ulong tk_base = static_cast<ulong>(t) * k_cnt;
    const float n_f = static_cast<float>(p.num_tokens > 0u ? p.num_tokens : 1u);
    const float nk_f = static_cast<float>((p.num_tokens * k_cnt) > 0u ? (p.num_tokens * k_cnt) : 1u);

    float sel_sum = 0.0f;
    float gw_dot_w = 0.0f;
    for (uint k = 0u; k < k_cnt; ++k) {
        const uint id = topk_ids[tk_base + k];
        sel_sum += softmax_probs[row_base + id];
        gw_dot_w = fmaf(d_topk_weights[tk_base + k], topk_weights[tk_base + k], gw_dot_w);
    }
    const float inv_sel = 1.0f / fmaxf(sel_sum, 1e-30f);

    float dot_p = 0.0f;
    for (uint e = 0u; e < e_cnt; ++e) {
        const float pr = softmax_probs[row_base + e];
        const float f_e = static_cast<float>(expert_counts[e]) / nk_f;
        float dp = p.aux_loss_coef * (static_cast<float>(e_cnt) / n_f) * f_e;
        for (uint k = 0u; k < k_cnt; ++k) {
            if (topk_ids[tk_base + k] == e) {
                const float gw = d_topk_weights[tk_base + k];
                dp += (p.norm_topk_prob != 0u) ? ((gw - gw_dot_w) * inv_sel) : gw;
            }
        }
        dot_p = fmaf(pr, dp, dot_p);
    }

    const float z_scale = 2.0f * p.z_loss_coef * lse_in[t] / n_f;
    for (uint e = 0u; e < e_cnt; ++e) {
        const float pr = softmax_probs[row_base + e];
        const float f_e = static_cast<float>(expert_counts[e]) / nk_f;
        float dp = p.aux_loss_coef * (static_cast<float>(e_cnt) / n_f) * f_e;
        for (uint k = 0u; k < k_cnt; ++k) {
            if (topk_ids[tk_base + k] == e) {
                const float gw = d_topk_weights[tk_base + k];
                dp += (p.norm_topk_prob != 0u) ? ((gw - gw_dot_w) * inv_sel) : gw;
            }
        }
        d_router_logits[row_base + e] = pr * (dp - dot_p) + z_scale * pr;
    }
}

TENSA_KERNEL_BOUNDS(256, 4) moe_relu2_act_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    float* __restrict__ y,
    const uint count
) {
    const uint base = thread_position_in_grid().x << 2;
    if (base >= count) return;
    if (base + 4u <= count
        && ((reinterpret_cast<unsigned long long>(x) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(y) & 15ull) == 0ull)) {
        float4 v = __ldg(reinterpret_cast<const float4*>(x + base));
        v.x = fmaxf(v.x, 0.0f); v.x *= v.x;
        v.y = fmaxf(v.y, 0.0f); v.y *= v.y;
        v.z = fmaxf(v.z, 0.0f); v.z *= v.z;
        v.w = fmaxf(v.w, 0.0f); v.w *= v.w;
        *reinterpret_cast<float4*>(y + base) = v;
    } else {
        for (uint i = base; i < min(base + 4u, count); ++i) {
            const float v = fmaxf(__ldg(x + i), 0.0f);
            y[i] = v * v;
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 4) moe_relu2_act_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ d_y,
    float* __restrict__ d_x,
    const uint count
) {
    const uint base = thread_position_in_grid().x << 2;
    if (base >= count) return;
    if (base + 4u <= count
        && ((reinterpret_cast<unsigned long long>(x) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(d_y) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(d_x) & 15ull) == 0ull)) {
        float4 v = __ldg(reinterpret_cast<const float4*>(x + base));
        float4 g = __ldg(reinterpret_cast<const float4*>(d_y + base));
        *reinterpret_cast<float4*>(d_x + base) = make_float4(
            2.0f * fmaxf(v.x, 0.0f) * g.x,
            2.0f * fmaxf(v.y, 0.0f) * g.y,
            2.0f * fmaxf(v.z, 0.0f) * g.z,
            2.0f * fmaxf(v.w, 0.0f) * g.w
        );
    } else {
        for (uint i = base; i < min(base + 4u, count); ++i) {
            d_x[i] = 2.0f * fmaxf(__ldg(x + i), 0.0f) * __ldg(d_y + i);
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 4) moe_silu_act_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    float* __restrict__ y,
    const uint count
) {
    const uint base = thread_position_in_grid().x << 2;
    if (base >= count) return;
    if (base + 4u <= count
        && ((reinterpret_cast<unsigned long long>(x) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(y) & 15ull) == 0ull)) {
        float4 v = __ldg(reinterpret_cast<const float4*>(x + base));
        *reinterpret_cast<float4*>(y + base) = make_float4(
            v.x / (1.0f + __expf(-v.x)),
            v.y / (1.0f + __expf(-v.y)),
            v.z / (1.0f + __expf(-v.z)),
            v.w / (1.0f + __expf(-v.w))
        );
    } else {
        for (uint i = base; i < min(base + 4u, count); ++i) {
            const float v = __ldg(x + i);
            y[i] = v / (1.0f + __expf(-v));
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 4) moe_silu_act_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ x,
    const float* __restrict__ d_y,
    float* __restrict__ d_x,
    const uint count
) {
    const uint base = thread_position_in_grid().x << 2;
    if (base >= count) return;
    if (base + 4u <= count
        && ((reinterpret_cast<unsigned long long>(x) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(d_y) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(d_x) & 15ull) == 0ull)) {
        float4 v = __ldg(reinterpret_cast<const float4*>(x + base));
        float4 g = __ldg(reinterpret_cast<const float4*>(d_y + base));
        float sx = 1.0f / (1.0f + __expf(-v.x));
        float sy = 1.0f / (1.0f + __expf(-v.y));
        float sz = 1.0f / (1.0f + __expf(-v.z));
        float sw = 1.0f / (1.0f + __expf(-v.w));
        *reinterpret_cast<float4*>(d_x + base) = make_float4(
            g.x * sx * (1.0f + v.x * (1.0f - sx)),
            g.y * sy * (1.0f + v.y * (1.0f - sy)),
            g.z * sz * (1.0f + v.z * (1.0f - sz)),
            g.w * sw * (1.0f + v.w * (1.0f - sw))
        );
    } else {
        for (uint i = base; i < min(base + 4u, count); ++i) {
            const float v = __ldg(x + i);
            const float sig = 1.0f / (1.0f + __expf(-v));
            d_x[i] = __ldg(d_y + i) * sig * (1.0f + v * (1.0f - sig));
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 4) moe_swiglu_act_fwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    const uint count
) {
    const uint base = thread_position_in_grid().x << 2;
    if (base >= count) return;
    if (base + 4u <= count
        && ((reinterpret_cast<unsigned long long>(gate) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(up) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(out) & 15ull) == 0ull)) {
        float4 g = __ldg(reinterpret_cast<const float4*>(gate + base));
        float4 u = __ldg(reinterpret_cast<const float4*>(up + base));
        *reinterpret_cast<float4*>(out + base) = make_float4(
            (g.x / (1.0f + __expf(-g.x))) * u.x,
            (g.y / (1.0f + __expf(-g.y))) * u.y,
            (g.z / (1.0f + __expf(-g.z))) * u.z,
            (g.w / (1.0f + __expf(-g.w))) * u.w
        );
    } else {
        for (uint i = base; i < min(base + 4u, count); ++i) {
            const float g = __ldg(gate + i);
            const float u = __ldg(up + i);
            out[i] = (g / (1.0f + __expf(-g))) * u;
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 4) moe_swiglu_act_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ d_out,
    float* __restrict__ d_gate,
    float* __restrict__ d_up,
    const uint count
) {
    const uint base = thread_position_in_grid().x << 2;
    if (base >= count) return;
    if (base + 4u <= count
        && ((reinterpret_cast<unsigned long long>(gate) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(up) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(d_out) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(d_gate) & 15ull) == 0ull)
        && ((reinterpret_cast<unsigned long long>(d_up) & 15ull) == 0ull)) {
        float4 g = __ldg(reinterpret_cast<const float4*>(gate + base));
        float4 u = __ldg(reinterpret_cast<const float4*>(up + base));
        float4 dy = __ldg(reinterpret_cast<const float4*>(d_out + base));
        float sx = 1.0f / (1.0f + __expf(-g.x));
        float sy = 1.0f / (1.0f + __expf(-g.y));
        float sz = 1.0f / (1.0f + __expf(-g.z));
        float sw = 1.0f / (1.0f + __expf(-g.w));
        *reinterpret_cast<float4*>(d_gate + base) = make_float4(
            dy.x * u.x * sx * (1.0f + g.x * (1.0f - sx)),
            dy.y * u.y * sy * (1.0f + g.y * (1.0f - sy)),
            dy.z * u.z * sz * (1.0f + g.z * (1.0f - sz)),
            dy.w * u.w * sw * (1.0f + g.w * (1.0f - sw))
        );
        *reinterpret_cast<float4*>(d_up + base) = make_float4(
            dy.x * g.x * sx,
            dy.y * g.y * sy,
            dy.z * g.z * sz,
            dy.w * g.w * sw
        );
    } else {
        for (uint i = base; i < min(base + 4u, count); ++i) {
            const float g = __ldg(gate + i);
            const float u = __ldg(up + i);
            const float dy = __ldg(d_out + i);
            const float sig = 1.0f / (1.0f + __expf(-g));
            d_gate[i] = dy * u * sig * (1.0f + g * (1.0f - sig));
            d_up[i] = dy * (g * sig);
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 4) moe_router_loss_bwd_f32(
    TENSA_GRID_PARAM,
    const float* __restrict__ softmax_probs,
    const float* __restrict__ lse_in,
    const uint* __restrict__ expert_counts,
    const float* __restrict__ d_aux_scalar,
    const float* __restrict__ d_z_scalar,
    float* __restrict__ d_router_logits,
    const MoeRouterTrainParams p
) {
    const uint t = thread_position_in_grid().x;
    if (t >= p.num_tokens) return;
    const uint e_cnt = p.num_experts;
    const uint k_cnt = p.top_k;
    const long long row_base = static_cast<long long>(t) * static_cast<long long>(e_cnt);
    const float n_f = static_cast<float>(p.num_tokens > 0u ? p.num_tokens : 1u);
    const float nk_f = static_cast<float>((p.num_tokens * k_cnt) > 0u ? (p.num_tokens * k_cnt) : 1u);
    const float d_aux = d_aux_scalar[0] * p.aux_loss_coef;
    const float d_z = d_z_scalar[0] * p.z_loss_coef;

    float dot_p = 0.0f;
    for (uint e = 0u; e < e_cnt; ++e) {
        const float pr = softmax_probs[row_base + e];
        const float f_e = static_cast<float>(expert_counts[e]) / nk_f;
        const float dp = d_aux * (static_cast<float>(e_cnt) / n_f) * f_e;
        dot_p = fmaf(pr, dp, dot_p);
    }
    const float z_scale = 2.0f * d_z * lse_in[t] / n_f;
    for (uint e = 0u; e < e_cnt; ++e) {
        const float pr = softmax_probs[row_base + e];
        const float f_e = static_cast<float>(expert_counts[e]) / nk_f;
        const float dp = d_aux * (static_cast<float>(e_cnt) / n_f) * f_e;
        d_router_logits[row_base + e] = pr * (dp - dot_p) + z_scale * pr;
    }
}
