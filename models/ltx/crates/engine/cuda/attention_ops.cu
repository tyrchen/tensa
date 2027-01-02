#include "common.cuh"

// ============================================================================
// LTX-2.5 Split-RoPE & Tiled FlashAttention (Self / Cross / GQA / Causal)
// Layout: Q[L_q, H_q, D], K[L_k, H_kv, D], V[L_k, H_kv, D], Out[L_q, H_q, D]
// ============================================================================

/// Applies LTX-2.5 Split-RoPE in-place to `x[L, H, D]` (BF16).
/// `cos_table` / `sin_table` have shape `[L, H * (D / 2)]` (FP32).
TENSA_KERNEL apply_split_rope_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    const float* cos_table,
    const float* sin_table,
    uint seq_len,
    uint num_heads,
    uint head_dim
) {
    const uint half_d = head_dim >> 1;
    const uint3 gid = thread_position_in_grid();
    const uint k = gid.x;
    const uint h = gid.y;
    const uint l = gid.z;
    if (k >= half_d || h >= num_heads || l >= seq_len) return;

    const ulong x_base = (static_cast<ulong>(l) * static_cast<ulong>(num_heads) + static_cast<ulong>(h))
        * static_cast<ulong>(head_dim);
    const ulong f_idx = (static_cast<ulong>(l) * static_cast<ulong>(num_heads) + static_cast<ulong>(h))
        * static_cast<ulong>(half_d) + static_cast<ulong>(k);

    const float x0 = bf16_to_f32(x[x_base + k]);
    const float x1 = bf16_to_f32(x[x_base + k + half_d]);
    const float c = cos_table[f_idx];
    const float s = sin_table[f_idx];

    x[x_base + k]          = f32_to_bf16(fmaf(x0, c, -x1 * s));
    x[x_base + k + half_d] = f32_to_bf16(fmaf(x1, c,  x0 * s));
}

/// Applies broadcast-across-heads Split-RoPE (Gemma 4) in-place to `x[L, H, D]` (BF16).
/// `cos_table` / `sin_table` have shape `[L, D / 2]` (FP32).
TENSA_KERNEL apply_shared_rope_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    const float* cos_table,
    const float* sin_table,
    uint seq_len,
    uint num_heads,
    uint head_dim
) {
    const uint half_d = head_dim >> 1;
    const uint3 gid = thread_position_in_grid();
    const uint k = gid.x;
    const uint h = gid.y;
    const uint l = gid.z;
    if (k >= half_d || h >= num_heads || l >= seq_len) return;

    const ulong x_base = (static_cast<ulong>(l) * static_cast<ulong>(num_heads) + static_cast<ulong>(h))
        * static_cast<ulong>(head_dim);
    const ulong f_idx = static_cast<ulong>(l) * static_cast<ulong>(half_d) + static_cast<ulong>(k);

    const float x0 = bf16_to_f32(x[x_base + k]);
    const float x1 = bf16_to_f32(x[x_base + k + half_d]);
    const float c = cos_table[f_idx];
    const float s = sin_table[f_idx];

    x[x_base + k]          = f32_to_bf16(fmaf(x0, c, -x1 * s));
    x[x_base + k + half_d] = f32_to_bf16(fmaf(x1, c,  x0 * s));
}

/// Warp-per-query Online-Softmax FlashAttention supporting `head_dim <= 512`, GQA/MHA,
/// causal mask, sliding window, and left-padding mask (`first_valid_k`).
/// Grid: `(H_q, L_q, 1)` blocks, Block: `(32, 1, 1)`.
TENSA_KERNEL flash_sdpa_bf16_m3(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    uint l_q,
    uint l_k,
    uint num_heads,
    uint num_kv_heads,
    uint head_dim,
    float scale,
    uint is_causal,
    uint sliding_window,
    uint first_valid_k
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint head = tgid.x;
    const uint q_pos = tgid.y;
    const uint lane = thread_index_in_simdgroup();
    if (head >= num_heads || q_pos >= l_q) return;

    const uint kv_head = head / (num_heads / num_kv_heads);
    const uint k_limit = (is_causal != 0u) ? min(l_k, q_pos + 1u) : l_k;
    uint k_start = (is_causal != 0u && sliding_window > 0u && q_pos + 1u > sliding_window)
        ? (q_pos + 1u - sliding_window)
        : 0u;
    if (first_valid_k > k_start) {
        k_start = first_valid_k;
    }
    const uint q_stride = num_heads * head_dim;
    const uint kv_stride = num_kv_heads * head_dim;

    const bf16_t* q_ptr =
        q + static_cast<ulong>(q_pos) * static_cast<ulong>(q_stride) + static_cast<ulong>(head) * static_cast<ulong>(head_dim);

    float q_reg[16];
    float acc[16];
    const uint n_iters = (head_dim + 31u) / 32u;
    for (uint j = 0u; j < n_iters; ++j) {
        const uint d = j * 32u + lane;
        q_reg[j] = (d < head_dim) ? bf16_to_f32(__ldg(q_ptr + d)) : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = -INFINITY;
    float running_sum = 0.0f;

    if (k_start < k_limit) {
        for (uint k_pos = k_start; k_pos < k_limit; ++k_pos) {
            const ulong kv_off = static_cast<ulong>(k_pos) * static_cast<ulong>(kv_stride)
                + static_cast<ulong>(kv_head) * static_cast<ulong>(head_dim);
            const bf16_t* k_ptr = k + kv_off;
            float dot_val = 0.0f;
            for (uint j = 0u; j < n_iters; ++j) {
                const uint d = j * 32u + lane;
                if (d < head_dim) {
                    dot_val = fmaf(q_reg[j], bf16_to_f32(__ldg(k_ptr + d)), dot_val);
                }
            }
            const float score = simd_sum(dot_val) * scale;
            const float new_max = fmaxf(running_max, score);
            const float alpha = (k_pos == k_start) ? 0.0f : expf(running_max - new_max);
            const float w = expf(score - new_max);
            running_sum = fmaf(running_sum, alpha, w);
            running_max = new_max;

            const bf16_t* v_ptr = v + kv_off;
            for (uint j = 0u; j < n_iters; ++j) {
                const uint d = j * 32u + lane;
                if (d < head_dim) {
                    acc[j] = fmaf(acc[j], alpha, w * bf16_to_f32(__ldg(v_ptr + d)));
                }
            }
        }
    }

    const float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    bf16_t* out_ptr =
        out + static_cast<ulong>(q_pos) * static_cast<ulong>(q_stride) + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
    for (uint j = 0u; j < n_iters; ++j) {
        const uint d = j * 32u + lane;
        if (d < head_dim) {
            out_ptr[d] = f32_to_bf16(acc[j] * inv_sum);
        }
    }
}

/// Tiled FlashAttention-2 (`BQ=32, BK=32`, `head_dim == 64` or `128`) using SM80+ BF16 Tensor
/// Core MMA (`mma.sync.m16n8k16`) with persistent register-resident output accumulators and
/// `< SM80` tiled fallback.
/// Grid: `(H_q, ceil(L_q / 32), 1)` blocks, Block: `(128, 1, 1)` (4 warps).
TENSA_KERNEL flash_sdpa_bf16_nax(
    TENSA_GRID_PARAM,
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    uint l_q,
    uint l_k,
    uint num_heads,
    uint num_kv_heads,
    uint head_dim,
    float scale,
    uint is_causal
) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint BD = 32u;
    constexpr uint D_PAD = 136u;   // >= 128 + 8 padding to avoid shared-memory bank conflicts
    constexpr uint BK_PAD = 40u;   // 32 + 8 padding

    const uint3 tgid = threadgroup_position_in_grid();
    const uint head = tgid.x;
    const uint q_start = tgid.y * BQ;
    if (head >= num_heads || q_start >= l_q) return;

    const uint kv_head = head / (num_heads / num_kv_heads);
    const uint q_stride = num_heads * head_dim;
    const uint kv_stride = num_kv_heads * head_dim;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint num_d_chunks = head_dim / BD; // 2 (D=64) or 4 (D=128)

    // Total shared memory ~25.4 KB (comfortably within 48 KB default SMEM limit).
    __shared__ ushort sQ[BQ * D_PAD];
    __shared__ ushort sKV[128u * BK_PAD]; // Reused as sK[32 * D_PAD] and transposed sVt[D * BK_PAD]
    __shared__ float  sS[BQ * BK];
    __shared__ ushort sP[BQ * BK_PAD];
    __shared__ float  sMax[BQ];
    __shared__ float  sSum[BQ];
    __shared__ float  sAlpha[BQ];

    // 1. Load Q[BQ, head_dim] into sQ[r * D_PAD + d]
    for (uint idx = tid; idx < BQ * head_dim; idx += 128u) {
        const uint r = idx / head_dim;
        const uint d = idx % head_dim;
        const uint gq = q_start + r;
        sQ[r * D_PAD + d] = (gq < l_q)
            ? __ldg(q + static_cast<ulong>(gq) * static_cast<ulong>(q_stride)
                      + static_cast<ulong>(head) * static_cast<ulong>(head_dim) + d)
            : 0u;
    }
    if (tid < BQ) {
        sMax[tid] = -INFINITY;
        sSum[tid] = 0.0f;
        sAlpha[tid] = 0.0f;
    }
    __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint sg_m = sgitg >> 1;
    const uint sg_n = sgitg & 1u;
    float o0[4][4];
    float o1[4][4];
#pragma unroll
    for (uint ch = 0u; ch < 4u; ++ch) {
        o0[ch][0] = 0.f; o0[ch][1] = 0.f; o0[ch][2] = 0.f; o0[ch][3] = 0.f;
        o1[ch][0] = 0.f; o1[ch][1] = 0.f; o1[ch][2] = 0.f; o1[ch][3] = 0.f;
    }
    const uint mma_gid = lane >> 2;
    const uint mma_tid4 = lane & 3u;
    const uint out_r0 = sg_m * 16u + mma_gid;
    const uint out_r1 = out_r0 + 8u;
    const uint out_c0 = sg_n * 16u + mma_tid4 * 2u;
    const uint out_c1 = out_c0 + 8u;
#else
    float o_acc[4][8];
#pragma unroll
    for (uint ch = 0u; ch < 4u; ++ch) {
#pragma unroll
        for (uint e = 0u; e < 8u; ++e) {
            o_acc[ch][e] = 0.f;
        }
    }
    const uint fb_r_base = (tid / 16u) * 4u;
    const uint fb_c_base = (tid % 16u) * 2u;
#endif

    const uint k_end = (is_causal != 0u) ? min(l_k, q_start + BQ) : l_k;

    for (uint k_start = 0u; k_start < k_end; k_start += BK) {
        // 2. Load K[BK, head_dim] into sKV[r * D_PAD + d]
        for (uint idx = tid; idx < BK * head_dim; idx += 128u) {
            const uint r = idx / head_dim;
            const uint d = idx % head_dim;
            const uint gk = k_start + r;
            sKV[r * D_PAD + d] = (gk < l_k)
                ? __ldg(k + static_cast<ulong>(gk) * static_cast<ulong>(kv_stride)
                          + static_cast<ulong>(kv_head) * static_cast<ulong>(head_dim) + d)
                : 0u;
        }
        __syncthreads();

        // 3. S[BQ, BK] = Q[BQ, D] @ K[BK, D]^T
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        float s0[4] = {0.f, 0.f, 0.f, 0.f};
        float s1[4] = {0.f, 0.f, 0.f, 0.f};
        for (uint d0 = 0u; d0 < head_dim; d0 += 32u) {
            ltx_linear_detail::mma_tile_32x32x32(
                sQ + d0, sKV + d0, D_PAD, sg_m, sg_n, lane, s0, s1
            );
        }
        sS[out_r0 * BK + out_c0]      = s0[0];
        sS[out_r0 * BK + out_c0 + 1u] = s0[1];
        sS[out_r1 * BK + out_c0]      = s0[2];
        sS[out_r1 * BK + out_c0 + 1u] = s0[3];
        sS[out_r0 * BK + out_c1]      = s1[0];
        sS[out_r0 * BK + out_c1 + 1u] = s1[1];
        sS[out_r1 * BK + out_c1]      = s1[2];
        sS[out_r1 * BK + out_c1 + 1u] = s1[3];
#else
        float s_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint d = 0u; d < head_dim; ++d) {
            const float k0 = bf16_to_f32(sKV[(fb_c_base + 0u) * D_PAD + d]);
            const float k1 = bf16_to_f32(sKV[(fb_c_base + 1u) * D_PAD + d]);
#pragma unroll
            for (uint dr = 0u; dr < 4u; ++dr) {
                const float qv = bf16_to_f32(sQ[(fb_r_base + dr) * D_PAD + d]);
                s_acc[dr * 2u + 0u] = fmaf(qv, k0, s_acc[dr * 2u + 0u]);
                s_acc[dr * 2u + 1u] = fmaf(qv, k1, s_acc[dr * 2u + 1u]);
            }
        }
#pragma unroll
        for (uint dr = 0u; dr < 4u; ++dr) {
            sS[(fb_r_base + dr) * BK + fb_c_base + 0u] = s_acc[dr * 2u + 0u];
            sS[(fb_r_base + dr) * BK + fb_c_base + 1u] = s_acc[dr * 2u + 1u];
        }
#endif
        __syncthreads();

        // 4. Online Softmax per query row (4 warps x 8 rows = 32 rows; 32 lanes == BK=32)
        for (uint r = sgitg; r < BQ; r += 4u) {
            const uint gq = q_start + r;
            const uint gk = k_start + lane;
            const bool valid = (gq < l_q) && (gk < l_k) && ((is_causal == 0u) || (gk <= gq));
            const float score = valid ? (sS[r * BK + lane] * scale) : -INFINITY;

            const float row_max = simd_max(score);
            const float prev_max = sMax[r];
            const float new_max = fmaxf(prev_max, row_max);
            const float alpha = (prev_max == -INFINITY || new_max == -INFINITY)
                ? 0.0f
                : expf(prev_max - new_max);
            const float p = (valid && new_max != -INFINITY) ? expf(score - new_max) : 0.0f;
            const float row_sum = simd_sum(p);

            sP[r * BK_PAD + lane] = f32_to_bf16(p);
            if (lane == 0u) {
                sMax[r] = new_max;
                sSum[r] = fmaf(sSum[r], alpha, row_sum);
                sAlpha[r] = alpha;
            }
        }
        __syncthreads();

        // 5. Load V[BK, head_dim] transposed into sKV[d * BK_PAD + k] so P @ V = sP @ sVt^T
        for (uint idx = tid; idx < BK * head_dim; idx += 128u) {
            const uint r = idx / head_dim;
            const uint d = idx % head_dim;
            const uint gk = k_start + r;
            sKV[d * BK_PAD + r] = (gk < l_k)
                ? __ldg(v + static_cast<ulong>(gk) * static_cast<ulong>(kv_stride)
                          + static_cast<ulong>(kv_head) * static_cast<ulong>(head_dim) + d)
                : 0u;
        }
        __syncthreads();

        // 6. Rescale persistent register O accumulators and accumulate O += P @ V
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (k_start > 0u) {
            const float a0 = sAlpha[out_r0];
            const float a1 = sAlpha[out_r1];
#pragma unroll
            for (uint ch = 0u; ch < 4u; ++ch) {
                if (ch < num_d_chunks) {
                    o0[ch][0] *= a0; o0[ch][1] *= a0;
                    o0[ch][2] *= a1; o0[ch][3] *= a1;
                    o1[ch][0] *= a0; o1[ch][1] *= a0;
                    o1[ch][2] *= a1; o1[ch][3] *= a1;
                }
            }
        }
        for (uint ch = 0u; ch < num_d_chunks; ++ch) {
            ltx_linear_detail::mma_tile_32x32x32(
                sP, sKV + ch * BD * BK_PAD, BK_PAD, sg_m, sg_n, lane, o0[ch], o1[ch]
            );
        }
#else
        if (k_start > 0u) {
#pragma unroll
            for (uint dr = 0u; dr < 4u; ++dr) {
                const float a = sAlpha[fb_r_base + dr];
                for (uint ch = 0u; ch < num_d_chunks; ++ch) {
                    o_acc[ch][dr * 2u + 0u] *= a;
                    o_acc[ch][dr * 2u + 1u] *= a;
                }
            }
        }
        for (uint ch = 0u; ch < num_d_chunks; ++ch) {
            const ushort* sVt_ch = sKV + ch * BD * BK_PAD;
#pragma unroll
            for (uint kk = 0u; kk < BK; ++kk) {
                const float v0 = bf16_to_f32(sVt_ch[(fb_c_base + 0u) * BK_PAD + kk]);
                const float v1 = bf16_to_f32(sVt_ch[(fb_c_base + 1u) * BK_PAD + kk]);
#pragma unroll
                for (uint dr = 0u; dr < 4u; ++dr) {
                    const float pv = bf16_to_f32(sP[(fb_r_base + dr) * BK_PAD + kk]);
                    o_acc[ch][dr * 2u + 0u] = fmaf(pv, v0, o_acc[ch][dr * 2u + 0u]);
                    o_acc[ch][dr * 2u + 1u] = fmaf(pv, v1, o_acc[ch][dr * 2u + 1u]);
                }
            }
        }
#endif
        __syncthreads();
    }

    // 7. Final normalization and direct register write-out
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint gq0 = q_start + out_r0;
    const uint gq1 = q_start + out_r1;
    const float inv0 = (sSum[out_r0] > 0.0f) ? (1.0f / sSum[out_r0]) : 0.0f;
    const float inv1 = (sSum[out_r1] > 0.0f) ? (1.0f / sSum[out_r1]) : 0.0f;
    for (uint ch = 0u; ch < num_d_chunks; ++ch) {
        const uint d0 = ch * BD;
        if (gq0 < l_q) {
            bf16_t* dst0 = out + static_cast<ulong>(gq0) * static_cast<ulong>(q_stride)
                + static_cast<ulong>(head) * static_cast<ulong>(head_dim) + d0;
            dst0[out_c0]      = f32_to_bf16(o0[ch][0] * inv0);
            dst0[out_c0 + 1u] = f32_to_bf16(o0[ch][1] * inv0);
            dst0[out_c1]      = f32_to_bf16(o1[ch][0] * inv0);
            dst0[out_c1 + 1u] = f32_to_bf16(o1[ch][1] * inv0);
        }
        if (gq1 < l_q) {
            bf16_t* dst1 = out + static_cast<ulong>(gq1) * static_cast<ulong>(q_stride)
                + static_cast<ulong>(head) * static_cast<ulong>(head_dim) + d0;
            dst1[out_c0]      = f32_to_bf16(o0[ch][2] * inv1);
            dst1[out_c0 + 1u] = f32_to_bf16(o0[ch][3] * inv1);
            dst1[out_c1]      = f32_to_bf16(o1[ch][2] * inv1);
            dst1[out_c1 + 1u] = f32_to_bf16(o1[ch][3] * inv1);
        }
    }
#else
    for (uint dr = 0u; dr < 4u; ++dr) {
        const uint r = fb_r_base + dr;
        const uint gq = q_start + r;
        if (gq >= l_q) continue;
        const float inv = (sSum[r] > 0.0f) ? (1.0f / sSum[r]) : 0.0f;
        bf16_t* dst = out + static_cast<ulong>(gq) * static_cast<ulong>(q_stride)
            + static_cast<ulong>(head) * static_cast<ulong>(head_dim);
        for (uint ch = 0u; ch < num_d_chunks; ++ch) {
            const uint d0 = ch * BD;
            dst[d0 + fb_c_base + 0u] = f32_to_bf16(o_acc[ch][dr * 2u + 0u] * inv);
            dst[d0 + fb_c_base + 1u] = f32_to_bf16(o_acc[ch][dr * 2u + 1u] * inv);
        }
    }
#endif
}

/// LTX-2.5 Gated Attention modulation: `x[l, h, d] *= 2.0 * sigmoid(gate_logits[l, h])`.
TENSA_KERNEL apply_attn_gate_bf16(
    TENSA_GRID_PARAM,
    bf16_t* x,
    const bf16_t* gate_logits,
    uint seq_len,
    uint num_heads,
    uint head_dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint h = gid.y;
    const uint l = gid.z;
    if (d >= head_dim || h >= num_heads || l >= seq_len) return;
    const float g = bf16_to_f32(gate_logits[static_cast<ulong>(l) * static_cast<ulong>(num_heads) + static_cast<ulong>(h)]);
    const float mult = 2.0f / (1.0f + expf(-g));
    const ulong idx = (static_cast<ulong>(l) * static_cast<ulong>(num_heads) + static_cast<ulong>(h))
        * static_cast<ulong>(head_dim) + static_cast<ulong>(d);
    x[idx] = f32_to_bf16(bf16_to_f32(x[idx]) * mult);
}
